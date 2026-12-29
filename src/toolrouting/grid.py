"""Fresh matching predictions. Caches contain either train-only arrays or complete units."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from . import base as B, inline as I
from .base import C, A, T, N, sha, file_sha, Store, _csv


def atomic(path,data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,default=lambda v:v.item(),allow_nan=False))
    temp.replace(path)


def arm(mode,adapted):
    if not adapted:
        return mode
    return "lora" if mode=="baseline" else "lora_"+mode


def old_adapter(e,fold,signature):
    """Reuse only unmodified adapters of the identical, completed BF16 trial."""
    import yaml
    path = e.store.results/"ijcai/59/artifacts.json"
    if not path.exists() or e.cfg.model.name not in C.MODELS:
        return None
    if json.loads(path.read_text())["version"]!=C.version():
        return None
    blocks,_ = C.previous(e.store.root)
    for b in blocks:
        if (b["model"],b["fold"],b["seed"],b["split"])!=(
                e.cfg.model.name,fold,e.cfg.lora.seed,signature):
            continue
        folder = e.store.results/"runs"/b["run_id"]
        old = yaml.safe_load((folder/"config.yaml").read_text())
        info = json.loads((folder/"manifest.json").read_text())["backend"]
        if old["lora"]!=vars(e.cfg.lora) or old["model"]!=vars(e.cfg.model):
            continue
        if not all(info.get(k)==e.backend.info().get(k) for k in ("chat_template_hash","dtype","device")):
            continue
        if not (folder/"report.md").exists():
            continue
        try:
            adapter = C.load_adapter(e,b["adapter"])
        except ValueError:
            continue
        e._save_json("reused_adapter.json",b["adapter"])
        return adapter
    return None


def bank_for(e,train,out,code,fold,adapter,resume):
    if adapter is not None or not resume:
        return I.collect(e,train,adapter)
    # A cached prefix must match all ordered training inputs and labels, not just n.
    key = sha([code,e.backend.model_key,fold,e.cfg.act.layers])
    path = out/("bank_"+key+".npz")
    ids = np.asarray([sha([k,m]) for k,m in train])
    saved = None
    if path.exists():
        with np.load(path,allow_pickle=False) as src:
            common = min(len(ids),len(src["ids"]))
            if not np.array_equal(ids[:common],src["ids"][:common]):
                raise ValueError("unmatched prefix")
            saved = {k:src[k][:common] for k in ("x","hits","gold","elapsed")}
        if common==len(ids):
            return saved
    fresh = I.collect(e,train[common:] if saved else train)
    if saved:
        fresh["elapsed"] += saved["elapsed"][-1]
        fresh = {k:np.concatenate([saved[k],v]) for k,v in fresh.items()}
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez(stream,ids=ids,**fresh)
    path.with_suffix(".tmp").replace(path)
    return fresh


def weights_folder(e,out,key,train,signature,resume):
    """Reuse training only across decoding changes. Never reuse old predictions."""
    folder = out/("weights_"+key[0])
    folder.mkdir(exist_ok=True)
    if resume:
        # Same key as A.adapter_checkpoint, which also verifies both files.
        token = sha([N.F.fingerprint(),e.cfg.hash(),e.backend.model_key,T.DIGEST,train])
        marker = "adapter_"+token+".json"
        for path in sorted(out.glob("weights_*/"+marker)):
            run = json.loads(path.read_text())["run_id"]
            if Path(run).name!=run:
                raise ValueError("invalid adapter run")
            protocol = e.store.results/"runs"/run/"protocol.json"
            if not protocol.is_file():
                continue
            old = json.loads(protocol.read_text())
            current = json.loads((e.dir/"protocol.json").read_text())
            if old["split"]==signature and all(old.get(k)==v for k,v in current.items() if k!="version"):
                return path.parent
    return folder


def block(number,model,root,fold,pool,test,n,seed,out,key,resume):
    started = perf_counter()
    adapted = seed!=0
    e = B.make(number,model,root,f"f{fold}-n{n}-s{seed}",len(test),seed or 5901)
    train = pool[:n]
    signature = B.prepare(e,train,test,fold)
    adapter = None
    reused = False
    seconds = 0.
    if adapted and model!="mock":
        if n==64 and resume:
            adapter = old_adapter(e,fold,signature)
        reused = adapter is not None
        if not reused:
            folder = weights_folder(e,out,key,train,signature,resume)
            adapter,seconds = A.adapter_checkpoint(e,train,folder,resume)
            reused = (e.dir/"reused_adapter.json").is_file()
    bank = bank_for(e,train,out,key[0],fold,adapter,resume)
    start = perf_counter()
    gates,maps = I.train_maps(e,bank,n)
    shared = float(bank["elapsed"][-1]+perf_counter()-start)
    modes = I.ADAPTED if adapted else I.MODES
    names = [arm(m,adapted) for m in modes]
    costs = {tag:None if reused else seconds+(0. if tag in ("lora","baseline") else shared) for tag in names}
    e.finalize({tag:maps if tag not in ("baseline","lora") else {} for tag in names},costs)
    # Only for resuming the very same deterministic weights and maps.
    digest = file_sha(Path(adapter.path)/"adapter_model.safetensors") if adapter else None
    state = sha([key,signature,digest,[s.affine_id for s in maps.values()],
                 file_sha(e.dir/"logit.npz"),file_sha(e.dir/"center.npz")])
    checkpoint = out/("partial_"+state+".json")
    rows = json.loads(checkpoint.read_text()) if resume and checkpoint.exists() else []
    if len(rows)%len(modes) or len(rows)>len(test)*len(modes):
        raise ValueError("bad resume boundary")
    audited = set()
    for i,(k,m) in enumerate(test):
        if i<len(rows)//len(modes):
            existing = rows[i*len(modes):(i+1)*len(modes)]
            if [r["method"] for r in existing]!=names or any(A.identity(r)!=A.identity(k) for r in existing):
                raise ValueError("partial evaluation mismatch")
            continue
        p = e.backend.prompt(m,None,T.tools())
        cache = {}
        for mode,tag in zip(modes,names):
            result = I.reuse(mode,cache,e.backend.respond_id,e.backend.stop_prefix_ids) if model!="mock" else None
            shortcut = result is not None
            if result is None:
                result = I.predict(e,p,gates,maps,mode,adapter=adapter)
            if shortcut and (mode,result["selected"],result["stop"]) not in audited:
                actual = I.predict(e,p,gates,maps,mode,adapter=adapter)
                if any(actual[k]!=result[k] for k in ("predicted","selected","stop","center_stop")):
                    raise ValueError("shortcut changed greedy prediction or route")
                audited.add((mode,result["selected"],result["stop"]))
            cache[mode] = result
            rows.append(dict(**k,**result,model=model,train=n,fold=fold,seed=seed,
                       method=tag,ok=result["predicted"]==k["gold"],prompt_hash=p.key,
                       run_id=e.run_id,shortcut=shortcut,split=signature))
        if (i+1)%8==0:
            atomic(checkpoint,rows)
    e._save_json("predictions.json",rows)
    e._save_json("training.json",dict(train=n,split=signature,adapter_reused=reused,adapter_sha=digest,
        lora_s=None if reused else seconds,features_and_maps_s=shared,correct=int(bank["hits"].sum())))
    e._mark("transfer")
    e.report(conclusion=f"№{number} · {model} · train {n}, fold {fold}, seed {seed}.",
             next_step="Сравнить продолжение и остановку по диалогам в №71.")
    return dict(rows=rows,run_id=e.run_id,block_s=perf_counter()-started,adapter_reused=reused,features_s=shared,
                lora_s=None if reused else seconds,seed=seed,fold=fold,train=n,model=model)


def summary(df):
    rows = []
    for (model,n,method),d in df.groupby(["model","train","method"]):
        cont = d.gold!=T.STOP
        rows.append(dict(model=model,train=n,method=method,dialogs=d.dialog.nunique(),
            decisions=len(d.drop_duplicates(["dialog","turn","step"])),seeds=d.seed.nunique(),
            exact=d.ok.mean(),next_exact=d[cont].ok.mean(),stop_recall=d[~cont].ok.mean(),
            invalid=(d.predicted=="INVALID").mean(),stop_rate=(d.predicted==T.STOP).mean()))
    return pd.DataFrame(rows)


def run(number,*,root=None,model=None,source=None,sizes=B.SIZES,folds=B.FOLDS,seeds=B.SEEDS,resume=True):
    model = model or B.GRID[number]
    if not seeds or 0 in seeds or not set(sizes)<=set(B.SIZES):
        raise ValueError("unsupported grid")
    code = B.version()
    rev = B.revision(model)
    obs = C.data(root,source)
    out = Store(root).results/f"ijcai/{number}"
    out.mkdir(parents=True,exist_ok=True)
    records,log = [],[]
    for fold in folds:
        pool,test = C.split(obs,fold)
        for n in sizes:
            for seed in (0,*seeds):
                key = [code,number,model,rev,fold,n,seed,T.DIGEST,sha(pool[:n]),sha(test)]
                b = N.checkpoint(out,key,lambda:block(number,model,root,fold,pool,test,n,seed,out,key,resume),resume)
                records.extend(b["rows"])
                log.append({k:v for k,v in b.items() if k!="rows"})
                _csv(out/"progress.csv",log)
                _csv(out/"interim.csv",summary(pd.DataFrame(records)).to_dict("records"))
    df = pd.DataFrame(records)
    keys = ["train","fold","dialog","turn","step"]
    if df.duplicated(keys+["method","seed"]).any() or not df.groupby(keys).prompt_hash.nunique().eq(1).all():
        raise ValueError("mismatched decisions")
    if len(folds)==3 and len(df)!=266*len(sizes)*(len(I.MODES)+len(seeds)*len(I.ADAPTED)):
        raise ValueError("incomplete coverage")
    tab = summary(df)
    _csv(out/"predictions.csv",records)
    _csv(out/"summary.csv",tab.to_dict("records"))
    atomic(out/"complete.json",dict(version=code,sha=file_sha(out/"predictions.csv"),
           model=model,revision=rev,folds=folds,seeds=seeds,sizes=sizes,blocks=len(log)))
    return tab
