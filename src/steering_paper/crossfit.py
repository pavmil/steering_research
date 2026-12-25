"""Cross-fitted ToolTalk name prediction and paired selectivity, studies 59/60."""
from contextlib import nullcontext
from pathlib import Path
import json

import numpy as np
import pandas as pd

from steering_tool_feedback.store import Store, sha, file_sha
from steering_tool_feedback.search import _csv
from steering_tool_feedback.interventions import AffineMap
from steering_tool_feedback.backends.base import ResolvedAdapter
from steering_studies import next_round as N, talk_adapt as A, tooltalk as T
from steering_studies.relative import unit

MODELS = (N.F.MODEL,N.OTHER)
SEEDS = (5901,5902)
BOOKS = {59:"crossfit",60:"selectivity",61:"dialogues",62:"stop_transfer",63:"cost_curve"}
MAPS = ("full_single","full_A","full_single_Dstop","full_A_Dstop")
METHODS = ("baseline",*MAPS,"lora","lora_single","lora_A","lora_single_Dstop","lora_A_Dstop")


def version():
    return sha([N.F.fingerprint(),[(f.name,file_sha(f)) for f in sorted(Path(__file__).parent.glob("*.py"))]])


def experiment(n,model,root,tag,size,seed=5901,cls=N.Guard):
    cfg = N.config(40,220,seed,size,model)
    cfg.name = f"paper-{n}-{model.split('/')[-1]}-{tag}"
    cfg.notebook = f"notebooks/{n}_{BOOKS[n]}.ipynb"
    cfg.transfer.seed = 6201 if n==62 else 5901
    cfg.episode.enabled = n==62
    cfg.eval.methods = ["baseline","linmap"]
    cfg.notes = f"№{n}, {tag}. Разведка. Test закрыт."
    if n!=62:
        cfg.decision.mode = "generate"
        # Wider exponent range for both ToolTalk training and fresh cost runs.
        # Evaluation still uses the original model dtype.
        cfg.lora.train_dtype = "bfloat16"
        cfg.lora.seed = seed
        cfg.data.extra_train_pairs = 0
        cfg.eval.methods.append("lora")
        cfg.notes += " ToolTalk. Протокол и хеш разбиения в data.json."
    if model==N.OTHER:
        cfg.act.layers = [23]
    e = cls(cfg,root=root,verbose=False)
    e.store.cache_root = e.dir/"cache"
    e.episodes_by_tag,e.predictors,e.shifts = {},{},{}
    return e


def data(root=None,source=None):
    path = Path(source) if source else Store(root).root/"data/cache/transfer/tooltalk.zip"
    return T.dataset(path)


def split(obs,fold):
    if fold not in range(3):
        raise ValueError(fold)
    held = set()
    for difficulty,offset in (("easy",0),("hard",1)):
        dialogs = {k["dialog"] for k,_ in obs if k["group"]==difficulty}
        ordered = sorted(dialogs,key=lambda d:sha([5901,d]))
        held.update(ordered[(fold-offset)%3::3])
    test = [(k,m) for k,m in obs if k["dialog"] in held]
    eligible = [(k,m) for k,m in obs if k["dialog"] not in held and len(json.dumps(m[1:]))<=2400]
    train = sorted(eligible,key=lambda x:sha([5903,fold,A.identity(x[0])]))[:64]
    if len(held)!=26 or len(train)!=64 or {sha(m[:-1]) for _,m in train}&{sha(m[:-1]) for _,m in test}:
        raise ValueError("invalid or overlapping fold")
    return train,test


def prepare(e,train,test,fold):
    meta = dict(dataset="ToolTalk",revision=T.REV,digest=T.DIGEST,fold=fold,
                train=[A.identity(k) for k,_ in train],evaluation=[A.identity(k) for k,_ in test])
    e._save_json("data.json",dict(meta,data_hash=sha(meta)))
    e._caches()
    e.backend.prompt((train or test)[0][1],None,T.tools())
    e._write_manifest(backend=dict(e.backend.info(),dataset="ToolTalk",revision_data=T.REV))
    e._mark("data")
    return sha(meta)


def artifacts(e,maps):
    files = [e.dir/"full_router.npz"]
    table = {}
    for method in ("full_single","full_A","full_single_Dstop","full_A_Dstop"):
        spec,_,stop = maps[method]
        for name,obj in [(method.removesuffix("_Dstop"),spec),("respond",stop)]:
            if obj is None or name in table:
                continue
            path = e.dir/f"deploy_{name}.npz"
            m = e.affines_by_id[obj.affine_id]
            np.savez(path,U=m.U,P=m.P,a0=m.a0)
            files.append(path)
            table[name] = vars(obj)
    e._save_json("deploy.json",table)
    files.append(e.dir/"deploy.json")
    return {f.name:file_sha(f) for f in files}


def restore(e,block):
    parent = e.store.results/"runs"/block["run_id"]
    for fn,digest in block["files"].items():
        if not digest or file_sha(parent/fn)!=digest:
            raise ValueError("changed or missing crossfit artifact: "+fn)
    specs = {}
    for name,meta in json.loads((parent/"deploy.json").read_text()).items():
        with np.load(parent/f"deploy_{name}.npz") as f:
            spec = e.save_map(name,AffineMap(f["U"],f["P"],f["a0"],{}))
        if vars(spec)!=meta:
            raise ValueError("changed affine map")
        specs[name] = spec
    with np.load(parent/"full_router.npz") as f:
        center,scale,direction = (f[k] for k in ("center","scale","direction"))
    def router(h):
        return bool(unit((h-center)/scale)@direction>=0.)
    return specs,router


def adapter(e,train,out,resume):
    if e.cfg.model.name=="mock":
        return None,0.,None
    box = out/("weights_"+version())
    box.mkdir(exist_ok=True)
    spec,cost = A.adapter_checkpoint(e,train,box,resume)
    folder = Path(spec.path)
    saved = dict(origin=folder.parent.name,files={k:file_sha(folder/k) for k in
                ("adapter_model.safetensors","adapter_config.json")})
    return spec,cost,saved


def load_adapter(e,saved):
    if e.cfg.model.name=="mock":
        return None
    folder = e.store.results/"runs"/saved["origin"]/"talk_adapter"
    if any(not v or file_sha(folder/k)!=v for k,v in saved["files"].items()):
        raise ValueError("changed or missing adapter")
    return ResolvedAdapter("fold_lora",str(folder))


def block59(model,root,out,obs,fold,seed,base,resume):
    train,test = split(obs,fold)
    e = experiment(59,model,root,f"f{fold}-s{seed}",len(test),seed)
    signature = prepare(e,train,test,fold)
    if base is None:
        maps,times = A.fit_maps(e,train,False)
        files = artifacts(e,maps)
        maps = {k:maps[k] for k in MAPS}
        maps["baseline"] = (None,None,None)
    else:
        if signature!=base["split"] or model!=base["model"]:
            raise ValueError("seed block mismatch")
        saved,gate = restore(e,base)
        files,maps,times = {},{},base["costs"].copy()
        for name in MAPS:
            routed = name.endswith("_Dstop")
            maps[name] = (saved[name.removesuffix("_Dstop")],gate if routed else None,
                          saved["respond"] if routed else None)
    lora,times["lora"],saved = adapter(e,train,out,resume)
    times["baseline"] = 0.
    maps["lora"] = (None,None,None)
    for name in MAPS:
        combo = name.replace("full_","lora_")
        maps[combo] = maps[name]
        times[combo] = times["lora"]+times[name]
    if base is not None:
        maps = {k:v for k,v in maps.items() if k.startswith("lora")}
    e.finalize({name:{"affine":spec} if spec else {} for name,(spec,_,_) in maps.items()},times)
    rows = []
    for i,(k,m) in enumerate(test):
        for condition in ("actual","masked"):
            prefix = m if condition=="actual" else [*m[:-1],dict(m[-1],content="[result withheld]")]
            p = e.backend.prompt(prefix,None,T.tools())
            hidden = e.hidden(p) if condition=="actual" else None
            cache = {}
            for name,(spec,gate,stop) in maps.items():
                if condition=="masked" and name not in ("baseline","full_single","lora"):
                    continue
                route = gate is not None and gate(hidden)
                active = stop if route else spec
                trained = name.startswith("lora")
                key = (trained,active.affine_id if active else None,active.alpha if active else None)
                if key not in cache:
                    ctx = e.backend._adapter_ctx(lora) if trained and lora else nullcontext()
                    with ctx:
                        cache[key] = T.predict(e,p,active)[0]
                pred = cache[key]
                rows.append(dict(**k,fold=fold,seed=seed,model=model,method=name,run_id=e.run_id,
                      condition=condition,prompt_hash=p.key,predicted=pred,ok=pred==k["gold"],
                      routed=route,prepare_s=times[name]))
        if (i+1)%20==0:
            _csv(out/(e.cfg.name+"_progress.csv"),rows)
    e._save_json("predictions.json",rows)
    e._mark("transfer")
    e.report(conclusion=f"№59 · фолд {fold}, seed {seed}, {len(test)} решений.",
             next_step="Считать эффекты на тех же диалогах в №60.")
    return dict(model=model,fold=fold,seed=seed,rows=rows,run_id=e.run_id,
                files=files,adapter=saved,split=signature,costs=times)


def summary(df):
    rows = []
    for (model,seed,name,condition),d in df.groupby(["model","seed","method","condition"]):
        go = d.gold!=T.STOP
        rows.append(dict(model=model,seed=seed,method=name,condition=condition,n=len(d),
            dialogs=d.dialog.nunique(),exact=d.ok.mean(),next_exact=d[go].ok.mean(),
            stop_recall=d[~go].ok.mean(),invalid=(d.predicted=="INVALID").mean(),
            prepare_s=d.groupby("fold").prepare_s.first().mean()))
    return rows


def run59(*,models=MODELS,root=None,source=None,resume=True,folds=(0,1,2),seeds=SEEDS):
    obs = data(root,source)
    out = Store(root).results/"ijcai/59"
    out.mkdir(parents=True,exist_ok=True)
    rows,index = [],[]
    code = version()
    for model in models:
        for fold in folds:
            base = None
            for seed in seeds:
                key = [code,59,model,fold,seed,seeds[0],T.DIGEST]
                b = N.checkpoint(out,key,lambda:block59(model,root,out,obs,fold,seed,base,resume),resume)
                if base is None:
                    base = b
                else:
                    # Steering and baseline have no LoRA seed. Reuse paired predictions.
                    rows.extend(dict(r,seed=seed) for r in base["rows"] if not r["method"].startswith("lora"))
                rows.extend(b["rows"])
                index.append({k:v for k,v in b.items() if k!="rows"})
                _csv(out/"progress.csv",rows)
    df = pd.DataFrame(rows)
    if set(df.method)!=set(METHODS):
        raise ValueError("incomplete study")
    for _,q in df.groupby(["model","seed","method","condition"]):
        if q.duplicated(["dialog","turn","step"]).any() or (len(folds)==3 and len(q)!=266):
            raise ValueError("missing or repeated out-of-fold predictions")
    stats = summary(df)
    _csv(out/"predictions.csv",rows)
    _csv(out/"summary.csv",stats)
    path = out/"artifacts.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(dict(version=code,predictions_sha=file_sha(out/"predictions.csv"),blocks=index)))
    temp.replace(path)
    return pd.DataFrame(stats)


def previous(root):
    folder = Store(root).results/"ijcai/59"
    path = folder/"artifacts.json"
    if not path.exists():
        raise ValueError("Сначала выполните №59")
    doc = json.loads(path.read_text())
    if doc["version"]!=version() or doc["predictions_sha"]!=file_sha(folder/"predictions.csv"):
        raise ValueError("Изменились код или результаты, повторите №59")
    return doc["blocks"],pd.read_csv(folder/"predictions.csv",keep_default_na=False)


def paired_effects(df):
    # Average the paired difference over seeds inside each decision before
    # resampling whole dialogs. A second seed is not another evaluation case.
    records = []
    for (model,condition),part in df.groupby(["model","condition"]):
        keys = ["dialog","turn","step","seed","gold"]
        if not part.groupby(keys).prompt_hash.nunique().eq(1).all():
            raise ValueError("unmatched prompts")
        wide = part.pivot(index=keys,columns="method",values="ok").astype(float)
        if wide.isna().any().any():
            raise ValueError("missing matched decision")
        for focus in ("all","next","stop"):
            stop = wide.index.get_level_values("gold")==T.STOP
            q = wide if focus=="all" else wide[stop if focus=="stop" else ~stop]
            for ref in ("baseline","lora"):
                for method in q.columns:
                    if method in (ref,"baseline"):
                        continue
                    d = (q[method]-q[ref]).groupby(level=["dialog","turn","step"]).mean()
                    by = d.groupby(level="dialog").agg(["sum","size"])
                    rng = np.random.default_rng(6001)
                    ix = rng.integers(len(by),size=(5000,len(by)))
                    lo,hi = np.quantile(by["sum"].values[ix].sum(1)/by["size"].values[ix].sum(1),[.025,.975])
                    correct = q[ref]==1
                    errors = ~correct
                    records.append(dict(model=model,condition=condition,focus=focus,ref=ref,method=method,
                        decisions=len(d),dialogs=len(by),diff=d.mean(),low=lo,high=hi,
                        fixed_rate=q.loc[errors,method].mean(),broken_rate=1-q.loc[correct,method].mean(),
                        fixed_mean=(q[method]-q[ref]).clip(lower=0).groupby(level="seed").sum().mean(),
                        broken_mean=(q[ref]-q[method]).clip(lower=0).groupby(level="seed").sum().mean()))
    return records


def run60(*,root=None):
    blocks,df = previous(root)
    folder = Store(root).results/"ijcai/60"
    folder.mkdir(parents=True,exist_ok=True)
    records = paired_effects(df)
    _csv(folder/"comparisons.csv",records)
    masked = df[df.condition=="masked"]
    keys = ["model","method","dialog","turn","step","seed","gold"]
    pairs = masked.merge(df[df.condition=="actual"],on=keys,validate="one_to_one",
                         suffixes=("_masked","_actual"))
    if len(pairs)!=len(masked):
        raise ValueError("unmatched masking control")
    effects = []
    for (model,method),part in pairs.groupby(["model","method"]):
        for focus in ("all","next","stop"):
            stop = part.gold==T.STOP
            q = part if focus=="all" else part[stop if focus=="stop" else ~stop]
            effects.append(dict(model=model,method=method,focus=focus,
                decisions=len(q.drop_duplicates(["dialog","turn","step"])),dialogs=q.dialog.nunique(),
                actual=q.ok_actual.mean(),masked=q.ok_masked.mean(),
                diff=q.ok_actual.mean()-q.ok_masked.mean(),
                changed=(q.predicted_actual!=q.predicted_masked).mean()))
    _csv(folder/"masking.csv",effects)
    results = []
    for model,d in df.groupby("model"):
        e = experiment(60,model,root,"offline",len(d))
        sources = [b["run_id"] for b in blocks if b["model"]==model]
        e._save_json("data.json",dict(source=sources,data_hash=sha(sources)))
        e._mark("data")
        tab = [v for v in records if v["model"]==model]
        e._save_json("comparisons.json",tab)
        e._mark("transfer")
        e.report(conclusion="№60 · исправления и порча относительно базы и LoRA, интервалы по диалогам.",
                 next_step="Сверить выбор имени с успехом диалогов в №61.")
        for (f,s,method),part in d[d.condition=="actual"].groupby(["fold","seed","method"]):
            go = part.gold!=T.STOP
            results.append(dict(model=model,fold=f,seed=s,method=method,n=len(part),
                exact=part.ok.mean(),next_exact=part[go].ok.mean(),stop_recall=part[~go].ok.mean()))
    _csv(folder/"summary.csv",results)
    return pd.DataFrame(results),pd.DataFrame(records)
