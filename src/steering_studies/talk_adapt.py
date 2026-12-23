"""57/58. ToolTalk reference next-name adaptation. No real API calls."""
from contextlib import nullcontext
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from steering_tool_feedback import interventions as IV
from steering_tool_feedback.backends.base import ResolvedAdapter
from steering_tool_feedback.search import _csv
from steering_tool_feedback.store import sha, Store, file_sha
from . import next_round as N, tooltalk as T
from .relative import unit
from .sampling import average


def identity(k):
    return k["dialog"],k["turn"],k["step"]


def split(obs,n):
    if n not in (57,58):
        raise ValueError(n)
    if n==57:
        held = set()
        for level,count in (("hard",16),("easy",8)):
            dialogs = {k["dialog"] for k,_ in obs if k["group"]==level}
            held.update(sorted(dialogs,key=lambda d:sha([5701,d]))[:count])
    else:
        held = {k["dialog"] for k,m in obs if "Reminder" in m[-1]["name"]}
    # A deterministic character cap for training only, shared across tokenizers.
    train = [(k,m) for k,m in obs if k["dialog"] not in held and len(json.dumps(m[1:]))<=2400]
    train = sorted(train,key=lambda x:sha([5702,identity(x[0])]))[:64]
    evaluation = [(k,m) for k,m in obs if k["dialog"] in held]
    if len(train)!=64 or not evaluation or {k["dialog"] for k,_ in train}&held:
        raise ValueError("invalid dialog split")
    if n==58 and any("Reminder" in (k["gold"]+m[-1]["name"]) for k,m in train):
        raise ValueError("held-out family in training")
    if {sha(m[:-1]) for _,m in train}&{sha(m[:-1]) for _,m in evaluation}:
        raise ValueError("repeated history")
    return train,evaluation


def train_example(be,p,gold):
    head = be._prefix_ids()
    fmt = be.action_format
    # Use the first closing punctuation token from the canonical JSON continuation.
    ids = be._ids(fmt.prefix+gold+'", "arguments": {}}')
    if ids[:len(head)]!=head:
        raise ValueError("unstable prompt boundary")
    out = []
    for token in ids[len(head):]:
        out.append(token)
        text = be.tok.decode(out)
        if '"' in text:
            if text.partition('"')[0]!=gold:
                raise ValueError("invalid name tokenization")
            return p.prepared.input_ids+head,out
    raise ValueError("missing name terminator")


def fit_lora(e,train):
    start = perf_counter()
    if e.cfg.model.name=="mock":
        e._save_json("adapter_info.json",dict(mock=True,n_examples=len(train)))
        return None,0.
    be = e.backend
    examples = [train_example(be,be.prompt(m,None,T.tools()),k["gold"]) for k,m in train]
    path = str(e.dir/"talk_adapter")
    spec, = e.cfg.lora.grid
    # Recompute intermediate activations in backward to bound MPS memory on long histories.
    old_cache = be.model.config.use_cache
    be.model.config.use_cache = False
    try:
        be.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        report = be.train_adapter(examples,e.cfg.lora,spec["lr"],spec["epochs"],path)
    finally:
        be.model.gradient_checkpointing_disable()
        be.model.config.use_cache = old_cache
    report["gradient_checkpointing"] = True
    if not np.isfinite(report["epoch_losses"]).all():
        raise ValueError("nonfinite LoRA training loss")
    e._save_json("adapter_info.json",report)
    return ResolvedAdapter("talk"+str(e.cfg.transfer.seed),path),perf_counter()-start


def targets(x,gold,ok):
    d = np.zeros_like(x)
    for name in sorted(set(gold)):
        ids = gold==name
        hit = ids & ok
        center = x[hit if hit.any() else ids].mean(0)
        d[ids & ~ok] = center-x[ids & ~ok]
    return d


def fit_maps(e,train,small):
    start = perf_counter()
    if small:
        texts = [json.dumps(m[1:],sort_keys=True) for _,m in train]
        tf = TfidfVectorizer(analyzer="char",ngram_range=(3,4)).fit_transform(texts)
        train = [train[i] for i in N.diverse(1.-cosine_similarity(tf),32)]
    states,labels,correct,keys = [],[],[],[]
    for k,m in train:
        p = e.backend.prompt(m,None,T.tools())
        states.append(e.hidden(p))
        labels.append(k["gold"])
        correct.append(T.predict(e,p,None)[0]==k["gold"])
        keys.append(identity(k))
    x,gold,ok = np.stack(states),np.asarray(labels),np.asarray(correct)
    stop = gold==T.STOP
    if not stop.any() or stop.all() or not np.isfinite(x).all():
        raise ValueError("missing class or nonfinite activation")
    center = x.mean(axis=0,dtype=float)
    scale = x.std(axis=0,dtype=float)+1e-6
    z = unit((x-center)/scale)
    direction = unit(z[stop].mean(0))-unit(z[~stop].mean(0))
    mode = "cheap" if small else "full"
    np.savez(e.dir/f"{mode}_router.npz",center=center,scale=scale,direction=direction)
    def predict_stop(h):
        return bool(unit((h-center)/scale)@direction>=0.)
    dist = 1.-np.clip(z@z.T,-1,1)
    elapsed = perf_counter()-start
    def fit(ix):
        return IV.fit_affine(x[ix],targets(x[ix],gold[ix],ok[ix]),8,
                             e.cfg.act.n_pcs,e.cfg.act.ridge,e.cfg.data.seed)
    start = perf_counter()
    stop_spec = e.save_map(mode+"_respond",fit(np.flatnonzero(stop)))
    stop_seconds = perf_counter()-start
    variants,costs,subsets = {},{},{}
    for arm in N.ARMS:
        start = perf_counter()
        if arm=="single":
            bags = [np.arange(len(x))]
        else:
            bags = []
            for j in range(5 if "A" in arm else 1):
                # Held-out fifth is redundant in direction space. For B/AB prefer base errors.
                rng = np.random.default_rng([5703,j,len(x)])
                priority = rng.random(len(x))*.05+(~ok)*float("B" in arm)*2.1
                nearest = np.ones(len(x))
                ids = []
                for _ in range(4*len(x)//5):
                    score = nearest+priority
                    score[ids] = -np.inf
                    i = int(score.argmax())
                    ids.append(i)
                    nearest = np.minimum(nearest,dist[i])
                bags.append(np.array(ids))
        am = average([fit(ix) for ix in bags],rank=8) if len(bags)>1 else fit(bags[0])
        tag = mode+"_"+arm
        subsets[tag] = [[keys[i] for i in ix] for ix in bags]
        spec = e.save_map(tag,am)
        costs[tag] = elapsed+perf_counter()-start
        costs[tag+"_Dstop"] = costs[tag]+stop_seconds
        variants[tag] = (spec,None,None)
        variants[tag+"_Dstop"] = (spec,predict_stop,stop_spec)
    e._save_json(mode+"_membership.json",dict(pool=keys,bags=subsets,correct=correct,stop_n=int(stop.sum())))
    return variants,costs


def adapter_checkpoint(e,train,out,resume):
    if e.cfg.model.name=="mock":
        return fit_lora(e,train)
    key = sha([N.F.fingerprint(),e.cfg.hash(),e.backend.model_key,T.DIGEST,train])
    marker = out/("adapter_"+key+".json")
    if resume and marker.exists():
        saved = json.loads(marker.read_text())
        folder = e.store.results/"runs"/saved["run_id"]
        path = folder/"talk_adapter"
        if (folder.parent.resolve()!=(e.store.results/"runs").resolve() or
                any(file_sha(path/f)!=saved[f] for f in ("adapter_config.json","adapter_model.safetensors"))):
            raise ValueError("adapter checkpoint changed")
        e._save_json("adapter_info.json",json.loads((folder/"adapter_info.json").read_text()))
        e._save_json("reused_adapter.json",saved)
        return ResolvedAdapter("talk"+str(e.cfg.transfer.seed),str(path)),saved["prepare_s"]
    adapter,elapsed = fit_lora(e,train)
    info = {"run_id":e.run_id,"prepare_s":elapsed}
    for f in ("adapter_config.json","adapter_model.safetensors"):
        info[f] = file_sha(Path(adapter.path)/f)
        if not info[f]:
            raise RuntimeError("incomplete adapter")
    tmp = marker.with_suffix(".tmp")
    tmp.write_text(json.dumps(info))
    tmp.replace(marker)
    return adapter,elapsed


def one(n,model,root,train,evaluation,out,resume):
    e = N.create(n,n*100+1,model,len(evaluation),root)
    e.store.cache_root = e.dir/"cache"
    be = e.backend
    e._caches()
    be.prompt(train[0][1],None,T.tools())
    e._write_manifest(backend=dict(be.info(),dataset="ToolTalk",revision_data=T.REV))
    partition = dict(source=T.REV,digest=T.DIGEST,protocol=n,train=[identity(k) for k,_ in train],
                     evaluation=[identity(k) for k,_ in evaluation],schema=T.tools(),prompt=T.SYSTEM)
    e._save_json("external_split.json",partition)
    e._save_json("data.json",dict(data_hash=sha(partition),dataset="ToolTalk",
                                  train=len(train),evaluation=len(evaluation)))
    e._mark("data")
    variants = {"baseline":(None,None,None)}
    costs = {"baseline":0.}
    for small in (False,True):
        group,times = fit_maps(e,train,small)
        variants.update(group)
        costs.update(times)
    adapter,costs["lora"] = adapter_checkpoint(e,train,out,resume)
    variants["lora"] = (None,None,None)
    variants["lora_A"] = variants["full_A"]
    costs["lora_A"] = costs["lora"]+costs["full_A"]
    specs = {tag:{k:v for k,v in (("affine",a),("stop",stop)) if v is not None}
             for tag,(a,router,stop) in variants.items()}
    e.finalize(specs,costs)
    rows = []
    for i,(k,m) in enumerate(evaluation):
        for condition in ("actual","masked"):
            prefix = m if condition=="actual" else [*m[:-1],dict(m[-1],content="[result withheld]")]
            p = be.prompt(prefix,None,T.tools())
            hidden = e.hidden(p)
            cache = {}
            for tag,(spec,router,stop) in variants.items():
                if condition=="masked" and tag not in ("baseline","full_A","full_AB_Dstop","lora"):
                    continue
                route = router is not None and router(hidden)
                active = stop if route else spec
                lora = tag.startswith("lora")
                key = (lora,active.affine_id if active else None)
                if key not in cache:
                    ctx = be._adapter_ctx(adapter) if lora and adapter else nullcontext()
                    with ctx:
                        cache[key] = T.predict(e,p,active)[0]
                guess = cache[key]
                rows.append(dict(**k,run_id=e.run_id,model=model,method=tag,condition=condition,
                    prompt_hash=p.key,predicted=guess,ok=guess==k["gold"],routed=route,
                    prepare_s=costs[tag],pool=0 if tag=="baseline" else 32 if tag.startswith("cheap") else 64,
                    reminder="Reminder" in m[-1]["name"] or "Reminder" in k["gold"]))
        if (i+1)%10==0:
            _csv(out/(model.split("/")[-1]+"_progress.csv"),rows)
    e._save_json("predictions.json",rows)
    e._mark("transfer")
    e.report(conclusion=f"№{n} · ToolTalk, адаптация на 64 префиксах, {len(evaluation)} для оценки.",
             next_step="Сравнить с LoRA, отдельно проверить продолжение и завершение.")
    return dict(rows=rows,run_id=e.run_id)


def tables(rows):
    df = pd.DataFrame(rows)
    stats,contrasts = [],[]
    for (model,condition),part in df.groupby(["model","condition"]):
        for group,sub in (("all",part),("reminder",part[part.reminder])):
            if sub.empty:
                continue
            x = sub.pivot(index=["dialog","turn","step"],columns="method",values="ok").astype(float)
            if x.isna().any().any():
                raise ValueError("missing prediction")
            for method,y in sub.groupby("method"):
                go = y.gold!=T.STOP
                meta = dict(model=model,condition=condition,group=group,method=method)
                stats.append(dict(**meta,exact=y.ok.mean(),n=len(y),dialogs=y.dialog.nunique(),
                    next_n=int(go.sum()),next_exact=y[go].ok.mean(),stop_recall=y[~go].ok.mean(),
                    invalid=(y.predicted=="INVALID").mean(),always_respond=(~go).mean(),
                    routed=y.routed.sum(),prepare_s=y.prepare_s.iloc[0],pool=y.pool.iloc[0]))
                refs = ["baseline","lora"]
                if method.endswith("_Dstop"):
                    refs.append(method.removesuffix("_Dstop"))
                if method.startswith("cheap"):
                    refs.append(method.replace("cheap","full"))
                for ref in refs:
                    if ref==method or ref not in x:
                        continue
                    d = x[method]-x[ref]
                    by = d.groupby(level="dialog").agg(["sum","size"])
                    sample = np.random.default_rng(5704).integers(len(by),size=(5000,len(by)))
                    bs = by["sum"].values[sample].sum(1)/by["size"].values[sample].sum(1)
                    low,high = np.quantile(bs,[.025,.975])
                    contrasts.append(dict(**meta,ref=ref,diff=d.mean(),low=low,high=high,
                                          fixed=int((d>0).sum()),broken=int((d<0).sum())))
    return stats,contrasts


def run(n,*,models=(N.F.MODEL,N.OTHER),root=None,source=None,resume=True):
    store = Store(root)
    out = store.results/f"ijcai/{n}"
    out.mkdir(parents=True,exist_ok=True)
    records = T.dataset(Path(source) if source else store.root/"data/cache/transfer/tooltalk.zip")
    train,evaluation = split(records,n)
    rows = []
    for model in models:
        key = [N.F.fingerprint(),n,model,T.DIGEST,sha([train,evaluation])]
        b = N.checkpoint(out,key,lambda:one(n,model,root,train,evaluation,out,resume),resume)
        rows.extend(b["rows"])
        _csv(out/"predictions.csv",rows)
        stats,contrasts = tables(rows)
        _csv(out/"summary.csv",stats)
        _csv(out/"comparisons.csv",contrasts)
    return pd.DataFrame(stats),pd.DataFrame(contrasts)
