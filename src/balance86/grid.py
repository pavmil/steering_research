"""One observation of the raw decision and one allowed continuation per input."""
import json
from time import perf_counter
import numpy as np
import pandas as pd
from external78 import decision as Q
from stability82 import probes as P
from toolrouting import grid as G
from toolrouting.base import sha,file_sha,_csv
from .design import B,S,T,TT,CF,MODELS,SIZES,SEEDS,fit,scores,variants


def record(e,history,names,kind):
    be = e.backend
    if kind==TT:
        p = be.prompt(history,None,T.tools())
        raw,x,blocked = S.generate(e,p,read=True)
        go = S.generate(e,p,force=False)[0] if blocked else raw
        h = x[:-1]
    else:
        p = Q.prompt(be,history,names)
        raw,h,blocked = P.generate(e,p,names,capture=True)
        go = P.generate(e,p,names,mask=True)[0] if blocked else raw
    if go==T.STOP or not np.isfinite(h).all():
        raise ValueError("invalid continuation or residual")
    return dict(raw=raw,go=go,tokens=p.n_tokens,prompt_hash=p.key),np.asarray(h,dtype=np.float32)


def hidden(e,p):
    import torch
    be = e.backend
    ids = p.prepared.input_ids+be._prefix_ids()
    hook = S.tap(e,len(ids)-1)
    try:
        with torch.no_grad():
            be.model(input_ids=be._tensor(ids),logits_to_keep=1)
    finally:
        hook.detach()
    if hook.n_applied!=1 or hook.positions_source in (None,"counter") or not np.isfinite(hook.h).all():
        raise ValueError("invalid activation")
    return hook.h


def collect(e,out,plan,obs,cf,cal):
    cache = out/("cache_"+sha([plan,e.backend.model_key]))
    cache.mkdir(exist_ok=True)
    records,arrays,progress = {},{},[]
    groups = {TT:[(m,T.NAMES) for k,m in obs],CF:[(m,names) for _,m,names,_ in cf],"cal":cal}
    for domain,items in groups.items():
        vectors,rows = [],[]
        for i,(history,names) in enumerate(items):
            key = sha([domain,i,history,names])
            path = cache/f"{domain}_{i:04d}.npz"
            if not path.exists():
                t = perf_counter()
                if domain=="cal":
                    p = Q.prompt(e.backend,history,names)
                    row,h = dict(prompt_hash=p.key,tokens=p.n_tokens),hidden(e,p)
                else:
                    row,h = record(e,history,names,domain)
                row.update(key=key,seconds=perf_counter()-t)
                with path.with_suffix(".tmp").open("wb") as stream:
                    np.savez(stream,h=h,meta=json.dumps(row),digest=sha(h.tobytes()))
                path.with_suffix(".tmp").replace(path)
            with np.load(path,allow_pickle=False) as src:
                h,row = src["h"],json.loads(str(src["meta"]))
                if row["key"]!=key or str(src["digest"])!=sha(h.tobytes()):
                    raise ValueError(f"cache mismatch {path}")
            vectors.append(h)
            rows.append(row)
            progress.append(dict(domain=domain,step=i+1,total=len(items),seconds=row["seconds"]))
            if i%10==0 or i+1==len(items):
                _csv(out/"progress.csv",progress)
        arrays[domain] = np.stack(vectors)
        records[domain] = rows
    return arrays,records


def targets(obs,cf):
    tool = [dict(dialog=k["dialog"],stop=k["gold"]==T.STOP,
                 allowed=[] if k["gold"]==T.STOP else [k["gold"]]) for k,_ in obs]
    external = [dict(dialog=k["dialog"],stop=k["stop"],allowed=[g["name"] for g in gold])
                for k,_,_,gold in cf]
    return {TT:tool,CF:external}


def metric(stop,pred,correct):
    ok = np.where(pred,stop,correct)
    return dict(exact=float(ok.mean()),next_exact=float(ok[~stop].mean()),
                stop_recall=float(pred[stop].mean()),premature=float(pred[~stop].mean()))


def actual(y,actions):
    stop = np.array([r["stop"] for r in y])
    pred = np.array([a==T.STOP for a in actions])
    hit = np.array([a in r["allowed"] for a,r in zip(actions,y,strict=True)])
    return metric(stop,pred,hit)


def compare(model,plan,obs,cf,arrays,records):
    labels = targets(obs,cf)
    outcomes = {}
    for domain,target in labels.items():
        outcomes[domain] = (np.array([k["stop"] for k in target]),
             np.array([r["go"] in k["allowed"] for k,r in zip(target,records[domain],strict=True)]))
    rows,decisions = [],[]
    for fold,part in enumerate(plan["folds"]):
        for d in part["train"]:
            ids = d["ids"]
            info = {k:v for k,v in d.items() if k!="ids"}
            y = outcomes[TT][0][ids]
            for weighted in (False,True):
                start = perf_counter()
                head = fit(arrays[TT][ids],y,weighted)
                fit_s = perf_counter()-start
                for domain in (TT,CF):
                    index = part["test"] if domain==TT else list(range(len(cf)))
                    cal = arrays[TT][part["cal"]] if domain==TT else arrays["cal"]
                    # Only these unlabelled features enter threshold estimation.
                    offsets = variants(head,weighted,cal)
                    raw = scores(head,arrays[domain][index])
                    stop,go_hit = (v[index] for v in outcomes[domain])
                    for tag,offset in offsets.items():
                        pred = raw+offset>=0.
                        rows.append(dict(**info,model=model,domain=domain,method=tag,
                            count=len(index),fit_s=fit_s,offset=offset,
                            **metric(stop,pred,go_hit)))
                        decisions.append(np.packbits(pred))
    return pd.DataFrame(rows),np.stack([np.pad(x,(0,40-len(x))) for x in decisions])


def summarize(df):
    # For ToolTalk, held folds differ in size. Weight each decision equally.
    groups = ["model","domain","train","ratio","method"]
    scores = []
    for key,d in df.groupby(groups):
        scores.append(dict(zip(groups,key),runs=len(d),
            **{metric:np.average(d[metric],weights=d[w]) for metric,w in (
                ("exact","count"),("next_exact","go_n"),("stop_recall","stop_n"),("premature","go_n"))}))
    return pd.DataFrame(scores)


def experiment(e,plan,obs,cf,cal,out):
    arrays,records = collect(e,out,plan,obs,cf,cal)
    df,bits = compare(e.cfg.model.name,plan,obs,cf,arrays,records)
    labels = targets(obs,cf)
    nec = {fold:sum(labels[TT][i]["stop"] for i in part["test"])
           for fold,part in enumerate(plan["folds"])}
    df["stop_n"] = np.where(df.domain==TT,df.fold.map(nec),sum(k["stop"] for k in labels[CF]))
    df["go_n"] = df["count"]-df.stop_n
    df["row"] = np.arange(len(df))
    if len(df)!=2*8*sum(len(q["train"]) for q in plan["folds"]):
        raise ValueError("incomplete factorial grid")
    _csv(out/"grid.csv",df.to_dict("records"))
    with (out/"routing.tmp").open("wb") as stream:
        np.savez_compressed(stream,decisions=bits)
    (out/"routing.tmp").replace(out/"routing.npz")
    G.atomic(out/"paths.json",records)
    base = []
    for domain,target in labels.items():
        actions = [r["raw"] for r in records[domain]]
        base.append(dict(model=e.cfg.model.name,domain=domain,method="baseline",**actual(target,actions)))
    _csv(out/"baseline.csv",base)
    e._save_json("artifacts.json",{f:file_sha(out/f) for f in ("grid.csv","paths.json","routing.npz")})
    return summarize(df)
