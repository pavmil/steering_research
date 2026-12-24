"""63. Each cost/quality point starts a clean process on the same ToolTalk fold."""
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from steering_tool_feedback.ijcai_cost import Memory
from steering_tool_feedback.methods import TWO_STEP
from . import crossfit as C
from .crossfit import N, A, T, Store, _csv, sha, unit


def fit(e,train,routed):
    states,labels,correct = [],[],[]
    for k,m in train:
        p = e.backend.prompt(m,None,T.tools())
        states.append(e.hidden(p))
        labels.append(k["gold"])
        correct.append(T.predict(e,p,None)[0]==k["gold"])
    x,gold,ok = np.stack(states),np.asarray(labels),np.asarray(correct)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite train states")
    def affine(name,ix):
        delta = A.targets(x[ix],gold[ix],ok[ix])
        return e.save_map(name,N.IV.fit_affine(x[ix],delta,8,e.cfg.act.n_pcs,e.cfg.act.ridge,e.cfg.data.seed))
    spec = affine("full_single",np.arange(len(x)))
    if not routed:
        return spec,None,None
    stops = gold==T.STOP
    if not stops.any() or stops.all():
        raise ValueError("missing class")
    center = x.mean(axis=0,dtype=float)
    scale = x.std(axis=0,dtype=float)+1e-6
    z = unit((x-center)/scale)
    direction = unit(z[stops].mean(0))-unit(z[~stops].mean(0))
    np.savez(e.dir/"full_router.npz",center=center,scale=scale,direction=direction)
    def router(h):
        return bool(unit((h-center)/scale)@direction>=0.)
    return spec,router,affine("full_respond",np.flatnonzero(stops))


def worker(model,method,n,root,archive):
    pool,test = C.split(C.data(root,archive),0)
    train = pool[:n]
    e = C.experiment(63,model,root,f"{method}-{n}",len(test))
    with Memory("cpu") as load:
        split_hash = C.prepare(e,train,test,0)
    device = str(e.backend.device).split(":")[0] if model!="mock" else "cpu"
    spec = router = stop = adapter = None
    with Memory(device) as prep:
        if method=="lora":
            adapter,_ = A.fit_lora(e,train)
        if method.startswith("full"):
            spec,router,stop = fit(e,train,method.endswith("_Dstop"))
    e.finalize({method:{"affine":spec} if spec else {}},{method:prep.seconds if n else 0.})
    def predict(m):
        p = e.backend.prompt(m,None,T.tools())
        extra = 0
        if method=="explicit_state" and model!="mock":
            p,(_,extra,_) = e.backend._two_step(p,*TWO_STEP[method])
        active = stop if router and router(e.hidden(p)) else spec
        pred,tokens = T.predict(e,p,active)
        return pred,tokens+extra
    cases = []
    with Memory(device) as deploy:
        with (e.backend._adapter_ctx(adapter) if adapter else nullcontext()):
            predict(pool[0][1])
            deploy.sync()
            warm = perf_counter()-deploy.start
            for k,m in test:
                start = perf_counter()
                pred,tokens = predict(m)
                deploy.sync()
                cases.append(dict(**k,predicted=pred,ok=pred==k["gold"],tokens=tokens,
                                  latency_ms=(perf_counter()-start)*1000))
    d = pd.DataFrame(cases)
    go = d.gold!=T.STOP
    row = dict(model=model,method=method,train=n,fold=0,run_id=e.run_id,split_hash=split_hash,
        device=device,decisions=len(d),exact=d.ok.mean(),next_exact=d[go].ok.mean(),
        stop_recall=d[~go].ok.mean(),warm_s=warm,load_s=load.seconds,
        mean_ms=d.latency_ms.mean(),p50_ms=d.latency_ms.median(),p95_ms=d.latency_ms.quantile(.95),
        **prep.fields("prepare"),**deploy.fields("deploy"))
    if not n:
        row["prepare_s"] = 0.
    for count in (100,1000,10000):
        row[f"seconds_{count}"] = row["prepare_s"]+count*row["mean_ms"]/1000
    e._save_json("cost.json",dict(summary=row,cases=cases))
    e._mark("transfer")
    e.report(conclusion=f"№63 · {method}, n={n}, подготовка, RSS, память устройства, задержка.",
             next_step="Сопоставить стоимость и качество на одинаковых решениях.")
    return dict(row=row,cases=cases,run_id=e.run_id)


def isolated(out,key,args):
    path = out/("worker_"+sha(key)+".json")
    result = subprocess.run([sys.executable,"-m","steering_paper.cost_curve",
                             json.dumps(args),str(path)],capture_output=True,text=True)
    if result.returncode:
        raise RuntimeError(f"cost worker {args[:3]} exited {result.returncode} "+result.stderr[-3000:])
    return json.loads(path.read_text())


def budgets(df):
    # At each LoRA budget take the largest affordable nested training set,
    # never the row with the best accuracy on the evaluation fold.
    points = []
    for model,d in df.groupby("model"):
        for cost in ("prepare_s","seconds_100","seconds_1000","seconds_10000"):
            for _,ref in d[d.method=="lora"].iterrows():
                for method,group in d.groupby("method"):
                    eligible = group[group[cost]<=ref[cost]].sort_values("train")
                    entry = dict(model=model,metric=cost,budget_s=ref[cost],lora_train=ref["train"],
                                 lora_exact=ref.exact,method=method,affordable=not eligible.empty,
                                 train=None,seconds=None,exact=None,diff=None)
                    if not eligible.empty:
                        chosen = eligible.iloc[-1]
                        entry.update(train=chosen["train"],seconds=chosen[cost],exact=chosen.exact,
                                     diff=chosen.exact-ref.exact)
                    points.append(entry)
    return points


def run63(*,models=C.MODELS,root=None,source=None,sizes=(16,32,64),resume=True):
    store = Store(root)
    out = store.results/"ijcai/63"
    out.mkdir(parents=True,exist_ok=True)
    path = Path(source) if source else store.root/"data/cache/transfer/tooltalk.zip"
    rows,details = [],[]
    grid = [("baseline",0),("explicit_state",0)]
    grid += [(tag,n) for n in sizes for tag in ("full_single","full_single_Dstop","lora")]
    for model in models:
        for method,n in grid:
            key = [C.version(),63,model,method,n,T.DIGEST]
            args = [model,method,n,str(store.root),str(path)]
            def execute():
                return worker(*args) if model=="mock" else isolated(out,key,args)
            b = N.checkpoint(out,key,execute,resume)
            rows.append(b["row"])
            details.extend(dict(x,model=model,method=method,train=n) for x in b["cases"])
            _csv(out/"progress.csv",rows)
            _csv(out/"latency.csv",details)
    _csv(out/"summary.csv",rows)
    df = pd.DataFrame(rows)
    _csv(out/"budgets.csv",budgets(df))
    return df


if __name__=="__main__":
    block = worker(*json.loads(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(block,default=lambda v:v.item()))
