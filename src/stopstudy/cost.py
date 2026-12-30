"""One method per fresh process. No shared paths or adapters."""
import sys
from pathlib import Path
from time import perf_counter

import pandas as pd
from steering_tool_feedback.ijcai_cost import Memory
from toolrouting import grid as G
from toolrouting.base import A, C, T
from . import B, finish, generate, learn, version


def worker(root,method,n):
    pool,test = C.split(C.data(root),0)
    train = pool[:n]
    with Memory("cpu") as load:
        e = B.make(75,B.Q35,root,f"{method}-{n}",len(test))
        split = B.prepare(e,train,test,0) if n else C.prepare(e,train,test,0)
    be = e.backend
    device = str(be.device).split(":")[0]
    adapter = gate = None
    with Memory(device) as prep:
        if method=="lora":
            adapter,_ = A.fit_lora(e,train)
        elif n:
            gate = (learn(e,train,[n],[method])[n],method)
    e.finalize({method:{}},{method:prep.seconds if n else 0.})
    e._save_json("study.json",dict(version=version(),split=split,method=method,train=n))

    def predict(m):
        return generate(e,be.prompt(m,None,T.tools()),gate=gate)[0]

    cases = []
    with Memory(device) as deploy, be._adapter_ctx(adapter):
        predict(pool[0][1])
        deploy.sync()
        warm = perf_counter()-deploy.start
        for k,m in test:
            start = perf_counter()
            pred = predict(m)
            deploy.sync()
            cases.append(dict(**k,method=method,train=n,predicted=pred,ok=pred==k["gold"],
                              latency_ms=1000*(perf_counter()-start)))
    d = pd.DataFrame(cases)
    go = d.gold!=T.STOP
    row = dict(model=B.Q35,method=method,train=n,fold=0,run_id=e.run_id,device=device,
               decisions=len(d),exact=d.ok.mean(),next_exact=d[go].ok.mean(),
               stop_recall=d[~go].ok.mean(),warm_s=warm,load_s=load.seconds,
               mean_ms=d.latency_ms.mean(),p50_ms=d.latency_ms.median(),p95_ms=d.latency_ms.quantile(.95),
               **prep.fields("prepare"),**deploy.fields("deploy"))
    if not n:
        row["prepare_s"] = 0.
    for count in (100,1000,10000):
        row[f"seconds_{count}"] = row["prepare_s"]+count*row["mean_ms"]/1000
    e._save_json("cost.json",dict(row=row,cases=cases))
    finish(e,75,f"{method}, n={n}, подготовка {row['prepare_s']:.1f} с")
    return dict(row=row,cases=cases,run_id=e.run_id)


if __name__=="__main__":
    root,method,n,path = sys.argv[1:]
    G.atomic(Path(path),worker(Path(root),method,int(n)))
