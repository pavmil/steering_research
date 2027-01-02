"""Fresh work per process, with identical train/eval decisions for each method pair."""
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import numpy as np
import pandas as pd
from steering_tool_feedback.ijcai_cost import Memory
from steering_tool_feedback.backends.base import ResolvedAdapter
from toolrouting import grid as G
from toolrouting.base import N,_csv
from .design import A,B,C,S,T,MODELS,SIZES,RATIOS,SEEDS,partition,sha,file_sha,fit,variants
from .grid import hidden


def jobs():
    # Original composition for all models, plus matched class-ratio arms on Granite.
    for model in MODELS.values():
        for ratio in ((0,*RATIOS) if model==B.GRANITE else (0,)):
            for n in SIZES:
                for method in ("binary_prior","lora"):
                    yield model,ratio,n,method
                if model==B.GRANITE and not ratio:
                    yield model,ratio,n,"weighted_prior_em"


def train_gate(e,train,cal,method):
    be = e.backend
    x = np.stack([hidden(e,be.prompt(m,None,T.tools())) for k,m in train])
    weighted = method.startswith("weighted")
    head = fit(x,[k["gold"]==T.STOP for k,m in train],weighted)
    if method.endswith("_em"):
        z = np.stack([hidden(e,be.prompt(m,None,T.tools())) for m in cal])
        offset = variants(head,weighted,z)[method]
    else:
        offset = -head["prior"]
    # S.generate's hidden-only head ignores the final margin slot.
    h = dict(mean=np.append(head["center"],0.),std=np.append(head["std"],1.),
             bias=head["bias"]+offset,coef=head["coef"])
    np.savez(e.dir/"dispatch.npz",**h)
    return ({"binary":h},"binary")


def worker(root,model,ratio,n,method):
    obs = C.data(root)
    part = partition(obs,0)
    d, = [v for v in part["train"] if v["train"]==n and v["ratio"]==ratio
          and v["draw"]==(SEEDS[0] if ratio else 0)]
    train = [obs[i] for i in d["ids"]]
    cal = [obs[i][1] for i in part["cal"]]
    test = [obs[i] for i in part["test"]]
    with Memory("cpu") as load:
        e = B.make(92,model,root,f"{method}-r{ratio}-n{n}",len(test))
        B.prepare(e,train,test,0)
    be = e.backend
    device = str(be.device).split(":")[0]
    adapter = gate = None
    with Memory(device) as prep:
        if method=="lora":
            adapter,_ = A.fit_lora(e,train)
        else:
            gate = train_gate(e,train,cal,method)
    e.finalize({method:{}},{method:prep.seconds})
    e._save_json("balance.json",dict(train=d,method=method,cal=part["cal"] if method.endswith("_em") else []))

    def predict(history):
        return S.generate(e,be.prompt(history,None,T.tools()),gate=gate)[0]

    cases = []
    with Memory(device) as deploy, be._adapter_ctx(adapter):
        predict(train[0][1])
        deploy.sync()
        warm = perf_counter()-deploy.start
        for k,m in test:
            t = perf_counter()
            action = predict(m)
            deploy.sync()
            cases.append(dict(**k,predicted=action,ok=action==k["gold"],ms=1000*(perf_counter()-t)))
    df = pd.DataFrame(cases)
    go = df.gold!=T.STOP
    row = dict(model=model,train=n,ratio=ratio,method=method,split=d["split"],run_id=e.run_id,
        fold=0,seed=5901,steps=len(df),exact=df.ok.mean(),next_exact=df[go].ok.mean(),
        stop_recall=df[~go].ok.mean(),premature=df[go].predicted.eq(T.STOP).mean(),
        load_s=load.seconds,warm_s=warm,device=device,mean_ms=df.ms.mean(),
        p50_ms=df.ms.median(),p95_ms=df.ms.quantile(.95),
        **prep.fields("prepare"),**deploy.fields("deploy"))
    for count in (100,1000,10000):
        row[f"seconds_{count}"] = row["prepare_s"]+count*row["mean_ms"]/1000
    if adapter is not None:
        row["weights"] = file_sha(Path(adapter.path)/"adapter_model.safetensors")
        row["adapter_config"] = file_sha(Path(adapter.path)/"adapter_config.json")
    e._save_json("measured.json",dict(row=row,cases=cases))
    e._mark("transfer")
    e.report(conclusion=f"№92 · {model}, {method}, n={n}, состав {ratio}, подготовка {prep.seconds:.1f} с.",
             next_step="Сопоставить парные затраты в №94.")
    return dict(row=row,run_id=e.run_id)


def measure(store,out,plan):
    rows = []
    for job in jobs():
        key = [sha(plan),job]
        def isolated():
            path = out/("worker_"+sha(key)+".json")
            proc = subprocess.run([sys.executable,"-m","balance86.cost",str(store.root),json.dumps(job),str(path)],
                                  capture_output=True,text=True)
            if proc.returncode:
                raise RuntimeError(f"№92 {job} "+proc.stderr[-3200:])
            return json.loads(path.read_text())
        result = N.checkpoint(out,key,isolated,True)
        rows.append(result["row"])
        _csv(out/"progress.csv",rows)
    return pd.DataFrame(rows)


if __name__=="__main__":
    root,args,out = sys.argv[1:]
    G.atomic(Path(out),worker(Path(root),*json.loads(args)))
