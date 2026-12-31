"""82–85. Granite selection stability and controlled premature stopping diagnostics."""
import gc
from time import perf_counter
import numpy as np
import pandas as pd
from steering_tool_feedback.backends.base import ResolvedAdapter
from toolrouting import grid as G
from toolrouting.base import Store,N,sha,file_sha,_csv
from . import source,probes,report
from .source import B,MODEL,BOOKS,FOLDS,SEEDS,SIZES,read


def save(out,name,df):
    _csv(out/(name+".csv"),df.to_dict("records"))


def begin(store,n,plan,count):
    cfg = N.config(40,220,5901,count,MODEL)
    cfg.name = f"granite-{n}-stability"
    cfg.notebook = f"notebooks/{n}_{BOOKS[n]}.ipynb"
    cfg.act.layers = [B.EXTRA[MODEL][1]]
    cfg.model.action_prefix = '{"name": "'
    cfg.model.action_suffix = '", "arguments": {}}'
    cfg.model.enable_thinking = False
    cfg.decision.mode = "generate"
    cfg.episode.enabled = False
    cfg.eval.methods = ["baseline","linmap","lora"]
    cfg.notes = f"№{n}. ComplexFuncBench, Granite. Разведка. Методы и источники в stability.json."
    e = N.Guard(cfg,root=store.root,verbose=False)
    e.store.cache_root = e.dir/"cache"
    e._save_json("stability.json",plan)
    e._save_json("data.json",dict(dataset="ComplexFuncBench",train="ToolTalk",
        decisions=count,data_hash=sha(plan),source=plan["sources"]["design"]))
    e._mark("data")
    tags = ("lora",) if n==84 else ("baseline","binary","binary_prior","resample")
    if n in (82,85):
        tags = ("baseline","binary","binary_prior","resample","lora")
    e.finalize({tag:{} for tag in tags},{tag:None for tag in tags})
    return e


def finish(e,n,plan,out,summary):
    save(out,"summary",summary)
    e._save_json("summary.json",summary.to_dict("records"))
    e._mark("transfer")
    e.report(conclusion=f"№{n} · Granite, ComplexFuncBench. 16/32/64. Разведка. См. results/ijcai/{n}.",
             next_step="Сопоставить парные интервалы, пропуски остановок и ранние завершения.")
    files = {f.name:file_sha(f) for f in out.glob("*.csv") if f.name!="progress.csv"}
    G.atomic(out/"complete.json",dict(plan=sha(plan),run_id=e.run_id,files=files))
    return summary


def reference(original):
    return original[report.ITEM+["prompt_hash"]].drop_duplicates()


def run_grid(e,number,store,out,plan,batch,original):
    src = plan["sources"]
    priors = {(r["fold"],r["train"]):float(np.log(r["stops"]/(r["train"]-r["stops"])))
              for r in src["design"]}
    raw = probes.observations(store.root)
    heads = {}
    if number==83:
        heads,composition = source.fit(store.results,src)
        _csv(out/"draws.csv",composition)
        arms = [None]
    else:
        arms = [(f,s,n) for f in FOLDS for s in SEEDS for n in (32,64,16)]
    state = sha(plan)
    rows,progress = [],[]
    for arm in arms:
        folder = out/("base" if arm is None else "%d-%d-%d"%arm)
        folder.mkdir(exist_ok=True)
        loaded = False
        for i,case in enumerate(batch):
            key = sha([state,arm,i,case[0]])
            path = folder/f"{i:04d}-{key}.json"
            if not path.exists():
                if not loaded:
                    e._backend = None
                    gc.collect()
                    e._backend = B.load_extra(store.root,e.cfg.model)
                    e._caches()
                    e._write_manifest(backend=dict(e.backend.info(),dataset="ComplexFuncBench",
                                                   revision_data=source.D.REV))
                    loaded = True
                    adapter = None
                    if arm is not None:
                        adapter = ResolvedAdapter("granite",str(store.results/src["adapters"]["%d-%d-%d"%arm]))
                t = perf_counter()
                with e.backend._adapter_ctx(adapter):
                    result = probes.step(e,case,raw,arm,heads,priors)
                G.atomic(path,dict(key=key,digest=sha(result),rows=result,elapsed=perf_counter()-t))
            saved = read(path)
            if saved["key"]!=key or saved["digest"]!=sha(saved["rows"]):
                raise ValueError(f"invalid checkpoint {path}")
            rows.extend(saved["rows"])
            progress.append(dict(arm=folder.name,step=i+1,total=len(batch),elapsed_s=saved["elapsed"]))
            if i%10==0 or i+1==len(batch):
                _csv(out/"progress.csv",progress)
    df = pd.DataFrame(rows)
    report.check(df,reference(original),number)
    save(out,"predictions",df)
    audit = report.audit(df,original)
    save(out,"audit",audit)
    e._save_json("replay.json",dict(checked=len(audit),changed=int(audit.changed.sum())))
    if audit.changed.any():
        e.flags.append(f"Изменились {int(audit.changed.sum())} решений относительно №80. См. audit.csv.")
    save(out,"conditions",report.summary(df,report.CONFIG+["condition"]))
    return report.aggregate(df)


def synthesize(base,out,original):
    parts = []
    for n in (83,84):
        part = pd.read_csv(base/str(n)/"predictions.csv",keep_default_na=False)
        report.check(part,reference(original),n)
        parts.append(part)
    df = pd.concat(parts,ignore_index=True)
    if not df.groupby(["condition","dialog","step"]).prompt_hash.nunique().eq(1).all():
        raise ValueError("inconsistent diagnostic inputs")
    audit = report.audit(df,original)
    save(out,"replay",audit.groupby(["method","train"],as_index=False).agg(
        decisions=("changed","size"),changed=("changed","sum")))
    pairs,runs = report.comparisons(df)
    save(out,"paired",pairs)
    save(out,"per_run",runs)
    save(out,"interventions",report.interventions(df))
    actual = df[df.condition=="actual"]
    scores = report.summary(actual,report.CONFIG)
    draws = pd.read_csv(base/"83/draws.csv").rename(columns={"draw":"seed"})
    results = scores[scores.method=="resample"].merge(draws,on=["seed","train"],validate="1:1")
    results["train_stop_rate"] = results.stops/results.train
    save(out,"resamples",results)
    spread = []
    for n,d in results.groupby("train"):
        spread.append(dict(train=n,draws=len(d),mean=d.exact.mean(),sd=d.exact.std(),
            worst=d.exact.min(),best=d.exact.max(),early_mean=d.premature.mean(),
            train_stop_early_corr=(d.train_stop_rate.corr(d.premature)
                if min(d.train_stop_rate.nunique(),d.premature.nunique())>1 else None)))
    _csv(out/"spread.csv",spread)
    main = actual[actual.method!="resample"]
    save(out,"variation",report.variation(scores))
    save(out,"tradeoffs",report.tradeoffs(main))
    save(out,"breakdown",report.summary(main,report.CONFIG+["domain","clipped","parallel"]))
    save(out,"stages",report.summary(main,report.CONFIG+["step"]))
    return report.aggregate(df)


def run(n,root=None):
    if n not in BOOKS:
        raise ValueError(n)
    store = Store(root)
    base = store.results/"ijcai"
    plan,batch,original = source.build(store)
    out = base/str(n)
    out.mkdir(exist_ok=True,parents=True)
    for k in {82:(),83:(82,),84:(82,),85:(82,83,84)}[n]:
        source.E.verify(base/str(k),plan)
    if (out/"complete.json").exists():
        source.E.verify(out,plan)
        return pd.read_csv(out/"summary.csv")
    e = begin(store,n,plan,len(batch))
    if n==82:
        _,composition = source.fit(store.results,plan["sources"])
        _csv(out/"draws.csv",composition)
        save(out,"original",report.summary(original,["method","train","domain","parallel","clipped"]))
        df = pd.DataFrame(plan["sources"]["design"])
    elif n in (83,84):
        df = run_grid(e,n,store,out,plan,batch,original)
    else:
        df = synthesize(base,out,original)
    return finish(e,n,plan,out,df)
