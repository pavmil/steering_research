"""Frozen ToolTalk-to-ComplexFuncBench transfer, 78–81."""
import gc
from pathlib import Path
from time import perf_counter
import json
import numpy as np
import pandas as pd
import stopstudy as S
from toolrouting import base as B, grid as G
from toolrouting.base import Store,sha,file_sha,_csv
from . import data,decision,frozen
from .frozen import MODELS,SIZES,METHODS

BOOKS = {78:"complex_protocol",79:"complex_qwen35",80:"complex_granite",81:"complex_report"}
B.BOOKS.update(BOOKS)
KEY = ["model","train","dialog","step","method"]


def protocol(results,splits):
    files = {p.name:file_sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    return dict(data=data.manifest(splits),code=files,parent=S.version(),methods=list(METHODS),
                sizes=list(SIZES),models={m:frozen.locate(results,m) for m in MODELS.values()})


def start(root,n,plan,model,count):
    e = B.make(n,model,root,"complex",count)
    e._save_json("data.json",dict(**plan["data"],data_hash=sha(plan["data"])))
    e._save_json("external.json",plan)
    if n in MODELS:
        e._caches()
        e._write_manifest(backend=dict(e.backend.info(),dataset="ComplexFuncBench",revision_data=data.REV))
    e._mark("data")
    e.finalize({tag:{} for tag in METHODS},{tag:None for tag in METHODS})
    return e


def finish(e,n,df,out,plan):
    rows = json.loads(df.to_json(orient="records",double_precision=14))
    e._save_json("summary.json",rows)
    e._mark("transfer")
    e.report(conclusion=f"№{n} · ComplexFuncBench · перенос без адаптации. Таблицы в results/ijcai/{n}.",
             next_step="Сверить выбор API, остановки, аргументы и парные интервалы по задачам в №81.")
    _csv(out/"summary.csv",rows)
    files = {p.name:file_sha(p) for p in out.glob("*.csv") if p.name!="progress.csv"}
    G.atomic(out/"complete.json",dict(plan=sha(plan),run_id=e.run_id,files=files))
    return df


def verify(folder,plan):
    meta = frozen.read(folder/"complete.json")
    if (meta["plan"]!=sha(plan) or
        (folder.name=="78" and frozen.read(folder/"plan.json")!=plan) or
        not (folder.parents[1]/"runs"/meta["run_id"]/"report.md").is_file() or
        any(file_sha(folder/k)!=v for k,v in meta["files"].items())):
        raise ValueError(f"Stale or incomplete {folder.name}. Check source files and rerun from 78.")


def records(e,case,fitted,arm):
    meta,history,names,answers = case
    key,tokens,preds = decision.decide(e,history,names,fitted,arm)
    return [dict(**meta,model=e.cfg.model.name,train=n,method=t,prompt_hash=key,tokens=tokens,
                 target_hash=sha(answers),**decision.evaluate(preds[n,t],answers))
            for n,t in preds]


def validate(df,batch,model):
    expected = {(m["dialog"],m["step"]): (m,sha(gold)) for m,_,_,gold in batch}
    if df.duplicated(KEY).any() or len(df)!=len(expected)*len(METHODS)*len(SIZES):
        raise ValueError("incomplete or duplicated scores")
    if (set(df.model)!={model} or set(df.method)!=set(METHODS) or set(df.train)!=set(SIZES)
        or not df.groupby(["dialog","step"]).prompt_hash.nunique().eq(1).all()):
        raise ValueError("unmatched methods or inputs")
    for row in df.itertuples():
        m,target = expected[row.dialog,row.step]
        if target!=row.target_hash or any(getattr(row,k)!=v for k,v in m.items()):
            raise ValueError("unmatched reference")


def summary(df):
    rows = []
    for (model,n,t),d in df.groupby(["model","train","method"]):
        stop,go = d[d.stop],d[~d.stop]
        rows.append(dict(model=model,train=n,method=t,decisions=len(d),tasks=d.dialog.nunique(),
            exact=d.ok.mean(),next_exact=go.ok.mean(),stop_recall=stop.ok.mean(),
            early_stop=go.early_stop.mean(),missed_stop=stop.missed_stop.mean(),
            call_with_args=go.exact_call.mean(),invalid=d.invalid.mean(),
            all_names=d.groupby("dialog").ok.all().mean(),capped=d.capped.mean()))
    return pd.DataFrame(rows)


def evaluate(n,store,plan,splits,out):
    model = MODELS[n]
    e = start(store.root,n,plan,model,len(splits["evaluation"]))
    fitted = frozen.load(store.results,plan["models"][model])
    state_id = sha(plan)
    by_split = {key:[] for key in splits}
    progress = []
    active = 0
    # Process all unadapted paths before attaching a single LoRA per model instance.
    for arm in (0,*SIZES):
        for split,batch in splits.items():
            for i,case in enumerate(batch):
                key = sha([state_id,model,split,arm,i])
                path = out/("step_"+key+".json")
                if not path.exists():
                    if active!=arm:
                        e._backend = None
                        gc.collect()
                        e._backend = B.load_extra(store.root,e.cfg.model)
                        active = arm
                    t = perf_counter()
                    result = records(e,case,fitted,arm)
                    G.atomic(path,dict(key=key,rows=result,elapsed=perf_counter()-t,digest=sha(result)))
                state = frozen.read(path)
                if state["key"]!=key or state["digest"]!=sha(state["rows"]):
                    raise ValueError("invalid step checkpoint")
                by_split[split].extend(state["rows"])
                progress.append(dict(split=split,arm=arm,completed=i+1,total=len(batch),elapsed_s=state["elapsed"]))
                if i%5==0 or i+1==len(batch):
                    _csv(out/"progress.csv",progress)
    for split,batch in splits.items():
        rows = by_split[split]
        df = pd.DataFrame(rows)
        validate(df,batch,model)
        name = "pilot" if split=="pilot" else "predictions"
        _csv(out/(name+".csv"),rows)
        e._save_json(name+".json",rows)
    return finish(e,n,summary(df),out,plan)


def paired(df):
    rows = []
    for (model,n),part in df.groupby(["model","train"]):
        for metric,d,col in (("exact",part,"ok"),("next_exact",part[~part.stop],"ok"),
                             ("stop_recall",part[part.stop],"ok"),
                             ("call_with_args",part[~part.stop],"exact_call")):
            wide = d.pivot(index=["domain","dialog","step"],columns="method",values=col).astype(float)
            if wide.isna().any().any():
                raise ValueError("unpaired comparison")
            for ref in ("lora","baseline","logits","full_single","joint"):
                delta = wide.binary-wide[ref]
                stats = delta.groupby(level=["domain","dialog"]).agg(["sum","size"])
                rng = np.random.default_rng(8101)
                numer = np.zeros(5000)
                denom = np.zeros(5000)
                for _,g in stats.groupby(level="domain"):
                    ix = rng.integers(len(g),size=(len(numer),len(g)))
                    numer += g["sum"].values[ix].sum(1)
                    denom += g["size"].values[ix].sum(1)
                low,high = np.quantile(numer/denom,[.025,.975])
                rows.append(dict(model=model,train=n,method="binary",reference=ref,metric=metric,
                    diff=delta.mean(),low=low,high=high,fixed=int((delta>0).sum()),broken=int((delta<0).sum())))
    return rows


def run(n,root=None):
    store = Store(root)
    folder = store.results/"ijcai"
    out = folder/str(n)
    out.mkdir(exist_ok=True,parents=True)
    splits = data.read(store.root)
    plan = protocol(store.results,splits)
    if n!=78:
        verify(folder/"78",plan)
    if n==81:
        for source in MODELS:
            verify(folder/str(source),plan)
    if (out/"complete.json").exists():
        verify(out,plan)
        return pd.read_csv(out/"summary.csv")
    if n in MODELS:
        return evaluate(n,store,plan,splits,out)
    if n not in (78,81):
        raise ValueError(n)
    e = start(store.root,n,plan,B.Q25,len(splits["evaluation"]))
    if n==78:
        G.atomic(out/"plan.json",plan)
        stats = []
        for split,batch in splits.items():
            for domain in data.DOMAINS:
                d = pd.DataFrame([m for m,*_ in batch if m["domain"]==domain])
                stats.append(dict(split=split,domain=domain,tasks=d.dialog.nunique(),steps=len(d),
                                  stop=d.stop.sum(),go=(~d.stop).sum(),parallel=d.parallel.sum(),
                                  clipped=d.clipped.sum()))
        return finish(e,n,pd.DataFrame(stats),out,plan)
    parts = []
    for k,model in MODELS.items():
        src = folder/str(k)
        d = pd.read_csv(src/"predictions.csv",keep_default_na=False)
        validate(d,splits["evaluation"],model)
        parts.append(d)
    df = pd.concat(parts,ignore_index=True)
    _csv(out/"paired.csv",paired(df))
    for key in ("domain","clipped","parallel"):
        detail = pd.concat([summary(d).assign(**{key:v}) for v,d in df.groupby(key)])
        _csv(out/f"by_{key}.csv",detail.to_dict("records"))
    return finish(e,n,summary(df),out,plan)
