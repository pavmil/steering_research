"""71. Paired, out-of-fold ToolTalk decisions, with one vote per decision."""
import json
import pandas as pd

from . import grid as G, inline as I, base as B
from .base import C, Store, file_sha, sha, _csv

KEY = ["model","fold","dialog","turn","step","gold"]


def read_grid(folder,model):
    meta = json.loads((folder/"complete.json").read_text())
    path = folder/"predictions.csv"
    expected = dict(version=B.version(),sha=file_sha(path),model=model,revision=B.revision(model),
                    folds=list(B.FOLDS),sizes=list(B.SIZES),seeds=list(B.SEEDS),blocks=27)
    if meta!=expected:
        raise ValueError(f"{folder}: stale or partial grid")
    df = pd.read_csv(path,keep_default_na=False)
    if not df.model.eq(model).all() or not (df.ok==(df.gold==df.predicted)).all():
        raise ValueError("invalid predictions")
    expected = {(n,s,G.arm(m,bool(s))) for n in B.SIZES for s in (0,*B.SEEDS)
                for m in (I.ADAPTED if s else I.MODES)}
    keys = ["train","seed","method"]
    counts = df.groupby(keys).size()
    if (set(counts.index)!=expected or not counts.eq(266).all() or df.duplicated(KEY+keys).any()
        or len(df.drop_duplicates(KEY))!=266 or df.dialog.nunique()!=78
        or not df.groupby("dialog").fold.nunique().eq(1).all()
        or not df.groupby(KEY).prompt_hash.nunique().eq(1).all()
        or not df.groupby(["fold","train"]).split.nunique().eq(1).all()):
        raise ValueError("mismatched decisions")
    return df


def matched(df):
    # Broadcast the deterministic prediction only for alignment with each LoRA seed.
    base = df[df.seed==0]
    return pd.concat([df[df.seed!=0],*(base.assign(seed=s) for s in B.SEEDS)],ignore_index=True)


def audit59(df,root):
    _,old = C.previous(root)
    old = old[(old.condition=="actual") & old.model.isin(df.model.unique())].copy()
    old.method = old.method.replace({"full_single_Dstop":"inline_Dstop"})
    methods = ["full_single","baseline","inline_Dstop","lora"]
    keys = KEY+["seed","method","prompt_hash"]
    a = old[old.method.isin(methods)]
    b = matched(df[(df.train==64) & df.method.isin(methods)])
    x = a.merge(b,on=keys,validate="one_to_one",suffixes=("_59","_new"))
    if len(x)!=len(a) or len(x)!=len(b):
        raise ValueError("59 comparison mismatch")
    x = x[(x.method=="lora") | (x.seed==B.SEEDS[0])]
    return x.assign(changed=x.predicted_59!=x.predicted_new)[keys+["predicted_59","predicted_new","changed"]]


def audit62(folder):
    old,new = [pd.read_csv(folder/n/"summary.csv") for n in ("62","67")]
    old = old[(old.method=="B") & old.policy.isin(["D","Dstop"])].copy()
    old.method = "native_"+old.policy
    new = new[new.method.isin(["native_D","native_Dstop"])]
    keys = ["model","draw","group","method"]
    cols = keys+["episode_success","violations","confirmed","sensitivity","specificity"]
    x = old[cols].merge(new[cols],on=keys,validate="one_to_one",suffixes=("_62","_new"))
    if len(x)!=len(old) or len(x)!=len(new):
        raise ValueError("62 comparison mismatch")
    return x


def run71(*,root=None,numbers=tuple(B.GRID)):
    folder = Store(root).results/"ijcai"
    out = folder/"71"
    out.mkdir(parents=True,exist_ok=True)
    data,coverage = [],[]
    for number in numbers:
        path = folder/str(number)
        ready = (path/"complete.json").is_file()
        coverage.append(dict(number=number,model=B.GRID[number],complete=ready))
        if ready:
            data.append(read_grid(path,B.GRID[number]))
    _csv(out/"coverage.csv",coverage)
    if not data:
        raise ValueError("Сначала завершите хотя бы одну сетку ToolTalk")
    df = pd.concat(data,ignore_index=True)
    results,folds = [],[]
    for (model,n),part in df.groupby(["model","train"]):
        paired = matched(part)
        rows = C.paired_effects(paired.assign(condition="actual"))
        for r in rows:
            r["train"] = n
            stop = paired.gold==B.T.STOP
            q = paired if r["focus"]=="all" else paired[stop if r["focus"]=="stop" else ~stop]
            rates = q.groupby(["fold","method"]).ok.mean().unstack()
            r["wins"] = int((rates[r["method"]]>rates[r["ref"]]).sum())
        results.extend(rows)
        for (f,s),d in part.groupby(["fold","seed"]):
            folds.extend(G.summary(d).assign(fold=f,seed=s).to_dict("records"))
    _csv(out/"comparisons.csv",results)
    _csv(out/"folds.csv",folds)
    tab = G.summary(df)
    _csv(out/"summary.csv",tab.to_dict("records"))
    qwens = df[df.model.isin(C.MODELS)]
    if not qwens.empty and (folder/"59/artifacts.json").exists():
        audit59(qwens,root).to_csv(out/"replay59.csv",index=False)
    if all((folder/n/"summary.csv").exists() for n in ("62","67")):
        audit62(folder).to_csv(out/"replay62.csv",index=False)
    sources = {str(r["number"]):file_sha(folder/str(r["number"])/"predictions.csv")
               for r in coverage if r["complete"]}
    # Offline analysis, no need to load a model.
    e = B.make(71,B.Q25,root,"offline",len(df))
    e._save_json("data.json",dict(source=sources,data_hash=sha(sources),coverage=coverage))
    e._mark("data")
    e._save_json("comparisons.json",results)
    e._mark("transfer")
    e.report(conclusion=f"№71 · парное сравнение по диалогам, завершено сеток {len(data)}.",
             next_step="Сверить воспроизводимость по разбиениям и отдельно ошибки продолжения и остановки.")
    return tab
