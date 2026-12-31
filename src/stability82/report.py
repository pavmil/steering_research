"""One vote per observed decision. Bootstrap whole tasks within domains."""
import numpy as np
import pandas as pd
from .source import FOLDS,SEEDS,SIZES,CONDITIONS,DRAWS,T

ITEM = ["domain","dialog","step","stop"]
CONFIG = ["method","train","fold","seed"]
METRICS = {"exact":("ok","all"),"next_exact":("ok","go"),
           "stop_recall":("ok","stop"),"premature":("early_stop","go")}


def summary(df,keys):
    d = df.assign(next_exact=df.ok.where(~df.stop),stop_recall=df.ok.where(df.stop),
                  premature=df.early_stop.where(~df.stop),invalid=df.predicted=="INVALID")
    return d.groupby(keys,as_index=False).agg(steps=("ok","size"),tasks=("dialog","nunique"),
        exact=("ok","mean"),next_exact=("next_exact","mean"),stop_recall=("stop_recall","mean"),
        premature=("premature","mean"),invalid=("invalid","mean"))


def check(df,ref,number):
    if number==83:
        combos = {("baseline",-1,0,c) for c in CONDITIONS}
        combos.update((m,f,0,c) for m in ("binary","binary_prior") for f in FOLDS for c in CONDITIONS)
        combos.update(("resample",-1,s,"actual") for s in DRAWS)
    else:
        combos = {("lora",f,s,c) for f in FOLDS for s in SEEDS for c in
                  (CONDITIONS if (f,s)==(0,5901) else ("actual",))}
    expected = {(m,n,f,s,c) for m,f,s,c in combos for n in SIZES}
    keys = CONFIG+["condition"]
    counts = df.groupby(keys).size()
    if (set(counts.index)!=expected or not counts.eq(len(ref)).all()
            or df.duplicated(keys+["dialog","step"]).any()
            or not df.groupby(["condition","dialog","step"]).prompt_hash.nunique().eq(1).all()):
        raise ValueError(f"incomplete or mismatched #{number}")
    actual = df[df.condition=="actual"]
    j = actual.merge(ref,on=ITEM+["prompt_hash"],validate="m:1")
    if len(j)!=len(actual):
        raise ValueError("unmatched 80 prompts")
    if not (df.early_stop==((~df.stop)&(df.predicted==T.STOP))).all():
        raise ValueError("incorrect premature-stop label")


def audit(df,original):
    match = (df.condition=="actual")&((df.method=="baseline")|
            ((df.fold==0)&(df.method=="binary"))|
            ((df.fold==0)&(df.seed==5901)&(df.method=="lora")))
    keys = ITEM+["method","train","prompt_hash"]
    d = df.loc[match,keys+["predicted"]].merge(original[keys+["predicted"]],on=keys,
                                              suffixes=("_new","_80"),validate="1:1")
    if len(d)!=match.sum():
        raise ValueError("incomplete replay")
    return d.assign(changed=d.predicted_new!=d.predicted_80)


def bootstrap(d):
    by = d.groupby(level=["domain","dialog"]).agg(["sum","size"])
    rng = np.random.default_rng(8501)
    num,den = np.zeros(5000),np.zeros(5000)
    for _,g in by.groupby(level="domain"):
        ix = rng.integers(len(g),size=(len(num),len(g)))
        num += g["sum"].values[ix].sum(1)
        den += g["size"].values[ix].sum(1)
    low,high = np.quantile(num/den,[.025,.975])
    return dict(diff=d.mean(),low=low,high=high,tasks=len(by),steps=len(d))


def comparisons(df):
    rows,per_run = [],[]
    for n in SIZES:
        q = df[(df.train==n)&(df.condition=="actual")&(df.fold>=0)]
        for metric,(col,scope) in METRICS.items():
            w = q if scope=="all" else q[q.stop==(scope=="stop")]
            for method,ref in (("binary","lora"),("binary_prior","binary")):
                a = w[w.method==method].set_index(ITEM+["fold"])[col].astype(float)
                b = w[w.method==ref].set_index(ITEM+["fold","seed"])[col].astype(float)
                diffs = []
                meta = dict(train=n,method=method,ref=ref,metric=metric)
                for (f,s),part in b.groupby(level=["fold","seed"]):
                    d = a.xs(f,level="fold")-part.droplevel(["fold","seed"])
                    if d.isna().any():
                        raise ValueError("unpaired source")
                    per_run.append(dict(**meta,fold=f,seed=s,diff=d.mean(),
                                        increase=int((d>0).sum()),decrease=int((d<0).sum())))
                    diffs.append(d.rename((f,s)))
                joint = pd.concat(diffs,axis=1)
                if joint.isna().any().any():
                    raise ValueError("different decision sets")
                for group,keep in (("all",joint),("other_folds",joint.loc[:,joint.columns.get_level_values(0)!=0])):
                    rows.append(dict(**meta,group=group,**bootstrap(keep.mean(axis=1))))
    return pd.DataFrame(rows),pd.DataFrame(per_run)


def interventions(df):
    # Compare identical decisions only; unaffected steps cannot dilute a contrast.
    keys = ITEM+CONFIG
    q = df[df.method!="resample"]
    rows = []
    for cond,ref in (("shuffle","actual"),("no_marker","actual"),("extended","actual"),
                     ("extended","no_marker")):
        d = q[q.condition==cond].merge(q[q.condition==ref],on=keys,suffixes=("_new","_old"),validate="1:1")
        d = d[d.prompt_hash_new!=d.prompt_hash_old]
        for k,r in d.groupby(CONFIG):
            go = r[~r.stop]
            stop = r[r.stop]
            rows.append(dict(zip(CONFIG,k),condition=cond,ref=ref,
                go=len(go),stops=len(stop),premature_before=go.early_stop_old.mean(),
                premature_after=go.early_stop_new.mean(),recall_before=stop.ok_old.mean(),
                recall_after=stop.ok_new.mean(),next_before=go.ok_old.mean(),next_after=go.ok_new.mean(),
                rescued=int((go.early_stop_old&go.ok_new).sum()),
                new_early=int((~go.early_stop_old&go.early_stop_new).sum()),
                lost_stops=int((stop.ok_old&~stop.ok_new).sum())))
    return pd.DataFrame(rows)


def aggregate(df):
    matched = df[(df.condition=="actual")&(df.method!="resample")]
    scores = summary(matched,CONFIG)
    return scores.groupby(["train","method"],as_index=False).agg(
        runs=("exact","size"),exact=("exact","mean"),worst=("exact","min"),best=("exact","max"),
        next_exact=("next_exact","mean"),stop_recall=("stop_recall","mean"),premature=("premature","mean"))


def variation(scores):
    """Separate changes of training set from seed changes within a fixed training set."""
    rows = []
    for (n,m),part in scores[scores.method.isin(["lora","binary","binary_prior"])].groupby(["train","method"]):
        for metric in METRICS:
            averages = part.groupby("fold")[metric].mean()
            seed_range = part.groupby("fold")[metric].agg(lambda x:x.max()-x.min())
            rows.append(dict(train=n,method=m,metric=metric,fold_mean=averages.mean(),
                             fold_sd=averages.std(),fold_range=averages.max()-averages.min(),
                             seed_gap=seed_range.mean() if m=="lora" else None))
    return pd.DataFrame(rows)


def tradeoffs(df):
    base = df[df.method=="baseline"][ITEM+["train","ok","predicted"]]
    d = df[df.method.isin(["binary","lora","binary_prior"])].merge(
        base,on=ITEM+["train"],validate="m:1",suffixes=("","_base"))
    d = d.assign(lost_tool=d.early_stop & d.ok_base,
                 rescued_tool=(~d.stop)&d.ok&(d.predicted_base==T.STOP),
                 rescued_stop=d.stop&d.ok&~d.ok_base,broken_stop=d.stop&~d.ok&d.ok_base,
                 fixed=d.ok&~d.ok_base,broken=~d.ok&d.ok_base)
    return d.groupby(CONFIG,as_index=False)[["fixed","broken","lost_tool","rescued_tool",
                                              "rescued_stop","broken_stop"]].sum()
