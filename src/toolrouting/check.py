"""64. Compare the original two-pass Dstop to a live one-pass route. No answer cache."""
from time import perf_counter
import numpy as np
import pandas as pd

from . import base as B,inline as I
from .base import N,C,T,Store,_csv

ARMS = ("full_single_Dstop","inline_Dstop","binary_single_twice","binary_single","full_single")


def block(root,model,obs,fold):
    pool,test = C.split(obs,fold)
    e = B.make(64,model,root,f"f{fold}",len(test))
    B.prepare(e,pool,test,fold)
    bank = I.collect(e,pool)
    gates,maps = I.train_maps(e,bank,len(pool))
    e.finalize({tag:maps for tag in ARMS},{tag:None for tag in ARMS})
    def call(m,tag):
        p = e.backend.prompt(m,None,T.tools())
        if tag=="full_single_Dstop":
            flag = gates["center"](e.hidden(p))
            return T.predict(e,p,maps["stop" if flag else "single"])[0],flag
        if tag=="full_single":
            return T.predict(e,p,maps["single"])[0],None
        v = I.predict(e,p,gates,maps,tag.removesuffix("_twice"),twice=tag.endswith("_twice"))
        return v["predicted"],v["center_stop" if tag=="inline_Dstop" else "stop"]
    rows = []
    rng = np.random.default_rng(6401)
    for tag in ARMS:
        call(pool[0][1],tag)
    for k,m in test:
        batch = {}
        for tag in rng.permutation(ARMS).tolist():
            start = perf_counter()
            pred,flag = call(m,tag)
            batch[tag] = dict(**k,model=model,method=tag,fold=fold,predicted=pred,run_id=e.run_id,
                routed=flag,ok=pred==k["gold"],ms=(perf_counter()-start)*1000)
        for tag,ref in (("inline_Dstop","full_single_Dstop"),("binary_single","binary_single_twice")):
            batch[tag].update(same_answer=batch[tag]["predicted"]==batch[ref]["predicted"],
                              same_route=batch[tag]["routed"]==batch[ref]["routed"])
        rows.extend(batch.values())
    e._save_json("latency.json",rows)
    e._mark("transfer")
    e.report(conclusion="№64 · фактические ответы и время двух реализаций на одинаковых входах.",
             next_step="Проверить расхождения по каждому ID до вывода об эквивалентности.")
    return dict(rows=rows,run_id=e.run_id)


def run64(*,root=None,models=(B.Q25,B.Q3),folds=(0,),source=None,resume=True):
    out = Store(root).results/"ijcai/64"
    out.mkdir(parents=True,exist_ok=True)
    obs = C.data(root,source)
    rows = []
    for model in models:
        for fold in folds:
            key = [B.version(),64,model,B.revision(model),fold,T.DIGEST]
            rows.extend(N.checkpoint(out,key,lambda:block(root,model,obs,fold),resume)["rows"])
            _csv(out/"latency.csv",rows)
    df = pd.DataFrame(rows)
    stats = []
    for (model,method),d in df.groupby(["model","method"]):
        stats.append(dict(model=model,method=method,n=len(d),exact=d.ok.mean(),
           p50_ms=d.ms.median(),p95_ms=d.ms.quantile(.95),mean_ms=d.ms.mean(),
           answer_changes=int(d.same_answer.eq(False).sum()) if d.same_answer.notna().any() else None,
           route_changes=int(d.same_route.eq(False).sum()) if d.same_route.notna().any() else None))
    _csv(out/"summary.csv",stats)
    return pd.DataFrame(stats)
