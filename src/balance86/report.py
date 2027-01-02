"""Only match LoRA to the identical train IDs, observed history and evaluation fold."""
import json
import numpy as np
import pandas as pd
from toolrouting.base import _csv
from .design import A,T,TT,CF,MODELS,METHODS
from .grid import targets


def read(path):
    return json.loads(path.read_text())


def bootstrap(y):
    # Reuse the same 5000 whole-dialog draws across all paired methods.
    dialogs,ix = np.unique([m["dialog"] for m in y],return_inverse=True)
    rng = np.random.default_rng(9401)
    weights = np.zeros((5000,len(dialogs)))
    for group in sorted({m.get("domain","all") for m in y}):
        js = np.unique([i for i,m in zip(ix,y) if m.get("domain","all")==group])
        weights[:,js] = rng.multinomial(len(js),np.full(len(js),1./len(js)),size=len(weights))
    den = weights@np.bincount(ix,minlength=len(dialogs))
    def interval(delta):
        return np.quantile((weights@np.bincount(ix,weights=delta,minlength=len(dialogs)))/den,[.025,.975])
    return interval


def speed(costs):
    keys = ["model","train","ratio","split"]
    merged = costs[costs.method!="lora"].merge(costs[costs.method=="lora"],on=keys,
                   suffixes=("","_lora"),validate="m:1")
    if len(merged)!=sum(costs.method!="lora"):
        raise ValueError("unmatched costs")
    for col in ("prepare_s","mean_ms","seconds_100","seconds_1000","seconds_10000"):
        merged[col+"_speedup"] = merged[col+"_lora"]/merged[col]
    return merged


def compare(out,store,plan,obs,cf):
    base = out.parent
    cost = pd.read_csv(base/"92/summary.csv",keep_default_na=False)
    trans = pd.read_csv(base/"93/summary.csv")
    timed = speed(cost)
    labels = targets(obs,cf)
    for m,(meta,*_) in zip(labels[CF],cf):
        m["domain"] = meta["domain"]
    indices = {TT:plan["folds"][0]["test"],CF:list(range(len(cf)))}
    evaluate = {}
    for domain,j in indices.items():
        evaluate[domain] = bootstrap([labels[domain][k] for k in j])
    paired,grids,bases,checks = [],[],[],[]
    for number,model in MODELS.items():
        folder = base/str(number)
        grids.append(pd.read_csv(folder/"summary.csv"))
        bases.append(pd.read_csv(folder/"baseline.csv"))
        paths = read(folder/"paths.json")
        df = pd.read_csv(folder/"grid.csv")
        keys = ["model","train","ratio","split","method"]
        checks.append(df[(df.domain==TT)&(df.fold==0)][keys+["exact"]])
        with np.load(folder/"routing.npz",allow_pickle=False) as src:
            bits = np.unpackbits(src["decisions"],axis=1)
        for domain,ledger in ((TT,cost),(CF,trans)):
            ix = indices[domain]
            y = [labels[domain][i] for i in ix]
            stop = np.array([m["stop"] for m in y])
            go = np.array([paths[domain][i]["go"] in m["allowed"] for i,m in zip(ix,y)])
            for ref in ledger[(ledger.model==model)&(ledger.method=="lora")].to_dict("records"):
                src = store.results/"runs"/ref["run_id"]
                if domain==TT:
                    cases = read(src/"measured.json")["cases"]
                    if [A.identity(k) for k in cases]!=[A.identity(obs[i][0]) for i in ix]:
                        raise ValueError("unmatched TT order")
                else:
                    cases = read(src/"predictions.json")
                    if [k["prompt"] for k in cases]!=[r["prompt_hash"] for r in paths[CF]]:
                        raise ValueError("unmatched CFB prompts")
                old = np.array([c["predicted"]==T.STOP if m["stop"] else c["predicted"] in m["allowed"]
                                for c,m in zip(cases,y,strict=True)])
                if not np.isclose(old.mean(),ref["exact"]):
                    raise ValueError("LoRA ledger mismatch")
                arms = df[(df.domain==domain)&(df.fold==0)&(df.split==ref["split"])]
                if len(arms)!=len(METHODS):
                    raise ValueError("unmatched train IDs")
                for arm in arms.itertuples():
                    pred = bits[arm.row,:len(ix)].astype(bool)
                    ok = np.where(pred,stop,go)
                    if not np.isclose(ok.mean(),arm.exact):
                        raise ValueError("steering ledger mismatch")
                    delta = ok.astype(float)-old
                    lo,hi = evaluate[domain](delta)
                    paired.append(dict(model=model,domain=domain,train=arm.train,ratio=arm.ratio,
                        draw=arm.draw,method=arm.method,exact=ok.mean(),lora=old.mean(),diff=delta.mean(),
                        low=lo,high=hi,fixed=int((delta>0).sum()),broken=int((delta<0).sum()),
                        next_exact=arm.next_exact,stop_recall=arm.stop_recall,premature=arm.premature))
    direct = timed.merge(pd.concat(checks).rename(columns={"exact":"cached_exact"}),
                         on=keys,how="left",validate="1:1")
    if direct.cached_exact.isna().any():
        raise ValueError("unmatched deployment configuration")
    direct["direct_minus_cached"] = direct.exact-direct.cached_exact
    _csv(out/"speed.csv",direct.to_dict("records"))
    _csv(out/"paired.csv",paired)
    _csv(out/"baseline.csv",pd.concat(bases).to_dict("records"))
    return pd.concat(grids,ignore_index=True)
