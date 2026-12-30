"""One-step comparisons, isolated measurements, execution and offline synthesis."""
from pathlib import Path
import json
import subprocess
import sys
import pandas as pd

from toolrouting import grid as G, report as R
from toolrouting.base import A, C, N, Store, T, _csv, sha, file_sha
from . import B, TAGS, decide, finish, generate, learn, version

METHODS = ("baseline",*TAGS,"lora")
KEYS = R.KEY+["train","method","prompt_hash"]
COST = [("baseline",0)]+[(tag,n) for n in B.SIZES for tag in (*TAGS,"lora")
                           if n==64 or tag in ("binary","lora")]


def save(out,name,df):
    _csv(out/name,df.to_dict("records"))


def block(number,model,root,fold,pool,test,path):
    e = B.make(number,model,root,f"f{fold}",len(test))
    B.prepare(e,pool,test,fold)
    heads = learn(e,pool,B.SIZES)
    tags = METHODS[:-1]
    e.finalize({t:{} for t in tags},{t:None for t in tags})
    e._save_json("study.json",dict(version=version(),sizes=B.SIZES,methods=tags,
        splits={n:[A.identity(k) for k,_ in pool[:n]] for n in B.SIZES},
        thresholds={n:{s:h["threshold"] for s,h in d.items()} for n,d in heads.items()}))
    rows = json.loads(path.read_text()) if path.exists() else []
    width = len(tags)*len(B.SIZES)
    if len(rows)%width or len(rows)>width*len(test):
        raise ValueError("invalid partial batch")
    for i,(k,m) in enumerate(test):
        p = e.backend.prompt(m,None,T.tools())
        if i*width<len(rows):
            batch = rows[i*width:(i+1)*width]
            if any(A.identity(r)!=A.identity(k) or r["prompt_hash"]!=p.key for r in batch):
                raise ValueError("unmatched checkpoint")
            continue
        raw,x,masked = generate(e,p,read=True)
        go = None if masked else raw
        for n in B.SIZES:
            for tag in tags:
                stop = None if tag=="baseline" else decide(heads[n],tag,x)
                if stop is False and go is None:
                    go = generate(e,p,force=False)[0]
                pred = raw if stop is None else T.STOP if stop else go
                rows.append(dict(**k,model=model,train=n,fold=fold,seed=0,method=tag,
                     predicted=pred,ok=pred==k["gold"],prompt_hash=p.key,run_id=e.run_id,
                     intervention=stop is not None,changed=pred!=raw))
        if (i+1)%8==0:
            G.atomic(path,rows)
    e._save_json("predictions.json",rows)
    finish(e,number,f"{model}, fold {fold}, n=16/32/64")
    return dict(rows=rows,run_id=e.run_id)


def compare(rows,old):
    df = pd.DataFrame(rows)
    ref = old[old.method.isin(["baseline","binary"])]
    drift = ref[KEYS+["predicted"]].merge(df[KEYS+["predicted"]],on=KEYS,
                                            validate="one_to_one",suffixes=("_old","_new"))
    if len(drift)!=len(ref) or len(df)*2!=len(ref)*(len(METHODS)-1):
        raise ValueError("old and current decision sets differ")
    drift["changed"] = drift.predicted_old!=drift.predicted_new
    control = old[old.method=="lora"]
    return pd.concat([df,control[df.columns.intersection(control.columns)]],ignore_index=True),drift


def summary(df):
    rates = df.assign(early=(df.predicted==T.STOP)&(df.gold!=T.STOP),go=df.gold!=T.STOP)
    keys = ["model","train","method"]
    group = rates.groupby(keys)
    counts = group[["early","go"]].sum()
    return G.summary(df).merge((counts.early/counts.go).rename("early_stop_rate").reset_index(),on=keys)


def one_step(number,store,out,key):
    obs = C.data(store.root)
    all_rows,audits = [],[]
    for prev,model in B.GRID.items():
        if (number==73)!=(prev==70):
            continue
        old = R.read_grid(out.parent/str(prev),model)
        rows = []
        for f in B.FOLDS:
            pool,test = C.split(obs,f)
            token = [key,model,B.revision(model),f,sha([pool,test])]
            path = out/("partial_"+sha(token)+".json")
            result = N.checkpoint(out,token,lambda:block(number,model,store.root,f,pool,test,path),True)
            rows.extend(result["rows"])
        d,drift = compare(rows,old)
        all_rows.append(d)
        audits.append(drift)
        save(out,"progress.csv",summary(pd.concat(all_rows)))
    save(out,"audit.csv",pd.concat(audits))
    df = pd.concat(all_rows)
    save(out,"predictions.csv",df)
    return summary(df)


def costs(store,out,key):
    rows,cases = [],[]
    for method,n in COST:
        token = [key,B.revision(B.Q35),method,n]
        def isolated():
            path = out/("worker_"+sha(token)+".json")
            p = subprocess.run([sys.executable,"-m","stopstudy.cost",str(store.root),method,
                                str(n),str(path)],capture_output=True,text=True)
            if p.returncode:
                raise RuntimeError(f"№75 {method} {n}: "+p.stderr[-3500:])
            return json.loads(path.read_text())
        result = N.checkpoint(out,token,isolated,True)
        rows.append(result["row"])
        cases.extend(result["cases"])
        _csv(out/"progress.csv",rows)
    _csv(out/"predictions.csv",cases)
    return pd.DataFrame(rows)


def report(store,out,code):
    folder = out.parent
    inputs = {}
    for number in range(73,77):
        src = folder/str(number)
        info = json.loads((src/"complete.json").read_text())
        if info["code"]!=code or any(file_sha(src/name)!=digest for name,digest in info["files"].items()):
            raise ValueError(f"stale №{number}")
        inputs[number] = info
    df = pd.concat([pd.read_csv(folder/str(i)/"predictions.csv",keep_default_na=False) for i in (73,74)])
    e = B.make(77,B.Q25,store.root,"offline",len(df))
    e._save_json("data.json",dict(source=inputs,data_hash=sha(inputs)))
    e._mark("data")
    e.finalize({}, {})
    effects = []
    for n,d in df.groupby("train"):
        matched = R.matched(d).assign(condition="actual")
        effects.extend(dict(r,train=n) for r in C.paired_effects(matched))
        # Use the same cluster bootstrap with the logits-only arm as reference.
        for suffix in ("","_cal","_conf","_cal_conf"):
            ref = "logits"+suffix
            part = matched[matched.method.isin([ref,"binary"+suffix,"joint"+suffix,"lora"])]
            for r in C.paired_effects(part.replace({"method":{ref:"baseline"}})):
                if r["ref"]=="baseline" and r["method"]!="lora":
                    effects.append(dict(r,ref=ref,train=n))
    _csv(out/"paired.csv",effects)
    scores = summary(df)
    multi = pd.read_csv(folder/"76/summary.csv")
    multi = multi[multi.group=="all"].assign(train=64)
    cost = pd.read_csv(folder/"75/summary.csv")
    cost.loc[cost.method=="baseline","train"] = 64
    cost = cost.drop(columns=["exact","next_exact","stop_recall","decisions"])
    keys = ["model","method","train"]
    result = scores.merge(multi,on=keys,how="left",validate="1:1").merge(cost,on=keys,how="left",validate="1:1")
    e._save_json("summary.json",json.loads(result.to_json(orient="records")))
    finish(e,77,"5 моделей, 3 размера, парные интервалы по диалогам")
    return result


def execute(number,root=None):
    store = Store(root)
    out = store.results/f"ijcai/{number}"
    out.mkdir(parents=True,exist_ok=True)
    code = version()
    key = [code,number,T.DIGEST]
    if number in (73,74):
        df = one_step(number,store,out,key)
    elif number==75:
        df = costs(store,out,key)
    elif number==76:
        from .multi import dialogues
        df = dialogues(store,out,key)
    elif number==77:
        df = report(store,out,code)
    else:
        raise ValueError(number)
    save(out,"summary.csv",df)
    files = {f.name:file_sha(f) for f in out.glob("*.csv") if f.name!="progress.csv"}
    G.atomic(out/"complete.json",dict(code=code,files=files))
    return df
