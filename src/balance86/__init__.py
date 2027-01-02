"""86–94. Full factorial of sampling, loss weights, prior and unlabeled adaptation."""
from pathlib import Path
import json
import pandas as pd
from toolrouting import grid as G
from toolrouting.base import N,Store,sha,file_sha,_csv
from .design import B,BOOKS,MODELS,METHODS,TT,CF,protocol
from . import grid


def verify(out,plan):
    doc = json.loads((out/"complete.json").read_text())
    if (doc["plan"]!=sha(plan) or not (out.parents[1]/"runs"/doc["run_id"]/"report.md").is_file()
            or any(file_sha(out/name)!=value for name,value in doc["files"].items())):
        raise ValueError(f"Stale or incomplete #{out.name}")


def start(store,n,plan,obs):
    if n in MODELS:
        e = B.make(n,MODELS[n],store.root,"factorial",len(obs)+len(plan["external_eval"]))
        train = plan["folds"][0]["train"][0]
        B.prepare(e,[obs[i] for i in train["ids"]],[obs[i] for i in plan["folds"][0]["test"]],0)
        e._write_manifest(backend=dict(e.backend.info(),datasets=[TT,CF]))
        e._save_json("protocol.json",dict(version=sha(plan),model=e.cfg.model.name,
            revision=B.revision(e.cfg.model.name),layer=e.cfg.act.layers[0],folds=[0,1,2]))
    else:
        cfg = N.config(40,220,5901,len(obs),B.GRANITE)
        cfg.name = f"balance-{n}-offline"
        cfg.notebook = f"notebooks/{n}_{BOOKS[n]}.ipynb"
        cfg.notes = "Сводка по пяти моделям. См. balance.json. Разведка."
        e = N.Guard(cfg,root=store.root,verbose=False)
    e._save_json("balance.json",plan)
    e._save_json("data.json",dict(datasets=[TT,CF],data_hash=sha(plan),folds=plan["folds"],
                                  external_cal=plan["external_cal"],external_eval=plan["external_eval"]))
    e._mark("data")
    e.finalize({tag:{} for tag in METHODS},{tag:None for tag in METHODS})
    return e


def run(n,root=None):
    if n not in BOOKS:
        raise ValueError(n)
    store = Store(root)
    base = store.results/"ijcai"
    out = base/str(n)
    out.mkdir(exist_ok=True,parents=True)
    plan,obs,cf,cal = protocol(store.root)
    required = [] if n==86 else [86]
    if n in (93,94):
        required.extend([*MODELS,92])
    if n==94:
        required.append(93)
    for k in required:
        verify(base/str(k),plan)
    if (out/"complete.json").exists():
        verify(out,plan)
        return pd.read_csv(out/"summary.csv")
    e = start(store,n,plan,obs)
    if n==86:
        G.atomic(out/"plan.json",plan)
        df = pd.DataFrame([{k:v for k,v in d.items() if k!="ids"} for part in plan["folds"]
                           for d in part["train"]])
    elif n in MODELS:
        df = grid.experiment(e,plan,obs,cf,cal,out)
    elif n==92:
        from .cost import measure
        df = measure(store,out,plan)
    elif n==93:
        from .transfer import transfer
        df = transfer(store,out,plan,obs,cf)
    else:
        from .report import compare
        df = compare(out,store,plan,obs,cf)
    _csv(out/"summary.csv",df.to_dict("records"))
    e._save_json("summary.json",json.loads(df.to_json(orient="records")))
    e._mark("transfer")
    e.report(conclusion=f"№{n} · баланс, веса и порог. Разведка. См. results/ijcai/{n}.",
             next_step="Сопоставить парные разности с LoRA и стоимость в №94.")
    files = {f.name:file_sha(f) for f in out.iterdir() if f.name in
             ("summary.csv","plan.json","grid.csv","paths.json","baseline.csv","routing.npz","paired.csv","speed.csv")}
    G.atomic(out/"complete.json",dict(run_id=e.run_id,plan=sha(plan),files=files))
    return df
