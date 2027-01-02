"""One frozen adapter at a time. Never train on ComplexFuncBench."""
from pathlib import Path
import json
import pandas as pd
from steering_tool_feedback.backends.base import ResolvedAdapter
from external78 import decision as Q
from stability82 import probes as P
from toolrouting import grid as G
from toolrouting.base import N,_csv
from .design import B,CF,MODELS,sha,file_sha
from . import grid


def read(path):
    return json.loads(path.read_text())


def transfer(store,out,plan,obs,cf):
    costs = pd.read_csv(out.parent/"92/summary.csv",keep_default_na=False)
    rows = []
    labels = grid.targets(obs,cf)[CF]
    for row in costs[costs.method=="lora"].to_dict("records"):
        model,n,ratio = row["model"],row["train"],row["ratio"]
        src = store.results/"runs"/row["run_id"]
        adapter = src/"talk_adapter"
        if (file_sha(adapter/"adapter_model.safetensors")!=row["weights"] or
            file_sha(adapter/"adapter_config.json")!=row["adapter_config"]):
            raise ValueError("changed adapter")
        train, = [d for d in plan["folds"][0]["train"] if d["split"]==row["split"]]
        ids = train["ids"]
        num, = [k for k,m in MODELS.items() if m==model]
        observed = read(out.parent/str(num)/"paths.json")[CF]
        key = [sha(plan),row["run_id"],row["weights"],row["split"]]

        def block():
            e = B.make(93,model,store.root,f"r{ratio}-n{n}",len(cf))
            e._save_json("data.json",dict(data_hash=sha(key),dataset=CF,source=row["run_id"],train=train))
            e._caches()
            be = e.backend
            be.prompt(obs[ids[0]][1],None,B.T.tools())
            e._write_manifest(backend=dict(be.info(),dataset=CF))
            e._mark("data")
            e.finalize({"lora":{}},{"lora":None})
            partial = out/("partial_"+sha(key)+".json")
            preds = read(partial) if partial.exists() else []
            if len(preds)>len(cf) or any(v["prompt"]!=observed[i]["prompt_hash"] for i,v in enumerate(preds)):
                raise ValueError("stale partial transfer")
            with be._adapter_ctx(ResolvedAdapter("transfer",str(adapter))):
                for i in range(len(preds),len(cf)):
                    _,history,names,_ = cf[i]
                    p = Q.prompt(be,history,names)
                    if p.key!=observed[i]["prompt_hash"]:
                        raise ValueError("different evaluation prompts")
                    name = P.generate(e,p,names)[0]
                    preds.append(dict(prompt=p.key,predicted=name))
                    if len(preds)%5==0:
                        G.atomic(partial,preds)
            G.atomic(partial,preds)
            values = grid.actual(labels,[r["predicted"] for r in preds])
            e._save_json("predictions.json",preds)
            e._mark("transfer")
            e.report(conclusion=f"№93 · {model}, {ratio}, n={n}, LoRA на ComplexFuncBench.",
                     next_step="Сопоставить парные разности с №87–91.")
            return dict(run_id=e.run_id,model=model,ratio=ratio,train=n,method="lora",split=row["split"],
                        source=row["run_id"],**values)

        rows.append(N.checkpoint(out,key,block,True))
        _csv(out/"progress.csv",rows)
    return pd.DataFrame(rows)
