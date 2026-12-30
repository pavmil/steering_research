"""Local ToolTalk execution for Qwen3.5, with a matched LoRA control from 70."""
import json
from time import perf_counter
import dialogue72 as M
import pandas as pd
from steering_paper import dialogues as D
from toolrouting import report as R, grid as G
from toolrouting.base import C, N, T, _csv, sha, file_sha
from . import B, decide, finish, generate, learn
from .study import METHODS


def prompt(be,messages,tools):
    # All arms get the same public argument names, including on the first turn.
    signatures = []
    for tool in tools:
        fn = tool["function"]
        schema = fn.get("parameters",{})
        required = schema.get("required",[])
        params = [k if k in required else k+"?" for k in schema.get("properties",{})]
        signatures.append(fn["name"]+"("+",".join(params)+")")
    system = (messages[0]["content"]+' Use JSON {"name": "FUNCTION", "arguments": {}}.'
              +' Functions (? marks optional arguments): '+", ".join(signatures))
    history = json.dumps(messages[1:],ensure_ascii=False,separators=(",",":"))
    msgs = [dict(role="system",content=system),dict(role="user",content="Observed history:\n"+history)]
    prepared = B.prepare_prompt(be.tok,msgs,tools=None,template_kwargs=be.template_kwargs,locate=False)
    return B.Prompt(key=sha(prepared.input_ids),windows={},n_tokens=len(prepared.input_ids),
                    messages=msgs,tools=None,prepared=prepared,meta={})


class Policy(M.Policy):
    def __init__(self,e,tools,heads,adapter):
        super().__init__(e,tools,heads,{})
        self.adapter = adapter

    def choose(self,msgs,mode):
        feedback = msgs[-1]["role"]=="tool"
        entry = self.cache.setdefault(sha(msgs),{})
        be = self.e.backend
        def call(**kw):
            self.generations += 1
            return generate(self.e,prompt(be,msgs,self.tools),dialog=True,**kw)
        if mode=="lora":
            if "lora" not in entry:
                with be._adapter_ctx(self.adapter):
                    entry["lora"] = call()[0]
            return entry["lora"]
        if "base" not in entry:
            entry["base"] = call(read=feedback)
        raw,x,masked = entry["base"]
        if mode=="baseline" or not feedback:
            return raw
        stop = decide(self.gates,mode,x)
        if stop is True:
            return M.STOP
        if stop is None or (not masked and (raw is None or raw["role"]=="api")):
            return raw
        if "go" not in entry:
            entry["go"] = call(force=False)[0]
        return entry["go"]


def reference(folder,old,fold):
    selected = old[(old.fold==fold)&(old.method=="lora")&(old.seed==5901)&(old.train==64)]
    run, = selected.run_id.unique()
    train = json.loads((folder.parent/"runs"/run/"training.json").read_text())
    for path in (folder/"70").glob("weights_*/adapter_*.json"):
        doc = json.loads(path.read_text())
        if doc["run_id"]==run and doc["adapter_model.safetensors"]==train["adapter_sha"]:
            return dict(origin=run,files={k:doc[k] for k in ("adapter_model.safetensors","adapter_config.json")},
                        split=train["split"])
    raise ValueError(f"№70 adapter missing, fold {fold}")


def block(root,out,archive,train,test,fold,ref,key):
    groups = {k["dialog"]:k["group"] for k,_ in test}
    e = B.make(76,B.Q35,root,f"f{fold}",len(groups))
    if B.prepare(e,train,test,fold)!=ref["split"]:
        raise ValueError("№70 split mismatch")
    adapter = C.load_adapter(e,ref)
    heads = learn(e,train,[64])[64]
    e.finalize({t:{} for t in METHODS},{t:None for t in METHODS})
    rows = []
    with D.simulator(archive,archive.parent/"distilbert") as (ex,docs,tools):
        e._save_json("execution.json",dict(key=key,methods=METHODS,tools=tools,cap=D.LIMIT))
        for did,group in sorted(groups.items()):
            path = out/("dialog_"+sha([key,tools,did])+".json")
            if path.exists():
                saved = json.loads(path.read_text())
            else:
                start = perf_counter()
                policy = Policy(e,tools,heads,adapter)
                batch = [dict(M.dialog(ex,docs[did],policy,t),model=B.Q35,group=group,fold=fold,
                              seed=5901,run_id=e.run_id) for t in METHODS]
                saved = dict(rows=batch,generations=policy.generations,elapsed=perf_counter()-start)
                G.atomic(path,saved)
            if [(r["dialog"],r["method"]) for r in saved["rows"]]!=[(did,t) for t in METHODS]:
                raise ValueError("partial dialogue checkpoint")
            rows.extend(saved["rows"])
    e._save_json("dialogues.json",rows)
    finish(e,76,f"Qwen3.5, fold {fold}, 26 диалогов, seed 5901")
    return dict(rows=rows,run_id=e.run_id)


def dialogues(store,out,key):
    archive = store.root/"data/cache/transfer/tooltalk.zip"
    obs = C.data(store.root,archive)
    old = R.read_grid(out.parent/"70",B.Q35)
    rows = []
    for fold in B.FOLDS:
        train,test = C.split(obs,fold)
        ref = reference(out.parent,old,fold)
        token = [key,fold,ref,sha([train,test])]
        result = N.checkpoint(out,token,lambda:block(store.root,out,archive,train,test,fold,ref,token),True)
        rows.extend(result["rows"])
    df,summary,contrasts = D.aggregate([M.annotate(r) for r in rows])
    if len(df)!=78*len(METHODS) or df.duplicated(["dialog","method"]).any():
        raise ValueError("incomplete or duplicate dialogue")
    _csv(out/"paired.csv",contrasts)
    _csv(out/"dialogues.csv",df.to_dict("records"))
    return pd.DataFrame(summary)
