"""72. ToolTalk execution with feedback-only routing and duplicate-call controls."""
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import pandas as pd

from steering_paper import dialogues as D
from toolrouting import base as B, grid as G, inline as I
from toolrouting.base import C, N, T, Store, sha, file_sha, _csv

BASE = ("baseline","binary_soft","binary","binary_single")
METHODS = BASE + tuple(m+"_guard" for m in BASE) + ("baseline_retry","binary_soft_retry")
REFS = ("full_single","full_single_Dstop","lora","lora_after")
STOP = dict(role="assistant",text="")
BOOK = "dialogue_routes"


def signature(request):
    args = {k:v for k,v in (request["parameters"] or {}).items() if k!="session_token"}
    return json.dumps([request["api_name"],args],sort_keys=True,ensure_ascii=False)


def current(history):
    calls = []
    for t in reversed(history):
        if t["role"]!="api":
            break
        calls.append(signature(t["request"]))
    return calls


class CallHook(I.RouteHook):
    """Stop ends the API chain. Continue excludes every first piece of respond."""
    def constrain(self,module,inputs,out):
        if self.stop is None:
            raise RuntimeError("missed routing layer")
        if not self.steps:
            self.first = int(out[0,-1].argmax())
            if self.mode in I.HARD:
                out = out.clone()
                if self.stop:
                    out[0,-1,:] = -float("inf")
                    out[0,-1,self.e.backend.tok.eos_token_id] = 0.
                else:
                    self.mask_stop(out)
        self.steps += 1
        return out


def generate(e,msgs,tools,gates,maps,mode):
    if e.cfg.model.name=="mock":
        return STOP,True,0
    be = e.backend
    p = be.prompt(msgs,None,tools)
    ids,head = p.prepared.input_ids,be._prefix_ids()
    if len(ids)+len(head)+192>be.model.config.max_position_embeddings:
        raise ValueError("dialogue exceeds context")
    prefix = be._system_prefix(ids,msgs,tools,None)
    hook = CallHook(e,len(ids)+len(head)-1,gates,maps,mode)
    hook.attach(be.model)
    try:
        handle = be.model.get_output_embeddings().register_forward_hook(hook.constrain)
        try:
            text,_,_ = be._generate(ids+head,None,0.,0,max_new_tokens=192,
                                    stop_strings=["</tool_call>"],prefix=prefix)
        finally:
            handle.remove()
    finally:
        hook.detach()
    if hook.n_applied!=1 or hook.positions_source in (None,"counter") or not hook.steps:
        raise RuntimeError("invalid action point")
    if mode in I.HARD and hook.stop:
        return STOP,True,hook.first
    raw = be.tok.decode(head,skip_special_tokens=False).split("<tool_call>")[-1]+text
    decoded = D.decode(raw)
    if mode in I.HARD and decoded is not None and decoded["role"]=="assistant":
        # Unexpected JSON spellings (e.g. escaped letters) cannot count as
        # valid continuation. Report invalid just as for malformed arguments.
        return None,hook.stop,hook.first
    return decoded,hook.stop,hook.first


class Policy:
    """One cache per dialogue. Only observed messages enter the decision."""
    def __init__(self,e,tools,gates,maps):
        self.e,self.tools,self.gates,self.maps = e,tools,gates,maps
        self.cache = {}
        self.generations = 0

    def choose(self,msgs,mode):
        if msgs[-1]["role"]!="tool":
            mode = "first"
        key = sha(msgs)
        seen = self.cache.setdefault(key,{})
        if mode not in seen:
            if mode in I.HARD:
                # Only a valid tool call proves the unmasked path was allowed.
                for _,stop,_ in seen.values():
                    if stop is True:
                        return STOP
                source = "baseline" if mode=="binary" else "binary_soft"
                if source in seen:
                    answer,stop,first = seen[source]
                    if (not stop and answer is not None and answer["role"]=="api"
                            and first not in self.e.backend.stop_prefix_ids):
                        return answer
            if mode=="retry" and "binary_soft" in seen and seen["binary_soft"][1]:
                return seen["binary_soft"][0]
            self.generations += 1
            if mode in ("first","retry"):
                spec = self.maps["stop"] if mode=="retry" else None
                seen[mode] = (D.generate(self.e,msgs,self.tools,spec),None,None)
            else:
                seen[mode] = generate(self.e,msgs,self.tools,self.gates,self.maps,mode)
        return seen[mode][0]

    def predict(self,tag,meta,history,counts):
        prev = current(history)
        if len(prev)>=D.LIMIT:
            counts["caps"] += 1
            return dict(STOP)
        msgs = D.messages(meta,history)
        mode = tag.removesuffix("_guard").removesuffix("_retry")
        answer = self.choose(msgs,mode)
        def duplicate(value):
            return value is not None and value["role"]=="api" and signature(value["request"]) in prev
        if duplicate(answer):
            counts["proposed_repeats"] += 1
            if tag.endswith("_guard"):
                counts["blocked"] += 1
                return dict(STOP)
            if tag.endswith("_retry"):
                counts["retries"] += 1
                answer = self.choose(msgs,"retry")
        if answer is None:
            counts["invalid"] += 1
            return dict(STOP)
        counts["executed_repeats"] += int(duplicate(answer))
        return deepcopy(answer)


def details(conversation):
    rows = []
    for i,turn in enumerate(conversation):
        if turn["role"]!="assistant":
            continue
        goals = turn.get("apis",[])
        preds = [p for p in turn["predictions"] if p["role"]=="api"]
        for j in range(max(len(goals),len(preds))):
            a = goals[j]["request"] if j<len(goals) else None
            b = preds[j]["request"] if j<len(preds) else None
            gold = a["api_name"] if a else None
            pred = b["api_name"] if b else None
            rows.append(dict(turn=i,step=j,gold=gold,predicted=pred,name=gold==pred,
                exact_args=bool(a and b and signature(a)==signature(b)),
                matched=bool(b and preds[j]["match"]),
                exception=bool(b and preds[j]["exception"] is not None)))
    return rows


def dialog(ex,doc,policy,tag):
    counts = dict(caps=0,invalid=0,proposed_repeats=0,executed_repeats=0,blocked=0,retries=0)
    ex.invalid_comparisons = 0
    run = ex.run_conversation(deepcopy(doc),lambda meta,h:policy.predict(tag,meta,h,counts))
    result = ex.evaluate_predictions(run)
    ok = result["metrics"]["success"]
    return dict(method=tag,dialog=doc["conversation_id"],**result["metrics"],**counts,
                strict_success=ok and not (counts["caps"] or counts["invalid"]),
                compare_errors=ex.invalid_comparisons,details=details(result["conversation"]))


def previous(folder,b,ids):
    key = [C.version(),61,b["run_id"],T.DIGEST]
    path = folder/"61"/("block_"+sha(key)+".json")
    if not path.is_file():
        raise ValueError("Нужны завершённые разбиения №61 для текущей версии №59")
    doc = json.loads(path.read_text())
    rows = doc["rows"]
    ref = {(r["dialog"],r["method"]):r for r in rows}
    if (len(rows)!=len(ref) or set(ref)!={(d,m) for d in ids for m in D.METHODS}
        or any(any(r[k]!=b[k] for k in ("model","fold","seed")) for r in rows)):
        raise ValueError("unmatched 61 controls")
    parent = folder.parent/"runs"/doc["run_id"]
    if json.loads((parent/"dialogues.json").read_text())!=rows or not (parent/"report.md").exists():
        raise ValueError("61 checkpoint does not match run")
    return ref,file_sha(path)


def block(b,root,out,archive,train,test,reference,key,resume):
    model,fold,seed = (b[k] for k in ("model","fold","seed"))
    groups = {k["dialog"]:k["group"] for k,_ in test}
    B.BOOKS[72] = BOOK
    e = B.make(72,model,root,f"f{fold}-s{seed}",len(groups),seed)
    if B.prepare(e,train,test,fold)!=b["split"]:
        raise ValueError("59 training split changed")
    bank = G.bank_for(e,train,out,sha(key[:2]),fold,None,resume)
    gates,maps = I.train_maps(e,bank,len(train))
    e.finalize({tag:maps if tag not in ("baseline","baseline_guard") else {} for tag in METHODS},
               {tag:None for tag in METHODS})
    rows,checks = [],[]
    with D.simulator(archive,archive.parent/"distilbert") as (ex,docs,tools):
        e._save_json("execution.json",dict(version=key[0],train_run=b["run_id"],
            reference_sha=key[-1],methods=METHODS,controls=REFS,cap=D.LIMIT,tools=tools,
            archive=T.DIGEST,revision=key[1],seed=seed,fold=fold))
        state = sha([key,tools,[x.affine_id for x in maps.values()],file_sha(e.dir/"logit.npz")])
        for did,group in sorted(groups.items()):
            path = out/("dialog_"+sha([state,did])+".json")
            if resume and path.exists():
                saved = json.loads(path.read_text())
            else:
                start = perf_counter()
                policy = Policy(e,tools,gates,maps)
                batch = [dict(dialog(ex,docs[did],policy,tag),model=model,group=group,fold=fold,
                              seed=seed,run_id=e.run_id) for tag in METHODS]
                saved = dict(rows=batch,generations=policy.generations,elapsed=perf_counter()-start)
                G.atomic(path,saved)
            batch = saved["rows"]
            if ([r["method"] for r in batch]!=list(METHODS) or
                any((r["dialog"],r["model"],r["fold"],r["seed"],r["group"])!=
                    (did,model,fold,seed,group) for r in batch)):
                raise ValueError("invalid dialogue checkpoint")
            old = reference[did,"baseline"]
            check = ("details","success","strict_success","caps","invalid","matches","predictions")
            checks.append(dict(model=model,fold=fold,dialog=did,elapsed=saved["elapsed"],
                generations=saved["generations"],baseline_same=all(batch[0][k]==old[k] for k in check)))
            rows.extend(dict(r,source=72) for r in batch)
            rows.extend(dict(reference[did,m],source=61) for m in REFS)
            _csv(out/f"progress_{model.split('/')[-1]}_{fold}.csv",checks)
    e._save_json("dialogues.json",rows)
    e._save_json("replay.json",checks)
    e._mark("transfer")
    e.report(conclusion=f"№72 · {model}, {len(checks)} диалогов. Расхождения базы с №61 — "
             f"{sum(not x['baseline_same'] for x in checks)}.",
             next_step="Сопоставить парный успех, ошибки аргументов, повторные действия и пропуски.")
    return dict(rows=rows,checks=checks,run_id=e.run_id)


def annotate(r):
    calls = r["details"]
    return dict(r,missing=sum(x["predicted"] is None for x in calls),
        extra=sum(x["gold"] is None for x in calls),
        wrong_name=sum(x["gold"] is not None and x["predicted"] is not None
                       and not x["name"] for x in calls),
        args_different=sum(x["name"] and not x["exact_args"] for x in calls),
        same_name_unmatched=sum(x["name"] and not x["matched"] for x in calls),
        exceptions=sum(x["exception"] for x in calls),cap_dialog=int(r["caps"]>0))


def export(out,rows,checks):
    import numpy as np
    df,summary,contrasts = D.aggregate([annotate(r) for r in rows])
    if df.duplicated(["model","dialog","method"]).any():
        raise ValueError("duplicate dialogue")
    for record in summary:
        q = df[df.model==record["model"]]
        if record["group"]!="all":
            q = q[q.group==record["group"]]
        q = q[q.method==record["method"]]
        record["source"] = int(q.source.iloc[0])
        for col in ("missing","extra","wrong_name","args_different","same_name_unmatched","exceptions",
                    "cap_dialog","proposed_repeats","executed_repeats","retries","blocked"):
            record[col] = None if q[col].isna().all() else int(q[col].sum())
    for model,d in df.groupby("model"):
        p = d.pivot(index="dialog",columns="method",values="success").astype(float)
        for tag in METHODS:
            ref = tag.removesuffix("_guard").removesuffix("_retry")
            if ref==tag:
                continue
            delta = (p[tag]-p[ref]).values
            ix = np.random.default_rng(6101).integers(len(delta),size=(5000,len(delta)))
            lo,hi = np.quantile(delta[ix].mean(1),[.025,.975])
            if ref!="baseline":
                contrasts.append(dict(model=model,group="all",method=tag,reference=ref,
                    diff=delta.mean(),low=lo,high=hi,fixed=int((delta>0).sum()),broken=int((delta<0).sum())))
    _csv(out/"dialogues.csv",df.to_dict("records"))
    _csv(out/"calls.csv",[dict(x,model=r["model"],method=r["method"],dialog=r["dialog"])
                          for r in rows for x in r["details"]])
    _csv(out/"comparisons.csv",contrasts)
    _csv(out/"replay61.csv",checks)
    _csv(out/"summary.csv",summary)
    return pd.DataFrame(summary)


def run72(*,root=None,source=None,models=(B.Q25,B.Q3),resume=True):
    store = Store(root)
    out = store.results/"ijcai/72"
    out.mkdir(parents=True,exist_ok=True)
    archive = Path(source) if source else store.root/"data/cache/transfer/tooltalk.zip"
    blocks,_ = C.previous(root)
    obs = C.data(root,archive)
    version = sha([B.version(),file_sha(Path(__file__)),T.DIGEST])
    plans = []
    for model in models:
        for fold in B.FOLDS:
            b, = [v for v in blocks if (v["model"],v["fold"],v["seed"])==(model,fold,B.SEEDS[0])]
            train,test = C.split(obs,fold)
            ref,digest = previous(out.parent,b,{k["dialog"] for k,_ in test})
            key = [version,B.revision(model),model,fold,b["run_id"],b["split"],digest]
            plans.append((b,train,test,ref,key))
    rows,checks = [],[]
    for b,train,test,ref,key in plans:
        result = N.checkpoint(out,key,lambda:block(b,root,out,archive,train,test,ref,key,resume),resume)
        rows.extend(result["rows"])
        checks.extend(result["checks"])
        tab = export(out,rows,checks)
    if len(checks)!=78*len(models) or len(rows)!=len(checks)*(len(METHODS)+len(REFS)):
        raise ValueError("missing dialogue")
    G.atomic(out/"complete.json",dict(version=version,models=models,dialogs=len(checks),
        mismatches=sum(not x["baseline_same"] for x in checks),sha=file_sha(out/"summary.csv")))
    return tab
