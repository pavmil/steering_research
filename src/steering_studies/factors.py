"""49/51. Fixed factorial comparisons with a shared pool of train-only scores."""
from collections import Counter
from dataclasses import replace
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import rankdata

from steering_tool_feedback import simulator as S
from steering_tool_feedback.steering import ActivationRecorder
from steering_tool_feedback.ijcai_runs import _check_groups
from steering_tool_feedback.replication import MODEL, config, _pairs
from steering_tool_feedback.search import _csv
from steering_tool_feedback.store import Store, sha, file_sha
from .guard import Guard
from .sampling import average, linear, compare

SMOL = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
SMOL_REV = "31b70e2e869a7173562077fd711b654946d38674"
BOOK = {49:"49_factors",50:"50_relative",51:"51_smollm",52:"52_tooltalk"}
ARMS = ("single","A","B","C","AB","AC","BC","ABC")
POOL = 330
DRAWS = (491,492,493,494,495)


def smol_messages(messages,tools):
    """Smol's stock ChatML renderer reads content only. Serialize each prior call explicitly."""
    out = []
    for msg in messages:
        text = msg.get("content") or ""
        if msg.get("tool_calls"):
            text += "<tool_call>"+json.dumps([c["function"] for c in msg["tool_calls"]])+"</tool_call>"
        if msg["role"]=="system":
            text += ('\nRespond using <tool_call>[{"name": "FUNCTION", "arguments": {}}]</tool_call>.'
                     +' Available functions: '+json.dumps(tools,ensure_ascii=False))
        out.append(dict(role=msg["role"],content=text))
    return out


def smol_backend(root,cfg):
    from steering_tool_feedback.backends.hf import HFBackend
    class SmolBackend(HFBackend):
        def prompt(self,messages,essential_field,tools,meta=None,k_post=4):
            return super().prompt(smol_messages(messages,tools),essential_field,None,meta,k_post)
        def info(self):
            return dict(super().info(),revision=SMOL_REV,serializer="explicit_tool_calls_v1")
    path = root/"data/cache/transfer/smol"
    be = SmolBackend.load(replace(cfg,name=str(path)))
    be.name = SMOL
    be.model_key = SMOL+"-"+sha([SMOL_REV,be.dtype,be.template_hash,"explicit_tool_calls_v1"])
    return be


def study(number,draw,model,size,root,cls=Guard):
    cfg = config(40,220,draw,size,model)
    cfg.name = f"transfer-{number}-{model.split('/')[-1]}-{draw}"
    cfg.notebook = "notebooks/"+BOOK[number]+".ipynb"
    cfg.transfer.seed = {49:4901,50:5001,51:4901,52:5201}[number]
    cfg.episode.enabled = number==50
    cfg.eval.methods = ["baseline","linmap"]
    cfg.notes = f"№{number} · train {draw}, пул {POOL}, перенос без подбора. Test закрыт."
    if number==52:
        cfg.decision.mode = "generate"
        cfg.notes += " ToolTalk, свободная генерация имени после префикса вызова. Train использует scored."
    if model==SMOL:
        cfg.act.layers = [15]
        cfg.model.action_prefix = '<tool_call>[{"name": "'
        cfg.model.action_suffix = '", "arguments": {}}]</tool_call>'
        cfg.model.enable_thinking = None
    exp = cls(cfg,root=root,verbose=False)
    if model==SMOL:
        exp._backend = smol_backend(exp.store.root,cfg.model)
    exp.episodes_by_tag,exp.predictors,exp.shifts = {},{},{}
    return exp


def inputs(exp,draw,groups):
    exp.data()
    pilot = exp.state["tasks"][:exp.cfg.data.n_tasks]
    tasks = [t for t in S.extra_v3_pairs(pilot,draw,POOL) if t.pair_type=="changing"]
    if len(tasks)!=POOL:
        raise ValueError("short training pool")
    splits = exp.state["splits"]
    splits["train"] = tasks
    exp.state["tasks"] = sum(splits.values(),[])
    summary = exp.state["data_summary"]
    for k,attr in (("by_type","pair_type"),("by_domain","domain"),("by_position","critical_step_position")):
        summary[k] = dict(Counter(getattr(t,attr) for t in exp.state["tasks"]))
    summary.update(train_draw=draw,n_tasks=len(exp.state["tasks"]),splits={k:len(v) for k,v in splits.items()},
                   data_hash=sha([S.signature(t) for t in exp.state["tasks"]]))
    exp._save_json("data.json",summary)
    _check_groups(exp,groups)
    exp._save_json("fixed_train.json",[(t.task_id,S.signature(t)) for t in tasks])
    exp.store.cache_root = exp.dir/"cache"
    exp.setup()
    return tasks


def train_state(exp,p):
    be,layer = exp.backend,exp.cfg.act.layers[0]
    if exp.cfg.model.name=="mock":
        scores = be.decide(p,"scored",None,0.,0).scores
        h = be.record_call_point(p,[layer])[layer]
    else:
        ids = p.prepared.input_ids
        rec = ActivationRecorder(be.model,[layer],last_only=True)
        prefix = be._system_prefix(ids,p.messages,p.tools,None)
        scores,_ = be.score_actions(ids,None,prefix=prefix,recorder=rec)
        h = rec.raw(layer)[-1].copy()
    probabilities = np.sort(softmax(list(scores.values())))
    if not np.isfinite(probabilities).all() or not np.isfinite(h).all():
        raise ValueError("nonfinite train states or scores")
    return h,max(scores,key=scores.get),float(probabilities[-1]-probabilities[-2])


def extract(exp,tasks):
    t0 = perf_counter()
    x,ok,gold,gap,log = [],[],[],[],[]
    for task in tasks:
        for b in (0,1):
            h,action,margin = train_state(exp,exp._prompt(task,b))
            allowed = task.branch(b).allowed_actions
            x.append(h)
            ok.append(action in allowed)
            gold.append(sorted(allowed)[0])
            gap.append(margin)
            log.append(dict(task=task.task_id,branch=b,action=action,ok=ok[-1],margin=margin))
    elapsed = perf_counter()-t0
    exp._save_json("train_scoring.json",dict(seconds=elapsed,rows=log))
    return (np.stack(x),np.asarray(ok),np.asarray(gold),np.asarray(gap)),elapsed


def orderings(bank):
    h,ok,_,gap = bank
    delta = (h[::2]-h[1::2]).astype(float)
    unit = delta/np.maximum(np.linalg.norm(delta,axis=1,keepdims=True),1e-12)
    distance = 1.-np.abs(unit@unit.T).clip(0,1)
    n = len(delta)
    errors = (~ok).reshape(n,2).sum(1)
    uncertainty = rankdata(-gap.reshape(n,2).min(1))/n
    anchors = np.flatnonzero(errors<2)
    if not len(anchors):
        raise ValueError("base model has no correct branches")
    def select(arm):
        if arm in ("single","mean"):
            return list(range(n))
        # A = diversity + bagging, B = preferential diversity on mistakes, C = small probability gap.
        diverse = "A" in arm or "B" in arm or arm=="diverse"
        nearest = np.ones(n)
        used = np.zeros(n,bool)
        chosen = []
        for j in range(n):
            score = nearest.copy() if diverse else np.zeros(n)
            if "B" in arm:
                score += 1.1*(errors>0)
            if "C" in arm:
                score += uncertainty
            # Retain correct anchors for estimating target centroids.
            if "B" in arm and j%5==0 and (~used[anchors]).any():
                score[errors==2] = -np.inf
            if j==0 and "B" not in arm and "C" not in arm:
                score = 1.-distance.mean(1)
            score[used] = -np.inf
            i = int(score.argmax())
            chosen.append(i)
            used[i] = True
            nearest = np.minimum(nearest,distance[i])
        return chosen
    return {k:select(k) for k in (*ARMS,"diverse","mean")}


def fit_bank(exp,tasks,bank,draw,sizes,arms):
    h,ok,gold,_ = bank
    start = perf_counter()
    orders = orderings(bank)
    rank_s = perf_counter()-start
    maps,metadata,membership = {},{},{}
    for n in sizes:
        for arm in arms:
            tag = f"{arm}_{n}"
            ids = sorted(orders[arm][:n])
            # A correction needs at least one correct branch inside its own subset.
            # Reserve the first available positive anchor only in the degenerate case.
            y = ok.reshape(-1,2).any(1)
            if not y[ids].any():
                ids = sorted(orders[arm][:n-1]+[int(np.flatnonzero(y)[0])])
            tick = perf_counter()
            bags = [ids]
            if "A" in arm or arm=="mean":
                rng = np.random.default_rng([draw,n,4901])
                bags = [sorted(rng.choice(ids,4*n//5,replace=False).tolist()) for _ in range(5)]
                for bag in bags:
                    if not y[bag].any():
                        bag[-1] = next(i for i in ids if y[i])
                        bag.sort()
                am = average([linear(h,ok,gold,bag,exp.cfg) for bag in bags],rank=8)
            else:
                am = linear(h,ok,gold,ids,exp.cfg)
            fit_s = perf_counter()-tick
            maps[tag] = exp.save_map(tag,am)
            membership[tag] = dict(selected=[tasks[i].task_id for i in ids],
                bags=[[tasks[i].task_id for i in bag] for bag in bags])
            metadata[tag] = dict(train=n,method=arm,draw=draw,fit_s=fit_s,ranking_all_s=rank_s,pool_n=len(tasks),
                selection_hash=sha([S.signature(tasks[i]) for i in ids]),
                pool_hash=sha([S.signature(t) for t in tasks]),
                errors=int((~ok.reshape(-1,2)[ids]).sum()),unique=len(set().union(*bags)))
    exp._save_json("membership.json",membership)
    return maps,metadata


def _draw(number,model,root,draw,groups,size,sizes):
    exp = study(number,draw,model,size,root)
    tasks = inputs(exp,draw,groups)
    bank,elapsed = extract(exp,tasks)
    maps,meta = fit_bank(exp,tasks,bank,draw,sizes,(*ARMS,"diverse","mean"))
    specs = {"baseline":{},**{k:{"affine":v} for k,v in maps.items()}}
    costs = {k:None for k in specs}
    costs["baseline"] = 0.
    exp.finalize(specs,costs)
    rows = exp.assess(groups,specs,costs)
    pairs = {}
    for row in rows:
        key,g = row["method"],row["group"]
        row.update(draw=draw,pool_s=elapsed,transfer_hash=sha([S.signature(t) for t in groups[g]]))
        if key=="baseline":
            row.update(train=0,fit_s=0.)
            continue
        row.update(meta[key])
        records = exp.state["records"]["transfer:"+g]["linmap@"+key]
        pairs.setdefault(g,{})[key] = _pairs(records,"ok")
    exp.report(conclusion=f"№{number} · {draw}, зафиксированные комбинации, стоимость пула отдельно.",
               next_step="Сравнить ABC с single на 110 парах на новых требованиях, учесть разброс.")
    return dict(rows=rows,pairs=pairs,run_id=exp.run_id)


def fingerprint():
    src = Path(__file__).parent.parent
    return sha([(str(f.relative_to(src)),file_sha(f)) for f in sorted(src.glob("steering*/*.py"))])


def run(number=49,*,model=None,root=None,draws=None,size=64,sizes=None,resume=True):
    if number not in (49,51):
        raise ValueError("expected study 49 or 51")
    model = model or (MODEL if number==49 else SMOL)
    draws = draws or (DRAWS if number==49 else DRAWS[:3])
    sizes = sizes or ((55,110,220) if number==49 else (110,))
    out = Store(root).results/f"ijcai/{number}"
    out.mkdir(parents=True,exist_ok=True)
    groups = S.build_transfer_set(size,4901)
    version = fingerprint()
    blocks = []
    for draw in draws:
        path = out/f"{draw}_{sha([version,number,model,draw,size,sizes])}.json"
        if resume and path.exists():
            block = json.loads(path.read_text())
            if not (out.parents[1]/"runs"/block["run_id"]/"report.md").exists():
                raise RuntimeError("missing archived block")
        else:
            block = _draw(number,model,root,draw,groups,size,sizes)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(block,default=lambda v:v.item()))
            tmp.replace(path)
        blocks.append(block)
        rows = [r for part in blocks for r in part["rows"]]
        _csv(out/"progress.csv",rows)
        gc.collect()
    stats = compare(blocks)
    _csv(out/"summary.csv",rows)
    _csv(out/"comparisons.csv",stats)
    if number==51 and model==SMOL:
        qwen = out.parent/"49/summary.csv"
        if qwen.exists():
            ids = ["draw","train","group","method","pool_hash","transfer_hash"]
            q = pd.read_csv(qwen)
            p = pd.DataFrame(rows)
            same = p[p.train==110].merge(q[(q.model==MODEL)&(q.train==110)],on=ids,
                    suffixes=("_smol","_qwen"),validate="one_to_one")
            if len(same)==len(p[p.train==110]) and len(same):
                _csv(out/"matched.csv",same.to_dict("records"))
    return pd.DataFrame(rows),pd.DataFrame(stats)
