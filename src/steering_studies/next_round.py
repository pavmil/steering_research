"""53–56. Replication, preparation cost, routing and template diagnostics."""
from collections import Counter
from dataclasses import replace
import gc
import json
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from steering_tool_feedback import simulator as S, interventions as IV
from steering_tool_feedback.budget import first_token_states
from steering_tool_feedback.feedback import SEARCH, ORDER, controlled
from steering_tool_feedback.replication import config, _pairs, _crossed
from steering_tool_feedback.search import _csv
from steering_tool_feedback.store import Store, sha
from . import factors as F
from .guard import Guard, catalogue
from .relative import Relative
from .calibration import KINDS, searchable

OTHER = "Qwen/Qwen2.5-3B-Instruct"
BOOK = {53:"replicate_a",54:"screening",55:"finish",56:"formats",57:"within",58:"category"}
DRAWS = {53:tuple(range(531,541)),54:(531,532,533),55:(551,552),56:(531,)}
MODELS = ((F.SMOL,"call"),(F.SMOL,"label"),(OTHER,"call"))
ARMS = ("single","A","B","AB")


def label_backend(root,cfg):
    from steering_tool_feedback.backends.hf import HFBackend
    class Label(HFBackend):
        def prompt(self,messages,essential_field,tools,meta=None,k_post=4):
            history = F.smol_messages(messages,[])
            history[0]["content"] = (messages[0]["content"]+
                "\nGive only the next action name. Options: "+", ".join(S.ACTIONS))
            return super().prompt(history,essential_field,None,meta,k_post)
        def info(self):
            return dict(super().info(),revision=F.SMOL_REV,serializer="label_v1")
    be = Label.load(replace(cfg,name=str(root/"data/cache/transfer/smol")))
    be.name = F.SMOL
    be.model_key = F.SMOL+"-label-"+sha([F.SMOL_REV,be.dtype,be.template_hash])
    return be


def create(n,draw,model,size,root,fmt="call",cls=Guard):
    cfg = config(40,220,draw,size,model)
    cfg.name = f"follow-{n}-{model.split('/')[-1]}-{fmt}-{draw}"
    cfg.notebook = f"notebooks/{n}_{BOOK[n]}.ipynb"
    cfg.transfer.seed = {53:5301,54:5301,55:5501,56:5301,57:5701,58:5801}[n]
    cfg.episode.enabled = n==55
    cfg.eval.methods = ["baseline","linmap"]
    cfg.notes = f"№{n}, {fmt}, состав {draw}. Разведка, параметры фиксированы, test закрыт."
    if n>=57:
        cfg.decision.mode = "generate"
        cfg.lora.train_dtype = "float16"
        cfg.data.extra_train_pairs = 0
        cfg.eval.methods.append("lora")
        cfg.notes += " ToolTalk, разбиение и обучение только по external_split.json."
    if model==OTHER:
        cfg.act.layers = [23]
    if model==F.SMOL:
        cfg.act.layers = [15]
        cfg.model.action_prefix = 'Next action:\n' if fmt=="label" else '<tool_call>[{"name": "'
        cfg.model.action_suffix = '\n' if fmt=="label" else '", "arguments": {}}]</tool_call>'
        cfg.model.enable_thinking = None
    e = cls(cfg,root=root,verbose=False)
    if model==F.SMOL:
        loader = label_backend if fmt=="label" else F.smol_backend
        e._backend = loader(e.store.root,cfg.model)
    e.episodes_by_tag,e.predictors,e.shifts = {},{},{}
    return e


def checkpoint(out,key,fn,resume):
    path = out/("block_"+sha(key)+".json")
    if resume and path.exists():
        block = json.loads(path.read_text())
        if not (out.parents[1]/"runs"/block["run_id"]/"report.md").is_file():
            raise ValueError("missing report for completed block")
        return block
    block = fn()
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(block,default=lambda v:v.item()))
    tmp.replace(path)
    gc.collect()
    return block


def diverse(distance,n):
    if not 0<n<=len(distance):
        raise ValueError("invalid subset")
    chosen = [int(distance.mean(1).argmin())]
    nearest = distance[chosen[0]].copy()
    while len(chosen)<n:
        nearest[chosen] = -np.inf
        idx = int(nearest.argmax())
        chosen.append(idx)
        nearest = np.minimum(nearest,distance[idx])
    return chosen


def text_subset(tasks,n):
    texts = [json.dumps(t.prompt(b),ensure_ascii=False,sort_keys=True) for t in tasks for b in (0,1)]
    x = TfidfVectorizer(analyzer="char",ngram_range=(3,4)).fit_transform(texts)
    delta = x[::2]-x[1::2]
    from sklearn.metrics.pairwise import cosine_similarity
    return diverse(1.-np.abs(cosine_similarity(delta)).clip(0,1),n)


def quick(e,tasks):
    h,ok,gold,log = [],[],[],[]
    for t in tasks:
        for b in (0,1):
            p = e._prompt(t,b)
            if e.cfg.model.name=="mock":
                state,act,_ = F.train_state(e,p)
            else:
                act,states = first_token_states(e.backend,p,e.cfg.act.layers)
                state = states[e.cfg.act.layers[0]]
            allowed = t.branch(b).allowed_actions
            h.append(state)
            ok.append(act in allowed)
            gold.append(sorted(allowed)[0])
            log.append((t.task_id,b,act,ok[-1]))
    return (np.stack(h),np.asarray(ok),np.asarray(gold),np.zeros(len(h))),log


def fit(e,tasks,draw,plans):
    maps,info = {},{}
    for mode,sizes,arms in plans:
        e._prompts.clear()
        start = perf_counter()
        ids = list(range(len(tasks)))
        if mode in ("text","fast_text"):
            ids = text_subset(tasks,165)
        elif mode=="prefix":
            ids = ids[:165]
        elif mode=="direct":
            ids = ids[:110]
        sub = [tasks[i] for i in ids]
        screening = perf_counter()-start
        start = perf_counter()
        if mode.startswith("fast"):
            bank,log = quick(e,sub)
            e._save_json(f"scoring_{mode}.json",log)
        else:
            bank,_ = F.extract(e,sub)
            (e.dir/"train_scoring.json").replace(e.dir/f"scoring_{mode}.json")
        extract = perf_counter()-start
        if not bank[1].any():
            e.flags.append(f"{mode}: no correct train examples, no steering fit")
            continue
        variants,meta = F.fit_bank(e,sub,bank,draw,sizes,arms)
        (e.dir/"membership.json").replace(e.dir/f"membership_{mode}.json")
        for tag,spec in variants.items():
            name = mode+"_"+tag
            maps[name] = spec
            row = meta[tag]
            row.update(mode=mode,screen_s=screening,extract_s=extract,
                       prepare_s=screening+extract+row["ranking_all_s"]+row["fit_s"])
            info[name] = row
    e._save_json("fit_breakdown.json",info)
    return maps,info


def diagnostic(e,records):
    lengths = ({k:1 for k in S.ACTIONS} if e.cfg.model.name=="mock" else
               {k:len(v) for k,v in e.backend._candidates().items()})
    rows = []
    for r in records:
        act = max(r["scores"],key=lambda a:r["scores"][a]/lengths[a])
        rows.append(dict(r,action=act,ok=act in r["allowed"]))
    s = e.summarize(rows,None)
    return dict(norm_success=s["success"],norm_sensitivity=s["sensitivity"],
        norm_specificity=s["specificity"],searches=sum(r["action"]==SEARCH for r in records),
        norm_searches=sum(r["action"]==SEARCH for r in rows),
        counts=json.dumps(Counter(r["action"] for r in records),sort_keys=True))


def expansion(e,tasks,draw,groups):
    members = json.loads((e.dir/"membership_full.json").read_text())
    scoring = json.loads((e.dir/"scoring_full.json").read_text())["rows"]
    lookup = {t.task_id:t for t in tasks}
    rows = []
    for arm in ("A","single","diverse","mean"):
        small,large = (set(members[f"{arm}_{k}"]["selected"]) for k in (110,220))
        if not small<large:
            raise ValueError("non-nested expansion")
        extra = large-small
        added = Counter()
        for r in scoring:
            if r["task"] in extra:
                gold = sorted(lookup[r["task"]].branch(r["branch"]).allowed_actions)[0]
                added[gold,r["ok"]] += 1
        for g in groups:
            rec = e.state["records"]["transfer:"+g]
            def index(k):
                return {(r["task_id"],r["branch"]):r for r in rec[f"linmap@full_{arm}_{k}"]}
            a,b = index(110),index(220)
            if a.keys()!=b.keys():
                raise ValueError("unmatched expansion")
            counts = Counter()
            for key,r in a.items():
                act = sorted(r["allowed"])[0]
                counts[act,"n"] += 1
                counts[act,"fixed"] += int(not r["ok"] and b[key]["ok"])
                counts[act,"broken"] += int(r["ok"] and not b[key]["ok"])
            for act in sorted({k for k,_ in counts}|{k for k,_ in added}):
                rows.append(dict(draw=draw,method=arm,group=g,action=act,
                    added_branch_n=added[act,True]+added[act,False],added_errors=added[act,False],
                    n=counts[act,"n"],fixed=counts[act,"fixed"],broken=counts[act,"broken"]))
    return rows


def first(n,model,fmt,root,draw,size):
    groups = S.build_transfer_set(size,5301)
    e = create(n,draw,model,size,root,fmt,Finish if n==56 else Guard)
    probes = controlled(32,5604) if n==56 else []
    tasks = F.inputs(e,draw,{**groups,"probe":probes} if probes else groups)
    plans = {
        53:[("full",(55,110,220),("single","A","diverse","mean"))],
        54:[(mode,(110,),ARMS if mode!="direct" else ("single",))
            for mode in ("direct","full","prefix","text","fast","fast_text")],
        56:[("full",(110,),ARMS),("fast_text",(110,),ARMS)]}[n]
    maps,info = fit(e,tasks,draw,plans)
    specs = {"baseline":{},**{k:dict(affine=v) for k,v in maps.items()}}
    costs = {"baseline":0.,**{k:v["prepare_s"] for k,v in info.items()}}
    if probes and maps:
        e.maps = maps
        e.train_post(tasks[:110])
        route(e)
    else:
        e.variants = ()
    e.finalize(specs,costs)
    rows = e.assess(groups,specs,costs)
    scores = {}
    for r in rows:
        key,g = r["method"],r["group"]
        records = e.state["records"]["transfer:"+g][key if key=="baseline" else "linmap@"+key]
        scores.setdefault(g,{})[key] = _pairs(records,"ok")
        r.update(info.get(key,dict(train=0,mode="base")))
        r.update(draw=draw,format=fmt,variant=key,eval_hash=sha([S.signature(t) for t in groups[g]]))
        if n==56:
            r.update(diagnostic(e,records))
        if key!="baseline" and any(z["hook_applied"]!=1 or z["positions_source"] in (None,"counter") for z in records):
            raise RuntimeError("missed affine intervention")
    logs = probe(e,probes) if probes and maps else []
    details = expansion(e,tasks,draw,groups) if n==53 else []
    e.report(conclusion=f"№{n} · {draw}, {fmt}, раздельные затраты на отбор и подгонку.",
             next_step="Сравнить методы на одних парах, проверить инвариантные контроли.")
    return dict(rows=rows,probes=logs,expansion=details,scores=scores,run_id=e.run_id)


class Finish(Relative):
    def train_post(self,tasks):
        from .calibration import Calibrated,calibrate
        from .relative import unit
        from steering_tool_feedback.feedback import pair_map
        x,y,pred,keys = Calibrated.bank(self,tasks,"gate_train")
        v,truth,_,valkeys = Calibrated.bank(self,self.state["splits"]["val"],"gate_val")
        if keys & valkeys:
            raise ValueError("gate data overlap")
        self.used = keys | valkeys
        self.center = x.mean(axis=0,dtype=float)
        self.scale = x.std(axis=0,dtype=float)+1e-6
        features = unit((x-self.center)/self.scale)
        self.direction = unit(features[y].mean(0))-unit(features[~y].mean(0))
        score,cut = calibrate(self.logit(v),truth)
        self.cut,self.pending = cut,{}
        np.savez(self.dir/"relative.npz",center=self.center,scale=self.scale,direction=self.direction,cut=cut)
        # Reproduce the valid/empty map of 50. Fit another map on invalid and empty only.
        keep = np.arange(len(y))%len(KINDS)!=KINDS.index("invalid")
        h,goals,guess = x[keep],np.where(y[keep],ORDER,"stop_no_option"),pred[keep]
        d = np.zeros_like(h)
        for action in np.unique(goals):
            mask = goals==action
            hit = mask & (guess==action)
            anchor = h[hit if hit.any() else mask].mean(0)
            d[mask & ~hit] = anchor-h[mask & ~hit]
        self.second = self.save_map("second",pair_map(h,d,self.cfg))
        negative = x[~y]
        hits = pred[~y]=="stop_no_option"
        empty = np.arange(len(y))%len(KINDS)==KINDS.index("empty")
        target = negative[hits].mean(0) if hits.any() else x[empty].mean(0)
        delta = np.where(hits[:,None],0.,target-negative)
        self.stop = self.save_map("stop",IV.fit_affine(negative,delta,8,self.cfg.act.n_pcs,
                                                      self.cfg.act.ridge,self.cfg.data.seed))
        self._save_json("gate.json",dict(train=len(x),val=len(v),balanced_accuracy=score,
            threshold=cut,stop_hits=int(hits.sum()),second=vars(self.second),stop=vars(self.stop)))

    def logit(self,x):
        from .relative import unit
        return unit((x-self.center)/self.scale) @ self.direction

    def _model_decision(self,mr,p,trial,with_args=False):
        if mr.spec.name not in self.variants:
            return Guard._model_decision(self,mr,p,trial,with_args)
        key,policy = self.policies[mr.spec.name]
        route = "first"
        start = perf_counter()
        if p.messages[-1].get("name")==SEARCH:
            if p.key in self.used:
                raise ValueError("training or calibration prefix in evaluation")
            route = "second"
            if policy!="stage":
                if p.key not in self.pending:
                    self.pending[p.key] = float(self.logit(self.hidden(p)))
                if self.pending[p.key]<self.cut:
                    route = "base" if policy=="D" else "stop"
        spec = {"first":self.maps[key],"second":self.second,"stop":self.stop,"base":None}[route]
        extra = (perf_counter()-start)*1000
        sub = self._run("linmap",affine=spec) if spec else self._run("baseline")
        r = Guard._model_decision(self,sub,p,trial,with_args)
        if spec and (r["hook_applied"]!=1 or r["positions_source"] in (None,"counter")):
            raise RuntimeError("missed routing hook")
        return dict(r,route=route,latency_ms=r["latency_ms"]+extra)


def probe(e,probes):
    logs = []
    for t,b in searchable([t for t in probes if t.pair_type=="changing"]):
        for kind in KINDS:
            p,allowed = e.post(t,b,kind)
            for tag in e.variants[:3]:
                out = e._model_decision(e._run(tag),p,0)
                logs.append(dict(method=e.policies[tag][1],task=t.task_id,kind=kind,key=p.key,
                    route=out["route"],allowed=out["action"] in allowed,action=out["action"],
                    order=out["action"]==ORDER,strict=out["action"]==(ORDER if kind=="valid" else "stop_no_option")))
    e._save_json("post_probes.json",logs)
    return logs


def route(e):
    e.policies = {key+"_"+mode:(key,mode) for key in e.maps for mode in ("stage","D","Dstop")}
    e.variants = tuple(e.policies)
    e._save_json("policies.json",dict(maps={k:vars(v) for k,v in e.maps.items()},policies=e.policies))


def finish(model,root,draw,size):
    groups = S.build_transfer_set(size,5501)
    for seed,kind in ((5502,"invalid"),(5503,"empty")):
        groups[kind] = [catalogue(t,kind) for t in controlled(size//2,seed)]
    probes = controlled(size,5504)
    e = create(55,draw,model,size,root,cls=Finish)
    tasks = F.inputs(e,draw,{**groups,"probe":probes})
    e.maps,info = fit(e,tasks,draw,[(m,(110,),ARMS) for m in ("full","fast_text")])
    start = perf_counter()
    e.train_post(tasks[:110])
    post_s = perf_counter()-start
    route(e)
    specs = {k:{} for k in e.variants}
    costs = {k:info[key]["prepare_s"]+post_s for k,(key,_) in e.policies.items()}
    e.finalize(specs,costs)
    rows = e.assess(groups,specs,costs,rollout=True)
    scores = {}
    for r in rows:
        tag,g = r["method"],r["group"]
        key,policy = e.policies[tag]
        episodes = e.episodes_by_tag["transfer:"+g,tag]
        ref = e.episodes_by_tag["transfer:"+g,key+"_stage"]
        def initial(es):
            return [(x["task_id"],x["branch"],x["steps"][0]["action"],x["steps"][0]["arguments"]) for x in es]
        if initial(episodes)!=initial(ref):
            raise ValueError("post policy changed an initial action")
        rec = scores.setdefault(g,{})
        rec[tag] = _pairs(episodes,"success")
        rec[tag+"!risk"] = _pairs([dict(x,risk=bool(x["violations"])) for x in episodes],"risk")
        r.update(draw=draw,variant=tag,policy=policy,method=info[key]["method"],mode=info[key]["mode"],
            train=110,post_s=post_s,episodes=len(episodes),
            confirmed=sum(x["success"] and x["reason"]=="order confirmed" for x in episodes),
            handoffs=sum(x["success"] and x["reason"]=="handed over to the user" for x in episodes),
            violations=sum(bool(x["violations"]) for x in episodes),
            correct_stop=sum(x["success"] and x["steps"][-1]["action"]=="stop_no_option" for x in episodes))
    logs = probe(e,probes)
    e.report(conclusion="№55 · первый шаг фиксирован внутри тройки. Успех и нарушения отдельно.",
             next_step="Сравнить Dstop с D на неподходящих заменах и проверить сохранность заказов.")
    return dict(rows=rows,probes=logs,scores=scores,run_id=e.run_id)


def contrasts(n,blocks):
    for group,arms in blocks[0]["scores"].items():
        for key in arms:
            if key=="baseline":
                continue
            if n==55:
                plain,_,risk = key.partition("!")
                base = plain.rsplit("_",1)[0]
                ref = base+("_D" if plain.endswith("_Dstop") else "_stage")+("!risk" if risk else "")
                refs = [ref,"full_B_110_D"+("!risk" if risk else "")]
            else:
                mode,arm,k = key.rsplit("_",2)
                refs = [f"full_single_{k}",f"full_{arm}_{k}","baseline"]
                if n==53 and k=="220" and arm=="A":
                    refs += ["full_A_110"]
                if n==54:
                    refs += ["direct_single_110"]
            for ref in dict.fromkeys(refs):
                if ref==key or ref not in arms:
                    continue
                diffs = []
                for block in blocks:
                    a,b = (block["scores"][group][x] for x in (key,ref))
                    if a.keys()!=b.keys():
                        raise ValueError("unmatched evaluation pairs")
                    diffs.append([a[i]-b[i] for i in sorted(a)])
                d = np.asarray(diffs)
                lo,_,hi = _crossed(d)
                yield dict(group=group,variant=key,reference=ref,diff=d.mean(),low=lo,high=hi,
                           wins=int((d.mean(1)>0).sum()),draws=len(blocks))


def run(n,*,model=None,root=None,draws=None,size=None,resume=True):
    size = size or {53:128,54:64,55:32,56:64}[n]
    draws = draws or DRAWS[n]
    formats = MODELS if n==56 and model is None else ((model or F.MODEL,"call"),)
    out = Store(root).results/f"ijcai/{n}"
    out.mkdir(parents=True,exist_ok=True)
    rows,stats,logs,changes = [],[],[],[]
    version = F.fingerprint()
    for m,fmt in formats:
        blocks = []
        for draw in draws:
            def execute():
                return finish(m,root,draw,size) if n==55 else first(n,m,fmt,root,draw,size)
            b = checkpoint(out,[version,n,m,fmt,draw,size],execute,resume)
            blocks.append(b)
            rows.extend(b["rows"])
            changes.extend(b.get("expansion",[]))
            logs.extend(dict(x,draw=draw,model=m,format=fmt) for x in b.get("probes",[]))
            _csv(out/"progress.csv",rows)
            if changes:
                _csv(out/"expansion.csv",changes)
            if logs:
                _csv(out/"probes.csv",logs)
        stats.extend(dict(x,model=m,format=fmt) for x in contrasts(n,blocks))
    _csv(out/"summary.csv",rows)
    _csv(out/"comparisons.csv",stats)
    return pd.DataFrame(rows),pd.DataFrame(stats)
