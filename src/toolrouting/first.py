"""67. Factorial check of first-step errors and post-search termination."""
from collections import Counter
import json
from time import perf_counter

import numpy as np
import pandas as pd

from steering_tool_feedback.feedback import SEARCH,ORDER
from steering_tool_feedback.replication import _crossed
from steering_paper.stop_transfer import start_actions
from .base import N,Store,sha,_csv,make,version,revision,Q25,Q3
from .inline import train_gate

FIRST = ("native","restrict","head")
POST = ("D","Dstop","binary")
REF = "native_Dstop"


class Repair(N.Finish):
    def _model_decision(self,mr,p,trial,with_args=False):
        if mr.spec.name not in self.variants:
            return super()._model_decision(mr,p,trial,with_args)
        first,post = mr.spec.name.split("_")
        last = p.messages[-1].get("name")
        # Rules depend only on observed tool names and activations.
        if (last!="check_stock" or first=="native") and (last!=SEARCH or post!="binary"):
            return super()._model_decision(mr,p,trial,with_args)
        key = (p.key,trial,with_args,first if last=="check_stock" else post)
        if key in self.decisions:
            return dict(self.decisions[key],cached=True)
        start = perf_counter()
        if p.key in self.used or p.key in self.fit_keys:
            raise ValueError("training or calibration prefix in evaluation")
        if last=="check_stock":
            affine = self.maps["B"]
            if first=="restrict":
                raw = super()._model_decision(mr,p,trial,False)
                action = max((ORDER,SEARCH),key=lambda k:raw["scores"][k])
            else:
                action = SEARCH if self.search_gate(self.hidden(p)) else ORDER
        else:
            valid = self.logit(self.hidden(p))>=self.cut
            action = ORDER if valid else "stop_no_option"
            affine = self.second if valid else self.stop
        args,tokens = {},0
        if with_args:
            if self.cfg.model.name=="mock":
                args = self.backend._arguments(p,action)
            else:
                be = self.backend
                ids = p.prepared.input_ids
                steer = be._bind(self._resolve_affine(affine),ids,"scored")
                prefix = be._system_prefix(ids,p.messages,p.tools,steer)
                args,tokens = be._arguments(ids,action,steer,self.cfg.episode.arg_tokens,prefix)
        out = dict(action=action,arguments=args,key=sha(key),scores=None,text="",cached=False,
                   route=key[-1],n_new_tokens=tokens,n_prompt_tokens=p.n_tokens,
                   n_model_calls=1+int(with_args),latency_ms=(perf_counter()-start)*1000,
                   hook_applied=None,positions_source=None,hook_changed=None)
        self.decisions[key] = out
        return out


def block(root,model,draw,size):
    groups = N.S.build_transfer_set(size,6201)
    for seed,kind in ((6202,"invalid"),(6203,"empty")):
        groups[kind] = [N.catalogue(t,kind) for t in N.controlled(size//2,seed)]
    e = make(67,model,root,f"d{draw}",size,draw,Repair)
    tasks = N.F.inputs(e,draw,groups)
    bank,_ = N.F.extract(e,tasks)
    maps,info = N.F.fit_bank(e,tasks,bank,draw,(110,),("B",))
    membership = json.loads((e.dir/"membership.json").read_text())["B_110"]["selected"]
    ids = [(i,b) for i,t in enumerate(tasks) if t.task_id in membership and
           t.tool_call["tool"]=="check_stock" for b in (0,1)]
    e.fit_keys = {e._prompt(tasks[i],b).key for i,b in ids}
    x = np.stack([bank[0][2*i+b] for i,b in ids])
    y = [SEARCH in tasks[i].branch(b).allowed_actions for i,b in ids]
    e.search_gate = train_gate(x,y)
    np.savez(e.dir/"first_gate.npz",**vars(e.search_gate))
    e.maps = {"B":maps["B_110"]}
    e.train_post(tasks[:110])
    e.decisions = {}
    e.policies = {f"{a}_{b}":("B",b) for a in FIRST for b in POST}
    e.variants = tuple(e.policies)
    e._save_json("policy.json",dict(first_train=len(ids),first_map=vars(e.maps["B"]),
                 first=FIRST,post=POST,selection=info["B_110"]))
    specs = {k:{} for k in e.variants}
    costs = {k:None for k in specs}
    e.finalize(specs,costs)
    rows = e.assess(groups,specs,costs,rollout=True)
    scores = {}
    for row in rows:
        tag,g = row["method"],row["group"]
        branch = tag.split("_")[0]
        eps = e.episodes_by_tag["transfer:"+g,tag]
        ref = e.episodes_by_tag["transfer:"+g,REF]
        if start_actions(eps)!=start_actions(e.episodes_by_tag["transfer:"+g,branch+"_D"]):
            raise ValueError("post policy changed first step")
        counts = Counter(ep["steps"][0]["action"] for ep in eps)
        row.update(draw=draw,train=110,pool=len(tasks),episodes=len(eps),
            successes=sum(ep["success"] for ep in eps),violations=sum(bool(ep["violations"]) for ep in eps),
            confirmed=sum(ep["success"] and ep["reason"]=="order confirmed" for ep in eps),
            first_search=counts[SEARCH],first_order=counts[ORDER],first_proceed=counts["proceed"],
            fixed=sum(x["success"] and not y["success"] for x,y in zip(eps,ref)),
            broken=sum(not x["success"] and y["success"] for x,y in zip(eps,ref)))
        scores.setdefault(g,{})[tag] = N._pairs(eps,"success")
    e.report(conclusion="№67 · первый шаг × продолжение после поиска. Диагностические ограничения действий.",
             next_step="Сверить успех, нарушения и подтверждения на всех четырёх группах.")
    return dict(rows=rows,run_id=e.run_id,scores=scores)


def run67(*,models=(Q25,Q3),root=None,draws=tuple(range(621,626)),size=32,resume=True):
    out = Store(root).results/"ijcai/67"
    out.mkdir(parents=True,exist_ok=True)
    rows,contrasts = [],[]
    for model in models:
        blocks = []
        for draw in draws:
            b = N.checkpoint(out,[version(),67,model,revision(model),draw,size],
                             lambda:block(root,model,draw,size),resume)
            blocks.append(b)
            rows.extend(b["rows"])
            _csv(out/"progress.csv",rows)
        for group,arms in blocks[0]["scores"].items():
            for tag in arms:
                if tag==REF:
                    continue
                diff = []
                for block_data in blocks:
                    s = block_data["scores"][group]
                    if s[tag].keys()!=s[REF].keys():
                        raise ValueError("unmatched tasks")
                    diff.append([s[tag][k]-s[REF][k] for k in sorted(s[tag])])
                d = np.asarray(diff)
                lo,_,hi = _crossed(d)
                contrasts.append(dict(model=model,group=group,method=tag,ref=REF,diff=d.mean(),
                                      low=lo,high=hi,wins=int((d.mean(1)>0).sum()),draws=len(blocks)))
    _csv(out/"summary.csv",rows)
    _csv(out/"comparisons.csv",contrasts)
    return pd.DataFrame(rows),pd.DataFrame(contrasts)
