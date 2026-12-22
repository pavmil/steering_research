"""50. Cross eight initial policies with a relative post-search gate."""
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from steering_tool_feedback.feedback import SEARCH,ORDER,controlled,_features,pair_map
from steering_tool_feedback.search import _csv
from .guard import S,catalogue,Guard
from .calibration import Calibrated,calibrate,searchable,KINDS
from .factors import study,inputs,extract,fit_bank,ARMS,MODEL


def unit(x):
    return x / np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


class Relative(Guard):
    def fit_post(self,tasks):
        x,y,pred,keys = Calibrated.bank(self,tasks,"gate_train")
        v,truth,_,valkeys = Calibrated.bank(self,self.state["splits"]["val"],"gate_val")
        if keys & valkeys:
            raise ValueError("gate data overlap")
        self.used = keys | valkeys
        self.center = x.mean(axis=0,dtype=float)
        self.scale = x.std(axis=0,dtype=float)+1e-6
        features = unit((x-self.center)/self.scale)
        self.direction = unit(features[y].mean(0))-unit(features[~y].mean(0))
        origin,proj,z = _features(x,self.cfg)
        std = z.std(0)+1e-6
        classifier = LogisticRegression(C=1.,class_weight="balanced",max_iter=500).fit(z/std,y)
        self.w = proj @ (classifier.coef_[0]/std)
        self.bias = float(classifier.intercept_[0]-origin @ self.w)
        self.cuts = {}
        diag = []
        for name,logits in self.scores(v).items():
            acc,cut = calibrate(logits,truth)
            self.cuts[name] = cut
            diag.append(dict(score=name,n_val=len(v),balanced_accuracy=acc,threshold=cut))
        self._save_json("gate_val_scores.json",diag)
        np.savez(self.dir/"gate.npz",center=self.center,scale=self.scale,direction=self.direction,
                 w=self.w,bias=self.bias,**self.cuts)
        # Reuse the valid and empty training observations in exactly the order used in 41.
        keep = np.arange(len(y))%len(KINDS)!=KINDS.index("invalid")
        h,goals,guess = x[keep],np.where(y[keep],ORDER,"stop_no_option"),pred[keep]
        d = np.zeros_like(h)
        for action in np.unique(goals):
            mask = goals==action
            hit = mask & (guess==action)
            anchor = h[hit if hit.any() else mask].mean(0)
            d[mask & ~hit] = anchor-h[mask & ~hit]
        self.second = self.save_map("second",pair_map(h,d,self.cfg))
        self.pending = {}
        return diag

    def scores(self,h):
        return dict(relative=unit((h-self.center)/self.scale) @ self.direction,
                    raw=h @ self.w+self.bias)

    def signals(self,p):
        if p.key not in self.pending:
            if p.key in self.used:
                raise ValueError("evaluation prefix overlaps training or validation")
            self.pending[p.key] = {k:float(v) for k,v in self.scores(self.hidden(p)).items()}
        return self.pending[p.key]

    def _model_decision(self,mr,p,trial,with_args=False):
        if mr.spec.name not in self.variants:
            return super()._model_decision(mr,p,trial,with_args)
        arm,control = self.policies[mr.spec.name]
        affine = self.maps[arm+"_110"]
        gate = None
        extra = 0.
        if p.messages[-1].get("name")==SEARCH:
            affine = self.second
            if control!="stage":
                start = perf_counter()
                gate = self.signals(p)[control]>=self.cuts[control]
                extra = (perf_counter()-start)*1000
                if not gate:
                    affine = None
        sub = self._run("linmap",affine=affine) if affine else self._run("baseline")
        r = super()._model_decision(sub,p,trial,with_args)
        if affine and (r["hook_applied"]!=1 or r["positions_source"] in (None,"counter")):
            raise RuntimeError("missed map")
        if gate is not None:
            r = dict(r,gate_on=gate,latency_ms=r["latency_ms"]+extra)
        return r


def run(*,model=MODEL,root=None,size=32,draw=491):
    groups = S.build_transfer_set(size,5001)
    for seed,kind in ((5002,"invalid"),(5003,"empty")):
        groups[kind] = [catalogue(t,kind) for t in controlled(size//2,seed)]
    probes = controlled(size,5004)
    exp = study(50,draw,model,size,root,Relative)
    tasks = inputs(exp,draw,{**groups,"probe":probes})
    bank,elapsed = extract(exp,tasks)
    exp.maps,meta = fit_bank(exp,tasks,bank,draw,(110,),ARMS)
    start = perf_counter()
    diag = exp.fit_post(tasks[:110])
    post_s = perf_counter()-start
    exp.policies = {arm+suffix:(arm,mode) for arm in ARMS for suffix,mode in
                    (("","stage"),("_D","relative"))}
    exp.policies["single_raw"] = ("single","raw")
    exp.variants = tuple(exp.policies)
    specs = {k:{} for k in exp.variants}
    costs = {k:None for k in specs}
    exp._save_json("policies.json",dict(policies=exp.policies,second=vars(exp.second),
                     maps={k:vars(v) for k,v in exp.maps.items()},gate_ids=[t.task_id for t in tasks[:110]]))
    exp.finalize(specs,costs)
    rows = exp.assess(groups,specs,costs,rollout=True)
    for r in rows:
        key = "transfer:"+r["group"]
        arm,mode = exp.policies[r["method"]]
        eps = exp.episodes_by_tag[key,r["method"]]
        ref = exp.episodes_by_tag[key,arm]
        def first(es):
            return [(e["task_id"],e["branch"],e["steps"][0]["action"],e["steps"][0]["arguments"]) for e in es]
        if first(eps)!=first(ref):
            raise RuntimeError("post-search gate changed an initial action")
        gates = [s["gate_on"] for e in eps for s in e["steps"] if "gate_on" in s]
        r.update(train=110,arm=arm,gate=mode,pool_s=elapsed,post_s=post_s,episodes=len(eps),
                 confirmed=sum(e["success"] and e["reason"]=="order confirmed" for e in eps),
                 handoffs=sum(e["success"] and e["reason"]=="handed over to the user" for e in eps),
                 violations=sum(bool(e["violations"]) for e in eps),gated_n=len(gates),active=sum(gates),
                 searches=sum(e["steps"][0]["action"]==SEARCH for e in eps))
        for label,control in (("stage",ref),("single",exp.episodes_by_tag[key,"single"])):
            delta = exp.compare(eps,control)
            r.update({k+"_vs_"+label:delta[k] for k in ("mean_diff","ci_low","ci_high")})
    logs = []
    for t,b in searchable([t for t in probes if t.pair_type=="changing"]):
        for kind in KINDS:
            p,allowed = exp.post(t,b,kind)
            for name in ("single","single_raw","single_D"):
                mode = exp.policies[name][1]
                prediction = exp._model_decision(exp._run(name),p,0)
                logs.append(dict(task=t.task_id,kind=kind,mode=mode,active=prediction.get("gate_on",True),
                    allowed=prediction["action"] in allowed,order=prediction["action"]==ORDER,
                    strict=prediction["action"]==(ORDER if kind=="valid" else "stop_no_option"),
                    **exp.signals(p)))
    out = exp.store.results/"ijcai/50"
    out.mkdir(parents=True,exist_ok=True)
    _csv(out/"summary.csv",rows)
    _csv(out/"probes.csv",logs)
    _csv(out/"thresholds.csv",diag)
    exp._save_json("probes.json",logs)
    exp.report(conclusion="№50 · факторная проверка четырёх направлений на одном составе.",
               next_step="Сопоставить ABC_D с ABC и single. Учитывать заказы и нарушения.")
    return pd.DataFrame(rows),pd.DataFrame(logs)
