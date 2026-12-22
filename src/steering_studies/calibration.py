"""45. Calibrate only on validation, evaluate action and episode outcomes separately."""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from steering_tool_feedback.feedback import (IV, ORDER, SEARCH, S, MODEL, controlled,
    _features, make_config, pair_map, AffineSpec)
from steering_tool_feedback.budget import first_token_states
from steering_tool_feedback.search import _csv
from .guard import Guard, catalogue

KINDS = ("valid", "invalid", "empty")


def searchable(tasks):
    for t in tasks:
        if t.pair_type in ("changing", "invariant"):
            for b in (0, 1):
                if SEARCH in t.branch(b).allowed_actions:
                    yield t, b


def calibrate(logits, labels):
    """Balanced accuracy on validation. Break ties in favour of the higher threshold."""
    values = np.unique(logits)
    cuts = np.r_[np.nextafter(values[0], -np.inf), (values[1:]+values[:-1])/2,
                 np.nextafter(values[-1], np.inf), 0.]
    def score(cut):
        pos = logits >= cut
        return float((pos[labels].mean()+(~pos[~labels]).mean())/2)
    return max((score(c), float(c)) for c in cuts)


@dataclass
class Switch:
    yes: object
    no: object
    w: np.ndarray
    intercept: float
    soft: bool

    def __call__(self, h):
        z = h @ self.w + self.intercept
        p = expit(z) if self.soft else float(z >= 0)
        return p*self.yes(h) + (1-p)*(self.no(h) if self.no is not None else 0.)


def start_fit(exp):
    exp.episodes_by_tag, exp.predictors, exp.shifts = {}, {}, {}
    (states, ok, gold, _), elapsed = exp._extract()
    start = perf_counter()
    h = states[exp.cfg.act.layers[0]]
    d = IV.contrast_targets(h, ok, gold)
    exp.pair = exp.save_map("pair", pair_map(h, d, exp.cfg))
    first = elapsed + perf_counter()-start
    exp.stages(h, d, controls=False)
    exp._save_json("second.json", vars(exp.second))
    return first, elapsed + perf_counter()-start


def episode_table(exp, groups, specs, costs, reference):
    rows = exp.assess(groups, specs, costs, rollout=True)
    for row in rows:
        split = "transfer:" + row["group"]
        eps = exp.episodes_by_tag[split, row["method"]]
        ref = exp.episodes_by_tag[split, reference]
        def first(x):
            return [(e["task_id"],e["branch"],e["steps"][0]["action"],e["steps"][0]["arguments"]) for e in x]
        if first(eps) != first(ref):
            raise RuntimeError("continuation changed the initial call")
        diff = exp.compare(eps, ref)
        post = [e for e in eps if len(e["steps"])>1 and e["steps"][0]["action"]==SEARCH]
        orders = [e for e in post if e["steps"][1]["action"]==ORDER]
        row.update(episodes=len(eps), violations=sum(bool(e["violations"]) for e in eps),
                   confirmed=sum(e["success"] and e["reason"]=="order confirmed" for e in eps),
                   handoffs=sum(e["success"] and e["reason"]=="handed over to the user" for e in eps),
                   searches=len(post), post_orders=len(orders),
                   post_confirmed=sum(e["success"] and e["reason"]=="order confirmed" and len(e["steps"])==2 for e in orders),
                   post_wrong_search=sum(not e["critical_ok"] for e in orders),
                   post_violations=sum(bool(e["violations"]) for e in orders),
                   **{k+"_vs_"+reference:diff[k] for k in ("mean_diff","ci_low","ci_high")})
    return rows


class Calibrated(Guard):
    def bank(self, tasks, split):
        layer, = self.cfg.act.layers
        states, ys, preds, keys = [], [], [], []
        for t,b in searchable(tasks):
            for kind in KINDS:
                p, allowed = self.post(t,b,kind)
                if self.cfg.model.name == "mock":
                    pred, h = self.backend.score_call_points(p,[layer])
                else:
                    pred, h = first_token_states(self.backend,p,[layer])
                states.append(h[layer])
                ys.append(ORDER in allowed)
                preds.append(pred)
                keys.append((t.task_id,b,kind,p.key))
        self._save_json(split+"_prefixes.json", keys)
        return np.stack(states), np.asarray(ys), np.asarray(preds), {k[-1] for k in keys}

    def fit(self):
        first, stage = start_fit(self)
        start = perf_counter()
        x,y,pred,train_keys = self.bank(self._supervised_tasks(),"train")
        v,truth,_,val_keys = self.bank(self.state["splits"]["val"],"val")
        if train_keys & val_keys:
            raise ValueError("calibration overlap")
        self.used = train_keys | val_keys
        origin,proj,z = _features(x,self.cfg)
        scale = z.std(0)+1e-6
        fit = LogisticRegression(C=1.,class_weight="balanced",max_iter=500).fit(z/scale,y)
        self.w = proj @ (fit.coef_[0]/scale)
        self.bias = float(fit.intercept_[0]-origin @ self.w)
        logits = v @ self.w+self.bias
        accuracy, self.cut = calibrate(logits,truth)
        np.savez(self.dir/"calibration.npz", weight=self.w,bias=self.bias,cut=self.cut,
                 validation_logits=logits,validation_labels=truth)
        self._save_json("threshold.json",dict(n=len(v),balanced_accuracy=accuracy,
                        threshold=float(expit(self.cut)),source="val"))
        gate = perf_counter()-start
        goals = np.where(y, ORDER, "stop_no_option")
        d = np.zeros_like(x)
        for mask in (y, ~y):
            hit = mask & (pred == goals)
            ref = x[hit if hit.any() else mask].mean(0)
            d[mask & ~hit] = ref-x[mask & ~hit]
        c = self.cfg.act
        def learn(name, mask, rank):
            am = IV.fit_affine(x[mask],d[mask],rank,c.n_pcs,c.ridge,self.cfg.data.seed)
            self.maps[name] = vars(self.save_map(name,am))
            return am
        self.maps = {}
        rank, = c.ranks
        t = perf_counter()
        self.pooled = self.save_map("all_outcomes",IV.fit_affine(x,d,rank,c.n_pcs,c.ridge,self.cfg.data.seed))
        self.maps["pooled"] = vars(self.pooled)
        pool_s = perf_counter()-t
        t = perf_counter()
        yes,no = learn("order",y,rank//2),learn("stop",~y,rank//2)
        dual_s = perf_counter()-t
        second = self.affines_by_id[self.second.affine_id]
        costs = dict(stage=stage,off_after_search=first,pooled=stage+gate+pool_s)
        for name in ("fixed","hard","soft","dual_hard","dual_soft"):
            dual = name.startswith("dual")
            self.predictors[name] = Switch(yes if dual else second,no if dual else None,self.w,
                self.bias - (0. if name=="fixed" else self.cut),name.endswith("soft"))
            costs[name] = stage+gate+(dual_s if dual else 0.)
        self._save_json("maps.json",self.maps)
        self.variants = tuple(costs)
        specs = {k:{} for k in costs}
        self.finalize(specs,costs)
        return specs,costs

    def _model_decision(self,mr,p,trial,with_args=False):
        name = mr.spec.name
        if name not in self.variants:
            return super()._model_decision(mr,p,trial,with_args)
        spec = self.pair
        if p.messages[-1].get("name")==SEARCH:
            if name=="off_after_search":
                return super()._model_decision(self._run("baseline"),p,trial,with_args)
            if name in self.predictors:
                spec = AffineSpec(name,self.pair.layer,self.pair.alpha)
            else:
                spec = self.pooled if name=="pooled" else self.second
        r = super()._model_decision(self._run("linmap",affine=spec),p,trial,with_args)
        if r["hook_applied"]!=1 or r["positions_source"] in (None,"counter"):
            raise RuntimeError("missed action intervention")
        return r


def run(*,model=MODEL,root=None,size=48):
    cfg = make_config(34,model,110,4501,size,"calibration")
    cfg.name,cfg.notebook = "calibration-45","notebooks/45_calibration.ipynb"
    cfg.eval.methods = ["linmap"]
    cfg.notes = "№45 · порог по val, 4501–4504, основной контраст dual_soft против pooled. Test закрыт."
    exp = Calibrated(cfg,root=root,verbose=False)
    groups = S.build_transfer_set(size,4501)
    for seed,kind in ((4502,"invalid"),(4503,"empty")):
        groups[kind] = [catalogue(t,kind) for t in controlled(size//2,seed)]
    probes = controlled(size,4504)
    exp.inputs({**groups,"probe":probes})
    exp.setup()
    specs,costs = exp.fit()
    rows = episode_table(exp,groups,specs,costs,"pooled")
    logs = []
    for t,b in searchable([t for t in probes if t.pair_type=="changing"]):
        for kind in KINDS:
            p,allowed = exp.post(t,b,kind)
            if p.key in exp.used:
                raise ValueError("probe overlap")
            score = float(expit(exp.hidden(p) @ exp.w + exp.bias))
            for name in specs:
                action = exp._model_decision(exp._run(name),p,0)["action"]
                logs.append(dict(task=t.task_id,kind=kind,method=name,score=score,
                    threshold=float(expit(exp.cut)),above_cut=score>=expit(exp.cut),
                    above_half=score>=.5,action=action,order=action==ORDER,
                    allowed=action in allowed,strict=action==(ORDER if kind=="valid" else "stop_no_option")))
    out = exp.store.results/"ijcai/45"
    out.mkdir(parents=True,exist_ok=True)
    frame = pd.DataFrame(logs)
    _csv(out/"summary.csv",rows)
    _csv(out/"probes.csv",logs)
    _csv(out/"triples.csv",frame.groupby(["method","task"],as_index=False).strict.all().to_dict("records"))
    exp._save_json("probes.json",logs)
    exp.report(conclusion="№45 · порог по validation, фиксированные сравнения на новых эпизодах.",
               next_step="Сравнить нарушения и подтверждённые заказы, проверить все три исхода.")
    return pd.DataFrame(rows),frame
