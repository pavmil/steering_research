"""Fresh controlled comparisons for 30–32. Only a single current residual enters the predictor."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
import numpy as np
import pandas as pd

from . import interventions as IV
from .nonlinear import _encode, _fit_head, _predict, _distances
from .backends.base import ResolvedNonlinear
from .ijcai_runs import FixedExperiment, MODEL, make_config, _grouped
from .methods import AffineSpec
from .store import sha
from .search import _csv

OPTIONS = {30: ("moe4","uniform4","hard4"), 31:("knn5","knn15","local_ridge"),
           32:("krr1","krr2","laplace")}


@dataclass
class Local:
    key: str
    space: dict
    head: dict

    def __call__(self,h):
        z = (np.asarray(h)-self.space["origin"]) @ self.space["proj"]
        if self.key in ("uniform4","hard4"):
            w = self.head["w"]
            if self.key=="hard4":
                w = w[_distances(z[None],self.head["centers"])[0].argmin()]
            else:
                w = w.mean(0)
            y = z @ w[:-1]+w[-1]
        elif self.key=="local_ridge":
            idx = np.argsort(((self.head["x"]-z)**2).sum(1),kind="stable")[:15]
            x,y = self.head["x"][idx],self.head["y"][idx]
            centered = x-x.mean(0)
            dual = np.linalg.solve(centered@centered.T+float(self.head["l2"])*np.eye(len(idx)),y-y.mean(0))
            y = y.mean(0) + (z-x.mean(0))@centered.T@dual
        elif self.key=="laplace":
            y = np.exp(-self.head["gamma"]*np.abs(self.head["x"]-z).sum(1)) @ self.head["dual"]
        else:
            y = _predict(self.key,self.head,z)
        return self.space["offset"]+y@self.space["basis"]


def _head(key,z,y,cfg):
    if key in ("uniform4","hard4","moe4"):
        return _fit_head("moe4",z,y,cfg)
    if key=="local_ridge":
        return dict(x=z,y=y,l2=np.array(cfg.act.ridge))
    if key=="laplace":
        from scipy.spatial.distance import cdist
        d=cdist(z,z,"cityblock")
        gamma=1./max(1e-12,np.median(d[np.triu_indices(len(z),1)]))
        return dict(x=z,gamma=np.array(gamma),dual=np.linalg.solve(np.exp(-gamma*d)+.1*np.eye(len(z)),y))
    return _fit_head(key,z,y,cfg)


class LocalExperiment(FixedExperiment):
    def _resolve_affine(self,spec):
        if spec.affine_id in self.locals:
            return ResolvedNonlinear(spec.layer,self.locals[spec.affine_id],spec.alpha)
        return super()._resolve_affine(spec)

    def prepare_local(self,number):
        self.locals={}
        data,elapsed=self._extract()
        states,ok,gold,_=data
        layer,=self.cfg.act.layers
        start=perf_counter()
        x=states[layer]
        d=IV.contrast_targets(x,ok,gold)
        space,z,y=_encode(x,d,self.cfg)
        shared=elapsed+(perf_counter()-start)
        specs={"baseline":{}}
        costs={"baseline":0.}
        for key in ("ridge",*OPTIONS[number]):
            start=perf_counter()
            head=_head(key,z,y,self.cfg)
            params={**space,**head}
            aid=sha([key,[(k,v.shape,v.dtype.str,sha(v.tobytes())) for k,v in params.items()]])
            self.locals[aid]=Local(key,space,head)
            np.savez_compressed(self.dir/f"{key}.npz",**params)
            costs[key]=shared+(perf_counter()-start)
            specs[key]={"affine":AffineSpec(aid,layer,1.)}
        self.finalize(specs,costs)
        return specs,costs


def extension(number, *, model=MODEL, root=None, size=200):
    cfg=make_config(number,model,110,3032,size,"fixed")
    cfg.act.alphas=[1.]
    cfg.eval.methods=["baseline","linmap"]
    exp=LocalExperiment(cfg,root=root,verbose=False)
    groups=_grouped(size,3032)
    exp.inputs(groups)
    exp.setup()
    specs,costs=exp.prepare_local(number)
    rows=exp.assess(groups,specs,costs)
    for r in rows:
        recs=exp.state["records"]["transfer:"+r["group"]]
        key=r["method"]
        if key!="baseline":
            for ref in (["ridge","uniform4"] if number==30 else ["ridge"]):
                diff=exp.compare(recs["linmap@"+key],recs["linmap@"+ref])
                for k in ("mean_diff","ci_low","ci_high"):
                    r[k+"_vs_"+ref]=diff[k]
    dest=exp.store.results/"ijcai"/str(number)
    dest.mkdir(parents=True,exist_ok=True)
    _csv(dest/"extension.csv",rows)
    exp.report(conclusion=f"Разведка №{number}, фиксированный контроль ridge. Результаты в extension.csv.",
               next_step="Сравнить на общих задачах, не выбирать гиперпараметры на переносе.")
    return pd.DataFrame(rows)
