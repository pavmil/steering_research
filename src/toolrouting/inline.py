"""One-pass intervention at the final token of the call prefix, before decoding."""
from contextlib import nullcontext
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression

from steering_tool_feedback import steering as ST
from steering_tool_feedback.windows import PositionWindow
from steering_studies.relative import unit
from .base import N, A, T, EXTRA


@dataclass
class Gate:
    center: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    bias: float

    def __call__(self,h):
        return bool(unit((h-self.center)/self.scale) @ self.coef+self.bias >= 0.)


def train_gate(x,y,*,centroid=False):
    x = np.asarray(x,dtype=float)
    y = np.asarray(y,dtype=bool)
    if not y.any() or y.all() or not np.isfinite(x).all():
        raise ValueError("binary gate needs finite observations from both classes")
    center,scale = x.mean(0),x.std(0)+1e-6
    z = unit((x-center)/scale)
    if centroid:
        return Gate(center,scale,unit(z[y].mean(0))-unit(z[~y].mean(0)),0.)
    fit = LogisticRegression(C=10.,max_iter=1000,random_state=0).fit(z,y)
    return Gate(center,scale,fit.coef_[0],float(fit.intercept_[0]))


def collect(e,train,adapter=None):
    layer, = e.cfg.act.layers
    x,gold,hits,elapsed = [],[],[],[]
    start = perf_counter()
    for k,m in train:
        p = e.backend.prompt(m,None,T.tools())
        if e.cfg.model.name in EXTRA:
            # No system KV cache for these backends. Observe the actual greedy prefill.
            h,action = capture(e,p,adapter)
        else:
            h = e.backend.record_call_point(p,[layer],adapter=adapter)[layer] if adapter else e.hidden(p)
            with (e.backend._adapter_ctx(adapter) if adapter else nullcontext()):
                action,_ = T.predict(e,p,None)
        x.append(h)
        gold.append(k["gold"])
        hits.append(action==k["gold"])
        elapsed.append(perf_counter()-start)
    return dict(x=np.stack(x),gold=np.asarray(gold),hits=np.asarray(hits),elapsed=np.asarray(elapsed))


def train_maps(e,bank,n):
    x,gold,hits = (bank[k][:n] for k in ("x","gold","hits"))
    stop = gold==T.STOP
    gates = {key:train_gate(x,stop,centroid=(key=="center")) for key in ("center","logit")}
    maps = {}
    for key,ix in (("single",np.ones(n,bool)),("stop",stop),("next",~stop)):
        delta = A.targets(x[ix],gold[ix],hits[ix])
        m = N.IV.fit_affine(x[ix],delta,8,e.cfg.act.n_pcs,e.cfg.act.ridge,e.cfg.data.seed)
        maps[key] = e.save_map(key,m)
    for name,g in gates.items():
        np.savez(e.dir/(name+".npz"),**vars(g))
    return gates,maps


class Capture(ST._WindowHook):
    def _apply(self,hidden,mask):
        self.h = hidden[0,mask,:][0].detach().float().cpu().numpy().copy()
        return hidden


def capture(e,p,adapter=None):
    be = e.backend
    pos = len(p.prepared.input_ids)+len(be._prefix_ids())-1
    hook = Capture()
    hook.layer, = e.cfg.act.layers
    hook.window = PositionWindow(pos,pos+1,"action_point")
    with be._adapter_ctx(adapter):
        hook.attach(be.model)
        try:
            action,_ = T.predict(e,p,None)
        finally:
            hook.detach()
    if hook.n_applied!=1 or hook.positions_source in (None,"counter"):
        raise RuntimeError("missed training action point")
    return hook.h,action


class RouteHook(ST._WindowHook):
    """Select a map using only the current residual. Affine arithmetic matches 59."""
    def __init__(self,e,pos,gates,maps,mode,external=None):
        super().__init__()
        self.layer, = e.cfg.act.layers
        self.window = PositionWindow(pos,pos+1,"action_point")
        self.e,self.gates,self.maps,self.mode = e,gates,maps,mode
        self.external = external
        self.stop = self.center_stop = None
        self.selected = None
        self.first = None
        self.steps = 0

    def _apply(self,hidden,mask):
        h = hidden[0,mask,:][0].detach().float().cpu().numpy()
        if not np.isfinite(h).all():
            raise FloatingPointError("nonfinite action point")
        self.stop,self.center_stop = self.external if self.external is not None else (
            self.gates["logit"](h),self.gates["center"](h))
        self.selected = choice(self.mode,self.stop,self.center_stop)
        if self.selected=="raw":
            return hidden
        spec = self.maps[self.selected]
        m = self.e.affines_by_id[spec.affine_id]
        affine = ST.AffineHook(self.layer,self.window,m.U,m.P,m.a0,spec.alpha)
        return affine._apply(hidden,mask)

    def mask_stop(self,out):
        # Only the first generated token is constrained. All tool names start
        # with uppercase letters, so no valid tool loses any tokenization.
        out[0,-1,list(self.e.backend.stop_prefix_ids)] = -float("inf")

    def constrain(self,module,inputs,out):
        # Hard binary control is explicitly a mixed logit/activation intervention.
        if self.stop is None:
            raise RuntimeError("decision hook missing before lm_head")
        target = self.e.backend.respond_tokens
        if self.steps==0:
            self.first = int(out[0,-1].argmax())
        if self.mode in HARD:
            # Transformers may defer the stop check on GPU and discard extra
            # decode steps. Only constrain the tokens of the actual response.
            if self.stop and self.steps < len(target):
                out = out.clone()
                out[0,-1,:] = -float("inf")
                out[0,-1,target[self.steps]] = 0.
            elif not self.stop and not self.steps:
                out = out.clone()
                self.mask_stop(out)
        self.steps += 1
        return out


HARD = ("binary","binary_single")
MODES = ("baseline","full_single","inline_Dstop","binary_soft","binary","binary_single")
ADAPTED = ("baseline","binary","binary_single")


def choice(mode,stop,center_stop):
    return {"baseline":"raw","full_single":"single","inline_Dstop":"stop" if center_stop else "single",
            "binary":"raw","binary_single":"raw" if stop else "next",
            "binary_soft":"stop" if stop else "next"}[mode]


def predict(e,p,gates,maps,mode,*,twice=False,adapter=None):
    be = e.backend
    if e.cfg.model.name=="mock":
        h = e.hidden(p)
        stop,ctr = gates["logit"](h),gates["center"](h)
        return dict(predicted=T.STOP if mode not in HARD or stop else T.NAMES[0],
                    stop=stop,center_stop=ctr,selected=choice(mode,stop,ctr),first=1,steps=1)
    ids,head = p.prepared.input_ids,be._prefix_ids()
    if len(ids)+len(head)+16>be.model.config.max_position_embeddings:
        raise ValueError("context overflow")
    external = None
    if twice:
        h = be.record_call_point(p,e.cfg.act.layers,adapter=adapter)[e.cfg.act.layers[0]]
        external = gates["logit"](h),gates["center"](h)
    hook = RouteHook(e,len(ids)+len(head)-1,gates,maps,mode,external)
    with (be._adapter_ctx(adapter) if adapter else nullcontext()):
        prefix = be._system_prefix(ids,p.messages,p.tools,None)
        hook.attach(be.model)
        try:
            handle = be.model.get_output_embeddings().register_forward_hook(hook.constrain)
            try:
                text,n,_ = be._generate(ids+head,None,0.,0,max_new_tokens=16,stop_strings=['"'],prefix=prefix)
            finally:
                handle.remove()
        finally:
            hook.detach()
    if hook.n_applied!=1 or hook.positions_source in (None,"counter") or not hook.steps:
        raise RuntimeError("failed single-pass action-point check")
    name,quote,_ = text.partition('"')
    pred = name if quote and name in [*T.NAMES,T.STOP] else "INVALID"
    if mode in HARD and (pred==T.STOP)!=hook.stop:
        raise RuntimeError("stop constraint mismatch")
    return dict(predicted=pred,stop=hook.stop,center_stop=hook.center_stop,selected=hook.selected,
                first=hook.first,steps=n)


def reuse(mode,cache,respond_id,stop_prefix_ids=()):
    """Reuse only deterministic, identical greedy paths. Never for latency measurements."""
    if not cache:
        return None
    base = cache["baseline"]
    stop,ctr = base["stop"],base["center_stop"]
    selected = choice(mode,stop,ctr)
    if mode in HARD and stop:
        return dict(base,predicted=T.STOP,selected="raw",first=respond_id,steps=None)
    for key,r in cache.items():
        if r["selected"]!=selected or r["first"]==respond_id or r["predicted"]=="INVALID":
            continue
        # A constrained path does not prove the unmasked path would match.
        # Check the final name too: repetition penalties can reorder logits.
        if key in HARD or r["first"] in stop_prefix_ids:
            continue
        if mode in HARD and r["predicted"] not in T.NAMES:
            continue
        return dict(r)
    return None
