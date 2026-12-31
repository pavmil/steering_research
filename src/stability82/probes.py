"""Interventions affect only the latest observed batch. No future messages enter a prompt."""
from dataclasses import replace
import json
import numpy as np
from external78 import decision as Q
import stopstudy as S
from .source import D, T, sha, FOLDS, DRAWS, SIZES, CONDITIONS


def observations(root):
    _,docs = D.select(root/"data/cache/transfer"/D.FILE)
    return {(d["id"],step):turn["content"] for d in docs
            for step,turn in enumerate(d["conversations"][2::2])}


def variants(case,raw):
    meta,history,names,_ = case
    out = raw[meta["dialog"],meta["step"]]
    k = len(out)
    if not k or history[-k-1]["role"]!="assistant":
        raise ValueError("unmatched last batch")
    before = history[:-k]
    last = history[-k:]
    removed,extended = [],[]
    limit = D.BUDGET//k
    for msg,result in zip(last,out):
        full = D.compact(result)
        def cut(n):
            return full[:n]+("…" if len(full)>n else "")
        if msg["role"]!="tool" or msg["content"]!=cut(limit):
            raise ValueError("reference mismatch")
        removed.append(dict(msg,content=full[:limit]))
        extended.append(dict(msg,content=cut(2*limit)))
    return {"actual":history,"no_marker":before+removed,"extended":before+extended},last


def shuffle(p,last):
    """Permute only fully interior tokens of each serialized result, preserving length."""
    prepared = p.prepared
    ids = list(prepared.input_ids)
    rng = np.random.default_rng(int(sha([8200,p.key]),16))
    end = len(prepared.text)
    for msg in reversed(last):
        value = json.dumps(msg["content"],ensure_ascii=False)
        start = prepared.text.rfind(value,0,end)
        if start<0:
            raise ValueError("missing serialized tool output")
        ix = [i for i,(l,r) in enumerate(prepared.offsets)
              if start+1<=l<r<=start+len(value)-1]
        for i,v in zip(ix,rng.permutation([ids[i] for i in ix])):
            ids[i] = int(v)
        end = start
    return replace(p,prepared=replace(prepared,input_ids=ids),key=sha(ids))


def prompts(be,case,raw,conditions):
    histories,last = variants(case,raw)
    names = case[2]
    base = Q.prompt(be,histories["actual"],names)
    for cond in conditions:
        if cond=="shuffle":
            p = shuffle(base,last)
        elif histories[cond]==histories["actual"]:
            p = base
        else:
            p = Q.prompt(be,histories[cond],names)
        yield cond,p


def generate(e,p,names,*,capture=False,mask=False):
    """Same greedy prefix and limit as 80. The first quote finishes the name."""
    be = e.backend
    tokens = p.prepared.input_ids+be._prefix_ids()
    if len(tokens)+Q.LIMIT>be.model.config.max_position_embeddings:
        raise ValueError("context overflow")
    if capture or mask:
        Q.setup(be,p,names)
    hook = S.tap(e,len(tokens)-1) if capture else None
    blocked = None
    def constrain(module,inputs,out):
        nonlocal blocked
        if blocked is None:
            blocked = int(out[0,-1].argmax()) in be.stop_prefix_ids
            if mask:
                out = out.clone()
                out[0,-1,list(be.stop_prefix_ids)] = -float("inf")
        return out
    handle = be.model.get_output_embeddings().register_forward_hook(constrain) if capture or mask else None
    try:
        text,_,_ = be._generate(tokens,None,0.,0,max_new_tokens=Q.LIMIT,
                                 stop_strings=['"','</tool_call>'],prefix=(0,None))
    finally:
        if handle is not None:
            handle.remove()
        if hook is not None:
            hook.detach()
    if hook and (hook.n_applied!=1 or hook.positions_source in (None,"counter") or not np.isfinite(hook.h).all()):
        raise RuntimeError("missed Granite decision point")
    pred = Q.parse(text,names,False)[0]
    if mask and pred==T.STOP:
        raise ValueError("failed stop mask")
    return pred,hook.h if hook else None,blocked


def predictions(e,p,names,arm,heads,priors,actual):
    if arm is not None:
        f,seed,n = arm
        return [(f,seed,n,"lora",generate(e,p,names)[0])]
    base,h,blocked = generate(e,p,names,capture=True)
    go = generate(e,p,names,mask=True)[0] if blocked else base
    rows = []
    for n in SIZES:
        rows.append((-1,0,n,"baseline",base))
        for f in FOLDS:
            gate = heads[f,n]
            score = float(S.unit((h-gate.center)/gate.scale)@gate.coef+gate.bias)
            # Fixed prior shift toward 50:50, never estimated from the target.
            for tag,bound in (("binary",0.),("binary_prior",priors[f,n])):
                rows.append((f,0,n,tag,T.STOP if score>=bound else go))
        if actual:
            for seed in DRAWS:
                rows.append((-1,seed,n,"resample",T.STOP if heads[seed,n](h) else go))
    return rows


def step(e,case,raw,arm,heads,priors):
    meta,history,names,gold = case
    conditions = CONDITIONS if arm is None or arm[:2]==(0,5901) else ("actual",)
    cache,rows = {},[]
    for cond,p in prompts(e.backend,case,raw,conditions):
        if p.key not in cache:
            cache[p.key] = predictions(e,p,names,arm,heads,priors,cond=="actual")
        for fold,seed,n,method,pred in cache[p.key]:
            if cond!="actual" and method=="resample":
                continue
            ok = pred==T.STOP if not gold else any(c["name"]==pred for c in gold)
            rows.append(dict(**meta,train=n,method=method,fold=fold,seed=seed,condition=cond,
                             predicted=pred,ok=ok,early_stop=bool(gold) and pred==T.STOP,
                             missed_stop=not gold and pred!=T.STOP,prompt_hash=p.key,tokens=p.n_tokens))
    return rows
