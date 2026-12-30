"""One greedy JSON call per observed batch. No external API or evaluator code."""
import json
import numpy as np
import stopstudy as S
from toolrouting import base as B
from toolrouting.base import A,T
from .frozen import GATES,SIZES

LIMIT = 128
STOP = (T.STOP,{},False)


def parse(text,names,capped):
    # The backend already provided the opening JSON up to the start of the name.
    name,quote,_ = text.partition('"')
    if not quote or name not in (*names,T.STOP):
        return "INVALID",None,capped
    try:
        call,_ = json.JSONDecoder().raw_decode('{"name": "'+text)
        args = call.get("arguments")
        if call.get("name")!=name or not isinstance(args,dict):
            args = None
    except (ValueError,TypeError,AttributeError,RecursionError):
        args = None
    return name,args,capped


def evaluate(pred,answers):
    name,args,capped = pred
    stop = not answers
    ok = name==T.STOP if stop else any(c["name"]==name for c in answers)
    exact = ok if stop else any(c["name"]==name and c["arguments"]==args for c in answers)
    return dict(predicted=name,ok=ok,exact_call=exact,invalid=name=="INVALID",
                args_invalid=name!=T.STOP and args is None,capped=capped,
                early_stop=not stop and name==T.STOP,missed_stop=stop and name!=T.STOP)


def prompt(be,history,names):
    tools = [dict(type="function",function=dict(name=k)) for k in [*names,T.STOP]]
    return be.prompt(history,None,tools)


def setup(be,p,names):
    ids = [A.train_example(be,p,k)[1][0] for k in names]
    respond = A.train_example(be,p,T.STOP)[1][0]
    if not hasattr(be,"stop_prefix_ids"):
        be.stop_prefix_ids = B.stop_prefix_ids(be.tok,respond,ids)
    if set(be.stop_prefix_ids).intersection(ids):
        raise ValueError("tool aliases respond")
    return [respond,*sorted(set(ids))]


def generate(e,p,names,*,read=False,mask=False,affine=None):
    be = e.backend
    ids,head = p.prepared.input_ids,be._prefix_ids()
    if len(ids)+len(head)+LIMIT>be.model.config.max_position_embeddings:
        raise ValueError("context overflow")
    steer = be._bind(affine,ids,"scored") if affine is not None else None
    choices = setup(be,p,names) if read or mask else None
    hook = S.tap(e,len(ids)+len(head)-1) if read else None
    x,blocked,steps = None,False,0

    def control(module,inputs,out):
        nonlocal steps,x,blocked
        if not steps:
            if read:
                x = S.feature(hook,out,choices)
                blocked = int(out[0,-1].argmax()) in be.stop_prefix_ids
            if mask:
                out = out.clone()
                out[0,-1,list(be.stop_prefix_ids)] = -float("inf")
        steps += 1
        return out

    handle = be.model.get_output_embeddings().register_forward_hook(control) if read or mask else None
    try:
        text,count,_ = be._generate(ids+head,steer,0.,0,max_new_tokens=LIMIT,
                                    stop_strings=["</tool_call>"],prefix=(0,None))
    finally:
        if handle is not None:
            handle.remove()
        if hook is not None:
            hook.detach()
    if (handle is not None and not steps) or (read and (hook.n_applied!=1 or
            hook.positions_source in (None,"counter") or not np.isfinite(x).all())):
        raise RuntimeError("missed intervention point")
    pred = parse(text,names,count>=LIMIT)
    if mask and pred[0]==T.STOP:
        raise RuntimeError("continuation mask failed")
    return pred,x,blocked


def decide(e,history,names,frozen,arm):
    heads,maps,adapters = frozen
    be = e.backend
    p = prompt(be,history,names)
    if arm:
        with be._adapter_ctx(adapters[arm]):
            return p.key,p.n_tokens,{(arm,"lora"):generate(e,p,names)[0]}
    with be._adapter_ctx(None):
        raw,x,blocked = generate(e,p,names,read=True)
        choices = {(n,t):S.decide(heads[n],t,x) for n in SIZES for t in GATES}
        go = generate(e,p,names,mask=True)[0] if blocked and not all(choices.values()) else raw
        preds = {key:STOP if stop else go for key,stop in choices.items()}
        for n in SIZES:
            preds[n,"baseline"] = raw
            preds[n,"full_single"] = generate(e,p,names,affine=maps[n])[0]
    return p.key,p.n_tokens,preds
