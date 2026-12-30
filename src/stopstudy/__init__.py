"""Exploratory ToolTalk study of the stopping decision."""
from pathlib import Path
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from steering_studies.relative import unit
from toolrouting import base as B, inline as I
from toolrouting.base import A, T, sha, file_sha

BOOKS = {73:"stop_qwen35",74:"stop_transfer",75:"stop_cost",76:"stop_dialogues",77:"stop_report"}
B.BOOKS.update(BOOKS)
SOURCES = ("binary","logits","joint")
TAGS = tuple(x+y for x in SOURCES for y in ("","_cal","_conf","_cal_conf"))


def version():
    import dialogue72
    return sha([B.version(),file_sha(Path(dialogue72.__file__)),
                [(p.name,file_sha(p)) for p in sorted(Path(__file__).parent.glob("*.py"))]])


def transform(x,mean,std,source):
    z = (x-mean)/std
    parts = []
    if source!="logits":
        parts.append(unit(z[..., :-1]))
    if source!="binary":
        parts.append(z[..., -1:])
    return np.concatenate(parts,axis=-1)


def fit(x,y,source):
    mean,std = x.mean(0),x.std(0)+1e-6
    z = transform(x,mean,std,source)
    clf = LogisticRegression(C=10.,max_iter=1000,random_state=0).fit(z,y)
    return dict(mean=mean,std=std,coef=clf.coef_[0],bias=float(clf.intercept_[0]))


def score(x,head,source):
    return transform(x,head["mean"],head["std"],source)@head["coef"]+head["bias"]


def calibrate(x,y,groups,source):
    oof = np.full(len(x),np.nan)
    for a,b in GroupKFold(4).split(x,y,groups):
        oof[b] = score(x[b],fit(x[a],y[a],source),source)
    if not np.isfinite(oof).all():
        raise ValueError("invalid calibration predictions")
    def loss(p):
        stop = oof>=np.log(p/(100-p))
        return 2*sum(stop & ~y)+sum(~stop & y),abs(p-50),p
    p = min(range(25,86,5),key=loss)
    return float(np.log(p/(100-p)))


def decide(heads,tag,x):
    source = tag.split("_")[0]
    h = heads[source]
    s = score(x,h,source)-(h["threshold"] if "_cal" in tag else 0.)
    if not np.isfinite(s):
        raise ValueError("nonfinite gate")
    if "_conf" in tag and abs(s)<np.log(4):
        return None
    return bool(s>=0)


def tap(e,pos):
    hook = I.Capture()
    hook.layer, = e.cfg.act.layers
    hook.window = I.PositionWindow(pos,pos+1,"action_point")
    hook.attach(e.backend.model)
    return hook


def tokens(be,p):
    if not hasattr(be,"study_ids"):
        be.study_ids = [be.respond_id]+sorted({A.train_example(be,p,k)[1][0] for k in T.NAMES})
    return be.study_ids


def feature(hook,logits,ids):
    hidden = [] if hook is None else hook.h
    margin = 0.
    if ids:
        vals = logits[0,-1,ids].detach().float().cpu().numpy()
        margin = vals[0]-max(vals[1:])
    return np.append(hidden,margin).astype(float)


def learn(e,pool,sizes,tags=TAGS):
    import torch
    be = e.backend
    need_h = any(not t.startswith("logits") for t in tags)
    ids = tokens(be,be.prompt(pool[0][1],None,T.tools())) if any(not t.startswith("binary") for t in tags) else []
    bank = []
    for _,m in pool[:max(sizes)]:
        p = be.prompt(m,None,T.tools())
        inputs = p.prepared.input_ids+be._prefix_ids()
        hook = tap(e,len(inputs)-1) if need_h else None
        try:
            with torch.no_grad():
                out = be.model(input_ids=be._tensor(inputs),logits_to_keep=1)
            bank.append(feature(hook,out.logits,ids))
        finally:
            if hook:
                hook.detach()
        if hook and hook.n_applied!=1:
            raise RuntimeError("missed training position")
    return train_heads(e.dir,pool,np.stack(bank),sizes,tags)


def train_heads(folder,pool,bank,sizes,tags):
    result = {}
    for n in sizes:
        x = bank[:n]
        y = np.array([k["gold"]==T.STOP for k,_ in pool[:n]])
        groups = [k["dialog"] for k,_ in pool[:n]]
        result[n] = {}
        for source in SOURCES:
            variants = [t for t in tags if t.startswith(source)]
            if not variants:
                continue
            h = fit(x,y,source)
            h["threshold"] = calibrate(x,y,groups,source) if any("_cal" in t for t in variants) else 0.
            np.savez(folder/f"{source}_{n}.npz",**h)
            result[n][source] = h
    return result


def generate(e,p,*,read=False,force=None,gate=None,dialog=False):
    """Observe the raw greedy path or constrain it inline, including isolated timing."""
    be = e.backend
    ids,head = p.prepared.input_ids,be._prefix_ids()
    limit = 192 if dialog else 16
    if len(ids)+len(head)+limit>be.model.config.max_position_embeddings:
        raise ValueError("context overflow")
    prefix = be._system_prefix(ids,p.messages,p.tools,None)
    tok = tokens(be,p) if read or (gate and not gate[1].startswith("binary")) else []
    hook = tap(e,len(ids)+len(head)-1) if read or (gate and not gate[1].startswith("logits")) else None
    x,masked,step = None,False,0

    def control(module,inputs,out):
        nonlocal x,masked,step,force
        if not step and (read or gate):
            x = feature(hook,out,tok)
            if read:
                masked = int(out[0,-1].argmax()) in be.stop_prefix_ids
            if gate:
                force = decide(*gate,x)
        if force is True and step<len(be.respond_tokens):
            out = out.clone()
            out[0,-1,:] = -float("inf")
            out[0,-1,be.respond_tokens[step]] = 0.
        elif force is False and not step:
            out = out.clone()
            out[0,-1,list(be.stop_prefix_ids)] = -float("inf")
        step += 1
        return out

    handle = be.model.get_output_embeddings().register_forward_hook(control) if read or gate or force is not None else None
    try:
        text,_,_ = be._generate(ids+head,None,0.,0,max_new_tokens=limit,
                                stop_strings=["</tool_call>"] if dialog else ['"'],prefix=prefix)
    finally:
        if handle:
            handle.remove()
        if hook:
            hook.detach()
    if (handle and not step) or (hook and (hook.n_applied!=1 or hook.positions_source in (None,"counter"))):
        raise RuntimeError("missed action point")
    if dialog:
        from steering_paper import dialogues as D
        raw = be.tok.decode(head,skip_special_tokens=False)+text
        try:
            obj,_ = json.JSONDecoder().raw_decode(raw)
            pred = D.decode(json.dumps(obj))
        except (ValueError,RecursionError):
            pred = None
        if force is False and pred and pred["role"]=="assistant":
            pred = None
    else:
        name,quote,_ = text.partition('"')
        pred = name if quote and name in (*T.NAMES,T.STOP) else "INVALID"
        if force is not None and (pred==T.STOP)!=force:
            raise RuntimeError("stop constraint mismatch")
    return pred,x,masked


def finish(e,number,info):
    e._mark("transfer")
    e.report(conclusion=f"№{number} · ToolTalk · {info}. Разведка.",
             next_step="Сопоставить остановки, продолжения, исполнение и стоимость в №77.")


def run(number):
    from .study import execute
    return execute(number)
