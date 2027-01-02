"""Dialog-disjoint splits and the balance factorial. No model selection here."""
import json
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from sklearn.linear_model import LogisticRegression

from external78 import data as D, decision as Q
from stability82 import probes as P
from toolrouting import base as B
from toolrouting.base import A,C,T,sha,file_sha
from steering_studies.relative import unit
import stopstudy as S

MODELS = {87:B.GRANITE,88:B.Q35,89:B.Q25,90:B.Q3,91:B.SMOL}
BOOKS = dict(zip(range(86,95),("balance_protocol","balance_granite","balance_qwen35","balance_qwen25",
                               "balance_qwen3","balance_smollm2","balance_cost","balance_lora","balance_report")))
B.BOOKS.update(BOOKS)
SIZES = (16,32,64)
RATIOS = (25,50,75)
SEEDS = (8601,8602,8603)
METHODS = tuple(base+prior+adapt for base in ("binary","weighted")
                for prior in ("","_prior") for adapt in ("","_em"))
TT,CF = "ToolTalk","ComplexFuncBench"


def inputs(root):
    obs = C.data(root)
    source = D.read(root)
    docs = [json.loads(line) for line in (Path(root)/"data/cache/transfer"/D.FILE).read_text().splitlines() if line.strip()]
    adapt = []
    for domain in D.DOMAINS:
        group = [d for d in docs if d["id"].rsplit("-",1)[0]==domain]
        group.sort(key=lambda d:sha([D.SEED,d["id"]]))
        adapt.extend(group[D.PER_DOMAIN+1:D.PER_DOMAIN+5])
    old = {m["dialog"] for split in source.values() for m,*_ in split}
    if len(adapt)!=20 or any(d["id"] in old for d in adapt):
        raise ValueError("calibration overlaps evaluation or pilot")
    query = {sha(row[1][1]) for split in source.values() for row in split}
    if any(sha(d["conversations"][0]) in query for d in adapt):
        raise ValueError("overlapping user request")
    # Keep only observed inputs for calibration, drop all reference actions.
    unlabelled = [(h,names) for d in adapt for _,h,names,_ in D.cases(d)]
    return obs,source["evaluation"],unlabelled,[d["id"] for d in adapt]


def partition(obs,fold):
    pool,test = C.split(obs,fold)
    held = {k["dialog"] for k,_ in test}
    seen = {k["dialog"] for k,_ in pool}
    unused = {k["dialog"] for k,_ in obs}-held-seen
    reserved = set(sorted(unused,key=lambda d:sha([8601,fold,d]))[:8])
    if len(reserved)!=8:
        raise ValueError("insufficient calibration dialogs")
    calibration = [i for i,(k,_) in enumerate(obs) if k["dialog"] in reserved]
    evaluation = [i for i,(k,_) in enumerate(obs) if k["dialog"] in held]
    eligible = [i for i,(k,_) in enumerate(obs) if k["dialog"] not in held|reserved]
    if len({sha(obs[i][1]) for i in eligible+calibration+evaluation})!=len(obs):
        raise ValueError("duplicate ToolTalk prompt")
    index = {A.identity(k):i for i,(k,_) in enumerate(obs)}
    original = [index[A.identity(k)] for k,m in pool]
    designs = []
    def add(n,ratio,seed,indices):
        if len(set(indices))!=n or not set(indices).issubset(eligible):
            raise ValueError("invalid training set")
        stops = sum(obs[i][0]["gold"]==T.STOP for i in indices)
        if ratio and stops!=n*ratio//100:
            raise ValueError("wrong class ratio")
        designs.append(dict(fold=fold,train=n,ratio=ratio,draw=seed,ids=indices,
                            stops=stops,split=sha([A.identity(obs[i][0]) for i in indices])))
    for n in SIZES:
        add(n,0,0,original[:n])
    for seed in SEEDS:
        ordered = sorted(eligible,key=lambda i:sha([seed,fold,A.identity(obs[i][0])]))
        stop = [i for i in ordered if obs[i][0]["gold"]==T.STOP]
        go = [i for i in ordered if obs[i][0]["gold"]!=T.STOP]
        for ratio in RATIOS:
            for n in SIZES:
                k = n*ratio//100
                ids = set(stop[:k]+go[:n-k])
                add(n,ratio,seed,[i for i in ordered if i in ids])
    return dict(train=designs,cal=calibration,test=evaluation)


def protocol(root):
    obs,cf,cal,ids = inputs(root)
    plan = dict(code={p.name:file_sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        parent=S.version(),external=[file_sha(Path(m.__file__)) for m in (D,Q,P)],tooltalk=T.DIGEST,complex=D.DIGEST,
        source=[A.identity(k) for k,m in obs],external_cal=ids,external_eval=[k for k,*_ in cf],
        external_cal_sha=sha(cal),folds=[partition(obs,f) for f in B.FOLDS],
        models={m:B.revision(m) for m in MODELS.values()},methods=list(METHODS))
    return plan,obs,cf,cal


def target_shift(evidence):
    """Fixed-point label-shift estimate, symmetric smoothing by one pseudo-count per class."""
    if len(evidence)==0 or not np.isfinite(evidence).all():
        raise ValueError("invalid calibration scores")
    offset = 0.
    for _ in range(100):
        p = (1.+expit(evidence+offset).sum())/(2.+len(evidence))
        new = float(logit(p))
        if abs(new-offset)<1e-8:
            return new
        offset = new
    return offset


def fit(x,y,weighted):
    x = np.asarray(x,dtype=float)
    y = np.asarray(y,dtype=bool)
    center,std = x.mean(0),x.std(0)+1e-6
    m = LogisticRegression(C=10.,max_iter=1000,random_state=0,
           class_weight="balanced" if weighted else None).fit(unit((x-center)/std),y)
    return dict(center=center,std=std,coef=m.coef_[0],bias=float(m.intercept_[0]),
                prior=float(logit(y.mean())))


def scores(head,x):
    return unit((x-head["center"])/head["std"])@head["coef"]+head["bias"]


def variants(head,weighted,cal):
    # Estimate one shift per fitted head and domain. All four decision rules share it.
    prior = head["prior"]
    shift = target_shift(scores(head,cal)-(0. if weighted else prior))
    base = "weighted" if weighted else "binary"
    return {base:0.,base+"_prior":-prior,base+"_em":shift,base+"_prior_em":shift-prior}
