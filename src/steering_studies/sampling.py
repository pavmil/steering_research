"""47/48. Matched subsets and bagging of the fixed linear expert from study 26."""
from collections import defaultdict
from dataclasses import replace
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from steering_tool_feedback import interventions as IV, simulator as S
from steering_tool_feedback.action_stack import _merge
from steering_tool_feedback.pair_grid import _specialists
from steering_tool_feedback.replication import Repeat, MODEL, SIZES, config, _crossed, _pairs
from steering_tool_feedback.search import _csv
from steering_tool_feedback.store import sha, Store, file_sha

BOOKS = {47:"47_selection",48:"48_ensemble"}
DRAWS = (471,472,473,474,475)


def rankings(h,ok):
    """IDs always denote pairs. Select by train signals only, with stable ties."""
    n = len(h)//2
    delta = h[::2].astype(float)-h[1::2]
    strength = np.linalg.norm(delta,axis=1)
    errors = (~ok).reshape(n,2).sum(1)
    # Sign-invariant directional diversity. The first pair is most central.
    unit = delta/np.maximum(strength[:,None],1e-12)
    distance = 1.-np.abs(unit@unit.T).clip(0,1)
    i = int(distance.mean(1).argmin())
    diverse, nearest = [],np.full(n,np.inf)
    for _ in range(n):
        diverse.append(i)
        nearest = np.minimum(nearest,distance[i])
        nearest[diverse] = -1.
        i = int(nearest.argmax())
    # Every fifth slot, starting at zero, reserves a pair with a correct branch.
    # Otherwise the hardest subset may have no centroid for contrast_targets.
    from collections import deque
    anchors = deque(np.flatnonzero(errors<2).tolist())
    hard = deque(np.argsort(-errors,kind="stable").tolist())
    mixed,used = [],set()
    for i in range(n):
        while anchors and anchors[0] in used:
            anchors.popleft()
        while hard and hard[0] in used:
            hard.popleft()
        choice = (anchors if anchors and i%5==0 else hard).popleft()
        mixed.append(choice)
        used.add(choice)
    return dict(diverse=diverse,errors=mixed,
                contrast=np.argsort(-strength,kind="stable").tolist())


def linear(h,ok,gold,ids,cfg,rank=8):
    ix = np.sort(np.asarray(ids,dtype=int))
    if not len(ix) or len(set(ix))!=len(ix):
        raise ValueError("invalid pair subset")
    branches = (2*ix[:,None]+[0,1]).ravel()
    x,y,a = h[branches],ok[branches],gold[branches]
    if not y.any():
        raise ValueError("no positive anchors in this train subset")
    target = IV.contrast_targets(x,y,a)
    local = replace(cfg,act=replace(cfg.act,ranks=[rank]))
    return _merge(_specialists(x,target,a,2.,local),"search",None)


def average(maps,rank=None):
    """Compile the mean into one affine update. Truncation uses only the learned slope."""
    u = np.hstack([m.U for m in maps])/len(maps)
    p = np.vstack([m.P for m in maps])
    b = np.mean([m.a0 for m in maps],axis=0)
    if rank is not None:
        q,r = np.linalg.qr(u.astype(float))
        v,t = np.linalg.qr(p.T.astype(float))
        left,s,right = np.linalg.svd(r@t.T,full_matrices=False)
        u = q @ (left[:,:rank]*s[:rank])
        p = right[:rank] @ v.T
    return IV.AffineMap(u.astype("f"),p.astype("f"),b.astype("f"),dict(members=len(maps)))


def _one(number,draw,groups,cfg,root):
    exp = Repeat(cfg,root=root,verbose=False)
    exp.inputs(groups,draw)
    exp.setup()
    exp.by_stage,exp.episodes_by_tag = {},{}
    (states,ok,gold,_,tasks),elapsed = exp._extract()
    h = states[cfg.act.layers[0]]
    assert len(tasks)==220 and len(h)==440
    tick = perf_counter()
    orders = rankings(h,ok) if number==47 else {}
    rank_s = perf_counter()-tick
    specs,costs,meta,subsets = {},{},{},{}
    def add(name,n,am,indices,seconds):
        key = f"{name}_{n}"
        spec = exp.save_map(key,am)
        specs[key] = {"affine":spec}
        costs[key] = None  # Pool extraction serves several sizes, not a cold-start comparison.
        ids = sorted(set(i for subset in indices for i in subset))
        meta[key] = dict(selected_unique=len(ids),selected_hash=sha([S.signature(tasks[i]) for i in ids]),
                         base_errors=int((~ok.reshape(-1,2)[ids]).sum()),method=name,train=n,draw=draw,rank=am.rank,pool_s=elapsed,
                         fit_s=seconds,ranking_all_s=rank_s,pool_n=len(tasks))
        subsets[key] = [[tasks[i].task_id for i in idx] for idx in indices]
    for n in SIZES:
        prefix = list(range(n))
        tick = perf_counter()
        single = linear(h,ok,gold,prefix,cfg)
        add("single",n,single,[prefix],perf_counter()-tick)
        if number==47:
            if n==220:
                continue
            for name,order in orders.items():
                tick = perf_counter()
                ids = sorted(order[:n])
                am = linear(h,ok,gold,ids,cfg)
                add(name,n,am,[ids],perf_counter()-tick)
        else:
            tick = perf_counter()
            large = linear(h,ok,gold,prefix,cfg,rank=40)
            add("rank40",n,large,[prefix],perf_counter()-tick)
            tick = perf_counter()
            rng = np.random.default_rng([4801,draw,n])
            bags = [sorted(rng.choice(n,size=4*n//5,replace=False).tolist()) for _ in range(5)]
            parts = [linear(h,ok,gold,ids,cfg) for ids in bags]
            fit_s = perf_counter()-tick
            for name,rank in (("mean5",None),("mean5_rank8",8)):
                tick = perf_counter()
                am = average(parts,rank)
                add(name,n,am,bags,fit_s+perf_counter()-tick)
    exp._save_json("membership.json",subsets)
    exp.finalize(specs,costs)
    rows = exp.assess(groups,specs,costs)
    pairs = {}
    for row in rows:
        key,g = row["method"],row["group"]
        records = exp.state["records"]["transfer:"+g]["linmap@"+key]
        pairs.setdefault(g,{})[key] = _pairs(records,"ok")
        row.update(meta[key])
    exp.report(conclusion=f"№{number} · состав {draw}, одна выборка состояний на пул. Разведка.",
               next_step="Сравнить с single по целым парам, проверить разброс между составами.")
    return dict(run_id=exp.run_id,rows=rows,pairs=pairs)


def compare(blocks):
    values = defaultdict(list)
    for block in blocks:
        for g,arms in block["pairs"].items():
            for tag,a in arms.items():
                name,n = tag.rsplit("_",1)
                if name=="single":
                    continue
                b = arms["single_"+n]
                if a.keys()!=b.keys():
                    raise ValueError("unmatched transfer pairs")
                values[g,int(n),name].append([a[k]-b[k] for k in sorted(a)])
    stats = []
    for (group,n,name),diff in values.items():
        delta = np.asarray(diff)
        low,_,high = _crossed(delta)
        stats.append(dict(group=group,train=n,method=name,diff=delta.mean(),low=low,high=high,
                          wins=int((delta.mean(1)>0).sum()),draws=len(delta)))
    return stats


def run(number,*,model=MODEL,root=None,draws=DRAWS,size=100,resume=True):
    if number not in BOOKS or not draws or len(set(draws))!=len(draws):
        raise ValueError("expected 47/48 with unique train draws")
    groups = S.build_transfer_set(size,4701)
    store = Store(root)
    out = store.results/"ijcai"/str(number)
    out.mkdir(parents=True,exist_ok=True)
    package = Path(__file__).parent.parent/"steering_tool_feedback"
    code = [file_sha(Path(__file__)),*[file_sha(f) for f in sorted(package.rglob("*.py"))]]
    blocks = []
    for draw in draws:
        cfg = config(40,220,draw,size,model)
        cfg.name = f"sampling-{number}-{draw}"
        cfg.notebook = f"notebooks/{BOOKS[number]}.ipynb"
        cfg.transfer.seed = 4701
        cfg.notes = f"№{number} · {draw}, 55/110/220, pair_w2_search. Без отбора на переносе и test."
        token = sha([number,draw,cfg.hash(),code,model,size])
        path = out/f"{draw}_{token}.json"
        if resume and path.exists():
            block = json.loads(path.read_text())
            if not (store.results/"runs"/block["run_id"]/"report.md").is_file():
                raise RuntimeError("missing report for "+block["run_id"])
        else:
            block = _one(number,draw,groups,cfg,root)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(block,default=lambda v:v.item()))
            tmp.replace(path)
        blocks.append(block)
        rows = [r for part in blocks for r in part["rows"]]
        _csv(out/"progress.csv",rows)
        gc.collect()
    stats = compare(blocks)
    _csv(out/"comparisons.csv",stats)
    _csv(out/"summary.csv",rows)
    return pd.DataFrame(rows),pd.DataFrame(stats)
