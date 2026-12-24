"""62. Paired replication of the post-search policy on fresh training draws."""
from time import perf_counter

import pandas as pd

from . import crossfit as C
from .crossfit import N, Store, _csv


def start_actions(episodes):
    return [(x["task_id"],x["branch"],x["steps"][0]["action"],x["steps"][0]["arguments"])
            for x in episodes]


def block(model,root,draw,size):
    groups = N.S.build_transfer_set(size,6201)
    for seed,kind in ((6202,"invalid"),(6203,"empty")):
        groups[kind] = [N.catalogue(t,kind) for t in N.controlled(size//2,seed)]
    probes = N.controlled(size,6204)
    e = C.experiment(62,model,root,f"d{draw}",size,draw,N.Finish)
    tasks = N.F.inputs(e,draw,{**groups,"probe":probes})
    e.maps,info = N.fit(e,tasks,draw,[("full",(110,),("single","B"))])
    if not e.maps:
        raise ValueError("no valid training anchors")
    start = perf_counter()
    e.train_post(tasks[:110])
    post_s = perf_counter()-start
    N.route(e)
    specs = {k:{} for k in e.variants}
    costs = {k:info[key]["prepare_s"]+post_s for k,(key,_) in e.policies.items()}
    e.finalize(specs,costs)
    rows = e.assess(groups,specs,costs,rollout=True)
    scores = {}
    for r in rows:
        tag,g = r["method"],r["group"]
        key,policy = e.policies[tag]
        episodes = e.episodes_by_tag["transfer:"+g,tag]
        ref = e.episodes_by_tag["transfer:"+g,key+"_D"]
        if start_actions(episodes)!=start_actions(ref):
            raise ValueError("post policy changed an initial action")
        rec = scores.setdefault(g,{})
        rec[tag] = N._pairs(episodes,"success")
        rec[tag+"!risk"] = N._pairs([dict(x,risk=bool(x["violations"])) for x in episodes],"risk")
        r.update(model=model,draw=draw,variant=tag,policy=policy,method=info[key]["method"],
            train=110,pool=len(tasks),post_s=post_s,episodes=len(episodes),
            fixed_vs_D=sum(x["success"] and not y["success"] for x,y in zip(episodes,ref)),
            broken_vs_D=sum(not x["success"] and y["success"] for x,y in zip(episodes,ref)),
            confirmed=sum(x["success"] and x["reason"]=="order confirmed" for x in episodes),
            handoffs=sum(x["success"] and x["reason"]=="handed over to the user" for x in episodes),
            violations=sum(bool(x["violations"]) for x in episodes),
            correct_stop=sum(x["success"] and x["steps"][-1]["action"]=="stop_no_option" for x in episodes))
    logs = N.probe(e,probes)
    e.report(conclusion="№62 · результаты Dstop при фиксированном первом действии.",
             next_step="Сопоставить нарушения, подтверждения и успешные остановки по составам train.")
    return dict(rows=rows,probes=logs,scores=scores,run_id=e.run_id)


def run62(*,models=C.MODELS,root=None,draws=tuple(range(621,626)),size=32,resume=True):
    out = Store(root).results/"ijcai/62"
    out.mkdir(parents=True,exist_ok=True)
    rows,stats,logs = [],[],[]
    for model in models:
        blocks = []
        for draw in draws:
            b = N.checkpoint(out,[C.version(),62,model,draw,size],lambda:block(model,root,draw,size),resume)
            blocks.append(b)
            rows.extend(b["rows"])
            logs.extend(dict(x,draw=draw,model=model) for x in b["probes"])
            _csv(out/"progress.csv",rows)
            _csv(out/"probes.csv",logs)
        stats.extend(dict(x,model=model) for x in N.contrasts(55,blocks))
    _csv(out/"summary.csv",rows)
    _csv(out/"comparisons.csv",stats)
    return pd.DataFrame(rows),pd.DataFrame(stats)
