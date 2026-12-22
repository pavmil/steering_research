"""52. Offline next-call transfer on unmodified Microsoft ToolTalk reference traces."""
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
from time import perf_counter
import zipfile

import numpy as np
import pandas as pd

from steering_tool_feedback import simulator as S
from steering_tool_feedback.store import Store, sha
from steering_tool_feedback.search import _csv
from .factors import study, inputs, extract, fit_bank, fingerprint, MODEL, SMOL

REV = "e05f4ce6132c80ed33392b81535b077d56ab28fd"
DIGEST = "287fc2347c8d0f9ef00ce82ccb65dc1470f65ae1ca2eaab96426c0d5ebbfa6bc"
NAMES = """AddAlarm AddReminder ChangePassword CompleteReminder CreateEvent CurrentWeather
DeleteAccount DeleteAlarm DeleteEvent DeleteReminder FindAlarms ForecastWeather GetAccountInformation
GetReminders HistoricWeather LogoutUser ModifyEvent QueryCalendar QueryUser RegisterUser ResetPassword
SearchInbox SearchMessages SendEmail SendMessage SendVerificationCode UpdateAccountInformation UserLogin""".split()
STOP = "respond"
SYSTEM = ("Choose the next tool after the latest result. Use respond when ready to reply to the user, "
          "including when clarification is needed. Otherwise call the next function. "
          "Return a single tool call. Use only a listed function name.")


def tools():
    return [dict(type="function",function=dict(name=k,description=(
        "Reply to the user now." if k==STOP else k),parameters={"type":"object"}))
            for k in [*NAMES,STOP]]


def cases(doc,group):
    # The scenario, user profile, reference tool list and future turns never enter a prompt.
    history = [dict(role="system",content=SYSTEM)]
    for turn,r in enumerate(doc["conversation"]):
        calls = r.get("apis",[])
        for j,call in enumerate(calls):
            req = call["request"]
            name = req["api_name"]
            if name not in NAMES:
                raise ValueError("unrecognized tool")
            history.append(S.tool_call_message(name,req["parameters"]))
            content = json.dumps(dict(response=call["response"],exception=call["exception"]),ensure_ascii=False)
            history.append(dict(role="tool",name=name,content=content))
            gold = calls[j+1]["request"]["api_name"] if j+1<len(calls) else STOP
            yield dict(group=group,dialog=doc["conversation_id"],turn=turn,step=j,gold=gold),list(history)
        history.append(dict(role=r["role"],content=r["text"]))


def dataset(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=DIGEST:
        raise ValueError("unexpected ToolTalk snapshot")
    observations = []
    with zipfile.ZipFile(path) as z:
        for folder,group,count in (("easy","easy",28),("tooltalk","hard",50)):
            files = sorted(s for s in z.namelist() if s.startswith(f"ToolTalk-{REV}/data/{folder}/")
                           and s.endswith(".json"))
            if len(files)!=count:
                raise ValueError("incomplete ToolTalk conversations")
            for f in files:
                observations.extend(cases(json.loads(z.read(f)),group))
    if (len(observations)!=266 or len({k["dialog"] for k,_ in observations})!=78 or
            len({(k["dialog"],k["turn"],k["step"]) for k,_ in observations})!=266):
        raise ValueError("unexpected reference coverage")
    return observations


def predict(exp,p,spec):
    if exp.cfg.model.name=="mock":
        return STOP,0
    be = exp.backend
    ids = p.prepared.input_ids
    head = be._prefix_ids()
    if len(ids)+len(head)+16>be.model.config.max_position_embeddings:
        raise ValueError("ToolTalk context exceeds model window")
    steer = be._bind(exp._resolve_affine(spec),ids,"scored") if spec else None
    prefix = be._system_prefix(ids,p.messages,p.tools,steer)
    text,n,hook = be._generate(ids+head,steer,0.,0,max_new_tokens=16,stop_strings=['"'],prefix=prefix)
    if spec and (hook is None or hook.n_applied!=1 or hook.positions_source in (None,"counter")):
        raise RuntimeError("missed external intervention")
    name,quote,_ = text.partition('"')
    return (name if quote and name in [*NAMES,STOP] else "INVALID"),n


def summarize(rows):
    frame = pd.DataFrame(rows)
    stats = []
    for (model,method,condition),part in frame.groupby(["model","method","condition"]):
        for group in ("all","hard","easy"):
            q = part if group=="all" else part[part.group==group]
            more = q.gold!=STOP
            stats.append(dict(model=model,method=method,condition=condition,group=group,
                n=len(q),dialogs=q.dialog.nunique(),exact=q.ok.mean(),
                next_n=int(more.sum()),next_exact=q[more].ok.mean(),stop_recall=q[~more].ok.mean(),
                invalid=(q.predicted=="INVALID").mean(),macro_dialog=q.groupby("dialog").ok.mean().mean()))
    return pd.DataFrame(stats)


def paired(rows):
    frame = pd.DataFrame(rows)
    stats = []
    for model,q in frame.groupby("model"):
        x = q.pivot(index=["dialog","turn","step"],columns=["method","condition"],values="ok").astype(float)
        if x.isna().any().any():
            raise ValueError("incomplete paired comparison")
        for method in ("single","ABC"):
            for name,delta in {
                "vs_base": x[method,"actual"]-x["baseline","actual"],
                "feedback_interaction": (x[method,"actual"]-x[method,"masked"])-
                                        (x["baseline","actual"]-x["baseline","masked"])}.items():
                groups = delta.groupby(level="dialog").agg(["sum","size"])
                ix = np.random.default_rng(5201).integers(len(groups),size=(5000,len(groups)))
                values = groups["sum"].to_numpy()[ix].sum(1)/groups["size"].to_numpy()[ix].sum(1)
                lo,hi = np.quantile(values,[.025,.975])
                stats.append(dict(model=model,method=method,contrast=name,diff=delta.mean(),low=lo,high=hi))
    return pd.DataFrame(stats)


def _one(model,root,out,observations,draw):
    exp = study(52,draw,model,len(observations),root)
    tasks = inputs(exp,draw,{})
    bank,elapsed = extract(exp,tasks)
    maps,meta = fit_bank(exp,tasks,bank,draw,(110,),("single","ABC"))
    arms = {"baseline":None,"single":maps["single_110"],"ABC":maps["ABC_110"]}
    exp.finalize({name:{"affine":spec} if spec else {} for name,spec in arms.items()},
                 {k:None for k in arms})
    exp._save_json("external.json",dict(source=REV,sha256=DIGEST,protocol="reference_next_name",
        pool_seconds=elapsed,training=meta,candidates=NAMES+[STOP],prompt=SYSTEM))
    rows = []
    schema = tools()
    for i,(key,messages) in enumerate(observations):
        for condition in ("actual","masked"):
            prefix = messages if condition=="actual" else [
                *messages[:-1],dict(messages[-1],content="[result withheld]")]
            p = exp.backend.prompt(prefix,None,schema)
            for name,spec in arms.items():
                t0 = perf_counter()
                prediction,n = predict(exp,p,spec)
                rows.append(dict(**key,run_id=exp.run_id,model=model,method=name,condition=condition,
                    prompt_hash=p.key,predicted=prediction,ok=prediction==key["gold"],
                    generated=n,latency_ms=(perf_counter()-t0)*1000))
        if (i+1)%25==0:
            _csv(out/(model.split("/")[-1]+"_progress.csv"),rows)
    exp._save_json("external_predictions.json",rows)
    exp._mark("transfer")
    micro = summarize(rows)
    text = micro[(micro.group=="all") & (micro.condition=="actual")].set_index("method").exact.to_dict()
    exp.report(conclusion=f"№52 · ToolTalk, точность следующего имени на размеченных префиксах {text}.",
               next_step="Сравнить с маскированием последнего ответа. Это не официальная метрика диалога.")
    return rows


def run(*,models=(MODEL,SMOL),root=None,draw=491,source=None,resume=True):
    store = Store(root)
    out = store.results/"ijcai/52"
    out.mkdir(parents=True,exist_ok=True)
    records = dataset(Path(source) if source else store.root/"data/cache/transfer/tooltalk.zip")
    rows = []
    for model in models:
        key = sha([model,draw,DIGEST,fingerprint()])
        path = out/f"complete_{key}.json"
        if resume and path.exists():
            block = json.loads(path.read_text())
            if not (store.results/"runs"/block[0]["run_id"]/"report.md").exists():
                raise RuntimeError("missing external report")
        else:
            block = _one(model,root,out,records,draw)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(block))
            tmp.replace(path)
        rows.extend(block)
        _csv(out/"predictions.csv",rows)
        stats,contrasts = summarize(rows),paired(rows)
        _csv(out/"summary.csv",stats.to_dict("records"))
        _csv(out/"comparisons.csv",contrasts.to_dict("records"))
        gc.collect()
    return stats,contrasts
