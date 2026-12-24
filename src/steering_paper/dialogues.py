"""61. Local Microsoft ToolTalk execution with reference history at each new user turn."""
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from functools import lru_cache
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import zipfile

import numpy as np
import pandas as pd

from steering_tool_feedback import simulator as S
from steering_tool_feedback.windows import prepare_prompt
from . import crossfit as C
from .crossfit import T, N, Store, sha, _csv

LIMIT = 8
METHODS = ("baseline","full_single","full_single_Dstop","lora","lora_after","lora_single","lora_single_Dstop")
PACKAGE = "_stf_tooltalk_"+T.REV[:12]


def vectorizer(path):
    # sent2vec 0.3.0 default BertVectorizer, one string per call, first hidden token.
    import torch
    from transformers import DistilBertTokenizer,DistilBertModel
    tok = DistilBertTokenizer.from_pretrained(str(path),local_files_only=True)
    model = DistilBertModel.from_pretrained(str(path),local_files_only=True).eval()
    @lru_cache(maxsize=2048)
    def vector(text):
        ids = tok.encode(text,add_special_tokens=True)
        if len(ids)>512:
            raise ValueError("semantic comparison exceeds DistilBERT context")
        with torch.no_grad():
            return model(torch.tensor([ids],dtype=torch.long))[0][0,0].numpy()
    return vector


@contextmanager
def simulator(archive,bert=None):
    """Load only the pinned local executor, seven tool suites and synthetic databases."""
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=T.DIGEST:
        raise ValueError("unexpected archive")
    if PACKAGE in sys.modules:
        raise RuntimeError("nested simulator")
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(archive) as z:
        base = Path(tmp)
        db = base/"db"
        db.mkdir()
        root = f"ToolTalk-{T.REV}/"
        modules = ["__init__","utils/__init__","utils/file_utils","evaluation/__init__",
            "evaluation/tool_executor"]+["apis/"+name for name in
            "__init__ api utils exceptions account alarm calendar email message reminder weather".split()]
        for name in modules:
            path = base/(name+".py")
            path.parent.mkdir(parents=True,exist_ok=True)
            source = z.read(root+"src/tooltalk/"+name+".py").decode()
            source = source.replace("from tooltalk.","from "+PACKAGE+".")
            # Supply the default single-text encoder below, without the unused gensim stack.
            source = source.replace("from sent2vec.vectorizer import Vectorizer","")
            path.write_text(source)
        docs = {}
        for file in sorted(z.namelist()):
            if not file.endswith(".json"):
                continue
            if file.startswith(root+"data/databases/"):
                (db/Path(file).name).write_bytes(z.read(file))
            if file.startswith((root+"data/easy/",root+"data/tooltalk/")):
                d = json.loads(z.read(file))
                docs[d["conversation_id"]] = d
        if len(docs)!=78:
            raise ValueError("missing conversations")
        try:
            spec = importlib.util.spec_from_file_location(PACKAGE,base/"__init__.py")
            package = importlib.util.module_from_spec(spec)
            sys.modules[PACKAGE] = package
            spec.loader.exec_module(package)
            api = importlib.import_module(PACKAGE+".apis")
            # Avoid any encoder call for identical strings, including during oracle replay.
            encoder = []
            def compare(a,b):
                if a is None:
                    return 0.
                if a==b:
                    return 1.
                if not encoder:
                    if bert is None:
                        raise RuntimeError("missing DistilBERT")
                    encoder.append(vectorizer(bert))
                x,y = encoder[0](a),encoder[0](b)
                return float(np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)))
            for key,mod in list(sys.modules.items()):
                if key.startswith(PACKAGE+".apis.") and hasattr(mod,"semantic_str_compare"):
                    mod.semantic_str_compare = compare
            executor = importlib.import_module(PACKAGE+".evaluation.tool_executor").ToolExecutor
            class Local(executor):
                def execute_tool(self,api_name,parameters):
                    try:
                        return super().execute_tool(api_name,parameters)
                    except (KeyError,TypeError,ValueError,AttributeError,IndexError,OverflowError) as err:
                        req = dict(api_name=api_name,parameters=parameters)
                        return req,dict(response=None,exception="Invalid arguments: "+type(err).__name__)

                def compare_api_calls(self,prediction,ground_truth):
                    try:
                        return super().compare_api_calls(prediction,ground_truth)
                    except (KeyError,TypeError,ValueError,AttributeError,IndexError):
                        self.invalid_comparisons += 1
                        return False
            ex = Local(init_database_dir=str(db))
            ex.invalid_comparisons = 0
            if set(ex.apis)!=set(T.NAMES):
                raise ValueError("unexpected catalogue")
            tools = []
            for cls in api.ALL_APIS:
                fn = cls.to_openai_doc()
                fn["parameters"]["required"] = [k for k in fn.pop("required") if k!="session_token"]
                fn["parameters"]["properties"].pop("session_token",None)
                tools.append(dict(type="function",function=fn))
            yield ex,docs,tools+[T.tools()[-1]]
        finally:
            for k in list(sys.modules):
                if k==PACKAGE or k.startswith(PACKAGE+"."):
                    del sys.modules[k]


def replay(ex,doc):
    """Only for simulator self-test. Never used as the model policy."""
    def oracle(metadata,history):
        turn = sum(t["role"]!="api" for t in history)
        previous = 0
        for t in reversed(history):
            if t["role"]!="api":
                break
            previous += 1
        calls = doc["conversation"][turn].get("apis",[])
        if previous==len(calls):
            return dict(role="assistant",text="")
        req = deepcopy(calls[previous]["request"])
        req["parameters"].pop("session_token",None)
        return dict(role="api",request=req)
    return ex.evaluate_predictions(ex.run_conversation(deepcopy(doc),oracle))["metrics"]


def messages(metadata,history):
    context = {k:metadata.get(k) for k in ("location","timestamp","username")}
    system = ("Choose the next tool or respond to the user. Call one function at a time with its "
              "JSON arguments. Use respond when ready to reply or ask for clarification. "
              "Current user context: "+json.dumps(context,ensure_ascii=False))
    result = [dict(role="system",content=system)]
    for t in history:
        if t["role"]!="api":
            result.append(dict(role=t["role"],content=t["text"]))
            continue
        name = t["request"]["api_name"]
        args = {k:v for k,v in (t["request"]["parameters"] or {}).items() if k!="session_token"}
        result.append(S.tool_call_message(name,args))
        reply = dict(response=t["response"],exception=t["exception"])
        if isinstance(reply["response"],dict):
            reply["response"] = {k:v for k,v in reply["response"].items() if k!="session_token"}
        result.append(dict(role="tool",name=name,content=json.dumps(reply,ensure_ascii=False)))
    return result


def decode(raw):
    try:
        call = json.loads(raw.partition("</tool_call>")[0].strip())
        name = call["name"]
        args = call.get("arguments",{})
        if name==T.STOP:
            return dict(role="assistant",text="")
        if name not in T.NAMES or not isinstance(args,dict):
            return None
        args.pop("session_token",None)
        return dict(role="api",request=dict(api_name=name,parameters=args))
    except (ValueError,KeyError,TypeError,AttributeError,RecursionError):
        return None


def generate(e,msgs,tools,spec):
    if e.cfg.model.name=="mock":
        return dict(role="assistant",text="")
    be = e.backend
    if msgs[-1]["role"]=="tool":
        ids = be.prompt(msgs,None,tools).prepared.input_ids
    else:
        if spec is not None:
            raise ValueError("intervention before feedback")
        ids = prepare_prompt(be.tok,msgs,tools=tools,template_kwargs=be.template_kwargs,locate=False).input_ids
    head = be._prefix_ids()
    if len(ids)+len(head)+192>be.model.config.max_position_embeddings:
        raise ValueError("dialogue exceeds context")
    steer = be._bind(e._resolve_affine(spec),ids,"scored") if spec else None
    prefix = be._system_prefix(ids,msgs,tools,steer)
    text,_,hook = be._generate(ids+head,steer,0.,0,max_new_tokens=192,
                              stop_strings=["</tool_call>"],prefix=prefix)
    if spec and (hook.n_applied!=1 or hook.positions_source in (None,"counter")):
        raise RuntimeError("missed steering hook")
    return decode(be.tok.decode(head,skip_special_tokens=False).split("<tool_call>")[-1]+text)


def dialog(e,ex,doc,tools,specs,router,lora,method,cache):
    errors = dict(invalid=0,caps=0)
    def predict(meta,history):
        n = 0
        for t in reversed(history):
            if t["role"]!="api":
                break
            n += 1
        if n>=LIMIT:
            errors["caps"] += 1
            return dict(role="assistant",text="")
        msgs = messages(meta,history)
        use_lora = method.startswith("lora") and (method!="lora_after" or n>0)
        spec = None
        if n and method in ("full_single","full_single_Dstop","lora_single","lora_single_Dstop"):
            spec = specs["full_single"]
            if method.endswith("_Dstop"):
                p = e.backend.prompt(msgs,None,tools)
                if router(e.hidden(p)):
                    spec = specs["respond"]
        key = sha([msgs,use_lora,spec.affine_id if spec else None])
        if key not in cache:
            ctx = e.backend._adapter_ctx(lora) if lora and use_lora else nullcontext()
            with ctx:
                cache[key] = generate(e,msgs,tools,spec)
        answer = cache[key]
        if answer is None:
            errors["invalid"] += 1
            return dict(role="assistant",text="")
        return deepcopy(answer)
    ex.invalid_comparisons = 0
    run = ex.run_conversation(deepcopy(doc),predict)
    result = ex.evaluate_predictions(run)
    detail = []
    for i,turn in enumerate(result["conversation"]):
        if turn["role"]!="assistant":
            continue
        goals = turn.get("apis",[])
        preds = [p for p in turn.get("predictions",[]) if p["role"]=="api"]
        for j in range(max(len(goals),len(preds))):
            def request(items):
                if j>=len(items):
                    return None,{}
                call = items[j]["request"]
                return call["api_name"],{k:v for k,v in call["parameters"].items() if k!="session_token"}
            gold,args = request(goals)
            actual,params = request(preds)
            detail.append(dict(turn=i,step=j,gold=gold,predicted=actual,name=gold==actual,
                exact_args=gold==actual and args==params,matched=j<len(preds) and preds[j]["match"],
                exception=j<len(preds) and preds[j]["exception"] is not None))
    return dict(method=method,dialog=doc["conversation_id"],**result["metrics"],**errors,
        strict_success=result["metrics"]["success"] and not any(errors.values()),
        compare_errors=ex.invalid_comparisons,details=detail)


def fold61(b,obs,root,out,archive,bert,resume):
    fold,model,seed = b["fold"],b["model"],b["seed"]
    train,test = C.split(obs,fold)
    ids = {k["dialog"] for k,_ in test}
    e = C.experiment(61,model,root,f"f{fold}-s{seed}",len(ids),seed)
    if C.prepare(e,train,test,fold)!=b["split"]:
        raise ValueError("different fold from training")
    specs,router = C.restore(e,b)
    lora = C.load_adapter(e,b["adapter"])
    e.finalize({name:dict(affine=s) for name,s in specs.items()},{k:None for k in specs})
    rows = []
    with simulator(archive,bert) as (ex,docs,tools):
        e._save_json("protocol.json",dict(train_run=b["run_id"],tools=tools,cap=LIMIT,
            vectorizer="distilbert-base-uncased CLS",methods=METHODS))
        for did in sorted(ids):
            path = out/("dialog_"+sha([C.version(),b["run_id"],did])+".json")
            if resume and path.exists():
                batch = json.loads(path.read_text())
                if [r["method"] for r in batch]!=list(METHODS):
                    raise ValueError("incomplete dialogue checkpoint")
            else:
                cache = {}
                batch = [dict(dialog(e,ex,docs[did],tools,specs,router,lora,tag,cache),
                        model=model,fold=fold,seed=seed,group=next(k["group"] for k,_ in test if k["dialog"]==did),
                        run_id=e.run_id) for tag in METHODS]
                temp = path.with_suffix(".tmp")
                temp.write_text(json.dumps(batch))
                temp.replace(path)
            rows.extend(batch)
    e._save_json("dialogues.json",rows)
    e._mark("transfer")
    e.report(conclusion=f"№61 · {len(ids)} диалогов, предыдущие ходы эталонные, API локальные.",
        next_step="Сопоставить ошибки выбора, аргументов и лишние действия.")
    return dict(rows=rows,run_id=e.run_id)


def aggregate(rows):
    df = pd.DataFrame([{k:v for k,v in r.items() if k!="details"} for r in rows])
    summary,contrasts = [],[]
    for model,d in df.groupby("model"):
        for group in ("all","hard","easy"):
            q = d if group=="all" else d[d.group==group]
            if q.empty:
                continue
            pivot = q.pivot(index="dialog",columns="method",values="success").astype(float)
            if pivot.isna().any().any():
                raise ValueError("unmatched methods")
            for tag,part in q.groupby("method"):
                meta = dict(model=model,group=group,method=tag)
                preds,gt,actions = part.predictions.sum(),part.ground_truths.sum(),part.actions.sum()
                summary.append(dict(**meta,dialogs=len(part),success=part.success.mean(),
                    strict_success=part.strict_success.mean(),recall=part.matches.sum()/gt,
                    precision=part.matches.sum()/max(1,preds),bad_action_rate=part.bad_actions.sum()/max(1,actions),
                    invalid=part.invalid.sum(),caps=part.caps.sum(),compare_errors=part.compare_errors.sum()))
                for ref in ("baseline","lora"):
                    if tag==ref:
                        continue
                    delta = (pivot[tag]-pivot[ref]).values
                    idx = np.random.default_rng(6101).integers(len(delta),size=(5000,len(delta)))
                    lo,hi = np.quantile(delta[idx].mean(1),[.025,.975])
                    contrasts.append(dict(**meta,reference=ref,diff=delta.mean(),low=lo,high=hi,
                        fixed=int((delta>0).sum()),broken=int((delta<0).sum())))
    return df,summary,contrasts


def run61(*,root=None,source=None,resume=True):
    store = Store(root)
    out = store.results/"ijcai/61"
    out.mkdir(parents=True,exist_ok=True)
    archive = Path(source) if source else store.root/"data/cache/transfer/tooltalk.zip"
    blocks,_ = C.previous(root)
    obs = C.data(root,archive)
    rows = []
    first = blocks[0]["seed"]
    for b in blocks:
        if b["seed"]!=first:
            continue
        key = [C.version(),61,b["run_id"],T.DIGEST]
        block = N.checkpoint(out,key,lambda:fold61(b,obs,root,out,archive,archive.parent/"distilbert",resume),resume)
        rows.extend(block["rows"])
        df,summary,contrasts = aggregate(rows)
        _csv(out/"dialogues.csv",df.to_dict("records"))
        _csv(out/"calls.csv",[dict(x,model=r["model"],method=r["method"],dialog=r["dialog"])
                              for r in rows for x in r["details"]])
        _csv(out/"summary.csv",summary)
        _csv(out/"comparisons.csv",contrasts)
    return pd.DataFrame(summary),pd.DataFrame(contrasts)
