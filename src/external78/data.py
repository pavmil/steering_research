"""Read only pinned JSON. Never import or execute a benchmark tool."""
import hashlib
import json
from pathlib import Path
from toolrouting.base import T, sha

REV = "5dc7739343f8c87aee465931ba66db13a0fb5dd4"
FILE = "ComplexFuncBench.jsonl"
URL = f"https://huggingface.co/datasets/zai-org/ComplexFuncBench/resolve/{REV}/{FILE}"
DIGEST = "be1e0f5951b666f6543b946e915a431a39bbda1807481878eb331245276ac088"
DOMAINS = ("Attraction","Car-Rental","Cross","Flights","Hotels")
SEED = 7801
PER_DOMAIN = 20
BUDGET = 1600


def compact(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(",",":"),sort_keys=True,allow_nan=False)


def select(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=DIGEST:
        raise ValueError("Unexpected ComplexFuncBench checksum")
    docs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(docs)!=1000 or len({d["id"] for d in docs})!=1000:
        raise ValueError("unexpected task set")
    pilot,evaluation = [],[]
    for domain in DOMAINS:
        group = [d for d in docs if d["id"].rsplit("-",1)[0]==domain]
        group.sort(key=lambda d:sha([SEED,d["id"]]))
        pilot.append(group[0])
        evaluation.extend(group[1:PER_DOMAIN+1])
    if len({d["conversations"][0]["content"].strip().casefold() for d in pilot+evaluation})!=105:
        raise ValueError("duplicate or missing request")
    return pilot,evaluation


def cases(doc):
    """One decision per completed observation batch. Keep parallel calls together."""
    conv = doc["conversations"]
    if conv[0]["role"]!="user" or conv[-1]["role"]!="assistant" or "function_call" in conv[-1] or len(conv)%2:
        raise ValueError("unexpected conversation")
    signatures = {}
    for fn in doc["functions"]:
        props = fn["parameters"].get("properties",{})
        required = fn["parameters"].get("required",[]) or []
        signatures[fn["name"]] = [k if k in required else k+"?" for k in sorted(props)]
    names = sorted(signatures)
    if T.STOP in names or any(x.startswith("r") for x in names):
        raise ValueError("overlapping stop token")
    system = (T.SYSTEM+" One valid call from a parallel batch is enough. "
              "Use the given argument names. A trailing ? denotes an optional key. "
              "Function signatures "+compact(signatures))
    history = [dict(role="system",content=system),conv[0]]
    clipped = False
    for i in range(1,len(conv)-1,2):
        assistant,obs,target = conv[i:i+3]
        calls = assistant["function_call"]
        if (assistant["role"]!="assistant" or obs["role"]!="observation" or
                target["role"]!="assistant" or len(obs["content"])!=len(calls) or not calls):
            raise ValueError("malformed call batch")
        history.append(dict(role="assistant",content="",tool_calls=[
            dict(type="function",function=dict(name=c["name"],arguments=c["arguments"])) for c in calls]))
        limit = BUDGET//len(calls)
        for c,res in zip(calls,obs["content"]):
            text = compact(res)
            if len(text)>limit:
                clipped = True
                text = text[:limit]+"…"
            history.append(dict(role="tool",name=c["name"],content=text))
        answers = target.get("function_call",[])
        if any(c["name"] not in names or not isinstance(c["arguments"],dict) for c in calls+answers):
            raise ValueError("unknown API or invalid arguments")
        meta = dict(dialog=doc["id"],domain=doc["id"].rsplit("-",1)[0],step=i//2,
                    clipped=clipped,stop=not answers,parallel=len(answers)>1)
        yield meta,list(history),names,answers


def read(root):
    pilot,held = select(Path(root)/"data/cache/transfer"/FILE)
    splits = {key:[case for d in rows for case in cases(d)] for key,rows in
              (("pilot",pilot),("evaluation",held))}
    prompts = [sha([history,names]) for split in splits.values() for _,history,names,_ in split]
    if len(prompts)!=len(set(prompts)):
        raise ValueError("duplicate history")
    return splits


def manifest(splits):
    return dict(dataset="ComplexFuncBench",revision=REV,digest=DIGEST,seed=SEED,
                output_chars_per_batch=BUDGET,train="ToolTalk fold 0",
                splits={tag:[dict(**meta,input_sha=sha([history,names]),target_sha=sha(gold))
                             for meta,history,names,gold in batch] for tag,batch in splits.items()})
