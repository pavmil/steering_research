"""Resolve matching source artifacts through checked result ledgers, not timestamps."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import stopstudy as S
from toolrouting import base as B, report as R
from toolrouting.base import sha,file_sha
from steering_tool_feedback.backends.base import ResolvedAffine,ResolvedAdapter

MODELS = {79:B.Q35,80:B.GRANITE}
SOURCES = {B.Q35:(70,73),B.GRANITE:(69,74)}
SIZES = (64,32,16)
GATES = ("binary","logits","joint")
METHODS = ("baseline",*GATES,"full_single","lora")


def read(path):
    return json.loads(path.read_text())


def locate(results,model):
    grid,study = SOURCES[model]
    base = results/"ijcai"
    original = R.read_grid(base/str(grid),model)
    folder = base/str(study)
    table = folder/"predictions.csv"
    meta = read(folder/"complete.json")
    if meta["code"]!=S.version() or meta["files"]["predictions.csv"]!=file_sha(table):
        raise ValueError(f"stale source #{study}")
    gates = pd.read_csv(table,keep_default_na=False)

    def origin(df,tag,n,seed):
        q = df[(df.model==model)&(df.fold==0)&(df.method==tag)&(df.train==n)&(df.seed==seed)]
        rid, = q.run_id.unique()
        if len(q)!=87 or Path(rid).name!=rid or not (results/"runs"/rid/"report.md").is_file():
            raise ValueError("invalid origin")
        return results/"runs"/rid

    src = origin(gates,"binary",64,0)
    splits = read(src/"study.json")["splits"]
    paths = {}
    files = {}
    def track(p):
        key = str(p.relative_to(results))
        files[key] = file_sha(p)
        return key

    for n in SIZES:
        aff = origin(original,"full_single",n,0)
        lora = origin(original,"lora",n,5901)
        for folder in (aff,lora,src):
            protocol = read(folder/"protocol.json")
            size = 64 if folder==src else n
            if (protocol["revision"]!=B.revision(model) or protocol["fold"]!=0 or
                protocol["layer"]!=B.EXTRA[model][1] or protocol["train_size"]!=size or
                read(folder/"data.json")["train"]!=splits[str(size)] or
                splits[str(size)]!=splits["64"][:size]):
                raise ValueError("unmatched source training split")
        spec = read(aff/"fixed.json")["full_single"]["parameters"]["single"]
        if spec["layer"]!=B.EXTRA[model][1] or spec["alpha"]!=1.5:
            raise ValueError("unexpected affine parameters")
        affine = track(aff/"affine"/("single_"+spec["affine_id"]+".npz"))
        markers = [read(p) for p in (base/str(grid)).glob("weights_*/adapter_*.json")]
        saved = next(s for s in markers if s["run_id"]==lora.name)
        for name in ("adapter_model.safetensors","adapter_config.json"):
            if files[track(lora/"talk_adapter"/name)]!=saved[name]:
                raise ValueError("adapter checksum mismatch")
        if saved["adapter_model.safetensors"]!=read(lora/"training.json")["adapter_sha"]:
            raise ValueError("inconsistent LoRA training record")
        paths[str(n)] = dict(gates={t:track(src/f"{t}_{n}.npz") for t in GATES},
                             affine=affine,adapter=str((lora/"talk_adapter").relative_to(results)),
                             train_sha=sha(splits[str(n)]))
    return dict(model=model,revision=B.revision(model),fold=0,seed=5901,paths=paths,files=files)


def load(results,bundle):
    def arrays(name):
        with np.load(results/name,allow_pickle=False) as f:
            data = dict(f)
        if not all(np.isfinite(v).all() for v in data.values()):
            raise ValueError("invalid frozen parameters")
        return data
    layer = B.EXTRA[bundle["model"]][1]
    heads,maps,adapters = {},{},{}
    for key,paths in bundle["paths"].items():
        n = int(key)
        heads[n] = {tag:arrays(name) for tag,name in paths["gates"].items()}
        maps[n] = ResolvedAffine(layer,**arrays(paths["affine"]),alpha=1.5)
        adapters[n] = ResolvedAdapter("cfb_"+key,str(results/paths["adapter"]))
    return heads,maps,adapters
