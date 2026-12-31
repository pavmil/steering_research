"""Checked sources for the Granite repeats. Keep the 78–81 implementation frozen."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import external78 as E
from external78 import data as D
from toolrouting import base as B, report as R
from toolrouting.base import A,C,T,sha,file_sha
from toolrouting.inline import train_gate

MODEL = B.GRANITE
SIZES = (16,32,64)
FOLDS = (0,1,2)
SEEDS = (5901,5902)
DRAWS = tuple(range(8201,8221))
CONDITIONS = ("actual","shuffle","no_marker","extended")
BOOKS = {82:"granite_sources",83:"granite_stop",84:"granite_lora",85:"granite_report"}
B.BOOKS.update(BOOKS)


def read(path):
    return json.loads(path.read_text())


def files_for(results,obs):
    grid = results/"ijcai/69"
    study = results/"ijcai/74"
    old = R.read_grid(grid,MODEL)
    gates = pd.read_csv(study/"predictions.csv",keep_default_na=False)
    markers = {x["run_id"]:x for x in map(read,grid.glob("weights_*/adapter_*.json"))}
    def run(table,fold,n,method,seed):
        q = table[(table.model==MODEL)&(table.train==n)&(table.fold==fold)&
                  (table.method==method)&(table.seed==seed)]
        rid, = q.run_id.unique()
        folder = results/"runs"/rid
        if Path(rid).name!=rid or not (folder/"report.md").exists():
            raise ValueError("invalid run")
        p = read(folder/"protocol.json")
        if (p["fold"],p["revision"],p["train_size"],p["layer"],p["seed"])!=(
                fold,B.revision(MODEL),n,B.EXTRA[MODEL][1],seed or 5901):
            raise ValueError("unexpected source protocol")
        return folder

    hashes,adapters,banks,heads,design = {},{},{},{},[]
    def track(path):
        key = str(path.relative_to(results))
        hashes[key] = file_sha(path)
        return key
    for fold in FOLDS:
        pool,_ = C.split(obs,fold)
        ids = [sha([k,m]) for k,m in pool]
        bank, = [p for p in grid.glob("bank_*.npz") if np.array_equal(np.load(p)["ids"],ids)]
        banks[str(fold)] = track(bank)
        folder = run(gates,fold,64,"binary",0)
        splits = read(folder/"study.json")["splits"]
        for n in SIZES:
            train = [list(A.identity(k)) for k,m in pool[:n]]
            if splits[str(n)]!=train:
                raise ValueError("different binary training set")
            heads[f"{fold}-{n}"] = track(folder/f"binary_{n}.npz")
            design.append(dict(fold=fold,train=n,train_sha=sha(train),
                stops=sum(k["gold"]==T.STOP for k,m in pool[:n]),
                dialogs=len({k["dialog"] for k,m in pool[:n]})))
            for seed in SEEDS:
                src = run(old,fold,n,"lora",seed)
                info = read(src/"training.json")
                saved = markers[src.name]
                if (read(src/"data.json")["train"]!=train or
                    info["adapter_sha"]!=saved["adapter_model.safetensors"]):
                    raise ValueError("LoRA training mismatch")
                path = src/"talk_adapter"
                for name in ("adapter_model.safetensors","adapter_config.json"):
                    key = track(path/name)
                    if hashes[key]!=saved[name]:
                        raise ValueError("changed adapter")
                adapters[f"{fold}-{seed}-{n}"] = str(path.relative_to(results))
    return dict(design=design,files=hashes,adapters=adapters,banks=banks,heads=heads)


def build(store):
    base = store.results/"ijcai"
    splits = D.read(store.root)
    old = E.protocol(store.results,splits)
    for n in (78,79,80,81):
        E.verify(base/str(n),old)
    batch = splits["evaluation"]
    original = pd.read_csv(base/"80/predictions.csv",keep_default_na=False)
    E.validate(original,batch,MODEL)
    sources = files_for(store.results,C.data(store.root))
    plan = dict(previous=sha(old),evaluation_sha=file_sha(base/"80/predictions.csv"),
                code={p.name:file_sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
                dataset=D.DIGEST,revision=B.revision(MODEL),sources=sources,
                draws=list(DRAWS),conditions=list(CONDITIONS),model=MODEL)
    return plan,batch,original


def fit(results,src):
    """Refit checks for 74, plus deterministic resampling of unique training decisions."""
    pool,heads,composition = {},{},[]
    for f in FOLDS:
        with np.load(results/src["banks"][str(f)],allow_pickle=False) as bank:
            x,y = bank["x"],bank["gold"]==T.STOP
            for key,vec,label in zip(bank["ids"],x,y):
                if key in pool and pool[key][1]!=label:
                    raise ValueError("conflicting source labels")
                pool.setdefault(key,(vec,label))
        for n in SIZES:
            gate = train_gate(x[:n],y[:n])
            with np.load(results/src["heads"][f"{f}-{n}"],allow_pickle=False) as saved:
                for key,val in vars(gate).items():
                    ref = saved[{"center":"mean","scale":"std"}.get(key,key)]
                    if key in ("center","scale"):
                        ref = ref[:-1]
                    np.testing.assert_allclose(val,ref,rtol=1e-5,atol=1e-6)
            heads[f,n] = gate
    keys = sorted(pool)
    for seed in DRAWS:
        order = np.random.default_rng(seed).permutation(keys)
        for n in SIZES:
            x,y = zip(*(pool[key] for key in order[:n]))
            heads[seed,n] = train_gate(x,y)
            composition.append(dict(draw=seed,train=n,stops=int(sum(y)),pool=len(keys),
                                    train_sha=sha(order[:n].tolist())))
    return heads,composition
