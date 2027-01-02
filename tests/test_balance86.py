from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import json
import shutil
import nbformat
import numpy as np
import pandas as pd
import pytest
import balance86 as X
from balance86 import cost,grid,transfer,report,design as D
from toolrouting import inline as I

ROOT = Path(__file__).resolve().parents[1]
local = pytest.mark.skipif(not all((ROOT/"data/cache/transfer"/n).is_file()
                    for n in (D.D.FILE,"tooltalk.zip")),reason="missing corpora")


def test_shift_and_equivalence():
    x = np.random.default_rng(42).normal(size=(16,8))
    y = np.arange(16)<12
    h = D.fit(x,y,False)
    old = I.train_gate(x,y)
    assert np.array_equal(D.scores(h,x)>=0,[old(z) for z in x])
    v = D.variants(h,False,x)
    assert np.isclose(v["binary_prior"],-np.log(3))
    assert np.isclose(v["binary_prior_em"],v["binary_em"]-np.log(3))
    assert D.target_shift(np.zeros(25))==0
    assert D.target_shift(np.ones(25))>0
    assert D.target_shift(-np.ones(25))<0
    with pytest.raises(ValueError):
        D.target_shift(np.array([np.nan]))
    assert len(set(cost.jobs()))==51


@local
def test_splits():
    obs,cf,cal,ids = D.inputs(ROOT)
    assert (len(obs),len(cf),len(ids))==(266,315,20)
    assert not set(ids)&{r[0]["dialog"] for r in cf}
    for f in D.B.FOLDS:
        part = D.partition(obs,f)
        def docs(idx):
            return {obs[i][0]["dialog"] for i in idx}
        assert not docs(part["cal"])&docs(part["test"])
        assert len(part["train"])==30
        for d in part["train"]:
            assert not docs(d["ids"])&(docs(part["test"])|docs(part["cal"]))
            assert len(set(d["ids"]))==d["train"]
            if d["ratio"]:
                assert 100*d["stops"]==d["train"]*d["ratio"]
                for other in part["train"]:
                    if other["draw"]==d["draw"] and other["ratio"]==d["ratio"] and other["train"]>d["train"]:
                        assert set(d["ids"])<=set(other["ids"])


@local
def test_complete_queue(tmp_path,monkeypatch):
    (tmp_path/"docs").mkdir()
    for path in ("pyproject.toml","docs/METRICS.md","docs/HYPOTHESES.md"):
        shutil.copy(ROOT/path,tmp_path/path)
    monkeypatch.chdir(tmp_path)
    for k in ("STF_RESULTS_DIR","STF_JOURNAL"):
        monkeypatch.delenv(k,raising=False)
    obs,cf,cal,ids = D.inputs(ROOT)
    monkeypatch.setattr(D,"inputs",lambda *_:(obs,cf,cal,ids))
    monkeypatch.setattr(D.B,"revision",lambda m:"mock")
    monkeypatch.setattr(D.C,"data",lambda *_:obs)
    class Backend:
        model_key = "mock"
        device = "cpu"
        def prompt(self,h,*args):
            return SimpleNamespace(key=D.sha(h),n_tokens=8)
        def _adapter_ctx(self,*a):
            return nullcontext()
        def info(self):
            return {"backend":"mock"}
    def make(n,model,root,tag,size,*args,**kw):
        cfg = X.N.config(40,220,5901,size,model)
        cfg.name = f"mock-{n}-{model.split('/')[-1]}-{tag}"
        e = X.N.Guard(cfg,root=root,verbose=False)
        e._backend = Backend()
        return e
    monkeypatch.setattr(X.B,"make",make)
    monkeypatch.setattr(X.B,"prepare",lambda e,*a:e._mark("data"))
    def vec(key):
        return np.random.default_rng(int(key,16)).normal(size=6)
    def record(e,h,names,kind):
        return dict(prompt_hash=D.sha(h),go=names[0],raw="respond",tokens=1),vec(D.sha(h))
    monkeypatch.setattr(grid,"record",record)
    monkeypatch.setattr(grid,"hidden",lambda e,p:vec(p.key))
    monkeypatch.setattr(cost,"hidden",lambda e,p:vec(p.key))
    monkeypatch.setattr(D.S,"generate",lambda *a,**kw:("respond",None,False))
    def fake_fit(e,train):
        path = e.dir/"talk_adapter"
        path.mkdir()
        for name in ("adapter_model.safetensors","adapter_config.json"):
            (path/name).write_text("mock")
        return SimpleNamespace(path=str(path)),0.
    monkeypatch.setattr(cost.A,"fit_lora",fake_fit)
    def local_process(cmd,**kw):
        result = cost.worker(Path(cmd[3]),*json.loads(cmd[4]))
        X.G.atomic(Path(cmd[5]),result)
        return SimpleNamespace(returncode=0)
    # Use a private namespace so unrelated git and environment probes are untouched.
    monkeypatch.setattr(cost,"subprocess",SimpleNamespace(run=local_process))
    monkeypatch.setattr(transfer.P,"generate",lambda e,p,names:(names[0],None,False))
    scope = {}
    for n,name in D.BOOKS.items():
        b = nbformat.read(ROOT/f"notebooks/{n}_{name}.ipynb",4)
        nbformat.validate(b)
        for cell in b.cells:
            if cell.cell_type=="code":
                exec(cell.source,scope)
    out = tmp_path/"results/ijcai"
    assert len(scope["results"])==960
    paired = pd.read_csv(out/"94/paired.csv")
    assert len(paired)==384
    speed = pd.read_csv(out/"94/speed.csv")
    assert len(speed)==27 and speed.direct_minus_cached.notna().all()
    assert len(pd.read_csv(out/"92/summary.csv"))==51
    (out/"87/complete.json").unlink()
    monkeypatch.setattr(grid,"record",lambda *_:pytest.fail("lost activation cache"))
    assert len(X.run(87))==192
    with (out/"87/summary.csv").open("a") as f:
        f.write("changed")
    with pytest.raises(ValueError,match="Stale"):
        X.run(94)
