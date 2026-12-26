from pathlib import Path
import shutil

import nbformat
import numpy as np
import pytest

from toolrouting import base as B, check, grid, inline as I, first, report

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT/"data/cache/transfer/tooltalk.zip"
local = pytest.mark.skipif(not ARCHIVE.exists(),reason="ToolTalk unavailable")


@pytest.fixture
def root(tmp_path,monkeypatch):
    (tmp_path/"docs").mkdir()
    for path in ("pyproject.toml","docs/METRICS.md","docs/HYPOTHESES.md"):
        shutil.copy(ROOT/path,tmp_path/path)
    for k in ("STF_RESULTS_DIR","STF_JOURNAL"):
        monkeypatch.delenv(k,raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def execute(n):
    book = nbformat.read(ROOT/f"notebooks/{n}_{B.BOOKS[n]}.ipynb",4)
    nbformat.validate(book)
    scope = {}
    for c in book.cells:
        if c.cell_type=="code":
            exec(c.source,scope)
    return scope["results"]


def test_route_choices():
    gate = I.train_gate(np.array([[-1.,2.],[1.,2.]]),[False,True])
    assert gate(np.array([1.,2.])) and not gate(np.array([-1.,2.]))
    with pytest.raises(ValueError):
        I.train_gate(np.zeros((3,2)),[True]*3)
    r = dict(selected="raw",first=42,predicted=B.T.NAMES[1],stop=False,center_stop=False)
    cache = {"baseline":r}
    assert I.reuse("binary",cache,43)==r
    assert I.reuse("binary",cache,42) is None
    assert I.reuse("inline_Dstop",cache,43) is None
    assert I.reuse("binary_single",cache,43) is None
    r.update(stop=True)
    assert I.reuse("binary_single",cache,43)["predicted"]==B.T.STOP
    assert I.choice("binary_soft",True,False)=="stop"
    assert I.choice("binary_soft",False,True)=="next"


def test_first(root,monkeypatch):
    fn = first.run67
    monkeypatch.setattr(first,"run67",lambda:fn(root=root,models=("mock",),draws=(621,)))
    df = execute(67)
    assert len(df)==36 and df.method.nunique()==9
    assert (df[df.method==first.REF].fixed==0).all()


@local
def test_checks(root,monkeypatch):
    fn = check.run64
    monkeypatch.setattr(check,"run64",lambda:fn(root=root,models=("mock",),source=ARCHIVE))
    res = execute(64)
    assert set(res.method)==set(check.ARMS)
    assert res.n.eq(87).all()


@local
def test_grids(root,monkeypatch):
    run = grid.run
    monkeypatch.setitem(B.GRID,65,"mock")
    monkeypatch.setattr(grid,"run",lambda n:run(65,model="mock",root=root,source=ARCHIVE))
    df = execute(65)
    assert len(df)==27 and df.decisions.eq(266).all()
    assert df[df.method=="lora"].seeds.eq(2).all()
    monkeypatch.setattr(grid,"block",lambda *a:pytest.fail("lost checkpoint"))
    for num in (66,68,69,70):
        assert execute(num).equals(df)
    table = execute(71)
    assert len(table)==27
    path = root/"results/ijcai/65"
    with (path/"predictions.csv").open("a") as f:
        f.write("changed")
    with pytest.raises(ValueError,match="stale"):
        report.read_grid(path,"mock")


@local
def test_greedy_hooks(root,real_tokenizer,monkeypatch):
    from conftest import make_tiny_llama
    import torch

    model = make_tiny_llama(len(real_tokenizer))
    be = B.HistoryBackend(model,real_tokenizer,B.SMOL,"cpu",False,96,'{"name": "','", "arguments": {}}')
    monkeypatch.setattr(B,"load_extra",lambda *_:be)
    e = B.make(68,B.SMOL,root,"smoke",1)
    e.cfg.act.layers = [2]
    train,held = B.C.split(B.C.data(source=ARCHIVE),0)
    B.prepare(e,train[:16],held,0)
    p = be.prompt(train[0][1],None,B.T.tools())
    with torch.no_grad():
        state,action = I.capture(e,p)
        np.testing.assert_allclose(state,e.hidden(p),atol=1.e-5)
        assert action==B.T.predict(e,p,None)[0]
        bank = dict(x=np.random.default_rng(42).normal(size=(16,be.hidden_size)),
                    gold=np.array([B.T.STOP,B.T.NAMES[1]]*8),hits=np.array([True,False]*8))
        gates,maps = I.train_maps(e,bank,16)
        for flag in (True,False):
            gates["logit"].bias = 1.e6 if flag else -1.e6
            ref = I.predict(e,p,gates,maps,"binary_single",twice=True)
            actual = I.predict(e,p,gates,maps,"binary_single")
            assert actual==ref and (actual["predicted"]==B.T.STOP)==flag
