from collections import Counter
import json
from pathlib import Path
import shutil

import nbformat
import numpy as np
import pytest

import dialogue72 as M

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


def call(n):
    return dict(role="api",request=dict(api_name="GetReminders",parameters={"x":n}),
                response={},exception=None)


def test_repeat_history():
    p = M.Policy(None,None,None,None)
    a = call(1)
    a["request"]["parameters"]["session_token"] = "ignored"
    hist = [dict(role="user",text="test"),a,call(2)]
    p.choose = lambda msgs,mode:call(3 if mode=="retry" else 1)
    counts = Counter()
    assert p.predict("binary_guard",{},hist,counts)==M.STOP
    assert counts["blocked"]==1 and counts["executed_repeats"]==0
    assert p.predict("baseline_retry",{},hist,counts)==call(3)
    assert counts["retries"]==1 and counts["executed_repeats"]==0
    assert p.predict("baseline",{},hist,counts)==call(1)
    assert counts["executed_repeats"]==1
    assert p.predict("baseline_guard",{},hist[2:],counts)==call(1)
    assert p.predict("baseline_guard",{},hist+[dict(role="user",text="again")],counts)==call(1)
    assert p.predict("binary_soft",{},[call(2)]*8,counts)==M.STOP
    assert counts["caps"]==1


def test_reuse(monkeypatch):
    from types import SimpleNamespace
    e = SimpleNamespace(backend=SimpleNamespace(respond_id=55,stop_prefix_ids=(55,56)))
    p = M.Policy(e,None,None,None)
    msgs = [dict(role="tool",content="observed")]
    monkeypatch.setattr(M,"generate",lambda *a:(call(1),False,31))
    assert p.choose(msgs,"baseline")==p.choose(msgs,"binary")
    assert p.generations==1
    assert p.choose(msgs,"binary_soft")==p.choose(msgs,"binary_single")
    assert p.generations==2
    q = M.Policy(e,None,None,None)
    monkeypatch.setattr(M,"generate",lambda *a:(M.STOP,False,55))
    q.choose(msgs,"baseline")
    q.choose(msgs,"binary")
    assert q.generations==2


@local
def test_mock_notebook(root,monkeypatch):
    opts = dict(root=root,models=("mock",),source=ARCHIVE)
    M.C.run59(**opts)
    M.D.run61(root=root,source=ARCHIVE)
    book = nbformat.read(ROOT/"notebooks/72_dialogue_routes.ipynb",4)
    nbformat.validate(book)
    run = M.run72
    monkeypatch.setattr(M,"run72",lambda:run(**opts))
    scope = {}
    for c in book.cells:
        if c.cell_type=="code":
            exec(c.source,scope)
    df = scope["results"].query("group=='all'")
    assert set(df.method)==set(M.METHODS+M.REFS) and set(df.dialogs)=={78}
    path = root/"results/ijcai/72"
    assert json.loads((path/"complete.json").read_text())["mismatches"]==0
    assert len(list(path.glob("dialog_*.json")))==78
    monkeypatch.setattr(M,"block",lambda *a:pytest.fail("lost checkpoint"))
    run(**opts)
    assert not (root/"results/test_lock.jsonl").exists()


@local
def test_model_hook(root,real_tokenizer):
    import torch
    from conftest import make_tiny_llama
    from toolrouting import base as B,inline as I
    be = B.HFBackend(make_tiny_llama(len(real_tokenizer)),real_tokenizer,B.Q3,"cpu")
    monkey = pytest.MonkeyPatch()
    with monkey.context() as m:
        m.setitem(B.BOOKS,72,M.BOOK)
        e = B.make(72,B.Q3,root,"test",1)
    e._backend = be
    e.cfg.act.layers = [2]
    train,held = B.C.split(B.C.data(source=ARCHIVE),0)
    B.prepare(e,train[:16],held,0)
    bank = dict(x=np.random.default_rng(42).normal(size=(16,be.hidden_size)),
                gold=np.array([B.T.STOP,B.T.NAMES[1]]*8),hits=np.array([True,False]*8))
    with torch.no_grad():
        gates,maps = I.train_maps(e,bank,16)
        msgs,tools = train[0][1],B.T.tools()
        gates["logit"].bias = 1.e6
        reference = M.D.generate(e,msgs,tools,None)
        assert M.generate(e,msgs,tools,gates,maps,"baseline")[0]==reference
        assert M.generate(e,msgs,tools,gates,maps,"binary_single")[:2]==(M.STOP,True)
        gates["logit"].bias = -1.e6
        assert M.generate(e,msgs,tools,gates,maps,"binary_soft")[0]==M.D.generate(e,msgs,tools,maps["next"])
        assert M.generate(e,msgs,tools,gates,maps,"binary_single")[1] is False
