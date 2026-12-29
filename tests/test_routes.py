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


@pytest.mark.parametrize("mode",I.HARD)
@pytest.mark.parametrize("target",[[3],[3,7],[3,7,8]])
def test_deferred_stop_after_respond(mode,target):
    """The GPU can execute more lm_head calls than tokens returned by generate."""
    from types import SimpleNamespace
    import torch

    e = SimpleNamespace(backend=SimpleNamespace(respond_tokens=target,stop_prefix_ids=(target[0],)),
                        cfg=SimpleNamespace(act=SimpleNamespace(layers=[1])))
    hook = I.RouteHook(e,0,{}, {},mode)
    hook.stop = True
    logits = torch.arange(10,dtype=torch.float).reshape(1,1,-1)
    for token in target:
        scores = hook.constrain(None,(),logits)
        assert scores.argmax().item()==token and torch.isfinite(scores).sum()==1
    for _ in range(2):
        assert hook.constrain(None,(),logits) is logits
    assert hook.first==9 and hook.steps==len(target)+2
    assert torch.isfinite(logits).all()

    cont = I.RouteHook(e,0,{}, {},mode)
    cont.stop = False
    scores = cont.constrain(None,(),logits)
    assert torch.isneginf(scores[0,-1,target[0]]) and torch.isfinite(scores).sum()==9
    assert cont.constrain(None,(),logits) is logits


def test_split_respond_cannot_bypass_continue(real_tokenizer):
    import torch
    from types import SimpleNamespace
    from dialogue72 import CallHook
    tok = real_tokenizer
    ids = [tok.encode(k+'",',add_special_tokens=False)[0] for k in B.T.NAMES+[B.T.STOP]]
    banned = B.stop_prefix_ids(tok,ids[-1],ids[:-1])
    vocab = tok.get_vocab()
    assert ids[-1] in banned and not set(ids[:-1]).intersection(banned)
    for n in range(1,len(B.T.STOP)+1):
        token = vocab.get(B.T.STOP[:n])
        if token is not None:
            assert token in banned
    if "res" in vocab and "pond" in vocab:
        assert tok.decode([vocab["res"],vocab["pond"]])==B.T.STOP
        assert vocab["res"] in banned
    e = SimpleNamespace(backend=SimpleNamespace(respond_tokens=[ids[-1]],stop_prefix_ids=banned),
                        cfg=SimpleNamespace(act=SimpleNamespace(layers=[1])))
    logits = torch.zeros(1,1,len(tok))
    for cls in (I.RouteHook,CallHook):
        for mode in I.HARD:
            hook = cls(e,0,{}, {},mode)
            hook.stop = False
            masked = hook.constrain(None,(),logits)
            assert torch.isneginf(masked[0,-1,list(banned)]).all()
            assert torch.isfinite(masked[0,-1,ids[:-1]]).all()
            assert hook.constrain(None,(),logits) is logits


def test_reuse_checks_decoded_action_and_mask():
    row = dict(first=42,selected="raw",predicted=B.T.STOP,stop=False,center_stop=False)
    assert I.reuse("binary",{"baseline":row},99,(99,55)) is None
    row.update(first=55,predicted=B.T.NAMES[1])
    assert I.reuse("binary",{"baseline":row},99,(99,55)) is None
    other = dict(row,selected="next",first=41)
    assert I.reuse("binary_soft",{"baseline":row,"binary_single":other},99,(99,55)) is None


def test_reuse_adapter_only_with_same_training_protocol(tmp_path):
    import json
    from types import SimpleNamespace
    out = tmp_path/"65"
    saved = out/"weights_old"
    saved.mkdir(parents=True)
    old = tmp_path/"runs"/"previous"
    old.mkdir(parents=True)
    e = SimpleNamespace(backend=SimpleNamespace(model_key="model"),cfg=SimpleNamespace(hash=lambda:"cfg"),
                        store=SimpleNamespace(results=tmp_path),dir=tmp_path)
    train = ["train"]
    key = B.sha([B.N.F.fingerprint(),"cfg","model",B.T.DIGEST,train])
    (saved/("adapter_"+key+".json")).write_text(json.dumps({"run_id":"previous"}))
    proto = dict(version="old",seed=5902,split="matched",revision="hf-revision")
    (old/"protocol.json").write_text(json.dumps(proto))
    for k,v in (("seed",5901),("split","different"),("revision","other"),("version","new")):
        (tmp_path/"protocol.json").write_text(json.dumps(dict(proto,version="new")|{k:v}))
        result = grid.weights_folder(e,out,["new"],train,"matched",True)
        assert (result==saved)==(k=="version")
    assert grid.weights_folder(e,out,["new"],train,"matched",False)!=saved
