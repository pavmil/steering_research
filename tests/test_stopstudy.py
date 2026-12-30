from pathlib import Path
import shutil

import nbformat
import numpy as np
import pytest

from toolrouting import base as B
import stopstudy as S
from stopstudy import study, multi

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


def test_books(monkeypatch):
    import pandas as pd
    for n,name in S.BOOKS.items():
        b = nbformat.read(ROOT/f"notebooks/{n}_{name}.ipynb",4)
        nbformat.validate(b)
        monkeypatch.setattr(S,"run",lambda i:pd.DataFrame({"n":[i]}))
        scope = {}
        for c in b.cells:
            if c.cell_type=="code":
                exec(c.source,scope)
        assert scope["results"].n[0]==n


@local
def test_train(tmp_path):
    data = B.C.data(source=ARCHIVE)
    for f in B.FOLDS:
        pool,test = B.C.split(data,f)
        x = np.random.default_rng(f).normal(size=(64,6))
        heads = S.train_heads(tmp_path,pool,x,B.SIZES,S.TAGS)
        for n in B.SIZES:
            ref = S.I.train_gate(x[:n,:-1],[k["gold"]==B.T.STOP for k,_ in pool[:n]])
            for v in x:
                assert S.decide(heads[n],"binary",v)==ref(v[:-1])
                for tag in S.TAGS:
                    assert S.decide(heads[n],tag,v) in (True,False,None)
            assert S.decide(heads[n],"logits",x[0])==S.decide(heads[n],"logits",x[0,-1:])
    assert len(S.TAGS)==12 and len(study.COST)==18


@local
def test_inline(root,monkeypatch,real_tokenizer):
    import torch
    from conftest import make_tiny_qwen35
    model = make_tiny_qwen35(len(real_tokenizer))
    be = B.HistoryBackend(model,real_tokenizer,B.Q35,"cpu",False,96,'{"name": "','", "arguments": {}}')
    monkeypatch.setattr(B,"load_extra",lambda *_:be)
    e = B.make(73,B.Q35,root,"smoke",1)
    e.cfg.act.layers = [2]
    train,held = B.C.split(B.C.data(source=ARCHIVE),0)
    B.prepare(e,train[:16],held,0)
    p = be.prompt(train[0][1],None,B.T.tools())
    with torch.no_grad():
        heads = S.learn(e,train,[16])[16]
        raw,x,masked = S.generate(e,p,read=True)
        for tag in S.TAGS:
            stop = S.decide(heads,tag,x)
            expected = raw if stop is None else B.T.STOP if stop else S.generate(e,p,force=False)[0]
            assert S.generate(e,p,gate=(heads,tag))[0]==expected
        assert S.generate(e,p,force=True)[0]==B.T.STOP
        msgs = [dict(role="system",content="Choose"),dict(role="user",content="weather?")]
        assert multi.prompt(be,msgs,B.T.tools()).prepared.input_ids


def test_conf():
    head = dict(mean=np.zeros(1),std=np.ones(1),bias=0.,coef=np.ones(1),threshold=1.)
    heads = dict(logits=head)
    assert S.decide(heads,"logits_conf",np.array([.4])) is None
    assert S.decide(heads,"logits_cal",np.array([.4])) is False
    assert S.decide(heads,"logits_cal_conf",np.array([3.])) is True


@local
def test_cost_and_resume(root,monkeypatch,real_tokenizer):
    import torch
    from conftest import make_tiny_llama
    from stopstudy import cost
    pool,test = B.C.split(B.C.data(source=ARCHIVE),0)
    original = B.make

    def make(*a,**kw):
        e = original(*a,**kw)
        e.cfg.act.layers = [2]
        return e

    def load(*_):
        model = make_tiny_llama(len(real_tokenizer))
        return B.HistoryBackend(model,real_tokenizer,B.Q35,"cpu",False,96,'{"name": "','", "arguments": {}}')

    monkeypatch.setattr(B,"load_extra",load)
    monkeypatch.setattr(B,"make",make)
    monkeypatch.setattr(B.C,"data",lambda *_:None)
    monkeypatch.setattr(B.C,"split",lambda *_:(pool,test[:1]))
    with torch.no_grad():
        for tag,n in (("baseline",0),("binary",16),("logits_cal_conf",16)):
            result = cost.worker(root,tag,n)
            assert result["row"]["decisions"]==1
            assert result["row"]["mean_ms"]>0
        monkeypatch.setattr(B,"SIZES",(16,))
        path = root/"partial.json"
        rows = study.block(73,B.Q35,root,0,pool,test[:1],path)["rows"]
        assert len(rows)==13
        study.G.atomic(path,rows)
        assert study.block(73,B.Q35,root,0,pool,test[:1],path)["rows"]==rows


@local
def test_dialogue_execution(monkeypatch):
    from types import SimpleNamespace
    from contextlib import nullcontext
    fake = SimpleNamespace(backend=SimpleNamespace(_adapter_ctx=lambda _:nullcontext()))
    monkeypatch.setattr(multi,"generate",lambda *a,**kw:(multi.M.STOP,None,False))
    monkeypatch.setattr(multi,"prompt",lambda *a:None)
    with multi.D.simulator(ARCHIVE) as (ex,docs,tools):
        doc = next(iter(docs.values()))
        policy = multi.Policy(fake,tools,{},None)
        rows = [dict(multi.M.dialog(ex,doc,policy,tag),model=B.Q35,group="easy")
                for tag in study.METHODS]
        df,summary,_ = multi.D.aggregate([multi.M.annotate(r) for r in rows])
        assert len(df)==14 and len(summary)==28
        assert df.success.nunique()==1
