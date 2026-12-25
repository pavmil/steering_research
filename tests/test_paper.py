import json
from pathlib import Path
import shutil

import nbformat
import numpy as np
import pytest

from steering_paper import crossfit as C, dialogues as D, stop_transfer as S, cost_curve as K

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def root(tmp_path, monkeypatch):
    (tmp_path/"docs").mkdir()
    for path in ("pyproject.toml", "docs/METRICS.md", "docs/HYPOTHESES.md"):
        shutil.copy(ROOT/path, tmp_path/path)
    for k in ("STF_RESULTS_DIR", "STF_JOURNAL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


ARCHIVE = ROOT/"data/cache/transfer/tooltalk.zip"
local = pytest.mark.skipif(not ARCHIVE.exists(),reason="run scripts/prepare_transfer.py 59")


def notebook(n,monkeypatch,**kwargs):
    book = nbformat.read(ROOT/f"notebooks/{n}_{C.BOOKS[n]}.ipynb",4)
    nbformat.validate(book)
    scope = {}
    module = {59:C,60:C,61:D,62:S,63:K}[n]
    run = getattr(module,f"run{n}")
    with monkeypatch.context() as patch:
        patch.setattr(module,f"run{n}",lambda:run(**kwargs))
        for cell in book.cells:
            if cell.cell_type=="code":
                exec('value = '+cell.source if '.round(' in cell.source else cell.source,scope)
    assert len(scope["value"])
    return scope["results"]


@local
def test_folds():
    obs = C.data(source=ARCHIVE)
    seen = set()
    for i in range(3):
        train,test = C.split(obs,i)
        held = {k["dialog"] for k,_ in test}
        assert len(train)==64 and len(held)==26 and not seen&held
        assert not {k["dialog"] for k,_ in train}&held
        seen.update(held)
    assert len(seen)==78


@local
def test_execution():
    with D.simulator(ARCHIVE) as (ex,docs,tools):
        assert len(tools)==29
        assert all(D.replay(ex,d)["success"] for d in docs.values())
        assert not ex.invalid_comparisons
    assert D.decode('{"name":"respond"}</tool_call>')["role"]=="assistant"
    assert D.decode('{"name":"SendEmail","arguments":null}') is None
    assert D.decode('{"name":"not_a_tool"}') is None
    assert D.decode('{"name":"GetReminders","arguments":{"session_token":"x"}}')["request"]["parameters"]=={}


@local
def test_tooltalk(root,monkeypatch):
    cfg = dict(root=root,source=ARCHIVE)
    with pytest.raises(ValueError,match="59"):
        C.previous(root)
    table = notebook(59,monkeypatch,models=("mock",),**cfg)
    assert set(table.method)==set(C.METHODS) and set(table.n)=={266}
    assert set(table.seed)==set(C.SEEDS)
    assert C.run59(models=("mock",),**cfg).equals(table)
    notebook(60,monkeypatch,root=root)
    df = notebook(61,monkeypatch,**cfg)
    assert set(df[df.group=="all"].dialogs)=={78}
    path = root/"results/ijcai/59/predictions.csv"
    path.write_text("changed")
    with pytest.raises(ValueError,match="Изменились"):
        C.previous(root)


def test_stop(root,monkeypatch):
    df = notebook(62,monkeypatch,root=root,models=("mock",),draws=(621,))
    assert len(df)==24 and set(df.policy)=={"D","Dstop","stage"}
    assert (df[df.policy=="D"].fixed_vs_D==0).all()
    assert not (root/"results/test_lock.jsonl").exists()


@local
def test_cost(root,monkeypatch):
    df = notebook(63,monkeypatch,root=root,models=("mock",),source=ARCHIVE)
    assert len(df)==11 and set(df.decisions)=={87}
    assert np.allclose(df.seconds_1000,df.prepare_s+df.mean_ms)
    assert df.groupby("train").split_hash.nunique().max()==1
    assert not (root/"results/test_lock.jsonl").exists()
    points = K.budgets(df)
    assert len(points)==60
    assert all(x["seconds"]<=x["budget_s"] for x in points if x["affordable"])


@local
def test_worker(root):
    args = ["mock","baseline",0,str(root),str(ARCHIVE)]
    block = K.isolated(root,"check",args)
    assert block["row"]["decisions"]==len(block["cases"])==87


@local
def test_real_executor_generated_calls(monkeypatch):
    def generate(e,msgs,tools,spec):
        if msgs[-1]["role"]=="tool":
            return dict(role="assistant",text="")
        return D.decode('{"name":"GetReminders","arguments":{}}')
    monkeypatch.setattr(D,"generate",generate)
    with D.simulator(ARCHIVE,ARCHIVE.parent/"distilbert") as (ex,docs,tools):
        rows = [D.dialog(None,ex,doc,tools,{},None,None,"baseline",{}) for doc in docs.values()]
        assert len(rows)==78 and sum(r["predictions"] for r in rows)==230
        assert all(r["caps"]==0 and r["invalid"]==0 for r in rows)


def test_tooltalk_precision(root):
    for n in (59,63):
        e = C.experiment(n,"mock",root,"check",64)
        assert e.cfg.lora.train_dtype=="bfloat16"
        assert e.cfg.lora.seed==5901 and e.cfg.lora.grid==[{"lr":.0003,"epochs":2}]


@pytest.mark.parametrize("failure",["loss","gradients","weights"])
def test_nonfinite_lora_never_saved(tmp_path,monkeypatch,failure):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from conftest import make_tiny_llama
    from steering_tool_feedback.config import LoraCfg
    from steering_tool_feedback.finetune import train_lora

    model = make_tiny_llama(vocab=64)
    cfg = LoraCfg(grad_accum=1,seed=5901)
    original_loss = torch.nn.functional.cross_entropy
    original_step = torch.optim.AdamW.step
    def loss(*args,**kwargs):
        value = original_loss(*args,**kwargs)
        if failure=="gradients":
            value.register_hook(lambda grad:grad*float("nan"))
        return value*float("nan") if failure=="loss" else value
    def step(opt,*args,**kwargs):
        assert failure=="weights", "invalid gradients reached AdamW"
        original_step(opt,*args,**kwargs)
        opt.param_groups[0]["params"][0].detach().fill_(float("nan"))
    monkeypatch.setattr(torch.nn.functional,"cross_entropy",loss)
    monkeypatch.setattr(torch.optim.AdamW,"step",step)
    dest = tmp_path/"adapter"
    with pytest.raises(FloatingPointError,match=f"{failure} .*epoch=1, example=1, train_index=0, seed=5901"):
        train_lora(model,"cpu",[([1,2,3],[4,5])],cfg,.0003,2,str(dest))
    assert not dest.exists()
