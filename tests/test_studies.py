import json
from pathlib import Path
import shutil

import nbformat
import numpy as np
import pytest

from steering_studies import composition, guard, lora_audit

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


@pytest.mark.parametrize("num,module,kw", [(42,composition,dict(draws=(421,422))),
                                           (43,guard,{}), (44,lora_audit,{})])
def test_notebook(root, monkeypatch, num, module, kw):
    path, = (ROOT/"notebooks").glob(f"{num}_*.ipynb")
    doc = nbformat.read(path,4)
    nbformat.validate(doc)
    assert doc.metadata.kernelspec.name == "stf"
    launch = module.run
    monkeypatch.setattr(module, "run", lambda: launch(model="mock",root=root,**kw))
    ns = {}
    for c in doc.cells:
        if c.cell_type == "code":
            exec(c.source, ns)
    df = ns["results"]
    assert not (root/"results/test_lock.jsonl").exists()
    assert (root/f"results/ijcai/{num}/summary.csv").exists()
    assert all((root/"results/runs"/rid/"report.md").exists() for rid in df.run_id)
    if num == 42:
        assert len(df) == 40 and len(ns["comparisons"]) == 8
        for rid in df.run_id.unique():
            folder = root/"results/runs"/rid
            ids = json.loads((folder/"membership.json").read_text())["tasks"]
            for policy in ("prefix","balanced"):
                assert set(ids[policy+"_55"]) < set(ids[policy+"_110"]) < set(ids["prefix_220"])
            assert ids["prefix_55"] != ids["balanced_55"]
        assert (df[["deadline","budget","quantity","access","none"]].sum(axis=1) == df.train).all()
        assert (df.train == 220).sum() == 8
    elif num == 43:
        probes = ns["probes"]
        assert len(df) == 16 and len(probes) == 24*3*4
        assert probes.groupby(["task","kind"]).key.nunique().eq(1).all()
        assert probes.groupby("task").key.nunique().eq(3).all()
        assert probes[probes.method=="guard"].gate_p.between(0,1).all()
        assert df.groupby("group").success.nunique().eq(1).all()
        assert (root/"results/ijcai/43/triples.csv").exists()
    else:
        assert len(df) == 24 and (df.status == "mock").all()
        assert set(zip(df.draw, df.seed)) == {(404,0),(404,1),(405,0)}
        assert df.groupby(["draw","seed","method"]).n.sum().eq(800).all()


def test_catalogue():
    task = next(t for t in guard.controlled(8,4304) if t.pair_type=="changing")
    b, = [b for b in (0,1) if guard.SEARCH in task.branch(b).allowed_actions]
    a, b1, c = [guard.continuation(task,b,k) for k in ("valid","invalid","empty")]
    assert a[0][:-1] == b1[0][:-1] == c[0][:-1]
    assert len({x[0][-1]["content"] for x in (a,b1,c)}) == 3
    assert guard.ORDER in a[2] and guard.ORDER not in b1[2] and b1[2]==c[2]


def test_live_and_dead_steps(root):
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.numpy")
    (root/"lora").mkdir()
    path = root/"lora/adapter_model.safetensors"
    for alive in (False, True):
        p = torch.nn.Parameter(torch.zeros(2))
        opt = torch.optim.AdamW([p],lr=.1,weight_decay=0)
        trace = root/f"{alive}.jsonl"
        with lora_audit.observe(trace) as steps:
            (p.sum()*int(alive)).backward()
            opt.step()
        opt.step()
        assert len(steps) == 1 and json.loads(trace.read_text()) == steps[0]
        st.save_file({"peft.lora_B.weight": p.detach().numpy()},path)
        w = lora_audit.matrices(root)
        assert w["b_nonzero"] == int(alive)
        assert (lora_audit.health(steps,1,w)["status"]=="ok") == alive
        assert lora_audit.health(steps,2,w)["status"]=="inspect"
        assert np.isfinite(steps[0]["grad_norm"])


def test_training_trace_on_tiny_model(root):
    pytest.importorskip("peft")
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from steering_tool_feedback.finetune import train_lora

    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                            num_hidden_layers=2, num_attention_heads=4,
                            num_key_value_heads=2, head_dim=8)).eval()
    cfg = lora_audit.config(40,55,404,200,"mock").lora
    with lora_audit.observe(root/"steps.jsonl") as trace:
        train_lora(model, "cpu", [([1,2,3],[4,5])]*5, cfg, .0003, 2, str(root/"lora"))
    weights = lora_audit.matrices(root)
    assert weights["b_total"] == 8
    assert lora_audit.health(trace,4,weights)["status"] == "ok"
