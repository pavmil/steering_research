"""Numerics, protocol, shared-prefix hook and notebook 25. No downloads."""
import json
import shutil
from pathlib import Path

import nbformat
import numpy as np
import pytest

from steering_tool_feedback import paired_objective as po, simulator as S
from steering_tool_feedback.backends.base import ResolvedAffine

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def root(tmp_path, monkeypatch):
    (tmp_path / "docs").mkdir()
    for path in ("pyproject.toml", "docs/METRICS.md", "docs/HYPOTHESES.md"):
        shutil.copy(REPO / path, tmp_path / path)
    for var in ("STF_RESULTS_DIR", "STF_JOURNAL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "1")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_notebook25(root, monkeypatch):
    book = nbformat.read(REPO / "notebooks/25_objective.ipynb", as_version=4)
    nbformat.validate(book)
    run = po.run_objective
    monkeypatch.setattr(po, "run_objective", lambda model: run("mock", root=root))
    ns = {}
    for c in book.cells:
        if c.cell_type == "code":
            exec(c.source, ns)
    grid, frame = ns["validation"], ns["summary"]
    assert len(frame) == 132 and len(grid) == 42
    assert (grid.decisions == 238).all() and (grid.loto_decisions == 180).all()
    assert np.allclose(grid.score, (grid.success+grid.loto_success)/2)
    assert not (root / "results/test_lock.jsonl").exists()
    assert set(frame.status) == {"ok"}
    assert set(frame[frame.method == "linmap@budget"].kind) <= {"route", "ce", "ce_pair", "pair"}
    for n in (55, 110, 220):
        sub = frame[frame.pairs == n]
        folder = root / "results/runs" / sub.run_id.iloc[0]
        assert json.loads((folder/"manifest.json").read_text())["stages"] == ["data","fit","transfer"]
        assert not list((folder/"decisions").glob("test*"))
        splits = json.loads((folder/"variants.json").read_text())
        for excluded, fold in splits.items():
            assert len(fold) == 14
            assert excluded not in fold["route"]["active"]
            assert fold["ce"]["ids"] == fold["ce_a05"]["ids"]
            assert fold["ce"]["layers"] == [11] and fold["pair"]["layers"] == [6]
            assert fold["ce"]["optimization"]["loss"] < fold["ce"]["optimization"]["initial_loss"]
        for group, expected in (("seen", "best_kernel"), ("unseen", "best_linear")):
            table = sub[sub.group == group].set_index("method")
            r = table.loc["linmap@route"]
            assert r.route_accuracy == 1
            assert r.success == r.known_group_success == table.loc["linmap@"+expected].success
            def records(key):
                path = folder / "decisions" / f"transfer-{group}__linmap@{key}.jsonl"
                return [json.loads(line)["key"] for line in path.read_text().splitlines()]
            assert records("route") == records(expected)


def test_router_ignores_tool_and_metadata():
    messages = [{"role":"tool","content":"$40 within 5 days"}, {"role":"user","content":"I need 2 years of coverage."}]
    assert not po.cues(messages)
    messages.append({"role":"user","content":"Order 12 units of pens."})
    assert po.cues(messages) == {"quantity"}


def test_paired_regression():
    rng = np.random.default_rng(42)
    x, d = rng.normal(size=(80, 48)), rng.normal(size=(80, 48))
    cfg = po.objective_config(55, "mock")
    ref = po.IV.fit_affine(x, d, 8, cfg.act.n_pcs, cfg.act.ridge, cfg.data.seed)
    np.testing.assert_allclose(po.pair_map(x, d, cfg, weight=0.)(x), ref(x), atol=1e-5)
    paired = po.pair_map(x, d, cfg)
    assert not np.allclose(paired(x), ref(x))
    swaps = np.arange(len(x)).reshape(-1, 2)[:, ::-1].ravel()
    np.testing.assert_allclose(paired(x), po.pair_map(x[swaps], d[swaps], cfg)(x), atol=1e-5)


def test_objective_isolation(root):
    exp = po.ObjectiveExperiment(po.objective_config(55, "mock"), root=root, verbose=False)
    exp.data()
    exp.check_data(55)
    exp.limit = 136.
    data, secs = exp._extract()
    before = exp._fit_fold(data, "deadline", secs)
    states, ok, gold, kinds, allowed, _ = data
    mask = kinds == "deadline"
    for h in states.values():
        h[mask] *= -90
    allowed[mask] = False
    ok[mask] = ~ok[mask]
    gold[mask] = "changed"
    after = exp._fit_fold(data, "deadline", secs)
    assert all(before[k]["ids"] == after[k]["ids"] for k in before)


@pytest.mark.model
def test_final_head(chatml_tokenizer):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from steering_tool_feedback.backends.hf import HFBackend
    from steering_tool_feedback.budget import first_token_states

    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(chatml_tokenizer), hidden_size=64,
        intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, max_position_embeddings=4096)).eval()
    be = HFBackend(model, chatml_tokenizer, "tiny", "cpu")
    task = S.build_pilot_set(30, seed=0)[0]
    p = be.prompt(task.prompt(0), task.essential_field(0), S.tools_schema())
    _, h = first_token_states(be, p, [1, 2])
    w, eps = po.action_head(be)
    rng = np.random.default_rng(1)
    x = rng.normal(size=(100, 64))*.1
    allowed = np.eye(len(w), dtype=bool)[np.arange(len(x))%len(w)]
    allowed[::5, -1] = True
    cfg = po.objective_config(55, "mock")
    # HFBackend.load disables autograd for inference. Optimizing the cached map
    # must work in that mode and restore it after each SciPy callback.
    with torch.no_grad():
        maps = [po.ce_map(x, allowed, (w, eps), cfg, b) for b in (False, True)]
        assert not torch.is_grad_enabled()
    def scores(x):
        return x @ w.T/np.sqrt((x*x).mean(-1, keepdims=True)+eps)
    def nll(x):
        from scipy.special import logsumexp
        logits = scores(x)
        return (logsumexp(logits, 1)-logsumexp(np.where(allowed, logits, -np.inf), 1)).mean()
    assert maps[0].info["initial_loss"] == pytest.approx(nll(x))
    assert nll(x+maps[0](x)) < nll(x)
    assert not np.allclose(maps[0](x), maps[1](x))
    base = be.decide(p, "scored", None, 0., 0)
    am = maps[1]
    result = be.decide(p, "scored", ResolvedAffine(2, am.U, am.P, am.a0), 0., 0)
    assert result.hook_applied == 1
    # The last block's residual modification changes only the first token distribution.
    change = np.array([result.scores[a]-base.scores[a] for a in S.ACTIONS])
    predicted = scores(h[2]+am(h[2]))-scores(h[2])
    np.testing.assert_allclose(change-change.mean(), predicted-predicted.mean(), atol=2e-5)
    assert not any(p.grad is not None for p in model.parameters())
