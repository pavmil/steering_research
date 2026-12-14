"""Integrity checks for the 23 action specialization study. No experiment data is written to the repo."""
import json
import shutil
from pathlib import Path

import nbformat
import numpy as np
import pytest

from steering_tool_feedback import action_stack as a, budget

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
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_notebook23(root, monkeypatch):
    nb = nbformat.read(REPO / "notebooks/23_action_stack.ipynb", as_version=4)
    nbformat.validate(nb)
    run = a.run_stack
    monkeypatch.setattr(a, "run_stack", lambda model: run("mock", root=root))
    ns = {}
    for c in nb.cells:
        if c.cell_type == "code":
            exec(c.source, ns)
    grid, frame = ns["validation"], ns["summary"]
    assert len(grid) == 51 and len(frame) == 126
    assert (grid.decisions == 238).all() and (grid.loto_decisions == 180).all()
    assert np.allclose(grid.score, (grid.success + grid.loto_success) / 2)
    assert not (root / "results/test_lock.jsonl").exists()
    assert set(frame.status) == {"ok"}
    assert (frame[frame.method == "linmap@budget"].in_budget.astype(bool)).all()
    for n in (55, 110, 220):
        sub = frame[frame.pairs == n]
        run = root / "results/runs" / sub.run_id.iloc[0]
        assert (run / "report.md").exists()
        assert not list((run / "decisions").glob("test*"))
        assert json.loads((run / "manifest.json").read_text())["stages"] == ["data", "fit", "transfer"]
        assert json.loads((run / "train_scoring.json").read_text())["branches"] == 2*n
        variants = json.loads((run / "variants.json").read_text())
        assert set(variants) == {"full", "budget", "quantity", "deadline"}
        for fold in variants.values():
            assert len(fold) == 17
            for name, row in fold.items():
                assert len(row["ids"]) == len(row["layers"]) == 1 + row["stack"]
                assert row["per_layer_rank"] * len(row["ids"]) == 8
                if row["stack"]:
                    assert sum(spec.alpha for spec in a._spec(row)["affine"].parts) == 1.5
        for group in ("seen", "unseen"):
            p = sub[sub.group == group].set_index("method")
            assert np.allclose((p.success - p.loc["baseline", "success"])*200, p.fixed-p.broken)
            r = p.loc["linmap@order_gate_stack"]
            for col, control in [("uniform", "flat_gate_stack"), ("one_layer", "order_gate"),
                                 ("no_gate", "order_stack"), ("action", "flat")]:
                assert r["mean_diff_vs_"+col] == pytest.approx(r.success-p.loc["linmap@"+control, "success"])


def test_scales_include_intercepts_and_flat_matches_22():
    x = np.random.default_rng(42).normal(size=(72, 16))
    gold = np.resize([*a.ACTIONS, "proceed"], len(x))
    ok = np.arange(len(x)) % 3 == 0
    cfg = a.stack_config(55, "mock")
    parts = a.action_parts(x, a.IV.contrast_targets(x, ok, gold), gold, 8, cfg)
    for key, weights in a.PROFILES.items():
        assert sum(weights) == 6.
        expected = sum(w*p(x) for w, p in zip(weights, parts))
        np.testing.assert_allclose(a.ALPHA*a._merge(parts, key, None)(x), expected, atol=2e-6)
    old = budget.fit_map(x, ok, gold, gold, "action", cfg)
    np.testing.assert_allclose(a._merge(parts, "flat", None)(x), old(x), atol=1e-7)


def test_stack_fold_isolation_and_single_extraction(root, monkeypatch):
    exp = a.ActionStackExperiment(a.stack_config(55, "mock"), root=root, verbose=False)
    exp.data()
    exp.check_data(55)
    exp.limit = 136.
    layers = []
    orig = exp.backend.score_call_points

    def trace(prompt, levels):
        layers.append(tuple(levels))
        return orig(prompt, levels)

    monkeypatch.setattr(exp.backend, "score_call_points", trace)
    data, secs = exp._extract()
    assert layers == [(4, 6)]*110
    before = exp._fit_fold(data, "deadline", secs)
    h, ok, gold, kinds = data
    mask = kinds == "deadline"
    for x in h.values():
        x[mask] *= -90
    ok[mask] = ~ok[mask]
    gold[mask] = "changed"
    after = exp._fit_fold(data, "deadline", secs)
    assert all(before[k]["ids"] == after[k]["ids"] for k in before)


def test_gate_counts():
    base = [dict(task_id=i, branch=0, ok=i < 2) for i in range(4)]
    recs = [dict(x, hook_changed=n) for x, n in zip(base, [0, 1, 2, 1])]
    assert a._gate_counts(recs, base, 2) == dict(open_any=.75, open_all=.25,
                                                open_on_correct=.5, open_on_error=1.)
    with pytest.raises(ValueError):
        a._gate_counts(recs, base, 1)


@pytest.mark.model
def test_stack_hf(chatml_tokenizer):
    pytest.importorskip("torch")
    from conftest import make_tiny_llama
    from steering_tool_feedback.backends.base import ResolvedAffine, ResolvedAffineStack
    from steering_tool_feedback.backends.hf import HFBackend

    be = HFBackend(make_tiny_llama(vocab=len(chatml_tokenizer)), chatml_tokenizer, "tiny", "cpu")
    task = a.S.build_pilot_set(30, seed=0)[0]
    p = be.prompt(task.prompt(0), task.essential_field(0), a.S.tools_schema())
    action, states = a.first_token_states(be, p, [1, 2])
    for layer in (1, 2):
        act, value = budget._first_token(be, p, layer)
        assert action == act
        np.testing.assert_allclose(states[layer], value, atol=1e-6)
    d = be.hidden_size

    def gated(layer, bias):
        return ResolvedAffine(layer, np.zeros((d, 1)), np.zeros((1, d)), np.arange(d)/d,
                              alpha=.75, gate_w=np.zeros(d), gate_b=bias, hard_gate=True)

    base = be.decide(p, "scored", None, 0., 0)
    for biases, count in [((-1., -1.), 0), ((-1., 1.), 1), ((1., 1.), 2)]:
        stack = ResolvedAffineStack(tuple(gated(i, bias) for i, bias in enumerate(biases, 1)))
        out = be.decide(p, "scored", stack, 0., 0)
        assert out.hook_applied == 1 and out.hook_changed == count and out.positions_source != "counter"
        if count == 0:
            assert out.scores == pytest.approx(base.scores)
        else:
            assert out.scores != pytest.approx(base.scores)
