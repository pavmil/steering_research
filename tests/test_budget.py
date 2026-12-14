"""Protocol and implementation checks for notebook 22. Temporary results only."""
import json
import shutil
from pathlib import Path

import nbformat
import numpy as np
import pytest

from steering_tool_feedback import budget as b

REPO = Path(__file__).resolve().parents[1]


def test_budget_notebook(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for var in ("STF_RESULTS_DIR", "STF_JOURNAL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    monkeypatch.setenv("MPLBACKEND", "Agg")
    (tmp_path / "docs").mkdir()
    for path in ("pyproject.toml", "docs/METRICS.md", "docs/HYPOTHESES.md"):
        shutil.copy(REPO / path, tmp_path / path)
    nb = nbformat.read(REPO / "notebooks/22_budget.ipynb", as_version=4)
    nbformat.validate(nb)
    run = b.run_budget
    monkeypatch.setattr(b, "run_budget", lambda model: run("mock", root=tmp_path))
    ns = {}
    for c in nb.cells:
        if c.cell_type == "code":
            exec(c.source, ns)
    grid, frame = ns["validation"], ns["summary"]
    assert len(grid) == 72 and len(frame) == 120
    assert (grid.decisions == 238).all() and (grid.loto_decisions == 180).all()
    assert np.allclose(grid.score, (grid.success + grid.loto_success) / 2)
    assert (grid.groupby(["pairs", "mode", "family"]).size() == 3).all()
    assert set(frame.status) == {"ok"}
    assert (frame[frame.method.str.startswith("linmap@budget")].in_budget == True).all()
    assert np.allclose(frame.mean_diff_vs_free.dropna(), 0.)
    assert not (tmp_path / "results/test_lock.jsonl").exists()
    for n in (55, 110, 220):
        sub = frame[frame.pairs == n]
        run = tmp_path / "results/runs" / sub.run_id.iloc[0]
        assert (run / "report.md").exists()
        assert not list((run / "decisions").glob("test*"))
        assert json.loads((run / "manifest.json").read_text())["stages"] == ["data", "fit", "transfer"]
        fitted = json.loads((run / "fitted.json").read_text())
        assert len(fitted) == 19
        assert fitted["linmap@budget"]["row"]["in_budget"]
        for family in b.FAMILIES:
            for mode in b.MODES:
                p = fitted["linmap@" + b._label(family, mode)]["row"]
                assert (p["alpha"], p["mode"], p["rank"]) == (1.5, mode, 8)
        for group in ("seen", "unseen"):
            part = sub[sub.group == group].set_index("method")
            assert np.allclose((part.success-part.loc["baseline", "success"])*200, part.fixed-part.broken)
            ref = frame[(frame.method == "lora") & (frame.pairs == 55) & (frame.group == group)]
            assert np.allclose(part.mean_diff_vs_lora_55.dropna(),
                               part.success[part.index.str.startswith("linmap@")] - ref.success.iloc[0])


def test_contrast_and_action_pieces():
    x = np.arange(60.).reshape(6, 10)
    y = np.array(["a", "a", "b", "b", "a", "c"])
    pred = np.array(["a", "b", "b", "a", "b", "a"])
    delta = b._targets(x, pred == y, y, pred, True)
    np.testing.assert_array_equal(delta[[0, 2]], 0)
    np.testing.assert_allclose(delta[1], x[0] - x[[1, 4]].mean(0))
    np.testing.assert_allclose(delta[5], x[5] - x[[3, 5]].mean(0))
    rng = np.random.default_rng(42)
    x = rng.normal(size=(64, 18))
    y = np.resize([*b.ACTIONS, "proceed"], 64)
    pred = y.copy()
    pred[16:] = np.roll(y[16:], 1)
    cfg = b.budget_config(55, "mock")
    maps = [b.fit_map(x, y == pred, y, pred, name, cfg) for name in b.FAMILIES]
    assert all(m.rank == 8 and np.isfinite(m(x)).all() for m in maps)
    base = b.IV.fit_affine(x, b.IV.contrast_targets(x, y == pred, y), 8, cfg.act.n_pcs, cfg.act.ridge)
    np.testing.assert_allclose(maps[0](x), base(x))
    assert not np.allclose(maps[1](x), base(x))
    assert not np.allclose(maps[3](x), maps[1](x))


def test_fold_isolation(tmp_path):
    cfg = b.budget_config(55, "mock")
    exp = b.BudgetExperiment(cfg, root=REPO, results_dir=tmp_path, verbose=False)
    x = np.random.default_rng(1).normal(size=(64, 18))
    ok = np.arange(64) % 3 == 0
    gold = np.resize([*b.ACTIONS, "proceed"], 64)
    pred = np.where(ok, gold, np.roll(gold, 1))
    kinds = np.repeat(["budget", "quantity"], 32)
    data = x, ok, gold, pred, kinds
    before = exp._fit_group(data, "budget", "fast", 0)
    x[:32] *= 90
    ok[:32] = ~ok[:32]
    gold[:32] = pred[:32] = "other"
    after = exp._fit_group(data, "budget", "fast", 0)
    assert all(before[k]["ids"] == after[k]["ids"] for k in before)


def test_budget_selection():
    a = dict(score=.9, prepare_s=137, spec_drop=.05, alpha=1., family="joint", mode="full")
    bad = dict(a, score=1., prepare_s=5, spec_drop=.06)
    cheap = dict(a, score=.78, prepare_s=136, mode="fast")
    assert b._winner([a, bad, cheap], 136, .05) == cheap
    assert b._winner([a, bad, cheap], np.inf, .05) == a
    assert b._winner([a, bad], 136, .05) is None


@pytest.mark.model
def test_train_proxy_matches_prefill(chatml_tokenizer, monkeypatch):
    torch = pytest.importorskip("torch")
    from conftest import make_tiny_llama
    from steering_tool_feedback.backends.hf import HFBackend

    be = HFBackend(make_tiny_llama(vocab=len(chatml_tokenizer)), chatml_tokenizer, "tiny", "cpu")
    task = b.S.build_pilot_set(30, seed=0)[0]
    p = be.prompt(task.prompt(0), task.essential_field(0), b.S.tools_schema())
    names = be._candidates()
    first = [tokens[0] for tokens in names.values()]
    if len(set(first)) != len(first):  # Some synthetic tokenizers split the initial character.
        names = {name: [i+10, 4] for i, name in enumerate(names)}
        monkeypatch.setattr(be, "_candidates", lambda: names)
        first = [tokens[0] for tokens in names.values()]
    _, states = be.score_call_points(p, [2])
    action, h = b._first_token(be, p, 2)
    np.testing.assert_allclose(states[2], h, atol=1e-6)
    with torch.no_grad():
        logits = be.model(input_ids=be._tensor(p.prepared.input_ids+be._prefix_ids()),
                          logits_to_keep=1).logits[0, -1]
    assert action == list(names)[int(logits[first].argmax())]
    monkeypatch.setattr(be, "_candidates", lambda: {"a": [1], "b": [1, 2]})
    with pytest.raises(ValueError, match="ambiguous"):
        b._first_token(be, p, 2)
