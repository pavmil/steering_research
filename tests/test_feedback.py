from pathlib import Path
import json
import shutil

import nbformat
import numpy as np
import pytest

from steering_tool_feedback import feedback as F


@pytest.mark.parametrize("number", [37, 38, 39])
def test_feedback(number, tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    (tmp_path / "docs").mkdir()
    for path in ("docs/HYPOTHESES.md", "docs/METRICS.md", "pyproject.toml"):
        shutil.copy(root / path, tmp_path / path)
    for k in ("STF_RESULTS_DIR", "STF_JOURNAL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.chdir(tmp_path)
    doc = nbformat.read(root / "notebooks" / (F.NAMES[number] + ".ipynb"), 4)
    nbformat.validate(doc)
    assert doc.metadata.kernelspec.name == "stf"
    code = doc.cells[-1].source.replace("n=110", 'n=110, model="mock", size=32')
    scope = {}
    exec(compile(code, "<test notebook>", "exec"), scope)
    frame = scope["results"]
    assert frame.success.between(0, 1).all()
    assert frame.train_hash.nunique() == 1
    assert (tmp_path / f"results/ijcai/{number}/summary_110.csv").exists()
    assert not (tmp_path / "results/test_lock.jsonl").exists()
    folder = tmp_path / "results/runs" / frame.run_id.iloc[0]
    if number == 37:
        assert frame.episode_success.between(0, 1).all()
        assert frame.strict_both.dropna().between(0, 1).all()
        assert json.loads((folder / "feedback.json").read_text())["extra_train_observations"] == 170
        for group, rows in frame.groupby("group"):
            scores = rows.set_index("method").success
            for name in ("stage", "mean_after_search", "off_after_search"):
                assert scores[name] == scores["pair"]
    if number == 38:
        assert {"soft", "hard", "uniform"} <= set(frame.method)
        assert frame.search_recall.dropna().between(0, 1).all()
    if number == 39:
        assert abs(frame.query("method=='bias' and group=='single_field'").margin_gain.item()) < 1e-10
        assert {"bias", "conditional", "pair_bias", "pair_conditional"} <= set(frame.method)


def test_same_prefix_and_no_mutation():
    task = next(t for t in F.controlled(32, 44) if F.SEARCH in t.branch(0).allowed_actions)
    first, _, _, goal = F.after_search(task, 0, False)
    second, _, _, other = F.after_search(task, 0, True)
    assert first[:-1] == second[:-1] and first[-1] != second[-1]
    assert goal == F.ORDER and other == "stop_no_option"
    assert F.after_search(task, 0, False)[0] == first


def test_gate_extremes():
    for mode in ("hard", "soft", "uniform"):
        gate = F.Experts(lambda h: h, lambda h: -h, np.ones(2), 0., mode)
        for h in (np.full(2, 30.), np.full(2, -30.)):
            np.testing.assert_allclose(gate(h), np.zeros(2) if mode == "uniform" else np.abs(h))


def test_logit_bias_equivalence():
    from scipy.special import log_softmax
    rng = np.random.default_rng(42)
    raw = rng.normal(size=len(F.ACTIONS) + 10)
    rest = rng.normal(size=len(F.ACTIONS))
    bias = rng.normal(size=len(F.ACTIONS))
    before = log_softmax(raw)[:len(bias)] + rest
    shifted = F.shift(dict(zip(F.ACTIONS, before)), (None, None, bias[None]))
    raw[:len(bias)] += bias
    reference = log_softmax(raw)[:len(bias)] + rest
    np.testing.assert_allclose(log_softmax(F.score_vector(shifted)), log_softmax(reference))
