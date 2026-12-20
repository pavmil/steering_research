import json
from pathlib import Path
import shutil

import nbformat
import numpy as np
import pytest

from steering_tool_feedback import replication as rep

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


def test_identical_to_grid26(root):
    exp = rep.Repeat(rep.config(40, 110, 401, 32, "mock"), root=root, verbose=False)
    exp.inputs(rep.holdouts(40, 32), 401)
    exp.setup()
    data, sec = exp._extract()
    full = exp._fit_fold(data, "full", sec)
    fixed = exp._fit_fold(data, "full", sec, weights=(1., 2.))
    assert rep.ROUTE == "route_krr1_pair_w2_search"
    for k in ("pair", rep.ROUTE, rep.LINEAR, "krr1"):
        assert fixed[k]["ids"] == full[k]["ids"]
        assert fixed[k]["alpha"] == full[k]["alpha"]
    assert fixed[rep.ROUTE]["targets"] == ["krr1", rep.LINEAR]
    assert all(c["alpha"] == 1.5 for c in fixed[rep.ROUTE]["components"])


@pytest.mark.parametrize("number", [40, 41])
def test_books_and_partial_resume(number, root, monkeypatch):
    doc = nbformat.read(ROOT / "notebooks" / f"{rep.BOOKS[number]}.ipynb", 4)
    nbformat.validate(doc)
    assert doc.metadata.kernelspec.name == "stf"
    run = rep.run
    monkeypatch.setattr(rep, "run", lambda num: run(num, model="mock", draws=(401,), size=32))
    # Simulate interruption just before the last fit. Check that the first two survive.
    original = rep._one
    def interrupt(number, n, *args):
        if n == 220:
            raise RuntimeError("interrupted")
        return original(number, n, *args)
    with monkeypatch.context() as m:
        m.setattr(rep, "_one", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            run(number, model="mock", draws=(401,), size=32)
    previous = {p.name for p in (root/"results/runs").iterdir()}
    assert len(previous) == 2
    ns = {}
    for c in doc.cells:
        if c.cell_type == "code":
            exec(c.source, ns)
    frame, contrasts = ns["results"], ns["comparisons"]
    folder = root / "results" / "ijcai" / str(number)
    assert frame.base55_hash.nunique() == 1
    assert set(frame.train) == {55, 110, 220}
    assert set(frame.group) >= ({"seen", "unseen", "empty_catalog"} if number == 41 else {"unseen_4002"})
    assert not (root/"results/test_lock.jsonl").exists()
    assert contrasts.score.between(0, 1).all()
    if number == 40:
        assert set(frame.query("method=='lora'").train) == {55}
        assert len(contrasts.query("group=='unseen' and reference=='lora' and train==110")) == 1
        assert np.allclose(contrasts.query("group=='unseen' and reference==@rep.LINEAR")["diff"], 0)
    else:
        assert set(frame.method) == {rep.ROUTE, "stage", "pair", "route_stage"}
        assert frame.strict_both.dropna().between(0, 1).all()
        assert (frame.post_search_n >= frame.post_search_proceed).all()
    for rid in frame.run_id.unique():
        manifest = root/"results"/"runs"/rid/"manifest.json"
        assert json.loads(manifest.read_text())["stages"] == ["data", "fit", "transfer"]
    finished, _ = run(number, model="mock", draws=(401,), size=32)
    assert set(frame.run_id) == set(finished.run_id)
    assert previous < set(frame.run_id)


def test_bootstrap_and_distinct_pairs():
    np.testing.assert_allclose(rep._crossed(np.full((5, 200), -.04)), -.04)
    r = dict(task_id="a", branch=0, trial=0, ok=True)
    with pytest.raises(ValueError):
        rep._pairs([r, r], "ok")
