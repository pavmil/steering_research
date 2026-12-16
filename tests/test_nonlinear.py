"""Numerics, protocol, shared-prefix hook and notebook 24. No downloads."""
import json
import shutil
from pathlib import Path

import nbformat
import numpy as np
import pytest

from steering_tool_feedback import nonlinear as nl, simulator as S
from steering_tool_feedback.backends.base import ResolvedNonlinear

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


def test_notebook24(root, monkeypatch):
    nb = nbformat.read(REPO / "notebooks/24_nonlinear.ipynb", as_version=4)
    nbformat.validate(nb)
    run = nl.run_nonlinear
    monkeypatch.setattr(nl, "run_nonlinear", lambda model: run("mock", root=root))
    ns = {}
    for c in nb.cells:
        if c.cell_type == "code":
            exec(c.source, ns)
    grid, frame = ns["validation"], ns["summary"]
    assert len(grid) == 60 and len(frame) == 174
    assert (grid.decisions == 238).all() and (grid.loto_decisions == 180).all()
    assert np.allclose(grid.score, (grid.success + grid.loto_success) / 2)
    assert not (root / "results/test_lock.jsonl").exists()
    assert set(frame.status) == {"ok"}
    assert (frame[frame.method == "linmap@budget"].kind != "linear").all()
    assert (frame[frame.method == "linmap@linear"].kind == "linear").all()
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
            assert len(fold) == 20
            assert fold["krr1"]["ids"] == fold["krr1_a1"]["ids"]
            assert fold["knn5"]["ids"] != fold["knn15"]["ids"]
            assert fold["krr1_knn5"]["prepare_s"] >= fold["krr1"]["prepare_s"] - .1
        for group in ("seen", "unseen"):
            p = sub[sub.group == group].set_index("method")
            assert np.allclose((p.success-p.loc["baseline", "success"])*200, p.fixed-p.broken)
            r = p.loc["linmap@budget"]
            assert r.success == p.loc["linmap@" + r.family, "success"]
            assert r.mean_diff_vs_linear == pytest.approx(r.success-p.loc["linmap@linear", "success"])
            assert r.mean_diff_vs_search == pytest.approx(r.success-p.loc["linmap@search", "success"])


def test_heads_and_mix(root):
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.neighbors import KNeighborsRegressor

    rng = np.random.default_rng(42)
    cfg = nl.nonlinear_config(55, "mock")
    x, y = rng.normal(size=(60, 12)), rng.normal(size=(60, 8))
    z = rng.normal(size=12)
    heads = {k: nl._fit_head(k, x, y, cfg) for k in nl.DEFAULTS}
    krr = KernelRidge(kernel="rbf", gamma=float(heads["krr1"]["gamma"]), alpha=.1).fit(x, y)
    knn = KNeighborsRegressor(n_neighbors=5, weights="distance").fit(x, y)
    np.testing.assert_allclose(nl._predict("krr1", heads["krr1"], z), krr.predict([z])[0], atol=1e-10)
    np.testing.assert_allclose(nl._predict("knn5", heads["knn5"], z), knn.predict([z])[0], atol=1e-10)
    moe = heads["moe2"]
    gate = nl._soft_gate(nl._distances(moe["centers"], moe["centers"]), moe["temp"])
    np.testing.assert_allclose(gate.sum(1), 1)
    assert np.array_equal(gate.argmax(1), [0, 1])
    space = dict(proj=np.eye(12), origin=np.zeros(12), offset=np.ones(12), basis=rng.normal(size=(8, 12)))
    mix = nl.Predictor(space, heads)
    np.testing.assert_allclose(mix(z), np.mean([nl.Predictor(space, {k: h})(z) for k, h in heads.items()], axis=0))
    path = root / "saved.npz"
    np.savez_compressed(path, **mix.arrays())
    restored = nl.Predictor.load(path)
    assert restored.fingerprint() == mix.fingerprint()
    np.testing.assert_allclose(restored(z), mix(z))


def test_nonlinear_fold_isolation(root):
    exp = nl.NonlinearExperiment(nl.nonlinear_config(55, "mock"), root=root, verbose=False)
    exp.data()
    exp.check_data(55)
    exp.limit = 136.
    data, secs = exp._extract()
    before = exp._fit_fold(data, "deadline", secs)
    h, ok, gold, kinds = data
    mask = kinds == "deadline"
    h[6][mask] *= -90
    ok[mask] = ~ok[mask]
    gold[mask] = "changed"
    after = exp._fit_fold(data, "deadline", secs)
    assert all(before[k]["ids"] == after[k]["ids"] for k in before)
    # No held-out rows in the neighbor bank.
    assert len(exp.predictors[before["knn5"]["ids"][0]].heads["knn5"]["x"]) == (~mask).sum()


@pytest.mark.model
def test_real_hook_and_cache(root, chatml_tokenizer):
    pytest.importorskip("torch")
    from conftest import make_tiny_llama
    from steering_tool_feedback.backends.hf import HFBackend

    be = HFBackend(make_tiny_llama(vocab=len(chatml_tokenizer)), chatml_tokenizer, "tiny", "cpu")
    task = S.build_pilot_set(30, seed=0)[0]
    p = be.prompt(task.prompt(0), task.essential_field(0), S.tools_schema())
    _, h = be.score_call_points(p, [2])
    cfg = nl.nonlinear_config(55, "mock")
    rng = np.random.default_rng(2)
    space, x, y = nl._encode(rng.normal(size=(50, be.hidden_size)), rng.normal(size=(50, be.hidden_size)), cfg)
    model = nl.Predictor(space, {k: nl._fit_head(k, x, y, cfg) for k in nl.DEFAULTS})
    seen = []

    def spy(v):
        seen.append(v.copy())
        return model(v)

    base = be.decide(p, "scored", None, 0., 0)
    out = be.decide(p, "scored", ResolvedNonlinear(2, spy, 1.5), 0., 0)
    assert len(seen) == out.hook_applied == 1
    assert out.positions_source not in (None, "counter")
    np.testing.assert_allclose(seen[0], h[2], atol=1e-6)
    assert out.scores != pytest.approx(base.scores)
    after = be.decide(p, "scored", None, 0., 0)
    assert after.scores == pytest.approx(base.scores)
    with pytest.raises(ValueError, match="invalid nonlinear update"):
        be.decide(p, "scored", ResolvedNonlinear(2, lambda v: np.zeros(2)), 0., 0)
    assert be.decide(p, "scored", None, 0., 0).scores == pytest.approx(base.scores)
