"""Paired weight grid, matched controls and notebook 26. No downloads."""
import json
import shutil
from pathlib import Path

import nbformat
import numpy as np
import pytest

from steering_tool_feedback import pair_grid as pg
from steering_tool_feedback.budget import action_parts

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


def test_notebook26(root, monkeypatch):
    book = nbformat.read(REPO / "notebooks/26_pair_grid.ipynb", as_version=4)
    nbformat.validate(book)
    run = pg.run_grid
    monkeypatch.setattr(pg, "run_grid", lambda model: run("mock", root=root))
    ns = {}
    for c in book.cells:
        if c.cell_type == "code":
            exec(c.source, ns)
    ns["fig"].canvas.draw()
    grid, frame = ns["validation"], ns["summary"]
    assert len(frame) == 444 and len(grid) == 195
    assert (grid.decisions == 238).all() and (grid.loto_decisions == 180).all()
    assert np.allclose(grid.score, (grid.success+grid.loto_success)/2)
    assert not (root / "results/test_lock.jsonl").exists()
    assert set(frame.status) == {"ok"}
    assert (frame[frame.method == "linmap@budget"].weight > 0).all()
    for n in (55, 110, 220):
        sub = frame[frame.pairs == n]
        folder = root / "results/runs" / sub.run_id.iloc[0]
        assert json.loads((folder/"manifest.json").read_text())["stages"] == ["data","fit","transfer"]
        assert not list((folder/"decisions").glob("test*"))
        train = json.loads((folder/"train_scoring.json").read_text())
        assert train["branches"] == 2*n and len(train["layers"]) == 1
        splits = json.loads((folder/"variants.json").read_text())
        for excluded, fold in splits.items():
            assert len(fold) == 65
            for weight in pg.WEIGHTS:
                for profile in pg.PROFILES_26:
                    base = fold[pg.name_for(weight, profile)]
                    assert base["rank"] == 8 and base["weight"] == weight
                    for kernel in pg.KERNELS:
                        route = fold[pg.name_for(weight, profile, kernel)]
                        assert excluded not in route["active"]
                        assert route["targets"] == [kernel, base["family"]]
                        assert route["prepare_s"] >= base["prepare_s"]
                        assert route["prepare_s"] < base["prepare_s"] + fold[kernel]["prepare_s"]
        for group in ("seen", "unseen"):
            table = sub[sub.group == group].set_index("method")
            routes = table[table.kind == "route"]
            assert (routes.route_accuracy == 1.).all()
            assert len(routes) >= 42
            for _, r in routes.iterrows():
                expected = r.kernel if group == "seen" else r.fallback
                assert r.success == table.loc["linmap@"+expected].success
                assert r.mean_diff_vs_no_route == pytest.approx(r.success-table.loc["linmap@"+r.fallback].success)
            if group == "unseen":
                assert (table.rating_decisions+table.warranty_decisions == 200).all()
                assert np.allclose(table.rating_success*table.rating_decisions +
                                   table.warranty_success*table.warranty_decisions, 200*table.success)
    assert set(pg.overview(frame).method) >= {"lora","linmap@budget","linmap@pair"}


def test_matched_controls():
    rng = np.random.default_rng(42)
    x, d = rng.normal(size=(80, 48)), rng.normal(size=(80, 48))
    cfg = pg.grid_config(55, "mock")
    gold = np.resize([*pg.ACTIONS, "other"], len(x))
    plain = pg._specialists(x, d, gold, 0., cfg)
    ref = action_parts(x, d, gold, 8, cfg)
    paired = pg._specialists(x, d, gold, 1., cfg)
    for a, b, p in zip(plain, ref, paired):
        assert p.rank == 2
        np.testing.assert_allclose(a(x), b(x))
        assert not np.allclose(a(x), p(x))
    np.testing.assert_allclose(pg._fit_map(x,d,1.,cfg)(x), pg.pair_map(x,d,cfg)(x))
    assert not np.allclose(pg._fit_map(x,d,.25,cfg)(x), pg._fit_map(x,d,8.,cfg)(x))
    assert cfg.act.ranks == [8]


def test_fold_isolation(root):
    exp = pg.PairGridExperiment(pg.grid_config(55, "mock"), root=root, verbose=False)
    exp.data()
    exp.check_data(55)
    exp.limit = 136.
    data, secs = exp._extract()
    before = exp._fit_fold(data, "deadline", secs)
    states, ok, gold, kinds, _ = data
    mask = kinds == "deadline"
    for h in states.values():
        h[mask] *= -90
    ok[mask] = ~ok[mask]
    gold[mask] = "changed"
    after = exp._fit_fold(data, "deadline", secs)
    assert all(before[k]["ids"] == after[k]["ids"] for k in before)
    assert all("deadline" not in p["active"] for p in after.values() if p["kind"] == "route")
    kinds[0] = "deadline" if kinds[1] != "deadline" else "quantity"
    with pytest.raises(ValueError, match="incomplete pairs"):
        exp._fit_fold(data, "deadline", secs)
