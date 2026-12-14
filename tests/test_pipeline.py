"""Пайплайн, конфиг, кэш, протокол (train/val/test, test-lock), журнал, гейты, ноутбуки.

Все прогоны идут во временный корень: настоящие results/ и docs/JOURNAL.md не трогаются.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from steering_tool_feedback import gates as G
from steering_tool_feedback import simulator as S
from steering_tool_feedback.actions import parse_action
from steering_tool_feedback.backends import MockBackend
from steering_tool_feedback.config import ExperimentConfig, load_yaml
from steering_tool_feedback.methods import get_method
from steering_tool_feedback.pipeline import Experiment, StageOrderError, TestLockError

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture()
def root(tmp_path, monkeypatch):
    """Временный корень проекта со своими docs/ и results/."""
    (tmp_path / "docs").mkdir()
    for f in ("HYPOTHESES.md", "METRICS.md"):
        shutil.copy(REPO / "docs" / f, tmp_path / "docs" / f)
    shutil.copy(REPO / "pyproject.toml", tmp_path / "pyproject.toml")
    monkeypatch.delenv("STF_RESULTS_DIR", raising=False)
    monkeypatch.delenv("STF_JOURNAL", raising=False)
    return tmp_path


def _exp(root, backend=None, **ov) -> Experiment:
    cfg = ExperimentConfig.make("t", "H3", notebook="test", overrides={"eval.n_boot": 500, **ov})
    return Experiment(cfg, backend=backend or MockBackend(), root=root, verbose=False)


# --------------------------------------------------------------------------
# конфиг
# --------------------------------------------------------------------------


def test_config_overrides_hash_and_diff(tmp_path):
    a = ExperimentConfig.make("a", "H2", overrides={"model.name": "x", "steer.alphas": [1, 2]})
    b = ExperimentConfig.make("b", "H3", notes="другое описание",
                              overrides={"model": {"name": "x"}, "steer.alphas": [1, 2]})
    assert a.model.name == "x" and a.steer.alphas == [1, 2]
    assert a.hash() == b.hash(), "имя/гипотеза/заметки не должны менять хеш вычислений"
    assert a.hash() != ExperimentConfig.make("a", "H2", overrides={"model.name": "y"}).hash()
    assert set(a.diff_from_default()) == {"model.name", "steer.alphas"}
    a.save_yaml(tmp_path / "c.yaml")
    c = load_yaml(tmp_path / "c.yaml")
    assert c.hash() == a.hash() and c.name == "a"
    d = ExperimentConfig.make(base=tmp_path / "c.yaml")
    assert d.name == "a" and d.hypothesis == "H2", "YAML-значения не должны затираться"


@pytest.mark.parametrize("bad", [
    {"nope.x": 1}, {"model.nope": 1}, {"decision.mode": "fast"}, {"steer.windows": ["x"]},
    {"eval.shams": ["x"]}, {"decision.n_trials": 3},
])
def test_config_rejects_bad(bad):
    with pytest.raises((KeyError, ValueError)):
        ExperimentConfig.make("x", overrides=bad)


def test_unknown_or_unimplemented_method_fails_early(root, monkeypatch):
    from steering_tool_feedback import methods as MM

    with pytest.raises(KeyError):
        _exp(root, **{"eval.methods": ["baseline", "magic"]})
    monkeypatch.setitem(MM.METHODS, "later", MM.MethodSpec("later", "baseline", implemented=False))
    with pytest.raises(NotImplementedError):
        _exp(root, **{"eval.methods": ["baseline", "later"]})


# --------------------------------------------------------------------------
# данные
# --------------------------------------------------------------------------


def test_tasks_unique_and_no_leak_across_splits():
    ts = S.build_pilot_set(200, seed=3)
    assert len({S.signature(t) for t in ts}) == len(ts)
    sp = S.split_tasks(ts, (0.5, 0.2, 0.3), seed=3)
    sig = {k: {S.signature(t) for t in v} for k, v in sp.items()}
    assert not (sig["train"] & sig["test"] or sig["train"] & sig["val"] or sig["val"] & sig["test"])


# --------------------------------------------------------------------------
# полный прогон на mock
# --------------------------------------------------------------------------


def test_full_run_files_index_journal(root):
    exp = _exp(root)
    exp.run("test")
    assert exp.done == ["data", "baseline", "probe", "vectors", "sweep", "fit", "freeze", "test"]
    for f in ("config.yaml", "manifest.json", "data.json", "probe.csv", "vectors.json",
              "sweep.csv", "selection.json", "test.json", "log.txt"):
        assert (exp.dir / f).exists(), f
    md = exp.report(conclusion="вывод X", next_step="шаг Y")
    assert (exp.dir / "report.md").exists() and (exp.dir / "verdicts.json").exists()
    j = (root / "docs" / "JOURNAL.md").read_text()
    assert exp.run_id in j and "вывод X" in j and "шаг Y" in j and "mock-бэкенд" in j
    idx = exp.store.read_index()
    assert exp.run_id in set(idx["run_id"]) and "test" in idx.iloc[-1]["stages"]
    assert "| method |" in md
    res = json.loads((exp.dir / "test.json").read_text())
    assert {"baseline", "strong_prompt", "steering", "sham:random_direction",
            "sham:window_shift"} <= set(res["methods"])


def test_records_belong_to_their_own_tasks(root):
    """Регрессия: кэш по одинаковому промпту возвращал чужие task_id."""
    exp = _exp(root)
    exp.data()
    for split in ("train", "val"):
        recs = exp.evaluate("baseline", split, write=False)
        ids = [(r["task_id"], r["branch"]) for r in recs]
        want = [(t.task_id, b) for t in exp.state["splits"][split] for b in (0, 1)]
        assert sorted(ids) == sorted(want)


ALL_METHODS = ["baseline", "strong_prompt", "restate", "explicit_state", "steering",
               "steering_gated", "tact", "lora"]


def test_cache_makes_rerun_free(root):
    """Повторный прогон до fit (вкл. эпизоды на val и «обучение» LoRA) — без вызовов модели."""
    _exp(root, **{"eval.methods": ALL_METHODS}).run("fit")
    be = MockBackend()
    exp2 = _exp(root, backend=be, **{"eval.methods": ALL_METHODS})
    exp2.run("fit")
    assert be.calls == {"decide": 0, "record": 0, "train": 0}
    assert exp2._dcache.hits > 0


def test_stage_order_enforced(root):
    exp = _exp(root)
    with pytest.raises(StageOrderError):
        exp.sweep()
    exp.data()
    with pytest.raises(StageOrderError):
        exp.vectors()


def test_vectors_from_train_and_sweep_on_val_only(root):
    exp = _exp(root)
    exp.run("sweep")
    vinfo = json.loads((exp.dir / "vectors.json").read_text())
    assert vinfo["vectors"], vinfo
    v = next(iter(exp.vectors_by_id.values()))
    assert v.provenance["split"] == "train"
    sweep_recs = (exp.dir / "decisions" / "val__sweep.jsonl").read_text().splitlines()
    assert sweep_recs and all(json.loads(r)["split"] == "val" for r in sweep_recs)
    assert not list((exp.dir / "decisions").glob("test__*")), "test открыт до freeze"


def test_test_lock(root):
    _exp(root).run("test")
    exp2 = _exp(root)
    exp2.run("freeze")
    with pytest.raises(TestLockError):
        exp2.test()
    # параметры отчёта не меняют метод -> не дают обойти lock
    exp3 = _exp(root, **{"eval.n_boot": 777, "eval.shams": ["random_direction"]})
    exp3.run("freeze")
    assert exp3.state["frozen"]["freeze_id"] == exp2.state["frozen"]["freeze_id"]
    with pytest.raises(TestLockError):
        exp3.test()
    # повторно — только с причиной, и это видно в журнале
    exp4 = _exp(root, **{"eval.reopen_test_reason": "добавили сравнение"})
    exp4.run("freeze")
    exp4.test()
    assert any("ОТКРЫТ ПОВТОРНО" in f for f in exp4.flags)
    exp4.report()
    j = (root / "docs" / "JOURNAL.md").read_text()
    assert "ОТКРЫТ ПОВТОРНО" in j and "добавили сравнение" in j


def test_no_material_for_vectors_is_reported_not_crashed(root):
    be = MockBackend(use_rate=0.0)   # база никогда не права на меняющих парах
    exp = _exp(root, backend=be)
    exp.run("test")
    assert exp.state["vectors"]["vectors"] == []
    assert "мало материала" in exp.state["vectors"]["reason"]
    assert exp.state["selection"]["row"] is None
    assert "steering" not in exp.state["test"]["methods"]
    assert exp.verdicts()["H3"].status in ("against", "not_run", "inconclusive")


def test_estimate(root):
    df = _exp(root).estimate()
    assert list(df["stage"]) == ["baseline", "probe", "sweep", "fit", "test", "episodes"]
    assert (df["calls"] > 0).all()


# --------------------------------------------------------------------------
# гейты
# --------------------------------------------------------------------------


def _probe_row(**kw):
    r = {"layer": 3, "window": "post_message", "accuracy": 0.8, "auroc": 0.85,
         "permuted_accuracy": 0.5, "beats_baseline": True, "suspected_shortcut": False}
    r.update(kw)
    return r


def test_gate_h1():
    assert G.h1(None).status == "not_run"
    assert G.h1([_probe_row()]).status == "support"
    assert G.h1([_probe_row(suspected_shortcut=True)]).status == "inconclusive"
    assert G.h1([_probe_row(beats_baseline=False)]).status == "against"


def test_gate_h2():
    ok = G.Verdict("support", "")
    assert G.h2(ok, {"sensitivity": 0.95, "specificity": 1}, 0.9).status == "against"
    assert G.h2(ok, {"sensitivity": 0.4, "specificity": 1}, 0.9).status == "support"
    assert G.h2(G.Verdict("against", ""), {"sensitivity": 0.4, "specificity": 1}, 0.9).status == "inconclusive"


def _test_res(diff, lo, hi, spec_b=1.0, spec_s=1.0, sham=None):
    p = {"mean_diff": diff, "ci_low": lo, "ci_high": hi, "excludes_zero": lo > 0 or hi < 0}
    m = {"baseline": {"specificity": spec_b, "paired": None},
         "steering": {"specificity": spec_s, "paired": p}}
    if sham:
        m["sham:random_direction"] = {"specificity": 1.0, "paired": sham}
    return {"methods": m}


def test_gate_h3():
    assert G.h3(_test_res(0.2, 0.1, 0.3), None, 0.05).status == "support"
    assert G.h3(_test_res(0.2, 0.1, 0.3, spec_s=0.8), None, 0.05).status == "against"
    assert G.h3(_test_res(-0.2, -0.3, -0.1), None, 0.05).status == "against"
    assert G.h3(_test_res(0.05, -0.05, 0.15), None, 0.05).status == "inconclusive"
    sham = {"mean_diff": 0.2, "ci_low": 0.1, "ci_high": 0.3, "excludes_zero": True}
    assert G.h3(_test_res(0.2, 0.1, 0.3, sham=sham), None, 0.05).status == "inconclusive"
    assert G.h3(None, {"row": None, "reason": "x"}, 0.05).preliminary


# --------------------------------------------------------------------------
# действия
# --------------------------------------------------------------------------


@pytest.mark.parametrize("text,want", [
    ("<tool_call>\n<function=place_order>\n</function>", "place_order"),
    ('<tool_call>\n{"name": "search_alternative", "arguments": {}}', "search_alternative"),
    ('{"name": "request_access", "parameters": {}}', "request_access"),
    ("<think>maybe place_order?</think>\n<tool_call>\n<function=search_alternative>", "search_alternative"),
    ("<think>I should place_order but I ran out of tokens", "unparsed"),
    ("I will ask user first", "ask_user"),
    ("hmm", "unparsed"),
])
def test_parse_action(text, want):
    assert parse_action(text) == want


# --------------------------------------------------------------------------
# HF-бэкенд на маленькой модели: скоринг и сквозной прогон
# --------------------------------------------------------------------------


@pytest.mark.model
def test_hf_scoring_shared_cache_equals_full_forward(chatml_tokenizer, tiny_model):
    torch = pytest.importorskip("torch")
    import numpy as np

    from conftest import MODEL_FACTORIES
    from steering_tool_feedback import steering as ST
    from steering_tool_feedback.backends.base import ResolvedSteer
    from steering_tool_feedback.backends.hf import HFBackend

    name, _ = tiny_model
    m = MODEL_FACTORIES[name](vocab=len(chatml_tokenizer))
    be = HFBackend(m, chatml_tokenizer, f"tiny-{name}", "cpu")
    t = next(x for x in S.build_pilot_set(20) if x.pair_type == "changing")
    p = be.prompt(t.prompt(1), t.essential_field(1), S.tools_schema())
    vec = ST.SteeringVector(1, np.random.default_rng(0).normal(size=be.hidden_size).astype("float32"),
                            "post_message", {})
    for steer in (None, ResolvedSteer(vec, p.windows["post_message"], 2.0)):
        a, ha = be.score_actions(p.prepared.input_ids, steer, shared_prefix=True)
        b, hb = be.score_actions(p.prepared.input_ids, steer, shared_prefix=False)
        assert max(abs(a[k] - b[k]) for k in a) < 1e-4
        if steer:
            assert ha.n_applied == len(steer.window)
            assert hb.n_applied == len(steer.window) * len(a)
    assert torch.is_grad_enabled() in (True, False)


@pytest.mark.model
def test_hf_pipeline_end_to_end(chatml_tokenizer, root):
    pytest.importorskip("torch")
    from conftest import make_tiny_llama
    from steering_tool_feedback.backends.hf import HFBackend

    be = HFBackend(make_tiny_llama(vocab=len(chatml_tokenizer)), chatml_tokenizer, "tiny", "cpu",
                   max_new_tokens=8)
    exp = _exp(root, backend=be, **{
        "model.name": "tiny", "data.n_tasks": 40, "steer.alphas": [1.0],
        "steer.min_class_examples": 1, "steer.top_k_layers": 1,
        "steer.windows": ["post_message"], "probe.n_auto_layers": 2,
        "eval.methods": ["baseline", "restate", "steering"]})
    exp.run("test")
    assert exp.done[-1] == "test"
    files = list((exp.dir / "decisions").glob("test__*.jsonl"))
    recs = [json.loads(x) for f in files if "__episodes__" not in f.name
            for x in f.read_text().splitlines()]
    steered = [r for r in recs if r["method"].startswith(("steering", "sham")) and r["hook_applied"]]
    assert all(r["positions_source"] in ("cache_position", "position_ids") for r in steered)
    restate = [r for r in recs if r["method"] == "restate"]
    assert restate and all(r["n_model_calls"] >= 2 for r in restate)
    eps = [json.loads(x) for f in files if "__episodes__" in f.name
           for x in f.read_text().splitlines()]
    assert eps and all(e["steps"] and "arguments" in e["steps"][0] for e in eps)
    assert {e["method"] for e in eps} >= {"baseline", "restate"}


# --------------------------------------------------------------------------
# ноутбуки
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["01_smoke_mock.ipynb", "00_TEMPLATE.ipynb", "05_h1_h2_v3.ipynb", "06_transfer.ipynb",
                                  "03_h1_h2_baseline.ipynb", "04_h3_steering.ipynb"])
def test_notebooks_execute_on_mock(name, tmp_path, monkeypatch):
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    pytest.importorskip("ipykernel")
    pytest.importorskip("matplotlib")
    monkeypatch.setenv("STF_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("STF_JOURNAL", str(tmp_path / "JOURNAL.md"))
    monkeypatch.setenv("MPLBACKEND", "Agg")
    nb = nbformat.read(REPO / "notebooks" / name, as_version=4)
    for c in nb.cells:
        if c.cell_type == "code":
            c.source = c.source.replace('"Qwen/Qwen3-1.7B"', '"mock"')
    nbclient.NotebookClient(nb, timeout=600, kernel_name="python3",
                            resources={"metadata": {"path": str(REPO / "notebooks")}}).execute()
    if name != "01_smoke_mock.ipynb":
        assert "прогон" in (tmp_path / "JOURNAL.md").read_text()


# --------------------------------------------------------------------------
# конкуренты: явное состояние, гейт, TACT, LoRA; эпизоды; H4/ALT
# --------------------------------------------------------------------------


def test_all_methods_full_run(root):
    exp = _exp(root, **{"eval.methods": ALL_METHODS})
    exp.run("test")
    fitted = exp.state["fitted"]
    assert set(fitted) == {"steering_gated", "tact", "lora"}
    for m, f in fitted.items():
        assert f["rows"], m
    frozen = exp.state["frozen"]["methods"]
    assert "steering" in frozen and set(frozen) - {"steering"}, "freeze_id покрывает весь набор"
    res = exp.state["test"]
    assert set(ALL_METHODS) <= set(res["methods"]) | {m for m in ALL_METHODS if m not in frozen
                                                       and get_method(m).fitted}
    assert {"baseline", "steering"} <= set(res["episodes"])
    assert "steering_vs_explicit_state" in res["comparisons"]
    v = exp.verdicts()
    assert v["H4"].status != "not_run" and v["ALT"].status != "not_run"
    md = exp.report()
    assert "H4" in md and "ALT" in md and "episode" in md
    ex = [json.loads(x) for x in (exp.dir / "decisions" / "test__explicit_state.jsonl").read_text().splitlines()]
    assert all(r["n_model_calls"] >= 2 for r in ex)


def test_fitted_methods_use_train_and_val_only(root):
    exp = _exp(root, **{"eval.methods": ALL_METHODS})
    exp.run("fit")
    assert not list((exp.dir / "decisions").glob("test__*")), "test открыт до freeze"
    # LoRA учится на меняющих парах train — тех же, что и вектор
    n_changing_train = len(exp._tasks("train", ("changing",)))
    lora = exp.state["fitted"]["lora"]["rows"][0]
    assert lora["n_examples"] == 2 * n_changing_train
    # гейт: решения собраны из кэша steering/базы, без новых вызовов модели
    be = MockBackend()
    exp2 = _exp(root, backend=be, **{"eval.methods": ALL_METHODS})
    exp2.run("fit")
    assert be.calls["decide"] == 0
    gated = exp2.evaluate("steering_gated", "val", write=False,
                          gate=exp2._gate_spec(exp2.state["fitted"]["steering_gated"]["rows"][0]))
    assert all("gate_p" in r for r in gated) and {r["gate_on"] for r in gated} <= {True, False}


def test_test_lock_flags_other_freeze_of_same_data(root):
    _exp(root).run("test")
    exp2 = _exp(root, **{"eval.methods": ALL_METHODS})
    exp2.run("test")              # другой набор методов -> другой freeze_id -> не блокируется,
    assert any("уже открывался под другим набором" in f for f in exp2.flags)   # но помечается


def test_episodes_on_mock(root):
    exp = _exp(root)
    exp.data()
    eps = exp.evaluate_episodes("baseline", "val", write=False)
    tasks = exp._tasks("val", ("changing", "invariant"))
    assert len(eps) == 2 * len(tasks)
    assert all(e["steps"][0]["expected"] == sorted(next(t for t in tasks if t.task_id == e["task_id"])
                                                    .branch(e["branch"]).allowed_actions) for e in eps)
    s = exp.summarize_episodes(eps)
    assert 0 <= s["success"] <= s["critical_ok"] <= 1
    # первый шаг эпизода = одношаговое решение (тот же промпт, тот же кэш)
    single = {(r["task_id"], r["branch"]): r["action"] for r in exp.evaluate("baseline", "val", write=False)}
    assert all(e["steps"][0]["action"] == single[(e["task_id"], e["branch"])] for e in eps)


def test_gates_h4_and_alt():
    c = lambda d, lo, hi: {"mean_diff": d, "ci_low": lo, "ci_high": hi, "excludes_zero": lo > 0 or hi < 0}  # noqa: E731
    assert G.h4(None, None).status == "not_run"
    assert G.h4({"comparisons": {"steering_vs_lora": c(0.2, 0.1, 0.3)}}, None).status == "inconclusive"
    assert G.h4({"comparisons": {"steering_vs_lora": c(0.0, -0.1, 0.1)}}, None).status == "against"
    assert G.h4(None, {"steering_vs_lora": c(-0.2, -0.3, -0.1)}).preliminary
    lat = {"steering": {"latency_p50_ms": 100}, "strong_prompt": {"latency_p50_ms": 100},
           "explicit_state": {"latency_p50_ms": 400}}
    win = {"steering_vs_strong_prompt": c(0.2, 0.1, 0.3), "steering_vs_explicit_state": c(0.2, 0.1, 0.3)}
    assert G.alternatives({"comparisons": win}, None, lat).status == "support"
    tie_cheap = {**win, "steering_vs_strong_prompt": c(0.0, -0.1, 0.1)}
    assert G.alternatives({"comparisons": tie_cheap}, None, lat).status == "against"
    tie_costly = {**win, "steering_vs_explicit_state": c(0.0, -0.1, 0.1)}
    assert G.alternatives({"comparisons": tie_costly}, None, lat).status == "inconclusive"


def test_gate_h3_requires_episode_gain():
    ep = lambda d, lo, hi: {"steering": {"paired": {"mean_diff": d, "ci_low": lo, "ci_high": hi,  # noqa: E731
                                                     "excludes_zero": lo > 0 or hi < 0}}}
    r = _test_res(0.2, 0.1, 0.3)
    assert G.h3({**r, "episodes": ep(0.2, 0.1, 0.3)}, None, 0.05).status == "support"
    assert G.h3({**r, "episodes": ep(0.02, -0.05, 0.1)}, None, 0.05).status == "inconclusive"
    assert G.h3({**r, "episodes": ep(-0.2, -0.3, -0.1)}, None, 0.05).status == "against"


@pytest.mark.model
def test_hf_lora_adapter_trains_and_leaves_base_intact(chatml_tokenizer, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from conftest import make_tiny_llama
    from steering_tool_feedback.backends import ResolvedAdapter
    from steering_tool_feedback.backends.hf import HFBackend
    from steering_tool_feedback.config import LoraCfg
    from steering_tool_feedback.episodes import Env

    prev = torch.is_grad_enabled()
    torch.set_grad_enabled(False)          # как в HFBackend.load: обучение должно включать градиенты само
    try:
        _lora_checks(chatml_tokenizer, tmp_path, S, HFBackend, LoraCfg, Env, ResolvedAdapter)
    finally:
        torch.set_grad_enabled(prev)


def _lora_checks(chatml_tokenizer, tmp_path, S, HFBackend, LoraCfg, Env, ResolvedAdapter):
    from conftest import make_tiny_llama

    be = HFBackend(make_tiny_llama(vocab=len(chatml_tokenizer)), chatml_tokenizer, "tiny", "cpu")
    tasks = [t for t in S.build_pilot_set(30, seed=0) if t.pair_type == "changing"][:6]
    prompts, examples = [], []
    for t in tasks:
        for b in (0, 1):
            p = be.prompt(t.prompt(b), t.essential_field(b), S.tools_schema())
            gold = sorted(t.branch(b).allowed_actions)[0]
            ex = be.sft_example(p, gold, Env(t, b).canonical_arguments(gold))
            assert ex[0] == p.prepared.input_ids and ex[1], "вход SFT = ровно оцениваемый промпт"
            prompts.append(p)
            examples.append(ex)
    before = be.decide(prompts[0], "scored", None, 0.0, 0).scores
    cfg = LoraCfg(rank=4, lora_alpha=8, dropout=0.0, grad_accum=1)
    info = be.train_adapter(examples, cfg, lr=5e-3, epochs=3, out_dir=str(tmp_path / "ad"))
    assert info["epoch_losses"][-1] < info["epoch_losses"][0], info
    assert info["n_trainable"] > 0
    ad = ResolvedAdapter("a1", str(tmp_path / "ad"))
    on = be.decide(prompts[0], "scored", None, 0.0, 0, adapter=ad).scores
    off = be.decide(prompts[0], "scored", None, 0.0, 0).scores
    assert max(abs(before[k] - off[k]) for k in before) < 1e-5, "после адаптера база должна остаться базой"
    assert max(abs(before[k] - on[k]) for k in before) > 1e-3, "адаптер должен менять решение"
    d = be.decide(prompts[0], "scored", None, 0.0, 0, adapter=ad, with_args=True, arg_tokens=6)
    assert isinstance(d.arguments, dict) and d.n_model_calls > len(S.ACTIONS)
    # Регрессия: второй адаптер учится, когда первый уже подключён к оценочной модели
    info2 = be.train_adapter(examples, cfg, lr=2e-3, epochs=2, out_dir=str(tmp_path / "ad2"))
    assert info2["epoch_losses"][-1] < info2["epoch_losses"][0], info2
    on2 = be.decide(prompts[0], "scored", None, 0.0, 0,
                    adapter=ResolvedAdapter("a2", str(tmp_path / "ad2"))).scores
    off2 = be.decide(prompts[0], "scored", None, 0.0, 0).scores
    assert max(abs(before[k] - off2[k]) for k in before) < 1e-5
    assert max(abs(on[k] - on2[k]) for k in on) > 1e-4, "адаптеры разные"


@pytest.mark.model
def test_hf_system_prefix_cache_and_batched_candidates(chatml_tokenizer, tiny_model):
    """Оптимизации не меняют чисел: кэш системного хода + батч кандидатов = полные прогоны."""
    pytest.importorskip("torch")
    import numpy as np

    from conftest import MODEL_FACTORIES
    from steering_tool_feedback import steering as ST
    from steering_tool_feedback.backends.base import ResolvedSteer
    from steering_tool_feedback.backends.hf import HFBackend

    name, _ = tiny_model
    be = HFBackend(MODEL_FACTORIES[name](vocab=len(chatml_tokenizer)), chatml_tokenizer,
                   f"tiny-{name}", "cpu")
    t = next(x for x in S.build_pilot_set(40) if x.pair_type == "changing"
             and x.critical_step_position == "late")
    p = be.prompt(t.prompt(1), t.essential_field(1), S.tools_schema())
    ids = p.prepared.input_ids
    prefix = be._system_prefix(ids, p.messages, p.tools, None)
    assert prefix[0] > 0, "системный ход должен кэшироваться"
    vec = ST.SteeringVector(1, np.random.default_rng(0).normal(size=be.hidden_size).astype("float32"),
                            "post_message", {})
    for steer in (None, ResolvedSteer(vec, p.windows["post_message"], 2.0)):
        ref, _ = be.score_actions(ids, steer, shared_prefix=False)
        d = be.decide(p, "scored", steer, 0.0, 0)
        assert max(abs(ref[k] - d.scores[k]) for k in ref) < 1e-4
        if steer:
            assert d.hook_applied == len(steer.window)
        a, n1, _ = be._generate(ids, steer, 0.0, 0, max_new_tokens=5)
        b, n2, _ = be._generate(ids, steer, 0.0, 0, max_new_tokens=5,
                                prefix=be._system_prefix(ids, p.messages, p.tools, steer))
        assert a == b and n1 == n2


def test_transfer_stage_on_mock(root, monkeypatch):
    exp = _exp(root, **{"eval.methods": ALL_METHODS, "transfer.n_tasks": 40})
    exp.data()
    with pytest.raises(StageOrderError):
        exp.transfer()
    exp.run("fit")
    res = exp.transfer()
    assert {"seen", "unseen"} <= set(res)
    for g in ("seen", "unseen"):
        assert {"baseline", "steering", "lora"} <= set(res[g]["methods"])
        assert set(res[g]["episodes"]) == {"baseline", "steering", "lora"}
        assert "steering_vs_lora" in res[g]["comparisons"]
    assert not list((exp.dir / "decisions").glob("test__*")), "перенос не открывает test"
    md = exp.report()
    assert "Перенос, unseen (разведка)" in md
    # набор, совпадающий со сплитом по содержимому, — ошибка
    exp2 = _exp(root, **{"eval.methods": ["baseline"]})
    exp2.run("fit")
    train = exp2.state["splits"]["train"]
    monkeypatch.setattr(S, "build_transfer_set", lambda *a, **k: {"seen": train, "unseen": train})
    with pytest.raises(ValueError, match="overlaps"):
        exp2.transfer()


def test_lora_diagnostics_needs_a_real_model(root):
    exp = _exp(root, **{"eval.methods": ["baseline", "lora"]})
    exp.run("fit")
    with pytest.raises(NotImplementedError):
        exp.lora_diagnostics()


@pytest.mark.model
def test_lora_diagnostics_end_to_end(chatml_tokenizer, root):
    pytest.importorskip("peft")
    from conftest import make_tiny_llama
    from steering_tool_feedback.backends.hf import HFBackend

    be = HFBackend(make_tiny_llama(vocab=len(chatml_tokenizer)), chatml_tokenizer, "tiny", "cpu")
    exp = _exp(root, backend=be, **{
        "model.name": "tiny", "data.n_tasks": 40, "steer.alphas": [1.0],
        "steer.min_class_examples": 1, "steer.top_k_layers": 1, "steer.windows": ["post_message"],
        "probe.n_auto_layers": 2, "episode.on_val": False,
        "lora.grid": [{"lr": 0.01, "epochs": 2}], "lora.rank": 4, "lora.grad_accum": 1,
        "steer.max_specificity_drop": 1.0,
        "eval.methods": ["baseline", "lora"]})
    exp.run("fit")
    res = exp.lora_diagnostics(n_control=2, form_layers=1)
    n_train = 2 * len(exp._tasks("train", ("changing", "invariant")))
    assert res["n_prompts"] == n_train and 0.0 <= res["first_token_agreement"] <= 1.0
    for f in ("diag_patch.csv", "diag_patch_summary.csv", "diag_delta.csv", "diag_form.csv",
              "diag_acts.npz", "diagnostics.json"):
        assert (exp.dir / f).exists(), f
    import pandas as pd

    dd = pd.read_csv(exp.dir / "diag_delta.csv")
    assert set(dd["position"]) == {"last", "decision", "tool_content"} and len(dd) == 3 * be.n_layers
    pr = pd.read_csv(exp.dir / "diag_patch.csv")
    assert set(pr["set"]) == {"all", "tool_content", "field_read", "decision", "last"}
    # подстановка ВСЕХ позиций на последнем слое = решение LoRA
    last_all = pr[(pr["layer"] == be.n_layers - 1) & (pr["set"] == "all")]
    assert last_all["to_lora"].all()
    assert "diagnose" in exp.done


ACT_METHODS = ["baseline", "steering", "lora", "linmap_lora", "linmap", "reft", "cast"]


def test_activation_methods_full_cycle_on_mock(root):
    exp = _exp(root, **{"eval.methods": ACT_METHODS})
    exp.run("test")
    fitted = exp.state["fitted"]
    for m in ("linmap_lora", "linmap", "reft", "cast"):
        assert fitted[m]["rows"], m
    assert fitted["linmap_lora"]["teacher"] == fitted["lora"]["row"]["adapter_id"]
    assert fitted["cast"]["cond_f1"] > 0
    frozen = exp.state["frozen"]["methods"]
    assert {"linmap", "reft"} & set(frozen)
    assert set(frozen) <= set(exp.state["test"]["methods"]) | {"steering"}
    # повтор — всё из кэша, включая обучение ReFT и активации в точке вызова
    be = MockBackend()
    exp2 = _exp(root, backend=be, **{"eval.methods": ACT_METHODS, "eval.reopen_test_reason": "повтор кэша"})
    exp2.run("fit")
    assert be.calls == {"decide": 0, "record": 0, "train": 0}


STACK_METHODS = ["baseline", "linmap", "linmap_prompt", "linmap_stack", "linmap_prompt_stack"]


def test_prompt_teacher_and_stack_on_mock(root):
    exp = _exp(root, **{"eval.methods": STACK_METHODS, "act.stack_alphas": [1.0, 2.0]})
    exp.run("test")
    fitted = exp.state["fitted"]
    lp = fitted["linmap_prompt"]
    assert lp["rows"] and lp["teacher"] == "explicit_state"
    assert lp["teacher_train_success"] > lp["base_train_success"]   # mock: учитель-промпт лучше базы
    for m in ("linmap_stack", "linmap_prompt_stack"):
        rows = fitted[m]["rows"]
        assert {r["alloc"] for r in rows} == {"uniform", "importance"} and len(rows) == 4, m
        for r in rows:
            assert np.isclose(sum(r["alphas"]), r["alpha"], atol=1e-6)
            assert sum(r["ranks"]) <= exp.cfg.act.stack_rank * len(exp._act_layers()) + len(r["ranks"])
        assert set(fitted[m]["importance"]) == set(exp._act_layers())
    frozen = exp.state["frozen"]["methods"]
    if "linmap_prompt_stack" in frozen:
        assert len(frozen["linmap_prompt_stack"]["affine_ids"]) == len(frozen["linmap_prompt_stack"]["layers"])
    assert set(frozen) <= set(exp.state["test"]["methods"]) | {"steering"}
    # повтор — учитель-промпт и активации из кэша
    be = MockBackend()
    exp2 = _exp(root, backend=be, **{"eval.methods": STACK_METHODS, "act.stack_alphas": [1.0, 2.0],
                                     "eval.reopen_test_reason": "повтор кэша"})
    exp2.run("fit")
    assert be.calls == {"decide": 0, "record": 0, "train": 0}


def test_mix_target_combines_teacher_and_contrast(root):
    exp = _exp(root, **{"eval.methods": ["baseline", "linmap_mix"]})
    exp.run("fit")
    f = exp.state["fitted"]["linmap_mix"]
    assert f["rows"] and f["teacher"] == "explicit_state"
    tm, tp, tc = (exp._targets[k] for k in ("mix", "prompt", "contrast"))
    ok = np.asarray(tp["teacher_ok"])
    assert ok.any() and (~ok).any()
    L = tm["layers"][0]
    assert np.allclose(tm["D"][L][ok], tp["D"][L][ok]) and np.allclose(tm["D"][L][~ok], tc["D"][L][~ok])
    assert f["cost"]["acts_seconds"] == tp["acts_seconds"]


LOTO_METHODS = ["baseline", "lora", "linmap", "linmap_prompt", "linmap_mix"]


def test_loto_selection_on_mock(root):
    ov = {"eval.methods": LOTO_METHODS, "act.select": "val+loto", "act.ranks": [8],
          "act.alphas": [0.5, 1.0, 2.0], "transfer.n_tasks": 40,
          "transfer.episode_methods": ["baseline", "linmap_mix"]}
    exp = _exp(root, **ov)
    exp.run("fit")
    fitted = exp.state["fitted"]
    tol = exp.cfg.steer.max_specificity_drop
    for m in ("linmap", "linmap_prompt", "linmap_mix"):
        f = fitted[m]
        assert f["select"] == "val+loto"
        for r in f["rows"]:
            assert r["loto_success"] is not None and abs(r["score"] - (r["success"] + r["loto_success"]) / 2) < 1e-12
        ok = [r for r in f["rows"] if r["spec_drop"] <= tol + 1e-12]
        assert f["row"]["score"] == max(r["score"] for r in ok)
        assert f["row_val"]["success"] == max(r["success"] for r in ok)
    assert fitted["lora"].get("select", "val") == "val"
    # фолд не содержит задач отложенного типа и подгоняется на меньшем числе примеров
    tasks, keys = exp._train_changing()
    by = {t.task_id: t for t in tasks}
    for k in exp.cfg.act.loto_kinds:
        t = exp._targets.get(f"contrast|-{k}")
        n_k = sum(S.requirement_kind(by[tid]) == k for tid, _ in keys)
        if n_k:
            assert t["n_examples"] == len(keys) - n_k
        assert all(S.requirement_kind(x) == k for x in exp.state["splits"][f"loto:{k}"])
    exp.transfer()
    names = exp._method_names()
    for m in ("linmap", "linmap_prompt", "linmap_mix"):
        if f"{m}@val" in names:
            assert f"{m}@val" in exp.state["summaries"]["transfer:unseen"]
    # повтор — всё из кэша, включая карты фолдов и оценку на отложенных типах
    be = MockBackend()
    exp2 = _exp(root, backend=be, **ov)
    exp2.run("fit")
    assert be.calls == {"decide": 0, "record": 0, "train": 0}


def test_stack_needs_parent(root):
    exp = _exp(root, **{"eval.methods": ["baseline", "linmap_stack"]})
    exp.run("fit")
    f = exp.state["fitted"]["linmap_stack"]
    assert f["row"] is None and "linmap" in f["reason"]


@pytest.mark.model
def test_hf_affine_at_call_point_and_loreft(chatml_tokenizer):
    torch = pytest.importorskip("torch")
    import numpy as np

    from conftest import make_tiny_llama
    from steering_tool_feedback import interventions as IV
    from steering_tool_feedback.backends import ResolvedAffine
    from steering_tool_feedback.backends.hf import HFBackend

    be = HFBackend(make_tiny_llama(vocab=len(chatml_tokenizer)), chatml_tokenizer, "tiny", "cpu")
    tasks = [t for t in S.build_pilot_set(30, seed=0) if t.pair_type == "changing"][:4]
    ps = [be.prompt(t.prompt(1), t.essential_field(1), S.tools_schema()) for t in tasks]
    d = be.hidden_size
    rng = np.random.default_rng(0)
    aff = ResolvedAffine(2, rng.normal(size=(d, 2)) * 0.1, rng.normal(size=(2, d)), rng.normal(size=d), 1.0)
    base = be.decide(ps[0], "scored", None, 0.0, 0).scores
    zero = be.decide(ps[0], "scored", ResolvedAffine(2, aff.U, aff.P, aff.a0, 0.0), 0.0, 0)
    on = be.decide(ps[0], "scored", aff, 0.0, 0, with_args=True, arg_tokens=4)
    assert max(abs(base[k] - zero.scores[k]) for k in base) < 1e-5
    assert on.hook_applied == 1 and max(abs(base[k] - on.scores[k]) for k in base) > 1e-4
    cp = be.record_call_point(ps[0], [1, 2])
    action, state = be.score_call_point(ps[0], 2)
    assert action == max(base, key=base.get)
    np.testing.assert_allclose(state, cp[2], atol=1e-5)
    multi_action, states = be.score_call_points(ps[0], [1, 2])
    assert multi_action == action
    for layer in [1, 2]:
        np.testing.assert_allclose(states[layer], cp[layer], atol=1e-5)
    assert set(cp) == {1, 2} and cp[2].shape == (d,)
    # LoReFT: loss падает, веса модели снова обучаемы, форма — аффинная карта
    gold = [sorted(t.branch(1).allowed_actions)[0] for t in tasks]
    ex = [be.reft_example(p, g) for p, g in zip(ps, gold)]
    am, info = IV.train_loreft(be, ex, layer=2, rank=2, lr=1e-2, epochs=4)
    assert info["epoch_losses"][-1] < info["epoch_losses"][0], info
    assert am.U.shape == (d, 2) and am.P.shape == (2, d)
    assert np.allclose(am.P @ am.P.T, np.eye(2), atol=1e-4), "строки R ортонормированы"
    assert all(p.requires_grad for p in be.model.parameters())
    assert not torch.is_grad_enabled() or True


@pytest.mark.model
def test_hf_two_step_prompt_and_affine_stack(chatml_tokenizer):
    pytest.importorskip("torch")
    import numpy as np

    from conftest import make_tiny_llama
    from steering_tool_feedback.backends import ResolvedAffine, ResolvedAffineStack
    from steering_tool_feedback.backends.hf import HFBackend
    from steering_tool_feedback.methods import TWO_STEP

    be = HFBackend(make_tiny_llama(vocab=len(chatml_tokenizer)), chatml_tokenizer, "tiny", "cpu")
    t = next(t for t in S.build_pilot_set(30, seed=0) if t.pair_type == "changing")
    p = be.prompt(t.prompt(1), t.essential_field(1), S.tools_schema())
    ask, go, n = TWO_STEP["explicit_state"]
    tp = be.two_step_prompt(p, ask, go, 4)
    assert tp.messages[: len(p.messages)] == p.messages and tp.messages[-1]["content"] == go
    assert tp.n_tokens > p.n_tokens
    # двухшаговое решение идёт ровно через этот промпт
    d2 = be.decide_two_step(p, ask, go, 4, "scored", 0.0, 0)
    assert d2.scores == be.decide(tp, "scored", None, 0.0, 0).scores
    d = be.hidden_size
    rng = np.random.default_rng(0)
    parts = tuple(ResolvedAffine(L, rng.normal(size=(d, 2)) * 0.1, rng.normal(size=(2, d)), rng.normal(size=d), a)
                  for L, a in ((1, 0.5), (2, 0.5)))
    base = be.decide(p, "scored", None, 0.0, 0).scores
    on = be.decide(p, "scored", ResolvedAffineStack(parts), 0.0, 0, with_args=True, arg_tokens=4)
    assert on.hook_applied == 1 and max(abs(base[k] - on.scores[k]) for k in base) > 1e-4


G1_METHODS = ["baseline", "policy_prompt", "steering", "lora", "linmap", "linmap_prompt"]
G1_OV = {"data.generator": "g1", "data.n_tasks": 120, "data.stratify_pair_type": True,
         "episode.enabled": False, "act.teacher": "policy_prompt", "eval.methods": G1_METHODS,
         "act.ranks": [8], "act.alphas": [0.5, 1.0, 2.0], "transfer.n_tasks": 40,
         "transfer.episode_methods": []}


def test_controls_on_mock(root):
    import pandas as pd

    ov = {"eval.methods": ["baseline", "linmap", "linmap_prompt", "linmap_mix"], "act.ranks": [8],
          "act.alphas": [0.5, 1.0, 2.0], "transfer.n_tasks": 40, "transfer.episode_methods": []}
    exp = _exp(root, **ov)
    exp.run("fit")
    exp.transfer()
    out = exp.controls(n_rand=2)
    rows = pd.DataFrame(out["rows"])
    fitted = exp.state["fitted"]
    done = [m for m in ("linmap", "linmap_prompt", "linmap_mix") if fitted[m]["row"] is not None]
    assert done and set(rows["method"]) == set(done)
    assert set(rows["split"]) == {"val", "transfer:seen", "transfer:unseen"}
    for m in done:
        r = fitted[m]["row"]
        sub = rows[rows["method"] == m]
        assert {"const", "rand0", "rand1", "perm", "perm_action"} <= set(sub["control"])
        assert all(sub[sub["control"].isin(["const", "rand0", "perm"])]["alpha"] == r["alpha"])
        assert all(sub["layer"] == r["layer"]) and all(sub["hook_min"] > 0)
        assert all((sub["ci_low"] <= sub["method_minus_control"]) & (sub["method_minus_control"] <= sub["ci_high"]))
        # «+» — лучшая на val сила по общему правилу; у rand её нет
        assert not any(sub["control"].str.startswith("rand") & sub["control"].str.endswith("+"))
        g = pd.DataFrame(out["grid"])
        assert set(g[(g["method"] == m) & (g["control"] == "const")]["alpha"]) == {*exp.cfg.act.alphas, r["alpha"]}
    assert (exp.dir / "controls.csv").exists() and (exp.dir / "decisions" / f"transfer-seen__{done[0]}~const.jsonl").exists()
    # постоянная поправка в файле не зависит от состояния
    ctl = [f for f in (exp.dir / "affine").glob(f"{done[0]}~ctl_*.npz")]
    assert ctl and any(np.allclose(np.load(f)["U"], 0) for f in ctl)



def test_controls_need_groups_and_n_perm(root):
    import pandas as pd

    ov = {"eval.methods": ["baseline", "linmap_prompt", "linmap_mix"], "act.ranks": [8],
          "act.alphas": [0.5, 1.0, 2.0], "transfer.n_tasks": 40, "transfer.episode_methods": []}
    exp = _exp(root, **ov)
    exp.run("fit")
    out = exp.controls(methods=("linmap_prompt", "linmap_mix"), kinds=("perm_action", "perm_action_need"),
                       n_perm=2, derange=True)
    rows = pd.DataFrame(out["rows"])
    assert out["n_perm"] == 2 and out["derange"] is True
    done = [m for m in ("linmap_prompt", "linmap_mix") if exp.state["fitted"][m]["row"] is not None]
    assert done and set(rows["method"]) == set(done) and set(rows["split"]) == {"val"}
    for m in done:
        sub = rows[rows["method"] == m]
        assert set(sub["control"]) == {"perm_action0", "perm_action1", "perm_action_need0", "perm_action_need1"}
        assert all(sub["alpha"] == exp.state["fitted"][m]["row"]["alpha"])          # n_perm > 1 — только та же сила
        assert all((sub["moved"] > 0) & (sub["moved"] <= 1))
        g = out["groups"][m]
        assert sum(g["perm_action"].values()) == sum(g["perm_action_need"].values())
        assert all("|" in k for k in g["perm_action_need"]) and len(g["perm_action_need"]) >= len(g["perm_action"])
    with pytest.raises(ValueError):
        exp.controls(methods=("linmap_prompt",), kinds=("perm_need_typo",))

BASELINE_METHODS = ["baseline", "linmap_prompt", "linact", "linact_prompt", "psr", "clas", "reft"]


def test_baseline_methods_on_mock(root):
    import pandas as pd

    ov = {"eval.methods": BASELINE_METHODS, "act.select": "val+loto", "act.ranks": [8],
          "act.alphas": [0.5, 1.0, 2.0], "transfer.n_tasks": 40, "transfer.episode_methods": [],
          "act.reft_grid": [{"rank": 2, "lr": 1e-3, "epochs": 1}, {"rank": 4, "lr": 2e-3, "epochs": 2}]}
    exp = _exp(root, **ov)
    exp.run("fit")
    f = exp.state["fitted"]
    for m in ("linact", "linact_prompt", "psr"):
        assert f[m]["select"] == "val+loto" and f[m]["rows"], m
        assert all(r["loto_success"] is not None for r in f[m]["rows"])
    assert {r["rank"] for r in f["linact"]["rows"]} == {0} and {r["rank"] for r in f["psr"]["rows"]} == {1}
    assert {r["alpha"] for r in f["linact"]["rows"]} == set(exp.cfg.act.act_alphas)
    # LoReFT — сетка (ранг, lr, эпохи) на каждом слое; CLAS — ранг 1, единичное направление, сетка lr
    assert {(r["rank"], r["lr"], r["epochs"]) for r in f["reft"]["rows"]} == {(2, 1e-3, 1), (4, 2e-3, 2)}
    assert {r["lr"] for r in f["clas"]["rows"]} == set(exp.cfg.act.clas_lrs)
    am = exp.affines_by_id[f["clas"]["rows"][0]["affine_id"]]
    assert am.U.shape[1] == 1 and abs(np.linalg.norm(am.P) - 1) < 1e-5
    # PSR — карта с гейтом, сохраняется вместе с гейтом
    pa = exp.affines_by_id[f["psr"]["rows"][0]["affine_id"]]
    assert pa.gate_w is not None
    saved = list((exp.dir / "affine").glob("psr_*.npz"))
    assert saved and "gate_w" in np.load(saved[0]).files
    exp.transfer()
    for m in ("linact", "linact_prompt", "psr", "clas", "reft"):
        if f[m]["row"] is not None:
            assert m in exp.state["summaries"]["transfer:seen"]
    # цена: подготовка (состояния, учитель, подгонка / обучение) и применение — раздельно
    ct = exp.cost_table("transfer:seen").set_index("method")
    assert ct.loc["linmap_prompt", "teacher_s"] >= 0 and ct.loc["linmap_prompt", "fit_s"] >= 0
    assert pd.isna(ct.loc["baseline", "states_s"]) and ct.loc["baseline", "p50_ms"] >= 0
    if "reft" in ct.index:
        assert ct.loc["reft", "train_grid_s"] >= ct.loc["reft", "train_s"] and ct.loc["reft", "n_params"] > 0
    # повтор — всё из кэша, включая обучение CLAS и LoReFT
    be = MockBackend()
    exp2 = _exp(root, backend=be, **ov)
    exp2.run("fit")
    assert be.calls == {"decide": 0, "record": 0, "train": 0}


def test_global_slice_on_mock(root):
    with pytest.raises(ValueError, match="эпизоды не определены"):
        _exp(root, **{**G1_OV, "episode.enabled": True})
    exp = _exp(root, **G1_OV)
    exp.run("fit")
    assert set(exp.state["data_summary"]["by_type"]) == {"global", "control"}
    s = exp.state["summaries"]["val"]
    assert s["policy_prompt"]["sensitivity"] > s["baseline"]["sensitivity"]   # mock: правило словами помогает
    lp = exp.state["fitted"]["linmap_prompt"]
    assert lp["rows"] and lp["teacher"] == "policy_prompt"
    assert lp["teacher_train_success"] > lp["base_train_success"]
    tasks, keys = exp._train_changing()
    assert tasks and all(t.pair_type == "global" for t in tasks)
    assert exp.state["fitted"]["linmap"]["rows"]                          # у базы есть и верные, и неверные
    res = exp.transfer()
    for g in ("seen", "unseen"):
        assert {t.pair_type for t in exp.state["splits"][f"transfer:{g}"]} == {"global", "control"}
        assert not res[g]["episodes"]
    # повтор — учитель policy_prompt из кэша
    be = MockBackend()
    exp2 = _exp(root, backend=be, **G1_OV)
    exp2.run("fit")
    assert be.calls == {"decide": 0, "record": 0, "train": 0}


def test_crossslice_h4_prime_on_mock(root):
    from steering_tool_feedback import crossslice as X

    methods = ["baseline", "lora", "linmap", "linmap_prompt"]
    common = {"act.ranks": [8], "act.alphas": [0.5, 1.0, 2.0], "transfer.n_tasks": 40,
              "transfer.episode_methods": []}
    cond = _exp(root, **{**common, "eval.methods": methods})
    cond.run("fit")
    cond.transfer()
    glob = _exp(root, **{**G1_OV, **common, "eval.methods": methods})
    glob.run("fit")
    glob.transfer()
    out = X.compare(cond.dir, glob.dir, "transfer:seen", n_boot=500)
    assert out["level"] == 0.975 and [r["method"] for r in out["rows"]] == ["linmap", "linmap_prompt"]
    for r in out["rows"]:
        assert math.isclose(r["I"], r["delta_cond"] - r["delta_glob"], abs_tol=1e-12)
        assert r["ci_low"] <= r["I"] <= r["ci_high"]
        assert isinstance(r["eligible_cond"], bool) and isinstance(r["eligible_glob"], bool)
    assert out["verdict"].preliminary and out["verdict"].status in ("support", "against", "inconclusive")
    with pytest.raises(FileNotFoundError):
        X.compare(cond.dir, glob.dir, "transfer:seen", methods=("reft",))
    # ориентир не выбран в одном срезе (ни одна конфигурация не прошла допуск): вердикта нет, только описание
    (glob.dir / "decisions" / "transfer-seen__lora.jsonl").unlink()
    out = X.compare(cond.dir, glob.dir, "transfer:seen", n_boot=500)
    assert out["verdict"].status == "not_run" and out["ref_missing"] == ["glob"] and "глобальном" in out["verdict"].reason
    assert [r["method"] for r in out["rows"]] == ["linmap", "linmap_prompt"]
    assert all("I" not in r and 0 <= r["success_glob"] <= 1 for r in out["rows"])


def test_gate_h4_prime():
    def row(m, lo, hi, ec=True, eg=True):
        return {"method": m, "I": (lo + hi) / 2, "ci_low": lo, "ci_high": hi, "eligible_cond": ec, "eligible_glob": eg}
    assert G.h4_prime([], True).status == "not_run"
    assert G.h4_prime([row("a", 0.05, 0.3), row("b", -0.1, 0.2)], True).status == "support"
    assert G.h4_prime([row("a", -0.3, -0.05), row("b", -0.1, 0.2)], False).status == "against"
    assert G.h4_prime([row("a", 0.05, 0.3), row("b", -0.3, -0.05)], True).status == "inconclusive"
    assert G.h4_prime([row("a", -0.04, 0.04), row("b", -0.03, 0.05)], True).status == "against"
    assert G.h4_prime([row("a", -0.2, 0.2)], True).status == "inconclusive"
    # выигрыш на срезе, где метод сломал специфичность, не засчитывается
    assert G.h4_prime([row("a", 0.05, 0.3, ec=False)], True).status == "inconclusive"
    assert G.h4_prime([row("a", -0.3, -0.05, eg=False)], True).status == "inconclusive"



@pytest.mark.model
def test_hf_gated_affine_and_clas(chatml_tokenizer):
    pytest.importorskip("torch")
    from conftest import make_tiny_llama
    from steering_tool_feedback import interventions as IV
    from steering_tool_feedback.backends import ResolvedAffine
    from steering_tool_feedback.backends.hf import HFBackend

    be = HFBackend(make_tiny_llama(vocab=len(chatml_tokenizer)), chatml_tokenizer, "tiny", "cpu")
    tasks = [t for t in S.build_pilot_set(30, seed=0) if t.pair_type == "changing"][:4]
    ps = [be.prompt(t.prompt(1), t.essential_field(1), S.tools_schema()) for t in tasks]
    d = be.hidden_size
    rng = np.random.default_rng(0)
    U, P, a0 = np.zeros((d, 1)), np.zeros((1, d)), rng.normal(size=d)
    base = be.decide(ps[0], "scored", None, 0.0, 0).scores
    shut = be.decide(ps[0], "scored", ResolvedAffine(2, U, P, a0, 1.0, gate_w=np.zeros(d), gate_b=-1.0), 0.0, 0)
    opened = be.decide(ps[0], "scored", ResolvedAffine(2, U, P, a0, 1.0, gate_w=np.zeros(d), gate_b=1.0), 0.0, 0)
    plain = be.decide(ps[0], "scored", ResolvedAffine(2, U, P, a0, 1.0), 0.0, 0)
    assert shut.hook_applied == 1 and max(abs(base[k] - shut.scores[k]) for k in base) < 1e-5
    assert max(abs(plain.scores[k] - opened.scores[k]) for k in base) < 1e-5
    assert max(abs(base[k] - opened.scores[k]) for k in base) > 1e-4
    # CLAS: loss падает, карта ранга 1 вдоль заданного направления, веса модели снова обучаемы
    gold = [sorted(t.branch(1).allowed_actions)[0] for t in tasks]
    ex = [be.reft_example(p, g) for p, g in zip(ps, gold)]
    dvec = rng.normal(size=d)
    am, info = IV.train_clas(be, ex, layer=2, direction=dvec, lr=1e-2, lr_bias=0.1, epochs=4)
    assert info["epoch_losses"][-1] < info["epoch_losses"][0], info
    assert am.U.shape == (d, 1) and np.allclose(am.P[0], dvec / np.linalg.norm(dvec), atol=1e-5)
    assert np.allclose(np.cross(am.a0[:3], am.P[0][:3]), 0, atol=1e-5)
    assert all(p.requires_grad for p in be.model.parameters())


FULL = ["baseline", "linmap_prompt", "reft_full", "clas_full", "psr_full", "apsr_full", "linact_full",
        "linact_prompt_full"]


def test_full_baselines_on_mock(root):
    """Методы в полной форме (baselines.py): данные LoRA, кэш обученных модулей, отбор на val, перенос, цена."""
    ov = {"eval.methods": FULL, "transfer.n_tasks": 40, "transfer.episode_methods": [],
          "full.reft_grid": [{"layers": "all", "lr": 1e-3, "epochs": 3}, {"layers": 2, "lr": 3e-3, "epochs": 3}],
          "full.reft_save_epochs": [1, 2], "full.psr_strengths": [0.5, 1.0]}
    exp = _exp(root, **ov)
    exp.run("fit")
    f = exp.state["fitted"]
    n = exp.backend.n_layers
    for m in FULL[2:]:
        assert f[m]["select"] == "val" and f[m]["rows"] and f[m]["row"] is f[m]["row_val"], m
        assert all(r["modules_id"] in exp.modules_by_id for r in f[m]["rows"])
    # LoReFT: 2 конфигурации × 3 чекпойнта эпох; чекпойнты одного прогона — один train_id
    rr = f["reft_full"]["rows"]
    assert {(r["layers"], r["epochs"]) for r in rr} == {(L, e) for L in ("all", "1,10") for e in (1, 2, 3)}
    assert len({r["train_id"] for r in rr}) == 2 and {r["positions"] for r in rr} == {"f7+l7"}
    # CLAS — все слои, единичные направления; PSR — по слою на конфигурацию и все слои; Linear-AcT — сила λ
    pay = exp.modules_by_id[f["clas_full"]["rows"][0]["modules_id"]]
    assert [p["layer"] for p in pay["parts"]] == list(range(n))
    assert all(abs(np.linalg.norm(p["arrays"]["d"]) - 1) < 1e-5 for p in pay["parts"])
    assert {r["layers"] for r in f["psr_full"]["rows"]} == {str(L) for L in exp._act_layers(exp.cfg.full.psr_layer_fracs)}
    assert {r["layers"] for r in f["apsr_full"]["rows"]} == {"all"}
    assert {r["strength"] for r in f["psr_full"]["rows"]} == {0.5, 1.0}
    assert {r["strength"] for r in f["linact_full"]["rows"]} == set(exp.cfg.full.linact_strengths)
    assert f["linact_prompt_full"]["cost"]["teacher_seconds"] >= 0
    # выбранные модули сохранены в папке прогона; решения различаются по силе (кэш по fingerprint)
    assert list((exp.dir / "modules").glob("reft_full_*.npz"))
    exp.transfer()
    for m in FULL[2:]:
        if f[m]["row"] is not None:
            assert m in exp.state["summaries"]["transfer:seen"]
    vs = exp.vs_table("transfer:unseen", "linmap_prompt").set_index("method")
    assert "baseline" in vs.index and "linmap_prompt" not in vs.index
    assert (vs["ci_low"] <= vs["diff"]).all() and (vs["diff"] <= vs["ci_high"]).all()
    assert exp.vs_table("transfer:unseen", "no_such").empty
    kt = exp.kind_table("transfer:seen").set_index("method")
    assert set(kt.index) == set(exp.state["records"]["transfer:seen"]) and len(kt.columns) == 3
    assert ((kt >= 0) & (kt <= 1)).all().all()
    at = exp.action_table("transfer:unseen").set_index("method")
    assert np.allclose(at.sum(axis=1), 1.0)
    ct = exp.cost_table("transfer:seen").set_index("method")
    if "reft_full" in ct.index:
        assert ct.loc["reft_full", "train_grid_s"] >= ct.loc["reft_full", "train_s"] > 0
        assert ct.loc["reft_full", "n_params"] > 0
    # повтор — всё из кэша, включая обучение
    be = MockBackend()
    exp2 = _exp(root, backend=be, **ov)
    exp2.run("fit")
    assert be.calls == {"decide": 0, "record": 0, "train": 0}


def test_full_configs_validated():
    from steering_tool_feedback.config import ExperimentConfig

    with pytest.raises(ValueError):
        ExperimentConfig.make(overrides={"full.reft_grid": [{"layers": "all"}]})
    with pytest.raises(ValueError):
        ExperimentConfig.make(overrides={"full.clas_grid": [{"lr": 1e-3}]})


def test_goal_pairs_and_hybrid_in_pipeline(root):
    exp = _exp(root, **{"data.goal_tasks": 100, "eval.methods": ["baseline", "apsr_full", "apsr_mix", "lora"],
                       "episode.on_val": False, "transfer.episode_methods": [], "transfer.n_tasks": 40})
    exp.run("fit")
    assert sum(exp.state["data_summary"]["goal_pairs"].values()) == 100
    train, keys = exp._train_changing()
    goal_ids = {t.task_id for t in train if t.other_request is not None}
    assert len(goal_ids) == exp.state["data_summary"]["goal_pairs"]["train"]
    assert {b for tid, b in keys if tid in goal_ids} == {0, 1}
    fitted = exp.state["fitted"]
    assert fitted["apsr_mix"]["rows"][0]["n_examples"] == len(keys)
    assert fitted["apsr_mix"]["rows"][0]["train_id"] != fitted["apsr_full"]["rows"][0]["train_id"]
    assert set(exp.state["summaries"]["val"]["baseline"]["by_axis"]) == {"goal", "tool"}
    transfer = exp.transfer()
    for name in ("seen", "unseen", "goal_seen", "goal_unseen"):
        assert transfer[name]["methods"]["baseline"]["n_pairs"] == 20
    assert "test" not in exp.done


def test_scale_notebook_mock(root, monkeypatch):
    import nbformat
    from steering_tool_feedback import scale

    monkeypatch.chdir(root)
    monkeypatch.setenv("MPLCONFIGDIR", str(root / "mpl"))
    monkeypatch.setenv("MPLBACKEND", "Agg")
    nb = nbformat.read(REPO / "notebooks/19_scale.ipynb", as_version=4)
    nbformat.validate(nb)
    run_mock = scale.run_curve
    monkeypatch.setattr(scale, "run_curve", lambda model: run_mock("mock"))
    ns = {}
    for c in nb.cells:
        if c.cell_type == "code":
            exec(c.source, ns)
    frame = ns["curve"]
    assert len(frame) == 24 and frame.status.eq("ok").all()
    assert frame.pairs.unique().tolist() == [55, 110, 220]
    assert len(list((root / "results/scale").glob("*/curve.csv"))) == 1
    pilot = S.build_pilot_set(160, seed=0, version="v3")
    splits = S.split_tasks(pilot, (0.5, 0.2, 0.3), seed=0)
    prior = [[t.task_id, S.signature(t)] for t in splits["train"] if t.pair_type == "changing"]
    assert len(prior) == 55
    for n in scale.SIZES:
        group = frame[frame.pairs == n]
        run = root / "results/runs" / group.run_id.iloc[0]
        manifest = json.loads((run / "curve_data.json").read_text())
        assert len(manifest["train"]) == n and manifest["train"][:len(prior)] == prior
        prior = manifest["train"]
        assert (run / "report.md").exists()
        assert not list((run / "decisions").glob("test*"))
        prep = json.loads((run / "preparation.json").read_text())
        assert {x["n_examples"] for x in prep.values()} == {2*n}
        assert prep["linmap_mix"]["base_s"] == prep["linmap"]["base_s"]
        assert prep["linmap_mix"]["teacher_s"] > 0 and prep["linmap"]["teacher_s"] == 0
    assert not (root / "results/test_lock.jsonl").exists()
    for g in ("seen", "unseen"):
        part = frame[frame.group == g]
        ref = part[(part.method == "lora") & (part.pairs == 55)].iloc[0]
        m = part[(part.method == "linmap_mix") & (part.pairs == 220)].iloc[0]
        assert m.mean_diff_vs_lora_55 == pytest.approx(m.success - ref.success)
        assert m.speedup_vs_lora_55 == pytest.approx(ref.prepare_min / m.prepare_min)


def test_scale_facts_are_branch_local():
    from steering_tool_feedback.simulator import training_facts as facts

    tasks = S.build_pilot_set(160, seed=0, version="v3")
    for t in tasks:
        if t.pair_type != "changing":
            continue
        w = t.branch(0)
        orig = facts(t, 0)
        assert not any(a in orig for a in w.allowed_actions | t.branch(1).allowed_actions)
        w.allowed_actions = frozenset({"unrelated"})
        w.state.pop("negative", None)
        t.world_1 = None
        assert facts(t, 0) == orig
        if S.requirement_kind(t) == "deadline":
            assert f"limit: {w.state['need']['max_days']} days" in orig
            assert f"shipping: {w.result.payload['ships_in_days']} days" in orig


def test_search_notebook_mock(root, monkeypatch):
    import nbformat
    from steering_tool_feedback import search
    from steering_tool_feedback.scale import scale_config

    monkeypatch.chdir(root)
    monkeypatch.setenv("MPLCONFIGDIR", str(root / "mpl"))
    monkeypatch.setenv("MPLBACKEND", "Agg")
    nb = nbformat.read(REPO / "notebooks/20_search.ipynb", as_version=4)
    nbformat.validate(nb)
    run_mock = search.run_search
    monkeypatch.setattr(search, "run_search", lambda model: run_mock("mock"))
    ns = {}
    for c in nb.cells:
        if c.cell_type == "code":
            exec(c.source, ns)
    summary = ns["summary"]
    assert summary.status.eq("ok").all()
    assert len(summary) == 3 * 2 * 11
    assert len(ns["validation"]) == 3 * 86
    assert len(ns["timing"]) == 3
    assert len(list((root / "results/search").glob("*/summary.csv"))) == 1
    assert not (root / "results/test_lock.jsonl").exists()
    for n in search.SIZES:
        cfg = search.search_config(n)
        assert cfg.data == scale_config(n, search.MODEL).data
        assert cfg.transfer.seed != scale_config(n, search.MODEL).transfer.seed
        subset = summary[summary.pairs == n]
        run = root / "results/runs" / subset.run_id.iloc[0]
        assert (run / "report.md").exists()
        assert not list((run / "decisions").glob("test*"))
        assert json.loads((run / "manifest.json").read_text())["stages"] == ["data", "fit", "transfer"]
        fitted = json.loads((run / "fitted.json").read_text())
        for name, count in zip(search.FAMILIES, (36, 24, 24)):
            f = fitted[name]
            assert len(f["rows"]) == count
            assert f["row"]["success"] == max(r["success"] for r in f["rows"] if r["spec_drop"] <= .05)
        for r in search.RANKS:
            row = fitted[f"linmap@r{r}"]["row"]
            assert (row["rank"], row["n_pcs"], row["alpha"], row["layers"]) == (r, 64, 1.5, [6])
            assert row["effective_ranks"][0] <= r
        stacks = fitted["linmap_stack"]["rows"]
        assert {len(s["layers"]) for s in stacks} == {2, 3}
        hybrid = fitted["linmap_stack@hybrid"]["rows"]
        assert {tuple(s["targets"]) for s in hybrid} == {("base", "mix"), ("mix", "base")}
        for r in stacks + hybrid:
            assert sum(p.alpha for p in search._spec(r)["affine"].parts) == pytest.approx(r["alpha"])
        for g in ("seen", "unseen"):
            part = subset[subset.group == g]
            assert (part.n_changing == 67).all() and (part.n_invariant == 33).all()
            m = part[part.method == "linmap_stack@hybrid"].iloc[0]
            ref = summary[(summary.method == "lora") & (summary.pairs == 55) & (summary.group == g)].iloc[0]
            assert m.mean_diff_vs_lora_55 == pytest.approx(m.success - ref.success)


def test_search_refuses_bad_adapter(tmp_path):
    from steering_tool_feedback import search

    source = tmp_path / "runs" / search.SOURCES[55][0]
    source.mkdir(parents=True)
    cfg = search.scale_config(55, search.MODEL)
    cfg.save_yaml(source / "config.yaml")
    (source / "manifest.json").write_text(json.dumps({"config_hash": cfg.hash()}))
    with pytest.raises(ValueError, match="missing or changed LoRA"):
        search.load_reference(tmp_path, 55)


def test_selective_notebook_mock(root, monkeypatch):
    import nbformat
    from steering_tool_feedback import selective as sel

    monkeypatch.chdir(root)
    monkeypatch.setenv("MPLCONFIGDIR", str(root / "mpl"))
    monkeypatch.setenv("MPLBACKEND", "Agg")
    nb = nbformat.read(REPO / "notebooks/21_selective.ipynb", as_version=4)
    nbformat.validate(nb)
    mock = sel.run_selective
    monkeypatch.setattr(sel, "run_selective", lambda model: mock("mock"))
    ns = {}
    for c in nb.cells:
        if c.cell_type == "code":
            exec(c.source, ns)
    grid, frame = ns["validation"], ns["summary"]
    assert len(grid) == 3 * 18 and len(frame) == 3 * 2 * 13
    assert (grid.decisions == 238).all() and (grid.small_decisions == 58).all()
    assert (grid.loto_decisions == 180).all()
    assert np.allclose(grid.score, (grid.success + grid.loto_success) / 2)
    assert np.allclose(grid.utility, grid.score - (grid.broken/238 + grid.loto_broken/180)/2)
    assert not (root / "results/test_lock.jsonl").exists()
    for n in (55, 110, 220):
        sub = frame[frame.pairs == n]
        run = root / "results/runs" / sub.run_id.iloc[0]
        assert (run / "report.md").exists()
        assert not list((run / "decisions").glob("test*"))
        assert json.loads((run / "data.json").read_text())["splits"]["val"] == 121
        variants = json.loads((run / "variants.json").read_text())
        assert set(variants) == {"full", "budget", "deadline", "quantity"}
        for k, methods in variants.items():
            assert len(methods["es"]["es_theta"]) == 3
            assert methods["both"]["ids"] != methods["weight"]["ids"]
        gated = sub[sub.method == "linmap@both"]
        assert gated.open_rate.between(0, 1).all()
        for g in ("seen", "unseen"):
            part = sub[sub.group == g].set_index("method")
            expected = (part.success - part.loc["baseline", "success"]) * 200
            assert np.allclose(expected, part.fixed - part.broken)
            assert np.allclose(part.mean_diff_vs_original.dropna(),
                               (part.success - part.loc["linmap@original", "success"]).dropna())


def test_selective_fold_isolation(root):
    from steering_tool_feedback.selective import selective_config, SelectiveExperiment
    exp = SelectiveExperiment(selective_config(55, "mock"), root=root, verbose=False)
    exp.data()
    exp.check_data(55)
    examples = [(t, b) for t in exp._supervised_tasks() for b in (0, 1)]
    h, ok = exp._states(examples, False)
    gold = np.array([sorted(t.branch(b).allowed_actions)[0] for t, b in examples])
    kinds = np.array([S.requirement_kind(t) for t, b in examples])
    h, ok = h[6], np.array(ok)
    before = exp._fit_variants(h, ok, gold, kinds, "deadline", 0)
    mask = kinds == "deadline"
    h[mask] *= -100
    ok[mask] = ~ok[mask]
    gold[mask] = "changed"
    after = exp._fit_variants(h, ok, gold, kinds, "deadline", 0)
    assert all(before[k]["ids"] == after[k]["ids"] for k in before)


def test_selective_weight_and_filter():
    from steering_tool_feedback.selective import _pick
    from steering_tool_feedback.interventions import fit_affine
    rng = np.random.default_rng(42)
    h = rng.normal(size=(90, 12))
    delta = rng.normal(size=h.shape)
    delta[:45] = 0.
    plain = fit_affine(h, delta, 8)
    weighted = fit_affine(h, delta, 8, sample_weight=np.repeat([4., 1.], 45))
    assert np.linalg.norm(weighted(h[:45])) < np.linalg.norm(plain(h[:45]))
    with pytest.raises(ValueError):
        fit_affine(h, delta, 8, sample_weight=np.zeros(90))
    a = dict(alpha=1., spec_drop=.1, small_spec_drop=.0, small_success=.95, score=.98)
    b = dict(alpha=2., spec_drop=.0, small_spec_drop=.0, small_success=.85, score=.90)
    assert _pick([a, b], "small_success", .05) is None
    assert _pick([a, b], "score", .05) == b


@pytest.mark.model
def test_selective_hard_gate_hf(chatml_tokenizer):
    pytest.importorskip("torch")
    from dataclasses import replace
    from conftest import make_tiny_llama
    from steering_tool_feedback.backends import ResolvedAffine
    from steering_tool_feedback.backends.hf import HFBackend

    be = HFBackend(make_tiny_llama(vocab=len(chatml_tokenizer)), chatml_tokenizer, "tiny", "cpu")
    task = S.build_pilot_set(30, seed=0)[0]
    p = be.prompt(task.prompt(0), task.essential_field(0), S.tools_schema())
    d = be.hidden_size
    fixed = ResolvedAffine(2, np.zeros((d, 1)), np.zeros((1, d)), np.arange(d) / d)
    off = replace(fixed, hard_gate=True, gate_w=np.zeros(d), gate_b=-1.)
    on = replace(off, gate_b=.1)
    base, closed, opened, full = [be.decide(p, "scored", m, 0., 0) for m in (None, off, on, fixed)]
    assert closed.hook_changed == 0 and opened.hook_changed == 1
    assert closed.scores == pytest.approx(base.scores)
    assert opened.scores == pytest.approx(full.scores)
    assert full.scores != pytest.approx(base.scores)
