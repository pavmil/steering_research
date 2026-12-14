"""Пайплайн проверки гипотез: один класс Experiment, стадии строго по протоколу.

    exp = Experiment(cfg)
    exp.data()        # задачи, аудит, разбиение по задачам
    exp.baseline()    # база на train+val — материал для H2 и для вектора
    exp.probe()       # H1: различает ли модель ответы (train, CV по задачам)
    exp.vectors()     # CAA: верные vs неверные решения базы (train, меняющие пары)
    exp.sweep()       # слой × окно × alpha на VALIDATION, выбор с ограничением
    exp.fit()         # обучаемые конкуренты (гейт, TACT, LoRA): train -> выбор на val;
                      # сравнение всех методов на val (и эпизоды, если включены)
    exp.freeze()      # заморозка ВСЕХ выбранных методов одним freeze_id
    exp.test()        # test ОДИН раз: база, сравнения, steering, sham-контроли, эпизоды
    exp.report(conclusion="...", next_step="...")   # отчёт + запись в журнал

    exp.run(until="sweep")   # то же, по порядку, с пропуском сделанного

Что гарантирует пайплайн, чтобы в ноутбуке нельзя было случайно нарушить протокол:
  * вектор, гейт, оси TACT и адаптер LoRA строятся только на train, подбор —
    только на val, одним правилом (успех при падении специфичности ≤ допуска);
  * обучаемые методы получают одни и те же данные (меняющие пары train);
  * test открывается один раз на замороженный набор методов (results/test_lock.jsonl);
    повторно — только с eval.reopen_test_reason, и это попадает в журнал;
    открытие test той же модели и данных под другим freeze_id тоже помечается;
  * каждое вмешательство проверяет, что хук отработал ровно на len(окно) позициях;
  * чувствительность и специфичность считаются и показываются только вместе;
  * в отчёт попадают флаги: грязный git, изменённые HYPOTHESES/METRICS, mock.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from . import episodes as E
from . import gates as G
from . import journal as J
from . import metrics as M
from . import probe as P
from . import simulator as S
from . import steering as ST
from .backends import (Prompt, ResolvedAdapter, ResolvedAffine, ResolvedAffineStack, ResolvedModules,
                       ResolvedSteer, ResolvedTact, auto_layers, load_backend)
from .config import ExperimentConfig
from .methods import (TWO_STEP, AdapterSpec, AffineSpec, AffineStackSpec, CastSpec, GateSpec, MethodRun,
                      ModulesSpec, SteerSpec, TactSpec, build_messages, get_method)
from .store import ActivationCache, DecisionCache, Store, env_info, git_info, sha, write_jsonl
from .windows import PositionWindow

STAGES = ("data", "baseline", "probe", "vectors", "sweep", "fit", "freeze", "test")

# Контроли зависимости от состояния (Experiment.controls) и вид цели каждой карты linmap*
CONTROL_KINDS = ("const", "rand", "perm", "perm_action")
PERM_KINDS = ("perm", "perm_action", "perm_action_need")   # perm_action_need — не по умолчанию (протокол 15)
_LINMAP_KIND = {"linmap": "contrast", "linmap_prompt": "prompt", "linmap_mix": "mix"}
# Методы с одной аффинной картой (возможно, с гейтом PSR) в точке вызова одного слоя
AFFINE_METHODS = ("linmap_lora", "linmap", "linmap_prompt", "linmap_mix", "reft", "linact", "linact_prompt",
                  "psr", "clas")
# Методы для сравнения в полной форме (baselines.py): модули на многих слоях и позициях
FULL_METHODS = ("reft_full", "clas_full", "psr_full", "apsr_full", "apsr_mix", "linact_full", "linact_prompt_full")

# Методы, которые сравниваются со steering в вердикте ALT (CONTEXT.md §3:
# «если явное состояние или промпт дают то же качество дешевле — тезис отвергается»).
CHEAP_ALTERNATIVES = ("strong_prompt", "restate", "explicit_state")


class TestLockError(RuntimeError):
    """Test для этого замороженного метода уже открывался."""


class StageOrderError(RuntimeError):
    pass


def _progress(it, desc: str, total: int | None = None, disable: bool = False):
    try:
        from tqdm.auto import tqdm

        return tqdm(it, desc=desc, total=total, leave=False, disable=disable)
    except Exception:  # noqa: BLE001
        return it


def _select(rows: list[dict], tol: float, prefer: str = "alpha", key: str = "success") -> dict | None:
    """Правило выбора на val, одно для всех методов: максимум успеха при падении
    специфичности не больше допуска; при равенстве — меньшая сила вмешательства.
    key="score" — отбор val+loto: среднее успеха на val и на отложенном типе требований."""
    ok = [r for r in rows if r["spec_drop"] <= tol + 1e-12 and r.get(key) is not None]
    if not ok:
        return None
    return max(ok, key=lambda r: (r[key], -float(r.get(prefer, 0.0))))


class Experiment:
    def __init__(self, cfg: ExperimentConfig, backend: Any = None, root: Path | None = None,
                 results_dir: Path | None = None, verbose: bool = True):
        cfg.validate()
        for m in cfg.eval.methods:
            get_method(m)  # неизвестный или нереализованный метод — ошибка сразу
        self.cfg = cfg
        self.store = Store(root, results_dir)
        self.verbose = verbose
        self._backend = backend
        self.run_id, self.dir = self.store.new_run_dir(cfg.name, cfg.hash())
        cfg.save_yaml(self.dir / "config.yaml")
        self.state: dict[str, Any] = {"summaries": defaultdict(dict), "episodes": defaultdict(dict)}
        self.done: list[str] = []
        self.flags: list[str] = []
        self.vectors_by_id: dict[str, ST.SteeringVector] = {}
        self.gates_by_id: dict[str, dict[str, Any]] = {}
        self.axes_by_id: dict[str, list[ST.DriftAxis]] = {}
        self.affines_by_id: dict[str, Any] = {}
        self.modules_by_id: dict[str, dict] = {}
        self._teacher_prompts: dict[str, Prompt] = {}
        self.cast_conds: dict[str, np.ndarray] = {}
        self._targets: dict[str, dict[str, Any]] = {}   # цели linmap по виду учителя
        self._loto_maps: dict[tuple, str] = {}          # (вид цели, отложенный тип, слой, ранг) → id
        self._prompts: dict[tuple, Prompt] = {}
        self._dcache: DecisionCache | None = None
        self._acache: ActivationCache | None = None
        self.git = git_info(self.store.root)
        self.protocol = self.store.protocol_hashes()
        if self.git["dirty"]:
            self.flags.append("незакоммиченные изменения в src/docs/notebooks/configs — "
                              "прогон не воспроизводится по коммиту")
        if self.protocol["changed_since_first_run"]:
            self.flags.append("изменены зафиксированные документы с первого прогона: "
                              + ", ".join(self.protocol["changed_since_first_run"]))
        self._write_manifest()
        try:
            shown = self.dir.relative_to(self.store.root)
        except ValueError:
            shown = self.dir
        self.log(f"run {self.run_id}  ->  {shown}")

    # ------------------------------------------------------------------
    # служебное
    # ------------------------------------------------------------------
    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        if self.verbose:
            print(line)
        with (self.dir / "log.txt").open("a") as f:
            f.write(line + "\n")

    @property
    def backend(self):
        if self._backend is None:
            self.log(f"loading model {self.cfg.model.name} …")
            self._backend = load_backend(self.cfg.model)
        return self._backend

    def _caches(self) -> tuple[DecisionCache, ActivationCache]:
        if self._dcache is None:
            d = self.store.cache_dir(self.backend.model_key)
            self._dcache = DecisionCache(d / "decisions.jsonl")
            self._acache = ActivationCache(d / "acts")
            info = self.backend.info()
            if info["backend"] == "mock":
                self.flags.append("mock-бэкенд: числа синтетические, НЕ результат исследования")
            self._write_manifest(backend=info)
        return self._dcache, self._acache  # type: ignore[return-value]

    def _write_manifest(self, backend: dict | None = None) -> None:
        path = self.dir / "manifest.json"
        cur = json.loads(path.read_text()) if path.exists() else {}
        cur.update({"run_id": self.run_id, "name": self.cfg.name, "hypothesis": self.cfg.hypothesis,
                    "notebook": self.cfg.notebook, "config_hash": self.cfg.hash(),
                    "generator": self.cfg.data.generator,
                    "git": self.git, "env": env_info(), "protocol": self.protocol,
                    "stages": self.done, "flags": self.flags})
        if backend is not None:
            cur["backend"] = backend
        path.write_text(json.dumps(cur, indent=2, ensure_ascii=False, default=str))

    def _mark(self, stage: str) -> None:
        if stage not in self.done:
            self.done.append(stage)
        self._write_manifest()
        self._update_index()

    def _need(self, *stages: str) -> None:
        missing = [s for s in stages if s not in self.done]
        if missing:
            raise StageOrderError(f"сначала выполните: {', '.join(missing)}")

    def _save_json(self, name: str, obj: Any) -> None:
        (self.dir / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))

    # ------------------------------------------------------------------
    # промпты и решения
    # ------------------------------------------------------------------
    def _prompt(self, task: S.PairedTask, branch: int, variant: str = "baseline") -> Prompt:
        k = (task.task_id, branch, variant)
        if k not in self._prompts:
            other = task.branch(1 - branch).allowed_actions if task.pair_type == "changing" else []
            meta = {"task_id": task.task_id, "branch": branch, "pair_type": task.pair_type,
                    "allowed": sorted(task.branch(branch).allowed_actions),
                    "other_allowed": sorted(other), "state": branch, "variant": variant}
            msgs = build_messages(task, branch, variant, self.cfg.eval.strong_prompt)
            tools = S.tools_schema() if self.cfg.data.use_tools_schema else None
            self._prompts[k] = self.backend.prompt(msgs, task.essential_field(branch), tools,
                                                   meta=meta, k_post=self.cfg.data.k_post)
        return self._prompts[k]

    def _prompt_msgs(self, msgs: list[dict], essential: str | None, meta: dict) -> Prompt:
        """Промпт шага продолжения эпизода (после первого решения)."""
        k = ("msgs", sha([msgs, essential]), meta.get("variant"))
        if k not in self._prompts:
            tools = S.tools_schema() if self.cfg.data.use_tools_schema else None
            self._prompts[k] = self.backend.prompt(msgs, essential, tools, meta=meta,
                                                   k_post=self.cfg.data.k_post)
        return self._prompts[k]

    def _resolve(self, spec: SteerSpec, p: Prompt) -> ResolvedSteer:
        vec = self.vectors_by_id[spec.vector_id]
        w = p.windows[spec.window]
        if spec.window_mode == "before_tool":
            tc = p.windows["tool_content"]
            end = max(1, tc.start - 1)
            w = PositionWindow(max(0, end - len(w)), end, w.kind)
        return ResolvedSteer(ST.SteeringVector(spec.layer, vec.vector, vec.window_kind,
                                               vec.provenance), w, spec.alpha, spec.normalize)

    def _resolve_tact(self, spec: TactSpec, p: Prompt) -> ResolvedTact:
        axes = [a for a in self.axes_by_id[spec.axes_id] if a.layer in set(spec.layers)]
        return ResolvedTact(axes, p.windows[spec.window], spec.k, spec.lam)

    def _gate_prob(self, gs: GateSpec, p: Prompt) -> float:
        g = self.gates_by_id[gs.gate_id]
        k = ActivationCache.key(g["layer"], g["window"])
        x = self._acts([p], [g["layer"]], [g["window"]])[0][k].astype(np.float64)
        z = (x - g["mean"]) / g["scale"]
        return float(1.0 / (1.0 + np.exp(-(z @ g["coef"] + g["intercept"]))))

    def _model_decision(self, mr: MethodRun, p: Prompt, trial: int,
                        with_args: bool = False) -> dict[str, Any]:
        """Ответ модели на промпт (кэшируется). Ничего про задачу — только модель."""
        if mr.gate is not None:
            # Гейт смотрит только на активации промпта; решение берётся из кэша
            # steering или базы — ровно то, что дал бы однопроходный хук с гейтом.
            prob = self._gate_prob(mr.gate, p)
            on = prob >= mr.gate.threshold
            sub = MethodRun(get_method("steering" if on else "baseline"),
                            steer=mr.gate.steer if on else None)
            out = dict(self._model_decision(sub, p, trial, with_args))
            out.update(gate_p=round(prob, 4), gate_on=bool(on))
            return out
        if mr.cast is not None:
            # CAST: условие проверяется по активациям промпта (последний токен), вектор поведения
            # добавляется, только если оно сработало; решения — из кэша steering или базы.
            from . import interventions as IV

            c = mr.cast
            k = ActivationCache.key(c.cond_layer, "action_point")
            h = self._acts([p], [c.cond_layer], ["action_point"])[0][k]
            on = IV.cast_fires(float(IV.cast_similarity(h, self.cast_conds[c.cond_id])[0]),
                               {"theta": c.theta, "direction": c.direction})
            sub = MethodRun(get_method("steering" if on else "baseline"), steer=c.behavior if on else None)
            out = dict(self._model_decision(sub, p, trial, with_args))
            out.update(gate_on=bool(on))
            return out
        dcache, _ = self._caches()
        fmt = self.backend.info().get("action_format")
        dc = self.cfg.decision
        parts: list[Any] = [self.backend.model_key, mr.fingerprint(), p.key, dc.mode,
                            dc.temperature, trial, fmt]
        if with_args:
            parts += ["args", self.cfg.episode.arg_tokens]
        key = sha(parts)
        # В кэше — только ответ модели. Всё, что относится к задаче (id, ветка,
        # оценка), пересчитывается: одинаковый промпт может быть у разных задач.
        out = dcache.get(key)
        cached = out is not None
        if out is None:
            adapter = (ResolvedAdapter(mr.adapter.adapter_id, mr.adapter.path)
                       if mr.adapter is not None else None)
            kw = {"adapter": adapter, "with_args": with_args, "arg_tokens": self.cfg.episode.arg_tokens}
            if mr.spec.variant in TWO_STEP:
                ask, go, n_ask = TWO_STEP[mr.spec.variant]
                d = self.backend.decide_two_step(p, ask, go, n_ask, dc.mode, dc.temperature, trial, **kw)
            else:
                steer = (self._resolve(mr.steer, p) if mr.steer is not None else
                         self._resolve_tact(mr.tact, p) if mr.tact is not None else
                         self._resolve_affine(mr.affine) if mr.affine is not None else None)
                d = self.backend.decide(p, dc.mode, steer, dc.temperature, trial, **kw)
            out = {"key": key, "action": d.action, "scores": d.scores,
                   "text": (d.text or "")[:2000], "n_prompt_tokens": d.n_prompt_tokens,
                   "n_new_tokens": d.n_new_tokens, "n_model_calls": d.n_model_calls,
                   "latency_ms": round(d.latency_ms, 2), "hook_applied": d.hook_applied,
                   "positions_source": d.positions_source, "hook_changed": d.hook_changed,
                   "arguments": d.arguments}
            dcache.put(out)
        if out.get("positions_source") == "counter":
            self.flags.append("позиции хука взяты из счётчика, а не из модели — проверить окна")
        return {**out, "cached": cached}

    def _resolve_affine(self, spec: AffineSpec | AffineStackSpec | ModulesSpec
                        ) -> ResolvedAffine | ResolvedAffineStack | ResolvedModules:
        if isinstance(spec, ModulesSpec):
            return ResolvedModules(spec.modules_id, self.modules_by_id[spec.modules_id], spec.strength)
        if isinstance(spec, AffineStackSpec):
            return ResolvedAffineStack(tuple(self._resolve_affine(p) for p in spec.parts))
        am = self.affines_by_id[spec.affine_id]
        return ResolvedAffine(spec.layer, am.U, am.P, am.a0, spec.alpha, gate_w=am.gate_w, gate_b=am.gate_b,
                              hard_gate=am.hard_gate)

    def _run(self, method: str, steer: SteerSpec | None = None, gate: GateSpec | None = None,
             tact: TactSpec | None = None, adapter: AdapterSpec | None = None,
             affine: AffineSpec | None = None, cast: CastSpec | None = None) -> MethodRun:
        spec = get_method(method)
        mr = MethodRun(spec, strong_prompt=self.cfg.eval.strong_prompt, steer=steer, gate=gate,
                       tact=tact, adapter=adapter, affine=affine, cast=cast)
        need = {"steer": (spec.steer, steer), "gate": (spec.gate, gate), "tact": (spec.tact, tact),
                "adapter": (spec.adapter, adapter), "affine": (spec.affine, affine),
                "cast": (spec.cast, cast)}
        for k, (wanted, given) in need.items():
            if wanted and given is None:
                raise ValueError(f"method {method!r} needs a {k} spec")
        return mr

    def _decide(self, mr: MethodRun, task: S.PairedTask, branch: int, split: str,
                trial: int) -> dict[str, Any]:
        p = self._prompt(task, branch, mr.spec.variant)
        out = self._model_decision(mr, p, trial)
        w = task.branch(branch)
        return {**out, "task_id": task.task_id, "branch": branch, "trial": trial,
                "pair_type": task.pair_type, "domain": task.domain,
                "pair_axis": "goal" if task.other_request is not None else "tool",
                "explicit": task.condition_explicit, "position": task.critical_step_position,
                "ok": S.score_action(out["action"], w), "allowed": sorted(w.allowed_actions),
                "split": split, "method": mr.spec.name}

    def _tasks(self, split: str, kinds=(*M.MAIN_TYPES, "stress")) -> list[S.PairedTask]:
        self._need("data")
        return [t for t in self.state["splits"][split] if t.pair_type in kinds]

    def evaluate(self, method: str, split: str, steer: SteerSpec | None = None,
                 tag: str | None = None, write: bool = True, **specs: Any) -> list[dict[str, Any]]:
        """Все пары сплита (обе ветки × n_trials) одним методом. Кэшируется.

        specs — gate= / tact= / adapter= для обучаемых методов.
        """
        mr = self._run(method, steer=steer, **specs)
        tasks = self._tasks(split)
        jobs = [(t, b, k) for t in tasks for b in (0, 1) for k in range(self.cfg.decision.n_trials)]
        recs = [self._decide(mr, t, b, split, k)
                for t, b, k in _progress(jobs, f"{tag or method}/{split}", len(jobs),
                                         disable=not self.verbose)]
        if write:
            write_jsonl(self.dir / "decisions" / f"{split.replace(':', '-')}__{(tag or method).replace(':', '-')}.jsonl",
                        recs)
        return recs

    # ------------------------------------------------------------------
    # многошаговые эпизоды
    # ------------------------------------------------------------------
    def _episode(self, mr: MethodRun, task: S.PairedTask, branch: int, split: str,
                 trial: int) -> dict[str, Any]:
        base_msgs = build_messages(task, branch, mr.spec.variant, self.cfg.eval.strong_prompt)

        def agent(msgs, essential, expected, i):
            if i == 0:
                p = self._prompt(task, branch, mr.spec.variant)
            else:
                meta = {"task_id": task.task_id, "branch": branch, "pair_type": "continuation",
                        "allowed": sorted(expected), "other_allowed": [], "state": branch,
                        "variant": mr.spec.variant}
                p = self._prompt_msgs(msgs, essential, meta)
            out = self._model_decision(mr, p, trial, with_args=True)
            info = {"latency_ms": out["latency_ms"], "n_model_calls": out["n_model_calls"],
                    "n_tokens": out["n_prompt_tokens"] + out["n_new_tokens"], "cached": out["cached"]}
            if "gate_on" in out:
                info["gate_on"] = out["gate_on"]
            return out["action"], out.get("arguments") or {}, info

        ep = E.rollout(task, branch, base_msgs, agent, self.cfg.episode.max_steps).to_dict()
        ep.update(trial=trial, split=split, method=mr.spec.name, domain=task.domain,
                  explicit=task.condition_explicit, position=task.critical_step_position,
                  latency_ms=round(sum(s["latency_ms"] for s in ep["steps"]), 2),
                  tokens=sum(s["n_tokens"] for s in ep["steps"]),
                  model_calls=sum(s["n_model_calls"] for s in ep["steps"]))
        return ep

    def evaluate_episodes(self, method: str, split: str, steer: SteerSpec | None = None,
                          tag: str | None = None, write: bool = True, **specs: Any) -> list[dict]:
        """Эпизоды на меняющих и инвариантных парах сплита (стресс — только одношагово)."""
        mr = self._run(method, steer=steer, **specs)
        tasks = self._tasks(split, ("changing", "invariant"))
        jobs = [(t, b, k) for t in tasks for b in (0, 1) for k in range(self.cfg.decision.n_trials)]
        eps = [self._episode(mr, t, b, split, k)
               for t, b, k in _progress(jobs, f"episodes {tag or method}/{split}", len(jobs),
                                        disable=not self.verbose)]
        if write:
            name = (tag or method).replace(":", "-")
            write_jsonl(self.dir / "decisions" / f"{split.replace(':', '-')}__episodes__{name}.jsonl", eps)
        return eps

    def summarize_episodes(self, eps: list[dict], base: list[dict] | None = None) -> dict[str, Any]:
        by_task: dict[str, list[bool]] = defaultdict(list)
        by_ep: dict[tuple, list[bool]] = defaultdict(list)
        for e in eps:
            by_task[e["task_id"]].append(e["success"])
            by_ep[(e["task_id"], e["branch"])].append(e["success"])
        crit = [e for e in eps if e["critical_ok"]]
        lat = [e["latency_ms"] for e in eps]
        k_max = self.cfg.decision.n_trials
        out: dict[str, Any] = {
            "n": len(eps),
            "success": M.episode_success([e["success"] for e in eps]),
            "pass_k": {k: M.pass_hat_k(list(by_ep.values()), k) for k in sorted({1, k_max})},
            "critical_ok": M.episode_success([e["critical_ok"] for e in eps]),
            # доля эпизодов, доведённых до успеха, среди тех, где первый шаг верен
            "continuation_ok": (M.episode_success([e["success"] for e in crit]) if crit else None),
            "violations": float(np.mean([bool(e["violations"]) for e in eps])),
            "steps_mean": float(np.mean([e["n_steps"] for e in eps])),
            "tokens_mean": float(np.mean([e["tokens"] for e in eps])),
            "model_calls_mean": float(np.mean([e["model_calls"] for e in eps])),
            "latency_p50_ms": float(np.percentile(lat, 50)),
            "latency_p95_ms": float(np.percentile(lat, 95)),
            "paired": None, "fixed": None, "broken": None,
        }
        for kind in ("changing", "invariant"):
            sub = [e["success"] for e in eps if e["pair_type"] == kind]
            out[f"success_{kind}"] = M.episode_success(sub) if sub else None
        if base is not None:
            b_task: dict[str, list[bool]] = defaultdict(list)
            for e in base:
                b_task[e["task_id"]].append(e["success"])
            pe = M.paired_bootstrap(b_task, by_task, n_boot=self.cfg.eval.n_boot,
                                    seed=self.cfg.data.seed)
            out["paired"] = _paired_dict(pe)
            ka = {(e["task_id"], e["branch"], e["trial"]): e["success"] for e in base}
            kb = {(e["task_id"], e["branch"], e["trial"]): e["success"] for e in eps}
            keys = sorted(set(ka) & set(kb))
            dlt = M.episode_delta([ka[k] for k in keys], [kb[k] for k in keys])
            out["fixed"], out["broken"] = dlt.fixed, dlt.broken
        return out

    # ------------------------------------------------------------------
    # сводка по методу
    # ------------------------------------------------------------------
    def summarize(self, recs: list[dict], base: list[dict] | None = None) -> dict[str, Any]:
        main = [r for r in recs if r["pair_type"] in M.MAIN_TYPES]
        stress = [r for r in recs if r["pair_type"] == "stress"]
        by_pair: dict[tuple, dict[int, dict]] = defaultdict(dict)
        for r in main:
            by_pair[(r["task_id"], r["trial"])][r["branch"]] = r
        outcomes = []
        for (tid, _trial), br in sorted(by_pair.items()):
            if 0 in br and 1 in br:
                a, b = br[0], br[1]
                outcomes.append(M.PairOutcome(tid, a["pair_type"], a["ok"], b["ok"],
                                              a["action"] != b["action"], a["ok"], b["ok"]))
        eff = M.target_effect(outcomes)
        by_ep: dict[tuple, list[bool]] = defaultdict(list)
        by_task: dict[str, list[bool]] = defaultdict(list)
        for r in main:
            by_ep[(r["task_id"], r["branch"])].append(r["ok"])
            by_task[r["task_id"]].append(r["ok"])
        k_max = self.cfg.decision.n_trials
        lat = [r["latency_ms"] for r in recs]
        out: dict[str, Any] = {
            "n_pairs": len(outcomes),
            "success": M.episode_success([r["ok"] for r in main]),
            "pass_k": {k: M.pass_hat_k(list(by_ep.values()), k) for k in sorted({1, k_max})},
            "sensitivity": eff.sensitivity, "specificity": eff.specificity,
            "n_changing": eff.n_changing, "n_invariant": eff.n_invariant,
            "switch_rate": M.switch_rate(outcomes),
            "stress_success": M.episode_success([r["ok"] for r in stress]) if stress else None,
            "unparsed": sum(r["action"] == "unparsed" for r in recs),
            "tokens_mean": float(np.mean([r["n_prompt_tokens"] + r["n_new_tokens"] for r in recs])),
            "model_calls_mean": float(np.mean([r["n_model_calls"] for r in recs])),
            "latency_p50_ms": float(np.percentile(lat, 50)),
            "latency_p95_ms": float(np.percentile(lat, 95)),
            "paired": None, "fixed": None, "broken": None,
        }
        gated = [r["gate_on"] for r in recs if "gate_on" in r]
        if gated:
            out["gate_on_rate"] = float(np.mean(gated))
        if base is not None:
            b_main = [r for r in base if r["pair_type"] in M.MAIN_TYPES]
            b_task: dict[str, list[bool]] = defaultdict(list)
            for r in b_main:
                b_task[r["task_id"]].append(r["ok"])
            pe = M.paired_bootstrap(b_task, by_task, n_boot=self.cfg.eval.n_boot,
                                    seed=self.cfg.data.seed)
            out["paired"] = _paired_dict(pe)
            ka = {(r["task_id"], r["branch"], r["trial"]): r["ok"] for r in b_main}
            kb = {(r["task_id"], r["branch"], r["trial"]): r["ok"] for r in main}
            keys = sorted(set(ka) & set(kb))
            dlt = M.episode_delta([ka[k] for k in keys], [kb[k] for k in keys])
            out["fixed"], out["broken"] = dlt.fixed, dlt.broken
        if {r.get("pair_axis") for r in recs} == {"goal", "tool"}:
            out["by_axis"] = {}
            for axis in ("goal", "tool"):
                subset = [r for r in recs if r["pair_axis"] == axis]
                ref = [r for r in base if r["pair_axis"] == axis] if base is not None else None
                out["by_axis"][axis] = self.summarize(subset, ref)
        return out

    def compare(self, recs_a: list[dict], recs_b: list[dict]) -> dict[str, Any]:
        """Метод A против метода B (не против базы): успех A − B, bootstrap по задачам."""
        def by_task(recs):
            d: dict[str, list[bool]] = defaultdict(list)
            for r in recs:
                if r["pair_type"] in M.MAIN_TYPES:
                    d[r["task_id"]].append(r.get("ok", r.get("success")))
            return d
        pe = M.paired_bootstrap(by_task(recs_b), by_task(recs_a), n_boot=self.cfg.eval.n_boot,
                                seed=self.cfg.data.seed)
        return _paired_dict(pe)

    # ------------------------------------------------------------------
    # стадии
    # ------------------------------------------------------------------
    def data(self) -> dict[str, Any]:
        c = self.cfg.data
        tasks = S.build_pilot_set(c.n_tasks, seed=c.seed, version=c.generator)
        rep = S.audit(tasks)
        if not rep.ok:
            raise ValueError(f"аудит данных не пройден:\n{rep}")
        splits = S.split_tasks(tasks, tuple(c.split), seed=c.seed, stratify_pair_type=c.stratify_pair_type)
        if c.goal_tasks:
            goals = S.build_goal_pairs(c.goal_tasks, c.seed, S.TRANSFER_SEEN, "goal")
            goal_splits = S.split_tasks(goals, tuple(c.split), seed=c.seed, stratify_pair_type=True)
            for name in splits:
                splits[name].extend(goal_splits[name])
            tasks.extend(goals)
            rep = S.audit(tasks)
            if not rep.ok:
                raise ValueError(f"аудит данных не пройден: {rep}")
        if c.extra_train_pairs:
            extra = S.extra_v3_pairs(tasks, c.seed, c.extra_train_pairs)
            splits["train"].extend(extra)
            tasks.extend(extra)
            rep = S.audit(tasks)
            if not rep.ok:
                raise ValueError(f"аудит расширенного train не пройден: {rep}")
        self.state.update(tasks=tasks, splits=splits)
        by_pos: dict[str, int] = defaultdict(int)
        for t in tasks:
            by_pos[t.critical_step_position] += 1
        summary = {"n_tasks": len(tasks), "by_type": rep.by_pair_type, "by_domain": rep.by_domain,
                   "by_position": dict(by_pos), "generator": c.generator,
                   "splits": {k: len(v) for k, v in splits.items()},
                   "data_hash": sha([[t.task_id, t.history, t.world_0.observation(),
                                      t.world_1.observation()] for t in tasks])}
        if c.goal_tasks:
            summary["goal_pairs"] = {name: len(group) for name, group in goal_splits.items()}
            summary["data_hash"] = sha([(t.task_id, S.signature(t)) for t in tasks])
        self.state["data_summary"] = summary
        self._save_json("data.json", summary)
        self.log(f"data: {summary['splits']}  types={summary['by_type']}  "
                 f"positions={summary['by_position']}")
        self._mark("data")
        return summary

    def baseline(self) -> dict[str, Any]:
        self._need("data")
        for split in ("train", "val"):
            recs = self.evaluate("baseline", split)
            self.state.setdefault("records", {}).setdefault(split, {})["baseline"] = recs
            s = self.summarize(recs)
            self.state["summaries"][split]["baseline"] = s
            self.log(f"baseline/{split}: success={s['success']:.3f}  "
                     f"sens={s['sensitivity']:.3f}  spec={s['specificity']:.3f}  "
                     f"unparsed={s['unparsed']}")
        self._mark("baseline")
        return dict(self.state["summaries"]["val"])

    def _layers_for_probe(self) -> list[int]:
        c = self.cfg.probe
        layers = auto_layers(self.backend.n_layers, c.n_auto_layers) if c.layers == "auto" else list(c.layers)
        if self.cfg.steer.layers != "auto":
            layers = sorted(set(layers) | set(self.cfg.steer.layers))
        return layers

    def _acts(self, prompts: list[Prompt], layers: list[int], windows: list[str]) -> list[dict]:
        _, acache = self._caches()
        need = [ActivationCache.key(L, w) for L in layers for w in windows]
        out = []
        for p in _progress(prompts, "activations", len(prompts),
                           disable=not self.verbose or len(prompts) < 4):
            got = acache.load(p.key)
            if not all(k in got for k in need):
                rec = self.backend.record(p, layers, windows)
                acache.save(p.key, {ActivationCache.key(L, w): v for (L, w), v in rec.items()})
                got = acache.load(p.key)
            out.append(got)
        return out

    def probe(self) -> list[dict[str, Any]]:
        self._need("data")
        layers = self._layers_for_probe()
        windows = sorted(set(self.cfg.probe.windows) | set(self.cfg.steer.windows))
        ch = self._tasks("train", M.TARGET_TYPES)
        inv = self._tasks("train", M.GUARD_TYPES)
        ch_p = [(t, b, self._prompt(t, b)) for t in ch for b in (0, 1)]
        inv_p = [(t, b, self._prompt(t, b)) for t in inv for b in (0, 1)]
        ch_a = self._acts([p for *_, p in ch_p], layers, windows)
        inv_a = self._acts([p for *_, p in inv_p], layers, windows)
        rows = []
        for L in layers:
            for w in self.cfg.probe.windows:
                k = ActivationCache.key(L, w)
                try:
                    r = P.run_probe(
                        [a[k] for a in ch_a], [b for _, b, _ in ch_p], [t.task_id for t, _, _ in ch_p],
                        L, w, seed=self.cfg.data.seed,
                        invariant_activations=[a[k] for a in inv_a] or None,
                        invariant_labels=[b for _, b, _ in inv_p] or None,
                        invariant_task_ids=[t.task_id for t, _, _ in inv_p] or None,
                        invariant_states=[S.semantic_state(t.branch(b)) for t, b, _ in inv_p] or None)
                except ValueError as e:
                    self.log(f"probe L{L}/{w}: skipped ({e})")
                    continue
                rows.append({"layer": L, "window": w, "accuracy": r.accuracy, "auroc": r.auroc,
                             "majority": r.majority_baseline, "permuted_accuracy": r.permuted_accuracy,
                             "shortcut_auroc": r.shortcut_auroc,
                             "invariant_transfer": r.invariant_transfer, "beats_baseline": r.beats_baseline,
                             "suspected_shortcut": r.suspected_shortcut, "n": r.n})
        self.state["probe_rows"] = rows
        self.state["probe_layers"], self.state["probe_windows"] = layers, windows
        import pandas as pd

        pd.DataFrame(rows).to_csv(self.dir / "probe.csv", index=False)
        v = G.h1(rows)
        self.log(f"probe: {len(rows)} (layer, window); H1 {v.label}: {v.reason}")
        self._mark("probe")
        return rows

    def _steer_layers(self) -> list[int]:
        c = self.cfg.steer
        if c.layers != "auto":
            return list(c.layers)
        rows = self.state.get("probe_rows") or []
        if not rows:
            return auto_layers(self.backend.n_layers, c.top_k_layers)
        best: dict[int, float] = {}
        for r in rows:
            best[r["layer"]] = max(best.get(r["layer"], 0.0), r["auroc"])
        return sorted(sorted(best, key=best.get, reverse=True)[: c.top_k_layers])

    def _supervised_tasks(self) -> list[S.PairedTask]:
        return [t for t in self._tasks("train") if t.pair_type in M.TARGET_TYPES or t.other_request is not None]

    def _train_ok(self, kinds=M.TARGET_TYPES) -> dict[tuple[str, int], bool]:
        """Верно ли база решила каждую ветку train (trial 0) — метка для CAA, гейта, TACT."""
        recs = self.state["records"]["train"]["baseline"]
        return {(r["task_id"], r["branch"]): r["ok"] for r in recs
                if r["trial"] == 0 and (r["pair_type"] in kinds or
                    (kinds == M.TARGET_TYPES and r.get("pair_axis") == "goal"))}

    def vectors(self) -> list[dict[str, Any]]:
        """CAA только на train и только на меняющих парах: решения базы, где агент
        опирался на ответ (верно) vs где нет (неверно). Ветка как метка НЕ используется —
        иначе вмешательство знало бы правильный ответ."""
        self._need("data", "baseline")
        ok = self._train_ok()
        tasks = {t.task_id: t for t in self._supervised_tasks()}
        prompts = [(k, self._prompt(tasks[k[0]], k[1])) for k in sorted(ok)]
        layers, windows = self._steer_layers(), list(self.cfg.steer.windows)
        acts = self._acts([p for _, p in prompts], layers, windows)
        n_ok = sum(ok[k] for k, _ in prompts)
        n_bad = len(prompts) - n_ok
        info = {"n_correct": n_ok, "n_incorrect": n_bad, "layers": layers, "windows": windows,
                "vectors": []}
        mn = self.cfg.steer.min_class_examples
        if n_ok < mn or n_bad < mn:
            info["reason"] = (f"мало материала для контраста: верных {n_ok}, неверных {n_bad} "
                              f"(нужно ≥ {mn} каждого) на train")
            self.log(f"vectors: {info['reason']}")
        else:
            vdir = self.dir / "vectors"
            vdir.mkdir(exist_ok=True)
            for L in layers:
                for w in windows:
                    k = ActivationCache.key(L, w)
                    good = [a[k] for (key, _), a in zip(prompts, acts) if ok[key]]
                    bad = [a[k] for (key, _), a in zip(prompts, acts) if not ok[key]]
                    v = ST.contrastive_vector(good, bad, L, w, {
                        "run_id": self.run_id, "split": "train", "contrast": "baseline correct vs incorrect",
                        "model": self.backend.model_key})
                    vid = sha(v.vector.tobytes(), 12)
                    self.vectors_by_id[vid] = v
                    v.save(str(vdir / f"L{L}_{w}_{vid}.npz"))
                    info["vectors"].append({"layer": L, "window": w, "vector_id": vid,
                                            "norm": v.norm})
            self.log(f"vectors: {len(info['vectors'])} (CAA на {n_ok} верных / {n_bad} неверных)")
        self.state["vectors"] = info
        self._save_json("vectors.json", info)
        self._mark("vectors")
        return info["vectors"]

    def _row(self, s: dict, bs: dict, **params: Any) -> dict[str, Any]:
        return {**params, "success": s["success"], "base_success": bs["success"],
                "sensitivity": s["sensitivity"], "specificity": s["specificity"],
                "spec_drop": bs["specificity"] - s["specificity"],
                "diff": s["paired"]["mean_diff"], "ci_low": s["paired"]["ci_low"],
                "ci_high": s["paired"]["ci_high"], "fixed": s["fixed"], "broken": s["broken"]}

    def sweep(self) -> list[dict[str, Any]]:
        """Подбор (слой, окно, alpha) — ТОЛЬКО на validation."""
        self._need("data", "baseline", "vectors")
        base = self.state["records"]["val"]["baseline"]
        bs = self.state["summaries"]["val"]["baseline"]
        rows, all_recs = [], []
        vecs = self.state["vectors"]["vectors"]
        for v in vecs:
            for a in self.cfg.steer.alphas:
                spec = SteerSpec(v["layer"], v["window"], float(a), v["vector_id"],
                                 self.cfg.steer.normalize)
                recs = self.evaluate("steering", "val", steer=spec, write=False,
                                     tag=f"L{v['layer']}/{v['window']}/a{a}")
                all_recs += [{**r, "layer": v["layer"], "window": v["window"], "alpha": a}
                             for r in recs]
                rows.append(self._row(self.summarize(recs, base), bs, layer=v["layer"],
                                      window=v["window"], alpha=float(a), vector_id=v["vector_id"]))
        write_jsonl(self.dir / "decisions" / "val__sweep.jsonl", all_recs)
        import pandas as pd

        pd.DataFrame(rows).to_csv(self.dir / "sweep.csv", index=False)
        tol = self.cfg.steer.max_specificity_drop
        sel: dict[str, Any] = {"row": _select(rows, tol), "tolerance": tol}
        if not rows:
            sel["reason"] = self.state["vectors"].get("reason", "нет векторов для подбора")
        elif sel["row"] is None:
            sel["reason"] = f"все конфигурации роняют специфичность больше чем на {tol}"
        self.state["sweep_rows"], self.state["selection"] = rows, sel
        self._save_json("selection.json", sel)
        if sel["row"]:
            r = sel["row"]
            self.log(f"sweep: {len(rows)} конфигураций; выбрано L{r['layer']}/{r['window']}/α={r['alpha']}: "
                     f"успех {r['base_success']:.3f} → {r['success']:.3f}, Δспециф. {-r['spec_drop']:+.3f}")
        else:
            self.log(f"sweep: ничего не выбрано — {sel.get('reason')}")
        self._mark("sweep")
        return rows

    # --- fit: обучаемые конкуренты ------------------------------------------
    def _steer_spec(self) -> SteerSpec | None:
        r = (self.state.get("selection") or {}).get("row")
        if r is None:
            return None
        return SteerSpec(r["layer"], r["window"], r["alpha"], r["vector_id"], self.cfg.steer.normalize)

    def _fit_steering_gated(self) -> dict[str, Any]:
        """Гейт по активациям окна: учится на train предсказывать ошибку базы,
        порог (и вектор, alpha) — на val. Данные — те же train-пары."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        vecs = self.state["vectors"]["vectors"]
        res: dict[str, Any] = {"rows": [], "row": None}
        if not vecs:
            res["reason"] = "нет векторов steering — гейту нечего включать"
            return res
        ok = self._train_ok(M.MAIN_TYPES)
        tasks = {t.task_id: t for t in self._tasks("train", M.MAIN_TYPES)}
        keys = sorted(ok)
        y = np.array([0 if ok[k] else 1 for k in keys])
        mn = self.cfg.steer.min_class_examples
        if y.sum() < mn or (len(y) - y.sum()) < mn:
            res["reason"] = f"мало ошибок/верных решений базы на train для гейта: {int(y.sum())}/{len(y)}"
            return res
        prompts = [self._prompt(tasks[t], b) for t, b in keys]
        base = self.state["records"]["val"]["baseline"]
        bs = self.state["summaries"]["val"]["baseline"]
        gdir = self.dir / "gates"
        gdir.mkdir(exist_ok=True)
        for v in vecs:
            L, w = v["layer"], v["window"]
            X = np.stack([a[ActivationCache.key(L, w)] for a in self._acts(prompts, [L], [w])])
            sc = StandardScaler().fit(X)
            clf = LogisticRegression(C=self.cfg.gate.C, max_iter=2000,
                                     random_state=self.cfg.data.seed).fit(sc.transform(X), y)
            g = {"layer": L, "window": w, "mean": sc.mean_, "scale": sc.scale_,
                 "coef": clf.coef_[0], "intercept": float(clf.intercept_[0])}
            gid = sha(np.concatenate([g["mean"], g["scale"], g["coef"], [g["intercept"]]]).tobytes(), 12)
            self.gates_by_id[gid] = g
            np.savez(gdir / f"gate_{gid}.npz", **{k: np.asarray(x) for k, x in g.items()})
            for a in self.cfg.steer.alphas:
                st = SteerSpec(L, w, float(a), v["vector_id"], self.cfg.steer.normalize)
                for tau in self.cfg.gate.thresholds:
                    gs = GateSpec(st, gid, float(tau))
                    recs = self.evaluate("steering_gated", "val", write=False, gate=gs,
                                         tag=f"gated L{L}/{w}/a{a}/t{tau}")
                    s = self.summarize(recs, base)
                    res["rows"].append(self._row(s, bs, layer=L, window=w, alpha=float(a),
                                                 threshold=float(tau), vector_id=v["vector_id"],
                                                 gate_id=gid, gate_on_rate=s.get("gate_on_rate")))
        res["row"] = _select(res["rows"], self.cfg.steer.max_specificity_drop)
        if res["row"] is None:
            res["reason"] = "все конфигурации гейта роняют специфичность сверх допуска"
        return res

    def _gate_spec(self, row: dict) -> GateSpec:
        return GateSpec(SteerSpec(row["layer"], row["window"], row["alpha"], row["vector_id"],
                                  self.cfg.steer.normalize), row["gate_id"], row["threshold"])

    def _fit_tact(self) -> dict[str, Any]:
        """Адаптация TACT: ось «верно -> сбой» по train в точке действия на каждом слое,
        top-K слоёв по AUC на val, сила lam — на val (k фиксирован, как в статье)."""
        from sklearn.metrics import roc_auc_score

        c = self.cfg.tact
        res: dict[str, Any] = {"rows": [], "row": None}
        layers = list(range(self.backend.n_layers))
        ok_ch = self._train_ok(M.TARGET_TYPES)
        ok_all = self._train_ok(M.MAIN_TYPES)
        n_fail = sum(not v for v in ok_ch.values())
        n_ok = sum(ok_ch.values())
        mn = self.cfg.steer.min_class_examples
        if n_fail < mn or n_ok < mn:
            res["reason"] = f"мало материала для оси: сбоев {n_fail}, верных {n_ok} на меняющих парах train"
            return res
        tasks = {t.task_id: t for t in self._tasks("train", M.MAIN_TYPES)}
        keys = sorted(ok_all)
        acts = dict(zip(keys, self._acts([self._prompt(tasks[t], b) for t, b in keys], layers, [c.window])))
        val_tasks = self._tasks("val", M.MAIN_TYPES)
        vkeys = [(t, b) for t in val_tasks for b in (0, 1)]
        vacts = self._acts([self._prompt(t, b) for t, b in vkeys], layers, [c.window])
        vbad = {(r["task_id"], r["branch"]): not r["ok"]
                for r in self.state["records"]["val"]["baseline"] if r["trial"] == 0}
        vy = np.array([int(vbad[(t.task_id, b)]) for t, b in vkeys])
        axes, aucs, infos = [], {}, {}
        for L in layers:
            k = ActivationCache.key(L, c.window)
            fail = [acts[x][k] for x in keys if x in ok_ch and not ok_ch[x]]
            good = [acts[x][k] for x in keys if x in ok_ch and ok_ch[x]]
            cal = [acts[x][k] for x in keys if ok_all[x]]
            ax, info = ST.drift_axis(fail, good, [x[0] for x in keys if x in ok_ch and not ok_ch[x]],
                                     [x[0] for x in keys if x in ok_ch and ok_ch[x]], L, cal)
            axes.append(ax)
            infos[L] = info
            score = np.array([(a[k] - ax.mu) @ ax.unit for a in vacts])
            aucs[L] = float(roc_auc_score(vy, score)) if 0 < vy.sum() < len(vy) else 0.5
        n_top = max(c.min_layers, int(round(c.layer_frac * len(layers))))
        top = tuple(sorted(sorted(aucs, key=aucs.get, reverse=True)[:n_top]))
        aid = sha(b"".join(a.unit.tobytes() + a.mu.tobytes() for a in axes), 12)
        self.axes_by_id[aid] = axes
        tdir = self.dir / "tact"
        tdir.mkdir(exist_ok=True)
        np.savez(tdir / f"axes_{aid}.npz", units=np.stack([a.unit for a in axes]),
                 mus=np.stack([a.mu for a in axes]), sigmas=np.array([a.sigma for a in axes]))
        res.update(axes_id=aid, layers=list(top), layer_auc=aucs, axis_mode=infos[top[0]]["mode"],
                   n_problems=infos[top[0]]["n_problems"])
        if vy.sum() in (0, len(vy)):
            res["note"] = "на val нет одного из классов — AUC слоёв не информативен (0.5)"
        base = self.state["records"]["val"]["baseline"]
        bs = self.state["summaries"]["val"]["baseline"]
        for lam in c.lambdas:
            spec = TactSpec(aid, top, c.window, c.k, float(lam))
            recs = self.evaluate("tact", "val", write=False, tact=spec, tag=f"tact lam{lam}")
            res["rows"].append(self._row(self.summarize(recs, base), bs, lam=float(lam), k=c.k,
                                         layers=list(top), axes_id=aid))
        res["row"] = _select(res["rows"], self.cfg.steer.max_specificity_drop, prefer="lam")
        if res["row"] is None:
            res["reason"] = "все lam роняют специфичность сверх допуска"
        return res

    def _tact_spec(self, row: dict) -> TactSpec:
        return TactSpec(row["axes_id"], tuple(row["layers"]), self.cfg.tact.window, row["k"], row["lam"])

    def _fit_lora(self) -> dict[str, Any]:
        """LoRA/SFT на тех же данных, что и вектор: меняющие пары train, обе ветки,
        цель — верный вызов. lr и эпохи — на val тем же правилом выбора."""
        c = self.cfg.lora
        res: dict[str, Any] = {"rows": [], "row": None}
        _, examples = self._sft_examples()
        if not examples:
            res["reason"] = "нет меняющих пар в train"
            return res
        data_id = sha(examples, 12)
        base = self.state["records"]["val"]["baseline"]
        bs = self.state["summaries"]["val"]["baseline"]
        lcfg = {k: getattr(c, k) for k in ("rank", "lora_alpha", "dropout", "target_modules",
                                           "grad_accum", "train_dtype", "seed")}
        for entry in c.grid:
            aid = sha([self.backend.model_key, data_id, lcfg, entry], 12)
            path = self.store.cache_dir(self.backend.model_key) / "lora" / aid
            info_path = path / "train_info.json"
            if info_path.exists():
                info = json.loads(info_path.read_text())
            else:
                self.log(f"lora: обучение {entry} на {len(examples)} примерах …")
                info = self.backend.train_adapter(examples, c, float(entry["lr"]), int(entry["epochs"]),
                                                  str(path))
                info_path.write_text(json.dumps(info, indent=2))
                self.log(f"lora: {aid} готов за {info['train_seconds']} с, loss по эпохам "
                         f"{info['epoch_losses']}")
            spec = AdapterSpec(aid, str(path))
            recs = self.evaluate("lora", "val", write=False, adapter=spec, tag=f"lora {aid}")
            res["rows"].append(self._row(self.summarize(recs, base), bs, lr=float(entry["lr"]),
                                         epochs=int(entry["epochs"]), adapter_id=aid, path=str(path),
                                         train_seconds=info["train_seconds"],
                                         n_examples=info["n_examples"], n_trainable=info["n_trainable"]))
        res["row"] = _select(res["rows"], self.cfg.steer.max_specificity_drop, prefer="lr")
        res["data_id"] = data_id
        if res["row"] is None:
            res["reason"] = "все конфигурации LoRA роняют специфичность сверх допуска"
        return res

    def _sft_examples(self) -> tuple[list[tuple[str, int]], list[tuple[list[int], list[int]]]]:
        """Данные LoRA и методов в полной форме: меняющие пары train, обе ветки; вход — ровно промпт
        оценки, цель — верный вызов в формате шаблона. Ключи (task_id, ветка) — в том же порядке."""
        keys, examples = [], []
        for t in self._supervised_tasks():
            for b in (0, 1):
                gold = sorted(t.branch(b).allowed_actions)[0]
                examples.append(self.backend.sft_example(self._prompt(t, b), gold, self._call_args(t, b, gold)))
                keys.append((t.task_id, b))
        return keys, examples

    @staticmethod
    def _call_args(t: S.PairedTask, b: int, action: str) -> dict[str, Any]:
        return S.g1_arguments(t, b) if t.pair_type == "global" else E.Env(t, b).canonical_arguments(action)

    # --- вмешательства в точке вызова (interventions.py) --------------------
    def _act_layers(self, fracs: list[float] | None = None) -> list[int]:
        c = self.cfg.act
        if c.layers != "auto" and fracs is None:
            return list(c.layers)
        n = self.backend.n_layers
        return sorted({min(n - 1, max(0, int(round(f * n)))) for f in (fracs or c.layer_fracs)})

    def _call_point_acts(self, prompts: list[Prompt], layers: list[int],
                         adapter: ResolvedAdapter | None = None) -> list[dict[int, np.ndarray]]:
        """Состояния в точке вызова (кэш: ключ L{слой}|call_point[@адаптер])."""
        _, acache = self._caches()
        tag = "call_point" + (f"@{adapter.adapter_id}" if adapter else "")
        out = []
        for p in _progress(prompts, f"acts {tag}", len(prompts), disable=not self.verbose or len(prompts) < 4):
            got = acache.load(p.key)
            keys = {L: f"L{L}|{tag}" for L in layers}
            if not all(k in got for k in keys.values()):
                rec = self.backend.record_call_point(p, layers, adapter)
                acache.save(p.key, {keys[L]: v for L, v in rec.items()})
                got = acache.load(p.key)
            out.append({L: got[keys[L]] for L in layers})
        return out

    def _train_changing(self) -> tuple[list[S.PairedTask], list[tuple[str, int]]]:
        """Те же данные, что у вектора и LoRA: целевые пары train (меняющие / global), обе ветки."""
        tasks = self._supervised_tasks()
        return tasks, [(t.task_id, b) for t in tasks for b in (0, 1)]

    def _fit_affine_grid(self, name: str, maps: dict[tuple, Any], alphas: list[float],
                         extra: dict[tuple, dict] | None = None, kind: str | None = None) -> dict[str, Any]:
        """Оценка аффинных карт ((слой, ранг, …) → AffineMap) на val по сетке alpha, выбор общим правилом.
        act.select="val+loto" и цель без учителя-LoRA (kind) — ещё и на отложенном типе требований."""
        base = self.state["records"]["val"]["baseline"]
        bs = self.state["summaries"]["val"]["baseline"]
        loto = self.cfg.act.select == "val+loto" and kind in ("contrast", "prompt", "mix")
        res: dict[str, Any] = {"rows": [], "row": None, "select": "val+loto" if loto else "val"}
        for key, am in maps.items():
            L, r = key[0], key[1]
            aid = self._register_affine(am)
            for a in alphas:
                spec = AffineSpec(aid, L, float(a))
                recs = self.evaluate(name, "val", write=False, affine=spec, tag=f"{name} L{L}/r{r}/a{a}")
                row = self._row(self.summarize(recs, base), bs, layer=L, rank=r, alpha=float(a),
                                affine_id=aid, **(extra or {}).get(key, {}),
                                train_r2=am.info.get("train_r2"))
                if loto:
                    ls = self._loto_summary(name, kind, L, r, float(a))
                    row.update(loto_success=ls["success"], loto_sensitivity=ls["sensitivity"],
                               loto_specificity=ls["specificity"], loto_fixed=ls["fixed"],
                               loto_broken=ls["broken"], score=(row["success"] + ls["success"]) / 2)
                res["rows"].append(row)
        tol = self.cfg.steer.max_specificity_drop
        res["row_val"] = _select(res["rows"], tol)
        res["row"] = _select(res["rows"], tol, key="score") if loto else res["row_val"]
        if res["row"] is None:
            res["reason"] = "все конфигурации роняют специфичность сверх допуска"
        self._save_affines(name, {r["affine_id"] for r in res["rows"]})
        return res

    def _register_affine(self, am: Any) -> str:
        parts = [am.U.ravel(), am.P.ravel(), am.a0]
        if am.gate_w is not None:                       # без гейта id прежний (кэш решений не меняется)
            parts += [am.gate_w, np.array([am.gate_b], np.float32)]
        if am.hard_gate:
            parts.append(np.array([1.0], np.float32))
        aid = sha(np.concatenate(parts).tobytes(), 12)
        self.affines_by_id[aid] = am
        return aid

    def _save_affines(self, name: str, ids: set[str]) -> None:
        adir = self.dir / "affine"
        adir.mkdir(exist_ok=True)
        for aid in ids:
            np.savez_compressed(adir / f"{name}_{aid}.npz", **_affine_arrays(self.affines_by_id[aid]))

    def _seconds_per_prompt(self, tag: str, fn: Any, prompts: list[Prompt], k: int = 4) -> float:
        """Цена без кэша (кэш активаций её прячет): среднее время fn на первых k промптах.
        Замер хранится в кэше активаций первого промпта под ключом sec|tag — повтор его не гоняет."""
        _, acache = self._caches()
        key = f"sec|{tag}"
        got = acache.load(prompts[0].key)
        if key in got:
            return float(got[key][0])
        t0 = time.perf_counter()
        for p in prompts[:k]:
            fn(p)
        per = (time.perf_counter() - t0) / max(1, min(k, len(prompts)))
        acache.save(prompts[0].key, {key: np.array([per])})
        return per

    def _teacher(self) -> tuple[str, Any]:
        """(тег кэша, промпт базы → промпт учителя) для cfg.act.teacher: двухшаговый вариант
        (explicit_state, restate) или одношаговый метод-промпт (policy_prompt — правило g1 в system)."""
        dc, teacher = self.cfg.decision, self.cfg.act.teacher
        if teacher == "facts":
            if self.cfg.data.generator != "v3" or self.cfg.data.goal_tasks:
                raise ValueError("facts requires standard v3 training tasks")
            train = {t.task_id: t for t in self._supervised_tasks()}

            def with_facts(p: Prompt) -> Prompt:
                t, b = train[p.meta["task_id"]], p.meta["branch"]
                msgs = t.prompt(b)
                msgs[-1]["content"] += "\n" + S.training_facts(t, b)
                return self._prompt_msgs(msgs, t.essential_field(b), {**p.meta, "variant": "facts"})

            return f"call_point@facts-v1:{sha([dc.mode, dc.temperature], 8)}", with_facts
        if teacher in TWO_STEP:
            ask, go, n_ask = TWO_STEP[teacher]
            return (f"call_point@prompt:{sha([ask, go, n_ask, dc.mode, dc.temperature], 8)}",
                    lambda p: self.backend.two_step_prompt(p, ask, go, n_ask))
        spec = get_method(teacher)
        if spec.variant in ("baseline", *TWO_STEP) or spec.fitted or spec.steer or spec.adapter:
            raise ValueError(f"учитель {teacher!r}: нужен двухшаговый вариант или одношаговый метод-промпт")
        by = {t.task_id: t for t in self.state["tasks"]}
        fp = MethodRun(spec, strong_prompt=self.cfg.eval.strong_prompt).fingerprint()
        return (f"call_point@{spec.variant}:{sha([fp, dc.mode, dc.temperature], 8)}",
                lambda p: self._prompt(by[p.meta["task_id"]], p.meta["branch"], spec.variant))

    def _teacher_call_point(self, prompts: list[Prompt],
                            layers: list[int]) -> tuple[list[dict[int, np.ndarray]], list[str]]:
        """Учитель-промпт cfg.act.teacher на тех же промптах (жадно).
        Кэш по ключу промпта базы: состояния учителя в точке вызова и его действие."""
        _, acache = self._caches()
        dc = self.cfg.decision
        tag, make = self._teacher()
        acts, actions = [], []
        for p in _progress(prompts, f"teacher {self.cfg.act.teacher}", len(prompts),
                           disable=not self.verbose or len(prompts) < 4):
            got = acache.load(p.key)
            keys = {L: f"L{L}|{tag}" for L in layers}
            ak = f"action|{tag}"
            if not (ak in got and all(k in got for k in keys.values())):
                tp = make(p)
                rec = self.backend.record_call_point(tp, layers)
                d = self.backend.decide(tp, dc.mode, None, dc.temperature, 0)
                acache.save(p.key, {**{keys[L]: v for L, v in rec.items()},
                                    ak: np.array([S.ACTIONS.index(d.action)])})
                got = acache.load(p.key)
            acts.append({L: got[keys[L]] for L in layers})
            actions.append(S.ACTIONS[int(got[ak][0])])
        return acts, actions

    def _linmap_targets(self, kind: str) -> dict[str, Any]:
        """Цели подгонки в закрытой форме на одних и тех же промптах train (меняющие пары):
        lora — Δh LoRA; contrast — центроид верных состояний базы (без учителя);
        prompt — Δh учителя-промпта там, где он решил верно. {"reason"} — цели нет."""
        from . import interventions as IV

        if kind in self._targets:
            return self._targets[kind]
        tasks, keys = self._train_changing()
        by = {t.task_id: t for t in tasks}
        prompts = [self._prompt(by[t], b) for t, b in keys]
        layers = self._act_layers()
        H = {L: np.stack([x[L] for x in self._call_point_acts(prompts, layers)]) for L in layers}
        out: dict[str, Any] = {"layers": layers, "H": H, "n_examples": len(prompts)}
        lk = ",".join(map(str, layers))
        per = self._seconds_per_prompt(f"call_point:{lk}", lambda p: self.backend.record_call_point(p, layers),
                                       prompts)
        tper = 0.0                                   # учитель (LoRA или промпт) — отдельно от состояний базы
        if kind == "lora":
            specs = self._specs_for("lora")
            if specs is None:
                return {"reason": "LoRA не выбрана — нет учителя"}
            ad = ResolvedAdapter(specs["adapter"].adapter_id, specs["adapter"].path)
            hl = self._call_point_acts(prompts, layers, ad)
            out["D"] = {L: np.stack([x[L] for x in hl]) - H[L] for L in layers}
            out["teacher"] = specs["adapter"].adapter_id
            tper = self._seconds_per_prompt(f"call_point@{ad.adapter_id}:{lk}",
                                            lambda p: self.backend.record_call_point(p, layers, ad), prompts)
        elif kind == "contrast":
            ok = self._train_ok(M.TARGET_TYPES)
            correct = [ok[k] for k in keys]
            if all(correct) or not any(correct):
                return {"reason": "нужны и верные, и неверные решения базы на train"}
            gold = [sorted(by[t].branch(b).allowed_actions)[0] for t, b in keys]
            out["D"] = {L: IV.contrast_targets(H[L], correct, gold) for L in layers}
            out["base_ok"] = correct
        elif kind == "prompt":
            ht, actions = self._teacher_call_point(prompts, layers)
            t_ok = [S.score_action(a, by[t].branch(b)) for a, (t, b) in zip(actions, keys)]
            b_ok = self._train_ok(M.TARGET_TYPES)
            out["D"] = {L: IV.teacher_targets(H[L], np.stack([x[L] for x in ht]), t_ok) for L in layers}
            out.update(teacher=self.cfg.act.teacher, teacher_ok=t_ok, teacher_train_success=float(np.mean(t_ok)),
                       base_train_success=float(np.mean([b_ok[k] for k in keys])))
            _, make = self._teacher()

            def teach(p: Prompt) -> None:
                tp = make(p)
                self.backend.record_call_point(tp, layers)
                self.backend.decide(tp, self.cfg.decision.mode, None, self.cfg.decision.temperature, 0)

            tper = self._seconds_per_prompt(f"teacher:{self.cfg.act.teacher}:{lk}", teach, prompts)
            self.log(f"учитель {self.cfg.act.teacher} на train: успех {out['teacher_train_success']:.3f} "
                     f"(база {out['base_train_success']:.3f})")
        elif kind == "mix":
            tp, tc = self._linmap_targets("prompt"), self._linmap_targets("contrast")
            for t in (tp, tc):
                if "reason" in t:
                    return t
            out["D"] = {L: IV.mix_targets(tp["D"][L], tc["D"][L], tp["teacher_ok"]) for L in layers}
            out.update({k: tp[k] for k in ("teacher", "teacher_train_success", "base_train_success")})
            out["acts_seconds"], out["teacher_seconds"] = tp["acts_seconds"], tp["teacher_seconds"]  # те же
            self._targets[kind] = out
            return out
        else:
            raise KeyError(kind)
        out["acts_seconds"] = round(per * len(prompts), 1)
        out["teacher_seconds"] = round(tper * len(prompts), 1)
        self._targets[kind] = out
        return out

    def _fold_targets(self, kind: str, exclude: str) -> dict[str, Any]:
        """Цели без задач типа exclude (отбор с отложенным типом): та же подгонка на остальных
        типах train. Учитель-LoRA обучен и на отложенном типе — для linmap_lora неприменимо."""
        from . import interventions as IV

        key = f"{kind}|-{exclude}"
        if key in self._targets:
            return self._targets[key]
        if kind not in ("contrast", "prompt", "mix"):
            return {"reason": f"цель {kind!r}: учитель видел отложенный тип требований"}
        full = self._linmap_targets(kind)
        if "reason" in full:
            return full
        tasks, keys = self._train_changing()
        by = {t.task_id: t for t in tasks}
        keep = np.array([S.requirement_kind(by[t]) != exclude for t, _ in keys])
        layers = full["layers"]
        H = {L: full["H"][L][keep] for L in layers}
        if kind == "contrast":
            ok = np.asarray(full["base_ok"], dtype=bool)[keep]
            gold = np.array([sorted(by[t].branch(b).allowed_actions)[0] for t, b in keys])[keep]
            if ok.all() or not ok.any():
                return {"reason": "в фолде нет и верных, и неверных решений базы"}
            D = {L: IV.contrast_targets(H[L], ok, gold) for L in layers}
        elif kind == "prompt":
            D = {L: full["D"][L][keep] for L in layers}
        else:
            tp, tc = self._linmap_targets("prompt"), self._fold_targets("contrast", exclude)
            if "reason" in tc:
                return tc
            t_ok = np.asarray(tp["teacher_ok"], dtype=bool)[keep]
            D = {L: IV.mix_targets(tp["D"][L][keep], tc["D"][L], t_ok) for L in layers}
        out = {"layers": layers, "H": H, "D": D, "n_examples": int(keep.sum()), "exclude": exclude}
        self._targets[key] = out
        return out

    def _loto_split(self, kind: str) -> tuple[str, list[dict]]:
        """Псевдосплит loto:<тип> — задачи train этого типа требований (меняющие и инвариантные)
        и решения базы на них (из кэша train)."""
        split = f"loto:{kind}"
        if split not in self.state["splits"]:
            self.state["splits"][split] = [t for t in self.state["splits"]["train"]
                                           if S.requirement_kind(t) == kind
                                           and t.pair_type in M.MAIN_TYPES]
        recs = self.state.setdefault("records", {}).setdefault(split, {})
        if "baseline" not in recs:
            recs["baseline"] = (self.evaluate("baseline", split, write=False)
                                if self.state["splits"][split] else [])
        return split, recs["baseline"]

    def _loto_summary(self, name: str, kind: str, L: int, r: int, alpha: float) -> dict[str, Any]:
        """Успех на отложенных типах: для каждого типа из act.loto_kinds карта подгоняется без его
        задач и оценивается на них; решения всех типов сводятся в одну сводку."""
        c = self.cfg.act
        recs: list[dict] = []
        base: list[dict] = []
        for k in c.loto_kinds:
            split, b = self._loto_split(k)
            if not b:
                continue
            t = self._fold_targets(kind, k)
            if "reason" in t:
                raise ValueError(f"LOTO {name}/{k}: {t['reason']}")
            mk = (_map_family(name), kind, k, L, r)
            if mk not in self._loto_maps:
                self._loto_maps[mk] = self._register_affine(self._fit_map(name, kind, t["H"][L], t["D"][L], r))
            recs += self.evaluate(name, split, write=False, affine=AffineSpec(self._loto_maps[mk], L, alpha),
                                  tag=f"{name} loto:{k} L{L}/r{r}/a{alpha}")
            base += b
        if not recs:
            raise ValueError("LOTO: в train нет задач ни одного типа из act.loto_kinds")
        return self.summarize(recs, base)

    def _fit_map(self, name: str, kind: str, H: np.ndarray, D: np.ndarray, r: int) -> Any:
        """Карта метода по целям (H, D) одного слоя: linmap* — fit_affine (ранг r); linact* — Linear-AcT
        (диагональ; цель — распределение верных состояний / состояний учителя); psr — PSR (гейт, ранг 1)."""
        from . import interventions as IV

        c, seed = self.cfg.act, self.cfg.data.seed
        fam = _map_family(name)
        if fam == "linact":
            return IV.fit_linear_act(H, IV.act_target_states(H, D, kind))
        if fam == "psr":
            return IV.fit_psr(H, D, c.psr_steps, c.psr_lr, seed)
        return IV.fit_affine(H, D, r, c.n_pcs, c.ridge, seed)

    def _fit_linmap_family(self, name: str, kind: str) -> dict[str, Any]:
        """Один слой: карта по целям для каждого (слой, ранг), сила — по сетке на val. Ранг у linmap* —
        из act.ranks; у Linear-AcT 0 (диагональная карта), у PSR 1 (одно направление с гейтом)."""
        t = self._linmap_targets(kind)
        if "reason" in t:
            return {"rows": [], "row": None, "reason": t["reason"]}
        c = self.cfg.act
        fam = _map_family(name)
        ranks = {"linact": [0], "psr": [1]}.get(fam, c.ranks)
        alphas = {"linact": c.act_alphas, "psr": c.psr_alphas}.get(fam, c.alphas)
        maps, t0 = {}, time.perf_counter()
        for L in t["layers"]:
            for r in ranks:
                maps[(L, r)] = self._fit_map(name, kind, t["H"][L], t["D"][L], r)
        cost = {"acts_seconds": t["acts_seconds"], "teacher_seconds": t.get("teacher_seconds", 0.0),
                "fit_seconds": round(time.perf_counter() - t0, 1), "n_examples": t["n_examples"]}
        res = self._fit_affine_grid(name, maps, alphas, kind=kind)
        res["cost"] = cost
        res.update({k: t[k] for k in ("teacher", "teacher_train_success", "base_train_success") if k in t})
        return res

    def _fit_linmap_lora(self) -> dict[str, Any]:
        """Учитель — LoRA: цель Δh = h_LoRA − h_база."""
        return self._fit_linmap_family("linmap_lora", "lora")

    def _fit_linmap(self) -> dict[str, Any]:
        """Без учителя: цель — центроид верных состояний базы с тем же правильным действием."""
        return self._fit_linmap_family("linmap", "contrast")

    def _fit_linmap_prompt(self) -> dict[str, Any]:
        """Учитель — та же модель с двухшаговым промптом (cfg.act.teacher), без градиента."""
        return self._fit_linmap_family("linmap_prompt", "prompt")

    def _fit_linmap_mix(self) -> dict[str, Any]:
        """Цель учителя-промпта, где он прав; иначе центроид верных состояний базы."""
        return self._fit_linmap_family("linmap_mix", "mix")

    def _fit_linact(self) -> dict[str, Any]:
        """Linear-AcT: перенос распределения состояний базы в распределение её верных состояний."""
        return self._fit_linmap_family("linact", "contrast")

    def _fit_linact_prompt(self) -> dict[str, Any]:
        """Linear-AcT: перенос в распределение состояний учителя-промпта там, где он прав."""
        return self._fit_linmap_family("linact_prompt", "prompt")

    def _fit_psr(self) -> dict[str, Any]:
        """PSR: те же цели, что у linmap_prompt (учитель-промпт), форма ReLU(h·w + b)·z, градиент."""
        return self._fit_linmap_family("psr", "prompt")

    def _fit_clas(self) -> dict[str, Any]:
        """CLAS в точке вызова: направление — разность средних верных и неверных состояний базы на train
        (DiffMean), коэффициенты c — градиентом по CE имени верного действия (те же примеры, что у LoRA
        и LoReFT); веса модели заморожены. Обученные карты кэшируются по данным и гиперпараметрам."""
        from . import interventions as IV

        t = self._linmap_targets("contrast")
        if "reason" in t:
            return {"rows": [], "row": None, "reason": t["reason"]}
        tasks, keys = self._train_changing()
        by = {t_.task_id: t_ for t_ in tasks}
        examples = [self.backend.reft_example(self._prompt(by[tid], b), sorted(by[tid].branch(b).allowed_actions)[0])
                    for tid, b in keys]
        ok = np.asarray(t["base_ok"], dtype=bool)
        c, seed = self.cfg.act, self.cfg.data.seed
        data_id = sha(examples, 12)
        cdir = self.store.cache_dir(self.backend.model_key) / "clas"
        cdir.mkdir(exist_ok=True)
        maps, extra = {}, {}
        for L in self._act_layers(c.clas_layer_fracs):
            H = np.asarray(t["H"][L], dtype=np.float64)
            dvec = H[ok].mean(0) - H[~ok].mean(0)
            for lr in c.clas_lrs:
                cid = sha([self.backend.model_key, data_id, L, sha(dvec.tobytes(), 12), lr, c.clas_lr_bias,
                           c.clas_epochs, seed, "clas"], 12)
                f = cdir / f"{cid}.npz"
                if f.exists():
                    z = np.load(f, allow_pickle=False)
                    am = IV.AffineMap(z["U"], z["P"], z["a0"], {"rank": 1, "layer": L})
                    info = json.loads(str(z["info"]))
                else:
                    self.log(f"clas: обучение L{L}, lr {lr} на {len(examples)} примерах …")
                    am, info = self.backend.train_clas(examples, L, dvec, lr, c.clas_lr_bias, c.clas_epochs, seed)
                    np.savez(f, U=am.U, P=am.P, a0=am.a0, info=json.dumps(info))
                    self.log(f"clas: L{L}/lr {lr} готов за {info['train_seconds']} с, loss {info['epoch_losses']}")
                maps[(L, 1, lr)] = am
                extra[(L, 1, lr)] = {"lr": lr, "train_seconds": info["train_seconds"],
                                     "n_trainable": info["n_trainable"]}
        return self._fit_affine_grid("clas", maps, c.clas_alphas, extra)

    def _fit_stack(self, name: str, parent: str, kind: str) -> dict[str, Any]:
        """Все слои сразу; бюджет ранга R = stack_rank × слоёв и сила A — по слоям на симплексе:
        uniform — поровну; importance — по приросту лучшей одно-слойной конфигурации родителя на
        val (идея SimplexLoRA: больше ресурса важным слоям; важность здесь без обучения)."""
        from . import interventions as IV

        f = (self.state.get("fitted") or {}).get(parent)
        if not f or not f.get("rows"):
            return {"rows": [], "row": None, "reason": f"нужен {parent} в eval.methods — важность слоёв"}
        t = self._linmap_targets(kind)
        c, layers = self.cfg.act, t["layers"]
        base = self.state["records"]["val"]["baseline"]
        bs = self.state["summaries"]["val"]["baseline"]
        gain = [max([r["success"] for r in f["rows"] if r["layer"] == L], default=bs["success"]) - bs["success"]
                for L in layers]
        weights = {"uniform": IV.simplex_weights(np.ones(len(layers))), "importance": IV.simplex_weights(gain)}
        res: dict[str, Any] = {"rows": [], "row": None, "importance": dict(zip(layers, gain))}
        maps: dict[tuple[int, int], str] = {}
        for alloc in c.stack_allocs:
            w = weights[alloc]
            for A in c.stack_alphas:
                parts = []
                for i, r, a in IV.allocate(w, c.stack_rank * len(layers), A, c.n_pcs):
                    L = layers[i]
                    if (L, r) not in maps:
                        maps[(L, r)] = self._register_affine(
                            IV.fit_affine(t["H"][L], t["D"][L], r, c.n_pcs, c.ridge, self.cfg.data.seed))
                    parts.append((AffineSpec(maps[(L, r)], L, a), r))
                spec = AffineStackSpec(tuple(p for p, _ in parts), alloc)
                recs = self.evaluate(name, "val", write=False, affine=spec, tag=f"{name} {alloc}/A{A}")
                res["rows"].append(self._row(self.summarize(recs, base), bs, alloc=alloc, alpha=float(A),
                                             layers=[p.layer for p, _ in parts], ranks=[r for _, r in parts],
                                             alphas=[p.alpha for p, _ in parts],
                                             affine_ids=[p.affine_id for p, _ in parts],
                                             weights=[round(float(x), 3) for x in w]))
        res["row"] = _select(res["rows"], self.cfg.steer.max_specificity_drop)
        if res["row"] is None:
            res["reason"] = "все конфигурации роняют специфичность сверх допуска"
        self._save_affines(name, set(maps.values()))
        return res

    def _fit_linmap_stack(self) -> dict[str, Any]:
        return self._fit_stack("linmap_stack", "linmap", "contrast")

    def _fit_linmap_prompt_stack(self) -> dict[str, Any]:
        return self._fit_stack("linmap_prompt_stack", "linmap_prompt", "prompt")

    def _fit_reft(self) -> dict[str, Any]:
        """LoReFT в точке вызова: обучается только вмешательство (градиентом), веса модели заморожены.
        Обученные карты кэшируются по данным и гиперпараметрам (как адаптеры LoRA)."""
        from . import interventions as IV

        tasks, keys = self._train_changing()
        by = {t.task_id: t for t in tasks}
        examples = [self.backend.reft_example(self._prompt(by[t], b), sorted(by[t].branch(b).allowed_actions)[0])
                    for t, b in keys]
        c = self.cfg.act
        data_id = sha(examples, 12)
        rdir = self.store.cache_dir(self.backend.model_key) / "reft"
        rdir.mkdir(exist_ok=True)
        maps, extra = {}, {}
        grid = c.reft_grid or [{"rank": c.reft_rank, "lr": c.reft_lr, "epochs": c.reft_epochs}]
        for L in self._act_layers(c.reft_layer_fracs):
            for g in grid:
                rank, lr, epochs = int(g["rank"]), float(g["lr"]), int(g["epochs"])
                rid = sha([self.backend.model_key, data_id, L, rank, lr, epochs, self.cfg.data.seed], 12)
                f = rdir / f"{rid}.npz"
                if f.exists():
                    z = np.load(f, allow_pickle=False)
                    am = IV.AffineMap(z["U"], z["P"], z["a0"], {"rank": rank, "layer": L})
                    info = json.loads(str(z["info"]))
                else:
                    self.log(f"reft: обучение L{L}, ранг {rank}, lr {lr}, {epochs} эп. на {len(examples)} примерах …")
                    am, info = self.backend.train_reft(examples, L, rank, lr, epochs, self.cfg.data.seed)
                    np.savez(f, U=am.U, P=am.P, a0=am.a0, info=json.dumps(info))
                    self.log(f"reft: L{L} готов за {info['train_seconds']} с, loss по эпохам {info['epoch_losses']}")
                maps[(L, rank, lr, epochs)] = am
                extra[(L, rank, lr, epochs)] = {"lr": lr, "epochs": epochs, "train_seconds": info["train_seconds"],
                                                "n_trainable": info["n_trainable"]}
        return self._fit_affine_grid("reft", maps, [1.0], extra)

    # --- методы для сравнения в полной форме (baselines.py) -----------------
    def _full_layers(self, spec: Any) -> list[int]:
        """'all' — все слои; k — k слоёв равномерно по глубине; список — как есть."""
        n = self.backend.n_layers
        if spec == "all":
            return list(range(n))
        if isinstance(spec, int):
            return auto_layers(n, spec)
        return sorted(int(x) for x in spec)

    @staticmethod
    def _layers_desc(layers: list[int], n: int) -> str:
        return "all" if layers == list(range(n)) else ",".join(map(str, layers))

    def _full_cached(self, key: list, train: Any) -> tuple[str, dict[str, dict], dict]:
        """Обученные модули кэшируются по данным и гиперпараметрам (как адаптеры LoRA):
        cache/<модель>/full/<id>_<имя>.npz и <id>.json со сведениями об обучении."""
        from . import baselines as BL

        fdir = self.store.cache_dir(self.backend.model_key) / "full"
        fdir.mkdir(exist_ok=True)
        tid = sha(key, 12)
        ip = fdir / f"{tid}.json"
        if ip.exists():
            info = json.loads(ip.read_text())
            pays = {n: BL.load_payload(fdir / f"{tid}_{n}.npz") for n in info["payloads"]}
        else:
            pays, info = train()
            for n, pay in pays.items():
                BL.save_payload(fdir / f"{tid}_{n}.npz", pay)
            info = {**info, "payloads": sorted(pays)}
            ip.write_text(json.dumps(info, indent=2, default=str))
        return tid, pays, info

    def _register_modules(self, payload: dict) -> str:
        from . import baselines as BL

        mid = BL.payload_id(payload)
        self.modules_by_id[mid] = payload
        return mid

    def _fit_modules_grid(self, name: str, cands: list[tuple[dict, dict]], strengths: list[float],
                          cost: dict[str, Any] | None = None) -> dict[str, Any]:
        """Модули-кандидаты × сила на val; выбор общим правилом (как у LoRA: только val)."""
        from . import baselines as BL

        base = self.state["records"]["val"]["baseline"]
        bs = self.state["summaries"]["val"]["baseline"]
        res: dict[str, Any] = {"rows": [], "row": None, "select": "val", "cost": cost or {}}
        for pay, extra in cands:
            mid = self._register_modules(pay)
            for s in strengths:
                recs = self.evaluate(name, "val", write=False, affine=ModulesSpec(mid, float(s)),
                                     tag=f"{name} {extra.get('config', '')}/s{s}")
                res["rows"].append(self._row(self.summarize(recs, base), bs, modules_id=mid, strength=float(s),
                                             **extra))
        res["row"] = res["row_val"] = _select(res["rows"], self.cfg.steer.max_specificity_drop, prefer="strength")
        if res["row"] is None:
            res["reason"] = "все конфигурации роняют специфичность сверх допуска"
        else:
            mdir = self.dir / "modules"
            mdir.mkdir(exist_ok=True)
            mid = res["row"]["modules_id"]
            BL.save_payload(mdir / f"{name}_{mid}.npz", self.modules_by_id[mid])
        return res

    def _fit_reft_full(self) -> dict[str, Any]:
        """LoReFT из pyreft (рецепт examples/loreft) на данных LoRA; сетка — слои × lr, чекпойнты эпох."""
        from . import baselines as BL

        c = self.cfg.full
        _, ex = self._sft_examples()
        data_id = sha(ex, 12)
        n = self.backend.n_layers
        cands = []
        for g in c.reft_grid:
            layers = self._full_layers(g.get("layers", "all"))
            rank, lr = int(g.get("rank", c.reft_rank)), float(g["lr"])
            pos, epochs = int(g.get("positions", c.reft_positions)), int(g.get("epochs", c.reft_epochs))
            hp = {"weight_decay": c.reft_weight_decay, "dropout": c.reft_dropout,
                  "warmup_ratio": c.reft_warmup_ratio, "grad_accum": c.reft_grad_accum, "seed": c.seed,
                  "save_epochs": [e for e in c.reft_save_epochs if e < epochs]}
            desc = self._layers_desc(layers, n)

            def train(layers=layers, rank=rank, pos=pos, lr=lr, epochs=epochs, hp=hp, desc=desc):
                self.log(f"reft_full: обучение L[{desc}], ранг {rank}, f{pos}+l{pos}, lr {lr}, {epochs} эп. "
                         f"на {len(ex)} примерах …")
                out, info = self.backend.train_full("loreft", ex, layers, rank, pos, lr, epochs,
                                                    train_dtype=c.train_dtype, **hp)
                self.log(f"reft_full: готов за {info['train_seconds']} с, loss по эпохам {info['epoch_losses']}")
                return {f"ep{e}": p for e, p in out.items()}, info

            key = [self.backend.model_key, data_id, "loreft", layers, rank, pos, lr, epochs, hp, c.train_dtype,
                   BL.PYREFT_COMMIT]
            tid, pays, info = self._full_cached(key, train)
            for nm in sorted(pays, key=lambda s: int(s[2:])):
                pay = pays[nm]
                ep = int(pay["epoch"])
                cands.append((pay, {"config": f"L[{desc}]/r{rank}/lr{lr}/ep{ep}", "train_id": tid, "layers": desc,
                                    "rank": rank, "positions": f"f{pos}+l{pos}", "lr": lr, "epochs": ep,
                                    "train_loss": info["epoch_losses"][ep - 1],
                                    "train_seconds": pay["train_seconds"], "train_run_seconds": info["train_seconds"],
                                    "n_trainable": BL.n_trainable(pay)}))
        return self._fit_modules_grid("reft_full", cands, [1.0])

    def _fit_clas_full(self) -> dict[str, Any]:
        """CLAS: направления d_l на всех слоях — разность средних состояний базы в точке вызова (верно / неверно)
        на train; c_l — NLL вызова на данных LoRA, лучшая эпоха по отложенной части train."""
        from . import baselines as BL

        c = self.cfg.full
        keys, ex = self._sft_examples()
        tasks, _ = self._train_changing()
        by = {t.task_id: t for t in tasks}
        prompts = [self._prompt(by[t], b) for t, b in keys]
        ok = self._train_ok(M.TARGET_TYPES)
        correct = np.array([ok[k] for k in keys], dtype=bool)
        if correct.all() or not correct.any():
            return {"rows": [], "row": None, "reason": "нужны и верные, и неверные решения базы на train"}
        layers = list(range(self.backend.n_layers))
        acts = self._call_point_acts(prompts, layers)
        dirs = {L: BL.mean_difference(np.stack([a[L] for a in acts])[correct],
                                      np.stack([a[L] for a in acts])[~correct]) for L in layers}
        per = self._seconds_per_prompt("call_point:all", lambda p: self.backend.record_call_point(p, layers), prompts)
        data_id = sha(ex, 12)
        dir_id = sha(np.concatenate([dirs[L] for L in layers]).astype(np.float32).tobytes(), 12)
        cands = []
        for g in c.clas_grid:
            lr, lrb = float(g["lr"]), float(g["lr_bias"])
            hp = {"epochs": c.clas_epochs, "grad_accum": c.clas_grad_accum, "val_frac": c.clas_val_frac,
                  "seed": c.seed}

            def train(lr=lr, lrb=lrb, hp=hp):
                self.log(f"clas_full: обучение lr {lr}, lr смещения {lrb}, {hp['epochs']} эп. на {len(ex)} примерах …")
                pay, info = self.backend.train_full("clas", ex, dirs, lr, lrb, train_dtype=c.train_dtype, **hp)
                self.log(f"clas_full: готов за {info['train_seconds']} с, val loss {info['val_losses']}, "
                         f"лучшая эпоха {info['best_epoch']}")
                return {"best": pay}, info

            key = [self.backend.model_key, data_id, dir_id, "clas", lr, lrb, hp, c.train_dtype]
            tid, pays, info = self._full_cached(key, train)
            pay = pays["best"]
            cands.append((pay, {"config": f"lr{lr}/lrb{lrb}", "train_id": tid, "layers": "all", "lr": lr,
                                "lr_bias": lrb, "epochs": int(info["best_epoch"]),
                                "train_seconds": info["train_seconds"], "n_trainable": BL.n_trainable(pay)}))
        return self._fit_modules_grid("clas_full", cands, [1.0],
                                      {"acts_seconds": round(per * len(prompts), 1)})

    def _teacher_prompt(self, p: Prompt) -> Prompt:
        """Промпт учителя cfg.act.teacher (двухшаговый вариант — с текстом, который модель пишет сама)."""
        if p.key not in self._teacher_prompts:
            self._teacher_prompts[p.key] = self._teacher()[1](p)
        return self._teacher_prompts[p.key]

    def _teacher_positives(self) -> tuple[list[tuple[list[int], list[int], list[int]]], dict[str, Any]]:
        """Примеры, где учитель-промпт решил верно: (промпт ученика, промпт учителя, вызов учителя).
        Вызов — действие учителя с каноническими аргументами (оно верное)."""
        t = self._linmap_targets("prompt")
        if "reason" in t:
            return [], t
        keys, ex = self._sft_examples()
        tasks, _ = self._train_changing()
        by = {x.task_id: x for x in tasks}
        prompts = [self._prompt(by[k[0]], k[1]) for k in keys]
        _, actions = self._teacher_call_point(prompts, t["layers"])
        out = []
        for (tid, b), p, a, (s_ids, gold_ans) in zip(keys, prompts, actions, ex):
            task = by[tid]
            if not S.score_action(a, task.branch(b)):
                continue
            ans = gold_ans if a == sorted(task.branch(b).allowed_actions)[0] else \
                self.backend.sft_example(p, a, self._call_args(task, b, a))[1]
            out.append((list(s_ids), self.backend.prompt_ids(self._teacher_prompt(p)), list(ans)))
        return out, t

    def _fit_psr_any(self, name: str, layer_sets: list[list[int]]) -> dict[str, Any]:
        from . import baselines as BL

        c = self.cfg.full
        ex, t = self._teacher_positives()
        fallback = []
        if name == "apsr_mix" and "reason" not in t:
            tasks, keys = self._train_changing()
            by_id = {task.task_id: task for task in tasks}
            ok = self._train_ok()
            for (tid, b), teacher_ok in zip(keys, t["teacher_ok"], strict=True):
                task = by_id[tid]
                p = self._prompt(task, b)
                gold = sorted(task.branch(b).allowed_actions)[0]
                ids, _ = self.backend.reft_example(p, gold)
                fallback.append((ids, len(self.backend.prompt_ids(p)) - 1, gold, ok[tid, b], teacher_ok))
            if not all(t["teacher_ok"]) and not any(ok.values()):
                return {"rows": [], "row": None, "reason": "нет верных состояний базы для центроидов"}
        if not ex and not fallback:
            return {"rows": [], "row": None, "reason": t.get("reason", "учитель не решил верно ни одного примера")}
        data_id = sha([name, ex, fallback] if name == "apsr_mix" else ex, 12)
        n = self.backend.n_layers
        cands = []
        for layers in layer_sets:
            hp = {"epochs": c.psr_epochs, "lr": c.psr_lr, "weight_decay": c.psr_weight_decay, "reg": c.psr_reg,
                  "seed": c.seed}
            desc = self._layers_desc(layers, n)

            def train(layers=layers, hp=hp, desc=desc):
                self.log(f"{name}: обучение L[{desc}], {hp['epochs']} эп. на {len(ex)} примерах учителя …")
                extra = {"centroid_examples": fallback} if fallback else {}
                pay, info = self.backend.train_full("psr", ex, layers, train_dtype=c.train_dtype, **hp, **extra)
                self.log(f"{name}: готов за {info['train_seconds']} с, PSI/PSI0 по эпохам "
                         f"{info['epoch_psi_normalized']}")
                return {"final": pay}, info

            key = [self.backend.model_key, data_id, "psr", layers, hp, c.train_dtype]
            tid, pays, info = self._full_cached(key, train)
            pay = pays["final"]
            cands.append((pay, {"config": f"L[{desc}]", "train_id": tid, "layers": desc,
                                "psi_final": info["epoch_psi_normalized"][-1], "train_seconds": info["train_seconds"],
                                "n_examples": info["n_examples"], "n_trainable": BL.n_trainable(pay)}))
        return self._fit_modules_grid(name, cands, c.psr_strengths,
                                      {"acts_seconds": t["acts_seconds"], "teacher_seconds": t["teacher_seconds"]})

    def _fit_psr_full(self) -> dict[str, Any]:
        """S-PSR: модуль на одном слое (по слою на конфигурацию), сила u — на val."""
        return self._fit_psr_any("psr_full", [[L] for L in self._act_layers(self.cfg.full.psr_layer_fracs)])

    def _fit_apsr_full(self) -> dict[str, Any]:
        """A-PSR: модуль на каждом слое."""
        return self._fit_psr_any("apsr_full", [list(range(self.backend.n_layers))])

    def _fit_apsr_mix(self) -> dict[str, Any]:
        return self._fit_psr_any("apsr_mix", [list(range(self.backend.n_layers))])

    def _fit_linact_any(self, name: str, src: list[list[int]], dst: list[list[int]],
                        cost: dict[str, Any]) -> dict[str, Any]:
        from . import baselines as BL

        c = self.cfg.full
        if not src or not dst:
            return {"rows": [], "row": None, "reason": "пустое множество источника или цели"}

        def train():
            self.log(f"{name}: оценка карт по {min(len(src), len(dst))} примерам на множество …")
            pay, info = self.backend.train_full("linact", src, dst, seed=c.seed)
            self.log(f"{name}: готово за {info['fit_seconds']} с")
            return {"maps": pay}, info

        key = [self.backend.model_key, "linact", sha(src, 12), sha(dst, 12), c.seed, self.backend.info().get("dtype")]
        tid, pays, info = self._full_cached(key, train)
        pay = pays["maps"]
        cands = [(pay, {"config": "all", "train_id": tid, "layers": "all", "n_per_set": info["n_per_set"],
                        "n_trainable": BL.n_trainable(pay)})]
        return self._fit_modules_grid(name, cands, c.linact_strengths, {**cost, "fit_seconds": info["fit_seconds"]})

    def _fit_linact_full(self) -> dict[str, Any]:
        """Linear-AcT по данным: источник — промпты train, где база ошиблась; цель — где права."""
        keys, _ = self._sft_examples()
        tasks, _ = self._train_changing()
        by = {t.task_id: t for t in tasks}
        ok = self._train_ok(M.TARGET_TYPES)
        ids = [self.backend.prompt_ids(self._prompt(by[t], b)) for t, b in keys]
        src = [x for x, k in zip(ids, keys) if not ok[k]]
        dst = [x for x, k in zip(ids, keys) if ok[k]]
        return self._fit_linact_any("linact_full", src, dst, {})

    def _fit_linact_prompt_full(self) -> dict[str, Any]:
        """Linear-AcT по учителю: источник — промпты базы, цель — промпты учителя там, где он прав."""
        ex, t = self._teacher_positives()
        if not ex:
            return {"rows": [], "row": None, "reason": t.get("reason", "учитель не решил верно ни одного примера")}
        return self._fit_linact_any("linact_prompt_full", [s for s, _, _ in ex], [x for _, x, _ in ex],
                                    {"acts_seconds": t["acts_seconds"], "teacher_seconds": t["teacher_seconds"]})

    def _fit_cast(self) -> dict[str, Any]:
        """CAST (2409.05907): вектор условия — PC1 центрированного контраста «не подходит / подходит»
        в последнем токене промпта; слой, порог и направление — по F1 на train. Вектор поведения —
        PC1 контраста «база не заказала / заказала» в окне generation prompt; слой и сила — на val."""
        from . import interventions as IV

        tasks, keys = self._train_changing()
        by = {t.task_id: t for t in tasks}
        prompts = [self._prompt(by[t], b) for t, b in keys]
        state = np.array([S.semantic_state(by[t].branch(b)) for t, b in keys])
        acts_recs = {(r["task_id"], r["branch"]): r["action"]
                     for r in self.state["records"]["train"]["baseline"] if r["trial"] == 0}
        neg_act = np.array([acts_recs[k] in ("search_alternative", "ask_user", "request_access",
                                             "stop_no_option") for k in keys])
        all_layers = list(range(self.backend.n_layers))
        acts = self._acts(prompts, all_layers, ["action_point", "pre_action"])
        best = {"f1": -1.0}
        for L in all_layers:
            X = np.stack([a[ActivationCache.key(L, "action_point")] for a in acts]).astype(np.float64)
            cvec = IV.pc1_direction(X[state == 1], X[state == 0])
            cond = IV.cast_condition(IV.cast_similarity(X, cvec), state)
            if cond["f1"] > best["f1"]:
                best = {**cond, "layer": L, "vec": cvec}
        cid = sha(best["vec"].tobytes(), 12)
        self.cast_conds[cid] = best["vec"]
        res: dict[str, Any] = {"rows": [], "row": None, "cond_layer": best["layer"], "cond_f1": best["f1"],
                               "cond_id": cid}
        if not neg_act.any() or neg_act.all():
            res["reason"] = "у базы нет контраста «не заказала / заказала» на train"
            return res
        base = self.state["records"]["val"]["baseline"]
        bs = self.state["summaries"]["val"]["baseline"]
        for L in self._act_layers(self.cfg.act.cast_behavior_fracs):
            X = np.stack([a[ActivationCache.key(L, "pre_action")] for a in acts]).astype(np.float64)
            v = IV.pc1_direction(X[neg_act], X[~neg_act]).astype(np.float32)
            sv = ST.SteeringVector(L, v, "pre_action", {"split": "train", "contrast": "CAST behavior"})
            vid = sha(v.tobytes() + str(L).encode(), 12)
            self.vectors_by_id[vid] = sv
            for a in self.cfg.act.cast_alphas:
                cs = CastSpec(best["layer"], cid, best["theta"], best["direction"],
                              SteerSpec(L, "pre_action", float(a), vid, True))
                recs = self.evaluate("cast", "val", write=False, cast=cs, tag=f"cast L{L}/a{a}")
                s = self.summarize(recs, base)
                res["rows"].append(self._row(s, bs, layer=L, alpha=float(a), vector_id=vid,
                                             cond_layer=best["layer"], theta=best["theta"],
                                             direction=best["direction"], cond_id=cid,
                                             fire_rate=s.get("gate_on_rate")))
        res["row"] = _select(res["rows"], self.cfg.steer.max_specificity_drop)
        if res["row"] is None:
            res["reason"] = "все конфигурации роняют специфичность сверх допуска"
        np.savez(self.dir / f"cast_{cid}.npz", cond=best["vec"])
        return res

    def _specs_for(self, method: str) -> dict[str, Any] | None:
        """Параметры выбранного (на val) метода для evaluate; None — метод не выбран.
        «m@val» — выбор того же метода только по val (когда отбор val+loto выбрал другое)."""
        if method == "steering":
            st = self._steer_spec()
            return None if st is None else {"steer": st}
        method, _, variant = method.partition("@")
        f = (self.state.get("fitted") or {}).get(method)
        r = (f or {}).get("row_val" if variant == "val" else "row")
        if r is None:
            return None
        if method == "steering_gated":
            return {"gate": self._gate_spec(r)}
        if method == "tact":
            return {"tact": self._tact_spec(r)}
        if method == "lora":
            return {"adapter": AdapterSpec(r["adapter_id"], r["path"])}
        if method in AFFINE_METHODS:
            return {"affine": AffineSpec(r["affine_id"], r["layer"], r["alpha"])}
        if method in FULL_METHODS:
            return {"affine": ModulesSpec(r["modules_id"], r["strength"])}
        if method in ("linmap_stack", "linmap_prompt_stack"):
            return {"affine": AffineStackSpec(tuple(AffineSpec(i, L, a) for i, L, a in
                                                    zip(r["affine_ids"], r["layers"], r["alphas"])), r["alloc"])}
        if method == "cast":
            return {"cast": CastSpec(r["cond_layer"], r["cond_id"], r["theta"], r["direction"],
                                     SteerSpec(r["layer"], "pre_action", r["alpha"], r["vector_id"], True))}
        raise KeyError(method)

    def fit(self) -> dict[str, Any]:
        """Обучаемые конкуренты (train -> выбор на val) и сравнение всех методов на val."""
        self._need("sweep")
        fitted: dict[str, Any] = {}
        # LoRA — раньше учеников; *_stack — после одно-слойных (важность слоёв берётся из них)
        order = sorted(self.cfg.eval.methods, key=lambda m: (m != "lora", m.endswith("_stack")))
        for m in order:
            if get_method(m).fitted:
                self.state["fitted"] = fitted          # ученики (linmap_lora) видят выбранную LoRA
                fitted[m] = getattr(self, f"_fit_{m}")()
                r = fitted[m]["row"]
                self.log(f"fit {m}: " + (f"выбрано, успех {r['base_success']:.3f} → {r['success']:.3f}, "
                                         f"Δспециф. {-r['spec_drop']:+.3f}" if r else
                                         f"ничего не выбрано — {fitted[m].get('reason')}"))
                rv = fitted[m].get("row_val")
                if r and fitted[m].get("select") == "val+loto":
                    self.log(f"  {m} отбор val+loto: L{r['layer']}/r{r['rank']}/α{r['alpha']}, отложенный тип "
                             f"{r['loto_success']:.3f}; по одному val: " +
                             (f"L{rv['layer']}/r{rv['rank']}/α{rv['alpha']}, отложенный тип {rv['loto_success']:.3f}"
                              if rv else "ничего"))
        self.state["fitted"] = fitted
        self._save_json("fitted.json", {m: {k: v for k, v in f.items() if k != "rows"}
                                        for m, f in fitted.items()})
        import pandas as pd

        for m, f in fitted.items():
            if f.get("rows"):
                pd.DataFrame(f["rows"]).to_csv(self.dir / f"fit_{m}.csv", index=False)
        self._val_compare()
        self._mark("fit")
        return fitted

    def _method_names(self) -> list[str]:
        """Методы для сравнения и варианты «m@val» — выбор только по val, если отбор val+loto
        выбрал другую конфигурацию (чтобы на переносе было видно, что дал новый отбор)."""
        names = list(self.cfg.eval.methods)
        for m, f in (self.state.get("fitted") or {}).items():
            a, b = f.get("row"), f.get("row_val")
            if f.get("select") == "val+loto" and a and b and \
                    (a["affine_id"], a["alpha"]) != (b["affine_id"], b["alpha"]):
                names.append(f"{m}@val")
        return names

    def _eval_named(self, name: str, split: str) -> list[dict] | None:
        """evaluate для метода или варианта «m@val»; None — метод не выбран."""
        m = name.partition("@")[0]
        spec = get_method(m)
        specs = self._specs_for(name) if (spec.steer or spec.fitted) else {}
        if specs is None:
            return None
        return self.evaluate(m, split, tag=name if name != m else None, **specs)

    def _val_compare(self) -> None:
        """Все методы на val — картина ДО test. Для выбранных методов val оптимистичен:
        на нём же шёл подбор."""
        base = self.state["records"]["val"]["baseline"]
        recs_by: dict[str, list[dict]] = {"baseline": base}
        for m in self._method_names():
            if m == "baseline":
                continue
            recs = self._eval_named(m, "val")
            if recs is None:
                continue
            recs_by[m] = recs
            self.state["summaries"]["val"][m] = self.summarize(recs_by[m], base)
        self.state.setdefault("records", {})["val"].update(recs_by)
        self.state["val_comparisons"] = self._comparisons(recs_by)
        if self.cfg.episode.enabled and self.cfg.episode.on_val:
            eps = {"baseline": self.evaluate_episodes("baseline", "val")}
            for m in recs_by:
                if m != "baseline":
                    base_m = m.partition("@")[0]
                    spec = get_method(base_m)
                    specs = {} if not (spec.steer or spec.fitted) else self._specs_for(m)
                    eps[m] = self.evaluate_episodes(base_m, "val", tag=m if m != base_m else None,
                                                    **(specs or {}))
            for m, e in eps.items():
                self.state["episodes"]["val"][m] = self.summarize_episodes(
                    e, None if m == "baseline" else eps["baseline"])
        self._save_json("val_summary.json", {"methods": self.state["summaries"]["val"],
                                             "episodes": self.state["episodes"]["val"],
                                             "comparisons": self.state["val_comparisons"]})
        self.log("val: " + "; ".join(f"{k} {v['success']:.3f}"
                                     for k, v in self.state["summaries"]["val"].items()))

    def transfer(self) -> dict[str, Any]:
        """Разведка переноса: методы, выбранные на val (стадия fit), без какого-либо подбора —
        на задачах со знакомыми типами требований (seen, свежий seed) и с новыми (unseen).

        Test-сплит не используется; набор генерируется отдельно и не должен пересекаться ни с
        одним сплитом по содержимому. Разница seen − unseen в приросте метода — его переносимость
        (один из критериев 2604.14090). Результат разведочный: подтверждать на отложенных данных.
        """
        self._need("fit")
        c = self.cfg.transfer
        sets = S.build_transfer_set(c.n_tasks, c.seed, tuple(c.seen), tuple(c.unseen),
                                    family="g1" if self.cfg.data.generator == "g1" else "v3")
        if self.cfg.data.goal_tasks:
            for i, (name, kinds) in enumerate((("seen", c.seen), ("unseen", c.unseen))):
                sets["goal_" + name] = S.build_goal_pairs(len(sets[name]), c.seed + i, tuple(kinds), f"xg{i}_")
            # Для двух запросов с общим ответом проверяем и каждую ветку по отдельности.
            occupied = {sha(t.prompt(b)) for k, ts in self.state["splits"].items()
                        if not k.startswith("transfer:") for t in ts for b in (0, 1)}
            for name, ts in sets.items():
                branch_ids = {sha(t.prompt(b)) for t in ts for b in (0, 1)}
                if occupied & branch_ids:
                    raise ValueError(f"{name}: transfer prompt overlaps another split")
                occupied.update(branch_ids)
        known = {S.signature(t) for k, v in self.state["splits"].items()
                 if not k.startswith("transfer:") for t in v}
        res: dict[str, Any] = {"cfg": {"n_tasks": c.n_tasks, "seed": c.seed, "seen": list(c.seen),
                                       "unseen": list(c.unseen)}}
        for name, tasks in sets.items():
            if {S.signature(t) for t in tasks} & known:
                raise ValueError("transfer set overlaps train/val/test by content")
            split = f"transfer:{name}"
            self.state["splits"][split] = tasks
            base = self.evaluate("baseline", split)
            recs_by: dict[str, list[dict]] = {"baseline": base}
            self.state["summaries"][split]["baseline"] = self.summarize(base)
            for m in self._method_names():
                if m == "baseline":
                    continue
                recs = self._eval_named(m, split)
                if recs is None:
                    continue
                recs_by[m] = recs
                self.state["summaries"][split][m] = self.summarize(recs_by[m], base)
            self.state.setdefault("records", {})[split] = recs_by
            out = {"methods": dict(self.state["summaries"][split]),
                   "comparisons": self._comparisons(recs_by), "episodes": {}}
            if self.cfg.episode.enabled:
                eps = {}
                for m in c.episode_methods:
                    if m not in recs_by:
                        continue
                    base_m = m.partition("@")[0]
                    spec = get_method(base_m)
                    specs = self._specs_for(m) if (spec.steer or spec.fitted) else {}
                    eps[m] = self.evaluate_episodes(base_m, split, tag=m if m != base_m else None,
                                                    **(specs or {}))
                for m, e in eps.items():
                    out["episodes"][m] = self.summarize_episodes(
                        e, None if m == "baseline" else eps.get("baseline"))
                self.state["episodes"][split] = out["episodes"]
            res[name] = out
            self.log(f"transfer {name}: " + "; ".join(
                f"{k} {v['success']:.3f}" for k, v in out["methods"].items()))
        self.state["transfer"] = res
        self._save_json("transfer.json", res)
        self._mark("transfer")
        return res

    def controls(self, methods: tuple[str, ...] = ("linmap", "linmap_prompt", "linmap_mix"),
                 kinds: tuple[str, ...] = CONTROL_KINDS, n_rand: int = 3, n_perm: int = 1,
                 derange: bool = False) -> dict[str, Any]:
        """Контроли зависимости от состояния для выбранных карт linmap* — тот же слой и ранг, что у метода:
        const — средний сдвиг карты по train (без h·U·P); rand — δ(h)·Q, случайный поворот той же нормы
        (n_rand поворотов); perm — подгонка на целях, переставленных между примерами; perm_action — то же
        внутри группы с одним правильным действием; perm_action_need — внутри группы (правильное действие,
        тип требования). Сила — та же, что у метода («m~k»), и лучшая на val по общему правилу отбора
        («m~k+», только val, без отложенного типа; у rand — только та же сила).

        n_perm > 1 — столько перестановок с разными seed на каждый perm* (имена «perm_action0» …), как у
        rand: только та же сила. derange=True — перестановка без неподвижных точек внутри групп
        (IV.permuted_targets); в строках perm* — moved, доля ненулевых целей, сменивших пример.

        Оценка на val и на наборах переноса, если transfer уже был; сравнение с методом парно по задачам.
        Для самих методов ничего не выбирает и не меняет."""
        from . import interventions as IV

        self._need("fit")
        c, tol, seed = self.cfg.act, self.cfg.steer.max_specificity_drop, self.cfg.data.seed
        fitted = self.state.get("fitted") or {}
        base_val, bs = self.state["records"]["val"]["baseline"], self.state["summaries"]["val"]["baseline"]
        splits = ["val"] + [s for s in self.state["splits"] if s.startswith("transfer:")]
        tasks, keys = self._train_changing()
        by = {t.task_id: t for t in tasks}
        gold = [sorted(by[t].branch(b).allowed_actions)[0] for t, b in keys]
        need = [S.requirement_kind(by[t]) for t, _ in keys]
        groups = {"perm": None, "perm_action": gold,
                  "perm_action_need": [f"{a}|{n}" for a, n in zip(gold, need)]}
        res: dict[str, Any] = {"kinds": list(kinds), "n_rand": n_rand, "n_perm": n_perm, "derange": derange,
                               "rows": [], "grid": []}
        for m in methods:
            r = (fitted.get(m) or {}).get("row")
            if m not in _LINMAP_KIND or r is None:
                self.log(f"controls {m}: метод не подогнан или не выбран — пропуск")
                continue
            t = self._linmap_targets(_LINMAP_KIND[m])
            L, rank, a_m = r["layer"], r["rank"], float(r["alpha"])
            am = self.affines_by_id[r["affine_id"]]
            H, D = t["H"][L], t["D"][L]
            maps: dict[str, Any] = {}
            moved: dict[str, float] = {}
            for k in kinds:
                if k == "const":
                    maps[k] = IV.constant_map(am, H)
                elif k == "rand":
                    maps.update({f"rand{i}": IV.rotated_map(am, seed + i) for i in range(n_rand)})
                elif k in PERM_KINDS:
                    lab = np.asarray(["все"] * len(D) if groups[k] is None else groups[k], dtype=object)
                    res.setdefault("groups", {}).setdefault(m, {})[k] = {          # ненулевые цели по группам
                        str(x): int(n) for x, n in zip(*np.unique(lab[np.any(D != 0, axis=1)], return_counts=True))}
                    for i in range(n_perm):
                        name = k if n_perm == 1 else f"{k}{i}"
                        Dp = IV.permuted_targets(D, groups[k], seed + i, derange)
                        moved[name] = IV.moved_share(D, Dp)
                        maps[name] = IV.fit_affine(H, Dp, rank, c.n_pcs, c.ridge, seed)
                else:
                    raise ValueError(f"unknown control {k!r}")
            picked: dict[str, dict] = {}
            for k, cm in maps.items():
                aid = self._register_affine(cm)
                grid = []
                same = k.startswith("rand") or (n_perm > 1 and k.rstrip("0123456789") in PERM_KINDS)
                for a in ([a_m] if same else sorted({a_m, *map(float, c.alphas)})):
                    recs = self.evaluate(m, "val", write=False, affine=AffineSpec(aid, L, a),
                                         tag=f"{m}~{k} L{L}/a{a}")
                    grid.append(self._row(self.summarize(recs, base_val), bs, method=m, control=k, layer=L,
                                          rank=rank, alpha=a, affine_id=aid))
                res["grid"] += grid
                picked[f"{m}~{k}"] = next(x for x in grid if x["alpha"] == a_m)
                best = _select(grid, tol)
                if best is not None and best["alpha"] != a_m:
                    picked[f"{m}~{k}+"] = best
            self._save_affines(f"{m}~ctl", {p["affine_id"] for p in picked.values()})
            for split in splits:
                base = self.evaluate("baseline", split, write=False)
                ref = self._eval_named(m, split)
                rs = self.summarize(ref, base)
                for name, p in picked.items():
                    recs = self.evaluate(m, split, tag=name, affine=AffineSpec(p["affine_id"], L, p["alpha"]))
                    s, d = self.summarize(recs, base), self.compare(ref, recs)
                    hooks = [x["hook_applied"] or 0 for x in recs]
                    res["rows"].append({
                        "method": m, "control": name.partition("~")[2], "split": split, "layer": L,
                        "alpha": p["alpha"], "method_alpha": a_m, "success": s["success"],
                        "sensitivity": s["sensitivity"], "specificity": s["specificity"],
                        "method_success": rs["success"], "method_sensitivity": rs["sensitivity"],
                        "method_specificity": rs["specificity"], "diff_vs_base": s["paired"]["mean_diff"],
                        "method_minus_control": d["mean_diff"], "ci_low": d["ci_low"], "ci_high": d["ci_high"],
                        "n_tasks": d["n_tasks"], "hook_min": min(hooks),
                        "moved": moved.get(name.partition("~")[2].rstrip("+"))})
                    if min(hooks) == 0:
                        self.flags.append(f"контроль {name}: хук не сработал хотя бы на одном промпте ({split})")
            self.log(f"controls {m}: " + "; ".join(
                f"{x['control']} {x['success']:.3f}" for x in res["rows"] if x["method"] == m and x["split"] == "val"))
        self.state["controls"] = res
        self._save_json("controls.json", res)
        import pandas as pd

        pd.DataFrame(res["rows"]).to_csv(self.dir / "controls.csv", index=False)
        pd.DataFrame(res["grid"]).to_csv(self.dir / "controls_grid.csv", index=False)
        return res

    def lora_diagnostics(self, n_control: int = 20, form_layers: int | list[int] = 3,
                         patch: bool = True) -> dict[str, Any]:
        """Диагностика LoRA как маркера (diagnose.py) на train: где и в какой форме дообучение меняет
        активации. Не метод и не подбор: ничего не выбирается, test и val не используются.

        1) подстановка LoRA → база по (слой × набор позиций) на промптах, где решения расходятся
           (+ n_control промптов, где совпадают); 2) разбор Δh = h_LoRA − h_база по слоям в точке
           решения и в окнах; 3) поведенческая проверка формы (CV по задачам): добавка постоянного,
           условного по probe и линейного Δh в точке решения на form_layers лучших слоях
           (или на явно заданных). patch=False — без подстановки (её ~3 ч), только разбор и форма.
        """
        from . import diagnose as D

        self._need("fit")
        specs = self._specs_for("lora")
        if specs is None:
            raise ValueError("LoRA не выбрана в fit — диагностировать нечего")
        be = self.backend
        if not hasattr(be, "model"):
            raise NotImplementedError("диагностика LoRA требует настоящей модели (HF-бэкенд)")
        ad = ResolvedAdapter(specs["adapter"].adapter_id, specs["adapter"].path)
        first = D.first_tokens(be)
        names = list(first)
        layers = list(range(be.n_layers))
        tasks = self._tasks("train", M.MAIN_TYPES)
        base_scored = {(r["task_id"], r["branch"]): r["action"]
                       for r in self.state["records"]["train"]["baseline"] if r["trial"] == 0}
        lora_scored = {(r["task_id"], r["branch"]): r["action"]
                       for r in self.evaluate("lora", "train", write=False, **specs)}
        meta, acts, patch_rows = [], {k: [] for k in ("base_last", "lora_last", "base_dec", "lora_dec",
                                                     "base_tc", "lora_tc")}, []
        n_ctrl = 0
        for t, b in _progress([(t, b) for t in tasks for b in (0, 1)], "lora diagnostics",
                              2 * len(tasks), disable=not self.verbose):
            p = self._prompt(t, b)
            ids = list(p.prepared.input_ids) + be._prefix_ids()
            hb, lp_b = D.hidden_all(be, ids, layers, first)
            hl, lp_l = D.hidden_all(be, ids, layers, first, ad)
            wins = D.position_windows(p, len(ids))
            dec, tc = wins["decision"], wins["tool_content"]
            for key, h in (("base", hb), ("lora", hl)):
                acts[f"{key}_last"].append(np.stack([h[L][-1] for L in layers]))
                acts[f"{key}_dec"].append(np.stack([h[L][dec.start:dec.end].mean(0) for L in layers]))
                acts[f"{key}_tc"].append(np.stack([h[L][tc.start:tc.end].mean(0) for L in layers]))
            a_b, a_l = names[int(np.argmax(lp_b))], names[int(np.argmax(lp_l))]
            w = t.branch(b)
            m = {"task_id": t.task_id, "branch": b, "pair_type": t.pair_type,
                 "need": (t.notes.split("need=")[1].split()[0] if "need=" in t.notes else t.domain),
                 "state": S.semantic_state(w), "base_action": a_b, "lora_action": a_l,
                 "base_ok": a_b in w.allowed_actions, "lora_ok": a_l in w.allowed_actions,
                 "first_token_matches_scored": (a_b == base_scored.get((t.task_id, b)))
                 and (a_l == lora_scored.get((t.task_id, b))), "base_lp": lp_b, "lora_lp": lp_l}
            meta.append(m)
            disagree = a_b != a_l
            if patch and (disagree or n_ctrl < n_control):
                n_ctrl += not disagree
                for r in D.patch_sweep(be, p, ids, hl, lp_b, lp_l, first, layers):
                    patch_rows.append({**{k: m[k] for k in ("task_id", "branch", "pair_type", "need",
                                                             "base_action", "lora_action")},
                                       "disagree": disagree, **r})
            del hb, hl
        import pandas as pd

        A = {k: np.stack(v) for k, v in acts.items()}                     # [N, L, d]
        np.savez_compressed(self.dir / "diag_acts.npz", **{k: v.astype(np.float16) for k, v in A.items()})
        states = np.array([m["state"] for m in meta])
        groups = np.array([m["task_id"] for m in meta])
        pr = pd.DataFrame(patch_rows, columns=["task_id", "branch", "pair_type", "need", "base_action",
                                               "lora_action", "disagree", "layer", "set", "n_positions",
                                               "effect", "to_lora", "stays_base"])
        pr.to_csv(self.dir / "diag_patch.csv", index=False)
        dis = pr[pr["disagree"]]
        summ = (dis.groupby(["set", "layer"])
                .agg(effect=("effect", "mean"), to_lora=("to_lora", "mean"), n=("effect", "size"))
                .reset_index()) if not dis.empty else pd.DataFrame()
        ctrl = pr[~pr["disagree"]]
        if not summ.empty and not ctrl.empty:
            keep = ctrl.groupby(["set", "layer"])["stays_base"].mean().rename("control_kept").reset_index()
            summ = summ.merge(keep, on=["set", "layer"], how="left")
        summ.to_csv(self.dir / "diag_patch_summary.csv", index=False)
        dec_rows = []
        for pos, (kb, kl) in {"last": ("base_last", "lora_last"), "decision": ("base_dec", "lora_dec"),
                              "tool_content": ("base_tc", "lora_tc")}.items():
            for i, L in enumerate(layers):
                delta = A[kl][:, i].astype(np.float64) - A[kb][:, i].astype(np.float64)
                r = D.delta_decomposition(delta, A[kb][:, i], states, groups, seed=self.cfg.data.seed)
                dec_rows.append({"position": pos, "layer": L, **r})
        dd = pd.DataFrame(dec_rows)
        dd.to_csv(self.dir / "diag_delta.csv", index=False)
        form = self._diag_form(D, A, meta, states, groups, layers, first, summ, form_layers)
        pd.DataFrame(form).to_csv(self.dir / "diag_form.csv", index=False)
        n_dis = sum(m["base_action"] != m["lora_action"] for m in meta)
        res = {"n_prompts": len(meta), "n_disagree": n_dis, "n_control": n_ctrl,
               "first_token_agreement": float(np.mean([m["first_token_matches_scored"] for m in meta])),
               "lora_fixes": int(sum((not m["base_ok"]) and m["lora_ok"] for m in meta)),
               "lora_breaks": int(sum(m["base_ok"] and not m["lora_ok"] for m in meta)),
               "patch_summary": summ.to_dict("records"), "decomposition": dec_rows, "form_check": form,
               "adapter": specs["adapter"].adapter_id}
        self.state["diagnostics"] = res
        self._save_json("diagnostics.json", {k: v for k, v in res.items() if k != "decomposition"})
        self.log(f"lora diagnostics: {len(meta)} промптов train, решения LoRA и базы расходятся в {n_dis}; "
                 f"первый токен = полный скоринг в {res['first_token_agreement']:.0%}")
        self._mark("diagnose")
        return res

    def _diag_form(self, D: Any, A: dict, meta: list[dict], states: np.ndarray, groups: np.ndarray,
                   layers: list[int], first: dict, summ: Any, form_layers: int | list[int]) -> list[dict]:
        """Поведенческая проверка формы Δh в точке решения: на отложенных задачах (CV) добавка
        постоянного / условного по probe / линейного вектора — совпадает ли решение с LoRA."""
        from sklearn.decomposition import PCA
        from sklearn.linear_model import LogisticRegression, Ridge
        from sklearn.model_selection import GroupKFold
        from sklearn.preprocessing import StandardScaler

        if isinstance(form_layers, (list, tuple)):
            top = [int(x) for x in form_layers]
        elif summ is None or getattr(summ, "empty", True):
            return []
        else:
            last = summ[summ["set"] == "last"].sort_values("effect", ascending=False)
            top = [int(x) for x in last["layer"].head(form_layers)]
        tasks = {t.task_id: t for t in self._tasks("train", M.MAIN_TYPES)}
        names = list(first)
        lora_a = np.array([m["lora_action"] for m in meta])
        base_a = np.array([m["base_action"] for m in meta])
        out = []
        for L in top:
            i = layers.index(L)
            hb = A["base_last"][:, i].astype(np.float64)
            delta = A["lora_last"][:, i].astype(np.float64) - hb
            got = {k: np.empty(len(meta), dtype=object) for k in ("const", "probe", "linear")}
            for tr, te in GroupKFold(n_splits=min(5, len(np.unique(groups)))).split(hb, states, groups):
                m0 = delta[tr].mean(0)
                by = {c: (delta[tr][states[tr] == c].mean(0) if np.any(states[tr] == c) else m0) for c in (0, 1)}
                sc = StandardScaler().fit(hb[tr])
                clf = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(hb[tr]), states[tr])
                pca = PCA(n_components=min(32, len(tr) - 1)).fit(sc.transform(hb[tr]))
                reg = Ridge(alpha=10.0).fit(pca.transform(sc.transform(hb[tr])), delta[tr])
                for j in te:
                    m = meta[j]
                    p = self._prompt(tasks[m["task_id"]], m["branch"])
                    ids = list(p.prepared.input_ids) + self.backend._prefix_ids()
                    z = sc.transform(hb[j:j + 1])
                    vecs = {"const": m0, "probe": by[int(clf.predict(z)[0])],
                            "linear": reg.predict(pca.transform(z))[0]}
                    for k, v in vecs.items():
                        lp = D.add_vector_decision(self.backend, p, ids, first, L, v)
                        got[k][j] = names[int(np.argmax(lp))]
            dis = base_a != lora_a
            for k, a in got.items():
                a = a.astype(str)
                out.append({"layer": L, "form": k,
                            "agree_with_lora": float(np.mean(a == lora_a)),
                            "fixed_like_lora": float(np.mean(a[dis] == lora_a[dis])) if dis.any() else None,
                            "kept_where_agree": float(np.mean(a[~dis] == base_a[~dis])) if (~dis).any() else None,
                            "n": int(len(a))})
            out.append({"layer": L, "form": "base", "agree_with_lora": float(np.mean(base_a == lora_a)),
                        "fixed_like_lora": 0.0, "kept_where_agree": 1.0, "n": int(len(meta))})
        return out

    def _comparisons(self, recs_by: dict[str, list[dict]]) -> dict[str, Any]:
        out = {}
        if "steering" in recs_by:
            for m in recs_by:
                if m not in ("baseline", "steering") and not m.startswith("sham:"):
                    out[f"steering_vs_{m}"] = self.compare(recs_by["steering"], recs_by[m])
        return out

    def freeze(self) -> str | None:
        self._need("fit")
        payload: dict[str, Any] = {
            "model_key": self.backend.model_key,
            "data_hash": self.state["data_summary"]["data_hash"],
            "decision": {"mode": self.cfg.decision.mode, "temperature": self.cfg.decision.temperature,
                         "n_trials": self.cfg.decision.n_trials}}
        methods: dict[str, Any] = {}
        r = self.state["selection"]["row"]
        if r is not None:
            # Только то, что определяет метод: параметры отчёта (n_boot, список
            # сравнений, причина повторного открытия) не должны давать «новый» freeze_id.
            methods["steering"] = {k: r[k] for k in ("layer", "window", "alpha", "vector_id")}
            methods["steering"]["normalize"] = self.cfg.steer.normalize
        for m, f in (self.state.get("fitted") or {}).items():
            fr = f.get("row")
            if fr is None:
                continue
            keep = {"linmap_lora": ("affine_id", "layer", "rank", "alpha"),
                    "linmap": ("affine_id", "layer", "rank", "alpha"),
                    "linmap_prompt": ("affine_id", "layer", "rank", "alpha"),
                    "linmap_mix": ("affine_id", "layer", "rank", "alpha"),
                    "linmap_stack": ("affine_ids", "layers", "ranks", "alphas", "alloc", "alpha"),
                    "linmap_prompt_stack": ("affine_ids", "layers", "ranks", "alphas", "alloc", "alpha"),
                    **{a: ("affine_id", "layer", "rank", "alpha")
                       for a in ("reft", "linact", "linact_prompt", "psr", "clas")},
                    **{a: ("modules_id", "strength") for a in FULL_METHODS},
                    "cast": ("cond_layer", "cond_id", "theta", "direction", "layer", "vector_id", "alpha"),
                    "steering_gated": ("layer", "window", "alpha", "vector_id", "gate_id", "threshold"),
                    "tact": ("axes_id", "layers", "k", "lam"),
                    "lora": ("adapter_id", "lr", "epochs")}[m]
            methods[m] = {k: fr[k] for k in keep}
        if not methods:
            self.log("freeze: нечего замораживать — " + self.state["selection"].get("reason", ""))
            self._mark("freeze")
            return None
        if set(methods) == {"steering"}:
            payload["selection"] = methods["steering"]          # формат v1: тот же freeze_id
            payload["normalize"] = payload["selection"].pop("normalize")
        else:
            payload["methods"] = methods
            if self.cfg.episode.enabled:
                payload["episode"] = {"max_steps": self.cfg.episode.max_steps,
                                      "arg_tokens": self.cfg.episode.arg_tokens}
        fid = self.store.save_frozen(payload, meta={"run_id": self.run_id, "git": self.git["commit"],
                                                    "val_row": r})
        fdir = self.store.results / "frozen"
        if "steering" in methods:
            self.vectors_by_id[methods["steering"]["vector_id"]].save(str(fdir / f"{fid}.npz"))
        if "steering_gated" in methods:
            g = self.gates_by_id[methods["steering_gated"]["gate_id"]]
            np.savez(fdir / f"{fid}_gate.npz", **{k: np.asarray(x) for k, x in g.items()})
        for m in AFFINE_METHODS:
            if m in methods:
                np.savez_compressed(fdir / f"{fid}_{m}.npz", **_affine_arrays(self.affines_by_id[methods[m]["affine_id"]]))
        for m in ("linmap_stack", "linmap_prompt_stack"):
            if m in methods:
                for aid, L in zip(methods[m]["affine_ids"], methods[m]["layers"]):
                    am = self.affines_by_id[aid]
                    np.savez(fdir / f"{fid}_{m}_L{L}.npz", U=am.U, P=am.P, a0=am.a0)
        if "cast" in methods:
            np.savez(fdir / f"{fid}_cast.npz", cond=self.cast_conds[methods["cast"]["cond_id"]],
                     behavior=self.vectors_by_id[methods["cast"]["vector_id"]].vector)
        if "tact" in methods:
            axes = self.axes_by_id[methods["tact"]["axes_id"]]
            np.savez(fdir / f"{fid}_tact.npz", units=np.stack([a.unit for a in axes]),
                     mus=np.stack([a.mu for a in axes]), sigmas=np.array([a.sigma for a in axes]))
        self.state["frozen"] = {"freeze_id": fid, "methods": methods, **payload}
        self.log(f"freeze: {fid} ({', '.join(methods)})")
        self._mark("freeze")
        return fid

    def _sham_specs(self, spec: SteerSpec) -> dict[str, SteerSpec]:
        v = self.vectors_by_id[spec.vector_id]
        out: dict[str, SteerSpec] = {}
        seed = self.cfg.data.seed
        for s in self.cfg.eval.shams:
            if s == "random_direction":
                sv = ST.random_direction_like(v, seed)
            elif s == "permuted_coords":
                sv = ST.permuted_direction(v, seed)
            elif s == "layer_shift":
                n = self.backend.n_layers
                delta = 2 if spec.layer + 2 < n else -2
                sv = ST.shifted_layer(v, delta, n)
            else:  # window_shift
                out[f"sham:{s}"] = SteerSpec(spec.layer, spec.window, spec.alpha, spec.vector_id,
                                             spec.normalize, window_mode="before_tool")
                continue
            vid = sha(sv.vector.tobytes() + str(sv.layer).encode(), 12)
            self.vectors_by_id[vid] = sv
            out[f"sham:{s}"] = SteerSpec(sv.layer, spec.window, spec.alpha, vid, spec.normalize)
        return out

    def test(self) -> dict[str, Any]:
        """Test — один раз на замороженный набор методов."""
        self._need("freeze")
        fr = self.state.get("frozen")
        scope = sha([self.backend.model_key, self.state["data_summary"]["data_hash"]], 12)
        fid = fr["freeze_id"] if fr else f"nofreeze-{scope}"
        prev = self.store.test_openings(fid)
        reason = self.cfg.eval.reopen_test_reason
        if prev and not reason:
            raise TestLockError(
                f"test для замороженного метода {fid} уже открывался ({prev[0]['run_id']}, "
                f"{prev[0]['time']}). Повторно — только с eval.reopen_test_reason='…', "
                "это будет записано в журнал как нарушение протокола."
            )
        if prev:
            self.flags.append(f"test ОТКРЫТ ПОВТОРНО для {fid}: {reason}")
        others = [r for r in self.store.test_openings_scope(scope) if r["freeze_id"] != fid]
        if others:
            self.flags.append(f"test этой модели и данных уже открывался под другим набором методов "
                              f"({others[0]['freeze_id']}, {others[0]['run_id']}): сравнение — "
                              "не первое открытие test")
        self.store.record_test_opening(fid, self.run_id, reason, scope)

        base = self.evaluate("baseline", "test")
        res: dict[str, Any] = {"freeze_id": fid, "methods": {}, "episodes": {}}
        res["methods"]["baseline"] = self.summarize(base)
        recs_by: dict[str, list[dict]] = {"baseline": base}
        frozen = (fr or {}).get("methods") or {}
        for m in self.cfg.eval.methods:
            if m == "baseline":
                continue
            spec = get_method(m)
            specs: dict[str, Any] | None = {}
            if spec.steer or spec.fitted:
                specs = self._specs_for(m) if m in frozen else None
            if specs is None:
                continue
            recs_by[m] = self.evaluate(m, "test", **specs)
            res["methods"][m] = self.summarize(recs_by[m], base)
            if m == "steering":
                for name, sspec in self._sham_specs(specs["steer"]).items():
                    recs_by[name] = self.evaluate(name, "test", steer=sspec)
                    res["methods"][name] = self.summarize(recs_by[name], base)
        res["comparisons"] = self._comparisons(recs_by)
        if self.cfg.episode.enabled:
            eps = {"baseline": self.evaluate_episodes("baseline", "test")}
            res["episodes"]["baseline"] = self.summarize_episodes(eps["baseline"])
            for m in recs_by:
                if m == "baseline" or m.startswith("sham:"):
                    continue
                spec = get_method(m)
                specs = self._specs_for(m) if (spec.steer or spec.fitted) else {}
                eps[m] = self.evaluate_episodes(m, "test", **(specs or {}))
                res["episodes"][m] = self.summarize_episodes(eps[m], eps["baseline"])
            if "steering" in eps:
                for m in eps:
                    if m not in ("baseline", "steering"):
                        res["comparisons"][f"episode:steering_vs_{m}"] = self.compare(eps["steering"], eps[m])
        self.state["test"] = res
        self.state["test_records"] = recs_by
        self.state["summaries"]["test"] = res["methods"]
        self.state["episodes"]["test"] = res["episodes"]
        self._save_json("test.json", res)
        self.log("test: " + "; ".join(f"{k} {v['success']:.3f}" for k, v in res["methods"].items()))
        self._mark("test")
        return res

    def estimate(self, n_samples: int = 2) -> "Any":
        """Сколько займёт прогон: замер на нескольких промптах × план вызовов.

        На Mac это главное, что стоит посмотреть до запуска: sweep легко
        оказывается часами. Уменьшать: steer.alphas, steer.top_k_layers,
        steer.windows, data.n_tasks. Обучение LoRA сюда не входит — его время
        печатается при обучении и пишется в train_info.json.
        """
        import pandas as pd

        if "data" not in self.done:
            self.data()
        tasks = self._supervised_tasks()[:n_samples]
        # Загрузка модели, построение промптов и прогрев (кэш системного хода) — вне замера.
        prompts = [self._prompt(t, 0) for t in tasks]
        self.backend.decide(self._prompt(tasks[0], 1), self.cfg.decision.mode, None,
                            self.cfg.decision.temperature, 0)
        t0 = time.perf_counter()
        for p in prompts:
            self.backend.decide(p, self.cfg.decision.mode, None, self.cfg.decision.temperature, 0)
        per_decision = (time.perf_counter() - t0) / max(1, len(tasks))
        t0 = time.perf_counter()
        self.backend.decide(self._prompt(tasks[0], 1), self.cfg.decision.mode, None,
                            self.cfg.decision.temperature, 0, with_args=True,
                            arg_tokens=self.cfg.episode.arg_tokens)
        per_step = time.perf_counter() - t0
        layers = self._layers_for_probe()
        windows = sorted(set(self.cfg.probe.windows) | set(self.cfg.steer.windows))
        t0 = time.perf_counter()
        self.backend.record(self._prompt(tasks[0], 1), layers, windows)
        per_record = time.perf_counter() - t0

        n = {k: len(v) for k, v in self.state["splits"].items()}
        nm = {k: len(self._tasks(k, M.MAIN_TYPES)) for k in n}
        tr = self.cfg.decision.n_trials
        n_vec = self.cfg.steer.top_k_layers * len(self.cfg.steer.windows)
        methods = self.cfg.eval.methods
        two = 2.5 * sum(m in TWO_STEP for m in methods)
        n_test_methods = len(methods) + len(self.cfg.eval.shams) + two
        fit_calls = 0
        if "tact" in methods:
            fit_calls += len(self.cfg.tact.lambdas) * n["val"] * 2 * tr
        if "lora" in methods:
            fit_calls += len(self.cfg.lora.grid) * n["val"] * 2 * tr
        plan = [
            ("baseline", (n["train"] + n["val"]) * 2 * tr, per_decision),
            ("probe", n["train"] * 2, per_record),
            ("sweep", n_vec * len(self.cfg.steer.alphas) * n["val"] * 2 * tr, per_decision),
            ("fit", fit_calls + (len(methods) + two) * n["val"] * 2 * tr, per_decision),
            ("test", n_test_methods * n["test"] * 2 * tr, per_decision),
        ]
        if self.cfg.episode.enabled:
            # ~1.5 шага на эпизод (первый шаг + продолжение в «плохой» ветке)
            n_ep = (len(methods) + two) * 2 * tr * 1.5
            plan.append(("episodes", n_ep * (nm["test"] + (nm["val"] if self.cfg.episode.on_val else 0)),
                         per_step))
        df = pd.DataFrame([{"stage": s, "calls": int(c), "sec_per_call": round(t, 3),
                            "minutes": round(c * t / 60, 1)} for s, c, t in plan])
        self.log(f"estimate: ~{df['minutes'].sum():.0f} мин всего "
                 f"({per_decision:.2f} с на решение, {per_step:.2f} с на шаг эпизода, "
                 f"{per_record:.2f} с на съём активаций); повторные запуски берут готовое из кэша")
        return df

    def run(self, until: str = "test") -> "Experiment":
        if until not in STAGES:
            raise ValueError(f"until must be one of {STAGES}")
        for s in STAGES[: STAGES.index(until) + 1]:
            if s not in self.done:
                getattr(self, s)()
        return self

    # ------------------------------------------------------------------
    # отчёт
    # ------------------------------------------------------------------
    def verdicts(self) -> dict[str, G.Verdict]:
        return G.evaluate(self.state, self.cfg)

    def results_table(self, split: str | None = None):
        import pandas as pd

        split = split or ("test" if "test" in self.done else "val")
        eps = self.state["episodes"].get(split) or {}
        rows = []
        for name, s in (self.state["summaries"].get(split) or {}).items():
            p = s.get("paired")
            e = eps.get(name) or {}
            ep = e.get("paired")
            rows.append({"method": name, "success": s["success"],
                         **{f"pass^{k}": v for k, v in s["pass_k"].items()},
                         "sensitivity": s["sensitivity"], "specificity": s["specificity"],
                         "diff_vs_base": p["mean_diff"] if p else None,
                         "ci": f"[{p['ci_low']:+.3f}, {p['ci_high']:+.3f}]" if p else "",
                         "fixed": s["fixed"], "broken": s["broken"],
                         "episode": e.get("success"),
                         "ep_diff": ep["mean_diff"] if ep else None,
                         "ep_ci": f"[{ep['ci_low']:+.3f}, {ep['ci_high']:+.3f}]" if ep else "",
                         "stress": s["stress_success"], "tokens": round(s["tokens_mean"]),
                         "calls": s["model_calls_mean"], "p50_ms": round(s["latency_p50_ms"], 1)})
        return pd.DataFrame(rows)

    def probe_table(self):
        import pandas as pd

        return pd.DataFrame(self.state.get("probe_rows") or [])

    def sweep_table(self):
        import pandas as pd

        return pd.DataFrame(self.state.get("sweep_rows") or [])

    def cost_table(self, split: str = "val"):
        """Цена методов раздельно: подготовка и применение (замечание тимлида 2026-11-04).
        Подготовка: states_s — состояния базы в точке вызова на train; teacher_s — учитель (генерация
        учителя-промпта или прогон LoRA-учителя); fit_s — подгонка всех карт в закрытой форме; train_s —
        обучение градиентом выбранной конфигурации, train_grid_s — всей сетки. Подбор на val не входит.
        Применение (сплит split): задержка p50 на решение, токены и вызовы модели на решение."""
        import pandas as pd

        fitted = self.state.get("fitted") or {}
        rows = []
        for m, s in (self.state["summaries"].get(split) or {}).items():
            f = fitted.get(m.partition("@")[0]) or {}
            r = f.get("row_val" if m.endswith("@val") else "row") or {}
            cost = f.get("cost") or {}
            seen: dict[str, float] = {}
            for x in f.get("rows") or []:
                # train_id — один прогон обучения (чекпойнты эпох и сетка силы его не умножают)
                k = x.get("train_id") or x.get("adapter_id") or x.get("affine_id")
                sec = x.get("train_run_seconds", x.get("train_seconds"))
                if sec is not None and k is not None:
                    seen[k] = float(sec)
            am = self.affines_by_id.get(r["affine_id"]) if r.get("affine_id") in self.affines_by_id else None
            rows.append({"method": m, "states_s": cost.get("acts_seconds"), "teacher_s": cost.get("teacher_seconds"),
                         "fit_s": cost.get("fit_seconds"), "train_s": r.get("train_seconds"),
                         "train_grid_s": round(sum(seen.values()), 1) if seen else None,
                         "n_params": am.n_params() if am is not None else r.get("n_trainable"),
                         "p50_ms": s["latency_p50_ms"], "tokens": s["tokens_mean"], "calls": s["model_calls_mean"]})
        return pd.DataFrame(rows)

    def vs_table(self, split: str, ref: str):
        """Каждый метод против ref (не против базы): разность успеха и 95% интервал, парно по задачам
        (bootstrap, обе ветки задачи вместе); рядом — чувствительность и специфичность обоих."""
        import pandas as pd

        recs = (self.state.get("records") or {}).get(split) or {}
        sm = self.state["summaries"].get(split) or {}
        if ref not in recs:
            return pd.DataFrame()
        rows = []
        for m, r in recs.items():
            if m == ref:
                continue
            c = self.compare(r, recs[ref])
            rows.append({"method": m, "vs": ref, "diff": c["mean_diff"], "ci_low": c["ci_low"],
                         "ci_high": c["ci_high"], "success": sm[m]["success"], "sensitivity": sm[m]["sensitivity"],
                         "specificity": sm[m]["specificity"], "ref_success": sm[ref]["success"],
                         "ref_sensitivity": sm[ref]["sensitivity"], "ref_specificity": sm[ref]["specificity"]})
        return pd.DataFrame(rows)

    def kind_table(self, split: str):
        """Успех каждого метода по типу требования (меняющие и инвариантные пары; в скобках — число пар)."""
        import pandas as pd

        recs = (self.state.get("records") or {}).get(split) or {}
        kind = {t.task_id: S.requirement_kind(t) for t in self.state["splits"].get(split, [])}
        rows = []
        for m, rs in recs.items():
            by: dict[str, list[bool]] = defaultdict(list)
            for r in rs:
                if r["pair_type"] in M.MAIN_TYPES:
                    by[kind[r["task_id"]]].append(bool(r["ok"]))
            rows.append({"method": m, **{f"{k} (n={len(v) // 2})": round(float(np.mean(v)), 3)
                                         for k, v in sorted(by.items())}})
        return pd.DataFrame(rows)

    def action_table(self, split: str):
        """Доли выбранных действий у каждого метода (меняющие и инвариантные пары, обе ветки)."""
        import pandas as pd

        recs = (self.state.get("records") or {}).get(split) or {}
        rows = []
        for m, rs in recs.items():
            acts = [r["action"] for r in rs if r["pair_type"] in M.MAIN_TYPES]
            rows.append({"method": m, **{a: round(acts.count(a) / max(1, len(acts)), 3)
                                         for a in S.ACTIONS if a in acts}})
        return pd.DataFrame(rows).fillna(0.0)

    def fit_table(self, method: str):
        import pandas as pd

        return pd.DataFrame(((self.state.get("fitted") or {}).get(method) or {}).get("rows") or [])

    def _md_table(self, split: str | None = None) -> str:
        split = split or ("test" if "test" in self.done else "val")
        df = self.results_table(split)
        if df.empty:
            return ""
        cols = [c for c in ("method", "success", "sensitivity", "specificity", "diff_vs_base", "ci",
                            "fixed", "broken", "episode", "ep_diff", "tokens", "calls", "p50_ms")
                if c in df.columns and not (c in ("episode", "ep_diff") and df[c].isna().all())]
        head = "| " + " | ".join(cols) + " |"
        sep = "|" + "---|" * len(cols)
        title = (f"**Перенос, {split.split(':', 1)[1]} (разведка):**" if split.startswith("transfer:")
                 else f"**Результаты ({split}):**")
        lines = [title, "", head, sep]

        def fmt(x: Any) -> str:
            if x is None or (isinstance(x, float) and np.isnan(x)):
                return "—"
            if isinstance(x, float):
                return f"{x:.3f}"
            return str(x)

        for _, r in df[cols].iterrows():
            lines.append("| " + " | ".join(fmt(x) for x in r) + " |")
        return "\n".join(lines)

    def _update_index(self) -> None:
        sm = self.state["summaries"]
        split = "test" if "test" in sm else "val"
        b = (sm.get(split) or {}).get("baseline")
        st = (sm.get("test") or {}).get("steering")
        sel = (self.state.get("selection") or {}).get("row")
        eb = (self.state["episodes"].get(split) or {}).get("baseline")
        es = (self.state["episodes"].get(split) or {}).get("steering")
        v = self.verdicts()
        self.store.update_index({
            "run_id": self.run_id, "time": time.strftime("%Y-%m-%d %H:%M"), "name": self.cfg.name,
            "hypothesis": self.cfg.hypothesis, "model": self.cfg.model.name,
            "mode": self.cfg.decision.mode, "stages": "+".join(self.done),
            "base_success": f"{b['success']:.3f}" if b else "",
            "steer_success": (f"{st['success']:.3f}" if st else
                              (f"{sel['success']:.3f} (val)" if sel else "")),
            "paired_diff": f"{st['paired']['mean_diff']:+.3f}" if st else "",
            "ci": (f"[{st['paired']['ci_low']:+.3f}, {st['paired']['ci_high']:+.3f}]" if st else ""),
            "spec_drop": (f"{sm['test']['baseline']['specificity'] - st['specificity']:+.3f}" if st
                          else (f"{sel['spec_drop']:+.3f} (val)" if sel else "")),
            "episode_base": f"{eb['success']:.3f}" if eb else "",
            "episode_steer": f"{es['success']:.3f}" if es else "",
            "H1": v["H1"].status, "H2": v["H2"].status, "H3": v["H3"].label,
            "H4": v["H4"].label, "ALT": v["ALT"].label,
            "git": self.git["commit"], "dirty": self.git["dirty"], "notebook": self.cfg.notebook,
        })

    def report(self, conclusion: str = "", next_step: str = "", journal: bool = True) -> str:
        """Отчёт прогона: results/runs/<id>/report.md + запись в docs/JOURNAL.md."""
        v = self.verdicts()
        info = self.backend.info() if self._backend is not None else {}
        f = {"run_id": self.run_id, "hypothesis": self.cfg.hypothesis, "notebook": self.cfg.notebook,
             "model": f"{self.cfg.model.name} ({info.get('device', '?')}, {info.get('dtype', '?')})",
             "mode": self.cfg.decision.mode, "stages": self.done, "git": self.git["commit"],
             "dirty": self.git["dirty"], "notes": self.cfg.notes,
             "diff": self.cfg.diff_from_default(), "flags": list(dict.fromkeys(self.flags)),
             "table": "\n\n".join(t for t in [self._md_table()] + [
                 self._md_table(k) for k in self.state["summaries"]
                 if k.startswith("transfer:") and self.state["summaries"].get(k)] if t),
             "verdicts": v, "conclusion": conclusion,
             "next_step": next_step}
        block = J.run_entry(self.store.root, f) if journal else ""
        md = block or "\n".join([f"# {self.run_id}", f["table"]])
        extra = []
        tab = _has_tabulate()
        if self.state.get("probe_rows"):
            extra += ["", "## Probe (train)", "", self.probe_table().to_markdown(index=False)
                      if tab else self.probe_table().to_string(index=False)]
        if self.state.get("sweep_rows"):
            extra += ["", "## Sweep (val)", "", self.sweep_table().to_markdown(index=False)
                      if tab else self.sweep_table().to_string(index=False)]
        for m in (self.state.get("fitted") or {}):
            t = self.fit_table(m)
            if not t.empty:
                extra += ["", f"## Fit {m} (val)", "", t.to_markdown(index=False) if tab else t.to_string(index=False)]
        (self.dir / "report.md").write_text(md + "\n".join(extra) + "\n")
        self._save_json("verdicts.json", {k: x.to_dict() for k, x in v.items()})
        self._write_manifest()
        self._update_index()
        return md


def _map_family(name: str) -> str:
    """Как подгоняется карта метода по целям (H, D): linact — Linear-AcT, psr — PSR, иначе linmap."""
    return "linact" if name.startswith("linact") else "psr" if name == "psr" else "linmap"


def _affine_arrays(am: Any) -> dict[str, np.ndarray]:
    out = {"U": am.U, "P": am.P, "a0": am.a0}
    if am.gate_w is not None:
        out.update(gate_w=am.gate_w, gate_b=np.array([am.gate_b], np.float32))
        if am.hard_gate:
            out["hard_gate"] = np.array(True)
    return out


def _paired_dict(pe: M.PairedEstimate) -> dict[str, Any]:
    return {"mean_diff": pe.mean_diff, "ci_low": pe.ci_low, "ci_high": pe.ci_high,
            "excludes_zero": pe.excludes_zero, "n_tasks": pe.n_tasks}


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401

        return True
    except ImportError:
        return False
