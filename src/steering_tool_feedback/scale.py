"""Exploratory, fixed-config learning curve for notebook 19. Never opens test."""
from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import interventions as IV
from . import simulator as S
from .config import ExperimentConfig
from .pipeline import Experiment, _select
from .store import sha

METHODS = ("baseline", "linmap", "linmap_mix", "lora")
SIZES = (55, 110, 220)


def scale_config(n: int, model: str) -> ExperimentConfig:
    if n not in SIZES:
        raise ValueError(n)
    return ExperimentConfig.make(
        name=f"scale-{n}", hypothesis="explore", notebook="notebooks/19_scale.ipynb",
        notes=f"{n} вложенных пар v3. Фиксированные настройки из 16. linmap_mix с фактами без генерации.",
        overrides={"model.name": model, "data.n_tasks": 160, "data.seed": 0, "data.generator": "v3",
                   "data.extra_train_pairs": n - 55, "eval.methods": list(METHODS),
                   "act.teacher": "facts", "act.select": "val",
                   "act.layers": [6 if model == "mock" else 18], "act.ranks": [8], "act.alphas": [1.5],
                   "lora.grid": [{"lr": 3e-4, "epochs": 2}], "lora.rank": 8,
                   "episode.enabled": False, "transfer.seed": 1010, "transfer.n_tasks": 200})


class ScaleExperiment(Experiment):
    def check_data(self, n: int) -> dict:
        self._need("data")
        train = self._supervised_tasks()
        if len(train) != n or any(t.pair_type != "changing" for t in train):
            raise ValueError("unexpected supervised train set")
        c = self.cfg.transfer
        groups = S.build_transfer_set(c.n_tasks, c.seed, tuple(c.seen), tuple(c.unseen))
        occupied = set()
        for name, group in {**self.state["splits"], **groups}.items():
            ids = {sha(t.prompt(b)) for t in group for b in (0, 1)}
            if len(ids) != 2 * len(group) or occupied.intersection(ids):
                raise ValueError(f"duplicate branch in {name}")
            occupied.update(ids)
        manifest = {"train": [(t.task_id, S.signature(t)) for t in train],
                    "eval": {k: sha([(t.task_id, S.signature(t)) for t in group])
                             for k, group in {"val": self._tasks("val"), **groups}.items()}}
        self._save_json("curve_data.json", manifest)
        return manifest

    def _collect(self, examples, layer, teacher=False):
        states, ok = [], []
        make = self._teacher()[1] if teacher else None
        for t, b in examples:
            p = self._prompt(t, b)
            if make:
                p = make(p)
            action, h = self.backend.score_call_point(p, layer)
            states.append(h)
            ok.append(S.score_action(action, t.branch(b)))
        return np.stack(states), ok

    def prepare(self) -> dict:
        """One base extraction, charged in FULL to each standalone map. No eval in timers."""
        self._need("data")
        self.store.cache_root = self.dir / "cache"
        self._caches()  # load model once per size, outside timers
        layer, = self.cfg.act.layers
        rank, = self.cfg.act.ranks
        alpha, = self.cfg.act.alphas
        start = time.perf_counter()
        examples = [(t, b) for t in self._supervised_tasks() for b in (0, 1)]
        h, ok = self._collect(examples, layer)
        gold = [sorted(t.branch(b).allowed_actions)[0] for t, b in examples]
        contrast = IV.contrast_targets(h, ok, gold)
        base_s = time.perf_counter() - start
        teacher_start = time.perf_counter()
        ht, tok = self._collect(examples, layer, teacher=True)
        mix = IV.mix_targets(IV.teacher_targets(h, ht, tok), contrast, tok)
        teacher_s = time.perf_counter() - teacher_start
        params, costs = {}, {}
        for name, kind, delta, extra in (("linmap", "contrast", contrast, 0.),
                                         ("linmap_mix", "mix", mix, teacher_s)):
            start = time.perf_counter()
            am = self._fit_map(name, kind, h, delta, rank)
            aid = self._register_affine(am)
            self._save_affines(name, {aid})
            fit_s = time.perf_counter() - start
            params[name] = dict(affine_id=aid, layer=layer, rank=rank, alpha=alpha)
            costs[name] = dict(n_examples=len(examples), base_s=base_s, teacher_s=extra, fit_s=fit_s,
                               prepare_s=base_s + extra + fit_s, base_accuracy=float(np.mean(ok)))
        costs["linmap_mix"]["teacher_accuracy"] = float(np.mean(tok))
        self._save_json("preparation.json", costs)
        self._prompts.clear()  # charge tokenization to both methods
        start = time.perf_counter()
        keys, sft = self._sft_examples()
        if keys != [(t.task_id, b) for t, b in examples]:
            raise ValueError("LoRA and steering training branches differ")
        entry, = self.cfg.lora.grid
        path = self.dir / "lora"
        info = self.backend.train_adapter(sft, self.cfg.lora, entry["lr"], entry["epochs"], str(path))
        costs["lora"] = dict(prepare_s=time.perf_counter() - start, **info)
        params["lora"] = dict(adapter_id=sha([self.run_id, keys]), path=str(path), **entry,
                              train_seconds=info["train_seconds"], n_examples=len(sft))
        self._save_json("preparation.json", costs)
        self.state["fitted"] = {m: {"row": row, "cost": costs[m]} for m, row in params.items()}
        self._write_manifest(backend=self.backend.info())
        self._mark("prepare")
        return costs

    def validate_fixed(self):
        """One prespecified candidate per method. Apply the standard specificity filter on val."""
        self._need("prepare")
        base = self.evaluate("baseline", "val")
        self.state["records"] = {"val": {"baseline": base}}
        summaries = self.state["summaries"]["val"]
        summaries["baseline"] = self.summarize(base)
        self._val_compare()
        for m, f in self.state["fitted"].items():
            row = self._row(summaries[m], summaries["baseline"], **f["row"])
            f["rows"] = [row]
            f["row"] = _select([row], self.cfg.steer.max_specificity_drop,
                               prefer="lr" if m == "lora" else "alpha")
            if f["row"] is None:
                f["reason"] = "падение специфичности на val сверх допуска"
                self.flags.append(f"{m} пропущен на переносе — {f['reason']}")
        self._save_json("fitted.json", self.state["fitted"])
        self._mark("fit")


def _rows(exp, n, costs, first):
    """Paired intervals over the same tasks, separately for both transfer groups."""
    for group in ("seen", "unseen"):
        split = "transfer:" + group
        recs = exp.state["records"][split]
        for m in METHODS:
            result = exp.state["summaries"][split].get(m, {})
            row = dict(run_id=exp.run_id, pairs=n, group=group, method=m,
                       prepare_min=costs[m]["prepare_s"] / 60 if m in costs else 0.,
                       status="ok" if result else "failed_val_specificity")
            for key in ("success", "sensitivity", "specificity", "latency_p50_ms", "latency_p95_ms"):
                row[key] = result.get(key)
            if result and m in ("linmap", "linmap_mix"):
                for label, ref, seconds in (("same", recs.get("lora"), costs["lora"]["prepare_s"]),
                                            ("55", first[group], first["seconds"])):
                    row[f"speedup_vs_lora_{label}"] = seconds / costs[m]["prepare_s"]
                    if ref:
                        cmp = exp.compare(recs[m], ref)
                        for key in ("mean_diff", "ci_low", "ci_high"):
                            row[f"{key}_vs_lora_{label}"] = cmp[key]
            yield row


def run_curve(model="Qwen/Qwen3-1.7B", *, root: Path | None = None):
    rows, previous, first = [], None, {}
    for n in SIZES:
        exp = ScaleExperiment(scale_config(n, model), root=root, verbose=False)
        exp.data()
        manifest = exp.check_data(n)
        if previous is None:
            out = exp.store.results / "scale" / exp.run_id
            out.mkdir(parents=True)
        elif (previous["eval"] != manifest["eval"] or
              previous["train"] != manifest["train"][:len(previous["train"])]):
            raise ValueError("training sets not nested or evaluation changed")
        previous = manifest
        costs = exp.prepare()
        exp.validate_fixed()
        exp.transfer()
        if not first:
            first = {g: exp.state["records"]["transfer:" + g].get("lora") for g in ("seen", "unseen")}
            first["seconds"] = costs["lora"]["prepare_s"]
        rows.extend(_rows(exp, n, costs, first))
        frame = pd.DataFrame(rows)
        frame.to_csv(out / "curve.tmp", index=False)
        (out / "curve.tmp").replace(out / "curve.csv")
        times = ", ".join(f"{m} {v['prepare_s']/60:.2f} мин" for m, v in costs.items())
        exp.report(conclusion=f"Разведка, {n} пар. Подготовка с нуля — {times}. Сводка {out}/curve.csv.",
                   next_step="Сопоставить затраты, успех, чувствительность и специфичность отдельно по типам.")
        print(f"{n} пар готовы · {times}", flush=True)
        del exp
        gc.collect()
    print(out / "curve.csv")
    return frame


def plot_curve(frame):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(11, 4), layout="constrained")
    for ax, group, title in zip(axes, ("seen", "unseen"), ("Знакомые типы", "Новые типы")):
        subset = frame[frame.group == group]
        ax.axhline(subset[subset.method == "baseline"].success.iloc[0],
                   color="0.5", ls="--", label="База")
        for method, color, marker in (("linmap", "#00796b", "o"), ("linmap_mix", "#3256b5", "s"),
                                      ("lora", "#bb4b12", "^")):
            data = subset[subset.method == method]
            ax.plot(data.prepare_min, data.success, marker=marker, color=color, label=method)
            for point in data.itertuples():
                if point.status == "ok":
                    ax.annotate(str(point.pairs), (point.prepare_min, point.success),
                                xytext=(3, 5), textcoords="offset points", color=color, fontsize=8)
        ax.set(title=title, xlabel="Подготовка с нуля, мин", ylim=(-.01, 1.06))
        ax.set_xscale("log")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=.18)
    axes[0].set_ylabel("Доля верных действий")
    axes[1].legend(loc="lower right", frameon=False)
    return fig
