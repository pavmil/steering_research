"""Experiment 26. Paired ridge weight × action specialization × KRR routing."""
from __future__ import annotations

from dataclasses import replace
from time import perf_counter

import numpy as np

from . import interventions as IV, simulator as S
from .action_stack import ALPHA, PROFILES, ActionStackExperiment, _effective_rank, _merge
from .budget import ACTIONS, _cost_rows, budget_config
from .nonlinear import Predictor, _encode, _fit_head
from .paired_objective import CUES, ObjectiveExperiment, cues, pair_map
from .search import MODEL, _run_series, _spec
from .store import sha

WEIGHTS = (0., .25, .5, 1., 2., 4., 8.)
PROFILES_26 = ("shared", "flat", "search")
KERNELS = {"krr1_a1": 1., "krr1": 1.5}


def grid_config(n, model=MODEL):
    cfg = budget_config(n, model)
    cfg.name = f"pair-grid-{n}"
    cfg.notebook = "notebooks/26_pair_grid.ipynb"
    cfg.transfer.seed = 2626
    cfg.act.alphas = [1., ALPHA]
    cfg.notes = (f"{n} вложенных пар v3. Слой 18, вес парной ошибки {WEIGHTS}, "
                 f"профили {PROFILES_26}, сила {ALPHA}, без маршрута или с KRR {KERNELS}. "
                 "На 110 парах победитель по val+LOTO в бюджете LoRA55/5 против LoRA55 "
                 "на новых типах, допуск 5 п.п. Отдельно повтор pair с весом 1.")
    return cfg


def name_for(weight, profile, kernel=None):
    if weight == 0:
        label = "original" if profile == "shared" else profile
    else:
        suffix = "" if weight == 1 else "_w" + f"{weight:g}".replace(".", "p")
        label = "pair" + suffix + ("" if profile == "shared" else "_"+profile)
    return f"route_{kernel}_{label}" if kernel else label


def _fit_map(x, target, weight, cfg):
    if weight == 0:
        c = cfg.act
        return IV.fit_affine(x, target, c.ranks[0], c.n_pcs, c.ridge, cfg.data.seed)
    return pair_map(x, target, cfg, weight)


def _specialists(x, d, gold, weight, cfg):
    # Mask targets, never drop or reorder a branch. Pair differences are then
    # computed inside each specialist, using the same design matrix as the shared map.
    masks = [gold == action for action in ACTIONS] + [~np.isin(gold, ACTIONS)]
    rank, = cfg.act.ranks
    if rank % len(masks):
        raise ValueError("rank must split evenly across actions")
    sub = replace(cfg, act=replace(cfg.act, ranks=[rank//len(masks)]))
    return [_fit_map(x, np.where(mask[:, None], d, 0.), weight, sub) for mask in masks]


class PairGridExperiment(ObjectiveExperiment):
    """Reuse the request-only decision path from 25 and the search loop from 23."""

    def _train_metadata(self):
        return dict(pair_weights=WEIGHTS, profiles={k: PROFILES[k] for k in PROFILES_26[1:]},
                    groups=[*ACTIONS, "other"], kernel_alphas=KERNELS, router=CUES)

    def _extract(self):
        self.routes, self.predictors = {}, {}
        data, elapsed = ActionStackExperiment._extract(self)
        return (*data, self._supervised_tasks()), elapsed

    def _fit_fold(self, data, excluded, extraction_s, *, weights=WEIGHTS):
        states, ok, gold, kinds, tasks = data
        keep = kinds != excluded
        if (len(keep) != 2*len(tasks) or not keep.any() or
                not np.array_equal(keep[::2], keep[1::2])):
            raise ValueError("empty train or incomplete pairs")
        c = self.cfg.act
        layer, = c.layers
        rank, = c.ranks
        start = perf_counter()
        x, gold = states[layer][keep], gold[keep]
        d = IV.contrast_targets(x, ok[keep], gold)
        shared = extraction_s + (perf_counter()-start)
        common = dict(mode="fast", layers=[layer], rank=rank, n_pcs=c.n_pcs)
        group = {}

        def save(am, weight, profile, start, extra=0.):
            key = name_for(weight, profile)
            aid = self._register_affine(am)
            self._save_affines(excluded, {aid})
            cost = shared + extra + (perf_counter()-start)
            group[key] = dict(**common, family=key, kind="map", weight=weight, profile=profile,
                              alpha=ALPHA, ids=[aid], targets=[key], effective_ranks=[_effective_rank(am)],
                              prepare_s=cost, fallback=key, kernel=None)

        for weight in weights:
            start = perf_counter()
            save(_fit_map(x, d, weight, self.cfg), weight, "shared", start)
            start = perf_counter()
            parts = _specialists(x, d, gold, weight, self.cfg)
            parts_s = perf_counter()-start
            for profile in PROFILES_26[1:]:
                start = perf_counter()
                save(_merge(parts, profile, None), weight, profile, start, parts_s)

        maps = list(group.values())
        start = perf_counter()
        space, z, y = _encode(x, d, self.cfg)
        predictor = Predictor(space, {"krr1": _fit_head("krr1", z, y, self.cfg)})
        kid = predictor.fingerprint()
        self.predictors[kid] = predictor
        folder = self.dir / "nonlinear"
        folder.mkdir(exist_ok=True)
        np.savez_compressed(folder / f"{excluded}_{kid}.npz", **predictor.arrays())
        kernel_s = perf_counter()-start
        start = perf_counter()
        active = sorted(set().union(*(cues(task.prompt(0)) for task, use in zip(tasks, keep[::2]) if use)))
        cue_s = perf_counter()-start
        for kernel, alpha in KERNELS.items():
            k = dict(**common, family=kernel, kind="kernel", weight=None, profile=None,
                     alpha=alpha, ids=[kid], targets=[kernel], effective_ranks=[int(np.linalg.matrix_rank(y))],
                     prepare_s=shared+kernel_s, kernel=kernel, fallback=None)
            group[kernel] = k
            for m in maps:
                key = name_for(m["weight"], m["profile"], kernel)
                parts = [dict(ids=r["ids"], alpha=r["alpha"], family=r["family"]) for r in (k, m)]
                aid = "route-" + sha([CUES, active, parts])
                self.routes[aid] = (active, _spec(k)["affine"], _spec(m)["affine"])
                # Charge extraction and target construction once for the complete route.
                group[key] = dict(**common, family=key, kind="route", weight=m["weight"],
                                  profile=m["profile"], alpha=1., ids=[aid], effective_ranks=[],
                                  targets=[kernel, m["family"]], active=active, components=parts,
                                  kernel=kernel, fallback=m["family"],
                                  prepare_s=m["prepare_s"]+kernel_s+cue_s)
        return group

    def _select_winners(self, rows):
        # Alpha=1 on the route spec is an unused placeholder. Break ties using
        # actual component strengths, never favor a route for its placeholder alpha.
        from .pipeline import _select
        for key, group in candidate_sets(rows).items():
            eligible = [r for r in group if r["in_budget"]]
            ordered = sorted(eligible, key=lambda r: (r["kind"] == "route", r["weight"],
                             PROFILES_26.index(r["profile"]), KERNELS.get(r["kernel"], 0.)))
            pick = _select(ordered, self.cfg.steer.max_specificity_drop, prefer="weight", key="score")
            status = "ok" if pick else ("failed_val_specificity" if eligible else "over_budget")
            self.state["fitted"]["linmap@"+key] = dict(row=pick, rows=[], selection="val+loto",
                                                       budget_s=self.limit, status=status)
            if not pick:
                self.flags.append(f"{key} пропущен на переносе ({status})")


def candidate_sets(rows):
    maps = [r for r in rows if r["kind"] == "map"]
    routes = [r for r in rows if r["kind"] == "route"]
    return dict(best_control=[r for r in maps if not r["weight"]],
                best_pair=[r for r in maps if r["weight"] and r["profile"] == "shared"],
                best_special=[r for r in maps if r["weight"] and r["profile"] != "shared"],
                best_route_control=[r for r in routes if not r["weight"]],
                best_route_pair=[r for r in routes if r["weight"] and r["profile"] == "shared"],
                best_route_special=[r for r in routes if r["weight"] and r["profile"] != "shared"],
                budget=[r for r in maps+routes if r["weight"]])


def _grid_rows(exp, n, first):
    # Diagnostic only, computed after transfer. Never pass the requirement type to the router.
    unseen = {t.task_id: S.requirement_kind(t) for t in exp.state["splits"]["transfer:unseen"]}
    for row in _cost_rows(exp, n, first):
        name = row["method"]
        if row["group"] == "unseen" and row["status"] == "ok":
            recs = exp.state["records"]["transfer:unseen"][name]
            for k in ("rating", "warranty"):
                subset = [r["ok"] for r in recs if unseen[r["task_id"]] == k]
                row[k+"_decisions"] = len(subset)
                row[k+"_success"] = np.mean(subset) if subset else np.nan
        if not row.get("family"):
            yield row
            continue
        p = exp.state["fitted"][name]["row"]
        records = exp.state["records"]["transfer:"+row["group"]]
        for field in ("kind", "weight", "profile", "fallback", "kernel"):
            row[field] = p[field]
        if p["kind"] == "route":
            fraction = np.mean([r["route_kernel"] for r in records[name]])
            row["kernel_fraction"] = fraction
            row["route_accuracy"] = fraction if row["group"] == "seen" else 1.-fraction
        controls = {"pair": "pair"}
        if p["kind"] != "kernel":
            w, profile, kernel = p["weight"], p["profile"], p["kernel"]
            controls.update(no_weight=name_for(0., profile, kernel),
                            shared=name_for(w, "shared", kernel))
            if kernel:
                controls.update(no_route=p["fallback"], kernel=kernel)
        for label, ref in controls.items():
            other = records.get("linmap@"+ref)
            if other is not None:
                diff = exp.compare(records[name], other)
                for k in ("mean_diff", "ci_low", "ci_high"):
                    row[k+"_vs_"+label] = diff[k]
        yield row


def run_grid(model=MODEL, *, root=None):
    frame, times, grid = _run_series(model, root, PairGridExperiment, grid_config, "pair_grid", _grid_rows)
    for k in ("family", "profile", "kind", "weight", "kernel", "fallback", "prepare_s", "speedup_55",
              "target_hit", "lower_bound_ok", "mean_diff_vs_lora_55", "ci_low_vs_lora_55",
              "ci_high_vs_lora_55", "mean_diff_vs_pair", "mean_diff_vs_no_weight", "mean_diff_vs_shared",
              "mean_diff_vs_no_route", "mean_diff_vs_kernel", "route_accuracy"):
        if k not in frame:
            frame[k] = np.nan
    return frame, times, grid


def selected(frame):
    return frame[frame.method.isin(["baseline", "lora", "linmap@budget", "linmap@pair",
                                    "linmap@original", "linmap@search"]) |
                 frame.method.str.startswith("linmap@best_")].copy()


def overview(frame):
    rows = selected(frame)
    keys = ["pairs", "method"]
    wide = rows.pivot(index=keys, columns="group", values="success")
    wide["balanced"] = (wide.seen+wide.unseen)/2
    return wide.join(rows[rows.group == "unseen"].set_index(keys)[
        ["family", "status", "weight", "profile", "kernel", "prepare_s", "speedup_55"]
    ]).reset_index()


def plot_grid(frame):
    """Fixed comparisons. Gaps are failed validation gates, not zero success."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.7), sharey=True, layout="constrained")
    idx = np.arange(len(WEIGHTS))
    for col, n in enumerate((55, 110, 220)):
        for ax, group in zip(axes[:, col], ("seen", "unseen")):
            table = frame[(frame.pairs == n) & (frame.group == group)].set_index("method")
            for profile, label, color in zip(PROFILES_26, ("Общая", "Равная сила", "Усилен поиск"),
                                             ("#254b82", "#00816c", "#b35319")):
                keys = ["linmap@"+name_for(w, profile) for w in WEIGHTS]
                ax.plot(idx, table.loc[keys, "success"], "o-", color=color, label=label)
            for key, label, color, line in (("lora", "LoRA", "#343333", ":"),
                                             ("linmap@krr1_a1", "KRR · 1", "#87709f", "--"),
                                             ("linmap@krr1", "KRR · 1,5", "#91568b", "-.")):
                ref = table.loc[key, "success"]
                if np.isfinite(ref):
                    ax.axhline(ref, color=color, ls=line, label=label)
            ax.set(xticks=idx, xticklabels=[f"{w:g}".replace(".", ",") for w in WEIGHTS], ylim=(0, 1.03))
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(alpha=.15)
        axes[0, col].set_title(f"{n} пар")
        axes[1, col].set_xlabel("Вес парного штрафа")
    axes[0, 0].set_ylabel("Знакомые · доля верных")
    axes[1, 0].set_ylabel("Новые · доля верных")
    axes[0, -1].legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False)
    return fig
