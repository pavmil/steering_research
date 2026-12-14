"""Notebook 21. Learn an error gate using train pairs only, then freeze it inside the hook."""
from __future__ import annotations

from dataclasses import replace
from time import perf_counter

import numpy as np

from . import interventions as IV
from . import simulator as S
from .pipeline import _select
from .scale import scale_config
from .search import MODEL, SearchExperiment, _csv, _rows, _run_series, _spec
from .store import sha

# Factorial ablation followed by two exploratory gates. Weights apply to zero-delta targets.
FAMILIES = {"plain": (1, None), "gate": (1, "ridge"), "weight": (4, None),
            "both": (4, "ridge"), "paired": (4, "paired"), "es": (4, "es")}
RULES = {"val31": "small_success", "val121": "success", "loto": "score", "protect": "utility"}


def selective_config(n, model=MODEL):
    cfg = scale_config(n, model)
    cfg.name = f"selective-{n}"
    cfg.notebook = "notebooks/21_selective.ipynb"
    cfg.notes = (f"{n} пар. Гейт ошибки, вес верных решений 1 или 4. Val 31 + 90, seed 2100–2102. "
                 "Отбор val и val+loto. ES только для гейта.")
    cfg.eval.methods = ["baseline", "linmap", "lora"]
    cfg.act.alphas = [1., 1.5, 2.]
    cfg.act.select = "val+loto"
    cfg.transfer.seed = 2121
    cfg.act.teacher = "none"
    return cfg


def extra_validation(kinds):
    """Draw a fixed, balanced set of known requirement types independent of all train sizes."""
    out = {}
    for i, kind in enumerate(kinds):
        pool = S.build_transfer_set(220, 2100+i, seen=(kind,), unseen=(kind,))["seen"]
        group = []
        for pair_type, count in (("changing", 20), ("invariant", 10)):
            group.extend([t for t in pool if t.pair_type == pair_type][:count])
        if len(group) != 30:
            raise ValueError(f"insufficient validation tasks for {kind}")
        out[kind] = [replace(t, task_id=f"dev{i}_{t.task_id}") for t in group]
    return out


def _linear_scores(h, wrong):
    """Return two rows [w, bias] on raw hidden states. Positive predicts an error."""
    from sklearn.linear_model import Ridge

    x = np.asarray(h, dtype=float)
    mean, std = x.mean(0), x.std(0) + 1e-6
    z = (x - mean) / std
    y = np.asarray(wrong, dtype=bool)
    if len(y) % 2 or len(y) != len(x) or y.all() or not y.any():
        raise ValueError("need whole pairs and both error classes")
    model = Ridge(alpha=0.1 * x.shape[1]).fit(z, y.astype(float))
    # Direction from matched cases. Each pair contributes one error minus one success.
    mask = np.repeat(y[::2] != y[1::2], 2)
    if not mask.any():
        raise ValueError("no train pairs with one correct and one incorrect decision")
    direction = (z[mask & y] - z[mask & ~y]).mean(0)
    scores = []
    for w in (model.coef_, direction):
        v = z @ w
        gap = v[y].mean() - v[~y].mean()
        if abs(gap) < 1e-10:
            raise ValueError("degenerate gate direction")
        raw = w / (std * gap)
        offset = -(v[y].mean() + v[~y].mean()) / (2 * gap) - mean @ raw
        scores.append(np.r_[raw, offset])
    return np.stack(scores)


def _es_gate(h, wrong, scores, seed):
    """Small derivative-free search on out-of-fold error scores. No model forward in the loop."""
    rng = np.random.default_rng(seed)
    features = np.ones((len(h), 3))
    for fold in np.array_split(rng.permutation(len(h)//2), 3):
        valid = np.repeat(np.isin(np.arange(len(h)//2), fold), 2)
        coef = _linear_scores(h[~valid], wrong[~valid])
        features[valid, :2] = h[valid] @ coef[:, :-1].T + coef[:, -1]
    theta = np.array([.5, .5, 0.])
    for _ in range(20):
        noise = rng.standard_normal((24, 3))
        opened = features @ (theta + .2 * noise).T > 0
        # Balanced accuracy of detecting base mistakes, not a simulator reward on val.
        reward = .5 * (opened[wrong].mean(0) + 1 - opened[~wrong].mean(0))
        z = (reward - reward.mean()) / (reward.std() + 1e-8)
        theta += .08 * (z @ noise) / len(z)
    params = theta[:2] @ scores
    params[-1] += theta[-1]
    return params, theta.tolist()


def _train(h, ok, gold, cfg):
    """Called independently for full train and each held-out requirement. Inputs are paired."""
    start = perf_counter()
    d = IV.contrast_targets(h, ok, gold)
    contrast_s = perf_counter() - start
    maps, fits = {}, {}
    for weight in (1, 4):
        start = perf_counter()
        weights = None if weight == 1 else np.where(ok, weight, 1.)
        maps[weight] = IV.fit_affine(h, d, cfg.act.ranks[0], cfg.act.n_pcs, cfg.act.ridge,
                                     cfg.data.seed, sample_weight=weights)
        fits[weight] = contrast_s + perf_counter() - start
    start = perf_counter()
    scores = _linear_scores(h, ~ok)
    gate_s = perf_counter() - start
    start = perf_counter()
    es, theta = _es_gate(h, ~ok, scores, cfg.data.seed)
    es_s = perf_counter() - start
    gates = {"ridge": scores[0], "paired": scores[1], "es": es}
    for name, (weight, gate) in FAMILIES.items():
        am, seconds = maps[weight], fits[weight]
        if gate:
            w = gates[gate].astype(np.float32)
            am = replace(am, gate_w=w[:-1], gate_b=float(w[-1]), hard_gate=True)
            seconds += gate_s + (es_s if gate == "es" else 0.)
        yield name, am, seconds, (theta if gate == "es" else None)


def _stats(exp, recs, base, bs):
    result = exp.summarize(recs, base)
    return exp._row(result, bs, decisions=2 * result["n_pairs"])


def _pick(candidates, key, tol):
    # Only the 31-pair control uses the old split for selection. Never tune on transfer.
    if key == "small_success":
        candidates = [r for r in candidates if r["small_spec_drop"] <= tol+1e-12]
        chosen = max(candidates, key=lambda r: (r[key], -r["alpha"]), default=None)
        return chosen if chosen and chosen["spec_drop"] <= tol+1e-12 else None
    return _select(candidates, tol, key=key)


class SelectiveExperiment(SearchExperiment):
    def check_data(self, n):
        manifest = super().check_data(n)
        splits = self.state["splits"]
        self.old_ids = {t.task_id for t in splits["val"]}
        self.folds = extra_validation(self.cfg.act.loto_kinds)
        extra = [t for group in self.folds.values() for t in group]
        transfer = S.build_transfer_set(self.cfg.transfer.n_tasks, self.cfg.transfer.seed)
        occupied = {sha(t.prompt(b)) for group in [*splits.values(), *transfer.values()]
                    for t in group for b in (0, 1)}
        new = {sha(t.prompt(b)) for t in extra for b in (0, 1)}
        if len(new) != 2 * len(extra) or occupied & new:
            raise ValueError("validation branch overlaps train, val, test or transfer")
        splits["val"] = [*splits["val"], *extra]
        manifest["eval"]["expanded"] = sha([(t.task_id, S.signature(t)) for t in splits["val"]])
        stats = self.state["data_summary"]
        stats["pilot_val"] = stats["splits"]["val"]
        stats["splits"]["val"] = len(splits["val"])
        stats["data_hash"] = sha([stats["data_hash"], manifest["eval"]["expanded"]])
        self.state["tasks"].extend(extra)
        audit = S.audit(self.state["tasks"])
        if not audit.ok:
            raise ValueError(str(audit))
        stats.update(n_tasks=len(self.state["tasks"]), by_type=audit.by_pair_type, by_domain=audit.by_domain)
        for t in extra:
            k = t.critical_step_position
            stats["by_position"][k] = stats["by_position"].get(k, 0) + 1
        self._save_json("data.json", stats)
        self._save_json("curve_data.json", manifest)
        self._save_json("validation_split.json", {k: [t.task_id for t in v] for k, v in self.folds.items()})
        return manifest

    def _fit_variants(self, h, ok, gold, kinds, excluded, base_s):
        keep = kinds != excluded
        if not np.array_equal(keep[::2], keep[1::2]):
            raise ValueError("fold split a pair")
        result = {}
        for name, am, fit_s, theta in _train(h[keep], ok[keep], gold[keep], self.cfg):
            start = perf_counter()
            aid = self._register_affine(am)
            self._save_affines(f"selective_{excluded}", {aid})
            result[name] = dict(layers=self.cfg.act.layers, rank=am.rank, n_pcs=am.info["n_pcs"],
                                effective_ranks=[int(np.linalg.matrix_rank(am.U))], targets=[name],
                                ids=[aid], prepare_s=base_s+fit_s+(perf_counter()-start),
                                family=name, weight=FAMILIES[name][0], gate=FAMILIES[name][1], es_theta=theta)
        return result

    def search(self, ref):
        self._begin_search(ref)
        start = perf_counter()
        tasks = self._supervised_tasks()
        examples = [(t, b) for t in tasks for b in (0, 1)]
        hs, ok = self._states(examples, False)
        h = hs[self.cfg.act.layers[0]]
        ok = np.array(ok, bool)
        gold = np.array([sorted(t.branch(b).allowed_actions)[0] for t, b in examples])
        kinds = np.repeat([S.requirement_kind(t) for t in tasks], 2)
        base_s = perf_counter() - start
        variants = {k: self._fit_variants(h, ok, gold, kinds, k, base_s) for k in ("full", *self.folds)}
        self._save_json("variants.json", variants)
        fitted_s = perf_counter() - start
        base = self.evaluate("baseline", "val")
        bs = self.summarize(base)
        self.state["records"] = {"val": {"baseline": base}}
        self.state["summaries"]["val"]["baseline"] = bs
        small = [r for r in base if r["task_id"] in self.old_ids]
        fold_base = [r for r in base if r["task_id"] not in self.old_ids]
        small_bs, fold_bs = self.summarize(small), self.summarize(fold_base)
        for k, group in self.folds.items():
            self.state["splits"][f"loto:{k}"] = group
        rows = []
        for name, params in variants["full"].items():
            for alpha in self.cfg.act.alphas:
                t0 = perf_counter()
                recs = self.evaluate("linmap", "val", write=False, **_spec(dict(params, alpha=alpha)))
                original = [r for r in recs if r["task_id"] in self.old_ids]
                held = []
                for k in self.folds:
                    spec = _spec(dict(variants[k][name], alpha=alpha))
                    held.extend(self.evaluate("linmap", f"loto:{k}", write=False, **spec))
                metrics = _stats(self, recs, base, bs)
                old = _stats(self, original, small, small_bs)
                loto = _stats(self, held, fold_base, fold_bs)
                score = .5 * (metrics["success"] + loto["success"])
                utility = score - .5 * (metrics["broken"]/metrics["decisions"] + loto["broken"]/loto["decisions"])
                row = dict(**params, **metrics, alpha=alpha, score=score, utility=utility,
                           val_s=perf_counter()-t0)
                for prefix, part in (("small", old), ("loto", loto)):
                    row.update({f"{prefix}_{key}": value for key, value in part.items()})
                rows.append(row)
                _csv(self.dir / "grid.csv", rows)
        times = dict(base_s=base_s, fit_with_folds_s=fitted_s, search_s=perf_counter()-start,
                     val_s=sum(r["val_s"] for r in rows))
        self._save_json("timing.json", times)
        self.state["fitted"] = {}
        self._keep("linmap@original", [r for r in rows if r["family"] == "plain" and r["alpha"] == 1.5])
        for name in FAMILIES:
            self._choose(name, [r for r in rows if r["family"] == name], "score")
        for name, key in RULES.items():
            self._choose(name, rows, key)
        self._finish_search(ref, base, bs)
        return times, rows

    def _choose(self, label, rows, key):
        chosen = _pick(rows, key, self.cfg.steer.max_specificity_drop)
        self.state["fitted"]["linmap@" + label] = dict(row=chosen, rows=rows if label in FAMILIES else [],
                                                       selection=key)
        if chosen is None:
            self.flags.append(f"{label} пропущен на переносе по допуску специфичности")


def _diagnostics(recs, base, gated):
    """Align decisions by branch. Labels are only used here after inference."""
    prior = {(r["task_id"], r["branch"]): r["ok"] for r in base}
    correct = np.array([prior[r["task_id"], r["branch"]] for r in recs], bool)
    ok = np.array([r["ok"] for r in recs], bool)
    order = np.array(["place_order" in r["allowed"] for r in recs], bool)
    result = dict(fixed=int((~correct & ok).sum()), broken=int((correct & ~ok).sum()),
                  can_order=int(order.sum()), missed_order=int((order & ~ok).sum()),
                  bad_order=int(sum(not r["ok"] and r["action"] == "place_order" for r in recs)))
    if gated:
        if not all(r["hook_changed"] in (0, 1) for r in recs):
            raise ValueError("hard-gate activation was not recorded")
        opened = np.array([r["hook_changed"] for r in recs], bool)
        result.update(open_rate=opened.mean(), open_on_correct=opened[correct].mean() if correct.any() else None,
                      open_on_error=opened[~correct].mean() if not correct.all() else None)
    return result


def _selective_rows(exp, n, first):
    for row in _rows(exp, n, first):
        name = row["method"]
        if row["status"] == "ok":
            params = exp.state["fitted"].get(name, {}).get("row") or {}
            records = exp.state["records"]["transfer:" + row["group"]]
            for k in ("family", "gate", "weight", "score", "utility"):
                row[k] = params.get(k)
            row.update(_diagnostics(records[name], records["baseline"], params.get("gate")))
            for ref in ("original", "plain", "weight", "both", "val31", "val121", "loto"):
                if "mean_diff_vs_" + ref in row:
                    continue
                other = records.get("linmap@" + ref)
                if other:
                    diff = exp.compare(records[name], other)
                    for key in ("mean_diff", "ci_low", "ci_high"):
                        row[f"{key}_vs_{ref}"] = diff[key]
        yield row


def run_selective(model=MODEL, *, root=None):
    frame, durations, candidates = _run_series(
        model, root, SelectiveExperiment, selective_config, "selective", _selective_rows)
    # Keep notebook tables renderable even if every gated candidate failed specificity.
    for field in ("open_rate", "open_on_correct", "open_on_error", "alpha", "speedup_55", "speedup_same",
                  "mean_diff_vs_original", "ci_low_vs_original", "ci_high_vs_original",
                  "mean_diff_vs_lora_55", "ci_low_vs_lora_55", "ci_high_vs_lora_55"):
        if field not in frame:
            frame[field] = np.nan
    return frame, durations, candidates


def plot_selective(frame):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    variants = [("linmap@original", "Исходная карта"), ("linmap@gate", "Гейт"),
                ("linmap@weight", "Вес ×4"), ("linmap@both", "Вес ×4 и гейт"),
                ("linmap@paired", "Вес ×4 и парный гейт"), ("linmap@es", "Вес ×4 и ES"),
                ("lora", "LoRA")]
    for col, group in enumerate(("seen", "unseen")):
        for i, (method, label) in enumerate(variants):
            part = frame[(frame.group == group) & (frame.method == method)]
            for ax, metric in zip(axes[:, col], ("success", "broken")):
                ax.plot(part.pairs, part[metric], color=("#8592a0", "#2d6cb0", "#a76012", "#008451",
                        "#9550a5", "#c23134", "#152637")[i], ls="--" if i in (0, 6) else "-",
                        marker="osD^v+x"[i], label=label)
                ax.set(xticks=[55, 110, 220], xlabel="Обучающих пар")
                ax.grid(alpha=.15)
        axes[0, col].yaxis.set_major_formatter(PercentFormatter(1))
        axes[0, col].set_title("Знакомые требования" if col == 0 else "Новые требования")
        for ax in axes[:, col]:
            ax.set_ylim(bottom=0)
    axes[0, 0].set_ylabel("Доля верных действий")
    axes[1, 0].set_ylabel("Испорченных решений из 200")
    axes[0, 1].legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False)
    return fig
