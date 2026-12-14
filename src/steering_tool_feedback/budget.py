"""Experiment 22. Matched 2³ controls plus cost-constrained selection on val + LOTO."""
from __future__ import annotations

from itertools import product
from time import perf_counter

import numpy as np

from . import interventions as IV
from . import simulator as S
from .pipeline import _select
from .search import MODEL, _csv, _rows, _run_series, _spec, load_reference
from .selective import SelectiveExperiment, _diagnostics, _stats, selective_config

# Four disjoint groups, equal total rank to the reference.
ACTIONS = ("place_order", "search_alternative", "ask_user")
FAMILIES = {"original": (False, False), "action": (True, False),
            "contrast": (False, True), "joint": (True, True)}
MODES = ("full", "fast")
SPEED = 5.
MARGIN = .05


def budget_config(n, model=MODEL):
    cfg = selective_config(n, model)
    cfg.name = f"budget-{n}"
    cfg.notebook = "notebooks/22_budget.ipynb"
    cfg.transfer.seed = 2222
    cfg.notes = (f"{n} пар v3. Специализация × контраст × первый токен на train. "
                 "Контроли α=1.5, отбор val+LOTO при времени ≤ LoRA55/5. "
                 "Основная проверка на 110 парах, общий победитель против LoRA55, допуск 5 п.п.")
    return cfg


def first_token_states(backend, prompt, layers):
    """Approximate TRAIN decisions only. Same prefill and call point as score_call_points."""
    import torch
    from .steering import ActivationRecorder

    names = backend._candidates()
    first = [ids[0] for ids in names.values()]
    if len(set(first)) != len(first):
        raise ValueError("ambiguous first action tokens")
    ids = prompt.prepared.input_ids
    with backend._adapter_ctx(None), torch.no_grad():
        prefix = backend._system_prefix(ids, prompt.messages, prompt.tools, None)
        with ActivationRecorder(backend.model, layers, last_only=True) as rec:
            out = backend._forward_from(ids + backend._prefix_ids(), prefix,
                                        use_cache=True, logits_to_keep=1)
        winner = int(out.logits[0, -1, first].float().argmax().item())
    return list(names)[winner], {layer: rec.raw(layer)[-1].copy() for layer in layers}


def _first_token(backend, prompt, layer):
    action, states = first_token_states(backend, prompt, [layer])
    return action, states[layer]


def _targets(h, ok, gold, pred, contrast):
    if not contrast:
        return IV.contrast_targets(h, ok, gold)
    # Use a shared direction for each confusion (predicted action -> desired action).
    # If there is no correct example of the requested action, use its labelled train
    # states. No label, prediction or activation comes from outside this training fold.
    x = np.asarray(h, dtype=float)
    delta = np.zeros_like(x)
    for a in np.unique(gold[~ok]):
        dest = (gold == a) & ok
        if not dest.any():
            dest = gold == a
        target = x[dest].mean(0)
        for b in np.unique(pred[(gold == a) & ~ok]):
            source = (pred == b) & ~ok
            delta[source & (gold == a)] = target - x[source].mean(0)
    return delta


def action_parts(h, delta, gold, rank, cfg):
    """Three named action maps followed by a fourth map for the remaining actions."""
    masks = [gold == action for action in ACTIONS] + [~np.isin(gold, ACTIONS)]
    if rank % len(masks):
        raise ValueError("rank must split evenly across action groups")
    return [IV.fit_affine(h, np.where(mask[:, None], delta, 0.), rank // len(masks),
                          cfg.act.n_pcs, cfg.act.ridge, cfg.data.seed) for mask in masks]


def fit_map(h, ok, gold, pred, family, cfg):
    """One-vs-rest corrections, added algebraically. No action router at inference."""
    specialized, contrast = FAMILIES[family]
    delta = _targets(h, ok, gold, pred, contrast)
    rank, = cfg.act.ranks

    if not specialized:
        return IV.fit_affine(h, delta, rank, cfg.act.n_pcs, cfg.act.ridge, cfg.data.seed)
    parts = action_parts(h, delta, gold, rank, cfg)
    return IV.AffineMap(np.hstack([p.U for p in parts]), np.vstack([p.P for p in parts]),
                        sum(p.a0 for p in parts), {"n_pcs": parts[0].info["n_pcs"], "rank": rank})


def _winner(rows, limit, tol):
    allowed = [r for r in rows if r["prepare_s"] <= limit]
    # Stable ties after score and alpha: cheapest measured preparation then fixed name.
    return _select(sorted(allowed, key=lambda r: (r["prepare_s"], r["family"], r["mode"])),
                   tol, key="score")


def _label(family, mode):
    return family if mode == "full" else "fast_" + family


class BudgetExperiment(SelectiveExperiment):
    def evaluate(self, method, *args, **kwargs):
        recs = super().evaluate(method, *args, **kwargs)
        if method == "linmap" and any(r["hook_applied"] != 1 or
                                      r["positions_source"] in (None, "counter") for r in recs):
            raise RuntimeError("affine hook missed action point or used the position counter")
        return recs

    def _collect_train(self, mode):
        # Charge tokenization and system prefill separately to both extraction methods.
        self._prompts.clear()
        if self.cfg.model.name != "mock":
            self.backend._sys_cache.clear()
            self.backend._sys_ids.clear()
        layer, = self.cfg.act.layers
        start = perf_counter()
        tasks = self._supervised_tasks()
        h, ok, gold, pred = [], [], [], []
        for t, b in product(tasks, (0, 1)):
            prompt = self._prompt(t, b)
            if mode == "fast" and self.cfg.model.name != "mock":
                action, state = _first_token(self.backend, prompt, layer)
            else:
                action, states = self.backend.score_call_points(prompt, [layer])
                state = states[layer]
            h.append(state)
            pred.append(action)
            ok.append(S.score_action(action, t.branch(b)))
            gold.append(sorted(t.branch(b).allowed_actions)[0])
        x = (np.stack(h), np.array(ok, bool), np.array(gold), np.array(pred),
             np.repeat([S.requirement_kind(t) for t in tasks], 2))
        return x, perf_counter() - start

    def _fit_group(self, data, excluded, mode, base_s):
        h, ok, gold, pred, kinds = data
        keep = kinds != excluded
        if not keep.any() or not np.array_equal(keep[::2], keep[1::2]):
            raise ValueError("empty train or incomplete pairs")
        group = {}
        for family in FAMILIES:
            start = perf_counter()
            am = fit_map(h[keep], ok[keep], gold[keep], pred[keep], family, self.cfg)
            aid = self._register_affine(am)
            self._save_affines(f"{mode}_{excluded}", {aid})
            cost = base_s + (perf_counter() - start)
            # P rows across specialists need not be orthogonal. Use a small QR factorization.
            ru = np.linalg.qr(am.U.astype(float), mode="r")
            rp = np.linalg.qr(am.P.T.astype(float), mode="r")
            sv = np.linalg.svd(ru @ rp.T, compute_uv=False)
            group[family] = dict(family=family, mode=mode, layers=self.cfg.act.layers,
                                 rank=am.rank, n_pcs=am.info["n_pcs"], ids=[aid],
                                 effective_ranks=[int((sv > sv[0] * 1e-6).sum())],
                                 targets=[_label(family, mode)], prepare_s=cost)
        return group

    def _choose_budget(self, key, rows, constrained):
        tol = self.cfg.steer.max_specificity_drop
        limit = self.limit if constrained else float("inf")
        pick = _winner(rows, limit, tol)
        status = "ok" if pick else ("over_budget" if not any(
            r["prepare_s"] <= limit for r in rows) else "failed_val_specificity")
        self.state["fitted"]["linmap@" + key] = dict(row=pick, rows=[], selection="val+loto",
                                                       budget_s=self.limit if constrained else None, status=status)
        if pick is None:
            self.flags.append(f"{key} пропущен на переносе ({status})")

    def search(self, ref):
        self._begin_search(ref)
        # Synthetic timings are never interpreted as experimental speedups.
        self.limit = (load_reference(self.store.results, 55)["prepare_s"] / SPEED
                      if ref else 136.)
        start = perf_counter()
        variants, cost, actions = {}, {}, {}
        # Alternate extraction order by train size. Each path is timed independently.
        order = MODES[::-1] if len(self._supervised_tasks()) == 110 else MODES
        for mode in order:
            data, cost[mode] = self._collect_train(mode)
            actions[mode] = data[3].tolist()
            variants[mode] = {k: self._fit_group(data, k, mode, cost[mode])
                              for k in ("full", *self.folds)}
        fitted_s = perf_counter() - start
        agreement = float(np.mean(np.array(actions["full"]) == np.array(actions["fast"])))
        self._save_json("train_scoring.json", dict(actions=actions, agreement=agreement,
                        order=order, cost_s=cost, budget_s=self.limit, groups=[*ACTIONS, "other"]))
        self._save_json("variants.json", variants)
        base = self.evaluate("baseline", "val")
        bs = self.summarize(base)
        self.state["records"] = {"val": {"baseline": base}}
        self.state["summaries"]["val"]["baseline"] = bs
        fold_base = [r for r in base if r["task_id"] not in self.old_ids]
        fold_bs = self.summarize(fold_base)
        for k, group in self.folds.items():
            self.state["splits"][f"loto:{k}"] = group
        rows = []
        grid = list(product(MODES, FAMILIES, self.cfg.act.alphas))
        np.random.default_rng(self.cfg.data.seed + len(self._supervised_tasks())).shuffle(grid)
        for mode, name, alpha in grid:
            t0 = perf_counter()
            params = dict(variants[mode]["full"][name], alpha=alpha)
            recs = self.evaluate("linmap", "val", write=False, **_spec(params))
            held = []
            for k in self.folds:
                spec = _spec(dict(variants[mode][k][name], alpha=alpha))
                held.extend(self.evaluate("linmap", f"loto:{k}", write=False, **spec))
            val = _stats(self, recs, base, bs)
            loto = _stats(self, held, fold_base, fold_bs)
            rows.append(dict(**params, **val, score=.5*(val["success"] + loto["success"]),
                             budget_s=self.limit, in_budget=params["prepare_s"] <= self.limit,
                             val_s=perf_counter()-t0, **{"loto_"+k: v for k, v in loto.items()}))
            _csv(self.dir / "grid.csv", rows)
        times = dict(full_s=cost["full"], fast_s=cost["fast"], agreement=agreement,
                     budget_s=self.limit, fit_with_folds_s=fitted_s,
                     val_s=sum(r["val_s"] for r in rows), search_s=perf_counter()-start)
        self._save_json("timing.json", times)
        self.state["fitted"] = {}
        for mode, name in product(MODES, FAMILIES):
            fixed = [r for r in rows if (r["mode"], r["family"], r["alpha"]) == (mode, name, 1.5)]
            self._keep("linmap@" + _label(name, mode), fixed)
        for prefix in ("free", "budget"):
            for name in FAMILIES:
                sub = [r for r in rows if r["family"] == name]
                self._choose_budget(prefix + "_" + name, sub, prefix == "budget")
            self._choose_budget(prefix, rows, prefix == "budget")
        self._finish_search(ref, base, bs)
        return times, rows


def _cost_rows(exp, n, first):
    for row in _rows(exp, n, first):
        name, group = row["method"], row["group"]
        fit = exp.state["fitted"].get(name, {})
        row["budget_s"] = exp.limit
        if row["status"] != "ok":
            row["status"] = fit.get("status", row["status"])
            yield row
            continue
        records = exp.state["records"]["transfer:" + group]
        row.update(_diagnostics(records[name], records["baseline"], False))
        params = fit.get("row") or {}
        row["prepare_s"] = params.get("prepare_s", 0.)
        if "family" in params:
            for k in ("family", "mode", "score", "in_budget"):
                row[k] = params[k]
            if first[group] and first["seconds"] > 0:
                row["target_hit"] = bool(row["in_budget"] and row["mean_diff_vs_lora_55"] >= -MARGIN-1e-12)
                row["lower_bound_ok"] = bool(row["in_budget"] and row["ci_low_vs_lora_55"] >= -MARGIN-1e-12)
            if name.startswith("linmap@budget"):
                free = records.get(name.replace("@budget", "@free"))
                if free:
                    diff = exp.compare(records[name], free)
                    for k in ("mean_diff", "ci_low", "ci_high"):
                        row[k + "_vs_free"] = diff[k]
        yield row


def _budget_rows(exp, n, first):
    for row in _cost_rows(exp, n, first):
        if row.get("family"):
            name = row["method"]
            params = exp.state["fitted"][name]["row"]
            records = exp.state["records"]["transfer:" + row["group"]]
            # Fixed-alpha single-factor contrasts on the very same paired tasks.
            family, mode = params["family"], params["mode"]
            a, b = FAMILIES[family]
            for label, other in (("no_action", _label("contrast" if b else "original", mode) if a else None),
                                 ("no_contrast", _label("action" if a else "original", mode) if b else None),
                                 ("full", family if mode == "fast" else None)):
                if not other or name.startswith(("linmap@budget", "linmap@free")) or "linmap@" + other not in records:
                    continue
                diff = exp.compare(records[name], records["linmap@" + other])
                for k in ("mean_diff", "ci_low", "ci_high"):
                    row[f"{k}_vs_{label}"] = diff[k]
        yield row


def run_budget(model=MODEL, *, root=None):
    frame, times, grid = _run_series(model, root, BudgetExperiment, budget_config, "budget", _budget_rows)
    for col in ("mean_diff_vs_free", "ci_low_vs_free", "ci_high_vs_free", "family", "mode", "alpha", "in_budget", "target_hit", "lower_bound_ok", "speedup_55",
                "speedup_same", "mean_diff_vs_original", "ci_low_vs_original", "ci_high_vs_original",
                "mean_diff_vs_lora_55", "ci_low_vs_lora_55", "ci_high_vs_lora_55"):
        if col not in frame:
            frame[col] = np.nan
    return frame, times, grid


def plot_budget(frame):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained", sharey=True)
    for ax, (group, title) in zip(axes, (("seen", "Знакомые"), ("unseen", "Новые"))):
        sub = frame[frame.group == group]
        for method, label, color in [
                ("linmap@original", "Исходная", "#608297"), ("linmap@action", "По действиям", "#2B61B4"),
                ("linmap@contrast", "Контраст", "#E7752C"), ("linmap@joint", "Обе", "#905299"),
                ("linmap@budget", "Выбор в бюджете", "#00816B"), ("lora", "LoRA", "#132733")]:
            p = sub[sub.method == method]
            ax.plot(p.pairs, p.success, "o-" if method != "lora" else "s--", label=label, color=color)
        ref = sub[(sub.pairs == 55) & (sub.method == "lora")].success.iloc[0]
        if np.isfinite(ref):
            ax.axhline(ref - MARGIN, color="grey", ls=":", label="LoRA 55 − 5 п.п.")
        ax.set(xticks=[55, 110, 220], xlabel="Обучающих пар", ylim=(0, 1.04), title=title)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=.15)
    axes[0].set_ylabel("Доля правильных действий")
    axes[1].legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False)
    return fig
