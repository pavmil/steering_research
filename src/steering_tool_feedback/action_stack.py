"""Experiment 23. Per-action strengths × paired gate × layer allocation."""
from __future__ import annotations

from dataclasses import replace
from itertools import product
from time import perf_counter

import numpy as np

from . import interventions as IV
from . import simulator as S
from .budget import (ACTIONS, SPEED, BudgetExperiment, _cost_rows, action_parts,
                     budget_config, first_token_states)
from .search import MODEL, _csv, _run_series, _spec, load_reference
from .selective import _linear_scores, _stats

# Total per action BEFORE dividing across layers. Same mean strength in every profile.
ALPHA = 1.5
PROFILES = {
    "flat": (1.5, 1.5, 1.5, 1.5),
    "order": (2., 1.25, 1.25, 1.5),
    "search": (1.25, 2., 1.25, 1.5),
    "ask": (1.25, 1.25, 2., 1.5),
}


def stack_config(n, model=MODEL):
    cfg = budget_config(n, model)
    cfg.name = f"action-stack-{n}"
    cfg.notebook = "notebooks/23_action_stack.ipynb"
    cfg.transfer.seed = 2323
    cfg.act.layers = [4, 6] if model == "mock" else [16, 18]
    cfg.act.alphas = [ALPHA]
    cfg.act.stack_alphas = [ALPHA]
    cfg.act.stack_rank = 4
    cfg.act.stack_allocs = ["uniform"]
    cfg.notes = (f"{n} пар v3. Профили {PROFILES} × парный гейт × один или два слоя. "
                 "Первый токен только на train. Ранг 8 суммарно. Val+LOTO, лимит LoRA55/5. "
                 "Главное сравнение на 110 парах, победитель в бюджете против LoRA55 на новых типах.")
    return cfg


def _name(profile, gated, stack):
    return profile + ("_gate" if gated else "") + ("_stack" if stack else "")


def _merge(parts, profile, gate):
    # _spec applies ALPHA / number_of_layers. Scale both slope and offset here.
    scales = [a / ALPHA for a in PROFILES[profile]]
    am = IV.AffineMap(np.hstack([p.U * w for p, w in zip(parts, scales)]),
                      np.vstack([p.P for p in parts]),
                      sum(p.a0 * w for p, w in zip(parts, scales)),
                      {"n_pcs": parts[0].info["n_pcs"]})
    if gate is not None:
        w = gate.astype(np.float32)
        am = replace(am, gate_w=w[:-1], gate_b=float(w[-1]), hard_gate=True)
    return am


def _effective_rank(am):
    left = np.linalg.qr(am.U.astype(float), mode="r")
    right = np.linalg.qr(am.P.T.astype(float), mode="r")
    s = np.linalg.svd(left @ right.T, compute_uv=False)
    return int(np.sum(s > s[0] * 1e-6))


class ActionStackExperiment(BudgetExperiment):
    def _train_metadata(self):
        return dict(groups=[*ACTIONS, "other"], profiles=PROFILES)

    def _extract(self):
        """One forward per train branch, shared across every map and fold."""
        start = perf_counter()
        tasks = self._supervised_tasks()
        layers = self.cfg.act.layers
        states = {k: [] for k in layers}
        ok, gold, predictions = [], [], []
        for t, b in product(tasks, (0, 1)):
            p = self._prompt(t, b)
            if self.cfg.model.name == "mock":
                action, h = self.backend.score_call_points(p, layers)
            else:
                action, h = first_token_states(self.backend, p, layers)
            for k in layers:
                states[k].append(h[k])
            ok.append(S.score_action(action, t.branch(b)))
            gold.append(sorted(t.branch(b).allowed_actions)[0])
            predictions.append(action)
        data = ({k: np.stack(xs) for k, xs in states.items()}, np.array(ok, bool),
                np.array(gold), np.repeat([S.requirement_kind(t) for t in tasks], 2))
        elapsed = perf_counter() - start
        self._save_json("train_scoring.json", dict(actions=predictions, branches=len(ok),
                        layers=layers, **self._train_metadata(),
                        cost_s=elapsed, budget_s=self.limit))
        return data, elapsed

    def _fit_fold(self, data, excluded, extraction_s):
        states, ok, gold, kinds = data
        keep = kinds != excluded
        if not keep.any() or not np.array_equal(keep[::2], keep[1::2]):
            raise ValueError("empty train or incomplete pairs")
        ok, gold = ok[keep], gold[keep]
        c = self.cfg.act
        rank, = c.ranks
        if c.stack_rank * len(c.layers) != rank:
            raise ValueError("stack and single-layer ranks differ")
        # Each candidate is charged the full cost of the parts it actually needs.
        components, gates, deltas = {}, {}, {}
        for layer in c.layers:
            t0 = perf_counter()
            x = states[layer][keep]
            d = IV.contrast_targets(x, ok, gold)
            deltas[layer] = (x, d, perf_counter() - t0)
            t0 = perf_counter()
            gate = _linear_scores(x, ~ok)[1]  # paired contrast from 21, not the ridge row
            gates[layer] = (gate, perf_counter() - t0)
            for r in ([rank, c.stack_rank] if layer == c.layers[-1] else [c.stack_rank]):
                t0 = perf_counter()
                parts = action_parts(x, d, gold, r, self.cfg)
                components[layer, r] = (parts, perf_counter() - t0)

        def candidate(profile, gated, stack):
            name = _name(profile, gated, stack)
            layers = c.layers if stack else c.layers[-1:]
            r = c.stack_rank if stack else rank
            ids, effective = [], []
            seconds = extraction_s
            for layer in layers:
                x, d, target_s = deltas[layer]
                seconds += target_s
                t0 = perf_counter()
                if profile == "original":
                    am = IV.fit_affine(x, d, rank, c.n_pcs, c.ridge, self.cfg.data.seed)
                else:
                    parts, fit_s = components[layer, r]
                    gate, gate_s = gates[layer]
                    seconds += fit_s + (gate_s if gated else 0.)
                    am = _merge(parts, profile, gate if gated else None)
                aid = self._register_affine(am)
                self._save_affines(f"action_{excluded}", {aid})
                seconds += perf_counter() - t0
                ids.append(aid)
                effective.append(_effective_rank(am))
            return dict(family=name, profile=profile, gated=gated, stack=stack, mode="fast",
                        strengths=PROFILES.get(profile), alpha=ALPHA, layers=layers, ids=ids,
                        targets=[name]*len(layers), rank=rank, per_layer_rank=r, n_pcs=c.n_pcs,
                        effective_ranks=effective, prepare_s=seconds)

        group = {"original": candidate("original", False, False)}
        for p, g, s in product(PROFILES, (False, True), (False, True)):
            group[_name(p, g, s)] = candidate(p, g, s)
        return group

    def _select_winners(self, rows):
        self._choose_budget("free", rows, False)
        self._choose_budget("budget", rows, True)

    def search(self, ref):
        self._begin_search(ref)
        self.limit = load_reference(self.store.results, 55)["prepare_s"]/SPEED if ref else 136.
        start = perf_counter()
        data, extraction_s = self._extract()
        variants = {k: self._fit_fold(data, k, extraction_s) for k in ("full", *self.folds)}
        fitted = perf_counter()-start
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
        order = list(variants["full"])
        np.random.default_rng(self.cfg.data.seed + len(self._supervised_tasks())).shuffle(order)
        for name in order:
            t0 = perf_counter()
            params = variants["full"][name]
            recs = self.evaluate("linmap", "val", write=False, **_spec(params))
            held = []
            for k in self.folds:
                held.extend(self.evaluate("linmap", f"loto:{k}", write=False, **_spec(variants[k][name])))
            val = _stats(self, recs, base, bs)
            loto = _stats(self, held, fold_base, fold_bs)
            rows.append(dict(**params, **val, score=.5*(val["success"]+loto["success"]),
                             budget_s=self.limit, in_budget=params["prepare_s"] <= self.limit,
                             val_s=perf_counter()-t0, **{"loto_"+k: v for k, v in loto.items()}))
            _csv(self.dir / "grid.csv", rows)
        self.state["fitted"] = {}
        for name in variants["full"]:
            self._keep("linmap@" + name, [r for r in rows if r["family"] == name])
        self._select_winners(rows)
        times = dict(extraction_s=extraction_s, fit_with_folds_s=fitted,
                     budget_s=self.limit, val_s=sum(r["val_s"] for r in rows),
                     search_s=perf_counter()-start)
        self._save_json("timing.json", times)
        self._finish_search(ref, base, bs)
        return times, rows


def _gate_counts(recs, base, layers):
    """Report any and all openings, not a sum over layers mislabeled as a probability."""
    prior = {(r["task_id"], r["branch"]): r["ok"] for r in base}
    correct = np.array([prior[r["task_id"], r["branch"]] for r in recs], dtype=bool)
    counts = np.asarray([r["hook_changed"] for r in recs])
    if not np.isin(counts, range(1+layers)).all():
        raise ValueError("invalid number of gate openings")
    opened = counts > 0
    return dict(open_any=opened.mean(), open_all=(counts == layers).mean(),
                open_on_correct=opened[correct].mean() if correct.any() else None,
                open_on_error=opened[~correct].mean() if not correct.all() else None)


def _stack_rows(exp, n, first):
    for row in _cost_rows(exp, n, first):
        if row.get("family"):
            name = row["method"]
            params = exp.state["fitted"][name]["row"]
            records = exp.state["records"]["transfer:" + row["group"]]
            for k in ("profile", "strengths", "stack", "gated", "per_layer_rank"):
                row[k] = params[k]
            p, g, s = params["profile"], params["gated"], params["stack"]
            if g and exp.cfg.model.name != "mock":
                row.update(_gate_counts(records[name], records["baseline"], len(params["layers"])))
            controls = {"action": "flat"}
            if p != "original":
                if g:
                    controls["no_gate"] = _name(p, False, s)
                if s:
                    controls["one_layer"] = _name(p, g, False)
                if p != "flat":
                    controls["uniform"] = _name("flat", g, s)
            for label, other in controls.items():
                ref = records.get("linmap@" + other)
                if ref:
                    diff = exp.compare(records[name], ref)
                    for k in ("mean_diff", "ci_low", "ci_high"):
                        row[f"{k}_vs_{label}"] = diff[k]
        yield row


def run_stack(model=MODEL, *, root=None):
    frame, times, grid = _run_series(model, root, ActionStackExperiment, stack_config,
                                     "action_stack", _stack_rows)
    for col in ("family", "profile", "stack", "gated", "target_hit", "lower_bound_ok", "speedup_55",
                "in_budget", "open_any", "open_all", "open_on_correct", "open_on_error",
                "mean_diff_vs_action", "ci_low_vs_action", "ci_high_vs_action", "mean_diff_vs_no_gate",
                "mean_diff_vs_one_layer", "mean_diff_vs_uniform", "mean_diff_vs_lora_55",
                "ci_low_vs_lora_55", "ci_high_vs_lora_55"):
        if col not in frame:
            frame[col] = np.nan
    return frame, times, grid


def plot_stack(frame):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(2, 2, sharey=True, figsize=(12, 8), layout="constrained")
    variants = [("flat", "Одинаковая сила", "#627484"), ("order", "Усилен заказ", "#007D66"),
                ("search", "Усилен поиск", "#CF6F19"), ("ask", "Усилено уточнение", "#724DAD")]
    for col, group in enumerate(("seen", "unseen")):
        part = frame[frame.group == group]
        for ax, stack in zip(axes[:, col], (False, True)):
            for p, label, color in variants:
                for gate in (False, True):
                    sub = part[part.method == "linmap@" + _name(p, gate, stack)]
                    ax.plot(sub.pairs, sub.success, "o--" if gate else "o-", color=color,
                            label=label + (" + гейт" if gate else ""))
            ref = part[(part.method == "lora") & (part.pairs == 55)].success.iloc[0]
            if np.isfinite(ref):
                ax.axhline(ref-.05, color="grey", ls=":", label="LoRA 55 − 5 п.п.")
            ax.set(xticks=[55, 110, 220], xlabel="Обучающих пар", ylim=(0, 1.03),
                   title=("Знакомые" if not col else "Новые") + (" · два слоя" if stack else " · один слой"))
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(alpha=.15)
            if not col:
                ax.set_ylabel("Доля правильных действий")
    axes[0, 1].legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False)
    return fig
