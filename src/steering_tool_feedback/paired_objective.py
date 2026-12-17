"""Experiment 25. Paired regression, cached action loss and a request-only router."""
from __future__ import annotations

from dataclasses import replace
import re
from time import perf_counter

import numpy as np

from . import interventions as IV, simulator as S
from .action_stack import _merge, _effective_rank
from .budget import action_parts, _cost_rows
from .nonlinear import NonlinearExperiment, Predictor, _encode, _fit_head
from .pipeline import _select
from .search import MODEL, _spec, _run_series, _csv
from .selective import _stats
from .store import sha

# Positive evidence for a familiar constraint. No unseen vocabulary, ids or task labels.
CUES = {"deadline": r"\b\d+\s+days?\b",
        "quantity": r"\b\d+\s+(?:units?|x|of\s+the)\b",
        "budget": r"\$\s*\d+"}


def cues(messages):
    text = " ".join(str(m["content"]) for m in messages if m["role"] == "user")
    return {k for k, pattern in CUES.items() if re.search(pattern, text, re.I)}


def objective_config(n, model=MODEL):
    from .budget import budget_config
    cfg = budget_config(n, model)
    cfg.name = f"objective-{n}"
    cfg.notebook = "notebooks/25_objective.ipynb"
    cfg.transfer.seed = 2525
    cfg.act.layers += [11 if model == "mock" else 27]
    cfg.act.alphas = [.5, 1., 1.5]
    cfg.notes = (f"{n} пар v3. Разности веток на слое 18, CE и CE с парным штрафом "
                 "на последнем слое, KRR для знакомого запроса и линейная карта иначе. "
                 "Отбор val+LOTO, KRR для маршрута по val. На 110 парах победитель среди "
                 "новых методов при подготовке ≤ LoRA55/5 против LoRA55 на новых типах, допуск 5 п.п.")
    return cfg


def _features(h, cfg):
    from sklearn.decomposition import PCA
    x = np.asarray(h, float)
    scale = x.std(0) + 1e-6
    m = x.mean(0)
    k = min(cfg.act.n_pcs, len(x)-1, x.shape[1])
    pca = PCA(n_components=k, random_state=cfg.data.seed).fit((x-m)/scale)
    origin, proj = m + scale*pca.mean_, pca.components_.T/scale[:, None]
    return origin, proj, (x-origin) @ proj


def pair_map(h, d, cfg, weight=1.):
    """Same PCA and ridge as fit_affine, with an extra loss on within-pair differences."""
    from sklearn.linear_model import Ridge
    if len(h) % 2 or weight < 0:
        raise ValueError("expected complete pairs and nonnegative weight")
    origin, proj, z = _features(h, cfg)
    def augment(v):
        return np.vstack([v-v.mean(0), np.sqrt(weight)*(v[::2]-v[1::2])])
    reg = Ridge(alpha=cfg.act.ridge, fit_intercept=False).fit(augment(z), augment(d))
    z0 = z.mean(0)
    coef = reg.coef_.T
    rank, = cfg.act.ranks
    basis = np.linalg.svd((z-z0) @ coef, full_matrices=False)[2][:rank]
    reduced = coef @ basis.T
    u = proj @ reduced
    bias = d.mean(0) - ((origin @ proj + z0) @ reduced) @ basis
    return IV.AffineMap(u.astype("f"), basis.astype("f"), bias.astype("f"),
                        dict(n_pcs=z.shape[1], pair_weight=weight))


def action_head(backend):
    """Read only nine unembedding rows and the frozen final RMSNorm, never the full vocab."""
    import torch
    names = backend._candidates()
    first = [names[a][0] for a in S.ACTIONS]
    if len(set(first)) != len(first):
        raise ValueError("first action tokens must be distinct")
    model = backend.model
    norm = model.model.norm
    head = model.get_output_embeddings()
    if head.bias is not None:
        raise ValueError("expected bias-free LM head")
    with torch.no_grad():
        rows = head.weight.index_select(0, torch.tensor(first, device=head.weight.device))
        weights = rows.float().cpu().numpy().astype(float)*norm.weight.float().cpu().numpy()
    return weights, float(norm.variance_epsilon)


def ce_map(h, allowed, head, cfg, paired):
    """Conditional first-token NLL, exactly through a frozen RMSNorm + action rows in FP64.

    Use the row space of centered action weights (at most eight dimensions).
    Cache scalar products, so each optimization step handles only small matrices.
    """
    import torch
    from scipy.optimize import minimize
    h = np.asarray(h, float)
    w, eps = head
    if allowed.shape != (len(h), len(w)) or len(h) % 2 or not allowed.any(1).all():
        raise ValueError("invalid action masks")
    origin, proj, z = _features(h, cfg)
    scale = z.std(0).clip(min=1e-6)
    proj, z = proj/scale, z/scale
    w = w-w.mean(0)
    basis = np.linalg.svd(w, full_matrices=False)[2][:min(len(w)-1, cfg.act.ranks[0])]
    # One unit of the optimized coefficients gives roughly a logit-sized update.
    rms = np.sqrt((h*h).mean()+eps)
    factor = rms / max(1e-9, np.linalg.norm(basis @ w.T)/np.sqrt(len(basis)))
    features, cross, base, norm2, readout = map(torch.from_numpy, (
        np.column_stack([z, np.ones(len(z))]), h @ basis.T, h @ w.T,
        (h*h).sum(1, keepdims=True), basis @ w.T))
    mask = torch.from_numpy(allowed)
    opposite = mask.reshape(-1, 2, len(w)).flip(1).reshape_as(mask)
    disjoint = ~(mask & opposite).any(1)

    # HFBackend.load disables autograd. Only the small map needs gradients.
    @torch.enable_grad()
    def loss(vector):
        theta = torch.from_numpy(vector).requires_grad_(True)
        a = theta.view(features.shape[1], len(basis))
        update = (features @ a)*factor
        square = norm2 + (update*(2*cross+update)).sum(1, keepdim=True)
        logits = (base + update @ readout)/torch.sqrt(square/h.shape[1]+eps)
        good = torch.logsumexp(logits.masked_fill(~mask, -torch.inf), 1)
        nll = (torch.logsumexp(logits, 1)-good).mean()
        obj = nll + .01*theta.square().sum()
        if paired and disjoint.any():
            # Reward the change in relative preference from one branch to its partner.
            other = torch.logsumexp(logits.masked_fill(~opposite, -torch.inf), 1)
            margin = (good-other).view(-1, 2).mean(1)
            obj = obj + torch.nn.functional.softplus(1.-margin[disjoint[::2]]).mean()
        obj.backward()
        return obj.item(), theta.grad.numpy()

    start = np.zeros(features.shape[1]*len(basis))
    initial = loss(start)[0]
    fit = minimize(loss, start, jac=True, method="L-BFGS-B", options={"maxiter": 80})
    if not np.isfinite(fit.fun) or fit.fun > initial + 1e-8 or not (fit.success or fit.status == 1):
        raise RuntimeError(f"action loss optimization failed: {fit.message}")
    a = fit.x.reshape(features.shape[1], len(basis))*factor
    u = proj @ a[:-1]
    bias = (a[-1]-origin @ u) @ basis
    info = dict(n_pcs=z.shape[1], paired=paired, initial_loss=initial, loss=float(fit.fun),
                steps=int(fit.nit), converged=bool(fit.success))
    return IV.AffineMap(u.astype("f"), basis.astype("f"), bias.astype("f"), info)


class ObjectiveExperiment(NonlinearExperiment):
    def _train_metadata(self):
        return dict(pair_weight=1., ce_l2=.01, ce_pair_margin=1., router=CUES)

    def _extract(self):
        if self.backend.n_layers-1 != self.cfg.act.layers[-1]:
            raise ValueError("the CE map must intervene immediately before final RMSNorm")
        data, elapsed = super()._extract()
        tasks = self._supervised_tasks()
        t = perf_counter()
        if self.cfg.model.name == "mock":
            self.head = np.random.default_rng(42).standard_normal((len(S.ACTIONS), self.backend.hidden_size)), 1e-6
        else:
            self.head = action_head(self.backend)
        allowed = np.array([[a in task.branch(b).allowed_actions for a in S.ACTIONS]
                            for task in tasks for b in (0, 1)])
        self.head_s = perf_counter()-t
        self.extraction_s = elapsed
        self.variants, self.routes, self.predictors, self.routing = {}, {}, {}, {}
        return (*data, allowed, tasks), elapsed

    def _fit_fold(self, data, excluded, extraction_s):
        states, ok, gold, kinds, allowed, tasks = data
        keep = kinds != excluded
        if not keep.any() or not np.array_equal(keep[::2], keep[1::2]):
            raise ValueError("empty train or incomplete pairs")
        c = self.cfg.act
        mid, last = c.layers
        rank, = c.ranks
        ok, gold = ok[keep], gold[keep]
        x, h = states[mid][keep], states[last][keep]
        t = perf_counter()
        active = sorted(set().union(*(cues(task.prompt(0)) for task, use in zip(tasks, keep[::2]) if use)))
        self.routing[excluded] = (active, perf_counter()-t)
        result = {}
        self.variants[excluded] = result

        def add(key, kind, layer, aid, prep, effective, alphas, info=None):
            for alpha in alphas:
                label = key + {1.5: "", 1.: "_a1", .5: "_a05"}[alpha]
                result[label] = dict(family=label, kind=kind, mode="fast", alpha=alpha,
                                     layers=[layer], ids=[aid], targets=[key], rank=rank,
                                     n_pcs=c.n_pcs, effective_ranks=[effective],
                                     prepare_s=prep, optimization=info)

        def affine(key, kind, layer, train, alphas=(1.5,), extra=0.):
            start = perf_counter()
            am = train()
            aid = self._register_affine(am)
            self._save_affines(excluded, {aid})
            cost = extraction_s + extra + (perf_counter()-start)
            add(key, kind, layer, aid, cost, _effective_rank(am), alphas, am.info)

        def ordinary(v):
            return IV.fit_affine(v, IV.contrast_targets(v, ok, gold), rank, c.n_pcs, c.ridge, self.cfg.data.seed)

        affine("original", "linear", mid, lambda: ordinary(x))
        affine("search", "linear", mid, lambda: _merge(
            action_parts(x, IV.contrast_targets(x, ok, gold), gold, rank, self.cfg), "search", None))
        affine("pair", "pair", mid, lambda: pair_map(x, IV.contrast_targets(x, ok, gold), self.cfg), (1., 1.5))
        affine("last", "control", last, lambda: ordinary(h))
        for paired, name in [(False, "ce"), (True, "ce_pair")]:
            affine(name, name, last, lambda: ce_map(h, allowed[keep], self.head, self.cfg, paired),
                   c.alphas, self.head_s)
        start = perf_counter()
        space, z, y = _encode(x, IV.contrast_targets(x, ok, gold), self.cfg)
        predictor = Predictor(space, {"krr1": _fit_head("krr1", z, y, self.cfg)})
        aid = predictor.fingerprint()
        self.predictors[aid] = predictor
        folder = self.dir / "nonlinear"
        folder.mkdir(exist_ok=True)
        np.savez_compressed(folder / f"{excluded}_{aid}.npz", **predictor.arrays())
        add("krr1", "kernel", mid, aid, extraction_s + (perf_counter()-start),
            int(np.linalg.matrix_rank(y)), [1., 1.5])
        return result

    def _model_decision(self, mr, p, trial, with_args=False):
        aid = getattr(mr.affine, "affine_id", "")
        if aid not in self.routes:
            return super()._model_decision(mr, p, trial, with_args)
        start = perf_counter()
        active, kernel, linear = self.routes[aid]
        familiar = bool(cues(p.messages).intersection(active))
        spec = kernel if familiar else linear
        overhead = (perf_counter()-start)*1000
        out = super()._model_decision(replace(mr, affine=spec), p, trial, with_args)
        return {**out, "route_kernel": familiar, "route_ms": overhead,
                "latency_ms": out["latency_ms"]+overhead}

    def _route(self, kernel, linear):
        """Freeze both choices before transfer. Replay the chosen map using cached model decisions."""
        start = perf_counter()
        for excluded, group in self.variants.items():
            active, cue_s = self.routing[excluded]
            k, l = group[kernel["family"]], group[linear["family"]]
            parts = [dict(ids=r["ids"], alpha=r["alpha"], family=r["family"]) for r in (k, l)]
            aid = "route-" + sha([CUES, active, parts])
            self.routes[aid] = (active, _spec(k)["affine"], _spec(l)["affine"])
            # Both maps use the same train prefill. Count it once, including serialization of both maps.
            seconds = k["prepare_s"] + l["prepare_s"] - self.extraction_s + cue_s
            group["route"] = dict(family="route", kind="route", mode="fast", alpha=1.,
                                  layers=l["layers"], ids=[aid], targets=[r["family"] for r in (k, l)],
                                  rank=l["rank"], n_pcs=l["n_pcs"], effective_ranks=[],
                                  prepare_s=seconds, active=active, components=parts)
        self._save_json("variants.json", self.variants)
        params = self.variants["full"]["route"]
        base = self.state["records"]["val"]["baseline"]
        fold_base = [r for r in base if r["task_id"] not in self.old_ids]
        recs = self.evaluate("linmap", "val", write=False, **_spec(params))
        held = [r for k in self.folds for r in self.evaluate(
            "linmap", "loto:"+k, write=False, **_spec(self.variants[k]["route"]))]
        val = _stats(self, recs, base, self.summarize(base))
        loto = _stats(self, held, fold_base, self.summarize(fold_base))
        return dict(**params, **val, score=.5*(val["success"]+loto["success"]),
                    budget_s=self.limit, in_budget=params["prepare_s"] <= self.limit,
                    val_s=perf_counter()-start, **{"loto_"+k: v for k, v in loto.items()})

    def _select_winners(self, rows):
        for kind in ("linear", "pair", "ce", "ce_pair"):
            self._choose_budget("best_"+kind, [r for r in rows if r["kind"] == kind], True)
        kernel = _select([r for r in rows if r["kind"] == "kernel" and r["in_budget"]],
                         self.cfg.steer.max_specificity_drop)
        fitted = self.state["fitted"]
        fitted["linmap@best_kernel"] = dict(row=kernel, rows=[], selection="val",
                                             status="ok" if kernel else "no_eligible_kernel")
        linear = fitted["linmap@best_linear"]["row"]
        if kernel and linear:
            route = self._route(kernel, linear)
            rows.append(route)
            self._keep("linmap@route", [route])
            _csv(self.dir / "grid.csv", rows)
        else:
            self.flags.append("Маршрут пропущен, нет допустимой пары карт")
            fitted["linmap@route"] = dict(row=None, rows=[], status="no_eligible_components")
        new = [r for r in rows if r["kind"] in ("pair", "ce", "ce_pair", "route")]
        self._choose_budget("budget", new, True)


def _objective_rows(exp, n, first):
    for row in _cost_rows(exp, n, first):
        if row.get("family"):
            name = row["method"]
            params = exp.state["fitted"][name]["row"]
            row["kind"] = params["kind"]
            methods = exp.state["records"]["transfer:"+row["group"]]
            for ref in ("best_linear", "best_kernel", "best_ce", "last"):
                other = methods.get("linmap@"+ref)
                if other:
                    diff = exp.compare(methods[name], other)
                    for key in ("mean_diff", "ci_low", "ci_high"):
                        row[key+"_vs_"+ref] = diff[key]
            if params["kind"] == "route":
                row["kernel_fraction"] = np.mean([r["route_kernel"] for r in methods[name]])
                row["route_accuracy"] = (row["kernel_fraction"] if row["group"] == "seen"
                                         else 1.-row["kernel_fraction"])
        # Group membership used only for a diagnostic after inference, never in the deployed route.
        if row["method"] == "linmap@route":
            ref = "linmap@best_kernel" if row["group"] == "seen" else "linmap@best_linear"
            oracle = exp.state["summaries"]["transfer:"+row["group"]].get(ref)
            if oracle:
                row["known_group_success"] = oracle["success"]
        yield row


def run_objective(model=MODEL, *, root=None):
    frame, times, grid = _run_series(model, root, ObjectiveExperiment, objective_config,
                                     "objective", _objective_rows)
    for k in ("kind", "family", "alpha", "targets", "speedup_55", "target_hit", "lower_bound_ok",
              "ci_low_vs_lora_55", "ci_high_vs_lora_55", "mean_diff_vs_lora_55",
              "mean_diff_vs_best_linear", "ci_low_vs_best_linear", "ci_high_vs_best_linear",
              "known_group_success", "route_accuracy", "kernel_fraction"):
        if k not in frame:
            frame[k] = np.nan
    return frame, times, grid


DISPLAY = {"baseline": "База", "linmap@best_linear": "Линейная", "linmap@best_kernel": "KRR",
           "linmap@route": "Маршрут", "linmap@best_pair": "Парная", "linmap@last": "Линейная · финал",
           "linmap@best_ce": "CE", "linmap@best_ce_pair": "CE + пары", "lora": "LoRA"}


def overview(frame):
    """Equal weights for the two 100-pair groups. Never fill a missing group with zero."""
    chosen = frame[frame.method.isin(DISPLAY)]
    wide = chosen.pivot(index=["pairs", "method"], columns="group", values="success")
    wide["balanced"] = (wide.seen+wide.unseen)/2
    wide = wide.join(chosen[chosen.group == "seen"].set_index(["pairs", "method"])[
        ["status", "family", "prepare_s", "speedup_55", "targets"]])
    return wide.reset_index()


def plot_objective(frame):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True, layout="constrained")
    colors = ["#697886", "#183c66", "#b35f04", "#008477", "#007fba",
              "#7d659c", "#ad4550", "#088256", "#222222"]
    for axrow, indices in zip(axes, ([0, 1, 2, 3, 8], [1, 4, 5, 6, 7, 8])):
        for ax, group in zip(axrow, ("seen", "unseen")):
            for i in indices:
                key = list(DISPLAY)[i]
                rows = frame[(frame.method == key) & (frame.group == group)]
                ax.plot(rows.pairs, rows.success, "o--" if i in (0, 1, 8) else "o-",
                        color=colors[i], label=DISPLAY[key])
            ax.set(xticks=[55, 110, 220], xlabel="Обучающих пар", ylim=(0, 1.03))
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(alpha=.15)
        axrow[0].set_ylabel("Доля правильных действий")
        axrow[1].legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False)
    axes[0, 0].set_title("Знакомые типы требований")
    axes[0, 1].set_title("Новые типы требований")
    return fig
