"""Experiment 24. Gradient-free predictors in a common train-only PCA space."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from time import perf_counter

import numpy as np

from . import interventions as IV
from .action_stack import ActionStackExperiment, _effective_rank, _merge
from .backends.base import ResolvedNonlinear
from .budget import _cost_rows, action_parts, budget_config
from .search import MODEL, _run_series
from .store import sha

# Output basis, features and targets are shared by all nonlinear alternatives and ridge.
KERNELS = {"krr1": 1., "krr2": 2.}
NEIGHBORS = {"knn5": 5, "knn15": 15}
EXPERTS = {"moe2": 2, "moe4": 4}
DEFAULTS = ("krr1", "knn5", "moe2")
MIXES = {"_".join(names): names for size in (2, 3) for names in combinations(DEFAULTS, size)}
L2_KERNEL = .1


def nonlinear_config(n, model=MODEL):
    cfg = budget_config(n, model)
    cfg.name = f"nonlinear-{n}"
    cfg.notebook = "notebooks/24_nonlinear.ipynb"
    cfg.transfer.seed = 2424
    cfg.act.alphas = [1., 1.5]
    cfg.notes = (f"{n} пар v3. PCA 32/8, KRR {KERNELS} λ={L2_KERNEL}, kNN {NEIGHBORS}, "
                 f"MoE {EXPERTS}, смеси {DEFAULTS} при α=1.5. Первый токен на train. "
                 "На 110 парах победитель среди нелинейных вариантов по val+LOTO "
                 "в бюджете LoRA55/5 против LoRA55 на новых типах, допуск 5 п.п.")
    return cfg


def _distances(x, centers):
    return ((x[:, None, :] - centers[None, :, :])**2).sum(axis=-1)


def _soft_gate(d2, temperature):
    weights = np.exp(-(d2 - d2.min(axis=1, keepdims=True)) / temperature)
    return weights / weights.sum(axis=1, keepdims=True)


def _ridge(x, y, l2, weights=None):
    from sklearn.linear_model import Ridge

    reg = Ridge(alpha=l2).fit(x, y, sample_weight=weights)
    return np.vstack([reg.coef_.T, reg.intercept_])


def _encode(h, d, cfg):
    from sklearn.decomposition import PCA

    x = np.asarray(h, dtype=np.float64)
    mean, scale = x.mean(0), x.std(0) + 1e-6
    k = min(cfg.act.n_pcs, len(x)-1, x.shape[1])
    pca = PCA(n_components=k, random_state=cfg.data.seed).fit((x-mean)/scale)
    proj = pca.components_.T/scale[:, None]
    origin = mean + pca.mean_*scale
    z = (x-origin) @ proj
    target = PCA(n_components=cfg.act.ranks[0], random_state=cfg.data.seed).fit(d)
    y = target.transform(d)
    return dict(origin=origin, proj=proj, offset=target.mean_, basis=target.components_), z, y


def _fit_head(key, x, y, cfg):
    """Fit from the current fold only, including bandwidths and expert routing."""
    if key == "ridge":
        return {"w": _ridge(x, y, cfg.act.ridge)}
    if key in KERNELS:
        from scipy.linalg import solve
        from scipy.spatial.distance import cdist

        d2 = cdist(x, x, "sqeuclidean")
        median = np.median(d2[np.triu_indices(len(x), 1)])
        gamma = KERNELS[key] / max(1e-12, median)
        gram = np.exp(-gamma*d2)
        gram.flat[::len(x)+1] += L2_KERNEL
        return dict(x=x, gamma=np.array(gamma), dual=solve(gram, y, assume_a="pos"))
    if key in NEIGHBORS:
        return dict(x=x, y=y, k=np.array(min(NEIGHBORS[key], len(x))))
    if key not in EXPERTS:
        raise ValueError(key)
    from sklearn.cluster import KMeans

    centers = KMeans(n_clusters=EXPERTS[key], n_init=5, random_state=cfg.data.seed).fit(x).cluster_centers_
    d2 = _distances(x, centers)
    top = np.sort(d2, axis=1)
    temp = max(1e-8, np.median(top[:, 1]-top[:, 0]))
    weights = _soft_gate(d2, temp)
    experts = [_ridge(x, y, cfg.act.ridge, w / w.mean()) for w in weights.T]
    return dict(centers=centers, temp=np.array(temp), w=np.stack(experts))


def _predict(key, head, z):
    if key == "ridge":
        return z @ head["w"][:-1] + head["w"][-1]
    if key in EXPERTS:
        weights = _soft_gate(_distances(z[None], head["centers"]), head["temp"])[0]
        params = np.einsum("i,ijk->jk", weights, head["w"])
        return z @ params[:-1] + params[-1]
    d2 = ((head["x"]-z)**2).sum(axis=1)
    if key in KERNELS:
        return np.exp(-head["gamma"]*d2) @ head["dual"]
    if key not in NEIGHBORS:
        raise ValueError(key)
    idx = np.argsort(d2, kind="stable")[:int(head["k"])]
    weights = 1./np.maximum(np.sqrt(d2[idx]), 1e-8)
    return (weights / weights.sum()) @ head["y"][idx]


@dataclass
class Predictor:
    space: dict
    heads: dict

    def __call__(self, h):
        z = (np.asarray(h)-self.space["origin"]) @ self.space["proj"]
        y = np.mean([_predict(k, head, z) for k, head in self.heads.items()], axis=0)
        return self.space["offset"] + y @ self.space["basis"]

    def arrays(self):
        return {**self.space, **{k+"__"+name: v for k, head in self.heads.items() for name, v in head.items()}}

    def fingerprint(self):
        return "nl-" + sha([(k, v.shape, v.dtype.str, sha(v.tobytes())) for k, v in self.arrays().items()])

    @classmethod
    def load(cls, path):
        space, heads = {}, {}
        with np.load(path, allow_pickle=False) as archive:
            for k, v in archive.items():
                key, sep, param = k.partition("__")
                if sep:
                    heads.setdefault(key, {})[param] = v
                else:
                    space[key] = v
        return cls(space, heads)


class NonlinearExperiment(ActionStackExperiment):
    """Use experiment 23's extraction, folds, validation and transfer loop."""
    def _train_metadata(self):
        return dict(kernels=KERNELS, l2_kernel=L2_KERNEL, neighbors=NEIGHBORS,
                    experts=EXPERTS, mixes=MIXES)

    def _resolve_affine(self, spec):
        # The existing single-layer spec fingerprints map id, strength and layer.
        if spec.affine_id.startswith("nl-"):
            return ResolvedNonlinear(spec.layer, self.predictors[spec.affine_id], spec.alpha)
        return super()._resolve_affine(spec)

    def _fit_fold(self, data, excluded, extraction_s):
        states, ok, gold, kinds = data
        keep = kinds != excluded
        if not keep.any() or not np.array_equal(keep[::2], keep[1::2]):
            raise ValueError("empty train or incomplete pairs")
        c = self.cfg.act
        layer, = c.layers
        rank, = c.ranks
        start = perf_counter()
        h, ok, gold = states[layer][keep], ok[keep], gold[keep]
        d = IV.contrast_targets(h, ok, gold)
        base_s = extraction_s + (perf_counter()-start)
        result = {}

        def add(key, kind, aid, prep, effective, size, alphas):
            for alpha in alphas:
                label = key if alpha == 1.5 else key + "_a1"
                result[label] = dict(family=label, kind=kind, mode="fast", alpha=alpha,
                                     layers=[layer], ids=[aid], targets=[key], rank=rank,
                                     n_pcs=c.n_pcs, effective_ranks=[effective],
                                     prepare_s=prep, bytes_saved=size)

        for key in ("original", "search"):
            t0 = perf_counter()
            if key == "original":
                am = IV.fit_affine(h, d, rank, c.n_pcs, c.ridge, self.cfg.data.seed)
            else:
                am = _merge(action_parts(h, d, gold, rank, self.cfg), "search", None)
            aid = self._register_affine(am)
            self._save_affines(excluded, {aid})
            cost = base_s + (perf_counter()-t0)
            size = (self.dir / "affine" / f"{excluded}_{aid}.npz").stat().st_size
            add(key, "linear", aid, cost, _effective_rank(am), size, [1.5])

        t0 = perf_counter()
        space, x, y = _encode(h, d, self.cfg)
        shared = base_s + (perf_counter()-t0)
        effective = int(np.linalg.matrix_rank(y))
        heads, fit_s = {}, {}
        for key in ("ridge", *KERNELS, *NEIGHBORS, *EXPERTS):
            t0 = perf_counter()
            heads[key] = _fit_head(key, x, y, self.cfg)
            fit_s[key] = perf_counter()-t0
        if not hasattr(self, "predictors"):
            self.predictors = {}
        folder = self.dir / "nonlinear"
        folder.mkdir(exist_ok=True)
        for key in (*heads, *MIXES):
            t0 = perf_counter()
            names = MIXES.get(key, (key,))
            predictor = Predictor(space, {k: heads[k] for k in names})
            aid = predictor.fingerprint()
            self.predictors[aid] = predictor
            path = folder / f"{excluded}_{aid}.npz"
            np.savez_compressed(path, **predictor.arrays())
            prep = shared + sum(fit_s[k] for k in names) + (perf_counter()-t0)
            kind = "mix" if key in MIXES else ("linear" if key == "ridge" else key[:3])
            add(key, kind, aid, prep, effective, path.stat().st_size,
                [1.5] if key in MIXES else c.alphas)
        return result

    def _select_winners(self, rows):
        linear = [r for r in rows if r["kind"] == "linear"]
        nonlinear = [r for r in rows if r["kind"] != "linear"]
        self._choose_budget("linear", linear, True)
        for kind in ("krr", "knn", "moe", "mix"):
            self._choose_budget("best_" + kind, [r for r in nonlinear if r["kind"] == kind], True)
        self._choose_budget("free", nonlinear, False)
        self._choose_budget("budget", nonlinear, True)


def _nonlinear_rows(exp, n, first):
    for row in _cost_rows(exp, n, first):
        if row.get("family"):
            name = row["method"]
            params = exp.state["fitted"][name]["row"]
            row["kind"] = params["kind"]
            row["bytes_saved"] = params["bytes_saved"]
            records = exp.state["records"]["transfer:" + row["group"]]
            controls = {"linear": "linear", "search": "search",
                        "ridge": "ridge_a1" if params["alpha"] == 1. else "ridge"}
            for label, other in controls.items():
                ref = records.get("linmap@" + other)
                if ref:
                    diff = exp.compare(records[name], ref)
                    for key in ("mean_diff", "ci_low", "ci_high"):
                        row[f"{key}_vs_{label}"] = diff[key]
        yield row


def run_nonlinear(model=MODEL, *, root=None):
    frame, times, grid = _run_series(model, root, NonlinearExperiment, nonlinear_config,
                                     "nonlinear", _nonlinear_rows)
    for col in ("family", "kind", "alpha", "target_hit", "lower_bound_ok", "speedup_55",
                "in_budget", "bytes_saved", "mean_diff_vs_linear", "ci_low_vs_linear",
                "ci_high_vs_linear", "mean_diff_vs_ridge", "mean_diff_vs_search",
                "mean_diff_vs_lora_55", "ci_low_vs_lora_55", "ci_high_vs_lora_55"):
        if col not in frame:
            frame[col] = np.nan
    return frame, times, grid


def plot_nonlinear(frame):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    curves = [("linear", "Линейный контроль"), ("best_krr", "Kernel Ridge"),
              ("best_knn", "kNN"), ("best_moe", "Смесь экспертов"),
              ("best_mix", "Комбинации"), ("lora", "LoRA")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained", sharey=True)
    for ax, (group, title) in zip(axes, (("seen", "Знакомые"), ("unseen", "Новые"))):
        sub = frame[frame.group == group]
        for (key, label), color in zip(curves, ("#567080", "#007662", "#c3611c", "#8043a6", "#2275ce", "#192a3b")):
            method = key if key == "lora" else "linmap@" + key
            points = sub[sub.method == method]
            ax.plot(points.pairs, points.success, "s--" if key == "lora" else "o-", color=color, label=label)
        ref = sub[(sub.pairs == 55) & (sub.method == "lora")].success.iloc[0]
        if np.isfinite(ref):
            ax.axhline(ref-.05, color="grey", ls=":", label="LoRA 55 − 5 п.п.")
        ax.set(xticks=[55, 110, 220], xlabel="Обучающих пар", ylim=(0, 1.03), title=title)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=.15)
    axes[0].set_ylabel("Доля правильных действий")
    axes[1].legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False)
    return fig
