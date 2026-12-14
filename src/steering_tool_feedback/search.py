"""Notebook 20. Fixed rank controls and validation-only selection on nested v3 data."""
from __future__ import annotations

import gc
import json
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from . import interventions as IV
from . import simulator as S
from .config import load_yaml
from .methods import AdapterSpec, AffineSpec, AffineStackSpec
from .pipeline import _select
from .scale import SIZES, ScaleExperiment, scale_config
from .store import Store, file_sha, sha

MODEL = "Qwen/Qwen3-1.7B"
# The source is part of the protocol. Never pick an adapter by its transfer score.
SOURCES = {
    55: ("20261213-001110_scale-55_012479", "b9383d3d4de5b433"),
    110: ("20261213-003606_scale-110_53222d", "9c40e508fff86199"),
    220: ("20261213-011308_scale-220_0eea6f", "ae27f13e1dfbd7c5"),
}
FAMILIES = ("linmap", "linmap_stack", "linmap_stack@hybrid")
RANKS = (8, 16, 32, 64)


def search_config(n, model=MODEL):
    cfg = scale_config(n, model)
    cfg.name = f"search-{n}"
    cfg.notebook = "notebooks/20_search.ipynb"
    cfg.notes = f"{n} пар v3. Ранг, слой, сила и сочетания карт. Отбор по val до переноса."
    cfg.act.layers = [4, 6, 8] if model == "mock" else [16, 18, 20]
    cfg.act.ranks = list(RANKS)
    cfg.act.n_pcs = 64
    cfg.act.alphas = [1., 1.5, 2.]
    cfg.act.stack_alphas = list(cfg.act.alphas)
    cfg.act.stack_allocs = ["uniform"]
    cfg.eval.methods = ["baseline", "linmap", "linmap_stack", "linmap_mix", "lora"]
    cfg.transfer.seed = 2020
    return cfg


def _read(path):
    return json.loads(path.read_text())


def load_reference(results, n, model=MODEL):
    """Check all three saved adapters before any model work."""
    source, checksum = SOURCES[n]
    d = results / "runs" / source
    cfg = load_yaml(d / "config.yaml")
    manifest = _read(d / "manifest.json")
    if cfg.hash() != scale_config(n, model).hash() or cfg.hash() != manifest["config_hash"]:
        raise ValueError(f"{source}: source configuration differs from notebook 19")
    path = d / "lora"
    if (file_sha(path / "adapter_model.safetensors") != checksum or
            file_sha(path / "adapter_config.json") != "0c3a237dfe5115ce"):
        raise ValueError(f"{source}: missing or changed LoRA files")
    row = _read(d / "fitted.json")["lora"]["row"]
    if not row or row["n_examples"] != 2 * n:
        raise ValueError(f"{source}: no matching LoRA")
    return dict(source=source, checksum=checksum, path=str(path), adapter_id=row["adapter_id"],
                prepare_s=_read(d / "preparation.json")["lora"]["prepare_s"],
                data=_read(d / "curve_data.json"), backend=manifest["backend"])


def grid(c):
    """Each tuple specifies method, ((layer, target), ...), rank per layer, total alpha, PCA size."""
    lo, mid, hi = c.layers
    yield "linmap@original", ((mid, "base"),), 8, 1.5, 32
    yield "linmap_mix", ((mid, "mix"),), 8, 1.5, 32
    for layer, r, a in product(c.layers, c.ranks, c.alphas):
        yield "linmap", ((layer, "base"),), r, a, c.n_pcs
    for r, a in product(c.ranks, c.stack_alphas):
        for layers in ((lo, hi), (lo, mid, hi)):
            yield "linmap_stack", tuple((x, "base") for x in layers), r, a, c.n_pcs
        for first, last in (("base", "mix"), ("mix", "base")):
            yield "linmap_stack@hybrid", ((lo, first), (hi, last)), r, a, c.n_pcs


def _spec(row):
    if "adapter_id" in row:
        return {"adapter": AdapterSpec(row["adapter_id"], row["path"])}
    parts = tuple(AffineSpec(i, layer, row["alpha"] / len(row["layers"]))
                  for i, layer in zip(row["ids"], row["layers"]))
    return {"affine": parts[0] if len(parts) == 1 else AffineStackSpec(parts)}


def _csv(path, rows):
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(path)


class SearchExperiment(ScaleExperiment):
    def _method_names(self):
        return ["baseline", *self.state["fitted"]]

    def _eval_named(self, name, split):
        row = self.state["fitted"][name]["row"]
        if row is not None:
            return self.evaluate(name.partition("@")[0], split, tag=name, **_spec(row))

    def _states(self, examples, teacher):
        make = self._teacher()[1] if teacher else None
        values, ok = [], []
        for t, b in examples:
            p = self._prompt(t, b)
            action, states = self.backend.score_call_points(make(p) if make else p, self.cfg.act.layers)
            ok.append(S.score_action(action, t.branch(b)))
            values.append(states)
        return {k: np.stack([v[k] for v in values]) for k in self.cfg.act.layers}, ok

    def _targets_for_search(self, times):
        start = perf_counter()
        examples = [(t, b) for t in self._supervised_tasks() for b in (0, 1)]
        h, ok = self._states(examples, False)
        gold = [sorted(t.branch(b).allowed_actions)[0] for t, b in examples]
        targets = {(k, "base"): IV.contrast_targets(x, ok, gold) for k, x in h.items()}
        times["base_s"] = perf_counter() - start
        start = perf_counter()
        ht, correct = self._states(examples, True)
        for k, x in h.items():
            teacher = IV.teacher_targets(x, ht[k], correct)
            targets[k, "mix"] = IV.mix_targets(teacher, targets[k, "base"], correct)
        times["teacher_s"] = perf_counter() - start
        return h, targets

    def _begin_search(self, ref):
        self._need("data")
        self.store.cache_root = self.dir / "cache"
        self._caches()
        self._prompt(self._supervised_tasks()[0], 0)  # initialize the chat template / call format
        self._prompts.clear()
        info = self.backend.info()
        if ref and any(info[k] != ref["backend"][k] for k in
                       ("model", "dtype", "chat_template_hash", "action_format")):
            raise ValueError("model/template differs from LoRA training")
        self._write_manifest(backend=info)

    def search(self, ref):
        self._begin_search(ref)
        c = self.cfg.act
        times = {}
        started = perf_counter()
        h, targets = self._targets_for_search(times)
        start = perf_counter()
        base = self.evaluate("baseline", "val")
        bs = self.summarize(base)
        self.state["records"] = {"val": {"baseline": base}}
        self.state["summaries"]["val"]["baseline"] = bs
        times["baseline_val_s"] = perf_counter() - start
        maps, rows = {}, []
        for name, parts, rank, alpha, pcs in grid(c):
            ids, ranks, fit_s = [], [], 0.
            for layer, kind in parts:
                key = (layer, kind, rank, pcs)
                if key not in maps:
                    t0 = perf_counter()
                    am = IV.fit_affine(h[layer], targets[layer, kind], rank, pcs, c.ridge, self.cfg.data.seed)
                    aid = self._register_affine(am)
                    self._save_affines("search", {aid})
                    elapsed = perf_counter() - t0
                    # P has orthonormal rows, so U and U @ P have the same nonzero singular values.
                    sv = np.linalg.svd(am.U.astype(float), compute_uv=False)
                    maps[key] = (aid, int(np.sum(sv > sv[0] * 1e-6)), elapsed)
                aid, actual, seconds = maps[key]
                ids.append(aid)
                ranks.append(actual)
                fit_s += seconds
            kinds = [p[1] for p in parts]
            prep = times["base_s"] + (times["teacher_s"] if "mix" in kinds else 0) + fit_s
            candidate = dict(method=name, layers=[p[0] for p in parts], targets=kinds, ids=ids,
                             rank=rank, effective_ranks=ranks, alpha=alpha, n_pcs=pcs, prepare_s=prep)
            t0 = perf_counter()
            recs = self.evaluate(name.partition("@")[0], "val", write=False, **_spec(candidate))
            rows.append(self._row(self.summarize(recs, base), bs, **candidate, val_s=perf_counter() - t0))
            if len(rows) % 12 == 0:
                _csv(self.dir / "grid.csv", rows)
        _csv(self.dir / "grid.csv", rows)
        times.update(fit_s=sum(m[2] for m in maps.values()), val_s=sum(r["val_s"] for r in rows),
                     search_s=perf_counter() - started)
        self._save_json("timing.json", times)
        self._select_rows(rows)
        self._finish_search(ref, base, bs)
        return times, rows

    def _finish_search(self, ref, base, bs):
        if ref is None:  # mock only
            if self.cfg.model.name != "mock":
                raise ValueError("missing reference")
            _, examples = self._sft_examples()
            path = self.dir / "mock-lora"
            self.backend.train_adapter(examples, self.cfg.lora, 3e-4, 2, str(path))
            ref = dict(adapter_id="mock", path=str(path), prepare_s=0., source="mock")
        lora = self.evaluate("lora", "val", write=False, **_spec(ref))
        row = self._row(self.summarize(lora, base), bs, **{k: v for k, v in ref.items()
                                                          if k not in ("data", "backend")})
        self._keep("lora", [row])
        self._save_json("fitted.json", self.state["fitted"])
        self._val_compare()
        self._mark("fit")

    def _keep(self, name, candidates):
        row = _select(candidates, self.cfg.steer.max_specificity_drop)
        self.state["fitted"][name] = dict(row=row, rows=candidates)
        if row is None:
            self.flags.append(f"{name} пропущен на переносе из-за падения специфичности на val")

    def _select_rows(self, rows):
        self.state["fitted"] = {}
        for name in ("linmap@original", "linmap_mix", *FAMILIES):
            self._keep(name, [r for r in rows if r["method"] == name])
        for rank in self.cfg.act.ranks:
            self._keep(f"linmap@r{rank}", [r for r in rows if r["method"] == "linmap" and
                                          r["layers"] == [self.cfg.act.layers[1]] and
                                          r["rank"] == rank and r["alpha"] == 1.5])


def _rows(exp, n, first):
    fitted = exp.state["fitted"]
    for group in ("seen", "unseen"):
        split = "transfer:" + group
        methods = exp.state["records"][split]
        for name in exp._method_names():
            params = fitted[name]["row"] if name in fitted else {}
            row = dict(run_id=exp.run_id, pairs=n, group=group, method=name,
                       status="ok" if name in methods else "failed_val_specificity")
            if name in methods:
                summary = exp.state["summaries"][split][name]
                for k in ("success", "sensitivity", "specificity", "latency_p50_ms", "latency_p95_ms",
                          "n_changing", "n_invariant"):
                    row[k] = summary[k]
                row["prepare_min"] = params.get("prepare_s", 0.) / 60
                if "layers" in params:
                    for k in ("layers", "targets", "alpha", "rank", "n_pcs", "effective_ranks"):
                        row[k] = params[k]
                    for label, ref in [("lora_same", methods.get("lora")), ("lora_55", first[group]),
                                       ("original", methods.get("linmap@original")),
                                       ("single", methods.get("linmap")), ("stack", methods.get("linmap_stack"))]:
                        if ref:
                            diff = exp.compare(methods[name], ref)
                            for k in ("mean_diff", "ci_low", "ci_high"):
                                row[f"{k}_vs_{label}"] = diff[k]
                    if "lora" in methods:
                        row["speedup_same"] = fitted["lora"]["row"]["prepare_s"] / params["prepare_s"]
                    if first[group]:
                        row["speedup_55"] = first["seconds"] / params["prepare_s"]
            yield row


def run_search(model=MODEL, *, root: Path | None = None):
    return _run_series(model, root, SearchExperiment, search_config, "search", _rows)


def _run_series(model, root, experiment, config, folder, report_rows):
    store = Store(root)
    refs = {n: load_reference(store.results, n, model) if model != "mock" else None for n in SIZES}
    previous, first, metrics, durations, candidates = None, {}, [], [], []
    for n in SIZES:
        start = perf_counter()
        exp = experiment(config(n, model), root=root, verbose=False)
        exp.data()
        data = exp.check_data(n)
        if previous is None:
            out = store.results / folder / exp.run_id
            out.mkdir(parents=True)
        elif (previous["eval"] != data["eval"] or
              previous["train"] != data["train"][:len(previous["train"])]):
            raise ValueError("training sets not nested or evaluation changed")
        previous = data
        ref = refs[n]
        if ref and (sha(data["train"]) != sha(ref["data"]["train"]) or
                    data["eval"]["val"] != ref["data"]["eval"]["val"]):
            raise ValueError(f"{n}: LoRA/steering train or validation mismatch")
        times, grid_rows = exp.search(ref)
        candidates.extend(dict(pairs=n, run_id=exp.run_id, **r) for r in grid_rows)
        _csv(out / "validation.csv", candidates)
        t0 = perf_counter()
        exp.transfer()
        times["transfer_s"] = perf_counter() - t0
        if not first:
            first = {g: exp.state["records"]["transfer:" + g].get("lora") for g in ("seen", "unseen")}
            first["seconds"] = exp.state["fitted"]["lora"]["rows"][0]["prepare_s"]
        metrics.extend(report_rows(exp, n, first))
        times["wall_s"] = perf_counter() - start
        durations.append(dict(pairs=n, run_id=exp.run_id, **times))
        exp._save_json("timing.json", times)
        _csv(out / "timing.csv", durations)
        _csv(out / "summary.csv", metrics)
        msg = f"{n} пар · поиск {times['search_s']/60:.1f} мин · всего {times['wall_s']/60:.1f} мин"
        exp.report(conclusion=f"Разведка. {msg}. Валидировано {len(grid_rows)} вариантов. {out}/summary.csv",
                   next_step="Сравнить перенос выбранных карт с исходной картой и LoRA по обеим группам.")
        print(msg, flush=True)
        del exp
        gc.collect()
    print(out)
    return pd.DataFrame(metrics), pd.DataFrame(durations), pd.DataFrame(candidates)


def plot_search(frame):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharey=True, layout="constrained")
    groups = [[(f"linmap@r{r}", f"r = {r}") for r in RANKS],
              [("linmap@original", "Исходная"), ("linmap", "Один слой"),
               ("linmap_stack", "Несколько слоёв"), ("linmap_stack@hybrid", "Гибрид")]]
    for i, curves in enumerate(groups):
        for j, (group, title) in enumerate([("seen", "Знакомые типы"), ("unseen", "Новые типы")]):
            ax = axes[i, j]
            data = frame[frame.group == group]
            for (method, label), color, marker in zip(curves + [("lora", "LoRA")],
                                                     ("#54718b", "#057967", "#c75024", "#7352b2", "#182433"),
                                                     ("o", "s", "^", "D", "x")):
                part = data[data.method == method]
                ax.plot(part.pairs, part.success, marker=marker, label=label, color=color,
                        ls="--" if method == "lora" else "-")
            ax.set(xticks=SIZES, xlabel="Обучающих пар", ylim=(0, 1.04))
            ax.set_title(("Ранг" if i == 0 else "Метод") + " · " + title.lower())
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(alpha=.15)
            if j == 0:
                ax.set_ylabel("Доля верных действий")
            else:
                ax.legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False)
    return fig
