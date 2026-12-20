"""Frozen replication of experiment 26 and a matched continuation ablation."""
from __future__ import annotations

from dataclasses import replace
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from . import interventions as IV, simulator as S
from .feedback import FeedbackExperiment, SEARCH, _probe_search
from .ijcai_runs import MODEL, controlled
from .methods import AffineSpec
from .pair_grid import PairGridExperiment, grid_config, name_for
from .search import _csv, _spec
from .store import Store, file_sha, sha

DRAW = (401, 402, 403, 404, 405)
SIZES = (55, 110, 220)
ROUTE = name_for(2., "search", "krr1")
LINEAR = name_for(2., "search")
BOOKS = {40: "40_route_replication", 41: "41_route_stages"}


def holdouts(number, size):
    groups = {}
    if number == 40:
        for seed in (4001, 4002):
            for name, tasks in S.build_transfer_set(size, seed).items():
                groups[f"{name}_{seed}"] = [
                    replace(t, task_id=f"s{seed}_{t.task_id}") for t in tasks]
    else:
        groups = S.build_transfer_set(size, 4101)
        empty = controlled(size // 2, 4102, compound=True)
        for t in empty:
            for b in (0, 1):
                t.branch(b).state["alternatives"] = {}
        groups["empty_catalog"] = empty
    prompts = [sha(t.prompt(b)) for group in groups.values() for t in group for b in (0, 1)]
    past = {sha(t.prompt(b)) for group in S.build_transfer_set(200, 2626).values()
            for t in group for b in (0, 1)}
    if len(set(prompts)) != len(prompts) or past.intersection(prompts):
        raise ValueError("duplicate observation or overlap with 26")
    return groups


def config(number, n, draw, size, model):
    cfg = grid_config(n, model)
    cfg.name = f"repeat-{number}-{draw}-{n}"
    cfg.notebook = f"notebooks/{BOOKS[number]}.ipynb"
    cfg.act.alphas = [1.5]
    cfg.act.select = "val"
    cfg.transfer.seed = 4001 if number == 40 else 4101
    cfg.transfer.n_tasks = size
    cfg.episode.enabled = number == 41
    cfg.episode.on_val = False
    cfg.eval.methods = ["linmap"]
    if number == 40 and n == 55:
        cfg.eval.methods += ["baseline", "lora"]
    cfg.notes = (f"№{number}. Фиксированный {ROUTE}. Train seed {draw}, {n} вложенных пар. "
                 f"Перенос {cfg.transfer.seed} и {cfg.transfer.seed+1}. Без отбора. Test закрыт.")
    return cfg


class Repeat(FeedbackExperiment, PairGridExperiment):
    def _train_metadata(self):
        return dict(pair_weights=[1., 2.], route=ROUTE, fixed=True)

    def prepare_repeat(self, number, n):
        self.episodes_by_tag = {}
        data, elapsed = self._extract()
        # This is the fitting path of 26. No validation sweep or LOTO selection.
        fitted = self._fit_fold(data, "full", elapsed, weights=(1., 2.))
        keys = ["pair", ROUTE]
        if number == 40:
            keys += [LINEAR, "krr1"]
        self._save_json("components.json", {k: fitted[k] for k in ("pair", ROUTE, LINEAR, "krr1")})
        specs = {k: _spec(fitted[k]) for k in keys}
        costs = {k: fitted[k]["prepare_s"] for k in keys}
        self.by_stage = {}
        if number == 41:
            (states, ok, gold, _, _) = data
            h = states[self.cfg.act.layers[0]]
            start = perf_counter()
            count = self.stages(h, IV.contrast_targets(h, ok, gold), controls=False)
            extra = perf_counter() - start
            self._save_json("stage.json", dict(second=vars(self.second), observations=count, extra_s=extra))
            for key, name in (("pair", "stage"), (ROUTE, "route_stage")):
                first = specs[key]["affine"]
                aid = "stage-" + sha([vars(first), vars(self.second)])
                self.by_stage[aid] = first
                specs[name] = {"affine": AffineSpec(aid, first.layer, 1.)}
                costs[name] = costs[key] + extra
        elif n == 55:
            specs = {"baseline": {}, **specs}
            costs["baseline"] = 0.
            start = perf_counter()
            specs["lora"] = self.train_lora()
            costs["lora"] = perf_counter() - start
        self.finalize(specs, costs)
        return specs, costs

    def _model_decision(self, mr, p, trial, with_args=False):
        first = self.by_stage.get(getattr(mr.affine, "affine_id", ""))
        if first is not None:
            current = self.second if p.messages[-1].get("name") == SEARCH else first
            mr = replace(mr, affine=current)
        return super()._model_decision(mr, p, trial, with_args)


def _key(r):
    return r["task_id"], r["branch"], r["trial"]


def _pairs(records, metric):
    by_id = {}
    for r in sorted(records, key=_key):
        by_id.setdefault(r["task_id"], []).append(int(r[metric]))
    if (len({_key(r) for r in records}) != len(records) or
            any(len(v) != 2 for v in by_id.values())):
        raise ValueError("incomplete evaluation pair")
    return {k: sum(v)/2 for k, v in by_id.items()}


def _diagnostics(exp, rows, number):
    results = {}
    for row in rows:
        group, name = row["group"], row["method"]
        split = "transfer:" + group
        tag = name if name in ("baseline", "lora") else "linmap@" + name
        pred = exp.state["records"][split][tag]
        if name in (ROUTE, "route_stage"):
            row["kernel_fraction"] = np.mean([r["route_kernel"] for r in pred])
        if number == 40:
            results.setdefault(group, {})[name] = _pairs(pred, "ok")
        else:
            eps = exp.episodes_by_tag[split, tag]
            results.setdefault(group, {})[name] = _pairs(eps, "success")
            row["confirmed"] = sum(e["success"] and e["reason"] == "order confirmed" for e in eps)
            row["handoff"] = sum(e["success"] and e["reason"] == "handed over to the user" for e in eps)
            post = [step for e in eps for prev, step in zip(e["steps"], e["steps"][1:])
                    if prev["action"] == SEARCH]
            row["post_search_n"] = len(post)
            row["post_search_ok"] = sum(int(s["ok"]) for s in post)
            row["post_search_proceed"] = sum(s["action"] == "proceed" for s in post)
            if name in ("stage", "route_stage"):
                ref = "pair" if name == "stage" else ROUTE
                before = exp.state["records"][split]["linmap@" + ref]
                if [(_key(r), r["action"]) for r in pred] != [(_key(r), r["action"]) for r in before]:
                    raise RuntimeError("continuation changed the first action")
    return results


def _one(number, n, draw, groups, cfg, root):
    exp = Repeat(cfg, root=root, verbose=False)
    train = exp.inputs(groups, draw)
    exp.setup()
    specs, costs = exp.prepare_repeat(number, n)
    rows = exp.assess(groups, specs, costs, rollout=number == 41)
    pairs = _diagnostics(exp, rows, number)
    if number == 41:
        _probe_search(exp, groups, specs, rows)
    for row in rows:
        row.update(draw=draw, train_hash=sha(train), base55_hash=sha(train[:55]))
    exp.report(conclusion=f"№{number} · train {draw}/{n}. Фиксированные сравнения. Разведка.",
               next_step="Сопоставить парные разности по пяти составам. Test закрыт.")
    return dict(train=train, rows=rows, pairs=pairs, run_id=exp.run_id)


def _crossed(values):
    """Resample draws and paired tasks separately. Evaluation tasks recur across draws."""
    rng = np.random.default_rng(4041)
    draws, tasks = values.shape
    sample = []
    for _ in range(50):
        i = rng.integers(draws, size=(100, draws, 1))
        j = rng.integers(tasks, size=(100, 1, tasks))
        sample.extend(values[i, j].mean(axis=(1, 2)))
    return np.quantile(sample, [.025, .05, .975])


def analyze(number, runs, draws):
    frame = pd.DataFrame([row for result in runs.values() for row in result["rows"]])
    contrasts = ([(ROUTE, "lora"), (ROUTE, LINEAR), (ROUTE, "krr1"), (ROUTE, "pair")]
                 if number == 40 else [("stage", "pair"), ("route_stage", ROUTE),
                                       ("route_stage", "stage"), ("route_stage", "pair")])
    summary = []
    sets = {g: [g] for g in sorted(frame.group.unique())}
    if number == 40:
        for label in ("seen", "unseen"):
            sets[label] = [f"{label}_{seed}" for seed in (4001, 4002)]
    for group, parts in sets.items():
        for n in SIZES:
            for name, ref in contrasts:
                comparisons = []
                for draw in draws:
                    current = runs[draw, n]["pairs"]
                    control_pairs = runs[draw, 55 if ref == "lora" else n]["pairs"]
                    a = {k: v for g in parts for k, v in current[g][name].items()}
                    b = {k: v for g in parts for k, v in control_pairs[g][ref].items()}
                    if set(a) != set(b):
                        raise ValueError("unmatched tasks")
                    comparisons.append([(a[k], b[k]) for k in sorted(a)])
                matrix = np.array(comparisons)
                score, control = matrix[:, :, 0], matrix[:, :, 1]
                delta = score - control
                low, bound, high = _crossed(delta)
                row = dict(group=group, train=n, method=name, reference=ref, score=score.mean(),
                           control=control.mean(), diff=delta.mean(), low=low, high=high,
                           lower95=bound, min_draw=score.mean(1).min(), max_draw=score.mean(1).max(),
                           wins=int((delta.mean(1) > 0).sum()))
                if ref == "lora":
                    part = frame[frame.group == parts[0]]
                    times = part[(part.method == name) & (part.train == n)].set_index("draw").prepare_s
                    lora = part[part.method == "lora"].set_index("draw").prepare_s
                    row.update(speedup_median=(lora/times).median(),
                               draws_at_83=int((score.mean(1) >= .83).sum()),
                               gap_within_5pp=bool(bound >= -.05))
                summary.append(row)
    return frame, pd.DataFrame(summary)


def run(number, *, model=MODEL, root=None, draws=DRAW, size=None, resume=True):
    """One durable checkpoint after each complete fit and all its evaluations."""
    if number not in BOOKS or not draws or len(set(draws)) != len(draws):
        raise ValueError("invalid study or duplicate train seeds")
    size = size or (200 if number == 40 else 32)
    groups = holdouts(number, size)
    store = Store(root)
    out = store.results / "ijcai" / str(number)
    out.mkdir(parents=True, exist_ok=True)
    package = Path(__file__).parent
    version = sha([(p.relative_to(package).as_posix(), file_sha(p)) for p in sorted(package.rglob("*.py"))])
    runs = {}
    for draw in draws:
        previous = []
        for n in SIZES:
            cfg = config(number, n, draw, size, model)
            token = sha([version, cfg.hash(), number, draw, n, size, model])
            checkpoint = out / f"{draw}_{n}_{token}.json"
            if resume and checkpoint.exists():
                result = json.loads(checkpoint.read_text())
                folder = store.results / "runs" / result["run_id"]
                if not (folder/"report.md").exists():
                    raise RuntimeError(f"missing run for {checkpoint.name}")
            else:
                result = _one(number, n, draw, groups, cfg, root)
                result["train"] = [list(t) for t in result["train"]]
                tmp = checkpoint.with_suffix(".tmp")
                tmp.write_text(json.dumps(result, default=lambda x: x.item(), ensure_ascii=False))
                tmp.replace(checkpoint)
                gc.collect()
            if result["train"][:len(previous)] != previous or len(result["train"]) != n:
                raise RuntimeError("train is not nested")
            previous = result["train"]
            runs[draw, n] = result
            _csv(out/"progress.csv", [r for result in runs.values() for r in result["rows"]])
    frame, contrasts = analyze(number, runs, draws)
    _csv(out/"summary.csv", frame.to_dict("records"))
    _csv(out/"comparisons.csv", contrasts.to_dict("records"))
    return frame, contrasts
