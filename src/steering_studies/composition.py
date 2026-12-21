"""42. Compare natural prefixes with round-robin sampling on matched training pools."""
from collections import Counter, defaultdict, deque
import gc
import numpy as np
import pandas as pd

from steering_tool_feedback import simulator as S
from steering_tool_feedback.replication import Repeat, MODEL, ROUTE, config, _crossed
from steering_tool_feedback.search import _spec, _csv
from steering_tool_feedback.store import sha, Store


def balanced(tasks):
    """Cycle over requirement types; within each alternate explicit/implicit where possible."""
    bins = defaultdict(lambda: {True: deque(), False: deque()})
    for i, t in enumerate(tasks):
        bins[S.requirement_kind(t)][t.condition_explicit].append(i)
    order = []
    position = Counter()
    while len(order) < len(tasks):
        for kind in sorted(bins):
            group = bins[kind]
            desired = position[kind] % 2 == 0
            queue = group[desired] or group[not desired]
            if queue:
                order.append(queue.popleft())
                position[kind] += 1
    return order


def _draw(draw, groups, model, root):
    cfg = config(40, 220, draw, sum(map(len, groups.values())), model)
    cfg.name = f"composition-42-{draw}"
    cfg.notebook = "notebooks/42_composition.ipynb"
    cfg.transfer.seed = 4201
    cfg.notes = f"№42 · пул {draw}, префикс против баланса, 55/110/220. Без подбора и test."
    exp = Repeat(cfg, root=root, verbose=False)
    exp.inputs(groups, draw)
    exp.setup()
    exp.by_stage, exp.episodes_by_tag = {}, {}
    data, elapsed = exp._extract()
    states, ok, gold, kinds, tasks = data
    order = balanced(tasks)
    specs, costs, metadata, membership = {}, {}, {}, {}
    for n in (55, 110, 220):
        for policy, indices in (("prefix", list(range(n))), ("balanced", sorted(order[:n]))):
            if n == 220 and policy == "balanced":
                assert indices == list(range(220))
                continue
            subset = [tasks[i] for i in indices]
            branches = np.array([2*i+b for i in indices for b in (0, 1)])
            fold = ({k: v[branches] for k, v in states.items()}, ok[branches], gold[branches],
                    kinds[branches], subset)
            key = f"{policy}_{n}"
            membership[key] = [t.task_id for t in subset]
            # Precompute individual states once. All targets, PCA and maps use only the subset.
            fitted = exp._fit_fold(fold, key, 0., weights=(1., 2.))
            exp._save_json(f"models_{key}.json", {k: fitted[k] for k in ("pair", ROUTE)})
            for method in ("pair", ROUTE):
                tag = f"{key}_{method}"
                specs[tag], costs[tag] = _spec(fitted[method]), None
                counts = Counter(S.requirement_kind(t) for t in subset)
                metadata[tag] = dict(train=n, method=method, sampling=policy, draw=draw,
                    explicit=sum(t.condition_explicit for t in subset),
                    late=sum(t.critical_step_position == "late" for t in subset),
                    task_hash=sha([S.signature(t) for t in subset]),
                    **{k: counts[k] for k in ("deadline", "budget", "quantity", "access", "none")})
    exp._save_json("membership.json", dict(pool_seconds=elapsed, tasks=membership))
    exp.finalize(specs, costs)
    rows = exp.assess(groups, specs, costs)
    paired = {}
    for row in rows:
        tag = row["method"]
        row.update(metadata[tag])
        records = exp.state["records"]["transfer:"+row["group"]]["linmap@"+tag]
        paired[row["group"], tag] = { (r["task_id"], r["branch"]): int(r["ok"]) for r in records }
    exp.report(conclusion="№42 · объём train и состав в membership.json, общий пул 220.",
               next_step="Сравнить отбор по составу при одинаковом размере train.")
    return rows, paired


def run(*, model=MODEL, root=None, draws=(421, 422, 423, 424, 425), size=100):
    groups = S.build_transfer_set(size, 4201)
    out = Store(root).results / "ijcai/42"
    out.mkdir(parents=True, exist_ok=True)
    rows, comparisons = [], defaultdict(list)
    for draw in draws:
        block, pairs = _draw(draw, groups, model, root)
        rows.extend(block)
        for group in groups:
            for n in (55, 110):
                for method in ("pair", ROUTE):
                    a, b = [pairs[group, f"{policy}_{n}_{method}"] for policy in ("balanced","prefix")]
                    assert a.keys() == b.keys()
                    comparisons[group, n, method].append(
                        np.array([a[k]-b[k] for k in sorted(a)]).reshape(-1, 2).mean(1))
        _csv(out/"summary.csv", rows)
        gc.collect()
    stats = []
    for (group, n, method), vals in comparisons.items():
        diff = np.array(vals)
        low, _, high = _crossed(diff)
        stats.append(dict(group=group, train=n, method=method, balanced_minus_prefix=diff.mean(),
                          low=low, high=high, wins=int((diff.mean(1)>0).sum())))
    _csv(out/"comparisons.csv", stats)
    return pd.DataFrame(rows), pd.DataFrame(stats)
