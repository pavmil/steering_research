"""44. Replay the LoRA control from 40, recording gradients and actual AdamW updates."""
from contextlib import contextmanager
import gc
import json
from math import ceil, isfinite
import numpy as np
import pandas as pd

from steering_tool_feedback.replication import Repeat, config, holdouts, MODEL, _key
from steering_tool_feedback.search import _csv
from steering_tool_feedback.store import Store


@contextmanager
def observe(path):
    import torch
    from torch.optim.optimizer import register_optimizer_step_pre_hook, register_optimizer_step_post_hook

    trace, old = [], []
    def norm(items):
        values = [x.float().norm() for x in items]
        return torch.stack(values).norm().item() if values else 0.

    def before(opt, args, kwargs):
        if not isinstance(opt, torch.optim.AdamW):
            return
        params = [p for group in opt.param_groups for p in group["params"]]
        old[:] = [(p, p.detach().clone()) for p in params]
        grads = [p.grad.detach() for p in params if p.grad is not None]
        trace.append(dict(step=len(trace)+1, parameters=len(params), gradients=len(grads),
                          grad_norm=norm(grads)))

    def after(opt, args, kwargs):
        if not isinstance(opt, torch.optim.AdamW):
            return
        row = trace[-1]
        row["update_norm"] = norm(p.detach()-v for p, v in old)
        old.clear()
        for key in ("grad_norm", "update_norm"):
            if not isfinite(row[key]):
                row[key] = None
        with path.open("a") as f:
            f.write(json.dumps(row)+"\n")

    pre = register_optimizer_step_pre_hook(before)
    post = register_optimizer_step_post_hook(after)
    try:
        yield trace
    finally:
        pre.remove()
        post.remove()


def matrices(folder):
    from safetensors.numpy import load_file
    weights = load_file(folder/"lora/adapter_model.safetensors")
    b = [v for k,v in weights.items() if "lora_B" in k]
    return dict(b_total=len(b), b_nonzero=sum(bool(np.any(v)) for v in b),
                finite=all(bool(np.isfinite(v).all()) for v in weights.values()))


def health(trace, expected, weights):
    good = sum((x["grad_norm"] or 0)>0 and (x["update_norm"] or 0)>0
               and x["gradients"] == x["parameters"] for x in trace)
    return dict(steps=len(trace), expected=expected, live_steps=good,
                status="ok" if (good == len(trace) == expected > 0 and weights["finite"]
                                and weights["b_nonzero"] == weights["b_total"] > 0) else "inspect")


class Audit(Repeat):
    def train_lora(self):
        if self.cfg.model.name == "mock":
            self.check = dict(status="mock", steps=0, live_steps=0)
            return super().train_lora()
        with observe(self.dir/"steps.jsonl") as trace:
            spec = super().train_lora()
        info = json.loads((self.dir/"adapter_info.json").read_text())
        weights = matrices(self.dir)
        expected = info["epochs"] * ceil(info["n_examples"]/self.cfg.lora.grad_accum)
        self.check = dict(**weights, **health(trace, expected, weights),
                          start_loss=info["epoch_losses"][0], end_loss=info["epoch_losses"][-1])
        self._save_json("audit.json", self.check)
        return spec


def archive(exp, draw):
    path = exp.store.results/"ijcai/40/summary.csv"
    if not path.exists() or exp.cfg.model.name == "mock":
        return None
    df = pd.read_csv(path)
    ids = df.loc[(df.draw == draw) & (df.train == 55) & (df.method == "lora"), "run_id"].unique()
    if not len(ids):
        return None
    run, = ids
    folder = exp.store.results/"runs"/run
    if not folder.exists():
        return None
    for name in ("fixed_train.json", "transfer_sets.json", "manifest.json"):
        a, b = [json.loads((d/name).read_text()) for d in (exp.dir, folder)]
        if name == "manifest.json":
            a, b = a["backend"], b["backend"]
        if a != b:
            raise ValueError(f"mismatch with 40 in {name}")
    return folder


def _trial(model, root, size, groups, draw, seed):
    cfg = config(40, 55, draw, size, model)
    cfg.name = f"audit-44-{draw}-{seed}"
    cfg.notebook = "notebooks/44_lora_audit.ipynb"
    cfg.lora.seed = seed
    cfg.notes = f"№44 · LoRA 55, состав {draw}, seed {seed}, диагностика AdamW. Без отбора."
    exp = Audit(cfg, root=root, verbose=False)
    exp.inputs(groups, draw)
    exp.setup()
    prior = archive(exp, draw)
    specs, costs = exp.prepare_repeat(40, 55)
    rows = exp.assess(groups, {k:specs[k] for k in ("baseline","lora")}, costs)
    old = matrices(prior) if prior else {}
    for row in rows:
        group = row["group"]
        records = exp.state["records"]["transfer:"+group]
        a, b = (sorted(records[k], key=_key) for k in ("baseline","lora"))
        assert list(map(_key,a)) == list(map(_key,b))
        row.update(draw=draw, seed=seed, n=len(a), archive=prior.name if prior else None,
                   **exp.check, old_b_nonzero=old.get("b_nonzero"),
                   changed_scores=sum(x["scores"]!=y["scores"] for x,y in zip(a,b)),
                   changed_actions=sum(x["action"]!=y["action"] for x,y in zip(a,b)))
        if prior:
            path = prior/"decisions"/f'transfer-{group}__{row["method"]}.jsonl'
            original = sorted(map(json.loads, path.read_text().splitlines()), key=_key)
            assert list(map(_key,original)) == list(map(_key,a))
            row["archive_agreement"] = np.mean([x["action"] == y["action"] for x,y in zip(
                original, sorted(records[row["method"]],key=_key))])
    if not any(r["changed_scores"] for r in rows) and exp.check["status"] == "ok":
        for row in rows:
            row["status"] = "inspect"
    exp._save_json("comparison.json", rows)
    exp.report(conclusion=f"№44 · LoRA {draw}/{seed}, проверка {rows[0]['status']}.",
               next_step="Сопоставить повторы отдельно. Сохранить исходную оценку №40 и отметить сбой.")
    return rows


def run(*, model=MODEL, root=None, trials=((404,0),(404,1),(405,0)), size=200):
    groups = holdouts(40, size)
    out = Store(root).results/"ijcai/44"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for draw, seed in trials:
        rows.extend(_trial(model, root, size, groups, draw, seed))
        _csv(out/"summary.csv", rows)
        gc.collect()
    return pd.DataFrame(rows)
