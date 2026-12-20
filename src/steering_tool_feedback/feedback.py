"""Exploratory studies 37–39. No hyperparameter selection, no final test."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax
from sklearn.linear_model import LogisticRegression

from . import episodes, interventions as IV, simulator as S
from .backends.base import ResolvedNonlinear
from .budget import first_token_states
from .ijcai_runs import FixedExperiment, MODEL, controlled, make_config
from .methods import AdapterSpec, AffineSpec, MethodRun, MethodSpec
from .paired_objective import _features, pair_map
from .search import _csv, load_reference
from .store import sha

NAMES = {37: "37_stage", 38: "38_eligibility", 39: "39_logits"}
ORDER, SEARCH = "place_order", "search_alternative"
ACTIONS = tuple(S.ACTIONS)


def conditions(number, size):
    groups = S.build_transfer_set(size, 3701 if number == 37 else 3801)
    if number == 37:
        # Either both branches have an alternative in the catalogue or neither does.
        # Nothing in the first observation identifies the empty catalogue.
        tasks = controlled(size // 2, 3702, compound=True)
        for t in tasks:
            for b in (0, 1):
                t.branch(b).state["alternatives"] = {}
        groups["empty_catalog"] = tasks
    else:
        groups["single_field"] = controlled(80 if size == 200 else size // 2, 3802)
    return groups


def after_search(t, b, empty):
    """Create one truthful training continuation. The initial request stays fixed."""
    env = episodes.Env(t, b)
    if SEARCH not in env.expected():
        raise ValueError("search is not allowed")
    if empty:
        env.state["alternatives"] = {}
    args = {"item": t.tool_call["arguments"]["item"]}
    result = env.step(SEARCH, args)
    obs = S.tool_message(result.result, env.style)
    messages = [*t.prompt(b), S.tool_call_message(SEARCH, args), obs]
    field = S.essential_substring(obs["content"], result.essential_key)
    expected = env.expected()
    goal = "stop_no_option" if empty else ORDER
    if goal not in expected:
        raise ValueError("unexpected training catalogue")
    return messages, field, expected, goal


@dataclass
class Experts:
    yes: IV.AffineMap
    no: IV.AffineMap
    weight: np.ndarray
    intercept: float
    mode: str

    def __call__(self, h):
        p = expit(h @ self.weight + self.intercept)
        if self.mode == "hard":
            p = float(p >= .5)
        elif self.mode == "uniform":
            p = .5
        return p * self.yes(h) + (1.-p) * self.no(h)


def fit_experts(h, d, can_order, cfg):
    """Fit on two disjoint training subsets. Test-time gate sees only h."""
    origin, proj, z = _features(h, cfg)
    scale = z.std(0) + 1e-6
    gate = LogisticRegression(C=1., max_iter=500).fit(z / scale, can_order)
    w = proj @ (gate.coef_[0] / scale)
    bias = float(gate.intercept_[0] - origin @ w)
    def expert(mask):
        return IV.fit_affine(h[mask], d[mask], cfg.act.ranks[0] // 2, cfg.act.n_pcs,
                             cfg.act.ridge, cfg.data.seed)
    return expert(can_order), expert(~can_order), w, bias


def score_vector(scores):
    return np.array([scores[a] for a in ACTIONS], dtype=float)


def fit_bias(scores, allowed, conditional):
    """Minimize multi-label cross entropy on train only, uniform over valid choices."""
    center = scores.mean(0)
    scale = scores.std(0) + 1e-6
    z = (scores - center) / scale if conditional else np.empty((len(scores), 0))
    x = np.column_stack((z, np.ones(len(z))))
    y = np.array([[a in actions for a in ACTIONS] for actions in allowed], float)
    if (y.sum(1) == 0).any():
        raise ValueError("missing train label")
    y /= y.sum(1, keepdims=True)
    def loss(flat):
        w = flat.reshape(x.shape[1], len(ACTIONS))
        logits = scores + x @ w
        ce = (logsumexp(logits, axis=1) - (y * logits).sum(1)).mean()
        grad = x.T @ (softmax(logits, axis=1) - y) / len(x)
        return ce + .0005 * flat @ flat, grad.ravel() + .001 * flat
    result = minimize(loss, np.zeros(x.shape[1] * len(ACTIONS)), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    w = result.x.reshape(x.shape[1], len(ACTIONS))
    return center, scale, w


def shift(scores, fitted):
    # With distinct first tokens the omitted log-normalizer is common to all actions.
    center, scale, w = fitted
    v = score_vector(scores)
    delta = w[-1] if len(w) == 1 else np.r_[(v-center)/scale, 1.] @ w
    return dict(zip(ACTIONS, (v + delta).tolist()))


class FeedbackExperiment(FixedExperiment):
    def save_map(self, name, am):
        aid = self._register_affine(am)
        self._save_affines(name, {aid})
        return AffineSpec(aid, self.cfg.act.layers[0], 1.5)

    def stages(self, h, d, *, controls=True):
        layer, = self.cfg.act.layers
        states, targets, decisions, keys = [], [], [], []
        for t in self._supervised_tasks():
            for b in (0, 1):
                if SEARCH not in t.branch(b).allowed_actions:
                    continue
                for empty in (False, True):
                    msgs, field, allowed, goal = after_search(t, b, empty)
                    meta = dict(task_id=t.task_id, branch=b, allowed=sorted(allowed),
                                pair_type="continuation", variant="baseline", state=b)
                    p = self._prompt_msgs(msgs, field, meta)
                    if self.cfg.model.name == "mock":
                        action, hidden = self.backend.score_call_points(p, [layer])
                    else:
                        action, hidden = first_token_states(self.backend, p, [layer])
                    states.append(hidden[layer])
                    targets.append(goal)
                    decisions.append(action)
                    keys.append((t.task_id, b, empty, p.key))
        x = np.stack(states)
        # Prefer an actual order over a handoff, even though both can be legal.
        # If no base decision hits a target, anchor it to all train states for that target.
        y, pred = np.array(targets), np.array(decisions)
        delta = np.zeros_like(x)
        for name in sorted(set(targets)):
            mask = y == name
            hit = mask & (pred == name)
            ref = x[hit if hit.any() else mask].mean(0)
            delta[mask & ~hit] = ref - x[mask & ~hit]
        self._save_json("continuations.json", dict(keys=keys, targets=targets, predicted=decisions))
        second = pair_map(x, delta, self.cfg)
        self.second = self.save_map("second", second)
        if not controls:
            return len(x)
        self.constant = self.save_map("mean_second", IV.AffineMap(
            np.zeros_like(second.U), second.P, second(x).mean(0).astype("f"), {}))
        self.pooled = self.save_map("pooled", pair_map(np.vstack((h, x)), np.vstack((d, delta)), self.cfg))
        return len(x)

    def experts(self, h, d, gold):
        stock = np.repeat([t.tool_call["tool"] == "check_stock" for t in self._supervised_tasks()], 2)
        yes, no, w, bias = fit_experts(h[stock], d[stock], gold[stock] == ORDER, self.cfg)
        self.save_map("eligible", yes)
        self.save_map("ineligible", no)
        np.savez(self.dir / "gate.npz", weight=w, bias=bias)
        for mode in ("hard", "soft", "uniform"):
            self.predictors[mode] = Experts(yes, no, w, bias, mode)

    def logits(self):
        if self.cfg.decision.mode != "scored":
            raise ValueError("requires complete action scores")
        if self.cfg.model.name != "mock":
            ids = self.backend._candidates()
            if set(ids) != set(ACTIONS) or len({v[0] for v in ids.values()}) != len(ids):
                raise ValueError("ambiguous action prefixes")
        base = self._run("baseline")
        scores, allowed = [], []
        for t in self._supervised_tasks():
            for b in (0, 1):
                out = self._model_decision(base, self._prompt(t, b), 0)
                scores.append(score_vector(out["scores"]))
                allowed.append(t.branch(b).allowed_actions)
        for name in ("bias", "conditional"):
            params = fit_bias(np.stack(scores), allowed, name == "conditional")
            self.shifts[name] = params
            np.savez(self.dir / (name + ".npz"), center=params[0], scale=params[1],
                     weights=params[2], actions=ACTIONS)

    def prepare(self, number, train):
        self.predictors, self.shifts, self.episodes_by_tag = {}, {}, {}
        data, elapsed = self._extract()
        states, ok, gold, _ = data
        h = states[self.cfg.act.layers[0]]
        start = perf_counter()
        d = IV.contrast_targets(h, ok, gold)
        shared = elapsed + perf_counter() - start
        start = perf_counter()
        self.pair = self.save_map("pair", pair_map(h, d, self.cfg))
        pair_cost = shared + perf_counter() - start
        specs = {"baseline": {}, "pair": {"affine": self.pair}}
        costs = dict(baseline=0., pair=pair_cost)
        start = perf_counter()
        params = dict(pair=vars(self.pair))
        if number == 37:
            params["extra_train_observations"] = self.stages(h, d)
            params.update(second=vars(self.second), constant=vars(self.constant), pooled=vars(self.pooled))
            self.experts(h, d, gold)
            variants = ("off_after_search", "mean_after_search", "pooled", "stage", "stage_soft")
        elif number == 38:
            self.experts(h, d, gold)
            variants = ("uniform", "hard", "soft")
        else:
            self.logits()
            variants = ("bias", "conditional", "pair_bias", "pair_conditional")
        params["variants"] = variants
        params["extra_fit_wall_s"] = perf_counter() - start
        self._save_json("feedback.json", params)
        self.variants = variants
        for name in variants:
            specs[name] = {}
            costs[name] = None  # shared fit, no claim of standalone cost
        if self.cfg.model.name == MODEL:
            ref = load_reference(self.store.results, len(train))
            if sha(ref["data"]["train"]) != sha(train) or any(
                ref["backend"][k] != self.backend.info()[k]
                for k in ("model", "dtype", "chat_template_hash", "action_format")
            ):
                raise ValueError("LoRA data or backend mismatch")
            specs["lora"] = {"adapter": AdapterSpec(ref["adapter_id"], ref["path"])}
            costs["lora"] = ref["prepare_s"]
        self.finalize(specs, costs)
        return specs, costs

    def _run(self, method, *args, **kwargs):
        if method in getattr(self, "variants", ()):
            return MethodRun(MethodSpec(method, "baseline"))
        return super()._run(method, *args, **kwargs)

    def _resolve_affine(self, spec):
        if spec.affine_id in self.predictors:
            return ResolvedNonlinear(spec.layer, self.predictors[spec.affine_id], spec.alpha)
        return super()._resolve_affine(spec)

    def _model_decision(self, mr, p, trial, with_args=False):
        name = mr.spec.name
        if name not in getattr(self, "variants", ()):
            return super()._model_decision(mr, p, trial, with_args)
        if name.removeprefix("pair_") in self.shifts:
            if with_args:
                raise ValueError("one-step comparison only")
            source = self._run("linmap", affine=self.pair) if name.startswith("pair_") else self._run("baseline")
            out = super()._model_decision(source, p, trial)
            scores = shift(out["scores"], self.shifts[name.removeprefix("pair_")])
            return dict(out, key=sha([name, out["key"]]), action=max(scores, key=scores.get), scores=scores)
        last = p.messages[-1].get("name")
        spec = self.pair
        if name == "pooled":
            spec = self.pooled
        elif last == SEARCH:
            if name == "off_after_search":
                return super()._model_decision(self._run("baseline"), p, trial, with_args)
            if name == "mean_after_search":
                spec = self.constant
            if name in ("stage", "stage_soft"):
                spec = self.second
        elif last == "check_stock" and (name in self.predictors or name == "stage_soft"):
            mode = "soft" if name == "stage_soft" else name
            spec = AffineSpec(mode, self.pair.layer, self.pair.alpha)
        out = super()._model_decision(self._run("linmap", affine=spec), p, trial, with_args)
        if out["hook_applied"] != 1 or out["positions_source"] in (None, "counter"):
            raise RuntimeError("missed steering hook")
        return out

    def evaluate_episodes(self, method, split, *args, **kwargs):
        rows = super().evaluate_episodes(method, split, *args, **kwargs)
        self.episodes_by_tag[split, kwargs.get("tag", method)] = rows
        return rows


def _probe_search(exp, groups, specs, rows):
    """Same held-out search prefix, two catalogue outcomes. No gold in routing."""
    log = []
    for group in ("seen", "unseen"):
        probes = []
        for t in groups[group]:
            for b in (0, 1):
                if SEARCH not in t.branch(b).allowed_actions:
                    continue
                prompts = []
                for empty in (False, True):
                    msgs, field, allowed, goal = after_search(t, b, empty)
                    meta = dict(task_id=t.task_id, branch=b, allowed=sorted(allowed),
                                pair_type="continuation", variant="baseline", state=b)
                    prompts.append((exp._prompt_msgs(msgs, field, meta), goal))
                probes.append((t.task_id, b, prompts))
        for row in rows:
            if row["group"] != group:
                continue
            name = row["method"]
            mr = exp._run("linmap" if "affine" in specs[name] else name, **specs[name])
            hits = []
            for tid, b, prompts in probes:
                answers = [exp._model_decision(mr, p, 0)["action"] for p, _ in prompts]
                hits.append(all(a == goal for a, (_, goal) in zip(answers, prompts)))
                log.append(dict(group=group, task=tid, branch=b, method=name,
                                found=answers[0], empty=answers[1], strict_both=hits[-1]))
            row.update(probe_n=len(hits), strict_both=np.mean(hits) if hits else None)
    exp._save_json("search_probe.json", log)


def _annotate(exp, rows, number):
    for row in rows:
        split = "transfer:" + row["group"]
        name = row["method"]
        tag = "linmap@pair" if name == "pair" else name
        recs = exp.state["records"][split]
        pred = recs[tag]
        for action, key in ((ORDER, "order"), (SEARCH, "search")):
            sub = [r for r in pred if r["allowed"] == [action]]
            row[key + "_n"] = len(sub)
            row[key + "_recall"] = np.mean([r["ok"] for r in sub]) if sub else None
        row["ask_rate"] = np.mean([r["action"] == "ask_user" for r in pred])
        if number == 37:
            ep = exp.episodes_by_tag[split, tag]
            ref = exp.episodes_by_tag[split, "linmap@pair"]
            steps = [e["steps"][1] for e in ep if len(e["steps"]) > 1 and e["steps"][0]["action"] == SEARCH]
            row.update(after_search_n=len(steps),
                       after_search_correct=sum(s["ok"] for s in steps),
                       after_search_proceed=sum(s["action"] == "proceed" for s in steps),
                       orders_confirmed=sum(e["reason"] == "order confirmed" and e["success"] for e in ep),
                       handoffs=sum(e["reason"] == "handed over to the user" and e["success"] for e in ep))
            diff = exp.compare(ep, ref)
        else:
            diff = exp.compare(pred, recs["linmap@pair"])
        for k in ("mean_diff", "ci_low", "ci_high"):
            row[("episode_" if number == 37 else "") + k + "_vs_pair"] = diff[k]


def run(number, *, n=110, model=MODEL, root=None, size=None):
    if number not in NAMES or n not in (55, 110, 220):
        raise ValueError("use 37–39 and 55/110/220 training pairs")
    size = size or (48 if number == 37 else 200)
    seed = 3701 if number == 37 else 3801
    cfg = make_config(34, model, n, seed, size, "fixed")
    cfg.name = f"feedback-{number}-{model.split('/')[-1]}-{n}-{seed}"
    cfg.notebook = f"notebooks/{NAMES[number]}.ipynb"
    cfg.episode.enabled = number == 37
    cfg.eval.methods = ["baseline", "linmap"] + (["lora"] if model == MODEL else [])
    cfg.notes = (f"№{number}. Разведка, train {n}, seed {seed}, дополнительные пары {seed+1}. "
                 "Варианты в feedback.json. Подбора на переносе нет. Test закрыт.")
    exp = FeedbackExperiment(cfg, root=root, verbose=False)
    groups = conditions(number, size)
    train = exp.inputs(groups)
    exp.setup()
    specs, costs = exp.prepare(number, train)
    rows = exp.assess(groups, specs, costs, rollout=number == 37)
    _annotate(exp, rows, number)
    if number == 37:
        _probe_search(exp, groups, specs, rows)
    for row in rows:
        row["train_hash"] = sha(train)
    out = exp.store.results / "ijcai" / str(number)
    out.mkdir(parents=True, exist_ok=True)
    _csv(out / f"summary_{n}.csv", rows)
    _csv(exp.dir / "feedback_summary.csv", rows)
    exp.report(conclusion=f"Разведка №{number}, {n} пар. Парные сравнения в feedback_summary.csv.",
               next_step="Сверить успех с pair, проверить ошибки и сохранение верных решений. Test закрыт.")
    return pd.DataFrame(rows)
