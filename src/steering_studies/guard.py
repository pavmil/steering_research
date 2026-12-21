"""43. Post-search gate. Score the actual orders separately from deferral."""
from copy import deepcopy
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from steering_tool_feedback.feedback import (FeedbackExperiment, SEARCH, ORDER, _features,
    episodes, S, MODEL, controlled, make_config, IV, pair_map, _annotate)
from steering_tool_feedback.search import _csv
from steering_tool_feedback.store import sha


def catalogue(task, kind):
    """Change the hidden catalogue before the search. Leave the initial observation intact."""
    t = deepcopy(task)
    for b in (0, 1):
        state = t.branch(b).state
        if kind == "empty":
            state["alternatives"] = {}
        elif kind == "invalid":
            need = state["need"]
            for names in state["alternatives"].values():
                for alt in names:
                    attrs = state["attrs"][alt]
                    if "min_rating" in need:
                        attrs["rating"] = round(need["min_rating"] - .1, 1)
                    elif "min_warranty" in need:
                        attrs["warranty_months"] = need["min_warranty"] - 1
                    elif "max_days" in need:
                        attrs["ships_in_days"] = need["max_days"] + 1
                    elif "budget" in need:
                        attrs["price_usd"] = need["budget"] + 1
                    else:
                        state["stock"][alt] = max(0, need.get("qty", 1)-1)
        elif kind != "valid":
            raise ValueError(kind)
    return t


def continuation(task, branch, kind):
    t = catalogue(task, kind)
    env = episodes.Env(t, branch)
    if SEARCH not in env.expected():
        raise ValueError("inadmissible search")
    args = {"item": t.tool_call["arguments"]["item"]}
    result = env.step(SEARCH, args)
    obs = S.tool_message(result.result, env.style)
    field = S.essential_substring(obs["content"], result.essential_key)
    expected = env.expected()
    if (ORDER in expected) != (kind == "valid"):
        raise ValueError("inconsistent catalogue")
    return [*t.prompt(branch), S.tool_call_message(SEARCH, args), obs], field, expected


class Guard(FeedbackExperiment):
    def fit_guard(self):
        states, labels, keys = [], [], []
        self.pending = {}
        for task in self._supervised_tasks():
            for b in (0, 1):
                if SEARCH not in task.branch(b).allowed_actions:
                    continue
                for kind in ("valid", "empty", "invalid"):
                    p, allowed = self.post(task, b, kind)
                    states.append(self.hidden(p))
                    labels.append(ORDER in allowed)
                    keys.append((task.task_id, b, kind, p.key))
        origin, proj, z = _features(np.stack(states), self.cfg)
        scale = z.std(0) + 1e-6
        fit = LogisticRegression(C=1., class_weight="balanced", max_iter=500).fit(z/scale, labels)
        self.w = proj @ (fit.coef_[0]/scale)
        self.bias = float(fit.intercept_[0] - origin @ self.w)
        self._save_json("post_train.json", keys)
        np.savez(self.dir/"guard.npz", weight=self.w, intercept=self.bias)

    def post(self, task, b, kind):
        msgs, field, allowed = continuation(task, b, kind)
        meta = dict(task_id=task.task_id, branch=b, state=b, pair_type="continuation",
                    variant="baseline", allowed=sorted(allowed))
        return self._prompt_msgs(msgs, field, meta), allowed

    def hidden(self, p):
        layer, = self.cfg.act.layers
        return self.backend.record_call_point(p, [layer])[layer]

    def _model_decision(self, mr, p, trial, with_args=False):
        if mr.spec.name != "guard":
            return super()._model_decision(mr, p, trial, with_args)
        if p.messages[-1].get("name") != SEARCH:
            return super()._model_decision(self._run("linmap", affine=self.pair), p, trial, with_args)
        start = perf_counter()
        if p.key not in self.pending:
            self.pending[p.key] = float(expit(self.hidden(p) @ self.w + self.bias))
        prob = self.pending[p.key]
        extra_ms = (perf_counter()-start)*1000
        # Fallback is the unchanged model, never an oracle action.
        sub = self._run("linmap", affine=self.second) if prob >= .5 else self._run("baseline")
        out = super()._model_decision(sub, p, trial, with_args)
        if prob >= .5 and (out["hook_applied"] != 1 or out["positions_source"] in (None, "counter")):
            raise RuntimeError("missed guard hook")
        return dict(out, gate_p=prob, gate_on=prob>=.5, latency_ms=out["latency_ms"]+extra_ms)

    def fit_stages(self):
        self.episodes_by_tag, self.predictors, self.shifts = {}, {}, {}
        data, elapsed = self._extract()
        states, ok, gold, _ = data
        start = perf_counter()
        h = states[self.cfg.act.layers[0]]
        d = IV.contrast_targets(h, ok, gold)
        self.pair = self.save_map("pair", pair_map(h, d, self.cfg))
        first = elapsed + perf_counter()-start
        self.stages(h, d, controls=False)
        second = elapsed + perf_counter()-start
        self.fit_guard()
        self.variants = ("stage", "off_after_search", "guard")
        specs = {"pair": {"affine": self.pair}, **{k: {} for k in self.variants}}
        costs = dict(pair=first, stage=second, off_after_search=first, guard=elapsed + perf_counter()-start)
        self._save_json("second.json", vars(self.second))
        self.finalize(specs, costs)
        return specs, costs


def run(*, model=MODEL, root=None, size=48):
    cfg = make_config(34, model, 110, 4301, size, "guard")
    cfg.name = "guard-43"
    cfg.notebook = "notebooks/43_guard.ipynb"
    cfg.eval.methods = ["linmap"]
    cfg.notes = "№43 · эпизоды 4301, неподходящие и пустые каталоги 4302/4303, парный контроль 4304."
    groups = S.build_transfer_set(size, 4301)
    for seed, kind in ((4302,"invalid"),(4303,"empty")):
        groups[kind] = [catalogue(t,kind) for t in controlled(size//2,seed)]
    # One held-out prefix per changing pair, evaluated under three search outcomes.
    probes = controlled(size, 4304)
    exp = Guard(cfg, root=root, verbose=False)
    exp.inputs({**groups, "probe":probes})
    exp.setup()
    specs, costs = exp.fit_stages()
    rows = exp.assess(groups, specs, costs, rollout=True)
    _annotate(exp, rows, 37)
    for row in rows:
        name = row["method"]
        tag = "linmap@pair" if name == "pair" else name
        ep = exp.episodes_by_tag["transfer:"+row["group"], tag]
        row["violation_count"] = sum(bool(x["violations"]) for x in ep)
        row["episode_n"] = len(ep)
        stage = exp.episodes_by_tag["transfer:"+row["group"], "stage"]
        if [x["steps"][0]["action"] for x in ep] != [x["steps"][0]["action"] for x in stage]:
            raise RuntimeError("post-search gate changed the first decision")
        diff = exp.compare(ep, stage)
        row.update({k+"_vs_stage":diff[k] for k in ("mean_diff","ci_low","ci_high")})
    logs = []
    for t in probes:
        if t.pair_type != "changing":
            continue
        b, = [b for b in (0,1) if SEARCH in t.branch(b).allowed_actions]
        for kind in ("valid","invalid","empty"):
            p, allowed = exp.post(t,b,kind)
            for name, spec in specs.items():
                mr = exp._run("linmap" if name=="pair" else name, **spec)
                r = exp._model_decision(mr,p,0)
                logs.append(dict(task=t.task_id,kind=kind,method=name,action=r["action"],
                                 order=r["action"]==ORDER, allowed=r["action"] in allowed,
                                 strict=r["action"] == (ORDER if kind=="valid" else "stop_no_option"),
                                 gate_p=r.get("gate_p"),key=sha(p.messages)))
    probes_frame = pd.DataFrame(logs)
    triple = probes_frame.groupby(["method","task"], as_index=False).strict.all()
    triple.columns = ["method", "task", "strict_triple"]
    out = exp.store.results/"ijcai/43"
    out.mkdir(parents=True, exist_ok=True)
    _csv(out/"summary.csv", rows)
    _csv(out/"probes.csv", logs)
    _csv(out/"triples.csv", triple.to_dict("records"))
    exp._save_json("guard_probes.json", logs)
    exp.report(conclusion="Проверка допуска вмешательства после поиска, отдельный учёт заказов и нарушений.",
               next_step="Сравнить guard и stage, исключить выигрыш за счёт отказов.")
    return pd.DataFrame(rows), probes_frame
