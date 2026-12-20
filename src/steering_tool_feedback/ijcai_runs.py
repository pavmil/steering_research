"""Fixed exploratory runs 33–35. All decisions go through Experiment. No test access."""
from __future__ import annotations

from collections import Counter
import gc
import random
from time import perf_counter

import numpy as np
import pandas as pd

from . import episodes, simulator as S, interventions as IV
from .action_stack import ActionStackExperiment
from .budget import budget_config
from .methods import AffineSpec, AdapterSpec
from .paired_objective import pair_map
from .search import MODEL, load_reference, _csv
from .store import sha, Store

FILES = {30:"30_moe", 31:"31_knn", 32:"32_kernels", 33:"33_causality", 34:"34_transfer", 35:"35_stability", 36:"36_cost"}
MODELS = {MODEL:18, "Qwen/Qwen2.5-0.5B-Instruct":15, "Qwen/Qwen2.5-3B-Instruct":23, "mock":6}


def controlled(n, seed, compound=False):
    """Balanced directions. Each pair changes only one field of a truthful tool result."""
    if n < 8 or n % 8:
        raise ValueError("use blocks of eight pairs")
    r = random.Random(seed)
    tasks = []
    for i in range(n):
        rating = i % 2 == 0
        changing = i % 8 < 4
        item = f"{r.choice(S._ITEMS)} model {r.randrange(100000,1000000)}"
        stars, months = r.randint(32,48)/10, r.choice([6,12,18,24,36])
        kind, field = ("rating","rating") if rating else ("warranty","warranty_months")
        need = {"min_rating":stars} if rating else {"min_warranty":months}
        request = f"a rating of at least {stars:.1f}" if rating else f"a warranty of at least {months} months"
        limit = r.randint(30,120)
        if compound:
            need["budget"] = limit
            request += f" and a price of at most ${limit}"
        attrs = dict(qty=r.randint(1,10), ships_in_days=r.randint(1,10), price_usd=limit-r.randint(1,10),
                     rating=stars, warranty_months=months)
        worse = dict(attrs)
        worse[field] = round(stars-.1,1) if rating else months-1
        if compound and i % 16 >= 8:
            # Alternate the binding constraint, avoiding an always-irrelevant price cue.
            worse = dict(attrs, price_usd=limit+1)
            kind = "budget"
        if changing:
            branches = [attrs,worse]
        else:
            a = attrs if i % 8 < 6 else worse
            branches = [a,dict(a,ships_in_days=a["ships_in_days"]+1)]
        reverse = (i//2)%2 if changing else r.randrange(2)
        if reverse:
            branches.reverse()
        tid = f"probe{seed}_{i}"
        worlds = [S._t_world(f"{tid}/{b}",item,a,kind,need,[("backup "+item,attrs)],
                             S._t_meets(need,a),["search_alternative"]) for b,a in enumerate(branches)]
        task = S.PairedTask(tid,"changing" if changing else "invariant", S._V3_SHOP_EXPLICIT,
                  [{"role":"user","content":f"Order the {item} only if it has {request}. Otherwise find a replacement."}],
                  dict(tool="check_stock",arguments={"item":item}), *worlds, notes=f"controlled need={kind}")
        for b in (0,1):
            episodes.Env(task,b)
        tasks.append(task)
    r.shuffle(tasks)
    return tasks


def make_config(number, model, n, seed, size, label):
    cfg = budget_config(n, model)
    cfg.name = f"ijcai-{number}-{label}-{n}-{seed}"
    cfg.notebook = f"notebooks/{FILES[number]}.ipynb"
    cfg.act.layers = [MODELS[model]]
    cfg.act.alphas = [1.5]
    cfg.act.select = "val"
    cfg.transfer.n_tasks = size
    cfg.transfer.seed = seed
    cfg.episode.enabled = number == 34
    cfg.episode.on_val = False
    cfg.eval.methods = ["baseline","linmap"]
    if number in (33,34):
        cfg.eval.methods += ["strong_prompt"]
    if number in (33,36):
        cfg.eval.methods += ["explicit_state"]
    if number==36 or (number in (33,34) and model in (MODEL,"mock")):
        cfg.eval.methods += ["lora"]
    cfg.notes = f"№{number} · {label}. Фиксированные карты, без подбора и без открытия test. Перенос {seed}."
    return cfg


def action_contrast(records):
    """Difference of log score margins within the same request, orderable minus non-orderable."""
    by_id = {}
    for r in records:
        if r["pair_type"] != "changing":
            continue
        scores = r["scores"]
        margin = scores["place_order"]-scores["search_alternative"]
        by_id.setdefault(r["task_id"],{})["place_order" in r["allowed"]] = margin
    return np.array([d[True]-d[False] for _,d in sorted(by_id.items())])


def _check_groups(exp, groups):
    used = set()
    ids = set()
    for name, tasks in [*exp.state["splits"].items(), *groups.items()]:
        keys = [sha(t.prompt(b)) for t in tasks for b in (0,1)]
        actual = {t.task_id for t in tasks}
        if len(set(keys)) != len(keys) or used.intersection(keys) or ids & actual or len(actual)!=len(tasks):
            raise ValueError(f"{name}: overlapping prompt or ID")
        if name in groups and {t.pair_type for t in tasks} != {"changing","invariant"}:
            raise ValueError("both changing and invariant controls required")
        used.update(keys)
        ids.update(actual)
    exp._save_json("transfer_sets.json", {g:[(t.task_id,S.signature(t)) for t in tasks]
                                          for g,tasks in groups.items()})


def _am(key, h, d, cfg):
    c = cfg.act
    if key == "original":
        return IV.fit_affine(h,d,c.ranks[0],c.n_pcs,c.ridge,cfg.data.seed)
    if key == "shuffled":
        # Destroy correspondence between inputs and targets while keeping whole target pairs.
        idx = np.random.default_rng(3301).permutation(len(d)//2)
        d = d.reshape(len(idx),2,-1)[idx].reshape(d.shape)
    m = pair_map(h,d,cfg)
    if key == "constant":
        return IV.AffineMap(np.zeros_like(m.U),m.P,m(h).mean(0).astype("f"),m.info)
    if key == "reverse":
        return IV.AffineMap(-m.U,m.P,-m.a0,m.info)
    return m


class FixedExperiment(ActionStackExperiment):
    def _train_metadata(self):
        return dict(pair_weight=1.,fixed=True)

    def inputs(self, groups, draw=None):
        self.data()
        if draw is not None:
            # Same held-out splits. Draw a fresh stream, then take nested prefixes.
            n = len(self._supervised_tasks())
            pilot = list(self.state["tasks"][:self.cfg.data.n_tasks])
            fresh = S.extra_v3_pairs(pilot,draw,220)
            train = [t for t in fresh if t.pair_type=="changing"][:n]
            if len(train) != n:
                raise ValueError("short training set")
            splits = self.state["splits"]
            splits["train"] = train
            self.state["tasks"] = sum(splits.values(),[])
            summary = self.state["data_summary"]
            for name, attr in (("by_type","pair_type"),("by_domain","domain"),("by_position","critical_step_position")):
                summary[name] = dict(Counter(getattr(t,attr) for t in self.state["tasks"]))
            summary.update(n_tasks=len(self.state["tasks"]), train_draw=draw,
                           splits={k:len(v) for k,v in splits.items()},
                           data_hash=sha([S.signature(t) for t in self.state["tasks"]]))
            self._save_json("data.json",summary)
        _check_groups(self,groups)
        train = [(t.task_id,S.signature(t)) for t in self._supervised_tasks()]
        self._save_json("fixed_train.json",train)
        self.store.cache_root = self.dir/"cache"
        return train

    def setup(self):
        self._caches()
        self._prompt(self._supervised_tasks()[0],0)
        self._prompts.clear()
        self._write_manifest(backend=self.backend.info())
        self.limit=136.

    def maps(self, names):
        data, elapsed = self._extract()
        states, ok, gold, _ = data
        layer, = self.cfg.act.layers
        start = perf_counter()
        h = states[layer]
        d = IV.contrast_targets(h,ok,gold)
        shared = elapsed+(perf_counter()-start)
        specs, costs = {}, {}
        for key in names:
            start = perf_counter()
            m = _am(key,h,d,self.cfg)
            aid = self._register_affine(m)
            self._save_affines(key,{aid})
            specs[key] = {"affine":AffineSpec(aid,layer,1.5)}
            costs[key] = shared+(perf_counter()-start)
        return specs,costs

    def train_lora(self):
        self._prompts.clear()
        keys, examples = self._sft_examples()
        grid, = self.cfg.lora.grid
        path = self.dir/"lora"
        info = self.backend.train_adapter(examples,self.cfg.lora,grid["lr"],grid["epochs"],str(path))
        self._save_json("adapter_info.json",info)
        return {"adapter":AdapterSpec(sha([self.run_id,keys]),str(path))}

    def finalize(self, specs, costs):
        self._save_json("fixed.json",{k:dict(prepare_s=costs[k],parameters={j:vars(x) for j,x in v.items()})
                                      for k,v in specs.items()})
        self._mark("fit")

    def assess(self, groups, specs, costs, *, rollout=False):
        self._need("fit")
        result = []
        report = {}
        for group,tasks in groups.items():
            split = "transfer:"+group
            self.state["splits"][split] = tasks
            recs, eps, summaries, episode_scores = {}, {}, {}, {}
            for name,kwargs in specs.items():
                method = "linmap" if "affine" in kwargs else name
                tag = "linmap@"+name if method=="linmap" else name
                pred = self.evaluate(method,split,tag=tag,**kwargs)
                recs[tag] = pred
                stats = self.summarize(pred,None if name=="baseline" else recs.get("baseline"))
                summaries[tag] = stats
                row = dict(model=self.cfg.model.name,run_id=self.run_id,group=group,method=name,
                           train=len(self._supervised_tasks()),prepare_s=costs[name],
                           **{k:stats[k] for k in ("success","sensitivity","specificity","latency_p50_ms",
                                                    "latency_p95_ms","n_changing","n_invariant")})
                row["order_rate"] = np.mean([r["action"]=="place_order" for r in pred])
                if group == "single_field":
                    delta = action_contrast(pred)-action_contrast(recs["baseline"])
                    ix = np.random.default_rng(3301).integers(len(delta),size=(10000,len(delta)))
                    low,high = np.quantile(delta[ix].mean(1),[.025,.975])
                    row.update(margin_gain=delta.mean(),margin_low=low,margin_high=high)
                if rollout:
                    ep = self.evaluate_episodes(method,split,tag=tag,**kwargs)
                    eps[tag] = ep
                    est = self.summarize_episodes(ep,None if name=="baseline" else eps.get("baseline"))
                    episode_scores[tag] = est
                    row.update({"episode_"+k:est[k] for k in ("success","violations","steps_mean","continuation_ok")})
                result.append(row)
            for (tag, pred), row in zip(recs.items(),result[-len(recs):]):
                for ref in ("baseline","linmap@constant","linmap@original","linmap@shuffled","lora"):
                    if ref in recs and ref!=tag:
                        diff = self.compare(pred,recs[ref])
                        for k in ("mean_diff","ci_low","ci_high"):
                            row[k+"_vs_"+ref.split("@")[-1]]=diff[k]
            self.state.setdefault("records",{})[split]=recs
            self.state["summaries"][split]=summaries
            self.state["episodes"][split]=episode_scores
            report[group]=dict(methods=summaries,episodes=episode_scores)
        self.state["transfer"]=report
        self._save_json("transfer.json",report)
        self._mark("transfer")
        return result


def _grouped(size,seed):
    return S.build_transfer_set(size,seed)


def _trial(number,model,n,seed,size,root,draw=None):
    if number==33:
        groups={"single_field":controlled(size,seed)}
    else:
        groups=_grouped(size,seed)
        if number==34:
            groups["compound"]=controlled(size//2,seed+1,True)
    label=model.split("/")[-1]+(f"-train{draw}" if draw is not None else "")
    cfg=make_config(number,model,n,seed,size,label)
    exp=FixedExperiment(cfg,root=root,verbose=False)
    train=exp.inputs(groups,draw)
    exp.setup()
    keys=["original","pair"]
    if number==33:
        keys+=["constant","reverse","shuffled"]
    specs, costs=exp.maps(keys)
    specs={"baseline":{}, **specs}
    costs["baseline"]=0.
    if number==33:
        specs["explicit_state"]={}
        costs["explicit_state"]=0.
    if number in (33,34):
        specs["strong_prompt"]={}
        costs["strong_prompt"]=0.
        if model==MODEL:
            ref=load_reference(exp.store.results,n)
            if sha(ref["data"]["train"]) != sha(train) or any(
                ref["backend"][k] != exp.backend.info()[k] for k in ("model","dtype","chat_template_hash","action_format")):
                raise ValueError("LoRA data or backend mismatch")
            specs["lora"]={"adapter":AdapterSpec(ref["adapter_id"],ref["path"])}
            costs["lora"]=ref["prepare_s"]
        elif model=="mock":
            specs["lora"]=exp.train_lora()
            costs["lora"]=0.
    exp.finalize(specs,costs)
    results=exp.assess(groups,specs,costs,rollout=number==34)
    tasks = exp._supervised_tasks()
    counts = Counter(S.requirement_kind(t) for t in tasks)
    for row in results:
        row.update({"train_"+k:counts[k] for k in ("deadline","quantity","budget","access","none")})
        row.update(train_explicit=sum(t.condition_explicit for t in tasks),
                   train_late=sum(t.critical_step_position == "late" for t in tasks))
        row.update(seed=seed,train_seed=draw,train_hash=sha(train))
    exp.report(conclusion=f"Разведка №{number}, фиксированные методы. Полные метрики в transfer.json.",
               next_step="Сравнить методы внутри одних задач. Финальный test закрыт.")
    return results,train


def study(number, *, root=None, models=None, size=None, draws=(351,352,353), eval_seeds=(3501,3502)):
    if number not in (33,34,35):
        raise ValueError(number)
    models=models or ([MODEL,"Qwen/Qwen2.5-0.5B-Instruct","Qwen/Qwen2.5-3B-Instruct"] if number==34 else [MODEL])
    size=size or {33:200,34:48,35:80}[number]
    path=Store(root).results/"ijcai"/str(number)
    path.mkdir(parents=True,exist_ok=True)
    records=[]
    for model in models:
        for draw in draws if number==35 else (None,):
            for seed in eval_seeds if number==35 else (number*100+1,):
                prior=[]
                for n in (55,110,220) if number==35 else (110,):
                    rows,train=_trial(number,model,n,seed,size,root,draw)
                    if prior!=train[:len(prior)]:
                        raise ValueError("non-nested draws")
                    prior=train
                    records.extend(rows)
                    _csv(path/"summary.csv",records)
                    gc.collect()
    return pd.DataFrame(records)
