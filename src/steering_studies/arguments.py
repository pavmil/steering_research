"""46. Isolate intervention on the first token of the item value after search."""
from dataclasses import replace
from time import perf_counter
import numpy as np
import pandas as pd

from steering_tool_feedback import steering as ST
from steering_tool_feedback.actions import parse_arguments
from steering_tool_feedback.windows import PositionWindow
from steering_tool_feedback.search import _csv
from steering_tool_feedback.store import sha
from .guard import Guard, MODEL, IV, SEARCH, ORDER, S, episodes, make_config
from .calibration import episode_table, searchable, start_fit


def item_prefix(be, p):
    # The assistant prefix is a continuation of PreparedPrompt. No item or candidate is supplied.
    head = be.action_format.prefix + ORDER + '", "arguments": {"item": "'
    tokens = be.tok(head,add_special_tokens=False,return_offsets_mapping=True)
    suffix = list(tokens["input_ids"])
    if (tokens["offset_mapping"][-1][1] != len(head) or
            be.tok.decode(suffix,skip_special_tokens=False) != head):
        raise ValueError("unexpected tool-call serialization")
    ids = list(p.prepared.input_ids) + suffix
    return head, ids, PositionWindow(len(ids)-1,len(ids),"action_point")


def checked(hook):
    if hook is not None and (hook.n_applied != 1 or hook.positions_source in (None,"counter")):
        raise RuntimeError("incorrect intervention position")


def training_row(be,p,stage,layer,item):
    import torch
    head,ids,window = item_prefix(be,p)
    full = be._ids(head+item)
    if full[:len(be._ids(head))] != be._ids(head):
        raise ValueError("item straddles the prefix boundary")
    gold = full[len(be._ids(head))]
    with torch.no_grad(), be._steer_ctx(stage) as action_hook, ST.ActivationRecorder(
            be.model,[layer],last_only=True) as rec:
        out = be.model(input_ids=be._tensor(ids),logits_to_keep=1)
        best = int(out.logits[0,-1].argmax().item())
        head_w = be.model.get_output_embeddings().weight
        delta = (head_w[gold].float()-head_w[best].float()).cpu().numpy()
    checked(action_hook)
    h = rec.raw(layer)[-1].copy()
    # Zero for an already correct token. Learn the output row difference on train only.
    delta *= .1*np.linalg.norm(h)/max(float(np.linalg.norm(delta)),1e-8)
    return h,delta,dict(gold=gold,predicted=best,position=window.start)


def decode_item(be,p,stage,item_map,limit):
    head,ids,w = item_prefix(be,p)
    steer = None if item_map is None else replace(item_map,window=w)
    # The same action hook and the same JSON prefix are used for both arms.
    with be._steer_ctx(stage) as hook:
        text,n,second = be._generate(ids,steer,0.,0,max_new_tokens=limit,stop_strings=["</tool_call>"])
    checked(hook)
    checked(second)
    return parse_arguments(head+text),n,w.start


class Arguments(Guard):
    def bound(self,p):
        return self.backend._bind(self._resolve_affine(self.second),p.prepared.input_ids,"scored")

    def fit(self):
        _,base = start_fit(self)
        start = perf_counter()
        mock = self.cfg.model.name=="mock"
        layer = self.second.layer if mock else self.backend.n_layers-2
        x,y,audit = [],[],[]
        for t,b in searchable(self._supervised_tasks()):
            p,_ = self.post(t,b,"valid")
            env = episodes.Env(t,b)
            env.step(SEARCH,{"item":t.tool_call["arguments"]["item"]})
            item = env.canonical_arguments(ORDER)["item"]
            if mock:
                h = self.hidden(p)
                delta,meta = h*.01,{}
            else:
                h,delta,meta = training_row(self.backend,p,self.bound(p),layer,item)
            x.append(h)
            y.append(delta)
            audit.append(dict(task=t.task_id,branch=b,key=p.key,**meta))
        self._save_json("item_train.json",audit)
        x,y = np.stack(x),np.stack(y)
        c = self.cfg.act
        self.maps = {}
        costs = dict(stage=base, json_only=base)
        shared = base+perf_counter()-start
        for name,targets in (("item",y),("shuffled",np.random.default_rng(4601).permutation(y))):
            tick = perf_counter()
            am = IV.fit_affine(x,targets,c.ranks[0],c.n_pcs,c.ridge,self.cfg.data.seed)
            self.maps[name] = replace(self.save_map(name,am),layer=layer,alpha=1.)
            costs[name] = shared+perf_counter()-tick
        self._save_json("item_specs.json",{k:vars(v) for k,v in self.maps.items()})
        self.variants = tuple(costs)
        specs = {k:{} for k in costs}
        self.finalize(specs,costs)
        self.calls = []
        return specs,costs

    def _model_decision(self,mr,p,trial,with_args=False):
        name = mr.spec.name
        if name not in self.variants:
            return super()._model_decision(mr,p,trial,with_args)
        stage = self._run("stage")
        if (not with_args or name=="stage" or p.messages[-1].get("name")!=SEARCH
                or self.cfg.model.name=="mock"):
            return super()._model_decision(stage,p,trial,with_args)
        r = super()._model_decision(stage,p,trial,False)
        if r["action"] != ORDER:
            return super()._model_decision(stage,p,trial,True)
        start = perf_counter()
        steer = self._resolve_affine(self.maps[name]) if name in self.maps else None
        args,n,pos = decode_item(self.backend,p,self.bound(p),steer,self.cfg.episode.arg_tokens)
        elapsed = (perf_counter()-start)*1000
        self.calls.append(dict(method=name,key=p.key,position=pos,arguments=args,tokens=n,ms=elapsed))
        return dict(r,arguments=args,cached=False,key=sha([r["key"],name,pos]),
                    latency_ms=r["latency_ms"]+elapsed,n_new_tokens=n,n_model_calls=r["n_model_calls"]+1)


def run(*,model=MODEL,root=None,size=64):
    cfg = make_config(34,model,110,4601,size,"arguments")
    cfg.name,cfg.notebook = "arguments-46","notebooks/46_arguments.ipynb"
    cfg.eval.methods = ["linmap"]
    cfg.notes = "№46 · первый токен item после поиска, item против json_only, перенос 4601. Без test."
    groups = S.build_transfer_set(size,4601)
    exp = Arguments(cfg,root=root,verbose=False)
    exp.inputs(groups)
    exp.setup()
    specs,costs = exp.fit()
    rows = episode_table(exp,groups,specs,costs,"json_only")
    logs = []
    for row in rows:
        group,name = row["group"],row["method"]
        split = "transfer:"+group
        eps = exp.episodes_by_tag[split,name]
        control = exp.episodes_by_tag[split,"json_only"]
        def post(e):
            s = e["steps"]
            return s[1]["action"] if len(s)>1 and s[0]["action"]==SEARCH else None
        for e,ref in zip(eps,control):
            if post(e)!=post(ref):
                raise RuntimeError("argument intervention changed action selection")
            if post(e)!=ORDER:
                continue
            step = e["steps"][1]
            logs.append(dict(group=group,method=name,task=e["task_id"],branch=e["branch"],
                search_ok=e["critical_ok"],action_ok=step["ok"],item=step["arguments"].get("item"),
                confirmed=e["reason"]=="order confirmed" and len(e["steps"])==2 and e["success"],
                violation=bool(e["violations"]),changed=step["arguments"]!=ref["steps"][1]["arguments"],
                fixed=e["success"] and not ref["success"],broken=not e["success"] and ref["success"]))
    exp._save_json("argument_calls.json",exp.calls)
    out = exp.store.results/"ijcai/46"
    out.mkdir(parents=True,exist_ok=True)
    _csv(out/"summary.csv",rows)
    _csv(out/"orders.csv",logs)
    exp.report(conclusion="№46 · раздельная проверка имени действия и значения item.",
               next_step="Сравнить item с json_only и shuffled на одинаковых поисках.")
    return pd.DataFrame(rows),pd.DataFrame(logs)
