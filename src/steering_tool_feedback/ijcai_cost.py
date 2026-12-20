"""One independent process per method. Charge fresh adapter training and all online work."""
from __future__ import annotations

import json
import resource
import subprocess
import sys
import threading
from time import perf_counter
import numpy as np
import pandas as pd

from .ijcai_runs import FixedExperiment, MODEL, make_config, _grouped
from .search import _csv
from .store import sha, Store

METHODS = ("baseline","original","pair","lora","explicit_state")


class Memory:
    """Process RSS and driver numbers overlap on unified memory. Never sum them."""
    def __init__(self, device):
        import psutil
        import torch
        self.proc = psutil.Process()
        self.device = device
        self.torch = torch
        self.stop = threading.Event()
        self.rss = self.gpu = 0

    def sync(self):
        if self.device in ("mps","cuda"):
            getattr(self.torch,self.device).synchronize()

    def sample(self):
        self.rss = max(self.rss, self.proc.memory_info().rss)
        if self.device == "mps":
            self.gpu = max(self.gpu,self.torch.mps.driver_allocated_memory())
        elif self.device=="cuda":
            self.gpu = max(self.gpu,self.torch.cuda.memory_reserved())

    def poll(self):
        while not self.stop.wait(.05):
            self.sample()

    def __enter__(self):
        self.sync()
        self.sample()
        self.thread = threading.Thread(target=self.poll,daemon=True)
        self.thread.start()
        self.start=perf_counter()
        return self

    def __exit__(self,*args):
        try:
            self.sync()
            self.seconds=perf_counter()-self.start
        finally:
            self.stop.set()
            self.thread.join()
            self.sample()

    def fields(self,phase):
        return {phase+"_s":self.seconds, phase+"_rss_mib":self.rss/2**20,
                phase+"_device_mib":self.gpu/2**20 if self.gpu else None}


def worker(method,model,n,size,root):
    if method not in METHODS:
        raise ValueError(method)
    cfg = make_config(36,model,n,3601,size,method)
    cfg.eval.methods = ["linmap" if method in ("pair","original") else method]
    exp = FixedExperiment(cfg,root=root,verbose=False)
    groups = _grouped(size,3601)
    train = exp.inputs(groups)
    start=perf_counter()
    exp.setup()
    device = exp.backend.info().get("device")
    mem = Memory(device)
    mem.sync()
    load=perf_counter()-start
    specs = {method:{}}
    with mem:
        if method in ("original","pair"):
            specs,_=exp.maps([method])
        elif method=="lora":
            specs[method]=exp.train_lora()
    exp.finalize(specs,{method:mem.seconds})
    # First adapter activation, system prefix prefill, and a single validation pair.
    # This pair never participates in measurement or model selection.
    exp.state["splits"]["warm"]=exp.state["splits"]["val"][:1]
    with Memory(device) as warm:
        exp.evaluate("linmap" if "affine" in specs[method] else method,"warm",write=False,**specs[method])
    periods=[]
    for group,tasks in groups.items():
        split = "transfer:"+group
        exp.state["splits"][split] = tasks
        with Memory(device) as timing:
            recs = exp.evaluate("linmap" if "affine" in specs[method] else method,split,
                                tag=method,write=False,**specs[method])
        if any(r["cached"] for r in recs):
            raise ValueError("unexpected cached decision in benchmark")
        periods.append((group,recs,timing))
    # Write instrumented records outside the clock.
    from .store import write_jsonl
    report={}
    for group,recs,timing in periods:
        write_jsonl(exp.dir/"decisions"/f"transfer-{group}__{method}.jsonl",recs)
        stats=exp.summarize(recs)
        report[group]=dict(methods={method:stats},episodes={})
        exp.state["summaries"]["transfer:"+group]={method:stats}
    exp.state["transfer"]=report
    exp._save_json("transfer.json",report)
    exp._mark("transfer")
    records=[r for _,rs,_ in periods for r in rs]
    lat=[r["latency_ms"] for r in records]
    wall=sum(t.seconds for _,_,t in periods)
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    artifact=sum(p.stat().st_size for kind in ("affine","lora") for p in (exp.dir/kind).rglob("*") if p.is_file())
    row=dict(method=method,model=model,device=device,run_id=exp.run_id,train=n,train_hash=sha(train),
             transfer_hash=sha((exp.dir/"transfer_sets.json").read_bytes()),
             load_s=load,**mem.fields("prepare"),warm_s=warm.seconds,artifact_bytes=artifact,
             peak_rss_mib=peak/(2**20 if sys.platform=="darwin" else 1024),
             inference_rss_mib=max(t.rss for _,_,t in periods)/2**20,
             inference_device_mib=max(t.gpu for _,_,t in periods)/2**20 or None,
             n_decisions=len(records),wall_ms=1000*wall/len(records),
             latency_p50_ms=np.median(lat),latency_p95_ms=np.percentile(lat,95),
             tokens=np.mean([r["n_prompt_tokens"]+r["n_new_tokens"] for r in records]),
             success=np.mean([r["ok"] for r in records]),total_s=load+mem.seconds+warm.seconds+wall)
    exp._save_json("cost.json",row)
    exp.report(conclusion="Изолированный замер №36. Ресурсы и время в cost.json.",
               next_step="Сравнить одинаковые наборы запросов в отдельных процессах.")
    return row


def benchmark(n=55, *, model=MODEL, size=48, root=None):
    store=Store(root)
    out=store.results/"ijcai"/"36"
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for method in METHODS:
        cmd=[sys.executable,"-m","steering_tool_feedback.ijcai_cost",method,model,str(n),str(size)]
        run=subprocess.run(cmd,cwd=store.root,stdout=subprocess.PIPE,text=True,check=True)
        row=json.loads(run.stdout.strip().splitlines()[-1])
        if rows and any(rows[0][key]!=row[key] for key in ("train_hash","transfer_hash","n_decisions")):
            raise ValueError("unmatched benchmark")
        rows.append(row)
        _csv(out/f"cost_{n}.csv",rows)
    return pd.DataFrame(rows)


if __name__=="__main__":
    _,method,model,n,size=sys.argv
    print(json.dumps(worker(method,model,int(n),int(size),None)))
