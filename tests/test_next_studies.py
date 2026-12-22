import json
from pathlib import Path
import shutil

import nbformat
import numpy as np
import pytest

from steering_studies import arguments, calibration, sampling

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def root(tmp_path, monkeypatch):
    (tmp_path/"docs").mkdir()
    for path in ("pyproject.toml", "docs/METRICS.md", "docs/HYPOTHESES.md"):
        shutil.copy(ROOT/path, tmp_path/path)
    for k in ("STF_RESULTS_DIR", "STF_JOURNAL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.mark.parametrize("number", [45,46,47,48])
def test_book(root,monkeypatch,number):
    book, = (ROOT/"notebooks").glob(f"{number}_*.ipynb")
    doc = nbformat.read(book,4)
    nbformat.validate(doc)
    assert doc.metadata.kernelspec.name=="stf"
    module = {45:calibration,46:arguments}.get(number,sampling)
    launch = module.run
    options = dict(model="mock",root=root,size=32)
    if number>=47:
        options["draws"] = (471,472)
    monkeypatch.setattr(module,"run",lambda *args: launch(*args,**options))
    ns = {}
    for c in doc.cells:
        if c.cell_type=="code":
            exec(c.source,ns)
    df = ns["results"]
    assert (root/f"results/ijcai/{number}/summary.csv").exists()
    assert not (root/"results/test_lock.jsonl").exists()
    runs = [root/"results/runs"/rid for rid in df.run_id.unique()]
    for path in runs:
        assert (path/"report.md").exists()
        assert "test" not in json.loads((path/"manifest.json").read_text())["stages"]
    if number==45:
        assert len(df)==32
        assert df.groupby("group").success.nunique().eq(1).all()
        assert set(df.method)=={"fixed","hard","soft","stage","pooled","dual_soft","dual_hard","off_after_search"}
        assert ns["probes"].groupby(["task","method"]).kind.nunique().eq(3).all()
        val = json.loads((runs[0]/"val_prefixes.json").read_text())
        train = json.loads((runs[0]/"train_prefixes.json").read_text())
        assert not {t[0] for t in train} & {t[0] for t in val}
    elif number==46:
        assert len(df)==8
        assert df.groupby("group").post_orders.nunique().eq(1).all()
        assert set(df.method)=={"stage","json_only","item","shuffled"}
    else:
        assert len(df)==(36 if number==47 else 48)
        assert len(ns["comparisons"])==(12 if number==47 else 18)
        rerun,_ = launch(number,**options)
        assert set(rerun.run_id)==set(df.run_id)
        for folder in runs:
            sets = json.loads((folder/"membership.json").read_text())
            if number==47:
                for method in ("contrast","diverse","errors"):
                    assert set(sets[method+"_55"][0]) < set(sets[method+"_110"][0]) < set(sets["single_220"][0])
            else:
                for n in (55,110,220):
                    bags = sets[f"mean5_{n}"]
                    assert bags==sets[f"mean5_rank8_{n}"] and len(bags)==5
                    for bag in bags:
                        assert len(set(bag))==4*n//5 and set(bag)<set(sets[f"single_{n}"][0])


def test_threshold_and_mixing():
    z = np.array([-5.,-3.,-2.,-1.])
    acc,threshold = calibration.calibrate(z,z>=-2)
    assert acc==1. and -3<threshold<-2
    gate = calibration.Switch(lambda x: x,lambda x: -x,np.ones(1),0.,False)
    assert gate(np.ones(1))==1 and gate(-np.ones(1))==1
    gate.soft = True
    assert 0<gate(np.ones(1))<1


def test_average_and_rankings():
    rng = np.random.default_rng(42)
    def am():
        return sampling.IV.AffineMap(rng.normal(size=(64,8)),rng.normal(size=(8,64)),rng.normal(size=64),{})
    maps = [am() for _ in range(5)]
    h = rng.normal(size=(440,64))
    np.testing.assert_allclose(sampling.average(maps)(h),np.mean([m(h) for m in maps],axis=0),atol=2e-5)
    assert sampling.average(maps,8).rank==8
    ok = np.arange(440)>410
    ranks = sampling.rankings(h,ok)
    assert all(sorted(v)==list(range(220)) for v in ranks.values())
    assert ok.reshape(-1,2)[ranks["errors"][:55]].any()


def test_item_position_and_generation(chatml_tokenizer):
    pytest.importorskip("torch")
    from transformers import Qwen3Config,Qwen3ForCausalLM
    from steering_tool_feedback.backends.hf import HFBackend
    from steering_tool_feedback.backends.base import ResolvedAffine
    from steering_studies.guard import continuation,controlled
    cfg = Qwen3Config(vocab_size=len(chatml_tokenizer),hidden_size=32,intermediate_size=64,
                      num_hidden_layers=4,num_attention_heads=4,num_key_value_heads=2,head_dim=8)
    be = HFBackend(Qwen3ForCausalLM(cfg).eval(),chatml_tokenizer,"tiny","cpu",
                   action_prefix='<tool_call>\n{"name": "',action_suffix='"')
    t,b = next(calibration.searchable(controlled(8,4602)))
    msgs,field,_ = continuation(t,b,"valid")
    p = be.prompt(msgs,field,arguments.S.tools_schema())
    head,ids,win = arguments.item_prefix(be,p)
    assert head.endswith('"item": "') and win.end==len(ids) and len(win)==1
    stage = ResolvedAffine(1,np.eye(32,dtype="f"),np.eye(32,dtype="f"),np.ones(32,dtype="f"))
    action = be._bind(stage,p.prepared.input_ids,"scored")
    assert action.window.end<win.start
    h,target,_ = arguments.training_row(be,p,action,2,"cup")
    assert h.shape==target.shape==(32,)
    for steer in (None,arguments.replace(stage,layer=2)):
        args,n,pos = arguments.decode_item(be,p,action,steer,4)
        assert isinstance(args,dict) and pos==win.start and n<=4
