import json
from pathlib import Path
import shutil

import nbformat
import numpy as np
import pytest

from steering_studies import next_round as nr, talk_adapt as tt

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


@pytest.mark.parametrize("num", range(53,59))
def test_round_notebook(root,monkeypatch,num):
    path, = (ROOT/"notebooks").glob(f"{num}_*.ipynb")
    doc = nbformat.read(path,4)
    nbformat.validate(doc)
    assert doc.metadata.kernelspec.name=="stf"
    if num<57:
        run = nr.run
        monkeypatch.setattr(nr,"run",lambda n:run(n,model="mock",root=root,draws=(531,),size=32))
    else:
        source = ROOT/"data/cache/transfer/tooltalk.zip"
        if not source.exists():
            pytest.skip("optional offline snapshot")
        run = tt.run
        monkeypatch.setattr(tt,"run",lambda n:run(n,models=("mock",),root=root,source=source))
    ns = {}
    for c in doc.cells:
        if c.cell_type=="code":
            exec(c.source,ns)
    df = ns["results"]
    out = root/f"results/ijcai/{num}"
    assert (out/"summary.csv").exists() and len(ns["comparisons"])>0
    assert not (root/"results/test_lock.jsonl").exists()
    assert len(df)=={53:26,54:44,55:96,56:18,57:46,58:46}[num]
    block, = out.glob("block_*.json")
    run_id = json.loads(block.read_text())["run_id"]
    folder = root/"results/runs"/run_id
    assert (folder/"report.md").exists()
    if num<57:
        assert set(df.run_id)=={run_id}
        assert list(nr.run(num)[0].run_id)==list(df.run_id)
    if num==53:
        import pandas as pd
        d = pd.read_csv(out/"expansion.csv")
        assert d.groupby(["group","method"]).added_branch_n.sum().eq(220).all()
        assert d.groupby(["group","method"]).n.sum().eq(32).all()
        for (g,m),sub in d.groupby(["group","method"]):
            arm = df[(df.group==g)&(df.method==m)].set_index("train")
            assert (sub.fixed-sub.broken).sum()==32*(arm.success[220]-arm.success[110])
    if num==54:
        assert df[df["mode"]=="direct"].pool_n.eq(110).all()
        assert df[df["mode"]=="fast_text"].pool_n.eq(165).all()
        assert (df[df.train>0].prepare_s>0).all()
        assert df.groupby("group").eval_hash.nunique().eq(1).all()
        for a,b in (("fast","full"),("fast_text","text")):
            assert set(df[df["mode"]==a].pool_hash)==set(df[df["mode"]==b].pool_hash)
    if num==55:
        assert set(df.policy)=={"stage","D","Dstop"}
        assert df.groupby(["mode","method","group"]).success.nunique().eq(1).all()
        assert (df.episodes==32).all()
    if num in (55,56):
        import pandas as pd
        logs = pd.read_csv(out/"probes.csv")
        assert logs.groupby(["task","kind"]).key.nunique().eq(1).all()
        assert set(logs.kind)=={"valid","empty","invalid"}
        assert logs[logs.method=="stage"].route.eq("second").all()
        assert set(logs[logs.method=="Dstop"].route)<={"stop","second"}
        tr,val = (json.loads((folder/f"gate_{s}_prefixes.json").read_text()) for s in ("train","val"))
        assert not {x[-1] for x in tr}&{x[-1] for x in val}
    if num==56:
        assert df.success.equals(df.norm_success)
    if num>=57:
        parts = json.loads((folder/"external_split.json").read_text())
        assert len(parts["train"])==64 and len(parts["evaluation"])==(93 if num==57 else 131)
        assert not {i[0] for i in parts["train"]}&{i[0] for i in parts["evaluation"]}
        assert df[df.group=="all"].dialogs.eq(24 if num==57 else 30).all()
        assert df.exact.eq(df.always_respond).all()
        assert len(tt.run(num)[0])==len(df)


def test_dialog_constraint():
    obs = []
    for i in range(120):
        name = "AddReminder" if i%4==0 else "UserLogin"
        obs.append((dict(dialog=str(i),group="hard",step=0,turn=0,gold="respond"),
                    [dict(role="user",content=str(i)),dict(role="tool",name=name)]))
    train,test = tt.split(obs,58)
    assert len(train)==64 and len(test)==30
    assert all(m[-1]["name"]=="UserLogin" for _,m in train)
    assert tt.split(list(reversed(obs)),58)[0]==train


def test_training_only_centroids():
    h = np.array([[0.],[1.],[2.],[3.]])
    gold = np.array(["a","a","b","b"])
    assert np.allclose(tt.targets(h,gold,np.array([1,0,0,0],bool)).ravel(),[0,-1,.5,-.5])
    assert len(set(nr.diverse(np.ones((8,8)),5)))==5


def test_adapter_cache_integrity(root,monkeypatch):
    from types import SimpleNamespace
    folder = root/"runs"/"example"
    dest = folder/"talk_adapter"
    dest.mkdir(parents=True)
    (folder/"adapter_info.json").write_text("{}")
    cfg = SimpleNamespace(model=SimpleNamespace(name="tiny"),hash=lambda:"cfg",transfer=SimpleNamespace(seed=57))
    exp = SimpleNamespace(cfg=cfg,backend=SimpleNamespace(model_key="tiny"),run_id="example",
                          store=SimpleNamespace(results=root),_save_json=lambda *args:None)
    def train(e,items):
        (dest/"adapter_config.json").write_text("{}")
        (dest/"adapter_model.safetensors").write_bytes(b"test")
        return tt.ResolvedAdapter("talk57",str(dest)),7.
    monkeypatch.setattr(tt,"fit_lora",train)
    a = tt.adapter_checkpoint(exp,[],root,True)
    monkeypatch.setattr(tt,"fit_lora",lambda *_:pytest.fail("re-trained adapter"))
    assert tt.adapter_checkpoint(exp,[],root,True)==a
    (dest/"adapter_model.safetensors").write_bytes(b"invalid")
    with pytest.raises(ValueError,match="checkpoint changed"):
        tt.adapter_checkpoint(exp,[],root,True)
