import json
from pathlib import Path
import shutil

import nbformat
import numpy as np
import pytest

from steering_studies import factors, relative, tooltalk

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



def sample():
    def call(name):
        return dict(request=dict(api_name=name,parameters={}),response="ok",exception=None)
    doc = dict(conversation_id="conversation",scenario="hidden",user="hidden",
        conversation=[dict(role="user",text="do it"),
            dict(role="assistant",apis=[call("SearchInbox"),call("SendEmail")],text="future")])
    return list(tooltalk.cases(doc,"hard"))


def test_history_and_chat():
    (first,messages),(second,tail) = sample()
    assert first["gold"]=="SendEmail" and second["gold"]=="respond"
    assert messages[-1]["role"]=="tool" and len(tail)==len(messages)+2
    assert all(x not in json.dumps(messages) for x in ("future","hidden","SendEmail"))
    chat = factors.smol_messages(messages,tooltalk.tools())
    assert "SearchInbox" in chat[-2]["content"]
    assert "SendEmail" in chat[0]["content"] and chat[-1]["content"]==messages[-1]["content"]


def test_offline_snapshot():
    path = ROOT/"data/cache/transfer/tooltalk.zip"
    if not path.exists():
        pytest.skip("optional local snapshot")
    observations = tooltalk.dataset(path)
    assert len(observations)==266 and len({k["dialog"] for k,_ in observations})==78
    assert sum(k["gold"]!="respond" for k,_ in observations)==102


def test_direction_order():
    rng = np.random.default_rng(42)
    h = rng.normal(size=(80,12))
    ok = rng.random(80)>.4
    gap = rng.random(80)
    a = factors.orderings((h,ok,None,gap))
    assert a["C"][0]==gap.argmin()//2
    assert all(sorted(v)==list(range(40)) for v in a.values())
    assert a["B"]==a["AB"] and a["A"]==a["diverse"]
    assert ok.reshape(-1,2)[a["B"][::5]].any(1).all()
    ix = np.arange(80).reshape(-1,2)[:,::-1].ravel()
    assert a==factors.orderings((h[ix],ok[ix],None,gap[ix]))


@pytest.mark.parametrize("num", [49,50,51,52])
def test_notebook(root, monkeypatch, num):
    path, = (ROOT/"notebooks").glob(f"{num}_*.ipynb")
    doc = nbformat.read(path,4)
    nbformat.validate(doc)
    assert doc.metadata.kernelspec.name=="stf"
    if num in (49,51):
        run = factors.run
        monkeypatch.setattr(factors,"run",lambda n:run(n,model="mock",root=root,draws=(491,),size=32))
    elif num==50:
        run = relative.run
        monkeypatch.setattr(relative,"run",lambda:run(model="mock",root=root))
    else:
        run = tooltalk.run
        monkeypatch.setattr(tooltalk,"dataset",lambda _:sample())
        monkeypatch.setattr(tooltalk,"run",lambda:run(models=("mock",),root=root))
    ns = {}
    for c in doc.cells:
        if c.cell_type=="code":
            exec(c.source,ns)
    df = ns["results"]
    assert not (root/"results/test_lock.jsonl").exists()
    assert (root/f"results/ijcai/{num}/summary.csv").exists()
    if num in (49,51):
        assert len(df)==(62 if num==49 else 22)
        assert df.groupby("group").transfer_hash.nunique().eq(1).all()
        assert df.pool_hash.nunique()==1
        folder = root/"results/runs"/df.run_id.iloc[0]
        members = json.loads((folder/"membership.json").read_text())
        for arm in factors.ARMS:
            m = members[arm+"_110"]
            assert len(set(m["selected"]))==110
            assert len(m["bags"])==(5 if "A" in arm else 1)
            assert all(set(b)<=set(m["selected"]) for b in m["bags"])
            if num==49:
                assert set(members[arm+"_55"]["selected"]) < set(m["selected"]) < set(members[arm+"_220"]["selected"])
        resumed,_ = factors.run(num)
        assert list(resumed.run_id)==list(df.run_id)
    elif num==50:
        assert len(df)==68 and len(ns["probes"])==16*3*3
        assert df.groupby(["group","arm"]).searches.nunique().eq(1).all()
        assert df[df.gate=="stage"].gated_n.eq(0).all()
        assert set(df.gate)=={"stage","raw","relative"}
    else:
        assert len(ns["comparisons"])==4
        assert df[df.group=="all"].exact.eq(.5).all()
        assert len(tooltalk.run()[0])==len(df)
    for folder in (root/"results/runs").iterdir():
        assert (folder/"report.md").exists()


def test_resume_download(tmp_path,monkeypatch):
    import hashlib
    import runpy
    import subprocess
    from types import SimpleNamespace
    download = runpy.run_path(str(ROOT/"scripts/prepare_transfer.py"))
    dest = tmp_path/"weights"
    calls = []
    def curl(cmd):
        partial = Path(cmd[cmd.index("-o")+1])
        calls.append(cmd)
        if len(calls)==1:
            partial.write_bytes(b"abc")
            return SimpleNamespace(returncode=18)
        assert "-C" in cmd and partial.read_bytes()==b"abc"
        partial.write_bytes(b"abcdef")
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(subprocess,"run",curl)
    monkeypatch.setattr("time.sleep",lambda _:None)
    for _ in range(2):
        download["fetch"]("https://example.org/weights",dest,hashlib.sha256(b"abcdef").hexdigest())
    assert len(calls)==2 and dest.read_bytes()==b"abcdef"
