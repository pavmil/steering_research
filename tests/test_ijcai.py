from pathlib import Path
import shutil
import nbformat
import numpy as np
import pytest

from steering_tool_feedback import ijcai_audit as audit, ijcai_runs as live, ijcai_local as local
from steering_tool_feedback import ijcai_cost as cost

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def root(tmp_path,monkeypatch):
    (tmp_path/"docs").mkdir()
    for f in ("docs/HYPOTHESES.md","docs/METRICS.md","pyproject.toml"):
        shutil.copy(ROOT/f,tmp_path/f)
    for k in ("STF_RESULTS_DIR","STF_JOURNAL"):
        monkeypatch.delenv(k,raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_notebooks():
    for i in range(27,37):
        path,=list((ROOT/"notebooks").glob(f"{i}_*.ipynb"))
        nb=nbformat.read(path,4)
        nbformat.validate(nb)
        for c in nb.cells:
            if c.cell_type=="code":
                compile(c.source,str(path),"exec")


def test_conditional_bootstrap():
    lo,hi=audit._interval([1,0,1,1],[1,0,1,1])
    assert lo==hi==1.
    assert np.isnan(audit._interval([1,1],[0,0])).all()


@pytest.mark.parametrize("both",[False,True])
def test_controlled(both):
    tasks=live.controlled(200,3301,both)
    assert len({t.task_id for t in tasks})==200
    assert sum(t.pair_type=="changing" for t in tasks)==100
    for t in tasks:
        a,b=[t.branch(j).result.payload for j in (0,1)]
        assert t.prompt(0)[:-1]==t.prompt(1)[:-1]
        assert sum(a[k]!=b[k] for k in a)==1
        for j in (0,1):
            env=live.episodes.Env(t,j)
            assert env.expected()==t.branch(j).allowed_actions


def test_action_contrast_cancels_bias():
    def records(offset):
        return [dict(task_id="a",pair_type="changing",allowed=[a],
                     scores=dict(place_order=float(j)+offset,search_alternative=-offset))
                for j,a in enumerate(("place_order","search_alternative"))]
    np.testing.assert_allclose(live.action_contrast(records(0)),live.action_contrast(records(100)))


@pytest.mark.parametrize("number",[30,31,32])
def test_extra(root,number):
    f=local.extension(number,model="mock",root=root,size=32)
    assert set(f.method)=={"baseline","ridge",*local.OPTIONS[number]}
    assert len(f)==10
    assert not (root/"results/test_lock.jsonl").exists()


@pytest.mark.parametrize("number",[33,34,35])
def test_live(root,number):
    f=live.study(number,root=root,models=["mock"],size=32,draws=(351,),eval_seeds=(3501,3502))
    assert f.success.between(0,1).all()
    if number==33:
        assert set(f.method)>={"original","pair","constant","shuffled","reverse","lora"}
        assert f[f.method=="baseline"].margin_gain.item()==0.
    if number==34:
        assert set(f.group)=={"seen","unseen","compound"}
        assert f.episode_success.between(0,1).all()
    if number==35:
        assert set(f.train)=={55,110,220}
        assert (f.groupby("train").train_hash.nunique()==1).all()
    assert not (root/"results/test_lock.jsonl").exists()


def test_measure(root):
    a=cost.worker("pair","mock",55,32,root)
    assert a["artifact_bytes"]>0 and a["n_decisions"]==64
    assert a["peak_rss_mib"]>0 and a["prepare_s"]>0


def test_local_gate_and_control():
    rng=np.random.default_rng(42)
    z,y=rng.normal(size=(80,12)),rng.normal(size=(80,8))
    cfg=live.make_config(30,"mock",110,3032,32,"local")
    head=local._head("moe4",z,y,cfg)
    space=dict(origin=np.zeros(12),proj=np.eye(12),offset=np.zeros(8),basis=np.eye(8))
    x=z[1]
    preds=np.array([np.r_[x,1.] @ w for w in head["w"]])
    assert np.allclose(local.Local("uniform4",space,head)(x),preds.mean(0))
    assert np.allclose(local.Local("hard4",space,head)(x),preds[((x-head["centers"])**2).sum(1).argmin()])
    assert not np.allclose(local.Local("moe4",space,head)(x),preds.mean(0))


def test_nonparametric_heads():
    from sklearn.linear_model import Ridge
    from sklearn.kernel_ridge import KernelRidge
    rng=np.random.default_rng(234)
    z,y=rng.normal(size=(80,12)),rng.normal(size=(80,8))
    x=rng.normal(size=12)
    space=dict(origin=np.zeros(12),proj=np.eye(12),offset=np.zeros(8),basis=np.eye(8))
    cfg=live.make_config(31,"mock",110,3032,32,"local")
    head=local._head("local_ridge",z,y,cfg)
    idx=np.argsort(((z-x)**2).sum(1))[:15]
    ref=Ridge(alpha=cfg.act.ridge).fit(z[idx],y[idx]).predict([x])[0]
    np.testing.assert_allclose(local.Local("local_ridge",space,head)(x),ref,atol=1e-8)
    head=local._head("laplace",z,y,cfg)
    ref=KernelRidge(kernel="laplacian",gamma=float(head["gamma"]),alpha=.1).fit(z,y).predict([x])[0]
    np.testing.assert_allclose(local.Local("laplace",space,head)(x),ref,atol=1e-8)


def test_archive_rejects_bad_match(tmp_path):
    import json
    group=live.S.build_transfer_set(40,2525)["unseen"]
    runs=tmp_path/"decisions"
    runs.mkdir()
    recs=[]
    for t in group:
        for b in (0,1):
            allowed=sorted(t.branch(b).allowed_actions)
            recs.append(dict(task_id=t.task_id,branch=b,action=allowed[0],allowed=allowed,ok=True,
                             pair_type=t.pair_type,split="transfer:unseen"))
    path=runs/"transfer-unseen__baseline.jsonl"
    path.write_text("\n".join(map(json.dumps,reversed(recs))))
    rows,_=audit._records(tmp_path,"unseen",["baseline"],group)
    assert audit._stats(rows["baseline"])["success"]==1.
    path.write_text("\n".join(map(json.dumps,recs[1:])))
    with pytest.raises(ValueError,match="duplicate"):
        audit._records(tmp_path,"unseen",["baseline"],group)
