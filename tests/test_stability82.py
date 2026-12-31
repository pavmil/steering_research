from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import shutil
import nbformat
import numpy as np
import pandas as pd
import pytest
import stability82 as X
from stability82 import probes as P,source as U,report as R

ROOT = Path(__file__).resolve().parents[1]


def fixture():
    raw = {("case",0):[{"name":"a"*4000}],("case",1):["ok"]}
    cases = []
    for i,stop in enumerate((False,True)):
        h = [dict(role="assistant"),dict(role="tool",content=
             U.D.compact(raw["case",i][0])[:1600]+("…" if i==0 else ""))]
        k = dict(domain="Hotels",dialog="case",step=i,stop=stop,parallel=False,clipped=i==0)
        cases.append((k,h,["Find"],[] if stop else [dict(name="Find",arguments={})]))
    return cases,raw


def test_controls():
    batch,raw = fixture()
    variants,last = P.variants(batch[0],raw)
    assert variants["actual"][-1]["content"]==variants["no_marker"][-1]["content"]+"…"
    assert len(variants["extended"][-1]["content"])==3201
    assert variants["actual"][:-1]==variants["extended"][:-1]
    short,_ = P.variants(batch[1],raw)
    assert short["no_marker"]==short["extended"]==short["actual"]
    from steering_tool_feedback.windows import PreparedPrompt
    from steering_tool_feedback.backends.base import Prompt
    text='prefix "abcdefghijk" suffix'
    source = PreparedPrompt(text,list(range(len(text))),[(i,i+1) for i in range(len(text))],{}, {})
    p = Prompt(key="base",prepared=source,n_tokens=len(text),windows={},messages=[],tools=None,meta={})
    shuffled = P.shuffle(p,[{"content":"abcdefghijk"}])
    new,old = shuffled.prepared.input_ids,source.input_ids
    assert sorted(new)==old and new[:8]==old[:8] and new[19:]==old[19:] and new!=old


def test_matched_means():
    rows = []
    for n in X.SIZES:
        for fold in X.FOLDS:
            for tag,seed in (("lora",5901),("lora",5902),("binary",0),("binary_prior",0)):
                for stop in (True,False):
                    ok = tag!="lora" or fold>0
                    rows.append(dict(train=n,fold=fold,seed=seed,method=tag,condition="actual",
                                     step=int(stop),domain="Cross",dialog="d",stop=stop,ok=ok,early_stop=False))
    result,_ = R.comparisons(pd.DataFrame(rows))
    exact = result[(result.metric=="exact")&(result.method=="binary")]
    assert np.allclose(exact[exact.group=="all"]["diff"],1/3)
    assert np.allclose(exact[exact.group=="other_folds"]["diff"],0)


def test_pipeline(tmp_path,monkeypatch):
    (tmp_path/"docs").mkdir()
    for path in ("pyproject.toml","docs/METRICS.md","docs/HYPOTHESES.md"):
        shutil.copy(ROOT/path,tmp_path/path)
    monkeypatch.chdir(tmp_path)
    for k in ("STF_RESULTS_DIR","STF_JOURNAL"):
        monkeypatch.delenv(k,raising=False)
    batch,raw = fixture()
    design = [dict(fold=f,train=n,stops=n//2) for f in X.FOLDS for n in X.SIZES]
    plan = dict(sources=dict(design=design,adapters={f"{f}-{s}-{n}":"mock" for f in X.FOLDS
                         for s in X.SEEDS for n in X.SIZES}))
    original = pd.DataFrame([dict(**m,train=n,method=t,prompt_hash=str(m["step"])+"p",
        predicted=U.T.STOP,ok=m["stop"],early_stop=not m["stop"]) for m,*_ in batch
        for n in X.SIZES for t in ("baseline","binary","lora")])
    monkeypatch.setattr(U,"build",lambda *_:(plan,batch,original))
    vec = SimpleNamespace(center=np.zeros(2),scale=np.ones(2),coef=np.zeros(2),bias=1.)
    heads = {(f,n):vec for f in X.FOLDS for n in X.SIZES}
    heads.update({(s,n):lambda _:True for s in U.DRAWS for n in X.SIZES})
    monkeypatch.setattr(U,"fit",lambda *_:(heads,[dict(draw=s,train=n,stops=n//2)
                                                for s in U.DRAWS for n in X.SIZES]))
    monkeypatch.setattr(X.B,"load_extra",lambda *_:SimpleNamespace(model_key="mock",
        info=lambda:dict(backend="mock"),_adapter_ctx=lambda _:nullcontext()))
    monkeypatch.setattr(P,"observations",lambda _:raw)
    def prompts(be,case,observations,conditions):
        for c in conditions:
            yield c,SimpleNamespace(key=str(case[0]["step"])+"p"+("" if c=="actual" else c),n_tokens=4)
    monkeypatch.setattr(P,"prompts",prompts)
    monkeypatch.setattr(P,"generate",lambda *a,**kw:("Find" if kw.get("mask") else U.T.STOP,np.zeros(2),True))
    for n,name in X.BOOKS.items():
        b = nbformat.read(ROOT/f"notebooks/{n}_{name}.ipynb",4)
        nbformat.validate(b)
        scope = {}
        for cell in b.cells:
            if cell.cell_type=="code":
                exec(cell.source,scope)
    assert len(scope["results"])==12
    path = tmp_path/"results/ijcai/84"
    (path/"complete.json").unlink()
    monkeypatch.setattr(P,"step",lambda *_:pytest.fail("did not resume"))
    assert len(X.run(84))==3
    with (path/"predictions.csv").open("a") as out:
        out.write("changed")
    with pytest.raises(ValueError,match="Stale"):
        X.run(85)


def test_pinned_sources():
    if not (ROOT/"results/ijcai/80/complete.json").is_file():
        pytest.skip("local source weights unavailable")
    plan,batch,ref = U.build(X.Store(ROOT))
    heads,draws = U.fit(ROOT/"results",plan["sources"])
    assert len(batch)==315 and len(heads)==69 and len(draws)==60
