from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import shutil

import nbformat
import pandas as pd
import pytest

import external78 as E
from external78 import data as D,decision as Q

ROOT = Path(__file__).resolve().parents[1]


def example():
    call = {"name":"Find","arguments":{"city":"Porto"}}
    return dict(id="Cross-0",functions=[dict(name="Find",parameters={"properties":{"city":{}}})],
        conversations=[dict(role="user",content="Plan a trip"),
            dict(role="assistant",function_call=[call,call]),
            dict(role="observation",content=[42,{"x":"x"*2000}]),
            dict(role="assistant",function_call=[dict(name="Find",arguments={"city":"Madrid"}),call]),
            dict(role="observation",content=["ok","ok"]),
            dict(role="assistant",content="The answer")])


def test_no_future_or_parallel_leak():
    doc = example()
    batch = list(D.cases(doc))
    assert len(batch)==2 and batch[0][0]["parallel"] and batch[1][0]["stop"]
    assert "Madrid" not in str(batch[0][1]) and "The answer" not in str(batch[1][1])
    other = deepcopy(doc)
    other["conversations"][3]["function_call"][0]["arguments"]["city"]="London"
    assert list(D.cases(other))[0][1]==batch[0][1]
    assert batch[0][0]["clipped"]
    assert sum(t["role"]=="tool" for t in batch[0][1])==2
    assert Q.evaluate(("Find",{"city":"Porto"},False),batch[0][-1])["exact_call"]


def test_bad_calls():
    answers = [dict(name="Find",arguments={"id":1})]
    for text,name,ok,exact in [('Find", "arguments": {"id": 1}}',"Find",True,True),
                               ('Find", "arguments": {"id": 2}}',"Find",True,False),
                               ('Find", "arguments": {',"Find",True,False),
                               ('Other", "arguments": {}}',"INVALID",False,False),
                               ('respond", "arguments": {}}',"respond",False,False)]:
        parsed = Q.parse(text,["Find"],False)
        r = Q.evaluate(parsed,answers)
        assert (r["predicted"],r["ok"],r["exact_call"])==(name,ok,exact)
    assert Q.evaluate(Q.STOP,answers)["early_stop"]
    assert Q.evaluate(Q.STOP,[])["exact_call"]


def test_frozen_inputs():
    if not (ROOT/"data/cache/transfer"/D.FILE).is_file():
        pytest.skip("local corpus unavailable")
    splits = D.read(ROOT)
    assert len(splits["pilot"])==17 and len(splits["evaluation"])==315
    assert sum(m["stop"] for m,*_ in splits["evaluation"])==100
    assert sum(m["parallel"] for m,*_ in splits["evaluation"])==74
    assert not {m["dialog"] for m,*_ in splits["pilot"]}&{m["dialog"] for m,*_ in splits["evaluation"]}


def test_pipeline(tmp_path,monkeypatch):
    (tmp_path/"docs").mkdir()
    for path in ("pyproject.toml","docs/METRICS.md","docs/HYPOTHESES.md"):
        shutil.copy(ROOT/path,tmp_path/path)
    monkeypatch.chdir(tmp_path)
    for k in ("STF_RESULTS_DIR","STF_JOURNAL"):
        monkeypatch.delenv(k,raising=False)
    monkeypatch.setattr(D,"DOMAINS",("Cross",))
    monkeypatch.setattr(D,"read",lambda _:dict(pilot=list(D.cases(example())),
        evaluation=list(D.cases(dict(example(),id="Cross-1")))))
    monkeypatch.setattr(E.frozen,"locate",lambda *_:{})
    monkeypatch.setattr(E.frozen,"load",lambda *_:None)
    monkeypatch.setattr(E.B,"load_extra",lambda *_:SimpleNamespace(info=lambda:{"backend":"mock"},model_key="mock"))
    def dummy(e,history,names,params,arm):
        pred = Q.STOP if len(history)>5 else ("Find",{"city":"Porto"},False)
        return E.sha(history),15,{(n,t):pred for n in E.SIZES for t in E.METHODS if (n if t=="lora" else 0)==arm}
    monkeypatch.setattr(Q,"decide",dummy)
    for n,name in E.BOOKS.items():
        book = nbformat.read(ROOT/f"notebooks/{n}_{name}.ipynb",4)
        nbformat.validate(book)
        scope = {}
        for cell in book.cells:
            if cell.cell_type=="code":
                exec(cell.source,scope)
    assert len(scope["results"])==36 and scope["results"].exact.eq(1).all()
    out = tmp_path/"results/ijcai/79"
    (out/"complete.json").unlink()
    monkeypatch.setattr(Q,"decide",lambda *_:pytest.fail("checkpoint ignored"))
    assert len(E.run(79))==18
    with (out/"predictions.csv").open("a") as f:
        f.write("changed")
    with pytest.raises(ValueError,match="Stale"):
        E.run(81)
