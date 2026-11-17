"""Исполнитель ноутбуков: ячейки до отчёта, затем вывод из JSON вписывается в exp.report(...)."""

import json

import pytest


def test_run_notebook_fills_report(tmp_path):
    nbformat = pytest.importorskip("nbformat")
    pytest.importorskip("nbclient")
    pytest.importorskip("ipykernel")
    from steering_tool_feedback import run_notebook

    nb = nbformat.v4.new_notebook()
    nb.cells = [
        nbformat.v4.new_markdown_cell("# t"),
        nbformat.v4.new_code_cell("%load_ext autoreload\n%autoreload 2\n"
                                  "class E:\n    def report(self, conclusion, next_step):\n"
                                  "        return conclusion + '|' + next_step\nexp = E()"),
        nbformat.v4.new_code_cell('print(exp.report(\n    conclusion="""ВПИСАТЬ""",\n    next_step="""ВПИСАТЬ""",\n))'),
    ]
    path = tmp_path / "n.ipynb"
    nbformat.write(nb, path)
    concl = tmp_path / "c.json"
    concl.write_text(json.dumps({"conclusion": "вывод", "next_step": "дальше"}))
    assert run_notebook.main([str(path), str(concl)]) == 0
    out = nbformat.read(path, as_version=4)
    src = out.cells[2].source
    assert 'conclusion="""вывод"""' in src and 'next_step="""дальше"""' in src
    assert "вывод|дальше" in out.cells[2].outputs[0]["text"]
