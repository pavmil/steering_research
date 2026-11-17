"""Выполнить ноутбук эксперимента без Jupyter, а вывод вписать потом, глядя на результаты.

    caffeinate -i python -m steering_tool_feedback.run_notebook notebooks/16_full_baselines.ipynb \
        results/conclusion16.json

Выполняет ячейки по порядку до ячейки с exp.report(...). После каждой ячейки ноутбук сохраняется вместе с
выводами, поэтому результаты видны по ходу. Дальше печатает READY и ждёт файл conclusion.json вида
{"conclusion": "...", "next_step": "..."}. Ядро всё это время живо, и объект exp остаётся в памяти. Когда файл
появляется, вывод вписывается в ячейку отчёта, она выполняется (запись в docs/JOURNAL.md), печатается DONE.

После ячейки с %autoreload выполняется %autoreload 0: правки src посреди прогона не перезагружают модули
(JOURNAL, ноутбук 10 — объект конфига остался старым после перезагрузки модуля).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _fill(src: str, key: str, text: str) -> str:
    a = src.index(f'{key}="""') + len(f'{key}="""')
    b = src.index('""",', a)
    return src[:a] + text + src[b:]


def main(argv: list[str] | None = None) -> int:
    import nbformat
    from nbclient import NotebookClient

    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print(__doc__)
        return 2
    nb_path, concl_path = Path(args[0]), Path(args[1])
    nb = nbformat.read(nb_path, as_version=4)
    report_idx = max(i for i, c in enumerate(nb.cells) if c.cell_type == "code" and "exp.report(" in c.source)
    client = NotebookClient(nb, timeout=None, kernel_name="python3",
                            resources={"metadata": {"path": str(nb_path.parent)}})
    with client.setup_kernel():
        for i, cell in enumerate(nb.cells[:report_idx]):
            if cell.cell_type != "code":
                continue
            _log(f"ячейка {i} …")
            try:
                client.execute_cell(cell, i)
            finally:
                nbformat.write(nb, nb_path)
            if "%autoreload" in cell.source:
                client.execute_cell(nbformat.v4.new_code_cell("%autoreload 0"), i)
        _log(f"READY: результаты в {nb_path}; жду вывод в {concl_path}")
        while not concl_path.exists():
            time.sleep(5)
        time.sleep(1)
        d = json.loads(concl_path.read_text())
        src = _fill(nb.cells[report_idx].source, "conclusion", d["conclusion"])
        nb.cells[report_idx].source = _fill(src, "next_step", d["next_step"])
        client.execute_cell(nb.cells[report_idx], report_idx)
        nbformat.write(nb, nb_path)
    _log("DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
