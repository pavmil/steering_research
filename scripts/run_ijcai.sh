#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_DATASETS_OFFLINE=1
export PYTORCH_ENABLE_MPS_FALLBACK=1 LOKY_MAX_CPU_COUNT=1 HF_DEACTIVATE_ASYNC_LOAD=1
if [ "$#" -eq 0 ]; then set -- 27 28 29 30 31 32; fi
mkdir -p results/ijcai
for n in "$@"; do
  case "$n" in 2[789]|3[0-9]|4[01]) ;; *) echo "Выбери номер от 27 до 41" >&2; exit 2 ;; esac
  files=(notebooks/"${n}"_*.ipynb)
  [[ ${#files[@]} == 1 && -f "${files[0]}" ]] || exit 2
  echo "№$n · старт"
  /usr/bin/caffeinate -i .venv/bin/python -m nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=-1 --log-level=WARN --output-dir=results/ijcai \
    --output="${n}_run" "${files[0]}"
  echo "№$n · готово · results/ijcai/${n}_run.ipynb"
done
