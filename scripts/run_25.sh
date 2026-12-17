#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_DATASETS_OFFLINE=1
export PYTORCH_ENABLE_MPS_FALLBACK=1
export LOKY_MAX_CPU_COUNT=1 HF_DEACTIVATE_ASYNC_LOAD=1
mkdir -p results
echo '№25 · старт · 55 / 110 / 220 пар. Следующее сообщение после завершения.'
/usr/bin/caffeinate -i .venv/bin/python -m nbconvert --to notebook --execute \
  --ExecutePreprocessor.timeout=-1 --log-level=WARN --output-dir=results \
  --output=25_objective_run notebooks/25_objective.ipynb
echo '№25 · готово · results/25_objective_run.ipynb'
