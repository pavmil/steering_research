#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_DATASETS_OFFLINE=1
export PYTORCH_ENABLE_MPS_FALLBACK=1
mkdir -p results
echo '№23 · старт · 55 / 110 / 220 пар. Следующее сообщение после завершения.'
/usr/bin/caffeinate -i .venv/bin/python -m nbconvert --to notebook --execute \
  --ExecutePreprocessor.timeout=-1 --log-level=WARN --output-dir=results \
  --output=23_action_stack_run notebooks/23_action_stack.ipynb
echo '№23 · готово · results/23_action_stack_run.ipynb'
