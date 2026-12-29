#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_DATASETS_OFFLINE=1
export PYTORCH_ENABLE_MPS_FALLBACK=1 LOKY_MAX_CPU_COUNT=1 HF_DEACTIVATE_ASYNC_LOAD=1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p results/ijcai
exec 9>>results/ijcai/routes.lock
.venv/bin/python -c 'import fcntl,sys
try: fcntl.flock(9,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError: sys.exit("Уже работает №72 или очередь №64–71")'
# Check the pinned simulator and encoder shared with 61. No earlier notebook is run.
.venv/bin/python scripts/prepare_transfer.py 61
echo "$(date +%H:%M) · старт №72"
/usr/bin/caffeinate -is .venv/bin/python -m nbconvert --to notebook --execute \
  --ExecutePreprocessor.timeout=-1 --log-level=WARN --output-dir=results/ijcai \
  --output=72_run notebooks/72_dialogue_routes.ipynb
echo "$(date +%H:%M) · №72 готов · results/ijcai/72/summary.csv"
