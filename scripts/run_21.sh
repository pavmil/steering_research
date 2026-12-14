#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_DEACTIVATE_ASYNC_LOAD=1
export PYTORCH_ENABLE_MPS_FALLBACK=1
exec /usr/bin/caffeinate -i .venv/bin/python -m nbconvert --to notebook --execute \
  --ExecutePreprocessor.timeout=-1 --output-dir=results --output=21_selective_run \
  notebooks/21_selective.ipynb
