#!/bin/bash
set -euo pipefail
if [[ ${1:-} != --protected && -x /usr/bin/caffeinate ]]; then
  exec /usr/bin/caffeinate -is /bin/bash "$0" --protected "$@"
fi
if [[ ${1:-} == --protected ]]; then shift; fi
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_DATASETS_OFFLINE=1
export PYTORCH_ENABLE_MPS_FALLBACK=1 LOKY_MAX_CPU_COUNT=1 HF_DEACTIVATE_ASYNC_LOAD=1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ $# -eq 0 ]]; then set -- 73 76 75 74 77; fi
mkdir -p results/ijcai
exec 9>>results/ijcai/routes.lock
.venv/bin/python -c 'import fcntl,sys
try: fcntl.flock(9,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError: sys.exit("Очередь уже запущена")'
for n in "$@"; do
  case "$n" in
    73|75) .venv/bin/python scripts/prepare_routes.py 70 ;;
    74) .venv/bin/python scripts/prepare_routes.py 68 69 ;;
    76) .venv/bin/python scripts/prepare_routes.py 70
        .venv/bin/python scripts/prepare_transfer.py 61 ;;
    77) ;;
    *) echo "Выбери номер от 73 до 77" >&2; exit 2 ;;
  esac
  files=(notebooks/"${n}"_*.ipynb)
  [[ ${#files[@]} == 1 && -f "${files[0]}" ]] || exit 2
  echo "$(date +%H:%M) · №$n · старт"
  .venv/bin/python -m nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=-1 --log-level=WARN --output-dir=results/ijcai \
    --output="${n}_run" "${files[0]}"
  echo "$(date +%H:%M) · №$n · готово · results/ijcai/$n/summary.csv"
done
