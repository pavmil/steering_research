#!/bin/bash
set -euo pipefail
if [[ ${1:-} != --protected ]]; then
  exec /usr/bin/caffeinate -is /bin/bash "$0" --protected "$@"
fi
shift
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_DATASETS_OFFLINE=1
export PYTORCH_ENABLE_MPS_FALLBACK=1 LOKY_MAX_CPU_COUNT=1 HF_DEACTIVATE_ASYNC_LOAD=1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ $# -eq 0 ]]; then set -- 64 65 67 66 71 68 69 70 71; fi
for n in "$@"; do
  case "$n" in 6[4-9]|7[01]) ;; *) echo "Выбери номер от 64 до 71" >&2; exit 2 ;; esac
done
mkdir -p results/ijcai
# Serialize launches. An OS lock is released even after a crash.
exec 9>>results/ijcai/routes.lock
.venv/bin/python -c 'import fcntl,sys
try: fcntl.flock(9,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError: sys.exit("Очередь уже запущена")'
if /usr/bin/pgrep -f '[n]bconvert .*notebooks/61_dialogues[.]ipynb' >/dev/null; then
  echo "Жду освобождения GPU после №61"
  while /usr/bin/pgrep -f '[n]bconvert .*notebooks/61_dialogues[.]ipynb' >/dev/null; do sleep 30; done
fi
for n in "$@"; do
  files=(notebooks/"${n}"_*.ipynb)
  [[ ${#files[@]} == 1 && -f "${files[0]}" ]] || exit 2
  echo "$(date +%H:%M) · №$n · старт"
  case "$n" in 67|71) ;; *) .venv/bin/python scripts/prepare_routes.py "$n" ;; esac
  .venv/bin/python -m nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=-1 --log-level=WARN --output-dir=results/ijcai \
    --output="${n}_run" "${files[0]}"
  echo "$(date +%H:%M) · №$n · готово · results/ijcai/$n/summary.csv"
done
