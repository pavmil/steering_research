#!/bin/bash
set -euo pipefail
# Keep one assertion through notebook transitions, including the optional wait.
if [[ ${1:-} != --protected ]]; then
  exec /usr/bin/caffeinate -is /bin/bash "$0" --protected "$@"
fi
shift
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_DATASETS_OFFLINE=1
export PYTORCH_ENABLE_MPS_FALLBACK=1 LOKY_MAX_CPU_COUNT=1 HF_DEACTIVATE_ASYNC_LOAD=1
if [[ ${1:-} == --after-41 ]]; then
  shift
  [[ $# -gt 0 ]] || exit 2
  echo "Жду окончания №41"
  while /usr/bin/pgrep -f '[n]bconvert .*notebooks/41_route_stages[.]ipynb' >/dev/null; do
    sleep 20
  done
  if [[ ! -s results/ijcai/41_run.ipynb || ! -s results/ijcai/41/comparisons.csv ]]; then
    echo "№41 не завершён. Проверь его вывод. Для независимого запуска убери --after-41." >&2
    exit 1
  fi
fi
if [ "$#" -eq 0 ]; then set -- 27 28 29 30 31 32; fi
mkdir -p results/ijcai
for n in "$@"; do
  case "$n" in 2[789]|3[0-9]|4[0-9]|5[0-9]|6[0-3]) ;; *) echo "Выбери номер от 27 до 63" >&2; exit 2 ;; esac
  files=(notebooks/"${n}"_*.ipynb)
  [[ ${#files[@]} == 1 && -f "${files[0]}" ]] || exit 2
  if [[ "$n" == 51 || "$n" == 52 || "$n" == 5[6789] || "$n" == 6[13] ]]; then
    .venv/bin/python scripts/prepare_transfer.py "$n"
  fi
  echo "№$n · старт"
  .venv/bin/python -m nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=-1 --log-level=WARN --output-dir=results/ijcai \
    --output="${n}_run" "${files[0]}"
  echo "№$n · готово · results/ijcai/${n}_run.ipynb"
done
