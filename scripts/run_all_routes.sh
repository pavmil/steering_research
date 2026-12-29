#!/bin/bash
# Keep one console log for all three stages, including nbconvert exceptions.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/ijcai
{
  echo "$(date '+%Y-%m-%d %H:%M') · №64–72"
  bash scripts/run_routes.sh 64 65 67 66 71
  bash scripts/run_72.sh
  bash scripts/run_routes.sh 68 69 70 71
} 2>&1 | tee -a results/ijcai/routes.log
