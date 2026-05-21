#!/usr/bin/env bash
set -euo pipefail

# 用法：
#   ./run_multi_seed.sh <exp_prefix> <seed_list>
# 示例：
#   ./run_multi_seed.sh baseline "1 2 3"

EXP_PREFIX="${1:-baseline}"
SEEDS="${2:-1 2 3}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

for s in $SEEDS; do
  exp_name="${EXP_PREFIX}_s${s}"
  echo "[INFO] running ${exp_name} ..."
  "$SCRIPT_DIR/run_baseline.sh" "$exp_name" "$s"
  echo "[INFO] done ${exp_name}"
  echo "------------------------------"
done
