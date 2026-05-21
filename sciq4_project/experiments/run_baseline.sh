#!/usr/bin/env bash
set -euo pipefail

# 用法：
#   ./run_baseline.sh <exp_name> [seed]
# 示例：
#   ./run_baseline.sh baseline_s1 1

EXP_NAME="${1:-baseline_s1}"
SEED="${2:-1}"
ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
SRC_DIR="$ROOT_DIR/oeis-synthesis-main/oeis-synthesis-main/src"
OUT_DIR="$ROOT_DIR/sciq4_project/artifacts/$EXP_NAME"
mkdir -p "$OUT_DIR"

if [[ ! -d "$SRC_DIR" ]]; then
  echo "[ERROR] src directory not found: $SRC_DIR" >&2
  exit 1
fi

{
  echo "timestamp=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "exp_name=$EXP_NAME"
  echo "seed=$SEED"
  echo "host=$(hostname)"
} > "$OUT_DIR/meta.env"

# 注意：不修改原始代码目录；仅在运行时导出随机种子环境变量。
cd "$SRC_DIR"
export QSYNTH_SEED="$SEED"

# 如果用户环境尚未安装依赖，这一步可能失败；日志会保留。
set +e
bash rl.sh "$EXP_NAME" > "$OUT_DIR/rl.log" 2>&1
RL_EXIT=$?
set -e

echo "rl_exit_code=$RL_EXIT" >> "$OUT_DIR/meta.env"

# 若存在实验目录，复制关键日志到项目目录归档
if [[ -d "$SRC_DIR/exp/$EXP_NAME" ]]; then
  cp -f "$SRC_DIR/exp/$EXP_NAME/log" "$OUT_DIR/exp_log" 2>/dev/null || true
  cp -f "$SRC_DIR/exp/$EXP_NAME/solnew" "$OUT_DIR/solnew" 2>/dev/null || true
  cp -f "$SRC_DIR/exp/$EXP_NAME/solnewgpt" "$OUT_DIR/solnewgpt" 2>/dev/null || true
fi

if [[ $RL_EXIT -ne 0 ]]; then
  echo "[WARN] rl.sh exited with code $RL_EXIT. Check $OUT_DIR/rl.log"
else
  echo "[OK] baseline run finished. Artifacts at $OUT_DIR"
fi
