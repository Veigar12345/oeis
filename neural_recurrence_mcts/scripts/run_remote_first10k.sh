#!/usr/bin/env bash
set -euo pipefail

OEIS_PARQUET="${OEIS_PARQUET:-../oeis.parquet}"
OUT_DIR="${OUT_DIR:-results/oeis_easy_first10k_p15_t10}"
WORKERS="${WORKERS:-1}"

python -m pip install -r requirements.txt

python scripts/run_oeis_benchmark.py \
  --oeis-parquet "$OEIS_PARQUET" \
  --count 10000 \
  --prefix-len 15 \
  --target-len 10 \
  --degrees 1,2,3,4 \
  --seeds 1 \
  --budget 1000 \
  --time-limit 2.0 \
  --order sequence_id \
  --out-dir "$OUT_DIR" \
  --workers "$WORKERS" \
  --resume
