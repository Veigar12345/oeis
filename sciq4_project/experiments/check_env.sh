#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
SRC_DIR="$ROOT_DIR/oeis-synthesis-main/oeis-synthesis-main/src"
OUT_DIR="$ROOT_DIR/sciq4_project/artifacts/env_check"
mkdir -p "$OUT_DIR"
REPORT="$OUT_DIR/report.txt"

ok() { echo "[OK] $*" | tee -a "$REPORT"; }
warn() { echo "[WARN] $*" | tee -a "$REPORT"; }

: > "$REPORT"
echo "timestamp=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$REPORT"
echo "root=$ROOT_DIR" >> "$REPORT"
echo "src=$SRC_DIR" >> "$REPORT"

if [[ -d "$SRC_DIR" ]]; then
  ok "source directory exists"
else
  warn "source directory missing: $SRC_DIR"
fi

# tool checks
for cmd in bash python3 gcc make poly; do
  if command -v "$cmd" >/dev/null 2>&1; then
    ok "command found: $cmd ($(command -v "$cmd"))"
  else
    warn "command missing: $cmd"
  fi
done

# key paths inferred from previous rl.sh failure patterns
HOL_BIN="$ROOT_DIR/oeis-synthesis-main/oeis-synthesis-main/HOL/bin/hol"
if [[ -x "$HOL_BIN" ]]; then
  ok "HOL binary executable: $HOL_BIN"
else
  warn "HOL binary missing or not executable: $HOL_BIN"
fi

# verify rl.sh callable
if [[ -f "$SRC_DIR/rl.sh" ]]; then
  ok "rl.sh exists"
else
  warn "rl.sh missing"
fi

# quick dry-run to capture immediate startup error without long training
if [[ -f "$SRC_DIR/rl.sh" ]]; then
  set +e
  (cd "$SRC_DIR" && bash rl.sh __env_probe__ > "$OUT_DIR/rl_probe.log" 2>&1)
  code=$?
  set -e
  echo "rl_probe_exit_code=$code" | tee -a "$REPORT"
  if [[ $code -eq 0 ]]; then
    ok "rl.sh probe started successfully"
  else
    warn "rl.sh probe failed (exit=$code), see $OUT_DIR/rl_probe.log"
  fi
fi

ok "environment check complete. Report: $REPORT"
