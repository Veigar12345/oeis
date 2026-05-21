#!/usr/bin/env python3
from __future__ import annotations
import csv
import re
import sys
from pathlib import Path

# 从 artifacts/* 中尽量鲁棒提取：
# - solved_count: 从 solnew 行数估计
# - valid_ratio: 从 rl.log 中解析 "valid" 关键词附近数字（若有）
# - avg_check_time: 从 rl.log 中解析 "check"+"time"（若有）
# - time_to_n: 若有时间戳日志则估计，否则置空

def parse_float(text: str, pattern: str):
    m = re.search(pattern, text, flags=re.IGNORECASE)
    return float(m.group(1)) if m else None

def count_nonempty_lines(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for ln in path.read_text(errors="ignore").splitlines() if ln.strip())

def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("sciq4_project/artifacts")
    rows = []
    for exp_dir in sorted(root.glob("*")):
        if not exp_dir.is_dir():
            continue
        rl_log = (exp_dir / "rl.log").read_text(errors="ignore") if (exp_dir / "rl.log").exists() else ""
        solved = count_nonempty_lines(exp_dir / "solnew")
        valid_ratio = parse_float(rl_log, r"valid[^\n]*?([0-9]+\.?[0-9]*)")
        avg_check_time = parse_float(rl_log, r"check[^\n]*?time[^\n]*?([0-9]+\.?[0-9]*)")
        rows.append({
            "exp_name": exp_dir.name,
            "solved_count": solved,
            "solved_at_k": solved,
            "time_to_n": "",
            "valid_ratio": "" if valid_ratio is None else valid_ratio,
            "avg_check_time": "" if avg_check_time is None else avg_check_time,
        })

    out = root / "metrics_raw.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["exp_name", "solved_count", "solved_at_k", "time_to_n", "valid_ratio", "avg_check_time"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")

if __name__ == "__main__":
    main()
