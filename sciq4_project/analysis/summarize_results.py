#!/usr/bin/env python3
from __future__ import annotations
import csv
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path("sciq4_project/artifacts")
IN_CSV = ROOT / "metrics_raw.csv"
OUT_CSV = ROOT / "metrics_summary.csv"


def mean_std(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return (None, None)
    m = sum(vals) / len(vals)
    if len(vals) == 1:
        return (m, 0.0)
    var = sum((x - m) ** 2 for x in vals) / (len(vals) - 1)
    return (m, math.sqrt(var))


def to_float(v):
    try:
        return float(v)
    except Exception:
        return None


def group_name(exp_name: str) -> str:
    # baseline_s1 -> baseline
    if "_s" in exp_name:
        return exp_name.rsplit("_s", 1)[0]
    return exp_name


def main():
    if not IN_CSV.exists():
        raise SystemExit(f"missing input: {IN_CSV}")

    grouped = defaultdict(lambda: defaultdict(list))
    with IN_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            g = group_name(row["exp_name"])
            grouped[g]["solved_count"].append(to_float(row["solved_count"]))
            grouped[g]["valid_ratio"].append(to_float(row["valid_ratio"]))
            grouped[g]["avg_check_time"].append(to_float(row["avg_check_time"]))

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "group",
            "solved_count_mean", "solved_count_std",
            "valid_ratio_mean", "valid_ratio_std",
            "avg_check_time_mean", "avg_check_time_std",
            "n_runs",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for g, m in sorted(grouped.items()):
            sm, ss = mean_std(m["solved_count"])
            vm, vs = mean_std(m["valid_ratio"])
            cm, cs = mean_std(m["avg_check_time"])
            w.writerow({
                "group": g,
                "solved_count_mean": "" if sm is None else sm,
                "solved_count_std": "" if ss is None else ss,
                "valid_ratio_mean": "" if vm is None else vm,
                "valid_ratio_std": "" if vs is None else vs,
                "avg_check_time_mean": "" if cm is None else cm,
                "avg_check_time_std": "" if cs is None else cs,
                "n_runs": len(m["solved_count"]),
            })

    print(f"wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
