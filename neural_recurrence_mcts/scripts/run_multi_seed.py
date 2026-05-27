from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="1,2,3")
    parser.add_argument("--synthetic", type=int, default=20)
    parser.add_argument("--no-curated", action="store_true")
    parser.add_argument("--oeis-parquet", default="")
    parser.add_argument("--oeis-count", type=int, default=0)
    parser.add_argument("--oeis-degree", type=int, default=2)
    parser.add_argument("--oeis-keyword", default="easy")
    parser.add_argument("--budget", type=int, default=1000)
    parser.add_argument("--time-limit", type=float, default=2.0)
    parser.add_argument("--out-dir", default=str(ROOT / "results" / "multi_seed"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for seed_text in args.seeds.split(","):
        seed = int(seed_text.strip())
        run_dir = out_dir / f"seed_{seed}"
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "run_experiment.py"),
            "--synthetic",
            str(args.synthetic),
            "--budget",
            str(args.budget),
            "--time-limit",
            str(args.time_limit),
            "--seed",
            str(seed),
            "--out-dir",
            str(run_dir),
        ]
        if args.no_curated:
            cmd.append("--no-curated")
        if args.oeis_parquet and args.oeis_count > 0:
            cmd.extend(
                [
                    "--oeis-parquet",
                    args.oeis_parquet,
                    "--oeis-count",
                    str(args.oeis_count),
                    "--oeis-degree",
                    str(args.oeis_degree),
                    "--oeis-keyword",
                    args.oeis_keyword,
                ]
            )
        subprocess.run(cmd, cwd=str(ROOT), check=True)
        rows = json.loads((run_dir / "experiment_results.json").read_text(encoding="utf-8"))
        for row in rows:
            row["seed"] = seed
        all_rows.extend(rows)

    methods = sorted({row["method"] for row in all_rows})
    summary = []
    for method in methods:
        part = [row for row in all_rows if row["method"] == method]
        seed_values = []
        for seed in sorted({row["seed"] for row in part}):
            seed_part = [row for row in part if row["seed"] == seed]
            seed_values.append(sum(float(row.get("success_all", row["target_exact"])) == 1.0 for row in seed_part) / len(seed_part))
        mean_success = sum(seed_values) / len(seed_values)
        variance = sum((x - mean_success) ** 2 for x in seed_values) / max(1, len(seed_values) - 1)
        summary.append(
            {
                "method": method,
                "runs": len(seed_values),
                "tasks_total": len(part),
                "success_all_mean": mean_success,
                "success_all_std": variance**0.5,
                "exact_at_1_mean": sum(float(row.get("exact_at_1", 0.0)) for row in part) / len(part),
                "exact_at_5_mean": sum(float(row.get("exact_at_5", 0.0)) for row in part) / len(part),
                "exact_at_10_mean": sum(float(row.get("exact_at_10", row["target_exact"])) for row in part) / len(part),
                "target_exact_mean": sum(float(row["target_exact"]) for row in part) / len(part),
                "expr_size_mean": sum(int(row["expr_size"]) for row in part) / len(part),
            }
        )

    with (out_dir / "all_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Multi-Seed Summary",
        "",
        "| Method | Runs | Tasks | Success@All Mean | Success@All Std | Exact@1 | Exact@5 | Exact@10 | Target Exact Mean | Expr Size Mean |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in summary:
        lines.append(
            f"| {item['method']} | {item['runs']} | {item['tasks_total']} | "
            f"{item['success_all_mean']:.3f} | {item['success_all_std']:.3f} | "
            f"{item['exact_at_1_mean']:.3f} | {item['exact_at_5_mean']:.3f} | {item['exact_at_10_mean']:.3f} | "
            f"{item['target_exact_mean']:.3f} | {item['expr_size_mean']:.2f} |"
        )
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
