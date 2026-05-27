from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nremcts.data import curated_tasks, policy_training_tasks, synthetic_tasks
from nremcts.oeis_data import load_oeis_tasks
from nremcts.policy import PolicyNetwork
from nremcts.search import (
    SearchConfig,
    enumerative_search,
    jump_mcts,
    mcts_search,
    neural_evolutionary_mcts,
    random_search,
    vanilla_mcts,
)


def row_from_result(task, result):
    er = result.eval_result
    return {
        "task": task.name,
        "source": task.source,
        "degree": task.degree,
        "index_start": task.index_start,
        "method": result.method,
        "train_exact": round(er.train_exact, 6),
        "target_exact": round(er.target_exact, 6),
        "exact_at_1": round(er.exact_at_1, 6),
        "exact_at_5": round(er.exact_at_5, 6),
        "exact_at_10": round(er.exact_at_10, 6),
        "success_all": round(er.success_all, 6),
        "train_mae": round(er.train_mae, 6) if er.train_mae != float("inf") else "inf",
        "target_mae": round(er.target_mae, 6) if er.target_mae != float("inf") else "inf",
        "expr_size": result.best_expr.size(),
        "reward": round(result.reward, 6),
        "evaluations": result.evaluations,
        "elapsed": round(result.elapsed, 4),
        "expr": result.best_expr.pretty(),
        "reference": task.reference or task.recurrence.pretty(),
        "prefix": " ".join(map(str, task.prefix)),
        "target": " ".join(map(str, task.target)),
    }


def summarize(rows):
    methods = sorted({row["method"] for row in rows})
    summary = []
    for method in methods:
        part = [row for row in rows if row["method"] == method]
        summary.append(
            {
                "method": method,
                "n": len(part),
                "success@all": sum(float(row["success_all"]) == 1.0 for row in part) / len(part),
                "exact@1": sum(float(row["exact_at_1"]) for row in part) / len(part),
                "exact@5": sum(float(row["exact_at_5"]) for row in part) / len(part),
                "exact@10": sum(float(row["exact_at_10"]) for row in part) / len(part),
                "mean_target_exact": sum(float(row["target_exact"]) for row in part) / len(part),
                "mean_train_exact": sum(float(row["train_exact"]) for row in part) / len(part),
                "mean_expr_size": sum(int(row["expr_size"]) for row in part) / len(part),
                "mean_elapsed": sum(float(row["elapsed"]) for row in part) / len(part),
            }
        )
    return summary


def write_markdown(path: Path, rows, summary) -> None:
    lines = [
        "# Experiment Report",
        "",
        "## Aggregate Metrics",
        "",
        "| Method | N | Success@All | Exact@1 | Exact@5 | Exact@10 | Mean Target Exact | Mean Train Exact | Mean Expr Size | Mean Time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in summary:
        lines.append(
            f"| {item['method']} | {item['n']} | {item['success@all']:.3f} | "
            f"{item['exact@1']:.3f} | {item['exact@5']:.3f} | {item['exact@10']:.3f} | "
            f"{item['mean_target_exact']:.3f} | {item['mean_train_exact']:.3f} | "
            f"{item['mean_expr_size']:.2f} | {item['mean_elapsed']:.3f} |"
        )
    lines.extend(["", "## Per-Task Best Expressions", ""])
    for row in rows:
        lines.append(
            f"- **{row['task']} / {row['method']}**: target_exact={row['target_exact']}, "
            f"size={row['expr_size']}, expr=`{row['expr']}`, reference=`{row['reference']}`"
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", type=int, default=8)
    parser.add_argument("--no-curated", action="store_true")
    parser.add_argument("--oeis-parquet", default="")
    parser.add_argument("--oeis-count", type=int, default=0)
    parser.add_argument("--oeis-degree", type=int, default=2)
    parser.add_argument("--oeis-keyword", default="easy")
    parser.add_argument("--budget", type=int, default=800)
    parser.add_argument("--time-limit", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--ucb-c", type=float, default=1.25)
    parser.add_argument("--ucb-gamma", type=float, default=0.5)
    parser.add_argument("--node-queue-size", type=int, default=32)
    parser.add_argument("--local-jump-rate", type=float, default=0.25)
    parser.add_argument("--seed-jump-rate", type=float, default=0.15)
    parser.add_argument("--random-expr-rate", type=float, default=0.25)
    parser.add_argument("--disable-template-seeds", action="store_true")
    parser.add_argument("--template-seed-limit", type=int, default=64)
    parser.add_argument("--disable-dynamic-constants", action="store_true")
    parser.add_argument("--max-dynamic-constant-abs", type=int, default=100)
    parser.add_argument("--max-template-degree", type=int, default=6)
    parser.add_argument("--max-linear-template-order", type=int, default=6)
    parser.add_argument("--template-seed-time-limit", type=float, default=0.05)
    parser.add_argument("--disable-mutation-crossover", action="store_true")
    parser.add_argument("--out-dir", default=str(ROOT / "results"))
    args = parser.parse_args()

    rng = random.Random(args.seed)
    tasks = ([] if args.no_curated else curated_tasks()) + synthetic_tasks(args.synthetic, rng)
    if args.oeis_parquet and args.oeis_count > 0:
        tasks.extend(
            load_oeis_tasks(
                args.oeis_parquet,
                count=args.oeis_count,
                degree=args.oeis_degree,
                require_keyword=args.oeis_keyword or None,
            )
        )
    policy_train = policy_training_tasks(220, seed=args.seed + 100)
    policy = PolicyNetwork(seed=args.seed)
    policy.train(policy_train, epochs=50, lr=0.025)

    rows = []
    for task_index, task in enumerate(tasks):
        config = SearchConfig(
            max_depth=5,
            max_lag=task.degree,
            budget=args.budget,
            time_limit=args.time_limit,
            seed=args.seed + task_index * 101,
            index_start=task.index_start,
            ucb_c=args.ucb_c,
            ucb_gamma=args.ucb_gamma,
            node_queue_size=args.node_queue_size,
            local_jump_rate=args.local_jump_rate,
            seed_jump_rate=args.seed_jump_rate,
            random_expr_rate=args.random_expr_rate,
            template_seeds=not args.disable_template_seeds,
            template_seed_limit=args.template_seed_limit,
            dynamic_constants=not args.disable_dynamic_constants,
            max_dynamic_constant_abs=args.max_dynamic_constant_abs,
            max_template_degree=args.max_template_degree,
            max_linear_template_order=args.max_linear_template_order,
            template_seed_time_limit=args.template_seed_time_limit,
            evolutionary_ops=not args.disable_mutation_crossover,
        )
        methods = [
            lambda: random_search(task.prefix, task.target, task.degree, config),
            lambda: random_search(
                task.prefix,
                task.target,
                task.degree,
                config,
                op_weights=policy.probabilities(task.prefix),
                method="Neural-Random",
            ),
            lambda: enumerative_search(task.prefix, task.target, task.degree, config),
            lambda: vanilla_mcts(task.prefix, task.target, task.degree, config),
            lambda: jump_mcts(task.prefix, task.target, task.degree, config),
            lambda: mcts_search(task.prefix, task.target, task.degree, config, policy),
            lambda: neural_evolutionary_mcts(task.prefix, task.target, task.degree, config, policy),
        ]
        for run_method in methods:
            result = run_method()
            rows.append(row_from_result(task, result))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "experiment_results.csv"
    json_path = out_dir / "experiment_results.json"
    md_path = out_dir / "experiment_report.md"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    summary = summarize(rows)
    write_markdown(md_path, rows, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
