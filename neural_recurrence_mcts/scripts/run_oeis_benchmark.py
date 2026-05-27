from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
from dataclasses import replace
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nremcts.data import policy_training_tasks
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
from nremcts.solvers import transformer_guided_search, transformer_mcts_search, transformer_search, verifier_guided_search


def parse_csv_ints(text: str) -> list[int]:
    return [int(part.strip()) for part in text.split(",") if part.strip()]


def row_from_result(task, result, seed: int, degree: int):
    er = result.eval_result
    return {
        "seed": seed,
        "task": task.name,
        "source": task.source,
        "degree": degree,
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
        "reference": task.reference,
        "prefix": " ".join(map(str, task.prefix)),
        "target": " ".join(map(str, task.target)),
    }


def best_key(row: dict) -> tuple[float, float, float, int, int]:
    """Select the degree without looking at held-out target terms."""
    mae = row["train_mae"]
    mae_value = float("inf") if mae == "inf" else float(mae)
    return (
        float(row["train_exact"]),
        -mae_value,
        float(row["reward"]),
        -int(row["expr_size"]),
        -int(row["degree"]),
    )


def summarize(rows: list[dict]) -> list[dict]:
    methods = sorted({row["method"] for row in rows})
    summary = []
    for method in methods:
        part = [row for row in rows if row["method"] == method]
        summary.append(
            {
                "method": method,
                "n": len(part),
                "success_all": sum(float(row["success_all"]) for row in part) / len(part),
                "exact_at_1": sum(float(row["exact_at_1"]) for row in part) / len(part),
                "exact_at_5": sum(float(row["exact_at_5"]) for row in part) / len(part),
                "exact_at_10": sum(float(row["exact_at_10"]) for row in part) / len(part),
                "target_exact": sum(float(row["target_exact"]) for row in part) / len(part),
                "expr_size": sum(int(row["expr_size"]) for row in part) / len(part),
                "elapsed": sum(float(row["elapsed"]) for row in part) / len(part),
            }
        )
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_summary(path: Path, summary: list[dict], args: argparse.Namespace) -> None:
    lines = [
        "# OEIS Benchmark Summary",
        "",
        "## Setup",
        "",
        f"- OEIS parquet: `{args.oeis_parquet}`",
        f"- Count: {args.count}",
        f"- Prefix length: {args.prefix_len}",
        f"- Target length: {args.target_len}",
        f"- Degrees: {args.degrees}",
        f"- Seeds: {args.seeds}",
        f"- Budget: {args.budget}",
        f"- Time limit: {args.time_limit}",
        f"- Order: {args.order}",
        "",
        "## Target-Blind Best-Over-Degree Results",
        "",
        "Degree selection uses only prefix fit, training MAE, search reward, formula size, and degree. Held-out target terms are used only for final evaluation.",
        "",
        "| Method | N | Success@All10 | Exact@1 | Exact@5 | Exact@10 | Mean Target Exact | Expr Size | Time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in summary:
        lines.append(
            f"| {item['method']} | {item['n']} | {item['success_all']:.4f} | "
            f"{item['exact_at_1']:.4f} | {item['exact_at_5']:.4f} | {item['exact_at_10']:.4f} | "
            f"{item['target_exact']:.4f} | {item['expr_size']:.2f} | {item['elapsed']:.3f} |"
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def format_seconds(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes}m {secs}s"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def method_specs(task, config, policy, selected: set[str], transformer_model: str = "", transformer_device: str = "cpu", transformer_top_k: int = 16):
    specs = {
        "Random": lambda: random_search(task.prefix, task.target, task.degree, config),
        "Neural-Random": lambda: random_search(
            task.prefix,
            task.target,
            task.degree,
            config,
            op_weights=policy.probabilities(task.prefix),
            method="Neural-Random",
        ),
        "Enumerative": lambda: enumerative_search(task.prefix, task.target, task.degree, config),
        "Vanilla-MCTS": lambda: vanilla_mcts(task.prefix, task.target, task.degree, config),
        "Jump-MCTS": lambda: jump_mcts(task.prefix, task.target, task.degree, config),
        "MCTS": lambda: mcts_search(task.prefix, task.target, task.degree, config, policy),
        "Neural-Evo-MCTS": lambda: neural_evolutionary_mcts(task.prefix, task.target, task.degree, config, policy),
        "Verifier-Guided": lambda: verifier_guided_search(task.prefix, task.target, task.degree, config, policy),
        "Transformer": lambda: transformer_search(
            task.prefix,
            task.target,
            task.degree,
            config,
            transformer_model=transformer_model,
            transformer_device=transformer_device,
            transformer_top_k=transformer_top_k,
        ),
        "Transformer-MCTS": lambda: transformer_mcts_search(
            task.prefix,
            task.target,
            task.degree,
            config,
            policy,
            transformer_model=transformer_model,
            transformer_device=transformer_device,
            transformer_top_k=transformer_top_k,
        ),
        "Transformer-Guided": lambda: transformer_guided_search(
            task.prefix,
            task.target,
            task.degree,
            config,
            policy,
            transformer_model=transformer_model,
            transformer_device=transformer_device,
            transformer_top_k=transformer_top_k,
        ),
    }
    return [(name, specs[name]) for name in specs if name in selected]


def run_task_unit(payload: dict) -> tuple[list[dict], list[dict]]:
    seed = payload["seed"]
    task_index = payload["task_index"]
    base_task = payload["base_task"]
    degrees = payload["degrees"]
    selected_methods = payload["selected_methods"]
    policy = payload["policy"]
    transformer_model = payload["transformer_model"]
    transformer_device = payload["transformer_device"]
    transformer_top_k = payload["transformer_top_k"]
    budget = payload["budget"]
    time_limit = payload["time_limit"]
    max_depth = payload["max_depth"]
    ucb_c = payload["ucb_c"]
    ucb_gamma = payload["ucb_gamma"]
    node_queue_size = payload["node_queue_size"]
    local_jump_rate = payload["local_jump_rate"]
    seed_jump_rate = payload["seed_jump_rate"]
    random_expr_rate = payload["random_expr_rate"]
    template_seeds = payload["template_seeds"]
    template_seed_limit = payload["template_seed_limit"]
    dynamic_constants = payload["dynamic_constants"]
    max_dynamic_constant_abs = payload["max_dynamic_constant_abs"]
    max_template_degree = payload["max_template_degree"]
    max_linear_template_order = payload["max_linear_template_order"]
    template_seed_time_limit = payload["template_seed_time_limit"]
    evolutionary_ops = payload["evolutionary_ops"]

    all_rows: list[dict] = []
    per_method_best: dict[str, dict] = {}
    for degree in degrees:
        if degree >= len(base_task.prefix):
            continue
        task = replace(base_task, degree=degree, init=base_task.prefix[:degree])
        config = SearchConfig(
            max_depth=max_depth,
            max_lag=degree,
            budget=budget,
            time_limit=time_limit,
            seed=seed + task_index * 101 + degree * 100_003,
            index_start=task.index_start,
            ucb_c=ucb_c,
            ucb_gamma=ucb_gamma,
            node_queue_size=node_queue_size,
            local_jump_rate=local_jump_rate,
            seed_jump_rate=seed_jump_rate,
            random_expr_rate=random_expr_rate,
            template_seeds=template_seeds,
            template_seed_limit=template_seed_limit,
            dynamic_constants=dynamic_constants,
            max_dynamic_constant_abs=max_dynamic_constant_abs,
            max_template_degree=max_template_degree,
            max_linear_template_order=max_linear_template_order,
            template_seed_time_limit=template_seed_time_limit,
            evolutionary_ops=evolutionary_ops,
        )
        for method_name, run_method in method_specs(
            task,
            config,
            policy,
            selected_methods,
            transformer_model=transformer_model,
            transformer_device=transformer_device,
            transformer_top_k=transformer_top_k,
        ):
            result = run_method()
            row = row_from_result(task, result, seed, degree)
            all_rows.append(row)
            current = per_method_best.get(method_name)
            if current is None or best_key(row) > best_key(current):
                per_method_best[method_name] = row
    return all_rows, list(per_method_best.values())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oeis-parquet", required=True)
    parser.add_argument("--count", type=int, default=10000)
    parser.add_argument("--prefix-len", type=int, default=15)
    parser.add_argument("--target-len", type=int, default=10)
    parser.add_argument("--degrees", default="1,2,3,4")
    parser.add_argument("--seeds", default="1")
    parser.add_argument("--budget", type=int, default=1000)
    parser.add_argument("--time-limit", type=float, default=2.0)
    parser.add_argument("--order", choices=["score", "random", "sequence_id"], default="sequence_id")
    parser.add_argument("--keyword", default="easy")
    parser.add_argument("--max-abs", type=int, default=0, help="Skip sequences with larger observed absolute values; 0 disables this filter.")
    parser.add_argument("--skip-keyword", default="", help="Optional OEIS keyword to exclude after requiring --keyword; empty disables exclusion.")
    parser.add_argument(
        "--methods",
        default="MCTS",
    )
    parser.add_argument("--transformer-model", default="")
    parser.add_argument("--transformer-device", default="cpu")
    parser.add_argument("--transformer-top-k", type=int, default=16)
    parser.add_argument("--out-dir", default=str(ROOT / "results" / "oeis_easy_10k"))
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-depth", type=int, default=5)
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
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    degrees = parse_csv_ints(args.degrees)
    seeds = parse_csv_ints(args.seeds)
    selected_methods = {item.strip() for item in args.methods.split(",") if item.strip()}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_tasks = load_oeis_tasks(
        args.oeis_parquet,
        count=args.count,
        prefix_len=args.prefix_len,
        target_len=args.target_len,
        degree=max(degrees),
        max_abs=args.max_abs,
        require_keyword=args.keyword or None,
        skip_keyword=args.skip_keyword or None,
        order=args.order,
        random_seed=seeds[0],
    )
    manifest = [
        {
            "task": task.name,
            "index_start": task.index_start,
            "reference": task.reference,
            "prefix": " ".join(map(str, task.prefix)),
            "target": " ".join(map(str, task.target)),
        }
        for task in base_tasks
    ]
    (out_dir / "task_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    all_rows: list[dict] = []
    best_rows: list[dict] = []
    if args.resume and (out_dir / "all_degree_results.csv").exists():
        with (out_dir / "all_degree_results.csv").open(newline="", encoding="utf-8") as f:
            all_rows = list(csv.DictReader(f))
    if args.resume and (out_dir / "best_results.csv").exists():
        with (out_dir / "best_results.csv").open(newline="", encoding="utf-8") as f:
            best_rows = list(csv.DictReader(f))

    completed = {
        (int(row["seed"]), row["task"], row["method"])
        for row in best_rows
        if str(row.get("seed", "")).isdigit()
    }
    total_task_units = len(seeds) * len(base_tasks)
    start_time = time.perf_counter()

    def completed_task_units() -> int:
        unique_pairs = {(int(row["seed"]), row["task"]) for row in best_rows if str(row.get("seed", "")).isdigit()}
        return len(unique_pairs)

    def write_progress(current_index: int | None = None, print_line: bool = True) -> None:
        done = completed_task_units()
        elapsed = time.perf_counter() - start_time
        rate = done / elapsed if elapsed > 0 else 0.0
        remaining = (total_task_units - done) / rate if rate > 0 else 0.0
        payload = {
            "done": done,
            "total": total_task_units,
            "percent": round(100.0 * done / max(1, total_task_units), 4),
            "elapsed_seconds": round(elapsed, 2),
            "eta_seconds": round(remaining, 2),
            "current_index": current_index if current_index is not None else done,
            "best_rows": len(best_rows),
            "all_degree_rows": len(all_rows),
            "workers": args.workers,
        }
        (out_dir / "progress.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if print_line:
            print(
                f"[progress] elapsed={format_seconds(elapsed)} sequence={done}/{total_task_units}",
                flush=True,
            )

    def checkpoint() -> None:
        summary = summarize(best_rows)
        write_csv(out_dir / "all_degree_results.csv", all_rows)
        write_csv(out_dir / "best_results.csv", best_rows)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        write_summary(out_dir / "summary.md", summary, args)
        write_progress(print_line=False)

    write_progress()

    task_units = []
    for seed in seeds:
        policy_train = policy_training_tasks(300, seed=seed + 100)
        policy = PolicyNetwork(seed=seed)
        policy.train(policy_train, epochs=50, lr=0.025)
        for task_index, base_task in enumerate(base_tasks):
            if all((seed, base_task.name, method) in completed for method in selected_methods):
                continue
            task_units.append(
                {
                    "seed": seed,
                    "task_index": task_index,
                    "base_task": base_task,
                    "degrees": degrees,
                    "selected_methods": selected_methods,
                    "policy": policy,
                    "transformer_model": args.transformer_model,
                    "transformer_device": args.transformer_device,
                    "transformer_top_k": args.transformer_top_k,
                    "budget": args.budget,
                    "time_limit": args.time_limit,
                    "max_depth": args.max_depth,
                    "ucb_c": args.ucb_c,
                    "ucb_gamma": args.ucb_gamma,
                    "node_queue_size": args.node_queue_size,
                    "local_jump_rate": args.local_jump_rate,
                    "seed_jump_rate": args.seed_jump_rate,
                    "random_expr_rate": args.random_expr_rate,
                    "template_seeds": not args.disable_template_seeds,
                    "template_seed_limit": args.template_seed_limit,
                    "dynamic_constants": not args.disable_dynamic_constants,
                    "max_dynamic_constant_abs": args.max_dynamic_constant_abs,
                    "max_template_degree": args.max_template_degree,
                    "max_linear_template_order": args.max_linear_template_order,
                    "template_seed_time_limit": args.template_seed_time_limit,
                    "evolutionary_ops": not args.disable_mutation_crossover,
                }
            )

    try:
        if args.workers > 1 and task_units:
            with ProcessPoolExecutor(max_workers=args.workers) as executor:
                futures = [executor.submit(run_task_unit, payload) for payload in task_units]
                for future in as_completed(futures):
                    unit_all_rows, unit_best_rows = future.result()
                    all_rows.extend(unit_all_rows)
                    best_rows.extend(unit_best_rows)
                    for row in unit_best_rows:
                        completed.add((int(row["seed"]), row["task"], row["method"]))
                    completed_task_count = completed_task_units()
                    if args.progress_every > 0 and completed_task_count % args.progress_every == 0:
                        write_progress()
                    if args.checkpoint_every > 0 and completed_task_count % args.checkpoint_every == 0:
                        checkpoint()
        else:
            for payload in task_units:
                unit_all_rows, unit_best_rows = run_task_unit(payload)
                all_rows.extend(unit_all_rows)
                best_rows.extend(unit_best_rows)
                for row in unit_best_rows:
                    completed.add((int(row["seed"]), row["task"], row["method"]))
                completed_task_count = completed_task_units()
                if args.progress_every > 0 and completed_task_count % args.progress_every == 0:
                    write_progress()
                if args.checkpoint_every > 0 and completed_task_count % args.checkpoint_every == 0:
                    checkpoint()
    except KeyboardInterrupt:
        print("\n[interrupt] saving checkpoint before exit...", flush=True)
        checkpoint()
        raise

    summary = summarize(best_rows)
    write_csv(out_dir / "all_degree_results.csv", all_rows)
    write_csv(out_dir / "best_results.csv", best_rows)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_summary(out_dir / "summary.md", summary, args)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
