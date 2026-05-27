from __future__ import annotations

from dataclasses import replace
import time

from .expr import Const, Expr
from .metrics import evaluate_expression, search_reward
from .search import SearchConfig, SearchResult, mcts_search, mcts_template_candidates, neural_evolutionary_mcts
from .policy import PolicyNetwork
from .transformer_proposer import propose_transformer_exprs


def deterministic_candidates(prefix: tuple[int, ...], degree: int, config: SearchConfig) -> list[Expr]:
    """Compatibility wrapper: deterministic candidates are now MCTS template seeds."""
    return mcts_template_candidates(prefix, degree, config)


def transformer_search(
    prefix: tuple[int, ...],
    target: tuple[int, ...],
    degree: int,
    config: SearchConfig,
    transformer_model: str,
    transformer_top_k: int = 16,
    transformer_device: str = "cpu",
    method: str = "Transformer",
) -> SearchResult:
    if not transformer_model:
        raise ValueError("Transformer method requires --transformer-model")

    start = time.perf_counter()
    best_expr: Expr | None = None
    best_reward = float("-inf")
    evaluations = 0

    for expr, _score in propose_transformer_exprs(prefix, transformer_model, top_k=transformer_top_k, device=transformer_device):
        if evaluations >= config.budget or time.perf_counter() - start >= config.time_limit:
            break
        reward = search_reward(expr, prefix, degree, config.complexity_weight, config.index_start)
        evaluations += 1
        if reward > best_reward or (reward == best_reward and (best_expr is None or expr.size() < best_expr.size())):
            best_expr = expr
            best_reward = reward

    if best_expr is None:
        best_expr = Const(0)
        best_reward = search_reward(best_expr, prefix, degree, config.complexity_weight, config.index_start)

    return SearchResult(
        method=method,
        best_expr=best_expr,
        reward=best_reward,
        evaluations=evaluations,
        elapsed=time.perf_counter() - start,
        eval_result=evaluate_expression(best_expr, prefix, target, degree, config.index_start),
    )


def transformer_mcts_search(
    prefix: tuple[int, ...],
    target: tuple[int, ...],
    degree: int,
    config: SearchConfig,
    policy: PolicyNetwork,
    transformer_model: str,
    transformer_top_k: int = 16,
    transformer_device: str = "cpu",
) -> SearchResult:
    if not transformer_model:
        raise ValueError("Transformer-MCTS method requires --transformer-model")

    start = time.perf_counter()
    transformer_seeds: list[Expr] = []
    seen: set[str] = set()
    for expr, _score in propose_transformer_exprs(
        prefix,
        transformer_model,
        top_k=transformer_top_k,
        device=transformer_device,
    ):
        key = expr.pretty()
        if key in seen:
            continue
        seen.add(key)
        transformer_seeds.append(expr)

    remaining_time = max(0.001, config.time_limit - (time.perf_counter() - start))
    mcts_config = replace(config, time_limit=remaining_time)
    result = mcts_search(
        prefix,
        target,
        degree,
        mcts_config,
        policy,
        method="Transformer-MCTS",
        extra_seeds=transformer_seeds,
    )
    result.elapsed = time.perf_counter() - start
    return result


def verifier_guided_search(
    prefix: tuple[int, ...],
    target: tuple[int, ...],
    degree: int,
    config: SearchConfig,
    policy: PolicyNetwork,
) -> SearchResult:
    start = time.perf_counter()
    best_program = None
    best_reward = float("-inf")
    evaluations = 0
    for program in deterministic_candidates(prefix, degree, config):
        if evaluations >= config.budget or time.perf_counter() - start >= config.time_limit:
            break
        program_degree = max(1, min(degree, len(prefix) - 1))
        reward = search_reward(program, prefix, program_degree, config.complexity_weight, config.index_start)
        evaluations += 1
        if reward > best_reward:
            best_program = program
            best_reward = reward

    if best_program is not None:
        best_degree = max(1, min(degree, len(prefix) - 1))
        eval_result = evaluate_expression(best_program, prefix, target, best_degree, config.index_start)
        if eval_result.train_exact >= 1.0:
            return SearchResult(
                method="Verifier-Guided",
                best_expr=best_program,
                reward=best_reward,
                evaluations=evaluations,
                elapsed=time.perf_counter() - start,
                eval_result=eval_result,
            )

    remaining_budget = max(0, config.budget - evaluations)
    remaining_time = max(0.0, config.time_limit - (time.perf_counter() - start))
    if remaining_budget <= 0 or remaining_time <= 0:
        if best_program is None:
            fallback_config = replace(config, budget=1, time_limit=max(remaining_time, 0.001))
            fallback = neural_evolutionary_mcts(prefix, target, degree, fallback_config, policy)
            fallback.method = "Verifier-Guided"
            fallback.evaluations += evaluations
            fallback.elapsed = time.perf_counter() - start
            return fallback
        best_degree = max(1, min(degree, len(prefix) - 1))
        return SearchResult(
            method="Verifier-Guided",
            best_expr=best_program,
            reward=best_reward,
            evaluations=evaluations,
            elapsed=time.perf_counter() - start,
            eval_result=evaluate_expression(best_program, prefix, target, best_degree, config.index_start),
        )

    fallback_config = replace(config, budget=remaining_budget, time_limit=remaining_time)
    fallback = neural_evolutionary_mcts(prefix, target, degree, fallback_config, policy)
    fallback.method = "Verifier-Guided"
    fallback.evaluations += evaluations
    fallback.elapsed = time.perf_counter() - start
    return fallback


def transformer_guided_search(
    prefix: tuple[int, ...],
    target: tuple[int, ...],
    degree: int,
    config: SearchConfig,
    policy: PolicyNetwork,
    transformer_model: str,
    transformer_top_k: int = 16,
    transformer_device: str = "cpu",
) -> SearchResult:
    return transformer_search(
        prefix,
        target,
        degree,
        config,
        transformer_model=transformer_model,
        transformer_top_k=transformer_top_k,
        transformer_device=transformer_device,
        method="Transformer-Guided",
    )
