from __future__ import annotations

from dataclasses import dataclass

from .expr import EvalError, Expr


@dataclass(frozen=True)
class EvalResult:
    train_exact: float
    target_exact: float
    exact_at_1: float
    exact_at_5: float
    exact_at_10: float
    success_all: float
    train_mae: float
    target_mae: float
    stable: bool
    predictions: tuple[int, ...]


def _mae(a: tuple[int, ...], b: tuple[int, ...]) -> float:
    if not a:
        return 0.0
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def _exact_at(pred: tuple[int, ...], target: tuple[int, ...], k: int) -> float:
    if not target:
        return 0.0
    n = min(k, len(target))
    return sum(int(a == b) for a, b in zip(pred[:n], target[:n])) / n


def roll_forward(
    expr: Expr,
    init: tuple[int, ...],
    total_len: int,
    degree: int,
    index_start: int = 0,
) -> tuple[int, ...]:
    values = list(init[:degree])
    for n in range(degree, total_len):
        past = tuple(reversed(values[-degree:]))
        values.append(expr.eval(index_start + n, past))
    return tuple(values)


def evaluate_expression(
    expr: Expr,
    prefix: tuple[int, ...],
    target: tuple[int, ...],
    degree: int,
    index_start: int = 0,
) -> EvalResult:
    full = prefix + target
    try:
        pred = roll_forward(expr, full[:degree], len(full), degree, index_start)
    except (EvalError, ArithmeticError, OverflowError, ValueError):
        return EvalResult(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, float("inf"), float("inf"), False, ())

    pred_prefix = pred[: len(prefix)]
    pred_target = pred[len(prefix) :]
    train_cmp = tuple(zip(pred_prefix[degree:], prefix[degree:]))
    target_cmp = tuple(zip(pred_target, target))
    train_exact = sum(int(a == b) for a, b in train_cmp) / max(1, len(train_cmp))
    target_exact = sum(int(a == b) for a, b in target_cmp) / max(1, len(target_cmp))
    exact_at_1 = _exact_at(pred_target, target, 1)
    exact_at_5 = _exact_at(pred_target, target, 5)
    exact_at_10 = _exact_at(pred_target, target, 10)
    success_all = float(bool(target) and all(a == b for a, b in target_cmp))
    train_mae = _mae(tuple(a for a, _ in train_cmp), tuple(b for _, b in train_cmp))
    target_mae = _mae(pred_target, target)
    return EvalResult(
        train_exact,
        target_exact,
        exact_at_1,
        exact_at_5,
        exact_at_10,
        success_all,
        train_mae,
        target_mae,
        True,
        pred,
    )


def search_reward(
    expr: Expr,
    prefix: tuple[int, ...],
    degree: int,
    complexity_weight: float = 0.015,
    index_start: int = 0,
) -> float:
    result = evaluate_expression(expr, prefix, (), degree, index_start)
    if not result.stable:
        return -1e6
    if result.train_mae == float("inf"):
        return -1e6
    fit = result.train_exact
    scale = max(1.0, sum(abs(x) for x in prefix) / len(prefix))
    mae_term = 1.0 / (1.0 + result.train_mae / scale)
    complexity = complexity_weight * expr.size()
    return 0.65 * fit + 0.35 * mae_term - complexity
