from __future__ import annotations

from dataclasses import dataclass
import random

from .expr import Expr, Const, N, U, make, random_expr


@dataclass(frozen=True)
class SequenceTask:
    name: str
    prefix: tuple[int, ...]
    target: tuple[int, ...]
    recurrence: Expr
    init: tuple[int, ...]
    degree: int
    source: str
    index_start: int = 0
    reference: str = ""

    @property
    def full_sequence(self) -> tuple[int, ...]:
        return self.prefix + self.target


def generate_from_recurrence(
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


def split_task(
    name: str,
    expr: Expr,
    init: tuple[int, ...],
    degree: int,
    prefix_len: int,
    target_len: int,
    source: str,
    index_start: int = 0,
) -> SequenceTask:
    seq = generate_from_recurrence(expr, init, prefix_len + target_len, degree, index_start)
    return SequenceTask(
        name=name,
        prefix=seq[:prefix_len],
        target=seq[prefix_len:],
        recurrence=expr,
        init=init[:degree],
        degree=degree,
        source=source,
        index_start=index_start,
        reference=expr.pretty(),
    )


def curated_tasks(prefix_len: int = 12, target_len: int = 8) -> list[SequenceTask]:
    specs = [
        ("arithmetic", make("add", U(1), Const(3)), (2,), 1),
        ("squares_delta", make("add", U(1), make("sub", make("mul", Const(2), N()), Const(1))), (0,), 1),
        ("fibonacci", make("add", U(1), U(2)), (0, 1), 2),
        ("lucas", make("add", U(1), U(2)), (2, 1), 2),
        ("double_plus_one", make("add", make("mul", Const(2), U(1)), Const(1)), (1,), 1),
        ("affine_growth", make("add", make("mul", Const(2), U(1)), N()), (1,), 1),
        ("second_order_linear", make("sub", make("mul", Const(2), U(1)), U(2)), (1, 3), 2),
        ("alternating_shift", make("sub", N(), U(1)), (1,), 1),
        ("mod_growth", make("add", U(1), make("mod", N(), Const(3))), (1,), 1),
    ]
    return [
        split_task(name, expr, init, degree, prefix_len, target_len, "curated")
        for name, expr, init, degree in specs
    ]


def synthetic_tasks(
    count: int,
    rng: random.Random,
    prefix_len: int = 12,
    target_len: int = 8,
    max_degree: int = 2,
    max_depth: int = 4,
) -> list[SequenceTask]:
    tasks: list[SequenceTask] = []
    attempts = 0
    while len(tasks) < count and attempts < count * 100:
        attempts += 1
        degree = rng.randint(1, max_degree)
        expr = random_expr(rng, max_depth=max_depth, max_lag=degree, terminal_prob=0.18)
        init = tuple(rng.randint(-3, 5) for _ in range(degree))
        try:
            task = split_task(
                f"synthetic_{len(tasks):04d}",
                expr,
                init,
                degree,
                prefix_len,
                target_len,
                "synthetic",
            )
        except Exception:
            continue
        seq = task.full_sequence
        if len(set(seq)) <= 2:
            continue
        if max(abs(x) for x in seq) > 10**7:
            continue
        tasks.append(task)
    return tasks


def policy_training_tasks(count: int, seed: int = 13) -> list[SequenceTask]:
    rng = random.Random(seed)
    return synthetic_tasks(count=count, rng=rng, prefix_len=12, target_len=4, max_depth=4)
