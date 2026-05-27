from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Callable, Iterable


MAX_ABS_VALUE = 10**9

UNARY_OPS = ("neg", "abs")
BINARY_OPS = ("add", "sub", "mul", "div", "mod")
ALL_OPS = UNARY_OPS + BINARY_OPS


class EvalError(Exception):
    """Raised when an expression is invalid for the current sequence state."""


@dataclass(frozen=True)
class Expr:
    op: str
    args: tuple["Expr", ...] = ()
    value: object = None

    def eval(self, n: int, past: tuple[int, ...]) -> int:
        if self.op == "const":
            return int(self.value)
        if self.op == "n":
            return n
        if self.op == "u":
            idx = int(self.value)
            if idx < 1 or idx > len(past):
                raise EvalError(f"u_{idx} unavailable")
            return int(past[idx - 1])
        if self.op == "periodic":
            pattern, offset = self.value  # type: ignore[misc]
            if not pattern:
                raise EvalError("empty periodic pattern")
            return int(pattern[(n - int(offset)) % len(pattern)])

        values = [arg.eval(n, past) for arg in self.args]
        try:
            if self.op == "neg":
                out = -values[0]
            elif self.op == "abs":
                out = abs(values[0])
            elif self.op == "add":
                out = values[0] + values[1]
            elif self.op == "sub":
                out = values[0] - values[1]
            elif self.op == "mul":
                out = values[0] * values[1]
            elif self.op == "div":
                if values[1] == 0:
                    raise EvalError("division by zero")
                out = values[0] // values[1]
            elif self.op == "mod":
                if values[1] == 0:
                    raise EvalError("modulo by zero")
                out = values[0] % abs(values[1])
            else:
                raise EvalError(f"unknown op {self.op}")
        except OverflowError as exc:
            raise EvalError(str(exc)) from exc

        if abs(out) > MAX_ABS_VALUE:
            raise EvalError("value overflow")
        return int(out)

    def size(self) -> int:
        if self.op == "periodic":
            pattern, _offset = self.value  # type: ignore[misc]
            return len(tuple(pattern)) + 1
        return 1 + sum(arg.size() for arg in self.args)

    def depth(self) -> int:
        if not self.args:
            return 1
        return 1 + max(arg.depth() for arg in self.args)

    def nodes(self) -> tuple["Expr", ...]:
        out = [self]
        for arg in self.args:
            out.extend(arg.nodes())
        return tuple(out)

    def root_op(self) -> str:
        return self.op

    def pretty(self) -> str:
        if self.op == "const":
            return str(self.value)
        if self.op == "n":
            return "n"
        if self.op == "u":
            return f"u[n-{self.value}]"
        if self.op == "periodic":
            pattern, offset = self.value  # type: ignore[misc]
            return f"periodic@{offset}({','.join(map(str, pattern))})"
        if self.op == "neg":
            return f"(-{self.args[0].pretty()})"
        if self.op == "abs":
            return f"abs({self.args[0].pretty()})"
        symbols = {
            "add": "+",
            "sub": "-",
            "mul": "*",
            "div": "div",
            "mod": "mod",
        }
        left, right = self.args
        return f"({left.pretty()} {symbols[self.op]} {right.pretty()})"


def Const(value: int) -> Expr:
    return Expr("const", value=int(value))


def N() -> Expr:
    return Expr("n")


def U(lag: int) -> Expr:
    return Expr("u", value=int(lag))


def Periodic(pattern: Iterable[int], offset: int = 0) -> Expr:
    return Expr("periodic", value=(tuple(int(x) for x in pattern), int(offset)))


def make(op: str, *args: Expr) -> Expr:
    return Expr(op, tuple(args))


def terminal_pool(max_lag: int, constants: Iterable[int] = (-3, -2, -1, 0, 1, 2, 3)) -> list[Expr]:
    return [N()] + [U(i) for i in range(1, max_lag + 1)] + [Const(c) for c in constants]


def random_expr(
    rng: random.Random,
    max_depth: int,
    max_lag: int,
    op_weights: dict[str, float] | None = None,
    terminal_prob: float = 0.25,
    constants: Iterable[int] = (-3, -2, -1, 0, 1, 2, 3),
) -> Expr:
    if max_depth <= 1 or rng.random() < terminal_prob:
        return rng.choice(terminal_pool(max_lag, constants))

    ops = list(ALL_OPS)
    weights = [max(1e-6, op_weights.get(op, 1.0) if op_weights else 1.0) for op in ops]
    op = rng.choices(ops, weights=weights, k=1)[0]
    if op in UNARY_OPS:
        return make(op, random_expr(rng, max_depth - 1, max_lag, op_weights, terminal_prob, constants))
    return make(
        op,
        random_expr(rng, max_depth - 1, max_lag, op_weights, terminal_prob, constants),
        random_expr(rng, max_depth - 1, max_lag, op_weights, terminal_prob, constants),
    )


def replace_subtree(expr: Expr, target_index: int, replacement: Expr) -> Expr:
    counter = -1

    def visit(node: Expr) -> Expr:
        nonlocal counter
        counter += 1
        if counter == target_index:
            return replacement
        if not node.args:
            return node
        return Expr(node.op, tuple(visit(arg) for arg in node.args), node.value)

    return visit(expr)


def mutate(
    expr: Expr,
    rng: random.Random,
    max_depth: int,
    max_lag: int,
    op_weights: dict[str, float] | None = None,
    constants: Iterable[int] = (-3, -2, -1, 0, 1, 2, 3),
) -> Expr:
    nodes = expr.nodes()
    idx = rng.randrange(len(nodes))
    replacement = random_expr(rng, max(1, rng.randint(1, max_depth)), max_lag, op_weights, constants=constants)
    out = replace_subtree(expr, idx, replacement)
    if out.depth() > max_depth + 2:
        return random_expr(rng, max_depth, max_lag, op_weights, constants=constants)
    return out


def replace_op_mutate(
    expr: Expr,
    rng: random.Random,
    max_lag: int,
    constants: Iterable[int] = (-3, -2, -1, 0, 1, 2, 3),
) -> Expr:
    nodes = expr.nodes()
    candidates = [(idx, node) for idx, node in enumerate(nodes) if node.op in ALL_OPS or not node.args]
    if not candidates:
        return expr

    idx, node = rng.choice(candidates)
    if node.op in UNARY_OPS:
        choices = [op for op in UNARY_OPS if op != node.op]
        replacement = make(rng.choice(choices), *node.args)
    elif node.op in BINARY_OPS:
        choices = [op for op in BINARY_OPS if op != node.op]
        replacement = make(rng.choice(choices), *node.args)
    else:
        replacement = rng.choice(terminal_pool(max_lag, constants))
    return replace_subtree(expr, idx, replacement)


def shrink_mutate(expr: Expr, rng: random.Random) -> Expr:
    candidates = [(idx, node) for idx, node in enumerate(expr.nodes()) if node.args]
    if not candidates:
        return expr
    idx, node = rng.choice(candidates)
    return replace_subtree(expr, idx, rng.choice(node.args))


def insert_mutate(
    expr: Expr,
    rng: random.Random,
    max_depth: int,
    max_lag: int,
    op_weights: dict[str, float] | None = None,
    constants: Iterable[int] = (-3, -2, -1, 0, 1, 2, 3),
) -> Expr:
    nodes = expr.nodes()
    idx = rng.randrange(len(nodes))
    selected = nodes[idx]
    ops = list(ALL_OPS)
    weights = [max(1e-6, op_weights.get(op, 1.0) if op_weights else 1.0) for op in ops]
    op = rng.choices(ops, weights=weights, k=1)[0]
    if op in UNARY_OPS:
        replacement = make(op, selected)
    else:
        sibling_depth = max(1, max_depth - selected.depth())
        sibling = random_expr(rng, sibling_depth, max_lag, op_weights, constants=constants)
        args = (selected, sibling) if rng.random() < 0.5 else (sibling, selected)
        replacement = make(op, *args)
    out = replace_subtree(expr, idx, replacement)
    if out.depth() > max_depth + 2:
        return mutate(expr, rng, max_depth, max_lag, op_weights, constants)
    return out


def evolutionary_mutate(
    expr: Expr,
    rng: random.Random,
    max_depth: int,
    max_lag: int,
    op_weights: dict[str, float] | None = None,
    constants: Iterable[int] = (-3, -2, -1, 0, 1, 2, 3),
) -> Expr:
    mutation = rng.choices(
        ("subtree", "replace_op", "shrink", "insert"),
        weights=(0.45, 0.25, 0.15, 0.15),
        k=1,
    )[0]
    if mutation == "replace_op":
        out = replace_op_mutate(expr, rng, max_lag, constants)
    elif mutation == "shrink":
        out = shrink_mutate(expr, rng)
    elif mutation == "insert":
        out = insert_mutate(expr, rng, max_depth, max_lag, op_weights, constants)
    else:
        out = mutate(expr, rng, max_depth, max_lag, op_weights, constants)

    if out == expr or out.depth() > max_depth + 2:
        return mutate(expr, rng, max_depth, max_lag, op_weights, constants)
    return out


def crossover(left: Expr, right: Expr, rng: random.Random) -> Expr:
    left_idx = rng.randrange(len(left.nodes()))
    right_node = rng.choice(right.nodes())
    return replace_subtree(left, left_idx, right_node)


def seed_expressions(max_lag: int, constants: Iterable[int] = (-3, -2, -1, 0, 1, 2, 3)) -> list[Expr]:
    const_values = tuple(dict.fromkeys(int(c) for c in constants))
    seeds = [
        U(1),
        make("add", U(1), Const(1)),
        make("sub", U(1), Const(1)),
        make("add", U(1), N()),
        make("sub", U(1), N()),
        make("mul", U(1), Const(2)),
        make("add", make("mul", Const(2), U(1)), Const(1)),
        make("mul", N(), U(1)),
    ]
    if max_lag >= 2:
        seeds.extend(
            [
                make("add", U(1), U(2)),
                make("sub", make("mul", Const(2), U(1)), U(2)),
                make("add", make("sub", U(1), U(2)), U(1)),
            ]
        )
    for c in const_values:
        if c in (-1, 0, 1, 2) or abs(c) > 20:
            continue
        seeds.extend(
            [
                make("add", U(1), Const(c)),
                make("sub", U(1), Const(c)),
                make("mul", U(1), Const(c)),
            ]
        )
    return seeds


def expression_signature(expr: Expr) -> str:
    return expr.pretty()
