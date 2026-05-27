from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import math
import random
import time

from .expr import Expr, ALL_OPS, BINARY_OPS, UNARY_OPS, Const, N, Periodic, U, crossover, expression_signature, make
from .expr import evolutionary_mutate, random_expr, seed_expressions, terminal_pool
from .metrics import EvalResult, evaluate_expression, search_reward
from .policy import PolicyNetwork


@dataclass(frozen=True)
class SearchConfig:
    max_depth: int = 5
    max_lag: int = 2
    budget: int = 700
    time_limit: float = 2.0
    seed: int = 0
    complexity_weight: float = 0.015
    index_start: int = 0
    ucb_c: float = 1.25
    ucb_gamma: float = 0.5
    node_queue_size: int = 32
    local_jump_rate: float = 0.25
    seed_jump_rate: float = 0.15
    random_expr_rate: float = 0.25
    template_seeds: bool = True
    template_seed_limit: int = 64
    dynamic_constants: bool = True
    max_dynamic_constant_abs: int = 100
    max_template_degree: int = 6
    max_linear_template_order: int = 6
    template_seed_time_limit: float = 0.05
    evolutionary_ops: bool = True


@dataclass
class SearchResult:
    method: str
    best_expr: Expr
    reward: float
    evaluations: int
    elapsed: float
    eval_result: EvalResult


def _score_with_config(expr: Expr, prefix: tuple[int, ...], degree: int, config: SearchConfig) -> float:
    return search_reward(expr, prefix, degree, config.complexity_weight, config.index_start)


def _unique_exprs(exprs: list[Expr], limit: int | None = None) -> list[Expr]:
    seen: set[str] = set()
    out: list[Expr] = []
    for expr in exprs:
        sig = expression_signature(expr)
        if sig in seen:
            continue
        seen.add(sig)
        out.append(expr)
        if limit is not None and len(out) >= limit:
            break
    return out


def _small_constants_from_prefix(prefix: tuple[int, ...], max_abs: int) -> tuple[int, ...]:
    constants = set(range(-20, 21))
    values = [int(x) for x in prefix]
    for value in values:
        if abs(value) <= max_abs:
            constants.add(value)
    levels = [values]
    for _ in range(3):
        prev = levels[-1]
        if len(prev) <= 1:
            break
        diff = [prev[i + 1] - prev[i] for i in range(len(prev) - 1)]
        levels.append(diff)
        for value in diff:
            if abs(value) <= max_abs:
                constants.add(value)
    for a, b in zip(values[1:], values[:-1]):
        if b and a % b == 0 and abs(a // b) <= max_abs:
            constants.add(a // b)
    constants.update({25, 50, 100})
    return tuple(sorted(c for c in constants if abs(c) <= max_abs))


def _mul_const(coeff: int, expr: Expr) -> Expr:
    if coeff == 0:
        return Const(0)
    if coeff == 1:
        return expr
    if coeff == -1:
        return make("neg", expr)
    return make("mul", Const(coeff), expr)


def _add_terms(terms: list[Expr]) -> Expr:
    if not terms:
        return Const(0)
    expr = terms[0]
    for term in terms[1:]:
        expr = make("add", expr, term)
    return expr


def _n_minus(offset: int) -> Expr:
    if offset == 0:
        return N()
    return make("sub", N(), Const(offset))


def _comb_expr(m: Expr, k: int) -> Expr:
    if k == 0:
        return Const(1)
    terms = [m]
    for i in range(1, k):
        terms.append(make("sub", m, Const(i)))
    product = terms[0]
    for term in terms[1:]:
        product = make("mul", product, term)
    denom = math.factorial(k)
    if denom == 1:
        return product
    return make("div", product, Const(denom))


def _expr_fits_prefix(expr: Expr, prefix: tuple[int, ...], degree: int, index_start: int) -> bool:
    result = evaluate_expression(expr, prefix, (), degree, index_start=index_start)
    return result.stable and result.train_exact >= 1.0


def _periodic_template_exprs(
    prefix: tuple[int, ...],
    index_start: int,
    max_period: int = 12,
) -> list[Expr]:
    exprs: list[Expr] = []
    for period in range(1, min(max_period, len(prefix) // 2) + 1):
        if all(prefix[i] == prefix[i - period] for i in range(period, len(prefix))):
            exprs.append(Periodic(prefix[:period], index_start))
            break
    return exprs


def _finite_difference_template_exprs(
    prefix: tuple[int, ...],
    index_start: int,
    max_degree: int,
) -> list[Expr]:
    levels = [list(prefix)]
    while len(levels[-1]) > 1 and len(levels) <= max_degree + 1:
        prev = levels[-1]
        levels.append([prev[i + 1] - prev[i] for i in range(len(prev) - 1)])

    exprs: list[Expr] = []
    for degree, values in enumerate(levels[: max_degree + 1]):
        if len(values) < 2 or len(set(values)) != 1:
            continue
        coeffs = [levels[k][0] for k in range(degree + 1)]
        m = _n_minus(index_start)
        terms = [_mul_const(int(coeff), _comb_expr(m, k)) for k, coeff in enumerate(coeffs) if coeff]
        exprs.append(_add_terms(terms))
        break
    return exprs


def _lcm(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return abs(a * b) // math.gcd(a, b)


def _fraction_linear_expr(coeffs: list[Fraction], bias: Fraction | None = None) -> Expr:
    items = list(coeffs)
    if bias is not None:
        items.append(bias)
    denominator = 1
    for item in items:
        denominator = _lcm(denominator, item.denominator)

    terms: list[Expr] = []
    for i, coeff in enumerate(coeffs, start=1):
        scaled = coeff.numerator * (denominator // coeff.denominator)
        if scaled:
            terms.append(_mul_const(scaled, U(i)))
    if bias is not None:
        scaled_bias = bias.numerator * (denominator // bias.denominator)
        if scaled_bias:
            terms.append(Const(scaled_bias))

    numerator = _add_terms(terms)
    if denominator == 1:
        return numerator
    return make("div", numerator, Const(denominator))


def _solve_fraction_system(matrix: list[list[Fraction]], rhs: list[Fraction]) -> list[Fraction] | None:
    n = len(rhs)
    if n == 0 or any(len(row) != n for row in matrix):
        return None
    aug = [list(row) + [value] for row, value in zip(matrix, rhs)]
    for col in range(n):
        pivot = None
        for row in range(col, n):
            if aug[row][col] != 0:
                pivot = row
                break
        if pivot is None:
            return None
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        pivot_value = aug[col][col]
        aug[col] = [item / pivot_value for item in aug[col]]
        for row in range(n):
            if row == col or aug[row][col] == 0:
                continue
            factor = aug[row][col]
            aug[row] = [item - factor * base for item, base in zip(aug[row], aug[col])]
    return [aug[row][-1] for row in range(n)]


def _linear_solution_from_prefix(
    prefix: tuple[int, ...],
    order: int,
    include_bias: bool,
) -> tuple[list[Fraction], Fraction | None] | None:
    unknowns = order + int(include_bias)
    if len(prefix) - order < unknowns:
        return None
    matrix: list[list[Fraction]] = []
    rhs: list[Fraction] = []
    for i in range(order, order + unknowns):
        row = [Fraction(prefix[i - j - 1]) for j in range(order)]
        if include_bias:
            row.append(Fraction(1))
        matrix.append(row)
        rhs.append(Fraction(prefix[i]))
    solution = _solve_fraction_system(matrix, rhs)
    if solution is None:
        return None
    coeffs = solution[:order]
    bias = solution[-1] if include_bias else None
    return coeffs, bias


def _linear_recurrence_template_exprs(
    prefix: tuple[int, ...],
    max_order: int,
    index_start: int,
    deadline: float | None = None,
    max_num_abs: int = 200,
    max_denominator: int = 20,
    max_bias_abs: int = 1000,
) -> list[Expr]:
    exprs: list[Expr] = []
    for include_bias in (False, True):
        for order in range(1, min(max_order, len(prefix) // 2) + 1):
            if deadline is not None and time.perf_counter() >= deadline:
                return exprs
            solution = _linear_solution_from_prefix(prefix, order, include_bias)
            if solution is None:
                continue
            coeff_fracs, bias_frac = solution
            if any(abs(frac.numerator) > max_num_abs or frac.denominator > max_denominator for frac in coeff_fracs):
                continue
            if bias_frac is not None and (
                abs(bias_frac.numerator) > max_bias_abs or bias_frac.denominator > max_denominator
            ):
                continue
            expr = _fraction_linear_expr(coeff_fracs, bias_frac)
            if _expr_fits_prefix(expr, prefix, max(order, 1), index_start):
                exprs.append(expr)
                return exprs
    return exprs


def _mcts_seed_expressions(
    prefix: tuple[int, ...],
    degree: int,
    config: SearchConfig,
    constants: tuple[int, ...],
    extra_seeds: list[Expr] | None = None,
) -> list[Expr]:
    deadline = None
    if config.template_seed_time_limit > 0:
        deadline = time.perf_counter() + config.template_seed_time_limit
    seeds = list(extra_seeds or [])
    seeds.extend(seed_expressions(degree))
    if config.template_seeds:
        seeds.extend(_periodic_template_exprs(prefix, config.index_start))
        if deadline is None or time.perf_counter() < deadline:
            linear_order = min(degree, config.max_linear_template_order)
            seeds.extend(_linear_recurrence_template_exprs(prefix, linear_order, config.index_start, deadline))
        if deadline is None or time.perf_counter() < deadline:
            seeds.extend(_finite_difference_template_exprs(prefix, config.index_start, config.max_template_degree))
    seeds.extend(seed_expressions(degree, constants))
    return _unique_exprs(seeds, config.template_seed_limit)


def mcts_template_candidates(prefix: tuple[int, ...], degree: int, config: SearchConfig) -> list[Expr]:
    constants = (
        _small_constants_from_prefix(prefix, config.max_dynamic_constant_abs)
        if config.dynamic_constants
        else (-3, -2, -1, 0, 1, 2, 3)
    )
    return _mcts_seed_expressions(prefix, degree, config, constants)


def _better(
    candidate: tuple[float, Expr],
    incumbent: tuple[float, Expr] | None,
) -> tuple[float, Expr]:
    if incumbent is None:
        return candidate
    if candidate[0] > incumbent[0]:
        return candidate
    if candidate[0] == incumbent[0] and candidate[1].size() < incumbent[1].size():
        return candidate
    return incumbent


def finish_result(
    method: str,
    best: tuple[float, Expr],
    prefix: tuple[int, ...],
    target: tuple[int, ...],
    degree: int,
    evaluations: int,
    start: float,
    index_start: int,
) -> SearchResult:
    reward, expr = best
    return SearchResult(
        method=method,
        best_expr=expr,
        reward=reward,
        evaluations=evaluations,
        elapsed=time.perf_counter() - start,
        eval_result=evaluate_expression(expr, prefix, target, degree, index_start=index_start),
    )


def random_search(
    prefix: tuple[int, ...],
    target: tuple[int, ...],
    degree: int,
    config: SearchConfig,
    op_weights: dict[str, float] | None = None,
    method: str = "Random",
) -> SearchResult:
    rng = random.Random(config.seed)
    start = time.perf_counter()
    best: tuple[float, Expr] | None = None
    evaluations = 0

    candidates = seed_expressions(degree)
    while evaluations < config.budget and time.perf_counter() - start < config.time_limit:
        if candidates:
            expr = candidates.pop(0)
        else:
            expr = random_expr(rng, config.max_depth, degree, op_weights)
        reward = _score_with_config(expr, prefix, degree, config)
        evaluations += 1
        best = _better((reward, expr), best)
        if best[0] > 0.98:
            break
    assert best is not None
    return finish_result(method, best, prefix, target, degree, evaluations, start, config.index_start)


def enumerate_expressions(max_depth: int, max_lag: int, cap: int) -> list[Expr]:
    levels: list[list[Expr]] = [terminal_pool(max_lag)]
    seen = {expression_signature(expr) for expr in levels[0]}
    out = list(levels[0])
    for depth in range(2, max_depth + 1):
        current: list[Expr] = []
        smaller = [expr for level in levels for expr in level]
        for op in UNARY_OPS:
            for a in smaller:
                expr = make(op, a)
                sig = expression_signature(expr)
                if sig not in seen:
                    seen.add(sig)
                    current.append(expr)
        for op in BINARY_OPS:
            for a in smaller:
                for b in smaller:
                    expr = make(op, a, b)
                    sig = expression_signature(expr)
                    if sig not in seen:
                        seen.add(sig)
                        current.append(expr)
                    if len(current) + len(out) >= cap:
                        break
                if len(current) + len(out) >= cap:
                    break
            if len(current) + len(out) >= cap:
                break
        levels.append(current)
        out.extend(current)
        if len(out) >= cap:
            break
    return out[:cap]


def enumerative_search(
    prefix: tuple[int, ...],
    target: tuple[int, ...],
    degree: int,
    config: SearchConfig,
) -> SearchResult:
    start = time.perf_counter()
    best: tuple[float, Expr] | None = None
    evaluations = 0
    for expr in enumerate_expressions(config.max_depth, degree, config.budget):
        if time.perf_counter() - start >= config.time_limit:
            break
        reward = _score_with_config(expr, prefix, degree, config)
        evaluations += 1
        best = _better((reward, expr), best)
        if best[0] > 0.98:
            break
    assert best is not None
    return finish_result("Enumerative", best, prefix, target, degree, evaluations, start, config.index_start)


@dataclass
class MCTSNode:
    expr: Expr
    parent: "MCTSNode | None" = None
    visits: int = 0
    total_reward: float = 0.0
    max_reward: float = -1e9
    children: list["MCTSNode"] = field(default_factory=list)
    top_candidates: list[tuple[float, Expr]] = field(default_factory=list)

    def mean_reward(self) -> float:
        if self.visits == 0:
            return 0.0
        return self.total_reward / self.visits

    def remember_candidate(self, reward: float, expr: Expr, limit: int) -> None:
        sig = expression_signature(expr)
        if any(expression_signature(existing) == sig for _, existing in self.top_candidates):
            return
        self.top_candidates.append((reward, expr))
        self.top_candidates.sort(key=lambda item: (item[0], -item[1].size()), reverse=True)
        del self.top_candidates[max(1, limit) :]


class EvolutionaryMCTS:
    def __init__(
        self,
        prefix: tuple[int, ...],
        target: tuple[int, ...],
        degree: int,
        config: SearchConfig,
        policy: PolicyNetwork | None = None,
        extreme: bool = False,
        jumps: bool = False,
        method: str = "MCTS",
        extra_seeds: list[Expr] | None = None,
    ) -> None:
        self.prefix = prefix
        self.target = target
        self.degree = degree
        self.config = config
        self.policy = policy
        self.extreme = extreme
        self.jumps = jumps
        self.method = method
        self.rng = random.Random(config.seed)
        self.op_weights = policy.probabilities(prefix) if policy else None
        self.constants = (
            _small_constants_from_prefix(prefix, config.max_dynamic_constant_abs)
            if config.dynamic_constants
            else (-3, -2, -1, 0, 1, 2, 3)
        )
        self.seed_pool = _mcts_seed_expressions(prefix, degree, config, self.constants, extra_seeds)
        self.archive: list[tuple[float, Expr]] = []
        self.seen: set[str] = set()
        self.reward_cache: dict[str, float] = {}

    def _initial_expr(self) -> Expr:
        return self.rng.choice(self.seed_pool)

    def _node_score(self, node: MCTSNode, parent_visits: int) -> float:
        if node.visits == 0:
            return float("inf")
        exploit = node.max_reward if self.extreme else node.mean_reward()
        explore_base = self.config.ucb_c * math.log(parent_visits + 1) / node.visits
        explore = max(0.0, explore_base) ** self.config.ucb_gamma
        return exploit + explore

    def _select(self, root: MCTSNode) -> MCTSNode:
        node = root
        while node.children:
            node = max(node.children, key=lambda child: self._node_score(child, max(1, node.visits)))
            if self.rng.random() < 0.25:
                break
        return node

    def _local_pool(self, node: MCTSNode) -> list[tuple[float, Expr]]:
        if node.top_candidates:
            return node.top_candidates
        return self.archive

    def _propose(self, node: MCTSNode) -> Expr:
        base = node.expr
        if self.jumps and self.config.evolutionary_ops and self.rng.random() < self.config.local_jump_rate:
            pool = self._local_pool(node)
            if pool:
                _, other = self.rng.choice(pool[: min(12, len(pool))])
                child = crossover(base, other, self.rng)
                if child.depth() <= self.config.max_depth + 2:
                    return child
        if self.jumps and self.rng.random() < self.config.seed_jump_rate:
            return self.rng.choice(self.seed_pool)
        if self.rng.random() < self.config.random_expr_rate:
            return random_expr(self.rng, self.config.max_depth, self.degree, self.op_weights, constants=self.constants)
        if self.jumps and self.config.evolutionary_ops and self.archive and self.rng.random() < 0.15:
            _, other = self.rng.choice(self.archive[: min(12, len(self.archive))])
            child = crossover(base, other, self.rng)
            if child.depth() <= self.config.max_depth + 2:
                return child
        if not self.config.evolutionary_ops:
            return random_expr(self.rng, self.config.max_depth, self.degree, self.op_weights, constants=self.constants)
        return evolutionary_mutate(base, self.rng, self.config.max_depth, self.degree, self.op_weights, self.constants)

    def _evaluate(self, expr: Expr) -> float:
        sig = expression_signature(expr)
        cached = self.reward_cache.get(sig)
        if cached is not None:
            return cached
        reward = _score_with_config(expr, self.prefix, self.degree, self.config)
        self.reward_cache[sig] = reward
        return reward

    def _backprop(self, node: MCTSNode, reward: float, expr: Expr) -> None:
        while node is not None:
            node.visits += 1
            node.total_reward += reward
            node.max_reward = max(node.max_reward, reward)
            node.remember_candidate(reward, expr, self.config.node_queue_size)
            node = node.parent

    def run(self) -> SearchResult:
        start = time.perf_counter()
        root = MCTSNode(self._initial_expr())
        root_reward = self._evaluate(root.expr)
        best: tuple[float, Expr] = (root_reward, root.expr)
        self.archive.append(best)
        self.seen.add(expression_signature(root.expr))
        self._backprop(root, root_reward, root.expr)
        evaluations = 1

        for seed in self.seed_pool:
            if evaluations >= self.config.budget or time.perf_counter() - start >= self.config.time_limit:
                break
            sig = expression_signature(seed)
            if sig in self.seen:
                continue
            self.seen.add(sig)
            reward = self._evaluate(seed)
            child = MCTSNode(seed, root)
            root.children.append(child)
            self._backprop(child, reward, seed)
            best = _better((reward, seed), best)
            self.archive.append((reward, seed))
            evaluations += 1

        while evaluations < self.config.budget and time.perf_counter() - start < self.config.time_limit:
            leaf = self._select(root)
            expr = None
            sig = ""
            for _ in range(16):
                candidate = self._propose(leaf)
                candidate_sig = expression_signature(candidate)
                if candidate_sig not in self.seen:
                    expr = candidate
                    sig = candidate_sig
                    break
            if expr is None:
                continue
            self.seen.add(sig)
            reward = self._evaluate(expr)
            child = MCTSNode(expr, leaf)
            leaf.children.append(child)
            self._backprop(child, reward, expr)
            best = _better((reward, expr), best)
            self.archive.append((reward, expr))
            self.archive.sort(key=lambda item: (item[0], -item[1].size()), reverse=True)
            self.archive = self.archive[:64]
            evaluations += 1
            if best[0] > 0.98:
                break

        return finish_result(
            self.method,
            best,
            self.prefix,
            self.target,
            self.degree,
            evaluations,
            start,
            self.config.index_start,
        )


def vanilla_mcts(prefix: tuple[int, ...], target: tuple[int, ...], degree: int, config: SearchConfig) -> SearchResult:
    return EvolutionaryMCTS(prefix, target, degree, config, method="Vanilla-MCTS").run()


def jump_mcts(prefix: tuple[int, ...], target: tuple[int, ...], degree: int, config: SearchConfig) -> SearchResult:
    return EvolutionaryMCTS(prefix, target, degree, config, extreme=True, jumps=True, method="Jump-MCTS").run()


def mcts_search(
    prefix: tuple[int, ...],
    target: tuple[int, ...],
    degree: int,
    config: SearchConfig,
    policy: PolicyNetwork,
    method: str = "MCTS",
    extra_seeds: list[Expr] | None = None,
) -> SearchResult:
    return EvolutionaryMCTS(
        prefix,
        target,
        degree,
        config,
        policy=policy,
        extreme=True,
        jumps=True,
        method=method,
        extra_seeds=extra_seeds,
    ).run()


def neural_evolutionary_mcts(
    prefix: tuple[int, ...],
    target: tuple[int, ...],
    degree: int,
    config: SearchConfig,
    policy: PolicyNetwork,
) -> SearchResult:
    return EvolutionaryMCTS(
        prefix,
        target,
        degree,
        config,
        policy=policy,
        extreme=True,
        jumps=True,
        method="Neural-Evo-MCTS",
    ).run()
