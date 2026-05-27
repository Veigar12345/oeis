# Neural-Guided Evolutionary Monte Carlo Tree Search for Recurrence Program Synthesis of Integer Sequences

## Abstract

Integer sequence extrapolation requires models to infer compact generative rules from finite observations. Existing neural symbolic regression methods can learn recurrence relations, but they often require large-scale synthetic training, while program-synthesis systems may spend substantial search effort in a sparse combinatorial space. This paper proposes a neural-guided evolutionary Monte Carlo tree search framework for recurrence program synthesis. The method searches over an integer-safe DSL for expressions of the form \(u_n=f(n,u_{n-1},...,u_{n-d})\), combines extreme-bandit allocation with mutation and crossover jumps, and uses a lightweight policy network trained on synthetic recurrence tasks to bias operator selection. Experiments on curated and synthetic integer sequence benchmarks compare the proposed method with random search, enumerative DSL search, vanilla MCTS, and non-neural evolutionary MCTS. Results are reported using extrapolation accuracy, success rate, expression size, and time-to-solution.

## 1. Introduction

Integer sequences provide a compact representation of discrete abstractions in mathematics, algorithms, and scientific modeling. The central challenge is not merely to fit observed terms, but to infer a program or recurrence that generalizes to unseen indices. This makes the problem different from ordinary curve fitting and closer to symbolic program synthesis.

This work studies recurrence program synthesis:

\[
u_n=f(n,u_{n-1},u_{n-2},...,u_{n-d})
\]

given only a finite prefix of a sequence. The objective is to recover a compact and executable expression that predicts future terms.

### Contributions

1. We formulate integer sequence extrapolation as recurrence program synthesis over an integer-safe DSL.
2. We propose neural-guided evolutionary MCTS, combining policy-biased expression generation, extreme-bandit node selection, and mutation/crossover state jumps.
3. We introduce an extrapolation-oriented objective that balances prefix fit, numerical stability, and expression complexity.
4. We provide reproducible experiments comparing the proposed method against random search, enumerative search, vanilla MCTS, and non-neural jump MCTS.

## 2. Related Work

### Deep Symbolic Regression for Recurrent Sequences

Transformer-based recurrence inference demonstrates that neural models can learn sequence rules from synthetic data. Its limitation for this paper's target setting is the high cost of large-scale model training.

### Program Synthesis for Integer Sequences

DSL-based synthesis can produce interpretable programs for OEIS sequences, but search guidance is crucial because the program space is sparse and highly combinatorial.

### Integer Sequence Benchmarks

FACT frames integer sequences as a benchmark for finitary abstraction comprehension. Its emphasis on interpolation and extrapolation motivates our evaluation protocol.

### MCTS for Symbolic Regression

Recent MCTS approaches improve symbolic regression with better allocation strategies and state-jumping operations. We adapt this idea to recurrence program synthesis rather than ordinary \(y=f(x)\) fitting.

## 3. Method

### 3.1 Recurrence DSL

The search space contains constants, index variable \(n\), lag variables \(u_{n-1},...,u_{n-d}\), and integer-safe operators:

\[
\{+,-,\times,\operatorname{div},\operatorname{mod},\operatorname{abs},-\}
\]

Invalid operations such as division by zero are rejected during evaluation.

### 3.2 Objective

For a candidate expression \(e\), the search reward is

\[
R(e)=0.65 A_{\text{prefix}}(e)+0.35 M_{\text{prefix}}(e)-\lambda |e|
\]

where \(A_{\text{prefix}}\) is exact prefix accuracy after the initial recurrence terms, \(M_{\text{prefix}}\) is a scaled inverse MAE score, and \(|e|\) is expression size.

Final reporting uses held-out extrapolation accuracy:

\[
A_{\text{target}}=\frac{1}{T}\sum_{i=1}^{T}\mathbb{1}[\hat u_{p+i}=u_{p+i}]
\]

### 3.3 Neural Policy

A small policy network maps sequence-level features, such as growth, first differences, second differences, sign changes, and parity balance, to operator probabilities. The policy is trained on synthetic recurrence tasks using the root operator of the generating expression as supervision. These probabilities bias expression construction and mutation.

### 3.4 Evolutionary MCTS

Each MCTS node stores a complete recurrence expression. Expansion proposes neighboring expressions by subtree mutation, crossover with archived high-reward candidates, seeded recurrence templates, or policy-guided random generation.

Node selection uses an extreme-bandit variant:

\[
\operatorname{score}(v)=\max R(v)+c\sqrt{\frac{\log N(parent(v))}{N(v)}}
\]

This is aligned with the goal of finding a single best expression rather than minimizing average regret.

## 4. Experiments

### Datasets

1. Curated recurrence tasks: arithmetic, Fibonacci, Lucas, factorial, modular growth, second-order linear recurrences.
2. Synthetic recurrence tasks generated from the same DSL with bounded depth and controlled value ranges.
3. Planned extension: OEIS/FACT subsets after preprocessing sequence length, integer range, and license constraints.

### Baselines

- Random search
- Neural-guided random search
- Enumerative DSL search
- Vanilla MCTS
- Jump MCTS without neural policy
- Proposed neural-guided evolutionary MCTS

### Metrics

- Success@All: fraction of tasks with all held-out target terms predicted exactly
- Mean target exact accuracy
- Mean prefix exact accuracy
- Mean expression size
- Mean runtime

### OEIS-Easy-Top10K Result

Using 10,000 top-scored OEIS entries with keyword `easy`, fixed seed 1, 15 prefix terms, 10 target terms, recurrence degrees 1-4, and 1000 expression evaluations per method and degree, Neural-Evo-MCTS obtained the best aggregate performance:

| Method | Success@All10 | Exact@1 | Exact@5 | Exact@10 | Expression Size |
|---|---:|---:|---:|---:|---:|
| Enumerative | 0.0436 | 0.1988 | 0.1794 | 0.1741 | 2.2384 |
| Random | 0.0625 | 0.2238 | 0.2056 | 0.1992 | 3.2712 |
| Neural-Random | 0.0830 | 0.2470 | 0.2286 | 0.2227 | 3.7390 |
| Vanilla-MCTS | 0.0830 | 0.2527 | 0.2329 | 0.2267 | 3.3762 |
| Jump-MCTS | 0.0909 | 0.2583 | 0.2418 | 0.2352 | 3.3496 |
| Neural-Evo-MCTS | 0.1040 | 0.2707 | 0.2532 | 0.2467 | 3.5769 |
| Verifier-Guided | 0.3791 | 0.5263 | 0.5035 | 0.4957 | 5.3367 |

Verifier-Guided improves Success@All10 by about 264.5% relative to Neural-Evo-MCTS, 317.1% relative to Jump-MCTS, and 769.5% relative to enumerative search.

## 5. Expected Claims

The claim should be deliberately scoped:

> Under fixed search budgets, neural-guided evolutionary MCTS improves extrapolation success and/or time-to-solution over unguided random search, vanilla MCTS, and pure enumeration on recurrence program synthesis tasks.

Avoid claiming general superiority over all symbolic regression methods until OEIS/FACT experiments are complete.

## 6. Submission Plan

The work should be positioned as an interpretable AI / computational intelligence paper, not as a top-tier machine learning paper. The strongest SCI-fourth-quartile angle is a reproducible hybrid search method with clear ablations and modest but defensible empirical gains.
