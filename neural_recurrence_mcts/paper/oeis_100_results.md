# OEIS-100 Multi-Seed Results

## Setup

- Data file: `../oeis.parquet`
- Task source: top-scored OEIS entries with keyword `easy`, excluding keyword `hard`
- Number of OEIS tasks: 100
- Prefix length: 12
- Target length: 8
- Recurrence degree: 2
- Search budget: 1000 expression evaluations per method per task
- Time limit: 2 seconds per method per task
- Random seeds: 1, 2, 3, 4, 5
- Total method-task evaluations: 3000

Command:

```powershell
python scripts/run_multi_seed.py --seeds 1,2,3,4,5 --no-curated --synthetic 0 --oeis-parquet ..\oeis.parquet --oeis-count 100 --budget 1000 --time-limit 2.0 --out-dir results\oeis_100_multiseed
```

## Aggregate Results

| Method | Runs | Tasks | Success@All Mean | Success@All Std | Target Exact Mean | Expr Size Mean |
|---|---:|---:|---:|---:|---:|---:|
| Enumerative | 5 | 500 | 0.120 | 0.000 | 0.221 | 2.45 |
| Jump-MCTS | 5 | 500 | 0.202 | 0.015 | 0.297 | 3.75 |
| Neural-Evo-MCTS | 5 | 500 | 0.226 | 0.029 | 0.330 | 3.78 |
| Neural-Random | 5 | 500 | 0.144 | 0.029 | 0.243 | 3.58 |
| Random | 5 | 500 | 0.138 | 0.008 | 0.238 | 3.44 |
| Vanilla-MCTS | 5 | 500 | 0.162 | 0.015 | 0.262 | 3.61 |

## Observations

Neural-Evo-MCTS achieved the best aggregate performance:

- 22.6% full extrapolation success on OEIS-100.
- 0.32975 mean held-out target exact accuracy.
- 39.5% relative success improvement over Vanilla-MCTS.
- 88.3% relative success improvement over enumerative search.
- 0.06775 absolute target-exact gain over Vanilla-MCTS.

The method improves over Jump-MCTS, but the margin is moderate. This suggests that evolutionary state jumps are already a strong component, while neural operator priors add a smaller but measurable advantage.

## Solved Sequence Types

Neural-Evo-MCTS consistently solved sequence families that fit the current DSL:

- Fibonacci and Lucas recurrences
- Powers of two and shifted powers
- Linear sequences such as odd numbers and `3*n+1`
- Polygonal and polynomial sequences
- Pell/Jacobsthal-style second-order recurrences
- Simple modular periodic sequences

Examples solved across all five seeds include:

- A000045 Fibonacci numbers
- A000032 Lucas numbers
- A000079 powers of 2
- A000217 triangular numbers
- A000225 `2^n - 1`
- A005408 odd numbers
- A016777 `3*n + 1`

## Failure Modes

There were 31 OEIS tasks for which all methods obtained zero held-out exact accuracy. These include:

- Prime numbers
- Partition numbers
- Tree-counting sequences
- High-order recurrences such as Tribonacci and Tetranacci under a degree-2 setting
- Sequences requiring operators outside the current DSL

This is not only a weakness but also a useful boundary for the paper: the current method is not a universal OEIS solver. It is a recurrence program synthesizer over a bounded integer DSL.

## Paper Claim Supported by This Run

The current OEIS experiment supports the following scoped claim:

> Under a fixed expression-evaluation budget on an OEIS subset, neural-guided evolutionary MCTS improves held-out extrapolation accuracy over random search, enumerative search, vanilla MCTS, and non-neural jump MCTS for bounded integer recurrence synthesis.

The claim should remain scoped to bounded DSL recurrence synthesis until additional baselines and larger OEIS/FACT subsets are evaluated.
