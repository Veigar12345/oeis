# OEIS-Easy-10K Prefix15-to-Target10 Protocol

## Benchmark Definition

The proposed main benchmark is:

> Given the first 15 terms of an OEIS sequence, infer a formula or recurrence program and use it to predict the following 10 terms.

The primary score is:

\[
\mathrm{Success@All10} = \frac{1}{N}\sum_i \mathbf{1}[\hat{x}_{i,16:25}=x_{i,16:25}]
\]

Auxiliary scores:

- Exact@1
- Exact@5
- Exact@10
- Mean target exact accuracy
- Expression size
- Runtime

## Dataset Construction

From `oeis.parquet`:

- keep sequences whose keywords include `easy`
- exclude sequences whose keywords include `hard`
- require at least 25 integer terms
- require the first 25 terms to have absolute value at most 10^7
- take 10,000 sequences
- default ordering: OEIS sequence id ascending
- optional robustness setting: fixed-seed random ordering

The default benchmark name is:

```text
OEIS-Easy-First10K Prefix15-to-Target10
```

## Multi-Degree Evaluation

For recurrence-based methods, run degrees:

```text
d = 1, 2, 3, 4
```

Each method is scored by its best result over the degree choices for each sequence. The script also saves all per-degree results for transparency.

## Random Seed

The main paper table uses one fixed random seed:

```text
seed = 1
```

This keeps the benchmark affordable and matches many applied algorithm papers where a fixed test split and fixed random seed are used for the main comparison.

## Main Command

```powershell
python scripts/run_oeis_benchmark.py --oeis-parquet ..\oeis.parquet --count 10000 --prefix-len 15 --target-len 10 --degrees 1,2,3,4 --seeds 1 --budget 1000 --time-limit 2.0 --order sequence_id --out-dir results\oeis_easy_first10k_p15_t10
```

## Runtime Note

The current implementation is CPU-oriented. GPU rental is useful for Transformer baselines or larger neural policies, but the MCTS and enumerative baselines mainly benefit from more CPU cores and higher single-core speed.

To reduce cost for initial screening, run:

```powershell
python scripts/run_oeis_benchmark.py --oeis-parquet ..\oeis.parquet --count 1000 --prefix-len 15 --target-len 10 --degrees 1,2,3,4 --seeds 1 --budget 500 --time-limit 1.0 --order sequence_id --out-dir results\oeis_easy_first1k_screen
```
