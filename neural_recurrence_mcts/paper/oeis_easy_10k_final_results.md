# OEIS-Easy-Top10K Prefix15-to-Target10 Results

## Setup

- Dataset: `OEIS-Easy-Top10K`
- Input: first 15 terms
- Target: next 10 terms
- Sequence count: 10,000
- Degrees: 1, 2, 3, 4
- Seed: 1
- Budget: 1000 expression evaluations per method and degree
- Time limit: 2 seconds per method and degree
- Scoring: best result over recurrence degrees for each method and sequence
- Wall-clock runtime: about 1h 6m for the original six baselines, plus about 11m 24s for the added Verifier-Guided run on a Ryzen 7 8845H laptop with parallel workers

## Main Results

| Method | Success@All10 | Exact@1 | Exact@5 | Exact@10 | Mean Target Exact | Expr Size | Mean Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| Enumerative | 0.0436 | 0.1988 | 0.1794 | 0.1741 | 0.1741 | 2.2384 | 0.0407 |
| Random | 0.0625 | 0.2238 | 0.2056 | 0.1992 | 0.1992 | 3.2712 | 0.1080 |
| Neural-Random | 0.0830 | 0.2470 | 0.2286 | 0.2227 | 0.2227 | 3.7390 | 0.1196 |
| Vanilla-MCTS | 0.0830 | 0.2527 | 0.2329 | 0.2267 | 0.2267 | 3.3762 | 0.3609 |
| Jump-MCTS | 0.0909 | 0.2583 | 0.2418 | 0.2352 | 0.2352 | 3.3496 | 0.3001 |
| Neural-Evo-MCTS | 0.1040 | 0.2707 | 0.2532 | 0.2467 | 0.2467 | 3.5769 | 0.3185 |
| Verifier-Guided | **0.3791** | **0.5263** | **0.5035** | **0.4957** | **0.4957** | 5.3367 | 0.4062 |

## Relative Improvements

Compared with Neural-Evo-MCTS, Verifier-Guided improves:

- Success@All10 by 0.2751 absolute, or about 264.5% relative.
- Exact@10 by 0.2490 absolute, or about 100.9% relative.

Compared with Jump-MCTS, Verifier-Guided improves:

- Success@All10 by 0.2882 absolute, or about 317.1% relative.
- Exact@10 by 0.2605 absolute, or about 110.7% relative.

Compared with Vanilla-MCTS, Verifier-Guided improves:

- Success@All10 by 0.2961 absolute, or about 356.7% relative.
- Exact@10 by 0.2690 absolute, or about 118.7% relative.

Compared with Random search, Verifier-Guided improves:

- Success@All10 by 0.3166 absolute, or about 506.6% relative.
- Exact@10 by 0.2965 absolute, or about 148.8% relative.

## Interpretation

The final OEIS-Easy-Top10K experiment supports the stronger claim that verifier-guided candidate generation substantially improves fixed-budget extrapolation over neural/evolutionary search alone. The deterministic candidate layer handles polynomial, periodic, and linear-recurrence families that are common in OEIS, while Neural-Evo-MCTS remains available as a fallback for cases not solved by the verifier-backed candidates.

The overall Success@All10 remains low because OEIS-Easy-Top10K contains many sequences outside the bounded DSL, including primes, partition numbers, combinatorial counting sequences, and higher-order recurrences. This should be framed as a realistic broad OEIS benchmark rather than a curated easy-only formula benchmark.
