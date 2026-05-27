# OEIS-Easy Top100 Prefix15-to-Target10 Pilot

## Setup

- OEIS parquet: `../oeis.parquet`
- Count: 100
- Prefix length: 15
- Target length: 10
- Degrees: 1, 2, 3, 4
- Seed: 1
- Budget: 300 expression evaluations per method, per degree
- Time limit: 1 second
- Scoring: best result over degrees for each method and sequence

Command:

```powershell
python scripts/run_oeis_benchmark.py --oeis-parquet ..\oeis.parquet --count 100 --prefix-len 15 --target-len 10 --degrees 1,2,3,4 --seeds 1 --budget 300 --time-limit 1.0 --out-dir results\oeis_easy_top100_p15_t10_pilot
```

## Pilot Results

| Method | N | Success@All10 | Exact@1 | Exact@5 | Exact@10 | Mean Target Exact | Expr Size |
|---|---:|---:|---:|---:|---:|---:|---:|
| Enumerative | 100 | 0.150 | 0.290 | 0.266 | 0.267 | 0.267 | 2.39 |
| Jump-MCTS | 100 | 0.170 | 0.300 | 0.284 | 0.283 | 0.283 | 2.85 |
| Neural-Evo-MCTS | 100 | 0.180 | 0.350 | 0.312 | 0.312 | 0.312 | 3.31 |
| Neural-Random | 100 | 0.180 | 0.340 | 0.298 | 0.295 | 0.295 | 3.70 |
| Random | 100 | 0.140 | 0.270 | 0.250 | 0.249 | 0.249 | 2.95 |
| Vanilla-MCTS | 100 | 0.150 | 0.260 | 0.258 | 0.263 | 0.263 | 3.35 |

## Interpretation

This pilot confirms that the Prefix15-to-Target10 protocol works with multi-degree best scoring. Neural-Evo-MCTS gives the best Exact@1, Exact@5, Exact@10, and mean target exact accuracy, while tying Neural-Random on Success@All10. The full claim should wait for OEIS-Easy-10K and multi-seed runs.
