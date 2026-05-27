# Experiment Checklist for SCI Submission

- Run `OEIS-Easy-Top10K Prefix15-to-Target10` using `scripts/run_oeis_benchmark.py` with fixed `seed=1`.
- Add OEIS/FACT evaluation subset with documented preprocessing. The project now supports OEIS parquet loading via `--oeis-parquet`.
- Compare against strong external methods where feasible, such as PySR, MCTS-4-SR, or a recurrence Transformer baseline.
- Report Exact@1, Exact@5, Exact@10, Success@All10, expression size, and runtime.
- Add qualitative examples:
  - exact recovered recurrence
  - different but equivalent recurrence
  - prefix-overfitting failure
  - arithmetic invalidity failure
- Include benchmark construction details and all hyperparameters in the paper or appendix.
