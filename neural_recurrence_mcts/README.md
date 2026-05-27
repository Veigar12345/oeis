# Neural-Guided Evolutionary MCTS for Recurrence Program Synthesis

This repository contains an original experimental scaffold for a SCI-style paper on integer sequence recurrence discovery.

The implemented task is to infer a compact recurrence program

```text
u_n = f(n, u_{n-1}, ..., u_{n-d})
```

from a finite prefix of an integer sequence and evaluate the inferred program by extrapolating unseen terms.

## Methods

The paper-facing methods are:

- `MCTS`: recurrence-expression MCTS with template seeds, dynamic constants, neural operator priors, extreme-bandit selection, mutation, and crossover.
- `Transformer-MCTS`: Transformer beam generation supplies additional initial formulas to MCTS, and MCTS performs all prefix-reward expression evaluations under the shared budget.
- `Transformer`: Transformer beam generation of recurrence formulas, ranked only by prefix reward. This method does not call MCTS.

Older diagnostic methods such as `Random`, `Enumerative`, `Vanilla-MCTS`, `Jump-MCTS`, `Neural-Evo-MCTS`, `Verifier-Guided`, and `Transformer-Guided` are still available for ablations and compatibility.

## Run

```powershell
python scripts/run_experiment.py --synthetic 8 --budget 800 --time-limit 2.0
```

Outputs are written to `results/`.

Run a pure OEIS parquet experiment:

```powershell
python scripts/run_experiment.py --no-curated --synthetic 0 --oeis-parquet ..\oeis.parquet --oeis-count 100 --oeis-degree 2 --budget 1000 --time-limit 2.0 --out-dir results\oeis_100
```

For repeated runs:

```powershell
python scripts/run_multi_seed.py --seeds 1,2,3,4,5 --synthetic 50 --budget 1000 --time-limit 2.0
```

Repeated OEIS runs:

```powershell
python scripts/run_multi_seed.py --seeds 1,2,3,4,5 --no-curated --synthetic 0 --oeis-parquet ..\oeis.parquet --oeis-count 100 --budget 1000 --time-limit 2.0 --out-dir results\oeis_100_multiseed
```

Run the proposed OEIS-Easy-10K Prefix15-to-Target10 benchmark with best-over-degree scoring:

```powershell
python scripts/run_oeis_benchmark.py --oeis-parquet ..\oeis.parquet --count 10000 --prefix-len 15 --target-len 10 --degrees 1,2,3,4 --seeds 1 --budget 1000 --time-limit 2.0 --order sequence_id --out-dir results\oeis_easy_first10k_p15_t10
```

For a smaller local screening run:

```powershell
python scripts/run_oeis_benchmark.py --oeis-parquet ..\oeis.parquet --count 1000 --prefix-len 15 --target-len 10 --degrees 1,2,3,4 --seeds 1 --budget 500 --time-limit 1.0 --order sequence_id --out-dir results\oeis_easy_first1k_screen
```

Train a Transformer formula proposer on a GPU server:

```bash
python scripts/train_transformer_proposer.py --steps 100000 --batch-size 256 --prefix-len 15 --max-degree 4 --max-depth 5 --device cuda --out models/transformer_proposer.pt
```

Run with Transformer-generated formula candidates:

```bash
python scripts/run_oeis_benchmark.py --oeis-parquet ../oeis.parquet --count 10000 --prefix-len 15 --target-len 10 --degrees 1,2,3,4 --seeds 1 --methods Transformer-Guided,Verifier-Guided,Neural-Evo-MCTS,Jump-MCTS --transformer-model models/transformer_proposer.pt --transformer-device cuda --order sequence_id --out-dir results/transformer_guided_first10k --workers 1
```

## Paper Position

The project is intended as a reproducible prototype for a paper tentatively titled:

**Neural-Guided Evolutionary Monte Carlo Tree Search for Recurrence Program Synthesis of Integer Sequences**
