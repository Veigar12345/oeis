# Remote GPU Transformer Plan

## Goal

Train a Transformer proposer that generates recurrence formulas, not numeric forecasts.

Pipeline:

```text
prefix sequence -> Transformer formula candidates -> parser -> verifier -> formula-based target prediction
```

The model output is a prefix-formula token sequence such as:

```text
add u1 u2
mul c2 u1
add mul c2 u1 n
```

Every generated candidate must be parsed into an executable expression and verified on the observed prefix before it is used to predict target terms.

## Train on GPU

From the project root on the remote server:

```bash
python scripts/train_transformer_proposer.py \
  --steps 100000 \
  --batch-size 256 \
  --prefix-len 15 \
  --max-degree 4 \
  --max-depth 5 \
  --d-model 256 \
  --nhead 8 \
  --layers 4 \
  --device cuda \
  --out models/transformer_proposer.pt
```

For a quick smoke test:

```bash
python scripts/train_transformer_proposer.py \
  --steps 1000 \
  --batch-size 128 \
  --device cuda \
  --out models/transformer_proposer_smoke.pt
```

## Run OEIS Benchmark with Transformer Candidates

For GPU inference, avoid many workers loading the same GPU model. Use `--workers 1` for the first run:

```bash
python scripts/run_oeis_benchmark.py \
  --oeis-parquet ../oeis.parquet \
  --count 10000 \
  --prefix-len 15 \
  --target-len 10 \
  --degrees 1,2,3,4 \
  --seeds 1 \
  --budget 1000 \
  --time-limit 2.0 \
  --methods Transformer-Guided,Verifier-Guided,Neural-Evo-MCTS,Jump-MCTS \
  --transformer-model models/transformer_proposer.pt \
  --transformer-device cuda \
  --transformer-top-k 16 \
  --out-dir results/transformer_guided_top10k \
  --checkpoint-every 25 \
  --progress-every 25 \
  --workers 1
```

If GPU inference is slower than expected, run Transformer inference on CPU with multiple workers:

```bash
python scripts/run_oeis_benchmark.py \
  --oeis-parquet ../oeis.parquet \
  --count 10000 \
  --prefix-len 15 \
  --target-len 10 \
  --degrees 1,2,3,4 \
  --seeds 1 \
  --budget 1000 \
  --time-limit 2.0 \
  --methods Transformer-Guided,Verifier-Guided,Neural-Evo-MCTS,Jump-MCTS \
  --transformer-model models/transformer_proposer.pt \
  --transformer-device cpu \
  --transformer-top-k 16 \
  --out-dir results/transformer_guided_top10k_cpu_infer \
  --checkpoint-every 25 \
  --progress-every 25 \
  --workers 8
```

## Resume

Add `--resume` with the same `--out-dir`:

```bash
python scripts/run_oeis_benchmark.py ... --out-dir results/transformer_guided_top10k --resume
```

## Important Constraint

This is still a formula-discovery method. Numeric target values are only produced by executing the selected formula. The benchmark rows include the formula in the `expr` column.
