from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nremcts.data import generate_from_recurrence
from nremcts.expr import random_expr
from nremcts.formula_codec import FORMULA_TOKENS, NumberCodec, encode_formula_tokens, expr_to_prefix_tokens
from nremcts.transformer_proposer import TransformerProposerModel


def require_torch():
    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:
        raise RuntimeError("Install PyTorch on the GPU server before running this script.") from exc
    return torch, F


def pad_batch(seqs: list[list[int]], pad_id: int = 0):
    torch, _ = require_torch()
    max_len = max(len(seq) for seq in seqs)
    out = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
    for i, seq in enumerate(seqs):
        out[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
    return out


def make_example(
    rng: random.Random,
    prefix_len: int,
    max_degree: int,
    max_depth: int,
    number_codec: NumberCodec,
    constants: tuple[int, ...],
):
    for _ in range(200):
        degree = rng.randint(1, max_degree)
        expr = random_expr(rng, max_depth=max_depth, max_lag=degree, terminal_prob=0.18, constants=constants)
        init = tuple(rng.randint(-3, 5) for _ in range(degree))
        try:
            seq = generate_from_recurrence(expr, init, prefix_len, degree)
        except Exception:
            continue
        if any(not number_codec.can_encode_number(v) for v in seq):
            continue
        formula_tokens = expr_to_prefix_tokens(expr)
        if len(formula_tokens) > 30:
            continue
        return number_codec.encode_sequence(seq), encode_formula_tokens(formula_tokens)
    raise RuntimeError("failed to generate a valid training example")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--prefix-len", type=int, default=15)
    parser.add_argument("--max-degree", type=int, default=4)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default=str(ROOT / "models" / "transformer_proposer.pt"))
    parser.add_argument("--save-every", type=int, default=5000)
    parser.add_argument("--number-base", type=int, default=10000)
    parser.add_argument("--number-max-chunks", type=int, default=26)
    parser.add_argument("--const-min", type=int, default=-20)
    parser.add_argument("--const-max", type=int, default=20)
    parser.add_argument("--max-positions", type=int, default=512)
    args = parser.parse_args()

    torch, F = require_torch()
    rng = random.Random(args.seed)
    number_codec = NumberCodec(
        base=args.number_base,
        max_chunks=args.number_max_chunks,
    )
    constants = tuple(range(args.const_min, args.const_max + 1))
    model_cfg = {
        "d_model": args.d_model,
        "nhead": args.nhead,
        "layers": args.layers,
        "max_positions": args.max_positions,
    }
    model = TransformerProposerModel.build(
        src_vocab_size=number_codec.vocab_size,
        tgt_vocab_size=len(FORMULA_TOKENS),
        d_model=args.d_model,
        nhead=args.nhead,
        layers=args.layers,
        dropout=args.dropout,
        max_positions=args.max_positions,
    ).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for step in range(1, args.steps + 1):
        src_batch = []
        tgt_batch = []
        for _ in range(args.batch_size):
            src, tgt = make_example(rng, args.prefix_len, args.max_degree, args.max_depth, number_codec, constants)
            src_batch.append(src)
            tgt_batch.append(tgt)
        src_tensor = pad_batch(src_batch).to(args.device)
        tgt_tensor = pad_batch(tgt_batch).to(args.device)
        logits = model(src_tensor, tgt_tensor[:, :-1])
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            tgt_tensor[:, 1:].reshape(-1),
            ignore_index=0,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % 100 == 0:
            print(f"step={step} loss={loss.item():.4f}", flush=True)
        if step % args.save_every == 0 or step == args.steps:
            checkpoint = {
                "model_state": model.state_dict(),
                "model_cfg": model_cfg,
                "number_codec": {
                    "base": number_codec.base,
                    "max_chunks": number_codec.max_chunks,
                },
                "max_decode_len": 32,
                "formula_tokens": FORMULA_TOKENS,
                "args": vars(args),
            }
            torch.save(checkpoint, out_path)
            print(f"saved={out_path}", flush=True)


if __name__ == "__main__":
    main()
