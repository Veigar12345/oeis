from __future__ import annotations

from pathlib import Path
from typing import Any

from .formula_codec import (
    FORMULA_TOKENS,
    FormulaParseError,
    NumberCodec,
    decode_formula_ids,
    formula_vocab,
    prefix_tokens_to_expr,
)


_MODEL_CACHE: dict[str, Any] = {}


def _require_torch():
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for Transformer-Guided proposer. Install torch on the GPU server.") from exc
    return torch, nn


def subsequent_mask(size: int, device):
    torch, _ = _require_torch()
    return torch.triu(torch.ones(size, size, device=device, dtype=torch.bool), diagonal=1)


class TransformerProposerModel:  # lightweight wrapper to avoid importing torch at module import time
    @staticmethod
    def build(
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int,
        nhead: int,
        layers: int,
        dropout: float,
        max_positions: int = 128,
    ):
        torch, nn = _require_torch()

        class _Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.src_embed = nn.Embedding(src_vocab_size, d_model, padding_idx=0)
                self.tgt_embed = nn.Embedding(tgt_vocab_size, d_model, padding_idx=0)
                self.pos_embed = nn.Embedding(max_positions, d_model)
                self.transformer = nn.Transformer(
                    d_model=d_model,
                    nhead=nhead,
                    num_encoder_layers=layers,
                    num_decoder_layers=layers,
                    dim_feedforward=4 * d_model,
                    dropout=dropout,
                    batch_first=True,
                )
                self.out = nn.Linear(d_model, tgt_vocab_size)

            def _add_pos(self, x):
                positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
                return x + self.pos_embed(positions)

            def forward(self, src, tgt):
                src_key_padding_mask = src.eq(0)
                tgt_key_padding_mask = tgt.eq(0)
                tgt_mask = subsequent_mask(tgt.size(1), tgt.device)
                src_emb = self._add_pos(self.src_embed(src))
                tgt_emb = self._add_pos(self.tgt_embed(tgt))
                hidden = self.transformer(
                    src_emb,
                    tgt_emb,
                    tgt_mask=tgt_mask,
                    src_key_padding_mask=src_key_padding_mask,
                    tgt_key_padding_mask=tgt_key_padding_mask,
                    memory_key_padding_mask=src_key_padding_mask,
                )
                return self.out(hidden)

        return _Model()


def load_transformer_checkpoint(path: str | Path, device: str = "cpu"):
    torch, _ = _require_torch()
    path = str(path)
    cache_key = f"{path}:{device}"
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]
    checkpoint = torch.load(path, map_location=device)
    number_codec = NumberCodec(**checkpoint["number_codec"])
    model_cfg = checkpoint["model_cfg"]
    model = TransformerProposerModel.build(
        src_vocab_size=number_codec.vocab_size,
        tgt_vocab_size=len(FORMULA_TOKENS),
        d_model=model_cfg["d_model"],
        nhead=model_cfg["nhead"],
        layers=model_cfg["layers"],
        dropout=0.0,
        max_positions=model_cfg.get("max_positions", 128),
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    payload = {
        "model": model,
        "number_codec": number_codec,
        "device": device,
        "max_decode_len": checkpoint.get("max_decode_len", 32),
    }
    _MODEL_CACHE[cache_key] = payload
    return payload


def propose_transformer_exprs(
    prefix: tuple[int, ...],
    checkpoint_path: str | Path,
    top_k: int = 8,
    device: str = "cpu",
):
    torch, _ = _require_torch()
    payload = load_transformer_checkpoint(checkpoint_path, device)
    model = payload["model"]
    number_codec = payload["number_codec"]
    max_decode_len = payload["max_decode_len"]
    vocab = formula_vocab()
    bos = vocab["<bos>"]
    eos = vocab["<eos>"]

    src_ids = number_codec.encode_sequence(prefix)
    src = torch.tensor([src_ids], dtype=torch.long, device=device)
    beams: list[tuple[list[int], float]] = [([bos], 0.0)]
    for _ in range(max_decode_len):
        new_beams: list[tuple[list[int], float]] = []
        for tokens, score in beams:
            if tokens[-1] == eos:
                new_beams.append((tokens, score))
                continue
            tgt = torch.tensor([tokens], dtype=torch.long, device=device)
            with torch.no_grad():
                logits = model(src, tgt)[0, -1]
                log_probs = torch.log_softmax(logits, dim=-1)
                values, indices = torch.topk(log_probs, k=min(top_k, log_probs.numel()))
            for value, idx in zip(values.tolist(), indices.tolist()):
                new_beams.append((tokens + [int(idx)], score + float(value)))
        new_beams.sort(key=lambda item: item[1], reverse=True)
        beams = new_beams[:top_k]
        if all(tokens[-1] == eos for tokens, _ in beams):
            break

    exprs = []
    seen = set()
    for ids, score in beams:
        try:
            formula_tokens = decode_formula_ids(ids)
            expr = prefix_tokens_to_expr(formula_tokens)
        except FormulaParseError:
            continue
        pretty = expr.pretty()
        if pretty in seen:
            continue
        seen.add(pretty)
        exprs.append((expr, score))
    return exprs
