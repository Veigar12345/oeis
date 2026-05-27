from __future__ import annotations

from dataclasses import dataclass

from .expr import Expr, Const, N, U, make


SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]
OPS = ["neg", "abs", "add", "sub", "mul", "div", "mod"]
VARS = ["n", "u1", "u2", "u3", "u4", "u5", "u6"]
CONST_VALUES = list(range(-20, 21))
CONST_TOKENS = [f"c{value}" for value in CONST_VALUES]
FORMULA_TOKENS = SPECIAL_TOKENS + OPS + VARS + CONST_TOKENS


def formula_vocab() -> dict[str, int]:
    return {token: i for i, token in enumerate(FORMULA_TOKENS)}


def inverse_formula_vocab() -> dict[int, str]:
    return {i: token for token, i in formula_vocab().items()}


def expr_to_prefix_tokens(expr: Expr) -> list[str]:
    if expr.op == "const":
        value = int(expr.value)
        if value not in CONST_VALUES:
            value = max(min(value, max(CONST_VALUES)), min(CONST_VALUES))
        return [f"c{value}"]
    if expr.op == "n":
        return ["n"]
    if expr.op == "u":
        return [f"u{int(expr.value)}"]
    tokens = [expr.op]
    for arg in expr.args:
        tokens.extend(expr_to_prefix_tokens(arg))
    return tokens


class FormulaParseError(ValueError):
    pass


def prefix_tokens_to_expr(tokens: list[str]) -> Expr:
    pos = 0

    def parse_one() -> Expr:
        nonlocal pos
        if pos >= len(tokens):
            raise FormulaParseError("unexpected end of formula")
        token = tokens[pos]
        pos += 1
        if token == "n":
            return N()
        if token.startswith("u") and token[1:].isdigit():
            return U(int(token[1:]))
        if token.startswith("c"):
            try:
                return Const(int(token[1:]))
            except ValueError as exc:
                raise FormulaParseError(f"invalid constant token: {token}") from exc
        if token in {"neg", "abs"}:
            return make(token, parse_one())
        if token in {"add", "sub", "mul", "div", "mod"}:
            return make(token, parse_one(), parse_one())
        raise FormulaParseError(f"unknown token: {token}")

    expr = parse_one()
    if pos != len(tokens):
        raise FormulaParseError("trailing tokens in formula")
    return expr


@dataclass(frozen=True)
class NumberCodec:
    base: int = 10_000
    max_chunks: int = 26

    @property
    def pad_id(self) -> int:
        return 0

    @property
    def bos_id(self) -> int:
        return 1

    @property
    def eos_id(self) -> int:
        return 2

    @property
    def unk_id(self) -> int:
        return 3

    @property
    def positive_id(self) -> int:
        return 4

    @property
    def negative_id(self) -> int:
        return 5

    @property
    def chunk_offset(self) -> int:
        return 6

    @property
    def vocab_size(self) -> int:
        return self.chunk_offset + self.base

    @property
    def max_abs_value(self) -> int:
        return self.base**self.max_chunks - 1

    def encode_number_tokens(self, value: int) -> list[int]:
        value = int(value)
        if self.base <= 1:
            raise ValueError("base must be greater than 1")

        sign = self.negative_id if value < 0 else self.positive_id
        magnitude = abs(value)
        chunks: list[int] = []
        if magnitude == 0:
            chunks.append(0)
        while magnitude:
            chunks.append(magnitude % self.base)
            magnitude //= self.base
            if len(chunks) > self.max_chunks:
                return [self.unk_id]
        return [sign] + [self.chunk_offset + chunk for chunk in reversed(chunks)]

    def can_encode_number(self, value: int) -> bool:
        return self.unk_id not in self.encode_number_tokens(value)

    def encode_sequence(self, values: tuple[int, ...]) -> list[int]:
        out = [self.bos_id]
        for value in values:
            out.extend(self.encode_number_tokens(int(value)))
        out.append(self.eos_id)
        return out


def encode_formula_tokens(tokens: list[str]) -> list[int]:
    vocab = formula_vocab()
    return [vocab["<bos>"]] + [vocab.get(token, vocab["<unk>"]) for token in tokens] + [vocab["<eos>"]]


def decode_formula_ids(ids: list[int]) -> list[str]:
    inv = inverse_formula_vocab()
    out: list[str] = []
    for idx in ids:
        token = inv.get(int(idx), "<unk>")
        if token in {"<pad>", "<bos>"}:
            continue
        if token == "<eos>":
            break
        if token == "<unk>":
            raise FormulaParseError("unknown token in generated formula")
        out.append(token)
    return out
