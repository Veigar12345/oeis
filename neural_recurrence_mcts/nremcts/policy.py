from __future__ import annotations

from dataclasses import dataclass
import math
import random

from .data import SequenceTask
from .expr import ALL_OPS


def sequence_features(prefix: tuple[int, ...]) -> list[float]:
    if len(prefix) < 3:
        prefix = prefix + (0,) * (3 - len(prefix))
    diffs = [prefix[i] - prefix[i - 1] for i in range(1, len(prefix))]
    ddiffs = [diffs[i] - diffs[i - 1] for i in range(1, len(diffs))]
    abs_mean = sum(abs(x) for x in prefix) / len(prefix)
    diff_mean = sum(abs(x) for x in diffs) / max(1, len(diffs))
    ddiff_mean = sum(abs(x) for x in ddiffs) / max(1, len(ddiffs))
    growth = abs(prefix[-1]) / max(1.0, abs(prefix[0]))
    sign_changes = sum(1 for i in range(1, len(prefix)) if (prefix[i] >= 0) != (prefix[i - 1] >= 0))
    mod2_balance = sum(x % 2 for x in prefix) / len(prefix)
    return [
        1.0,
        math.log1p(abs_mean),
        math.log1p(diff_mean),
        math.log1p(ddiff_mean),
        math.log1p(growth),
        sign_changes / len(prefix),
        mod2_balance,
    ]


@dataclass
class PolicyNetwork:
    hidden: int = 16
    seed: int = 0

    def __post_init__(self) -> None:
        rng = random.Random(self.seed)
        self.ops = list(ALL_OPS)
        self.input_dim = 7
        self.w1 = [[rng.uniform(-0.1, 0.1) for _ in range(self.input_dim)] for _ in range(self.hidden)]
        self.b1 = [0.0 for _ in range(self.hidden)]
        self.w2 = [[rng.uniform(-0.1, 0.1) for _ in range(self.hidden)] for _ in self.ops]
        self.b2 = [0.0 for _ in self.ops]

    def _forward(self, x: list[float]) -> tuple[list[float], list[float]]:
        h = []
        for row, bias in zip(self.w1, self.b1):
            z = sum(w * xi for w, xi in zip(row, x)) + bias
            h.append(math.tanh(z))
        logits = []
        for row, bias in zip(self.w2, self.b2):
            logits.append(sum(w * hi for w, hi in zip(row, h)) + bias)
        return h, logits

    def probabilities(self, prefix: tuple[int, ...]) -> dict[str, float]:
        _, logits = self._forward(sequence_features(prefix))
        m = max(logits)
        exps = [math.exp(z - m) for z in logits]
        total = sum(exps)
        return {op: exps[i] / total for i, op in enumerate(self.ops)}

    def train(self, tasks: list[SequenceTask], epochs: int = 40, lr: float = 0.03) -> None:
        examples = []
        for task in tasks:
            root = task.recurrence.root_op()
            if root in self.ops:
                examples.append((sequence_features(task.prefix), self.ops.index(root)))
        if not examples:
            return

        rng = random.Random(self.seed + 1)
        for _ in range(epochs):
            rng.shuffle(examples)
            for x, y in examples:
                h, logits = self._forward(x)
                m = max(logits)
                exps = [math.exp(z - m) for z in logits]
                total = sum(exps)
                probs = [v / total for v in exps]
                probs[y] -= 1.0

                grad_w2 = [[probs[i] * h[j] for j in range(self.hidden)] for i in range(len(self.ops))]
                grad_b2 = probs[:]
                grad_h = [
                    sum(probs[i] * self.w2[i][j] for i in range(len(self.ops)))
                    for j in range(self.hidden)
                ]
                grad_z1 = [grad_h[j] * (1.0 - h[j] * h[j]) for j in range(self.hidden)]

                for i in range(len(self.ops)):
                    for j in range(self.hidden):
                        self.w2[i][j] -= lr * grad_w2[i][j]
                    self.b2[i] -= lr * grad_b2[i]
                for j in range(self.hidden):
                    for k in range(self.input_dim):
                        self.w1[j][k] -= lr * grad_z1[j] * x[k]
                    self.b1[j] -= lr * grad_z1[j]
