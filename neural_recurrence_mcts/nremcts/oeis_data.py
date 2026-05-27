from __future__ import annotations

from pathlib import Path
import random
from typing import Iterable

import pandas as pd

from .data import SequenceTask
from .expr import Const


def _as_list(value: object) -> list[object]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        return list(value.tolist())
    return list(value)


def _parse_int_sequence(values: Iterable[object]) -> tuple[int, ...] | None:
    out: list[int] = []
    for value in values:
        if value is None:
            return None
        text = str(value).strip()
        if text in {"", "..."}:
            return None
        try:
            out.append(int(text))
        except ValueError:
            return None
    return tuple(out)


def load_oeis_tasks(
    parquet_path: str | Path,
    count: int,
    prefix_len: int = 12,
    target_len: int = 8,
    degree: int = 2,
    max_abs: int = 0,
    require_keyword: str | None = "easy",
    skip_keyword: str | None = None,
    order: str = "sequence_id",
    random_seed: int = 0,
) -> list[SequenceTask]:
    needed = prefix_len + target_len
    columns = ["sequence_id", "sequence_name", "sequence", "keywords", "offset_a", "score"]
    df = pd.read_parquet(parquet_path, columns=columns)
    if order == "score":
        df = df.sort_values("score", ascending=False)
    elif order == "random":
        df = df.sample(frac=1.0, random_state=random_seed)
    elif order == "sequence_id":
        df = df.sort_values("sequence_id")
    else:
        raise ValueError(f"unknown OEIS ordering: {order}")

    tasks: list[SequenceTask] = []
    for row in df.itertuples(index=False):
        keywords = set(_as_list(row.keywords))
        if require_keyword and require_keyword not in keywords:
            continue
        if skip_keyword and skip_keyword in keywords:
            continue
        sequence_values = _as_list(row.sequence)
        if len(sequence_values) < needed:
            continue
        seq = _parse_int_sequence(sequence_values[:needed])
        if seq is None:
            continue
        if max_abs > 0 and max(abs(x) for x in seq) > max_abs:
            continue
        offset = int(row.offset_a) if row.offset_a is not None else 0
        name = f"{row.sequence_id}: {row.sequence_name[:80]}"
        tasks.append(
            SequenceTask(
                name=name,
                prefix=seq[:prefix_len],
                target=seq[prefix_len:],
                recurrence=Const(0),
                init=seq[:degree],
                degree=degree,
                source="oeis",
                index_start=offset,
                reference=row.sequence_name,
            )
        )
        if len(tasks) >= count:
            break
    return tasks
