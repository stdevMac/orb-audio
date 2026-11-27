"""Caption → compact Spec dataset.

The JSONL file is not loaded into memory. One pass over the bytes records the
offset of every row (an int64 array: 2.6 MB for 320k rows); a row is read and
parsed only when it is asked for. DataLoader workers each open their own file
handle, and the offset array is shared with them on fork. `rows` is a lazy,
read-only sequence of the row dicts, for scripts that read fields directly.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..grammar import NO_SPACE, Spec, SpecEvent, spec_from_score
from ..model.spec_tokenizer import SpecTokenizer
from ..score import Score
from ..semantics import SEMANTIC_FIELDS


def index_jsonl(path: str | Path) -> np.ndarray:
    """Byte offset of every non-blank line, as int64."""
    offsets = []
    pos = 0
    with open(path, "rb") as f:
        for line in f:
            if line.strip():
                offsets.append(pos)
            pos += len(line)
    return np.asarray(offsets, dtype=np.int64)


class JsonlRows(Sequence):
    """Rows of a JSONL file, read on demand by offset."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        self.offsets = index_jsonl(self.path)
        self._fh = None
        self._pid = None

    def __len__(self) -> int:
        return len(self.offsets)

    def _file(self):
        if self._fh is None or self._pid != os.getpid():  # one handle per (worker) process
            self._fh = open(self.path, "rb")
            self._pid = os.getpid()
        return self._fh

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        n = len(self.offsets)
        if index < 0:
            index += n
        if not 0 <= index < n:
            raise IndexError(index)
        f = self._file()
        f.seek(int(self.offsets[index]))
        return json.loads(f.readline())

    def __getstate__(self):  # picklable for spawned workers (macOS / MPS)
        state = dict(self.__dict__)
        state["_fh"] = state["_pid"] = None
        return state


def spec_from_row(row: dict) -> Spec:
    """The target Spec of a training row: free-text rows carry it, grammar rows carry a Score."""
    if "spec" in row:
        d = row["spec"]
        evs = [SpecEvent(e["role"], e["t"], e["dur"], e["gain_db"], e["pan"], e["seed"],
                         distance=e.get("distance"), **{k: e[k] for k in SEMANTIC_FIELDS if e.get(k) is not None})
               for e in d["events"]]
        return Spec(d["duration"], d["texture"], d["mood"], evs, d.get("bed_db"), space=d.get("space", NO_SPACE),
                    bed_level=d.get("bed_level"))
    return spec_from_score(Score.from_dict(row["score"]))


class SpecDataset(Dataset):
    def __init__(self, path: str | Path, tokenizer: SpecTokenizer | None = None, max_len: int = 1024):
        self.rows = JsonlRows(path)
        self.tokenizer = tokenizer or SpecTokenizer()
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        pair = self.tokenizer.encode_pair(row["caption"], spec_from_row(row), max_len=self.max_len)
        return {
            "input_ids": torch.tensor(pair.input_ids, dtype=torch.long),
            "labels": torch.tensor(pair.labels, dtype=torch.long),
            "weights": torch.tensor(pair.weights, dtype=torch.float32),
        }
