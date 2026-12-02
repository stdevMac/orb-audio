"""The streaming SpecDataset gives exactly the items the old in-memory one gave."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader  # noqa: E402

from orb.data.score_dataset import collate_scores  # noqa: E402
from orb.data.spec_dataset import JsonlRows, SpecDataset  # noqa: E402
from orb.grammar import Spec, SpecEvent, caption, sample_score, spec_from_score  # noqa: E402
from orb.model.spec_tokenizer import SpecTokenizer  # noqa: E402
from orb.score import Score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import gen_freetext  # noqa: E402


class OldSpecDataset:
    """The in-memory dataset as it was before streaming (v9 training)."""

    def __init__(self, path, tokenizer, max_len=1024):
        self.rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        if "spec" in row:
            d = row["spec"]
            evs = [SpecEvent(e["role"], e["t"], e["dur"], e["gain_db"], e["pan"], e["seed"]) for e in d["events"]]
            spec = Spec(d["duration"], d["texture"], d["mood"], evs, d.get("bed_db"))
        else:
            spec = spec_from_score(Score.from_dict(row["score"]))
        pair = self.tokenizer.encode_pair(row["caption"], spec, max_len=self.max_len)
        return {
            "input_ids": torch.tensor(pair.input_ids, dtype=torch.long),
            "labels": torch.tensor(pair.labels, dtype=torch.long),
            "weights": torch.tensor(pair.weights, dtype=torch.float32),
        }


@pytest.fixture(scope="module")
def jsonl(tmp_path_factory) -> Path:
    rng = np.random.default_rng(5)
    rows = []
    for _ in range(40):
        score = sample_score(rng, with_music=False)
        rows.append({"caption": caption(score), "score": score.to_dict()})
    # v9-era rows: the old dataset knew no space or distance (test_spec covers those tokens).
    for r in gen_freetext.generate(40, 9):
        r["spec"].pop("space", None)
        for e in r["spec"]["events"]:
            e.pop("distance", None)
        rows.append(r)
    order = np.random.default_rng(1).permutation(len(rows))
    path = tmp_path_factory.mktemp("ds") / "mix.jsonl"
    with open(path, "w") as f:
        for i, k in enumerate(order):
            f.write(json.dumps(rows[k]) + "\n")
            if i == 10:
                f.write("\n")  # a blank line is skipped, as before
    return path


def _same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), k


@pytest.mark.parametrize("max_len", [1024])
def test_items_equal_the_old_dataset(jsonl, max_len):
    tok = SpecTokenizer()
    old, new = OldSpecDataset(jsonl, tok, max_len), SpecDataset(jsonl, tok, max_len)
    assert len(new) == len(old) == 80
    for i in range(len(old)):
        _same(new[i], old[i])
    assert [new.rows[i] for i in range(len(old))] == old.rows
    assert new.rows[-1] == old.rows[-1] and new.rows[2:5] == old.rows[2:5]
    with pytest.raises(IndexError):
        new.rows[80]


def test_a_row_over_max_len_raises_instead_of_being_cut(jsonl):
    # encode_pair used to cut a long row silently; since the ctx-1536 freeze it raises
    tok = SpecTokenizer()
    old, new = OldSpecDataset(jsonl, tok, 64), SpecDataset(jsonl, tok, 64)
    for ds in (old, new):
        with pytest.raises(ValueError, match="over max_len 64"):
            for i in range(len(ds)):
                ds[i]


def test_offsets_are_int64_and_the_dataset_pickles(jsonl):
    ds = SpecDataset(jsonl, SpecTokenizer())
    assert ds.rows.offsets.dtype == np.int64
    ds[0]  # opens the file handle
    back = pickle.loads(pickle.dumps(ds))
    _same(back[3], ds[3])


def _collate_with_pad(batch, pad_id):
    return collate_scores(batch, pad_id)


def test_workers_read_the_same_items(jsonl):
    from functools import partial

    tok = SpecTokenizer()
    ds = SpecDataset(jsonl, tok)
    old = OldSpecDataset(jsonl, tok)

    def batches(d, workers):
        loader = DataLoader(d, batch_size=8, shuffle=False, num_workers=workers,
                            collate_fn=partial(_collate_with_pad, pad_id=tok.pad_id))
        return list(loader)

    for a, b in zip(batches(ds, 2), batches(old, 0)):
        _same(a, b)


def test_rows_view_reads_lazily(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"a": 1}\n\n{"a": "é"}\n{"a": 3}')  # no trailing newline, a non-ASCII row
    rows = JsonlRows(p)
    assert len(rows) == 3 and [r["a"] for r in rows] == [1, "é", 3]
