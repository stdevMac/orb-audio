"""The planner trainer resumes where it stopped: same batches, same schedule, appended log."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from orb.data.spec_dataset import SpecDataset  # noqa: E402
from orb.model.spec_tokenizer import SpecTokenizer, token_names  # noqa: E402
from orb.train.planner import EpochSampler, train_planner  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import gen_freetext  # noqa: E402


@pytest.fixture(scope="module")
def data(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("tr") / "rows.jsonl"
    with open(path, "w") as f:
        for r in gen_freetext.generate(24, 3):
            f.write(json.dumps(r) + "\n")
    return path


def _cfg(data: Path, out: Path, steps: int) -> dict:
    return {"data": str(data), "val_data": str(data), "out": str(out), "device": "cpu", "seed": 0,
            "max_len": 256, "batch_size": 4, "epochs": 3, "max_steps": steps, "lr": 1e-3, "warmup": 1,
            "workers": 0, "log_every": 1, "eval_every": 3, "eval_batches": 1, "save_every": 2, "keep_last": 2,
            "model": {"d": 32, "layers": 1, "heads": 2, "ctx": 256, "dropout": 0.0}}


def test_sampler_skips_to_the_same_order():
    s = EpochSampler(10, seed=4)
    s.set_epoch(1)
    full = list(s)
    s.set_epoch(1, skip=6)
    assert list(s) == full[6:] and len(s) == 4
    s.set_epoch(2)
    assert list(s) != full and sorted(s) == list(range(10))


class KilledAt(SpecDataset):
    """The training set (the first one made) stops the run when the batch of step 5 is read."""

    made = 0

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        KilledAt.made += 1
        self.train, self.calls = KilledAt.made == 1, 0

    def __getitem__(self, i):
        self.calls += 1
        if self.train and self.calls > 5 * 4:
            raise KeyboardInterrupt
        return super().__getitem__(i)


def test_resume_matches_an_uninterrupted_run(data, tmp_path):
    tok = SpecTokenizer()
    whole = tmp_path / "whole"
    train_planner(_cfg(data, whole, 8), None, tokenizer=tok, dataset_cls=SpecDataset)
    part = tmp_path / "part"
    with pytest.raises(KeyboardInterrupt):  # a killed run saves last.pt first
        train_planner(_cfg(data, part, 8), None, tokenizer=tok, dataset_cls=KilledAt)
    assert torch.load(part / "last.pt", weights_only=False)["step"] == 5
    train_planner(_cfg(data, part, 8), "auto", tokenizer=tok, dataset_cls=SpecDataset)

    a = torch.load(whole / "last.pt", weights_only=False)
    b = torch.load(part / "last.pt", weights_only=False)
    assert a["step"] == b["step"] == 8
    assert a["token_names"] == token_names() and a["vocab"] == tok.vocab_size
    assert np.isfinite(b["best_val"])
    # Dropout is off, so the same batches in the same order give the same weights.
    for k in a["model"]:
        assert torch.allclose(a["model"][k], b["model"][k], atol=1e-5), k
    # keep_last 2: only the two newest step checkpoints stay.
    assert sorted(p.name for p in part.glob("step*.pt")) == ["step6.pt", "step8.pt"]
    rows = list(csv.DictReader(open(part / "log.csv")))
    assert [int(r["step"]) for r in rows] == list(range(8))
    assert not list(part.glob("*.tmp"))
