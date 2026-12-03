"""The v11 data build and the strict warm start (P14 1e).

* `build_planner_data.py`: one file and manifest per source, leak check clean, a row
  that does not fit stops the build (exit 2) and names the row;
* `mix_planner_data.py`: the mix is picked from the manifest, natural_dev refused;
* `_init_from`: every key loaded, extended or skipped; anything not loaded raises unless
  allowed; `remap_planner_vocab.extend_positions` makes a longer context load.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from orb.model.planner import Planner
from orb.model.spec_tokenizer import SpecTokenizer
from orb.train.planner import _init_from

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from remap_planner_vocab import extend_positions  # noqa: E402

ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src")}


def _run(*args):
    return subprocess.run([sys.executable, *args], cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=600)


def test_build_writes_one_file_per_source_and_passes_the_leak_check(tmp_path):
    r = _run("scripts/build_planner_data.py", "--name", "t", "--out-dir", str(tmp_path), "--grammar", "60",
             "--legacy", "60", "--v11", "80", "--val", "20", "--jobs", "1")
    assert r.returncode == 0, r.stderr[-2000:]
    data = json.loads((tmp_path / "t_data.json").read_text())
    assert set(data["sources"]) == {"grammar", "legacy", "v11", "val_grammar", "val_legacy", "val_v11"}
    for name, m in data["sources"].items():
        man = json.loads((tmp_path / f"t_{name}.manifest.json").read_text())
        assert man["rows"] == sum(1 for _ in open(tmp_path / f"t_{name}.jsonl"))
        assert {"p50", "p99", "p99_9", "max", "share_over_1024"} <= set(man["tokens"]) and "seed" in man
    assert abs(sum(data["sources"]["v11"]["class_shares"].values()) - 1) < 1e-6
    assert all(v == 0 for k, v in data["leaks"].items() if k.endswith("_hits"))
    row = json.loads(open(tmp_path / "t_v11.jsonl").readline())
    assert {"caption", "spec", "source", "classes"} <= set(row)

    out = tmp_path / "mix.jsonl"
    r = _run("scripts/mix_planner_data.py", "--data", str(tmp_path / "t_data.json"),
             "--mix", "v11=50,grammar=all,legacy=x2", "--out", str(out))
    assert r.returncode == 0, r.stderr
    assert sum(1 for _ in open(out)) == 50 + 60 + 120
    r = _run("scripts/mix_planner_data.py", "--data", str(tmp_path / "t_data.json"), "--mix", "v11=all",
             "--drop-class", "vague", "--out", str(tmp_path / "abl.jsonl"))
    assert r.returncode == 0, r.stderr
    rows = [json.loads(ln) for ln in open(tmp_path / "abl.jsonl")]
    assert rows and len(rows) < 80 and not any("vague" in x["classes"] for x in rows)
    bad = _run("scripts/mix_planner_data.py", "--data", str(tmp_path / "t_data.json"),
               "--mix", "val_v11=all", "--out", str(tmp_path / "bad.jsonl"))
    assert bad.returncode != 0


def test_a_row_that_does_not_fit_stops_the_build_and_is_named(tmp_path):
    r = _run("scripts/build_planner_data.py", "--name", "t", "--out-dir", str(tmp_path), "--grammar", "20",
             "--legacy", "0", "--v11", "0", "--val", "0", "--max-len", "120", "--jobs", "1")
    assert r.returncode == 2
    assert "ROW DOES NOT FIT: grammar chunk 0 row" in r.stderr and "max-len 120" in r.stderr


def test_two_tranches_merge_their_info_and_one_stays_as_it_was():
    import build_planner_data as bp

    one = {"batches": {"1": "agreed_0001.jsonl"}, "dropped": {"x": 1}}
    assert bp._merge_info([one]) is one
    two = bp._merge_info([one, {"batches": {"1": "agreed_0001.jsonl"}, "dropped": {"x": 2, "rule 4 place_bed": 3}}])
    assert two["dropped"] == {"x": 3, "rule 4 place_bed": 3} and set(two["batches"]) == {"tranche1", "tranche2"}
    assert two["dropped_by_tranche"][1]["rule 4 place_bed"] == 3


def _ckpt(tmp_path, model, name="c.pt", **extra):
    p = tmp_path / name
    torch.save({"model": model.state_dict(), "step": 1, "config": {"model": {"ctx": model.ctx}}, **extra}, p)
    return str(p)


def _tiny(vocab=SpecTokenizer.vocab_size, ctx=64):
    torch.manual_seed(0)
    return Planner(vocab, d=16, layers=1, heads=2, ctx=ctx)


def test_init_from_is_strict(tmp_path, capsys):
    tok = SpecTokenizer()
    src = _tiny()
    status = _init_from(_tiny(), _ckpt(tmp_path, src), tok)
    assert set(status.values()) == {"loaded"}
    assert "init loaded" in capsys.readouterr().out

    # a longer context: the position table is not extended by the trainer ...
    with pytest.raises(ValueError, match="pos_emb.weight"):
        _init_from(_tiny(ctx=96), _ckpt(tmp_path, src), tok)
    # ... but the remap script's extension loads with matching shapes
    ck = torch.load(_ckpt(tmp_path, src), weights_only=False)
    extend_positions(ck, 96)
    torch.save(ck, tmp_path / "ext.pt")
    m = _tiny(ctx=96)
    assert set(_init_from(m, str(tmp_path / "ext.pt"), tok).values()) == {"loaded"}
    assert torch.equal(m.pos_emb.weight[:64], src.pos_emb.weight)

    # fewer token rows: an error, unless the config allows extending them
    small = _tiny(vocab=SpecTokenizer.vocab_size - 4)
    p = _ckpt(tmp_path, small, "small.pt")
    with pytest.raises(ValueError, match="tok_emb.weight"):
        _init_from(_tiny(), p, tok)
    st = _init_from(_tiny(), p, tok, ["tok_emb.weight", "head.weight"])
    assert st["tok_emb.weight"].startswith("extended")

    # a key the model does not have
    sd = dict(src.state_dict(), **{"extra.weight": torch.zeros(2)})
    torch.save({"model": sd, "step": 1}, tmp_path / "x.pt")
    with pytest.raises(ValueError, match="extra.weight"):
        _init_from(_tiny(), str(tmp_path / "x.pt"), tok)
    assert _init_from(_tiny(), str(tmp_path / "x.pt"), tok, ["extra.weight"])["extra.weight"].startswith("skipped")
