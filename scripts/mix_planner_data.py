#!/usr/bin/env python3
"""Pick the training mix at train time from a build's sources (P14 1e).

    PYTHONPATH=src python scripts/mix_planner_data.py --data ~/orb-work/p14/data/v11_data.json \\
        --mix v11=240000,natural=x4,grammar=60000,legacy=60000 --out data/planner_v11_train.jsonl \\
        [--val val_v11=1000,val_grammar=500 --val-out data/planner_v11_val.jsonl]

A share is a row count (the first N rows of the source file, which the build already
shuffled), ``all``, or ``xK`` (every row K times: for the small natural source). The
output is shuffled with ``--seed``; a ``.mix.json`` beside it records what went in.
``natural_dev`` cannot go into a training mix.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _parse(spec: str) -> dict[str, str]:
    out = {}
    for part in filter(None, spec.split(",")):
        k, _, v = part.partition("=")
        out[k.strip()] = v.strip() or "all"
    return out


def _lines(path: Path) -> list[bytes]:
    with open(path, "rb") as f:
        return [ln if ln.endswith(b"\n") else ln + b"\n" for ln in f if ln.strip()]


def mix(data: dict, picks: dict[str, str], out: Path, seed: int, train: bool) -> dict:
    srcs = data["sources"]
    lines: list[bytes] = []
    used = {}
    for name, how in picks.items():
        if name not in srcs:
            sys.exit(f"no source {name!r} in the build; it has {sorted(srcs)}")
        if train and (name == "natural_dev" or name.startswith("val_")):
            sys.exit(f"{name} may not go into a training mix")
        rows = _lines(Path(srcs[name]["path"]))
        if how == "all":
            take = rows
        elif how.startswith("x"):
            take = rows * int(how[1:])
        else:
            n = int(how)
            if n > len(rows):
                sys.exit(f"{name}: asked for {n} rows, the build has {len(rows)}")
            take = rows[:n]
        used[name] = {"asked": how, "rows": len(take), "source_rows": len(rows)}
        lines += take
    order = np.random.default_rng(seed).permutation(len(lines))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        for k in order:
            f.write(lines[k])
    rec = {"build": data["name"], "seed": seed, "rows": len(lines), "sources": used,
           "shares": {k: round(v["rows"] / max(len(lines), 1), 4) for k, v in used.items()}}
    out.with_suffix(".mix.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(f"{out}: {len(lines)} rows  " + "  ".join(f"{k} {v['rows']}" for k, v in used.items()))
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="the build's {name}_data.json")
    ap.add_argument("--mix", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val", default=None)
    ap.add_argument("--val-out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    data = json.loads(Path(a.data).expanduser().read_text())
    if data["leaks"] and sum(v for k, v in data["leaks"].items() if k.endswith("_hits")):
        sys.exit("the build's leak check failed; rebuild before mixing")
    mix(data, _parse(a.mix), Path(a.out), a.seed, train=True)
    if a.val:
        mix(data, _parse(a.val), Path(a.val_out or Path(a.out).with_name(Path(a.out).stem + "_val.jsonl")),
            a.seed + 1, train=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
