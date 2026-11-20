#!/usr/bin/env python3
"""Measure the onset latency of every event role.

For each role x seed, build a minimal single-event Spec at time ``t`` (no bed,
texture "none"), render through the public path ``orb.api.render_spec``, and
find the first sample whose |x| exceeds -60 dB relative to that render's peak.
This is the moment a video frame would first hear the event. We also report the
absolute -60 dBFS crossing (the first sample above 0.001 in full-scale units),
which ignores any peak normalisation.

The whole point of work package 0.2 is that this first audible sample lands at
``t`` (within 1 ms), for every role and every seed.

    PYTHONPATH=$PWD/src python scripts/eval_sync.py [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orb.api import render_spec  # noqa: E402
from orb.grammar import EVENT_STYLE  # noqa: E402
from orb.score import EVENT_ROLES  # noqa: E402

SR = 48000
DB60 = 10.0 ** (-60.0 / 20.0)  # -60 dB as a linear ratio / full-scale level
DB40 = 10.0 ** (-40.0 / 20.0)  # -40 dB (for swell/riser roles)
T_MAIN = 1.0
FRAME = 1.0 / 60.0
TIMES = [T_MAIN, FRAME, 2 * FRAME, 5 * FRAME, 30 * FRAME]


def _spec(role: str, t: float, seed: int) -> dict:
    dur = EVENT_STYLE[role][3]
    return {
        "duration": float(np.ceil(t + dur + 2.0)),
        "texture": "none",
        "mood": "neutral",
        "events": [{"role": role, "t": t, "dur": dur, "gain_db": -6.0, "pan": 0.0, "seed": seed}],
    }


def _first_above(x: np.ndarray, thr: float, at: int) -> int | None:
    """Index of the first sample >= at whose |x| exceeds `thr`, else None."""
    mono = np.abs(x.astype(np.float64)).max(axis=1)
    idx = np.flatnonzero(mono[at:] > thr)
    return int(at + idx[0]) if idx.size else None


def measure_role(role: str, t: float, seed: int) -> dict:
    x = render_spec(_spec(role, t, seed))
    peak = float(np.abs(x).max())
    at = int(round(t * SR))
    rel_thr = peak * DB60  # -60 dB re this render's peak
    rel40_thr = peak * DB40  # -40 dB re this render's peak
    abs_thr = DB60  # absolute -60 dBFS

    r = _first_above(x, rel_thr, at)
    r40 = _first_above(x, rel40_thr, at)
    a = _first_above(x, abs_thr, at)
    return {
        "peak": peak,
        "first_rel_db": r,  # sample index of first |x| > -60 dB re peak
        "first_rel40_db": r40,  # sample index of first |x| > -40 dB re peak
        "first_abs_db": a,  # sample index of first |x| > -60 dBFS
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", default=None, help="write the raw per-(role,seed,time) results here")
    ap.add_argument("--seeds", type=int, default=8, help="number of seeds (0..N-1)")
    ap.add_argument("--time", action="append", default=None, dest="times", help="extra times to test (may repeat)")
    args = ap.parse_args()

    times = list(TIMES) + [float(x) for x in (args.times or [])]
    seeds = list(range(args.seeds))

    rows: dict[str, list] = {}
    raw: dict = {}
    for role in EVENT_ROLES:
        rel = []
        rel40 = []
        absd = []
        for t in times:
            for seed in seeds:
                m = measure_role(role, t, seed)
                rel.append(1000.0 * (m["first_rel_db"] - int(round(t * SR))) / SR)
                rel40.append(1000.0 * (m["first_rel40_db"] - int(round(t * SR))) / SR)
                absd.append(1000.0 * (m["first_abs_db"] - int(round(t * SR))) / SR)
                raw[f"{role}@{t:g}#{seed}"] = {
                    "t": t,
                    "seed": seed,
                    "peak": m["peak"],
                    "rel_ms": rel[-1],
                    "rel40_ms": rel40[-1],
                    "abs_ms": absd[-1],
                }
        rows[role] = [float(min(rel)), float(max(rel)), float(min(rel40)), float(max(rel40)),
                      float(min(absd)), float(max(absd))]

    width = max(len(r) for r in rows)
    print(f"{'role':<{width}}  {'-60 re peak (ms)':>24}  {'-40 re peak (ms)':>24}  {'-60 dBFS abs (ms)':>24}")
    print(f"{'':<{width}}  {'min':>10} {'max':>10}    {'min':>10} {'max':>10}    {'min':>10} {'max':>10}")
    print("-" * (width + 80))
    for role in EVENT_ROLES:
        r = rows[role]
        print(f"{role:<{width}}  {r[0]:10.3f} {r[1]:10.3f}    {r[2]:10.3f} {r[3]:10.3f}    {r[4]:10.3f} {r[5]:10.3f}")

    if args.json:
        Path(args.json).write_text(json.dumps({"times": times, "seeds": seeds, "raw": raw, "rows": rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
