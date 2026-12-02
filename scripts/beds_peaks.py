"""Peak and RMS of v2 beds over seeds and levels (P12 hygiene probe).

    python scripts/beds_peaks.py [bed ...] [--seeds 4]
"""

from __future__ import annotations

import argparse
from multiprocessing import Pool

import numpy as np

from orb.render import beds

SR = 48000
LEVELS = (None, "vlow", "low", "high", "vhigh")


def one(a):
    name, s, lv = a
    x = beds.build(name, 12 * SR, SR, seed=s, level=lv).out
    return name, s, lv or "default", float(np.abs(x).max()), float(np.sqrt(np.mean(x**2)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("beds", nargs="*")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    names = a.beds or list(beds.RECIPES)
    jobs = [(n, s, lv) for n in names for s in range(a.seeds) for lv in LEVELS]
    with Pool(a.jobs) as p:
        rows = p.map(one, jobs)
    for n in names:
        r = [x for x in rows if x[0] == n]
        pk = max(x[3] for x in r)
        lo = min(20 * np.log10(x[4] / beds.BED_RMS) for x in r)
        hi = max(20 * np.log10(x[4] / beds.BED_RMS) for x in r)
        knee = [f"{x[2]}/{x[1]}" for x in r if x[3] > beds.KNEE]
        print(f"{n:15s} peak {pk:.3f} rms {lo:+.2f}..{hi:+.2f} dB knee {knee or '-'}", flush=True)


if __name__ == "__main__":
    main()
