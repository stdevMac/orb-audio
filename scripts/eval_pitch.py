"""Validate the rotary pitch tracker.

Synthetic: signals with a known f0 (strong / weak / missing fundamental, odd
harmonics only, glides, firing-like pulse trains, 0 dB noise) over each
family's search range; gross (> 0.2 oct) and octave (> 0.5 oct) error rates of
the old ACF tracker (`rotary.f0_track_acf`), the new tracker (`pitch.track`)
and the slow reference (`pitch.careful`).

Real: every clip of every rotary family; per 1 s segment, the median of each
tracker's frames against `careful` on that segment (where `careful` finds a
period): the rate of octave disagreement.

    PYTHONPATH=src:scripts python scripts/eval_pitch.py [--jobs 3] [--real-max 0]
"""

from __future__ import annotations

import argparse
import json
import os
from multiprocessing import get_context

import numpy as np

from orb.fit import pitch as P
from orb.fit import rotary as R
from orb.fit import segment

SR = 48000


def _frames(x, steady, lo, hi):
    c = np.arange(R.NF // 2, max(len(x) - R.NF // 2, R.NF // 2 + 1), R.HOP)
    new, _ = P.track(x, SR, lo, hi, c, steady=steady)
    old, _ = R.f0_track_acf(x, SR, lo, hi, c, fold=steady)
    return c, new, old


def synth_job(args):
    fam, kind, seed = args
    spec = R.FAMILIES[fam]
    lo, hi, steady = spec["lo"], spec["hi"], spec["kind"] == "bed"
    rng = np.random.default_rng(seed)
    f0 = float(np.exp(rng.uniform(np.log(lo * 1.6), np.log(hi / 1.8))))
    x, f = P.synthetic(kind, f0, SR, 4.0, rng)
    c, new, old = _frames(x, steady, lo, hi)
    cs, fc, _ = P.careful(x, SR, lo, hi)
    truth = f[np.clip(c, 0, len(f) - 1)]
    return {"fam": fam, "kind": kind, "new": P.octave_class(new, truth), "old": P.octave_class(old, truth),
            "careful": P.octave_class(fc, f[np.clip(cs, 0, len(f) - 1)])}


def seg_medians(c, f, cs, half):
    out = np.full(len(cs), np.nan)
    for i, s in enumerate(cs):
        m = (c >= s - half) & (c <= s + half) & np.isfinite(f)
        if m.sum() >= 2:
            out[i] = np.median(f[m])
    return out


def real_job(args):
    fam, clip = args
    spec = R.FAMILIES[fam]
    lo, hi, steady = spec["lo"], spec["hi"], spec["kind"] == "bed"
    try:
        x = segment.load(clip["path"], SR)
    except Exception as e:  # noqa: BLE001
        return {"fam": fam, "id": clip["id"], "error": str(e)}
    x = x[: int(R.MAX_DUR * SR)]
    x = (x - x.mean()) / (np.std(x) + 1e-12)
    c, new, old = _frames(x, steady, lo, hi)
    cs, fc, _ = P.careful(x, SR, lo, hi)
    half = SR // 2
    return {"fam": fam, "id": clip["id"], "new": P.octave_class(seg_medians(c, new, cs, half), fc),
            "old": P.octave_class(seg_medians(c, old, cs, half), fc),
            "careful_voiced": float(np.mean(np.isfinite(fc))) if len(fc) else 0.0,
            "f_careful": float(np.nanmedian(fc)) if np.isfinite(fc).any() else None,
            "f_new": float(np.nanmedian(new)) if np.isfinite(new).any() else None}


def pool_rates(rows, key):
    n = np.array([r[key]["n"] for r in rows], float)
    if n.sum() == 0:
        return {"n": 0, "gross": float("nan"), "octave": float("nan")}
    g = np.array([np.nan_to_num(r[key]["gross"]) for r in rows])
    o = np.array([np.nan_to_num(r[key]["octave"]) for r in rows])
    return {"n": int(n.sum()), "gross": float(np.sum(g * n) / n.sum()), "octave": float(np.sum(o * n) / n.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--real-max", type=int, default=0, help="clips per family (0 = all)")
    ap.add_argument("--no-real", action="store_true")
    ap.add_argument("--out", default=os.path.expanduser("~/orb-work/rotary/pitch.json"))
    a = ap.parse_args()
    ctx = get_context("fork")
    fams = list(R.FAMILIES)
    sj = [(f, k, 1000 * i + s) for i, f in enumerate(fams) for k in P.KINDS for s in range(a.seeds)]
    with ctx.Pool(a.jobs) as pool:
        syn = pool.map(synth_job, sj, chunksize=4)
    report = {"synthetic": {}, "real": {}}
    print("synthetic (known f0): gross (>0.2 oct) / octave (>0.5 oct) error rate over frames")
    print(f"{'kind':14s} {'old ACF':>16s} {'new SHS':>16s} {'careful':>16s}")
    for k in P.KINDS + ("all",):
        rows = [r for r in syn if k in ("all", r["kind"])]
        line = {m: pool_rates(rows, m) for m in ("old", "new", "careful")}
        report["synthetic"][k] = line
        print(f"{k:14s} " + " ".join(f"{line[m]['gross']:7.3f}/{line[m]['octave']:.3f}  " for m in ("old", "new", "careful")))
    if not a.no_real:
        jobs = []
        for f in fams:
            cl = R.family_clips(f)
            jobs += [(f, c) for c in (cl[: a.real_max] if a.real_max else cl)]
        with ctx.Pool(a.jobs) as pool:
            real = [r for r in pool.map(real_job, jobs, chunksize=2) if "error" not in r]
        print("\nreal clips: disagreement with the careful estimate per 1 s segment, gross / octave")
        print(f"{'family':14s} {'clips':>5s} {'old ACF':>16s} {'new SHS':>16s}")
        for f in fams + ["all"]:
            rows = [r for r in real if f in ("all", r["fam"])]
            line = {m: pool_rates(rows, m) for m in ("old", "new")}
            line["clips"] = len(rows)
            report["real"][f] = line
            print(f"{f:14s} {len(rows):5d} " + " ".join(f"{line[m]['gross']:7.3f}/{line[m]['octave']:.3f}  " for m in ("old", "new")))
        report["real_clips"] = real
    with open(a.out, "w") as fh:
        json.dump(report, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
