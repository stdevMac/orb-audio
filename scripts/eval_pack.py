#!/usr/bin/env python3
"""Measure what a game pack needs: seamless bed loops and variation sets that differ.

Loops (every one of the 13 beds). A loop file ``x`` is played twice end to end,
``y = [x, x]``, and the join at ``len(x)`` is measured:

* ``dip``    level dip at the join, dB (positive = quieter at the join). The power
             of a 200 ms window centred on the join against the mean power of the
             same window at +-0.3, 0.5, 0.7, 0.9 s, all in the 200 Hz - 10 kHz band
             (below 200 Hz a 200 ms window holds too few cycles to be a stable level).
             Target < 0.5 dB.
* ``clicks`` `orb.eval.quality.dc_and_clicks` on +-0.25 s around the join. Target 0.
* ``band``   band mismatch, dB: octave bands 125 Hz - 8 kHz, level in the 1 s after the
             join minus the 1 s before; the broadband part (mean over bands) is removed
             and the largest remaining band difference is reported. Target < 1.5 dB.

Each metric is also taken at 12 interior points of the first copy, where the audio is
continuous by construction (``ctl`` = 90th percentile of the absolute value): the
natural spread of the metric on that bed, so a join value can be read against it.

Variation sets. Each role is rendered as a set of takes; ``corr`` is the largest
normalised cross-correlation between any two takes (mono, max of |r| over lags of
+-5 ms). Target < 0.9.

``before`` is what the renderer gives today: a bed rendered by `render_spec` (edge
fades, no loop mode), and the takes `orb_variants` makes (event seed stepped by 37,
render seed stepped by 1). ``after`` (with ``--after``) is what `orb.export` writes.

    PYTHONPATH=src python scripts/eval_pack.py --json out.json
    PYTHONPATH=src python scripts/eval_pack.py --after --json out.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SR = 48000
BED_DUR = 12.0

DIP_MAX_DB = 0.5
CLICKS_MAX = 0
BAND_MAX_DB = 1.5
CORR_MAX = 0.9

# role -> event duration (s) for one take in a game pack. A footstep is one step
# (`_gait` gives a single footfall for dur < 0.47 s).
VAR_ROLES: dict[str, float] = {
    "footsteps_wood": 0.4,
    "footsteps_gravel": 0.4,
    "footsteps_metal": 0.4,
    "footsteps_snow": 0.4,
    "door_open_creak": 2.0,
    "coin_drop": 1.2,
    "coins_jingle": 1.0,
    "impact": 0.7,
    "ui_pop": 0.16,
    "click": 0.1,
    "bell": 1.4,
    "metal_clang": 1.5,
    "sword_clash": 1.2,
    "glass_break": 2.0,
    "chest_open": 2.0,
}
N_TAKES = 6
BASE_EVENT_SEED = 7


# -- loop metrics ------------------------------------------------------------


def _band_mono(y: np.ndarray, lo: float, hi: float) -> np.ndarray:
    mono = y.astype(np.float64).mean(axis=1) if y.ndim > 1 else y.astype(np.float64)
    X = np.fft.rfft(mono)
    f = np.fft.rfftfreq(len(mono), 1.0 / SR)
    X[(f < lo) | (f > hi)] = 0.0
    return np.fft.irfft(X, len(mono))


def _pow(b: np.ndarray, c: int, w: int) -> float:
    seg = b[max(0, c - w // 2) : c + w // 2]
    return float(np.mean(seg**2)) + 1e-30


OCT = (125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0)


def _bands_db(seg: np.ndarray) -> np.ndarray:
    mono = seg.astype(np.float64).mean(axis=1)
    P = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) ** 2
    f = np.fft.rfftfreq(len(mono), 1.0 / SR)
    return np.array([10 * math.log10(float(P[(f >= c / math.sqrt(2)) & (f < c * math.sqrt(2))].sum()) + 1e-30) for c in OCT])


def point_metrics(y: np.ndarray, b: np.ndarray, j: int) -> dict:
    from orb.eval.quality import dc_and_clicks

    w = int(0.2 * SR)
    ref = np.mean([_pow(b, j + s * int(o * SR), w) for o in (0.3, 0.5, 0.7, 0.9) for s in (-1, 1)])
    dip = 10 * math.log10(ref / _pow(b, j, w))
    h = int(0.25 * SR)
    clicks = int(dc_and_clicks(y[j - h : j + h], SR)["n_clicks"])
    s = int(1.0 * SR)
    d = _bands_db(y[j : j + s]) - _bands_db(y[j - s : j])
    band = float(np.max(np.abs(d - d.mean())))
    return {"dip": float(dip), "clicks": clicks, "band": band}


def loop_metrics(x: np.ndarray) -> dict:
    """Join and control metrics of loop file `x` (n, 2) played twice."""
    n = len(x)
    y = np.concatenate([x, x], axis=0).astype(np.float64)
    b = _band_mono(y, 200.0, 10000.0)
    out = point_metrics(y, b, n)
    ctl = [point_metrics(y, b, int(p)) for p in np.linspace(1.3 * SR, n - 1.3 * SR, 12)]
    for k in ("dip", "band"):
        out["ctl_" + k] = float(np.percentile([abs(c[k]) for c in ctl], 90))
    out["ctl_clicks"] = int(max(c["clicks"] for c in ctl))
    out["pass"] = bool(abs(out["dip"]) < DIP_MAX_DB and out["clicks"] <= CLICKS_MAX and out["band"] < BAND_MAX_DB)
    return out


# -- variation metric --------------------------------------------------------


def max_corr(a: np.ndarray, b: np.ndarray, lag_ms: float = 5.0) -> float:
    a = a.astype(np.float64).mean(axis=1) if a.ndim > 1 else a.astype(np.float64)
    b = b.astype(np.float64).mean(axis=1) if b.ndim > 1 else b.astype(np.float64)
    n = max(len(a), len(b))
    L = int(lag_ms * 1e-3 * SR)
    m = 1 << int(math.ceil(math.log2(n + L + 1)))
    A = np.fft.rfft(a, m)
    B = np.fft.rfft(b, m)
    r = np.fft.irfft(A * np.conj(B), m)
    r = np.concatenate([r[-L:], r[: L + 1]])
    den = math.sqrt(float(np.sum(a**2)) * float(np.sum(b**2))) + 1e-30
    return float(np.max(np.abs(r)) / den)


def set_corr(takes: list[np.ndarray]) -> float:
    return max(max_corr(a, b) for a, b in itertools.combinations(takes, 2))


# -- renders -----------------------------------------------------------------


BED_SEED = 0


def bed_spec(name: str, dur: float | None = None) -> dict:
    return {"duration": BED_DUR if dur is None else dur, "texture": name, "mood": "calm", "events": []}


def role_spec(role: str, dur: float, seed: int) -> dict:
    return {
        "duration": round(dur + 0.6, 3), "texture": "none", "mood": "neutral",
        "events": [{"role": role, "t": 0.02, "dur": dur, "gain_db": -6.0, "pan": 0.0, "seed": seed}],
    }


def beds_before(names) -> dict:
    from orb.api import render_spec

    return {nm: render_spec(bed_spec(nm), seed=BED_SEED) for nm in names}


def sets_before() -> dict:
    """The takes `orb_variants` makes today, and the render seed alone."""
    from orb.api import render_spec

    out = {}
    for role, dur in VAR_ROLES.items():
        ev = [render_spec(role_spec(role, dur, (BASE_EVENT_SEED + 37 * i) % 256), seed=i) for i in range(N_TAKES)]
        rs = [render_spec(role_spec(role, dur, BASE_EVENT_SEED), seed=i) for i in range(3)]
        out[role] = {"event_seed": set_corr(ev), "render_seed": set_corr(rs)}
    return out


def beds_after(names) -> dict:
    from orb.export import render_loop

    return {nm: render_loop(bed_spec(nm), seed=BED_SEED)[0] for nm in names}


def beds_after_raw(names) -> dict:
    """Loop mode with the loop point where the renderer puts it (no rotation)."""
    from orb.export import render_loop

    return {nm: render_loop(bed_spec(nm), seed=BED_SEED, rotate=False)[0] for nm in names}


def sets_after() -> dict:
    from orb.export import variation_set

    out = {}
    for role, dur in VAR_ROLES.items():
        takes, meta = variation_set(role_spec(role, dur, BASE_EVENT_SEED), N_TAKES)
        out[role] = {"corr": set_corr(takes), "takes": meta}
    return out


def _decode_ogg(path: Path) -> np.ndarray:
    import subprocess

    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).astype(np.float64)


def measure_pack(pack_dir: Path) -> dict:
    """The files an export wrote: every loop (WAV, and OGG decoded) and every set."""
    from orb.io import read_wav

    man = json.loads((pack_dir / "manifest.json").read_text())
    loops, sets = {}, {}
    for sid, s in man["sounds"].items():
        if s["kind"] == "loop":
            f = s["files"][0]
            x, _ = read_wav(pack_dir / f["wav"])
            loops[f"{sid}.wav"] = loop_metrics(np.asarray(x, dtype=np.float64))
            if f.get("ogg"):
                o = _decode_ogg(pack_dir / f["ogg"])
                r = loop_metrics(o)
                r["frames_match"] = bool(len(o) == f["frames"])
                loops[f"{sid}.ogg"] = r
        else:
            takes = [np.asarray(read_wav(pack_dir / f["wav"])[0], dtype=np.float64) for f in s["files"]]
            sets[sid] = {"corr": set_corr(takes) if len(takes) > 1 else 0.0, "n": len(takes)}
    return {"loops": loops, "sets": sets}


# -- report ------------------------------------------------------------------


def loop_table(res: dict) -> str:
    w = max([10] + [len(k) + 1 for k in res])
    head = f"{'bed':<{w}}{'dip dB':>8}{'clicks':>8}{'band dB':>9}   {'ctl dip':>8}{'ctl clk':>8}{'ctl band':>9}  pass"
    lines = [head, "-" * len(head)]
    for nm, r in res.items():
        lines.append(
            f"{nm:<{w}}{r['dip']:8.2f}{r['clicks']:8d}{r['band']:9.2f}   {r['ctl_dip']:8.2f}{r['ctl_clicks']:8d}"
            f"{r['ctl_band']:9.2f}  {'yes' if r['pass'] else 'NO'}"
        )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--after", action="store_true", help="measure what orb.export writes (loop mode, variation sets)")
    ap.add_argument("--beds", default=None, help="comma list of beds (default: all 13)")
    ap.add_argument("--no-sets", action="store_true", help="skip the variation sets")
    ap.add_argument("--no-rotate", action="store_true", help="with --after: keep the loop point where the renderer puts it")
    ap.add_argument("--bed-seed", type=int, default=0, help="render seed of the beds (default 0)")
    ap.add_argument("--pack", default=None, help="measure an exported pack directory (WAV and decoded OGG) instead")
    ap.add_argument("--bed-dur", type=float, default=12.0, help="bed length, s (default 12)")
    ap.add_argument("--wav-dir", default=None, help="write every loop played twice here (listening)")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    from orb.score import TEXTURES

    global BED_SEED, BED_DUR
    BED_SEED, BED_DUR = args.bed_seed, args.bed_dur

    if args.pack:
        res = measure_pack(Path(args.pack))
        print(f"PACK {args.pack}: loops as written (played twice)")
        print(loop_table(res["loops"]))
        bad = [k for k, r in res["loops"].items() if not r["pass"] or r.get("frames_match") is False]
        for k, r in res["loops"].items():
            if r.get("frames_match") is False:
                print(f"  {k}: decoded length differs from the WAV")
        print(f"\nvariation sets as written: max pairwise correlation")
        for sid, r in res["sets"].items():
            print(f"  {sid:<14}{r['n']:3d} takes {r['corr']:7.3f}  {'ok' if r['corr'] < CORR_MAX else 'NO'}")
        bad += [f"set/{k}" for k, r in res["sets"].items() if r["corr"] >= CORR_MAX]
        print()
        print("pack targets: OK" if not bad else "pack targets: FAIL " + ", ".join(bad))
        if args.json:
            Path(args.json).write_text(json.dumps(res, indent=2))
        return 0 if not bad else 1

    names = [b for b in TEXTURES if b != "none"] if args.beds is None else args.beds.split(",")
    if args.after:
        beds = beds_after_raw(names) if args.no_rotate else beds_after(names)
    else:
        beds = beds_before(names)
    loops = {nm: loop_metrics(x) for nm, x in beds.items()}
    if args.wav_dir:
        from orb.api import save_wav

        d = Path(args.wav_dir)
        d.mkdir(parents=True, exist_ok=True)
        for nm, x in beds.items():
            save_wav(np.concatenate([x, x]), d / f"{nm}_x2.wav")
    print(("AFTER" if args.after else "BEFORE") + f": loops ({BED_DUR:g} s, played twice)")
    print(loop_table(loops))
    print(f"loops passing: {sum(r['pass'] for r in loops.values())} of {len(loops)}")
    sets = {}
    if not args.no_sets:
        sets = sets_after() if args.after else sets_before()
        print()
        print(f"variation sets ({N_TAKES} takes): max pairwise correlation")
        for role, r in sets.items():
            if args.after:
                print(f"  {role:<18}{r['corr']:7.3f}  {'ok' if r['corr'] < CORR_MAX else 'NO'}")
            else:
                print(f"  {role:<18} event seed {r['event_seed']:6.3f}   render seed {r['render_seed']:6.3f}")
    problems = [f"loop/{nm}" for nm, r in loops.items() if not r["pass"]]
    if args.after:
        problems += [f"set/{r}" for r, v in sets.items() if v["corr"] >= CORR_MAX]
    print()
    print("pack targets: OK" if not problems else "pack targets: FAIL " + ", ".join(problems))
    if args.json:
        Path(args.json).write_text(json.dumps({"after": args.after, "loops": loops, "sets": sets}, indent=2))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
