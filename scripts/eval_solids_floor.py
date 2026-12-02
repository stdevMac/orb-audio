"""The floor-matched judge of the solids eval: a comparison reading, never part of a sound.

    PYTHONPATH=src python scripts/eval_solids_floor.py EV OUT.json [--threads 4] [PRESET ...]

EV is a pass of `eval_solids_full` (its `<kind>_<key>.pkl` job files and their `.emb.pkl`). A recording carries
its room and its microphone: a noise floor some tens of dB under its peak. A render is silent between and after
its contacts. Both judges (refdist and CLAP) hear that difference as well as the sound's own, so part of a gap
can be the floor and not the object. This script measures how much.

For every render (the audio the judges saw: `refdist.clip_for_embedding`, 48 kHz mono, peak 0.5) and the
recording it was rendered against (same index, same length before trimming):

    floor(x)   mean power spectrum of the quietest 10 % of the STFT frames (NFFT 2048, hop 480)
    added      stationary Gaussian noise of power spectrum max(0, floor(recording) - floor(render)), per bin
    matched    render + added, peak back to 0.5

then, both readings on the same path (the emb audio, so `plain` here is not the full eval's number):

    fused      refdist `store.score(refclass, features, E={"clap": ...})["fused"]`, plain and matched
    clap       CLAP cosine of each render to the centroid of the set's recordings, median, plain and matched
    added_db   level of the added noise re the render's peak (median), and the two floors (dB re peak)

The added noise is only ever measured; nothing of it reaches the engine or a shipped render.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]

SR = 48000
NFFT, HOP = 2048, 480
QUIET = 0.10
WIN = np.hanning(NFFT)


def _frames(x: np.ndarray) -> np.ndarray:
    if len(x) < NFFT:
        x = np.r_[x, np.zeros(NFFT - len(x))]
    m = 1 + (len(x) - NFFT) // HOP
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(m)[:, None]
    return np.abs(np.fft.rfft(x[idx] * WIN, axis=1)) ** 2


def floor(x: np.ndarray) -> np.ndarray:
    """Mean STFT power spectrum of the quietest QUIET of the frames."""
    P = _frames(np.asarray(x, dtype=np.float64))
    e = P.sum(axis=1)
    k = max(1, int(np.ceil(QUIET * len(e))))
    return P[np.argsort(e)[:k]].mean(axis=0)


def shaped_noise(P_add: np.ndarray, n: int, rng) -> np.ndarray:
    """Gaussian noise of n samples whose STFT power per bin (this STFT) is P_add."""
    L = max(n, NFFT)
    f_stft = np.fft.rfftfreq(NFFT, 1.0 / SR)
    f = np.fft.rfftfreq(L, 1.0 / SR)
    H = np.sqrt(np.interp(f, f_stft, P_add) / float(np.sum(WIN**2)))
    return np.fft.irfft(np.fft.rfft(rng.standard_normal(L)) * H, L)[:n]


def matched(y: np.ndarray, x_real: np.ndarray, rng) -> tuple[np.ndarray, float, float, float]:
    """(render with the floor gap filled, peak 0.5; added noise dB re peak; render floor; real floor, dB re peak)."""
    y = np.asarray(y, dtype=np.float64)
    Fr, Fe = floor(x_real), floor(y)
    add = np.maximum(Fr - Fe, 0.0)
    z = shaped_noise(add, len(y), rng)
    pk = float(np.abs(y).max()) + 1e-12

    def db(P, ref):  # mean power per sample of a stationary signal of STFT power P, re a peak
        return 10.0 * np.log10(max(float(P.sum()) / NFFT / float(np.sum(WIN**2)) * 2.0, 1e-30) / ref**2)

    out = y + z
    return (0.5 * out / (float(np.abs(out).max()) + 1e-9)).astype(np.float32), db(add, pk), db(Fe, pk), \
        db(Fr, float(np.abs(x_real).max()) + 1e-12)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ev")
    ap.add_argument("out")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("presets", nargs="*")
    a = ap.parse_args()

    import torch

    import eval_quality as eq
    from orb.eval import refdist

    torch.set_num_threads(a.threads)
    cm, cp = eq._load_clap()
    store = refdist.get_store()

    def clap(xs):
        xs = [x if len(x) >= SR // 10 else np.r_[x, np.zeros(SR // 10 - len(x), np.float32)] for x in xs]
        return eq._clap_embed(cm, cp, xs).numpy().astype(np.float32)

    def fused(ref, xs, E):
        kind = store.info(ref)["kind"]
        X = [refdist.clip_features(np.asarray(x, dtype=np.float64), SR, kind) for x in xs]
        ok = [i for i, x in enumerate(X) if len(x)]
        if not ok:
            return None
        return store.score(ref, np.concatenate([X[i] for i in ok]), n_clips=len(ok), E={"clap": E[ok]}).get("fused")

    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for p in sorted(glob.glob(os.path.join(a.ev, "*.pkl"))):
        if p.endswith(".emb.pkl") or not os.path.exists(p[:-4] + ".emb.pkl"):
            continue
        # the eval's own job files, written by eval_solids_full on the same box (never downloaded data)
        job = pickle.load(open(p, "rb"))
        emb = pickle.load(open(p[:-4] + ".emb.pkl", "rb"))
        Er = emb["real"][0]
        cen = Er.mean(axis=0)
        cen = cen / (np.linalg.norm(cen) + 1e-12)
        xr = job["real"]["emb"]
        for name, P in job["presets"].items():
            if a.presets and name not in a.presets:
                continue
            key = f"{job['kind']}_{job['key']}|{name}"
            if key in res or not P.get("refclass") or not len(xr):
                continue
            ys = [np.asarray(y, dtype=np.float32) for y in P["emb"]]
            rng = np.random.default_rng(12345)
            mm = [matched(y, xr[g % len(xr)], rng) for g, y in enumerate(ys)]
            ym = [m[0] for m in mm]
            Ep, Em = clap(ys), clap(ym)
            row = {"kind": job["kind"], "cell": job["key"], "preset": name, "refclass": P["refclass"], "n": len(ys),
                   "fused_plain": fused(P["refclass"], ys, Ep), "fused_fm": fused(P["refclass"], ym, Em),
                   "clap_plain": float(np.median(Ep @ cen)), "clap_fm": float(np.median(Em @ cen)),
                   "added_db": float(np.median([m[1] for m in mm])),
                   "floor_render_db": float(np.median([m[2] for m in mm])),
                   "floor_real_db": float(np.median([m[3] for m in mm]))}
            res[key] = row
            print(json.dumps(row), flush=True)
            with open(a.out + ".tmp", "w") as fh:
                json.dump(res, fh, indent=1)
            os.replace(a.out + ".tmp", a.out)
    print(f"{len(res)} rows in {a.out}")


if __name__ == "__main__":
    main()
