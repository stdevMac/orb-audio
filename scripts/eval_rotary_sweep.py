"""Per-sound check of the rotary engine: every family x every control setting and ramp
against ALL its held-out real clips (no sampling), with what a listener would hear.

For each (family, setting) the engine renders N_SEED clips and each measure is compared
with the distribution of the same measure over every held-out real clip of the family
(in-sample families: every fit clip, marked). Measures per clip:

  hnr      harmonic-to-noise ratio (dB): power of the spectral lines standing over a
           running-median floor (31 bins of an 8192-point spectrum) vs the floor, 20 Hz-16 kHz
  hnr_g    the same per band group 20-300 / 300-1500 / 1500-5000 / 5000-16000 Hz
  mod_g    level fluctuation in 2-20 Hz (dB^2) of the four band groups (frames at 200 Hz)
  grain    the same on third-octave bands 50-1500 Hz, median over bands (flutter,
           "bubbles": narrow noise bands beating)
  wobble   2-20 Hz frequency wobble of the strongest partial (cents rms)
  bed      level of the broadband floor re the whole sound (dB): the noise / bed level
  per      median frame periodicity (the eval's tracker for the family)
  crest    peak / RMS (dB)
  f0       |log2(f0 / (held median f0 x rpm))| (octaves)
  logmel   mean log-mel distance to every held clip (dB), judged against real-real
           (fit clips vs held clips, same measure)
  fused / clap / ast   refdist fused distance (fit clips kept out of the reference),
           CLAP zero-shot top-1 = family, AST top-1 generic

A measure is flagged when the median over the seeds leaves the real clips' 10-90 %
range (logmel: > 1.25 x real-real; fused: > 0.85; f0: > 0.5 octave), with the
plain-words reading a listener would give it. Settings off the typical speed or
with a ramp are judged against the same steady real clips: a flag there means
"unlike the real recordings", which a ramp may excuse (said in the row).

    PYTHONPATH=src:scripts python scripts/eval_rotary_sweep.py [families...] --stage DIR --out OUT.json [--md OUT.md]
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import pickle
from multiprocessing import get_context

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

import eval_rotary as EV
from orb.fit import metrics as M
from orb.fit import rotary as R
from orb.render.engines import rotary as E

SR = EV.SR
N_SEED = 8
SETTINGS = (
    [("auto", {"ramp": "auto"}), ("steady", {"ramp": "steady"}), ("start", {"ramp": "start"}), ("stop", {"ramp": "stop"}),
     ("start_stop", {"ramp": "start_stop"}), ("rev", {"ramp": "rev"})]
    + [(f"rpm{r}", {"ramp": "steady", "rpm": r}) for r in (0.6, 0.8, 1.25, 1.6)]
    + [("load0.5", {"ramp": "steady", "load": 0.5}), ("load1", {"ramp": "steady", "load": 1.0}),
       ("vary0", {"ramp": "steady", "vary": 0.0}), ("vary2", {"ramp": "steady", "vary": 2.0})]
)
EDGES = (20.0, 300.0, 1500.0, 5000.0, 16000.0)
SCALARS = ("hnr", "hnr_g0", "hnr_g1", "hnr_g2", "hnr_g3", "mod_g0", "mod_g1", "mod_g2", "mod_g3", "grain", "wobble",
           "bed", "per", "crest")
# (measure, reading when the render is above the real range, reading when below)
READ = {
    "hnr": ("too pure / whistly", "hiss: broadband noise over the tones"),
    "hnr_g0": ("bass tones too pure", "bass is noise, not tone (rumble / bubbling)"),
    "hnr_g1": ("low-mid tones too pure", "low-mid hiss over the motor tones"),
    "hnr_g2": ("whine too pure", "mid-high hiss, the whine / gear lines missing"),
    "hnr_g3": ("top lines too pure", "top end is all hiss"),
    "mod_g0": ("bass wobbles / throbs (2-20 Hz)", "bass static, lifeless"),
    "mod_g1": ("low-mid wobbles (2-20 Hz)", "low-mid static"),
    "mod_g2": ("mid-high flutters (2-20 Hz)", "mid-high static"),
    "mod_g3": ("top flutters (2-20 Hz)", "top static"),
    "grain": ("grainy / bubbling bands (2-20 Hz)", "smoother than real"),
    "wobble": ("pitch warble", "pitch steadier than real"),
    "bed": ("noise bed too loud", "noise bed too quiet"),
    "per": ("more periodic than real (buzzy)", "less periodic than real (noisy)"),
    "crest": ("spiky / clicky", "flat / compressed"),
}


def _stft(x, nf, hop):
    m = 1 + (len(x) - nf) // hop
    return np.abs(np.fft.rfft(sliding_window_view(x, nf)[::hop][:m] * np.hanning(nf), axis=1)) ** 2


def _flucs(e, rate=200.0):
    L = 10 * np.log10(e + 1e-6 * e.mean() + 1e-20)
    L = L - L.mean()
    m = len(L)
    S = np.abs(np.fft.rfft(L * np.hanning(m))) ** 2 / (m * m * 0.375) * 2.0
    fm = np.fft.rfftfreq(m, 1 / rate)
    return float(S[(fm >= 2) & (fm < 20)].sum())


def measures(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=float)
    out = {}
    if not np.any(x) or len(x) < 2 * 8192:
        return {k: float("nan") for k in SCALARS}
    P = _stft(x, 2048, SR // 200)
    f = np.fft.rfftfreq(2048, 1 / SR)
    for g, (a, b) in enumerate(zip(EDGES[:-1], EDGES[1:])):
        out[f"mod_g{g}"] = _flucs(P[:, (f >= a) & (f < b)].sum(1))
    gr = []
    for c in 50.0 * 2.0 ** (np.arange(0, 15) / 3.0):
        s = (f >= c * 2 ** (-1 / 6)) & (f < c * 2 ** (1 / 6))
        if s.sum() >= 2:
            gr.append(_flucs(P[:, s].sum(1)))
    out["grain"] = float(np.median(gr))
    Q = _stft(x, 8192, 240)
    fq = np.fft.rfftfreq(8192, 1 / SR)
    sel = (fq > 20) & (fq < 4000)
    k0 = int(np.argmax(Q[:, sel].mean(0))) + int(np.argmax(sel))
    j = max(k0 - 6, 1) + np.argmax(Q[:, max(k0 - 6, 1) : k0 + 7], axis=1)
    j = np.clip(j, 1, Q.shape[1] - 2)
    r = np.arange(len(j))
    A, B, C = (np.log(Q[r, j + d] + 1e-30) for d in (-1, 0, 1))
    den = A - 2 * B + C
    off = np.divide(0.5 * (A - C), den, out=np.zeros_like(den), where=den != 0)
    fi = (j + np.clip(off, -0.5, 0.5)) * SR / 8192
    c = 1200 * np.log2(fi / np.median(fi))
    m = len(c)
    S = np.abs(np.fft.rfft((c - c.mean()) * np.hanning(m))) ** 2 / (m * m * 0.375) * 2.0
    fm = np.fft.rfftfreq(m, 1 / 200.0)
    out["wobble"] = float(np.sqrt(S[(fm >= 2) & (fm < 20)].sum()))
    Pm = Q.mean(0)
    fl = np.median(sliding_window_view(np.r_[np.full(15, Pm[0]), Pm, np.full(15, Pm[-1])], 31), axis=1)
    fl = np.minimum(fl, Pm)
    ok = (fq > 20) & (fq < 16000)
    lines = np.maximum(Pm - 2.0 * fl, 0.0)
    out["hnr"] = float(10 * np.log10(lines[ok].sum() / fl[ok].sum() + 1e-6))
    for g, (a, b) in enumerate(zip(EDGES[:-1], EDGES[1:])):
        s = (fq >= a) & (fq < b)
        out[f"hnr_g{g}"] = float(10 * np.log10(lines[s].sum() / (fl[s].sum() + 1e-30) + 1e-6))
    out["bed"] = float(10 * np.log10(fl[ok].sum() / (Pm[ok].sum() + 1e-30) + 1e-12))
    return out


def describe(x, fam):
    d = EV.describe(x, fam)
    o = measures(x)
    o.update({"per": d["per"], "crest": d["crest"], "f0": d["f0"]})
    return o


def family_sweep(stage: str, fam: str) -> dict:
    # the stage is a local scratch directory holding only pickles this function wrote (resume)
    path = os.path.join(stage, f"{fam}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)
    n = int(EV.DUR * SR)
    fit, held = R.split(fam)
    ref = held if held else fit
    H = [EV.real_clip(c) for c in ref]  # every held clip: no sampling
    F = [EV.real_clip(c) for c in fit] if held else []
    dH = [describe(x, fam) for x in H]
    f0H = float(np.nanmedian([d["f0"] for d in dH])) if any(np.isfinite(d["f0"]) for d in dH) else float("nan")
    # real-real log-mel: every fit clip vs every held clip
    rr = float(np.mean([M.logmel_distance(a, b, SR) for a in F for b in H])) if F else float("nan")
    res = {"family": fam, "in_sample": not held, "thin": R.is_thin(fam), "n_ref": len(H), "n_fit": len(fit),
           "ref_ids": [c["id"] for c in ref], "real": dH, "f0_ref": f0H, "logmel_rr": rr, "settings": {}}
    audio = {}
    for name, kw in SETTINGS:
        xs = [EV._fit(E.render(fam, n, SR, np.random.default_rng(3000 + s), **kw), n) for s in range(N_SEED)]
        ds = [describe(x, fam) for x in xs]
        rpm = float(kw.get("rpm", 1.0))
        for d in ds:
            d["f0err"] = float(abs(np.log2(d["f0"] / (f0H * rpm)))) if np.isfinite(d["f0"]) and np.isfinite(f0H) else 2.0
            d["peak"] = 0.0
        for d, x in zip(ds, xs):
            d["logmel"] = float(np.mean([M.logmel_distance(x, y, SR) for y in H]))
            d["peak"] = float(np.abs(x).max())
        res["settings"][name] = ds
        audio[name] = [x.astype(np.float32) for x in xs]
    out = {"res": res, "audio": audio}
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(out, fh)
    os.replace(tmp, path)
    return out


def flags(res: dict, name: str, ds: list[dict], extra: dict) -> list[str]:
    real = res["real"]
    out = []
    for k in SCALARS:
        rv = np.array([d[k] for d in real if np.isfinite(d[k])])
        ev = np.array([d[k] for d in ds if np.isfinite(d[k])])
        if len(rv) < 3 or not len(ev):
            continue
        lo, hi = np.percentile(rv, [10, 90])
        med = float(np.median(ev))
        if med > hi:
            out.append(f"{k} {med:.1f} > real p90 {hi:.1f}: {READ[k][0]}")
        elif med < lo:
            out.append(f"{k} {med:.1f} < real p10 {lo:.1f}: {READ[k][1]}")
    fe = float(np.median([d["f0err"] for d in ds]))
    if fe > 0.5:
        out.append(f"f0 off by {fe:.2f} oct: wrong pitch")
    lm = float(np.median([d["logmel"] for d in ds]))
    if np.isfinite(res["logmel_rr"]) and lm > EV.NEAR * res["logmel_rr"]:
        out.append(f"logmel {lm:.1f} > 1.25 x real-real {res['logmel_rr']:.1f}: wrong tone colour")
    pk = max(d["peak"] for d in ds)
    if pk > 1.0:
        out.append(f"peak {pk:.2f}: clips")
    if extra.get("fused") is not None and extra["fused"] > EV.TARGETS["fused_max"]:
        out.append(f"fused {extra['fused']:.2f} > 0.85: unlike the real references")
    if extra.get("clap") is not None and extra["clap"] < 0.5:
        out.append(f"CLAP top-1 = family on {extra['clap']:.0%} (mostly '{extra.get('clap_top')}'): heard as another machine")
    if extra.get("ast_bad"):
        out.append(f"AST top-1 generic on {extra['ast_bad']:.0%} ('{extra.get('ast_top')}')")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("families", nargs="*")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--md", default=None)
    ap.add_argument("--no-embed", action="store_true")
    a = ap.parse_args()
    from orb.render.fits import rotary as fits

    fams = a.families or [f for f in EV.COMPARE if f in fits.NAMES]
    os.makedirs(a.stage, exist_ok=True)
    with get_context("fork").Pool(a.jobs) as pool:
        outs = pool.map(functools.partial(family_sweep, a.stage), fams, chunksize=1)
    extra: dict = {}
    if not a.no_embed:
        from orb.eval.refdist import distance

        flat, where = [], []
        for o in outs:
            for k, xs in o["audio"].items():
                for x in xs:
                    flat.append(x)
                    where.append((o["res"]["family"], k))
        os.environ["OMP_NUM_THREADS"] = "3"  # the pool is done: the embedding pass alone, 3 torch threads
        A, C, top, clap_top = EV.embed_all(flat)
        for o in outs:
            fam = o["res"]["family"]
            ref = EV.COMPARE[fam][0]
            store = EV.excluding_store(ref, EV.fitted_ids(fam)) if ref is not None else None
            for k in o["audio"]:
                idx = [j for j, w in enumerate(where) if w == (fam, k)]
                tops, cts = [top[j] for j in idx], [clap_top[j] for j in idx]
                e = {"clap": float(np.mean([t == fam for t in cts])), "clap_top": max(set(cts), key=cts.count),
                     "ast_bad": float(np.mean([t in EV.BAD_AST for t in tops])), "ast_top": max(set(tops), key=tops.count)}
                if ref is not None:
                    d = distance(o["audio"][k], ref, SR, store=store, embeddings={"clap": C[idx], "ast": A[idx]})
                    e["fused"] = d.get("fused")
                extra[(fam, k)] = e
    rows, md = [], ["# Rotary per-sound check (every family x setting vs every held-out real clip)", ""]
    for o in outs:
        r = o["res"]
        tag = " IN-SAMPLE (no held-out uploaders: judged against its fit clips)" if r["in_sample"] else ""
        md += [f"## {r['family']}  ({r['n_ref']} real reference clips{tag}{', thin' if r['thin'] else ''})", "",
               "| setting | hnr | bed | grain | mod 2-20 Hz (4 groups) | wobble c | per | crest | f0 err | logmel | fused | clap | ast | listener flags |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        rq = {k: np.nanpercentile([d[k] for d in r["real"]], [10, 50, 90]) for k in SCALARS}
        md.append(f"| **real p10/50/90** | {'/'.join(f'{v:.0f}' for v in rq['hnr'])} | {'/'.join(f'{v:.0f}' for v in rq['bed'])} | "
                  f"{'/'.join(f'{v:.1f}' for v in rq['grain'])} | "
                  + " ".join(f"{rq[f'mod_g{g}'][1]:.1f}" for g in range(4))
                  + f" | {rq['wobble'][1]:.0f} | {rq['per'][1]:.2f} | {rq['crest'][1]:.1f} | - | rr {r['logmel_rr']:.1f} | | | | |")
        for name, ds in r["settings"].items():
            e = extra.get((r["family"], name), {})
            fl = flags(r, name, ds, e)
            med = {k: float(np.nanmedian([d[k] for d in ds])) for k in SCALARS + ("f0err", "logmel")}
            row = {"family": r["family"], "setting": name, "median": med, "extra": e, "flags": fl, "thin": r["thin"], "in_sample": r["in_sample"]}
            rows.append(row)
            md.append(f"| {name} | {med['hnr']:.0f} | {med['bed']:.0f} | {med['grain']:.1f} | "
                      + " ".join(f"{med[f'mod_g{g}']:.1f}" for g in range(4))
                      + f" | {med['wobble']:.0f} | {med['per']:.2f} | {med['crest']:.1f} | {med['f0err']:.2f} | {med['logmel']:.1f} | "
                      f"{EV._fmt(e.get('fused'))} | {EV._fmt(e.get('clap'))} | {e.get('ast_top', '')} | {'; '.join(fl) or 'none'} |")
        md.append("")
    flagged = [x for x in rows if x["flags"]]
    print(f"{len(rows)} sounds checked, {len(flagged)} with listener flags")
    cnt: dict = {}
    for x in rows:
        for f in x["flags"]:
            key = f.split(":", 1)[-1].strip()
            cnt[key] = cnt.get(key, 0) + 1
    md += ["## Flags by reading (count of family x setting rows)", ""] + [f"- {v:3d}  {k}" for k, v in sorted(cnt.items(), key=lambda t: -t[1])]
    for k, v in sorted(cnt.items(), key=lambda t: -t[1]):
        print(f"  {v:3d}  {k}")
    with open(a.out, "w") as fh:
        json.dump(rows, fh, indent=1, default=float)
    if a.md:
        with open(a.md, "w") as fh:
            fh.write("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
