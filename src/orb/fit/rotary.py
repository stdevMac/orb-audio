"""Fitting the rotary engine: machines whose sound is driven by a turning shaft.

A rotating machine is a periodic source (firing, blade pass, commutator,
gear mesh) at a rate that follows the shaft, filtered by a body that does not
change size, plus noise (air, combustion, bearings, contact) that pulses with
the cycle and wanders slowly. This module measures, per machine family, from
open recordings (FSD50K, CC0 / CC-BY only):

trajectory   f0 over time (frame autocorrelation, octave errors repaired):
             its typical value and range, drift and cycle-to-cycle jitter,
             the shapes of start-ups, spin-downs and revs (first-order
             time constants), and how often each happens.
harmonics    the level of each harmonic per frame, explained as
             body(k f0) + source(k) + gain(f0): the body envelope on a log
             frequency grid (its peaks are the housing modes), the source's
             order profile, and how level and spectral tilt move with speed.
             Fitted jointly over every frame of every clip of the family, so
             frames at different speeds separate the body from the source.
noise        what is not harmonic, per ERB band (the noise-to-harmonic
             ratio by band), how it pulses with the cycle (`cyd` / `cyp`), its
             slow modulation spectrum in four band groups, and how it grows
             with speed.
whine        tonal partials at non-integer orders of f0 (gear mesh, a second
             shaft) that stay order-locked.
load         dips of speed under load (a drill biting, a saw cutting): droop,
             level and tilt change.

`build(family)` pools the clips of a family into a preset (numbers only)
written to `render/fits/rotary/<family>.py`; `render/engines/rotary.py`
renders it. Offline only: scipy and files are allowed here.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import zlib

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import resample_poly

from ..render.engines import core
from . import SR, pack, pulse, segment
from . import texture as tx

CACHE = os.path.expanduser("~/orb-work/rotary/cache")
OUT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "render", "fits", "rotary")
REFS = os.path.expanduser("~/orb-work/refs/fsd50k")
VERSION = 11  # bump to invalidate the per-clip cache (6: SHS pitch tracker, pulse model; 7: phase-locked cycles, cycle spectra, coast and noise-shift laws; 8: per-cycle peak distributions, per-family tracker; 10: slow modulation on the steadiest window by speed; 11: whine also on lone whole-order slot / gear lines)

NF = 8192  # analysis frame (170 ms: resolves 6 Hz)
HOP = 2048
K = 64  # harmonics measured
EF = np.geomspace(20.0, 16000.0, 41)  # the body envelope's grid
MAX_DUR = 20.0
GROUP_EDGES = (300.0, 1500.0, 5000.0)  # four band groups of the slow modulation
MOD_RATES = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)  # octave bands of modulation rate (Hz)

# family -> how its clips are chosen and searched.
#   classes   reference classes of the manifest (`classes`) whose clips it takes
#   title     regex the clip title must match (None: any)
#   not_title regex the title must not match
#   ids       explicit clip ids (thin families)
#   lo, hi    f0 search range (Hz)
#   kind      "bed" (runs steadily) or "event" (starts, revs, cuts, stops)
#   nominal   quantile of the clips' log speed taken as the nominal one (default 0.5, the median)
#   blades    fit the blade pass as its own order (`pool`: the strongest order well above its neighbours)
#   source    "pulse" (a firing source: pulse train, `fit.pulse`), "auto" (pulse when the fitted
#             waveform is impulsive, PULSE_PEAK_DB) or "harmonic" (default)
#   tracker   f0 tracker: "shs" (`fit.pitch`, default) or "acf" (the first one), chosen per
#             family by octave disagreement with the careful offline estimate on real clips
#             (`scripts/eval_pitch.py`, old/new): engine_idle .28/.30, engine_rev .35/.36,
#             motor .23/.49, chainsaw .20/.35, hair_dryer .00/.04 keep ACF;
#             drill .42/.33, vacuum .48/.23, lawn_mower .27/.26, toothbrush .17/.07,
#             circular_saw .45/.21, helicopter .26/.24, blender .38/.24 take SHS.
#             fan (.29/.31, a tie there) keeps ACF although over its 93 clips the strongest
#             line of the long-term spectrum sits at a median 2.0x the ACF track (1.03x SHS):
#             the ACF fit (f0 33.6 Hz) puts its energy on harmonics 2-3 (67 / 101 Hz) and holds
#             the rpm law; an SHS fit (f0 52.4 Hz from 21 voiced clips) came out 42 dB weaker in
#             its harmonics, a fixed housing mode near 85 Hz took over and the rpm law failed
#             (f0 31.6 41.9 86.3 65.5 41.7 Hz at rpm .6-1.6). Open: see docs/internal/rotary-results.md
FAMILIES: dict[str, dict] = {
    "engine_idle": {"classes": ["engine_idle"], "lo": 12.0, "hi": 160.0, "kind": "bed", "source": "pulse", "tracker": "acf"},
    "engine_rev": {"classes": ["engine_rev"], "lo": 15.0, "hi": 400.0, "kind": "event", "source": "pulse", "tracker": "acf"},
    "fan": {"classes": ["fan"], "lo": 12.0, "hi": 400.0, "kind": "bed", "tracker": "acf", "blades": True},
    "drill": {"classes": ["drill"], "lo": 25.0, "hi": 900.0, "kind": "event", "source": "auto"},
    "vacuum": {"classes": ["vacuum"], "lo": 30.0, "hi": 1000.0, "kind": "bed"},
    # "motor" was a mixed bag (fused 0.93): split by `scripts/cluster_rotary.py motor` (k-means on
    # log f0, spectral centroid / slope, HNR, periodicity of the fit clips; k = 2 by silhouette,
    # 0.28). Dropped: the two clips far from both centres (392983, 348851) and the clips of
    # cluster 1 that are not motors (163591-3 cash-register printing, 341203 a train).
    "motor_hum": {"ids": ["253628", "340633", "267102", "340711", "348852", "267093", "340718", "85458"],
                  "lo": 20.0, "hi": 900.0, "kind": "bed", "tracker": "acf"},  # mains-locked hum: compressors, crane, microwave
    "motor_small": {"ids": ["209215", "22437", "91516", "91517", "28008", "395820", "267089", "258049"],
                    "lo": 20.0, "hi": 900.0, "kind": "bed", "tracker": "acf"},  # small brushed motors: screwdriver, shaver, pump, sander
    "lawn_mower": {"classes": ["lawn_mower"], "lo": 12.0, "hi": 300.0, "kind": "bed", "source": "pulse"},
    # chainsaw clips split between idling (23-67 Hz by the eval's tracker) and cutting (180-310 Hz);
    # the held clips cut (median 219 Hz) and a chainsaw is heard cutting: nominal at the 0.75 quantile
    # (the median, 83 Hz, sat between the two and was heard as a blender)
    "chainsaw": {"classes": ["chainsaw"], "lo": 15.0, "hi": 400.0, "kind": "event", "source": "pulse", "tracker": "acf",
                 "nominal": 0.75},
    "toothbrush": {"classes": ["toothbrush", "motor"], "title": r"electr|sonic", "lo": 40.0, "hi": 600.0, "kind": "bed", "source": "pulse"},
    "circular_saw": {"classes": ["sawing", "power_tool", "motor"], "title": r"circular|table saw|mitre|miter|radial ?arm",
                     "lo": 25.0, "hi": 900.0, "kind": "event"},
    "helicopter": {"classes": ["helicopter"], "lo": 8.0, "hi": 120.0, "kind": "bed", "source": "pulse",
                   "not_title": r"triumph|emergency|air plane|motory|arribab|chime"},
    "blender": {"ids": ["31633", "178493", "178399", "346170"], "lo": 25.0, "hi": 900.0, "kind": "bed"},
    "hair_dryer": {"ids": ["277505"], "lo": 25.0, "hi": 900.0, "kind": "bed", "tracker": "acf"},
}
MIN_CLIP = 1.5  # s


# -- clips -----------------------------------------------------------------------------


def manifest(refs: str = REFS) -> list[dict]:
    with open(os.path.join(refs, "manifest.jsonl")) as fh:
        man = [json.loads(line) for line in fh if line.strip()]
    for m in man:
        m.setdefault("path", os.path.join(refs, "clips", f"{m['id']}.wav"))
    return man


def held_out_source(uploader: str) -> bool:
    """Leave-sources-out split: an uploader's clips are all held out or all fitted (a quarter held out)."""
    return hashlib.md5(("rotary:" + str(uploader)).encode()).digest()[0] % 4 == 0


def family_clips(name: str, man: list[dict] | None = None) -> list[dict]:
    """Every open clip of a family (CC0 / CC-BY, long enough), in manifest order."""
    import re

    spec = FAMILIES[name]
    man = man if man is not None else manifest()
    out = []
    for m in man:
        if m.get("license") not in pack.OPEN_LICENCES or float(m.get("duration", 0.0)) < MIN_CLIP:
            continue
        if "ids" in spec:
            if str(m["id"]) not in spec["ids"]:
                continue
        else:
            if not set(spec["classes"]) & set(m.get("classes", ())):
                continue
            t = m.get("title", "").lower()
            if spec.get("title") and not re.search(spec["title"], t):
                continue
            if spec.get("not_title") and re.search(spec["not_title"], t):
                continue
        out.append(m)
    return out


def split(name: str, man: list[dict] | None = None) -> tuple[list[dict], list[dict]]:
    """(clips to fit from, held-out clips): whole uploaders held out. A family
    with fewer than 8 clips or 4 uploaders is fitted from all and has no held-out set."""
    cl = family_clips(name, man)
    if len(cl) < 8 or len({c["uploader"] for c in cl}) < 4:
        return cl, []
    return [c for c in cl if not held_out_source(c["uploader"])], [c for c in cl if held_out_source(c["uploader"])]


def is_thin(name: str, man: list[dict] | None = None) -> bool:
    """A family too thin to judge: fewer than 3 uploaders, or no held-out set.
    Its preset is marked `thin`; the eval lists it apart and does not count it."""
    cl = family_clips(name, man)
    fit, held = split(name, man)
    return len({c["uploader"] for c in cl}) < 3 or not held


# -- analysis --------------------------------------------------------------------------


_WCACHE: dict = {}


def band_weights(nbin: int, sr: int, bands: int = core.N_BANDS) -> np.ndarray:
    """(nbin, bands) squared half-cosine ERB weights on an rfft grid (sum to 1 over bands)."""
    key = (nbin, sr, bands)
    if key not in _WCACHE:
        f = np.linspace(0.0, sr / 2.0, nbin)
        e = core.hz_to_erb(f)
        ec = np.linspace(core.hz_to_erb(core.F_LO), core.hz_to_erb(core.F_HI), bands)
        de = ec[1] - ec[0]
        W = np.zeros((nbin, bands))
        for b in range(bands):
            u = (e - ec[b]) / de
            w = np.where(np.abs(u) < 1.0, np.cos(0.5 * np.pi * np.clip(u, -1.0, 1.0)), 0.0)
            if b == 0:
                w = np.where(u < 0.0, np.clip((f - 20.0) / 10.0, 0.0, 1.0), w)
            if b == bands - 1:
                w = np.where(u > 0.0, 1.0, w)
            W[:, b] = w**2
        _WCACHE[key] = W
    return _WCACHE[key]


def f0_track(x: np.ndarray, sr: int, lo: float, hi: float, centres: np.ndarray, fold: bool = False, tracker: str = "shs"):
    """f0 (Hz, NaN where unvoiced) and periodicity at sample positions `centres`.

    f0 from `pitch.track` (subharmonic summation + Viterbi, validated by
    `scripts/eval_pitch.py`); `fold` (a steadily running machine) doubles its
    continuity cost. Periodicity is the old measure, unchanged: the best
    normalised autocorrelation peak in the period range (`f0_track_acf`)."""
    from . import pitch

    if tracker == "acf":
        # families where the first tracker agrees better with the careful offline estimate
        # on real clips (`scripts/eval_pitch.py`; FAMILIES[...]["tracker"])
        f0, _ = f0_track_acf(x, sr, lo, hi, centres, fold=fold)
    else:
        f0, _ = pitch.track(x, sr, lo, hi, centres, steady=fold)
    _, per = f0_track_acf(x, sr, lo, hi, centres, fold=False)
    return f0, per


def f0_track_acf(x: np.ndarray, sr: int, lo: float, hi: float, centres: np.ndarray, fold: bool = False):
    """The first tracker (kept for comparison and for the periodicity measure).
    f0 (Hz, NaN where unvoiced) and periodicity at sample positions `centres`,
    by normalised autocorrelation of 6 kHz frames; the shortest period whose
    peak is within 10 % of the best wins, then octave jumps against the
    running median are folded back."""
    ds = max(1, sr // 6000)
    y = resample_poly(x, 1, ds) if ds > 1 else x
    fs = sr / ds
    w = int(max(4.0 / lo, 0.08) * fs)
    l0 = max(2, int(fs / hi))
    l1 = min(int(fs / lo) + 2, int(0.7 * w))
    c = (np.asarray(centres) / ds).astype(int)
    pad = np.r_[np.zeros(w), y, np.zeros(w)]
    idx = c[:, None] + w - w // 2 + np.arange(w)[None, :]
    F = pad[idx]
    F = (F - F.mean(axis=1, keepdims=True)) * np.hanning(w)[None, :]
    nfft = core.fast_len(2 * w)
    S = np.abs(np.fft.rfft(F, nfft, axis=1)) ** 2
    fr = np.fft.rfftfreq(nfft, 1.0 / fs)
    S[:, fr < 0.6 * lo] = 0.0
    ac = np.fft.irfft(S, nfft, axis=1)[:, :w]
    win_ac = np.fft.irfft(np.abs(np.fft.rfft(np.hanning(w), nfft)) ** 2, nfft)[:w]
    ac = ac / np.maximum(ac[:, :1], 1e-20) / np.maximum(win_ac / win_ac[0], 0.05)[None, :]
    f0 = np.full(len(c), np.nan)
    per = np.zeros(len(c))
    seg = ac[:, l0:l1]
    if seg.shape[1] < 3:
        return f0, per
    pk = (seg[:, 1:-1] > seg[:, :-2]) & (seg[:, 1:-1] >= seg[:, 2:])
    # candidates per frame: ACF peaks within 70 % of the best; the shortest period
    # within 10 % of the best gets a small bonus (a period and its multiples score alike)
    cands: list = []
    for i in range(len(c)):
        p = np.nonzero(pk[i])[0] + 1
        if not len(p):
            cands.append(None)
            continue
        v = seg[i, p]
        best = float(v.max())
        if best < 0.3:
            cands.append(None)
            continue
        keep = np.nonzero(v >= 0.7 * best)[0][:6]
        first = int(np.nonzero(v >= 0.9 * best)[0][0])
        fl, sc = [], []
        for q in keep:
            j = int(p[q])
            a, b_, cc = seg[i, j - 1], seg[i, j], seg[i, j + 1]
            d = a - 2 * b_ + cc
            off = 0.5 * (a - cc) / d if d != 0 else 0.0
            fl.append(np.log2(fs / (l0 + j + float(np.clip(off, -0.5, 0.5)))))
            sc.append(float(v[q]) + (0.05 if q == first else 0.0))
        cands.append((np.asarray(fl), np.asarray(sc), best))
    # Viterbi over the voiced frames: score minus 0.8 per octave of jump
    vi = [i for i in range(len(c)) if cands[i] is not None]
    if not vi:
        return f0, per
    acc = cands[vi[0]][1].copy()
    back = []
    for a_, b_ in zip(vi[:-1], vi[1:]):
        fa, (fb, sb, _) = cands[a_][0], cands[b_]
        tot = acc[None, :] - 3.0 * np.abs(fb[:, None] - fa[None, :])
        j = np.argmax(tot, axis=1)
        back.append(j)
        acc = tot[np.arange(len(fb)), j] + sb
    path = [int(np.argmax(acc))]
    for j in reversed(back):
        path.append(int(j[path[-1]]))
    path.reverse()
    for i, q in zip(vi, path):
        f0[i] = 2.0 ** cands[i][0][q]
        per[i] = float(np.clip(cands[i][2], 0.0, 1.0))
    if fold:
        # a machine running steadily: frames at 2, 3, 4 times (or a half, a third) of the
        # clip's dominant rate are the tracker picking another harmonic; fold them back
        v = np.isfinite(f0)
        if v.sum() > 5:
            lf = np.log2(f0[v])
            hist, edges = np.histogram(lf, bins=np.arange(lf.min() - 0.05, lf.max() + 0.1, 0.05), weights=per[v])
            dom = float(edges[np.argmax(hist)] + 0.025)
            for ratio in (2.0, 3.0, 4.0, 0.5, 1.0 / 3.0):
                o = np.log2(ratio)
                bad = np.abs(lf - dom - o) < 0.04
                lf[bad] -= o
            f0[v] = 2.0**lf
    return f0, per


def stft(x: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """Hann-windowed magnitude frames (frames x NF/2+1) at sample positions `centres`."""
    pad = np.r_[np.zeros(NF), x, np.zeros(NF)]
    idx = centres[:, None] + NF - NF // 2 + np.arange(NF)[None, :]
    return np.abs(np.fft.rfft(pad[idx] * np.hanning(NF)[None, :], axis=1))


def harmonic_frames(M: np.ndarray, f0: np.ndarray, sr: int):
    """Per frame: refined f0, harmonic amplitudes (frames x K, NaN where not
    clear of the local noise by 6 dB, or above 0.45 sr) and the per-bin power
    with the harmonics' share removed (the noise)."""
    win = np.hanning(NF)
    s1, s2 = float(win.sum()), float(np.sum(win**2))
    df = sr / NF
    nb = M.shape[1]
    P = 2.0 * M**2 / (NF * s2)  # per-bin power: a sinusoid's bins sum to A^2 / 2
    A = np.full((len(M), K), np.nan)
    fr = np.full(len(M), np.nan)
    noise = P.copy()
    for i in range(len(M)):
        if not np.isfinite(f0[i]):
            continue
        g = max(3, int(0.5 * f0[i] / df) | 1)
        loc = median_filter(M[i], size=g, mode="nearest") if g < nb else np.full(nb, np.median(M[i]))
        ests, wts = [], []
        for k in range(1, K + 1):
            f = k * f0[i]
            if f > 0.45 * sr:
                break
            c0 = f / df
            r = max(1, int(0.015 * c0))
            a, b = max(1, int(round(c0)) - r), min(nb - 2, int(round(c0)) + r)
            if b < a:
                break
            j = a + int(np.argmax(M[i, a : b + 1]))
            if M[i, j] < 2.0 * loc[j]:
                continue
            la, lb, lc = np.log(M[i, j - 1] + 1e-20), np.log(M[i, j] + 1e-20), np.log(M[i, j + 1] + 1e-20)
            d = la - 2 * lb + lc
            off = 0.5 * (la - lc) / d if d != 0 else 0.0
            off = float(np.clip(off, -0.5, 0.5))
            amp = np.exp(lb - 0.25 * (la - lc) * off) * 2.0 / s1
            A[i, k - 1] = amp
            ests.append((j + off) * df / k)
            wts.append(amp)
            # the harmonic's bins leave the noise (down to the local floor)
            lo_, hi_ = max(0, j - 2), min(nb, j + 3)
            noise[i, lo_:hi_] = np.minimum(noise[i, lo_:hi_], 2.0 * loc[lo_:hi_] ** 2 / (NF * s2))
        if wts:
            w_ = np.asarray(wts)
            fr[i] = float(np.sum(np.asarray(ests) * w_) / np.sum(w_)) if len(wts) > 2 else f0[i]
    return fr, A, noise, P


def _excursions(z: np.ndarray, thr: float, min_len: int):
    """Runs where z > thr, at least min_len frames: list of (start, end)."""
    on = np.r_[False, z > thr, False]
    d = np.diff(on.astype(int))
    s, e = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    return [(int(a), int(b)) for a, b in zip(s, e) if b - a >= min_len]


def _t63(t: np.ndarray, v: np.ndarray) -> float:
    """Time for v (starting at v[0]) to cover 63 % of its way to v[-1]."""
    if len(v) < 3 or v[-1] == v[0]:
        return float("nan")
    u = (v - v[0]) / (v[-1] - v[0])
    i = np.nonzero(u >= 0.632)[0]
    return float(t[i[0]] - t[0]) if len(i) else float("nan")


def analyse(x: np.ndarray, sr: int, lo: float, hi: float, fold: bool = False, tracker: str = "shs") -> dict:
    """Everything the family fit needs from one clip (normalised to unit RMS)."""
    x = np.asarray(x, dtype=float)
    if len(x) > MAX_DUR * sr:
        s = (len(x) - int(MAX_DUR * sr)) // 2
        x = x[s : s + int(MAX_DUR * sr)]
    x = x - x.mean()
    rms = float(np.sqrt(np.mean(x**2)))
    if rms <= 0:
        return {"error": "silent"}
    x = x / rms
    centres = np.arange(NF // 2, max(len(x) - NF // 2, NF // 2 + 1), HOP)
    t = centres / sr
    f0, per = f0_track(x, sr, lo, hi, centres, fold, tracker)
    M = stft(x, centres)
    W = band_weights(M.shape[1], sr)
    fr, A, noise, P = harmonic_frames(M, f0, sr)
    Pb = P @ W  # frames x bands: total power
    Nb = noise @ W  # the noise part
    lvl = 10 * np.log10(np.sum(P, axis=1) + 1e-12)
    top = float(np.percentile(lvl, 95))
    act = lvl > top - 25.0
    fc = core.band_centers()
    lf = np.log2(fc / 1000.0)
    Lb = 10 * np.log10(Pb + 1e-12)
    keep = Lb > (Lb.max(axis=1, keepdims=True) - 50.0)
    tilt = np.array([np.polyfit(lf[k_], Lb[i, k_], 1)[0] if k_.sum() > 5 else np.nan for i, k_ in enumerate(keep)])
    voiced = act & np.isfinite(fr)
    out: dict = {"dur": len(x) / sr, "voiced": float(np.mean(voiced[act])) if act.any() else 0.0,
                 "per": float(np.median(per[act])) if act.any() else 0.0}
    out["t"], out["f0"], out["lvl"], out["tilt"], out["act"] = t, np.where(voiced, fr, np.nan), lvl, tilt, act
    # long-term spectra over the active frames (power means, dB re the clip)
    pa = act if act.sum() > 2 else np.ones(len(lvl), bool)
    out["band"] = 10 * np.log10(np.mean(Pb[pa], axis=0) + 1e-12)
    out["noise"] = 10 * np.log10(np.mean(Nb[pa], axis=0) + 1e-12)
    out["crest"] = float(20 * np.log10(np.max(np.abs(x)) + 1e-12))
    if voiced.sum() < 4:
        return out
    fv = fr[voiced]
    out["f0_med"] = float(np.median(fv))
    out["f0_q"] = np.percentile(np.log2(fv), [5, 25, 50, 75, 95])
    # harmonic samples for the body / source / gain fit (at most 80 frames)
    vi = np.nonzero(voiced)[0]
    sel = vi[np.unique(np.linspace(0, len(vi) - 1, min(80, len(vi))).astype(int))]
    rows = []
    for i in sel:
        for k in range(K):
            if np.isfinite(A[i, k]):
                rows.append((fr[i], k + 1, 20 * np.log10(A[i, k])))
    out["hrows"] = np.asarray(rows) if rows else np.zeros((0, 3))
    # harmonic share by band: total minus noise over voiced frames
    hb = np.maximum(np.mean(Pb[voiced], axis=0) - np.mean(Nb[voiced], axis=0), 1e-12)
    out["harm_band"] = 10 * np.log10(hb)
    out["noise_v"] = 10 * np.log10(np.mean(Nb[voiced], axis=0) + 1e-12)
    # level and tilt against speed (within the clip)
    lf0 = np.log2(fv)
    if np.percentile(lf0, 90) - np.percentile(lf0, 10) >= 0.25:
        out["gain_oct"] = float(np.polyfit(lf0, lvl[voiced], 1)[0])
        tv = tilt[voiced]
        ok = np.isfinite(tv)
        if ok.sum() > 5:
            out["tilt_oct"] = float(np.polyfit(lf0[ok], tv[ok], 1)[0])
        nz = 10 * np.log10(np.sum(Nb[voiced], axis=1) + 1e-12)
        out["noise_oct"] = float(np.polyfit(lf0, nz, 1)[0])
        # how far the noise spectrum moves (octaves of its power centroid per octave of speed)
        cen = (Nb[voiced] @ np.log2(fc)) / np.maximum(np.sum(Nb[voiced], axis=1), 1e-20)
        out["nshift"] = float(np.polyfit(lf0, cen, 1)[0])
    # whine: peaks of the order spectrum at non-integer orders
    out["whine"] = order_peaks(M[voiced], fr[voiced], sr)
    # trajectory events
    out.update(trajectory(t, out["f0"], lvl, tilt, act))
    # the cycle: jitter, shimmer, drift, harmonic phases and the pulsing of the noise, on the steadiest 6 s
    out.update(cycle_stats(x, sr, t, out["f0"], voiced))
    # the pitch-synchronous pulse model (used by the firing families, `FAMILIES[...]["source"]`)
    try:
        out["pulse"] = pulse.analyse(x, sr, t, out["f0"], voiced)
    except Exception as exc:  # noqa: BLE001 (a clip that cannot be cut into cycles has no pulse model)
        out["pulse"] = {"error": repr(exc)}
    # slow modulation of the noise in four band groups, on the steadiest window: over the
    # whole clip it also holds the level changes of its revs, bites, starts and stops, which
    # the engine makes on its own from the fitted schedule (counting them twice gave
    # steady renders with +9 dB level swings and full-scale peaks)
    w = steady_frames(t, out["f0"], voiced)
    a_, b_ = (0, len(x)) if w is None else (max(0, int(t[w[0]] * sr - NF // 2)), min(len(x), int(t[w[0] + w[1] - 1] * sr + NF // 2)))
    out["steady_span"] = [a_, b_]
    seg = x[a_:b_] if b_ - a_ >= 4 * sr else x
    out["mod"] = slow_modulation(seg, sr, out["f0_med"])
    return out


def order_peaks(M: np.ndarray, f0: np.ndarray, sr: int, top_order: float = 48.0) -> list:
    """[(order, dB re the harmonics' mean)] of tonal peaks between harmonics that stay order-locked."""
    if len(M) < 3:
        return []
    df = sr / NF
    o = np.arange(0.5, top_order, 0.02)
    acc, cnt = np.zeros(len(o)), np.zeros(len(o))
    for i in range(len(M)):
        f = o * f0[i]
        ok = f < 0.45 * sr
        v = np.interp(f[ok] / df, np.arange(M.shape[1]), 20 * np.log10(M[i] + 1e-12))
        acc[ok] += v
        cnt[ok] += 1
    good = cnt >= max(3, 0.5 * len(M))
    if good.sum() < 50:
        return []
    S = np.where(good, acc / np.maximum(cnt, 1), np.nan)
    base = median_filter(np.nan_to_num(S, nan=-200.0), size=201, mode="nearest")  # +-2 orders
    frac = np.abs(o - np.round(o))
    harm = np.array([np.nanmax(S[(np.abs(o - k) < 0.06)]) if k <= top_order else np.nan for k in range(1, 9)])
    href = float(np.nanmean(harm)) if np.isfinite(harm).any() else float(np.nanmax(S))
    out = []
    for j in range(1, len(o) - 1):
        if not good[j] or frac[j] < 0.12:
            continue
        if S[j] >= S[j - 1] and S[j] >= S[j + 1] and S[j] - base[j] > 10.0:
            out.append((float(o[j]), float(S[j] - href)))
    # slot / gear lines on whole orders: a harmonic from the 4th up standing >= 10 dB over the
    # harmonics two either side of it (a drill's or a motor's whine sits on a whole order of the
    # shaft as often as between; the smooth source + body law cannot make such a lone line)
    hk = np.array([np.nanmax(S[np.abs(o - k) < 0.06]) if np.any(good & (np.abs(o - k) < 0.06)) else np.nan
                   for k in range(1, int(top_order))])
    for k in range(4, len(hk) - 1):
        nb = hk[[i for i in (k - 3, k - 2, k, k + 1) if i < len(hk)]]
        if np.isfinite(hk[k - 1]) and np.isfinite(nb).sum() >= 3 and hk[k - 1] - np.nanmean(nb) >= 10.0:
            out.append((float(k), float(hk[k - 1] - href)))
    out.sort(key=lambda r: -r[1])
    return out[:4]


def trajectory(t: np.ndarray, f0: np.ndarray, lvl: np.ndarray, tilt: np.ndarray, act: np.ndarray) -> dict:
    """Start-up, spin-down, revs and load dips of one clip."""
    out: dict = {}
    v = np.isfinite(f0)
    if v.sum() < 6:
        return out
    dt = float(t[1] - t[0]) if len(t) > 1 else HOP / SR
    lf = np.interp(np.arange(len(f0)), np.nonzero(v)[0], np.log2(f0[v]))
    top = float(np.percentile(lvl, 95))
    first, last = int(np.nonzero(v)[0][0]), int(np.nonzero(v)[0][-1])
    # start: quiet at the beginning, then f0 rising >= 0.4 octave within 3 s
    n3 = int(3.0 / dt)
    if lvl[: max(1, int(0.3 / dt))].mean() < top - 18.0 and first < len(t) // 2:
        seg = lf[first : first + n3]
        if len(seg) > 4 and np.percentile(seg[-max(2, len(seg) // 4):], 50) - seg[0] >= 0.4:
            out["start"] = 1.0
            out["tau_up"] = _t63(t[first : first + n3], 2.0 ** seg)
        else:
            out["start"] = 0.0
    else:
        out["start"] = 0.0
    if lvl[-max(1, int(0.3 / dt)):].mean() < top - 18.0 and last > len(t) // 2:
        seg = lf[max(0, last - n3) : last + 1]
        if len(seg) > 4 and np.percentile(seg[: max(2, len(seg) // 4)], 50) - seg[-1] >= 0.4:
            out["stop"] = 1.0
            out["tau_down"] = _t63(t[max(0, last - n3) : last + 1], 2.0 ** seg)
            # the coast law: level against speed while the shaft winds down (dB per octave)
            sl = slice(max(0, last - n3), last + 1)
            vv = v[sl] & act[sl]
            if vv.sum() >= 5 and np.ptp(lf[sl][vv]) >= 0.3:
                out["coast_db_oct"] = float(np.polyfit(lf[sl][vv], lvl[sl][vv], 1)[0])
        else:
            out["stop"] = 0.0
    else:
        out["stop"] = 0.0
    # revs: excursions >= 0.35 octave above a rolling low percentile
    w = max(3, int(4.0 / dt) | 1)
    a = act.copy()
    base = np.array([np.percentile(lf[max(0, i - w // 2) : i + w // 2 + 1][a[max(0, i - w // 2) : i + w // 2 + 1]]
                                   if a[max(0, i - w // 2) : i + w // 2 + 1].any() else lf[i], 20) for i in range(len(lf))])
    revs = []
    lbase = median_filter(lvl, size=w, mode="nearest")
    for s, e in _excursions(np.where(a, lf - base, 0.0), 0.35, max(3, int(0.3 / dt))):
        k = s + int(np.argmax(lf[s:e]))
        # a rev is louder, and its f0 moves smoothly (no octave jumps of the tracker)
        if np.max(lvl[s:e] - lbase[s:e]) < 2.0 or np.max(np.abs(np.diff(lf[max(0, s - 1) : e + 1]))) > 0.25:
            continue
        h = float(lf[k] - base[k])
        up = _t63(t[max(0, s - 2) : k + 1], 2.0 ** lf[max(0, s - 2) : k + 1])
        dn = _t63(t[k : min(len(t), e + 2)], 2.0 ** lf[k : min(len(t), e + 2)])
        revs.append((h, up, dn, float(t[e - 1] - t[s])))
    span = float(np.sum(act) * dt)
    out["revs"] = revs
    out["active_s"] = span
    # load: dips >= 0.05 octave under a rolling median, >= 0.25 s, with the level and tilt they bring
    wm = max(3, int(2.0 / dt) | 1)
    med = median_filter(lf, size=wm, mode="nearest")
    lm = median_filter(lvl, size=wm, mode="nearest")
    tm = median_filter(np.nan_to_num(tilt, nan=float(np.nanmedian(tilt)) if np.isfinite(tilt).any() else 0.0), size=wm, mode="nearest")
    bites = []
    for s, e in _excursions(np.where(a, med - lf, 0.0), 0.05, max(2, int(0.25 / dt))):
        d = float(np.max(med[s:e] - lf[s:e]))
        if d > 0.5:  # a stop, not a bite
            continue
        bites.append((d, float(np.mean(lvl[s:e] - lm[s:e])), float(np.nanmean(tilt[s:e] - tm[s:e])), float(t[e - 1] - t[s])))
    out["bites"] = bites
    return out


def steady_frames(t: np.ndarray, f0: np.ndarray, voiced: np.ndarray, secs: float = 6.0):
    """(first frame, frame count) of the steadiest `secs` of the clip: the window whose
    log f0 varies least (chosen by speed, not by level, so a level statistic measured on
    it is not biased low), or None when too little of the clip is voiced."""
    n = int(secs / (t[1] - t[0])) if len(t) > 1 else 1
    if voiced.sum() < max(8, n // 2):
        n = int(voiced.sum())
    if n < 8:
        return None
    lf = np.log2(np.where(voiced, f0, np.nan))
    best, bi = np.inf, None
    for i in range(0, len(lf) - n + 1, max(1, n // 6)):
        s = lf[i : i + n]
        if np.isfinite(s).mean() < 0.8:
            continue
        sd = float(np.nanstd(s))
        if sd < best:
            best, bi = sd, i
    return None if bi is None else (bi, n)


def cycle_stats(x: np.ndarray, sr: int, t: np.ndarray, f0: np.ndarray, voiced: np.ndarray) -> dict:
    """Jitter, shimmer, drift, harmonic phases, per-cycle level spread and
    cycle-locked noise on the steadiest 6 s of the clip."""
    w = steady_frames(t, f0, voiced)
    if w is None:
        return {}
    bi, n = w
    a, b = int(t[bi] * sr - NF // 2), int(t[bi + n - 1] * sr + NF // 2)
    seg = x[max(0, a) : min(len(x), b)]
    fm = float(np.nanmedian(f0[bi : bi + n]))
    try:
        har, xh, phase = tx.harmonic_layer(seg, sr, fm)
    except Exception:
        return {}
    if har is None:
        return {}
    out = {"jit": har["jit"], "shim": har["shim"], "drift": list(har["drift"]),
           "ph": np.asarray(har["ph"]), "hseg": np.asarray(har["h"]), "seg_f0": har["f0"]}
    d, p = tx.cycle_modulation(seg - xh, sr, phase)
    out["cyd"], out["cyp"] = d, p
    # level spread from cycle to cycle of the periodic part (combustion / commutation variability)
    cyc = np.floor(phase).astype(int)
    lo_ = resample_poly(seg, 1, 4)
    cl = cyc[::4][: len(lo_)]
    e = np.bincount(cl - cl.min(), weights=lo_[: len(cl)] ** 2)
    nn = np.bincount(cl - cl.min())
    ok = nn > 0.5 * np.median(nn[nn > 0])
    ok[0] = ok[-1] = False
    if ok.sum() > 8:
        L = 10 * np.log10(e[ok] / nn[ok] + 1e-20)
        dL = np.diff(L)
        out["cyc"] = float(np.std(dL) / np.sqrt(2.0))
    return out


def slow_modulation(x: np.ndarray, sr: int, f0: float) -> np.ndarray:
    """Variance (dB^2) of the level in dB of four band groups, per octave band of
    modulation rate (MOD_RATES); rates at or above 0.4 f0 are left out (that is the cycle)."""
    bk = core.Bank(core.fast_len(len(x)), sr)
    X = bk.spectrum(np.r_[x, np.zeros(bk.n - len(x))])
    rate = 128.0
    m = int(len(x) / sr * rate)
    out = np.zeros((4, len(MOD_RATES)))
    if m < 64:
        return out
    tt = np.arange(m) / rate
    edges = (0.0,) + GROUP_EDGES + (1e9,)
    for g in range(4):
        e = np.zeros(m)
        for b in range(bk.bands):
            if edges[g] <= bk.fc[b] < edges[g + 1] and bk.k1[b] > bk.k0[b]:
                e += np.interp(tt, bk.times(b), np.abs(bk.analyze(X, b)) ** 2)
        if e.mean() <= 0:
            continue
        L = 10 * np.log10(e + 1e-6 * e.mean())
        L = L - L.mean()
        S = np.abs(np.fft.rfft(L * np.hanning(m))) ** 2 / (m * m * 0.375) * 2.0
        f = np.fft.rfftfreq(m, 1.0 / rate)
        for j, c in enumerate(MOD_RATES):
            sel = (f >= c / np.sqrt(2)) & (f < c * np.sqrt(2))
            if sel.any() and c < 0.4 * f0:
                out[g, j] = float(S[sel].sum())
    return out


# -- per-clip cache --------------------------------------------------------------------


def _key(clip: dict, lo: float, hi: float, fold: bool, tracker: str = "shs") -> str:
    tr = "" if tracker == "shs" else f"_{tracker}"
    return f"{clip['id']}_{int(lo)}_{int(hi)}_{int(fold)}{tr}_v{VERSION}"


def _to_json(v):
    if isinstance(v, dict):
        return {k: _to_json(u) for k, u in v.items()}
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (list, tuple)):
        return [_to_json(u) for u in v]
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return v.item()
    return v


def _from_json(d: dict) -> dict:
    # numeric lists back to arrays (lists of tuples such as revs iterate the same as 2-D arrays)
    out = {}
    for k, v in d.items():
        out[k] = np.asarray(v, dtype=float) if isinstance(v, list) and k not in ("revs", "bites", "whine", "drift") else v
    return out


def analyse_clip(args) -> tuple[str, dict]:
    clip, lo, hi, cache, fold = args[:5]
    tracker = args[5] if len(args) > 5 else "shs"
    path = os.path.join(cache, _key(clip, lo, hi, fold, tracker) + ".json")  # plain JSON: no pickled objects are ever loaded
    if os.path.exists(path):
        with open(path) as fh:
            return str(clip["id"]), _from_json(json.load(fh))
    try:
        x = segment.load(clip["path"], SR)
        d = analyse(x, SR, lo, hi, fold, tracker)
    except Exception as exc:  # one bad file must not stop a run
        d = {"error": repr(exc)}
    os.makedirs(cache, exist_ok=True)
    tmp = path + f".{os.getpid()}.tmp"
    with open(tmp, "w") as fh:
        json.dump(_to_json(d), fh)
    os.replace(tmp, path)
    return str(clip["id"]), _from_json(_to_json(d))


def analyse_many(clips: list[dict], lo: float, hi: float, jobs: int = 4, cache: str = CACHE, fold: bool = False,
                 tracker: str = "shs") -> dict[str, dict]:
    work = [(c, lo, hi, cache, fold, tracker) for c in clips]
    if jobs > 1 and len(work) > 1:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(jobs) as pool:
            res = pool.map(analyse_clip, work, chunksize=1)
    else:
        res = [analyse_clip(w) for w in work]
    return dict(res)


# -- pooling ---------------------------------------------------------------------------


def _interp_w(f: np.ndarray):
    """Linear interpolation weights of frequencies `f` on the log grid EF: (index, weight) pairs."""
    lg = np.log(EF)
    u = np.clip((np.log(np.clip(f, EF[0], EF[-1])) - lg[0]) / (lg[1] - lg[0]), 0, len(EF) - 1 - 1e-9)
    i = np.floor(u).astype(int)
    return i, u - i


def body_source(rows: list[np.ndarray], f_nom: float, lam_e: float = 3.0, lam_s: float = 3.0, lam_r: float = 1.0):
    """Explain harmonic levels L(clip, frame, k) = E(k f0) + S(k) + c_clip + g log2(f0 / f_nom)
    + tau log2(f0 / f_nom) log2(k f0 / 1 kHz), least squares with smoothness
    on E (log frequency) and S (log order). Returns (E on EF, S, g, tau, rms residual)."""
    nE, nS, nC = len(EF), K, len(rows)
    nP = nE + nS + nC + 2
    AtA = np.zeros((nP, nP))
    Atb = np.zeros(nP)
    sq, cnt = 0.0, 0
    for c, R in enumerate(rows):
        if not len(R):
            continue
        f0, k, L = R[:, 0], R[:, 1].astype(int), R[:, 2]
        n = len(R)
        A = np.zeros((n, nP))
        i, w = _interp_w(k * f0)
        A[np.arange(n), i] += 1 - w
        A[np.arange(n), i + 1] += w
        A[np.arange(n), nE + k - 1] += 1.0
        A[np.arange(n), nE + nS + c] += 1.0
        r = np.log2(f0 / f_nom)
        A[:, -2] = r
        A[:, -1] = r * np.log2(k * f0 / 1000.0)
        wt = 1.0 / np.sqrt(n)  # every clip counts about the same
        AtA += wt**2 * (A.T @ A)
        Atb += wt**2 * (A.T @ L)
        cnt += 1
    if cnt == 0:
        return None
    reg = np.zeros((0, nP))
    D2 = np.zeros((nE - 2, nP))
    for j in range(nE - 2):
        D2[j, j : j + 3] = (1.0, -2.0, 1.0)
    D2s = np.zeros((nS - 2, nP))
    for j in range(nS - 2):
        D2s[j, nE + j : nE + j + 3] = (1.0, -2.0, 1.0)
    anchor = np.zeros((3, nP))
    anchor[0, nE] = 1.0  # S(1) = 0
    anchor[1, :nE] = 1.0 / nE  # E has zero mean (levels live in the clip offsets)
    # E(k f0) and S(k) are collinear while f0 barely moves (source-filter ambiguity):
    # E has no overall slope and a ridge, S has none, so what the speed variation
    # does not identify goes to the source and E keeps only what it does.
    lgE = np.log2(EF) - np.mean(np.log2(EF))
    anchor[2, :nE] = lgE / np.sum(lgE**2)
    ridge = np.zeros((nE, nP))
    ridge[:, :nE] = np.eye(nE) * np.sqrt(lam_r)
    small = np.eye(nP) * 1e-3
    reg = np.vstack([np.sqrt(lam_e) * D2, np.sqrt(lam_s) * D2s * 0.5, 30.0 * anchor, ridge, small])
    sol = np.linalg.solve(AtA * cnt + reg.T @ reg, Atb * cnt)
    E, S, g, tau = sol[:nE], sol[nE : nE + nS], float(sol[-2]), float(sol[-1])
    res = []
    for c, R in enumerate(rows):
        if not len(R):
            continue
        f0, k, L = R[:, 0], R[:, 1].astype(int), R[:, 2]
        i, w = _interp_w(k * f0)
        r = np.log2(f0 / f_nom)
        pred = E[i] * (1 - w) + E[i + 1] * w + S[k - 1] + sol[nE + nS + c] + g * r + tau * r * np.log2(k * f0 / 1000.0)
        res.append(L - pred)
    rr = np.concatenate(res)
    return E, S, g, tau, float(np.sqrt(np.mean(rr**2))), sol[nE + nS : nE + nS + nC]


def body_modes(E: np.ndarray, prom: float = 3.0) -> list:
    """Peaks of the body envelope standing `prom` dB over its smoothed course: [(Hz, dB, Q)]."""
    sm = np.convolve(np.r_[E[0], E[0], E, E[-1], E[-1]], np.ones(5) / 5, mode="valid")
    out = []
    for j in range(1, len(E) - 1):
        if E[j] > E[j - 1] and E[j] >= E[j + 1] and E[j] - sm[j] >= prom:
            half = E[j] - 3.0
            lo_, hi_ = j, j
            while lo_ > 0 and E[lo_] > half:
                lo_ -= 1
            while hi_ < len(E) - 1 and E[hi_] > half:
                hi_ += 1
            bw = max(float(EF[hi_] - EF[lo_]), 1e-3)
            out.append((float(EF[j]), float(E[j] - sm[j]), float(EF[j] / bw)))
    return out


def _med(v, default=float("nan")):
    v = np.asarray([u for u in v if u is not None and np.isfinite(u)], dtype=float)
    return float(np.median(v)) if len(v) else default


def _mad(v):
    v = np.asarray([u for u in v if u is not None and np.isfinite(u)], dtype=float)
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if len(v) > 2 else 0.0


PULSE_PEAK_DB = 6.0  # source "auto": a pulse train when the shared waveform's envelope peaks this far above its mean


def pool_pulse(rows: list[dict]) -> tuple[dict | None, dict]:
    """The family's pulse model from its clips' `pulse.analyse` results -> (model or None, diag).

    N: the cylinder pattern length found in the most clips (at least a third
    of them, else 1); its level / timing pattern the median over those clips
    after circular alignment (which cylinder comes first is arbitrary); the
    spreads and the envelope of the noise between pulses: medians over all."""
    rows = [r for r in rows if r and "error" not in r and "cv" in r]
    diag: dict = {"clips": len(rows)}
    if len(rows) < 2:
        return None, diag
    ns = [int(r["n"]) for r in rows]
    cand = [N for N in set(ns) if N > 1 and ns.count(N) >= max(2, len(rows) / 3)]
    N = max(cand, key=ns.count) if cand else 1
    pr = [r for r in rows if int(r["n"]) == N]
    if N > 1:
        ref = np.asarray(pr[0]["lvl"], dtype=float)
        lv, tm = [], []
        for r in pr:
            a, b = np.asarray(r["lvl"], dtype=float), np.asarray(r["tim"], dtype=float)
            s = max(range(N), key=lambda k: float(np.dot(np.roll(a, k), ref)))
            lv.append(np.roll(a, s))
            tm.append(np.roll(b, s))
        lvl, tim = np.median(np.array(lv), axis=0), np.median(np.array(tm), axis=0)
    else:
        lvl, tim = np.zeros(1), np.zeros(1)
    nenv = np.median(np.array([r["env_r"] for r in rows]), axis=0)
    peak = float(np.median([np.max(r["env_c"]) for r in rows]))
    model = {"n": N, "lvl": lvl - lvl.mean(), "tim": tim - tim.mean(),
             "cv": float(np.clip(_med([r["cv"] for r in rows]), 0.0, 6.0)),
             "rho": float(np.clip(_med([r["rho"] for r in rows]), -0.9, 0.9)),
             "tj": float(np.clip(_med([r["tj"] for r in rows]), 0.0, 0.15)),
             "nenv": nenv - nenv.mean(axis=1, keepdims=True)}
    for key in ("pq", "pqh"):
        qs = [r[key] for r in rows if r.get(key) is not None]
        if len(qs) >= 2:
            # the per-cycle peak distribution (dB re median at pulse.PQ_P): median over clips
            model[key] = np.maximum.accumulate(np.median(np.array(qs, dtype=float), axis=0))
    diag.update({"n_votes": {int(k): ns.count(k) for k in set(ns)}, "peak_db": peak,
                 "coh": _med([r["coh"] for r in rows]), "xcorr": _med([r["xcorr"] for r in rows])})
    return model, diag


def pool(name: str, stats: dict[str, dict]) -> tuple[dict, dict]:
    """The family preset (numbers only) from its clips' analyses -> (preset, diag)."""
    ok = {k: v for k, v in stats.items() if "error" not in v and "f0_med" in v and v.get("voiced", 0) > 0.2}
    diag: dict = {"clips": len(stats), "used": len(ok), "errors": [k for k, v in stats.items() if "error" in v]}
    if not ok:
        raise RuntimeError(f"{name}: no clip with a usable f0 track")
    lf = np.array([np.log2(v["f0_med"]) for v in ok.values()])
    # nominal speed: the median clip speed, or a higher quantile ("nominal") where the family's
    # clips split between idling and working and the sound means the working one
    f_nom = float(2.0 ** np.quantile(lf, float(FAMILIES.get(name, {}).get("nominal", 0.5))))
    q = np.array([v["f0_q"] for v in ok.values()])
    f_lo, f_hi = float(2.0 ** np.median(q[:, 0])), float(2.0 ** np.median(q[:, 4]))
    ids = list(ok)
    # the body is seen twice per clip: frame by frame over the whole clip, and through the
    # cycle-synchronous average of its steadiest stretch (`pulse.analyse` "hs": long, no
    # frame leakage, the noise averaged out); the second enters as its own row set (own offset)
    cyc_rows = []
    for i in ids:
        hs = (ok[i].get("pulse") or {}).get("hs")
        if hs is not None and len(hs) >= 4:
            fm = float(ok[i]["pulse"]["f0"])
            hs = np.asarray(hs, dtype=float)
            kk = np.arange(1, len(hs) + 1)
            keep = (kk <= K) & (kk * fm < 0.45 * SR) & (hs > hs.max() - 50.0)
            cyc_rows.append(np.column_stack([np.full(keep.sum(), fm), kk[keep], hs[keep]]))
    bs = body_source([ok[i]["hrows"] for i in ids] + cyc_rows, f_nom)
    E, S, g_joint, tau_joint, resid, coff = bs
    diag["cycle_spectra"] = len(cyc_rows)
    # levels: harmonics and noise relative to the clip power. The joint fit's
    # clip offsets put every clip's harmonics on one scale (median offset).
    c0 = float(np.median(np.asarray(coff)[: len(ids)]))
    hk = np.arange(1, K + 1)
    gain_oct = _med([v.get("gain_oct") for v in ok.values()], 6.0)
    tilt_oct = _med([v.get("tilt_oct") for v in ok.values()], 0.0)
    noise_oct = _med([v.get("noise_oct") for v in ok.values()], gain_oct)
    nz = np.median(np.array([v["noise_v"] for v in ok.values()]), axis=0)
    band = np.median(np.array([v["band"] for v in ok.values()]), axis=0)
    hb = np.median(np.array([v["harm_band"] for v in ok.values()]), axis=0)
    nhr = nz - hb
    # cycle statistics (median over clips that have them); harmonic phases from the clip
    # whose steady part is most harmonic
    cy = [v for v in ok.values() if "jit" in v]
    jit = _med([v["jit"] for v in cy], 0.5)
    shim = _med([v["shim"] for v in cy], 0.5)
    drift = [_med([v["drift"][0] for v in cy], 5.0), _med([v["drift"][1] for v in cy], 0.5)]
    cyc = _med([v.get("cyc") for v in cy], 0.5)
    if cy:
        cyd = np.median(np.array([v["cyd"] for v in cy]), axis=0)
        # phases: circular mean weighted by depth
        zp = np.sum(np.array([v["cyd"] * np.exp(1j * v["cyp"]) for v in cy]), axis=0)
        cyp = np.angle(zp)
        cyd = np.minimum(cyd, np.abs(zp) / len(cy) + 0.5 * cyd)
        ref = max(cy, key=lambda v: len(v["ph"]))
        ph = np.r_[ref["ph"], np.zeros(K)][:K]
    else:
        cyd, cyp, ph = np.zeros((core.N_BANDS, 3)), np.zeros((core.N_BANDS, 3)), np.zeros(K)
    mod = np.median(np.array([v["mod"] for v in ok.values() if "mod" in v]), axis=0)
    # whine: order-locked partials present in at least a third of the clips
    wh = [(round(o * 10) / 10, d) for v in ok.values() for o, d in v.get("whine", [])]
    whine = []
    if wh:
        orders = sorted({o for o, _ in wh})
        for o in orders:
            ds = [d for oo, d in wh if abs(oo - o) <= 0.1]
            n_clips = sum(any(abs(round(oo * 10) / 10 - o) <= 0.1 for oo, _ in v.get("whine", [])) for v in ok.values())
            if n_clips >= max(2, len(ok) / 3):
                whine.append((o, float(np.median(ds))))
        # keep the strongest, apart by at least 0.3 order
        whine.sort(key=lambda r: -r[1])
        kept = []
        for o, d in whine:
            if all(abs(o - k[0]) > 0.3 for k in kept):
                kept.append((o, d))
        whine = kept[:2]
    if not whine:
        # no order shared by a third of the clips, but a third of them do whine (each machine at
        # its own gear / slot order): the family whines at the median of their strongest orders
        tops = [sorted(v["whine"], key=lambda r: -r[1]) for v in ok.values() if v.get("whine")]
        if len(tops) >= max(2, len(ok) / 3):
            whine = [(round(float(np.median([t[0][0] for t in tops])), 2), float(np.median([t[0][1] for t in tops])))]
            sec = [t[1] for t in tops if len(t) > 1]
            if len(sec) >= max(2, len(ok) / 3):
                o2 = round(float(np.median([s[0] for s in sec])), 2)
                if abs(o2 - whine[0][0]) > 0.3:
                    whine.append((o2, float(np.median([s[1] for s in sec]))))
    # blade pass (FAMILIES[...]["blades"]): a fan's strongest line is the blade rate, blade
    # count x shaft, standing over the shaft's own comb. Per clip, the strongest harmonic order
    # of its harmonic samples (present in >= 30 % of its frames) and its level over the mean of
    # the other first eight; the family's blade order is the median of those lines in Hz over
    # the family shaft rate, its level the median excess. The engine renders that order as its
    # own line in place of the comb's harmonic there.
    blades = None
    if FAMILIES.get(name, {}).get("blades"):
        fq, ex = [], []
        for v in ok.values():
            hr = np.asarray(v.get("hrows", np.zeros((0, 3))), dtype=float)
            if len(hr) < 8:
                continue
            nfr = len(np.unique(hr[:, 0]))
            ks = hr[:, 1].astype(int)
            lev = {k: float(np.median(hr[ks == k, 2])) for k in range(1, 13) if np.sum(ks == k) >= max(3, 0.3 * nfr)}
            if len(lev) < 3:
                continue
            kb = max(lev, key=lev.get)
            oth = [lev[k] for k in range(1, 9) if k != kb and k in lev]
            if len(oth) < 2:
                continue
            fq.append(kb * float(v["f0_med"]))
            ex.append(lev[kb] - float(np.mean(oth)))
        if len(fq) >= max(3, len(ok) / 3):
            B = int(np.clip(round(float(np.median(fq)) / f_nom), 2, 12))
            blades = [B, round(float(np.median(ex)), 2)]
            # a whine nearest the blade order is that line seen off the tracked shaft (fan 2.66)
            whine = [w for w in whine if abs(w[0] - B) >= 0.5]
        diag["blades"] = {"clips": len(fq), "line_hz_median": float(np.median(fq)) if fq else None, "blades": blades}
    # trajectory statistics
    vals = list(ok.values())
    p_start = _med([v.get("start") for v in vals], 0.0) if vals else 0.0
    p_start = float(np.mean([v.get("start", 0.0) for v in vals]))
    p_stop = float(np.mean([v.get("stop", 0.0) for v in vals]))
    tau_up = _med([v.get("tau_up") for v in vals], 0.4)
    tau_dn = _med([v.get("tau_down") for v in vals], 0.8)
    revs = [r for v in vals for r in v.get("revs", [])]
    act = float(np.sum([v.get("active_s", 0.0) for v in vals]))
    rev_rate = len(revs) / max(act, 1e-3)
    bites = [b for v in vals for b in v.get("bites", [])]
    bite_rate = len(bites) / max(act, 1e-3)
    sched = {
        "start": p_start, "stop": p_stop,
        "rev_rate": rev_rate, "rev_oct": _med([r[0] for r in revs], 0.8), "rev_oct_sd": _mad([r[0] for r in revs]),
        "rev_up": _med([r[1] for r in revs], 0.3), "rev_dn": _med([r[2] for r in revs], 0.5),
        "rev_len": _med([r[3] for r in revs], 1.0),
        "bite_rate": bite_rate, "bite_len": _med([b[3] for b in bites], 0.6),
    }
    load = {"droop": float(np.clip(_med([b[0] for b in bites], 0.1), 0.03, 0.4)),
            "db": float(np.clip(_med([b[1] for b in bites], 2.0), -3.0, 8.0)),
            "tilt": float(np.clip(_med([b[2] for b in bites], 1.0), -3.0, 3.0))}
    # the harmonic level at nominal speed per order: E(k f_nom) + S(k) + c0, harmonics above 0.45 sr cut by the engine
    i, w = _interp_w(hk * f_nom)
    h_nom = E[i] * (1 - w) + E[i + 1] * w + S + c0
    # clip-to-clip spreads (the family's variation)
    # f0 spread: a clip whose f0 lies a whole number of octaves (+-0.15) from the family centre
    # is the tracker on another harmonic / subharmonic of the same kind of machine, not a
    # machine that far apart; folded back before the spread is taken (fan: 1.27 oct unfolded,
    # renders at vary 1 then reached 15-20 Hz shaft rates, heard as bubbling)
    dl = lf - np.median(lf)
    kk = np.round(dl)
    dl = np.where((kk != 0) & (np.abs(dl - kk) < 0.15), dl - kk, dl)
    var = {"f0": _mad(dl), "tilt": _mad([np.polyfit(np.log2(core.band_centers() / 1000.0), v["band"], 1)[0] for v in ok.values()]),
           "nhr": _mad([float(np.mean(v["noise_v"] - v["harm_band"])) for v in ok.values()])}
    coh = 0.6
    preset = {
        "kind": "rotary", "family": name,
        "f0": f_nom, "f_lo": f_lo, "f_hi": f_hi,
        "ef": [float(EF[0]), float(EF[-1]), len(EF)], "E": E, "S": S, "c0": c0, "h_nom": h_nom,
        # level laws vs speed (dB per octave of speed). Floors of 3 dB / oct: a machine
        # is never quieter when it turns faster (steady clips barely constrain this).
        "h_gain": float(np.clip(g_joint, 3.0, 18.0)), "h_tilt": float(np.clip(tau_joint, -3.0, 3.0)),
        "gain_oct": float(np.clip(gain_oct, 3.0, 18.0)), "tilt_oct": float(np.clip(tilt_oct, -3.0, 3.0)),
        "noise_oct": float(np.clip(noise_oct, 3.0, 18.0)),
        "nz": nz, "nhr": nhr, "band": band, "_hb": hb,
        "jit": float(np.clip(jit, 0.0, 5.0)), "shim": float(np.clip(shim, 0.0, 4.0)), "drift": drift,
        "cyc": float(np.clip(cyc, 0.0, 4.0)), "ph": ph, "cyd": cyd, "cyp": cyp,
        "mod": mod, "whine": [list(wv) for wv in whine], "modes": [list(m) for m in body_modes(E)],
        "tau_up": float(np.clip(tau_up, 0.05, 6.0)), "tau_dn": float(np.clip(tau_dn, 0.05, 10.0)),
        "sched": sched, "load": load, "var": var, "coh": coh, "rms": core.REF_RMS,
    }
    # laws fitted where the clips show them, else the engine's priors (listed as hand-set)
    handset = ["stop_compress"]  # a stop is made to end inside the buffer: a rendering rule, not a measurement
    ns_ = [v["nshift"] for v in vals if "nshift" in v]
    if len(ns_) >= 3:
        preset["nshift"] = float(np.clip(np.median(ns_), -0.5, 1.5))
    else:
        handset.append("nshift")
    co = [v["coast_db_oct"] for v in vals if "coast_db_oct" in v]
    if len(co) >= 2:
        preset["coast"] = float(np.clip(np.median(co), 3.0, 30.0))
    else:
        handset.append("coast")
    if blades is not None:
        preset["blades"] = blades
    preset["handset"] = handset
    preset["thin"] = 1 if is_thin(name) else 0
    diag.update({"nshift_clips": len(ns_), "coast_clips": len(co), "handset": handset})
    src = FAMILIES[name].get("source", "harmonic")
    pm, pdiag = pool_pulse([v.get("pulse") for v in ok.values()])
    diag["pulse"] = pdiag
    if pm is not None and (src == "pulse" or (src == "auto" and pdiag.get("peak_db", 0.0) >= PULSE_PEAK_DB)):
        preset["pulse"] = pm
    diag.update({"f_nom": f_nom, "range_oct": float(np.log2(f_hi / f_lo)), "fit_resid_db": resid,
                 "gain_joint": g_joint, "tilt_joint": tau_joint, "revs": len(revs), "bites": len(bites),
                 "whine": whine, "modes": len(preset["modes"])})
    return preset, diag


CAL_SEEDS = 3  # renders per calibration read-back (median)
CAL_KEYS = ("nz", "c0", "grain", "pulse", "jit", "drift")  # the state calibrate steps (kept at its best read)
GRAIN_ON = 1.25  # the grain is fitted where the clips' grain exceeds the plain engine's by this factor
GRAIN_SLOPE = 0.4  # first guess of render grain per dB^2 of grain variance (engine_idle: 0.38)
GRAIN_MAX = 60.0  # = engines.rotary.GRAIN_MAX


def calibrate(preset: dict, lo: float, hi: float, fold: bool = False, iters: int = 5, dur: float = 8.0, seed: int = 0,
              tracker: str = "shs") -> dict:
    """Analysis by synthesis: render the preset steadily, measure the render with
    `analyse` (the same measurement the clips had), and move the noise band levels
    and the harmonic level toward the family's values. Then the slow modulation the
    engine makes on its own (noise envelopes, beating) is taken off the measured
    one, so it is not counted twice. Returns a diagnostic."""
    from ..render.engines import rotary as eng

    nz_t = np.asarray(preset["nz"], dtype=float).copy()
    hb_t = np.asarray(preset["_hb"], dtype=float)
    mod_t = np.asarray(preset["mod"], dtype=float).copy()
    fc = core.band_centers()
    out: dict = {}
    a = None
    off, per_t = 0.0, float(preset.get("_per", np.nan))
    out["per_target"] = per_t
    gr_t = float(preset.get("_grain", np.nan))
    out["grain_target"] = gr_t
    ln_t = preset.get("_lines")
    out["lines_target"] = ln_t
    jit_t, drift_t = float(preset.get("jit", 0.0)), float(preset["drift"][0])
    out["jit_target"], out["drift_target"] = jit_t, drift_t
    dscale = 1.0
    gm = gm0 = float("nan")
    best = None
    if preset.get("pulse") is not None:
        preset["pulse"] = dict(preset["pulse"])
        pu_t = (float(preset["pulse"]["tj"]), float(preset["pulse"]["cv"]))
    for it in range(iters + 1):
        p = dict(preset)
        p["mod"] = np.zeros_like(mod_t)
        # the read-back over CAL_SEEDS renders: one render's periodicity and band levels swing
        # with its noise draw (fan: 0.0 / 0.9 seed to seed) and a single read drove the
        # balance to its clamp; the median of several is what the step follows
        xs = [eng.render(p, int(dur * SR), SR, np.random.default_rng(seed + 97 * it + s), ramp="steady",
                         vary=0.0).mean(axis=1) for s in range(CAL_SEEDS)]
        reads = [analyse(x, SR, lo, hi, fold, tracker) for x in xs]
        reads = [r for r in reads if "f0_med" in r]
        if not reads:
            out["failed"] = it
            break
        a = dict(reads[0])
        for key in ("noise_v", "harm_band", "mod"):
            if all(key in r for r in reads):
                a[key] = np.median(np.array([r[key] for r in reads]), axis=0)
        a["f0_med"] = float(np.median([r["f0_med"] for r in reads]))
        x = xs[0]
        pers = [periodicity(x_, SR, lo, hi) for x_ in xs]
        ok = fc < 0.45 * SR
        dn = np.where(ok, nz_t - 0.5 * off - a["noise_v"], 0.0)
        hv = hb_t > hb_t.max() - 40.0
        dh = float(np.median((hb_t + 0.5 * off - a["harm_band"])[hv])) if hv.any() else 0.0
        out[f"it{it}"] = {"noise_rms_db": float(np.sqrt(np.mean(dn[ok] ** 2))), "harm_db": dh,
                          "f0_err_oct": float(np.log2(a["f0_med"] / preset["f0"])), "per": float(np.nanmedian(pers)),
                          "per_spread": float(np.nanmax(pers) - np.nanmin(pers))}
        pu, pm = preset.get("pulse"), a.get("pulse") or {}
        # the pulse statistics as the median of the reads too: one read's tj swings 0.009-0.06
        # (engine_idle) and the quadrature step followed it, so tj (and the periodicity, the
        # tracked f0: chainsaw renders read 23-43 Hz at f0 83) wandered from step to step
        pms = [r["pulse"] for r in reads if isinstance(r.get("pulse"), dict) and "tj" in r["pulse"]]
        if pms:
            pm = {"tj": float(np.median([q["tj"] for q in pms])), "cv": float(np.median([q["cv"] for q in pms])),
                  "n": int(np.median([q.get("n", 0) for q in pms]))}
        if pu is not None and "tj" in pm:
            # the pulse statistics as the same analysis reads them back: the estimator's own
            # spread (lag and level errors on noisy cycles) adds in quadrature, so take it off
            out[f"it{it}"].update({"tj": pm["tj"], "cv": pm["cv"], "n": pm["n"]})
            if it < iters:
                tj_t, cv_t = pu_t
                pu["tj"] = float(np.sqrt(np.clip(pu["tj"] ** 2 + tj_t**2 - pm["tj"] ** 2, 0.0, 0.15**2)))
                pu["cv"] = float(np.sqrt(np.clip(pu["cv"] ** 2 + cv_t**2 - pm["cv"] ** 2, 0.0, 6.0**2)))
        if ln_t is not None:
            ln_m = np.nanmedian(np.array([line_db(x_, SR) for x_ in xs]), axis=0)
            out[f"it{it}"]["lines"] = ln_m.tolist()
            out[f"it{it}"]["drift_scale"] = dscale
        if "jit" in a:
            out[f"it{it}"].update({"jit": a["jit"], "shim": a["shim"], "cyc": a.get("cyc"), "drift_c": a["drift"][0]})
            if pu is None and it < iters:
                # period jitter and speed drift as the same analysis reads them back: on a noisy
                # render the harmonic layer's own spread adds in quadrature, so the clips' values
                # (read the same way) overstate the motion. Taken off here, as for the pulse
                # statistics: rendered as read, vacuum (jit 2.1 %, drift 25 c) and circular_saw
                # (1.6 %, 83 c) smear their motor lines above 1.5 kHz into the floor.
                jm = float(np.median([r["jit"] for r in reads if "jit" in r]))
                dm = float(np.median([r["drift"][0] for r in reads if "drift" in r]))
                preset["jit"] = float(np.sqrt(np.clip(preset["jit"] ** 2 + jit_t**2 - jm**2, 0.0, 5.0**2)))
                # where the render's lines above 1.5 kHz stay far under the clips' (circular_saw:
                # floor vs -9 dB at drift 83 c read on the clips, -15 dB with no drift), the clips'
                # drift is not the random wander the engine draws (a slow coherent change keeps
                # lines a random one smears): the drift target shrinks by steps until they show
                if ln_t is not None and it > 0 and np.isfinite(ln_t[1]) and np.isfinite(ln_m[1]) and ln_m[1] < ln_t[1] - 12.0:
                    dscale *= 0.6
                d0 = float(np.sqrt(np.clip(preset["drift"][0] ** 2 + (dscale * drift_t) ** 2 - dm**2, 0.0, 200.0**2)))
                preset["drift"] = [d0, float(preset["drift"][1])]
        if np.isfinite(gr_t):
            gm = float(np.nanmedian([grain(x_, SR) for x_ in xs]))
            out[f"it{it}"]["grain"] = gm
        # keep the state whose read-back is closest: the steps follow noisy reads (engine_idle
        # read 0.61 then 0.85 at the last step, vacuum 0.52 then 0.0), so the last state is not
        # the best one. Score: periodicity error, then band and harmonic level errors (/10 dB).
        per_e = abs(per_t - out[f"it{it}"]["per"]) if np.isfinite(per_t) and np.isfinite(out[f"it{it}"]["per"]) else 0.0
        sc = per_e + out[f"it{it}"]["noise_rms_db"] / 10.0 + abs(dh) / 10.0
        out[f"it{it}"]["score"] = float(sc)
        if best is None or sc < best[0]:
            best = (sc, it, {k: copy.deepcopy(preset[k]) for k in CAL_KEYS if k in preset},
                    [k for k in CAL_KEYS if k not in preset], a)
        if it == iters:
            break
        # grain read back as the clips had it: switched on only where the engine alone is
        # clearly smoother than the clips (GRAIN_ON; at any step, as the balance and level steps
        # change the engine's own grain: engine_idle 5.4 at the first read, 1.6 at the last),
        # then secant steps on its variance from the read where it was switched on
        if np.isfinite(gr_t) and np.isfinite(gm):
            g = float(preset.get("grain", 0.0))
            if g <= 0.0 and gr_t > GRAIN_ON * gm:
                g = (gr_t - gm) / GRAIN_SLOPE
                gm0 = gm
            elif g > 0.0:
                sl = float(np.clip((gm - gm0) / g, 0.1, 1.5)) if gm > gm0 else GRAIN_SLOPE
                g = g + (gr_t - gm) / sl
            g = float(np.clip(g, 0.0, GRAIN_MAX))
            if g > 0.0:
                preset["grain"] = round(g, 3)
            else:
                preset.pop("grain", None)
            out[f"it{it}"]["grain_var"] = g
        # periodicity read back as the clips had it: tilt the harmonic / noise balance (dB,
        # harmonics up and noise down by half each) until the render is as periodic as the clips
        per_m = out[f"it{it}"]["per"]
        if np.isfinite(per_t) and np.isfinite(per_m) and per_m > 0.0:
            if pu is not None and per_m > per_t:
                # more periodic than the clips: the pulse analysis (drift taken off over ~0.5 s)
                # misses the timing wander between cycle jitter and speed drift, which the
                # periodicity window sees. Fit its size to the periodicity.
                pu["tw"] = float(np.clip(pu.get("tw", 0.0) + 0.4 * (per_m - per_t), 0.0, 0.3))
            elif pu is not None and pu.get("tw", 0.0) > 0.0:
                pu["tw"] = float(np.clip(pu["tw"] - 0.4 * (per_t - per_m), 0.0, 0.3))
            else:
                # less periodic than the clips: tilt the harmonic / noise balance toward the harmonics
                # (half steps: the harmonic level c0 follows its own target in the same iteration)
                off = float(np.clip(off + np.clip(12.0 * (per_t - per_m), -3.0, 3.0), -9.0, 9.0))
            out[f"it{it}"]["balance_db"] = off
            out[f"it{it}"]["tw"] = float((pu or {}).get("tw", 0.0))
        preset["nz"] = np.asarray(preset["nz"], dtype=float) + 0.8 * np.clip(dn, -10.0, 10.0)
        preset["c0"] = float(preset["c0"] + 0.8 * np.clip(dh, -10.0, 10.0))
    if best is not None:
        _, out["best_it"], keep, gone, a = best
        preset.update(keep)
        for k in gone:
            preset.pop(k, None)
    if a is not None and "mod" in a:
        preset["mod"] = np.maximum(mod_t - a["mod"], 0.0)
        out["mod_engine"] = a["mod"]
    return out


PER_DUR = 6.0  # seconds: the periodicity read as the evaluation reads it (middle stretch, all frames)


def periodicity(x: np.ndarray, sr: int, lo: float, hi: float, dur: float = PER_DUR) -> float:
    """Median frame periodicity (normalised ACF peak) of the middle `dur` seconds."""
    x = np.asarray(x, dtype=float)
    n = int(dur * sr)
    if len(x) > n:
        s = (len(x) - n) // 2
        x = x[s : s + n]
    centres = np.arange(NF // 2, len(x) - NF // 2, HOP)
    if len(centres) < 2 or not np.any(x):
        return float("nan")
    _, per = f0_track_acf(x, sr, lo, hi, centres)
    return float(np.median(per))


def _per_clip(args) -> float:
    clip, lo, hi = args
    try:
        return periodicity(segment.load(clip["path"], SR), SR, lo, hi)
    except Exception:  # one bad file must not stop a run
        return float("nan")


GRAIN_DUR = 8.0  # seconds: the grain read on the middle of a clip's steadiest window


def grain(x: np.ndarray, sr: int, dur: float = GRAIN_DUR) -> float:
    """Narrow-band level fluctuation (dB^2 in 2-20 Hz, frames at 200 Hz), median over the
    third-octave bands 50-1500 Hz: the measure `scripts/eval_rotary_sweep.py` calls grain
    (flutter, bubbling bands), on the middle `dur` seconds."""
    from numpy.lib.stride_tricks import sliding_window_view

    x = np.asarray(x, dtype=float)
    n = int(dur * sr)
    if len(x) > n:
        s = (len(x) - n) // 2
        x = x[s : s + n]
    nf, hop = 2048, sr // 200
    if len(x) < 2 * 8192 or not np.any(x):
        return float("nan")
    m = 1 + (len(x) - nf) // hop
    P = np.abs(np.fft.rfft(sliding_window_view(x, nf)[::hop][:m] * np.hanning(nf), axis=1)) ** 2
    f = np.fft.rfftfreq(nf, 1.0 / sr)
    gr = []
    for c in 50.0 * 2.0 ** (np.arange(0, 15) / 3.0):
        s_ = (f >= c * 2 ** (-1 / 6)) & (f < c * 2 ** (1 / 6))
        if s_.sum() < 2:
            continue
        e = P[:, s_].sum(1)
        L = 10 * np.log10(e + 1e-6 * e.mean() + 1e-20)
        L = L - L.mean()
        S = np.abs(np.fft.rfft(L * np.hanning(len(L)))) ** 2 / (len(L) ** 2 * 0.375) * 2.0
        fm = np.fft.rfftfreq(len(L), 1 / 200.0)
        gr.append(float(S[(fm >= 2) & (fm < 20)].sum()))
    return float(np.median(gr)) if gr else float("nan")


def _grain_clip(args) -> float:
    clip, span = args
    try:
        x = segment.load(clip["path"], SR)
        if span is not None and span[1] - span[0] >= 4 * SR:
            x = x[int(span[0]) : int(span[1])]
        return grain(x, SR)
    except Exception:  # one bad file must not stop a run
        return float("nan")


def grain_many(clips: list[dict], stats: dict, jobs: int = 4) -> list[float]:
    """The grain of each clip on its steadiest window (`analyse`: steady_span)."""
    work = [(c, stats.get(str(c["id"]), {}).get("steady_span")) for c in clips]
    if jobs > 1 and len(work) > 1:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(jobs) as pool_:
            return pool_.map(_grain_clip, work, chunksize=1)
    return [_grain_clip(w) for w in work]


LINE_EDGES = (300.0, 1500.0, 5000.0)  # the band groups (Hz) whose tonal lines the fit holds
LINE_FLOOR = -60.0  # dB: "no line" (the read of a band with nothing over its floor)


def line_db(x: np.ndarray, sr: int, dur: float = GRAIN_DUR) -> np.ndarray:
    """Tonal lines over the floor (dB) of the long-term spectrum, per LINE_EDGES group, on the
    middle `dur` seconds: the measure `scripts/eval_rotary_sweep.py` calls hnr_g1 / hnr_g2 / hnr_g3
    (frames of 8192 at hop 240 as there, the floor the running median over 31 bins, a line what
    stands over twice it). The resolution is the sweep's: at 2048 a 30-60 Hz comb is unresolved
    and a drifting whine reads as a line the sweep does not see, so the targets missed."""
    from numpy.lib.stride_tricks import sliding_window_view

    x = np.asarray(x, dtype=float)
    n = int(dur * sr)
    if len(x) > n:
        s = (len(x) - n) // 2
        x = x[s : s + n]
    nf, hop = 8192, 240
    out = np.full(len(LINE_EDGES) - 1, np.nan)
    if len(x) < 2 * 8192 or not np.any(x):
        return out
    m = 1 + (len(x) - nf) // hop
    Pm = (np.abs(np.fft.rfft(sliding_window_view(x, nf)[::hop][:m] * np.hanning(nf), axis=1)) ** 2).mean(0)
    f = np.fft.rfftfreq(nf, 1.0 / sr)
    fl = np.minimum(np.median(sliding_window_view(np.r_[np.full(15, Pm[0]), Pm, np.full(15, Pm[-1])], 31), axis=1), Pm)
    ln = np.maximum(Pm - 2.0 * fl, 0.0)
    for g, (a, b) in enumerate(zip(LINE_EDGES[:-1], LINE_EDGES[1:])):
        s_ = (f >= a) & (f < b)
        out[g] = max(float(10 * np.log10(ln[s_].sum() / (fl[s_].sum() + 1e-30) + 1e-6)), LINE_FLOOR)
    return out


def _lines_clip(args) -> np.ndarray:
    clip, span = args
    try:
        x = segment.load(clip["path"], SR)
        if span is not None and span[1] - span[0] >= 4 * SR:
            x = x[int(span[0]) : int(span[1])]
        return line_db(x, SR)
    except Exception:  # one bad file must not stop a run
        return np.full(len(LINE_EDGES) - 1, np.nan)


def lines_many(clips: list[dict], stats: dict, jobs: int = 4) -> np.ndarray:
    """line_db of each clip on its steadiest window -> (clips x groups)."""
    work = [(c, stats.get(str(c["id"]), {}).get("steady_span")) for c in clips]
    if jobs > 1 and len(work) > 1:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(jobs) as pool_:
            return np.array(pool_.map(_lines_clip, work, chunksize=1))
    return np.array([_lines_clip(w) for w in work])


def per_many(clips: list[dict], lo: float, hi: float, jobs: int = 4) -> list[float]:
    work = [(c, lo, hi) for c in clips]
    if jobs > 1 and len(work) > 1:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(jobs) as pool_:
            return pool_.map(_per_clip, work, chunksize=1)
    return [_per_clip(w) for w in work]


HEAD_PEAK = 0.8  # the largest sample a preset may reach over the headroom probe renders
HEAD_PROBE = (({"ramp": "steady"}, 0.0), ({"ramp": "rev"}, 0.0), ({"rpm": 1.6, "ramp": "steady"}, 0.0),
              ({"rpm": 0.6, "ramp": "steady"}, 0.0), ({"ramp": "auto"}, 1.0), ({"ramp": "start_stop"}, 1.0),
              ({"ramp": "steady"}, 2.0))


def headroom(preset: dict, secs: float = 3.0, seeds: int = 4) -> tuple[float, float]:
    """A backstop, fitted per preset: the static gain (dB, <= 0) that keeps the probe
    renders (the controls and ramps the engine offers) under HEAD_PEAK at the 0.1 RMS
    reference level. Not a limiter: one number for the whole preset, the waveform and
    the crest are untouched. Needed where the fitted level swings (slow modulation, revs)
    and crest of the real clips do not fit under full scale at the reference RMS.
    -> (head_db, peak before).

    The peak is read before the engine's ceiling: a probe render that reached the ceiling
    was lowered by it (its peak reads CEILING whatever it was), so it is rendered again at
    a lower `level` (a pure gain, applied before the ceiling) and scaled back. Reading the
    lowered peak gave motor_small and toothbrush head_db -1.85 (= 0.8 / 0.99) and left
    motor_small on the ceiling in a quarter of its default renders."""
    from ..render.engines import rotary as eng

    p = dict(preset)
    p["head_db"] = 0.0
    peak = 0.0
    n = int(secs * SR)
    for kw, vary in HEAD_PROBE:
        for s in range(seeds):
            level = 1.0
            while True:
                y = eng.render(p, n, SR, np.random.default_rng(100 + s), vary=vary, level=level, **kw)
                pk = float(np.abs(y).max())
                if pk < eng.CEILING * (1.0 - 1e-9) or level < 1e-3:
                    break
                level *= 0.25
            peak = max(peak, pk / level)
    head = min(0.0, 20.0 * np.log10(HEAD_PEAK / max(peak, 1e-9)))
    return float(np.round(head, 2)), peak


def build(name: str, jobs: int = 4, man: list[dict] | None = None, out_dir: str = OUT, write: bool = True, log=print):
    """Fit family `name` from its fitting clips (held-out uploaders excluded) and write the preset."""
    spec = FAMILIES[name]
    fit, held = split(name, man)
    fold = spec["kind"] == "bed"
    tracker = spec.get("tracker", "shs")
    stats = analyse_many(fit, spec["lo"], spec["hi"], jobs, fold=fold, tracker=tracker)
    preset, diag = pool(name, stats)
    ok_ids = {str(c["id"]) for c in fit if "f0_med" in stats.get(str(c["id"]), {})}
    pers = per_many([c for c in fit if str(c["id"]) in ok_ids], spec["lo"], spec["hi"], jobs)
    preset["_per"] = float(np.nanmedian(pers)) if np.isfinite(pers).any() else float("nan")
    diag["per_clips"] = preset["_per"]
    grs = grain_many([c for c in fit if str(c["id"]) in ok_ids], stats, jobs)
    preset["_grain"] = float(np.nanmedian(grs)) if np.isfinite(grs).any() else float("nan")
    diag["grain_clips"] = preset["_grain"]
    lns = lines_many([c for c in fit if str(c["id"]) in ok_ids], stats, jobs)
    preset["_lines"] = np.nanmedian(lns, axis=0).tolist() if len(lns) and np.isfinite(lns).any() else None
    diag["lines_clips"] = preset["_lines"]
    preset["event"] = 1 if spec["kind"] == "event" else 0
    diag["calib"] = calibrate(preset, spec["lo"], spec["hi"], fold, tracker=tracker)
    diag["tracker"] = tracker
    preset.pop("_hb", None)
    preset.pop("_per", None)
    preset.pop("_grain", None)
    preset.pop("_lines", None)
    preset["head_db"], diag["head_peak"] = headroom(preset)
    diag["head_db"] = preset["head_db"]
    used = [c for c in fit if str(c["id"]) in stats and "error" not in stats[str(c["id"])] and "f0_med" in stats[str(c["id"])]]
    credits = [pack.credit(name, c) for c in used]
    diag["held_out"] = len(held)
    if write:
        write_preset(name, preset, credits, out_dir,
                     note=f"Fitted from {len(used)} open clips (FSD50K) of family {name}; {len(held)} clips of other uploaders held out.")
    log(f"{name}: {len(used)}/{len(fit)} clips, f0 {diag['f_nom']:.1f} Hz ({diag['range_oct']:.2f} oct), "
        f"resid {diag['fit_resid_db']:.1f} dB, modes {diag['modes']}, whine {diag['whine']}, revs {diag['revs']}, bites {diag['bites']}")
    return preset, diag


def write_preset(name: str, preset: dict, credits: list[str], out_dir: str, note: str = "") -> str:
    os.makedirs(out_dir, exist_ok=True)
    body = pack.literal(pack.pack(preset))
    prov = "\n".join(f"    {p!r}," for p in credits)
    src = (f'"""Rotary preset `{name}`. GENERATED by `scripts/fit_rotary.py`; do not edit by hand.\n\n'
           f"Numbers only (no audio). {note}\n" + '"""\n\n# fmt: off\n'
           f"PRESET = {body}\n\nPROVENANCE = (\n{prov}\n)\n")
    path = os.path.join(out_dir, f"{name}.py")
    with open(path, "w") as fh:
        fh.write(src)
    names = sorted(f[:-3] for f in os.listdir(out_dir) if f.endswith(".py") and not f.startswith("_"))
    with open(os.path.join(out_dir, "_index.py"), "w") as fh:
        fh.write('"""GENERATED by `scripts/fit_rotary.py`: the rotary presets."""\n\nNAMES = (\n')
        fh.write("".join(f"    {n!r},\n" for n in names))
        fh.write(")\n")
    return path


def seed_of(name: str) -> int:
    return zlib.crc32(name.encode()) & 0xFFFF
