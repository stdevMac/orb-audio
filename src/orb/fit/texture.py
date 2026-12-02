"""A sustained sound -> the statistics `core.render_texture` plays.

The fit is analysis by synthesis. The recording's statistics are measured
(`texstats.measure`: band levels, the distribution of each band's level, its
modulation spectrum from 0.06 to 128 Hz, the correlations between bands
below and above 4 Hz), the preset is rendered, the same statistics are
measured on the render, and the preset's numbers are moved by the
difference until the two agree. All layers are in the render while this
happens, so the noise layer ends up explaining exactly what the others do
not:

  harmonic   what repeats with the cycle of a rotary source (f0 by
             autocorrelation, tracked; the mean cycle over blocks of 8 cycles
             is the harmonic part), with how the noise pulses with the cycle;
  events     onsets that plain noise of the same spectrum would not produce
             (`microevents`): rate, clustering, energy law and the
             distributions of frequency, decay and chirp, calibrated by
             running the same detector on the render;
  noise      everything else.

A layer has to earn its place: the layers are fitted on the first half of
the recording and every combination is scored against the second half (the
same statistics, plus the detected event statistics and the periodicity).
An event or harmonic layer is kept only where it brings the render closer
to audio the fit did not see.

The preset is normalised to a total RMS of 0.1 (-20 dBFS); `rms` lowers the
played level of a sound whose peaks would otherwise clip.
"""

from __future__ import annotations

from itertools import combinations
from math import gcd  # noqa: F401  (kept for callers that imported it from here)

import numpy as np
from scipy.signal import find_peaks, resample_poly

from ..render.engines import core
from ..render.engines.core import TAU
from . import evstats, microevents, swell, texstats

REF_RMS = core.REF_RMS
GROUPS = 20  # the level distributions and modulation spectra are stored per pair of ERB bands
MARGIN = 0.05  # a layer must lower the held-out score by this share to be kept
LAYERS = ("ev", "har", "sw")  # what a texture can have besides its noise bands
EV_CAP_DB = 1.0  # the event layer alone stays this far under a band's power (1 dB: 80 % of it)
# How a band's power is split between the event layer and the noise:
#   "bed"  the noise holds the recording's bed, the power that the lower half of the band's level
#          distribution implies (`bed_share`), and the events all the rest, band by band: a fire's
#          bed lies 25 to 35 dB under the power of its bands over 3 kHz, the crackles carry the rest
#   "cap"  (phase 3) the events as calibrated on the detector, held EV_CAP_DB under the band's
#          power, and the noise the rest, at least 5 % of it: in the bands where the events must
#          carry 99 % of the power the noise kept 70 to 95 % of it, a bed 7 dB too high and steady
EV_FILL = "bed"
EV_EQ_MAX = 30.0  # dB, how far the bed split may raise the events in a band over their fitted spectrum
# The events the layer models: the loudest detected ones, this many times as many as the onsets a
# listener hears in the waveform (`evstats.onsets`, at least 12); the weaker detections are the
# ripples of the bed (fire: 200 detected in 11 s against 43 heard onsets). None: every detection.
HEARD = 2.0
# With the bed split, the band levels (`eq`) set how loud the events are; a render's detections are
# then those louder events, merged where they bunch, and fewer ripples of the bed, not a sample of
# the recording's. Calibrated on them, the level law lost its loud tail (fire: the top three levels
# 3 dB apart against 8 measured) and the bunching went to its limit (c 4: the events in a few
# bursts, 1.4 heard onsets a second against 3.9). True: the level law and the onset process stay
# as measured on the modelled events, only the decay follows the recording's sharpness.
EV_KEEP = True
MAINS = (50.0, 60.0, 100.0, 120.0)


# -- harmonic layer -------------------------------------------------------------------


def find_f0(x: np.ndarray, sr: int, lo: float = 12.0, hi: float = 400.0):
    """(f0, periodicity 0..1) of the whole signal, from the autocorrelation of
    its part under 1.5 kHz. The shortest period whose peak is within 10 % of
    the best one wins (so not a sub-harmonic)."""
    ds = max(1, sr // 6000)
    y = resample_poly(x, 1, ds) if ds > 1 else x
    fs = sr / ds
    y = y - y.mean()
    N = core.fast_len(2 * len(y))
    S = np.abs(np.fft.rfft(y, N)) ** 2
    f = np.fft.rfftfreq(N, 1 / fs)
    S[f < 0.6 * lo] = 0.0
    ac = np.fft.irfft(S, N)[: len(y) // 2]
    if ac[0] <= 0:
        return 0.0, 0.0
    ac = ac / ac[0] * (len(y) / (len(y) - np.arange(len(ac))))
    l0, l1 = int(fs / hi), min(int(fs / lo), len(ac) - 2)
    if l1 <= l0 + 2:
        return 0.0, 0.0
    pk, _ = find_peaks(ac[l0:l1])
    if not len(pk):
        return 0.0, 0.0
    pk = pk + l0
    best = float(ac[pk].max())
    if not best > 0.0:  # (no positive peak: nothing periodic)
        return 0.0, 0.0
    first = int(pk[np.nonzero(ac[pk] >= 0.9 * best)[0][0]])
    a, b, c = ac[first - 1], ac[first], ac[first + 1]
    off = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
    return float(fs / (first + off)), float(np.clip(best, 0.0, 1.0))


def track_f0(x: np.ndarray, sr: int, f0: float, span: float = 0.2):
    """f0 over time: (frame times, f0), by local autocorrelation within
    +-`span` (fraction) of the global value; frames of 6 periods."""
    ds = max(1, sr // 6000)
    y = resample_poly(x, 1, ds) if ds > 1 else x
    fs = sr / ds
    w = int(max(6.0 / f0, 0.06) * fs)
    hop = max(1, w // 3)
    l0, l1 = int(fs / (f0 * (1 + span))), int(fs / (f0 * (1 - span))) + 2
    ts, fs_ = [], []
    for s in range(0, len(y) - w - l1, hop):
        seg = y[s : s + w + l1]
        a = seg[:w] - seg[:w].mean()
        best, lag = -1.0, 0
        vals = np.array([float(np.dot(a, seg[l : l + w] - seg[l : l + w].mean())) for l in range(l0, l1)])
        nrm = np.array([float(np.linalg.norm(seg[l : l + w] - seg[l : l + w].mean())) for l in range(l0, l1)])
        vals = vals / np.maximum(nrm * float(np.linalg.norm(a)), 1e-12)
        i = int(np.argmax(vals))
        off = 0.0
        if 0 < i < len(vals) - 1:
            d = vals[i - 1] - 2 * vals[i] + vals[i + 1]
            off = 0.5 * (vals[i - 1] - vals[i + 1]) / d if d != 0 else 0.0
        ts.append((s + 0.5 * w) / fs)
        fs_.append(fs / (l0 + i + off) if vals[i] > 0.2 else np.nan)
    ts, fq = np.array(ts), np.array(fs_)
    if not len(ts) or np.all(np.isnan(fq)):
        return np.array([0.0]), np.array([f0])
    fq = np.where(np.isnan(fq), np.nanmedian(fq), fq)
    return ts, fq


def harmonic_layer(x: np.ndarray, sr: int, f0: float, max_h: int = 48, block: int = 8):
    """Split `x` into what repeats with the cycle and the rest.

    Returns (har dict without cyd / cyp, harmonic signal, cycle phase per
    sample in cycles with the fundamental at phase 0 in every block)."""
    ts, fq = track_f0(x, sr, f0)
    t = np.arange(len(x)) / sr
    fi = np.interp(t, ts, fq)
    phase = np.cumsum(fi) / sr
    P = int(2 ** np.ceil(np.log2(sr / np.percentile(fq, 5))))
    P = int(np.clip(P, 64, 8192))
    cycles = int(np.floor(phase[-1]))
    if cycles < 2 * block:
        return None, np.zeros(len(x)), phase
    grid = np.arange(cycles * P) / P
    xp = np.interp(grid, phase, x).reshape(cycles, P)
    nb = cycles // block
    xh_p = np.zeros_like(xp)
    amps, rel, lev = [], [], []
    theta = np.zeros(cycles)
    H = min(max_h, P // 2 - 1, int(0.45 * sr / np.percentile(fq, 95)))
    for i in range(nb):
        sl = slice(i * block, (i + 1) * block if i < nb - 1 else cycles)
        c = xp[sl].mean(axis=0)
        xh_p[sl] = c[None, :]
        F = np.fft.rfft(c) / P
        th1 = float(np.angle(F[1]))
        theta[sl] = th1
        amps.append(2 * np.abs(F[1 : H + 1]))
        rel.append(np.exp(1j * (np.angle(F[1 : H + 1]) - np.arange(1, H + 1) * th1)))
        lev.append(10 * np.log10(float(np.mean(c**2)) + 1e-20))
    A = np.sqrt(np.mean(np.array(amps) ** 2, axis=0))
    # the noise that survives averaging 8 cycles: a harmonic must stand above it
    resid_p = xp - xh_p
    nfloor = 2 * np.sqrt(np.mean(np.abs(np.fft.rfft(resid_p, axis=1)[:, 1 : H + 1] / P) ** 2, axis=0) / block)
    A = np.sqrt(np.maximum(A**2 - nfloor**2, 0.0))
    ph = np.angle(np.mean(np.array(rel), axis=0))
    ok = A > 0
    if not ok.any():
        return None, np.zeros(len(x)), phase
    last = int(np.nonzero(A > A.max() * 10 ** (-50 / 20))[0][-1]) + 1
    xh = np.interp(phase, grid, xh_p.ravel(), left=0.0, right=0.0)
    # the phase with the fundamental at 0 (so that `ph` and `cyp` mean the same thing in every block)
    ph_s = phase + np.interp(phase, np.arange(cycles) + 0.5, np.unwrap(theta)) / TAU
    smooth = np.convolve(np.r_[np.full(7, fq[0]), fq, np.full(7, fq[-1])], np.ones(15) / 15, mode="valid") if len(fq) > 15 else np.full(len(fq), fq.mean())
    drift_c = float(np.std(1200 * np.log2(smooth / np.median(fq))))
    zc = int(np.sum(np.diff(np.sign(smooth - np.median(smooth))) != 0))
    drift_r = float(np.clip(0.5 * zc / max(ts[-1] - ts[0], 1e-3), 0.05, 8.0)) if len(ts) > 1 else 0.5
    jit = float(np.std((fq - smooth) / smooth) * 100.0)
    har = {"_strong": int(np.sum(A[:last] > 1.73 * nfloor[:last])),
           "f0": float(np.median(fq)), "h": (20 * np.log10(np.maximum(A[:last], 1e-7))).tolist(),
           "ph": ph[:last].tolist(), "jit": jit, "shim": float(min(np.std(lev), core.SHIM_MAX)),
           "drift": (drift_c, drift_r)}
    return har, xh, ph_s


def cycle_modulation(x: np.ndarray, sr: int, phase: np.ndarray, bands: int = core.N_BANDS, harmonics: int = 3):
    """How each noise band pulses with the cycle: (depth, phase) per band and
    cycle harmonic, e(t) = mean (1 + sum_h 2 d_h cos(2 pi h phase + p_h))."""
    bk = core.Bank(core.fast_len(len(x)), sr, bands)
    X = bk.spectrum(np.r_[x, np.zeros(bk.n - len(x))])
    d, p = np.zeros((bands, harmonics)), np.zeros((bands, harmonics))
    for b in range(bands):
        if bk.k1[b] <= bk.k0[b]:
            continue
        tb = bk.times(b)
        keep = tb < len(x) / sr
        e = (np.abs(bk.analyze(X, b)) ** 2)[keep]
        if e.mean() <= 0:
            continue
        pb = np.interp(tb[keep] * sr, np.arange(len(phase)), phase)
        for h in range(harmonics):
            if (h + 1) * (pb[-1] - pb[0]) / max(tb[keep][-1], 1e-6) > 0.4 * bk.rate(b):
                break  # the band is too slow to pulse at this rate
            c = np.mean(e * np.exp(-1j * TAU * (h + 1) * pb)) / e.mean()
            d[b, h], p[b, h] = min(abs(c), 0.5), np.angle(c)
    return d, p



def persistence(x: np.ndarray, sr: int, f0: float) -> float:
    """How well the signal still repeats after 8 periods, relative to after
    one (autocorrelation ratio): near 1 for a running machine, near 0 for a
    resonance that noise happens to excite."""
    if f0 <= 0:
        return 0.0
    ds = max(1, sr // 6000)
    y = resample_poly(x, 1, ds) if ds > 1 else x
    fs = sr / ds
    y = y - y.mean()
    N = core.fast_len(2 * len(y))
    S = np.abs(np.fft.rfft(y, N)) ** 2
    S[np.fft.rfftfreq(N, 1 / fs) < 0.6 * 12.0] = 0.0
    ac = np.fft.irfft(S, N)[: len(y) // 2]
    T = fs / f0
    if ac[0] <= 0 or 8.3 * T + 2 >= len(ac):
        return 0.0

    def peak(k):
        a, b = int(k * T * 0.97), int(k * T * 1.03) + 2
        return float(ac[a:b].max())

    one = peak(1)
    return float(np.clip(peak(8) / one, 0.0, 1.0)) if one > 0 else 0.0


def fit_harmonic(x: np.ndarray, sr: int, bands: int = core.N_BANDS, min_periodicity: float = 0.35,
                 min_persistence: float = 0.4):
    """The harmonic layer of `x`, or None when `x` is not a rotary source:
    it must repeat (periodicity), keep repeating (persistence over 8
    periods), show at least two harmonics clear of the noise, carry more than
    a thirtieth of the power, and not be mains hum. Returns (har, diag).
    (Where the layer then has to pass the held-out test, `fit_texture` lets
    weaker candidates through: 0.2 and 0.1.)"""
    f0, per = find_f0(x, sr)
    dg = {"f0": f0, "periodicity": per, "persistence": persistence(x, sr, f0)}
    if per < min_periodicity or f0 <= 0 or dg["persistence"] < min_persistence:
        return None, dg
    har, xh, phase = harmonic_layer(x, sr, f0)
    if har is None:
        return None, dg
    strong = har.pop("_strong", 0)
    dg["harm_db"] = 10 * np.log10(max(float(np.mean(xh**2)), 1e-14) / max(float(np.mean(x**2)), 1e-14))
    dg["strong"] = strong
    hum = any(abs(har["f0"] / m - 1.0) < 0.007 for m in MAINS) and har["drift"][0] < 3.0 and har["jit"] < 0.3
    dg["hum"] = bool(hum)
    if strong < 2 or dg["harm_db"] < -15.0 or hum:
        return None, dg
    d, p = cycle_modulation(x - xh, sr, phase, bands)
    if d.max() > 0.03:
        har["cyd"], har["cyp"] = d, p
    return har, dg


# -- the noise layer: analysis by synthesis ---------------------------------------------


def _render(preset: dict, n: int, sr: int, seed: int, even: bool = False) -> np.ndarray:
    return core.render_texture(preset, n, sr, np.random.default_rng(seed), channels=1, vary=0.0, even=even)


def _fill(row: np.ndarray) -> np.ndarray:
    ok = np.isfinite(row)
    if not ok.any():
        return np.zeros(len(row))
    return np.interp(np.arange(len(row)), np.nonzero(ok)[0], row[ok])


def init_noise(T: dict) -> dict:
    """The noise parameters to start from, straight from the target's statistics."""
    live = T["live"]
    q = texstats.pool(T["q"], GROUPS)
    q = 0.6 * (q - q[:, 3:4])  # (the band noise itself supplies part of the spread)
    with np.errstate(all="ignore"):
        ms = 10.0 * np.log10(np.maximum(texstats.pool(T["ms"], GROUPS), 1e-3))
    ms = np.array([_fill(r) for r in ms])
    ms -= ms.max(axis=1, keepdims=True)
    return {"lv": np.where(live, T["lv"], -140.0), "q": q, "ms": np.maximum(ms, -40.0),
            "cs": texstats.loadings(T["cs"], live), "cf": texstats.loadings(T["cf"], live),
            "_ds": T["cs"].copy(), "_df": T["cf"].copy()}


def background_q(q) -> np.ndarray:
    """The level distribution of a noise layer that has an event layer next
    to it: it spreads upwards no further than it does downwards. The bursts
    (the positive skew of the levels) are then the events' to make. A noise
    layer free to hold them leaves the events nothing to explain, makes
    bursts of its own that no event is tied to, and the events are calibrated
    away; which of the two descriptions is the better one is decided on
    held-out audio (`fit_texture`)."""
    return _mirror_lower(q)


def _mirror_lower(q) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    q = q - q[:, 3:4]
    up = np.stack([-q[:, 2], -q[:, 1], -q[:, 0], -q[:, 0] * (core.Q_Z[7] / core.Q_Z[6])], axis=1)
    q[:, 4:] = np.minimum(q[:, 4:], up)
    return np.sort(q, axis=1)


def bed_share(T: dict) -> np.ndarray:
    """Per band, the share of the recording's power that is its bed: the
    mean power of the level distribution that has the band's own median and
    its lower half mirrored upwards (`background_q`), over the band's mean
    power. Near 1 for a steady noise, 0.001 for a band of sparse clicks."""
    q = np.asarray(T["q"], dtype=float)
    m = np.array([core.level_curve(r)[1] for r in _mirror_lower(q)])
    return np.clip(10.0 ** (q[:, 3] / 10.0) * m, 1e-4, 1.0)


def heard(det: dict, x: np.ndarray, sr: int, mult: float | None = 2.0) -> dict:
    """The detected events `det` of `x` that the event layer models: the
    loudest, `mult` times as many as the onsets a listener hears (at least
    12), in time order."""
    if mult is None:
        return det
    k = int(max(12, round(mult * len(evstats.onsets(x, sr)))))
    a = np.asarray(det["a"])
    if len(a) <= k:
        return det
    keep = np.sort(np.argsort(a)[::-1][:k])
    return {**det, **{f: np.asarray(det[f])[keep] for f in ("t", "a", "band", "t60", "prof", "dur")
                      if f in det and np.ndim(det[f]) and len(det[f]) == len(a)}}


def refine(preset: dict, T: dict, sr: int, n: int, iters: int = 6, seeds=(0, 1)):
    """Move the noise parameters of `preset` (in place of a copy) until a
    render has the statistics `T`; the other layers are rendered as they
    are. Returns (the best preset met, its distance dict)."""
    p = dict(preset)
    live = T["live"]
    tq = T["q"] - T["q"][:, 3:4]
    best, best_d = None, None
    # The band levels are not iterated: the renderer divides every band's level curve by its own
    # mean power, so `lv` IS the expected power, and moving it until two particular noise draws
    # agree with the recording would only fit those draws (a sparse sound's mean power over a few
    # seconds is itself a draw). The noise gets what the recording has, less what the events hold.
    t_pow = 10.0 ** (T["lv"] / 10.0)
    h_pow = np.zeros(len(live))
    if p.get("har"):  # what the harmonics hold of each band is not the noise's
        h_pow = 10.0 ** (texstats.band_lv(
            core.render_texture(p, n, sr, np.random.default_rng(99), channels=1, vary=0.0, layers=("harm",))
            * (REF_RMS / p.get("rms", REF_RMS)), sr) / 10.0)
    p["lv"] = np.where(live, 10.0 * np.log10(np.maximum(t_pow - h_pow, 0.05 * t_pow)), -140.0)
    bed = bed_share(T) if p.get("ev") and EV_FILL == "bed" else None
    for it in range(iters + 1):
        if p.get("ev"):
            ev = dict(p["ev"])
            eq = np.asarray(ev.get("eq", np.zeros(len(live))), dtype=float)
            e_lv = np.mean([texstats.band_lv(
                core.render_texture(p, n, sr, np.random.default_rng(100 + s), channels=1, vary=0.0, layers=("events",))
                * (REF_RMS / p.get("rms", REF_RMS)), sr) for s in range(3)], axis=0)
            if bed is not None:
                # the events carry what the band has over its bed (less the harmonics' part), band by band
                goal = np.where(live, 10.0 * np.log10(np.maximum(t_pow * (1.0 - bed) - h_pow, 1e-4 * t_pow)),
                                T["lv"].max() - 80.0)
                ev["eq"] = np.clip(eq + (goal - e_lv), -60.0, EV_EQ_MAX)
                floor = np.minimum(bed, 0.05)
            else:
                # the event layer alone may hold at most EV_CAP_DB under a band's power: the rest is the noise's
                over = np.where(live, e_lv - (T["lv"] - EV_CAP_DB), e_lv - (T["lv"].max() - 80.0))
                ev["eq"] = np.clip(np.minimum(eq, eq - np.maximum(over, 0.0)), -60.0, 0.0)
                floor = 0.05
            p["ev"] = ev
            e_pow = 10.0 ** ((e_lv + ev["eq"] - eq) / 10.0)
            p["lv"] = np.where(live, 10.0 * np.log10(np.maximum(t_pow - e_pow - h_pow, floor * t_pow)), -140.0)
        # (the slowest modulation octaves at their expected power: with the one or two bins a clip
        # has there, the same two seeds drew low for every clip and every fit raised its slow
        # weights to make up for it, 6 to 9 dB too much slow movement in any other render)
        G = texstats.average([texstats.measure(_render(p, n, sr, s, even=True), sr) for s in seeds])
        d = texstats.distance(T, G)
        d["crest"] = G["crest"]
        if best_d is None or d["total"] < best_d["total"]:
            best, best_d = dict(p), d
        if it == iters:
            break
        if p.get("sp") is not None and "fine" in T:
            # the long-term spectrum of the whole render against the recording's, a quarter of a
            # band apart: the shape inside the bands follows the recording both ways; a whole band
            # is only ever taken down (its level is `lv`'s, and a render 2 dB over is a draw), which
            # is what removes the sidebands that fast level changes throw into a quiet neighbour
            df_ = np.clip(T["fine"] - G["fine"], -30.0, 30.0)
            ff = core.fine_freqs(len(df_))
            df_ = np.where((ff < 30.0) | (ff > core.F_TOP), np.minimum(df_, 0.0), df_)  # (no bands out there)
            if p.get("har"):  # (the lines are the harmonic layer's, at whatever speed it is played)
                df_ = texstats.decomb(df_, float(p["har"]["f0"]))
            bp = texstats.band_part(df_)
            p["sp"] = np.clip(np.asarray(p["sp"], dtype=float) + 0.7 * (df_ - bp) + 0.7 * np.minimum(bp + 2.0, 0.0),
                              texstats.SP_MIN, texstats.SP_MAX)
        q = np.asarray(p["q"], dtype=float) + 0.6 * texstats.pool(tq - (G["q"] - G["q"][:, 3:4]), GROUPS)
        q = np.sort(np.clip(q, -45.0, 30.0), axis=1)
        p["q"] = q - q[:, 3:4]
        if p.get("ev"):
            p["q"] = background_q(p["q"])
        ms = np.asarray(p["ms"], dtype=float) + 0.5 * texstats.pool(np.clip(texstats.mod_db(T, G), -20.0, 20.0), GROUPS)
        p["ms"] = np.maximum(ms - ms.max(axis=1, keepdims=True), -40.0)
        p["_ds"] = np.clip(p["_ds"] + 0.5 * (T["cs"] - G["cs"]), -1.0, 1.0)
        p["_df"] = np.clip(p["_df"] + 0.5 * (T["cf"] - G["cf"]), -1.0, 1.0)
        p["cs"], p["cf"] = texstats.loadings(p["_ds"], live), texstats.loadings(p["_df"], live)
    return best, best_d


def _fit_layers(x: np.ndarray, sr: int, use_ev: bool, use_har: bool, iters: int = 6, start: dict | None = None,
                T: dict | None = None, det: dict | None = None, tested: bool = False, use_sw: bool = False):
    """Fit `x` (at REF_RMS) with the given layers. Returns (preset with the
    working keys `_ds` / `_df`, diagnostics); a layer that cannot be fitted
    is left out (see `diag['layers']`)."""
    n = len(x)
    T = T if T is not None else texstats.measure(x, sr)
    dg: dict = {}
    p = init_noise(T)
    if start is not None:  # the noise layer of an earlier fit of (part of) the same sound
        for k in ("q", "ms"):
            p[k] = np.asarray(start[k], dtype=float).copy()
    p.update({"kind": "texture", "v": 2})
    if use_har:
        har, hd = fit_harmonic(x, sr, min_periodicity=0.2, min_persistence=0.1) if tested else fit_harmonic(x, sr)
        dg.update(hd)
        if har is not None:
            p["har"] = har
    # where in each band the power sits (the harmonics' lines are their own layer's)
    p["sp"] = texstats.fine_shape(x, sr, robust="har" in p)
    if "har" in p:
        p["sp"] = texstats.decomb(p["sp"], float(p["har"]["f0"]))
    if use_sw:
        # (a cycle the clip shows only twice counts where unseen audio then decides: `tested`)
        sw = swell.fit(x, sr) if tested else swell.fit(x, sr, min_ac=0.5, min_cycles=4)
        if sw is not None:
            p["sw"] = sw
    ev = None
    if use_ev:
        det = heard(det if det is not None else microevents.detect(x, sr), x, sr, HEARD)
        target = microevents.summary(det)
        ev = microevents.describe(x, sr, det)
        dg["ev_target"] = target
    if ev is not None:
        p["ev"] = ev
        if not (start is not None and start.get("ev")):
            if start is None:  # the noise alone first: how far its levels spread downwards
                p.pop("ev")
                p, _ = refine(p, T, sr, n, 3, seeds=(0,))
                p["ev"] = ev
            p["q"] = background_q(p["q"])
        m = min(n, 16 * sr)
        mu0 = microevents.amp_mid(ev["amp"])
        amp0 = np.asarray(ev["amp"], dtype=float)
        floor = microevents.level_floor(det)
        sharp0 = microevents.sharpness(x, sr, det)
        for _ in range(4):
            p, d = refine(p, T, sr, n, 3, seeds=(0,))
            y7 = _render(p, m, sr, 7)
            dgot = microevents.detect(y7, sr, det["thr"])
            got = microevents.summary(dgot, floor)
            p["ev"] = microevents.calibrate(p["ev"], target, got, levels=(det["a"], det["dur"], dgot["a"], dgot["dur"]),
                                            sharp=(sharp0, microevents.sharpness(y7, sr, dgot)))
            # the level law stays within 10 dB of what was measured: every level of the measured
            # distribution (where the noise's own ripples make the weak detections of a render, the
            # weak levels would otherwise be calibrated down without end, and the rate up with them)
            if EV_FILL == "bed" and EV_KEEP:
                p["ev"] = {**p["ev"], "amp": list(ev["amp"]), "c": ev["c"], "fb": ev["fb"], "rate": ev["rate"]}
            elif int(p["ev"]["amp"][0]) == 2 and len(p["ev"]["amp"]) == len(amp0):
                v = np.sort(np.clip(np.asarray(p["ev"]["amp"][1:], dtype=float), amp0[1:] - 10.0, amp0[1:] + 10.0))
                p["ev"]["amp"] = [2.0] + [float(a) for a in v]
            else:
                mid = microevents.amp_mid(p["ev"]["amp"])
                p["ev"]["amp"] = microevents.shift_amp(p["ev"]["amp"], float(np.clip(mid, mu0 - 10.0, mu0 + 10.0)) - mid)
        low = int(p["ev"]["amp"][0]) == 2 and len(p["ev"]["amp"]) == len(amp0) and bool(
            np.all(np.asarray(p["ev"]["amp"][6:]) <= amp0[6:] - 9.5))
        if low or p["ev"]["rate"] < max(1.0, 0.2 * target["lam"]):
            # the noise makes (nearly) all of the detected events by itself (the loud levels were
            # calibrated down as far as they may go, or the rate was): there is no event layer
            dg["ev_dropped"] = float(p["ev"]["rate"])
            p.pop("ev")
            ev = None
            if start is not None:
                p["q"] = np.asarray(start["q"], dtype=float).copy()
        else:
            p, d = refine(p, T, sr, n, iters)
            dg["ev_got"] = microevents.summary(microevents.detect(_render(p, m, sr, 8), sr, det["thr"]))
    if ev is None:
        p, d = refine(p, T, sr, n, iters)
    dg["dist"] = d
    dg["layers"] = [k for k in ("ev", "har", "sw") if k in p]
    return p, dg


def score(preset: dict, x: np.ndarray, sr: int, T: dict | None = None, det: dict | None = None,
          seeds=(11, 12)) -> dict:
    """How far renders of `preset` are from `x` (audio the fit has not seen):
    the statistics distance, the event-statistics distance through the
    detector with the thresholds of `x`, and the periodicity difference.
    `total` = stats + 2 events + 10 |periodicity difference| + 2 f0 error
    (octaves) + crest error (dB) / 3."""
    n = len(x)
    T = T if T is not None else texstats.measure(x, sr)
    det = det if det is not None else microevents.detect(x, sr)
    sm = microevents.summary(det)
    f0, per = find_f0(x, sr)
    ys = [_render(preset, n, sr, s) for s in seeds]
    G = texstats.average([texstats.measure(y, sr) for y in ys])
    d = texstats.distance(T, G)
    # peakiness: how far the crest factor is off, dB (band envelopes at 512 Hz do not see how
    # sharp a click is; the waveform's peaks do)
    cr = float(abs(20.0 * np.log10(max(G["crest"], 1.0) / max(T["crest"], 1.0))))
    evd = [microevents.distance(sm, microevents.summary(microevents.detect(y, sr, det["thr"]))) for y in ys]
    ev = {k: float(np.nanmean([e[k] for e in evd])) if np.isfinite([e[k] for e in evd]).any() else float("nan")
          for k in evd[0]}
    pers = [find_f0(y, sr) for y in ys]
    hp = float(np.mean([abs(per - g[1]) for g in pers]))
    # f0 error (octaves) counts only where the recording is periodic
    hf = float(np.mean([min(abs(np.log2(max(g[0], 1.0) / f0)), 1.0) for g in pers])) if per >= 0.35 and f0 > 0 else 0.0
    # the cycle of a swell: where the recording's level repeats (autocorrelation at its period),
    # how much less the renders' level repeats at that lag
    sw_t = swell.measure(x, sr)
    sw = 0.0
    if sw_t["ac"] >= swell.MIN_AC and sw_t["sd"] >= swell.MIN_SD:
        got = [swell.measure(y, sr, at=sw_t["p"])["ac_at"] for y in ys]
        sw = float(np.mean([abs(sw_t["ac"] - (g if np.isfinite(g) else 0.0)) for g in got]))
    # what the event layer is for, on the waveform (onsets, crest and level tail per band, 2-50 Hz
    # modulation, the events' share against the bed): reported, compared by the family (`library`)
    evm = evstats.average([evstats.measure(y, sr) for y in ys])
    return {"stats": d, "events": ev, "harm": hp, "f0_oct": hf, "crest_db": cr, "swell": sw, "evm": evm,
            "total": d["total"] + 2.0 * ev["total"] + 10.0 * hp + 2.0 * hf + cr / 3.0 + 4.0 * sw}


CREST_DRAWS = (21, 22, 23, 24)  # the extra renders whose crest sets the playback level
LOUDEST_RATE = 2.0  # events per second of the render with every event at the top of its level law


def loudest_events(p: dict) -> dict:
    """`p` with every micro-event at the top of its level law, and few enough
    (LOUDEST_RATE) not to pile up: what the loudest event the law can draw
    peaks at, over the bed and the harmonics as they are."""
    ev = dict(p["ev"])
    a = [float(v) for v in ev.get("amp", (0, -40.0, 6.0, -60.0, -20.0))]
    if int(a[0]) == 2:
        top = max(a[1:])
    else:
        law, mu, sd, lo, hi = (a + [0.0, 6.0, -1e9, 1e9])[:5] if len(a) < 5 else a[:5]
        top = hi if hi < 1e8 else mu + 4.0 * sd
    ev["amp"] = [0, top, 0.0, top, top]
    ev["rate"] = min(float(ev.get("rate", 0.0)), LOUDEST_RATE)
    return {**p, "ev": ev}


def _clean(p: dict, crest_t: float, crest_g: float, n: int = 0, sr: int = 0) -> dict:
    out = {k: v for k, v in p.items() if not k.startswith("_")}
    crest = max(crest_t, crest_g)
    out["crest"] = float(crest_t)
    if n > 0 and sr > 0:
        # the crest of one or two renders is one draw of it: the playback level is set by the worst
        # of a few more, both channels, as played (the noise, the event times and the shimmer differ)
        m = int(min(n, 10 * sr))
        rs = []
        for s in CREST_DRAWS:
            y = core.render_texture(out, m, sr, np.random.default_rng(s), channels=2)
            r = float(np.sqrt(np.mean(y**2)))
            if r > 0:
                crest = max(crest, float(np.abs(y).max()) / r)
                rs.append(r)
        if out.get("ev") and float(out["ev"].get("rate", 0.0)) > 0.0 and rs:
            # ... and by the loudest event the level law can draw: a sparse sound's loudest crackle
            # may come once a minute, and a few renders of ten seconds catch it or not (one fit
            # peaked at 0.12 of full scale in half its draws and at 1.8 in one)
            y = core.render_texture(loudest_events(out), m, sr, np.random.default_rng(CREST_DRAWS[0]), channels=2)
            crest = max(crest, float(np.abs(y).max()) / float(np.mean(rs)))
    # played so that its peaks stay near 0.6 of full scale at most (two channels, panned events)
    out["rms"] = float(min(REF_RMS, 0.6 / max(crest, 1.0)))
    return out


def fit_texture(x: np.ndarray, sr: int, bands: int = core.N_BANDS, events: bool = True, harmonic: bool = True,
                select: bool = True, iters: int = 6, layers=None, swells: bool = True):
    """Fit a sustained sound. Returns (texture preset, diagnostics).

    events / harmonic / swells  allow those layers at all.
    layers             the layers to fit (a set of "ev", "har", "sw") whatever
                       this clip's own selection says: the held-out scores
                       are still measured and reported.
    select             choose the layers by fitting the first half and
                       scoring the second (needs 8 s); otherwise every
                       allowed layer that can be fitted is kept.
    """
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    rms = float(np.sqrt(np.mean(x**2)))
    if rms <= 0:
        raise ValueError("silent texture")
    x = x * (REF_RMS / rms)
    n = len(x)
    diag: dict = {"rms": rms, "dur": n / sr}
    use_ev, use_har, use_sw = events, harmonic, swells
    start = None
    if select and n >= 8 * sr and (events or harmonic or swells):
        A, B = x[: n // 2], x[n // 2 :]
        ta, da = texstats.measure(A, sr), microevents.detect(A, sr)
        tb, db = texstats.measure(B, sr), microevents.detect(B, sr)
        base, bd = _fit_layers(A, sr, False, False, iters, T=ta)
        cands = {"noise": base}
        full, fd = _fit_layers(A, sr, events, harmonic, iters, start=base, T=ta, det=da, tested=True, use_sw=swells)
        has = sorted(fd["layers"])
        diag.update({k: fd[k] for k in ("f0", "periodicity", "persistence", "harm_db", "strong", "hum") if k in fd})
        if has:
            cands["+".join(["noise"] + has)] = full
        for r in range(1, len(has)):  # every smaller set of the layers that could be fitted
            for keep in combinations(has, r):
                c = {k: v for k, v in full.items() if k not in LAYERS or k in keep}
                if "ev" in has and "ev" not in keep:  # without the events the bursts are the noise's again
                    c["q"] = np.asarray(base["q"], dtype=float).copy()
                cands["+".join(("noise",) + keep)], _ = refine(c, ta, sr, len(A), 3)
        full_sc = {k: score(v, B, sr, tb, db) for k, v in cands.items()}
        sc = {k: v["total"] for k, v in full_sc.items()}
        diag["select"] = sc
        diag["parts"] = {k: {"spectrum": v["stats"]["spectrum"], "quant": v["stats"]["quant"], "mod": v["stats"]["mod"],
                             "corr": v["stats"]["corr"], "asym": v["stats"]["asym"], "ev_rate": v["events"]["rate"],
                             "ev_amp": v["events"]["amp"], "ev_cv": v["events"]["cv"], "harm": v["harm"], "crest_db": v["crest_db"],
                             "swell": v["swell"], "over": v["stats"]["over"], "events": v["events"]["total"]}
                         for k, v in full_sc.items()}
        diag["evm"] = {k: v["evm"] for k, v in full_sc.items()}
        diag["evm_real"] = evstats.measure(B, sr)
        pick = "noise"
        for k in sorted(sc, key=lambda k_: k_.count("+")):  # fewer layers first
            if k != pick and sc[k] < sc[pick] * (1.0 - MARGIN):
                pick = k
        diag["picked"] = pick
        use_ev, use_har, use_sw = (k in pick.split("+") for k in LAYERS)
        start = cands[pick]
    if layers is not None:  # the layers are decided (by the family, on held-out audio over the class)
        use_ev, use_har, use_sw = (k in layers for k in LAYERS)
        if start is not None:
            key = "+".join(["noise"] + sorted(layers))
            start = cands.get(key)  # (None: this clip's first half could not be fitted with them)
            diag["picked"] = key if key in cands else ""
    tx = texstats.measure(x, sr)
    p, dg = _fit_layers(x, sr, use_ev, use_har, iters if start is None else max(3, iters - 2), start=start, T=tx,
                        tested=start is not None or layers is not None, use_sw=use_sw)
    diag.update(dg)
    return _clean(p, tx["crest"], dg["dist"]["crest"], n, sr), diag


# -- the bed under the bursts (a family option: `library.FAMILIES[...]["bedburst"]`) ----------
# The refinement matches every band's own level distribution, and what the bands share. It has no
# full-band statistic: when the shared fast modulators come out weaker than the recording's, the
# troughs and peaks of forty bands average out in the sum. Fire's renders: the quiet frames' level
# 6 dB over the recordings' (-5 against -11 dB under the RMS) and the bursts 13 against 20 dB over
# them (orb2 fitcore/user7_fire.txt, 157 clips). The step below searches two numbers the renderer
# already reads, per prototype against its own recording: how much of each band's fast movement is
# shared (`cf` row norms, from the fit's towards 0.98) and the depth of the level curves (`q` about
# their medians). Nothing changes in the renderer.
BB_HOP = 0.005  # s, the frames the levels are read on
BB_SHARE = (0.0, 0.25, 0.5, 0.75, 1.0)  # of the way from the fitted row norm of `cf` to 0.98
BB_DEPTH = (1.0, 1.2, 1.4, 1.6, 1.8, 2.0)  # level curves scaled about their medians
BB_GAIN = 1.0  # dB the summed error must drop by for the prototype to change


def bed_burst(x: np.ndarray, sr: int) -> tuple[float, float]:
    """(bed, bursts over the bed), dB: the 25th percentile of the 5 ms frame
    power against the RMS, and the 99th over the 25th."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    r = float(np.sqrt(np.mean(x**2)))
    h = int(BB_HOP * sr)
    m = len(x) // h
    if r <= 0 or m < 8:
        raise ValueError("too short or silent")
    p = ((x[: m * h] / r) ** 2).reshape(m, h).mean(axis=1) + 1e-14
    p25, p99 = np.percentile(p, 25.0), np.percentile(p, 99.0)
    return float(10.0 * np.log10(p25)), float(10.0 * np.log10(p99 / p25))


def with_bed_burst(p: dict, share: float, depth: float) -> dict:
    """`p` with its fast shared loadings moved `share` of the way to a row
    norm of 0.98 and its level curves scaled by `depth` about their medians
    (held in -45..30 dB, as the fit holds them)."""
    out = dict(p)
    if p.get("q") is not None and depth != 1.0:
        q = np.asarray(p["q"], dtype=float)
        q = np.sort(np.clip(q[:, 3:4] + float(depth) * (q - q[:, 3:4]), -45.0, 30.0), axis=1)
        out["q"] = q - q[:, 3:4]
    if p.get("cf") is not None and share > 0.0:
        cf = np.asarray(p["cf"], dtype=float)
        nr = np.sqrt(np.sum(cf**2, axis=1))
        goal = nr + float(share) * (0.98 - nr)
        out["cf"] = cf * np.where(nr > 1e-6, goal / np.maximum(nr, 1e-6), 1.0)[:, None]
    return out


def match_bed_burst(p: dict, x: np.ndarray, sr: int, n_s: float = 12.0, seeds=(0, 1),
                    shares=BB_SHARE, depths=BB_DEPTH) -> tuple[dict, dict]:
    """The prototype `p` with the (share, depth) of `with_bed_burst` whose
    renders' bed and bursts (`bed_burst`, mean of `seeds`) are nearest the
    recording `x`'s (summed absolute dB). `p` is returned as it is unless
    the error drops by BB_GAIN; the playback level (`rms`) is set again from
    the new crest. Returns (prototype, report)."""
    tb, tu = bed_burst(x, sr)
    n = int(n_s * sr)

    def meas(c):
        v = np.array([bed_burst(_render(c, n, sr, s), sr) for s in seeds])
        return float(v[:, 0].mean()), float(v[:, 1].mean())

    rows = []
    for sh in shares:
        for d in depths:
            b, u = meas(with_bed_burst(p, sh, d))
            rows.append({"share": sh, "depth": d, "bed": b, "burst": u, "err": abs(b - tb) + abs(u - tu)})
    base = next(r for r in rows if r["share"] == 0.0 and r["depth"] == 1.0)
    best = min(rows, key=lambda r: r["err"])
    rep = {"target": {"bed": tb, "burst": tu}, "before": {k: base[k] for k in ("bed", "burst", "err")},
           "after": {k: best[k] for k in ("bed", "burst", "err")}, "share": best["share"], "depth": best["depth"]}
    if best["err"] > base["err"] - BB_GAIN:
        rep.update(share=0.0, depth=1.0, after=rep["before"], kept=True)
        return p, rep
    out = with_bed_burst(p, best["share"], best["depth"])
    out = _clean(out, float(p.get("crest", 1.0)), 0.0, n, sr)
    return out, rep


def coherence(left: np.ndarray, right: np.ndarray, sr: int, bands: int = core.N_BANDS) -> np.ndarray:
    """Inter-channel coherence of a stereo recording per ERB band, 0..1: the
    `coh` of a texture or of an event's residual (pass the two residuals)."""
    n = min(len(left), len(right))
    bk = core.Bank(core.fast_len(n), sr, bands)
    L, R = bk.spectrum(left[:n]), bk.spectrum(right[:n])
    out = np.zeros(bands)
    for b in range(bands):
        zl, zr = bk.analyze(L, b), bk.analyze(R, b)
        den = np.sqrt(float(np.sum(np.abs(zl) ** 2)) * float(np.sum(np.abs(zr) ** 2)))
        out[b] = float(np.real(np.sum(zl * np.conj(zr)))) / den if den > 0 else 1.0
    return np.clip(out, 0.0, 1.0)
