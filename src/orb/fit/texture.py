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

from math import gcd  # noqa: F401  (kept for callers that imported it from here)

import numpy as np
from scipy.signal import find_peaks, resample_poly

from ..render.engines import core
from ..render.engines.core import TAU
from . import microevents, texstats

REF_RMS = core.REF_RMS
GROUPS = 20  # the level distributions and modulation spectra are stored per pair of ERB bands
MARGIN = 0.05  # a layer must lower the held-out score by this share to be kept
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
           "ph": ph[:last].tolist(), "jit": jit, "shim": float(np.std(lev)), "drift": (drift_c, drift_r)}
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


def _render(preset: dict, n: int, sr: int, seed: int) -> np.ndarray:
    return core.render_texture(preset, n, sr, np.random.default_rng(seed), channels=1, vary=0.0)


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
    q = np.asarray(q, dtype=float)
    q = q - q[:, 3:4]
    up = np.stack([-q[:, 2], -q[:, 1], -q[:, 0], -q[:, 0] * (core.Q_Z[7] / core.Q_Z[6])], axis=1)
    q[:, 4:] = np.minimum(q[:, 4:], up)
    return np.sort(q, axis=1)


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
    for it in range(iters + 1):
        if p.get("ev"):
            # the event layer alone may hold at most 80 % of a band's power: the rest is the noise's
            ev = dict(p["ev"])
            eq = np.asarray(ev.get("eq", np.zeros(len(live))), dtype=float)
            e_lv = np.mean([texstats.band_lv(
                core.render_texture(p, n, sr, np.random.default_rng(100 + s), channels=1, vary=0.0, layers=("events",))
                * (REF_RMS / p.get("rms", REF_RMS)), sr) for s in range(3)], axis=0)
            over = np.where(live, e_lv - (T["lv"] - 1.0), e_lv - (T["lv"].max() - 80.0))
            ev["eq"] = np.clip(np.minimum(eq, eq - np.maximum(over, 0.0)), -60.0, 0.0)
            p["ev"] = ev
            e_pow = 10.0 ** ((e_lv + ev["eq"] - eq) / 10.0)
            p["lv"] = np.where(live, 10.0 * np.log10(np.maximum(t_pow - e_pow - h_pow, 0.05 * t_pow)), -140.0)
        G = texstats.average([texstats.measure(_render(p, n, sr, s), sr) for s in seeds])
        d = texstats.distance(T, G)
        d["crest"] = G["crest"]
        if best_d is None or d["total"] < best_d["total"]:
            best, best_d = dict(p), d
        if it == iters:
            break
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
                T: dict | None = None, det: dict | None = None, tested: bool = False):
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
    ev = None
    if use_ev:
        det = det if det is not None else microevents.detect(x, sr)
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
        mu0 = float(ev["amp"][1])
        floor = microevents.level_floor(det)
        for _ in range(4):
            p, d = refine(p, T, sr, n, 3, seeds=(0,))
            got = microevents.summary(microevents.detect(_render(p, m, sr, 7), sr, det["thr"]), floor)
            p["ev"] = microevents.calibrate(p["ev"], target, got)
            a = list(p["ev"]["amp"])  # (the level law stays within 10 dB of what was measured)
            sh = float(np.clip(a[1], mu0 - 10.0, mu0 + 10.0)) - a[1]
            p["ev"]["amp"] = [a[0], a[1] + sh, a[2], a[3] + sh, a[4] + sh]
        if p["ev"]["rate"] < max(1.0, 0.2 * target["lam"]):
            # the noise makes (nearly) all of the detected events by itself: there is no event layer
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
    dg["layers"] = [k for k in ("ev", "har") if k in p]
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
    return {"stats": d, "events": ev, "harm": hp, "f0_oct": hf, "crest_db": cr,
            "total": d["total"] + 2.0 * ev["total"] + 10.0 * hp + 2.0 * hf + cr / 3.0}


def _clean(p: dict, crest_t: float, crest_g: float) -> dict:
    out = {k: v for k, v in p.items() if not k.startswith("_")}
    crest = max(crest_t, crest_g)
    out["crest"] = float(crest_t)
    # played so that its peaks stay near 0.6 of full scale at most (two channels, panned events)
    out["rms"] = float(min(REF_RMS, 0.6 / max(crest, 1.0)))
    return out


def fit_texture(x: np.ndarray, sr: int, bands: int = core.N_BANDS, events: bool = True, harmonic: bool = True,
                select: bool = True, iters: int = 6):
    """Fit a sustained sound. Returns (texture preset, diagnostics).

    events / harmonic  allow those layers at all.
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
    use_ev, use_har = events, harmonic
    start = None
    if select and n >= 8 * sr and (events or harmonic):
        A, B = x[: n // 2], x[n // 2 :]
        ta, da = texstats.measure(A, sr), microevents.detect(A, sr)
        tb, db = texstats.measure(B, sr), microevents.detect(B, sr)
        base, bd = _fit_layers(A, sr, False, False, iters, T=ta)
        cands = {"noise": base}
        full, fd = _fit_layers(A, sr, events, harmonic, iters, start=base, T=ta, det=da, tested=True)
        has = set(fd["layers"])
        diag.update({k: fd[k] for k in ("f0", "periodicity", "persistence", "harm_db", "strong", "hum") if k in fd})
        if has:
            cands["+".join(["noise"] + sorted(has))] = full
        if has == {"ev", "har"}:
            for one in ("ev", "har"):
                cands["noise+" + one] = {k: v for k, v in full.items() if k not in ("ev", "har") or k == one}
                if one == "har":  # without the events the bursts are the noise's again
                    cands["noise+har"]["q"] = np.asarray(base["q"], dtype=float).copy()
                cands["noise+" + one], _ = refine(cands["noise+" + one], ta, sr, len(A), 3)
        full_sc = {k: score(v, B, sr, tb, db) for k, v in cands.items()}
        sc = {k: v["total"] for k, v in full_sc.items()}
        diag["select"] = sc
        diag["parts"] = {k: {"spectrum": v["stats"]["spectrum"], "quant": v["stats"]["quant"], "mod": v["stats"]["mod"],
                             "corr": v["stats"]["corr"], "asym": v["stats"]["asym"], "ev_rate": v["events"]["rate"],
                             "ev_amp": v["events"]["amp"], "ev_cv": v["events"]["cv"], "harm": v["harm"], "crest_db": v["crest_db"]}
                         for k, v in full_sc.items()}
        pick = "noise"
        for k in sorted(sc, key=lambda k_: len(k_)):  # fewer layers first
            if k != pick and sc[k] < sc[pick] * (1.0 - MARGIN):
                pick = k
        diag["picked"] = pick
        use_ev, use_har = "ev" in pick.split("+"), "har" in pick.split("+")
        start = cands[pick]
    tx = texstats.measure(x, sr)
    p, dg = _fit_layers(x, sr, use_ev, use_har, iters if start is None else max(3, iters - 2), start=start, T=tx,
                        tested=start is not None)
    diag.update(dg)
    return _clean(p, tx["crest"], dg["dist"]["crest"]), diag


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
