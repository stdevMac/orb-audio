"""Pitch of machines: a frame tracker and a slow reference estimator (offline, scipy allowed).

track      subharmonic summation (Hermes 1988) on a log-frequency axis: per
           frame, the spectral peakiness (log magnitude above its local
           geometric mean) is pooled into 96 bins per octave and summed over
           harmonics 1..H with weights 0.86^(k-1); the same weights (x 0.5,
           0.35, 0.35) at the orders k - 1/2, k - 1/3, k - 2/3 are subtracted,
           so a candidate two or three times the truth (whose fractional
           orders land on real harmonics) loses. Frames are joined by Viterbi over the whole candidate grid
           with a cost per octave of jump, so the track cannot hop between
           harmonics. A missing or weak fundamental does not matter: the sum
           runs over the harmonics that are there.
careful    the slow check used to audit `track` on real clips: the
           cumulative-mean-normalised difference function (de Cheveigne &
           Kawahara's YIN) of whole 1 s segments at full rate, choosing the
           shortest lag whose dip comes within 10 % of the deepest one (the
           period, not a multiple of it), refined parabolically. Time domain,
           so independent of `track`'s spectral reasoning.
synthetic  signals with a known f0 (strong, weak, missing fundamental, odd
           harmonics only, glides, pulse trains, noise) to validate both.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import resample_poly

BPO = 96  # grid bins per octave
H = 15  # harmonics summed
HW = 0.86  # harmonic weight decay


def _frames(x: np.ndarray, centres: np.ndarray, w: int) -> np.ndarray:
    pad = np.r_[np.zeros(w), x, np.zeros(w)]
    idx = np.asarray(centres, int)[:, None] + w - w // 2 + np.arange(w)[None, :]
    F = pad[idx]
    return (F - F.mean(axis=1, keepdims=True)) * np.hanning(w)[None, :]


def salience(x: np.ndarray, sr: int, lo: float, hi: float, centres: np.ndarray):
    """(grid of f0 in Hz, frames x grid salience, normalised peakiness per frame)."""
    fmax = min(5000.0, H * hi)
    ds = max(1, int(sr // (2.4 * fmax)))
    y = resample_poly(x, 1, ds) if ds > 1 else np.asarray(x, float)
    fs = sr / ds
    w = int(np.clip(4.0 / lo, 0.06, 0.45) * fs)
    nfft = 1 << int(np.ceil(np.log2(4 * w)))
    F = _frames(y, (np.asarray(centres) / ds).astype(int), w)
    M = np.abs(np.fft.rfft(F, nfft, axis=1)) + 1e-9
    df = fs / nfft
    L = np.log(M)
    # peakiness: log magnitude above its geometric mean over a window wider than the spacing
    wb = max(5, int(max(2.5 * hi, 6 * lo) / df) | 1)
    A = np.maximum(L - uniform_filter1d(L, wb, axis=1, mode="nearest"), 0.0)
    # pool onto a log-frequency axis (max within each bin), from lo/2 to fmax
    f_lo = lo / 2.0
    nlog = int(np.ceil(BPO * np.log2(fmax / f_lo))) + 1
    fb = np.arange(A.shape[1]) * df
    ok = (fb >= f_lo) & (fb <= fmax)
    lb = np.floor(BPO * np.log2(np.maximum(fb[ok], f_lo) / f_lo)).astype(int)
    G = np.zeros((len(A), nlog))
    np.maximum.at(G.T, lb, A[:, ok].T)
    # bins finer than the spectrum's resolution at low f: fill by interpolation
    filled = np.zeros(nlog, bool)
    filled[lb] = True
    if not filled.all():
        xi = np.nonzero(filled)[0]
        for i in range(len(G)):
            G[i] = np.interp(np.arange(nlog), xi, G[i, xi])
    G = maximum_filter1d(G, 3, axis=1)  # +-1 bin tolerance (inharmonicity, grid)
    g0 = int(np.ceil(BPO * np.log2(lo / f_lo)))
    g1 = int(np.floor(BPO * np.log2(hi / f_lo)))
    cand = np.arange(g0, g1 + 1)
    S = np.zeros((len(G), len(cand)))
    norm = np.zeros(len(cand))
    for k in range(1, H + 1):
        wk = HW ** (k - 1)
        sh = int(round(BPO * np.log2(k)))
        j = cand + sh
        v = j < nlog
        S[:, v] += wk * G[:, j[v]]
        norm[v] += wk
        for d, pw in ((0.5, 0.5), (1.0 / 3.0, 0.35), (2.0 / 3.0, 0.35)):
            sh2 = int(round(BPO * np.log2(k - d)))
            j2 = cand + sh2
            v2 = (j2 >= 0) & (j2 < nlog)
            S[:, v2] -= pw * wk * G[:, j2[v2]]
    S = S / np.maximum(norm, 1e-9)[None, :]
    f = f_lo * 2.0 ** (cand / BPO)
    # how peaky the frame's spectrum is at all (for voicing)
    level = np.mean(G[:, g0:], axis=1)
    return f, S, level


def track(x: np.ndarray, sr: int, lo: float, hi: float, centres: np.ndarray, jump: float = 1.5,
          steady: bool = False, voice_thr: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """f0 (Hz, NaN where unvoiced) and salience (0..1) at sample positions `centres`.

    Viterbi over the full grid: score = salience / frame max - `jump` x octaves
    jumped (x2 for a steady machine). Voiced where the chosen salience is at
    least `voice_thr` of the frame's peakiness scale."""
    x = np.asarray(x, float)
    f, S, level = salience(x, sr, lo, hi, centres)
    n, g = S.shape
    out = np.full(n, np.nan)
    sal = np.zeros(n)
    if n == 0 or g < 3:
        return out, sal
    mx = np.maximum(S.max(axis=1, keepdims=True), 1e-9)
    Sn = np.maximum(S, 0.0) / mx
    pen = (2.0 if steady else 1.0) * jump / BPO  # per grid bin
    # transitions: acc'[j] = max_i acc[i] - pen |i - j|  (a distance transform, two passes)
    acc = Sn[0].copy()
    back = np.zeros((n, g), np.int32)
    idx = np.arange(g)
    for t in range(1, n):
        a, ai = acc.copy(), idx.copy()
        for j in range(1, g):  # left to right
            c = a[j - 1] - pen
            if c > a[j]:
                a[j], ai[j] = c, ai[j - 1]
        for j in range(g - 2, -1, -1):  # right to left
            c = a[j + 1] - pen
            if c > a[j]:
                a[j], ai[j] = c, ai[j + 1]
        back[t] = ai
        acc = a + Sn[t]
    path = np.zeros(n, int)
    path[-1] = int(np.argmax(acc))
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    for t in range(n):
        j = path[t]
        # local refinement: the best grid bin within +-2 of the path, parabolic
        lo_j, hi_j = max(0, j - 2), min(g, j + 3)
        j = lo_j + int(np.argmax(S[t, lo_j:hi_j]))
        d = 0.0
        if 0 < j < g - 1:
            a_, b_, c_ = S[t, j - 1], S[t, j], S[t, j + 1]
            den = a_ - 2 * b_ + c_
            d = float(np.clip(0.5 * (a_ - c_) / den, -0.5, 0.5)) if den < 0 else 0.0
        sal[t] = float(np.clip(S[t, j] / max(level[t], 1e-9) / 4.0, 0.0, 1.0))
        out[t] = f[0] * 2.0 ** ((j + d) / BPO)
    out[sal < voice_thr] = np.nan
    return out, sal


# -- the slow reference ---------------------------------------------------------------


def cmndf(seg: np.ndarray, tmax: int) -> np.ndarray:
    """YIN cumulative-mean-normalised difference d'(tau), tau = 0..tmax, of a segment
    (integration window: the segment minus tmax)."""
    n = len(seg)
    W = n - tmax
    nfft = 1 << int(np.ceil(np.log2(n + W)))
    x2 = np.r_[0.0, np.cumsum(seg**2)]
    e0 = x2[W] - x2[0]
    et = x2[np.arange(tmax + 1) + W] - x2[np.arange(tmax + 1)]
    r = np.fft.irfft(np.fft.rfft(seg, nfft) * np.conj(np.fft.rfft(seg[:W], nfft)), nfft)[: tmax + 1]
    d = e0 + et - 2.0 * r
    d[0] = 0.0
    cm = np.cumsum(d[1:]) / np.arange(1, tmax + 1)
    out = np.ones(tmax + 1)
    out[1:] = d[1:] / np.maximum(cm, 1e-20)
    return out


def careful(x: np.ndarray, sr: int, lo: float, hi: float, seg_s: float = 1.0, hop_s: float = 0.5):
    """(segment centres in samples, f0 Hz, depth of the chosen dip 0..1; NaN where aperiodic)."""
    x = np.asarray(x, float)
    tmax = int(sr / lo) + 2
    tmin = max(2, int(sr / hi))
    n = int(seg_s * sr) + tmax
    hop = int(hop_s * sr)
    cs, fs, ds = [], [], []
    for s in range(0, max(1, len(x) - n + 1), hop):
        seg = x[s : s + n]
        if len(seg) < n or not np.any(seg):
            continue
        seg = seg - seg.mean()
        d = cmndf(seg, tmax)
        dd = d[tmin : tmax + 1]
        mins = np.nonzero((dd[1:-1] < dd[:-2]) & (dd[1:-1] <= dd[2:]))[0] + 1
        cs.append(s + n // 2)
        if not len(mins):
            fs.append(np.nan)
            ds.append(0.0)
            continue
        m = float(dd[mins].min())
        med = float(np.median(dd))
        thr = m + 0.1 * max(med - m, 0.0)
        j = int(mins[np.nonzero(dd[mins] <= thr)[0][0]])
        a, b, c = dd[j - 1], dd[j], dd[j + 1]
        den = a - 2 * b + c
        off = float(np.clip(0.5 * (a - c) / den, -0.5, 0.5)) if den > 0 else 0.0
        depth = float(np.clip(1.0 - b, 0.0, 1.0))
        fs.append(sr / (tmin + j + off) if depth > 0.2 else np.nan)
        ds.append(depth)
    return np.asarray(cs, int), np.asarray(fs), np.asarray(ds)


# -- synthetic validation -------------------------------------------------------------

KINDS = ("strong", "weak_f1", "missing_f1", "missing_f1f2", "odd_only", "glide", "pulses", "noisy")


def synthetic(kind: str, f0: float, sr: int, dur: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(signal, true f0 per sample) of a known-pitch test signal."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    if kind == "glide":
        f = f0 * 2.0 ** (0.8 * (t / dur - 0.5))
    else:
        f = f0 * (1.0 + 0.004 * np.sin(2 * np.pi * 0.7 * t))
    ph = 2 * np.pi * np.cumsum(f) / sr
    if kind == "pulses":
        # a firing-like pulse train: one decaying burst per cycle, through a resonance
        cyc = np.floor(ph / (2 * np.pi))
        tau = (ph / (2 * np.pi) - cyc) / f
        y = np.exp(-tau * 6.0 * f) * np.sin(2 * np.pi * 900.0 * tau) * (1.0 + 0.15 * rng.standard_normal(int(cyc[-1]) + 2))[cyc.astype(int)]
        return y / np.std(y), f
    nh = int(min(40, 0.45 * sr / (f0 * 1.5)))
    slope = rng.uniform(-9.0, -3.0)
    y = np.zeros(n)
    for k in range(1, nh + 1):
        a = 10 ** ((slope * np.log2(k) + rng.normal(0, 4.0)) / 20)
        if kind == "weak_f1" and k == 1:
            a *= 0.1
        if kind == "missing_f1" and k == 1:
            continue
        if kind == "missing_f1f2" and k <= 2:
            continue
        if kind == "odd_only" and k % 2 == 0:
            continue
        y += a * np.sin(k * ph + rng.uniform(0, 2 * np.pi))
    y /= np.std(y)
    snr = 0.0 if kind == "noisy" else 25.0
    y += 10 ** (-snr / 20) * rng.standard_normal(n)
    return y, f


def octave_class(est: np.ndarray, ref: np.ndarray) -> dict:
    """Rates of: gross error (|log2 ratio| > 0.2) and octave error (|log2 ratio| > 0.5), over
    frames where both are defined; plus the share where `est` is undefined."""
    v = np.isfinite(est) & np.isfinite(ref)
    r = np.abs(np.log2(est[v] / ref[v])) if v.any() else np.zeros(0)
    return {"n": int(v.sum()), "gross": float(np.mean(r > 0.2)) if len(r) else float("nan"),
            "octave": float(np.mean(r > 0.5)) if len(r) else float("nan"),
            "unvoiced": float(np.mean(~np.isfinite(est[np.isfinite(ref)]))) if np.isfinite(ref).any() else float("nan")}
