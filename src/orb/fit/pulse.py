"""Pitch-synchronous analysis of firing-type machines (engines, mowers,
chainsaws, rotor blades, toothbrushes): the clip cut into cycles with the f0
track, then per cycle

coherent   the cycle-averaged waveform (what every cycle shares): its band
           spectrum (40 ERB bands) and its time envelope within the cycle;
pattern    the cycle level and timing as a pattern repeating every N cycles
           (cylinder count / firing order: per-position level in dB and
           timing in fractions of a cycle);
variation  what is left of cycle level and timing once the pattern is taken
           off: spread (dB, cycles) and cycle-to-cycle correlation;
between    the part of each cycle that is not the shared waveform (the noise
           around and between the pulses): its band spectrum and its time
           envelope within the cycle in four band groups.

The phase reference is the one of `texture.harmonic_layer` (the fundamental at
phase 0), so the envelopes line up with the harmonic phases of a preset.
Offline only (scipy allowed)."""

from __future__ import annotations

import numpy as np

from ..render.engines import core

GROUP_EDGES = (300.0, 1500.0, 5000.0)
ENV_BINS = 32
N_MAX = 8
# probabilities at which the per-cycle peak distribution is kept (the engine's PQ_P)
PQ_P = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999)
HI_SPLIT = 1500.0  # Hz: the upper band groups (the engine's GROUP_EDGES[1])


def steady_window(t: np.ndarray, f0: np.ndarray, voiced: np.ndarray, secs: float = 6.0):
    """(first frame, frames) of the steadiest `secs` of voiced track, or None."""
    n = int(secs / (t[1] - t[0])) if len(t) > 1 else 1
    n = min(n, len(t))
    lf = np.log2(np.where(voiced, f0, np.nan))
    # the longest window (down to 8 frames) that is >= 80 % voiced; the steadiest of that length
    while n >= 8:
        best, bi = np.inf, None
        for i in range(0, len(lf) - n + 1, max(1, n // 6)):
            s = lf[i : i + n]
            if np.isfinite(s).mean() < 0.8:
                continue
            sd = float(np.nanstd(s))
            if sd < best:
                best, bi = sd, i
        if bi is not None:
            return bi, n
        n = int(n * 0.7)
    return None


def _cycles(x: np.ndarray, sr: int, t: np.ndarray, f0: np.ndarray, P: int):
    """x resampled to P points per cycle along the tracked phase: (cycles x P, phase per sample)."""
    ts = np.arange(len(x)) / sr
    v = np.isfinite(f0)
    fi = np.interp(ts, t[v], f0[v])
    phase = np.cumsum(fi) / sr
    phase = phase_lock(x, sr, phase, float(np.median(f0[v])))
    C = int(np.floor(phase[-1]))
    grid = np.arange(C * P) / P
    return np.interp(grid, phase, x), C, phase


def phase_lock(x: np.ndarray, sr: int, phase: np.ndarray, fm: float, k_max: int = 6, cycles: float = 6.0) -> np.ndarray:
    """The tracked phase corrected onto the signal: the strongest of the first
    k_max harmonics is heterodyned down with the track (k * phase), low-passed
    over `cycles` cycles, and its slow phase error (unwrapped, / k) is taken
    off. Without it the frame-rate f0 track drifts by a good part of a cycle
    and the cycles do not line up."""
    from scipy.signal import fftconvolve

    w = int(max(8, cycles * sr / fm))
    h = np.hanning(w)
    h /= h.sum()
    best, err = -1.0, None
    for k in range(1, k_max + 1):
        if k * fm > 0.45 * sr:
            break
        e = fftconvolve(x * np.exp(-2j * np.pi * k * phase), h, mode="same")
        mag = float(np.median(np.abs(e)))
        if mag > best:
            best, err = mag, np.unwrap(np.angle(e)) / (2 * np.pi * k)
    if err is None:
        return phase
    # the error is defined up to a constant (the waveform's own phase): keep it, take the drift
    return phase + (err - np.median(err))


def _moving(v: np.ndarray, w: int) -> np.ndarray:
    """Centred moving mean over w samples (edges by reflection)."""
    h = w // 2
    if len(v) <= h + 1:
        return np.full(len(v), v.mean())
    p = np.r_[v[h:0:-1], v, v[-2 : -h - 2 : -1]]
    return np.convolve(p, np.ones(w) / w, mode="valid")[: len(v)]


def _xcorr_lag(seg: np.ndarray, m: np.ndarray, maxlag: int) -> tuple[float, float]:
    """Lag (bins, sub-bin) of `m` in `seg` (len(seg) = len(m) + 2 maxlag) and the normalised peak."""
    L = len(m)
    n = core.fast_len(len(seg) + L)
    c = np.fft.irfft(np.fft.rfft(seg, n) * np.conj(np.fft.rfft(m, n)), n)[: 2 * maxlag + 1]
    e = np.sqrt(np.convolve(seg**2, np.ones(L), mode="valid")[: 2 * maxlag + 1] * np.sum(m**2)) + 1e-20
    r = c / e
    j = int(np.argmax(r))
    off = 0.0
    if 0 < j < len(r) - 1:
        d = r[j - 1] - 2 * r[j] + r[j + 1]
        off = float(np.clip(0.5 * (r[j - 1] - r[j + 1]) / d, -0.5, 0.5)) if d != 0 else 0.0
    return j - maxlag + off, float(r[j])


def pattern(L: np.ndarray, d: np.ndarray, n_max: int = N_MAX) -> dict:
    """The repeating pattern of cycle levels L (dB) and timings d (cycles):
    the smallest period N whose position means explain the most variance
    beyond what N groups of noise would (adjusted R^2), N = 1 if none does."""
    C = len(L)
    zL = (L - L.mean()) / (L.std() + 1e-9)
    zd = (d - d.mean()) / (d.std() + 1e-9)
    best = (0.0, 1)
    scores = {}
    for N in range(2, min(n_max, C // 6) + 1):
        pos = np.arange(C) % N
        r2 = 0.0
        for z in (zL, zd):
            mu = np.bincount(pos, weights=z, minlength=N) / np.bincount(pos, minlength=N)
            r2 += 0.5 * float(np.mean(mu[pos] ** 2))
        adj = r2 - (N - 1) / max(C - N, 1) * (1.0 - r2)
        scores[N] = adj
    if scores:
        top = max(scores.values())
        if top > 0.1:
            # multiples of the true period explain as much: the smallest within 0.03 of the top
            best = (top, min(N for N, s in scores.items() if s >= top - 0.03))
    N = best[1]
    pos = np.arange(C) % N
    cnt = np.bincount(pos, minlength=N)
    lv = np.bincount(pos, weights=L, minlength=N) / cnt
    tm = np.bincount(pos, weights=d, minlength=N) / cnt
    lv, tm = lv - lv.mean(), tm - tm.mean()
    rl, rd = L - L.mean() - lv[pos], d - d.mean() - tm[pos]
    rho = float(np.corrcoef(rl[:-1], rl[1:])[0, 1]) if C > 4 and rl.std() > 0 else 0.0
    return {"n": int(N), "lvl": lv, "tim": tm, "cv": float(rl.std()), "rho": float(np.nan_to_num(rho)),
            "tj": float(rd.std()), "score": float(best[0])}


def _group_env(r: np.ndarray, C: int, P: int, f_cyc: float, sr: int) -> np.ndarray:
    """(4, ENV_BINS) energy envelope within the cycle (dB re its mean) of the
    phase-domain signal r (C cycles of P points) in the four band groups."""
    n = C * P
    R = np.fft.rfft(r)
    hz = np.arange(len(R)) / C * f_cyc  # bin k of the phase-domain FFT is k / C harmonics
    edges = (0.0,) + GROUP_EDGES + (0.5 * sr,)
    out = np.zeros((4, ENV_BINS))
    for g in range(4):
        y = np.fft.irfft(np.where((hz >= edges[g]) & (hz < edges[g + 1]), R, 0.0), n)
        e = (y**2).reshape(C, P).mean(axis=0)
        e = e.reshape(ENV_BINS, P // ENV_BINS).mean(axis=1)
        if e.mean() > 0:
            out[g] = 10 * np.log10(e / e.mean() + 1e-6)
    return out


def analyse(x: np.ndarray, sr: int, t: np.ndarray, f0: np.ndarray, voiced: np.ndarray, secs: float = 6.0) -> dict:
    """The pulse model of one clip (x at unit RMS) on its steadiest `secs` -> dict, {} if too short."""
    w = steady_window(t, f0, voiced, secs)
    if w is None:
        return {}
    bi, n = w
    hop = int(round((t[1] - t[0]) * sr))
    a, b = int(t[bi] * sr - hop), int(t[bi + n - 1] * sr + hop)
    a, b = max(0, a), min(len(x), b)
    seg = x[a:b]
    tt, ff = t[bi : bi + n] - a / sr, np.where(voiced[bi : bi + n], f0[bi : bi + n], np.nan)
    if np.isfinite(ff).sum() < 4:
        return {}
    fm = float(np.nanmedian(ff))
    P = int(np.clip(2 ** np.ceil(np.log2(sr / (0.8 * fm))), 64, 4096))
    P = max(P, ENV_BINS)
    flat, C, _ = _cycles(seg, sr, tt, ff, P)
    if C < 16:
        return {}
    maxlag = P // 8  # the phase-locked grid leaves cycle timing within +-1/8 cycle
    # align every cycle on the shared waveform (twice: the mean sharpens as the cycles line up)
    lag = np.zeros(C)
    rows = flat.reshape(C, P)
    m = rows.mean(axis=0)
    inner = np.arange(1, C - 1)
    rr = np.zeros(C)
    for _ in range(2):
        for c in inner:
            s = flat[c * P - maxlag : (c + 1) * P + maxlag]
            lag[c], rr[c] = _xcorr_lag(s, m, maxlag)
        lag[0], lag[-1] = lag[1], lag[-2]
        al = np.array([flat[c * P + int(round(lag[c])) : c * P + int(round(lag[c])) + P] for c in inner])
        m = al.mean(axis=0)
    # the fundamental of the shared waveform at phase 0 (the convention of the harmonic phases)
    F = np.fft.rfft(m)
    rot = int(round(np.angle(F[1]) / (2 * np.pi) * P))
    m = np.roll(m, rot)
    al = np.roll(al, rot, axis=1)
    g = al @ m / (m @ m + 1e-20)
    res = al - g[:, None] * m[None, :]
    # cycle level (total energy) and timing; their pattern and what is left
    L = 10 * np.log10(np.mean(al**2, axis=1) + 1e-12)
    d = lag[inner] / P
    # slow drifts (level swells: the slow modulation; timing: tracker drift) are not cycle variation
    W = int(max(4 * N_MAX + 1, round(0.5 * fm))) | 1
    L = L - _moving(L, W)
    d = d - _moving(d, W)
    pat = pattern(L, d)
    # the per-cycle peak (dB, slow drift and the cylinder pattern off) as a distribution:
    # misfires and strong strokes make it heavy-tailed, which a log-normal level of
    # spread cv does not give. Broadband and above HI_SPLIT (the clatter / slap band).
    pos = np.arange(len(L)) % pat["n"]
    Fa = np.fft.rfft(al, axis=1)
    hz_k = np.arange(Fa.shape[1]) * fm
    hi_rows = np.fft.irfft(np.where(hz_k >= HI_SPLIT, Fa, 0.0), P, axis=1)
    pq = {}
    for key, rows_ in (("pq", al), ("pqh", hi_rows)):
        pk = 20 * np.log10(np.max(np.abs(rows_), axis=1) + 1e-12)
        pk = pk - _moving(pk, W)
        pk = pk - np.bincount(pos, weights=pk, minlength=pat["n"])[pos] / np.bincount(pos, minlength=pat["n"])[pos]
        q = np.quantile(pk, PQ_P)
        pq[key] = (q - np.median(pk)).tolist()
    # band spectra (40 ERB bands) of the shared waveform and of the rest, per cycle
    fc = core.band_centers()
    k = np.arange(P // 2 + 1)
    hz = k * fm
    Wb = _band_w(hz)
    Ec = (np.abs(np.fft.rfft(m)) ** 2 / P**2 * 2.0) * np.mean(g**2)
    Er = np.mean(np.abs(np.fft.rfft(res, axis=1)) ** 2, axis=0) / P**2 * 2.0
    Ec[0] = Er[0] = 0.0
    eb_c, eb_r = Ec @ Wb, Er @ Wb
    ok = fc < min(0.45 * sr, 0.45 * P * fm)
    coh_band = np.where(ok, 10 * np.log10((eb_c + 1e-20) / (eb_c + eb_r + 1e-20)), np.nan)
    # time envelopes within the cycle: of the shared waveform and of the rest, by band group
    env_c = _group_env(np.tile(m, C - 2), C - 2, P, fm, sr)
    env_r = _group_env(res.ravel(), C - 2, P, fm, sr)
    tot = np.mean(al**2)
    out = {
        "n": pat["n"], "lvl": pat["lvl"].tolist(), "tim": pat["tim"].tolist(), "cv": pat["cv"], "rho": pat["rho"],
        "tj": pat["tj"], "score": pat["score"], "coh": float(np.mean(g**2) * np.mean(m**2) / (tot + 1e-20)),
        "coh_band": coh_band.tolist(), "env_c": env_c, "env_r": env_r, "cycles": int(C), "f0": fm,
        "xcorr": float(np.median(rr[inner])), "pq": pq["pq"], "pqh": pq["pqh"],
        # the cycle-averaged harmonic amplitudes (dB) over the steady stretch: the body seen
        # through a long, cycle-synchronous average (no frame leakage, noise averaged out)
        "hs": (10 * np.log10(2.0 * Ec[1 : min(64, P // 2 - 1) + 1] + 1e-20)).tolist(),
    }
    return out


def _band_w(hz: np.ndarray) -> np.ndarray:
    """(len(hz), 40) ERB band weights at arbitrary frequencies (same shape as `rotary.band_weights`)."""
    e = core.hz_to_erb(hz)
    ec = np.linspace(core.hz_to_erb(core.F_LO), core.hz_to_erb(core.F_HI), core.N_BANDS)
    de = ec[1] - ec[0]
    W = np.zeros((len(hz), core.N_BANDS))
    for b in range(core.N_BANDS):
        u = (e - ec[b]) / de
        w = np.where(np.abs(u) < 1.0, np.cos(0.5 * np.pi * np.clip(u, -1.0, 1.0)), 0.0)
        if b == 0:
            w = np.where(u < 0.0, np.clip((hz - 20.0) / 10.0, 0.0, 1.0), w)
        if b == core.N_BANDS - 1:
            w = np.where(u > 0.0, 1.0, w)
        W[:, b] = w**2
    return W


def align_patterns(pats: list[np.ndarray]) -> np.ndarray:
    """Median of level patterns of one length after circular alignment on the first (which cylinder is 'first' is arbitrary)."""
    ref = np.asarray(pats[0], dtype=float)
    out = [ref]
    for p in pats[1:]:
        p = np.asarray(p, dtype=float)
        s = max(range(len(p)), key=lambda k: float(np.dot(np.roll(p, k), ref)))
        out.append(np.roll(p, s))
    return np.median(np.array(out), axis=0)
