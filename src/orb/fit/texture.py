"""A sustained sound -> the statistics `core.render_texture` plays.

Three layers are separated, in this order:

  harmonic   what repeats with the cycle of a rotary source (f0 by
             autocorrelation, tracked; the mean cycle over blocks of 8 cycles
             is the harmonic part);
  events     short bursts that stand out of the running background level
             (drops, crackles, grains): counted and described, then gated out;
  noise      what is left: ERB band levels, the modulation spectrum of each
             band's log envelope in excess of plain band noise, and the
             envelope correlation between bands as loadings on shared
             modulators (McDermott & Simoncelli's statistics, reduced to
             what the synthesiser can impose in one pass).

The preset is normalised to a total RMS of 0.1 (-20 dBFS).
"""

from __future__ import annotations

from math import gcd

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks, resample_poly

from ..render.engines import core
from ..render.engines.core import TAU

REF_RMS = 0.1
_ref_cache: dict = {}


def _log_mod(env: np.ndarray, rate: float, fm: np.ndarray) -> np.ndarray:
    """Variance of ln(amplitude envelope) in each octave of modulation frequency."""
    g = np.log(env + 1e-3 * float(np.mean(env)) + 1e-30)
    g = g - g.mean()
    m = len(g)
    S = np.abs(np.fft.rfft(g)) ** 2 * (2.0 / (m * m))
    f = np.fft.rfftfreq(m, 1.0 / rate)
    return np.array([S[(f >= c / np.sqrt(2)) & (f < c * np.sqrt(2))].sum() for c in fm])


def _reference(bk: core.Bank, fm: np.ndarray) -> np.ndarray:
    """What `_log_mod` gives for plain Gaussian noise in each band."""
    key = (bk.n, bk.sr, bk.bands, len(fm))
    if key not in _ref_cache:
        rng = np.random.default_rng(12345)
        ref = np.zeros((bk.bands, len(fm)))
        for b in range(bk.bands):
            if bk.k1[b] > bk.k0[b]:
                ref[b] = np.mean([_log_mod(np.abs(bk.carrier(rng, b)), bk.rate(b), fm) for _ in range(3)], axis=0)
        _ref_cache[key] = ref
    return _ref_cache[key]


def noise_stats(x: np.ndarray, sr: int, bands: int = core.N_BANDS, n_cc: int = 2) -> dict:
    """Band levels (dB), excess modulation spectra (dB) and cross-band loadings."""
    fm = core.mod_centers()
    bk = core.Bank(core.fast_len(len(x)), sr, bands)
    X = bk.spectrum(np.r_[x, np.zeros(bk.n - len(x))])
    ref = _reference(bk, fm)
    lv = np.full(bands, -140.0)
    ms = np.full((bands, len(fm)), -40.0)
    grid_rate = 64.0
    mg = int(bk.n / sr * grid_rate)
    G = np.zeros((bands, mg))
    v_tot, v_exc = np.ones(bands), np.zeros(bands)
    slow = fm <= 16.0
    for b in range(bands):
        if bk.k1[b] <= bk.k0[b]:
            continue
        env = np.abs(bk.analyze(X, b))
        p = 0.5 * float(np.mean(env**2)) * bk.n / len(x)
        if p <= 0:
            continue
        lv[b] = 10 * np.log10(p)
        v = _log_mod(env, bk.rate(b), fm)
        exc = np.maximum(v - ref[b], 0.0)
        exc[fm * np.sqrt(2) > 0.5 * bk.rate(b)] = 0.0
        ms[b] = 10 * np.log10(np.maximum(exc, 1e-4))
        v_tot[b], v_exc[b] = max(float(v[slow].sum()), 1e-9), float(exc[slow].sum())
        # the slow log envelope on a common grid, for the correlations
        g = np.log(env + 1e-3 * env.mean())
        k = max(1, int(round(bk.rate(b) / grid_rate)))
        sm = np.convolve(g, np.ones(k) / k, mode="same")
        G[b] = np.interp(np.arange(mg) / grid_rate, bk.times(b), sm)
    G = G - G.mean(axis=1, keepdims=True)
    sd = G.std(axis=1)
    live = (sd > 0) & (v_exc > 0.02)
    cc = np.zeros((bands, n_cc))
    if live.sum() >= 3:
        Z = G[live] / sd[live, None]
        C = (Z @ Z.T) / Z.shape[1]
        # the correlation of the excess modulation: plain-noise fluctuation is uncorrelated between bands
        rel = np.sqrt(np.clip(v_exc[live] / v_tot[live], 1e-3, 1.0))
        C = np.clip(C / np.outer(rel, rel), -1.0, 1.0)
        np.fill_diagonal(C, 1.0)
        val, vec = np.linalg.eigh(C)
        L = vec[:, ::-1][:, :n_cc] * np.sqrt(np.maximum(val[::-1][:n_cc], 0.0))[None, :]
        for k in range(L.shape[1]):  # sign: mostly positive loadings
            if L[:, k].sum() < 0:
                L[:, k] = -L[:, k]
        nrm = np.linalg.norm(L, axis=1)
        L = L / np.maximum(nrm / 0.98, 1.0)[:, None]
        cc[live, : L.shape[1]] = L
    return {"lv": lv, "ms": ms, "cc": cc}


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
    har = {"f0": float(np.median(fq)), "h": (20 * np.log10(np.maximum(A[:last], 1e-7))).tolist(),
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


# -- micro-events ---------------------------------------------------------------------


def micro_events(x: np.ndarray, sr: int, bands: int = core.N_BANDS, over_db: float = 8.0, bg_win: float = 0.12):
    """Bursts that stand `over_db` above the running median level.

    Returns (ev dict or None, x with the bursts gated down to the background)."""
    rate = 2000.0
    hop = int(sr / rate)
    k = 2 * hop
    hp = x - np.convolve(x, np.ones(int(sr / 200)) / int(sr / 200), mode="same")  # above ~200 Hz
    c = np.r_[0.0, np.cumsum(hp * hp)]
    idx = np.arange(0, len(x) - k, hop)
    env = (c[idx + k] - c[idx]) / k
    L = 10 * np.log10(env + 1e-14)
    bg = median_filter(L, size=int(bg_win * rate) | 1, mode="nearest")
    pk, _ = find_peaks(L, height=bg + over_db, prominence=0.75 * over_db, distance=int(0.004 * rate))
    dur = len(x) / sr
    if len(pk) < max(4, 0.3 * dur):
        return None, x
    # gate: bring every burst down to 3 dB over the background
    g = np.minimum(1.0, 10 ** ((bg + 3.0 - L) / 20.0))
    gs = np.interp(np.arange(len(x)), idx + k // 2, g)
    x_bg = x * gs
    burst = x - x_bg
    fcs = core.band_centers(bands)
    f_, t_, a_, ch_, to_, bps = [], [], [], [], [], []
    for i in pk:
        # the fall: from the peak to where it is back within 3 dB of the background (150 ms at most)
        j = i
        while j + 1 < len(L) and j - i < int(0.15 * rate) and L[j] > bg[j] + 3.0:
            j += 1
        if j - i >= 3:
            sl = np.polyfit(np.arange(i, j + 1) / rate, L[i : j + 1], 1)[0]
            t60 = float(np.clip(-60.0 / min(sl, -1.0), 0.002, 1.0))
        else:
            t60 = 0.004
        s0 = max(0, int(idx[i]) - int(0.001 * sr))
        seg = burst[s0 : s0 + int(np.clip(1.2 * t60, 0.006, 0.12) * sr)]
        if len(seg) < 64:
            continue
        nfft = core.fast_len(len(seg))
        S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), nfft)) ** 2
        f = np.fft.rfftfreq(nfft, 1 / sr)
        S[f < 100.0] = 0.0
        if S.sum() <= 0:
            continue
        ip = int(np.argmax(S))
        tone = float(S[max(ip - 2, 0) : ip + 3].sum() / S.sum())
        fpk = float(f[ip])
        fcen = float(np.exp(np.sum(S * np.log(np.maximum(f, 50.0))) / S.sum()))
        fe = fpk if tone > 0.5 else fcen
        # chirp of a tonal burst: peak frequency of its two halves
        chirp = 0.0
        if tone > 0.5 and len(seg) >= 256:
            h = len(seg) // 2
            p1 = np.abs(np.fft.rfft(seg[:h] * np.hanning(h), 4 * nfft))
            p2 = np.abs(np.fft.rfft(seg[h : 2 * h] * np.hanning(h), 4 * nfft))
            f1, f2 = np.argmax(p1), np.argmax(p2)
            if f1 > 0 and f2 > 0:
                chirp = float(np.clip(np.log2(f2 / f1) / (h / sr), -40.0, 40.0))
        f_.append(fe), t_.append(t60), a_.append(L[i]), ch_.append(chirp), to_.append(np.clip((tone - 0.2) / 0.6, 0, 1))
        bp = np.array([S[(f >= lo) & (f < hi)].sum() for lo, hi in zip(np.r_[0, np.sqrt(fcs[1:] * fcs[:-1])],
                                                                         np.r_[np.sqrt(fcs[1:] * fcs[:-1]), sr])])
        bps.append(bp / bp.max())
    if len(f_) < 4:
        return None, x
    fmed = float(np.median(f_))
    # the mean band profile of a burst, each one moved to the class's median frequency first
    lf = np.log2(fcs)
    prof = np.mean([np.interp(lf + np.log2(fe / fmed), lf, bp) for fe, bp in zip(f_, bps)], axis=0)
    prof = np.maximum(10 * np.log10(prof / max(float(prof.max()), 1e-20) + 1e-6), -60.0)
    times = idx[pk] / sr
    ioi = np.diff(times)
    ev = {"rate": float(len(pk) / dur), "ioi_cv": float(np.clip(np.std(ioi) / max(np.mean(ioi), 1e-6), 0.1, 4.0)),
          "lv": float(10 * np.log10(max(float(np.mean(burst**2)), 1e-14))),
          "amp": (0.0, float(np.std(a_))), "f": (fmed, float(np.std(np.log2(np.asarray(f_) / fmed)))),
          "t60": (float(np.median(t_)), float(np.std(np.log10(t_)))),
          "chirp": (float(np.mean(ch_)), float(np.std(ch_))), "ton": float(np.mean(to_)),
          "prof": prof.tolist()}
    return ev, x_bg


def fit_texture(x: np.ndarray, sr: int, bands: int = core.N_BANDS, events: bool = True, harmonic: bool = True,
                n_cc: int = 2, min_periodicity: float = 0.35):
    """Fit a sustained sound. Returns (texture preset, diagnostics)."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    rms = float(np.sqrt(np.mean(x**2)))
    if rms <= 0:
        raise ValueError("silent texture")
    x = x * (REF_RMS / rms)
    diag: dict = {"rms": rms, "dur": len(x) / sr}
    out: dict = {"kind": "texture"}
    rest = x
    phase = None
    if harmonic:
        f0, per = find_f0(x, sr)
        diag["f0"], diag["periodicity"] = f0, per
        if per >= min_periodicity and f0 > 0:
            har, xh, phase_ = harmonic_layer(x, sr, f0)
            if har is not None:
                out["har"] = har
                rest = x - xh
                phase = phase_
                diag["harm_db"] = 10 * np.log10(max(float(np.mean(xh**2)), 1e-14) / REF_RMS**2)
    if events:
        ev, rest2 = micro_events(rest, sr, bands)
        if ev is not None:
            out["ev"] = ev
            rest = rest2
    st = noise_stats(rest, sr, bands, n_cc)
    out["lv"], out["ms"], out["cc"] = st["lv"].tolist(), st["ms"].tolist(), st["cc"].tolist()
    if phase is not None:
        d, p = cycle_modulation(rest, sr, phase, bands)
        if d.max() > 0.03:
            out["har"]["cyd"], out["har"]["cyp"] = d.tolist(), p.tolist()
    # close the loop: the layers were measured one after the other and they overlap, so render
    # the preset and move the noise levels until the whole has the recording's long-term spectrum
    if "ev" in out or "har" in out:
        target = core.band_power(x, sr, bands)
        m = min(len(x), 8 * sr)
        for it in range(2):
            y = core.render_texture(out, m, sr, np.random.default_rng(it), channels=1)
            got = core.band_power(y, sr, bands)
            live = target > target.max() * 1e-7
            d = np.where(live, 10 * np.log10(np.maximum(target, 1e-30) / np.maximum(got, 1e-30)), 0.0)
            out["lv"] = (np.asarray(out["lv"], dtype=float) + np.clip(d, -12.0, 6.0)).tolist()
            diag["loop_db"] = float(np.mean(np.abs(d[live]))) if live.any() else 0.0
    return out, diag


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
