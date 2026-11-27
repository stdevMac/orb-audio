"""Fit the liquids engine (`orb.render.engines.liquids`) from open recordings.

Per clip (`analyse`, on the clip's unit at RMS 0.1: the steady middle of a
continuous sound, the active part of a gesture, at most 20 s):

spectrum   the 40-band ERB spectrum of the whole unit, and of its floor (the
           20th percentile of every STFT bin over the frames, corrected for
           the bias of a percentile of exponential powers): the floor is what
           a drip recording has between its drops.
modulation each of the engine's eight frequency groups as a 100 Hz dB
           envelope: the standard deviation of its slow part (< 2 Hz) and of
           its 2-20 Hz part, the correlation of the slow parts across groups
           (`rho`) and of the fast ones (`rf`), the 1/e time of the slow part
           (`ts`).
bubbles    the micro-events of `microevents.detect` (the detector the proof
           uses), each with its spectral detail (`microevents._one`): a
           tonal event is a bubble, its frequency gives its radius by
           Minnaert's law (r = 3.26 / f), its decay over van den Doel's
           damping gives `kd`, its pitch rise (`chirp_of`: the slope of the
           instantaneous frequency of the tone) over the damping gives `xi`
           (f = f0 (1 + xi d t)), its level against its radius the level law
           `alpha` (and the spreads under and over it, `asd` and `asu`); a
           non-tonal event is a
           splat, with its median spectrum and decay. The rate (corrected
           for the detector's dead time), the share of tonal events, and the
           log-normal burstiness of the counts (sd and correlation time).
drops      (drips) events within 40 ms are one drop: the first non-tonal one
           its tick, the first tonal one its entrained bubble. The share of
           drops with a bubble, its delay and its level over the tick, the
           tick's spectrum and decay; the drop process: a renewal process
           (a leaking tap) when the inter-drop intervals are regular, else
           Poisson with bursts.
shape      (splash, flush, pour, fill) every group's level over the event and
           the bubble rate, on a log time axis from the onset (a splash) or
           over the normalised duration (the longer gestures).
vessel     (pour, fill) the rising resonance of the air column: in every
           frame, the f1 (150 Hz - 4 kHz) whose odd-mode comb f1, 3 f1, 5 f1
           has the most spectrum in excess of the clip's mean spectrum (so the
           ridge does not jump between the modes); for a constant flow into a
           straight vessel the column shortens linearly, so 1/f falls linearly
           in time, which is fitted by robust regression (Theil-Sen, then
           least squares on the inliers). Its start and end give the vessel's
           height and end fill (with the hand-set start fill and end
           correction of the engine), its median excess the target of the
           gain (closed in the calibration loop: the excess one measures is
           less than the column's peak gain), its half-power width the Q. A
           clip without a clear falling 1/f ridge has no vessel.

Per family (`assemble`): up to four prototypes, the medoids of the clips (by
spectrum shape, rate, radius, tonal share and duration), each one the
analysis of its own clip; per prototype, the spread of its cluster's clips
around their medoid (the `vary` draw of the engine; shrunk towards a small
fixed spread for a small cluster, `spreads`); for boiling the relation of rate, radius and bed
across recordings (the `heat` control). Then `calibrate`: every prototype is
rendered, measured exactly as its recording was (with the recording's
detector thresholds) and corrected (bed spectrum, bubble or drop rate and
level, splat / tick spectra, modulation depths, envelopes) for a few damped
iterations; the iteration closest to the target is kept. The target is the
medoid's own analysis for what is a shape (spectra, envelopes, vessel), and
the median over the clips of its cluster for what is a statistic (the floor
against the mean, the slow and fast modulation, the event rate, levels and
regularity: `cluster_target`): a medoid's floor or rate is one recording's,
and a prototype that matches it exactly misses most of the others. The level of the
events is corrected before their rate (a rate corrected while the events are
too quiet to be detected runs away), the rates stay within `RATE_SPAN` /
`PERIOD_SPAN` of the analysed ones, and a drip's bed keeps the modulation of
its floor. Last (`set_gain`), every prototype gets a trim that brings its
default render to the family's level target (`fit_liquids.FAMILIES`: the level
the family had before the control loudness law), unless its raw peak at
default or at +-1 sd of its spreads would then pass `PEAK_BOUND`; a family whose
level then ends more than `LEVEL_TOL` under its target has its peak-bound
prototypes' dynamics scaled further down until they reach it (`reach`). The corners
of the controls (`extremes`) are the engine's loudness law's and its peak
guard's, and the eval's to check.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

from ..render.engines import core
from ..render.engines import liquids as L
from . import SR, microevents

REF = 0.1  # every clip is measured at this RMS
NFFT, HOP = 2048, 480  # the STFT of the measures: 100 frames / s at 48 kHz
FS_ENV = SR / HOP
CLUSTER = 0.04  # s: events this close are one drop
P20_BIAS_DB = 10.0 * np.log10(-np.log(0.8))  # the 20th percentile of an exponential power over its mean
T_LOG = tuple(float(v) for v in np.r_[np.geomspace(0.004, 2.0, 18), 3.0])  # splash envelope times (s)
T_NORM = (0.0, 0.01, 0.025, 0.05) + tuple(float(v) for v in np.linspace(0.08, 1.0, 20))  # gestures (x duration)
HEADROOM = 0.45  # a family without a level target: its default renders peak at about this
PEAK_BOUND = 0.75  # the default render and its +-1 sd spreads: raw peak (no guard) at most here (the guard's CEILING is 0.95)
MOD_DROPS = 6.0  # dB: the most slow modulation a drip's floor is given
RENEWAL_MIN = 3.0  # x CLUSTER: the shortest median interval read as a regular drip
PEAK_DRAWS = 8  # draws of the spreads per prototype the peaks are bounded over
CLUSTER_MIN = 3  # clips a cluster needs before its median replaces the medoid's statistics (and its spread is its own)
TILT_MAX = 1.0  # dB / oct: the most spectral tilt spread a prototype is given (+-1 sd: +-4 dB at 16 kHz)
VAR_SMALL = {"tilt": 0.25, "rate": 0.15, "r": 0.1, "dur": 0.1}  # hand: the spread a cluster of few clips shrinks to
VAR_K = 4  # clips: a cluster of this many keeps half its own spread and half VAR_SMALL
LEVEL_SPAN = 4.0  # dB: a prototype whose default level ends this far under the target is logged (its peaks bound it)
MOD_MAX = (12.0, 10.0)  # dB: the most slow / fast group modulation the calibration may set
RATE_SPAN = (0.25, 8.0)  # the calibrated bubble rate stays within these factors of the analysed one
PERIOD_SPAN = (1.0 / 3.0, 3.0)  # the calibrated drip period / rate: these factors of the analysed one
LEVEL_FIRST = 4.0  # dB: while the render's median event level is this far off the same way as its rate, only the level is corrected
CREST_TOL = 1.0  # dB: how much further over its level a prototype's default render may peak than its cluster's real clips
CREST_K = 0.25  # the least its dynamics (bed modulation depth, upper event-level spreads) are scaled to for that
CREST_SEEDS = 5  # renders the crest of a prototype is the median of
CREST_STEPS = 5  # bisection steps on the scale
SPREAD_MIN = 1.0  # dB: an upper event-level spread is not scaled under this
LEVEL_TOL = 1.0  # dB: how far under its target a family's default level may end (`reach`)
REACH_TOL = 0.5  # dB: how close under the target `reach` brings a prototype its peak holds down


def norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    r = float(np.sqrt(np.mean(x * x)))
    return x * (REF / r) if r > 0 else x


def active(x: np.ndarray, sr: int = SR, top_db: float = 40.0, max_dur: float = 20.0, min_dur: float = 0.3,
           middle: bool = True):
    """The part of a clip between its first and last 50 ms frame within
    `top_db` of the loudest; at most `max_dur` s (its middle, or its start)."""
    k = int(0.05 * sr)
    nf = len(x) // k
    if nf < 2:
        return None
    e = 10 * np.log10(np.mean(x[: nf * k].reshape(nf, k) ** 2, axis=1) + 1e-20)
    on = np.nonzero(e > e.max() - top_db)[0]
    y = x[on[0] * k : (on[-1] + 1) * k]
    if len(y) < min_dur * sr:
        return None
    n = min(len(y), int(max_dur * sr))
    s = (len(y) - n) // 2 if middle else 0
    return y[s : s + n]


def unit(x: np.ndarray, kind: str, sr: int = SR):
    """The part of a recording that is analysed and compared (at most 20 s)."""
    from .library import texture_span

    if kind == "shaped":
        return active(x, sr, max_dur=20.0, min_dur=0.25, middle=False)
    y = texture_span(x, sr, max_dur=20.0, min_dur=3.0)
    if y is not None:
        return y
    return active(x, sr, max_dur=20.0, min_dur=2.0)


# -- measures (shared by the fit, the calibration and the proof) -------------------------------


def stft_power(x: np.ndarray) -> np.ndarray:
    """(frames, bins) power of 2048-sample Hann frames, hop 480."""
    x = np.asarray(x, dtype=float)
    if len(x) < NFFT:
        x = np.r_[x, np.zeros(NFFT - len(x))]
    nf = 1 + (len(x) - NFFT) // HOP
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(nf)[:, None]
    w = np.hanning(NFFT)
    P = np.abs(np.fft.rfft(x[idx] * w, axis=1)) ** 2
    return P * (2.0 / (np.sum(w**2) * NFFT))  # mean over bins x NFFT/2 ~ the signal power


_W40: dict = {}


def erb_weights(nb: int = 40) -> np.ndarray:
    """(nb, bins) squared half-cosine ERB windows on the STFT grid (they sum to one per bin)."""
    if nb not in _W40:
        f = np.fft.rfftfreq(NFFT, 1.0 / SR)
        e = core.hz_to_erb(np.maximum(f, 1.0))
        ec = core.hz_to_erb(core.band_centers(nb))
        de = ec[1] - ec[0]
        W = np.zeros((nb, len(f)))
        for b in range(nb):
            u = (e - ec[b]) / de
            W[b] = np.where(np.abs(u) < 1.0, np.cos(0.5 * np.pi * np.clip(u, -1, 1)) ** 2, 0.0)
        W[0, e < ec[0]] = 1.0
        W[-1, e > ec[-1]] = 1.0
        W[:, f < 20.0] = 0.0
        W /= np.maximum(W.sum(axis=0), 1e-12)
        _W40[nb] = W
    return _W40[nb]


_GM: dict = {}


def group_weights() -> np.ndarray:
    if "g" not in _GM:
        _GM["g"] = L.group_masks(np.fft.rfftfreq(NFFT, 1.0 / SR)) ** 2
    return _GM["g"]


def spectra(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(mean spectrum, floor spectrum) on 40 ERB bands, dB."""
    W = erb_weights()
    mean = P.mean(axis=0)
    floor = np.percentile(P, 20, axis=0) / 10.0 ** (P20_BIAS_DB / 10.0)
    return 10 * np.log10(W @ mean + 1e-14), 10 * np.log10(W @ floor + 1e-14)


def groups(P: np.ndarray) -> np.ndarray:
    """(NG, frames) power of the engine's eight groups."""
    return group_weights() @ P.T


def _lowpass(e: np.ndarray, fc: float, fs: float = FS_ENV) -> np.ndarray:
    E = np.fft.rfft(e - e.mean())
    E[np.fft.rfftfreq(len(e), 1.0 / fs) > fc] = 0.0
    return np.fft.irfft(E, len(e))


def _bandpass(e: np.ndarray, lo: float, hi: float, fs: float = FS_ENV) -> np.ndarray:
    E = np.fft.rfft(e - e.mean())
    nu = np.fft.rfftfreq(len(e), 1.0 / fs)
    E[(nu < lo) | (nu > hi)] = 0.0
    return np.fft.irfft(E, len(e))


def live_groups(G: np.ndarray) -> np.ndarray:
    m = 10 * np.log10(G.mean(axis=1) + 1e-14)
    return m > m.max() - 40.0


def mod_stats(G: np.ndarray) -> dict:
    """Slow (< 2 Hz) and fast (2-20 Hz) dB modulation of every group, their
    cross-group correlations and the slow correlation time."""
    D = 10 * np.log10(G + 1e-14)
    live = live_groups(G)
    nf = D.shape[1]
    s, f = np.zeros(L.NG), np.zeros(L.NG)
    slow, fast = [], []
    for g in range(L.NG):
        if not live[g] or nf < 32:
            continue
        a, b = _lowpass(D[g], 2.0), _bandpass(D[g], 2.0, 20.0)
        s[g], f[g] = float(np.std(a)), float(np.std(b))
        slow.append(a)
        fast.append(b)

    def mean_corr(rows):
        if len(rows) < 2:
            return 0.0
        C = np.corrcoef(np.array(rows))
        return float(np.clip(np.nanmean(C[np.triu_indices(len(rows), 1)]), 0.0, 0.99))

    ts = 1.0
    if slow:
        m = np.mean(slow, axis=0)
        if np.std(m) > 0:
            ac = np.correlate(m, m, "full")[len(m) - 1 :]
            ac = ac / ac[0]
            k = np.nonzero(ac < np.exp(-1.0))[0]
            ts = float(np.clip((k[0] if len(k) else len(m)) / FS_ENV, 0.1, 8.0))
    return {"s": s.tolist(), "f": f.tolist(), "ts": ts, "rho": mean_corr(slow), "rf": mean_corr(fast), "live": live.tolist()}


def floor_db(G: np.ndarray) -> float:
    """The level of the floor against the mean, dB, averaged over the live
    groups: the 20th percentile of every group's 10 ms level over its mean
    power. Higher = a steadier, hissier sound (less between the events)."""
    live = live_groups(G)
    D = 10 * np.log10(G + 1e-14)
    v = [float(np.percentile(D[g], 20) - 10 * np.log10(G[g].mean() + 1e-14)) for g in range(L.NG) if live[g]]
    return float(np.mean(v)) if v else 0.0


def wobble_db(x: np.ndarray, sr: int = SR) -> float:
    """2-20 Hz envelope modulation depth, dB: the RMS of the 2-20 Hz part of
    each octave band's 10 ms envelope over its mean, averaged over 6 bands
    from 125 Hz (the measure of the granular proof)."""
    hop = sr // 100
    nf = (len(x) - 2 * hop) // hop
    if nf < 64:
        return float("nan")
    win = np.hanning(2 * hop)
    idx = np.arange(2 * hop)[None, :] + hop * np.arange(nf)[:, None]
    P = np.abs(np.fft.rfft(x[idx] * win, axis=1)) ** 2
    f = np.fft.rfftfreq(2 * hop, 1 / sr)
    mf = np.fft.rfftfreq(nf, 0.01)
    sel = (mf >= 2) & (mf <= 20)
    out = []
    for lo in 125 * 2.0 ** np.arange(6):
        b = (f >= lo) & (f < 2 * lo)
        e = np.sqrt(P[:, b].sum(axis=1))
        m = e.mean()
        if m <= 0:
            continue
        S = np.abs(np.fft.rfft((e - m) * np.hanning(nf))) ** 2
        out.append(np.sqrt(S[sel].sum() / max(S[1:].sum(), 1e-30)) * np.std(e) / m)
    return float(20 * np.log10(max(np.mean(out), 1e-6))) if out else float("nan")


def to24(prof40_db: np.ndarray) -> np.ndarray:
    """40 ERB-band dB values onto the engine's 24 log bands (interpolated in log f)."""
    return np.interp(np.log2(L.FC24), np.log2(core.band_centers(len(prof40_db))), prof40_db)


def tilt(spec_db: np.ndarray) -> float:
    """dB per octave of a 40-band spectrum (least squares, 100 Hz - 16 kHz)."""
    fc = core.band_centers(len(spec_db))
    m = (fc > 100) & (fc < 16000)
    return float(np.polyfit(np.log2(fc[m]), spec_db[m], 1)[0])


def _rsd(v) -> float:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 3:
        return 0.0
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


# -- per-clip analysis -------------------------------------------------------------------------


def chirp_of(x: np.ndarray, s: int, f0: float, t60: float, sr: int = SR) -> float:
    """The pitch rise of the tone near `f0` Hz whose peak is at sample `s`, as
    (df / dt) / f(0), 1/s: the instantaneous frequency of its analytic signal
    (a band from 0.3 octave under `f0` to 1.5 over it, zero phase), fitted by a line in time,
    weighted by the power, over the part within 20 dB of the tone's peak.
    nan where it cannot be told. (The difference of two half-window spectral
    peaks, `microevents._one`'s chirp, cannot resolve the rise of a bubble:
    a few per cent within a window that holds a few hundred cycles.)"""
    k = int(np.clip(1.5 * t60, 0.004, 0.12) * sr)
    a = s - int(0.0015 * sr)
    if f0 <= 0 or a < 0 or a + k > len(x) or k < 64:
        return float("nan")
    nf = core.fast_len(2 * k)
    fr = np.fft.fftfreq(nf, 1.0 / sr)
    # flat from 0.3 octave under `f0` to 1.5 over it (a rise of xi d t can double the pitch
    # within the ring), a raised-cosine skirt 0.3 octave wide: a sloped passband would pull
    # the instantaneous frequency of a damped (broad-lined) tone towards its centre
    lo = np.log2(np.maximum(np.abs(fr), 1.0) / f0)
    out = np.maximum(np.maximum(-0.3 - lo, lo - 1.5), 0.0)
    w = np.where(fr > 0, 0.5 + 0.5 * np.cos(np.pi * np.clip(out / 0.3, 0.0, 1.0)), 0.0)
    z = np.fft.ifft(np.fft.fft(x[a : a + k], nf) * w * 2.0)[:k]
    amp = np.abs(z)
    j0 = int(np.argmax(amp))
    above = amp >= 0.1 * amp[j0]
    j1 = j0
    while j1 + 1 < k and above[j1 + 1]:
        j1 += 1
    if j1 - j0 < max(16, int(3.0 * sr / f0)):  # at least three cycles
        return float("nan")
    ph = np.unwrap(np.angle(z[j0 : j1 + 1]))
    inst = np.diff(ph) * sr / core.TAU
    t = np.arange(len(inst)) / sr
    wt = amp[j0 + 1 : j1 + 1] ** 2
    ok = (inst > 0.6 * f0) & (inst < 3.4 * f0)
    if ok.sum() < 16:
        return float("nan")
    sl, ic = np.polyfit(t[ok], inst[ok], 1, w=np.sqrt(wt[ok]))
    return float(sl / ic) if ic > 0 else float("nan")


def _details(x: np.ndarray, det: dict, cap: int = 1500):
    """Per detected event: (t, a, t60, 40-band profile dB or None, f, tonal, rise).
    The rise of a tonal event is `chirp_of`'s (df / dt) / f0, 1/s."""
    n = len(det["t"])
    sel = np.arange(n) if n <= cap else np.linspace(0, n - 1, cap).astype(int)
    out = []
    for i in sel:
        s = int(det["t"][i] * SR)
        t60 = float(det["t60"][i]) if np.isfinite(det["t60"][i]) else 0.02
        r = microevents._one(x, SR, s, t60)
        if r is None:
            continue
        bp, f, tonal, _ = r
        chirp = chirp_of(x, s, f, t60) if tonal else float("nan")
        out.append((float(det["t"][i]), float(det["a"][i]), float(det["t60"][i]), 10 * np.log10(bp + 1e-14), float(f),
                    bool(tonal), float(chirp)))
    return out


def bubble_stats(ev: list) -> dict | None:
    """The bubble population of the tonal events `ev` (rows of `_details`)."""
    ton = [e for e in ev if e[5] and 150.0 < e[4] < 16000.0]
    if len(ton) < 6:
        return None
    f = np.array([e[4] for e in ton])
    a = np.array([e[1] for e in ton])
    r = L.radius_of(f)
    lr = np.log(r)
    lr_med = float(np.median(lr))
    d = L.damping(r)
    t60 = np.array([e[2] for e in ton])
    ok = np.isfinite(t60) & (t60 > 0)
    kd = float(np.clip(np.median((6.91 / t60[ok]) / d[ok]), 0.3, 8.0)) if ok.sum() >= 4 else 1.0
    # the rise: f = f0 (1 + xi d t) with the engine's damping d (kd included), so the
    # measured (df / dt) / f0 over d is xi
    ch = np.array([e[6] for e in ton])
    okc = np.isfinite(ch)
    xi_i = ch[okc] / (kd * d[okc]) if okc.any() else np.zeros(0)
    xi = float(np.clip(np.median(xi_i), 0.0, 3.0)) if len(xi_i) >= 4 else 0.1
    pos = xi_i[xi_i > 0]
    xsd = float(np.clip(_rsd(np.log2(pos)), 0.0, 1.5)) if len(pos) >= 6 else 0.5
    u = 20 * np.log10(np.exp(lr - lr_med))
    alpha = 1.0
    res = a - np.median(a)
    if len(ton) >= 10 and np.std(u) > 0.5:
        A = np.polyfit(u, a, 1)
        alpha = float(np.clip(A[0], -1.0, 3.0))
        res = a - np.polyval([alpha, A[1]], u)
    asd, asu = two_sd(res)
    return {"r": [lr_med, float(np.clip(_rsd(lr), 0.05, 1.5))], "a0": float(np.median(a)) + 3.0, "alpha": alpha,
            "asd": asd, "asu": asu, "xi": xi, "xsd": xsd, "kd": kd, "n": len(ton), "n_xi": int(len(xi_i))}


def two_sd(v, lo: float = 1.0, hi: float = 9.0) -> tuple[float, float]:
    """(under, over) spread of `v` about its median, dB: the 10-50 and 50-90 %
    quantile distances over 1.2816 (the two pieces of a two-piece normal)."""
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 6:
        s = float(np.clip(np.std(v), lo, hi)) if len(v) >= 2 else 3.0
        return s, s
    q10, q50, q90 = np.percentile(v, [10, 50, 90])
    return float(np.clip((q50 - q10) / 1.2816, lo, hi)), float(np.clip((q90 - q50) / 1.2816, lo, hi))


def splat_stats(ev: list) -> dict | None:
    non = [e for e in ev if not e[5]]
    if len(non) < 6:
        return None
    P = np.array([e[3] for e in non])
    spec = np.median(P, axis=0)
    spec = to24(spec - spec.max())
    t = np.array([e[2] for e in non])
    t = t[np.isfinite(t) & (t > 0)]
    tm = float(np.clip(np.median(t), 0.002, 1.0)) if len(t) >= 4 else 0.01
    tsd = float(np.clip(_rsd(np.log10(t)), 0.05, 0.6)) if len(t) >= 6 else 0.2
    a = np.array([e[1] for e in non])
    asd, asu = two_sd(a)
    return {"spec": spec.tolist(), "t60": [tm, tsd], "a0": float(np.median(a)), "asd": asd, "asu": asu, "n": len(non)}


def burstiness(t: np.ndarray, dur: float) -> tuple[float, float]:
    """(sd of the log rate, correlation time s) of a mixed-Poisson reading of the 0.1 s counts."""
    if len(t) < 30 or dur < 2.0:
        return 0.0, 1.0
    c = np.histogram(t, bins=int(dur / 0.1), range=(0.0, dur))[0].astype(float)
    m, v = c.mean(), c.var()
    sd = float(np.sqrt(np.log1p(max(v - m, 0.0) / max(m * m, 1e-9))))
    tau = 1.0
    if c.std() > 0:
        z = c - m
        ac = np.correlate(z, z, "full")[len(z) - 1 :]
        ac = ac / ac[0]
        k = np.nonzero(ac[1:] < np.exp(-1.0))[0]
        tau = float(np.clip(0.1 * (k[0] + 1) if len(k) else dur, 0.1, 5.0))
    return float(np.clip(sd, 0.0, 2.0)), tau


def drop_stats(ev: list, dur: float) -> dict | None:
    """Drops: clusters of events within `CLUSTER` s."""
    if len(ev) < 4:
        return None
    ev = sorted(ev, key=lambda e: e[0])
    cl, cur = [], [ev[0]]
    for e in ev[1:]:
        if e[0] - cur[0][0] <= CLUSTER:
            cur.append(e)
        else:
            cl.append(cur)
            cur = [e]
    cl.append(cur)
    t0 = np.array([c[0][0] for c in cl])
    ticks, bubs, delays, gaps, levs = [], [], [], [], []
    for c in cl:
        tk = next((e for e in c if not e[5]), None)
        bb = next((e for e in c if e[5] and 150.0 < e[4] < 16000.0), None)
        if tk is not None:
            ticks.append(tk)
        if bb is not None:
            bubs.append(bb)
        if tk is not None and bb is not None and bb[0] >= tk[0]:
            delays.append(max(bb[0] - tk[0], 0.0005))
            gaps.append(bb[1] + 3.0 - tk[1])
        levs.append(tk[1] if tk is not None else None)
    gap = float(np.median(gaps)) if len(gaps) >= 3 else (6.0 if bubs else 0.0)
    lev = np.array([v if v is not None else c_b for v, c_b in zip(levs, [
        (next((e for e in c if e[5]), c[0])[1] + 3.0 - gap) for c in cl])])
    if len(ticks) >= 3:
        spec = to24(np.median([e[3] for e in ticks], axis=0))
        spec = spec - spec.max()
        tt = np.array([e[2] for e in ticks])
        tt = tt[np.isfinite(tt) & (tt > 0)]
    else:
        spec = to24(np.median([e[3] for e in ev], axis=0))
        spec = spec - spec.max()
        tt = np.zeros(0)
    tick = {"spec": spec.tolist(), "t60": [float(np.clip(np.median(tt), 0.001, 0.3)) if len(tt) >= 3 else 0.008,
                                           float(np.clip(_rsd(np.log10(tt)), 0.05, 0.5)) if len(tt) >= 5 else 0.15],
            "att": 0.0002}
    ioi = np.diff(t0)
    # regular only well clear of the clustering: no two clusters start within CLUSTER, so the
    # intervals of dense dripping pile up just over it with a small spread whatever their
    # true law (a drip "every 0.05 s" is that floor, and renders as a buzz)
    if len(ioi) >= 6 and np.std(ioi) / max(np.mean(ioi), 1e-9) < 0.5 and np.median(ioi) >= RENEWAL_MIN * CLUSTER:
        proc = {"type": "renewal", "period": float(np.median(ioi)), "cv": float(np.clip(np.std(ioi) / np.mean(ioi), 0.03, 0.5))}
    else:
        sd, tau = burstiness(t0, dur)
        proc = {"type": "poisson", "rate": float(len(cl) / max(dur, 1e-6)), "burst": [sd, tau]}
    bst = bubble_stats(bubs) if len(bubs) >= 6 else None
    p = len(bubs) / len(cl)
    lsd, lsu = two_sd(lev)
    return {"proc": proc, "tick": tick, "lev": [float(np.median(lev)), lsd], "lsu": lsu,
            "p": float(p if bst else 0.0), "delay": [float(np.median(delays)) if len(delays) >= 3 else 0.004,
                                                    float(np.clip(_rsd(np.log10(delays)), 0.05, 0.5)) if len(delays) >= 5 else 0.2],
            "gap": gap, "bub": bst, "n": len(cl)}


def shape_stats(G: np.ndarray, t_ev: np.ndarray, dur: float, axis: str) -> dict:
    """Group levels (dB over their mean over the unit) and the bubble-rate profile at the shape's times."""
    nf = G.shape[1]
    tf = (np.arange(nf) * HOP + NFFT / 2) / SR
    gm = 10 * np.log10(G.mean(axis=1) + 1e-14)
    if axis == "log":
        tk = np.array(T_LOG)
        half = np.maximum(0.15 * tk, 0.006)
    else:
        tk = np.array(T_NORM) * dur
        half = np.full(len(tk), max(0.015 * dur, 0.02))
    lv = np.zeros((L.NG, len(tk)))
    br = np.zeros(len(tk))
    rate = max(len(t_ev), 1) / max(dur, 1e-6)
    for k, (t, h) in enumerate(zip(tk, half)):
        m = np.abs(tf - t) <= h
        if not m.any():
            m = np.zeros(nf, bool)
            m[min(int(np.argmin(np.abs(tf - t))), nf - 1)] = True
        if t > dur:
            lv[:, k] = -60.0
            br[k] = -30.0
            continue
        lv[:, k] = 10 * np.log10(G[:, m].mean(axis=1) + 1e-14) - gm
        cnt = np.sum(np.abs(t_ev - t) <= h)
        br[k] = 10 * np.log10((cnt / (2 * h) + 0.05 * rate) / rate)
    lv = np.maximum(lv, -60.0)
    if axis == "log":
        lv[:, -1] = -60.0
        br[-1] = -30.0
    return {"axis": axis, "t": tk.tolist() if axis == "log" else list(T_NORM), "lv": lv.tolist(), "br": br.tolist()}


def vessel_stats(x: np.ndarray, P: np.ndarray, dur: float) -> dict | None:
    """The rising quarter-wave resonance of a filling vessel, or None."""
    f = np.fft.rfftfreq(NFFT, 1.0 / SR)
    band = (f > 150.0) & (f < 12000.0)
    D = 10 * np.log10(P[:, band] + 1e-14)
    D = signal.savgol_filter(D, 9, 2, axis=1) if D.shape[1] > 9 else D
    # the excess of every frame over the clip's mean spectrum, frames smoothed over 0.1 s
    base = 10 * np.log10(P[:, band].mean(axis=0) + 1e-14)
    E = D - base[None, :]
    k = 10
    if len(E) < 4 * k:
        return None
    E = signal.convolve2d(E, np.ones((k, 1)) / k, mode="same", boundary="symm")
    lvl = 10 * np.log10(P.sum(axis=1) + 1e-14)
    act = lvl > lvl.max() - 30.0
    fall = f[band]
    cand = fall < 4000.0
    fb = fall[cand]
    # a quarter-wave column rings at f1, 3 f1, 5 f1: score every candidate f1 by the excess
    # along that comb, so that the ridge does not jump between the odd modes
    df = fall[1] - fall[0]
    Ec = E[:, cand]
    S = Ec.copy()
    for mult, w in ((3, 0.6), (5, 0.4)):
        j = np.rint((mult * fb - fall[0]) / df).astype(np.int64)
        ok = j < len(fall)
        S[:, ok] += w * E[:, j[ok]]
    ip = np.argmax(S, axis=1)
    E = Ec
    pk = E[np.arange(len(E)), ip]
    # the excess peak over its own surroundings (the frame's median excess)
    prom = pk - np.median(E, axis=1)
    tf = (np.arange(len(E)) * HOP + NFFT / 2) / SR
    use = act & (prom > 3.0)
    if use.sum() < 20:
        return None
    y = 1.0 / fb[ip[use]]
    t = tf[use]
    # robust line: Theil-Sen
    from scipy.stats import theilslopes

    sl, ic, _, _ = theilslopes(y, t)
    res = y - (ic + sl * t)
    # inliers about the residuals' own median (the Theil-Sen intercept need not centre them),
    # then the least-squares line through the inliers
    inl = np.abs(res - np.median(res)) < 2.5 * _rsd(res) + 1e-9
    if inl.sum() < 15:
        return None
    sl, ic = np.polyfit(t[inl], y[inl], 1)
    res = y - (ic + sl * t)
    inl = np.abs(res) < 3.0 * _rsd(res[inl]) + 1e-9
    if inl.sum() < 15 or sl >= 0:
        return None
    r2 = 1.0 - np.var(res[inl]) / max(np.var(y[inl]), 1e-30)
    if r2 < 0.3:
        return None
    t0, t1 = float(np.percentile(t[inl], 5)), float(np.percentile(t[inl], 95))
    if t1 - t0 < 0.4 * dur:  # the ridge must span most of the gesture (the engine sweeps all of it)
        return None
    # the line at the start and the end of the unit: the engine's sweep spans the render
    fs_, fe_ = 1.0 / max(ic, 1e-6), 1.0 / max(ic + sl * dur, 1.0 / 4000.0)
    if not (150.0 < fs_ < fe_ <= 4000.0) or fe_ / fs_ < 1.15:
        return None
    H = L.C_AIR / (4.0 * fs_ * (1.0 - L.VESSEL_START + L.VESSEL_END))
    fill_to = float(np.clip(1.0 + L.VESSEL_END - L.C_AIR / (4.0 * fe_ * H), L.VESSEL_START + 0.05, 0.97))
    # half-power width of the excess peak, frame by frame
    qs = []
    for i in np.nonzero(use)[0][inl][:: max(1, int(inl.sum() // 60))]:
        row = E[i]
        j = ip[i]
        lo = j
        while lo > 0 and row[lo] > row[j] - 3.0:
            lo -= 1
        hi = j
        while hi < len(row) - 1 and row[hi] > row[j] - 3.0:
            hi += 1
        bw = max(fb[hi] - fb[lo], fb[1] - fb[0])
        qs.append(fb[j] / bw)
    g = float(np.clip(np.median(prom[use][inl]), 0.0, 15.0))
    if g < 1.5:
        return None
    return {"H": float(H), "fill": L.VESSEL_START, "fill_to": fill_to, "g": g,
            "q": float(np.clip(np.median(qs) if qs else 6.0, 2.0, 30.0)), "f": [float(fs_), float(fe_)], "r2": float(r2),
            "span": [t0 / dur, t1 / dur]}


def analyse(x: np.ndarray, kind: str, axis: str = "norm", vessel: bool = False, seed: int = 0) -> dict | None:
    """Everything the engine needs from one recording's unit `x` (any RMS)."""
    raw_db = float(20.0 * np.log10(max(active_rms(x), 1e-12))) if len(x) and np.isfinite(x).all() else float("nan")
    x = norm(x)
    if len(x) < SR // 4 or not np.isfinite(x).all():
        return None
    dur = len(x) / SR
    P = stft_power(x)
    G = groups(P)
    spec, flo = spectra(P)
    det = microevents.detect(x, SR)
    ev = _details(x, det)
    out = {"kind": kind, "dur": dur, "spec": spec.tolist(), "floor": flo.tolist(), "mod": mod_stats(G),
           "floor_db": floor_db(G), "wobble": wobble_db(x), "thr": np.asarray(det["thr"]).tolist(),
           "ev": microevents.summary(det), "n_ev": len(det["t"]), "tilt": tilt(spec),
           "crest": crest_db(x), "raw_db": raw_db}
    ton = sum(1 for e in ev if e[5])
    out["ton"] = ton / max(len(ev), 1)
    s_non = _evspec(ev, False)  # what the calibration matches the ticks / splats to
    out["ev_non"] = None if s_non is None else s_non.tolist()
    if kind == "drops":
        out["drop"] = drop_stats(ev, dur)
        if out["drop"] is None:
            return None
    else:
        b = bubble_stats(ev)
        sp = splat_stats(ev)
        if b is not None or sp is not None:
            b = dict(b) if b is not None else {"r": [np.log(2e-3), 0.5], "a0": -60.0, "alpha": 1.0, "asd": 4.0, "xi": 0.1,
                                                  "xsd": 0.5, "kd": 1.0, "n": 0}
            b["rate"] = float(out["ev"]["lam"])
            b["burst"] = list(burstiness(det["t"], dur))
            b["ton"] = float(out["ton"]) if sp is not None else 1.0
            if b.get("n", 0) == 0:
                b["ton"] = 0.0
            if sp is not None:
                b["splat"] = sp
            out["bub"] = b
        else:
            out["bub"] = None
    if kind == "shaped":
        out["shape"] = shape_stats(G, det["t"], dur, axis)
        out["vessel"] = vessel_stats(x, P, dur) if vessel else None
    return out


# -- a family ------------------------------------------------------------------------------------


def _clip_vec(a: dict) -> np.ndarray:
    s = np.asarray(a["spec"], dtype=float)
    s = s - s.mean()
    b = a.get("bub") or (a.get("drop") or {}).get("bub") or {}
    rate = (a.get("bub") or {}).get("rate") or (a.get("drop") or {}).get("n", 1) / max(a["dur"], 1e-6)
    sc = [np.log2(max(rate, 0.05)), float(b.get("r", [np.log(2e-3)])[0]) / np.log(2.0), 3.0 * a.get("ton", 0.0),
          np.log2(max(a["dur"], 0.1))]
    return np.r_[s / 6.0, 2.0 * np.asarray(sc)]


def medoids(an: list[dict], k: int) -> tuple[list[int], np.ndarray]:
    """k-medoids (alternating) of the clips; returns (medoid indices, assignment)."""
    X = np.array([_clip_vec(a) for a in an])
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    n = len(an)
    k = max(1, min(k, n))
    med = [int(np.argmin(D.sum(axis=1)))]
    while len(med) < k:  # farthest-first start
        med.append(int(np.argmax(D[:, med].min(axis=1))))
    for _ in range(20):
        asg = np.argmin(D[:, med], axis=1)
        new = []
        for j in range(k):
            m = np.nonzero(asg == j)[0]
            new.append(int(m[np.argmin(D[np.ix_(m, m)].sum(axis=1))]) if len(m) else med[j])
        if new == med:
            break
        med = new
    return med, np.argmin(D[:, med], axis=1)


def proto_of(a: dict, kind: str) -> dict:
    """The engine's parameters of one analysed clip (before calibration)."""
    q: dict = {"dur": a["dur"]}
    lv = np.asarray(a["floor"] if kind == "drops" else a["spec"], dtype=float) - (0.0 if kind == "drops" else 1.0)
    m = a["mod"]
    q["bed"] = {"lv": lv.tolist(), "mod": {"s": m["s"], "f": [0.5 * v for v in m["f"]], "ts": m["ts"], "rho": m["rho"],
                                         "rf": m["rf"]}}
    if kind == "drops":
        q["drop"] = {k: v for k, v in a["drop"].items() if k != "n"}
        # the slow modulation of a drip recording's groups is its drops: the floor between them
        # only breathes (at most MOD_DROPS dB), and the calibration leaves it be
        q["bed"]["mod"] = {"s": [min(0.5 * v, MOD_DROPS) for v in m["s"]], "f": [0.0] * L.NG, "ts": m["ts"],
                           "rho": m["rho"], "rf": 0.0}
    elif a.get("bub"):
        q["bub"] = {k: v for k, v in a["bub"].items() if k != "n"}
        if "splat" in q["bub"]:
            q["bub"]["splat"] = {k: v for k, v in q["bub"]["splat"].items() if k != "n"}
    if kind == "shaped":
        q["shape"] = a["shape"]
        if a.get("vessel"):
            q["vessel"] = {k: a["vessel"][k] for k in ("H", "fill", "fill_to", "g", "q")}
    return q


VAR_KEYS = ("tilt", "rate", "r", "dur")
VAR_CAP = (TILT_MAX, 2.0, 1.0, 1.5)  # the most of each spread (tilt dB / oct; rate, dur octaves; r log radius)


def spreads(an: list[dict], asg: np.ndarray, med: list[int]) -> list[dict]:
    """Per prototype, the spread of the clips of its own cluster around its medoid (what
    `vary` draws): the robust sd of each key, shrunk towards `VAR_SMALL` by the cluster's
    size (n / (n + `VAR_K`) of its own spread); a cluster of fewer than `CLUSTER_MIN`
    clips gets `VAR_SMALL`. Each at most `VAR_CAP` (the tilt at most `TILT_MAX`): a
    family's clips spread far more than one cluster's, and a family-wide spread drawn on
    every prototype gave renders 16 dB apart."""

    def key(a):
        b = a.get("bub") or (a.get("drop") or {}).get("bub") or {}
        rate = (a.get("bub") or {}).get("rate") or (a.get("drop") or {}).get("n", 1) / max(a["dur"], 1e-6)
        return np.array([a["tilt"], np.log2(max(rate, 0.05)), float(b.get("r", [np.log(2e-3)])[0]), np.log2(max(a["dur"], 0.1))])

    K = np.array([key(a) for a in an])
    asg = np.asarray(asg)
    out = []
    for j, i in enumerate(med):
        m = np.nonzero(asg == j)[0]
        n = len(m)
        if n < CLUSTER_MIN:
            v = [VAR_SMALL[k] for k in VAR_KEYS]
        else:
            R = K[m] - K[i]
            w = n / (n + VAR_K)
            v = [w * _rsd(R[:, c]) + (1.0 - w) * VAR_SMALL[k] for c, k in enumerate(VAR_KEYS)]
        out.append({k: float(np.clip(x, 0.0, cap)) for k, x, cap in zip(VAR_KEYS, v, VAR_CAP)})
    return out


def heat_law(an: list[dict]) -> dict:
    """Boiling: the first principal axis of (log2 rate, log radius, bubble level over the bed,
    dB: every clip is at the same RMS) across the recordings, two standard deviations of it
    from heat 0 to heat 1 (oriented so the rate rises)."""
    rows = []
    for a in an:
        b = a.get("bub")
        if not b or b.get("rate", 0) <= 0 or b.get("n", 0) < 6:
            continue
        rows.append([np.log2(b["rate"]), b["r"][0], float(b["a0"])])
    if len(rows) < 6:
        return {"rate": 2.0, "r": 0.3, "a0": 3.0, "n": len(rows), "hand": True}
    X = np.array(rows)
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-9
    Z = (X - mu) / sd
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    v = Vt[0] * (1.0 if Vt[0][0] >= 0 else -1.0)
    s1 = S[0] / np.sqrt(len(Z))
    d = 2.0 * s1 * v * sd
    return {"rate": float(d[0]), "r": float(d[1]), "a0": float(d[2]), "n": len(rows),
            "share": float(S[0] ** 2 / np.sum(S**2))}


def assemble(name: str, kind: str, an: list[dict], cfg: dict, max_protos: int = 4) -> dict:
    an = [a for a in an if a is not None]
    k = min(max_protos, max(1, len(an) // 3))
    med, asg = medoids(an, k)
    p = {"family": name, "kind": kind, "controls": list(cfg.get("controls", ())), "width": float(cfg.get("width", 0.6)),
         "coh": float(cfg.get("coh", 0.5)), "gain": 1.0,
         "protos": [proto_of(an[i], kind) for i in med], "var": {},
         "weights": [float(np.mean(asg == j)) for j in range(len(med))], "n_clips": len(an)}
    if kind == "shaped" and cfg.get("vessel"):
        vs = [a["vessel"] for a in an if a.get("vessel")]
        p["vessel_share"] = len(vs) / max(len(an), 1)
    if "heat" in p["controls"]:
        p["heat"] = heat_law(an)
    p["_med"] = med
    p["_asg"] = np.asarray(asg).tolist()
    p["_pvar"] = spreads(an, asg, med)  # each prototype's own, attached once it is calibrated
    if cfg.get("level") is not None:
        p["_target"] = float(cfg["level"])
    return p


def cluster_target(an: list[dict], med: int, members: list[int]) -> dict:
    """The calibration target of the prototype of medoid `med`: its own analysis,
    with the statistics (floor against the mean, slow / fast modulation per group,
    the event summary) replaced by their medians over the cluster `members`."""
    a = dict(an[med])
    ms = [an[i] for i in members if an[i] is not None]
    if len(ms) < CLUSTER_MIN:
        return a
    a["floor_db"] = float(np.median([m["floor_db"] for m in ms]))
    mo = dict(a["mod"])
    live = np.asarray(mo["live"], dtype=bool)
    for key in ("s", "f"):
        v = np.median(np.array([m["mod"][key] for m in ms], dtype=float), axis=0)
        mo[key] = np.where(live, v, 0.0).tolist()
    a["mod"] = mo
    ev = dict(a["ev"])
    for key in ("rate", "lam", "cv", "fano", "t60"):
        v = [float(m["ev"][key]) for m in ms if np.isfinite(float(m["ev"].get(key, np.nan)))]
        if v:
            ev[key] = float(np.median(v))
    aq = np.array([m["ev"]["aq"] for m in ms], dtype=float)
    ok = np.isfinite(aq).all(axis=1)
    if ok.sum() >= CLUSTER_MIN:
        ev["aq"] = np.median(aq[ok], axis=0).tolist()
    ev["n"] = int(np.median([m["ev"]["n"] for m in ms]))
    a["ev"] = ev
    for key in ("crest", "raw_db"):  # how far the clips peak over their level; their level as recorded (logged)
        v = [float(m[key]) for m in ms if np.isfinite(float(m.get(key, np.nan)))]
        if len(v) >= CLUSTER_MIN:
            a[key] = float(np.median(v))
    return a


# -- render and measure, as the proof does -------------------------------------------------------


def render_like(p: dict, n: int, seed: int, proto: int | None = None, **kw) -> np.ndarray:
    """A render of preset `p`, mono, `n` samples, at RMS 0.1 (no peak guard: the render as made)."""
    kw.setdefault("guard", False)
    y = L.render(p, n, SR, np.random.default_rng(seed), crng=np.random.default_rng(seed + 7919), channels=1, proto=proto, **kw)
    return norm(y)


def measure(y: np.ndarray, a: dict, kind: str) -> dict:
    """The measures of `analyse`, on a render, with the recording's detector thresholds."""
    P = stft_power(y)
    G = groups(P)
    spec, flo = spectra(P)
    det = microevents.detect(y, SR, np.asarray(a["thr"]))
    out = {"spec": spec, "floor": flo, "mod": mod_stats(G), "floor_db": floor_db(G), "ev": microevents.summary(det),
           "det": det}
    if kind == "shaped":
        out["shape"] = shape_stats(G, det["t"], len(y) / SR, a["shape"]["axis"])
        if a.get("vessel"):
            out["vessel"] = vessel_stats(y, P, len(y) / SR)
    if kind == "drops" or (a.get("bub") and a["bub"].get("splat")):
        ev = _details(y, det, cap=400)
        out["ev_d"] = ev
    return out


def _evspec(ev: list, tonal: bool) -> np.ndarray | None:
    r = [e[3] for e in ev if e[5] == tonal]
    if len(r) < 4:
        return None
    s = to24(np.median(r, axis=0))
    return s - s.max()


def loss(a: dict, m: dict, kind: str) -> float:
    live = np.asarray(a["spec"]) > np.max(a["spec"]) - 50.0
    ref = np.asarray(a["floor"] if kind == "drops" else a["spec"])
    got = m["floor"] if kind == "drops" else m["spec"]
    sp = float(np.mean(np.abs(ref - got)[live]))
    if kind == "drops":
        sp = 0.5 * sp + 0.5 * float(np.mean(np.abs(np.asarray(a["spec"]) - m["spec"])[live]))
    ev = microevents.distance(a["ev"], m["ev"])["total"]
    lg = np.asarray(a["mod"]["live"])
    wb = float(np.mean(np.abs(np.asarray(a["mod"]["f"]) - np.asarray(m["mod"]["f"]))[lg])) if lg.any() else 0.0
    hiss = max(m["floor_db"] - a["floor_db"], 0.0)
    out = sp / 2.0 + ev + wb / 2.0 + hiss
    if kind == "shaped":
        out += float(np.mean(np.abs(np.asarray(a["shape"]["lv"]) - np.asarray(m["shape"]["lv"])))) / 3.0
        if a.get("vessel"):
            # the rising ridge: its excess (dB) as measured, or a miss
            mv = m.get("vessel")
            out += abs(float(a["vessel"]["g"]) - float(mv["g"])) / 3.0 if mv else 2.0
    return float(out)


def _step(q: dict, a: dict, m: dict, kind: str, damp: float = 0.7) -> dict:
    """One damped correction of prototype `q` towards its recording `a`."""
    q = {k: (dict(v) if isinstance(v, dict) else v) for k, v in q.items()}
    fc = core.band_centers()
    # the bed: the whole spectrum (or the floor, for drops)
    ref = np.asarray(a["floor"] if kind == "drops" else a["spec"])
    got = m["floor"] if kind == "drops" else m["spec"]
    d = np.clip(ref - got, -12.0, 12.0)
    d[fc < 25.0] = 0.0
    q["bed"] = dict(q["bed"])
    q["bed"]["lv"] = (np.asarray(q["bed"]["lv"]) + damp * d).tolist()
    # modulation depths: model variance + (target - measured) variance (not for drips: their
    # recordings' group modulation is the drops themselves, which the drop layer renders)
    mo = dict(q["bed"]["mod"])
    for key, top in zip(("s", "f"), MOD_MAX):
        if kind == "drops":
            break
        cur = np.asarray(mo[key], dtype=float)
        tgt, gm = np.asarray(a["mod"][key]), np.asarray(m["mod"][key])
        new = np.sqrt(np.clip(cur**2 + damp * (tgt**2 - gm**2), 0.0, top * top))
        new[~np.asarray(a["mod"]["live"])] = 0.0
        mo[key] = new.tolist()
    q["bed"]["mod"] = mo
    # event level, then rate: while the render's events are much quieter than the recording's
    # and too few (or much louder and too many), the detector misses (or adds) events for that
    # reason alone, and a rate corrected on that count runs away (thousands of inaudible
    # bubbles, a drip at 50 / s). Too few and too loud (or too many and too quiet) is one
    # error, not two: every render is measured at one RMS, so a render with too few events
    # gives each a larger share of it, and the rate is what corrects both
    ra, rg = a["ev"]["lam"], m["ev"]["lam"]
    fr = float(np.clip((max(ra, 0.05) / max(rg, 0.05)) ** damp, 0.33, 3.0)) if ra > 0.2 else 1.0
    da, off = 0.0, 0.0
    if np.isfinite(a["ev"]["aq"][1]) and np.isfinite(m["ev"]["aq"][1]):
        off = float(a["ev"]["aq"][1] - m["ev"]["aq"][1])
        da = float(np.clip(off, -10.0, 10.0)) * damp
    elif m["ev"]["n"] < 8 <= a["ev"]["n"]:
        da, off = 4.0, 99.0  # the render has (almost) no detectable events: louder
    if abs(off) > LEVEL_FIRST and (fr - 1.0) * off > 0.0:
        fr = 1.0
    if q.get("bub"):
        b = dict(q["bub"])
        r0 = max(float((a.get("bub") or {}).get("rate", b["rate"])), 0.05)
        b["rate"] = float(np.clip(b["rate"] * fr, r0 * RATE_SPAN[0], r0 * RATE_SPAN[1]))
        b["a0"] = float(b["a0"] + da)
        if b.get("splat"):
            sp = dict(b["splat"])
            sp["a0"] = float(sp["a0"] + da)
            if m.get("ev_d") is not None and a.get("ev_non") is not None:
                gs = _evspec(m["ev_d"], False)
                if gs is not None:
                    sp["spec"] = (np.asarray(sp["spec"]) + damp * np.clip(np.asarray(a["ev_non"]) - gs, -10, 10)).tolist()
            b["splat"] = sp
        q["bub"] = b
    if q.get("drop"):
        dd = dict(q["drop"])
        pr = dict(dd["proc"])
        p0 = a["drop"]["proc"] if a.get("drop") else pr
        if pr["type"] == "renewal":
            t0 = float(p0.get("period", pr["period"]))
            pr["period"] = float(np.clip(pr["period"] / fr, max(0.02, t0 * PERIOD_SPAN[0]), t0 * PERIOD_SPAN[1]))
        else:
            r0 = float(p0.get("rate", pr["rate"]))
            pr["rate"] = float(np.clip(pr["rate"] * fr, r0 / PERIOD_SPAN[1], min(200.0, r0 / PERIOD_SPAN[0])))
        dd["proc"] = pr
        dd["lev"] = [float(dd["lev"][0] + da), float(dd["lev"][1])]
        if m.get("ev_d") is not None and a.get("ev_non") is not None:
            gs = _evspec(m["ev_d"], False)
            if gs is not None:
                tk = dict(dd["tick"])
                tk["spec"] = (np.asarray(tk["spec"]) + damp * np.clip(np.asarray(a["ev_non"]) - gs, -10, 10)).tolist()
                dd["tick"] = tk
        q["drop"] = dd
    if kind == "shaped":
        sh = dict(q["shape"])
        dl = np.clip(np.asarray(a["shape"]["lv"]) - np.asarray(m["shape"]["lv"]), -12.0, 12.0)
        sh["lv"] = np.clip(np.asarray(sh["lv"]) + damp * dl, -80.0, 30.0).tolist()
        db = np.clip(np.asarray(a["shape"]["br"]) - np.asarray(m["shape"]["br"]), -10.0, 10.0)
        sh["br"] = np.clip(np.asarray(sh["br"]) + damp * db, -40.0, 20.0).tolist()
        q["shape"] = sh
        if q.get("vessel") and a.get("vessel"):
            # the measured excess of a ridge is less than the column's peak gain: close the loop on it
            vs = dict(q["vessel"])
            mv = m.get("vessel")
            dg = float(a["vessel"]["g"]) - float(mv["g"]) if mv else 3.0
            vs["g"] = float(np.clip(float(vs["g"]) + damp * np.clip(dg, -6.0, 6.0), 0.0, 24.0))
            q["vessel"] = vs
    return q


def calibrate_proto(q: dict, a: dict, kind: str, iters: int = 6, seed: int = 0, max_n: int = 12 * SR,
                    family: dict | None = None) -> tuple[dict, list]:
    """Closed loop on one prototype against its own recording `a`."""
    a_m = a  # measured on the recording's whole unit; the render is at most `max_n` long
    n = int(min(a["dur"] * SR, max_n))
    best, best_l, hist = q, np.inf, []
    p = dict(family or {})
    for it in range(iters + 1):
        p1 = {**p, "kind": kind, "protos": [q], "var": {}}
        y = render_like(p1, n, seed + 31 * it, proto=0)
        m = measure(y, a_m, kind)
        lo = loss(a_m, m, kind)
        hist.append(round(lo, 3))
        if lo < best_l:
            best, best_l = q, lo
        if it == iters:
            break
        q = _step(q, a_m, m, kind)
    return best, hist


def dynamics(q: dict, k: float) -> dict:
    """Prototype `q` with its dynamics scaled by `k` (at most 1): the depth of the bed's slow
    and fast modulation, and the upper level spread of its events (the bubbles', the splats',
    the drops' and their bubbles'; not under `SPREAD_MIN`, never raised). The lower spreads
    (the quiet events) are left as fitted."""
    if k >= 1.0:
        return q

    def up(d: dict, key: str, dflt: float) -> dict:
        u = float(d.get(key, dflt))
        return {**d, key: float(min(u, max(SPREAD_MIN, k * u)))}

    q = dict(q)
    bd = dict(q["bed"])
    mo = dict(bd.get("mod") or {})
    for key in ("s", "f"):
        if key in mo:
            mo[key] = (np.asarray(mo[key], dtype=float) * k).tolist()
    bd["mod"] = mo
    q["bed"] = bd
    if q.get("bub"):
        b = up(q["bub"], "asu", float(q["bub"].get("asd", 3.0)))
        if b.get("splat"):
            b["splat"] = up(b["splat"], "asu", float(b["splat"].get("asd", 3.0)))
        q["bub"] = b
    if q.get("drop"):
        d = up(q["drop"], "lsu", float(q["drop"]["lev"][1]))
        if d.get("bub"):
            d["bub"] = up(d["bub"], "asu", float(d["bub"].get("asd", 3.0)))
        q["drop"] = d
    return q


def match_crest(p: dict, q: dict, a: dict, kind: str, seed: int = 0) -> tuple[dict, dict | None]:
    """Prototype `q` (its spreads attached), its dynamics (`dynamics`) scaled down until its
    default render peaks no further over its level (`crest_db`, the median of `CREST_SEEDS`
    renders as long as the recording, at most 12 s) than its cluster's real clips do
    (`a["crest"]`, their median), within `CREST_TOL`: the largest such scale, by bisection
    over [`CREST_K`, 1] on the same seeds. The analysed level spreads and modulation are read
    by a detector and an envelope that do not see how far the loudest moment of a recording
    stands out; the crest does, and it is what sets how loud a prototype can play before it
    peaks. If even `CREST_K` stays over the tolerance, that scale is kept only if it gains more
    than the tolerance. Returns `q` as scaled and what was measured (None: no real crest)."""
    real = float(a.get("crest", np.nan))
    if not np.isfinite(real):
        return q, None
    n = int(min(float(a["dur"]) * SR, 12 * SR))
    fam = {**p, "kind": kind, "var": {}}

    def cr(k: float) -> float:
        p1 = {**fam, "protos": [dynamics(q, k)]}
        return round(float(np.median([crest_db(render_like(p1, n, seed + 17 * s, proto=0)) for s in range(CREST_SEEDS)])), 2)

    tgt = real + CREST_TOL
    c1 = cr(1.0)
    info = {"real": round(real, 2), "crest": c1, "k": 1.0, "was": c1}
    if c1 <= tgt:
        return q, info
    c0 = cr(CREST_K)
    if c0 > tgt:
        if c0 < c1 - CREST_TOL:
            return dynamics(q, CREST_K), {**info, "crest": c0, "k": CREST_K}
        return q, info
    lo, hi, clo = CREST_K, 1.0, c0
    for _ in range(CREST_STEPS):
        mid = 0.5 * (lo + hi)
        c = cr(mid)
        if c <= tgt:
            lo, clo = mid, c
        else:
            hi = mid
    return dynamics(q, lo), {**info, "crest": clo, "k": round(lo, 4)}


def calibrate(p: dict, an: list[dict], log=None) -> dict:
    """Calibrate every prototype of `p` against the recording it is the medoid of (its
    statistics: the medians of its cluster, `cluster_target`; no spread drawn); give each its
    own spread (`spreads`); scale its dynamics to its cluster's crest (`match_crest`); set the
    gain. Logs, per prototype, its cluster's median level as recorded against the family's."""
    kind = p["kind"]
    protos, cal, crests = [], [], []
    asg = p.get("_asg")
    pv = p.get("_pvar")
    raw = [float(x["raw_db"]) for x in an if x is not None and np.isfinite(float(x.get("raw_db", np.nan)))]
    raw_med = float(np.median(raw)) if raw else float("nan")
    for j, i in enumerate(p["_med"]):
        members = [k for k, c in enumerate(asg) if c == j] if asg is not None else []
        a = cluster_target(an, i, members)
        q, hist = calibrate_proto(p["protos"][j], a, kind, seed=1000 + j, family=p)
        if pv is not None:
            q = {**q, "var": pv[j]}
        q, ci = match_crest(p, q, a, kind, seed=2000 + j)
        protos.append(q)
        cal.append(hist)
        crests.append(ci)
        if log:
            rd = float(a.get("raw_db", np.nan)) - raw_med
            log(f"  {p['family']} proto {j}: loss {hist[0]} -> {min(hist)} ({len(hist)} renders); crest {ci}; "
                f"cluster level as recorded {rd:+.1f} dB vs the family's ({len(members)} clips)")
    p = {**p, "protos": protos, "cal": [min(h) for h in cal], "cal_log": cal, "_crest": crests}
    return reach(set_gain(p), log=log)


def extremes(p: dict) -> list[dict]:
    """The corners of the controls the eval checks a preset over (how far the peak guard
    engages there; `liquids.LOUD` keeps the loudest about 6 dB over the default)."""
    c = set(p["controls"])
    g = [{"size": 4.0}, {"size": 0.25}, {"width": 1.0}, {"size": 4.0, "width": 1.0}, {"vary": 0.0}]
    if "rate" in c:
        g += [{"rate": 8.0}, {"rate": 8.0, "size": 4.0}, {"rate": 0.0}]
    if "flow" in c:
        g += [{"flow": 4.0}, {"flow": 4.0, "size": 4.0}, {"flow": 0.1}]
    if "heat" in c:
        g += [{"heat": 1.0}, {"heat": 0.0}, {"heat": 1.0, "size": 4.0}]
    if "vessel" in c:
        g += [{"vessel": 0.25, "fill": 0.0, "fill_to": 0.97}, {"vessel": 4.0}, {"fill": 0.9, "fill_to": 0.97}]
    return g


def active_rms(y: np.ndarray, top_db: float = 30.0) -> float:
    """RMS over the 50 ms frames within `top_db` of the loudest (both channels):
    the level of what sounds, not of the silence after a splash."""
    y = np.asarray(y, dtype=float)
    y = y[:, None] if y.ndim == 1 else y
    k = int(0.05 * SR)
    nf = len(y) // k
    if nf < 1:
        return float(np.sqrt(np.mean(y**2)))
    e = np.mean(y[: nf * k].reshape(nf, k, -1) ** 2, axis=(1, 2))
    act = e >= e.max() * 10.0 ** (-top_db / 10.0)
    return float(np.sqrt(np.mean(e[act])))


def crest_db(y: np.ndarray) -> float:
    """How far a sound peaks over its level (dB): its largest |sample| over its `active_rms`."""
    y = np.asarray(y, dtype=float)
    return float(20.0 * np.log10(max(float(np.abs(y).max()), 1e-12) / max(active_rms(y), 1e-12)))


class _Fixed:
    """A stand-in for the engine's draw of the spreads that always draws `z` (sd)."""

    def __init__(self, z):
        self.z = np.asarray(z, dtype=float)

    def standard_normal(self, k: int) -> np.ndarray:
        return self.z[:k].copy()


SPREAD_CORNERS = [2.0 * np.array(v, dtype=float) - 1.0 for v in np.ndindex(2, 2, 2, 2)]  # every spread at +-1 sd


def at_spread(p: dict, j: int, z) -> dict:
    """Preset `p` with only prototype `j`, its spreads drawn at `z` (sd; the engine clips them at
    +-2): `SPREAD_CORNERS` are the +-1 sd corners of what the `vary` draw gives."""
    q = L._pick(p, _Fixed(z), j, 1.0)
    return {**p, "protos": [q], "var": {}, "weights": [1.0]}


def proto_peak(p: dict, j: int, n: int, lens: tuple, spread: bool = True) -> float:
    """The largest raw peak (no guard) of prototype `j` of `p`: `PEAK_DRAWS` draws of its
    spreads at each length of `lens`, and (`spread`) every corner of its spreads at +-1 sd
    (`SPREAD_CORNERS`) at `n` and the shortest length."""
    m = 0.0
    for s in range(PEAK_DRAWS):
        for nn in lens:
            y = L.render(p, nn, SR, np.random.default_rng(100 + s), crng=np.random.default_rng(200 + s), proto=j, guard=False)
            m = max(m, float(np.abs(y).max()))
    q = p["protos"][j]
    if spread and (q.get("var", p.get("var")) or {}):
        for k, z in enumerate(SPREAD_CORNERS):
            pz = at_spread(p, j, z)
            for nn in (n, min(lens)):
                y = L.render(pz, nn, SR, np.random.default_rng(300 + k), crng=np.random.default_rng(400 + k), proto=0,
                             guard=False)
                m = max(m, float(np.abs(y).max()))
    return m


def set_gain(p: dict, seeds=(0, 1, 2)) -> dict:
    """The prototypes' trims (`g`, dB) and the output gain (1). A level is the active RMS
    (`active_rms`, dBFS) of the default render, its spreads drawn, over `seeds` at 6 s.
    Every prototype is brought to the family's target (`_target`: the level the family
    had before the control loudness law; without one, the median over the prototypes of
    the level each reaches with its default render peaking at `HEADROOM`), unless its raw
    peak (no guard) would then pass `PEAK_BOUND`; such a one stays under the target, as
    far as its peak says (no limiter). The peaks are taken over `PEAK_DRAWS` draws of its
    spreads at 12, 6, 2 and 1 s (a shaped family fits its whole event into the length
    asked, so a short one is denser; a longer render draws more events, so reaches
    further into their level spread) and at every corner of its spreads at +-1 sd
    (`SPREAD_CORNERS`). The corners of the controls are not bounded here: their loudness
    law (`liquids.LOUD`) keeps the loudest about 6 dB over the default, and the engine's
    peak guard scales a render that would pass its CEILING down as a whole. Writes the
    trims, `levels` and `peaks` per prototype, `level` (the power mean of the levels by
    the weights) and `target`."""
    protos = [{**q, "g": 0.0} for q in p["protos"]]
    p = {**p, "gain": 1.0, "protos": protos}
    rms, pk = [], []
    for j in range(len(protos)):
        r, m = _measure(p, j, seeds)
        rms.append(r)
        pk.append(m)
    t = p.get("_target")
    T = 10.0 ** (float(t) / 20.0) if t is not None else float(np.median([HEADROOM * r / m for r, m in zip(rms, pk)]))
    g = [min(T / r, PEAK_BOUND / m) for r, m in zip(rms, pk)]
    p["protos"] = [{**q, "g": round(float(20.0 * np.log10(gj)), 3)} for q, gj in zip(protos, g)]
    lev = [float(20.0 * np.log10(r * gj)) for r, gj in zip(rms, g)]
    w = np.asarray(p.get("weights") or [1.0] * len(lev), dtype=float)[: len(lev)]
    w = w / w.sum() if len(w) == len(lev) and w.sum() > 0 else np.full(len(lev), 1.0 / len(lev))
    p["levels"] = [round(v, 1) for v in lev]
    p["peaks"] = [round(m * gj, 3) for m, gj in zip(pk, g)]
    p["level"] = round(float(10.0 * np.log10(np.sum(w * 10.0 ** (np.asarray(lev) / 10.0)))), 1)
    p["target"] = round(float(20.0 * np.log10(T)), 1)
    p["_under"] = [j for j, v in enumerate(lev) if v < p["target"] - LEVEL_SPAN]  # bound by their peaks
    return p


def _measure(p: dict, j: int, seeds=(0, 1, 2)) -> tuple[float, float]:
    """Prototype `j` of `p` (its trim 0, the output gain 1): its level (the active RMS of its
    default render, its spreads drawn, over `seeds` at 6 s) and its largest raw peak (those
    renders and `proto_peak` at 12, 6, 2 and 1 s)."""
    n = int(6 * SR)
    lens = (int(12 * SR), n, int(2 * SR), int(1 * SR))
    e, m = [], 0.0
    for s in seeds:
        y = L.render(p, n, SR, np.random.default_rng(s), crng=np.random.default_rng(s + 1), proto=j, guard=False)
        e.append(active_rms(y) ** 2)
        m = max(m, float(np.abs(y).max()))
    return max(float(np.sqrt(np.mean(e))), 1e-12), max(m, proto_peak(p, j, n, lens), 1e-12)


def reach(p: dict, log=None) -> dict:
    """`p` as `set_gain` left it. If its level ends more than `LEVEL_TOL` under its target,
    each prototype its peak holds more than that under the target has its dynamics
    (`dynamics`) scaled further down: the largest scale, by bisection over [`CREST_K`, the
    scale `match_crest` left it], at which its peak lets it within `REACH_TOL` of the
    target. If even `CREST_K` does not, that scale is kept only if it gains more than
    `REACH_TOL`. The level is bought with depth of modulation and upper level spread, not
    with a guard or a limiter; the gains are then set again (`set_gain`). Writes `_reach`:
    per prototype None, or its level before, the scale it had (`from`), the scale it is
    given (`k`) and the level that reaches (`reach`)."""
    T = float(p["target"])
    info: list = [None] * len(p["protos"])
    if float(p["level"]) >= T - LEVEL_TOL:
        return {**p, "_reach": info}
    ks = [float((c or {}).get("k", 1.0)) for c in (p.get("_crest") or info)]
    protos = [{**q, "g": 0.0} for q in p["protos"]]
    base = {**p, "gain": 1.0}
    for j, q in enumerate(list(protos)):
        if float(p["levels"][j]) >= T - LEVEL_TOL or ks[j] <= CREST_K:
            continue

        def lev(k: float, j=j, q=q) -> float:
            pj = {**base, "protos": protos[:j] + [dynamics(q, k / ks[j])] + protos[j + 1:]}
            r, m = _measure(pj, j)
            return float(min(T, 20.0 * np.log10(r * PEAK_BOUND / m)))

        aim = T - REACH_TOL
        k, lk = CREST_K, lev(CREST_K)
        if lk >= aim:
            lo, hi = CREST_K, ks[j]
            for _ in range(CREST_STEPS):
                mid = 0.5 * (lo + hi)
                lm = lev(mid)
                if lm >= aim:
                    lo, lk = mid, lm
                else:
                    hi = mid
            k = lo
        elif lk <= float(p["levels"][j]) + REACH_TOL:
            continue
        protos[j] = dynamics(q, k / ks[j])
        info[j] = {"was": p["levels"][j], "from": ks[j], "k": round(k, 4), "reach": round(lk, 1)}
    if not any(info):
        return {**p, "_reach": info}
    out = set_gain({**p, "protos": protos})
    if log:
        log(f"  {p['family']} reach: level {p['level']} -> {out['level']} (target {out['target']}); {info}")
    return {**out, "_reach": info}


def finish(p: dict) -> dict:
    """The preset as written: no fit-time keys."""
    return {k: v for k, v in p.items() if not k.startswith("_") and k not in ("cal_log",)}
