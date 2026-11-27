"""Fit the granular engine (`orb.render.engines.granular`) from open recordings.

Per clip (`analyse`): the grains (`microevents.detect`, the detector the proof
uses too), each grain's spectrum on the engine's 24 bands as the excess over
the bed at that instant, its decay, attack, tonality, frequency and chirp;
the point process of the onsets (gamma renewal or Hawkes, by maximum
likelihood, plus the slow log-normal rate modulation that the counts show
beyond what the Hawkes clustering explains); the bed (the recording with its
grains clipped out: every STFT bin held under twice its running median) and
the grain-to-bed energy ratio. Footsteps (`analyse_steps`) add the steps: the
pace, and a heel + toe contact envelope fitted on the median step. Strokes
(`analyse_gesture`: tearing, zippers, velcro) add the profiles of grain rate
and level over the stroke.

Per family (`assemble`): k-means atoms on the pooled grains, the residual
level law (quantiles + generalised Pareto tail), the median process, the
bed texture of the most typical clip (`texture.fit_texture`, noise layer
only), then `calibrate`: render, detect with the recordings' own thresholds,
and correct rate, level spread, clustering and the grain / bed balance until
the event statistics match. scipy is used here only; the render path is numpy.
"""

from __future__ import annotations

import numpy as np
from scipy import optimize, signal, stats
from scipy.cluster.vq import kmeans2

from ..render.engines import granular as G
from . import SR, microevents, segment
from .texture import fit_texture

REF = 0.1  # every clip is measured at this RMS
HOP = 256
NFFT = 1024
CLIP_MED = 2.0  # a bin above twice its running median is a grain's
BETA_MIN = 5.0  # 1/s: a Hawkes cluster lasts at most ~0.2 s; slower swings are the rate modulation
HEADROOM = 0.4  # the default render peaks at most here: +8 dB left for the controls, no limiter
PEAK_BOUND = 0.7  # a render at the loudest corner of the controls peaks at most here (margin for other seeds)
GRAIN_SHARE = 0.85  # the loudest single grain may take this share of `PEAK_BOUND` (the rest: the bed under it)
# The bed is calibrated this much under the recordings' median bed-to-grain ratio: a bed
# louder than the real one is heard as hiss (noise is a release blocker), a slightly quieter one is not.
BED_MARGIN_DB = 2.0
# with no bed, render events this far under the recording's 10 % level are
# not counted (`measure`): a recording's floor hides them
FLOOR_DB = 10.0
# the top cut (`cal["top"]`): dB off the loudest grain level per dB of crest
# error, and the least the top stays above the median grain
TOP_STEP = 0.6
TOP_KEEP_DB = 6.0
# the crest error's weight in the calibration loss (dB per unit); it was 20,
# light enough that every family kept renders 5-11 dB peakier than the recordings
CREST_PER = 10.0
# The bed alone may show at most this share of the recordings' detected event rate: the
# events are the grains' (calibrated), the bed only breathes (frying's bed made 90 / s by itself).
BED_EVENTS = 0.1
BED_DEPTHS = (1.0, 0.7, 0.5, 0.35, 0.25, 0.15, 0.08, 0.0)
# a calibration iterate worse than the best by this much restarts from the best
BACKTRACK = 0.15
COUPLE = 0.5  # steps: a grain's level follows its step's envelope by this share (dB per dB)
BED_CAP_MIN = 0.02  # a bed the cap must lower below this gain is dropped


def norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    r = float(np.sqrt(np.mean(x * x)))
    return x * (REF / r) if r > 0 else x


def active(x: np.ndarray, sr: int = SR, top_db: float = 40.0, max_dur: float = 20.0, min_dur: float = 0.3):
    """The part of a clip between its first and last 50 ms frame within
    `top_db` of the loudest, at most `max_dur` s (from the middle)."""
    k = int(0.05 * sr)
    nf = len(x) // k
    if nf < 2:
        return None
    e = 10 * np.log10(np.mean(x[: nf * k].reshape(nf, k) ** 2, axis=1) + 1e-20)
    on = np.nonzero(e > e.max() - top_db)[0]
    s, t = on[0] * k, (on[-1] + 1) * k
    y = x[s:t]
    if len(y) < min_dur * sr:
        return None
    n = min(len(y), int(max_dur * sr))
    o = (len(y) - n) // 2
    return y[o : o + n]


def band_matrix(nfft: int, sr: int) -> np.ndarray:
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    M = np.zeros((G.NB, len(f)))
    for i in range(G.NB):
        M[i] = (f >= G.EDGES[i]) & (f < G.EDGES[i + 1])
    # bands narrower than a bin borrow the nearest bin
    for i in range(G.NB):
        if not M[i].any():
            M[i, int(np.argmin(np.abs(f - G.FC[i])))] = 1.0
    return M


def split_ratio(x: np.ndarray, sr: int = SR, bed: np.ndarray | None = None) -> float:
    """Bed-to-grain energy ratio in dB by the median clipping of `bed_split`:
    the same measure on a recording and on a render, clipped to +-40 dB."""
    bed = bed_split(x, sr) if bed is None else bed
    eb, eg = float(np.sum(bed**2)), float(np.sum((x - bed) ** 2))
    return float(np.clip(10 * np.log10(max(eb, 1e-20) / max(eg, 1e-20)), -40.0, 40.0))


def bed_split(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """The recording with its grains clipped out: every STFT bin held under
    `CLIP_MED` times its running median over 0.5 s."""
    f, t, X = signal.stft(x, sr, nperseg=NFFT, noverlap=NFFT - HOP, boundary="even")
    M = np.abs(X)
    blk = max(1, int(0.25 * sr / HOP))
    nb = max(1, M.shape[1] // blk)
    meds = np.stack([np.median(M[:, i * blk : (i + 1) * blk if i < nb - 1 else M.shape[1]], axis=1) for i in range(nb)], 1)
    # two blocks either side: a 0.5 s running median, interpolated
    if nb >= 3:
        meds = np.median(np.stack([np.roll(meds, -1, 1), meds, np.roll(meds, 1, 1)]), axis=0)
    centres = (np.arange(nb) + 0.5) * blk
    fr = np.arange(M.shape[1])
    med = np.stack([np.interp(fr, centres, row) for row in meds]) if nb > 1 else np.repeat(meds, M.shape[1], 1)
    lim = CLIP_MED * med
    R = X * np.minimum(1.0, lim / np.maximum(M, 1e-20))
    _, y = signal.istft(R, sr, nperseg=NFFT, noverlap=NFFT - HOP, boundary=True)
    y = np.r_[y, np.zeros(max(0, len(x) - len(y)))][: len(x)]
    return y


# -- grains ---------------------------------------------------------------------------------

RING_NFFT = 4096
MODE_PROM_DB = 15.0  # a ring peak stands this far over the ring's own spectral median
MODE_OVER_PRE_DB = 10.0  # ... and over the same bin before the onset (no steady tone of the room)


def _modes(x: np.ndarray, on: int, win: int, sr: int = SR) -> np.ndarray:
    """The ringing modes of a grain: (`G.NMODES`, 3) rows of frequency (Hz),
    energy in the ring window (`G.RING` s after the onset) in dB re the
    energy of the burst (its first `win` samples), and t60 (s, from the drop
    between the two halves of the ring window); NaN rows where there is none.
    A mode is a spectral peak `MODE_PROM_DB` over the ring's spectral median
    and `MODE_OVER_PRE_DB` over the same bins before the onset."""
    out = np.full((G.NMODES, 3), np.nan)
    r0, rl = on + int(G.RING[0] * sr), int((G.RING[1] - G.RING[0]) * sr)
    if on - rl < 0 or r0 + rl > len(x):
        return out
    hw = np.hanning(rl)
    P = np.abs(np.fft.rfft(x[r0 : r0 + rl] * hw, RING_NFFT)) ** 2
    Pp = np.abs(np.fft.rfft(x[on - rl : on] * hw, RING_NFFT)) ** 2
    L = 10 * np.log10(P + 1e-30)
    base = signal.medfilt(L, 61)
    fq = np.fft.rfftfreq(RING_NFFT, 1.0 / sr)
    pk, pr = signal.find_peaks(L - base, height=MODE_PROM_DB, distance=6)
    pk = pk[(fq[pk] > 150.0) & (fq[pk] < 0.45 * sr)]
    if not len(pk):
        return out
    Pps = np.convolve(Pp, np.ones(5), mode="same")
    Ps = np.convolve(P, np.ones(5), mode="same")
    pk = pk[10 * np.log10(Ps[pk] / np.maximum(Pps[pk], 1e-30)) > MODE_OVER_PRE_DB]
    pk = pk[np.argsort(-Ps[pk])][: G.NMODES]
    eb = float(np.sum(x[on : on + win] ** 2))
    if eb <= 0:
        return out
    h = rl // 2
    hh = np.hanning(h)
    Q1 = np.convolve(np.abs(np.fft.rfft(x[r0 : r0 + h] * hh, RING_NFFT)) ** 2, np.ones(5), mode="same")
    Q2 = np.convolve(np.abs(np.fft.rfft(x[r0 + h : r0 + 2 * h] * hh, RING_NFFT)) ** 2, np.ones(5), mode="same")
    for i, j in enumerate(sorted(pk, key=lambda j: -Ps[j])):
        em = 2.0 * Ps[j] / RING_NFFT / float(np.mean(hw**2))  # the mode's energy over the window (Parseval)
        drop = 10 * np.log10(max(Q1[j], 1e-30) / max(Q2[j], 1e-30))
        out[i] = (fq[j], 10 * np.log10(em / eb), float(np.clip(60.0 * (h / sr) / max(drop, 0.3), 0.01, G.MODE_T60_MAX)))
    return out


def grain_features(x: np.ndarray, bed: np.ndarray, det: dict, sr: int = SR, cap: int = 500,
                   rng: np.random.Generator | None = None) -> dict:
    """Spectrum (dB re its max, 24 bands), t60, attack, tonality, frequency,
    chirp and level of the detected grains (at most `cap`, drawn at random)."""
    rng = rng or np.random.default_rng(0)
    t, a, t60 = det["t"], det["a"], det["t60"]
    idx = np.arange(len(t))
    if len(idx) > cap:
        idx = np.sort(rng.choice(len(idx), cap, replace=False))
    pre, win = int(0.0005 * sr), int(0.0065 * sr)
    nf = 1024
    B = band_matrix(nf, sr)
    fq = np.fft.rfftfreq(nf, 1.0 / sr)
    w = np.r_[np.hanning(2 * pre)[:pre], np.hanning(2 * (win - pre))[win - pre :]]
    hw = np.hanning(win)
    GM = G.group_masks(fq)  # (groups, bins): the engine's decay groups
    out = {k: [] for k in ("spec", "t60", "att", "ton", "f", "chirp", "a", "t", "t60b", "modes")}
    for i in idx:
        s = int(t[i] * sr) - pre
        if s < 0 or s + 2 * win >= len(x):
            continue
        seg, bs = x[s : s + win] * w, bed[s : s + win] * w
        P = np.abs(np.fft.rfft(seg, nf)) ** 2
        Pb = np.abs(np.fft.rfft(bs, nf)) ** 2
        ex = np.maximum(P - Pb, 1e-4 * P + 1e-20)
        band = B @ ex / np.maximum(B.sum(axis=1), 1)
        sp = 10 * np.log10(band + 1e-20)
        sp = np.maximum(sp - sp.max(), -50.0)
        # tonality: the strongest bin over the median within an octave
        L = 10 * np.log10(ex + 1e-20)
        live = (fq > 60) & (fq < 0.45 * sr)
        j = int(np.argmax(np.where(live, L, -np.inf)))
        nb = (fq > fq[j] / 2) & (fq < fq[j] * 2)
        prom = float(L[j] - np.median(L[nb])) if nb.sum() > 4 else 0.0
        ton = float(np.clip((prom - 14.0) / 18.0, 0.0, 0.9))
        ch = 0.0
        if ton > 0.2:
            seg2 = (x[s + win : s + 2 * win] - bed[s + win : s + 2 * win]) * w
            P2 = np.abs(np.fft.rfft(seg2, nf)) ** 2
            band2 = (fq > fq[j] / 1.5) & (fq < fq[j] * 1.5)
            j2 = int(np.nonzero(band2)[0][np.argmax(P2[band2])])
            ch = float(np.clip(np.log2(max(fq[j2], 1.0) / max(fq[j], 1.0)) / (win / sr), -80.0, 80.0))
        # attack: 10 % to peak of the 0.25 ms energy envelope
        e = np.convolve(x[max(0, s - pre) : s + 3 * pre + 48] ** 2, np.ones(12) / 12, mode="same")
        pk = int(np.argmax(e))
        lo = np.nonzero(e[:pk] < 0.1 * e[pk])[0]
        rise = (pk - lo[-1]) / sr if len(lo) else pre / sr
        # decay by band group: the excess energy in a second window of the same length
        sp_ = lambda v: np.abs(np.fft.rfft(v * hw, nf)) ** 2  # noqa: E731
        e1 = GM @ np.maximum(sp_(x[s : s + win]) - sp_(bed[s : s + win]), 0.0)
        e2 = GM @ np.maximum(sp_(x[s + win : s + 2 * win]) - sp_(bed[s + win : s + 2 * win]), 0.0)
        live_g = e1 > 0.01 * max(float(e1.sum()), 1e-30)
        tb = np.full(len(GM), np.nan)
        if live_g.sum() >= 2:
            drop = 10 * np.log10(np.maximum(e1, 1e-30) / np.maximum(e2, 1e-30))
            lt = np.log(60.0 * (win / sr) / np.clip(drop, 0.5, 60.0))
            wg = np.where(live_g, e1, 0.0) / e1[live_g].sum()
            tb[live_g] = np.exp(lt[live_g] - float(np.sum(wg[live_g] * lt[live_g])))
        out["t60b"].append(tb)
        out["modes"].append(_modes(x, s + pre, win, sr))
        out["spec"].append(sp)
        out["t60"].append(float(t60[i]) if np.isfinite(t60[i]) else np.nan)
        out["att"].append(max(rise / 2.3, 5e-5))
        out["ton"].append(ton)
        out["f"].append(float(fq[j]))
        out["chirp"].append(ch)
        out["a"].append(float(a[i]))
        out["t"].append(float(t[i]))
    return {k: np.asarray(v) for k, v in out.items()}


# -- point processes ------------------------------------------------------------------------


def hawkes_nll(theta, t: np.ndarray, T: float) -> float:
    mu, n, beta = np.exp(theta[0]), 1.0 / (1.0 + np.exp(-theta[1])) * 0.95, BETA_MIN + np.exp(theta[2])
    A, ll, prev = 0.0, 0.0, None
    for ti in t:
        if prev is not None:
            A = np.exp(-beta * (ti - prev)) * (1.0 + A)
        ll += np.log(mu + n * beta * A)
        prev = ti
    ll -= mu * T + n * float(np.sum(1.0 - np.exp(-beta * (T - t))))
    return -ll


def fit_hawkes(t: np.ndarray, T: float, max_n: int = 3000) -> dict:
    """Maximum-likelihood Hawkes process (exponential kernel): mu (immigrant
    rate), n (branching ratio), beta (1 / s)."""
    t = np.asarray(t, dtype=float)
    if len(t) > max_n:
        T = float(t[max_n - 1]) + 1e-3
        t = t[:max_n]
    lam = len(t) / max(T, 1e-6)
    best = None
    for n0, b0 in ((0.2, 50.0), (0.5, 10.0), (0.7, 200.0)):
        x0 = np.array([np.log(lam * (1 - n0)), np.log(n0 / 0.95 / (1 - n0 / 0.95)), np.log(b0 - BETA_MIN)])
        r = optimize.minimize(hawkes_nll, x0, args=(t, T), method="Nelder-Mead",
                              options={"maxiter": 400, "xatol": 1e-3, "fatol": 1e-3})
        if best is None or r.fun < best.fun:
            best = r
    mu, n, beta = np.exp(best.x[0]), 0.95 / (1.0 + np.exp(-best.x[1])), BETA_MIN + np.exp(best.x[2])
    ll0 = len(t) * np.log(lam) - len(t)  # Poisson
    return {"mu": float(mu), "n": float(n), "beta": float(np.clip(beta, 0.5, 2000.0)), "rate": float(lam),
            "gain_ll": float(-best.fun - ll0)}


def slow_modulation(t: np.ndarray, dur: float, n: float, W: float = 0.5) -> tuple[float, float]:
    """(sd, tau): the log-normal rate modulation that the counts in `W` s
    windows show beyond Poisson clustering with branching ratio `n`, and its
    correlation time."""
    nb = int(dur / W)
    if nb < 4 or len(t) < 8:
        return 0.0, 1.0
    c = np.histogram(t, bins=nb, range=(0.0, nb * W))[0].astype(float)
    m, v = c.mean(), c.var()
    ex = v - m / max(1.0 - n, 0.05) ** 2
    s2 = np.log1p(max(ex, 0.0) / max(m * m, 1e-9))
    sd = float(np.sqrt(s2))
    cc = c - m
    ac = np.correlate(cc, cc, mode="full")[nb - 1 :]
    tau = W
    if ac[0] > 0 and sd > 0.05:
        r = ac / ac[0]
        below = np.nonzero(r < np.exp(-1.0))[0]
        tau = float(below[0]) * W if len(below) else nb * W / 2
    return float(np.clip(sd, 0.0, 2.0)), float(np.clip(tau, W, 30.0))


def fit_process(t: np.ndarray, dur: float, cv_regular: float = 0.85) -> dict:
    t = np.sort(np.asarray(t, dtype=float))
    if len(t) < 8:
        return {"type": "hawkes", "rate": len(t) / max(dur, 1e-6), "n": 0.0, "beta": 50.0, "mod": [0.0, 1.0], "cv": 1.0}
    ioi = np.diff(t)
    cv = float(np.std(ioi) / max(np.mean(ioi), 1e-9))
    lam = len(t) / dur
    lam = lam / max(1.0 - lam * microevents.DEAD, 0.1)
    if cv < cv_regular:
        sd, tau = slow_modulation(t, dur, 0.0)
        return {"type": "renewal", "rate": lam, "cv": cv, "n": 0.0, "beta": 50.0, "mod": [sd, tau]}
    h = fit_hawkes(t, dur)
    sd, tau = slow_modulation(t, dur, h["n"])
    return {"type": "hawkes", "rate": lam, "n": h["n"], "beta": h["beta"], "mod": [sd, tau], "cv": cv}


# -- clips ----------------------------------------------------------------------------------


def analyse(x: np.ndarray, sr: int = SR, seed: int = 0) -> dict | None:
    """Grains, process, bed and summary of one sustained / stream clip."""
    x = norm(x)
    if len(x) < 0.3 * sr:
        return None
    det = microevents.detect(x, sr)
    sm = microevents.summary(det)
    if sm["n"] < 8:
        return None
    bed = bed_split(x, sr)
    eg = float(np.sum((x - bed) ** 2))
    eb = float(np.sum(bed**2))
    gf = grain_features(x, bed, det, sr, rng=np.random.default_rng(seed))
    return {"kind": "bed", "dur": len(x) / sr, "det_thr": det["thr"].tolist(), "sm": sm, "grains": gf,
            "proc": fit_process(det["t"], len(x) / sr), "b2g_db": 10 * np.log10(max(eb, 1e-20) / max(eg, 1e-20)),
            "bed_rms": float(np.sqrt(eb / len(x))),
            "crest": 20 * np.log10(np.abs(x).max() / REF), "split": split_ratio(x, sr, bed), "bed": bed, "x": x}


def _min_gap(on: np.ndarray, gap: int) -> np.ndarray:
    out = []
    for s in on:
        if not out or s - out[-1] >= gap:
            out.append(int(s))
    return np.asarray(out, dtype=int)


def step_model(t, ah, ath, dh, at, dt, att, dtt):
    st = {"heel": (ah, ath, dh), "toe": (at, dt, att, dtt)}
    return G.step_env(st, t)


def fit_step_env(E: np.ndarray, fs: float) -> tuple[list, list, float]:
    """Heel + toe contact envelopes on the median step energy envelope `E`
    (peak 1, sampled at `fs`, t = 0 at the onset)."""
    t = np.arange(len(E)) / fs
    p0 = [1.0, 0.003, 0.04, 0.5, 0.1, 0.01, 0.06]
    lo = [0.0, 2e-4, 0.005, 0.0, 0.03, 2e-4, 0.005]
    hi = [3.0, 0.05, 0.6, 3.0, 0.4, 0.08, 0.6]
    best = None
    for dt0 in (0.06, 0.12, 0.2):
        p0[4] = dt0
        try:
            r = optimize.least_squares(lambda p: step_model(t, *p) - E, p0, bounds=(lo, hi), max_nfev=600)
        except ValueError:
            continue
        if best is None or r.cost < best.cost:
            best = r
    p = best.x if best is not None else np.asarray(p0)
    ln = float(t[min(len(t) - 1, int(np.nonzero(E > 0.01)[0][-1]) + 1)]) if (E > 0.01).any() else 0.4
    return [float(p[0]), float(p[1]), float(p[2])], [float(p[3]), float(p[4]), float(p[5]), float(p[6])], ln


def analyse_steps(x: np.ndarray, sr: int = SR, seed: int = 0) -> dict | None:
    """Steps, their envelope, the grains inside them and the body under them."""
    x = norm(x)
    on = segment.onsets(x, sr)
    on = _min_gap(np.asarray(on, dtype=int), int(0.25 * sr))
    if len(on) < 3:
        return None
    det = microevents.detect(x, sr)
    sm = microevents.summary(det)
    if sm["n"] < 8:
        return None
    fs = 1000.0
    k = int(sr / fs)
    nfr = len(x) // k
    e = np.mean(x[: nfr * k].reshape(nfr, k) ** 2, axis=1)
    e = np.convolve(e, np.ones(8) / 8, mode="same")
    pre, span = 20, 800
    rows, peaks = [], []
    for i, s in enumerate(on):
        f0 = s // k - pre
        stop = (on[i + 1] // k - 5) if i + 1 < len(on) else nfr
        if f0 < 0:
            continue
        seg = e[f0 : min(stop, f0 + span)]
        if len(seg) < 100:
            continue
        r = np.full(span, np.nan)
        r[: len(seg)] = seg
        pk = float(np.nanmax(r[: pre + 150]))
        if pk <= 0:
            continue
        rows.append(r / pk)
        peaks.append(10 * np.log10(pk))
    if len(rows) < 3:
        return None
    E = np.nanmedian(np.stack(rows), axis=0)
    E = np.nan_to_num(E[pre:], nan=0.0)
    E = E / max(E[:150].max(), 1e-12)
    heel, toe, ln = fit_step_env(E, fs)
    ioi = np.diff(on) / sr
    ioi = ioi[(ioi > 0.25) & (ioi < 2.0)]
    if len(ioi) < 2:
        return None
    bed = bed_split(x, sr)
    in_step = np.zeros(len(x), bool)
    L = int(min(ln, 0.8) * sr)
    for s in on:
        in_step[s : s + L] = True
    dt = det["t"]
    inside = in_step[np.minimum((dt * sr).astype(int), len(x) - 1)]
    # the grain levels within their step: the step's own level (its peak re the
    # clip's median step) and the envelope coupling are the engine's, taken out
    # here so that the level law is only the residual (they were counted twice)
    pk_on = np.array([10 * np.log10(max(float(np.max(e[s // k : s // k + 150])) if s // k < nfr else 0.0, 1e-20))
                      for s in on])
    own = np.clip(np.searchsorted(on / sr, dt, side="right") - 1, 0, len(on) - 1)
    rel_t = dt - on[own] / sr
    ee = np.interp(rel_t, np.arange(len(E)) / fs, E, right=0.0)
    a_rel = (det["a"] - (pk_on[own] - np.median(pk_on))
             - COUPLE * 10 * np.log10(np.maximum(ee / max(E.max(), 1e-12), 1e-3)))
    gf = grain_features(x, bed, {**det, "t": dt[inside], "a": a_rel[inside], "t60": det["t60"][inside]}, sr,
                        rng=np.random.default_rng(seed))
    # the body: what the median clipping leaves inside the steps, over the clip's background
    B = band_matrix(NFFT, sr)
    bs = bed[in_step]
    P = np.zeros(G.NB)
    if len(bs) > NFFT:
        f, Pw = signal.welch(bs, sr, nperseg=NFFT)
        P = B @ Pw
    quiet = bed[~in_step]
    Pq = np.zeros(G.NB)
    if len(quiet) > NFFT:
        f, Pw = signal.welch(quiet, sr, nperseg=NFFT)
        Pq = B @ Pw * (len(quiet) / max(len(bs), 1))  # the background, per step-sample
    Pb = np.maximum(P - (B @ np.ones(B.shape[1]) * 0 + Pq * (len(bs) / max(len(quiet), 1))), 1e-3 * P + 1e-30)
    body_db = 10 * np.log10(Pb + 1e-30)
    body_db = np.maximum(body_db - body_db.max(), -60.0)
    eg = float(np.sum(((x - bed) * in_step) ** 2))
    eb = float(np.sum(bs**2)) - float(np.sum(quiet**2)) * len(bs) / max(len(quiet), 1)
    return {"kind": "steps", "dur": len(x) / sr, "det_thr": det["thr"].tolist(), "sm": sm, "grains": gf,
            "heel": heel, "toe": toe, "len": float(min(ln, 0.8)), "ioi": [float(np.median(ioi)), float(np.std(ioi) / np.mean(ioi))],
            "grains_per_step": float(inside.sum()) / len(on), "steps": len(on), "sd_db": float(np.std(peaks)),
            "body_db": body_db, "b2g_db": 10 * np.log10(max(eb, 1e-20) / max(eg, 1e-20)),
            "body_rms": float(np.sqrt(max(eb, 0.0) / len(x))),
            "crest": 20 * np.log10(np.abs(x).max() / REF), "split": split_ratio(x, sr, bed), "x": x, "E": E}


def strokes(x: np.ndarray, sr: int = SR, over: float = 12.0, gap: float = 0.15, min_len: float = 0.15,
            max_len: float = 6.0) -> list[tuple[int, int]]:
    """(start, end) of the strokes (tears, zips, rips) of a clip: where the
    20 ms level stays `over` dB above the clip's floor (10th percentile) and
    within 40 dB of its loudest, gaps under `gap` s bridged."""
    h = int(0.01 * sr)
    nf = len(x) // h
    if nf < 10:
        return []
    e = np.mean(x[: nf * h].reshape(nf, h) ** 2, axis=1)
    e = 10 * np.log10(np.convolve(e, np.ones(2) / 2, mode="same") + 1e-20)
    on = e > max(np.percentile(e, 10) + over, e.max() - 40.0)
    # bridge short gaps
    idx = np.nonzero(on)[0]
    out = []
    if not len(idx):
        return out
    s = p = idx[0]
    for i in idx[1:]:
        if (i - p) * h > gap * sr:
            out.append((s, p + 1))
            s = i
        p = i
    out.append((s, p + 1))
    res = []
    for a, b in out:
        if (b - a) * h >= min_len * sr:
            res.append((a * h, min(len(x), min(b, a + int(max_len * sr / h)) * h)))
    return res


def analyse_gesture(x: np.ndarray, sr: int = SR, seed: int = 0, nbins: int = 8) -> dict | None:
    """Strokes laid end to end (`stroke_audio`), their grains, the rate and
    level profiles over a stroke and their durations."""
    xc, segs = stroke_audio(x, sr)
    if xc is None:
        return None
    x = norm(xc)
    det = microevents.detect(x, sr)
    sm = microevents.summary(det)
    if sm["n"] < 8:
        return None
    rows_r, rows_l, durs = [], [], []
    off = 0
    for s, e in segs:
        L = e - s
        d = L / sr
        tt = det["t"][(det["t"] >= off / sr) & (det["t"] < (off + L) / sr)] - off / sr
        if len(tt) >= 4:
            h = np.histogram(tt / d, bins=nbins, range=(0, 1))[0].astype(float)
            rows_r.append(h / max(h.mean(), 1e-9))
            q = np.array([np.mean(c**2) for c in np.array_split(x[off : off + L], nbins)])
            rows_l.append(10 * np.log10(q / max(q.mean(), 1e-20) + 1e-6))
        durs.append(d)
        off += L
    if not rows_r:
        return None
    proc = fit_process(det["t"], len(x) / sr)
    proc["mod"] = [0.0, 1.0]  # the stroke profile is the slow modulation
    bed = bed_split(x, sr)
    eg = float(np.sum((x - bed) ** 2))
    eb = float(np.sum(bed**2))
    gf = grain_features(x, bed, det, sr, rng=np.random.default_rng(seed))
    return {"kind": "gesture", "dur": len(x) / sr, "det_thr": det["thr"].tolist(), "sm": sm, "grains": gf, "proc": proc,
            "rate_prof": np.median(rows_r, axis=0), "lev_prof": np.median(rows_l, axis=0), "durs": durs,
            "b2g_db": 10 * np.log10(max(eb, 1e-20) / max(eg, 1e-20)), "bed_rms": float(np.sqrt(eb / len(x))),
            "crest": 20 * np.log10(np.abs(x).max() / REF), "split": split_ratio(x, sr, bed),
            "bed": bed, "x": x}


def stroke_audio(x: np.ndarray, sr: int = SR, max_dur: float = 20.0):
    """(the strokes of a clip laid end to end, their (start, end) in the
    clip), at most `max_dur` s; (None, []) when it has none."""
    x = norm(x)
    segs = strokes(x, sr)
    out, kept, tot = [], [], 0
    for s, e in segs:
        if tot + (e - s) > max_dur * sr:
            break
        out.append(x[s:e])
        kept.append((s, e))
        tot += e - s
    if tot < 0.3 * sr:
        return None, []
    return np.concatenate(out), kept


def render_strokes(p: dict, durs, sr: int, seed: int, channels: int = 1, **kw) -> np.ndarray:
    """Strokes of the given durations (s) laid end to end, as `stroke_audio`."""
    rng = np.random.default_rng(seed)
    parts = [G.render(p, max(int(d * sr), 64), sr, rng, channels=channels, **kw) for d in durs]
    return np.concatenate(parts, axis=0)


def render_like(p: dict, n: int, seed: int, durs=None, **kw) -> np.ndarray:
    """A mono render comparable with a recording unit of `n` samples: for
    strokes, strokes of the unit's durations (or the fitted median) end to end."""
    if p["kind"] == "gesture":
        if durs is None:
            med, sd = p["gest"]["dur"]
            r = np.random.default_rng(seed + 7)
            durs, tot = [], 0.0
            while tot < n / SR:
                d = float(np.clip(med * 10 ** (sd * r.standard_normal()), 0.15, 6.0))
                durs.append(d)
                tot += d
        y = render_strokes(p, durs, SR, seed, **kw)
        return np.r_[y, np.zeros(max(0, n - len(y)))][:n]
    return G.render(p, n, SR, np.random.default_rng(seed), channels=1, **kw)


# -- families -------------------------------------------------------------------------------


def atoms(gfs: list[dict], k: int = 6, seed: int = 0, per_clip: int = 200) -> tuple[list[dict], np.ndarray, float]:
    """k-means prototypes of the pooled grains -> (atoms with their level re
    the median grain, residual levels within the atoms in dB, the median
    grain level)."""
    rng = np.random.default_rng(seed)
    S, T6, TON, F, CH, A, ATT, TB, MO = [], [], [], [], [], [], [], [], []
    for g in gfs:
        m = len(g["a"])
        if m == 0:
            continue
        sel = rng.choice(m, min(m, per_clip), replace=False) if m > per_clip else np.arange(m)
        a = g["a"]  # the detector's level, in the units of the clip at RMS 0.1
        S.append(g["spec"][sel]), T6.append(g["t60"][sel]), TON.append(g["ton"][sel]), F.append(g["f"][sel])
        CH.append(g["chirp"][sel]), A.append(a[sel]), ATT.append(g["att"][sel])
        TB.append(g["t60b"][sel] if "t60b" in g else np.full((len(sel), len(G.T60_EDGES) + 1), np.nan))
        MO.append(g["modes"][sel] if "modes" in g else np.full((len(sel), G.NMODES, 3), np.nan))
    S, T6, TON, F, CH, A, ATT, TB, MO = (np.concatenate(v) for v in (S, T6, TON, F, CH, A, ATT, TB, MO))
    med_t60 = float(np.nanmedian(T6)) if np.isfinite(T6).any() else 0.01
    lt = np.log2(np.where(np.isfinite(T6), T6, med_t60) / med_t60)
    X = np.c_[np.maximum(S, -40.0) / 6.0, np.clip(lt, -3, 3), 3.0 * TON]
    k = int(max(1, min(k, len(X) // 40)))
    if k > 1:
        _, lab = kmeans2(X, k, seed=seed, minit="++", iter=30)
    else:
        lab = np.zeros(len(X), int)
    out, resid = [], np.zeros(len(A))
    for c in range(k):
        sel = lab == c
        if sel.sum() < 5:
            continue
        sp = np.median(S[sel], axis=0)
        t6 = T6[sel][np.isfinite(T6[sel])]
        t6m = float(np.median(t6)) if len(t6) >= 3 else med_t60
        t6s = float(np.std(np.log10(t6))) if len(t6) >= 3 else 0.15
        ton = float(np.median(TON[sel]))
        fv = F[sel][TON[sel] > 0.1] if (TON[sel] > 0.1).sum() >= 3 else F[sel]
        db = float(np.median(A[sel]))
        resid[sel] = A[sel] - db
        out.append({"w": float(sel.mean()), "db": db, "spec": sp - sp.max(), "sd": float(np.clip(np.median(np.std(S[sel], axis=0)), 0, 8)),
                    "t60": [float(np.clip(t6m, 0.002, 1.0)), float(np.clip(t6s, 0.02, 0.5))],
                    "att": float(np.median(ATT[sel])), "ton": ton,
                    "f": [float(np.median(fv)), float(np.clip(np.std(np.log2(np.maximum(fv, 20.0))), 0.05, 1.5))],
                    "chirp": float(np.median(CH[sel])) if ton > 0.2 else 0.0})
        tb = TB[sel]
        if np.isfinite(tb).sum(axis=0).min() >= 5:
            r = np.exp(np.nanmedian(np.log(tb), axis=0))
            out[-1]["t60b"] = [float(v) for v in np.clip(r, 1.0 / G.T60B_MAX, G.T60B_MAX)]
        md = mode_law(MO[sel])
        if md:
            out[-1]["modes"] = md
    keep =np.isin(lab, [c for c in range(k) if (lab == c).sum() >= 5])
    M = float(np.median(A[keep]))
    for a in out:
        a["db"] -= M
    return out, resid[keep], M


MODE_MIN_SHARE = 0.15  # a ranked mode enters an atom when at least this share of its grains ring with it


def mode_law(mo: np.ndarray) -> list:
    """The ringing modes of an atom from its grains' `_modes` rows (grains x
    rank x (f, dB re burst, t60)): per rank, [share of the grains that have
    it, median frequency, sd of log2 frequency, median dB, median t60]."""
    out = []
    for r in range(mo.shape[1] if mo.ndim == 3 else 0):
        ok = np.isfinite(mo[:, r, 0])
        if ok.mean() < MODE_MIN_SHARE or ok.sum() < 5:
            break
        f, d, t6 = mo[ok, r, 0], mo[ok, r, 1], mo[ok, r, 2]
        out.append([float(ok.mean()), float(np.exp(np.median(np.log(f)))),
                    float(np.clip(np.std(np.log2(f)), 0.02, 1.5)), float(np.clip(np.median(d), -40.0, 10.0)),
                    float(np.exp(np.median(np.log(t6))))])
    return out


def level_law(r: np.ndarray) -> dict:
    """Quantiles below `TAIL` and a generalised Pareto tail above, in dB re the median."""
    r = np.asarray(r, dtype=float)
    r = r - np.median(r)
    q = np.quantile(r, G.LP)
    ex = r[r > q[-1]] - q[-1]
    xi, sc = 0.0, max(float(np.mean(ex)) if len(ex) else 3.0, 0.3)
    if len(ex) >= 20:
        c, _, s = stats.genpareto.fit(ex, floc=0.0)
        xi, sc = float(np.clip(c, -0.5, 0.5)), float(max(s, 0.3))
    hi = min(float(np.quantile(r, 0.999)) + 1.0, float(q[-1]) + 3.0 * sc, 30.0)  # the loudest grain: a hard bound
    return {"q": q.tolist(), "lo": float(np.quantile(r, 0.002)), "hi": hi, "xi": xi, "sc": sc}


def _gmed(v) -> float:
    v = np.asarray([x for x in v if np.isfinite(x) and x > 0], dtype=float)
    return float(np.exp(np.median(np.log(v)))) if len(v) else 0.0


def assemble(name: str, kind: str, an: list[dict], cfg: dict, bed_of=None) -> dict:
    """The preset of a family from the analyses `an` of its clips (uncalibrated)."""
    ats, resid, a0 = atoms([a["grains"] for a in an], k=int(cfg.get("k", 6)), seed=0)
    if not cfg.get("modes"):
        # ringing modes only where the sound rings (cutlery, keys, bubbles): elsewhere the
        # peaks are combs of repeated clicks (zipper teeth), and AST heard the rings as music
        for a in ats:
            a.pop("modes", None)
    p: dict = {"kind": kind, "family": name, "ref": cfg.get("ref", name), "role": cfg.get("role"),
               "atoms": ats, "lev": {**level_law(resid), "a0": a0}, "width": float(cfg.get("width", 0.6)),
               "controls": ["density", "intensity", "size"] + (["wetness"] if cfg.get("wet") else [])
               + (["pace", "weight"] if kind == "steps" else []),
               "cal": {"rate": 1.0, "spread": 1.0, "grain": 0.0, "bed": 1.0, "body": 1.0, "top": 0.0}, "gain": 1.0,
               "bed": None,
               "bed_rms": float(np.median([a.get("bed_rms", a.get("body_rms", 0.0)) for a in an]))}
    if kind != "steps":
        pr = [a["proc"] for a in an]
        reg = np.mean([q["type"] == "renewal" for q in pr]) > 0.5
        p["proc"] = {"type": "renewal" if reg else "hawkes", "rate": _gmed([q["rate"] for q in pr]),
                     "cv": float(np.median([q["cv"] for q in pr])),
                     "n": float(np.median([q["n"] for q in pr if q["type"] == "hawkes"] or [0.0])),
                     "beta": _gmed([q["beta"] for q in pr if q["type"] == "hawkes"] or [50.0]),
                     "mod": [float(np.median([q["mod"][0] for q in pr])), _gmed([q["mod"][1] for q in pr])]}
    if kind == "gesture":
        p["gest"] = {"rate": np.median([a["rate_prof"] for a in an], axis=0).tolist(),
                     "lev": np.median([a["lev_prof"] for a in an], axis=0).tolist(),
                     "dur": [_gmed([d for a in an for d in a["durs"]]),
                             float(np.std(np.log10([d for a in an for d in a["durs"]])))]}
    if kind == "steps":
        p["steps"] = {"ioi": [float(np.median([a["ioi"][0] for a in an])), float(np.median([a["ioi"][1] for a in an]))],
                      "heel": np.median([a["heel"] for a in an], axis=0).tolist(),
                      "toe": np.median([a["toe"] for a in an], axis=0).tolist(),
                      "len": float(np.median([a["len"] for a in an])), "grains": float(np.median([a["grains_per_step"] for a in an])),
                      "sd_db": float(np.median([a["sd_db"] for a in an])), "couple": COUPLE, "first": 0.03,
                      "body": {"spec": np.median([a["body_db"] for a in an], axis=0).tolist(), "g": 1.0},
                      "b2g_db": float(np.median([a["b2g_db"] for a in an]))}
    p["b2g_db"] = float(np.median([a["b2g_db"] for a in an]))
    if cfg.get("bed") and kind != "steps":
        # the bed of the most typical clip: nearest the median grain-to-bed ratio
        j = int(np.argmin([abs(a["b2g_db"] - p["b2g_db"]) for a in an]))
        b = an[j]["bed"] if bed_of is None else bed_of(an[j])
        if len(b) > SR:
            try:
                tex, _ = fit_texture(norm(b[: 20 * SR]), SR, events=False, harmonic=False, select=False)
                p["bed"] = {"tex": tex, "g": 1.0}
            except (ValueError, IndexError, np.linalg.LinAlgError):
                p["bed"] = None
    return p


# -- closed loop ----------------------------------------------------------------------------


def _render(p: dict, n: int, seed: int, **kw) -> np.ndarray:
    return render_like(p, n, seed, **kw)


def _parts(p: dict, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(grains, bed or body) of one render, unscaled by `gain`."""
    q = {**p, "gain": 1.0}
    full = _render(q, n, seed)
    if p["kind"] == "steps":
        q2 = {**q, "steps": {**p["steps"], "body": None}}
        g = _render(q2, n, seed)
        return g, full - g
    g = _render(q, n, seed, bed=False)
    return g, full - g


def balance(p: dict, n: int, seeds=(0, 1, 2)) -> dict:
    """Set the bed (or step body) gain so that, at output gain 1, it has the
    RMS it has in the recordings (normalised to RMS 0.1)."""
    q = {**p, "gain": 1.0}
    e = [float(np.mean(_parts(q, n, s)[1] ** 2)) for s in seeds]
    Eb = float(np.mean(e))
    if Eb > 0 and p["bed_rms"] > 0:
        f = float(p["bed_rms"] / np.sqrt(Eb))
        if p["kind"] == "steps":
            p["steps"]["body"]["g"] = float(p["steps"]["body"]["g"]) * f
        elif p.get("bed"):
            p["bed"]["g"] = float(p["bed"]["g"]) * f
    return p


def extremes(p: dict) -> list[dict]:
    """The loudest corners of the control space of `p`."""
    top = {"density": G.RANGES["density"][1], "intensity": G.RANGES["intensity"][1], "size": G.RANGES["size"][1]}
    big = {"intensity": top["intensity"], "size": top["size"]}
    out = [top, big]
    if "wetness" in p.get("controls", ()):
        out += [{**top, "wetness": 1.0}, {**big, "wetness": 1.0}]
    if p["kind"] == "steps":
        out += [{**top, "pace": G.RANGES["pace"][1], "weight": G.RANGES["weight"][1]},
                {**big, "weight": G.RANGES["weight"][1]}]
    # full stereo width: a grain panned hard is up to +3 dB on one side
    return out + [{**c, "width": 1.0} for c in out]


def top_grain(p: dict, banks: int = 4) -> float:
    """The stereo peak (at output gain 1) of the loudest grain the level law
    allows, at a loudest corner of the controls: the top of the level law
    (`G.level_top`: the tail at one grain in a million, times the calibrated
    spread, at most `hi`; for steps the joint cap `G.step_top` with its
    step's level, + the weight term; for strokes + the top of the stroke's
    level profile), the loudest atom, panned hard,
    the largest kernel peak of `banks` kernel banks. Renders of a few seconds
    rarely draw that grain, a long one will: this bounds it for any length."""
    k = max(8, int(G.PEAK_MS * 1e-3 * SR))
    lev = p["lev"]
    spread = float(p.get("cal", {}).get("spread", 1.0))
    cut = float(p.get("cal", {}).get("top", 0.0))
    hi = G.level_top(lev, spread, cut)
    if p["kind"] == "steps":
        hi = G.step_top(lev, spread, float(p["steps"].get("sd_db", 2.0)), cut)
    if p["kind"] == "gesture":
        hi += max(0.0, float(np.max(p["gest"]["lev"])))
    adb = np.asarray([a.get("db", 0.0) for a in p["atoms"]], dtype=float)
    cal = p.get("cal", {})
    out = 0.0
    for c in extremes(p):
        if c.get("width") is None:
            continue  # the hard-panned corners are the loudest
        size, wet, weight = c.get("size", 1.0), c.get("wetness", 0.0), c.get("weight", 1.0)
        shift = -0.25 * np.log2(weight) if p["kind"] == "steps" else 0.0
        g_db = float(cal.get("grain", 0.0)) + 2.0 * np.log2(c.get("intensity", 1.0)) + 10.0 * np.log10(size)
        if p["kind"] == "steps":
            g_db += 2.0 * np.log2(weight)
        kp = np.zeros(len(p["atoms"]))
        for b in range(banks):
            bk = G.bank(p["atoms"], SR, np.random.default_rng(900 + b), size, wet, shift, 1.0)
            kp = np.maximum(kp, [max(float(np.abs(h).max()) for h in vs) for vs in bk])
        amp = 10.0 ** ((float(lev.get("a0", 0.0)) + hi + adb + g_db) / 20.0) * np.sqrt(k) * np.sqrt(2.0)
        out = max(out, float(np.max(amp * kp)))
    return out


def set_gain(p: dict, n: int, seeds=(0, 1, 2)) -> dict:
    """The output gain: RMS 0.1, or lower if the loudest of a few renders
    would peak above `HEADROOM`, or if a render at a loudest corner of the
    controls (`extremes`) would peak above `PEAK_BOUND`, or if the loudest grain
    the level law allows (`top_grain`) would peak above `GRAIN_SHARE` of it
    (the renders alone miss the rare top grain: rain_on_window peaked 1.37 on
    other seeds). Peaks stay bounded over the whole control range without a
    limiter; sparse, peaky families pay with a quieter default."""
    pk, rm, px = [], [], []
    q = {**p, "gain": 1.0}
    for s in seeds:
        y = _render(q, n, s)
        rm.append(np.sqrt(np.mean(y**2)))
        # peaks of the stereo render (a grain panned hard is up to +3 dB on one side)
        pk.append(float(np.abs(G.render(q, n, SR, np.random.default_rng(s))).max()))
        for kw in extremes(p) if s in seeds[:2] else ():
            px.append(float(np.abs(G.render(q, n, SR, np.random.default_rng(50 + s), **kw)).max()))
    gain = REF / max(float(np.mean(rm)), 1e-12)
    p["gain"] = float(min(gain, HEADROOM / max(max(pk), 1e-12), PEAK_BOUND / max(max(px), 1e-12),
                          GRAIN_SHARE * PEAK_BOUND / max(top_grain(p), 1e-12)))
    return p


def _target(an: list[dict], cap: int = 8) -> list[dict]:
    return [{"thr": np.asarray(a["det_thr"]), "sm": a["sm"], "crest": a["crest"], "dur": float(a["dur"])}
            for a in an[:cap]]


def crest_like(y: np.ndarray, dur: float) -> float:
    """Crest factor (dB) of `y` measured as on a recording of `dur` s: the
    median over pieces of that length (the peak of a longer signal is
    higher by chance alone)."""
    k = max(1, int(len(y) // max(int(dur * SR), 1)))
    out = []
    for s in np.array_split(y, k):
        r = float(np.sqrt(np.mean(s**2)))
        if r > 0:
            out.append(20.0 * np.log10(float(np.abs(s).max()) / r))
    return float(np.median(out)) if out else 0.0


def bed_depth(p: dict, targets: list[dict], n: int, seed: int = 7) -> dict:
    """The envelope depth of the bed texture (`core.level_curve`): the largest
    of `BED_DEPTHS` at which the bed alone, through the recordings' own
    detector thresholds, shows at most `BED_EVENTS` of their event rate."""
    if p.get("bed") is None or p["kind"] == "steps":
        return p
    want = BED_EVENTS * float(np.median([T["sm"]["rate"] for T in targets]))
    for d in BED_DEPTHS:
        p["bed"]["depth"] = d
        b = _parts(p, n, seed)[1]
        r = float(np.median([microevents.summary(microevents.detect(b, SR, T["thr"]))["rate"] for T in targets]))
        if r <= want:
            break
    return p


def measure(p: dict, targets: list[dict], split: float, n: int, seeds=(0, 1)) -> dict:
    """Medians over renders (at output gain 1: the recordings' units) and
    target thresholds of the log2 rate ratio, the level quantile errors, the
    level width error (a90 - a10), the CV error and the crest error (all
    target - render), the bed-to-grain ratio error (render - `split`, by the
    same median clipping as the recordings), the render's RMS, `events`, the
    distance of `microevents.distance`, and `loss`, what the calibration
    minimises: `events` + |split error| / 20 + |crest error| / `CREST_PER`. With no bed,
    render events more than `FLOOR_DB` under a recording's 10 % level are
    not counted."""
    rr, d10, d50, d90, dw, dcv, dcr, ev, rms, sp = [], [], [], [], [], [], [], [], [], []
    silent = p.get("bed") is None
    for s in seeds:
        y = _render({**p, "gain": 1.0}, n, 100 + s)
        rms.append(float(np.sqrt(np.mean(y**2))))
        sp.append(split_ratio(y, SR) - split)
        for T in targets:
            ts = T["sm"]
            # no bed: the render's floor is silence, where the beating of ring tails
            # passes the detector as events far under any the recordings' floor lets through
            fl = ts["aq"][0] - FLOOR_DB if silent and np.isfinite(ts["aq"][0]) else None
            sm = microevents.summary(microevents.detect(y, SR, T["thr"]), floor=fl)
            rr.append(np.log2(max(ts["rate"], 0.1) / max(sm["rate"], 0.1)))
            ev.append(microevents.distance(ts, sm)["total"])
            if sm["n"] >= 8 and ts["n"] >= 8:
                d10.append(ts["aq"][0] - sm["aq"][0]), d50.append(ts["aq"][1] - sm["aq"][1]), d90.append(ts["aq"][2] - sm["aq"][2])
                dw.append((ts["aq"][2] - ts["aq"][0]) - (sm["aq"][2] - sm["aq"][0]))
                dcv.append(ts["cv"] - sm["cv"])
            dcr.append(T["crest"] - crest_like(y, T["dur"]))
    f = lambda v: float(np.median(v)) if len(v) else 0.0  # noqa: E731
    m = {"rate": f(rr), "a10": f(d10), "a50": f(d50), "a90": f(d90), "w": f(dw), "cv": f(dcv), "crest": f(dcr),
         "split": f(sp), "rms": f(rms), "events": f(ev)}
    m["loss"] = m["events"] + abs(m["split"]) / 20.0 + abs(m["crest"]) / CREST_PER
    return m


def _loop(p: dict, T: list[dict], split: float, n: int, iters: int, eta: float, hist: list, log=None,
          freeze_bed: bool = False) -> dict:
    """The calibration iterations of `calibrate` from `p`; the best iterate."""
    import copy

    best = None
    for it in range(iters + 1):
        m = measure(p, T, split, n)
        if p.get("proc") is not None and p.get("bed") is None:
            m["loss"] = m["events"] + abs(m["crest"]) / CREST_PER  # no bed: the ratio is the recordings' noise floor
        hist.append(m)
        if log:
            log(f"  cal {len(hist) - 1}: " + " ".join(f"{k} {v:.2f}" for k, v in m.items()) + f" eta {eta:.2f}"
                + (" (bed held)" if freeze_bed else ""))
        if best is None or m["loss"] < best[0]:
            best = (m["loss"], copy.deepcopy(p), m)
        elif m["loss"] > best[0] + BACKTRACK:
            p, m, eta = copy.deepcopy(best[1]), best[2], eta / 2.0
        if it == iters:
            break
        cal = p["cal"]
        cal["rate"] = float(np.clip(cal["rate"] * 2.0 ** (eta * 0.7 * m["rate"]), 0.2, 5.0))
        # grain level by the detected event levels (absolute, the recordings'
        # thresholds); the bed (or step body) by the bed-to-grain ratio
        cal["grain"] = float(np.clip(cal["grain"] + eta * 0.7 * m["a50"], -24.0, 24.0))
        key = "body" if p.get("proc") is None else ("bed" if p.get("bed") is not None and not freeze_bed else None)
        if key is not None:
            cal[key] = float(np.clip(cal[key] * 10.0 ** (-eta * 0.5 * m["split"] / 20.0), BED_CAP_MIN, 10.0))
        f = 1.0 + eta * (0.03 * m["w"] + 0.02 * m["crest"])
        cal["spread"] = float(np.clip(cal["spread"] * float(np.clip(f, 0.8, 1.25)), 0.4, 2.0))
        # the top cut by the crest error (target - render: < 0 = the render is peakier);
        # never under TOP_KEEP_DB above the median grain
        room = max(G.level_top(p["lev"], cal["spread"]) - TOP_KEEP_DB, 0.0)
        cal["top"] = float(np.clip(float(cal.get("top", 0.0)) - eta * TOP_STEP * m["crest"], 0.0, room))
        pr = p.get("proc")
        if pr is not None:
            if pr["type"] == "renewal":
                pr["cv"] = float(np.clip(pr["cv"] * (1.0 + eta * 0.6 * m["cv"]), 0.05, 1.0))
            else:
                pr["n"] = float(np.clip(pr["n"] + eta * 0.5 * m["cv"] * (1.0 - pr["n"]), 0.0, 0.9))
        # steps: the step-to-step level spread is the recordings' (`analyse_steps`); driving it
        # by the inter-onset CV ran gravel's to its bound and piled its grains at the level clip
    return best[1]


def cap_bed(p: dict, split: float, n: int, seeds=(0, 1), rounds: int = 6, log=None) -> dict:
    """A hard cap on the bed: lower it until the render's bed-to-grain ratio
    (the median clipping of the recordings) is at most `split` (the
    recordings' median less `BED_MARGIN_DB`); a bed that must go under
    `BED_CAP_MIN` is dropped. The loss of `calibrate` weighs the ratio
    lightly, so a heterogeneous family (fire) could keep a best iterate
    with its bed several dB too loud: heard as hiss."""
    if p.get("bed") is None or p.get("proc") is None:
        return p
    for _ in range(rounds):
        e = float(np.median([split_ratio(_render({**p, "gain": 1.0}, n, 100 + s), SR) - split for s in seeds]))
        if log:
            log(f"  bed cap: split {e:+.2f} dB re target at bed x{p['cal']['bed']:.3f}")
        if e <= 0.0:
            return p
        p["cal"]["bed"] = float(p["cal"]["bed"]) * 10.0 ** (-(e + 0.5) / 20.0)
        if p["cal"]["bed"] < BED_CAP_MIN:
            if log:
                log("  bed cap: the grains alone are at the ratio; bed dropped")
            p["bed"], p["cal"]["bed"] = None, 0.0
            return p
    e = float(np.median([split_ratio(_render({**p, "gain": 1.0}, n, 100 + s), SR) - split for s in seeds]))
    if log:
        log(f"  bed cap: split {e:+.2f} dB re target at bed x{p['cal']['bed']:.3f} (last)")
    return p


def calibrate(p: dict, an: list[dict], n: int, iters: int = 10, log=None, after: int = 3) -> dict:
    """Analysis by synthesis, in the recordings' units: render at output gain
    1, detect with each recording's own thresholds, and correct the grain
    rate (event rate), the grain level (the bed-to-grain energy ratio, by
    the same median clipping as the recordings), the spread of the level law
    (level width and crest factor) and the clustering (Hawkes branching
    ratio or renewal CV: inter-onset CV) until they match. The best iterate
    (lowest `loss`) is kept; an iterate worse than the best by `BACKTRACK`
    restarts from the best with the step halved (heterogeneous families,
    e.g. fire, otherwise drift away). Then the bed is capped (`cap_bed`), the
    grains recalibrated `after` iterations with the bed held, the cap checked
    again, and the output gain set."""
    T = _target(an)
    split = float(np.median([a["split"] for a in an])) - BED_MARGIN_DB
    p = balance(bed_depth(p, T, n), n)
    hist: list = []
    p = _loop(p, T, split, n, iters, 1.0, hist, log)
    if p.get("bed") is not None and p.get("proc") is not None:
        p = cap_bed(p, split, n, log=log)
        if after > 0:
            p = _loop(p, T, split, n, after, 0.5, hist, log, freeze_bed=True)
            p = cap_bed(p, split, n, log=log)
    p["cal_log"] = hist
    return set_gain(p, n)
