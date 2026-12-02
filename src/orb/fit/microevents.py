"""The micro-events of a texture: drops, crackles, grains, bubbles.

`detect` finds onsets in six broad bands at 0.5 ms resolution and merges
them across bands. Its thresholds come from a surrogate of the recording
itself (same spectrum, random phases: Gaussian noise that has no events), so
that what is counted is what plain noise of that colour would not produce.
The same detector, with the same thresholds, runs on renders: the fit
calibrates the event layer until the render's detected rate, levels, decay
and clustering match the recording's (`summary`, `distance`), which also
takes care of overlap (a detector cannot see two events 1 ms apart, and
neither can it in the render).

`describe` turns the detected events into the `ev` block that
`core.render_texture` plays: rate, onset process, energy law, and the
distributions of frequency, decay, chirp and tonality.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from ..render.engines import core

BANDS = ((100.0, 400.0), (400.0, 1000.0), (1000.0, 2000.0), (2000.0, 4000.0), (4000.0, 8000.0), (8000.0, 20000.0))
SMOOTH = (0.003, 0.002, 0.001, 0.001, 0.001, 0.001)  # s of averaging per band
RATE = 2000.0  # frames per second
MERGE = 3  # frames: peaks this close (1.5 ms) in different bands are one event
DEAD = 0.002  # s the detector is blind after an event
MIN_THR = 8.0  # dB over the running background, at least
FANO_W = 0.25  # s, the window of the count statistics


def band_levels(x: np.ndarray, sr: int) -> np.ndarray:
    """Power of `x` in the six bands at `RATE` frames / s: 6 x frames."""
    n = len(x)
    N = core.fast_len(n)
    X = np.fft.rfft(x, N)
    f = np.fft.rfftfreq(N, 1.0 / sr)
    lf = np.log2(np.maximum(f, 1.0))
    hop = int(sr / RATE)
    T = n // hop
    P = np.zeros((len(BANDS), T))
    idx = np.arange(T) * hop
    for i, (lo, hi) in enumerate(BANDS):
        # raised-cosine edges a sixth of an octave wide
        w = (np.clip((lf - np.log2(lo)) * 6.0 + 0.5, 0.0, 1.0) * np.clip((np.log2(hi) - lf) * 6.0 + 0.5, 0.0, 1.0))
        w = np.sin(0.5 * np.pi * w) ** 2
        Z = np.zeros(N, dtype=complex)
        Z[: len(X)] = X * w * 2.0
        Z[N // 2 :] = 0.0
        p = 0.5 * np.abs(np.fft.ifft(Z)[:n]) ** 2
        k = max(1, int(SMOOTH[i] * sr))
        c = np.r_[0.0, np.cumsum(p)]
        a = np.clip(idx - k // 2, 0, n)
        b = np.clip(idx - k // 2 + k, 0, n)
        P[i] = (c[b] - c[a]) / np.maximum(b - a, 1)
    return P


def _background(L: np.ndarray, block: int = 100) -> np.ndarray:
    """Running background level (dB): the 30th percentile of each 50 ms
    block, the median of three blocks, interpolated."""
    T = L.shape[1]
    nb = max(1, T // block)
    out = np.zeros_like(L)
    for i in range(L.shape[0]):
        blocks = [np.percentile(L[i, j * block : (j + 1) * block if j < nb - 1 else T], 30.0) for j in range(nb)]
        v = np.asarray(blocks)
        if nb >= 3:
            pad = np.r_[v[0], v, v[-1]]
            v = np.median(np.stack([pad[:-2], pad[1:-1], pad[2:]]), axis=0)
        out[i] = np.interp(np.arange(T), (np.arange(nb) + 0.5) * block, v)
    return out


def _peaks(L: np.ndarray, bg: np.ndarray, thr) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per band: (frames, height over the background in dB) of the peaks."""
    out = []
    for i in range(L.shape[0]):
        pk, _ = find_peaks(L[i], height=bg[i] + float(thr[i]), prominence=6.0, wlen=int(0.03 * RATE), distance=MERGE)
        out.append((pk, L[i, pk] - bg[i, pk]))
    return out


def surrogate(x: np.ndarray, seed: int = 0) -> np.ndarray:
    """Gaussian noise with the spectrum of `x`."""
    rng = np.random.default_rng(seed)
    N = core.fast_len(len(x))
    X = np.abs(np.fft.rfft(x, N))
    ph = rng.uniform(0.0, core.TAU, len(X))
    y = np.fft.irfft(X * np.exp(1j * ph), N)[: len(x)]
    # (random phases make the blocks of a non-stationary sound alike: plain noise of the same colour)
    return y


def thresholds(x: np.ndarray, sr: int, false_rate: float = 0.3) -> np.ndarray:
    """Per band, the height (dB over the background) that plain noise with
    the spectrum of `x` exceeds less than `false_rate` times a second."""
    y = surrogate(x)
    L = 10.0 * np.log10(band_levels(y, sr) + 1e-14)
    bg = _background(L)
    dur = len(x) / sr
    thr = np.full(len(BANDS), MIN_THR)
    for i, (_, h) in enumerate(_peaks(L, bg, np.full(len(BANDS), 5.0))):
        keep = int(false_rate * dur)
        if len(h) > keep:
            thr[i] = max(MIN_THR, float(np.sort(h)[::-1][keep]) + 0.5)
    return thr


def detect(x: np.ndarray, sr: int, thr=None) -> dict:
    """Events of `x` (which should be at the RMS the thresholds were made
    for). Returns {t (s), a (dB, peak power in excess of the background,
    summed over bands), band (the strongest band), t60 (s, nan where it
    cannot be told), prof (events x 6, excess power per band), thr, dur}."""
    x = np.asarray(x, dtype=float)
    if thr is None:
        thr = thresholds(x, sr)
    P = band_levels(x, sr)
    L = 10.0 * np.log10(P + 1e-14)
    bg = _background(L)
    Pbg = 10.0 ** (bg / 10.0)
    rows = []
    for i, (pk, h) in enumerate(_peaks(L, bg, thr)):
        rows += [(int(p), i, float(v)) for p, v in zip(pk, h)]
    rows.sort()
    ev_t, ev_a, ev_b, ev_p, ev_d = [], [], [], [], []
    j = 0
    while j < len(rows):
        k = j + 1
        while k < len(rows) and rows[k][0] - rows[k - 1][0] <= MERGE:
            k += 1
        grp = rows[j:k]
        j = k
        lead = max(grp, key=lambda r: P[r[1], r[0]] - Pbg[r[1], r[0]])
        fr, bd = lead[0], lead[1]
        prof = np.zeros(len(BANDS))
        for p, i, _ in grp:
            prof[i] = max(prof[i], P[i, p] - Pbg[i, p])
        ev_t.append(fr / RATE)
        ev_a.append(10.0 * np.log10(max(float(prof.sum()), 1e-14)))
        ev_b.append(bd)
        ev_p.append(prof)
        # decay: the fall after the peak in the strongest band, to -10 dB or until it turns
        row, lim = L[bd], min(L.shape[1], fr + int(0.3 * RATE))
        lo, jm, jj = row[fr], fr, fr + 1
        while jj < lim and row[jj] < lo + 3.0 and row[fr] - lo < 10.0 and row[jj] > bg[bd, jj] + 1.0:
            if row[jj] < lo:
                lo, jm = row[jj], jj
            jj += 1
        if jj < lim and row[jj] < lo:
            lo, jm = row[jj], jj
        drop = row[fr] - lo
        ev_d.append(60.0 * (jm - fr) / RATE / drop if drop >= 4.0 and jm > fr else np.nan)
    return {"t": np.asarray(ev_t), "a": np.asarray(ev_a), "band": np.asarray(ev_b, dtype=int),
            "t60": np.asarray(ev_d), "prof": np.asarray(ev_p).reshape(-1, len(BANDS)), "thr": np.asarray(thr),
            "dur": len(x) / sr}


def level_floor(det: dict) -> float:
    """The level (dB) under which a render's detections are not the
    recording's events: 3 dB under its weakest ones. The fit counts a
    render's events above it, so that ripples of the noise layer are not
    taken for events and paid for with fewer, louder ones."""
    return float(np.percentile(det["a"], 2.0)) - 3.0 if len(det["a"]) else -200.0


def summary(det: dict, floor: float | None = None) -> dict:
    """What the fit and the proof compare: `rate` (events / s), `lam` (the
    rate corrected for the detector's dead time), `aq` (10 / 50 / 90 % of
    the level, dB), `cv` (of the inter-onset intervals), `fano` (variance
    over mean of the counts in 0.25 s windows), `t60` (median, s)."""
    t, dur = det["t"], max(det["dur"], 1e-6)
    if floor is not None:  # only the events at least this strong (dB)
        keep = det["a"] >= floor
        det = {**det, "t": t[keep], "a": det["a"][keep], "t60": det["t60"][keep]}
        t = det["t"]
    n = len(t)
    rate = n / dur
    out = {"n": n, "rate": rate, "lam": rate / max(1.0 - rate * DEAD, 0.1), "aq": [np.nan] * 3, "cv": np.nan,
           "fano": np.nan, "t60": np.nan, "lq": [np.nan] * len(core.EV_PROBS)}
    if n >= 8:
        out["aq"] = [float(v) for v in np.percentile(det["a"], [10, 50, 90])]
        out["lq"] = [float(v) for v in np.percentile(det["a"], 100.0 * core.EV_PROBS)]  # ... and the whole of it
        ioi = np.diff(t)
        out["cv"] = float(np.std(ioi) / max(float(np.mean(ioi)), 1e-9))
        cnt = np.histogram(t, bins=max(2, int(dur / FANO_W)), range=(0.0, dur))[0]
        out["fano"] = float(np.var(cnt) / max(float(np.mean(cnt)), 1e-9))
        d = det["t60"][np.isfinite(det["t60"])]
        if len(d) >= 4:
            out["t60"] = float(np.median(d))
    return out


def distance(a: dict, b: dict) -> dict:
    """Event-statistics distance of two `summary`s: `rate` |log2 ratio| (4
    when only one of them has events), `amp` mean |difference| of the level
    quantiles (dB), `cv` |difference| of the inter-onset CV, and `total` =
    rate + amp / 6 + cv."""
    lo = 0.2  # events / s below which a sound has none
    ra, rb = a["rate"], b["rate"]
    if ra < lo and rb < lo:
        return {"rate": 0.0, "amp": 0.0, "cv": 0.0, "top": 0.0, "total": 0.0}
    if ra < lo or rb < lo or a["n"] < 8 or b["n"] < 8:
        r = float(min(4.0, abs(np.log2(max(ra, lo / 4) / max(rb, lo / 4)))))
        return {"rate": r, "amp": float("nan"), "cv": float("nan"), "top": float("nan"), "total": r + 2.0}
    r = float(abs(np.log2(ra / rb)))
    amp = float(np.mean(np.abs(np.asarray(a["aq"]) - np.asarray(b["aq"]))))
    cv = float(abs(a["cv"] - b["cv"]))
    # the loud tail (the 99 % level, signed: negative = the second one's loudest events are louder);
    # reported, not part of the total
    top = float(a["lq"][-2] - b["lq"][-2]) if "lq" in a and "lq" in b else float("nan")
    return {"rate": r, "amp": amp, "cv": cv, "top": top, "total": r + amp / 6.0 + cv}


def _one(x: np.ndarray, sr: int, s: int, t60: float):
    """Spectral detail of the event whose peak is at sample `s`: (band
    profile in excess of what precedes it, frequency, tonal?, chirp oct / s)."""
    pre = int(0.0015 * sr)
    k = int(np.clip(1.2 * t60, 0.004, 0.1) * sr)
    a = s - pre
    if a - k < 0 or a + k > len(x):
        return None
    w = np.ones(k)
    r = min(pre, k // 4)
    w[:r] = core._ramp(r)
    w[r:] = np.cos(0.5 * np.pi * np.arange(k - r) / (k - r)) ** 2
    nfft = core.fast_len(max(2 * k, 1024))
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    S = np.abs(np.fft.rfft(x[a : a + k] * w, nfft)) ** 2
    S0 = np.abs(np.fft.rfft(x[a - k : a] * w[::-1], nfft)) ** 2
    D = np.maximum(S - S0, 0.0)
    D[f < 80.0] = 0.0
    tot = float(D.sum())
    if tot <= 0.0:
        return None
    ip = int(np.argmax(D))
    fpk = float(f[ip])
    near = (f > fpk * 2.0 ** (-1.0 / 8.0)) & (f < fpk * 2.0 ** (1.0 / 8.0))
    tone = float(D[near].sum()) / tot
    fcen = float(np.exp(np.sum(D * np.log(np.maximum(f, 50.0))) / tot))
    tonal = tone > 0.5 and k >= 6.0 * sr / max(fpk, 1.0)  # at least six periods long
    chirp = np.nan
    if tonal and k >= 256:
        h = k // 2
        wh = np.hanning(h)
        p1 = np.abs(np.fft.rfft(x[a : a + h] * wh, 8 * nfft))[: 4 * nfft]
        p2 = np.abs(np.fft.rfft(x[a + h : a + 2 * h] * wh, 8 * nfft))[: 4 * nfft]
        fb = np.fft.rfftfreq(8 * nfft, 1.0 / sr)[: 4 * nfft]
        sel = (fb > fpk / 1.5) & (fb < fpk * 1.5)
        if sel.any():
            f1, f2 = fb[sel][np.argmax(p1[sel])], fb[sel][np.argmax(p2[sel])]
            if f1 > 0 and f2 > 0:
                chirp = float(np.log2(f2 / f1) / (h / sr))
    fcs = core.band_centers()
    edges = np.r_[0.0, np.sqrt(fcs[1:] * fcs[:-1]), sr]
    bp = np.add.reduceat(D, np.searchsorted(f, edges[:-1]))[: len(fcs)]
    # (reduceat on a repeated index returns the element itself: clear the empty bands)
    bp[np.searchsorted(f, edges[:-1]) >= np.searchsorted(f, edges[1:])] = 0.0
    return bp, (fpk if tonal else fcen), tonal, chirp


def amplitude_law(a: np.ndarray):
    """(law, mu, sd, lo, hi) of event levels `a` (dB): normal in dB (law 0,
    log-normal energies) or exponential in dB above `lo` (law 1, a power
    law), whichever is likelier; lo / hi are the data's own 1 % and 99.5 %."""
    a = np.asarray(a, dtype=float)
    lo, hi = (float(v) for v in np.percentile(a, [1.0, 99.5]))
    a = np.clip(a, lo, hi)
    mu, sd = float(a.mean()), max(float(a.std()), 0.3)
    m = max(float(np.mean(a - lo)), 0.3)
    ll_n = -(np.log(sd) + 0.5 * np.log(core.TAU) + 0.5)
    ll_e = -(np.log(m) + 1.0)
    return (1, mu, m, lo, hi) if ll_e > ll_n else (0, mu, sd, lo, hi)


def onset_process(det: dict, sm: dict):
    """(c, fb) of `core.event_times` from the detected onsets: the interval
    CV when the counts are no more spread than a renewal process gives, else
    1 + the log-normal spread of a slowly varying rate, with `fb` (Hz) from
    how long the counts stay alike."""
    cv, fano, lam = sm["cv"], sm["fano"], sm["lam"]
    if not np.isfinite(cv):
        return 1.0, 1.0
    if not np.isfinite(fano) or fano <= max(1.5, 1.5 * cv * cv):
        return float(np.clip(cv, 0.2, 1.0)), 1.0
    s2 = np.log1p(max(fano - 1.0, 0.0) / max(lam * FANO_W, 1e-6))
    cnt = np.histogram(det["t"], bins=max(4, int(det["dur"] / 0.05)), range=(0.0, det["dur"]))[0].astype(float)
    cnt -= cnt.mean()
    ac = np.correlate(cnt, cnt, mode="full")[len(cnt) - 1 :]
    tau = 0.25
    if ac[0] > 0:
        # (lag 0 holds the counting noise: compare the later lags with lag 1)
        r = ac[1:] / max(ac[1], 1e-12)
        below = np.nonzero(r < np.exp(-1.0))[0]
        tau = (int(below[0]) + 1) * 0.05 if len(below) and ac[1] > 0 else 0.05
    return float(1.0 + np.clip(np.sqrt(s2), 0.1, 3.0)), float(np.clip(1.0 / (core.TAU * tau), 0.1, 10.0))


def describe(x: np.ndarray, sr: int, det: dict, max_detail: int = 1200):
    """The `ev` block for the detected events, or None when there are too few."""
    sm = summary(det)
    n = sm["n"]
    if n < 12 or sm["rate"] < 0.5:
        return None
    rng = np.random.default_rng(n)
    pick = np.sort(rng.choice(n, min(n, max_detail), replace=False))
    t60_all = det["t60"]
    t_med = float(np.nanmedian(t60_all)) if np.isfinite(t60_all).any() else 0.01
    fs, ts, chs, tons, bps = [], [], [], [], []
    for i in pick:
        t60 = float(t60_all[i]) if np.isfinite(t60_all[i]) else t_med
        one = _one(x, sr, int(round(det["t"][i] * sr)), t60)
        if one is None:
            continue
        bp, fe, tonal, chirp = one
        fs.append(fe), ts.append(t60), chs.append(chirp), tons.append(tonal), bps.append(bp)
    if len(fs) < 8:
        return None
    fs, ts, tons = np.asarray(fs), np.clip(np.asarray(ts), 0.002, 2.0), np.asarray(tons, dtype=bool)
    fmed = float(np.median(fs))
    lf = np.log2(fs / fmed)
    f_sd = float(np.clip(np.std(lf), 0.02, 2.5))
    lt = np.log2(ts)
    slope = 0.0
    if f_sd > 0.15:
        slope = float(np.clip(np.polyfit(lf, lt, 1)[0], -1.5, 0.5))
    t_sd = float(np.clip(np.std(lt - slope * lf) * np.log10(2.0), 0.02, 0.6))
    ch = np.asarray(chs)[np.isfinite(chs)]
    chirp = (float(np.median(ch)), float(np.clip(1.4826 * np.median(np.abs(ch - np.median(ch))), 0.0, 20.0))) \
        if len(ch) >= 6 else (0.0, 0.0)
    chirp = (float(np.clip(chirp[0], -30.0, 30.0)), chirp[1])
    # the mean spectrum of the noise-like events, each moved to the median frequency first
    fcs = core.band_centers()
    lfc = np.log2(fcs)
    use = ~tons if (~tons).sum() >= 4 else np.ones(len(fs), dtype=bool)
    prof = np.mean([np.interp(lfc + np.log2(fe / fmed), lfc, bp / max(float(bp.max()), 1e-30))
                    for fe, bp in zip(fs[use], np.asarray(bps)[use])], axis=0)
    prof = np.maximum(10.0 * np.log10(prof / max(float(prof.max()), 1e-30) + 1e-6), -60.0)
    # peak power to energy: an exponential of this T60 smoothed over the detector's window
    e_db = 10.0 * np.log10(max(float(np.exp(np.median(lt) * np.log(2.0))) / 13.8, 0.001))
    c, fb = onset_process(det, sm)
    # the level distribution as it is (law 2): on real clips neither a normal nor an exponential law
    # in dB has the loud tail, and with the tail cut at 99.5 % the loudest events of a render stood
    # 5 to 12 dB under the recording's at the same thresholds (that tail is the crest factor)
    amp = [2.0] + [float(v) + e_db for v in sm["lq"]]
    return {"rate": float(sm["lam"]), "c": c, "fb": fb, "amp": amp,
            "f": (fmed, f_sd), "t60": (float(2.0 ** np.median(lt - slope * lf)), t_sd, slope), "chirp": chirp,
            "ton": float(np.mean(tons)), "prof": prof.tolist()}


def amp_mid(amp) -> float:
    """The middle level (dB) of a level law of `core.event_levels`."""
    return float(amp[1 + len(core.EV_PROBS) // 2 - 1]) if int(amp[0]) == 2 else float(amp[1])


def shift_amp(amp, d: float) -> list:
    """The level law `amp`, every level `d` dB up."""
    a = list(amp)
    if int(a[0]) == 2:
        return [a[0]] + [float(v) + d for v in a[1:]]
    return [a[0], a[1] + d, a[2], a[3] + d, a[4] + d]


def sharpness(x: np.ndarray, sr: int, det: dict) -> float:
    """How sharp the loud events are, dB: the waveform's peak (within 1.5 ms
    of the detection) over the detected level, median of the loudest tenth.
    The detector averages over a millisecond or more: two events of the same
    detected level differ here when one of them is shorter than that, which
    its detected decay cannot tell (nan with fewer than 20 events)."""
    a = np.asarray(det["a"], dtype=float)
    if len(a) < 20:
        return float("nan")
    w = int(0.0015 * sr)
    top = np.nonzero(a >= np.percentile(a, 90.0))[0]
    pk = np.array([np.abs(x[max(0, int(det["t"][i] * sr) - w) : int(det["t"][i] * sr) + w + 1]).max() for i in top])
    return float(np.median(20.0 * np.log10(np.maximum(pk, 1e-9)) - a[top]))


def exceedance_steps(a_t: np.ndarray, dur_t: float, a_g: np.ndarray, dur_g: float) -> np.ndarray:
    """dB by which each level of a law-2 distribution has to move for a
    render (detections `a_g` over `dur_g` s) to show as many events per
    second above each of the recording's level quantiles as the recording
    does (`a_t`, `dur_t`). Not the difference of the two sets of quantiles: a
    render's detections are the events and the ripples of its noise, any
    number of the weak events may go undetected, and the quantiles of such a
    sample say nothing about one level (weak levels then went down without
    end and the rate up with them, with the audible events too few)."""
    pr = core.EV_PROBS
    at = np.sort(np.asarray(a_t, dtype=float))
    ag = np.sort(np.asarray(a_g, dtype=float))[::-1]  # loudest first
    lq = np.percentile(at, 100.0 * pr)
    step = np.zeros(len(pr))
    for k, p in enumerate(pr):
        cnt = len(at) * (1.0 - p) / max(dur_t, 1e-6) * dur_g  # events the render should show above lq[k]
        if not len(ag):
            step[k] = 9.0
        elif cnt >= len(ag):  # it shows fewer than that at any level
            step[k] = lq[k] - (ag[-1] - 9.0)
        else:  # the level above which it shows that many
            step[k] = lq[k] - float(np.interp(cnt, np.arange(len(ag)), ag))
    return np.clip(step, -9.0, 9.0)


def calibrate(ev: dict, target: dict, got: dict, damp: float = 0.8, levels=None, sharp=None) -> dict:
    """One step of the event layer towards the target's detected statistics
    (`summary` of the recording and of a render of the preset). With `levels`
    = (recording's detected levels, its duration, the render's, its
    duration) a law-2 level distribution is moved by `exceedance_steps` and
    the rate stays the recording's (the two are one curve: events per second
    above a level). With `sharp` = (`sharpness` of the recording, of the
    render) the decay follows that instead of the detected decay."""
    ev = dict(ev)
    if levels is not None and int(ev["amp"][0]) == 2:
        step = exceedance_steps(*levels)
        step[-1] = 0.5 * (step[-1] + step[-2])  # (99.9 %: a handful of detections)
        v = np.sort(np.asarray(ev["amp"][1:], dtype=float) + damp * step)
        ev["amp"] = [2.0] + [float(x) for x in v]
    elif got["n"] < 8:  # the render shows (almost) none: more of them, louder
        ev["rate"] = float(ev["rate"]) * 1.5
        ev["amp"] = shift_amp(ev["amp"], 3.0)
        return ev
    else:
        ev["rate"] = float(np.clip(ev["rate"] * np.clip(target["lam"] / max(got["lam"], 1e-6), 0.25, 4.0) ** damp,
                                   0.2, 6000.0))
    if got["n"] < 8:
        return ev
    if levels is not None and int(ev["amp"][0]) == 2:
        pass
    elif int(ev["amp"][0]) == 2:
        # every stored level moves by what the detector sees missing at its probability; the two
        # ends (1 % and 99.9 %: a handful of detections) follow their neighbours, half-way
        step = np.clip(np.asarray(target["lq"], dtype=float) - np.asarray(got["lq"], dtype=float), -9.0, 9.0)
        step[0] = step[1]
        step[-1] = 0.5 * (step[-1] + step[-2])
        v = np.sort(np.asarray(ev["amp"][1:], dtype=float) + damp * step)
        ev["amp"] = [2.0] + [float(x) for x in v]
    else:
        law, mu, sd, lo, hi = ev["amp"]
        d = damp * (target["aq"][1] - got["aq"][1])
        w = np.clip((target["aq"][2] - target["aq"][0]) / max(got["aq"][2] - got["aq"][0], 0.5), 0.5, 2.0) ** 0.7
        ev["amp"] = [law, mu + d, float(np.clip(sd * w, 0.3, 20.0)), lo + d, hi + d]
    if np.isfinite(target["cv"]) and np.isfinite(got["cv"]):
        ev["c"] = float(np.clip(ev.get("c", 1.0) + 0.6 * (target["cv"] - got["cv"]), 0.2, 4.0))
    if sharp is not None:
        # the decay from how sharp the loud events are: with the energy held, a kernel of half the
        # length peaks 3 dB higher over a detected level that hardly moves. (The detected decay of
        # a render does not follow its kernel below some 10 ms: fitted to it, kernels came out at 4
        # to 6 ms and renders with the recording's detected levels at twice its crest factor.)
        if np.isfinite(sharp[0]) and np.isfinite(sharp[1]):
            t = list(ev["t60"])
            t[0] = float(np.clip(t[0] * 10.0 ** (damp * float(np.clip(sharp[1] - sharp[0], -4.0, 4.0)) / 10.0), 0.001, 2.0))
            ev["t60"] = tuple(t)
    elif np.isfinite(target["t60"]) and np.isfinite(got["t60"]):
        t = list(ev["t60"])
        t[0] = float(np.clip(t[0] * np.clip(target["t60"] / got["t60"], 0.5, 2.0) ** 0.7, 0.001, 2.0))
        ev["t60"] = tuple(t)
    return ev
