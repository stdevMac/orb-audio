"""One recorded event -> one instance of the three-part model.

    x[t] = ramp(t) * (modes + transient wavelets) + residual

`fit_event` returns the instance dict that `core.render_event` plays (see
docs/internal/ENGINES.md) and a diagnostics dict.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from ..render.engines import core
from ..render.engines.core import LN1000, TRANS_T60
from . import modes as M


def contact_time(x: np.ndarray, sr: int) -> float:
    """Length (s) of the contact from the rise of the hit: the 10-90 % rise
    of the envelope (0.25 ms smoothing) up to its first maximum in the first
    15 ms, which is 0.59 of a sin^2 ramp."""
    k = max(2, int(0.00025 * sr))
    seg = np.convolve(np.abs(x[: int(0.015 * sr)]), np.ones(k) / k, mode="same")
    if not len(seg) or seg.max() <= 0:
        return 0.001
    # the first local maximum that reaches 70 % of the largest
    big = np.nonzero(seg >= 0.7 * seg.max())[0]
    pk = int(big[0])
    while pk + 1 < len(seg) and seg[pk + 1] >= seg[pk]:
        pk += 1
    a = np.nonzero(seg[: pk + 1] >= 0.1 * seg[pk])[0]
    b = np.nonzero(seg[: pk + 1] >= 0.9 * seg[pk])[0]
    rise = (int(b[0]) - int(a[0])) / sr if len(a) and len(b) else 0.0005
    return float(np.clip(rise / 0.59, 0.0001, 0.015))


def band_envelopes(r: np.ndarray, sr: int, bands: int = core.N_BANDS):
    """Power envelope of every ERB band of `r`, each at its own rate: a list
    of (t, e) with e = |z|^2 / 2 (mean power of the band at that time)."""
    bk = core.Bank(core.fast_len(len(r) + int(0.02 * sr)), sr, bands)
    X = bk.spectrum(r)
    out = []
    for b in range(bands):
        z = bk.analyze(X, b)
        keep = int(np.ceil(len(r) * bk.m[b] / bk.n))
        out.append((bk.times(b)[:keep], 0.5 * np.abs(z[:keep]) ** 2))
    return out


def _edc_model(p, t, T):
    """Energy left after t of a two-stage decay that is cut at T."""
    lp0, lk1, xb, lk2 = p
    k1, k2 = np.exp(lk1), np.exp(lk2)
    c = 10.0 ** (-xb / 10.0)
    return np.exp(lp0) * ((1 - c) / k1 * (np.exp(-k1 * t) - np.exp(-k1 * T)) + c / k2 * (np.exp(-k2 * t) - np.exp(-k2 * T)))


def fit_decay(t: np.ndarray, e: np.ndarray, noise: float = 0.0):
    """Two-stage decay of one band's power envelope: (lv dB, t1, xb dB, t2).

    Fitted to the backward-integrated energy (Schroeder), which is smooth
    where the envelope of a noise band is not. `noise` is the background
    power in the band; the fit stops where the envelope reaches it."""
    if len(t) < 8:
        return -140.0, 0.05, 30.0, 0.05
    dt = float(t[1] - t[0])
    w = max(1, int(0.004 / dt))
    sm = np.convolve(e, np.ones(w) / w, mode="same")
    pk = int(np.argmax(sm[: max(2, int(0.05 / dt))]))
    under = np.nonzero(sm[pk:] < max(2.0 * noise, sm[pk] * 1e-7))[0]
    end = pk + (int(under[0]) if len(under) else len(e) - pk)
    end = max(end, min(len(e), pk + 6))
    ee = np.maximum(e[:end] - noise, 0.0)
    edc = np.cumsum(ee[::-1])[::-1] * dt
    if edc[0] <= 0:
        return -140.0, 0.05, 30.0, 0.05
    T = float(t[end - 1] + dt)
    ok = edc > edc[0] * 10 ** (-45 / 10)
    ok[: min(3, len(ok))] = True
    tt, y = t[:end][ok], np.log(np.maximum(edc[ok], 1e-300))
    if len(tt) < 6:
        k = 1.0 / max(T, 1e-3)
        return float(10 * np.log10(max(edc[0] * k, 1e-14))), float(2 * LN1000 / (k * 6.9)), 30.0, float(2 * LN1000 / (k * 6.9))
    # a single decay first; the second stage must earn its two parameters
    sl = np.polyfit(tt[: max(4, len(tt) // 2)], y[: max(4, len(tt) // 2)], 1)[0]
    kmin = 2 * LN1000 / (4.0 * T)
    k0 = float(np.clip(-sl, 1.5 * kmin, 2e4))

    def res1(p):
        return np.log(np.maximum(_edc_model([p[0], p[1], 60.0, p[1]], tt, T), 1e-300)) - y

    def res2(p):
        return np.log(np.maximum(_edc_model(p, tt, T), 1e-300)) - y

    lo1, hi1 = [-80, np.log(kmin)], [40, np.log(1e5)]
    one = least_squares(res1, [np.log(max(edc[0] * k0, 1e-20)), np.log(k0)], bounds=(lo1, hi1))
    rms1 = float(np.sqrt(np.mean(one.fun**2)))
    lp0, k1 = float(one.x[0]), float(np.exp(one.x[1]))
    out = (float(10 * np.log10(max(np.exp(lp0), 1e-14))), float(2 * LN1000 / k1), 60.0, float(2 * LN1000 / k1))
    if len(tt) >= 16:
        best = None
        for m1, xb0, m2 in ((2.0, 10.0, 0.5), (4.0, 6.0, 1.0), (1.2, 20.0, 0.3)):
            p0 = [one.x[0] + np.log(m1), np.log(min(k1 * m1, 9e4)), xb0, np.log(max(k1 * m2, 1.01 * kmin))]
            try:
                sol = least_squares(res2, p0, bounds=([-80, np.log(kmin), 1.0, np.log(kmin)], [40, np.log(1e5), 50.0, np.log(1e5)]))
            except ValueError:
                continue
            if best is None or sol.cost < best.cost:
                best = sol
        if best is not None:
            rms2 = float(np.sqrt(np.mean(best.fun**2)))
            lp, lk1, xb, lk2 = best.x
            ka, kb = float(np.exp(lk1)), float(np.exp(lk2))
            # in dB of energy: 0.23 nepers = 1 dB
            # (a tail more than 30 dB down is the leftover of the modal subtraction, not residual)
            if rms2 < 0.5 * rms1 and rms1 - rms2 > 0.08 and ka > 1.5 * kb and xb <= 30.0:
                out = (float(10 * np.log10(max(np.exp(lp), 1e-14))), float(2 * LN1000 / ka), float(xb), float(2 * LN1000 / kb))
    # the shape is the fit's; the level is set so that the band holds exactly the measured energy
    lv, ta, xb, tb = out
    model = float(_edc_model([0.0, np.log(2 * LN1000 / ta), xb, np.log(2 * LN1000 / tb)], 0.0, T))
    if model > 0:
        lv = float(10 * np.log10(max(edc[0] / model, 1e-14)))
    return lv, ta, xb, tb


def fit_residual(r: np.ndarray, sr: int, noise: np.ndarray | None = None, bands: int = core.N_BANDS) -> dict:
    """The residual part: per ERB band, onset level and a two-stage decay."""
    env = band_envelopes(r, sr, bands)
    lv, t1, xb, t2 = [], [], [], []
    for b, (t, e) in enumerate(env):
        a, b1, c, d = fit_decay(t, e, 0.0 if noise is None else float(noise[b]))
        lv.append(a), t1.append(b1), xb.append(c), t2.append(d)
    # neighbouring bands overlap by half and one noise burst is one draw: a 3-band median removes
    # the outliers of the decay fit without blurring the shape
    def med3(v):
        v = np.asarray(v, dtype=float)
        return np.median(np.stack([np.r_[v[0], v[:-1]], v, np.r_[v[1:], v[-1]]]), axis=0)

    live = np.asarray(lv) > -130.0
    if live.sum() >= 3:
        single = np.asarray(xb) >= 59.0
        t1s = np.exp(med3(np.log(t1)))
        t1 = np.where(single, t1s, t1).tolist()
        t2 = np.where(single, t1s, t2).tolist()
    # attack: 10-90 % rise of the wide-band residual above 1 kHz
    hf, rate, _ = M.subband(r[: int(0.05 * sr)], sr, 1000.0, min(16000.0, 0.45 * sr), os=1.5)
    p = np.abs(hf) ** 2
    k = max(1, int(0.0003 * rate))
    p = np.convolve(p, np.ones(k) / k, mode="same")
    atk = 0.0005
    if len(p) > 8 and p.max() > 0:
        pk = int(np.argmax(p))
        a = np.nonzero(p[: pk + 1] >= 0.1 * p[pk])[0]
        atk = float(np.clip((pk - int(a[0])) / rate / 0.7, 0.0002, 0.03)) if len(a) else atk
    return {"lv": lv, "t1": t1, "xb": xb, "t2": t2, "atk": atk}


def residual_models(r: np.ndarray, sr: int, bands: int = core.N_BANDS, frames: int = 48) -> dict:
    """How compactly can the residual's time-frequency envelope be stored?

    Compares, on the smoothed band envelopes (dB, log-spaced times, cells
    within 50 dB of the peak), the per-band two-stage decay against rank-K
    factorisations E[b, t] ~ sum_k W[b, k] exp(-rate_k t) (K exponential
    time courses shared by all bands). Returns name -> (parameters, RMS dB)."""
    env = band_envelopes(r, sr, bands)
    dur = len(r) / sr
    tg = np.geomspace(0.002, max(dur * 0.9, 0.01), frames)
    edges = np.r_[0.0, np.sqrt(tg[1:] * tg[:-1]), dur]
    E = np.zeros((bands, frames))
    for b, (t, e) in enumerate(env):
        c = np.r_[0.0, np.cumsum(e)]
        i0 = np.searchsorted(t, edges[:-1])
        i1 = np.maximum(np.searchsorted(t, edges[1:]), i0 + 1).clip(max=len(e))
        i0 = np.minimum(i0, i1 - 1)
        E[b] = (c[i1] - c[i0]) / (i1 - i0)
    ref = E.max()
    mask = E > ref * 1e-5
    L = 10 * np.log10(np.maximum(E, ref * 1e-7))

    def err(model):
        d = (10 * np.log10(np.maximum(model, ref * 1e-7)) - L)[mask]
        return float(np.sqrt(np.mean(d**2)))

    out = {}
    rs = fit_residual(r, sr, None, bands)
    out["per-band two-stage"] = (4 * bands + 1, err(np.array([core.resid_envelope(rs, b, tg) for b in range(bands)])))
    for K in (1, 2, 3):
        def model(lr):
            A = np.exp(-np.exp(lr)[None, :] * tg[:, None])  # frames x K
            W = np.linalg.lstsq(A, E.T, rcond=None)[0].clip(min=0.0)  # K x bands
            return (A @ W).T

        def cost(lr):
            return ((10 * np.log10(np.maximum(model(lr), ref * 1e-7)) - L) * mask).ravel()

        lr0 = np.log(np.geomspace(2.0 / max(dur, 0.02), 400.0, K + 2)[1:-1])
        try:
            sol = least_squares(cost, lr0, bounds=(np.log(0.05), np.log(5e4)))
            out[f"rank-{K} shared decays"] = (K * bands + K, err(model(sol.x)))
        except ValueError:
            pass
    return out


def main_onset(x: np.ndarray, sr: int, search: float = 0.08, early: float = 0.008, under: float = 0.3) -> int:
    """Sample where the loudest contact of the first `search` s starts: 0 when
    it peaks within `early` s, else the last point before the peak where the
    2 ms RMS level is under `under` of the peak's."""
    w, h = max(2, int(0.002 * sr)), max(1, int(0.00025 * sr))
    m = min(len(x), int(search * sr))
    if m < 4 * w:
        return 0
    c = np.concatenate([[0.0], np.cumsum(x[:m] ** 2)])
    idx = np.arange(0, m - w, h)
    e = np.sqrt((c[idx + w] - c[idx]) / w)
    pk = int(np.argmax(e))
    if (idx[pk] + w // 2) < early * sr:
        return 0
    low = np.nonzero(e[:pk] < under * e[pk])[0]
    if not len(low):
        return 0
    # the window that is still quiet ends where the contact begins
    return int(min(idx[int(low[-1])] + w, idx[pk]))


def fit_event(x: np.ndarray, sr: int, noise: np.ndarray | None = None, max_modes: int = 40, max_trans: int = 8,
              bands: int = core.N_BANDS, pmax: int = 14, refine: bool = True, min_db: float = -60.0,
              snr_db: float = 12.0):
    """Fit one event. `x` starts at the onset (sample 0) and runs to the end
    of the event; `noise` is the recording's background band power
    (`segment.noise_floor`). Returns (instance, diagnostics).

    The instance is normalised to a peak of 1; `diag["peak"]` is the
    recording's own peak."""
    x = np.asarray(x, dtype=float)
    peak = float(np.abs(x).max())
    if peak <= 0:
        raise ValueError("silent event")
    x = x / peak
    noise = None if noise is None else np.asarray(noise, dtype=float) / peak**2
    # one event is one contact: when the loudest contact comes after a lighter touch (a knuckle
    # that brushes before it knocks, a latch before the door), the fit starts at the loud one and
    # `diag["offset"]` says how many samples before it were left out
    offset = main_onset(x, sr)
    pre_db = -140.0
    if offset:
        w = max(2, int(0.002 * sr))

        def top(v):  # loudest 2 ms
            c = np.concatenate([[0.0], np.cumsum(v**2)])
            return float(np.sqrt((c[w:] - c[:-w]).max() / w)) if len(v) > w else 0.0

        pre_db = 20 * np.log10(max(top(x[:offset]), 1e-7) / max(top(x[offset : offset + int(0.08 * sr)]), 1e-7))
    x = x[offset:]
    n = len(x)
    if n < int(0.02 * sr):
        raise ValueError("event too short")
    contact = contact_time(x, sr)
    ramp = max(2, int(round(contact * sr)))

    f, t60 = M.find(x, sr, pmax=pmax)
    # the transient: what the first 20 ms hold beyond the modes found so far
    a, ph = M.amplitudes(x, sr, f, t60, ramp)
    r0 = x - _resynth(f, t60, a, ph, sr, n, ramp)
    head = r0[: int(0.02 * sr)]
    z, rate, fc = M.subband(head, sr, 60.0, min(20000.0, 0.45 * sr), os=1.0)
    if len(z) > 48:
        w = M.esprit(z, 2 * max_trans)
        ft = np.angle(w) * rate / core.TAU + fc
        al = -np.log(np.maximum(np.abs(w), 1e-9)) * rate
        ok = (al > LN1000 / TRANS_T60) & (al < LN1000 / 0.0004) & (ft > 80.0) & (ft < 0.45 * sr)
        f = np.r_[f, ft[ok]]
        t60 = np.r_[t60, LN1000 / al[ok]]
    # keep what matters (energy a^2 T60 within min_db of the strongest) and what is a mode at all:
    # a pole fitted to the noise holds no more energy than the noise has in its own bandwidth
    for _ in range(4):
        a, ph = M.amplitudes(x, sr, f, t60, ramp)
        if not len(f):
            break
        en = a**2 * t60
        keep = (en > en.max() * 10 ** (min_db / 10)) & significant(x - _resynth(f, t60, a, ph, sr, n, ramp), sr, f, t60, a, snr_db)
        if keep.all():
            break
        f, t60 = f[keep], t60[keep]
    a, ph = M.amplitudes(x, sr, f, t60, ramp)
    is_tr = t60 < TRANS_T60
    en = a**2 * t60
    order_m = np.nonzero(~is_tr)[0][np.argsort(-en[~is_tr])][:max_modes]
    order_t = np.nonzero(is_tr)[0][np.argsort(-en[is_tr])][:max_trans]
    sel = np.sort(np.r_[order_m, order_t]).astype(int)
    f, t60 = f[sel], t60[sel]
    a, ph = M.amplitudes(x, sr, f, t60, ramp)
    is_tr = t60 < TRANS_T60

    md = {"f": f[~is_tr], "t60": t60[~is_tr], "a": a[~is_tr], "ph": ph[~is_tr]}
    tr = {"f": f[is_tr], "t60": t60[is_tr], "a": a[is_tr], "ph": ph[is_tr]}
    if refine and len(md["f"]):
        t_new, t60b, xb, gc, gt = M.refine(x, sr, md["f"], md["t60"], md["a"])
        md["t60"] = t_new
        if np.any(xb < 100.0):
            md["t60b"], md["xb"] = t60b, xb
            md["a"] = md["a"] / (1.0 + 10.0 ** (-xb / 20.0))
        if np.any(gc != 0.0):
            md["gc"], md["gt"] = gc, gt
    inst = {"kind": "event", "contact": contact, "dur": n / sr,
            "modes": {k: np.asarray(v, dtype=float).tolist() for k, v in md.items()},
            "trans": {k: np.asarray(v, dtype=float).tolist() for k, v in tr.items()}}
    det = core.render_event(inst, n, sr, np.random.default_rng(0), vary=0.0, channels=1, parts=("modes", "trans"))
    r = x - det
    ex, er = float(np.sum(x**2)), float(np.sum(r**2))
    if er > ex:  # components that add energy when subtracted describe nothing
        for part in ("modes", "trans"):
            inst[part] = {"f": [], "t60": [], "a": [], "ph": []}
        md, tr, r, er, det = inst["modes"], inst["trans"], x, ex, np.zeros(n)
    inst["resid"] = fit_residual(r, sr, noise, bands)
    if offset and pre_db > -30.0:
        inst["lead"] = offset / sr
        inst["hits"] = [[0.0, float(min(pre_db, 0.0))]]
    inst["dur"] = (n + offset) / sr
    diag = {"peak": peak, "offset": int(offset), "modes": int(len(md["f"])), "trans": int(len(tr["f"])),
            "resid_db": 10 * np.log10(max(er, 1e-20) / max(ex, 1e-20)),
            "modal_db": 10 * np.log10(max(float(np.sum(det**2)), 1e-20) / max(ex, 1e-20))}
    return inst, diag


def significant(r: np.ndarray, sr: int, f, t60, a, snr_db: float = 12.0) -> np.ndarray:
    """Which damped sinusoids stand out of the residual `r`: energy a^2 / (4 alpha)
    at least `snr_db` over the residual's energy in the mode's own bandwidth
    (alpha / pi Hz), read from the residual's spectrum a sixth of an octave
    either side."""
    N = core.fast_len(len(r))
    esd = 2.0 * np.abs(np.fft.rfft(r, N)) ** 2 / sr**2  # amplitude^2 s / Hz
    fr = np.fft.rfftfreq(N, 1.0 / sr)
    cs = np.r_[0.0, np.cumsum(esd)]
    out = np.ones(len(f), dtype=bool)
    for i in range(len(f)):
        al = LN1000 / max(float(t60[i]), 1e-4)
        i0, i1 = np.searchsorted(fr, [f[i] * 2 ** (-1 / 6), f[i] * 2 ** (1 / 6)])
        i1 = max(i1, i0 + 4)
        dens = (cs[min(i1, len(esd))] - cs[min(i0, len(esd) - 1)]) / max(min(i1, len(esd)) - i0, 1)
        bw = max(al / np.pi, 2.0 * sr / len(r))
        out[i] = a[i] ** 2 / (4.0 * al) > dens * bw * 10 ** (snr_db / 10)
    return out


def _resynth(f, t60, a, ph, sr, n, ramp):
    y = core.modal_bank(f, t60, a, ph, sr, n)
    k = min(ramp, n)
    y[:k] *= core._ramp(ramp)[:k]
    return y


def strip(inst: dict, part: str) -> dict:
    """The instance without one of its parts (for ablations)."""
    out = {k: v for k, v in inst.items() if k != part}
    return out
