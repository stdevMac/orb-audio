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


GATE_DB = 8.0  # a residual band is followed down to this far above the recording's background
PEAK_DB = 12.0  # and is kept only when its onset stands this far above it
T60_MAX = 5.0  # s, the longest decay a noise band of an event may have
MODE_T60_MAX = 6.0  # s, the longest ring of a partial (ten seconds on, an event is under -90 dB)
SNR_PROTO = 35.0  # dB: an event must stand this far over its recording's background to be a prototype
SNR_STATS = 20.0  # dB: ... and this far to count in a spread
# a later contact on the same object (a bounce, the next grains of a step, the second slap of a splash)
LATER_START = 0.03  # s after the main contact: before it, a rise is the main contact's own attack
LATER_RISE_DB = 6.0  # the 5 ms level rises this much within 15 ms ...
LATER_ABOVE_DB = 3.0  # ... and this far over the 15 ms before the rise began ...
LATER_WITHIN_DB = 30.0  # ... to within this of the event's loudest frame ...
LATER_OVER_DB = 3.0  # ... and above what the fit of the main contact holds there
LATER_MAX = 4  # at most this many (each is one more render of the contact)


def later_contacts(x: np.ndarray, fit: np.ndarray | None, sr: int) -> list[tuple[float, float]]:
    """The contacts after the main one that the fit of the main one does not
    hold: [(t s after the main contact, level dB re the main contact)]. A
    later contact is where the recording's 5 ms level rises LATER_RISE_DB
    within 15 ms, LATER_ABOVE_DB over the 15 ms before that rise began (a
    ring of close partials beats: its level climbs out of each null by more
    than LATER_RISE_DB, but only back to where it was before the null; a new
    contact climbs over it), to within LATER_WITHIN_DB of its loudest frame
    and LATER_OVER_DB above the fit's level there; its level is the power the
    recording has over the fit in the 15 ms from the rise, against the fit's
    own first 15 ms (a hit rendered at that level re-plays the main contact,
    softer). Contacts are at least 20 ms apart. With no fit: the recording's
    own later rises (levels 0)."""
    hop = max(1, int(0.005 * sr))
    n = (len(x) if fit is None else min(len(x), len(fit))) // hop
    if n < 8:
        return []
    px = (np.asarray(x[: n * hop], dtype=float) ** 2).reshape(n, hop).mean(axis=1) + 1e-20
    if fit is None:
        pf = np.full(n, 1e-20)
    else:
        pf = (np.asarray(fit[: n * hop], dtype=float) ** 2).reshape(n, hop).mean(axis=1) + 1e-20
    L, Lf = 10.0 * np.log10(px), 10.0 * np.log10(pf)
    top, ref = float(L.max()), float(pf[:3].mean())
    out = []
    i = max(3, int(round(LATER_START * sr / hop)))
    while i < n and len(out) < LATER_MAX:
        lo = i - 3 + int(np.argmin(L[i - 3 : i]))
        if (L[i] > top - LATER_WITHIN_DB and L[i] - L[lo] > LATER_RISE_DB and L[i] - Lf[i] > LATER_OVER_DB
                and L[i] - L[max(0, lo - 3) : lo].max(initial=-400.0) > LATER_ABOVE_DB):
            j = lo + 1  # the first frame of the rise
            ex = float(px[j : j + 3].mean() - pf[j : j + 3].mean())
            if ex > 0.0:
                out.append((j * hop / sr, float(np.clip(10.0 * np.log10(ex / ref), -40.0, 0.0))))
            i = j + 4
        else:
            i += 1
    return out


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
    dead = (-140.0, 0.05, 60.0, 0.05)
    if len(t) < 8:
        return dead
    dt = float(t[1] - t[0])
    w = max(1, int(0.004 / dt))
    sm = np.convolve(e, np.ones(w) / w, mode="same")
    pk = int(np.argmax(sm[: max(2, int(0.05 / dt))]))
    # nothing of the recording's own background goes into a preset: a band counts only where it
    # stands PEAK_DB over the background, and it is followed only down to GATE_DB over it
    gate = max(noise * 10.0 ** (GATE_DB / 10.0), sm[pk] * 1e-7)
    if noise > 0.0 and sm[pk] < noise * 10.0 ** (PEAK_DB / 10.0):
        return dead
    under = np.nonzero(sm[pk:] < gate)[0]
    end = pk + (int(under[0]) if len(under) else len(e) - pk)
    if noise > 0.0 and not len(under) and (len(sm) - pk) * dt > 0.25:
        # it never came down to the gate: a band that has not fallen 6 dB by the end of the
        # event is not decaying at all (a hum, a hiss), and is left out
        last = float(np.mean(sm[-2 * w :]))
        if last > 0.25 * sm[pk]:
            return dead
    end = max(end, min(len(e), pk + 6))
    span_db = 10.0 * np.log10(max(sm[pk], 1e-300) / max(gate, 1e-300))  # what can be seen of the decay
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
            # ... and a second stage must be seen for 8 dB of its own above the gate
            if rms2 < 0.5 * rms1 and rms1 - rms2 > 0.08 and ka > 1.5 * kb and xb <= min(30.0, span_db - 8.0):
                out = (float(10 * np.log10(max(np.exp(lp), 1e-14))), float(2 * LN1000 / ka), float(xb), float(2 * LN1000 / kb))
    # the shape is the fit's; the level is set so that the band holds exactly the measured energy
    lv, ta, xb, tb = out
    model = float(_edc_model([0.0, np.log(2 * LN1000 / ta), xb, np.log(2 * LN1000 / tb)], 0.0, T))
    if model > 0:
        lv = float(10 * np.log10(max(edc[0] / model, 1e-14)))
    # no decay is drawn out further than it was seen: what was followed over `span_db` in
    # T seconds does not get a T60 beyond that slope (with a quarter to spare), nor beyond T60_MAX
    cap = min(T60_MAX, 1.25 * 60.0 * T / max(min(span_db, 60.0), 6.0)) if noise > 0.0 else T60_MAX
    return lv, min(ta, cap), xb, min(tb, cap)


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
    lv, t1, xb, t2 = cap_resid(lv, t1, xb, t2, noise, len(r) / sr)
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


def _fit_one(x: np.ndarray, sr: int, noise: np.ndarray | None = None, max_modes: int = 40, max_trans: int = 8,
             bands: int = core.N_BANDS, pmax: int = 14, refine: bool = True, min_db: float = -60.0,
             snr_db: float = 12.0, attack: bool = True, _sub: bool = False, _span: int | None = None):
    """`fit_event` of one contact (and the lighter touch before it). `_span`:
    the samples the event runs after the main contact when `x` is only its
    first stretch (the decays are capped by what that long can show)."""
    x = np.asarray(x, dtype=float)
    peak = float(np.abs(x).max())
    if peak <= 0:
        raise ValueError("silent event")
    x = x / peak
    noise_in = noise  # (as given: at the recording's scale)
    noise = None if noise is None else np.asarray(noise, dtype=float) / peak**2
    x_all = x
    # one event is one contact: when the loudest contact comes after a lighter touch (a knuckle
    # that brushes before it knocks, a latch before the door), the fit starts at the loud one and
    # `diag["offset"]` says how many samples before it were left out
    offset = 0 if _sub else main_onset(x, sr)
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
    span = n if _span is None else max(n, int(_span))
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
        if noise is not None and np.any(noise > 0):
            # a partial that does not start PEAK_DB over the background of its band is the room's
            # hum, not the object
            fcs = core.band_centers(len(noise))
            nb = np.argmin(np.abs(core.hz_to_erb(np.asarray(f))[:, None] - core.hz_to_erb(fcs)[None, :]), axis=1)
            keep &= 0.5 * a**2 > noise[nb] * 10.0 ** (PEAK_DB / 10.0)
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
    cap_modes(md, noise, span / sr)
    inst ={"kind": "event", "contact": contact, "dur": n / sr,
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
    if attack:
        fit_attack(x, inst, sr)
    if offset and pre_db > -30.0 and not _sub:
        # the lighter contact before the main one is an event of its own: fitted on its own
        # stretch, kept at its own level (a contact too short to fit is the main one again, softer)
        inst["lead"] = offset / sr
        inst["hits"] = [[0.0, float(min(pre_db, 0.0))]]
        pre = x_all[:offset]
        try:
            sub, sd = fit_event(pre, sr, noise_in, max_modes=12, max_trans=4, bands=bands, pmax=pmax, refine=False,
                                attack=attack, _sub=True)
            g = sd["peak"]  # (x_all is at the main contact's scale)
            for part in ("modes", "trans"):
                sub[part]["a"] = (np.asarray(sub[part]["a"], dtype=float) * g).tolist()
            sub["resid"]["lv"] = (np.asarray(sub["resid"]["lv"], dtype=float) + 20.0 * np.log10(max(g, 1e-9))).tolist()
            # its ring stops being followed where the main contact begins: it is damped there
            sub["dur"] = offset / sr
            inst["hits"] = [[0.0, sub]]
        except (ValueError, IndexError, np.linalg.LinAlgError):
            pass
    inst["dur"] = (span + offset) / sr
    snr = float("inf")
    if noise is not None and float(np.sum(noise)) > 0:
        k = min(n, int(0.05 * sr))
        snr = 10 * np.log10(max(float(np.mean(x[:k] ** 2)), 1e-20) / float(np.sum(noise)))
    diag = {"peak": peak, "offset": int(offset), "modes": int(len(md["f"])), "trans": int(len(tr["f"])),
            "resid_db": 10 * np.log10(max(er, 1e-20) / max(ex, 1e-20)),
            "modal_db": 10 * np.log10(max(float(np.sum(det**2)), 1e-20) / max(ex, 1e-20)),
            "snr": float(min(snr, 120.0))}
    return inst, diag


def _render_at(inst: dict, n: int, offset: int, sr: int) -> np.ndarray:
    """A fit rendered as `fit_event` was given its clip (n samples, the main contact at `offset`)."""
    at = 0 if inst.get("lead") else offset
    y = np.zeros(n)
    y[at:] = core.render_event(inst, n - at, sr, np.random.default_rng(0), vary=0.0, channels=1)
    return y


def fit_event(x: np.ndarray, sr: int, noise: np.ndarray | None = None, max_modes: int = 40, max_trans: int = 8,
              bands: int = core.N_BANDS, pmax: int = 14, refine: bool = True, min_db: float = -60.0,
              snr_db: float = 12.0, attack: bool = True, later_hits: bool = True, _sub: bool = False):
    """Fit one event. `x` starts at the onset (sample 0) and runs to the end
    of the event; `noise` is the recording's background band power
    (`segment.noise_floor`). Returns (instance, diagnostics).

    The instance is normalised to a peak of 1; `diag["peak"]` is the
    recording's own peak.

    `later_hits`: the contacts after the main one (a coin's bounces, a
    step's next grains, a splash's second slap) are hits of the main contact
    again, at their own times and levels (`later_contacts`), kept when the
    event is nearer the recording with them (log-mel distance). A fit made
    with them in the clip holds them as a longer or beating ring (phase 3:
    0 to 1 onsets in the fits of coins, metal hits and splashes, 2 to 3 in
    their recordings), so the main contact is also fitted on the stretch
    before the first of the recording's own later rises, and the nearer of
    the two is kept. `diag["later"]` is how many were added."""
    kw = dict(noise=noise, max_modes=max_modes, max_trans=max_trans, bands=bands, pmax=pmax, refine=refine,
              min_db=min_db, snr_db=snr_db, attack=attack)
    inst, diag = _fit_one(x, sr, _sub=_sub, **kw)
    if _sub or not later_hits:
        return inst, diag
    from . import metrics

    x = np.asarray(x, dtype=float)
    off = int(diag["offset"])
    seg = x[off:]
    tries = [(inst, diag)]
    rise = later_contacts(seg, None, sr)
    if rise:
        k = off + int(round(rise[0][0] * sr))
        try:
            s_inst, s_diag = _fit_one(x[:k], sr, _span=len(seg), **kw)
            if int(s_diag["offset"]) == off:
                tries.append((s_inst, s_diag))
        except (ValueError, IndexError, np.linalg.LinAlgError):
            pass
    best = None
    for ti, td in tries:
        y = _render_at(ti, len(x), off, sr) * td["peak"]
        d = metrics.logmel_distance(x, y, sr)
        if best is None or d < best[0]:
            best = (d, ti, td, [])
        cand = later_contacts(seg, y[off:], sr)
        lead = float(ti.get("lead", 0.0))
        for j in range(1, len(cand) + 1):
            later = [[lead + float(t), float(db)] for t, db in cand[:j]]
            tj = dict(ti, hits=list(ti.get("hits", [])) + later)
            d = metrics.logmel_distance(x, _render_at(tj, len(x), off, sr) * td["peak"], sr)
            if d < best[0]:
                best = (d, tj, td, later)
    _, inst, diag, later = best
    diag = dict(diag, later=len(later))
    return inst, diag


RESID_T60_MAX = 4.0  # s: no band of noise rings longer than this (what does is the room or the floor)


def cap_resid(lv, t1, xb, t2, noise, T: float):
    """Keep the recording's background out of the residual's decays, as
    `cap_modes` does for the partials: a band is not slower than what `T`
    seconds above its floor can show (a quarter to spare), a late stage that
    would begin less than GATE_DB over the floor is the floor and is dropped,
    and nothing is slower than RESID_T60_MAX. Returns lists (lv, t1, xb, t2)."""
    lv, t1, xb, t2 = (np.asarray(v, dtype=float).copy() for v in (lv, t1, xb, t2))
    t1 = np.minimum(t1, RESID_T60_MAX)
    t2 = np.minimum(t2, RESID_T60_MAX)
    if noise is not None and np.any(np.asarray(noise) > 0):
        nz = 10.0 * np.log10(np.maximum(np.asarray(noise, dtype=float), 1e-20))
        span = np.clip(lv - nz, 6.0, 60.0)
        t1 = np.minimum(t1, 1.25 * 60.0 * T / span)
        left = span - xb
        gone = (xb < 59.0) & (left < GATE_DB)
        xb = np.where(gone, 60.0, xb)
        t2 = np.where(gone, t1, np.minimum(t2, 1.25 * 60.0 * T / np.maximum(left, 6.0)))
    t2 = np.maximum(t2, t1)
    return lv.tolist(), t1.tolist(), xb.tolist(), t2.tolist()


def tail_check(inst: dict, sr: int, seed: int = 0) -> dict:
    """Does a fitted event end in silence? Rendered for 12 s at a peak of 1:
    `tail_db` is the peak level from 9.75 to 10 s (dBFS; must be under -90),
    `hiss` is True when the residual alone holds, for a second anywhere
    after the onset, a level above -85 dBFS that falls by less than 6 dB / s
    (a stationary floor taken over from the recording)."""
    n = 12 * sr
    y = core.render_event(inst, n, sr, np.random.default_rng(seed), vary=0.0, channels=1)
    pk = max(float(np.abs(y).max()), 1e-12)
    tail = 20 * np.log10(max(float(np.abs(y[int(9.75 * sr) : 10 * sr]).max()) / pk, 1e-10))
    r = core.render_event(inst, n, sr, np.random.default_rng(seed), vary=0.0, channels=1, parts=("resid",)) / pk
    k = int(0.1 * sr)
    lv = 10 * np.log10(np.mean(r[: (len(r) // k) * k].reshape(-1, k) ** 2, axis=1) + 1e-20)
    hiss, tt = False, 0.1 * np.arange(10)
    for i in range(1, len(lv) - 10):  # a second that stays over -85 dBFS and falls by less than 6 dB
        w = lv[i : i + 10]
        if w.min() > -85.0 and np.polyfit(tt, w, 1)[0] > -6.0:
            hiss = True
            break
    return {"tail_db": float(tail), "hiss": bool(hiss), "ok": bool(tail < -90.0 and not hiss)}


def cap_modes(md: dict, noise, T: float) -> None:
    """Keep the recording's background out of the modes' decays (in place).
    A partial is followed only while it stands over the noise of its band: a
    late decay stage that would begin under that is the noise floor itself
    and is dropped, and no decay is slower than what `T` seconds above the
    floor can show (a quarter to spare), nor than MODE_T60_MAX."""
    if not len(md["f"]):
        return
    t60 = np.minimum(np.asarray(md["t60"], dtype=float), MODE_T60_MAX)
    a = np.abs(np.asarray(md["a"], dtype=float))
    span = np.full(len(t60), 60.0)
    known = noise is not None and np.any(np.asarray(noise) > 0)
    if known:
        fcs = core.band_centers(len(noise))
        nb = np.argmin(np.abs(core.hz_to_erb(np.asarray(md["f"], dtype=float))[:, None] - core.hz_to_erb(fcs)[None, :]), axis=1)
        # (a partial is narrower than its band: it is followed some 10 dB into the band's noise)
        span = np.clip(10.0 * np.log10(np.maximum(0.5 * a**2, 1e-20) / np.maximum(np.asarray(noise)[nb], 1e-20)) + 10.0,
                       6.0, 60.0)
        t60 = np.minimum(t60, 1.25 * 60.0 * T / span)
    md["t60"] = t60
    if "t60b" in md:
        xb = np.asarray(md["xb"], dtype=float)
        tb = np.minimum(np.asarray(md["t60b"], dtype=float), MODE_T60_MAX)
        if known:
            left = span - xb  # dB of the late stage that stand over the floor
            gone = (xb < 100.0) & (left < GATE_DB)
            md["a"] = np.where(gone, np.asarray(md["a"], dtype=float) * (1.0 + 10.0 ** (-xb / 20.0)), md["a"])
            xb = np.where(gone, 120.0, xb)
            tb = np.where(gone, t60, np.minimum(tb, 1.25 * 60.0 * T / np.maximum(left, 6.0)))
        md["xb"], md["t60b"] = xb, np.maximum(tb, t60)


def fit_attack(x: np.ndarray, inst: dict, sr: int, seeds=(0, 1, 2), span: float = 0.3) -> None:
    """Set the onset of the residual of `inst` (in place) by analysis by
    synthesis: `atk` (its rise) and an onset burst `pk` dB with time constant
    `tp` are chosen so that renders of the whole event rise like the
    recording `x` does (10-90 % rise time, median over noise draws) and have
    its envelope over the first 30 ms."""
    from . import metrics

    rs = inst.get("resid")
    m = min(len(x), int(span * sr))
    if not rs or m < int(0.02 * sr) or max(rs["lv"]) <= -130.0:
        return
    k = max(2, int(0.0005 * sr))
    ker = np.ones(k) / k
    head = slice(0, min(m, int(0.03 * sr)))
    ex = np.convolve(np.abs(x[:m]), ker, mode="same")
    eps = 1e-3 * max(float(ex.max()), 1e-9)
    rx = metrics.rise_time(x[:m], sr)
    base = {"kind": "event", "contact": inst["contact"], "modes": inst.get("modes"), "trans": inst.get("trans")}
    det = core.render_event(base, m, sr, np.random.default_rng(0), vary=0.0, channels=1, parts=("modes", "trans"))
    best, best_c = None, np.inf
    shapes = ((0.0, 0.002), (4.0, 0.0015), (8.0, 0.0015), (12.0, 0.0015), (4.0, 0.005), (8.0, 0.005), (12.0, 0.005))
    for atk in np.geomspace(0.0002, 0.04, 8):
        for pk, tp in shapes:
            cand = {**rs, "atk": float(atk), "pk": pk, "tp": tp}
            errs, envs = [], []
            for s in seeds:
                y = det + core.render_event({"kind": "event", "contact": inst["contact"], "resid": cand}, m, sr,
                                            np.random.default_rng(s), vary=0.0, channels=1, parts=("resid",))
                errs.append(abs(metrics.rise_time(y, sr) - rx))
                envs.append(np.convolve(np.abs(y), ker, mode="same"))
            ed = float(np.mean(np.abs(20 * np.log10((np.mean(envs, axis=0)[head] + eps) / (ex[head] + eps)))))
            # ms of rise error + half the envelope error in dB; a burst has to pay for itself
            c = 1000.0 * float(np.median(errs)) + 0.5 * ed + 0.02 * pk
            if c < best_c:
                best, best_c = cand, c
    rs["atk"] = best["atk"]
    if best["pk"] > 0.0:
        rs["pk"], rs["tp"] = best["pk"], best["tp"]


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


RENV_FLOOR_DB = 3.0  # a stored cell must stand this far over the recording's floor (then the floor is taken out)


def renv_power(r: np.ndarray, sr: int, bands: int, hop: float) -> np.ndarray:
    """(bands, frames) mean band power of `r` over frames of `hop` s (the units
    of `band_envelopes` and `core.resid_envelope`)."""
    F = max(1, int(np.ceil(len(r) / (hop * sr))))
    P = np.zeros((bands, F))
    for b, (t, e) in enumerate(band_envelopes(r, sr, bands)):
        k = np.minimum((t / hop).astype(int), F - 1)
        cnt = np.bincount(k, minlength=F)
        P[b] = np.bincount(k, weights=e, minlength=F) / np.maximum(cnt, 1)
        if (cnt == 0).any():  # a band slower than the frames: hold its last value
            idx = np.maximum.accumulate(np.where(cnt > 0, np.arange(F), 0))
            P[b] = P[b][idx]
    return P


def fit_renv(x: np.ndarray, inst: dict, peak: float, at: int, sr: int, floor: np.ndarray, bands: int = 80,
             hop: float = 0.008) -> dict:
    """The stored residual envelope (`core` "renv") of a fitted event: the
    band power of the recording `x` less the event's modes and transient
    wavelets (rendered at `at`, the instance at peak `peak`), from `at` to the
    end, normalised to the instance's peak of 1. `floor` is the recording's
    stationary background per band at `bands` bands (`segment.noise_floor`,
    the quietest fifth of its frames): it is subtracted, and a cell that does
    not stand RENV_FLOOR_DB over it is stored silent, so that the floor of the
    recording is never rendered."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    det = core.render_event(inst, n, sr, np.random.default_rng(0), vary=0.0, at=at, channels=1,
                            parts=("modes", "trans")) * peak
    P = renv_power((x - det)[at:], sr, bands, hop) / peak**2
    fl = np.asarray(floor, dtype=float)[:, None] / peak**2
    P = np.where(P > fl * 10.0 ** (RENV_FLOOR_DB / 10.0), P - fl, 0.0)
    return core.renv_encode(P, hop)
