"""The rotary engine: machines driven by a turning shaft (engines, fans, drills,
motors, vacuums, saws, mowers, blenders, dryers, toothbrushes, rotors).

The model, every number of which is fitted per family from open recordings
(`orb.fit.rotary`, presets in `render/fits/rotary/`):

shaft     a speed trajectory r(t) (1 = the family's typical speed): the target
          set by the controls (speed / rpm, start, stop, revs, load) followed
          with first-order inertia, rising and falling at the fitted time
          constants. f0(t) = f_nom r(t), plus slow drift and cycle-to-cycle
          jitter (each cycle's period drawn anew).
harmonics k f0(t) for k <= 64, each at body(k f0) + source(k) + gain law(r)
          + tilt law(r): the body envelope is fixed in frequency (housing
          modes stay put while the harmonics sweep through them) and the
          order profile moves with the shaft. Each cycle's level varies
          (firing / commutation spread); harmonic phases are the fitted ones,
          so the waveform keeps its shape (a firing pulse, a blade pass).
whine     order-locked partials at non-integer orders (gear mesh, a second shaft).
noise     ERB bands at the fitted noise-to-harmonic ratio, growing with speed
          and shifting up with it, pulsing with the cycle (fitted depth and
          phase per band and cycle harmonic) and wandering slowly (fitted
          modulation spectrum, four band groups).
load      a bite (drill into a board, saw into wood) slows the shaft by the
          fitted droop and changes level and tilt by the fitted amounts.

numpy only: this module runs in the browser (Pyodide). Contract:
`render(name_or_params, n, sr, rng, **controls) -> (n, 2) float64`.
"""

from __future__ import annotations

import numpy as np

from ..fits.rotary import PRESETS
from . import core

CR = 200.0  # control rate (Hz) of the speed / level trajectories
K_MAX = 64
GROUP_EDGES = (300.0, 1500.0, 5000.0)
MOD_RATES = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
GRAIN_TOP = 1500.0  # Hz: noise bands below waver on their own by the preset's `grain` (dB^2, 2-20 Hz)
GRAIN_MAX = 60.0
RAMPS = ("auto", "steady", "start", "stop", "start_stop", "rev")
NOISE_SHIFT = 0.5  # octaves the noise spectrum moves per octave of speed: the prior where a family has no clip that changes speed (preset "nshift" when fitted; "handset" lists it otherwise)
COAST_DB_OCT = 15.0  # unpowered spin-down, dB per octave of speed: the prior (fan affinity law) where a family has no recorded stop (preset "coast" when fitted)
# s: once the drive is off (a stop) a firing source stops firing (ignition cut, commutation
# off): its pulses and the noise pulsing with them die out with this time constant while the
# shaft coasts on; the prior (no clip isolates the cut). Without it the pulses followed the
# shaft down through 20-2 Hz and were heard as a bass throb (mod_g0 ~95 against 7 real).
FIRE_TAU = 0.08
NZ_CAL = 1.0  # band power of `Bank` noise per unit amplitude^2 (checked in tests/test_rotary.py)
EDGE = 0.005  # s of raised-cosine fade at the buffer's ends
# the engine's ceiling: no rendered sample passes it at any control or vary setting. The
# level law keeps the RMS of every instance at the reference (the realised spectrum is the
# one normalised, tilt draws and whine lines included) and the fitted headroom keeps the
# typical settings under orb.fit.rotary.HEAD_PEAK; a render that would still pass the
# ceiling (the speed law at rpm far above the fitted range, level > 1) is lowered as a
# whole by one static gain: never a clip, the waveform and crest are untouched.
CEILING = 0.99


def _curve(v, tc: np.ndarray, name: str, lo: float, hi: float) -> np.ndarray | None:
    """A control as a value per control time: a number, or [(t, value), ...] breakpoints."""
    if v is None:
        return None
    if np.isscalar(v):
        out = np.full(len(tc), float(v))
    else:
        pts = np.asarray(v, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 2 or not len(pts):
            raise ValueError(f"{name}: a number or a sequence of (t, value) pairs")
        o = np.argsort(pts[:, 0], kind="stable")
        out = np.interp(tc, pts[o, 0], pts[o, 1])
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name}: not finite")
    return np.clip(out, lo, hi)


def _speed_to_r(p: dict, s: np.ndarray) -> np.ndarray:
    """speed 0..1 -> r: 0 is stopped, 0.5 the family's typical speed, 1 its top (fitted range)."""
    lo = min(np.log2(p["f_lo"] / p["f0"]), -0.3) - 0.2
    hi = max(np.log2(p["f_hi"] / p["f0"]), 0.4) + 0.1
    r = 2.0 ** np.interp(s, [0.05, 0.5, 1.0], [lo, 0.0, hi])
    u = np.clip(s / 0.05, 0.0, 1.0)
    return r * u * u * (3.0 - 2.0 * u)


def _smooth_steps(tc: np.ndarray, spans, edge: float = 0.05) -> np.ndarray:
    """1 inside each (start, end) span, 0 outside, with raised-cosine edges of `edge` s."""
    out = np.zeros(len(tc))
    for a, b in spans:
        u = np.minimum(np.clip((tc - a) / edge + 0.5, 0, 1), np.clip((b - tc) / edge + 0.5, 0, 1))
        out = np.maximum(out, 0.5 - 0.5 * np.cos(np.pi * u))
    return out


def _lowpass_noise(rng: np.random.Generator, m: int, rate: float, cr: float) -> np.ndarray:
    """Unit-variance noise with a one-pole spectrum of corner `rate` Hz on a grid of rate `cr`."""
    g = rng.standard_normal(m + int(4 * cr / max(rate, 1e-3)) + 1)
    a = np.exp(-2.0 * np.pi * max(rate, 1e-3) / cr)
    # one-pole filter by FFT convolution with a truncated exponential (no python loop)
    L = len(g)
    h = a ** np.arange(L)
    y = np.fft.irfft(np.fft.rfft(g, 2 * L) * np.fft.rfft(h, 2 * L), 2 * L)[L - m : L]
    s = float(np.std(y))
    return y / s if s > 0 else y


def _band_noise_curve(rng: np.random.Generator, m: int, cr: float, var: np.ndarray, skip_below: float = 0.0) -> np.ndarray:
    """A level curve (dB) whose variance per octave band of modulation rate is `var` (dB^2)."""
    if m < 8 or not np.any(var > 0):
        return np.zeros(m)
    S = np.fft.rfft(rng.standard_normal(m))
    f = np.fft.rfftfreq(m, 1.0 / cr)
    out = np.zeros(m)
    for c, v in zip(MOD_RATES, var):
        if v <= 0 or c < skip_below or c * np.sqrt(2) > 0.5 * cr:
            continue
        sel = (f >= c / np.sqrt(2)) & (f < c * np.sqrt(2))
        if not sel.any():
            continue
        y = np.fft.irfft(np.where(sel, S, 0.0), m)
        s = float(np.std(y))
        if s > 0:
            out += y / s * np.sqrt(v)
    return out


GRAIN_NF, GRAIN_HOP = 2048, 512  # the grain mask's STFT (Hann, 75 % overlap)


def _grain_mask(rng: np.random.Generator, n: int, sr: int, tc: np.ndarray, var: float) -> np.ndarray:
    """Per-frame gains (frames x low bins) of the grain: one independent level curve per
    third-octave band from 25 Hz to GRAIN_TOP, variance `var` (dB^2) spread over the
    2-16 Hz rate octaves, mean power 1; between band centres in log frequency, faded
    out over the third octave above GRAIN_TOP."""
    cen = 25.0 * 2.0 ** (np.arange(0, 40) / 3.0)
    cen = cen[cen <= GRAIN_TOP]
    split = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0]) * var / 4.0
    m = len(tc)
    C = np.array([_band_noise_curve(rng, m, CR, split) for _ in cen]) - var * np.log(10.0) / 20.0
    nfr = (n + GRAIN_NF) // GRAIN_HOP + 1
    tf = (np.arange(nfr) * GRAIN_HOP - GRAIN_NF // 2) / sr
    Cf = np.array([np.interp(tf, tc, c) for c in C])  # bands x frames (dB)
    f = np.fft.rfftfreq(GRAIN_NF, 1.0 / sr)
    kb = int(np.searchsorted(f, GRAIN_TOP * 2.0 ** (1.0 / 3.0))) + 1
    lf = np.log2(np.maximum(f[:kb], 1.0))
    lc = np.log2(cen)
    j = np.clip(np.searchsorted(lc, lf) - 1, 0, len(cen) - 2)
    w = np.clip((lf - lc[j]) / (lc[j + 1] - lc[j]), 0.0, 1.0)
    D = Cf[j].T * (1.0 - w) + Cf[j + 1].T * w  # frames x bins (dB)
    fade = np.clip(1.0 - 3.0 * np.log2(np.maximum(f[:kb], 1.0) / GRAIN_TOP), 0.0, 1.0)
    return 10.0 ** (D * fade[None, :] / 20.0)


def _apply_mask(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """`x` through an STFT gain `mask` (frames x low bins; higher bins pass), overlap-add."""
    n, nf, hop = len(x), GRAIN_NF, GRAIN_HOP
    win = np.hanning(nf + 1)[:nf]
    nfr = mask.shape[0]
    xp = np.zeros((nfr - 1) * hop + nf)
    xp[nf // 2 : nf // 2 + n] = x
    idx = np.arange(nfr)[:, None] * hop + np.arange(nf)[None, :]
    X = np.fft.rfft(xp[idx] * win[None, :], axis=1)
    X[:, : mask.shape[1]] *= mask
    y = np.fft.irfft(X, nf, axis=1) * win[None, :]
    q = nf // hop
    L = (nfr + q) * hop
    out = np.zeros(L + nf)
    ws = np.zeros(L + nf)
    for r in range(q):  # frames r, r + q, ... do not overlap: add them as one strip
        fr = y[r::q]
        a = r * hop
        out[a : a + fr.size] += fr.ravel()
        ws[a : a + fr.size] += np.tile(win**2, len(fr))
    out = out[: len(xp)] / np.maximum(ws[: len(xp)], 1e-3)
    return out[nf // 2 : nf // 2 + n]


def schedule(p: dict, T: float, tc: np.ndarray, ramp: str, crng: np.random.Generator, load_c: np.ndarray | None):
    """(target speed multiplier, gate, load, rev spans) on the control grid for a ramp mode."""
    sc = p["sched"]
    m = len(tc)
    start = stop = False
    nrev = 0
    if ramp == "auto":
        if p.get("event"):
            start = bool(crng.random() < sc["start"])
            stop = bool(crng.random() < sc["stop"])
            nrev = int(crng.poisson(min(sc["rev_rate"], 0.5) * T))
    elif ramp == "start":
        start = True
    elif ramp == "stop":
        stop = True
    elif ramp == "start_stop":
        start = stop = True
    elif ramp == "rev":
        nrev = 1
    gate = np.ones(m)
    t_on = float(np.clip(0.08 * T, 0.03, 0.4)) if start else 0.0
    if start:
        gate[tc < t_on] = 0.0
    tau_dn = float(p["tau_dn"])
    if stop:
        lead = min(6.0 * tau_dn + 0.1, 0.55 * T)
        t_off = max(T - lead, t_on + 0.35 * (T - t_on))
        gate[tc >= t_off] = 0.0
        # a stop ends silent inside the buffer: a coast longer than the time left is compressed
        tau_dn = min(tau_dn, max((T - t_off - 0.1) / 6.0, 0.02))
    mult = np.zeros(m)
    spans = []
    if nrev:
        live = np.nonzero(gate > 0)[0]
        a0 = tc[live[0]] if len(live) else 0.0
        a1 = tc[live[-1]] if len(live) else T
        for i in range(nrev):
            ln = float(np.clip(sc["rev_len"] * crng.uniform(0.6, 1.4), 0.2, 0.4 * T))
            if ramp == "rev":
                t0 = a0 + 0.25 * (a1 - a0)
                h = max(sc["rev_oct"], 0.7)
            else:
                t0 = float(crng.uniform(a0, max(a0, a1 - ln - 0.3)))
                h = float(np.clip(sc["rev_oct"] + sc["rev_oct_sd"] * crng.standard_normal(), 0.35, 1.6))
            spans.append((t0, t0 + ln))
            mult = np.maximum(mult, h * _smooth_steps(tc, [(t0, t0 + ln)], 0.02))
    if load_c is None:
        load_c = np.zeros(m)
        if ramp == "auto" and p.get("event") and sc["bite_rate"] > 0.05:
            nb = int(crng.poisson(min(sc["bite_rate"], 0.6) * T))
            bites = []
            for _ in range(nb):
                ln = float(np.clip(sc["bite_len"] * crng.uniform(0.6, 1.6), 0.2, 0.5 * T))
                t0 = float(crng.uniform(0.0, max(0.0, T - ln)))
                bites.append((t0, t0 + ln))
            load_c = _smooth_steps(tc, bites, 0.08) * gate
    return 2.0**mult, gate, load_c, spans, tau_dn


def inertia(target: np.ndarray, dt: float, tau_up: float, tau_dn: float, rev_up: float, rev_dn: float, r0: float) -> np.ndarray:
    """First-order lag of the shaft speed toward `target`: rising and falling at
    their own time constants (the start-up / spin-down ones when the shaft is
    near standstill or the target is, the rev ones otherwise)."""
    m = len(target)
    out = np.empty(m)
    cur = float(r0)
    au, ad = 1.0 - np.exp(-dt / max(tau_up, 1e-3)), 1.0 - np.exp(-dt / max(tau_dn, 1e-3))
    bu, bd = 1.0 - np.exp(-dt / max(rev_up, 1e-3)), 1.0 - np.exp(-dt / max(rev_dn, 1e-3))
    for i in range(m):
        tg = target[i]
        if tg >= cur:
            cur += (tg - cur) * (au if cur < 0.5 * tg and tg > 0 and cur < 0.4 else bu)
        else:
            cur += (tg - cur) * (ad if tg < 0.05 else bd)
        out[i] = cur
    return out


def _env_lin(lg: np.ndarray, E: np.ndarray, f: np.ndarray) -> np.ndarray:
    """The body envelope (dB on the log grid `lg`) at frequencies `f`."""
    return np.interp(np.log(np.clip(f, 1e-3, None)), lg, E)


PULSE_XF = 0.1  # cycles of crossfade at each end of a pulse (the pulses tile the cycle at typical speed)
TILT_SPLIT = 1000.0  # Hz: the pulse is made of a low and a high part so the tilt law can act per pulse
TW_RHO = 0.9  # lag-1 correlation of the slow timing wander (~10 cycles)
# probabilities of the fitted per-cycle peak quantiles (preset pulse "pq", "pqh": dB re median)
PQ_P = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999)


def _ar1(rng: np.random.Generator, m: int, rho: float) -> np.ndarray:
    """Unit-variance AR(1) sequence of length m with lag-1 correlation rho."""
    rho = float(np.clip(rho, -0.9, 0.9))
    e = rng.standard_normal(m)
    if m < 2 or abs(rho) < 1e-3:
        return e
    # y_i = rho y_(i-1) + sqrt(1 - rho^2) e_i, by FFT convolution with rho^k (no python loop)
    L = min(m, int(np.ceil(np.log(1e-6) / np.log(abs(rho)))) + 1)
    h = rho ** np.arange(L) * np.sqrt(1.0 - rho * rho)
    nf = 1 << int(np.ceil(np.log2(m + L)))
    return np.fft.irfft(np.fft.rfft(e, nf) * np.fft.rfft(h, nf), nf)[:m]


def pulse_template(amp: np.ndarray, ph: np.ndarray, f_nom: float, sr: int, split: float = TILT_SPLIT):
    """One firing pulse: the cycle-averaged waveform (harmonics `amp`, `ph` of
    f_nom) over one typical cycle plus PULSE_XF crossfades at both ends, cut at
    its quietest phase, as a low and a high part -> (lo, hi, start phase).
    Laid out every cycle at typical speed the pulses add up to the periodic
    waveform exactly; at other speeds they keep their shape (the body does
    not change size) and overlap or leave gaps."""
    k = np.arange(1, len(amp) + 1)
    P0 = sr / f_nom
    # the quietest phase of the waveform (smoothed over 1/16 cycle)
    u = np.arange(256) / 256.0
    s = (amp[None, :] * np.cos(2 * np.pi * k[None, :] * u[:, None] + ph[None, :])).sum(axis=1)
    e = np.convolve(np.r_[s[-8:], s, s[:8]] ** 2, np.ones(17) / 17.0, mode="valid")
    b0 = float(u[int(np.argmin(e))])
    c = PULSE_XF
    Lt = int(np.ceil((1.0 + 2.0 * c) * P0)) + 1
    uu = b0 - c + np.arange(Lt) / P0
    w = np.ones(Lt)
    up = (uu - (b0 - c)) / (2 * c)
    dn = (b0 + 1.0 + c - uu) / (2 * c)
    w = np.where(up < 1.0, 0.5 - 0.5 * np.cos(np.pi * np.clip(up, 0.0, 1.0)), w)
    w = np.where(dn < 1.0, 0.5 - 0.5 * np.cos(np.pi * np.clip(dn, 0.0, 1.0)), w)
    arg = 2 * np.pi * np.outer(uu, k) + ph[None, :]
    lo_k = (k * f_nom) < split
    lo = (np.cos(arg[:, lo_k]) * amp[lo_k]).sum(axis=1) * w
    hi = (np.cos(arg[:, ~lo_k]) * amp[~lo_k]).sum(axis=1) * w
    return lo, hi, b0 - c


def _pulse_train(pu: dict, phase: np.ndarray, ts: np.ndarray, tc: np.ndarray, fc_: np.ndarray, sr: int, n: int,
                 tmpl, f_nom: float, gain_db: np.ndarray, tilt_c: np.ndarray, run: np.ndarray,
                 rng: np.random.Generator, crng: np.random.Generator, spd_db: np.ndarray | None = None):
    """The firing source: one pulse per cycle at the shaft phase, each moved by
    its cylinder's timing offset plus a random one, scaled by its cylinder's
    level plus a correlated random one, by the speed and load laws and by the
    tilt law (per pulse, on the pulse's low and high parts).
    `spd_db` is the speed-law part of `gain_db` (dB per control time): below the
    typical speed a pulse never gets louder than it is at the typical speed.
    -> (signal, pulse times of phase 0, per-pulse linear gains)."""
    lo, hi, u0 = tmpl
    N = max(int(pu["n"]), 1)
    lv = np.asarray(pu["lvl"], dtype=float)[:N]
    tm = np.asarray(pu["tim"], dtype=float)[:N]
    lv = lv - 10.0 * np.log10(np.mean(10.0 ** (lv / 10.0)))  # the pattern keeps the mean power
    ncyc = int(phase[-1]) + 2
    idx = np.arange(-1, ncyc + 1)
    pos = (idx + int(crng.integers(N))) % N
    cv, tj = min(float(pu["cv"]), 6.0), min(float(pu["tj"]), 0.15)
    u = _ar1(rng, len(idx), float(pu["rho"]))
    Lh = None
    if pu.get("pq") is not None:
        # the fitted per-cycle peak distribution (heavy-tailed: misfires, strong strokes), by
        # rank of the correlated sequence (numpy only: no normal quantile function needed)
        prob = (np.argsort(np.argsort(u)) + 0.5) / len(u)
        Lr = np.interp(prob, PQ_P, np.asarray(pu["pq"], dtype=float))
        Lr = Lr - 10.0 * np.log10(np.mean(10.0 ** (Lr / 10.0)))  # mean power 1
        if pu.get("pqh") is not None:
            Lh = np.interp(prob, PQ_P, np.asarray(pu["pqh"], dtype=float))
            Lh = Lh - 10.0 * np.log10(np.mean(10.0 ** (Lh / 10.0)))
    else:
        Lr = cv * u - (np.log(10.0) / 20.0) * cv * cv  # mean power 1 (log-normal)
    dl = tm[pos] + tj * np.clip(rng.standard_normal(len(idx)), -3.0, 3.0)
    tw = min(float(pu.get("tw", 0.0)), 0.3)
    if tw > 0.0:
        # slow timing wander (governor hunting, blade flapping): correlated over ~10 cycles,
        # slower than the cycle-to-cycle jitter, faster than the speed drift
        dl = dl + tw * _ar1(rng, len(idx), TW_RHO)
    # time at which each cycle's phase 0 falls (phase made strictly increasing for the inverse)
    pp = phase + 1e-9 * np.arange(len(phase))
    t0 = np.interp(idx.astype(float), pp, ts, left=np.nan, right=np.nan)
    f_at = np.interp(np.nan_to_num(t0), tc, fc_)
    f_at = np.maximum(f_at, 1e-3)
    # cycles before the buffer start or after its end: extrapolate with the edge period
    first, last = fc_[0], fc_[-1]
    t0 = np.where(np.isnan(t0) & (idx < 0), ts[0] - (phase[0] - idx) / max(first, 1e-3), t0)
    t0 = np.where(np.isnan(t0), ts[-1] + (idx - phase[-1]) / max(last, 1e-3), t0)
    t_ph0 = t0 + dl / f_at
    r_at = f_at / f_nom
    # the level of a cycle is read at the cycle's own time t0, not at the moved pulse time:
    # near standstill dl / f_at is long and would carry a cycle's gain to another speed
    # (a cycle of a stopped shaft landing, at full level, in the running part)
    run_at = np.interp(t0, tc, run)
    law = np.interp(t0, tc, gain_db)
    # fixed pulse: the line levels scale with the pulse rate, so the law (on line levels)
    # is undone by 1 / r per pulse; below the typical speed a pulse keeps at most its
    # typical-speed level (the pulse energy does not grow as the shaft slows: the fitted
    # laws are floored at 3 dB/oct and would otherwise give +3 dB/oct per pulse and
    # +20 dB at the start / stop edges)
    comp = -20.0 * np.log10(np.maximum(r_at, 0.05))
    if spd_db is not None:
        sp = np.interp(t0, tc, spd_db)
        comp = np.where(r_at < 1.0, np.minimum(sp + comp, 0.0) - sp, comp)
    g_db = lv[pos] + Lr + law + comp
    tl = np.interp(t0, tc, tilt_c)
    g = 10.0 ** (g_db / 20.0) * run_at
    g_lo = g * 10.0 ** (-1.5 * tl / 20.0)
    g_hi = g * 10.0 ** (1.5 * tl / 20.0)
    Lt = len(lo)
    start = np.rint((t_ph0 + u0 / f_nom) * sr).astype(np.int64) + Lt  # the template is fixed in time
    ok = (start >= 0) & (start < n + 2 * Lt) & (g > 0)
    L = n + 2 * Lt
    nf = 1 << int(np.ceil(np.log2(L + Lt)))
    il = np.bincount(start[ok], weights=g_lo[ok], minlength=L)[:L]
    ih = np.bincount(start[ok], weights=g_hi[ok], minlength=L)[:L]
    y = np.fft.irfft(np.fft.rfft(il, nf) * np.fft.rfft(lo, nf) + np.fft.rfft(ih, nf) * np.fft.rfft(hi, nf), nf)
    g_c = 10.0 ** ((lv[pos] + Lr) / 20.0)
    return y[Lt : Lt + n], t_ph0, g_c, (10.0 ** ((lv[pos] + Lh) / 20.0) if Lh is not None else g_c)


def render(name_or_params, n: int, sr: int, rng: np.random.Generator, *, crng: np.random.Generator | None = None,
           speed=None, rpm=None, load=None, ramp: str = "auto", level: float = 1.0, vary: float = 1.0) -> np.ndarray:
    """Render a rotary family: `(n, 2)` float64.

    speed   0..1 (0 stopped, 0.5 the family's typical speed, 1 its top), a number or
            [(t, value), ...] breakpoints in seconds; or
    rpm     the speed as a multiple of the typical one (1.0 = typical), number or breakpoints;
    load    0..1, number or breakpoints (default: the family's fitted bites for
            `ramp="auto"` on cutting / drilling tools, else 0);
    ramp    "auto" (the family's fitted habits), "steady", "start", "stop",
            "start_stop" or "rev" (one rev);
    level   linear gain on the reference level (0.1 RMS at typical speed);
    vary    0..2: how far this instance strays from the family's centre (clip-to-clip spread).
    """
    p = PRESETS[name_or_params] if isinstance(name_or_params, str) else name_or_params
    if ramp not in RAMPS:
        raise ValueError(f"ramp must be one of {RAMPS}, not {ramp!r}")
    if speed is not None and rpm is not None:
        raise ValueError("give speed or rpm, not both")
    n = int(n)
    out = np.zeros((max(n, 0), 2))
    if n < 64:
        return out
    crng = crng if crng is not None else rng
    T = n / sr
    m = int(np.ceil(T * CR)) + 2
    tc = np.arange(m) / CR
    vary = float(np.clip(vary, 0.0, 2.0))
    var = p.get("var", {})
    f_nom = p["f0"] * 2.0 ** (0.5 * vary * var.get("f0", 0.0) * crng.standard_normal())
    d_tilt = 0.5 * vary * var.get("tilt", 0.0) * crng.standard_normal()
    d_nhr = 0.5 * vary * var.get("nhr", 0.0) * crng.standard_normal()

    # -- the shaft ------------------------------------------------------------------
    if rpm is not None:
        base = _curve(rpm, tc, "rpm", 0.0, 8.0)
    elif speed is not None:
        base = _speed_to_r(p, _curve(speed, tc, "speed", 0.0, 1.0))
    else:
        base = np.ones(m)
    load_c = _curve(load, tc, "load", 0.0, 1.0)
    mult, gate, load_c, _, tau_dn = schedule(p, T, tc, ramp, crng, load_c)
    ld = p["load"]
    target = base * mult * gate * 2.0 ** (-ld["droop"] * load_c)
    sc = p["sched"]
    r0 = 0.0 if gate[0] == 0 else target[0]
    r = inertia(target, 1.0 / CR, p["tau_up"], tau_dn, sc["rev_up"], sc["rev_dn"], r0)
    lr = np.log2(np.maximum(r, 1e-4))
    run = np.clip((r - 0.02) / 0.10, 0.0, 1.0)
    run = run * run * (3.0 - 2.0 * run)  # the machine fades out below ~10 % speed
    drift_c, drift_r = p["drift"]
    cents = min(float(drift_c), 40.0) * _lowpass_noise(rng, m, float(drift_r), CR)
    fc_ = f_nom * r * 2.0 ** (cents / 1200.0)

    # cycle phase at the sample rate, each cycle's period drawn anew (jitter)
    ts = np.arange(n) / sr
    fs = np.interp(ts, tc, fc_)
    ph0 = np.cumsum(fs) / sr
    ncyc = int(ph0[-1]) + 3
    pu = p.get("pulse")
    # a firing source times each pulse on its own (pulse["tj"]): no period jitter on top
    jit = 0.0 if pu else min(float(p["jit"]), 3.0) / 100.0
    jc = 1.0 + jit * np.clip(rng.standard_normal(ncyc), -3, 3)
    phase = np.cumsum(fs * jc[ph0.astype(np.int64)]) / sr
    ncyc = int(phase[-1]) + 3
    gcyc = 10.0 ** (min(float(p["cyc"]), 4.0) * np.clip(rng.standard_normal(ncyc), -3, 3) / 20.0)
    blk = max(1, int(np.ceil(ncyc / 8)))
    sh = np.sqrt(max(float(p["shim"]) ** 2 - float(p["cyc"]) ** 2 / 8.0, 0.0))
    gblk = 10.0 ** (min(sh, 3.0) * rng.standard_normal(blk + 1) / 20.0)
    cyc_gain = np.interp(phase, np.arange(ncyc) + 0.5, gcyc) * np.interp(phase / 8.0, np.arange(blk + 1) + 0.5, gblk)

    # -- slow modulation (dB) per band group -------------------------------------------
    mod = np.asarray(p["mod"], dtype=float)
    skip = 2.0 if p.get("event") else 0.0
    gmod = np.array([_band_noise_curve(rng, m, CR, np.minimum(mod[g], 9.0), skip) for g in range(4)])

    # -- harmonics ----------------------------------------------------------------------
    ef = p["ef"]
    lg = np.log(np.geomspace(ef[0], ef[1], int(ef[2])))
    E = np.asarray(p["E"], dtype=float)
    S = np.asarray(p["S"], dtype=float)
    ph = np.asarray(p["ph"], dtype=float)
    load_db, load_tilt = ld["db"] * load_c, ld["tilt"] * load_c
    # once the drive is off (after a stop) the shaft coasts and the level follows the
    # steeper coast law; the switch is smoothed over 50 ms
    off = np.convolve(np.r_[np.full(5, 1.0 - gate[0]), 1.0 - gate, np.full(5, 1.0 - gate[-1])], np.ones(11) / 11.0, mode="valid")
    off = off * (tc >= tc[np.argmax(gate > 0)]) if np.any(gate > 0) else off
    h_law = p["h_gain"] + off * max(float(p.get("coast", COAST_DB_OCT)) - p["h_gain"], 0.0)
    n_law = p["noise_oct"] + off * max(float(p.get("coast", COAST_DB_OCT)) - p["noise_oct"], 0.0)
    fire = np.exp(-np.cumsum(off) / CR / FIRE_TAU)  # 1 while driven, then the firing dies out
    lvl_c = h_law * lr + load_db  # dB, per control time
    tilt_c = p["h_tilt"] * lr + load_tilt + d_tilt  # dB per octave of frequency
    fmax = float(np.max(fc_))
    kmax = int(min(K_MAX, max(1, np.floor(0.45 * sr / max(np.min(fc_[run > 0]) if np.any(run > 0) else fmax, 1.0)))))
    harm = np.zeros(n)
    hlev = np.zeros((min(8, kmax), m))
    P_h = 0.0  # power at typical speed, no load (for the level reference)
    t_ph0 = cyc_lin = None
    if pu:
        # firing source: a train of pulses with the cycle-averaged waveform (see `_pulse_train`)
        kn = int(min(K_MAX, np.floor(0.45 * sr / f_nom)))
        kk = np.arange(1, kn + 1)
        L1 = _env_lin(lg, E, kk * f_nom) + S[:kn] + p["c0"] + d_tilt * np.log2(kk * f_nom / 1000.0)
        amp = 10.0 ** (L1 / 20.0)
        P_h = float(0.5 * np.sum(amp**2))
        tmpl = pulse_template(amp, ph[:kn], f_nom, sr)
        # the instance's tilt draw is in the template (per harmonic, and in P_h): the
        # per-pulse low / high split carries only the speed and load tilt laws (applying
        # d_tilt there as well counted it twice, and the RMS of vary-2 instances strayed
        # up to 4x from the reference)
        tilt_p = tilt_c - d_tilt
        for k in range(1, len(hlev) + 1):
            hlev[k - 1] = float(L1[k - 1]) + lvl_c + tilt_p * np.log2(k * f_nom / 1000.0)
        gdb = lvl_c + gmod.mean(axis=0) + 20.0 * np.log10(np.maximum(fire, 1e-6))
        harm, t_ph0, cyc_lin, cyc_hi = _pulse_train(pu, phase, ts, tc, fc_, sr, n, tmpl, f_nom, gdb, tilt_p, run, rng, crng,
                                                    spd_db=h_law * lr)
        kmax = 0
    z = np.exp(1j * 2.0 * np.pi * phase) if kmax else None
    zk = np.ones(n, dtype=complex)
    # blade pass ("blades": [order, dB]): the comb's harmonic at that order is replaced by
    # its own line (below), at the level of the first harmonics plus the fitted excess
    bl = p.get("blades") if not pu else None
    kb = int(bl[0]) if bl else 0
    zb = None
    for k in range(1, kmax + 1):
        zk *= z
        fk = k * fc_
        L = _env_lin(lg, E, fk) + S[k - 1] + p["c0"] + lvl_c + tilt_c * np.log2(np.maximum(fk, 1.0) / 1000.0)
        L = L + gmod[int(np.searchsorted(GROUP_EDGES, k * f_nom))]
        if k <= len(hlev):
            hlev[k - 1] = L
        a = 10.0 ** (L / 20.0) * run * np.clip((0.45 * sr - fk) / (0.03 * sr), 0.0, 1.0)
        L1 = float(_env_lin(lg, E, np.array([k * f_nom]))[0] + S[k - 1] + p["c0"] + d_tilt * np.log2(max(k * f_nom, 1.0) / 1000.0))
        if k == kb:
            zb = zk.copy()
            continue
        if k * f_nom < 0.45 * sr:
            P_h += 0.5 * 10.0 ** (L1 / 10.0)
        if not np.any(a > 0):
            continue
        c, s_ = np.cos(ph[k - 1]), np.sin(ph[k - 1])
        harm += np.interp(ts, tc, a) * (zk.real * c - zk.imag * s_)
    # whine: order-locked partials between the harmonics, at the mean level of the first
    # harmonics plus the fitted offset; the level reference takes the same mean at typical
    # speed (body, source and tilt draw included, as rendered)
    kh = np.arange(1, len(hlev) + 1)
    Lw0 = float(np.mean(_env_lin(lg, E, kh * f_nom) + S[: len(kh)] + p["c0"] + d_tilt * np.log2(kh * f_nom / 1000.0))) if len(kh) else 0.0
    for o, d in p.get("whine", []):
        Lw = np.mean(hlev, axis=0) + d
        a = 10.0 ** (Lw / 20.0) * run * np.clip((0.45 * sr - o * fc_) / (0.03 * sr), 0.0, 1.0)
        harm += np.interp(ts, tc, a) * np.cos(2.0 * np.pi * o * phase + 2.0 * np.pi * crng.random())
        if o * f_nom < 0.45 * sr:
            P_h += 0.5 * 10.0 ** ((Lw0 + d) / 10.0)
    if zb is not None:
        Lb = np.mean(hlev, axis=0) + float(bl[1])
        a = 10.0 ** (Lb / 20.0) * run * np.clip((0.45 * sr - kb * fc_) / (0.03 * sr), 0.0, 1.0)
        c, s_ = np.cos(ph[kb - 1]), np.sin(ph[kb - 1])
        harm += np.interp(ts, tc, a) * (zb.real * c - zb.imag * s_)
        if kb * f_nom < 0.45 * sr:
            P_h += 0.5 * 10.0 ** ((Lw0 + float(bl[1])) / 10.0)
    if not pu:
        harm *= cyc_gain

    # -- noise ----------------------------------------------------------------------------
    nb = core.fast_len(n)
    bk = core.Bank(nb, sr)
    fcb = bk.fc
    nz = np.asarray(p["nz"], dtype=float) + d_nhr + d_tilt * np.log2(fcb / 1000.0)
    P_n = float(np.sum(10.0 ** (nz[fcb < 0.47 * sr] / 10.0)))
    lfc = np.log2(fcb)
    sh_oct = float(p.get("nshift", NOISE_SHIFT)) * lr
    Ln = np.interp((lfc[None, :] - sh_oct[:, None]).ravel(), lfc, nz).reshape(m, len(fcb))
    Ln += (n_law * lr + load_db)[:, None] + (load_tilt[:, None] * np.log2(fcb / 1000.0)[None, :])
    grp = np.searchsorted(GROUP_EDGES, fcb)
    Ln += gmod[grp].T
    An = np.sqrt(NZ_CAL * 10.0 ** (Ln / 10.0)) * run[:, None]
    cyd = np.asarray(p["cyd"], dtype=float)
    cyp = np.asarray(p["cyp"], dtype=float)
    ph8 = phase[::8]
    t8 = ts[::8]
    coh = float(p.get("coh", 0.6))
    gl, gr = np.sqrt(coh), np.sqrt(1.0 - coh)
    YL = np.zeros(nb // 2 + 1, dtype=complex)
    YR = np.zeros(nb // 2 + 1, dtype=complex)
    if pu:
        # the noise around and between the pulses: its fitted envelope within the cycle
        # (four band groups), on the pulses' own clock, scaled by each pulse's level
        nenv = 10.0 ** (np.asarray(pu["nenv"], dtype=float) / 10.0)
        nenv = nenv / nenv.mean(axis=1, keepdims=True)
        nbins = nenv.shape[1]
        cidx = np.arange(len(t_ph0)) - 1.0
        tq = t_ph0 + 1e-9 * np.arange(len(t_ph0))
    for b in range(bk.bands):
        if bk.k1[b] <= bk.k0[b] or fcb[b] > 0.47 * sr:
            continue
        tb = bk.times(b)
        env = np.interp(tb, tc, An[:, b])
        if not np.any(env > 0):
            continue
        rate = bk.rate(b)
        if pu:
            psi = np.interp(tb, tq, cidx)
            ci = np.clip(np.floor(psi).astype(np.int64) + 1, 0, len(cyc_lin) - 1)
            fr = (psi - np.floor(psi)) * nbins - 0.5 + nbins  # bin j holds phase (j + 0.5) / nbins
            # the envelope keeps only the cycle harmonics this band's rate can carry
            hmax = int(np.clip(np.floor(0.4 * rate / max(fmax, 1.0)), 0, nbins // 2))
            Fe = np.fft.rfft(nenv[grp[b]])
            Fe[hmax + 1 :] = 0.0
            e_g = np.maximum(np.fft.irfft(Fe, nbins), 0.0)
            j0 =np.floor(fr).astype(np.int64) % nbins
            wv = fr - np.floor(fr)
            e2 = e_g[j0] * (1.0 - wv) + e_g[(j0 + 1) % nbins] * wv
            # after a stop the pulsing goes with the firing: the coasting noise is steady
            fb = np.interp(tb, tc, fire)
            cg = (cyc_hi if fcb[b] >= GROUP_EDGES[1] else cyc_lin)[ci]
            env = env * np.sqrt(fb * e2 + (1.0 - fb)) * (fb * cg + (1.0 - fb))
        elif np.any(cyd[b] > 0):
            pb = np.interp(tb, t8, ph8)
            e2 = np.ones(len(tb))
            for h in range(cyd.shape[1]):
                if (h + 1) * fmax > 0.4 * rate or cyd[b, h] <= 0:
                    break
                e2 += 2.0 * cyd[b, h] * np.cos(2.0 * np.pi * (h + 1) * pb + cyp[b, h])
            env = env * np.sqrt(np.maximum(e2, 0.0))
        zc = bk.carrier(rng, b)
        bk.add(YL, env * (gl * zc + gr * bk.carrier(rng, b)), b)
        bk.add(YR, env * (gl * zc + gr * bk.carrier(rng, b)), b)
    noise_l = bk.synth(YL)[:n]
    noise_r = bk.synth(YR)[:n]
    # grain: third-octave bands below GRAIN_TOP waver on their own in 2-20 Hz (the narrow
    # bands of a real machine beat and bubble independently: cycle-to-cycle changes of the
    # firing's colour, blade and housing resonances; the group modulation above moves whole
    # groups together). Variance (dB^2) per band, fitted by analysis by synthesis
    # (`orb.fit.rotary.calibrate`); its own generator, drawn only when the preset has it,
    # so presets without it render exactly as before.
    gvar = min(float(p.get("grain", 0.0)), GRAIN_MAX)
    if gvar > 0.0:
        grng = np.random.default_rng(int(rng.integers(2**63)))
        mask = _grain_mask(grng, n, sr, tc, gvar)
        harm_l, harm_r = _apply_mask(harm + noise_l, mask), _apply_mask(harm + noise_r, mask)
        harm, noise_l, noise_r = 0.0, harm_l, harm_r

    # -- level: the reference RMS at typical speed, then the edges -----------------------
    # head_db: the preset's fitted headroom (a static gain <= 0, see orb.fit.rotary.headroom)
    g = core.REF_RMS * float(level) * 10.0 ** (min(float(p.get("head_db", 0.0)), 0.0) / 20.0) / np.sqrt(max(P_h + P_n, 1e-20))
    out[:, 0] = (harm + noise_l) * g
    out[:, 1] = (harm + noise_r) * g
    e = min(int(EDGE * sr), n // 4)
    if e > 1:
        w = 0.5 - 0.5 * np.cos(np.pi * (np.arange(e) + 0.5) / e)
        out[:e] *= w[:, None]
        out[-e:] *= w[::-1, None]
    pk = float(np.max(np.abs(out)))
    if pk > CEILING:
        out *= CEILING / pk
    return out


def speed_track(name_or_params, n: int, sr: int, rng: np.random.Generator, *, crng=None, speed=None, rpm=None,
                load=None, ramp: str = "auto") -> tuple[np.ndarray, np.ndarray]:
    """(control times, shaft speed r(t)) that `render` would use with the same arguments
    and generators (for tests and for syncing visuals); draws from copies of the generators."""
    import copy

    p = PRESETS[name_or_params] if isinstance(name_or_params, str) else name_or_params
    crng = copy.deepcopy(crng if crng is not None else rng)
    T = n / sr
    m = int(np.ceil(T * CR)) + 2
    tc = np.arange(m) / CR
    if rpm is not None:
        base = _curve(rpm, tc, "rpm", 0.0, 8.0)
    elif speed is not None:
        base = _speed_to_r(p, _curve(speed, tc, "speed", 0.0, 1.0))
    else:
        base = np.ones(m)
    crng.standard_normal(3)  # the three variation draws of `render`
    mult, gate, load_c, _, tau_dn = schedule(p, T, tc, ramp, crng, _curve(load, tc, "load", 0.0, 1.0))
    target = base * mult * gate * 2.0 ** (-p["load"]["droop"] * load_c)
    r0 = 0.0 if gate[0] == 0 else target[0]
    sc = p["sched"]
    return tc, inertia(target, 1.0 / CR, p["tau_up"], tau_dn, sc["rev_up"], sc["rev_dn"], r0)
