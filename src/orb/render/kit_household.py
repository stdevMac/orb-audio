"""Household sounds: a toilet flushing, a vacuum cleaner, a washing machine,
and someone brushing their teeth.

Built like the v0.3 library in `natural.py` (rendered through the same
`foley.render_foley` path: high-pass, smooth low-pass, peak normalisation, a
room reverb, fades to exactly zero, constant-power pan). Every model is a
physical description of the source, with its levels, bands, line frequencies
and timing measured on the matching ESC-50 class (40 real 5 s clips each):
the octave-band balance of the active frames, the persistent spectral lines
(motor and fan harmonics), the envelope over time and its modulation
spectrum. No samples, no voices.

The seed picks a documented variant (`VARIANTS`) and seeds the noise. Every
model is deterministic.
"""

from __future__ import annotations

import numpy as np

from .dsp import TAU
from .foley import _attack, _fade_out, _fftconv, _modes_ir, _norm, _pulse, _smooth
from .natural import (
    _air_band,
    _decorrelate,
    _fast_attack,
    _n,
    _water_bubbles,
    _water_crackle,
    _water_fast,
    _water_radii,
    _water_resonate,
    _water_times,
)

ROLES = (
    "toilet_flush",
    "vacuum_cleaner",
    "washing_machine",
    "brushing_teeth",
)

VARIANTS = {
    "toilet_flush": "seed % 4 = 0 close-coupled cistern, 1 strong siphon flush (short gurgle, quiet refill), "
                    "2 old high-level cistern (long rush, loud refill), 3 small eco flush",
    "vacuum_cleaner": "seed % 4 = 0 upright, pushed back and forth, 1 switched on (spins up), "
                      "2 canister switched off (spins down), 3 small handheld",
    "washing_machine": "seed % 4 = 0 spin cycle at speed, 1 spin with a heavy load out of balance, "
                       "2 spin speeding up, 3 wash cycle (drum turning the wet laundry); some seeds whine",
    "brushing_teeth": "seed % 4 = 0 manual brush, steady, 1 manual brush, vigorous, 2 manual brush, slow and wet, "
                      "3 small circles along the gums",
}

PARAMS: dict[str, dict[str, float]] = {
    "toilet_flush": dict(width=0.3, reverb=0.2, reverb_decay=0.5),
    "vacuum_cleaner": dict(width=0.3, reverb=0.1, reverb_decay=0.5),
    "washing_machine": dict(width=0.3, reverb=0.1, reverb_decay=0.5),
    "brushing_teeth": dict(width=0.15, reverb=0.12, reverb_decay=0.45),
}

# Motors and fans are lines by nature (a vacuum's impeller whine, a washing
# machine's motor), so the "no whistle line" checks do not apply to them.
TONAL = ("vacuum_cleaner", "washing_machine")


# -- helpers -----------------------------------------------------------------


def _oct_noise(rng, n, sr, pts, lo_slope=12.0, hi_slope=24.0):
    """Gaussian noise whose energy per octave follows `pts` [(Hz, dB), ...]
    (log-frequency interpolation; `lo_slope` / `hi_slope` dB per octave
    outside), drawn as one random spectrum. RMS 1."""
    m = _water_fast(n)
    f = np.fft.rfftfreq(m, 1.0 / sr)
    fp = np.log2(np.array([a for a, _ in pts], dtype=float))
    dp = np.array([b for _, b in pts], dtype=float)
    lf = np.log2(np.maximum(f, 1.0))
    db = np.interp(lf, fp, dp)
    db = db - lo_slope * np.clip(fp[0] - lf, 0.0, None) - hi_slope * np.clip(lf - fp[-1], 0.0, None)
    mag = 10.0 ** (db / 20.0) / np.sqrt(np.maximum(f, 1.0))
    mag[0] = 0.0
    spec = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) * mag
    x = np.fft.irfft(spec, m)[:n]
    return x / (np.sqrt(np.mean(x * x)) + 1e-12)


def _rms(x):
    return float(np.sqrt(np.mean(x * x))) + 1e-12


def _place(out, at, y, g=1.0):
    """Add `g * y` into `out` from sample `at`, clipped to the buffer."""
    n = len(out)
    if at >= n:
        return
    if at < 0:
        y = y[-at:]
        at = 0
    k = min(len(y), n - at)
    if k > 0:
        out[at : at + k] += g * y[:k]


def _hit(sr, freqs, t60s, gains, rng, contact=0.0006, noise=0.3, length=None):
    """A small struck object (a lever, a cup, a switch) as a standalone clip."""
    L = int((length or 1.2 * max(t60s)) * sr) + 1
    exc = _pulse(L, 0, max(2, int(contact * sr)))
    if noise > 0:
        k = max(2, int(3 * contact * sr))
        exc[:k] += noise * rng.standard_normal(k) * np.exp(-np.arange(k) / max(1.0, contact * sr))
    return _fftconv(exc, _modes_ir(freqs, t60s, gains, sr, L), L)


def _bump(sr, length, rise=0.3, power=1.0, k=None):
    """A one-shot envelope: raised-cosine rise over `rise` of it, cos fall
    (`length` s, or exactly `k` samples)."""
    k = max(4, int(length * sr) if k is None else int(k))
    a = int(np.clip(rise * k, 1, k - 2))
    e = np.empty(k)
    e[:a] = 0.5 - 0.5 * np.cos(np.pi * (np.arange(a) + 0.5) / a)
    e[a:] = 0.5 + 0.5 * np.cos(np.pi * (np.arange(k - a) + 0.5) / (k - a))
    return e**power


# Median octave-band balance (dB of the total, octaves from 50 Hz to 12.8 kHz)
# of the active frames of each ESC-50 class, 40 clips each.
_BANDS = (50.0, 100.0, 200.0, 400.0, 800.0, 1600.0, 3200.0, 6400.0, 12800.0)
_ESC_DB = {
    "toilet_flush": (-24.1, -16.2, -4.9, -9.2, -8.8, -8.2, -10.7, -13.9),
    "vacuum_cleaner": (-25.9, -16.5, -9.9, -7.4, -8.2, -8.5, -9.8, -13.4),
    "washing_machine": (-9.4, -5.3, -7.9, -9.9, -13.2, -16.0, -18.4, -20.3),
    "brushing_teeth": (-20.5, -21.5, -19.2, -16.0, -7.2, -7.9, -6.8, -9.8),
}


def _match_bands(x, sr, role, strength=0.8, limit=15.0, pad=4096):
    """Tilt `x` toward its class's measured octave balance: a smooth
    zero-phase EQ through the octave centres that moves each band
    `strength` of the way (at most `limit` dB). The physics sets the sound;
    this corrects what the models leave off (room, microphone, the parts of
    the source not modelled)."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    m = _water_fast(n + 2 * pad)
    xp = np.zeros(m)
    xp[pad : pad + n] = x
    X = np.fft.rfft(xp)
    f = np.fft.rfftfreq(m, 1.0 / sr)
    P = np.abs(X) ** 2
    be = np.array([P[(f >= a) & (f < b)].sum() for a, b in zip(_BANDS[:-1], _BANDS[1:])]) + 1e-20
    cur = 10.0 * np.log10(be / be.sum())
    want = np.array(_ESC_DB[role])
    want = want - 10.0 * np.log10(np.sum(10.0 ** (want / 10.0)))
    g = np.clip(strength * (want - cur), -limit, limit)
    cen = np.sqrt(np.array(_BANDS[:-1]) * np.array(_BANDS[1:]))
    gdb = np.interp(np.log2(np.maximum(f, 1.0)), np.log2(cen), g)
    y = np.fft.irfft(X * 10.0 ** (gdb / 20.0), m)[pad : pad + n]
    return y


def _lines(phase, amps, offs=None):
    """Sum of harmonics k * phase (phase in cycles) with amplitudes `amps`."""
    out = np.zeros(len(phase))
    for k, a in enumerate(amps, start=1):
        if a:
            out += a * np.sin(TAU * k * phase + (0.0 if offs is None else offs[k - 1]))
    return out


# Tuning knobs (empty in use; the sweep scripts set them to compare settings).
_K: dict[str, float] = {}


# =============================================================================
# Toilet flush
# =============================================================================


def _toilet_flush(ev, sr, rng, crng, p, seed):
    """A flush, as measured on 40 ESC-50 recordings: the lever (a click and
    the flapper lifting), the rush (the tank's 6-9 l dumping through the rim
    jets in a second or two: broadband turbulence and a dense cloud of
    bubbles, loudest in the 200-400 Hz octave where the bowl and trap ring,
    with a persistent line at 220-330 Hz), the siphon breaking (air gulped
    down the trap: big, low bubbles in bursts of a few a second and a final
    slurp), then the refill (the fill valve's hiss and a trickle into the
    bowl), which holds the level 5-15 dB under the rush to the end."""
    n = _n(ev, sr)
    dur = n / sr
    t = np.arange(n) / sr
    kind = seed % 4
    rush_len = crng.uniform(*((1.1, 1.6), (0.8, 1.1), (1.6, 2.2), (0.7, 1.0))[kind])
    K = _K.get
    rush_len = min(rush_len * K("tf_len", 2.0), 0.6 * dur)
    t_r = crng.uniform(0.05, 0.12)  # lever to water hitting the bowl
    t_g = t_r + rush_len
    g_len = min(crng.uniform(*((0.6, 1.0), (0.4, 0.7), (0.8, 1.2), (0.4, 0.7))[kind]), 0.3 * dur)
    t_f = t_g + g_len
    refill = crng.uniform(*((0.3, 0.45), (0.15, 0.25), (0.4, 0.55), (0.25, 0.35))[kind]) * K("tf_refill", 2.0)

    # flow of the rush: up over ~0.25 s, a slow sag, down through the gurgle
    rush = _attack(n, sr, t_r, crng.uniform(0.18, 0.3)) * (1.0 - 0.3 * np.clip((t - t_r) / rush_len, 0.0, 1.0))
    rush = rush * (1.0 - _attack(n, sr, t_g - 0.1, g_len + 0.1))
    swirl = 0.85 + 0.15 * _smooth(crng, n, sr, 3.0) + 0.06 * np.sin(TAU * crng.uniform(1.0, 2.0) * t)
    rush = rush * swirl
    # the refill comes up as the rush goes and holds to the end
    fill = refill * _attack(n, sr, t_g - 0.2, 0.5) * (0.9 + 0.1 * _smooth(crng, n, sr, 1.5))

    # turbulence of the rush: ESC-50 octave balance of the class (dB per octave)
    turb = _oct_noise(rng, n, sr, [(63, -22), (125, -15), (250, -4), (500, -8), (1000, -8),
                                   (2000, -8), (4000, -10), (8000, -15), (11000, -24)])
    # the bubble cloud and the droplets
    tt = _water_times(crng, K("tf_bubn", 300.0) * rush + 1e-3, sr)
    r = _water_radii(crng, len(tt), 1.0, 8.0, 2.4)
    a = r**0.7 * np.interp(tt, t, rush) * crng.uniform(0.2, 1.0, len(tt))
    bub = _water_bubbles(n, sr, tt, 3260.0 / r, a, damp=1.2, rise=0.12)
    crack = _water_crackle(rng, crng, n, sr, 2500.0 * rush + 1.0, 300.0, 9000.0, alpha=1.8)
    body = (K("tf_turb", 2.0) * turb * rush / _rms(turb * rush + 1e-9) + K("tf_bub", 0.6) * bub / _rms(bub + 1e-9)
            + K("tf_crack", 0.25) * crack / _rms(crack + 1e-9))
    body = body * np.max(rush) / max(_rms(body), 1e-9) * 0.35

    # siphon: the trap gulps air in bursts, then a last long slurp
    gur = np.zeros(n)
    tg = t_g - 0.15
    while tg < t_f:
        k = int(crng.integers(2, 6))
        rr = crng.uniform(5.0, 14.0, k)
        at = tg + np.cumsum(crng.uniform(0.0, 0.03, k))
        gur += _water_bubbles(n, sr, at, 3260.0 / rr, crng.uniform(0.5, 1.0, k), damp=0.8, rise=0.25)
        burst = _air_band(rng.standard_normal(int(0.12 * sr)), sr, (150.0, 1200.0, 2, 1.0)) * _bump(sr, 0.12, 0.2)
        _place(gur, int(tg * sr), burst, 0.25 * crng.uniform(0.5, 1.0))
        tg += crng.uniform(0.12, 0.28)
    sl = crng.uniform(0.3, 0.5)
    slurp = _air_band(rng.standard_normal(int(sl * sr)), sr, (200.0, 2500.0, 2, 1.0)) * _bump(sr, sl, 0.6, 1.5)
    _place(gur, int(t_f * sr), slurp, 0.5)
    gur = gur / max(np.abs(gur).max(), 1e-9) * K("tf_gur", 0.7)

    # refill: the valve hiss (a jet through a small orifice, 1.5-4 kHz) and the bowl trickle
    fc = crng.uniform(1500.0, 3500.0)
    valve = _oct_noise(rng, n, sr, [(250, -24), (fc * 0.5, -10), (fc, 0), (fc * 2, -6), (11000, -20)])
    tt2 = _water_times(crng, 120.0 * fill / max(refill, 1e-3) + 1e-3, sr)
    r2 = _water_radii(crng, len(tt2), 0.8, 4.0, 2.5)
    trick = _water_bubbles(n, sr, tt2, 3260.0 / r2, crng.uniform(0.2, 1.0, len(tt2)), damp=1.2, rise=0.1)
    ref = (0.6 * valve + 0.6 * trick / _rms(trick + 1e-9)) * fill * 0.35

    mono = body + gur + ref
    # the bowl and trap: a quarter-wave resonance at 220-330 Hz (the line in the class)
    f1 = crng.uniform(220.0, 330.0) * (1.0 + 0.03 * (_smooth(crng, n, sr, 1.0) - 0.5))
    mono = _water_resonate(mono, sr, f1, peaks=2, q=6.0, gain=K("tf_res", 5.0))

    # the lever: a plastic click and the flapper lifting off its seat
    lever = _hit(sr, crng.uniform(1600, 2200) * np.array([1.0, 1.7, 2.6, 3.9]), (0.03, 0.02, 0.015, 0.01),
                 (1.0, 0.6, 0.4, 0.2), crng, contact=0.0004)
    clunk = _hit(sr, crng.uniform(110, 170) * np.array([1.0, 2.3, 3.8]), (0.12, 0.07, 0.04), (1.0, 0.5, 0.3),
                 crng, contact=0.004, noise=0.1)
    head = np.zeros(n)
    _place(head, 0, lever, 0.5 / max(np.abs(lever).max(), 1e-9))
    _place(head, int(crng.uniform(0.02, 0.05) * sr), clunk, 0.6 / max(np.abs(clunk).max(), 1e-9))
    mono = _match_bands(mono, sr, "toilet_flush") / max(np.abs(mono).max(), 1e-9) + K("tf_head", 0.15) * head
    mono = mono * _fade_out(n, sr, min(0.4, 0.1 * dur))
    return mono, _decorrelate(mono, sr, crng, span=0.02)


# =============================================================================
# Vacuum cleaner
# =============================================================================


def _vacuum_cleaner(ev, sr, rng, crng, p, seed):
    """A vacuum cleaner is a universal motor spinning a centrifugal fan at
    17-23 krpm (handhelds faster). The ESC-50 class shows it directly: a
    line at the rotation rate (290-380 Hz) and the fan's blade-pass whine at
    6-14 times that (1.8-6 kHz, 15-30 dB above its surroundings), over the
    broadband roar of the air through the hose and nozzle (an even spread
    over 200 Hz-6 kHz). Pushing the nozzle over the floor changes the load:
    the airflow and the motor speed rise and fall with each stroke. Switched
    on, the motor spins up in about a second and the whine sweeps up with it;
    switched off, it coasts down over a couple of seconds."""
    n = _n(ev, sr)
    dur = n / sr
    t = np.arange(n) / sr
    kind = seed % 4
    f_run = crng.uniform(480.0, 600.0) if kind == 3 else crng.uniform(290.0, 380.0)
    blades = int(crng.choice((6, 7, 9, 11, 13)))
    if kind == 1:
        tau = crng.uniform(0.3, 0.5)
        t_on = crng.uniform(0.05, 0.12)
        s = np.where(t > t_on, 1.0 - np.exp(-np.maximum(t - t_on, 0.0) / tau), 0.0)
    elif kind == 2:
        t_off = crng.uniform(0.45, 0.6) * dur
        tau = crng.uniform(0.6, 0.9)
        s = np.where(t < t_off, 1.0, np.exp(-np.maximum(t - t_off, 0.0) / tau))
    else:
        s = np.ones(n)
    # nozzle strokes: load changes the speed a few percent and the flow more
    f_st = crng.uniform(0.6, 1.1)
    stroke = np.sin(TAU * f_st * t + crng.uniform(0, TAU)) * (0.7 + 0.3 * _smooth(crng, n, sr, 1.0))
    push = (0.0 if kind == 1 else (1.0 if kind in (0, 3) else 0.5)) * _K.get("vc_push", 1.0)
    rpm = f_run * s * (1.0 + push * 0.025 * stroke + 0.004 * (_smooth(crng, n, sr, 6.0) - 0.5))
    ph = np.cumsum(rpm) / sr
    harm = crng.uniform(0.3, 1.0, 8) / np.arange(1, 9) ** 1.1
    motor = _lines(ph, harm, crng.uniform(0, TAU, 8))
    jit = 0.8 + 0.4 * _smooth(crng, n, sr, 25.0)
    whine = (np.sin(TAU * blades * ph) + 0.35 * np.sin(TAU * 2 * blades * ph + 1.0)) * jit
    whine = whine * (2 * blades * rpm < 0.4 * sr)
    flow = s**1.5 * (1.0 + push * 0.12 * stroke)
    air = _oct_noise(rng, n, sr, [(63, -26), (125, -17), (250, -10), (500, -7.5), (1000, -8),
                                  (2000, -8.5), (4000, -10), (8000, -14), (11000, -24)])
    air = air * flow
    rumble = _oct_noise(rng, n, sr, [(40, -6), (80, 0), (160, -3), (320, -20)]) * s * (1.0 + 0.3 * push * stroke)
    K = _K.get
    mono = air + K("vc_rumble", 0.0) * rumble + K("vc_motor", 4.0) * crng.uniform(0.08, 0.14) * motor / _rms(motor) * s**2 \
        + K("vc_whine", 4.0) * crng.uniform(0.07, 0.14) * whine * s**2
    if kind in (1, 2):
        # the rocker switch
        sw = _hit(sr, crng.uniform(1200, 1800) * np.array([1.0, 1.9, 3.1]), (0.025, 0.015, 0.01), (1.0, 0.5, 0.3),
                  crng, contact=0.0005)
        sw = sw / max(np.abs(sw).max(), 1e-9) * 1.5 * _rms(air)
        _place(mono, 0 if kind == 1 else int(t_off * sr), sw)
    mono = _match_bands(mono, sr, "vacuum_cleaner", strength=_K.get("vc_match", 0.8))
    mono = mono * _attack(n, sr, 0.0, 0.001) * _fade_out(n, sr, min(0.3, 0.08 * dur))
    return mono, _decorrelate(mono, sr, crng, span=0.02)


# =============================================================================
# Washing machine
# =============================================================================


def _washing_machine(ev, sr, rng, crng, p, seed):
    """A front-loading washing machine, as the ESC-50 class hears it: a
    steady machine (the level holds within 1-3 dB over the clip) with most of
    its energy under 200 Hz and persistent lines at 86-193 Hz, and a long
    flat tail up to 6 kHz. Spinning, the drum turns at 600-1200 rpm
    (10-20 Hz) and the load's imbalance shakes the cabinet once a turn: a
    rumble beating at the drum rate (the class has a fifth of its envelope
    modulation at 15-40 Hz), and a loose panel or the door buzzing against
    the frame on each shake. The motor drives the drum through a belt at
    10-15 times its speed; its electrical and rotor lines are the hum, and
    some machines add an inverter or bearing whine at 3-7 kHz. Washing, the
    drum turns slowly and the laundry splashes over the paddles."""
    n = _n(ev, sr)
    dur = n / sr
    t = np.arange(n) / sr
    kind = seed % 4
    K = _K.get
    # drum speed (Hz): 0 spin, 1 spin with a heavy imbalance, 2 speeding up, 3 washing
    if kind == 2:
        top = crng.uniform(12.0, 17.0)
        lo = crng.uniform(4.0, 7.0)
        f_d = lo + (top - lo) * np.clip(t / dur, 0.0, 1.0) ** 0.8
    elif kind == 3:
        f_d = np.full(n, crng.uniform(0.8, 1.0))
    else:
        f_d = np.full(n, crng.uniform(11.0, 18.0)) * (1.0 + 0.01 * (_smooth(crng, n, sr, 0.5) - 0.5))
    ph = np.cumsum(f_d) / sr + crng.uniform(0.0, 1.0)
    sp = np.clip(f_d / 16.0, 0.0, 1.0)
    # the motor: lines from its rotor and its supply, steady and strong
    f_m = crng.choice((86.0, 107.0, 129.0, 193.0)) * crng.uniform(0.98, 1.02)
    mph = np.cumsum(f_m * (1.0 + 0.002 * (_smooth(crng, n, sr, 1.0) - 0.5)) * (0.85 + 0.15 * sp)) / sr
    amps = crng.uniform(0.3, 1.0, 6) / np.arange(1, 7) ** 0.8
    motor = _lines(mph, amps, crng.uniform(0, TAU, 6))
    # the cabinet rumble, shaken once a turn by the imbalance
    depth = (0.8 if kind == 1 else 0.5) * K("wm_depth", 0.3)
    imb = (1.0 - depth) + depth * (0.5 + 0.5 * np.sin(TAU * ph)) ** 2
    rumble = _oct_noise(rng, n, sr, [(40, -3), (63, 0), (125, -1), (250, -8), (500, -18), (1000, -28)])
    rumble = rumble * imb
    # air and water in the drum: a broad flat roar
    roar = _oct_noise(rng, n, sr, [(100, -12), (200, -8), (400, -8), (800, -10), (1600, -12),
                                   (3200, -14), (6400, -17), (11000, -26)])
    roar = roar * (0.7 + 0.3 * imb) * (0.3 + 0.7 * sp)
    # a loose panel buzzing on each shake: short rattles, once a turn
    rat = np.zeros(n)
    if kind != 3:
        turns = np.nonzero(np.diff(np.floor(ph)) > 0)[0]
        pan_f = crng.uniform(400, 900) * np.array([1.0, 1.8, 2.9, 4.3, 6.1])
        for at in turns:
            if crng.uniform() < 0.8:
                h = _hit(sr, pan_f * crng.uniform(0.97, 1.03), (0.03, 0.025, 0.02, 0.015, 0.01),
                         (1.0, 0.7, 0.5, 0.35, 0.25), crng, contact=0.0008, noise=0.4)
                _place(rat, int(at + crng.uniform(-0.004, 0.004) * sr), h, crng.uniform(0.4, 1.0) / max(np.abs(h).max(), 1e-9))
        rat = rat / max(_rms(rat), 1e-9)
    mono = (K("wm_rumble", 0.3) * rumble + K("wm_roar", 1.5) * roar
            + K("wm_motor", 1.2) * motor / _rms(motor)
            + K("wm_rattle", 0.6) * (1.6 if kind == 1 else 1.0) * rat * sp)
    if kind == 3:
        # washing: the laundry lifted by the paddles splashes back once or twice a turn
        lift = np.sin(np.pi * (ph % 1.0)) ** 2
        slosh = _oct_noise(rng, n, sr, [(80, -10), (160, -4), (320, -4), (640, -8), (1280, -12),
                                        (2560, -16), (5000, -22)])
        tt = _water_times(crng, 250.0 * lift, sr)
        rr = _water_radii(crng, len(tt), 1.0, 8.0, 2.3)
        sb = _water_bubbles(n, sr, tt, 3260.0 / rr, crng.uniform(0.2, 1.0, len(tt)), damp=1.1, rise=0.12)
        mono = mono + K("wm_slosh", 0.3) * (slosh * (0.3 + 0.7 * lift) + 0.5 * sb / max(_rms(sb), 1e-9) * lift)
    if seed % 8 in (1, 4, 6) or K("wm_whine_all", 0):
        # an inverter or bearing whine
        wf = crng.uniform(3000.0, 7000.0)
        wph = np.cumsum(np.full(n, wf) * (1.0 + 0.002 * (_smooth(crng, n, sr, 2.0) - 0.5)) * (0.9 + 0.1 * sp)) / sr
        mono = mono + K("wm_whine", 0.08) * (np.sin(TAU * wph) + 0.4 * np.sin(2 * TAU * wph)) * (wf * 2 < 0.4 * sr)
    if K("wm_match", 1.0):
        mono = _match_bands(mono, sr, "washing_machine", strength=K("wm_match", 1.0) * 0.8)
    mono = mono * _attack(n, sr, 0.0, 0.001) * _fade_out(n, sr, min(0.3, 0.08 * dur))
    return mono, _decorrelate(mono, sr, crng, span=0.02)


# =============================================================================
# Brushing teeth
# =============================================================================


def _brushing_teeth(ev, sr, rng, crng, p, seed):
    """Bristles scrubbing over wet teeth: each stroke drags hundreds of
    bristle tips over the enamel, a dense stick-slip crackle (broadband,
    1-8 kHz), coloured by the mouth around it (a small cavity whose
    resonances move as the brush goes from the front teeth to the molars),
    with the foam's tiny bubbles. The class's envelope is dominated by
    6-15 Hz modulation: back-and-forth strokes at 3-6 Hz, a burst for each
    direction, with a pause now and then to move to other teeth. Small
    circles on the gum line instead make quick 7-10 Hz jiggles in slower
    sweeps."""
    n = _n(ev, sr)
    dur = n / sr
    t = np.arange(n) / sr
    kind = seed % 4
    f_s = (crng.uniform(3.2, 4.2), crng.uniform(4.5, 5.8), crng.uniform(2.4, 3.2), crng.uniform(3.5, 5.0))[kind]
    # stroke envelope: a burst per half stroke, irregular, pauses to move on
    env = np.zeros(n)
    if True:
        tc = 0.0
        nextp = crng.uniform(1.0, 2.2)
        while tc < dur:
            half = 0.5 / f_s * crng.uniform(0.85, 1.15)
            g = crng.uniform(0.6, 1.0)
            # the first stroke starts with the bristles already on the teeth
            e = _bump(sr, half * crng.uniform(0.85, 1.0), crng.uniform(0.15, 0.35) if tc > 0 else 0.01, 1.0)
            _place(env, int(tc * sr), e, g)
            tc += half
            if tc > nextp:
                tc += crng.uniform(0.15, 0.4)
                nextp = tc + crng.uniform(1.0, 2.2)
        if kind == 3:
            # small circles: the half strokes become quick jiggles under a slow sweep
            env = env * (0.55 + 0.45 * _smooth(crng, n, sr, 1.5))
            env = env * (0.45 + 0.55 * np.abs(np.sin(np.pi * crng.uniform(7.0, 10.0) * t + crng.uniform(0, 3))))
        env = np.maximum(env, _K.get("br_floor", 0.03))
    # the scrub: crackle (stick-slip) plus shaped noise
    rate = _K.get("br_rate", 2000.0) * env
    scr = _water_crackle(rng, crng, n, sr, rate + 1.0, 700.0, 9000.0, alpha=2.2)
    hiss = _oct_noise(rng, n, sr, [(100, -24), (400, -16), (800, -7), (1600, -7), (3200, -6),
                                   (6400, -9), (11000, -20)])
    scrub = (_K.get("br_crack", 0.5) * scr / _rms(scr) + _K.get("br_hiss", 0.3) * hiss) * env
    # the mouth: two resonances that move as the brush goes round
    f1 = 900.0 + 900.0 * _smooth(crng, n, sr, 0.6)
    scrub = _water_resonate(scrub, sr, f1, peaks=2, q=3.0, gain=_K.get("br_res", 1.5))
    # foam: tiny bubbles popping
    tt = _water_times(crng, 300.0 * env, sr)
    rr = _water_radii(crng, len(tt), 0.4, 1.5, 2.5)
    foam = _water_bubbles(n, sr, tt, 3260.0 / rr, crng.uniform(0.2, 1.0, len(tt)), damp=1.6, rise=0.1)
    mono = scrub + _K.get("br_foam", 1.0) * foam / max(_rms(foam), 1e-9) * np.sqrt(np.mean(env**2))
    # handling: the hand and the brush in the mouth, low and soft
    hand = _oct_noise(rng, n, sr, [(50, -6), (100, 0), (200, -6), (400, -20)]) * env
    mono = mono + 0.15 * hand * _rms(mono)
    mono = _match_bands(mono, sr, "brushing_teeth", strength=_K.get("br_match", 1.0))
    mono = mono * _attack(n, sr, 0.0, 0.0004) * _fade_out(n, sr, min(0.2, 0.06 * dur))
    return mono, _decorrelate(mono, sr, crng, span=0.01)


FNS = {
    "toilet_flush": _toilet_flush,
    "vacuum_cleaner": _vacuum_cleaner,
    "washing_machine": _washing_machine,
    "brushing_teeth": _brushing_teeth,
}

assert set(FNS) == set(ROLES) == set(VARIANTS) == set(PARAMS)
