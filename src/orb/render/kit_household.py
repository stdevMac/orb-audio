"""Household sounds: a toilet flushing, a vacuum cleaner, a washing machine,
someone brushing their teeth, someone sipping a drink.

Built like the v0.3 library in `natural.py` (rendered through the same
`foley.render_foley` path: high-pass, smooth low-pass, peak normalisation, a
room reverb, fades to exactly zero, constant-power pan). Every model is a
physical description of the source, with its levels, bands, line frequencies
and timing measured on the matching ESC-50 class (40 real 5 s clips each):
the octave-band balance of the active frames, the persistent spectral lines
(motor and fan harmonics), the envelope over time and its modulation
spectrum. No samples, no voices: the drinking role is the liquid, the cup
and the swallow, never a voice.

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
    "drinking_sip",
)

VARIANTS = {
    "toilet_flush": "seed % 4 = 0 close-coupled cistern, 1 strong siphon flush (short gurgle, quiet refill), "
                    "2 old high-level cistern (long rush, loud refill), 3 small eco flush",
    "vacuum_cleaner": "seed % 4 = 0 upright, pushed back and forth, 1 switched on (spins up), "
                      "2 canister switched off (spins down), 3 small handheld",
    "washing_machine": "seed % 4 = 0 wash cycle (drum tumbling the wet laundry), 1 spin cycle at speed, "
                       "2 spin speeding up, 3 draining (pump hum and gurgle)",
    "brushing_teeth": "seed % 4 = 0 manual brush, steady, 1 manual brush, vigorous, 2 manual brush, slow and wet, "
                      "3 electric toothbrush",
    "drinking_sip": "seed % 4 = 0 sips from a cup, then the cup set down, 1 gulps from a bottle, "
                    "2 drinking through a straw to the bottom, 3 slurping a hot drink",
}

PARAMS: dict[str, dict[str, float]] = {
    "toilet_flush": dict(width=0.3, reverb=0.2, reverb_decay=0.5),
    "vacuum_cleaner": dict(width=0.3, reverb=0.1, reverb_decay=0.5),
    "washing_machine": dict(width=0.3, reverb=0.1, reverb_decay=0.5),
    "brushing_teeth": dict(width=0.15, reverb=0.12, reverb_decay=0.45),
    "drinking_sip": dict(width=0.15, reverb=0.06, reverb_decay=0.35),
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


def _lines(phase, amps, offs=None):
    """Sum of harmonics k * phase (phase in cycles) with amplitudes `amps`."""
    out = np.zeros(len(phase))
    for k, a in enumerate(amps, start=1):
        if a:
            out += a * np.sin(TAU * k * phase + (0.0 if offs is None else offs[k - 1]))
    return out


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
    rush_len = min(rush_len, 0.45 * dur)
    t_r = crng.uniform(0.05, 0.12)  # lever to water hitting the bowl
    t_g = t_r + rush_len
    g_len = min(crng.uniform(*((0.6, 1.0), (0.4, 0.7), (0.8, 1.2), (0.4, 0.7))[kind]), 0.3 * dur)
    t_f = t_g + g_len
    refill = crng.uniform(*((0.3, 0.45), (0.15, 0.25), (0.4, 0.55), (0.25, 0.35))[kind])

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
    tt = _water_times(crng, 900.0 * rush + 1e-3, sr)
    r = _water_radii(crng, len(tt), 1.0, 8.0, 2.4)
    a = r**0.7 * np.interp(tt, t, rush) * crng.uniform(0.2, 1.0, len(tt))
    bub = _water_bubbles(n, sr, tt, 3260.0 / r, a, damp=1.2, rise=0.12)
    crack = _water_crackle(rng, crng, n, sr, 2500.0 * rush + 1.0, 300.0, 9000.0, alpha=1.8)
    body = turb * rush / _rms(turb * rush + 1e-9) + 0.6 * bub / _rms(bub + 1e-9) + 0.25 * crack / _rms(crack + 1e-9)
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
    gur = gur / max(np.abs(gur).max(), 1e-9) * 0.7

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
    mono = _water_resonate(mono, sr, f1, peaks=2, q=6.0, gain=2.5)

    # the lever: a plastic click and the flapper lifting off its seat
    lever = _hit(sr, crng.uniform(1600, 2200) * np.array([1.0, 1.7, 2.6, 3.9]), (0.03, 0.02, 0.015, 0.01),
                 (1.0, 0.6, 0.4, 0.2), crng, contact=0.0004)
    clunk = _hit(sr, crng.uniform(110, 170) * np.array([1.0, 2.3, 3.8]), (0.12, 0.07, 0.04), (1.0, 0.5, 0.3),
                 crng, contact=0.004, noise=0.1)
    head = np.zeros(n)
    _place(head, 0, lever, 0.5 / max(np.abs(lever).max(), 1e-9))
    _place(head, int(crng.uniform(0.02, 0.05) * sr), clunk, 0.6 / max(np.abs(clunk).max(), 1e-9))
    mono = mono / max(np.abs(mono).max(), 1e-9) + 0.35 * head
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
    push = 0.0 if kind == 1 else (1.0 if kind in (0, 3) else 0.5)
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
    mono = air + 0.25 * rumble + crng.uniform(0.08, 0.14) * motor / _rms(motor) * s**2 \
        + crng.uniform(0.07, 0.14) * whine * s**2
    if kind in (1, 2):
        # the rocker switch
        sw = _hit(sr, crng.uniform(1200, 1800) * np.array([1.0, 1.9, 3.1]), (0.025, 0.015, 0.01), (1.0, 0.5, 0.3),
                  crng, contact=0.0005)
        sw = sw / max(np.abs(sw).max(), 1e-9) * 1.5 * _rms(air)
        _place(mono, 0 if kind == 1 else int(t_off * sr), sw)
    mono = mono * _attack(n, sr, 0.0, 0.001) * _fade_out(n, sr, min(0.3, 0.08 * dur))
    return mono, _decorrelate(mono, sr, crng, span=0.02)


# =============================================================================
# Washing machine
# =============================================================================


def _washing_machine(ev, sr, rng, crng, p, seed):
    """A front-loading washing machine. The class is dark (most energy under
    200 Hz, a roll-off near 500 Hz) with lines at 100-200 Hz from the motor
    and the cabinet. Washing, the drum turns at about 50 rpm and the wet
    laundry is lifted by the paddles and drops back with a soft thud and a
    splash, once or twice a turn, over the slosh of the water; spinning, the
    drum turns at 600-1200 rpm (10-20 Hz), the load's imbalance shakes the
    cabinet (a rumble beating at the drum rate), the motor whines through its
    belt and the drum's air roars; draining, the pump hums at twice the mains
    frequency and the water gurgles away."""
    n = _n(ev, sr)
    dur = n / sr
    t = np.arange(n) / sr
    kind = seed % 4
    cab = _oct_noise(rng, n, sr, [(40, -4), (63, 0), (125, -2), (250, -10), (500, -20), (1000, -30), (3000, -40)])
    if kind == 0:
        f_d = crng.uniform(0.75, 0.95)
        ph = np.cumsum(np.full(n, f_d)) / sr + crng.uniform(0, 1)
        lift = np.sin(np.pi * (ph % 1.0)) ** 2
        slosh = _oct_noise(rng, n, sr, [(80, -10), (160, -4), (320, -4), (640, -8), (1280, -14),
                                        (2560, -20), (5000, -28)])
        slosh = slosh * (0.5 + 0.5 * lift) * (0.8 + 0.2 * _smooth(crng, n, sr, 3.0))
        thuds = np.zeros(n)
        # drops: once or twice a turn, near the top of the drum
        tk = []
        k0 = int(np.floor(ph[0]))
        for k in range(k0, int(ph[-1]) + 2):
            for _ in range(int(crng.integers(1, 3))):
                tk.append((k + crng.uniform(0.35, 0.75) - ph[0]) / f_d)
        for td in tk:
            if not 0.0 <= td < dur:
                continue
            at = int(td * sr)
            th = _hit(sr, crng.uniform(55, 90) * np.array([1.0, 1.6, 2.5, 3.6]), (0.18, 0.12, 0.08, 0.05),
                      (1.0, 0.6, 0.4, 0.2), crng, contact=crng.uniform(0.008, 0.015), noise=0.05)
            _place(thuds, at, th, crng.uniform(0.5, 1.0) / max(np.abs(th).max(), 1e-9))
            kb = int(crng.integers(15, 40))
            bt = td + np.abs(crng.normal(0.0, 0.08, kb))
            rb = _water_radii(crng, kb, 1.5, 9.0, 2.3)
            sp = _water_bubbles(n, sr, bt, 3260.0 / rb, crng.uniform(0.2, 1.0, kb) * np.exp(-(bt - td) / 0.1),
                                damp=1.1, rise=0.12)
            thuds += 0.25 * crng.uniform(0.5, 1.0) * sp / max(np.abs(sp).max(), 1e-9)
        f_m = crng.uniform(95.0, 135.0)
        motor = _lines(np.cumsum(np.full(n, f_m) * (1 + 0.003 * _smooth(crng, n, sr, 2.0))) / sr, (1.0, 0.4, 0.25, 0.1))
        mono = 0.6 * slosh + 1.4 * thuds / max(_rms(thuds), 1e-9) * 0.25 + 0.5 * cab + 0.08 * motor
    else:
        if kind == 1:
            f_d = np.full(n, crng.uniform(12.0, 19.0))
        elif kind == 2:
            top = crng.uniform(12.0, 17.0)
            f_d = 1.0 + (top - 1.0) * np.clip(t / (0.9 * dur), 0.0, 1.0) ** 1.4
        else:
            f_d = np.full(n, crng.uniform(0.8, 0.95))
        ph = np.cumsum(f_d) / sr
        if kind in (1, 2):
            sp = f_d / f_d.max()
            imb = 0.6 + 0.4 * np.sin(TAU * ph) ** 2
            mrpm = f_d * crng.uniform(11.0, 15.0)  # belt ratio
            mph = np.cumsum(mrpm) / sr
            motor = _lines(mph, (1.0, 0.5, 0.35, 0.2, 0.12, 0.08))
            wf = crng.uniform(8.0, 14.0)
            whine = np.sin(TAU * wf * mph) * (wf * mrpm < 4000.0)
            roar = _oct_noise(rng, n, sr, [(100, -10), (200, -4), (400, -3), (800, -6), (1600, -10),
                                           (3200, -16), (6400, -24)])
            rumble = cab * imb
            mono = (rumble * (0.4 + 0.6 * sp) + 0.45 * roar * sp**1.5 + 0.12 * motor * sp
                    + 0.04 * whine * sp**2)
        else:
            # draining: the pump (mains-synchronous, 100 Hz and up) and the gurgle in the hose
            f_p = crng.choice((100.0, 120.0)) * (1 + 0.002 * _smooth(crng, n, sr, 1.0))
            pump = _lines(np.cumsum(f_p) / sr, (1.0, 0.5, 0.3, 0.2, 0.12, 0.08, 0.05))
            tt = _water_times(crng, np.full(n, 60.0) * (0.6 + 0.4 * _smooth(crng, n, sr, 2.0)), sr)
            rr = _water_radii(crng, len(tt), 3.0, 14.0, 2.0)
            gurgle = _water_bubbles(n, sr, tt, 3260.0 / rr, crng.uniform(0.2, 1.0, len(tt)), damp=0.9, rise=0.2)
            water = _oct_noise(rng, n, sr, [(100, -8), (250, -3), (500, -5), (1000, -10), (2000, -16), (5000, -28)])
            mono = 0.35 * pump / _rms(pump) + 0.6 * gurgle / max(_rms(gurgle), 1e-9) * 0.5 + 0.4 * water + 0.5 * cab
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
    direction, with a pause now and then to move to other teeth. An electric
    brush instead holds a steady 250-260 Hz drive under the scrub."""
    n = _n(ev, sr)
    dur = n / sr
    t = np.arange(n) / sr
    kind = seed % 4
    f_s = (crng.uniform(3.2, 4.2), crng.uniform(4.5, 5.8), crng.uniform(2.4, 3.2), 0.0)[kind]
    # stroke envelope: a burst per half stroke, irregular, pauses to move on
    env = np.zeros(n)
    if kind == 3:
        env = 0.75 + 0.25 * _smooth(crng, n, sr, 2.0)
        tp = crng.uniform(1.2, 2.2)
        while tp < dur - 0.3:
            pl = crng.uniform(0.12, 0.3)
            env *= 1.0 - 0.6 * _attack(n, sr, tp, 0.05) * (1.0 - _attack(n, sr, tp + pl, 0.05))
            tp += crng.uniform(1.3, 2.4)
    else:
        tc = 0.0
        nextp = crng.uniform(1.0, 2.2)
        while tc < dur:
            half = 0.5 / f_s * crng.uniform(0.85, 1.15)
            g = crng.uniform(0.6, 1.0)
            e = _bump(sr, half * crng.uniform(0.85, 1.0), crng.uniform(0.15, 0.35), 1.0)
            _place(env, int(tc * sr), e, g)
            tc += half
            if tc > nextp:
                tc += crng.uniform(0.15, 0.4)
                nextp = tc + crng.uniform(1.0, 2.2)
        env = np.maximum(env, 0.03)
    # the scrub: crackle (stick-slip) plus shaped noise
    rate = 6000.0 * env
    scr = _water_crackle(rng, crng, n, sr, rate + 1.0, 700.0, 9000.0, alpha=2.2)
    hiss = _oct_noise(rng, n, sr, [(100, -24), (400, -16), (800, -7), (1600, -7), (3200, -6),
                                   (6400, -9), (11000, -20)])
    scrub = (0.5 * scr / _rms(scr) + hiss) * env
    # the mouth: two resonances that move as the brush goes round
    f1 = 900.0 + 900.0 * _smooth(crng, n, sr, 0.6)
    scrub = _water_resonate(scrub, sr, f1, peaks=2, q=3.0, gain=1.5)
    # foam: tiny bubbles popping
    tt = _water_times(crng, 300.0 * env, sr)
    rr = _water_radii(crng, len(tt), 0.4, 1.5, 2.5)
    foam = _water_bubbles(n, sr, tt, 3260.0 / rr, crng.uniform(0.2, 1.0, len(tt)), damp=1.6, rise=0.1)
    mono = scrub + 0.3 * foam / max(_rms(foam), 1e-9) * np.sqrt(np.mean(env**2))
    if kind == 3:
        f_e = crng.uniform(245.0, 265.0)
        drive = _lines(np.cumsum(np.full(n, f_e)) / sr, (1.0, 0.6, 0.4, 0.25, 0.15, 0.1))
        drive = _air_band(drive, sr, (None, 3000.0, 2, 1.0))
        mono = mono + 0.35 * drive / _rms(drive) * env * _rms(mono)
    # handling: the hand and the brush in the mouth, low and soft
    hand = _oct_noise(rng, n, sr, [(50, -6), (100, 0), (200, -6), (400, -20)]) * env
    mono = mono + 0.15 * hand * _rms(mono)
    mono = mono * _attack(n, sr, 0.0, 0.0004) * _fade_out(n, sr, min(0.2, 0.06 * dur))
    return mono, _decorrelate(mono, sr, crng, span=0.01)


# =============================================================================
# Drinking
# =============================================================================


def _swallow(sr, crng, rng):
    """A swallow: the tongue and the throat move the liquid down with a low,
    damped 'glk' (resonances at 200-400 Hz and ~800 Hz, a quick fall in
    pitch) behind a soft click. No voice: the vocal folds are closed."""
    L = int(0.22 * sr)
    tt = np.arange(L) / sr
    f0 = crng.uniform(200.0, 380.0)
    f = f0 * (1.0 - 0.25 * (1.0 - np.exp(-tt / 0.03)))
    ph = TAU * np.cumsum(f) / sr
    env = (1.0 - np.exp(-tt / 0.003)) * np.exp(-tt / crng.uniform(0.025, 0.045))
    y = env * (np.sin(ph) + 0.4 * np.sin(2.3 * ph) + 0.2 * np.sin(3.9 * ph))
    click = np.zeros(L)
    k = int(0.004 * sr)
    click[:k] = _air_band(rng.standard_normal(k), sr, (600.0, 4000.0, 2, 1.0)) * np.exp(-np.arange(k) / (0.0008 * sr))
    y = y + 0.4 * click / max(np.abs(click).max(), 1e-9)
    return y / max(np.abs(y).max(), 1e-9)


def _sip(sr, crng, rng, length, bright=1.0, slurp=0.0):
    """A sip: the lips draw liquid in with a little air, a short turbulent
    burst (300 Hz-3 kHz) speckled with droplets and small bubbles."""
    L = int(length * sr)
    e = _bump(sr, length, crng.uniform(0.2, 0.5), 1.3)
    nz = _air_band(rng.standard_normal(L), sr, (250.0, 2000.0 * bright, 2, 1.0))
    tt = _water_times(crng, 500.0 * e, sr)
    rr = _water_radii(crng, len(tt), 0.8, 4.0, 2.3)
    bub = _water_bubbles(L, sr, tt, 3260.0 / rr, crng.uniform(0.2, 1.0, len(tt)), damp=1.2, rise=0.2)
    y = (0.6 + slurp) * nz / _rms(nz) * e + bub / max(_rms(bub), 1e-9) * e
    return y / max(np.abs(y).max(), 1e-9)


def _drinking_sip(ev, sr, rng, crng, p, seed):
    """Someone drinking, without their voice: in the ESC-50 class the sound
    is mostly silence (a third of the frames are active) broken by sips and
    gulps once a second or so, dark (85 % of the energy under ~750 Hz) and
    peaky (crest 25 dB). A sip draws the liquid in with a little air; each
    swallow is a low damped knock; a bottle glugs as air bubbles back in
    through the neck; a straw roars and rattles when it reaches the bottom;
    a cup clinks when it is set down."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    out = np.zeros(n)
    tc = 0.0
    if kind == 0 or kind == 3:
        # the rim meets the lips: a faint ceramic tick, the first thing heard
        rim = _hit(sr, crng.uniform(2000, 3000) * np.array([1.0, 2.2, 3.7]), (0.04, 0.025, 0.015), (1.0, 0.4, 0.2),
                   crng, contact=0.0005, noise=0.0)
        _place(out, 0, rim, 0.08 / max(np.abs(rim).max(), 1e-9))
        while tc < dur - 0.9:
            ls = crng.uniform(0.15, 0.35) if kind == 0 else crng.uniform(0.3, 0.6)
            s = _sip(sr, crng, rng, ls, bright=1.0 if kind == 0 else 1.6, slurp=0.0 if kind == 0 else 0.8)
            _place(out, int(tc * sr), s, crng.uniform(0.3, 0.55) if kind == 0 else crng.uniform(0.4, 0.7))
            tg = tc + ls + crng.uniform(0.15, 0.4)
            for _ in range(int(crng.integers(1, 3))):
                _place(out, int(tg * sr), _swallow(sr, crng, rng), crng.uniform(0.7, 1.0))
                tg += crng.uniform(0.35, 0.6)
            tc = tg + crng.uniform(0.3, 0.8)
        if kind == 0 and tc < dur - 0.25:
            # the cup set down on a table: a ceramic clink and a soft thud
            cup = _hit(sr, crng.uniform(1700, 2600) * np.array([1.0, 2.1, 3.4, 4.9]), (0.25, 0.15, 0.09, 0.05),
                       (1.0, 0.5, 0.3, 0.15), crng, contact=0.0004)
            thud = _hit(sr, crng.uniform(120, 200) * np.array([1.0, 2.2]), (0.06, 0.03), (1.0, 0.4), crng,
                        contact=0.003, noise=0.0)
            at = int(min(tc, dur - 0.25) * sr)
            _place(out, at, cup, 0.35 / max(np.abs(cup).max(), 1e-9))
            _place(out, at, thud, 0.6 / max(np.abs(thud).max(), 1e-9))
    elif kind == 1:
        # bottle: glugs (air bubbles back in through the neck) with swallows
        while tc < dur - 0.6:
            run = crng.uniform(0.8, 1.6)
            tg = tc
            k = 0
            while tg < min(tc + run, dur - 0.3):
                r = crng.uniform(5.0, 9.0)
                b = _water_bubbles(int(0.15 * sr), sr, np.array([0.0]), np.array([3260.0 / r]), np.array([1.0]),
                                   damp=0.7, rise=0.3)
                _place(out, int(tg * sr), b, crng.uniform(0.3, 0.6) / max(np.abs(b).max(), 1e-9))
                if k % 2 == 1:
                    _place(out, int((tg + 0.05) * sr), _swallow(sr, crng, rng), crng.uniform(0.6, 0.9))
                tg += crng.uniform(0.17, 0.28)
                k += 1
            tc = tg + crng.uniform(0.5, 1.0)
    else:
        # straw: a steady draw, swallows, and the rattle at the bottom
        t_end = crng.uniform(0.55, 0.75) * dur
        L = int(t_end * sr)
        draw = _air_band(rng.standard_normal(L), sr, (400.0, 2500.0, 2, 1.0))
        e = np.ones(L)
        e[: int(0.02 * sr)] = np.linspace(0.0, 1.0, int(0.02 * sr))
        e *= 0.7 + 0.3 * _smooth(crng, L, sr, 3.0)
        _place(out, 0, draw * e, 0.12 / _rms(draw))
        tg = crng.uniform(0.5, 0.8)
        while tg < t_end:
            _place(out, int(tg * sr), _swallow(sr, crng, rng), crng.uniform(0.6, 0.9))
            tg += crng.uniform(0.6, 0.9)
        # the bottom: air and liquid together, a gurgling rattle
        Lb = int(min(crng.uniform(0.5, 0.9), dur - t_end - 0.05) * sr)
        if Lb > int(0.1 * sr):
            tt = _water_times(crng, np.full(Lb, 120.0), sr)
            rr = _water_radii(crng, len(tt), 1.5, 6.0, 2.2)
            gb = _water_bubbles(Lb, sr, tt, 3260.0 / rr, crng.uniform(0.3, 1.0, len(tt)), damp=1.0, rise=0.2)
            nz = _air_band(rng.standard_normal(Lb), sr, (300.0, 3000.0, 2, 1.0))
            y = gb / max(_rms(gb), 1e-9) * 0.2 + nz / _rms(nz) * 0.1
            y *= _bump(sr, 0.0, 0.1, 0.7, k=Lb)
            _place(out, L, y)
    out = out * _fade_out(n, sr, min(0.15, 0.05 * dur))
    out[: max(2, int(0.0005 * sr))] *= np.linspace(0.0, 1.0, max(2, int(0.0005 * sr)))
    return out, _decorrelate(out, sr, crng, span=0.008)


FNS = {
    "toilet_flush": _toilet_flush,
    "vacuum_cleaner": _vacuum_cleaner,
    "washing_machine": _washing_machine,
    "brushing_teeth": _brushing_teeth,
    "drinking_sip": _drinking_sip,
}

assert set(FNS) == set(ROLES) == set(VARIANTS) == set(PARAMS)
