"""Machines (v2 wave): rotorcraft, aircraft, trains, a chainsaw, a hand saw and
a buzzing insect, as pure DSP.

Each generator is a physical model of where the sound comes from (a rotor's
blade passes, a two-stroke engine's firings, a saw's teeth, an insect's wing
beats), how it moves (distance, Doppler, the ground reflection, air
absorption) and what it was recorded with: the long-term spectrum is pulled
towards the median octave-band profile measured on the matching ESC-50 class
(`_PROFILE`, energy per octave from 25 Hz to 12.8 kHz, dB of the total), with
a little per-seed spread, the way a recordist's distance and microphone would
colour it. ESC-50 is used for measurement and judging only; no audio from it
is in here.

Same contract as `natural.py`: fn(ev, sr, rng, crng, p, seed) -> (left, right),
`crng` picks the variant (it depends on the seed only), `rng` is the event's
own noise. `render_foley` finishes, normalises, reverbs and pans.
"""

from __future__ import annotations

import numpy as np

from .dsp import TAU
from .foley import _attack, _fade_out, _fftconv, _modes_ir, _norm, _smooth
from .natural import _air_absorb, _air_band, _air_narrow, _decorrelate, _harmonic, _n

C = 343.0  # speed of sound, m/s

ROLES = ("helicopter", "airplane", "train", "chainsaw", "hand_saw", "insects_buzz")

VARIANTS = {
    "helicopter": ("hovering close", "flying over", "far off, passing", "approaching or leaving"),
    "airplane": ("jet passing low", "propeller plane passing low", "airliner very low, landing", "airliner climbing out"),
    "train": ("train passing on a curve", "fast train passing, sounding its horn", "freight train passing", "long train, squealing wheels"),
    "chainsaw": ("revving", "cutting in short pulls", "long cuts through a log", "revving and cutting"),
    "hand_saw": ("crosscut, push strokes", "fast rip strokes", "pull saw", "long slow strokes"),
    "insects_buzz": ("house fly", "bumblebee", "honeybee or wasp", "fly at a window"),
}

# Periodic or tonal by nature (a two-stroke's firing, an insect's wingbeat, a
# train's squealing flanges): exempt from the "no buzz or whistle" check the
# noise roles are held to.
TONAL = ("chainsaw", "insects_buzz", "train")

PARAMS = {
    "helicopter": dict(width=0.4, reverb=0.06, reverb_decay=1.2),
    "airplane": dict(width=0.4, reverb=0.05, reverb_decay=1.5),
    "train": dict(width=0.4, reverb=0.06, reverb_decay=1.0),
    "chainsaw": dict(width=0.25, reverb=0.08, reverb_decay=0.9),
    "hand_saw": dict(width=0.2, reverb=0.10, reverb_decay=0.5),
    "insects_buzz": dict(width=0.6, reverb=0.03, reverb_decay=0.4),
}

# Median octave-band energy of the ESC-50 class (dB of the 25 Hz-12.8 kHz
# total; bands 25-50, 50-100, ..., 6.4-12.8 kHz), measured on the pod over
# the class's 40 clips, active frames only.
_EDGES = np.array([25.0, 50.0, 100.0, 200.0, 400.0, 800.0, 1600.0, 3200.0, 6400.0, 12800.0])
_PROFILE = {
    "helicopter": (-16.7, -10.7, -7.2, -7.7, -10.2, -13.8, -19.0, -24.4, -37.1),
    "airplane": (-24.9, -12.5, -7.0, -6.1, -7.9, -11.3, -17.6, -29.2, -44.0),
    "train": (-18.7, -11.6, -8.8, -5.2, -7.7, -12.0, -16.2, -21.7, -29.4),
    "chainsaw": (-32.1, -19.9, -8.1, -7.9, -8.2, -8.5, -9.7, -11.8, -17.2),
    "hand_saw": (-36.5, -24.5, -16.3, -10.0, -7.5, -7.5, -8.6, -9.6, -16.1),
    "insects_buzz": (-35.6, -20.1, -8.4, -5.7, -7.7, -11.4, -15.9, -20.4, -21.2),
}


# -- shared helpers -------------------------------------------------------------


def _match(x, sr, role, crng, amount=0.8, boost=12.0, cut=24.0, spread=1.5, tilt=0.0):
    """Pull the long-term octave spectrum of `x` towards the measured class
    profile (zero-phase, smooth in log frequency). `amount` < 1 keeps some of
    the source's own colour, `spread` dB of per-seed scatter per band, `tilt`
    dB per octave (re 400 Hz) on top: a darker or brighter recording."""
    n = len(x)
    pad = 4096
    m = 1 << (n + 2 * pad - 1).bit_length()
    X = np.fft.rfft(np.pad(x, (pad, pad)), m)
    f = np.fft.rfftfreq(m, 1.0 / sr)
    P = np.abs(X) ** 2
    e = np.array([P[(f >= lo) & (f < hi)].sum() for lo, hi in zip(_EDGES[:-1], _EDGES[1:])]) + 1e-30
    meas = 10 * np.log10(e / e.sum())
    tl = 10 ** (np.asarray(_PROFILE[role]) / 10)
    tgt = 10 * np.log10(tl / tl.sum())
    cen = np.sqrt(_EDGES[:-1] * _EDGES[1:])
    g = (tgt - meas) * amount + crng.normal(0.0, spread, len(e)) + tilt * np.log2(cen / 400.0)
    g = np.clip(g - np.max(g), -cut, 0.0) + min(boost, np.max(g))  # never more than `boost` up
    gf = np.interp(np.log2(np.maximum(f, 1.0)), np.log2(cen), g)
    return np.fft.irfft(X * 10 ** (gf / 20), m)[pad : pad + n]


def _flyby(t, crng, v, d0, tc):
    """Straight, level pass at speed `v`, closest (`d0` m) at time `tc`:
    along-track position and distance."""
    x = v * (t - tc)
    return x, np.sqrt(x**2 + d0**2)


def _lookahead(dist, sr):
    """Extra source samples a moving delay needs when the source comes closer."""
    return int(max(0.0, -(dist - dist[0]).min()) / C * sr) + 8


def _doppler(src, sr, dist, n):
    """`src` (n + lookahead samples) heard from `dist(t)` away: the travel
    time is a moving delay (the Doppler shift falls out of it), relative to
    the start, so the first sample stays at the event start."""
    i = np.arange(n, dtype=np.float64)
    d = (dist - dist[0]) / C * sr
    return np.interp(i - d, np.arange(len(src), dtype=np.float64), src, left=0.0, right=0.0)


def _ground(y, sr, dist, h_src, h_ear=1.6, refl=0.6):
    """The ground reflection of a source `h_src` m up: a second path longer
    by about 2 h_src h_ear / dist. Its moving comb is the 'phasing' of
    every aircraft heard passing over open ground."""
    n = len(y)
    i = np.arange(n, dtype=np.float64)
    dl = 2.0 * h_src * h_ear / np.maximum(dist, 1.0) / C * sr
    return y - refl * np.interp(i - dl, i, y, left=0.0)


def _place(src, sr, x, dist, d0, n, f_dark=2500.0, h_src=None, refl=0.6):
    """A moving source: 1/r, air absorption, ground reflection, Doppler;
    returns (left, right) with a constant-power pan by direction."""
    g = d0 / dist
    ns = len(src)
    gs = np.interp(np.arange(ns), np.arange(n), g)  # level by source time (close enough)
    y = _air_absorb(src, sr, gs, f_dark) * gs
    y = _doppler(y, sr, dist, n)
    if h_src is not None:
        y = _ground(y, sr, dist, h_src, refl=refl)
    side = np.clip(x / dist, -1.0, 1.0)
    return y * np.sqrt(0.5 * (1 - side)), y * np.sqrt(0.5 * (1 + side))


def _edge_env(n, sr, dur, fade=0.4):
    return _attack(n, sr, 0.0, 0.002) * _fade_out(n, sr, min(fade, 0.2 * dur))


def _pulse_train(rate, sr, shape_rise, shape_decay, crng=None, jitter=0.0, per=None):
    """Periodic pulses at `rate(t)` Hz: phase, cycle index, fraction of the
    cycle, and a fast-rise exponential pulse (shape in cycle fractions);
    optional per-cycle amplitude jitter (lognormal, `jitter`) repeating every
    `per` cycles (blade-to-blade differences)."""
    ph = np.cumsum(rate) / sr
    k = ph.astype(int)
    frac = ph - k
    pulse = (1.0 - np.exp(-frac / shape_rise)) * np.exp(-frac / shape_decay)
    if crng is not None and jitter > 0:
        kk = int(k[-1]) + 2
        a = np.exp(jitter * crng.standard_normal(per if per else kk))
        a = a[np.arange(kk) % len(a)]
        pulse = pulse * a[k]
    return ph, k, frac, pulse


def _jitter(rng, n, sr, bw):
    """Unit-variance noise low-passed at `bw` Hz: the cycle-to-cycle
    unsteadiness of anything driven by muscle, turbulence or a rough rail."""
    j = _air_band(rng.standard_normal(n), sr, (None, bw, 2, 1.0))
    return j / (np.std(j) + 1e-12)


# -- helicopter -----------------------------------------------------------------


def _helicopter(ev, sr, rng, crng, p, seed):
    """A helicopter. The main rotor's blades pass at blades x rotor speed:
    2 blades at ~5-7 rev/s (10.5-14 Hz) or 4-5 at ~4-5 rev/s (17-26 Hz);
    ESC-50 helicopters measure an envelope line at 12.4-13 Hz or 25 Hz and a
    comb of rotor harmonics on that spacing. Every pass is a pressure pulse
    (thickness and loading noise: a low harmonic comb) and, with the blade
    cutting the previous blade's tip vortex, an impulsive slap of broadband
    noise (blade-vortex interaction: the 'wop'), strongest ahead of the
    aircraft. Blades are never quite alike, so the pulses repeat per
    revolution (a weak line at the rotor rate). Under it, broadband rotor
    turbulence modulated at the blade rate; the tail rotor, ~5x faster with
    more blades, is a buzz at ~70-100 Hz with harmonics (ESC-50 measures
    81/162/243/324 Hz); the turbine and gearbox add a faint whine. Moving
    variants add distance (1/r, air absorption), Doppler and the ground
    reflection's comb."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    t = np.arange(n) / sr
    if kind == 1:
        v, d0 = crng.uniform(30.0, 55.0), crng.uniform(60.0, 120.0)
        x, dist = _flyby(t, crng, v, d0, crng.uniform(0.35, 0.6) * dur)
    elif kind == 2:
        v, d0 = crng.uniform(30.0, 50.0), crng.uniform(250.0, 500.0)
        x, dist = _flyby(t, crng, v, d0, crng.uniform(0.3, 0.7) * dur)
    elif kind == 3:
        v, d0 = crng.uniform(25.0, 45.0), crng.uniform(40.0, 80.0)
        tc = dur * (1.3 if crng.random() < 0.5 else -0.3)  # closing in, or leaving
        x, dist = _flyby(t, crng, v, d0, tc)
    else:
        d0 = crng.uniform(30.0, 70.0)
        x = d0 * 0.3 * (_smooth(crng, n, sr, 0.3) - 0.5)
        dist = d0 * (1.0 + 0.25 * (_smooth(crng, n, sr, 0.4) - 0.5))
    ns = n + _lookahead(dist, sr)
    ts = np.arange(ns) / sr

    two = crng.random() < 0.6
    bpf0 = crng.uniform(10.5, 14.0) if two else crng.uniform(17.0, 26.0)
    blades = 2 if two else int(crng.choice((4, 5)))
    bpf = bpf0 * (1.0 + 0.01 * (_smooth(crng, ns, sr, 0.5) - 0.5))
    # approaching, the blade-vortex slap beams forward
    ahead = np.interp(ts, t, np.clip(-x / dist, -1.0, 1.0))
    slap_amt = crng.uniform(0.5, 1.0) * (0.55 + 0.45 * ahead) if kind != 0 else np.full(ns, crng.uniform(0.4, 0.9))
    _, k, frac, pulse = _pulse_train(bpf, sr, 0.015, crng.uniform(0.08, 0.16), crng, 0.12, blades)
    loading = pulse - _air_band(pulse, sr, (None, 4.0, 2, 1.0))
    loading = _air_band(loading, sr, (None, 260.0, 2, 1.0))
    sharp = np.exp(-frac / crng.uniform(0.03, 0.06)) * (1.0 - np.exp(-frac / 0.006))
    slap = _air_band(rng.standard_normal(ns), sr, (90.0, 1400.0, 2, 1.0)) * sharp
    turb = _air_band(rng.standard_normal(ns), sr, (40.0, 700.0, 2, 1.0)) * (0.55 + 0.45 * pulse / max(pulse.max(), 1e-9))
    ftr = crng.uniform(70.0, 100.0) * (bpf / bpf0)
    tail = _harmonic(ftr, sr, (1.0, 0.7, 0.45, 0.35, 0.22, 0.15, 0.1, 0.06), phase=crng.uniform(0, TAU))
    tail = tail * (0.8 + 0.2 * np.sin(TAU * np.cumsum(bpf / blades) / sr))  # heard through the main rotor's wash
    whine = _air_narrow(rng, ns, sr, np.full(ns, crng.uniform(1500.0, 3200.0)), 25.0)
    gear = _air_narrow(rng, ns, sr, np.full(ns, crng.uniform(500.0, 900.0)), 8.0)
    src = (1.0 * _norm(loading) + 0.9 * _norm(slap) * slap_amt + 0.5 * _norm(turb)
           + crng.uniform(0.12, 0.3) * _norm(tail) + 0.025 * _norm(whine) + 0.03 * _norm(gear))
    src = _match(src, sr, "helicopter", crng, amount=0.75)
    left, right = _place(src, sr, x, dist, d0 if kind != 0 else float(dist.min()), n,
                         f_dark=2000.0, h_src=None if kind == 0 else float(d0) * 0.8, refl=0.45)
    if kind == 0:
        mono = left + right
        left, right = mono, _decorrelate(mono, sr, crng, span=0.03)
    env = _edge_env(n, sr, dur)
    return left * env, right * env


# -- airplane -------------------------------------------------------------------


def _airplane(ev, sr, rng, crng, p, seed):
    """An aeroplane passing low, as it is heard from the ground: a jet's
    exhaust mixing noise (broadband, peaking a few hundred Hz) whose big
    eddies make the level flicker a few times a second, the fan and shaft
    orders as faint lines (a 'buzz' at 25-60 Hz and its harmonics), the
    fan's blade-pass whine (20-30 blades at a few thousand rpm: 2-4 kHz), and
    for a propeller plane the blade-pass series instead (2 blades at
    2100-3000 rpm: 70-100 Hz). The plane comes in fast (90-140 m/s on approach or climb-out) from
    60-120 m up, so over a few seconds its level climbs by 15-25 dB and its
    closest point is at or past the end: ESC-50 aeroplane clips are this
    rising, dark roar (centroid 150-1000 Hz). The ground reflection makes the
    flyover 'phasing' (a sweeping comb), distance darkens the highs (air
    absorption) and the motion bends the pitch (Doppler)."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    t = np.arange(n) / sr
    v = crng.uniform(60.0, 90.0) if kind == 1 else crng.uniform(90.0, 140.0)
    d0 = crng.uniform(30.0, 70.0) if kind == 2 else crng.uniform(60.0, 120.0)
    x, dist = _flyby(t, crng, v, d0, crng.uniform(0.8, 1.2) * dur)
    ns = n + _lookahead(dist, sr)
    peak = 500.0
    roar = _air_band(rng.standard_normal(ns), sr, (40.0, peak, 2, 1.0), (peak, 2.5 * peak, 2, 0.8),
                     (2.5 * peak, 8000.0, 2, 0.14))
    roar = roar * (1.0 + 0.15 * _jitter(rng, ns, sr, 6.0))  # large eddies: slow, deep flicker
    f1 = (crng.uniform(40.0, 60.0) if kind == 3 else crng.uniform(24.0, 32.0)) * (1 + 0.003 * _jitter(rng, ns, sr, 3.0))
    amps = [0.0] + [crng.uniform(0.4, 1.0) for _ in range(2, 10)]
    src = _norm(roar) + 0.25 * _norm(_harmonic(f1, sr, amps, phase=crng.uniform(0, TAU)))
    if kind == 1:  # propeller: blade-pass series, unsteady blade to blade
        fp = crng.uniform(70.0, 100.0) * (1 + 0.004 * _jitter(rng, ns, sr, 20.0))
        src = src + 0.3 * _norm(_harmonic(fp, sr, [1.0 / k**0.8 for k in range(1, 20)], crng.uniform(0, TAU)))
    else:  # turbofan: the fan's blade-pass whine (2-4 kHz) and its octave
        fw = crng.uniform(2000.0, 4000.0) * (1 + 0.002 * _jitter(rng, ns, sr, 2.0))
        src = src + 0.3 * _norm(sum(_air_narrow(rng, ns, sr, fw * h, 30.0 * h) / h for h in (1, 2)))
    src = _match(src, sr, "airplane", crng, amount=0.3)
    left, right = _place(src, sr, x, dist, d0, n, f_dark=2500.0, h_src=d0 * 0.8, refl=0.5)
    env = _edge_env(n, sr, dur)
    return left * env, right * env


# -- train ----------------------------------------------------------------------


def _train(ev, sr, rng, crng, p, seed):
    """A train passing. Steel wheels on steel rails roll with little loss
    but not quietly: roughness on both makes broadband rolling noise (a few
    hundred Hz to 2 kHz) whose level wanders a few times a second as rough
    and smooth rail go by, and the track and ground carry a low rumble. At
    every rail joint each axle drops and strikes: an impulse that rings the
    wheel and rail (modes ~300 Hz-2 kHz, a few tens of ms). Axles come in
    bogies (two axles ~2.5 m apart) and a car has a bogie at each end, so
    the strikes come in pairs: ta-dum ... ta-dum, the rhythm set by speed. On
    a curve the wheel flanges rub the rail and squeal: narrow tones at 2-6
    kHz that come and go (ESC-50 trains are this mix: a steady roar, the
    clatter and often a squeal). The train is long: its level swells into the
    pass and stays. A fast train may sound its horn: two or three air horns
    tuned to a chord, reed-driven and so rich in harmonics."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    t = np.arange(n) / sr
    v = {0: crng.uniform(15.0, 25.0), 1: crng.uniform(25.0, 35.0), 2: crng.uniform(12.0, 20.0),
         3: crng.uniform(15.0, 30.0)}[kind]
    car = crng.uniform(14.0, 24.0)
    bog = car * crng.uniform(0.62, 0.72)
    axle = crng.uniform(2.2, 2.8)
    first = -crng.uniform(0.0, car)
    base = first + np.arange(0, dur * v / car + 2) * car
    pos = (base[:, None] + np.array([0.0, axle, bog, bog + axle])[None, :]).ravel()
    times = np.sort(pos / v)
    times = times[(times >= 0.0) & (times < dur - 0.05)]
    imp = np.zeros(n)
    np.add.at(imp, (times * sr).astype(int), np.exp(0.3 * crng.standard_normal(len(times))))
    modes = crng.uniform(280.0, 420.0) * np.array([1.0, 1.9, 2.9, 4.6, 6.7]) * np.exp(0.05 * crng.standard_normal(5))
    ir = _modes_ir(np.concatenate([modes, [crng.uniform(60.0, 110.0)]]),
                   [0.06, 0.05, 0.04, 0.03, 0.025, 0.08], [1.0, 0.7, 0.5, 0.35, 0.25, 1.2], sr, int(0.15 * sr))
    lb = int(0.004 * sr)
    burst = _air_band(rng.standard_normal(lb), sr, (300.0, 4000.0, 2, 1.0)) * np.exp(-np.arange(lb) / sr / 0.001)
    clack = _fftconv(imp, ir, n) + 0.5 * _fftconv(imp, burst, n)
    roll = _air_band(rng.standard_normal(n), sr, (180.0, 2200.0, 2, 1.0))
    roll = roll * (1 + 0.3 * _jitter(rng, n, sr, 4.0))
    rumble = _air_band(rng.standard_normal(n), sr, (25.0, 180.0, 2, 1.0))
    clack_g = 2.0 if kind == 2 else 1.6
    src = 0.6 * _norm(roll) + 0.8 * _norm(rumble) + clack_g * _norm(clack)
    # flange squeal: one wheel low and steady-ish, another higher, coming and going
    # stick-slip is a rough sawtooth, not a sine: overtones, and a fast
    # irregular amplitude flutter
    fsq = crng.uniform(1800.0, 3400.0) * (1 + 0.01 * (_smooth(crng, n, sr, 1.0) - 0.5))
    sq = _air_narrow(rng, n, sr, fsq, 15.0)
    for h in (2, 3, 4):
        if fsq.max() * h < 0.45 * sr:
            sq = sq + 0.5 / h * _air_narrow(rng, n, sr, fsq * h, 15.0 * h)
    sq = sq * (1 + 0.6 * _jitter(rng, n, sr, 40.0)).clip(0, None)
    src = src + (0.7 if kind == 3 else 0.6) * _norm(sq) * _smooth(crng, n, sr, 0.8) ** 2
    sq2 = _air_narrow(rng, n, sr, crng.uniform(3500.0, 6000.0) * (1 + 0.01 * (_smooth(crng, n, sr, 1.0) - 0.5)), 25.0)
    src = src + 0.2 * _norm(sq2) * _smooth(crng, n, sr, 1.5) ** 3
    if kind == 1:  # the fast train sounds its horn: reed-driven air horns, a chord rich in harmonics
        h0 = crng.uniform(0.1, 0.5) * dur
        hl = crng.uniform(0.8, 1.6)
        g = np.clip((t - h0) / 0.05, 0, 1) * np.clip((h0 + hl - t) / 0.15, 0, 1)
        base = crng.uniform(250.0, 340.0)
        horn = sum(_harmonic(np.full(n, base * r) * (1 + 0.003 * _jitter(rng, n, sr, 6.0)), sr,
                             [1.0 / k for k in range(1, 16)]) for r in (1.0, 1.2, 1.5))
        src = src + 0.8 * _norm(horn) * g
    src = _match(src, sr, "train", crng, amount=0.9)
    rise = crng.uniform(0.15, 0.5) * dur
    src = src * (0.35 + 0.65 * np.clip(t / rise, 0, 1) ** 1.5)
    left = src
    right = _decorrelate(src, sr, crng, span=0.03)
    env = _edge_env(n, sr, dur)
    return left * env, right * env


# -- chainsaw -------------------------------------------------------------------


def _chainsaw(ev, sr, rng, crng, p, seed):
    """A chainsaw: a single-cylinder two-stroke that fires on every
    revolution, so its note is rpm/60: idle 2700-3300 rpm (45-55 Hz), flat out
    unloaded 10000-12500 (165-210 Hz), pulled down 10-20 % by a cut (ESC-50
    chainsaws measure their series at ~160 Hz and an idle at 40-65 Hz).
    Each firing blows the exhaust port open into a small, barely muffled
    can: a steep pulse and a burst of combustion noise, both a little
    different every time (the two-stroke's rasp; at idle it misses and
    four-strokes). A light flywheel lets the rpm follow the trigger within a
    tenth of a second up and a few tenths down; the 1.6-3 Hz level swings
    ESC-50 measures are the operator's throttle and the load. Above the
    clutch-in speed the chain runs: a rattle, and in wood a spray of chips
    (broadband, 1-6 kHz) whose level follows the load."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    t = np.arange(n) / sr
    idle = crng.uniform(2700.0, 3300.0)
    top = crng.uniform(10000.0, 12500.0)
    thr = np.zeros(n)

    def gate(a, b):
        return ((t >= a) & (t < b)).astype(float)

    # the operator works the trigger: pulls of a fraction of a second to a
    # second with the engine dropping back towards idle between them (the
    # 1.6-3 Hz, 25 dB level swings of ESC-50 chainsaws); in wood each pull
    # is also a cut
    on = {0: (0.25, 0.7), 1: (0.25, 0.7), 2: (0.6, 1.2), 3: (0.3, 0.9)}[kind]
    bite = {0: 0.0, 1: 0.8, 2: 0.8, 3: 0.4}[kind]
    k = 0.1 * dur
    while k < dur - 0.3:
        ln = crng.uniform(*on)
        thr = np.maximum(thr, gate(k, k + ln) * crng.uniform(0.6, 1.0))
        k += ln + crng.uniform(0.25, 0.6)
    load = thr * bite
    # rpm follows the throttle with the flywheel's lag, and sags under load
    want = idle + (top - idle) * thr - 0.18 * (top - idle) * load * thr
    rpm = np.empty(n)
    r = want[0]
    up, dn = 1.0 / (0.08 * sr), 1.0 / (0.28 * sr)
    step = 64
    for i in range(0, n, step):
        w_ = want[i]
        r += (w_ - r) * (1 - np.exp(-step * (up if w_ > r else dn)))
        rpm[i : i + step] = r
    rpm = rpm * (1 + 0.006 * (_smooth(rng, n, sr, 9.0) - 0.5))
    tl = np.clip((rpm - idle) / (top - idle), 0.0, 1.0)  # how hard it is running
    fire = rpm / 60.0
    ph = np.cumsum(fire) / sr
    k = ph.astype(int)
    frac = ph - k
    kk = int(k[-1]) + 2
    amp = np.exp(0.18 * crng.standard_normal(kk))
    miss = crng.random(kk) < 0.12  # idling two-strokes skip firings
    amp = amp * np.where(miss, 0.25, 1.0)
    a_t = amp[k]
    a_t = np.where(tl > 0.3, np.exp(0.12 * crng.standard_normal(kk))[k], a_t)
    pulse = (1.0 - np.exp(-frac / 0.012)) * np.exp(-frac / 0.12)
    lb = int(0.006 * sr)
    bank = _air_band(rng.standard_normal(64 * lb), sr, (400.0, 6000.0, 2, 1.0)).reshape(64, lb) * np.exp(-np.arange(lb) / sr / 0.0025)
    since = (frac / fire * sr).astype(int)
    bark = np.where(since < lb, bank[k % 64, np.minimum(since, lb - 1)], 0.0) / max(np.abs(bank).max(), 1e-12)
    exc = a_t * (pulse + 0.35 * bark)
    exc = exc - exc.mean()
    can = _fftconv(exc, _modes_ir(crng.uniform(380.0, 520.0) * np.array([1.0, 2.1, 3.3]), [0.03, 0.02, 0.015],
                                  [1.0, 0.6, 0.4], sr, n), n)
    ex = _norm(exc) + 0.4 * _norm(can)
    lo, mid, hi = _air_band(ex, sr, (40.0, 300.0, 2, 1.0), (300.0, 2000.0, 2, 1.0), (2000.0, 8000.0, 2, 1.0), split=True)
    engine = lo + (0.5 + 0.6 * tl) * mid + (0.25 + 0.5 * tl) * hi
    chain_on = np.clip((rpm - 4500.0) / 2000.0, 0.0, 1.0)
    chain = _air_band(rng.standard_normal(n), sr, (1500.0, 7000.0, 2, 1.0)) * chain_on * (0.6 + 0.4 * np.exp(-frac / 0.3))
    chips = _air_band(rng.standard_normal(n), sr, (700.0, 6000.0, 2, 1.0))
    chips = chips * load * thr * (0.5 + 0.5 * _smooth(rng, n, sr, 25.0)) * chain_on
    mono = _norm(engine) * (0.45 + 0.55 * tl) + 0.3 * _norm(chain) + 0.7 * _norm(chips)
    mono = _match(mono, sr, "chainsaw", crng, amount=0.7)
    env = _edge_env(n, sr, dur, fade=0.25)
    mono = mono * env
    return mono, _decorrelate(mono, sr, crng, span=0.02)


# -- hand saw -------------------------------------------------------------------


def _hand_saw(ev, sr, rng, crng, p, seed):
    """A hand saw in wood. The arm drives the blade back and forth (strokes
    of 0.25-0.45 m, a full cycle every 0.35-0.75 s), its speed rising and
    falling through each stroke and stopping at each end: ESC-50 hand saws
    measure a deep (20 dB) envelope line at 1.6-6.6 Hz. On the cutting stroke
    (the push for a Western saw, the pull for a Japanese one) each tooth
    tears a chip: a tiny impact, at a rate of speed / tooth pitch (6-12
    teeth per inch: 2-4 mm), so the rasp rises and falls in pitch with the
    stroke (a few hundred Hz at full speed). The return stroke drags the
    teeth back with almost as much bite, so both strokes are heard. The chips ring the thin steel blade (modes
    1-5 kHz, damped by the kerf) and the board (a few hundred Hz); the blade
    rubbing the kerf adds broadband friction noise."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    t = np.arange(n) / sr
    period = {0: crng.uniform(0.6, 0.85), 1: crng.uniform(0.4, 0.55), 2: crng.uniform(0.55, 0.8),
              3: crng.uniform(0.95, 1.25)}[kind]
    if kind != 1:  # ESC-50 sawing is brisk: 2-3 strokes a second
        period *= 0.6
    stroke = {0: 0.3, 1: 0.22, 2: 0.28, 3: 0.42}[kind] * crng.uniform(0.85, 1.15)
    ppi = {0: crng.uniform(7.0, 9.0), 1: crng.uniform(5.0, 6.5), 2: crng.uniform(14.0, 18.0),
           3: crng.uniform(6.0, 8.0)}[kind]
    pitch = 0.0254 / ppi
    # the arm's rhythm drifts a little stroke to stroke
    per = period * (1 + 0.08 * (_smooth(crng, n, sr, 1.0 / period) - 0.5))
    phase = np.cumsum(1.0 / per) / sr + crng.uniform(0.06, 0.2)  # start mid-stroke
    s = np.sin(TAU * phase)
    speed = np.pi * stroke / per * np.abs(s)  # m/s
    cutting = (s > 0) if kind != 2 else (s < 0)
    bite = np.where(cutting, 1.0, crng.uniform(0.6, 0.9))
    # strokes are not all alike: depth of bite per stroke
    sk = np.floor(2 * phase).astype(int)
    sv = np.exp(0.2 * crng.standard_normal(int(sk.max()) + 2))
    bite = bite * sv[sk]
    if kind == 3:  # the first strokes start the kerf: short and light
        bite = bite * np.clip(0.3 + t / 1.2, 0, 1)
    tooth_ph = np.cumsum(speed / pitch) / sr
    ti = np.nonzero(np.diff(np.floor(tooth_ph)) > 0)[0] + 1
    imp = np.zeros(n)
    imp[ti] = (speed[ti] ** 0.8) * bite[ti] * np.exp(0.5 * rng.standard_normal(len(ti)))
    lt = int(0.003 * sr)
    chip = _air_band(rng.standard_normal(lt), sr, (800.0, 7000.0, 2, 1.0)) * np.exp(-np.arange(lt) / sr / 0.0008)
    rasp = _fftconv(imp, chip, n)
    bf = crng.uniform(1100.0, 1800.0) * np.array([1.0, 1.6, 2.4, 3.3, 4.1])
    board = crng.uniform(180.0, 420.0) * np.array([1.0, 2.3, 3.9])
    ring = _fftconv(imp, _modes_ir(np.concatenate([bf, board]), [0.02, 0.018, 0.015, 0.012, 0.01, 0.04, 0.03, 0.02],
                                   [0.5, 0.45, 0.4, 0.3, 0.25, 0.8, 0.5, 0.3], sr, int(0.08 * sr)), n)
    fric = _air_band(rng.standard_normal(n), sr, (1200.0, 8000.0, 2, 1.0)) * (speed / max(speed.max(), 1e-9)) * (0.4 + 0.6 * bite)
    mono = _norm(rasp) + 0.25 * _norm(ring) + 1.3 * _norm(fric)
    mono = _match(mono, sr, "hand_saw", crng, amount=0.4)
    env = _edge_env(n, sr, dur, fade=0.2)
    mono = mono * env
    return mono, _decorrelate(mono, sr, crng, span=0.015)


# -- insects --------------------------------------------------------------------


def _insects_buzz(ev, sr, rng, crng, p, seed):
    """A flying insect's buzz is its wings: each beat pushes the air twice
    (down- and upstroke), so the sound is a harmonic series on the wingbeat
    rate with a strong second harmonic: a house fly ~190-230 Hz, a honeybee
    ~230 Hz, a bumblebee ~130-170 Hz (ESC-50 insects measure lines at
    190-230 Hz and their octaves). The flight muscle holds the rate but no
    two beats are alike: the pitch jitters by ~3% beat to beat and the level
    flutters, and each stroke sheds a puff of turbulent air (noise pulsed at
    twice the wingbeat). The rate shifts a few percent more as the insect
    climbs, turns or brakes; its flight path takes it from a few cm to a few
    metres from the ear, so the level swings by 10-30 dB (ESC-50: 11-25 dB)
    and the image moves; facing towards or away changes the brightness. It is
    recorded outdoors or in a room: a dark, breathing air bed sits under it.
    A fly at a window buzzes in bursts as it bumps the glass."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    t = np.arange(n) / sr
    f0 = {0: crng.uniform(180.0, 230.0), 1: crng.uniform(120.0, 165.0), 2: crng.uniform(215.0, 250.0),
          3: crng.uniform(190.0, 240.0)}[kind]
    agile = {0: 0.06, 1: 0.025, 2: 0.04, 3: 0.05}[kind]
    path = _smooth(crng, n, sr, crng.uniform(0.8, 2.0))
    dist = 0.08 + 3.0 * path**1.5  # m from the ear
    vel = np.gradient(dist) * sr
    f = f0 * (1 + agile * (_smooth(crng, n, sr, 1.5) - 0.5) + 0.03 * _jitter(rng, n, sr, 80.0))
    f = f * (1 - vel / C)  # Doppler (small)
    hk = np.arange(1, 21)
    amps = 1.0 / hk**1.3
    amps[1] *= crng.uniform(1.1, 1.6)
    amps = amps * np.exp(0.25 * crng.standard_normal(len(hk)))
    ph0 = crng.uniform(0, TAU)
    face = _smooth(crng, n, sr, 1.0)  # towards (bright) or away (dull)
    lo = _harmonic(f, sr, np.where(hk <= 3, amps, 0.0), ph0)
    hi = _harmonic(f, sr, np.where(hk > 3, amps, 0.0), ph0)
    buzz = (lo + (0.5 + 0.9 * face) * hi) * (1 + 0.15 * _jitter(rng, n, sr, 60.0))
    ph = np.cumsum(f) / sr
    wing = _air_band(rng.standard_normal(n), sr, (300.0, 6000.0, 2, 1.0)) * np.exp(-((ph * 2) % 1.0) / 0.15)
    sig = _norm(buzz) + 0.25 * _norm(wing)
    level = 0.08 / dist
    if kind == 3:  # bursts, with the insect resting on the glass between
        on = np.zeros(n)
        k_ = 0.0
        while k_ < dur:
            ln = crng.uniform(0.4, 1.3)
            on[(t >= k_) & (t < k_ + ln)] = 1.0
            k_ += ln + crng.uniform(0.15, 0.5)
        on[: int(0.05 * sr)] = 1.0
        w = int(0.03 * sr)
        on = np.convolve(on, np.hanning(w) / np.hanning(w).sum(), mode="same")
        on[: int(0.02 * sr)] = 1.0
        level = level * (0.03 + 0.97 * on)
    mono = sig * level
    mono = mono / (np.sqrt(np.mean(mono**2)) + 1e-12)
    bed = _air_band(rng.standard_normal(n), sr, (40.0, 400.0, 2, 1.0), (400.0, 3000.0, 2, 0.35), (3000.0, 10000.0, 2, 0.12))
    mono = mono + 0.24 * _norm(bed * (0.8 + 0.4 * _smooth(rng, n, sr, 0.5)))
    mono = _match(mono, sr, "insects_buzz", crng, amount=0.5, boost=6.0)
    side = np.clip(1.6 * (_smooth(crng, n, sr, 0.7) - 0.5), -0.8, 0.8)
    env = _edge_env(n, sr, dur, fade=0.3)
    mono = mono * env
    return mono * np.sqrt(0.5 * (1 - side)), mono * np.sqrt(0.5 * (1 + side))


FNS = {
    "helicopter": _helicopter,
    "airplane": _airplane,
    "train": _train,
    "chainsaw": _chainsaw,
    "hand_saw": _hand_saw,
    "insects_buzz": _insects_buzz,
}

assert set(FNS) == set(ROLES) == set(VARIANTS) == set(PARAMS) == set(_PROFILE)
