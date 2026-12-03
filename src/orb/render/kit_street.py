"""Street and DIY sounds: a car door, a car passing, a bicycle bell, a
cordless drill, a hammer driving a nail, a lawn mower and a pedestrian
crossing's signal.

Built like the other v2 kits and rendered through the same
`foley.render_foley` path (high-pass, smooth low-pass, peak normalisation, a
small reverb, fades to exactly zero, constant-power pan). Every model is a
physical description of the source: struck things are force pulses into
banks of damped modes (contact time sets the hardness, the modes and their
decay set the material), engines and motors are firing or rotation pulse
trains through the pipes, cans and decks they drive, a moving car is placed
along its path (1/r, air absorption, the ground reflection, Doppler as a
moving delay). No samples, no voices.

The numbers were measured on small CC0 sets from the FSD50K eval split
(Car_passing_by, Bicycle_bell, Drill, Hammer, and clips tagged car door, lawn
mower, hammering nails): octave-band balance of the active frames (63 Hz-8
kHz, dB re the loudest band: `_PROFILE`), the per-onset decay to -20 dB, the
onset rate, the strongest stable partials and lines, and for the passes the
level rise and fall around the closest point. They are quoted next to the
code that uses them ("ref:"). Like `kit_machines`, the long-term spectrum is
pulled part of the way towards the measured profile, the way a recordist's
distance and microphone would colour it; no audio from the references is in
here.

Same contract as `natural.py`: fn(ev, sr, rng, crng, p, seed) -> (left,
right), `crng` picks the documented variant (`VARIANTS`, `seed % 4`), `rng`
is the event's own noise (so a repeated hit in a cue is the same object, not
a copy). Every model is deterministic.
"""

from __future__ import annotations

import numpy as np

from .dsp import TAU
from .foley import _attack, _burst, _fade_out, _fftconv, _modes_ir, _norm, _pulse, _smooth
from .kit_machines import _flyby, _lookahead, _place
from .natural import _air_band, _air_narrow, _decorrelate, _harmonic, _n

ROLES = (
    "car_door",
    "car_pass",
    "bicycle_bell",
    "drill",
    "hammer_nail",
    "lawn_mower",
    "traffic_light_beep",
)

VARIANTS = {
    "car_door": "seed % 4 = 0 car door shut, 1 car door slammed (trim rattles), 2 car door opened, "
                "3 car door opened and shut again",
    "car_pass": "seed % 4 = 0 car passing at town speed, 1 fast car passing on an open road, "
                "2 car passing on a wet road, 3 car pulling away past the listener (accelerating)",
    "bicycle_bell": "seed % 4 = 0 one ding, 1 ring-ring (two strikes), 2 rotary bell trill (brrring), "
                    "3 impatient rings (three or four strikes)",
    "drill": "seed % 4 = 0 drilling into wood (spins up, bites, breaks through), 1 trigger blips running free, "
             "2 driving a screw (slows as it sinks, clutch ratchets), 3 hammer drill into masonry",
    "hammer_nail": "seed % 4 = 0 nailing into a board (taps, blows, flush), 1 fast hammering (nail after nail), "
                   "2 tapping in small panel pins, 3 heavy blows into a beam (framing)",
    "lawn_mower": "seed % 4 = 0 mowing steadily close by, 1 mower pushed past the listener, "
                  "2 pull-started, catches and runs up, 3 bogging down in thick grass and recovering",
    "traffic_light_beep": "seed % 4 = 0 rapid crossing bleeps (pelican style), 1 slow locator tick (wait), "
                          "2 rapid walk ticks (cross now), 3 button pressed, confirmation beep, then ticks",
}

PARAMS: dict[str, dict[str, float]] = {
    "car_door": dict(width=0.25, reverb=0.1, reverb_decay=0.8),
    "car_pass": dict(width=0.7, reverb=0.05, reverb_decay=1.0),
    "bicycle_bell": dict(width=0.25, reverb=0.06, reverb_decay=0.8),
    "drill": dict(width=0.2, reverb=0.08, reverb_decay=0.45),
    "hammer_nail": dict(width=0.2, reverb=0.10, reverb_decay=0.5),
    "lawn_mower": dict(width=0.3, reverb=0.04, reverb_decay=0.9),
    "traffic_light_beep": dict(width=0.2, reverb=0.10, reverb_decay=0.9),
}

# A bell's partials, a motor's whine and its gear mesh, a mower's blade
# passes, a nail ringing as it is driven and a crossing's beeper are lines by
# nature, so the "no whistle line" and "no buzz" checks do not apply to them.
TONAL = ("bicycle_bell", "drill", "hammer_nail", "lawn_mower", "traffic_light_beep")

# Octave-band balance of the CC0 references (63, 125, ..., 8000 Hz; dB re the
# loudest band, median over clips, active frames only).
_CENTRES = 63.0 * 2.0 ** np.arange(8)
_PROFILE = {
    "car_door": (0.0, -3.4, -6.1, -9.3, -11.0, -16.0, -18.0, -22.0),  # 8 clips
    "car_pass": (-5.3, -6.2, -7.7, -6.6, -3.2, -9.3, -17.0, -22.0),  # 26 clips
    "drill": (-31.0, -16.0, -15.0, -12.0, -6.4, -2.2, -1.1, -5.6),  # 13 clips
    "hammer_nail": (-16.0, -7.0, -6.0, -6.0, -7.0, -8.0, -12.0, -15.0),  # 14 clips
    "lawn_mower": (-11.0, -3.0, 0.0, -10.6, -14.0, -18.0, -23.0, -24.0),  # 4 clips
}


# -- helpers -------------------------------------------------------------------


def _color(x, sr, role, crng, amount=0.6, spread=1.5, cut=24.0, boost=12.0):
    """Pull the long-term octave balance of `x` part of the way (`amount`)
    towards the measured `_PROFILE`, smooth in log frequency, zero phase,
    with `spread` dB of per-seed scatter per band (another microphone, another
    distance). Outside the measured octaves the gain is held flat."""
    n = len(x)
    pad = 4096
    m = 1 << (n + 2 * pad - 1).bit_length()
    X = np.fft.rfft(np.pad(x, (pad, pad)), m)
    f = np.fft.rfftfreq(m, 1.0 / sr)
    P = np.abs(X) ** 2
    lo, hi = _CENTRES / np.sqrt(2.0), _CENTRES * np.sqrt(2.0)
    e = np.array([P[(f >= a) & (f < b)].sum() for a, b in zip(lo, hi)]) + 1e-30
    meas = 10 * np.log10(e / e.max())
    tgt = np.asarray(_PROFILE[role])
    g = (tgt - meas) * amount + crng.normal(0.0, spread, len(e))
    g = np.clip(g - g.max(), -cut, 0.0) + min(boost, g.max())
    gf = np.interp(np.log2(np.maximum(f, 1.0)), np.log2(_CENTRES), g)
    return np.fft.irfft(X * 10 ** (gf / 20), m)[pad : pad + n]


def _strike(out, sr, at, amp, contact, freqs, t60s, gains):
    """Add one blow at sample `at`: a half-sine force of `contact` s through a
    bank of damped modes (an IR of its own, so each blow can ring at its own
    pitch: a nail that gets shorter, a different spot on a board)."""
    n = len(out)
    if at >= n or amp == 0:
        return
    k = min(n - at, int(1.1 * max(t60s) * sr) + int(contact * sr) + 2)
    pulse = _pulse(k, 0, max(2, int(contact * sr)))
    ir = _modes_ir(freqs, t60s, gains, sr, k)
    out[at : at + k] += amp * _fftconv(pulse, ir, k)


def _hits(rng, n, sr, times, amps, length, lo, hi, rise=0.0002):
    """The rough part of each contact (crushed fibres, a scuffed latch): a
    short noise burst per hit, band-limited to [lo, hi]."""
    out = np.zeros(n)
    for tm, a in zip(times, amps):
        at = int(tm * sr)
        if 0 <= at < n:
            out += a * _burst(rng, n, at, int(6 * length * sr) + 2, length, sr, rise=rise)
    return _air_band(out, sr, (lo, hi, 2, 1.0))


def _follow(want, sr, up, down, start=None, step=64):
    """A first-order lag (a motor's or an engine's inertia): the speed chases
    `want` with time constant `up` s when rising and `down` s when falling."""
    n = len(want)
    out = np.empty(n)
    r = want[0] if start is None else start
    ku, kd = 1.0 - np.exp(-step / (up * sr)), 1.0 - np.exp(-step / (down * sr))
    for i in range(0, n, step):
        w = want[i]
        r += (w - r) * (ku if w > r else kd)
        out[i : i + step] = r
    return out


def _gate(t, a, b, edge=0.01):
    """1 between a and b with short raised-cosine edges."""
    up = np.clip((t - a) / edge, 0.0, 1.0)
    dn = np.clip((b - t) / edge, 0.0, 1.0)
    return (0.5 - 0.5 * np.cos(np.pi * up)) * (0.5 - 0.5 * np.cos(np.pi * dn))


def _onset(n, sr):
    """A 0.5 ms raised-cosine opening (no step click at the event start)."""
    return _attack(n, sr, 0.0, 0.0005)


# =============================================================================
# Car door
# =============================================================================


def _car_door(ev, sr, rng, crng, p, seed):
    """A car door shut. The door (a 20-30 kg steel shell) meets its rubber
    seals over a few ms (a soft, long contact), and squeezes the cabin: the
    air inside is a stiff spring, so the whole car answers with a low
    'whump' (40-75 Hz, the cabin and the door's breathing mode), the door
    skin rings in a few panel modes (150-800 Hz). The latch closes in two
    stages, a few ms apart: steel on steel, so two short bright clacks (1-4
    kHz) under the thud. Slammed, the trim and the window rattle for a few
    tens of ms. Opening it is a handle click, the latch springing free with a
    clunk, the seal letting go (a soft low pop), and the door check strap
    clicking through its detents as the door swings out.
    ref (car door, 8 clips): bands 63/125/250/500/1k/2k/4k = 0/-3.4/-6.1/-9.3/-11/-16/-18 dB,
    centroid ~130 Hz, peaks at 60-110 and 200-600 Hz and a latch at 1-3 kHz,
    decay to -20 dB ~75 ms."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    sc = min(1.0, dur / 1.2)
    f_cab = crng.uniform(40.0, 75.0)
    panel = np.array((165.0, 250.0, 340.0, 470.0, 640.0, 830.0)) * crng.uniform(0.85, 1.15, 6)
    latch_f = np.array((1250.0, 1900.0, 2700.0, 3600.0)) * crng.uniform(0.85, 1.15, 4)
    body = np.zeros(n)
    latch = np.zeros(n)
    rough = np.zeros(n)

    def shut(t0, force):
        at = int(t0 * sr)
        # each shut is its own: door speed (contact time), where the skin is
        # hit (panel mode gains), seal and window state (small mode shifts)
        contact = crng.uniform(0.004, 0.007) * rng.uniform(0.75, 1.3)
        _strike(body, sr, at, force, contact,
                np.r_[f_cab * rng.uniform(0.95, 1.05), panel * rng.uniform(0.94, 1.06, 6)],
                np.r_[0.3, 0.2, 0.16, 0.14, 0.11, 0.085, 0.07] * rng.uniform(0.8, 1.2),
                np.r_[1.0, 0.9, 0.8, 0.7, 0.6, 0.45, 0.3] * crng.uniform(0.8, 1.2, 7) * rng.uniform(0.5, 1.5, 7))
        # the door bounces once on the compressed seal before the latch holds:
        # a second, weaker squeeze a few ms on, at a phase of its own each time
        rb = rng.uniform(0.005, 0.016)
        _strike(body, sr, at + int(rb * sr), force * rng.uniform(0.3, 0.6), contact * 1.3,
                np.r_[f_cab, panel[:3]], (0.14, 0.09, 0.07, 0.06), (1.0, 0.5, 0.35, 0.25))
        d2 = crng.uniform(0.003, 0.009) * rng.uniform(0.8, 1.2)  # second stage of the latch
        # steel on steel first; the second stage is the damped catch, softer
        for dt, a, c in ((0.0, 1.0, 0.00015), (d2, rng.uniform(0.4, 0.7), 0.0005)):
            _strike(latch, sr, at + int(dt * sr), force * a, c, latch_f, (0.03, 0.022, 0.016, 0.01), (1.0, 0.7, 0.5, 0.3))
        rough[:] += _hits(rng, n, sr, (t0, t0 + d2), (force, 0.2 * force), 0.0015, 800.0, 4000.0)

    def open_(t0):
        at = int(t0 * sr)
        # the handle's lever clicks, then the latch springs free
        _strike(latch, sr, at, 0.35, 0.0003, np.array((2300.0, 3400.0)) * crng.uniform(0.9, 1.1, 2), (0.012, 0.008), (1.0, 0.5))
        tl = t0 + crng.uniform(0.025, 0.06) * rng.uniform(0.9, 1.1)
        _strike(latch, sr, int(tl * sr), 0.7, 0.0008, latch_f * 0.8, (0.025, 0.02, 0.012, 0.008), (1.0, 0.6, 0.4, 0.2))
        _strike(body, sr, int(tl * sr), 0.25, 0.003, np.r_[f_cab * 1.2, panel[:3]], (0.08, 0.05, 0.04, 0.03), (1.0, 0.4, 0.3, 0.2))
        # the seal lets go: a soft, slow low pop
        ts = tl + crng.uniform(0.03, 0.07)
        _strike(body, sr, int(ts * sr), 0.35, crng.uniform(0.008, 0.014), np.r_[f_cab * 1.4, panel[0]], (0.06, 0.04), (1.0, 0.3))
        rough[:] += 0.4 * _hits(rng, n, sr, (ts,), (1.0,), 0.012, 200.0, 1500.0, rise=0.003)
        # the check strap's detents as it swings
        for k in range(2):
            td = ts + (crng.uniform(0.18, 0.3) + k * crng.uniform(0.12, 0.2)) * sc
            _strike(body, sr, int(td * sr), 0.18, 0.001, np.r_[panel[1:4], latch_f[0]], (0.03, 0.025, 0.02, 0.012), (0.6, 1.0, 0.6, 0.3))

    if kind == 0:
        shut(0.0, 1.0)
    elif kind == 1:
        shut(0.0, 1.0)
        tr = 0.004 + np.sort(crng.uniform(0.0, 0.08, int(crng.integers(5, 9)))) * rng.uniform(0.9, 1.1)
        trim = np.zeros(n)
        tf = np.array((520.0, 900.0, 1400.0)) * crng.uniform(0.8, 1.2, 3)
        for tm in tr:
            _strike(trim, sr, int(tm * sr), rng.uniform(0.2, 0.6) * np.exp(-tm / 0.05), 0.0004, tf, (0.012, 0.01, 0.008), (1.0, 0.7, 0.4))
        latch += 0.6 * _norm(trim) * np.abs(latch).max()
    elif kind == 2:
        open_(0.0)
    else:
        open_(0.0)
        shut(crng.uniform(0.55, 0.7) * sc, 0.9)
    mono = _norm(body) + crng.uniform(0.2, 0.3) * rng.uniform(0.7, 1.4) * _norm(latch) * (1.6 if kind >= 2 else 1.0) + 0.1 * _norm(rough)
    mono = _color(mono, sr, "car_door", crng, amount=0.8)
    mono *= _onset(n, sr) * _fade_out(n, sr, min(0.15, 0.1 * dur))
    return mono, _decorrelate(mono, sr, crng, taps=4)


# =============================================================================
# Car passing
# =============================================================================


def _car_pass(ev, sr, rng, crng, p, seed):
    """A car driving past. Above walking pace the tyres are what you hear:
    the tread blocks slap the road and pump air out of the grooves, a broad
    band peaked around 600-1100 Hz that grows with speed (~ v^3); under it
    the engine (four cylinders, firing at rpm/30 Hz, a full harmonic series
    out of the exhaust), and at speed the rush of air round the body. Each
    source is placed along a straight path: 1/r, air absorption, the tyres'
    ground reflection (a few cm up, so the first comb notch sweeps the
    mids), and the travel time as a moving delay, so the pitch drops as it
    passes (the Doppler 'neeoow'). The car body shields the tyres to the
    front and the back, so the noise beams sideways and the pass rises and
    falls more steeply than 1/r alone. On a wet road the tyres also throw
    spray: a hiss that follows the tyre noise. Pulling away, the engine
    revs up through a gear as it leaves.
    ref (Car_passing_by, 26 clips): bands 63/125/250/500/1k/2k/4k/8k =
    -5.3/-6.2/-7.7/-6.6/-3.2/-9.3/-17/-22 dB (the tyre peak is the 1 kHz
    octave), close passes rise ~25 dB over the second before the closest
    point and fall 16-20 dB in the second after, engine lines at 60-180 Hz."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    t = np.arange(n) / sr
    v = crng.uniform(*{0: (11.0, 15.0), 1: (22.0, 28.0), 2: (12.0, 17.0), 3: (7.0, 10.0)}[kind])
    d0 = crng.uniform(*{0: (3.0, 5.0), 1: (5.0, 8.0), 2: (3.0, 5.0), 3: (2.5, 4.0)}[kind])
    tc = crng.uniform(0.45, 0.55) * dur
    x, dist = _flyby(t, crng, v, d0, tc)
    ns = n + _lookahead(dist, sr)
    ts = np.arange(ns) / sr
    # tyres: a band peaked where the tread pumps air, plus the broad roll
    ft = crng.uniform(650.0, 1000.0) * (v / 14.0) ** 0.25
    tyre = _air_band(rng.standard_normal(ns), sr, (ft / 1.7, ft * 1.7, 2, 1.0), (120.0, 4000.0, 1, 0.3))
    tyre = tyre * (1.0 + 0.15 * (_smooth(rng, ns, sr, 6.0) - 0.5))  # the road's texture changes
    # engine: firing harmonics, a little uneven, low-passed by the exhaust
    rpm = crng.uniform(*{0: (1700.0, 2300.0), 1: (2500.0, 3100.0), 2: (1700.0, 2300.0), 3: (1500.0, 1800.0)}[kind])
    rpm = np.full(ns, rpm) * (1.0 + 0.01 * (_smooth(crng, ns, sr, 1.5) - 0.5))
    thr = 0.3
    if kind == 3:  # pulls away: revs climb through the pass
        u = np.clip((ts - 0.3 * dur) / (0.6 * dur), 0.0, 1.0)
        rpm = rpm * (1.0 + crng.uniform(0.8, 1.2) * u**1.3)
        thr = 0.4 + 0.6 * u
    fire = rpm * 4.0 / 120.0
    amps = np.array((1.0, 0.7, 0.55, 0.4, 0.3, 0.22, 0.15, 0.1, 0.07, 0.05)) * crng.uniform(0.7, 1.3, 10)
    eng = _harmonic(fire, sr, amps) + 0.3 * _harmonic(fire / 2.0, sr, (0.5, 0.0, 0.3), phase=crng.uniform(0, TAU))
    eng = eng * (1.0 + 0.3 * (_smooth(rng, ns, sr, 20.0) - 0.5))
    eng = _air_band(eng + 0.3 * _norm(_air_band(rng.standard_normal(ns), sr, (60.0, 600.0, 2, 1.0))) * np.std(eng), sr, (None, 2500.0, 4, 1.0))
    wind = _air_band(rng.standard_normal(ns), sr, (40.0, 500.0, 2, 1.0))
    g_eng = {0: 0.35, 1: 0.2, 2: 0.3, 3: 0.9}[kind] * (thr if kind == 3 else 1.0)
    src = _norm(tyre) + g_eng * _norm(eng) + (0.15 * (v / 20.0) ** 2) * _norm(wind)
    if kind == 2:  # spray off a wet road, thrown by the tyres
        spray = _air_band(rng.standard_normal(ns), sr, (1200.0, 5500.0, 2, 1.0))
        src = src + crng.uniform(0.5, 0.8) * _norm(spray) * (0.6 + 0.4 * _smooth(rng, ns, sr, 8.0))
    src = _color(src, sr, "car_pass", crng, amount=0.5)
    # the body shields the tyres fore and aft: the noise beams sideways
    beam = np.interp(np.arange(ns), np.arange(n), (d0 / dist) ** 0.6)
    left, right = _place(src * beam, sr, x, dist, d0, n, f_dark=2000.0, h_src=0.35, refl=0.5)
    env = _onset(n, sr) * _fade_out(n, sr, min(0.4, 0.2 * dur))
    return left * env, right * env


# =============================================================================
# Bicycle bell
# =============================================================================


def _bicycle_bell(ev, sr, rng, crng, p, seed):
    """A bicycle bell: a thumb lever flicks a small steel striker against a
    pressed steel (or brass) dome. A shallow dome's partials are far from
    harmonic, near f1 x (1, 2.55, 4.55, 7.0), and the upper ones carry most of
    the sound (the striker is hard and its contact is ~0.1 ms). The dome is
    not perfectly round, so every partial is a close doublet tens of Hz
    apart: the ring beats, and the two ears hear different blends of each
    pair. A rotary bell's thumb wheel spins a pair of clappers inside, so it
    strikes many times a second (the 'brrring').
    ref (Bicycle_bell, 27 clips): f1 1.5-3 kHz, partial ratios ~1 : 2.55 : 4.55 : 7.0
    (the 2nd or 3rd strongest), doublets 30-60 Hz apart, bands peak at 8 kHz
    (4k -10 dB, 16k -6 dB, 1k -29 dB), decay to -20 dB ~170 ms, ~6 strikes/s."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    f1 = crng.uniform(1800.0, 3000.0)
    ratios = np.array((1.0, 2.55, 4.55, 7.0)) * crng.uniform(0.985, 1.015, 4)
    ratios[0] = 1.0
    fr = f1 * ratios
    split = crng.uniform(30.0, 60.0, 4)
    t60 = np.array((1.6, 1.0, 0.6, 0.35)) * crng.uniform(0.8, 1.2)
    gains = np.array((0.22, 1.0, 0.95, 0.45)) * crng.uniform(0.7, 1.3, 4)
    gains = gains * (fr < 10500.0)  # what is left above is cut by the band limit anyway
    sc = min(1.0, dur / 1.2)
    if kind == 0:
        times, amps = [0.0], [1.0]
    elif kind == 1:
        g = crng.uniform(0.12, 0.2) * sc
        times, amps = [0.0, g], [1.0, crng.uniform(0.75, 1.0)]
    elif kind == 2:  # rotary: two clappers, many strikes a second
        rate = crng.uniform(14.0, 22.0)
        length = crng.uniform(0.45, 0.8) * sc
        times = list(np.cumsum(np.r_[0.0, crng.uniform(0.85, 1.15, int(length * rate)) / rate]))
        amps = list(crng.uniform(0.45, 0.9, len(times)))
        amps[0] = 1.0
    else:
        k = int(crng.integers(3, 5))
        times = list(np.cumsum(np.r_[0.0, crng.uniform(0.13, 0.2, k - 1)]) * sc)
        amps = list(crng.uniform(0.7, 1.0, k))
        amps[0] = 1.0
    # each strike: a hard contact; the event's noise moves it by a hair
    exc = np.zeros(n)
    for tm, a in zip(times, amps):
        at = int(tm * sr) + (0 if tm == 0.0 else int(rng.integers(0, int(0.004 * sr))))
        if at < n:
            exc += a * rng.uniform(0.9, 1.1) * _pulse(n, at, max(2, int(rng.uniform(0.00008, 0.00014) * sr)))
    ir_lo = _modes_ir(fr - split / 2, t60, gains, sr, n)
    ir_hi = _modes_ir(fr + split / 2, t60 * crng.uniform(0.8, 1.1), gains, sr, n)
    a = _fftconv(exc, ir_lo, n)
    b = _fftconv(exc, ir_hi, n)
    ul, ur = crng.uniform(0.3, 0.7), crng.uniform(0.3, 0.7)
    lever = _hits(rng, n, sr, times[:1], (1.0,), 0.001, 1500.0, 5000.0)
    left = ul * a + (1 - ul) * b
    right = ur * a + (1 - ur) * b
    pk = max(np.abs(left).max(), np.abs(right).max(), 1e-12)
    lev = 0.04 * _norm(lever) * pk
    env = _onset(n, sr) * _fade_out(n, sr, min(0.2, 0.15 * dur))
    return (left + lev) * env, (right + lev) * env


# =============================================================================
# Drill
# =============================================================================


def _drill(ev, sr, rng, crng, p, seed):
    """A cordless drill. A small brushed DC motor spins at 15-21k rpm free
    (a 250-350 Hz rotation note and its harmonics); every commutator bar
    passing the brushes kicks the current, so the brushes hiss and whine at
    the bar rate, a few kHz; a two-stage planetary gearbox brings the chuck
    down to a few hundred rpm, and its sun gear meshes at tens of teeth per
    turn (the whine that makes a drill a drill). The trigger is a speed
    control: the motor runs up within a tenth of a second and coasts down in
    a few tenths. When the bit bites, the load pulls the speed down 15-30 %,
    the gear whine drops and roughens and the bit chatters in the wood; as
    it breaks through the motor runs up again. A screw slows the motor as it
    sinks until the clutch slips and ratchets; a hammer drill adds the
    rasp of its ratchet faces knocking hundreds of times a second.
    ref (Drill, 13 clips): bands 63/125/250/500/1k/2k/4k/8k = -31/-16/-15/-12/-6.4/-2.2/-1.1/-5.6 dB,
    centroid ~3.4 kHz, whine lines 300-1700 Hz with harmonics, level swings 2-8 dB."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    t = np.arange(n) / sr
    sc = min(1.0, dur / 2.5)
    f_free = crng.uniform(15000.0, 21000.0) / 60.0
    trig = np.zeros(n)
    load = np.zeros(n)
    presses = []
    if kind == 0:  # into wood
        off = (crng.uniform(0.75, 0.9)) * dur
        presses.append(0.0)
        trig = _gate(t, 0.0, off, 0.02)
        a = crng.uniform(0.25, 0.45) * sc
        b = min(off - 0.2 * sc, a + crng.uniform(0.9, 1.3) * sc)
        load = _gate(t, a, b, 0.08) * (0.7 + 0.3 * _smooth(crng, n, sr, 3.0))
    elif kind == 1:  # blips, free running
        k0 = 0.0
        while k0 < dur - 0.35:
            ln = crng.uniform(0.2, 0.5) * sc
            presses.append(k0)
            trig = np.maximum(trig, _gate(t, k0, k0 + ln, 0.02) * crng.uniform(0.45, 1.0))
            k0 += ln + crng.uniform(0.25, 0.45)
    elif kind == 2:  # a screw
        presses.append(0.0)
        a = crng.uniform(0.25, 0.4) * sc
        slip = crng.uniform(1.3, 1.7) * sc
        off = min(dur - 0.25, slip + crng.uniform(0.25, 0.4))
        trig = _gate(t, 0.0, off, 0.02) * crng.uniform(0.55, 0.75)
        load = np.clip((t - a) / max(slip - a, 0.1), 0.0, 1.0) ** 1.5 * (t < slip) + (t >= slip) * 0.35
        load *= trig > 0
    else:  # hammer drill into masonry
        off = crng.uniform(0.75, 0.9) * dur
        presses.append(0.0)
        trig = _gate(t, 0.0, off, 0.02)
        a = crng.uniform(0.2, 0.35) * sc
        load = _gate(t, a, off - 0.05, 0.05) * (0.5 + 0.2 * _smooth(crng, n, sr, 4.0))
    want = f_free * trig * (1.0 - 0.3 * load)
    f_r = _follow(want, sr, 0.07, 0.25, start=0.0)
    f_r = f_r * (1.0 + 0.004 * (_smooth(rng, n, sr, 12.0) - 0.5) + 0.015 * load * (_smooth(rng, n, sr, 25.0) - 0.5))
    spd = f_r / f_free
    on = np.clip(spd / 0.05, 0.0, 1.0)
    # the motor's own note and harmonics
    motor = _harmonic(f_r, sr, np.array((0.4, 1.0, 0.35, 0.5, 0.2, 0.3, 0.12, 0.15)) * crng.uniform(0.7, 1.3, 8))
    # the gear mesh (sun gear teeth per motor turn), and a second stage
    z1 = int(crng.integers(9, 14))
    z2 = z1 * crng.uniform(0.3, 0.45)
    mesh = _harmonic(z1 * f_r, sr, (1.0, 0.35, 0.15)) * (1.0 + 0.6 * load) + 0.5 * _harmonic(z2 * f_r, sr, (1.0, 0.3))
    # the brushes: hiss chopped at the bar rate, and its whine
    bars = int(crng.integers(8, 13))
    chop = 0.65 + 0.35 * np.cos(TAU * np.cumsum(bars * f_r) / sr)
    brush = _air_band(rng.standard_normal(n), sr, (1500.0, 9000.0, 2, 1.0)) * chop
    whine = _air_narrow(rng, n, sr, bars * f_r, 60.0)
    mono = (0.55 * _norm(motor) + 0.8 * _norm(mesh) + 0.5 * _norm(brush) + 0.25 * _norm(whine)) * spd**1.5
    # the bit in the work: chatter in wood, grinding in masonry
    chips = _air_band(rng.standard_normal(n), sr, (400.0, 6000.0, 2, 1.0)) * (0.4 + 0.6 * _smooth(rng, n, sr, 30.0))
    mono = mono + {0: 0.45, 1: 0.0, 2: 0.25, 3: 0.35}[kind] * _norm(chips) * load * spd
    if kind == 3:  # the ratchet faces knock at a few hundred blows per second
        blows = f_r * crng.uniform(1.6, 2.2)
        frac = np.cumsum(blows) / sr % 1.0
        knock = _air_band(rng.standard_normal(n), sr, (300.0, 5000.0, 2, 1.0)) * np.exp(-frac / 0.2)
        mono = mono + 0.7 * _norm(knock) * load / 0.7 * spd
    if kind == 2:  # the clutch slips and ratchets
        tc = np.arange(slip, off - 0.02, 1.0 / crng.uniform(16.0, 24.0))
        rat = np.zeros(n)
        for tm in tc:
            _strike(rat, sr, int(tm * sr), rng.uniform(0.7, 1.0), 0.0003, np.array((900.0, 1700.0, 2800.0)) * crng.uniform(0.9, 1.1, 3),
                    (0.02, 0.015, 0.01), (1.0, 0.6, 0.4))
        mono = mono + 0.6 * _norm(rat) * np.abs(mono).max()
    # the trigger's click at each press
    clk = np.zeros(n)
    for tm in presses:
        _strike(clk, sr, int(tm * sr), 1.0, 0.0003, np.array((2100.0, 3500.0)) * crng.uniform(0.9, 1.1, 2), (0.01, 0.006), (1.0, 0.5))
    mono = mono * on + 0.15 * _norm(clk) * max(np.abs(mono).max(), 1e-9)
    mono = _color(mono, sr, "drill", crng, amount=0.5)
    mono *= _onset(n, sr) * _fade_out(n, sr, min(0.15, 0.08 * dur))
    return mono, _decorrelate(mono, sr, crng, taps=4)


# =============================================================================
# Hammer and nail
# =============================================================================


def _hammer_nail(ev, sr, rng, crng, p, seed):
    """A claw hammer driving a nail. The steel face meets the nail's head for
    a fraction of a millisecond, so each blow is a bright clink: the nail
    above the wood is a steel rod clamped at one end, ringing in its bending
    modes at f1 = 0.56 (r/2) sqrt(E/rho) / L^2, so as each blow drives it in
    and its free length L shrinks, the ring climbs (a 3 mm nail with 40 mm
    standing out rings at ~1.3 kHz, at 20 mm ~5 kHz). The board answers
    every blow with its own low modes (150-600 Hz), and the fibres crush.
    The first taps set the nail, the full blows drive it, and the last one
    lands with the nail flush: no ring, the face on wood, a duller and
    heavier thud.
    ref (hammering, 14 clips): bands 63/125/250/500/1k/2k/4k/8k = -16/-7/-6/-6/-7/-8/-12/-15 dB,
    centroid ~850 Hz, board modes 150-500 Hz, ring at 1.3-5 kHz, decay to -20 dB ~50 ms,
    up to ~6 blows/s."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    a_r = {0: (1.3, 1.7), 1: (1.3, 1.6), 2: (0.6, 0.8), 3: (1.8, 2.1)}[kind]
    radius = crng.uniform(*a_r) * 1e-3
    L0 = crng.uniform(*{0: (0.035, 0.05), 1: (0.03, 0.04), 2: (0.018, 0.026), 3: (0.06, 0.08)}[kind])
    c_steel = 5100.0
    board_scale = {0: 1.0, 1: 1.1, 2: 1.3, 3: 0.6}[kind]
    board = np.array((165.0, 240.0, 330.0, 450.0, 620.0, 900.0)) * board_scale * crng.uniform(0.85, 1.15, 6)
    head = np.array((3100.0, 4600.0)) * crng.uniform(0.9, 1.1, 2)
    # blows: (time, strength, depth driven in metres)
    blows = []
    if kind == 0:
        tm = 0.0
        L = L0
        for i in range(2):  # setting taps
            blows.append((tm, crng.uniform(0.25, 0.35), 0.003))
            tm += crng.uniform(0.18, 0.26)
        tm += crng.uniform(0.15, 0.3)
        while tm < dur - 0.35:
            blows.append((tm, crng.uniform(0.75, 1.0), crng.uniform(0.007, 0.012)))
            tm += crng.uniform(0.35, 0.5)
    elif kind == 1:
        tm = 0.0
        while tm < dur - 0.3:
            k = int(crng.integers(3, 5))
            for i in range(k):
                blows.append((tm, crng.uniform(0.7, 1.0), L0 / k * crng.uniform(0.9, 1.05)))
                tm += crng.uniform(0.22, 0.3)
            blows.append((None, 0.0, 0.0))  # next nail
            tm += crng.uniform(0.2, 0.4)
    elif kind == 2:
        tm = 0.0
        while tm < dur - 0.25:
            blows.append((tm, crng.uniform(0.25, 0.45), crng.uniform(0.002, 0.004)))
            tm += crng.uniform(0.14, 0.22)
    else:
        tm = 0.0
        while tm < dur - 0.4:
            blows.append((tm, crng.uniform(0.85, 1.0), crng.uniform(0.012, 0.02)))
            tm += crng.uniform(0.5, 0.7)
    out = np.zeros(n)
    times, amps = [], []
    L = L0
    for tm, a, dz in blows:
        if tm is None:
            L = L0 * crng.uniform(0.95, 1.05)
            continue
        at = int(tm * sr) + (int(rng.integers(0, int(0.006 * sr))) if tm > 0 else 0)
        a = a * rng.uniform(0.9, 1.1)
        if L > 0.004:
            f1 = 0.56 * (radius / 2.0) * c_steel / L**2  # clamped-free rod: 3.516 / (2 pi) = 0.56
            nail_f = f1 * np.array((1.0, 6.27))
            gn = np.array((1.0, 0.25)) * (nail_f < 9000.0)
            _strike(out, sr, at, a, rng.uniform(0.00015, 0.00025), np.r_[board, head, nail_f],
                    np.r_[np.array((0.09, 0.08, 0.07, 0.06, 0.05, 0.04)) * crng.uniform(0.8, 1.2), 0.012, 0.01,
                          crng.uniform(0.12, 0.22), 0.05],
                    np.r_[np.array((1.0, 0.8, 0.7, 0.55, 0.4, 0.25)) * board_scale ** 0.5, 0.5, 0.35, 1.1 * gn])
        else:  # flush: the face lands on the wood
            _strike(out, sr, at, 1.2 * a, rng.uniform(0.0008, 0.0012), np.r_[board * 0.95, head[:1]],
                    np.r_[np.array((0.11, 0.09, 0.08, 0.06, 0.05, 0.04)), 0.008], np.r_[1.3, 1.0, 0.8, 0.5, 0.35, 0.2, 0.08])
        times.append(at / sr)
        amps.append(a)
        L = max(0.0, L - dz)
    crush = _hits(rng, n, sr, times, amps, 0.003, 300.0, 3000.0)
    mono = _norm(out) + 0.25 * _norm(crush)
    mono = _color(mono, sr, "hammer_nail", crng, amount=0.7)
    mono *= _onset(n, sr) * _fade_out(n, sr, min(0.15, 0.1 * dur))
    return mono, _decorrelate(mono, sr, crng, taps=4)


# =============================================================================
# Lawn mower
# =============================================================================


def _lawn_mower(ev, sr, rng, crng, p, seed):
    """A rotary lawn mower: a single-cylinder four-stroke on a governor at
    2800-3400 rpm, so it fires every other turn (23-28 Hz: the 'chug' under
    everything) through a small, barely muffled can. Its crankshaft carries
    the blade, whose two ends sweep past the deck's discharge chute twice a
    turn: a pressure pulse every 9-11 ms, the 100/200/300 Hz lines that are
    the mower's note, chopped grass rattling round the deck on each pass. In
    thick grass the load drags the engine down and the governor opens the
    throttle to catch it (louder exhaust, a sag and recovery of a second). A
    pull start spins the flywheel by hand: the rope's ratchet, the piston's
    compressions, a cough, then the engine catches and runs up.
    ref (lawn mower, 4 clips, ESC-50 'engine' for judging): bands 63/125/250/500/1k/2k/4k/8k =
    -11/-3/0/-10.6/-14/-18/-23/-24 dB, centroid ~360 Hz, lines at ~100/200/300 Hz,
    level steady (std ~2 dB)."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    t = np.arange(n) / sr
    gov = crng.uniform(2800.0, 3400.0)
    want = np.full(n, gov) * (1.0 + 0.015 * (_smooth(crng, n, sr, 0.8) - 0.5))  # the governor hunts
    thr = np.full(n, 0.45)
    load = np.full(n, 0.4) * (0.7 + 0.3 * _smooth(crng, n, sr, 0.6))
    run = np.ones(n)
    pull = np.zeros(n)
    t_catch = 0.0
    if kind == 2:
        t_catch = crng.uniform(0.75, 1.0) * min(1.0, dur / 4.0)
        run = _attack(n, sr, t_catch, 0.05)
        want = np.where(t < t_catch, 1200.0, want)
        load = load * 0.3
    elif kind == 3:
        for k in range(2):
            a = (0.2 + 0.4 * k + crng.uniform(0.0, 0.1)) * dur
            ln = crng.uniform(0.5, 0.9) * min(1.0, dur / 4.0)
            g = _gate(t, a, a + ln, 0.15)
            want = want * (1.0 - crng.uniform(0.15, 0.25) * g)
            thr = np.maximum(thr, 0.45 + 0.5 * g)
            load = np.maximum(load, g * (0.8 + 0.2 * _smooth(crng, n, sr, 4.0)))
    rpm = _follow(want, sr, 0.25, 0.35)
    rpm = np.maximum(rpm, 1.0) * (1.0 + 0.004 * (_smooth(rng, n, sr, 10.0) - 0.5))
    rot = rpm / 60.0
    fire = rot / 2.0
    # firing: a blowdown pulse and a little combustion bark, a bit different each time
    ph = np.cumsum(fire) / sr
    k = ph.astype(int)
    frac = ph - k
    kk = int(k[-1]) + 2
    # combustion is never twice the same: the charge, the spark, the burn
    amp = np.exp(0.28 * rng.standard_normal(kk))[k]
    pulse = (1.0 - np.exp(-frac / 0.008)) * np.exp(-frac / 0.09) * amp
    lb = int(0.01 * sr)
    bank = _air_band(rng.standard_normal(32 * lb), sr, (150.0, 4000.0, 2, 1.0)).reshape(32, lb) * np.exp(-np.arange(lb) / sr / 0.004)
    since = (frac / np.maximum(fire, 1.0) * sr).astype(int)
    bark = np.where(since < lb, bank[k % 32, np.minimum(since, lb - 1)], 0.0) / max(np.abs(bank).max(), 1e-12)
    exc = (pulse + 0.6 * bark * amp) * run
    exc = exc - exc.mean()
    can = _fftconv(exc, _modes_ir(crng.uniform(280.0, 420.0) * np.array((1.0, 2.2, 3.4)), (0.04, 0.025, 0.02), (1.0, 0.5, 0.3), sr, n), n)
    exhaust = _norm(exc) + 0.35 * _norm(can)
    exhaust = _air_band(exhaust, sr, (30.0, 3000.0, 2, 1.0)) * (0.6 + 0.6 * thr)
    # the blade's two ends past the chute: lines at 2x the rotation
    bp = 2.0 * rot
    blade = _harmonic(bp, sr, np.array((1.0, 0.8, 0.55, 0.3, 0.2, 0.12)) * crng.uniform(0.75, 1.25, 6))
    blade = blade * (0.8 + 0.4 * load) * run
    deck = _air_band(rng.standard_normal(n), sr, (150.0, 2500.0, 2, 1.0))
    bfrac = (np.cumsum(bp) / sr) % 1.0
    grass = deck * (0.4 + 0.6 * np.exp(-bfrac / 0.25)) * load * run * (0.6 + 0.4 * _smooth(rng, n, sr, 12.0))
    # clumps, twigs and grit flung against the deck: irregular hard ticks
    rate = crng.uniform(14.0, 22.0)
    tm = np.cumsum(rng.exponential(1.0 / rate, int(rate * dur * 1.5) + 4))
    tm = tm[tm < dur - 0.02]
    li = np.minimum((tm * sr).astype(int), n - 1)
    debris = _hits(rng, n, sr, tm, np.exp(0.6 * rng.standard_normal(len(tm))) * load[li] * run[li], 0.0012, 600.0, 5000.0)
    mono = 0.9 * _norm(exhaust) + 0.45 * _norm(blade) + 0.5 * _norm(grass) + 0.35 * _norm(debris)
    if kind == 2:  # the pull: flywheel spun by hand, compressions, the rope's ratchet
        tp = np.clip(t / max(t_catch, 0.1), 0.0, 1.0)
        f_hand = (8.0 + 10.0 * np.sin(np.pi * tp)) * (t < t_catch)  # rev/s
        cph = (np.cumsum(f_hand / 2.0) / sr) % 1.0
        chug = np.exp(-cph / 0.12) * (t < t_catch)
        whirr = _air_band(rng.standard_normal(n), sr, (300.0, 3000.0, 2, 1.0)) * (f_hand / 18.0)
        # the starter's pawls click three times a turn
        rp = np.floor(np.cumsum(3.0 * f_hand) / sr)
        rat_t = np.r_[0.0, (np.nonzero(np.diff(rp) > 0)[0] + 1) / sr]
        rat = np.zeros(n)
        for tm in rat_t[rat_t < t_catch]:
            _strike(rat, sr, int(tm * sr), rng.uniform(0.5, 1.0), 0.0003, np.array((1300.0, 2400.0)) * crng.uniform(0.9, 1.1, 2), (0.012, 0.008), (1.0, 0.5))
        pull = 0.5 * _norm(_air_band(chug, sr, (40.0, 400.0, 2, 1.0))) + 0.3 * _norm(whirr) + 0.25 * _norm(rat)
        mono = _norm(mono) + 0.6 * pull
    mono = _air_band(mono, sr, (None, 6000.0, 8, 1.0))
    mono = _color(mono, sr, "lawn_mower", crng, amount=0.6)
    if kind in (0, 1, 3):
        # heard across the lawn: kind 1 pushed past at walking pace, the
        # others a few metres off, crawling along a strip (ground reflection,
        # air and distance at work all the same)
        if kind == 1:
            d0, v = crng.uniform(1.5, 2.5), crng.uniform(1.0, 1.4)
        else:
            d0, v = crng.uniform(3.0, 6.0), crng.uniform(0.3, 0.6)
        x, dist = _flyby(t, crng, v, d0, crng.uniform(0.4, 0.6) * dur)
        src = np.r_[mono, np.zeros(_lookahead(dist, sr))]
        left, right = _place(src, sr, x, dist, d0, n, f_dark=3000.0, h_src=0.2, refl=0.4)
        env = _onset(n, sr) * _fade_out(n, sr, min(0.4, 0.2 * dur))
        return left * env, right * env
    mono *= _onset(n, sr) * _fade_out(n, sr, min(0.4, 0.2 * dur))
    return mono, _decorrelate(mono, sr, crng, span=0.02)


# =============================================================================
# Pedestrian crossing signal
# =============================================================================


def _speaker(x, sr, f_res, crng):
    """A crossing's sounder: a small weatherproof loudspeaker or piezo in the
    push-button box: a band from ~500 Hz to ~5 kHz with a resonance."""
    y = _air_band(x, sr, (500.0, 5500.0, 2, 1.0))
    ring = _fftconv(y, _modes_ir((f_res,), (0.012,), (1.0,), sr, len(y)), len(y))
    return _norm(y) + 0.3 * _norm(ring)


def _tone_bursts(n, sr, starts, lens, f0, h=(1.0, 0.0, 0.25, 0.0, 0.1), edge=0.002):
    """Tone bursts (a square-ish wave: odd harmonics) switched with soft edges."""
    t = np.arange(n) / sr
    gate = np.zeros(n)
    for s, ln in zip(starts, lens):
        gate = np.maximum(gate, _gate(t, s, s + ln, edge))
    ph = TAU * f0 * t
    w = sum(a * np.sin((k + 1) * ph) for k, a in enumerate(h) if a and (k + 1) * f0 < 6000.0)
    return w * gate


def _ticks(n, sr, times, f0, crng, decay=0.004):
    """'Tock' ticks: a short decaying tone burst per tick (a click through the
    speaker, the way locator and walk tones are made)."""
    out = np.zeros(n)
    for tm in times:
        at = int(tm * sr)
        if at < n:
            k = min(n - at, int(8 * decay * sr))
            tt = np.arange(k) / sr
            out[at : at + k] += np.sin(TAU * f0 * tt) * np.exp(-tt / decay) * np.minimum(tt / 0.0003, 1.0)
    return out


def _traffic_light_beep(ev, sr, rng, crng, p, seed):
    """An accessible pedestrian signal at a crossing. A tone generator drives
    a small sounder in the push-button box. Waiting, it gives a slow locator
    tick (about once a second) so a blind pedestrian can find the pole; when
    the green man shows it switches to a rapid tick (8-10 a second) or a
    rapid bleep (a pelican crossing's ~2.5 kHz pulses, ~8 a second). Pressing
    the button clicks it and the sounder confirms with a beep. Out on the
    street the sound comes back off the buildings across the road: a short
    slap echo, a little darker."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    f_res = crng.uniform(1600.0, 2600.0)
    mono = np.zeros(n)
    if kind == 0:
        f0 = crng.uniform(2300.0, 2900.0)
        on, off = crng.uniform(0.05, 0.07), crng.uniform(0.05, 0.07)
        starts = np.arange(0.0, dur - 0.15, on + off)
        mono = _tone_bursts(n, sr, starts, [on] * len(starts), f0, h=(1.0, 0.0, 0.15))
    elif kind == 1:
        f0 = crng.uniform(700.0, 950.0)
        per = crng.uniform(0.95, 1.1)
        mono = _ticks(n, sr, np.arange(0.0, dur - 0.1, per), f0, crng, decay=crng.uniform(0.006, 0.01))
    elif kind == 2:
        f0 = crng.uniform(1100.0, 1600.0)
        per = 1.0 / crng.uniform(8.0, 10.0)
        mono = _ticks(n, sr, np.arange(0.0, dur - 0.1, per), f0, crng, decay=crng.uniform(0.003, 0.005))
    else:
        btn = np.zeros(n)
        _strike(btn, sr, 0, 1.0, 0.0006, np.array((1400.0, 2900.0, 4100.0)) * crng.uniform(0.9, 1.1, 3), (0.02, 0.012, 0.008), (1.0, 0.6, 0.3))
        f0 = crng.uniform(900.0, 1300.0)
        tb = crng.uniform(0.04, 0.08)
        beep = _tone_bursts(n, sr, (tb,), (crng.uniform(0.15, 0.25),), f0)
        f_t = crng.uniform(700.0, 950.0)
        ticks = _ticks(n, sr, np.arange(tb + crng.uniform(0.6, 0.8), dur - 0.1, crng.uniform(0.95, 1.1)), f_t, crng, decay=0.008)
        mono = 0.6 * _norm(btn) + _norm(beep) + 0.8 * _norm(ticks)
    mono = _speaker(mono, sr, f_res, crng)
    # the slap back off the far side of the street
    d = int(crng.uniform(0.05, 0.12) * sr)
    echo = np.zeros(n)
    echo[d:] = _air_band(mono, sr, (None, 3000.0, 2, 1.0))[: n - d] * crng.uniform(0.15, 0.3)
    mono = mono + echo
    mono = _air_band(mono, sr, (None, 6500.0, 6, 1.0))
    mono *= _onset(n, sr) * _fade_out(n, sr, min(0.1, 0.05 * dur))
    return mono, _decorrelate(mono, sr, crng, taps=4)


FNS = {
    "car_door": _car_door,
    "car_pass": _car_pass,
    "bicycle_bell": _bicycle_bell,
    "drill": _drill,
    "hammer_nail": _hammer_nail,
    "lawn_mower": _lawn_mower,
    "traffic_light_beep": _traffic_light_beep,
}

assert set(FNS) == set(ROLES) == set(VARIANTS) == set(PARAMS)
