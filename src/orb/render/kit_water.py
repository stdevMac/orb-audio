"""Water and weather (v2 wave, "water" package): bubbles, drops and jets.

Nearly every everyday water sound is made of two things (van den Doel,
"Physically-based models for liquid sounds", 2005; Minnaert 1933; Pumphrey
& Crum 1989):

* Bubbles. Air trapped in water rings at its Minnaert frequency,
  f0 = 3.26 / r (Hz, r in m) ~ 3260 / r_mm, damped at
  d = 0.043 f0 + 0.0014 f0^1.5 per second (viscous + radiation + thermal),
  and its pitch glides up as it nears the surface. A jet or a drop entrains
  bubbles with a power-law size spread; how many, and how big, is what tells
  a dripping tap from a running one, a simmer from a rolling boil.
* Impacts. A drop meeting a solid is a sub-millisecond force pulse into
  whatever it hits: a glass pane rings bright and short, a taut umbrella
  canopy thumps like a tiny drum, a leaf ticks, pavement just clicks. Rain
  is thousands of these per second at all distances; near ones are heard
  one by one, far ones merge into the wash (the far field is still made of
  drops, so it keeps their crackle and never turns into hiss).

Every generator here is a role in the natural library (rendered through
`foley.render_foley`: high-pass, smooth low-pass to 12 kHz, peak
normalisation, reverb, fades, pan, round robin) and starts on its event time.
The rain texture (`rain_bed`) replaces the filtered-noise "rain" preset of
`texture.py` with the same drop model.

Parameters were set from measurements of real recordings (ESC-50 rain,
water_drops, pouring_water; CC0 FSD50K Rain, Drip, Water_tap_and_faucet,
Sink, Bathtub, Boiling): octave-band balance, 95 % roll-off, envelope crest,
onset rate, decay after an onset and the pitch of prominent spectral peaks.
"""

from __future__ import annotations

import numpy as np

from .dsp import LN1000, TAU
from .foley import _attack, _fade_out, _fftconv, _norm, _smooth
from .natural import (_decorrelate, _grains, _n, _water_band, _water_bubbles, _water_noise, _water_radii,
                      _water_resonate, _water_times)

ROLES = (
    "dripping_tap",
    "tap_running",
    "boiling_water",
    "rain_on_window",
    "rain_on_umbrella",
    "bath_filling",
    "shower",
)

VARIANTS = {
    "dripping_tap": "seed % 4 = 0 slow drip into a basin of water, 1 faster drip that alternates long/short "
                    "(period two), 2 drip into an empty steel sink, 3 drip into a full bath",
    "tap_running": "seed % 4 = 0 kitchen tap onto a steel sink, 1 steel sink with the plug in (water "
                   "collecting), 2 bathroom tap into a ceramic basin, 3 tap turned on and off again",
    "boiling_water": "seed % 4 = 0 simmering pot, 1 rolling boil, 2 rolling boil with the lid rattling, "
                     "3 coming to the boil (ticks, then bubbles)",
    "rain_on_window": "seed % 4 = 0 steady rain on a window pane, 1 light drops on the glass, "
                      "2 heavy rain lashing the pane, 3 rain on a skylight (louder ring, gutter drips)",
    "rain_on_umbrella": "seed % 4 = 0 steady rain on an umbrella, 1 light rain (single pats), "
                        "2 downpour, 3 big drops from trees",
    "bath_filling": "seed % 3 = 0 bath filling (deep water, bubbly roar), 1 tap on, onto the empty tub, "
                    "then filling, 2 a mixer tap at low flow",
    "shower": "seed % 3 = 0 shower running onto the tray, 1 someone standing under the shower, "
              "2 shower turned on and off (drips after)",
}

PARAMS: dict[str, dict[str, float]] = {
    "dripping_tap": dict(width=0.2, reverb=0.22, reverb_decay=0.7),
    "tap_running": dict(width=0.3, reverb=0.12, reverb_decay=0.5),
    "boiling_water": dict(width=0.3, reverb=0.1, reverb_decay=0.45),
    "rain_on_window": dict(width=0.8, reverb=0.08, reverb_decay=0.5),
    "rain_on_umbrella": dict(width=0.8, reverb=0.0),
    "bath_filling": dict(width=0.4, reverb=0.25, reverb_decay=0.9),
    "shower": dict(width=0.6, reverb=0.22, reverb_decay=0.7),
}

TONAL: tuple[str, ...] = ()


# -- building blocks -----------------------------------------------------------


def _bubble_f(r_mm):
    """Minnaert pitch (Hz) of a bubble of radius r (mm) near the surface."""
    return 3260.0 / np.asarray(r_mm, dtype=np.float64)


def _modes_kernel(sr, crng, freqs, t60s, gains, length, tick=0.0, tick_tau=0.0002):
    """One impact response: damped modes plus an optional contact tick
    (a decaying noise burst ~0.2 ms), unit peak."""
    k = max(16, int(length * sr))
    t = np.arange(k) / sr
    y = np.zeros(k)
    for f, d, g in zip(freqs, t60s, gains):
        if 20.0 < f < 0.45 * sr:
            y += g * np.exp(-LN1000 * t / max(d, 1e-3)) * np.sin(TAU * f * t + crng.uniform(0, TAU))
    if tick > 0:
        y += tick * crng.standard_normal(k) * np.exp(-t / tick_tau)
    a = max(2, int(0.0003 * sr))
    y[:a] *= 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, a))
    return _norm(y)


def _field(rng, crng, n, sr, rate, kernels, alpha=1.8, cap=30.0, lo=None, hi=None):
    """Drop impacts at Poisson times following `rate` (per s, per sample),
    heavy-tailed sizes (Pareto `alpha`), each one rung through one of
    `kernels` (chosen at random). Returns the mono sum."""
    tt = _water_times(crng, rate, sr)
    out = np.zeros(n)
    if len(tt) == 0:
        return out
    amps = np.minimum(crng.pareto(alpha, len(tt)) + 1.0, cap)
    which = crng.integers(0, len(kernels), len(tt))
    for j, ker in enumerate(kernels):
        m = which == j
        if not np.any(m):
            continue
        g = _grains(rng, n, tt[m], amps[m], sr)
        out += _fftconv(g, ker, n)
    if lo is not None or hi is not None:
        out = _water_band(out, sr, lo, hi)
    return out


def _tick_kernels(sr, crng, lo, hi, count=4, tau=(0.0001, 0.0004), ring=None):
    """Kernels for drops on a hard or soft surface: a band-passed contact
    burst, plus (if `ring` = (f_lo, f_hi, t60_lo, t60_hi, modes)) a few
    short surface modes."""
    ks = []
    for _ in range(count):
        L = 0.012 if ring is None else 0.25
        k = int(L * sr)
        t = np.arange(k) / sr
        x = crng.standard_normal(k) * np.exp(-t / crng.uniform(*tau))
        x = _water_band(x, sr, lo, hi, order=2)
        if ring is not None:
            f_lo, f_hi, d_lo, d_hi, m = ring
            fr = np.exp(crng.uniform(np.log(f_lo), np.log(f_hi), m))
            md = _modes_kernel(sr, crng, fr, crng.uniform(d_lo, d_hi, m), crng.uniform(0.3, 1.0, m), L)
            x = _norm(x) + crng.uniform(0.4, 0.9) * md
        a = max(2, int(0.0002 * sr))
        x[:a] *= 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, a))
        ks.append(_norm(x))
    return ks


# -- rain ----------------------------------------------------------------------


def _rain_layers(rng, crng, n, sr, kind, inten):
    """One ear of outdoor rain (mono), `inten` a 0..1 curve per sample.

    kind 0 steady rain on a street and garden, 1 light rain on leaves,
    2 heavy downpour, 3 rain on a roof. Layers, near to far:
    * near drops: a few per second, each heard on its own (a tick on the
      ground, a leaf, or a puddle "plip" with a bubble of 0.5-2 mm);
    * the mid field: hundreds per second, ticks band-limited by distance;
    * the far field: thousands per second, darker and quieter, the wash;
    * the low drumming of heavy drops on big surfaces (ground, roofs).
    """
    rate_scale = (1.0, 0.35, 2.2, 1.2)[kind]
    # far field: dense ticks, darkened by distance (air, foliage)
    far_k = _tick_kernels(sr, crng, 300.0, 7000.0, 4, tau=(0.0003, 0.0009))
    far = _field(rng, crng, n, sr, 2500.0 * rate_scale * inten, far_k, alpha=2.5, cap=8.0)
    # mid field: brighter, sparser
    mid_k = _tick_kernels(sr, crng, 500.0, 9000.0, 4, tau=(0.0001, 0.0004))
    if kind in (1, 0):  # leaves: short ringing ticks 1.5-5 kHz
        mid_k += _tick_kernels(sr, crng, 900.0, 9000.0, 3, tau=(0.0001, 0.0003), ring=(1200.0, 5000.0, 0.008, 0.03, 3))
    if kind == 3:  # roof: shingles/tin ring a little, lower
        mid_k += _tick_kernels(sr, crng, 400.0, 8000.0, 4, tau=(0.0002, 0.0006), ring=(350.0, 2500.0, 0.03, 0.12, 4))
    mid = _field(rng, crng, n, sr, 420.0 * rate_scale * inten, mid_k, alpha=1.9, cap=15.0)
    # puddles: a fraction of the drops entrain a bubble (Minnaert 1.6-6.5 kHz,
    # r 0.5-2 mm), the "plip" of rain on standing water
    pr = (60.0, 12.0, 140.0, 30.0)[kind] * inten
    bt = _water_times(crng, pr, sr)
    br = _water_radii(crng, len(bt), 0.5, 2.2, 2.4)
    bub = _water_bubbles(n, sr, bt, _bubble_f(br), crng.uniform(0.15, 1.0, len(bt)) * br**0.5,
                         damp=1.0, rise=0.25, dec=2)
    # near drops: few, loud, distinct
    near_k = _tick_kernels(sr, crng, 500.0, 11000.0, 3, tau=(0.0002, 0.0006),
                           ring=(900.0, 4000.0, 0.01, 0.04, 2))
    near = _field(rng, crng, n, sr, (6.0, 4.0, 10.0, 5.0)[kind] * inten, near_k, alpha=1.6, cap=6.0)
    # low drumming
    low_k = []
    for _ in range(3):
        k = int(0.06 * sr)
        t = np.arange(k) / sr
        x = _water_band(crng.standard_normal(k) * np.exp(-t / crng.uniform(0.006, 0.015)), sr, 40.0, 320.0)
        a = max(2, int(0.002 * sr))
        x[:a] *= 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, a))
        low_k.append(_norm(x))
    low = _field(rng, crng, n, sr, 900.0 * rate_scale * inten, low_k, alpha=2.5, cap=6.0)

    def rms(x):
        return float(np.sqrt(np.mean(x**2) + 1e-18))

    g_far = (1.0, 0.6, 1.2, 0.9)[kind]
    g_mid = (0.75, 0.85, 0.8, 0.7)[kind]
    g_bub = (0.35, 0.3, 0.45, 0.2)[kind]
    g_near = (0.25, 0.45, 0.25, 0.25)[kind]
    g_low = (0.55, 0.35, 0.75, 0.35)[kind]
    out = (g_far * far / rms(far) + g_mid * mid / rms(mid) + g_bub * bub / max(rms(bub), 1e-9)
           + g_near * near / max(rms(near), 1e-9) * 0.5 + g_low * low / rms(low))
    return out


def rain_bed(n: int, sr: int, seed: int) -> np.ndarray:
    """The "rain" texture: outdoor rain, stereo (n, 2), unnormalised. The
    seed picks the kind (seed % 4: steady, light on leaves, downpour, roof)."""
    crng = np.random.default_rng((seed * 2_654_435_761 + 0x7A1D) & 0xFFFFFFFF)
    rng = np.random.default_rng((seed * 7_777_777 + 0x7A1D) & 0xFFFFFFFF)
    kind = seed % 4
    gust = 0.75 + 0.25 * _smooth(crng, n, sr, 0.25)
    out = np.zeros((n, 2))
    for c in range(2):
        inten = gust * (0.9 + 0.1 * _smooth(crng, n, sr, 1.2))
        out[:, c] = _rain_layers(rng, crng, n, sr, kind, inten)
    return out


# -- drips ---------------------------------------------------------------------


def _drip_times(crng, dur, period, jitter, period2=0.0):
    """Drip times from t = 0: a leaky tap is a relaxation oscillator (the
    drop grows until its weight beats surface tension). Its period wanders
    slowly; at some flows it locks into period two (Shaw 1984), long and
    short intervals in turn."""
    t, out, k = 0.0, [], 0
    drift = 1.0
    while t < dur:
        out.append(t)
        drift = float(np.clip(drift + crng.normal(0.0, 0.02), 0.85, 1.15))
        p = period * drift * (1.0 + crng.normal(0.0, jitter))
        if period2:
            p *= 1.0 + (period2 if k % 2 == 0 else -period2)
        t += max(0.05, p)
        k += 1
    return np.asarray(out)


def _add(dst, at, ker, g):
    """dst[at:] += g * ker, clipped to dst."""
    if at < 0 or at >= len(dst):
        return
    k = min(len(ker), len(dst) - at)
    dst[at : at + k] += g * ker[:k]


def _one_bubble(n, sr, t0, f0, damp, rise):
    return _water_bubbles(n, sr, np.array([t0]), np.array([f0]), np.array([1.0]), damp=damp, rise=rise, dec=1)


def _dripping_tap(ev, sr, rng, crng, p, seed):
    """A leaky tap. Each drop (4-5 mm across, falling 10-30 cm) hits the
    water with a small slap and, most of the time, pinches off a bubble of
    a few mm whose Minnaert "plink" glides up as it nears the surface;
    measured on ESC-50 water_drops: peak pitches 460-1000 Hz, -20 dB in
    20-70 ms. The same tap, the same fall: the pitch stays within a few
    per cent from drop to drop, with the odd different one (a drop landing
    on the ripple of the last). Into an empty steel sink there is no
    bubble: a tick on the steel, the sink's modes, a tiny splash."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    period = (crng.uniform(0.7, 1.3), crng.uniform(0.35, 0.5), crng.uniform(0.6, 1.1), crng.uniform(0.9, 1.6))[kind]
    tt = _drip_times(crng, dur - 0.1, period, 0.03, period2=(0.0, 0.18, 0.0, 0.0)[kind])
    mono = np.zeros(n)
    f_tap = (crng.uniform(650.0, 1100.0), crng.uniform(800.0, 1300.0), 0.0, crng.uniform(420.0, 700.0))[kind]
    slap_k = _tick_kernels(sr, crng, 400.0, 9000.0, 3, tau=(0.0002, 0.0006))
    if kind == 2:
        # steel sink: drawn sheet basin, a cluster of modes 0.5-4 kHz ringing ~0.3 s
        fr = np.sort(np.exp(crng.uniform(np.log(480.0), np.log(4200.0), 7)))
        sink = _modes_kernel(sr, crng, fr, crng.uniform(0.03, 0.09, 7), crng.uniform(0.3, 1.0, 7), 0.15,
                             tick=0.6, tick_tau=0.00015)
        f_tap = crng.uniform(1200.0, 2200.0)
    for i, t0 in enumerate(tt):
        a = 1.0 if i == 0 else crng.uniform(0.75, 1.0)
        at = int(t0 * sr)
        if kind == 2:
            _add(mono, at, sink, 0.3 * a * crng.uniform(0.7, 1.0))
            mono += 0.8 * a * _one_bubble(n, sr, t0 + crng.uniform(0.003, 0.008),
                                          f_tap * crng.uniform(0.95, 1.05), 1.3, 0.3)
            # a little spray of satellite droplets
            for s_ in t0 + 0.004 + crng.gamma(2.0, 0.012, int(crng.integers(2, 6))):
                _add(mono, int(s_ * sr), slap_k[int(crng.integers(0, 3))], 0.12 * a)
            continue
        _add(mono, at, slap_k[int(crng.integers(0, 3))], 0.35 * a)
        if crng.random() < 0.88 or i == 0:
            odd = crng.random() < 0.12
            f0 = f_tap * (crng.uniform(0.6, 1.5) if odd else crng.uniform(0.97, 1.03))
            # the bubble pinches off a few ms after contact (crater collapse)
            tb = t0 + crng.uniform(0.004, 0.012)
            mono += a * _one_bubble(n, sr, tb, f0, crng.uniform(0.9, 1.2), 0.35)
        # the crown falls back: one or two tiny droplets
        for _ in range(int(crng.integers(0, 3))):
            ts = t0 + crng.uniform(0.03, 0.09)
            mono += 0.08 * a * _one_bubble(n, sr, ts, crng.uniform(2500.0, 5000.0), 1.5, 0.2)
    if kind == 3:
        mono = _water_resonate(mono, sr, np.full(n, 230.0), peaks=2, q=3.0, gain=0.8)
        p["reverb"], p["reverb_decay"] = 0.32, 1.1
    mono = mono * _fade_out(n, sr, 0.05)
    return mono, _decorrelate(mono, sr, crng)


# -- taps, baths, showers ------------------------------------------------------


def _jet(rng, crng, n, sr, flow, r_lo, r_hi, slope, rate, crack_rate, crack_band, damp=1.2, rise=0.15,
         turb_band=None, turb=0.0, bub_g=1.0, crack_g=0.8):
    """A plunging water jet: bubbles entrained where it enters the water
    (power-law radii, Minnaert pitch), a crackle of droplet impacts, and a
    little turbulent wash. `flow` is a 0..1 curve."""
    t = np.arange(n) / sr
    tt = _water_times(crng, rate * flow, sr)
    r = _water_radii(crng, len(tt), r_lo, r_hi, slope)
    a = r**0.6 * np.interp(tt, t, flow) * crng.uniform(0.2, 1.0, len(tt))
    bub = _water_bubbles(n, sr, tt, _bubble_f(r), a, damp=damp, rise=rise, dec=2)
    ck = _tick_kernels(sr, crng, crack_band[0], crack_band[1], 4, tau=(0.00008, 0.0003))
    crack = _field(rng, crng, n, sr, crack_rate * flow + 0.5, ck, alpha=1.7, cap=20.0)
    out = bub_g * _norm(bub) + crack_g * _norm(crack)
    if turb > 0 and turb_band is not None:
        out = out + turb * _water_noise(rng, n, sr, *turb_band) * flow
    return out


def _tap_running(ev, sr, rng, crng, p, seed):
    """A kitchen tap running into a sink. The jet (a few mm across, falling
    ~25 cm) breaks into drops that drum on the sink thousands of times a
    second, each a short tick rung through the sink's modes (pressed steel:
    0.3-3.5 kHz, damped in 0.05-0.2 s; a ceramic basin: lower, shorter); a
    film of water spreads over the bottom and bubbles where the jet enters
    it. Measured on CC0 FSD50K Water_tap_and_faucet / Sink: a bright, flat
    spectrum (4-8 kHz within ~3 dB of the peak, 95 % roll-off ~11-12 kHz),
    crest ~6. When the tap is shut the stream thins and the last drops
    fall."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    t_off = dur - (crng.uniform(0.3, 0.5) if kind == 3 else 0.0)
    flow = _attack(n, sr, 0.0, 0.25 if kind == 3 else 0.012) * (0.85 + 0.15 * _smooth(crng, n, sr, 3.0))
    if kind == 3:
        flow = flow * (1.0 - _attack(n, sr, t_off, 0.15))
    mono = np.zeros(n)
    # the jet's first contact: a slap at t = 0
    _add(mono, 0, _tick_kernels(sr, crng, 300.0, 9000.0, 1, tau=(0.0006, 0.0012))[0], 0.5)
    ceramic = kind == 2
    ck = _tick_kernels(sr, crng, 500.0 if ceramic else 600.0, 11000.0, 4, tau=(0.00008, 0.0002))
    m = 9
    fr = np.sort(np.exp(crng.uniform(np.log(200.0 if ceramic else 300.0), np.log(2000.0 if ceramic else 3500.0), m)))
    t60 = crng.uniform(0.02, 0.06, m) if ceramic else crng.uniform(0.05, 0.2, m)
    sink = _modes_kernel(sr, crng, fr, t60, crng.uniform(0.3, 1.0, m), 0.3)
    drum = _field(rng, crng, n, sr, 4000.0 * flow + 1.0, ck, alpha=2.0, cap=10.0)
    ring = _field(rng, crng, n, sr, 900.0 * flow + 1.0, [sink], alpha=2.0, cap=10.0)
    # the film of water (deeper with a plug in: kind 1) bubbles where the jet enters
    wet = _attack(n, sr, 0.0, 0.6 if kind != 1 else 0.3)
    film = _jet(rng, crng, n, sr, flow * wet, 0.3, 1.2 if kind != 1 else 2.0, 2.5, 300.0 if kind != 1 else 700.0,
                200.0, (800.0, 9000.0))
    g_ring = (0.45, 0.35, 0.3, 0.45)[kind]
    g_film = (0.35, 0.6, 0.45, 0.35)[kind]
    mono = mono + _norm(drum) + g_ring * _norm(ring) + g_film * film
    if kind == 3:
        # last drops after the tap is shut, onto the wet steel
        kd = int(crng.integers(2, 5))
        dt = t_off + 0.12 + np.cumsum(crng.uniform(0.08, 0.2, kd))
        for j, tj in enumerate(dt):
            _add(mono, int(tj * sr), sink, 0.3 * np.exp(-0.5 * j))
    mono = mono * _fade_out(n, sr, 0.04)
    return mono, _decorrelate(mono, sr, crng)


def _bath_filling(ev, sr, rng, crng, p, seed):
    """A bath tap (a thick jet, ~2 cm, falling ~40 cm) into a tub. Into deep
    water it entrains a roaring cloud of bubbles, bigger than a kitchen
    tap's (radii 0.5-6 mm: Minnaert 0.5-6 kHz, so a lower, rounder roar)
    under a churning surface; the tub's water and the tiled room colour it.
    Onto the empty tub the jet first drums on the enamel, and the bubbles
    take over as the water rises."""
    n = _n(ev, sr)
    dur = n / sr
    t = np.arange(n) / sr
    kind = seed % 3
    flow = _attack(n, sr, 0.0, 0.15 if kind == 1 else 0.02) * (0.85 + 0.15 * _smooth(crng, n, sr, 2.0))
    if kind == 2:
        flow = flow * 0.8
    mono = np.zeros(n)
    _add(mono, 0, _tick_kernels(sr, crng, 150.0, 8000.0, 1, tau=(0.001, 0.002))[0], 0.6)
    depth = np.clip(t / max(dur * 0.6, 1e-3), 0.0, 1.0) if kind == 1 else np.ones(n)
    r_hi = 3.5 if kind == 2 else 6.0
    bub = _jet(rng, crng, n, sr, flow * depth, 0.4, r_hi, 2.3, 2600.0 if kind != 2 else 1400.0, 5000.0,
               (900.0, 12000.0), damp=1.1, rise=0.12, turb_band=(250.0, 6000.0), turb=0.3)
    out = bub
    if kind == 1:
        ck = _tick_kernels(sr, crng, 200.0, 9000.0, 4, tau=(0.0002, 0.0006), ring=(180.0, 1400.0, 0.04, 0.12, 4))
        drum = _field(rng, crng, n, sr, 2500.0 * flow * (1.0 - depth) + 1.0, ck, alpha=2.0, cap=10.0)
        out = _norm(bub) + 1.2 * _norm(drum)
    # the tub's water: a broad low resonance
    out = _water_resonate(out, sr, np.full(n, crng.uniform(160.0, 230.0)), peaks=3, q=2.5, gain=0.5)
    mono = mono + out
    mono = mono * _fade_out(n, sr, 0.06)
    return mono, _decorrelate(mono, sr, crng, taps=8, span=0.02)


def _shower(ev, sr, rng, crng, p, seed):
    """A shower: a rose of ~50-100 jets 1 mm across. Each jet breaks into
    drops that hit the tray and the tiles: a dense, bright patter of small
    impacts (thousands per second) and the bubbly film of water running to
    the drain. Someone under it soaks most of the spray (a duller, lumpier
    patter that moves as they move). A tiled cubicle: short, bright early
    reflections."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 3
    t_off = dur - crng.uniform(0.8, 1.2) if kind == 2 else dur + 1.0
    flow = _attack(n, sr, 0.0, 0.08 if kind == 2 else 0.01)
    if kind == 2:
        flow = flow * (1.0 - _attack(n, sr, t_off, 0.12))
    flow = flow * (0.9 + 0.1 * _smooth(crng, n, sr, 2.0))
    body = kind == 1
    tile_k = _tick_kernels(sr, crng, 700.0, 11000.0, 12, tau=(0.00006, 0.0002))
    tray_k = _tick_kernels(sr, crng, 300.0, 9000.0, 12, tau=(0.0001, 0.0004))
    move = 0.5 + 0.5 * _smooth(crng, n, sr, 0.7)
    tiles = _field(rng, crng, n, sr, 5000.0 * flow * (1.0 - 0.6 * body * move) + 1.0, tile_k, alpha=2.2, cap=10.0)
    tray = _field(rng, crng, n, sr, 1800.0 * flow + 1.0, tray_k, alpha=2.0, cap=10.0)
    film = _jet(rng, crng, n, sr, flow * _attack(n, sr, 0.0, 0.5), 0.3, 2.0, 2.4, 1500.0, 300.0, (600.0, 9000.0))
    mono = _norm(tiles) + 0.7 * _norm(tray) + 0.6 * film
    # the first drops land on the tray at t = 0
    _add(mono, 0, tray_k[0], 1.0)
    if body:
        # spray on skin: soft, low slaps, lumpy as the person moves
        sk = _tick_kernels(sr, crng, 150.0, 3000.0, 3, tau=(0.0008, 0.002))
        skin = _field(rng, crng, n, sr, 4000.0 * flow * move + 1.0, sk, alpha=3.0, cap=3.0)
        mono = mono + 0.4 * _norm(skin)
    if kind == 2:
        # the valve: a pipe knock at the start; after, drips from the rose
        knock = _modes_kernel(sr, crng, [crng.uniform(90.0, 140.0), crng.uniform(260.0, 420.0)], [0.08, 0.05],
                              [1.0, 0.5], 0.15, tick=0.4, tick_tau=0.0005)
        _add(mono, 0, knock, 0.5)
        kd = int(crng.integers(3, 7))
        dt = t_off + 0.15 + np.cumsum(crng.uniform(0.1, 0.25, kd))
        dr = crng.uniform(1.2, 3.0, kd)
        mono = mono + 0.5 * _water_bubbles(n, sr, dt, _bubble_f(dr), np.exp(-np.arange(kd) * 0.3), damp=1.0, rise=0.3)
    mono = mono * _fade_out(n, sr, 0.05)
    return mono, _decorrelate(mono, sr, crng, taps=8, span=0.015)


# -- boiling -------------------------------------------------------------------


def _boiling_water(ev, sr, rng, crng, p, seed):
    """A pot on the stove. Before the boil, vapour bubbles born on the hot
    bottom rise into cooler water and collapse: sharp implosion ticks (and
    the pot "sings"). At a boil they reach the top: big vapour bubbles
    (radii 2-10 mm) break the surface with a low "blub" (their Minnaert
    ring as they rise, 300-1600 Hz, and the burst), the surface churns, and
    the pot's base rumbles. A lid lifts on the steam and rattles down again,
    a few times a second."""
    n = _n(ev, sr)
    dur = n / sr
    t = np.arange(n) / sr
    kind = seed % 4
    boil = np.clip(t / max(0.8 * dur, 1e-3), 0.0, 1.0) if kind == 3 else np.ones(n)
    # collapsing nuclei: ticks, strongest before the boil
    sub = 1.0 - 0.6 * boil if kind == 3 else np.full(n, (0.3, 0.2, 0.2, 1.0)[kind])
    tk = _tick_kernels(sr, crng, 1200.0, 10000.0, 3, tau=(0.00005, 0.00015))
    ticks = _field(rng, crng, n, sr, 600.0 * sub + 1.0, tk, alpha=1.8, cap=12.0)
    # surfacing bubbles
    rate = (16.0, 45.0, 45.0, 40.0)[kind] * boil * (0.7 + 0.3 * _smooth(crng, n, sr, 2.0))
    bt = _water_times(crng, rate, sr)
    br = _water_radii(crng, len(bt), 2.0, (6.0, 10.0, 10.0, 9.0)[kind], 1.6)
    amp = br**0.8 * crng.uniform(0.3, 1.0, len(bt))
    blub = _water_bubbles(n, sr, bt, _bubble_f(br), amp, damp=0.7, rise=0.6, dec=2)
    # small bubbles riding with them
    st = _water_times(crng, 8.0 * rate, sr)
    rs = _water_radii(crng, len(st), 0.6, 2.0, 2.5)
    small = _water_bubbles(n, sr, st, _bubble_f(rs), rs**0.6 * crng.uniform(0.1, 0.5, len(st)), damp=1.2, rise=0.3)
    # bursts at the surface: a soft pop per big bubble
    pk = _tick_kernels(sr, crng, 200.0, 5000.0, 3, tau=(0.0008, 0.002))
    pops = np.zeros(n)
    for j, (tb, a) in enumerate(zip(bt, amp)):
        _add(pops, int((tb + 0.01) * sr), pk[j % 3], 0.4 * a)
    churn = _water_noise(rng, n, sr, 40.0, 700.0) * (0.6 + 0.4 * _smooth(crng, n, sr, 6.0)) * boil
    mono = (0.45 * (1.0 if kind != 1 else 0.6) * _norm(ticks) + _norm(blub + 1e-12) + 0.35 * _norm(small + 1e-12)
            + 0.3 * _norm(pops + 1e-12) + (0.25, 0.5, 0.5, 0.4)[kind] * churn)
    if kind == 2:
        # the lid: lifted by the steam and dropped back, a light clatter
        # (rings kept below 4 kHz: a long high mode reads as a whistle)
        fr = np.sort(np.exp(crng.uniform(np.log(700.0), np.log(3800.0), 8)))
        lid = _modes_kernel(sr, crng, fr, crng.uniform(0.04, 0.15, 8), crng.uniform(0.3, 1.0, 8), 0.3,
                            tick=0.5, tick_tau=0.0002)
        tl = 0.0
        while tl < dur - 0.2:
            for r_ in range(int(crng.integers(1, 4))):
                _add(mono, int((tl + r_ * crng.uniform(0.02, 0.05)) * sr), lid, crng.uniform(0.25, 0.6))
            tl += crng.uniform(0.25, 0.9)
    # first sound at t = 0: a tick
    _add(mono, 0, tk[0], 0.3)
    # the pot: a broad resonance of the water column
    mono = _water_resonate(mono, sr, np.full(n, crng.uniform(450.0, 650.0)), peaks=2, q=3.0, gain=0.3)
    mono = mono * _fade_out(n, sr, 0.05)
    return mono, _decorrelate(mono, sr, crng)


# -- rain on things ------------------------------------------------------------


def _pane_kernels(sr, crng, count, f_lo, f_hi, t60, thick=1.0):
    """Drops on a glass pane: a thin plate struck by a ~1 ms soft impact.
    The pane radiates best above its coincidence frequency (~3 kHz for
    4 mm glass); its bending modes there are dense and short. A light
    bright tick with a glassy ring of a few ms, plus a little body thump."""
    ks = []
    for _ in range(count):
        m = 6
        fr = np.exp(crng.uniform(np.log(f_lo), np.log(f_hi), m))
        ring = _modes_kernel(sr, crng, fr, crng.uniform(0.5, 1.0, m) * t60, crng.uniform(0.3, 1.0, m), 4 * t60 + 0.01,
                             tick=0.8, tick_tau=0.00012)
        tt = np.arange(len(ring)) / sr
        thump = np.sin(TAU * crng.uniform(120.0, 260.0) * tt) * np.exp(-tt / 0.006) * thick
        ks.append(_norm(ring + 0.1 * thump))
    return ks


def _rain_on_window(ev, sr, rng, crng, p, seed):
    """Rain heard from indoors, on a window. The glass passes the outdoor
    rain only low down (a pane's sound insulation rises ~6 dB/octave), so
    outside is a soft, dark wash; the drops striking the pane itself are
    crisp, glassy ticks right at the listener, single and in little bursts
    as gusts throw them. A skylight is a bigger, ringing pane with a gutter
    dripping somewhere."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    gust = 0.6 + 0.4 * _smooth(crng, n, sr, 0.35)
    ks = _pane_kernels(sr, crng, 5, 1800.0 if kind != 3 else 900.0, 7500.0, 0.004 if kind != 3 else 0.012,
                       thick=1.0 if kind != 3 else 1.6)
    pane = _field(rng, crng, n, sr, (45.0, 10.0, 140.0, 60.0)[kind] * gust, ks, alpha=1.7, cap=8.0)
    # first audible sample at t = 0: a drop on the pane
    _add(pane, 0, ks[0], 3.0)
    # the rain outside, through the glass: the outdoor model, low-passed
    outside = _rain_layers(rng, crng, n, sr, 2 if kind == 2 else 0, gust)
    outside = _water_band(outside, sr, 150.0, (2500.0, 2000.0, 3500.0, 2500.0)[kind], order=2)
    mono = 0.6 * _norm(pane) + (1.0, 0.7, 1.2, 0.8)[kind] * _norm(outside)
    if False:
        rv = _water_times(crng, np.full(n, 1.2), sr)
        rr = _water_radii(crng, len(rv), 1.0, 3.0, 2.0)
        mono = mono + 0.15 * _norm(_water_bubbles(n, sr, rv, _bubble_f(rr), crng.uniform(0.3, 1.0, len(rv)),
                                                  damp=1.5, rise=0.1) + 1e-12)
    if kind == 3:
        # the gutter: a steady drip into a pool, outside
        dt = _drip_times(crng, dur, crng.uniform(0.35, 0.6), 0.08)
        f0 = crng.uniform(700.0, 1100.0)
        g = _water_bubbles(n, sr, dt + 0.005, f0 * crng.uniform(0.9, 1.1, len(dt)), np.ones(len(dt)), damp=1.0, rise=0.3)
        mono = mono + 0.3 * _norm(_water_band(g, sr, None, 2500.0) + 1e-12)
    mono = mono * _fade_out(n, sr, 0.05)
    return mono, _decorrelate(mono, sr, crng, taps=8, span=0.02)


def _rain_on_umbrella(ev, sr, rng, crng, p, seed):
    """Under an umbrella in the rain. The canopy is a taut nylon membrane
    in panels between the ribs: each drop is a soft "pat", a short, low
    drum note (panel modes 150-700 Hz, damped in tens of ms) with a papery
    rustle of the fabric. Near the head, so loud and close; the rain
    around is the outdoor wash, and water runs off the rim in drips that
    land on the pavement."""
    n = _n(ev, sr)
    kind = seed % 4
    gust = 0.7 + 0.3 * _smooth(crng, n, sr, 0.4)
    ks = []
    for _ in range(6):
        f1 = crng.uniform(280.0, 520.0)
        fr = f1 * np.array([1.0, 1.59, 2.14, 2.30, 2.65]) * crng.uniform(0.95, 1.05, 5)  # circular membrane
        mem = _modes_kernel(sr, crng, fr, crng.uniform(0.015, 0.04, 5), crng.uniform(0.4, 1.0, 5), 0.15)
        tt = np.arange(len(mem)) / sr
        rustle = _water_band(crng.standard_normal(len(mem)) * np.exp(-tt / crng.uniform(0.002, 0.005)), sr,
                             1200.0, 8000.0)
        k_ = _norm(mem + 0.5 * _norm(rustle))
        if kind == 3:  # big drops from the trees: heavier, darker pats
            k_ = _norm(_water_band(k_, sr, None, 4000.0))
        ks.append(k_)
    canopy = _field(rng, crng, n, sr, (90.0, 18.0, 260.0, 10.0)[kind] * gust, ks, alpha=1.8, cap=8.0)
    _add(canopy, 0, ks[0], 2.5)
    around = _rain_layers(rng, crng, n, sr, 2 if kind == 2 else 0, gust)
    mono = _norm(canopy) + (0.45, 0.3, 0.6, 0.25)[kind] * _norm(around)
    if kind in (0, 2):
        # run-off from the rim onto the pavement
        rk = _tick_kernels(sr, crng, 300.0, 6000.0, 3, tau=(0.0005, 0.0015))
        runoff = _field(rng, crng, n, sr, np.full(n, (6.0, 0.0, 14.0, 0.0)[kind]), rk, alpha=2.0, cap=4.0)
        mono = mono + 0.2 * _norm(runoff + 1e-12)
    mono = mono * _fade_out(n, sr, 0.05)
    return mono, _decorrelate(mono, sr, crng, taps=8, span=0.015)


FNS = {
    "dripping_tap": _dripping_tap,
    "tap_running": _tap_running,
    "boiling_water": _boiling_water,
    "rain_on_window": _rain_on_window,
    "rain_on_umbrella": _rain_on_umbrella,
    "bath_filling": _bath_filling,
    "shower": _shower,
}

assert set(FNS) == set(ROLES) == set(VARIANTS) == set(PARAMS)
