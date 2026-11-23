"""Pocket and desk sounds: a zip, a velcro strap, a bunch of keys, paper
torn, a match struck, a lighter flicked, coins jingled in a hand.

Built like the other kits and rendered through the same `foley.render_foley`
path (high-pass, smooth low-pass, peak normalisation, a small room reverb,
fades to exactly zero, constant-power pan). Every model is a physical
description of the source: a zip is its teeth meeting the slider one by one,
at a rate the hand's pull sets; velcro and paper are populations of hooks and
fibres letting go, in stick-slip bursts; keys and coins are small steel and
brass bodies (banks of damped modes) knocking into each other; a match and a
lighter are friction (head on the strip, wheel on the flint), a flare of
burning chemistry or gas, and a flame. No samples, no voices.

The numbers were measured on small CC0 sets from the FSD50K eval split
(Zipper (clothing), Keys jangling, Tearing with a paper/cardboard tag, and
the clips tagged velcro, match, lighter and pocket change): octave-band
balance of the active frames, 95 % roll-off, centroid, onset rate, the
per-onset decay to -20 dB, the 10-90 % rise at the onsets and, for the zip,
the periodicity of the >1.5 kHz envelope (its teeth rate). They are quoted
next to the code that uses them ("ref:"). Every reference also passes the
foley tests' buzz and whistle-line metrics (zip buzz 0.14, match 0.29).

The seed picks a documented variant (`VARIANTS`) and seeds the noise. Every
model is deterministic.
"""

from __future__ import annotations

import numpy as np

from .foley import _fade_out, _fftconv, _modes_ir, _norm, _smooth
from .natural import _decorrelate, _fast_attack, _grains, _n, _water_band, _water_crackle, _water_noise, _water_times

ROLES = (
    "zipper",
    "velcro_rip",
    "keys_jingle",
    "paper_tear",
    "match_strike",
    "lighter_flick",
    "coins_jingle",
)

VARIANTS = {
    "zipper": "seed % 4 = 0 jacket zipped up in one pull, 1 a bag zipped round (a tug, then the long pull), "
              "2 a small pouch zipped back and forth, 3 a trouser fly, one quick pull",
    "velcro_rip": "seed % 4 = 0 a shoe strap ripped open, 1 a jacket cuff peeled slowly, "
                  "2 a wallet ripped open in two goes, 3 ripped open and pressed shut again",
    "keys_jingle": "seed % 4 = 0 a bunch of keys shaken in a hand, 1 keys pulled out of a pocket, "
                   "2 keys on a belt swinging at a walk, 3 keys tossed onto a table",
    "paper_tear": "seed % 4 = 0 a sheet torn in half, 1 a page ripped off a notepad, "
                  "2 cardboard torn, 3 a sheet torn into strips",
    "match_strike": "seed % 4 = 0 a match struck and lit, 1 a first strike that fails, then it lights, "
                    "2 struck, held, then shaken out, 3 a long fireplace match struck on the box",
    "lighter_flick": "seed % 4 = 0 a disposable lighter flicked and held, 1 a Zippo: lid, wheel, flame, lid, "
                     "2 a lighter that sparks twice before it catches, 3 a piezo jet lighter",
    "coins_jingle": "seed % 4 = 0 coins shaken in a cupped hand, 1 change in a pocket at a walk, "
                    "2 coins tipped from one hand into the other, 3 a fistful of coins jingled",
}

PARAMS: dict[str, dict[str, float]] = {
    "zipper": dict(width=0.15, reverb=0.06, reverb_decay=0.35),
    "velcro_rip": dict(width=0.2, reverb=0.06, reverb_decay=0.35),
    "keys_jingle": dict(width=0.3, reverb=0.1, reverb_decay=0.45),
    "paper_tear": dict(width=0.2, reverb=0.07, reverb_decay=0.4),
    "match_strike": dict(width=0.15, reverb=0.07, reverb_decay=0.4),
    "lighter_flick": dict(width=0.15, reverb=0.06, reverb_decay=0.35),
    "coins_jingle": dict(width=0.25, reverb=0.08, reverb_decay=0.4),
}

# Keys and coins are small ringing bodies: lines by nature (the real keys
# measure 16.6 dB on the whistle-line metric), so that check does not apply.
TONAL = ("keys_jingle", "coins_jingle")
HI_DAMP = 0.3  # keys and coins: modes above HI_FREQ ring this much shorter
HI_FREQ = 4500.0


# -- helpers -----------------------------------------------------------------


def _spikes(n, sr, times, amps):
    """Impulses at `times` (s) with `amps` (summed where they coincide)."""
    out = np.zeros(n)
    idx = np.round(np.asarray(times, dtype=float) * sr).astype(int)
    ok = (idx >= 0) & (idx < n)
    np.add.at(out, idx[ok], np.broadcast_to(np.asarray(amps, dtype=float), idx.shape)[ok])
    return out


def _force(sp, sr, contact):
    """A spike train as half-sine force pulses `contact` s long: the shorter
    the contact (the harder the bodies), the higher its spectrum reaches."""
    k = max(2, int(round(contact * sr)))
    return np.convolve(sp, np.sin(np.pi * (np.arange(k) + 0.5) / k))[: len(sp)]


def _ring(exc, sr, freqs, t60s, gains):
    """A body driven by the force `exc`: the force through its modes."""
    n = len(exc)
    return _fftconv(exc, _modes_ir(freqs, t60s, gains, sr, n), n)


def _activity(sp, sr, tau):
    """How busy a spike train is: each spike opens an exponential tail."""
    k = int(6 * tau * sr) + 1
    return _fftconv(np.abs(sp), np.exp(-np.arange(k) / (tau * sr)), len(sp))


def _rate_times(rate, sr, i0, crng, jitter):
    """Times (s) of events at the instantaneous `rate` (Hz per sample) from
    sample `i0`, the first one exactly there; each later one moved by up to
    `jitter` of its own period."""
    ph = np.cumsum(rate) / sr
    k = int(ph[-1]) if len(ph) else 0
    if k < 1:
        return np.array([i0 / sr])
    idx = np.searchsorted(ph, np.arange(1, k + 1))
    idx = np.r_[0, idx[idx < len(ph)]]
    per = 1.0 / np.maximum(rate[idx], 1.0)
    tt = (i0 + idx) / sr + jitter * per * crng.uniform(-1.0, 1.0, len(idx))
    tt[0] = i0 / sr
    return np.sort(np.maximum(tt, i0 / sr))


def _bump(t, t0, rise, tau):
    """0 before t0, a raised-cosine rise over `rise` s, an exponential fall."""
    a = t - t0
    u = np.clip(a / max(rise, 1e-4), 0.0, 1.0)
    return np.where(a >= 0, (0.5 - 0.5 * np.cos(np.pi * u)) * np.exp(-np.maximum(a - rise, 0.0) / tau), 0.0)


def _gate(t, t0, length, rise, fall):
    """1 over [t0, t0+length] with raised-cosine edges (`rise` in, `fall` out)."""
    u1 = np.clip((t - t0) / max(rise, 1e-4), 0.0, 1.0)
    u2 = np.clip((t0 + length - t) / max(fall, 1e-4), 0.0, 1.0)
    return (0.5 - 0.5 * np.cos(np.pi * u1)) * (0.5 - 0.5 * np.cos(np.pi * u2))


def _fit(segs, dur, tail):
    """Squeeze a list of (start, length, ...) segments into `dur - tail` s."""
    end = max(s + ln for s, ln, *_ in segs)
    room = max(0.08, dur - tail)
    if end <= room:
        return segs
    k = room / end
    return [(s * k, ln * k, *rest) for s, ln, *rest in segs]


def _bursts(t, crng, t0, length, rate, tau, base, rise=0.002):
    """Stick-slip: a tear or a peel does not run at an even speed; it holds,
    then lets go in a burst that decays over `tau`. A level curve with bursts
    at Poisson times (`rate`/s) over a `base` floor, 0 outside the segment."""
    env = np.full(len(t), base)
    tm = t0
    while tm < t0 + length:
        env += (min(crng.pareto(2.5), 3.0) * 0.5 + crng.uniform(0.3, 0.8)) * _bump(t, tm, rise, tau)
        tm += crng.exponential(1.0 / rate)
    return env * _gate(t, t0, length, 0.003, 0.006)


def _rasp(rng, crng, n, sr, rate, lo, hi, alpha=2.0, cap=4.0, order=2):
    """Friction texture: Poisson impulses (`rate`/s per sample), Pareto
    amplitudes capped at `cap` times the smallest, band-limited. A fibre or a
    hook letting go is one of thousands of similar events, so unlike
    `_water_crackle` (cap 30: a few droplets far louder than the rest) no
    single grain stands out as a crack; after peak normalisation a 30x grain
    leaves the rasp itself 30 dB down and the tear reads as a volley of shots."""
    tt = _water_times(crng, rate, sr)
    amps = np.minimum(crng.pareto(alpha, len(tt)) + 1.0, cap)
    return _water_band(_grains(rng, n, tt, amps, sr), sr, lo, hi, order=order)


def _lead(n, sr, lo, hi):
    """One band-limited snap at sample 0, peak 1: a tear, a peel or a scrape
    starts with its first fibre or hook, on the event time (sync)."""
    sp = np.zeros(n)
    sp[0] = 1.0
    return _norm(_water_band(_force(sp, sr, 0.0001), sr, lo, hi, order=2))


def _stereo(mono, sr, crng, taps=3):
    mono = mono * _fast_attack(np.ones(len(mono)), sr)
    return mono, _decorrelate(mono, sr, crng, taps=taps)


# =============================================================================
# Zip
# =============================================================================


def _zipper(ev, sr, rng, crng, p, seed):
    """A zip: the slider forces each pair of teeth to mesh (or part), one
    pair after another, a small click each. The teeth sit ~2-3 mm apart, so
    a pull at 0.3-1.5 m/s clicks at 150-500 Hz and the rate follows the
    hand: it picks up, holds, slows, and wavers. Each click drives the tape
    and the garment (soft, heavily damped resonances from a few hundred Hz
    to a few kHz: the zip's low, rasping colour); the slider rubs the teeth
    (a little friction noise riding the clicks). At the top the slider hits
    the stop and its pull-tab rattles.
    ref (Zipper): bands 125/250/500/1k/2k/4k/8k = -9/-5/-3/-3/-7/-8/-13 dB,
    roll-off ~4.3 kHz, centroid ~0.9 kHz, teeth rate 150-490 Hz (median
    ~250), ~9 onsets/s, rise ~12 ms, buzz 0.14."""
    n = _n(ev, sr)
    dur = n / sr
    t = np.arange(n) / sr
    kind = seed % 4
    if kind == 0:  # jacket: one long pull up, ends on the stop
        segs = [(0.0, crng.uniform(0.55, 0.9), crng.uniform(210.0, 300.0))]
        size, stop = crng.uniform(0.9, 1.1), True
    elif kind == 1:  # bag: a tug to free it, then the long pull round, chunky teeth
        a = crng.uniform(0.18, 0.3)
        segs = [(0.0, a, crng.uniform(130.0, 180.0)),
                (a + crng.uniform(0.15, 0.3), crng.uniform(0.6, 0.9), crng.uniform(160.0, 220.0))]
        size, stop = crng.uniform(0.62, 0.75), True
    elif kind == 2:  # pouch: quick strokes back and forth, fine teeth
        segs, tm = [], 0.0
        for _ in range(int(crng.integers(3, 5))):
            ln = crng.uniform(0.1, 0.2)
            segs.append((tm, ln, crng.uniform(280.0, 380.0)))
            tm += ln + crng.uniform(0.08, 0.2)
        size, stop = crng.uniform(1.2, 1.4), False
    else:  # trouser fly: one short quick pull
        segs = [(0.0, crng.uniform(0.16, 0.26), crng.uniform(320.0, 440.0))]
        size, stop = crng.uniform(1.0, 1.15), True
    segs = _fit(segs, dur, 0.15)
    times, amps = [], []
    rub = np.zeros(n)
    stops = []
    for j, (s, ln, r) in enumerate(segs):
        i0, i1 = int(s * sr), min(n, int((s + ln) * sr))
        if i1 - i0 < 8:
            continue
        u = np.arange(i1 - i0) / (i1 - i0)
        # the hand's pull: under way at once, a peak, a slowing at the end
        v = 0.45 + 0.55 * np.sin(np.pi * np.minimum(u * 1.15, 1.0)) ** 0.8
        v *= 1.0 + 0.16 * (2.0 * _smooth(crng, i1 - i0, sr, crng.uniform(6.0, 12.0)) - 1.0)
        if kind == 2 and j % 2:  # back the other way: a shade slower
            v *= 0.85
        tt = _rate_times(r * v, sr, i0, crng, 0.35)
        vv = np.interp(tt, t[i0:i1], v)
        aa = vv**0.8 * np.minimum(0.35 + 0.4 * crng.pareto(3.0, len(tt)), 1.6)
        aa[0] = max(aa[0], 0.8)
        times.append(tt)
        amps.append(aa)
        rub[i0:i1] += v
        if stop and j == len(segs) - 1:
            stops.append(t[i1 - 1])
    times, amps = np.concatenate(times), np.concatenate(amps)
    sp = _spikes(n, sr, times, amps * crng.choice((-1.0, 1.0), len(amps)))
    exc = _force(sp, sr, crng.uniform(0.00022, 0.0003) / size)
    # tape and garment: soft, broad, heavily damped resonances
    fr = np.array((520.0, 900.0, 1400.0, 2100.0, 3100.0, 4500.0, 6500.0)) * size * crng.uniform(0.92, 1.08, 7)
    t60 = np.array((0.007, 0.006, 0.0055, 0.005, 0.0045, 0.004, 0.0035))
    g = np.array((0.6, 0.9, 1.0, 0.9, 0.75, 0.6, 0.45))
    teeth = _ring(exc, sr, fr, t60, g)
    snap = _water_band(exc, sr, 1500.0, 10000.0, order=2)  # the click itself
    # slider on teeth: friction noise that rides the clicks
    busy = _activity(sp, sr, 0.0012)
    fric = _water_noise(rng, n, sr, 800.0, 8000.0) * busy / max(busy.max(), 1e-12)
    # the garment moving under the hand
    cloth = _water_noise(rng, n, sr, 120.0, 1500.0) * np.convolve(rub, np.ones(int(0.03 * sr)) / int(0.03 * sr), "same")
    mono = 0.7 * _norm(teeth) + 0.8 * _norm(snap) + 0.5 * fric + 0.02 * cloth
    for st in stops:  # the slider meets the stop, the pull-tab rattles
        tk = np.array((st, st + crng.uniform(0.03, 0.06), st + crng.uniform(0.08, 0.13)))
        ta = np.array((1.0, 0.35, 0.15)) * crng.uniform(0.8, 1.0, 3)
        e = _force(_spikes(n, sr, tk, ta), sr, 0.00015)
        metal = _ring(e, sr, np.array((2300.0, 3700.0, 5600.0)) * crng.uniform(0.93, 1.07, 3), (0.025, 0.02, 0.015),
                      (0.6, 1.0, 0.5))
        mono += 0.6 * _norm(metal) + 0.3 * _norm(_ring(e, sr, fr[:4], t60[:4], g[:4]))
    mono *= _fade_out(n, sr, min(0.1, 0.1 * dur))
    return _stereo(mono, sr, crng)


# =============================================================================
# Velcro
# =============================================================================


def _velcro_rip(ev, sr, rng, crng, p, seed):
    """Hook-and-loop: thousands of nylon hooks let go of their loops as the
    strap is peeled, each a tiny snap; how fast the peel runs sets how many
    a second. A peel sticks and slips (bursts that die away in ~15 ms), and
    the last row lets go with a crack. The snaps are tiny and hard, so the
    sound sits high (most of it 4-10 kHz) with a rough mid from the strap.
    Pressing it shut again is a soft, sparse crunch.
    ref (velcro): bands 500/1k/2k/4k/8k/16k = -16/-11/-7/-3/0/-8 dB,
    roll-off ~12 kHz, centroid ~6 kHz, ~13 onsets/s, decay to -20 dB
    ~14 ms, rise ~7 ms, buzz 0.05."""
    n = _n(ev, sr)
    dur = n / sr
    t = np.arange(n) / sr
    kind = seed % 4
    if kind == 0:  # shoe strap: one fast rip
        segs = [(0.0, crng.uniform(0.45, 0.7), 1.0, 1.0)]
    elif kind == 1:  # jacket cuff peeled slowly: sparser, stickier
        segs = [(0.0, crng.uniform(0.75, 1.0), 0.8, 0.45)]
    elif kind == 2:  # wallet: two quick rips
        a = crng.uniform(0.2, 0.3)
        segs = [(0.0, a, 1.0, 1.0), (a + crng.uniform(0.12, 0.25), crng.uniform(0.25, 0.4), 0.9, 1.0)]
    else:  # ripped open, then pressed shut
        segs = [(0.0, crng.uniform(0.4, 0.55), 1.0, 1.0)]
    segs = _fit(segs, dur, 0.12)
    rate = np.zeros(n)
    level = np.zeros(n)
    crack_t, crack_a = [], []
    for s, ln, a, speed in segs:
        env = _bursts(t, crng, s, ln, 18.0 + 14.0 * speed, 0.01, 0.25, rise=0.005)
        ramp = 0.75 + 0.35 * np.clip((t - s) / ln, 0.0, 1.0)  # it speeds up as it goes
        rate += (5000.0 + 12000.0 * speed) * env * ramp
        level += a * env * ramp
        crack_t += list(s + ln - crng.uniform(0.0, 0.008, 3))
        crack_a += list(a * crng.uniform(2.0, 4.0, 3))
    hooks = _rasp(rng, crng, n, sr, rate, 2500.0, 11500.0, alpha=2.6, cap=5.0)
    strap = _rasp(rng, crng, n, sr, 0.25 * rate, 700.0, 4500.0, alpha=2.0, cap=5.0)
    # the strap and the fabric it is sewn to shudder: a low rasp under the hooks
    body = _rasp(rng, crng, n, sr, 0.08 * rate, 70.0, 1200.0, alpha=2.0, cap=5.0, order=1)
    lv = np.sqrt(level / max(level.max(), 1e-12))
    mono = _norm(hooks) * lv + 0.3 * _norm(strap) * lv + 0.22 * _norm(body) * lv
    cr = _water_band(_force(_spikes(n, sr, crack_t, crack_a), sr, 0.00008), sr, 1500.0, 11000.0, order=2)
    mono += 0.5 * cr / max(np.abs(cr).max(), 1e-12) * np.abs(mono).max()
    mono += 0.2 * np.abs(mono).max() * _lead(n, sr, 2500.0, 11000.0)
    if kind == 3:  # pressed shut: palm on the strap, a soft crunch
        s = segs[-1][0] + segs[-1][1] + crng.uniform(0.25, 0.4)
        ln = crng.uniform(0.12, 0.2)
        if s + ln < dur - 0.08:
            env = _gate(t, s, ln, 0.01, 0.05)
            press = _rasp(rng, crng, n, sr, 1500.0 * env, 1200.0, 8000.0, cap=5.0) * env
            thump = _water_noise(rng, n, sr, 120.0, 900.0) * _bump(t, s, 0.004, 0.03)
            mono += 0.25 * _norm(press) * np.abs(mono).max() + 0.06 * thump * np.abs(mono).max()
    mono *= _fade_out(n, sr, min(0.08, 0.1 * dur))
    return _stereo(mono, sr, crng)


# =============================================================================
# Paper
# =============================================================================


def _paper_tear(ev, sr, rng, crng, p, seed):
    """Paper is a mat of cellulose fibres; a tear pulls them out and snaps
    them, each a crisp tick, more when it runs faster. It sticks and slips
    (crackling bursts), and the sheet itself flexes and rustles under it,
    so each burst leaves a short papery tail (~60 ms) and the sound has more
    middle than velcro. A fast rip is denser and brighter; cardboard is
    tougher (fewer, bigger snaps, its plies parting with a lower crunch).
    ref (Tearing, paper/cardboard): bands 500/1k/2k/4k/8k/16k =
    -14/-8/-4/-2/0/-5 dB, roll-off ~13 kHz, centroid ~5.6 kHz, ~13 onsets/s,
    decay to -20 dB ~64 ms, rise ~9 ms, buzz 0.08."""
    n = _n(ev, sr)
    dur = n / sr
    t = np.arange(n) / sr
    kind = seed % 4
    lo, alpha, dens, sheet = 1200.0, 1.7, 1.0, 1.0
    if kind == 0:  # a sheet torn in half: one tear, picking up speed
        segs = [(0.0, crng.uniform(0.6, 0.95), 1.0)]
    elif kind == 1:  # a page ripped off a pad: fast
        segs = [(0.0, crng.uniform(0.18, 0.3), 1.0)]
        dens = 2.0
    elif kind == 2:  # cardboard
        segs = [(0.0, crng.uniform(0.25, 0.4), 1.0)]
        segs.append((segs[0][1] + crng.uniform(0.04, 0.1), crng.uniform(0.3, 0.5), 0.9))
        lo, alpha, dens, sheet = 600.0, 1.25, 0.45, 1.8
    else:  # into strips
        segs, tm = [], 0.0
        for _ in range(3):
            ln = crng.uniform(0.13, 0.24)
            segs.append((tm, ln, crng.uniform(0.75, 1.0)))
            tm += ln + crng.uniform(0.15, 0.3)
    segs = _fit(segs, dur, 0.15)
    rate = np.zeros(n)
    level = np.zeros(n)
    tail = np.zeros(n)
    for s, ln, a in segs:
        env = _bursts(t, crng, s, ln, crng.uniform(10.0, 16.0), crng.uniform(0.04, 0.06), 0.35, rise=0.009)
        ramp = 0.6 + 0.6 * np.clip((t - s) / ln, 0.0, 1.0) if kind == 0 else 1.0
        rate += 7000.0 * dens * env * ramp
        level += a * env * ramp
        tail += a * _bump(t, s + ln, 0.002, 0.035)  # the torn piece comes free and flaps
    fib = _rasp(rng, crng, n, sr, rate, lo + 800.0, 11500.0, alpha=alpha + 0.6, cap=3.0 / dens**0.3 + 2.0)
    lv = np.sqrt(level / max(level.max(), 1e-12))
    mid = _rasp(rng, crng, n, sr, 0.35 * rate, lo, 5000.0, alpha=alpha, cap=5.0)
    flex = np.convolve(level, np.ones(int(0.03 * sr)) / int(0.03 * sr), "same") + 0.6 * tail
    rustle = _water_noise(rng, n, sr, 90.0 / sheet, 3000.0 / sheet, order=1) * flex / max(flex.max(), 1e-12)
    mono = _norm(fib) * lv + 0.45 * _norm(mid) * lv
    mono = mono + 0.2 * sheet * rustle * np.abs(mono).max()
    mono += 0.15 * np.abs(mono).max() * _lead(n, sr, lo + 800.0, 11000.0)
    mono *= _fade_out(n, sr, min(0.1, 0.1 * dur))
    return _stereo(mono, sr, crng)


# =============================================================================
# Keys and coins: small bodies knocking together
# =============================================================================


def _key_modes(crng, k):
    """`k` keys and their split ring: each key a small stamped steel plate
    (modes ~3-11 kHz, rising faster than a bar's), the ring a thin hoop
    (lower, ~2-5 kHz)."""
    bodies = []
    for _ in range(k):
        # a key is an irregular plate (blade, bow, cuts): a dense, uneven set
        # of modes, so no two keys share a line and nothing beats steadily
        f1 = crng.uniform(3800.0, 5600.0)
        fr = f1 * np.cumprod(np.r_[1.0, crng.uniform(1.18, 1.5, 6)])
        t60 = np.array((0.09, 0.075, 0.06, 0.05, 0.04, 0.032, 0.026)) * crng.uniform(0.5, 1.0)
        t60 = np.where(fr > HI_FREQ, HI_DAMP * t60, t60)  # the high modes die in the hand at once
        bodies.append((fr, t60, crng.uniform(0.4, 1.0, 7)))
    f1 = crng.uniform(1700.0, 2400.0)
    bodies.append((f1 * np.array((1.0, 2.6, 4.9)), np.array((0.06, 0.045, 0.035)), np.array((0.5, 1.0, 0.6))))
    return bodies


def _coin_modes(crng, k):
    """`k` coins: thin free discs, modes (2,0), (0,1), (3,0) at 1 : 1.73 :
    2.33, 2.96 (the stamped relief detunes them a little). In a hand they
    ring only briefly; that, and coin on coin rather than on a table, is
    what tells a jingle of change from `coin_drop`."""
    bodies = []
    for _ in range(k):
        f1 = crng.uniform(4200.0, 6000.0)
        fr = f1 * np.array((1.0, 1.73, 2.33, 2.96)) * crng.uniform(0.99, 1.01, 4)
        tt = np.array((0.16, 0.12, 0.09, 0.07)) * crng.uniform(0.6, 1.0)
        tt = np.where(fr > HI_FREQ, HI_DAMP * tt, tt)  # else two coins' partials beat at 2-30 ms
        bodies.append((fr, tt, np.array((0.7, 1.0, 0.8, 0.5))))
    return bodies


def _clusters(crng, starts, count, span, amp):
    """Collisions in a shake: each shake throws the bunch, and it lands as
    a quick cluster of contacts that tail off."""
    times, amps = [], []
    for s, a in zip(starts, amp):
        m = int(crng.integers(*count))
        tt = s + np.sort(np.r_[0.0, span * crng.beta(1.1, 2.2, m - 1)])
        aa = a * crng.uniform(0.35, 1.0, m) * np.exp(-np.arange(m) / max(1.0, m / 2.5))
        aa[0] = max(aa[0], 0.7 * a)
        times += list(tt)
        amps += list(aa)
    return np.array(times), np.array(amps)


def _knock(n, sr, rng, crng, times, amps, bodies, contact, damp=1.0, tick=0.5):
    """Each contact rings two of the bodies (the two that met) and ticks."""
    out = np.zeros(n)
    k = len(bodies)
    who = crng.integers(0, k, (len(times), 2))
    for j, (fr, t60, g) in enumerate(bodies):
        sel = (who[:, 0] == j) | (who[:, 1] == j)
        if not sel.any():
            continue
        e = _force(_spikes(n, sr, times[sel], amps[sel] * crng.uniform(0.5, 1.0, int(sel.sum()))), sr, contact)
        out += _ring(e, sr, fr, t60 * damp, g)
    sp = _spikes(n, sr, times, amps * crng.choice((-1.0, 1.0), len(times)))
    ticks = _water_band(_force(sp, sr, contact * 0.6), sr, 4500.0, 11500.0, order=2)
    return _norm(out) + tick * _norm(ticks)


def _keys_jingle(ev, sr, rng, crng, p, seed):
    """A bunch of keys: three to six steel keys on a split ring. Shaken, the
    bunch flies and lands in quick clusters of contacts (steel on steel: a
    very short contact, a bright 'chink'), each key ringing briefly before a
    finger or its neighbour damps it. Out of a pocket the first knocks are
    muffled in the cloth; at a walk the bunch swings once a step; tossed on a
    table it crashes, the table knocks under it, and it settles.
    ref (Keys jangling): bands 2k/4k/8k/16k = -18/-13/-2/0 dB, roll-off
    ~17 kHz (we stop at 12), centroid ~10 kHz, ~16 onsets/s, decay to -20 dB
    ~37 ms, modes 7-17 kHz, whistle-line 16.6 dB (TONAL)."""
    n = _n(ev, sr)
    dur = n / sr
    t = np.arange(n) / sr
    kind = seed % 4
    bodies = _key_modes(crng, int(crng.integers(3, 7)))
    end = max(0.1, dur - 0.25)
    extra = np.zeros(n)
    if kind == 0:  # shaken in a hand
        per = 1.0 / crng.uniform(4.5, 6.5)
        st = np.arange(0.0, end, per) + crng.uniform(-0.015, 0.015, len(np.arange(0.0, end, per)))
        st[0] = 0.0
        times, amps = _clusters(crng, st, (5, 12), 0.09, crng.uniform(0.6, 1.0, len(st)))
        damp = 1.0
    elif kind == 1:  # out of a pocket: muffled rattle, then a clear jingle or two
        out_at = min(end, crng.uniform(0.45, 0.7))
        tm = np.sort(np.r_[0.0, crng.uniform(0.0, out_at, int(out_at * crng.uniform(14.0, 22.0)))])
        ta = 0.25 * crng.uniform(0.3, 1.0, len(tm))
        st = out_at + np.array((0.0, crng.uniform(0.18, 0.26), crng.uniform(0.4, 0.5)))
        st = st[st < end]
        t2, a2 = _clusters(crng, st, (4, 9), 0.06, np.array((1.0, 0.8, 0.6))[: len(st)])
        times, amps = np.r_[tm, t2], np.r_[ta, a2]
        cloth = _water_noise(rng, n, sr, 300.0, 3500.0) * _gate(t, 0.0, out_at + 0.05, 0.003, 0.08)
        cloth *= 0.4 + 0.6 * _smooth(crng, n, sr, 12.0)
        extra += 0.12 * cloth
        damp = 1.0
        muf = times < out_at  # in the cloth: damped and dull
        amps = np.where(muf, amps * 0.6, amps)
    elif kind == 2:  # on a belt loop, swinging at a walk
        per = 1.0 / crng.uniform(1.7, 2.1)
        st = np.arange(0.0, end, per)
        times, amps = _clusters(crng, st, (2, 6), 0.09, crng.uniform(0.5, 0.9, len(st)))
        damp = 1.3
    else:  # tossed onto a table
        m = int(crng.integers(14, 24))
        times = np.sort(np.r_[0.0, crng.uniform(0.15, 0.22) * crng.beta(1.0, 2.6, m - 1)])
        amps = np.r_[1.0, np.minimum(crng.pareto(1.8, m - 1) * 0.25 + 0.2, 1.0)]
        st = times[-1] + np.cumsum(crng.uniform(0.04, 0.12, int(crng.integers(2, 5))))
        times, amps = np.r_[times, st[st < end]], np.r_[amps, 0.2 * crng.uniform(0.3, 1.0, int((st < end).sum()))]
        table = _ring(_force(_spikes(n, sr, (0.0, 0.004), (1.0, 0.6)), sr, 0.0008), sr,
                      np.array((190.0, 420.0, 760.0, 1300.0)) * crng.uniform(0.9, 1.1, 4), (0.05, 0.04, 0.03, 0.02),
                      (0.6, 1.0, 0.7, 0.4))
        extra += 0.35 * _norm(table)
        damp = 1.2
    keys = _knock(n, sr, rng, crng, times, amps, bodies, 0.00006, damp, tick=0.6)
    mono = keys + extra
    mono *= _fade_out(n, sr, min(0.15, 0.1 * dur))
    return _stereo(mono, sr, crng, taps=4)


def _coins_jingle(ev, sr, rng, crng, p, seed):
    """Loose change moving in a hand or a pocket: coins knocking and sliding
    over each other, every contact a short brassy 'chink' quickly damped by
    the palm or the cloth (no coin ever rings free or bounces, as in
    `coin_drop`). Shaken in a cupped hand the coins land in clusters; in a
    pocket at a walk they jingle once a step, dull; tipped from hand to hand
    they pour, a cascade of a few dozen contacts; a fistful jingled is a
    fast, tight rattle.
    ref (pocket change, 3 CC0 clips only): bands 4k/8k/16k = -6/0/0 dB,
    centroid ~12 kHz (we stop at 12)."""
    n = _n(ev, sr)
    dur = n / sr
    t = np.arange(n) / sr
    kind = seed % 4
    bodies = _coin_modes(crng, int(crng.integers(5, 9)))
    end = max(0.1, dur - 0.2)
    extra = np.zeros(n)
    damp, tick = 1.0, 0.5
    if kind == 0:  # shaken in a cupped hand
        per = 1.0 / crng.uniform(4.0, 6.0)
        st = np.arange(0.0, end, per)
        st = st + np.r_[0.0, crng.uniform(-0.3, 0.3, len(st) - 1) * per]
        times, amps = _clusters(crng, st, (6, 13), 0.07, crng.uniform(0.6, 1.0, len(st)))
        damp = 0.8
    elif kind == 1:  # in a pocket at a walk
        per = 1.0 / crng.uniform(1.7, 2.1)
        st = np.arange(0.0, end, per)
        times, amps = _clusters(crng, st, (4, 9), 0.08, crng.uniform(0.6, 1.0, len(st)))
        cloth = _water_noise(rng, n, sr, 200.0, 2500.0) * sum(_bump(t, s, 0.03, 0.08) for s in st)
        extra += 0.08 * cloth / max(np.abs(cloth).max(), 1e-12)
        damp, tick = 0.55, 0.25
    elif kind == 2:  # tipped from one hand into the other
        m = int(crng.integers(18, 30))
        span = min(end, crng.uniform(0.3, 0.55))
        times = np.sort(np.r_[0.0, span * crng.beta(1.4, 1.6, m - 1)])
        amps = np.r_[0.8, crng.uniform(0.4, 1.0, m - 1)]
        st = times[-1] + np.cumsum(crng.uniform(0.03, 0.08, 4))
        st = st[st < end]
        times, amps = np.r_[times, st], np.r_[amps, crng.uniform(0.2, 0.5, len(st))]
        damp = 0.7
    else:  # a fistful jingled: fast and tight
        per = 1.0 / crng.uniform(7.0, 9.0)
        st = np.arange(0.0, end, per)
        st = st + np.r_[0.0, crng.uniform(-0.3, 0.3, len(st) - 1) * per]
        times, amps = _clusters(crng, st, (4, 8), 0.035, crng.uniform(0.5, 0.9, len(st)))
        damp = 0.6
    coins = _knock(n, sr, rng, crng, times, amps, bodies, 0.00009, damp, tick)
    # coins slide over each other between the knocks: a faint grit
    busy = _activity(_spikes(n, sr, times, amps), sr, 0.02)
    slide = _water_crackle(rng, crng, n, sr, 900.0 * busy / max(busy.max(), 1e-12), 4000.0, 11000.0, alpha=1.8)
    mono = coins + 0.12 * _norm(slide) + extra
    mono *= _fade_out(n, sr, min(0.12, 0.1 * dur))
    return _stereo(mono, sr, crng, taps=4)


# =============================================================================
# Match and lighter
# =============================================================================


def _scrape(n, sr, rng, crng, t, s, ln, a, lo=900.0):
    """A head dragged over a rough strip: dense friction crackle under a
    smooth stroke envelope."""
    env = _bursts(t, crng, s, ln, 40.0, 0.012, 0.5, rise=0.003)
    env = env / max(env.max(), 1e-12)
    grit = _rasp(rng, crng, n, sr, 5000.0 * env, lo, 11000.0, alpha=2.0, cap=5.0)
    rough = _water_noise(rng, n, sr, lo, 7000.0) * env
    return a * (_norm(grit) * env + 0.2 * rough + 0.15 * np.roll(_lead(n, sr, lo, 11000.0), int(s * sr)))


def _flame(n, sr, rng, crng, t, s, ln, a, lo=70.0, hi=700.0, pops=10.0):
    """A small flame: soft low turbulence, flickering, with now and then a
    tiny crackle; it fades out over its last ~0.15 s."""
    env = _gate(t, s, ln, 0.05, min(0.15, 0.4 * ln)) * (0.6 + 0.4 * _smooth(crng, n, sr, 7.0))
    roar = _water_noise(rng, n, sr, lo, hi) * env
    cr = _water_crackle(rng, crng, n, sr, pops * env, 1500.0, 9000.0, alpha=1.4, order=2) * env
    return a * (roar + 0.4 * _norm(cr))


def _match_strike(ev, sr, rng, crng, p, seed):
    """A safety match: the head dragged over the striker (a rough scrape,
    ~0.1 s), red phosphorus and chlorate catching (a flare, the 'fsst' of
    the head burning off in ~0.2 s, crackling), then the stick burning with
    a small, quiet flame. A failed strike is a scrape and a few sparks; a
    match shaken out ends in two swishes through the air.
    ref (match): bands 500/1k/2k/4k/8k/16k = -11/-4/-2/-4/-3/-5 dB,
    roll-off ~12 kHz, centroid ~3.6 kHz, decay to -20 dB ~37 ms,
    buzz 0.29 (up to 0.45)."""
    n = _n(ev, sr)
    dur = n / sr
    t = np.arange(n) / sr
    kind = seed % 4
    mono = np.zeros(n)
    s = 0.0
    big = kind == 3
    if kind == 1:  # a strike that fails: a scrape, a few sparks
        ln = crng.uniform(0.06, 0.1)
        mono += _scrape(n, sr, rng, crng, t, 0.0, ln, 0.8)
        sp = _spikes(n, sr, ln + crng.uniform(0.0, 0.03, 5), crng.uniform(0.3, 1.0, 5))
        mono += 0.3 * _norm(_water_band(_force(sp, sr, 0.0001), sr, 2000.0, 11000.0))
        s = min(ln + crng.uniform(0.35, 0.55), 0.4 * dur)
    ln = crng.uniform(0.12, 0.2) * (1.4 if big else 1.0)
    ln = min(ln, 0.2 * dur)
    mono += _scrape(n, sr, rng, crng, t, s, ln, 1.0, lo=700.0 if big else 900.0)
    f0 = s + ln * crng.uniform(0.6, 0.9)
    tau = crng.uniform(0.09, 0.14) * (1.6 if big else 1.0)
    fl = _bump(t, f0, 0.004, tau)
    flare = _water_noise(rng, n, sr, 900.0, 10000.0) * fl
    fizz = _rasp(rng, crng, n, sr, 2500.0 * fl, 1800.0, 11000.0, alpha=1.8, cap=6.0) * np.sqrt(fl)
    # the head spits as it burns off: sparse, sharp pops
    pops = _rasp(rng, crng, n, sr, 120.0 * np.sqrt(fl), 1200.0, 11000.0, alpha=1.5, cap=8.0)
    whump = _water_noise(rng, n, sr, 120.0, 900.0) * _bump(t, f0, 0.006, 0.04)
    mono += 0.25 * flare + 0.5 * _norm(fizz) + 0.5 * _norm(pops) + 0.1 * whump
    burn_end = dur - 0.05
    if kind == 2:  # held, then shaken out: two swishes and it is gone
        sw = min(f0 + crng.uniform(0.5, 0.8), dur - 0.45)
        burn_end = sw + 0.08
        for k in range(2):
            a = sw + k * crng.uniform(0.14, 0.2)
            e = np.sin(np.pi * np.clip((t - a) / 0.12, 0.0, 1.0)) ** 2
            mono += 0.12 * _water_noise(rng, n, sr, 200.0, 2500.0) * e
    mono += _flame(n, sr, rng, crng, t, f0 + 0.05, max(0.1, burn_end - f0 - 0.05), 0.08 if big else 0.05,
                   lo=150.0, hi=1500.0, pops=18.0)
    mono *= _fade_out(n, sr, min(0.15, 0.1 * dur))
    return _stereo(mono, sr, crng)


def _lighter_flick(ev, sr, rng, crng, p, seed):
    """A lighter: the thumb spins the knurled steel wheel over the flint (a
    quick grating ratchet and a spray of sparks, ~40 ms), the lever opens
    the gas (a click and a steady jet hiss), the gas catches with a soft low
    'pff', a small flame burns while the lever is held, and letting go cuts
    the hiss and clicks. A Zippo has no jet: a brassy lid flipped open, a
    heavier wheel, a wick that catches, the lid snapped shut. A piezo jet
    lighter snaps (the piezo hammer) and roars a narrow blue jet.
    ref (lighter): bands 1k/2k/4k/8k/16k = -17/-13/-3/-1/-7 dB, roll-off
    ~12 kHz, centroid ~3.2 kHz (a strong low band from the flame and
    handling), decay to -20 dB ~20 ms, buzz 0.05."""
    n = _n(ev, sr)
    dur = n / sr
    t = np.arange(n) / sr
    kind = seed % 4
    mono = np.zeros(n)

    def wheel(s, ln, a, heavy=1.0):
        rr = np.full(max(8, int(ln * sr)), crng.uniform(1100.0, 1600.0) / heavy)
        tt = _rate_times(rr * (0.7 + 0.6 * np.linspace(1, 0, len(rr))), sr, int(s * sr), crng, 0.45)
        aa = crng.uniform(0.4, 1.0, len(tt))
        aa[0] = 1.0
        e = _force(_spikes(n, sr, tt, aa * crng.choice((-1.0, 1.0), len(tt))), sr, 0.00012 * heavy)
        rat = _ring(e, sr, np.array((2100.0, 3600.0, 5800.0)) / heavy * crng.uniform(0.95, 1.05, 3),
                    (0.008, 0.006, 0.005), (0.5, 1.0, 0.7))
        g = _gate(t, s, ln + 0.03, 0.001, 0.02)
        sparks = _water_crackle(rng, crng, n, sr, 3000.0 * g, 3500.0, 11500.0, alpha=1.4, order=2) * g
        thumb = _water_noise(rng, n, sr, 35.0, 220.0, order=1) * _bump(t, s, 0.003, 0.03)  # the thumb on the wheel
        return a * (_norm(rat) + 0.5 * _norm(sparks) + 0.25 * _norm(_water_band(e, sr, 1500.0, 9000.0)) + 1.0 * thumb)

    def click(s, a, fr, t60=0.012, contact=0.00018):
        e = _force(_spikes(n, sr, (s,), (1.0,)), sr, contact)
        return a * _norm(_ring(e, sr, np.asarray(fr) * crng.uniform(0.95, 1.05, len(fr)), (t60,) * len(fr),
                               (1.0, 0.7, 0.5)[: len(fr)]))

    def gas(s, ln, a, lo=2500.0, hi=11000.0):
        e = _gate(t, s, ln, 0.006, 0.008) * (0.85 + 0.15 * _smooth(crng, n, sr, 9.0))
        return a * _water_noise(rng, n, sr, lo, hi) * e

    def puff(s, a, tau=0.03):
        return a * _water_noise(rng, n, sr, 40.0, 500.0) * _bump(t, s, 0.004, tau)

    hold = crng.uniform(0.35, 0.75)
    if kind == 0 or kind == 2:  # disposable
        s = 0.0
        if kind == 2:  # two sparks that do not catch
            for _ in range(2):
                mono += wheel(s, crng.uniform(0.03, 0.05), 0.9)
                s += crng.uniform(0.25, 0.4)
        w = crng.uniform(0.03, 0.05)
        mono += wheel(s, w, 1.0)
        g0 = s + w * 0.5
        hold = min(hold, dur - g0 - 0.2)
        mono += click(g0, 0.35, (1900.0, 3200.0, 4700.0)) + gas(g0, hold, 0.035)
        mono += puff(g0 + 0.015, 0.5)
        mono += _flame(n, sr, rng, crng, t, g0 + 0.02, hold, 0.14, lo=40.0, hi=300.0, pops=4.0)
        mono += click(g0 + hold, 0.3, (1700.0, 2900.0, 4300.0))
    elif kind == 1:  # Zippo
        lid = (2600.0, 4300.0, 6800.0)
        mono += click(0.0, 0.8, lid, t60=0.03, contact=0.0001) + 0.4 * click(0.0, 1.0, (700.0, 1500.0), 0.02)
        s = crng.uniform(0.25, 0.4)
        mono += wheel(s, crng.uniform(0.05, 0.08), 1.0, heavy=1.35)
        mono += puff(s + 0.04, 0.6, 0.05)
        close = min(s + 0.06 + hold, dur - 0.25)
        mono += _flame(n, sr, rng, crng, t, s + 0.05, max(0.1, close - s - 0.1), 0.18, lo=40.0, hi=400.0, pops=8.0)
        mono += click(close, 0.9, (1100.0, 2400.0, 3900.0), t60=0.03, contact=0.00025)
        mono += 0.4 * click(close + 0.004, 1.0, lid, t60=0.025, contact=0.0001)
    else:  # piezo jet lighter: snap, roar of a narrow jet
        mono += click(0.0, 1.0, (2800.0, 4500.0, 7200.0), t60=0.006, contact=0.00006)
        hold = min(hold, dur - 0.25)
        mono += gas(0.002, hold, 0.08, 1500.0, 11000.0) + puff(0.01, 0.4, 0.02)
        mono += _flame(n, sr, rng, crng, t, 0.01, hold, 0.15, lo=40.0, hi=400.0, pops=2.0)
        mono += click(hold, 0.5, (1500.0, 2700.0, 4100.0))
    mono *= _fade_out(n, sr, min(0.1, 0.1 * dur))
    return _stereo(mono, sr, crng)


FNS = {
    "zipper": _zipper,
    "velcro_rip": _velcro_rip,
    "keys_jingle": _keys_jingle,
    "paper_tear": _paper_tear,
    "match_strike": _match_strike,
    "lighter_flick": _lighter_flick,
    "coins_jingle": _coins_jingle,
}

assert set(FNS) == set(ROLES) == set(VARIANTS) == set(PARAMS)
