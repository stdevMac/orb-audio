"""Kitchen sounds: frying, cutlery,
chopping, a microwave, a cup set down, a cupboard shut, a
bottle of fizzy drink opened.

Built like the v0.3 library in `natural.py` and rendered through the same
`foley.render_foley` path (high-pass, smooth low-pass, peak normalisation, a
small room reverb, fades to exactly zero, constant-power pan). Every model is
a physical description of the source: struck objects are force pulses into
banks of damped modes (contact time sets the hardness, the modes and their
decay set the material), boiling, frying and fizz are populations of bubbles
and micro-explosions drawn as Poisson processes, motors are lines at the mains
harmonics. No samples, no voices.

The numbers (bands, decay, rates, beep pitch) were measured on small CC0 sets
from the FSD50K eval split (Frying, Boiling, Cutlery, Dishes, Microwave oven,
Cupboard, plus a few tagged chopping, fridge, soda-bottle and cup-down clips):
octave-band balance of the active frames, 95 % roll-off, onset rate, the
per-onset decay to -20 dB and the modal peaks right after each onset. The
values are quoted next to the code that uses them ("ref:").

The seed picks a documented variant (`VARIANTS`) and seeds the noise. Every
model is deterministic.
"""

from __future__ import annotations

import numpy as np

from .dsp import TAU
from .foley import _attack, _burst, _fade_out, _fftconv, _modes_ir, _norm, _pulse, _smooth
from .natural import (
    _decorrelate,
    _fast_attack,
    _n,
    _water_band,
    _water_bubbles,
    _water_crackle,
    _water_noise,
    _water_times,
)

ROLES = (
    "frying_sizzle",
    "cutlery_clink",
    "chopping",
    "microwave_beep",
    "cup_set_down",
    "cabinet_close",
    "bottle_open_fizz",
)

VARIANTS = {
    "frying_sizzle": "seed % 4 = 0 steady sizzle in a frying pan, 1 food dropped into hot oil, "
                     "2 stir-fry (tossed, surging), 3 deep fryer bubbling",
    "cutlery_clink": "seed % 4 = 0 knife and fork on a plate (eating), 1 spoon stirring in a mug, "
                     "2 cutlery dropped into a drawer tray, 3 knife and fork laid down on a plate",
    "chopping": "seed % 4 = 0 fast chopping of vegetables, 1 slicing carrots, 2 mincing herbs (rocking knife), "
                "3 cleaver on a thick block",
    "microwave_beep": "seed % 4 = 0 done: three beeps, 1 keypad beeps then it starts humming, "
                      "2 running, stops, then beeps, 3 old dial microwave: hum, stop, ding",
    "cup_set_down": "seed % 4 = 0 ceramic mug on a wooden table, 1 cup onto a saucer, "
                    "2 full heavy mug (slosh), 3 mug on a stone worktop",
    "cabinet_close": "seed % 4 = 0 wooden cupboard door shut, 1 soft-close door, "
                     "2 cupboard shut with glasses rattling inside, 3 drawer slid shut",
    "bottle_open_fizz": "seed % 4 = 0 plastic soda bottle twisted open, 1 glass bottle with an opener (cap bounces), "
                        "2 sparkling water opened slowly, 3 twist-off glass bottle",
}

PARAMS: dict[str, dict[str, float]] = {
    "frying_sizzle": dict(width=0.5, reverb=0.06, reverb_decay=0.4),
    "cutlery_clink": dict(width=0.3, reverb=0.1, reverb_decay=0.45),
    "chopping": dict(width=0.2, reverb=0.08, reverb_decay=0.4),
    "microwave_beep": dict(width=0.15, reverb=0.08, reverb_decay=0.4),
    "cup_set_down": dict(width=0.15, reverb=0.08, reverb_decay=0.4),
    "cabinet_close": dict(width=0.25, reverb=0.12, reverb_decay=0.5),
    "bottle_open_fizz": dict(width=0.2, reverb=0.06, reverb_decay=0.35),
}

# A microwave beep and its hum, ringing cutlery, a mug on its saucer and glasses
# chinking in a cupboard are lines by nature, so the "no whistle line" checks
# do not apply to them.
TONAL = ("microwave_beep", "cutlery_clink", "cup_set_down", "cabinet_close")


# -- helpers -----------------------------------------------------------------


def _train(n, sr, times, amps, contact):
    """A train of half-sine force pulses (each `contact` s, or one per hit if
    `contact` is a sequence) at `times` (s) with `amps`."""
    exc = np.zeros(n)
    cs = np.broadcast_to(np.asarray(contact, dtype=float), np.shape(times))
    for tm, a, c in zip(times, amps, cs):
        at = int(tm * sr)
        if 0 <= at < n:
            exc += a * _pulse(n, at, max(2, int(c * sr)))
    return exc


def _object(exc, sr, freqs, t60s, gains):
    """An object struck by the force `exc`: the force through its modes."""
    n = len(exc)
    return _fftconv(exc, _modes_ir(freqs, t60s, gains, sr, n), n)


def _contact_noise(rng, n, sr, times, amps, length, lo, hi):
    """The rough part of each contact: a short noise burst per hit."""
    out = np.zeros(n)
    for tm, a in zip(times, amps):
        at = int(tm * sr)
        if 0 <= at < n:
            out += a * _burst(rng, n, at, int(6 * length * sr) + 2, length, sr, rise=0.0002)
    return _water_band(out, sr, lo, hi, order=2)


def _settle(t0, a0, length, r0, rmax, crng):
    """Contacts of an object rocking to rest (a lid, a bowl): the rate climbs
    like Euler's disk, the force fades. Returns (times, amps)."""
    times, amps = [], []
    t, rate = 0.0, r0
    while t < length:
        times.append(t0 + t)
        u = t / length
        amps.append(a0 * (1.0 - 0.8 * u) * crng.uniform(0.6, 1.0))
        rate = min(rmax, r0 * (length / max(length - t, 1e-3)) ** 0.7)
        t += 1.0 / rate * crng.uniform(0.85, 1.15)
    return np.array(times), np.array(amps)


def _bounce_times(t0, gap, ratio, count, crng):
    t, out = t0, []
    for _ in range(count):
        out.append(t)
        t += gap * crng.uniform(0.85, 1.15)
        gap *= ratio
        if gap < 0.003:
            break
    return np.array(out)


def _steel(f1, crng, n_modes=5):
    """Modes of a piece of cutlery (a free-free bar: 1, 2.76, 5.40, 8.93 ...),
    each a little off ideal, as a tine or a blade is not a perfect bar."""
    r = np.array((1.0, 2.756, 5.404, 8.933, 13.34))[:n_modes]
    return f1 * r * crng.uniform(0.97, 1.03, n_modes)


def _ceramic(f1, crng, n_modes=7):
    """Modes of a ceramic plate or cup (a thin shell: (2,0), (3,0), (4,0) ...
    rise faster than the harmonics)."""
    r = np.array((1.0, 1.72, 2.36, 3.1, 3.9, 4.75, 5.8, 6.9, 8.1))[:n_modes]
    return f1 * r * crng.uniform(0.97, 1.03, n_modes)


def _stereo(mono, sr, crng, taps=4):
    return mono, _decorrelate(mono, sr, crng, taps=taps)


# =============================================================================
# Frying
# =============================================================================


def _frying_sizzle(ev, sr, rng, crng, p, seed):
    """Hot oil around wet food. Each droplet of water that touches the oil
    flashes to steam: a micro-explosion, a click of a fraction of a
    millisecond. Thousands a second make the sizzle (a crackle, not a hiss:
    its grains have heavy-tailed sizes); a few big ones spit (louder pops
    with a short bubble ring); the oil bubbles round the food. Food dropped
    in boils its surface water off at once: a surge that settles. A stir-fry
    is tossed and surges each time; a deep fryer is mostly bubbling oil.
    ref (Frying): bands 500/1k/2k/4k/8k/16k = -19/-12/-7/-2.5/0/-7 dB,
    95 % roll-off ~12 kHz, centroid ~5.5 kHz, level spread ~3 dB."""
    n = _n(ev, sr)
    dur = n / sr
    t = np.arange(n) / sr
    kind = seed % 4
    wob = _smooth(crng, n, sr, crng.uniform(1.0, 2.5))
    if kind == 1:  # food dropped in: a surge that settles to a steady sizzle
        aft = t
        env = 0.45 + 0.55 * np.exp(-aft / crng.uniform(0.6, 1.1)) + 0.08 * wob
        env = env * _attack(n, sr, 0.0, 0.0005)
    elif kind == 2:  # stir-fry: tossed every ~second
        env = 0.5 + 0.1 * wob
        tm = crng.uniform(0.05, 0.3)
        while tm < dur - 0.3:
            a = np.maximum(t - tm, 0.0)
            env = env + crng.uniform(0.4, 0.8) * _attack(n, sr, tm, 0.04) * np.exp(-a / crng.uniform(0.2, 0.35))
            tm += crng.uniform(0.7, 1.3)
        env = env * _attack(n, sr, 0.0, 0.0005)
    else:
        env = (0.8 + 0.2 * wob) * _attack(n, sr, 0.0, 0.0005)
    env = _fast_attack(env, sr)
    deep = kind == 3

    def chan():
        # the sizzle: a dense crackle of tiny bursts
        rate = (5000.0 if not deep else 1800.0) * env
        siz = _water_crackle(rng, crng, n, sr, rate, 3200.0, 11000.0, alpha=2.6, order=2)
        # bigger spits, a few dozen a second
        spit = _water_crackle(rng, crng, n, sr, 35.0 * env, 2200.0, 10000.0, alpha=1.1, order=2)
        return _norm(siz) * env, _norm(spit)

    sl, spl = chan()
    sr_, spr = chan()
    # spatter pops: a burst of steam and a little bubble ring, shared
    tt = _water_times(crng, (6.0 if not deep else 2.0) * env, sr)
    pops = _water_bubbles(n, sr, tt, crng.uniform(2500.0, 5000.0, len(tt)), crng.uniform(0.3, 1.0, len(tt)),
                          damp=3.0, rise=0.2)
    # oil bubbling round the food (strong in a deep fryer)
    bt = _water_times(crng, (60.0 if not deep else 320.0) * env, sr)
    r = crng.uniform(0.8, 3.0, len(bt))
    bub = _water_bubbles(n, sr, bt, 3260.0 / r, r**0.6 * crng.uniform(0.3, 1.0, len(bt)), damp=4.0, rise=0.1)
    low = _water_noise(rng, n, sr, 150.0, 900.0) * env
    g_bub = 0.05 if not deep else 0.3
    common = 0.2 * _norm(pops) + g_bub * _norm(bub) + 0.01 * low
    if kind == 1:  # the food lands in the oil: a wet slap, then the surge
        slap = _water_band(_burst(rng, n, 0, int(0.03 * sr), 0.006, sr, rise=0.0003), sr, 300.0, 6000.0, order=2)
        common = common + 0.4 * _norm(slap)
    left = sl + 2.5 * spl + common
    right = sr_ + 2.5 * spr + common
    fo = _fade_out(n, sr, min(0.3, 0.15 * dur))
    return left * fo, right * fo


# =============================================================================
# Cutlery
# =============================================================================


def _cutlery_clink(ev, sr, rng, crng, p, seed):
    """Steel on china. A knife or fork is a free-free bar (modes 1 : 2.76 :
    5.40 : 8.93), held in a hand so it rings only briefly; the plate's own
    modes ring under it, damped by the table. The contact is hard and short
    (~0.1 ms), so most of the energy sits high. Eating is a loose run of
    clinks and short scrapes (the knife sawing on the glaze); a spoon
    stirring a mug ticks the wall once or twice a turn; a handful dropped
    into a drawer tray is a fast jangle of steel on steel that rings on.
    ref (Cutlery): bands 1k/2k/4k/8k/16k = -15/-12/-5/-2/-6 dB, roll-off
    ~12.7 kHz, decay to -20 dB ~50 ms, ~9 onsets/s."""
    n = _n(ev, sr)
    dur = n / sr
    t = np.arange(n) / sr
    kind = seed % 4
    plate = _ceramic(crng.uniform(1100.0, 1700.0), crng)
    plate_t = np.array((0.12, 0.1, 0.08, 0.07, 0.06, 0.05, 0.04)) * crng.uniform(0.6, 1.0)
    plate_g = np.array((0.3, 0.4, 0.6, 0.8, 0.8, 0.7, 0.6))
    pieces = [_steel(crng.uniform(f0 * 0.9, f0 * 1.1), crng, 4) for f0 in (2900.0, 3300.0, 2600.0)]
    mono = np.zeros(n)
    scrape = np.zeros(n)
    if kind == 0:
        times, amps, who = [0.0], [1.0], [0]
        tm = 0.0
        while True:
            tm += crng.choice((crng.uniform(0.04, 0.12), crng.uniform(0.25, 0.8)), p=(0.3, 0.7))
            if tm > dur - 0.35:
                break
            times.append(tm)
            amps.append(crng.uniform(0.3, 1.0))
            who.append(int(crng.integers(0, 2)))
        # knife sawing: friction bursts between some clinks
        for _ in range(int(crng.integers(1, 4))):
            s = crng.uniform(0.2, max(0.25, dur - 0.6))
            ln = crng.uniform(0.12, 0.3)
            strokes = int(crng.integers(2, 4))
            for k in range(strokes):
                a = s + k * ln / strokes
                e = np.sin(np.pi * np.clip((t - a) / (ln / strokes), 0, 1)) ** 2
                scrape += e * crng.uniform(0.5, 1.0)
        scrape = _water_band(rng.standard_normal(n), sr, 2500.0, 9000.0, order=2) * scrape
        scrape += 0.4 * _water_crackle(rng, crng, n, sr, 900.0 * (scrape != 0) + 0.1, 2500.0, 10000.0, alpha=1.5)
        holds = (0.03, 0.06)
    elif kind == 1:  # spoon in a mug
        plate = _ceramic(crng.uniform(1300.0, 2000.0), crng, 5)
        plate_t = np.array((0.35, 0.25, 0.18, 0.12, 0.09)) * crng.uniform(0.6, 1.0)
        plate_g = np.array((1.0, 0.8, 0.6, 0.4, 0.3))
        rev = crng.uniform(2.2, 3.4)
        times, amps, who = [], [], []
        tm = 0.0
        while tm < dur - 0.3:
            times.append(tm)
            amps.append(crng.uniform(0.4, 1.0))
            who.append(2)
            if crng.random() < 0.4:
                times.append(tm + crng.uniform(0.08, 0.15) / rev * 3)
                amps.append(crng.uniform(0.2, 0.5))
                who.append(2)
            tm += 1.0 / rev * crng.uniform(0.9, 1.1)
        stop = times[-1] + crng.uniform(0.25, 0.4)
        if stop < dur - 0.2:  # the spoon tapped twice on the rim and laid down
            times += [stop, stop + crng.uniform(0.15, 0.22)]
            amps += [1.0, 0.8]
            who += [2, 2]
        swirl = _water_noise(rng, n, sr, 200.0, 1500.0) * (0.5 + 0.5 * np.sin(TAU * rev * t) ** 2)
        mono += 0.03 * swirl * (t < (times[-3] if len(times) > 3 else dur))
        holds = (0.04, 0.08)
    elif kind == 2:  # a handful dropped into a drawer tray
        k = int(crng.integers(14, 30))
        span = crng.uniform(0.25, 0.5)
        times = list(np.sort(np.r_[0.0, span * crng.beta(1.2, 2.5, k - 1)]))
        amps = list(np.r_[1.0, crng.pareto(1.8, k - 1) * 0.3 + 0.2])
        who = list(crng.integers(0, 3, k))
        plate = np.array((900.0, 1600.0, 2700.0)) * crng.uniform(0.9, 1.1, 3)  # a plastic or wooden tray
        plate_t = np.array((0.03, 0.02, 0.015))
        plate_g = np.array((0.4, 0.3, 0.2))
        holds = (0.35, 0.5)  # loose pieces ring on
    else:  # knife and fork laid down: each touches down, bounces once or twice
        times, amps, who = [], [], []
        for j, t0 in enumerate((0.0, crng.uniform(0.25, 0.6))):
            bt = _bounce_times(t0, crng.uniform(0.012, 0.03), 0.6, int(crng.integers(2, 4)), crng)
            times += list(bt)
            amps += list(crng.uniform(0.7, 1.0) * 0.5 ** np.arange(len(bt)))
            who += [j] * len(bt)
        holds = (0.06, 0.12)
    times, amps, who = np.array(times), np.array(amps), np.array(who)
    steel = np.zeros(n)
    for j, modes in enumerate(pieces):
        sel = who == j
        if not sel.any():
            continue
        exc = _train(n, sr, times[sel], amps[sel], 0.0001)
        t60 = crng.uniform(*holds) * np.array((1.0, 0.8, 0.6, 0.45))
        steel += _object(exc, sr, modes, t60, (0.4, 1.0, 0.6, 0.3))
    china = _object(_train(n, sr, times, amps, 0.00012), sr, plate, plate_t, plate_g)
    tick = _contact_noise(rng, n, sr, times, amps, 0.0002, 4000.0, 12000.0)
    mono += _norm(steel) + 0.4 * _norm(china) + 0.7 * _norm(tick)
    if np.any(scrape):
        mono += 0.25 * _norm(scrape)
    mono *= _fade_out(n, sr, min(0.2, 0.1 * dur))
    return _stereo(mono, sr, crng)


# =============================================================================
# Chopping
# =============================================================================


def _chopping(ev, sr, rng, crng, p, seed):
    """A knife through food onto a wooden board. Each stroke: the edge
    breaks the food (a crisp crunch: micro-fractures over 5-25 ms, louder
    and longer in a carrot than in herbs), then the blade meets the board (a
    short wooden knock: the board's modes at ~0.3-1.5 kHz die in tens of ms,
    the worktop under it adds a low thump) and the steel blade ticks. Fast
    chopping is 4-6 strokes a second, a rocking knife on herbs 7-9 soft
    ones, a cleaver a few heavy ones.
    ref (chopping, 4 clips): bands 250/500/1k/2k/4k/8k = -16/-16/0/-4/-7/-27 dB,
    roll-off ~3.1 kHz, centroid ~1.5 kHz, decay to -20 dB ~60 ms."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    rate, crunch, heavy, soft = ((crng.uniform(4.0, 6.0), 0.6, 0.0, 0.0), (crng.uniform(1.8, 2.8), 1.0, 0.0, 0.0),
                                 (crng.uniform(7.0, 9.0), 0.25, 0.0, 0.6), (crng.uniform(0.9, 1.4), 0.4, 1.0, 0.0))[kind]
    times = []
    tm = 0.0
    while tm < dur - 0.25:
        times.append(tm)
        tm += 1.0 / rate * crng.uniform(0.85, 1.15)
        if kind == 0 and crng.random() < 0.1:
            tm += crng.uniform(0.2, 0.4)  # a pause to push the pile aside
    times = np.array(times)
    amps = crng.uniform(0.6, 1.0, len(times)) * (1.0 - 0.5 * soft * crng.random(len(times)))
    amps[0] = 1.0
    # the crunch ends where the blade lands: it starts a little before, but the
    # clip must start on the event, so the first one is short
    lead = np.where(np.arange(len(times)) == 0, 0.0, crng.uniform(0.006, 0.02, len(times)) * (crunch > 0.3))
    board_f = crng.uniform(950.0, 1300.0) * np.array((1.0, 1.55, 2.2, 3.3)) * (0.7 if heavy else 1.0)
    board_t = np.array((0.14, 0.11, 0.08, 0.055)) * (1.3 if heavy else 1.0)
    contact = 0.0008 if not heavy else 0.0015
    board = _object(_train(n, sr, times, amps, contact * 0.6), sr, board_f * crng.uniform(0.97, 1.03, 4), board_t, (1.0, 1.0, 0.9, 0.7))
    worktop = _object(_train(n, sr, times, amps, 0.003), sr, np.array((95.0, 170.0)) * crng.uniform(0.9, 1.1, 2),
                      (0.06, 0.04), (1.0, 0.5))
    blade = _object(_train(n, sr, times, amps, 0.00015), sr, _steel(crng.uniform(2600.0, 3600.0), crng, 3),
                    (0.02, 0.015, 0.01), (0.6, 1.0, 0.6))
    knock = _contact_noise(rng, n, sr, times, amps, 0.0004, 1500.0, 7000.0)
    # crunch: dense micro-fractures in the food before each landing
    cr = np.zeros(n)
    for tc, a, ld in zip(times, amps, lead):
        if crunch <= 0:
            break
        a0 = int(max(0.0, tc - ld) * sr)
        ln = max(int(0.004 * sr), int((ld + crng.uniform(0.004, 0.012)) * sr))
        k = int(crng.integers(15, 40) * crunch) + 3
        gt = a0 + np.sort(crng.integers(0, ln, k))
        cr[gt[gt < n]] += a * crunch * (crng.pareto(1.8, int((gt < n).sum())) + 0.5) * rng.choice((-1.0, 1.0), int((gt < n).sum()))
    cr = _water_band(cr, sr, 900.0, 6000.0, order=2)
    mono = _norm(board) + 0.8 * _norm(knock) + (0.12 + 0.3 * heavy) * _norm(worktop) + 0.3 * _norm(blade)
    if np.any(cr):
        mono += 0.4 * crunch * _norm(cr)
    mono *= _fade_out(n, sr, min(0.2, 0.1 * dur))
    return _stereo(mono, sr, crng)


# =============================================================================
# Appliances
# =============================================================================


def _beeps(n, sr, starts, lens, f0, crng):
    """A piezo buzzer: a square wave at f0 (odd harmonics) through the disc's
    resonance, switched on and off with 2 ms edges."""
    t = np.arange(n) / sr
    gate = np.zeros(n)
    r = max(2, int(0.002 * sr))
    for s, ln in zip(starts, lens):
        a, b = int(s * sr), min(n, int((s + ln) * sr))
        if b - a < 2 * r or a >= n:
            continue
        g = np.ones(b - a)
        g[:r] = 0.5 - 0.5 * np.cos(np.pi * (np.arange(r) + 0.5) / r)
        g[-r:] = g[:r][::-1]
        gate[a:b] = np.maximum(gate[a:b], g)
    ph = TAU * f0 * t
    sq = np.sin(ph) + 0.12 * np.sin(3 * ph) + 0.05 * np.sin(5 * ph) * (5 * f0 < 11000.0)
    return _water_band(sq * gate, sr, 0.5 * f0, None, order=2)


def _hum(n, sr, crng, rng, mains, fan=True):
    """A transformer hum (twice the mains: 100/120 Hz and its harmonics, the
    magnetron's buzz) and the cooling fan."""
    t = np.arange(n) / sr
    f = 2 * mains * (1.0 + 0.002 * (_smooth(crng, n, sr, 1.0) - 0.5))
    ph = TAU * np.cumsum(f) / sr
    amps = (1.0, 0.7, 0.45, 0.35, 0.25, 0.15, 0.1, 0.06)
    buzz = sum(a * np.sin((k + 1) * ph + crng.uniform(0, TAU)) for k, a in enumerate(amps))
    out = 0.6 * buzz / 3.0
    if fan:
        out = out + 0.7 * _water_noise(rng, n, sr, 150.0, 3000.0) + 0.15 * np.sin(TAU * crng.uniform(40, 60) * t)
    return out


def _microwave_beep(ev, sr, rng, crng, p, seed):
    """A microwave oven. Its beeper is a piezo disc driven by a square wave
    near 2 kHz (ref (Microwave oven): the clips' strongest octave is 2 kHz,
    peaks at ~1.93 and 3.87 kHz), in beeps of 0.1-0.5 s. While it cooks it
    hums: the high-voltage transformer at twice the mains frequency with
    harmonics, the fan, the turntable; it stops with the relay's clack. A
    keypad press is a membrane click and a short beep. An old dial microwave
    ends with a bell: a small hammer on a steel dome."""
    n = _n(ev, sr)
    dur = n / sr
    t = np.arange(n) / sr
    kind = seed % 4
    f0 = crng.choice((1950.0, 2000.0, 2048.0, 2400.0, 2730.0)) * crng.uniform(0.995, 1.005)
    mains = 50.0 if crng.random() < 0.5 else 60.0
    beep_len = crng.uniform(0.18, 0.45)
    gap = crng.uniform(0.2, 0.4)
    mono = np.zeros(n)
    hum = np.zeros(n)

    def relay(at, g=1.0):
        exc = _train(n, sr, (at, at + crng.uniform(0.004, 0.01)), (1.0, 0.4), 0.0006)
        return g * _norm(_object(exc, sr, np.array((260.0, 900.0, 2100.0)) * crng.uniform(0.9, 1.1, 3), (0.04, 0.025, 0.015), (1.0, 0.7, 0.4)))

    if kind == 0:
        nb = int(crng.choice((3, 3, 4, 5)))
        starts = np.arange(nb) * (beep_len + gap)
        mono += _beeps(n, sr, starts[starts < dur - 0.2], [beep_len] * nb, f0, crng)
        mono = _norm(mono)
    elif kind == 1:  # keypad, then it starts
        presses = int(crng.integers(2, 5))
        starts = np.cumsum(np.r_[0.0, crng.uniform(0.25, 0.45, presses - 1)])
        lens = [crng.uniform(0.06, 0.1)] * presses
        mono += _norm(_beeps(n, sr, starts, lens, f0, crng))
        click = _object(_train(n, sr, starts, np.ones(presses), 0.0005), sr, np.array((1200.0, 2600.0, 4100.0)), (0.01, 0.008, 0.005), (1, 0.6, 0.3))
        mono += 0.25 * _norm(click)
        t_on = starts[-1] + crng.uniform(0.15, 0.3)
        if t_on < dur - 0.3:
            mono += 0.25 * relay(t_on)
            hum = _hum(n, sr, crng, rng, mains) * _attack(n, sr, t_on + 0.02, 0.15)
            mono += 0.6 * _norm(hum)
    elif kind == 2:  # running, stops, beeps
        t_off = crng.uniform(0.6, 1.0)
        on = 1.0 - _attack(n, sr, t_off, 0.04)
        hum = _hum(n, sr, crng, rng, mains) * on * _attack(n, sr, 0.0, 0.0005)
        mono += 0.8 * _norm(hum) + 0.3 * relay(t_off)
        nb = 3
        starts = t_off + crng.uniform(0.1, 0.25) + np.arange(nb) * (beep_len + gap)
        mono += _beeps(n, sr, starts[starts < dur - 0.2], [beep_len] * nb, f0, crng) / 1.5
    else:  # dial timer: hum, the timer's clockwork, then the bell
        t_off = crng.uniform(0.7, 1.2)
        on = 1.0 - _attack(n, sr, t_off, 0.03)
        hum = _hum(n, sr, crng, rng, mains) * on * _attack(n, sr, 0.0, 0.0005)
        tick_t = np.arange(0.0, t_off, 1.0 / crng.uniform(6.0, 9.0))
        ticks = _object(_train(n, sr, tick_t, np.full(len(tick_t), 0.3), 0.0003), sr, np.array((2400.0, 4300.0)), (0.008, 0.005), (1.0, 0.5))
        exc = _train(n, sr, (t_off + 0.01,), (1.0,), 0.0002)
        fb = crng.uniform(2300.0, 3300.0)
        bell = _object(exc, sr, fb * np.array((1.0, 2.43, 2.98, 4.2, 5.4)) * crng.uniform(0.99, 1.01, 5),
                       np.array((1.4, 0.9, 0.8, 0.5, 0.35)) * crng.uniform(0.7, 1.1), (1.0, 0.5, 0.6, 0.3, 0.2))
        mono += 0.8 * _norm(hum) + 0.06 * _norm(ticks) + 0.3 * relay(t_off) + 0.9 * _norm(bell)
    mono = _fast_attack(np.ones(n), sr) * mono
    mono *= _fade_out(n, sr, min(0.15, 0.08 * dur))
    return _stereo(mono, sr, crng, taps=3)


def _hann_like(t, t0, length):
    """A raised-cosine bump from t0 over `length` s (0 elsewhere)."""
    u = np.clip((t - t0) / max(length, 1e-4), 0.0, 1.0)
    return np.where((t >= t0) & (t <= t0 + length), np.sin(np.pi * u) ** 2, 0.0)


# =============================================================================
# Cup, cupboard, bottle
# =============================================================================


def _cup_set_down(ev, sr, rng, crng, p, seed):
    """A mug's unglazed foot ring meets the table. The contact is short but
    not hard (~0.3-0.6 ms on wood), so the table answers with a low knock
    (its top's modes, 100-400 Hz) and the mug's wall rings briefly (a thin
    ceramic shell, 1-2.5 kHz, damped by the hand and the drink). The foot
    rarely lands flat: one side touches, the mug rocks and the other side
    lands a few ms later. On a saucer it is china on china: brighter, with a
    little rattle; a full mug is duller and the drink slops; on stone the
    contact is harder and the worktop does not boom.
    ref (cup down, 3 clips): bands 125/250/500/1k/2k/4k = -2/-8/-2.6/-1.3/-11/-12 dB,
    centroid ~600 Hz, decay to -20 dB ~50 ms."""
    n = _n(ev, sr)
    kind = seed % 4
    t = np.arange(n) / sr
    f_mug = crng.uniform(750.0, 1200.0) * (0.8 if kind == 2 else 1.0)
    ring = crng.uniform(0.06, 0.14) * (0.5 if kind == 2 else 1.0) * (1.6 if kind in (1, 3) else 1.0)
    count = int(crng.integers(2, 4))
    bt = _bounce_times(0.0, crng.uniform(0.004, 0.015), crng.uniform(0.4, 0.7), count, crng)
    am = crng.uniform(0.25, 0.6) ** np.arange(len(bt))
    contact = (0.0005, 0.00018, 0.0007, 0.00022)[kind] * crng.uniform(0.8, 1.2)
    exc = _train(n, sr, bt, am, contact)
    mug = _object(exc, sr, _ceramic(f_mug, crng, 5), ring * np.array((1.0, 0.7, 0.5, 0.35, 0.25)), (1.0, 0.6, 0.35, 0.2, 0.1))
    if kind == 1:  # the saucer
        sau = _object(exc, sr, _ceramic(crng.uniform(1600.0, 2600.0), crng, 5), np.array((0.2, 0.15, 0.1, 0.08, 0.06)), (0.8, 1.0, 0.7, 0.5, 0.3))
        rt, ra = _settle(bt[-1] + 0.02, 0.15, crng.uniform(0.06, 0.12), 40.0, 120.0, crng)
        rattle = _object(_train(n, sr, rt, ra, 0.00015), sr, _ceramic(crng.uniform(1600.0, 2600.0), crng, 3), (0.05, 0.04, 0.03), (1, 0.7, 0.4))
        table = 0.25 * _norm(_object(_train(n, sr, bt, am, 0.002), sr, np.array((180.0, 380.0)), (0.04, 0.03), (1.0, 0.5)))
        mono = _norm(mug) + 0.8 * _norm(sau) + 0.25 * _norm(rattle) + table
    else:
        wood = kind != 3
        tf = (np.array((120.0, 260.0, 480.0, 820.0)) if wood else np.array((350.0, 700.0, 1100.0, 1700.0))) * crng.uniform(0.9, 1.1, 4)
        tt60 = np.array((0.07, 0.05, 0.04, 0.03)) * (1.0 if wood else 0.5)
        table = _object(_train(n, sr, bt, am, contact * (2.0 if wood else 1.5)), sr, tf, tt60, (1.3, 1.0, 1.0, 0.6))
        knock = _contact_noise(rng, n, sr, bt, am, 0.0004, 400.0, 6000.0 if kind == 3 else 4500.0)
        mono = (0.9 if wood else 0.5) * _norm(table) + (0.6 if kind != 2 else 0.4) * _norm(mug) + 0.45 * _norm(knock)
        if kind == 2:  # the drink slops against the wall and back
            sl = _water_noise(rng, n, sr, 200.0, 1400.0)
            env = _hann_like(t, 0.01, 0.12) + 0.5 * _hann_like(t, 0.12, 0.15)
            tt = _water_times(crng, 60.0 * env, sr)
            bub = _water_bubbles(n, sr, tt, crng.uniform(500.0, 1500.0, len(tt)), crng.uniform(0.3, 1.0, len(tt)), damp=2.0)
            mono += 0.12 * sl * env + 0.15 * _norm(bub)
    mono *= _fade_out(n, sr, min(0.15, 0.2 * (n / sr)))
    return _stereo(mono, sr, crng, taps=3)


def _cabinet_close(ev, sr, rng, crng, p, seed):
    """A kitchen cupboard: an 18 mm board on hinges, shut against the
    carcass. The panel's bending modes and the box's air cavity (80-300 Hz)
    carry the body of the bang; the edge meeting the frame gives the
    wooden click on top (1-2 kHz, ref modes 1.0-2.2 kHz), the magnetic catch
    a small tick, and the door bounces once off the stop. A soft-close hinge
    catches the door: the damper hisses, then a soft tap. Glasses inside
    chink after the bang. A drawer runs on its rollers, thuds and its
    cutlery jumps.
    ref (Cupboard): bands 63/125/250/500/1k/2k/4k/8k = -0.7/-2/-4/-5/-6/-6.5/-10/-15 dB,
    centroid ~740 Hz, decay to -20 dB ~90 ms."""
    n = _n(ev, sr)
    dur = n / sr
    t = np.arange(n) / sr
    kind = seed % 4
    panel_f = crng.uniform(90.0, 140.0) * np.array((1.0, 1.9, 3.1, 4.6, 7.0, 11.0))
    panel_t = np.array((0.2, 0.16, 0.13, 0.1, 0.08, 0.06)) * crng.uniform(0.8, 1.2)
    edge_f = crng.uniform(1000.0, 1500.0) * np.array((1.0, 1.45, 2.1, 3.0))
    mono = np.zeros(n)

    def bang(t0, force, contact):
        bt = np.array((t0, t0 + crng.uniform(0.015, 0.04)))
        am = np.array((1.0, crng.uniform(0.15, 0.35))) * force
        exc = _train(n, sr, bt, am, contact)
        body = _object(exc, sr, panel_f * crng.uniform(0.97, 1.03, 6), panel_t, (1.0, 0.9, 0.8, 0.8, 0.7, 0.6))
        edge = _object(_train(n, sr, bt, am, contact * 0.35), sr, edge_f * crng.uniform(0.97, 1.03, 4), (0.05, 0.04, 0.03, 0.02), (1.0, 0.8, 0.6, 0.4))
        click = _contact_noise(rng, n, sr, bt, am, 0.0006, 700.0, 8000.0)
        catch = _object(_train(n, sr, (t0 + crng.uniform(0.003, 0.008),), (0.3 * force,), 0.0002), sr,
                        np.array((2900.0, 4600.0)), (0.01, 0.007), (1.0, 0.5))
        return _norm(body) * force + 0.9 * _norm(edge) * force + 0.6 * _norm(click) * force + 0.08 * _norm(catch)

    if kind in (0, 2):
        t0 = crng.uniform(0.06, 0.16)
        # the swing: the hinge's faint rub from the event start
        rub_env = _attack(n, sr, 0.0, 0.002) * np.clip(1.0 - t / (t0 * 1.3), 0.0, 1.0) ** 0.5
        rub = _water_band(rng.standard_normal(n), sr, 300.0, 2500.0, order=2) * rub_env
        push = _object(_train(n, sr, (0.0,), (1.0,), 0.002), sr, np.array((420.0, 950.0, 1700.0)) * crng.uniform(0.9, 1.1, 3),
                       (0.025, 0.018, 0.012), (1.0, 0.6, 0.3))
        mono += 0.03 * rub / (np.abs(rub).max() + 1e-12) + 0.06 * _norm(push) + bang(t0, 1.0, 0.0012)
        if kind == 2:
            gl = np.zeros(n)
            for _ in range(int(crng.integers(2, 4))):
                tt = np.sort(t0 + 0.005 + crng.uniform(0.0, 0.2, int(crng.integers(2, 5))))
                aa = crng.uniform(0.3, 1.0, len(tt)) * np.exp(-(tt - t0) / 0.15)
                m = crng.uniform(1800.0, 3200.0) * np.array((1.0, 2.6, 4.4))
                gl += _object(_train(n, sr, tt, aa, 0.00012), sr, m, (0.25, 0.15, 0.1), (1.0, 0.6, 0.35))
            mono += 0.35 * _norm(gl)
    elif kind == 1:  # soft-close: the damper takes the door, then a soft tap
        t0 = crng.uniform(0.35, 0.55)
        hiss = _water_band(rng.standard_normal(n), sr, 400.0, 3500.0, order=2)
        env = np.clip(t / t0, 0, 1) ** 0.5 * np.exp(-np.maximum(t - t0, 0) / 0.04) * (t <= t0 + 0.2)
        hiss *= _fast_attack(env, sr)
        push = _object(_train(n, sr, (0.0,), (1.0,), 0.002), sr, np.array((420.0, 950.0, 1700.0)) * crng.uniform(0.9, 1.1, 3),
                       (0.025, 0.018, 0.012), (1.0, 0.6, 0.3))
        mono += 0.05 * hiss / (np.abs(hiss).max() + 1e-12) + 0.05 * _norm(push) + 0.5 * bang(t0, 0.5, 0.004)
    else:  # a drawer slides shut on its rollers
        t0 = crng.uniform(0.25, 0.45)
        roll = np.clip(t / t0, 0, 1)
        env = np.where(t < t0, 0.4 + 0.6 * roll, 0.0) * _attack(n, sr, 0.0, 0.002)
        rumble = _water_crackle(rng, crng, n, sr, 1500.0 * env + 0.1, 120.0, 1600.0, alpha=2.2)
        rumble += 0.3 * _water_noise(rng, n, sr, 150.0, 1200.0) * env
        push = _object(_train(n, sr, (0.0,), (1.0,), 0.002), sr, np.array((380.0, 900.0, 1600.0)) * crng.uniform(0.9, 1.1, 3),
                       (0.03, 0.02, 0.012), (1.0, 0.6, 0.3))
        mono += 0.12 * _norm(rumble) * env + 0.1 * _norm(push) + bang(t0, 0.9, 0.002)
        tt = np.sort(t0 + 0.004 + crng.uniform(0.0, 0.12, int(crng.integers(6, 14))))
        aa = crng.uniform(0.3, 1.0, len(tt)) * np.exp(-(tt - t0) / 0.08)
        jangle = _object(_train(n, sr, tt, aa, 0.0001), sr, _steel(crng.uniform(1800.0, 2800.0), crng, 4), (0.15, 0.1, 0.07, 0.05), (0.6, 1.0, 0.8, 0.5))
        mono += 0.25 * _norm(jangle)
    mono = mono * _fast_attack(np.ones(n), sr)
    mono *= _fade_out(n, sr, min(0.2, 0.15 * dur))
    return _stereo(mono, sr, crng)


def _bottle_open_fizz(ev, sr, rng, crng, p, seed):
    """A bottle of fizzy drink. Twisting a plastic cap snaps the bridges of
    its tamper ring (a quick run of small plastic clicks); a crown cap is
    levered off with a metal click, or twisted off with a crinkle. Then the
    gas under pressure escapes through the gap: a bright 'psst' that is
    loudest at once and dies as the pressure falls (0.1-0.4 s). After it, the
    drink fizzes: tiny bubbles bursting at the surface, a fine crackle that
    thins out over seconds. A crown cap dropped on the worktop rings and
    bounces.
    ref (soda bottle, 7 clips): the energy sits high (bands 2k/4k/8k/16k =
    -10/-5/0/-7 dB), centroid ~9 kHz, roll-off ~15 kHz."""
    n = _n(ev, sr)
    dur = n / sr
    t = np.arange(n) / sr
    kind = seed % 4
    mono = np.zeros(n)
    if kind in (0, 2):  # plastic cap: the tamper ring's bridges
        span = crng.uniform(0.12, 0.25) * (1.5 if kind == 2 else 1.0)
        k = int(crng.integers(6, 12))
        ct = np.sort(np.r_[0.0, span * crng.uniform(0, 1, k - 1)])
        ca = np.r_[1.0, crng.uniform(0.3, 1.0, k - 1)]
        clicks = _object(_train(n, sr, ct, ca, 0.00015), sr, np.array((2200.0, 3700.0, 5600.0, 7900.0)) * crng.uniform(0.9, 1.1, 4),
                         (0.008, 0.006, 0.004, 0.003), (0.6, 1.0, 0.8, 0.5))
        fric = _water_band(rng.standard_normal(n), sr, 1500.0, 8000.0, order=2) * _hann_like(t, 0.0, span + 0.05)
        mono += 0.6 * _norm(clicks) + 0.08 * _norm(fric)
        t_gas = span + crng.uniform(0.0, 0.05)
        bursts = [(t_gas, 1.0, crng.uniform(0.12, 0.3))]
        if kind == 2:  # opened slowly: short hisses as it loosens
            bursts = [(t_gas, 0.5, 0.07), (t_gas + crng.uniform(0.2, 0.35), 0.7, 0.09),
                      (t_gas + crng.uniform(0.5, 0.7), 1.0, crng.uniform(0.15, 0.3))]
    elif kind == 1:  # crown cap and an opener
        exc = _train(n, sr, (0.0, crng.uniform(0.03, 0.07)), (0.6, 1.0), 0.0002)
        pry = _object(exc, sr, np.array((2600.0, 4100.0, 6300.0)) * crng.uniform(0.9, 1.1, 3), (0.02, 0.015, 0.01), (1.0, 0.8, 0.5))
        t_gas = 0.0 + crng.uniform(0.04, 0.08)
        mono += 0.6 * _norm(pry)
        bursts = [(t_gas, 1.0, crng.uniform(0.12, 0.22))]
        # the cap lands on the worktop and rings
        t_cap = t_gas + crng.uniform(0.3, 0.5)
        bt = _bounce_times(t_cap, crng.uniform(0.05, 0.09), 0.55, 5, crng)
        ba = 0.65 ** np.arange(len(bt))
        cap = _object(_train(n, sr, bt, ba, 0.0001), sr, np.array((3100.0, 5200.0, 7400.0, 9100.0)) * crng.uniform(0.95, 1.05, 4),
                      (0.12, 0.09, 0.06, 0.04), (0.8, 1.0, 0.8, 0.5))
        mono += 0.3 * _norm(cap)
    else:  # twist-off crown: the crimp crinkles open
        span = crng.uniform(0.15, 0.25)
        cenv = _attack(n, sr, 0.0, 0.002) * np.clip(1.0 - t / span, 0.0, 1.0) ** 0.7
        crink = _water_crackle(rng, crng, n, sr, 1500.0 * cenv + 0.1, 2000.0, 9000.0, alpha=1.5)
        give = _object(_train(n, sr, (0.0,), (1.0,), 0.0002), sr, np.array((2900.0, 4700.0, 6800.0)) * crng.uniform(0.9, 1.1, 3),
                       (0.015, 0.01, 0.007), (1.0, 0.7, 0.4))
        mono += 0.4 * _norm(crink) + 0.3 * _norm(give)
        t_gas = span * crng.uniform(0.6, 0.9)
        bursts = [(t_gas, 1.0, crng.uniform(0.12, 0.2))]
    # the gas: a bright jet, loudest at once, darker as the pressure falls
    gas = np.zeros(n)
    for tg, g, tau in bursts:
        aft = np.maximum(t - tg, 0.0)
        env = _attack(n, sr, tg, 0.003) * g * np.exp(-aft / tau) * (aft < 6 * tau + 0.01)
        hi = _water_band(rng.standard_normal(n), sr, 2500.0, 11000.0, order=2)
        lo = _water_band(rng.standard_normal(n), sr, 900.0, 5000.0, order=2)
        bright = np.exp(-aft / (0.6 * tau))
        gas += env * (bright * hi + (1.0 - bright) * 0.6 * lo)
    gas *= 0.85 + 0.15 * _smooth(crng, n, sr, 40.0)
    t_end = bursts[-1][0]
    # the fizz: bubbles bursting at the surface, thinning out
    fz = _attack(n, sr, t_end + 0.02, 0.08) * np.exp(-np.maximum(t - t_end, 0.0) / crng.uniform(0.8, 1.6))
    fizz = _water_crackle(rng, crng, n, sr, 1200.0 * fz + 0.1, 3000.0, 11000.0, alpha=2.0)
    ft = _water_times(crng, 250.0 * fz, sr)
    fb = _water_bubbles(n, sr, ft, crng.uniform(3000.0, 7000.0, len(ft)), crng.uniform(0.2, 1.0, len(ft)) * np.interp(ft, t, fz),
                        damp=1.5, rise=0.1)
    mono += _norm(gas) + 0.22 * _norm(fizz) * np.sqrt(fz) + 0.05 * _norm(fb)
    mono = mono * _fast_attack(np.ones(n), sr)
    mono *= _fade_out(n, sr, min(0.25, 0.12 * dur))
    return _stereo(mono, sr, crng, taps=3)


FNS = {
    "frying_sizzle": _frying_sizzle,
    "cutlery_clink": _cutlery_clink,
    "chopping": _chopping,
    "microwave_beep": _microwave_beep,
    "cup_set_down": _cup_set_down,
    "cabinet_close": _cabinet_close,
    "bottle_open_fizz": _bottle_open_fizz,
}

assert set(FNS) == set(ROLES) == set(VARIANTS) == set(PARAMS)
