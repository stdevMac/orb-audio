"""Surfaces, nature and everyday movement (v2 wave, "surfaces" package).

Footsteps on a named surface, a branch snapping, rocks falling and a fire
crackling. Like every role in `natural.py`, each is a small physical model in
numpy, rendered through `foley.render_foley` (high-pass, smooth low-pass to
12 kHz after every envelope and attack, peak normalisation, reverb, fades to
exactly zero, constant-power pan, round robin on repeats).

The footstep roles share one gait (`_gait`): a human walk or run, heel then
ball of the foot, left and right not quite even. What changes per role is what
the foot does to the ground, which is where the sound of a surface lives:

* gravel: the sole crushes and shoves a layer of stones; each step is a
  cloud of hundreds of tiny stone-on-stone collisions (each a click that
  rings for a millisecond or two), dense under the heel, again under the ball,
  then a scatter as the foot pushes off.
* snow: compaction. Bonds between ice grains break in bursts as the snow
  pack collapses under the load (a stick-slip crackle at 30-80 bursts/s), over
  the whole time the foot sinks, with a low "whump" of air pushed out of the
  pack. Cold, packed snow squeaks; fresh powder is a soft, dull crunch.
* leaves: brittle snaps of dry leaves and twigs breaking under the sole
  (broadband, very short), the leaves sliding over each other (a rustle), a
  soft earth thud, and leaves kicked on push-off.
* wood: hollow boards. The heel and the ball are force pulses into a board
  on joists (beam modes at 1 : 2.76 : 5.40 : 8.93 of a low fundamental) over
  an air cavity that booms; a hard heel clicks; old boards creak (stick-slip
  at a nail) as the weight rolls off.
* metal: a steel grate or catwalk. The heel excites many inharmonic plate
  and bar modes that ring for a few tenths of a second, the span booms low,
  and the loose grate rattles in its frame a few milliseconds later.
* water: shallow puddles. The sole slaps the water, throws a crown of spray
  that falls back as a patter of droplets, and entrains bubbles (Minnaert
  pitch from their radius); lifting the foot drips.

The other roles:

* branch_snap: a wooden stick (a free-free beam, bending modes
  1 : 2.76 : 5.40 : 8.93, f1 from its length and thickness) fails in a main
  fracture and a run of fibre tears, and the two halves ring at their own,
  higher modes.
* rock_fall: stones hitting stones and the ground: each impact a sub-ms
  contact click and a short "clack" of the stone's modes, a ground thud for
  the big ones; bouncing stones speed up downhill, a slide is a Poisson cloud
  of gravel under a low rumble.
* fire_crackle: pops of steam and gas pockets bursting in the wood (heavy
  tailed sizes, clustered in bursts), over the low, flickering roar of the
  flames' turbulence.

Every role starts on its event time: the first footfall, the fracture, the
first impact or the first pop is at sample 0.
"""

from __future__ import annotations

import numpy as np

from ..score import Event
from .dsp import LN1000, TAU, bandlimit, db_to_gain
from .foley import _attack, _burst, _fade_out, _fftconv, _modes_ir, _norm, _pulse, _ring, _smooth

ROLES = (
    "footsteps_gravel",
    "footsteps_snow",
    "footsteps_wood",
    "footsteps_leaves",
    "footsteps_metal",
    "footsteps_water",
    "branch_snap",
    "rock_fall",
    "fire_crackle",
)

_PACE = "(seed // 2) % 3 = pace: 0 slow walk, 1 walk, 2 run"
VARIANTS = {
    "footsteps_gravel": "seed % 2 = 0 fine gravel path, 1 coarse stones; " + _PACE,
    "footsteps_snow": "seed % 2 = 0 cold packed snow (squeaky crunch), 1 fresh powder (soft, dull); " + _PACE,
    "footsteps_wood": "seed % 2 = 0 hard shoes on old hollow boards (creaks), 1 soft soles on a deck; " + _PACE,
    "footsteps_leaves": "seed % 2 = 0 thick dry leaves, 1 forest floor with twigs; " + _PACE,
    "footsteps_metal": "seed % 2 = 0 steel grate catwalk (rattles), 1 steel deck plate (deep ring); " + _PACE,
    "footsteps_water": "seed % 2 = 0 shallow puddles, 1 wading ankle-deep; " + _PACE,
    "branch_snap": "seed % 4 = 0 dry twig, 1 branch snapped in the hands, 2 stepping on a stick, 3 green branch torn",
    "rock_fall": "seed % 4 = 0 a few stones tumbling, 1 small rockslide, 2 a boulder crashing down, 3 rubble settling",
    "fire_crackle": "seed % 4 = 0 campfire, 1 fireplace indoors, 2 big bonfire, 3 dying embers",
}

PARAMS: dict[str, dict[str, float]] = {
    "footsteps_gravel": dict(width=0.25, reverb=0.08, reverb_decay=0.5),
    "footsteps_snow": dict(width=0.2, reverb=0.04, reverb_decay=0.4),
    "footsteps_wood": dict(width=0.2, reverb=0.18, reverb_decay=0.6),
    "footsteps_leaves": dict(width=0.3, reverb=0.06, reverb_decay=0.5),
    "footsteps_metal": dict(width=0.3, reverb=0.22, reverb_decay=1.0),
    "footsteps_water": dict(width=0.3, reverb=0.08, reverb_decay=0.5),
    "branch_snap": dict(width=0.2, reverb=0.12, reverb_decay=0.7),
    "rock_fall": dict(width=0.6, reverb=0.15, reverb_decay=1.0),
    "fire_crackle": dict(width=0.6, reverb=0.06, reverb_decay=0.5),
}

# Ringing metal: its high band is real lines, like metal_clang.
TONAL = ("footsteps_metal",)


# -- helpers -------------------------------------------------------------------


def _gait(dur: float, crng: np.random.Generator, pace: int):
    """Footfall times: [(heel time s, heel-to-ball s, level, foot)], the first
    at 0. A walk is 1.6-2.3 steps/s with left and right a few % uneven; a run
    is ~3 steps/s and lands nearly flat-footed (heel and ball close)."""
    interval = (0.62, 0.52, 0.34)[pace] * crng.uniform(0.95, 1.05)
    limp = crng.uniform(-0.03, 0.03)
    steps = []
    tm, k = 0.0, 0
    while tm < dur - 0.15 or k == 0:
        foot = k % 2
        a = db_to_gain(crng.uniform(-2.5, 1.5) - (1.0 if foot else 0.0))
        roll = crng.uniform(0.05, 0.11) * (1.15, 1.0, 0.45)[pace]
        steps.append((tm, roll, a, foot))
        k += 1
        tm += interval * crng.uniform(0.95, 1.05) * (1.0 + (limp if foot else -limp))
        if k > 64:
            break
    return steps


def _env(n: int, sr: int, at: float, rise: float, tau: float, length: float) -> tuple[int, np.ndarray]:
    """(start sample, envelope): raised-cosine rise, exponential fall."""
    a = int(at * sr)
    k = min(n - a, int(length * sr))
    if a < 0 or k < 4:
        return 0, np.zeros(0)
    t = np.arange(k) / sr
    e = np.exp(-t / tau)
    r = min(k, max(2, int(rise * sr)))
    e[:r] *= 0.5 - 0.5 * np.cos(np.pi * (np.arange(r) + 0.5) / r)
    return a, e


def _put(dst: np.ndarray, sr: int, at: float, rise: float, tau: float, length: float, amp: float) -> None:
    s, e = _env(len(dst), sr, at, rise, tau, length)
    dst[s : s + len(e)] += amp * e


def _times(crng: np.random.Generator, rate: np.ndarray, sr: int, cap: int = 120_000) -> np.ndarray:
    """Poisson event times (s) for a rate curve (events/s, per sample)."""
    cum = np.cumsum(rate) / sr
    total = float(cum[-1]) if len(cum) else 0.0
    k = int(min(cap, crng.poisson(max(total, 0.0))))
    if k == 0:
        return np.zeros(0)
    u = np.sort(crng.uniform(0.0, total, k))
    return np.interp(u, cum, np.arange(len(rate)) / sr)


def _impulses(rng: np.random.Generator, n: int, sr: int, times: np.ndarray, amps: np.ndarray) -> np.ndarray:
    out = np.zeros(n)
    idx = (np.asarray(times) * sr).astype(int)
    ok = (idx >= 0) & (idx < n)
    np.add.at(out, idx[ok], np.asarray(amps)[ok] * rng.choice((-1.0, 1.0), int(ok.sum())))
    return out


def _cloud(rng: np.random.Generator, n: int, sr: int, times: np.ndarray, amps: np.ndarray, f_lo: float,
           f_hi: float, t60: float, bins: int = 28, t60_slope: float = 0.6) -> np.ndarray:
    """Many small resonant collisions: grain k is a click at `times[k]` that
    rings at a random pitch in [f_lo, f_hi] (log-uniform: a spread of grain
    sizes) for about `t60` s (shorter for the higher, smaller ones). Grains
    are grouped into `bins` pitch bands, each band one FFT convolution with
    a pair of slightly detuned damped sines, so no band is a steady line."""
    out = np.zeros(n)
    if len(times) == 0:
        return out
    lf = rng.uniform(np.log(f_lo), np.log(f_hi), len(times))
    edges = np.linspace(np.log(f_lo), np.log(f_hi), bins + 1)
    b = np.clip(np.searchsorted(edges, lf) - 1, 0, bins - 1)
    for i in range(bins):
        sel = b == i
        if not sel.any():
            continue
        fc = float(np.exp(0.5 * (edges[i] + edges[i + 1])))
        d = t60 * (fc / f_lo) ** (-t60_slope)
        L = min(n, max(16, int(1.2 * d * sr)))
        tt = np.arange(L) / sr
        ir = np.exp(-LN1000 * tt / d) * (np.sin(TAU * fc * 0.985 * tt) + np.sin(TAU * fc * 1.015 * tt + 1.3))
        out += _fftconv(_impulses(rng, n, sr, times[sel], amps[sel]), ir, n)
    return out


def _band(x: np.ndarray, sr: int, lo: float | None, hi: float | None, order: int = 2) -> np.ndarray:
    return bandlimit(x, sr, lo, hi, order=order)


def _noise(rng: np.random.Generator, n: int, sr: int, lo: float | None, hi: float | None, order: int = 2) -> np.ndarray:
    return _norm(bandlimit(rng.standard_normal(n), sr, lo, hi, order=order))


def _space(mix: np.ndarray, sr: int, crng: np.random.Generator, first: float, span: float, lvl: float,
           hi: float = 4000.0) -> np.ndarray:
    """One ear's early reflections: ten darkened echoes `first`..`first+span` s
    after the direct sound (a room, a street, open ground)."""
    n = len(mix)
    er = np.zeros(n)
    for _ in range(10):
        d = int(crng.uniform(first, first + span) * sr)
        if d < n:
            er[d:] += crng.uniform(0.4, 1.0) * lvl * mix[: n - d]
    return mix + bandlimit(er, sr, 80.0, hi, order=2)


def _peakn(x: np.ndarray) -> np.ndarray:
    return _norm(x)


def _n(ev: Event, sr: int) -> int:
    return max(1, int(ev.dur * sr))


def _thud(rng: np.random.Generator, n: int, sr: int, steps, tau: float, hi: float, ball: float = 0.5) -> np.ndarray:
    """The body's weight into soft ground: low noise under each heel and ball."""
    e = np.zeros(n)
    for tm, roll, a, _ in steps:
        _put(e, sr, tm, 0.002, tau, 6 * tau, a)
        _put(e, sr, tm + roll, 0.003, 0.6 * tau, 6 * tau, ball * a)
    return _band(rng.standard_normal(n) * e, sr, 40.0, hi)


# -- footsteps on gravel -------------------------------------------------------


def _footsteps_gravel(ev, sr, rng, crng, p, seed):
    """Walking on gravel. Under each step a layer of stones is crushed and
    shoved: a dense cloud of tiny stone-on-stone collisions (PhISEM-style:
    Poisson grains, heavy-tailed sizes, each a click ringing 1-3 ms at the
    pitch of the stones), loudest at the heel strike, again as the ball
    lands, thinning out as the stones settle, then a short scatter as the toe
    pushes off. Fine gravel is high and dense; coarse stones are lower,
    sparser and louder per grain. A dull thud of the weight underneath."""
    n = _n(ev, sr)
    dur = n / sr
    coarse = seed % 2 == 1
    pace = (seed // 2) % 3
    steps = _gait(dur, crng, pace)
    rate = np.zeros(n)
    for tm, roll, a, _ in steps:
        g = a * (1.3 if pace == 2 else 1.0)
        _put(rate, sr, tm, 0.003, 0.045, 0.3, g)
        _put(rate, sr, tm + roll, 0.006, 0.06, 0.3, 0.75 * g)
        # the stones settling under the standing foot
        _put(rate, sr, tm + 0.02, 0.05, 0.12, 0.35, 0.12 * g)
        # push-off: the toe shoves a few stones back
        po = tm + roll + crng.uniform(0.14, 0.22) * (0.6 if pace == 2 else 1.0)
        _put(rate, sr, po, 0.01, 0.035, 0.12, 0.35 * g)
    dens = (2600.0, 1100.0)[coarse] * crng.uniform(0.85, 1.15)
    tt = _times(crng, dens * rate / max(rate.max(), 1e-9), sr)
    load = np.interp(tt, np.arange(n) / sr, rate / max(rate.max(), 1e-9))
    amps = np.minimum(crng.pareto(2.2 if not coarse else 1.7, len(tt)) + 0.3, 12.0) * load ** 0.7
    f_lo, f_hi = ((1400.0, 7500.0), (700.0, 4500.0))[coarse]
    t60 = (0.006, 0.010)[coarse]
    crunch = _cloud(rng, n, sr, tt, amps, f_lo, f_hi, t60)
    # each contact also has a broadband edge (the click of the contact itself)
    clicks = _band(_impulses(rng, n, sr, tt, amps), sr, 900.0, 9000.0)
    # the sole grinding over the stones: a band of friction under the load
    grind = _noise(rng, n, sr, 500.0, 4000.0) * _band(rate, sr, None, 40.0)
    thud = _thud(rng, n, sr, steps, 0.025, 260.0)
    mix = (_norm(crunch) + 0.35 * _norm(clicks) + 0.18 * _norm(grind) / max(1e-9, 1.0)
           + (0.55 if pace == 2 else 0.4) * _norm(thud))
    p["reverb"], p["reverb_decay"] = 0.08, 0.5
    return _space(mix, sr, crng, 0.008, 0.03, 0.08), _space(mix, sr, crng, 0.008, 0.03, 0.08)


# -- footsteps in snow ----------------------------------------------------------


def _crunch(rng: np.random.Generator, crng: np.random.Generator, n: int, sr: int, load: np.ndarray, dens: float,
            lo: float, hi: float, glen: tuple[float, float], cap: float = 4.0) -> np.ndarray:
    """A compaction crunch: Poisson grains of band noise (each a broken bond
    or a leaf blade giving way, `glen` s long, raised-cosine windowed so none
    is a click), their rate following `load` (0..1) up to `dens` grains/s,
    sizes heavy tailed but capped at `cap` x the median."""
    t = _times(crng, dens * load, sr)
    if len(t) == 0:
        return np.zeros(n)
    amp = np.minimum(crng.pareto(2.0, len(t)) + 0.5, cap) * np.interp(t, np.arange(n) / sr, load)
    env = np.zeros(n)
    lens = np.exp(np.linspace(np.log(glen[0]), np.log(glen[1]), 4))
    pick = crng.integers(0, 4, len(t))
    for i, ln in enumerate(lens):
        sel = pick == i
        if not sel.any():
            continue
        k = max(8, int(ln * sr))
        w = np.sin(np.pi * (np.arange(k) + 0.5) / k) ** 2
        imp = np.zeros(n)
        idx = (t[sel] * sr).astype(int)
        ok = idx < n
        np.add.at(imp, idx[ok], amp[sel][ok])
        env += _fftconv(imp, w, n)
    return bandlimit(rng.standard_normal(n), sr, lo, hi, order=2) * env


def _footsteps_snow(ev, sr, rng, crng, p, seed):
    """Walking in snow. The crunch is compaction: as the foot sinks, bonds
    between ice grains break and the pack collapses in small avalanches, a
    dense, bursty crunch (hundreds of tiny failures a second, gated by a
    stick-slip at 30-80 Hz) that lasts as long as the foot keeps sinking,
    0.15-0.3 s. In ESC-50 snow-like steps sit at 250 Hz - 2 kHz (centroid
    ~1 kHz). Cold packed snow squeaks: the crystals rub, so the crunch has a
    pitch-like band near 1-2 kHz. Fresh powder is soft: a duller, sparser
    crunch and more of the low "whump" of air pushed out of the pack. No heel
    click: the snow swallows it."""
    n = _n(ev, sr)
    dur = n / sr
    powder = seed % 2 == 1
    pace = (seed // 2) % 3
    steps = _gait(dur, crng, pace)
    load = np.zeros(n)
    whump_e = np.zeros(n)
    for tm, roll, a, _ in steps:
        sink = crng.uniform(0.16, 0.26) * (0.6 if pace == 2 else 1.0)
        # the load builds as the foot sinks (heel then ball), then stops
        k0, k1 = int(tm * sr), min(n, int((tm + sink + roll) * sr))
        if k1 > k0:
            u = np.linspace(0.0, 1.0, k1 - k0)
            seg = np.minimum(1.0, u / 0.06) * (1.0 - 0.5 * u) * a
            load[k0:k1] = np.maximum(load[k0:k1], seg)
        _put(load, sr, tm + roll + sink, 0.002, 0.03, 0.12, 0.3 * a)
        _put(whump_e, sr, tm, 0.002, 0.05, 0.3, a)
    # stick-slip: the pack fails in bursts at a wandering 30-80 Hz
    burst = (55.0 if not powder else 40.0) + 20.0 * _smooth(crng, n, sr, 6.0)
    gate = 0.35 + 0.65 * (0.5 + 0.5 * np.cos(TAU * np.cumsum(burst) / sr)) ** 3
    load = load * gate
    load = load / max(load.max(), 1e-9)
    lo, hi = ((300.0, 2200.0), (250.0, 1700.0))[powder]
    crunch = _crunch(rng, crng, n, sr, load, (900.0, 550.0)[powder], lo, hi, (0.002, 0.008))
    fine = _crunch(rng, crng, n, sr, load, (400.0, 200.0)[powder], 1200.0, 4000.0, (0.0008, 0.003))
    mix = _norm(crunch) + 0.2 * _norm(fine)
    if not powder:
        # the squeak: the crunch through a 1-2 kHz resonance (crystals rubbing)
        fs = crng.uniform(900.0, 1400.0)
        mix = mix + 0.4 * _norm(bandlimit(crunch, sr, fs / 1.12, fs * 1.12, order=2))
    whump = _band(rng.standard_normal(n) * whump_e, sr, 50.0, (300.0, 220.0)[powder])
    mix = mix + (0.15, 0.25)[powder] * _norm(whump)
    p["reverb"], p["reverb_decay"] = 0.04, 0.4  # snow absorbs: an outdoor, dead space
    return _space(mix, sr, crng, 0.01, 0.03, 0.04), _space(mix, sr, crng, 0.01, 0.03, 0.04)


# -- footsteps on dry leaves ------------------------------------------------------


def _footsteps_leaves(ev, sr, rng, crng, p, seed):
    """Walking through dry leaves. Brittle leaf blades and stems break under
    the sole: a dense, crisp crunch of very short broadband failures (paper-
    like, 1-9 kHz, each well under a few ms) spread over the whole roll of
    the foot, while the leaves slide over each other (a rustle, 0.5-6 kHz)
    and the earth below takes a soft thud. On push-off the toe kicks leaves
    (a short swish and a little more crunch). A forest floor has fewer
    leaves and the odd twig snapping."""
    n = _n(ev, sr)
    dur = n / sr
    twigs = seed % 2 == 1
    pace = (seed // 2) % 3
    steps = _gait(dur, crng, pace)
    load = np.zeros(n)
    rust = np.zeros(n)
    for tm, roll, a, _ in steps:
        _put(load, sr, tm, 0.002, 0.08, 0.35, a)
        _put(load, sr, tm + roll, 0.004, 0.07, 0.3, 0.7 * a)
        _put(rust, sr, tm, 0.004, 0.12, 0.5, a)
        po = tm + roll + crng.uniform(0.15, 0.24) * (0.6 if pace == 2 else 1.0)
        _put(load, sr, po, 0.015, 0.05, 0.2, 0.35 * a)
        _put(rust, sr, po - 0.02, 0.04, 0.08, 0.3, 0.7 * a)
    load = load / max(load.max(), 1e-9)
    crisp = _crunch(rng, crng, n, sr, load, (1400.0, 800.0)[twigs], 1000.0, 6000.0, (0.0005, 0.0025), cap=6.0)
    body = _crunch(rng, crng, n, sr, load, (500.0, 300.0)[twigs], 500.0, 2500.0, (0.002, 0.006))
    rustle = _noise(rng, n, sr, 600.0, 6000.0) * rust * (0.5 + 0.5 * _smooth(crng, n, sr, 25.0))
    thud = _thud(rng, n, sr, steps, 0.03, 220.0, ball=0.4)
    mix = 0.8 * _norm(crisp) + 0.8 * _norm(body) + 0.35 * _norm(rustle) + 0.35 * _norm(thud)
    if twigs:
        # now and then a twig under the heel: a short wooden crack with modes
        tw = np.zeros(n)
        for tm, roll, a, _ in steps:
            if crng.random() < 0.45:
                at = tm + crng.uniform(0.005, roll)
                f1 = crng.uniform(600.0, 1100.0)
                fr = f1 * np.array((1.0, 2.76, 5.40, 8.93))
                k = int(at * sr)
                exc = _burst(rng, n, k, int(0.002 * sr), 0.0004, sr, rise=0.0002)
                for j in range(crng.integers(2, 6)):
                    exc += crng.uniform(0.2, 0.6) * _burst(rng, n, k + int(crng.uniform(0.002, 0.03) * sr),
                                                          int(0.001 * sr), 0.0003, sr, rise=0.0002)
                t60 = np.array((0.05, 0.035, 0.02, 0.012)) * np.minimum(1.0, (2500.0 / fr) ** 2)
                tw += a * _fftconv(exc, _modes_ir(fr, t60, (1.0, 0.6, 0.4, 0.25), sr, n), n)
        if np.abs(tw).max() > 0:
            mix = mix + 0.6 * _norm(tw)
    p["reverb"], p["reverb_decay"] = 0.06, 0.5
    return _space(mix, sr, crng, 0.01, 0.04, 0.06), _space(mix, sr, crng, 0.01, 0.04, 0.06)


# -- footsteps on wooden boards ----------------------------------------------------


def _footsteps_wood(ev, sr, rng, crng, p, seed):
    """Walking on hollow wooden boards. Heel and ball are force pulses into a
    board fixed on joists: its bending modes (a beam, 1 : 2.76 : 5.40 : 8.93
    of a 90-170 Hz fundamental, plus the plate's denser modes above) damped in
    a tenth of a second, and the air cavity under the floor that booms for a
    little longer. Each foot lands on its own board, so the two feet differ a
    little. A hard heel clicks on the surface; a soft sole only thumps. Old
    boards creak (stick-slip at a nail) as the weight rolls off."""
    n = _n(ev, sr)
    dur = n / sr
    soft = seed % 2 == 1
    pace = (seed // 2) % 3
    steps = _gait(dur, crng, pace)
    boards = []
    for _ in range(3):
        f1 = crng.uniform(120.0, 220.0)
        beam = f1 * np.array((1.0, 2.76, 5.40, 8.93, 13.3))
        plate = np.exp(crng.uniform(np.log(350.0), np.log(2600.0), 12))
        fr = np.concatenate([beam, plate])
        t60 = np.concatenate([np.array((0.16, 0.12, 0.08, 0.06, 0.045)) * crng.uniform(0.8, 1.25),
                              0.05 * (plate / 350.0) ** -0.5])
        g = np.concatenate([np.array((1.0, 0.7, 0.5, 0.35, 0.25)), crng.uniform(0.25, 0.6, 12)])
        boards.append(_modes_ir(fr, t60, g, sr, n))
    cav_f = crng.uniform(85.0, 140.0)
    cav = _modes_ir((cav_f, cav_f * 1.6), (0.25, 0.15), (1.0, 0.3), sr, n)
    out = np.zeros(n)
    click_e = np.zeros(n)
    force_cav = np.zeros(n)
    hard = 0.0 if soft else crng.uniform(0.6, 1.0)
    for k, (tm, roll, a, foot) in enumerate(steps):
        force = np.zeros(n)
        w_heel = int((0.004 if not soft else 0.009) * sr)
        force += a * _pulse(n, int(tm * sr), w_heel)
        force += 0.45 * a * _pulse(n, int((tm + roll) * sr), int(0.007 * sr))
        bi = (k + foot) % 3
        # The board is driven by the force's curvature. A half-sine pulse has a
        # kink at each end, so its second derivative has an impulse 4-9 ms
        # after the first. Above 6 kHz that made a pair of clicks at a fixed
        # spacing, which reads as buzz. A real sole is compliant and rounds
        # those corners, so the drive is low-passed at 3 kHz. The hard heel's
        # click above that comes from `click`.
        drive = _band(np.diff(np.diff(force, prepend=0.0), prepend=0.0), sr, None, 3000.0, order=4)
        out += _fftconv(drive, boards[bi], n)
        force_cav += force
        _put(click_e, sr, tm, 0.0003, 0.0018, 0.012, a * hard)
        _put(click_e, sr, tm + roll, 0.0004, 0.0015, 0.01, 0.3 * a * hard)
    boom = _fftconv(_band(np.diff(np.diff(force_cav, prepend=0.0), prepend=0.0), sr, None, 3000.0, order=4), cav, n)
    click = _band(rng.standard_normal(n) * click_e, sr, 1500.0, 7000.0)
    scuff_e = np.zeros(n)
    for tm, roll, a, _ in steps:
        _put(scuff_e, sr, tm + 0.004, 0.006, 0.02, 0.1, a * crng.uniform(0.2, 0.5))
    # A sole scuffs by stick-slip: a run of tiny slips, not a smooth hiss. As
    # a smooth noise bump its top octave had the same 6-30 ms envelope on
    # every step, which the ear (and the buzz check) hears as a buzz once the
    # board's drive is rounded off; grains give the envelope its own grit.
    scuff = _crunch(rng, crng, n, sr, scuff_e / max(float(scuff_e.max()), 1e-12), 800.0, 400.0, 3500.0,
                    (0.0002, 0.0008), cap=3.0)
    mix = _norm(out) + 0.25 * _norm(boom) + (0.12 if soft else 0.45) * _norm(click) + (0.3 if soft else 0.15) * _norm(scuff)
    if not soft:
        # old boards: a short creak on some steps, as the weight rolls to the toe
        creak = np.zeros(n)
        f = crng.uniform(350.0, 520.0)
        ir = _modes_ir(f * np.array((1.0, 1.9, 2.7, 3.8)), (0.03, 0.025, 0.02, 0.015), (1.0, 0.6, 0.4, 0.25), sr, n)
        slips = np.zeros(n)
        for tm, roll, a, _ in steps:
            if crng.random() < 0.5:
                t0, ln = tm + roll * 0.5, crng.uniform(0.08, 0.2)
                r = crng.uniform(60.0, 140.0)
                for j in range(int(r * ln)):
                    u = j / max(1.0, r * ln)
                    at = int((t0 + j / r * crng.uniform(0.9, 1.1)) * sr)
                    if at < n:
                        slips[at] += a * np.sin(np.pi * u) * crng.uniform(0.5, 1.0)
        if slips.any():
            creak = _fftconv(slips, ir, n)
            mix = mix + 0.3 * _norm(creak)
    p["reverb"], p["reverb_decay"] = 0.18, 0.6
    return _space(mix, sr, crng, 0.004, 0.03, 0.18), _space(mix, sr, crng, 0.004, 0.03, 0.18)


# -- footsteps on metal ------------------------------------------------------------


def _footsteps_metal(ev, sr, rng, crng, p, seed):
    """Walking on a steel grate or deck. Each heel strike is a short, hard
    force into a stiff plate: many inharmonic modes (bars and plate,
    250 Hz - 6 kHz) ringing 0.1-0.5 s, the higher ones shorter, and the span
    of the catwalk booming low (60-110 Hz). A grate sits loose in its frame,
    so it bounces and rattles 5-40 ms after the hit (a few weaker, brighter
    clicks). A deck plate is heavier: lower, longer, no rattle."""
    n = _n(ev, sr)
    dur = n / sr
    deck = seed % 2 == 1
    pace = (seed // 2) % 3
    steps = _gait(dur, crng, pace)
    m = 26
    if deck:
        fr = np.exp(crng.uniform(np.log(180.0), np.log(3500.0), m))
        t60 = 0.5 * (fr / 180.0) ** -0.45 * crng.uniform(0.8, 1.2, m)
    else:
        fr = np.exp(crng.uniform(np.log(320.0), np.log(6000.0), m))
        t60 = 0.3 * (fr / 320.0) ** -0.4 * crng.uniform(0.7, 1.3, m)
    g = crng.uniform(0.3, 1.0, m) * (fr / fr.min()) ** -0.3
    plate = _modes_ir(fr, t60, g, sr, n)
    span_f = crng.uniform(60.0, 110.0)
    span = _modes_ir((span_f, span_f * 2.3), (0.35, 0.2), (1.0, 0.4), sr, n)
    force = np.zeros(n)
    rattle = np.zeros(n)
    click_e = np.zeros(n)
    for tm, roll, a, _ in steps:
        force += a * _pulse(n, int(tm * sr), int(0.0025 * sr))
        force += 0.4 * a * _pulse(n, int((tm + roll) * sr), int(0.004 * sr))
        _put(click_e, sr, tm, 0.0003, 0.0015, 0.01, a)
        if not deck:
            # the loose grate bounces: each rebound after a random gap (a
            # fixed 10 ms grid was a pulse train, i.e. a buzz)
            at = tm + crng.uniform(0.005, 0.02)
            for j in range(int(crng.integers(2, 5))):
                rattle += a * crng.uniform(0.15, 0.45) * _pulse(n, int(at * sr), int(0.0008 * sr))
                at += crng.uniform(0.004, 0.03)
    # the curvature of the force drives the plate; the half-sine's end kinks
    # (2.5-4 ms apart) were a fixed-spacing click pair above 6 kHz, so the
    # drive is rounded off at 4.5 kHz (a heel is not a hammer); the top comes
    # from the random `click` noise
    acc = _band(np.diff(np.diff(force, prepend=0.0), prepend=0.0), sr, None, 4500.0, order=4)
    ring = _fftconv(acc, plate, n)
    boom = _fftconv(acc, span, n)
    rat = _fftconv(np.diff(np.diff(rattle, prepend=0.0), prepend=0.0), plate, n)
    rat = _band(rat, sr, 1500.0, None)
    click = _band(rng.standard_normal(n) * click_e, sr, 1500.0, 8000.0)
    mix = _norm(ring) + (0.6 if deck else 0.35) * _norm(boom) + (0.0 if deck else 0.45) * _norm(rat) + 0.3 * _norm(click)
    p["reverb"], p["reverb_decay"] = (0.22, 1.0) if not deck else (0.25, 1.2)
    return _space(mix, sr, crng, 0.005, 0.04, 0.15), _space(mix, sr, crng, 0.005, 0.04, 0.15)


# -- footsteps in water ----------------------------------------------------------


def _footsteps_water(ev, sr, rng, crng, p, seed):
    """Walking through puddles or shallow water. The sole slaps the water
    (a short broadband crack and the thump of the water pushed aside), throws
    a crown of spray that falls back as a patter of droplets 50-300 ms later
    (each droplet a click and often a tiny Minnaert bubble), and entrains a
    gurgle of bubbles whose pitch is set by their radius (f = 3.26 kHz / r
    mm). Lifting the foot pulls water up that drips off. Wading is deeper:
    a heavier slosh and swirl between the splashes."""
    from .natural import _water_bubbles, _water_crackle, _water_noise, _water_radii, _water_times

    n = _n(ev, sr)
    dur = n / sr
    wade = seed % 2 == 1
    pace = (seed // 2) % 3
    steps = _gait(dur, crng, pace)
    t = np.arange(n) / sr
    slap_e = np.zeros(n)
    thump_e = np.zeros(n)
    crown_e = np.zeros(n)
    hump = np.zeros(n)
    bt, br, ba = [], [], []
    size = 1.0 if not wade else 1.6
    for tm, roll, a, _ in steps:
        g = a * (1.25 if pace == 2 else 1.0)
        _put(slap_e, sr, tm, 0.0007, 0.006, 0.06, g)
        _put(slap_e, sr, tm + roll, 0.001, 0.005, 0.05, 0.4 * g)
        _put(thump_e, sr, tm, 0.003, 0.02 * size, 0.2, g)
        _put(crown_e, sr, tm + 0.003, 0.006, 0.035 * size, 0.2, g)
        # spray falling back: a hump of droplet impacts
        after = t - tm
        tp = crng.uniform(0.07, 0.11) * size
        u = after / tp
        hump += g * np.where(after < 0, 0.0, np.where(u < 1.0, u**2, np.exp(-(after - tp) / (0.09 * size))))
        k = int(crng.integers(14, 26) * size)
        bt.append(tm + crng.gamma(1.4, 0.03 * size, k))
        br.append(_water_radii(crng, k, 0.8, 4.0 * size, 2.2))
        ba.append(g * np.ones(k))
        # lifting the foot: water runs off the shoe and drips
        lift = tm + roll + crng.uniform(0.15, 0.25) * (0.6 if pace == 2 else 1.0)
        k2 = int(crng.integers(4, 10))
        bt.append(lift + crng.uniform(0.0, 0.18, k2))
        br.append(_water_radii(crng, k2, 0.6, 2.0, 2.0))
        ba.append(0.4 * g * np.ones(k2))
        _put(crown_e, sr, lift, 0.01, 0.04, 0.15, 0.25 * g)
    slap = _band(rng.standard_normal(n) * slap_e, sr, 250.0, 8000.0)
    thump = _band(rng.standard_normal(n) * thump_e, sr, 45.0, 400.0)
    crown = _water_noise(rng, n, sr, 700.0, 8000.0) * crown_e
    bt, br, ba = np.concatenate(bt), np.concatenate(br), np.concatenate(ba)
    bub = _water_bubbles(n, sr, bt, 3260.0 / br, ba * br**0.6, damp=1.1, rise=0.15)
    rate = 400.0 * hump / max(hump.max(), 1e-9) * (1.0 if not wade else 1.3)
    pat = _water_crackle(rng, crng, n, sr, rate + 0.2, 600.0, 8500.0, alpha=1.5)
    dt = _water_times(crng, 0.3 * rate, sr)
    dr = _water_radii(crng, len(dt), 0.5, 1.8, 2.0)
    drops = _water_bubbles(n, sr, dt, 3260.0 / dr, crng.uniform(0.2, 1.0, len(dt)) * np.interp(dt, t, hump / max(hump.max(), 1e-9)),
                           damp=1.0, rise=0.2)
    mix = (_norm(slap) + (0.4 * size) * _norm(thump) + 0.5 * crown + 0.5 * _norm(bub)
           + 0.4 * _norm(pat) + 0.25 * _norm(drops))
    if wade:
        swirl = _water_noise(rng, n, sr, 200.0, 1500.0) * (0.3 + 0.7 * _smooth(crng, n, sr, 4.0)) * _attack(n, sr, 0.0, 0.08)
        mix = mix + 0.15 * swirl
    p["reverb"], p["reverb_decay"] = 0.08, 0.5
    return _space(mix, sr, crng, 0.006, 0.03, 0.08), _space(mix, sr, crng, 0.006, 0.03, 0.08)


# -- branch snap --------------------------------------------------------------------


def _stick_ir(sr: int, n: int, f1: float, t60: float, crng) -> np.ndarray:
    """A free-free beam's bending modes (a stick), detuned a little (wood is
    not uniform), the higher ones dying faster. Wood's internal friction
    grows with frequency, so modes above ~2.5 kHz die within a few ms and
    leave no whistle."""
    ratios = np.array((1.0, 2.756, 5.404, 8.933, 13.34)) * crng.uniform(0.97, 1.03, 5)
    fr = f1 * ratios
    t = t60 * ratios**-0.5 * np.minimum(1.0, (2500.0 / fr) ** 2)
    return _modes_ir(fr, t, (1.0, 0.7, 0.45, 0.3, 0.2), sr, n)


def _branch_snap(ev, sr, rng, crng, p, seed):
    """A stick breaking. Bent wood fails in one main fracture (a sub-ms
    crack, broadband) and then a run of fibre tears over 10-80 ms, each one a
    smaller crack; every crack rings the wood. Before the break the stick
    rings at its own bending modes (f1 from its length and thickness: a twig
    ~700 Hz, a thick branch ~250 Hz); after it the two halves ring at their
    own modes, about 4x higher (half the length). A green branch does not
    snap clean: it tears for longer, then groans as it hangs on its fibres.
    Stepping on a stick lands a foot on the ground first. Pieces may drop."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    f1 = (crng.uniform(600.0, 850.0), crng.uniform(240.0, 360.0), crng.uniform(380.0, 560.0),
          crng.uniform(260.0, 380.0))[kind]
    t60 = (0.05, 0.12, 0.08, 0.06)[kind] * crng.uniform(0.8, 1.2)
    whole = _stick_ir(sr, n, f1, t60, crng)
    half_a = _stick_ir(sr, n, f1 * crng.uniform(2.6, 3.4), t60 * 0.6, crng)
    half_b = _stick_ir(sr, n, f1 * crng.uniform(3.6, 4.8), t60 * 0.6, crng)
    t_main = 0.0 if kind != 2 else crng.uniform(0.006, 0.014)
    k_main = int(t_main * sr)
    contact = (0.0003, 0.0006, 0.0005, 0.0007)[kind]
    main = _burst(rng, n, k_main, int(0.004 * sr), contact, sr, rise=0.0002)
    tears = np.zeros(n)
    count = (int(crng.integers(2, 6)), int(crng.integers(6, 14)), int(crng.integers(3, 8)), int(crng.integers(14, 30)))[kind]
    span = (0.02, 0.06, 0.035, 0.25)[kind]
    tt = t_main + np.sort(crng.gamma(1.3, span / 3.0, count))
    amps = crng.uniform(0.15, 0.8, count) * np.exp(-(tt - t_main) / span)
    for at, am in zip(tt, amps):
        tears += am * _burst(rng, n, int(at * sr), int(0.003 * sr), contact * crng.uniform(0.6, 1.4), sr, rise=0.0002)
    if kind in (1, 3) and dur > 0.3:
        # a second, smaller break as the last fibres let go
        t2 = t_main + crng.uniform(0.08, 0.2) * (2.0 if kind == 3 else 1.0)
        tears += crng.uniform(0.3, 0.6) * _burst(rng, n, int(t2 * sr), int(0.003 * sr), contact, sr, rise=0.0002)
    body = _fftconv(main + 0.5 * tears, whole, n)
    halves = _fftconv(0.6 * main + tears, half_a, n) + _fftconv(0.5 * main + 0.8 * tears, half_b, n)
    crack = _band(main + 0.7 * tears, sr, 600.0, 10000.0)
    # Between the big tears, single fibres keep failing: a dense micro-crackle
    # that dies away over the tear span. Without it a handful of tears could
    # land almost evenly spaced and read as a short buzz above 6 kHz.
    t = np.arange(n) / sr
    load = np.where(t >= t_main, np.exp(-(t - t_main) / (0.6 * span + 0.01)), 0.0)
    fib = _crunch(rng, crng, n, sr, load, 2500.0, 1500.0, 9000.0, (0.0003, 0.0012), cap=3.0)
    mix = 0.7 * _norm(body) + 0.6 * _norm(halves) + 0.8 * _norm(crack) + 0.2 * _norm(fib)
    if kind == 3:
        # the torn branch groans on its fibres: stick-slip, slow
        slips = np.zeros(n)
        t0 = tt[-1] if len(tt) else 0.1
        r = crng.uniform(25.0, 45.0)
        ln = min(crng.uniform(0.25, 0.5), max(0.0, dur - t0 - 0.05))
        for j in range(int(r * ln)):
            at = int((t0 + j / r * crng.uniform(0.9, 1.1)) * sr)
            if at < n:
                slips[at] += np.sin(np.pi * j / max(1.0, r * ln)) * crng.uniform(0.5, 1.0)
        if slips.any():
            mix = mix + 0.25 * _norm(_fftconv(slips, whole, n))
    if kind == 2:
        # the foot lands first: a dull thud and some litter crushed
        th = _band(_burst(rng, n, 0, int(0.15 * sr), 0.025, sr, rise=0.002), sr, 45.0, 250.0)
        # litter crushed is many tiny breaks; a smooth noise burst here had
        # the same top-octave envelope bump as a buzz
        lit_e = np.zeros(n)
        _put(lit_e, sr, 0.0, 0.002, 0.04, 0.15, 1.0)
        lit = _crunch(rng, crng, n, sr, lit_e, 2500.0, 800.0, 6000.0, (0.0003, 0.0015), cap=3.0)
        mix = mix + 0.5 * _norm(th) + 0.12 * _norm(lit)
    if kind in (1, 3) and dur > 0.6:
        # a piece drops to the ground
        at = crng.uniform(0.35, min(0.7, dur - 0.2))
        knock = _burst(rng, n, int(at * sr), int(0.003 * sr), 0.0006, sr, rise=0.0003)
        knock += 0.4 * _burst(rng, n, int((at + crng.uniform(0.06, 0.12)) * sr), int(0.003 * sr), 0.0005, sr, rise=0.0003)
        mix = mix + 0.25 * _norm(_fftconv(knock, half_a, n))
    p["reverb"], p["reverb_decay"] = (0.1, 0.6) if kind != 1 else (0.14, 0.8)
    return _space(mix, sr, crng, 0.006, 0.03, 0.08, hi=6000.0), _space(mix, sr, crng, 0.006, 0.03, 0.08, hi=6000.0)


# -- rock fall -----------------------------------------------------------------------


def _clack(rng, crng, n: int, sr: int, at: float, size: float) -> np.ndarray:
    """One stone striking another: a contact click (shorter for harder,
    smaller stones) ringing a few strongly damped modes; big stones add the
    thud of the ground."""
    k = int(at * sr)
    if k >= n:
        return np.zeros(n)
    contact = 0.0002 + 0.0005 * size
    exc = _burst(rng, n, k, int(0.003 * sr), contact, sr, rise=0.0002)
    f0 = crng.uniform(1800.0, 3500.0) / (0.5 + size)
    fr = f0 * np.array((1.0, 1.52, 2.1, 2.83, 3.7)) * crng.uniform(0.95, 1.05, 5)
    ir = _modes_ir(fr, (0.03, 0.022, 0.016, 0.012, 0.009), (1.0, 0.8, 0.6, 0.4, 0.3), sr, int(0.05 * sr))
    out = _fftconv(exc, ir, n) * 0.7 + _band(exc, sr, 700.0, 9000.0)
    if size > 0.6:
        thud = _band(_burst(rng, n, k, int(0.3 * sr), 0.02 + 0.05 * size, sr, rise=0.002), sr, 35.0, 300.0)
        out = out + size * 1.5 * thud / (np.abs(thud).max() + 1e-12) * np.abs(out).max()
    return out


def _rock_fall(ev, sr, rng, crng, p, seed):
    """Stones falling. Rock on rock is a very short contact (a click with a
    sharp edge) that rings a few heavily damped modes (a dry "clack", pitched
    by the stone's size); a big stone also thuds into the ground. A tumbling
    stone bounces with gaps that shrink as it rolls down, often knocking
    others loose. A slide is a Poisson cloud of gravel grains with bigger
    clacks in it, over a low rumble of the moving mass, rising fast and
    thinning out. A boulder lands with a deep impact and throws debris.
    Rubble settling is a dense trickle that dies away."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    t = np.arange(n) / sr
    hits: list[tuple[float, float, float]] = []  # (time, size, level)
    if kind == 0:
        for s in range(int(crng.integers(2, 4))):
            tm = 0.0 if s == 0 else crng.uniform(0.05, 0.5)
            gap = crng.uniform(0.18, 0.3)
            size = crng.uniform(0.3, 0.8)
            lvl = 1.0 if s == 0 else crng.uniform(0.4, 0.8)
            while tm < dur - 0.1 and lvl > 0.05:
                hits.append((tm, size, lvl))
                tm += gap * crng.uniform(0.7, 1.3)
                gap *= crng.uniform(0.75, 1.0)
                lvl *= crng.uniform(0.7, 0.95)
    elif kind == 2:
        hits.append((0.0, 1.6, 1.0))
        for _ in range(int(crng.integers(8, 16))):
            tm = crng.gamma(1.5, 0.15)
            hits.append((tm, crng.uniform(0.2, 0.7), crng.uniform(0.15, 0.5) * np.exp(-tm / 0.8)))
    else:
        cnt = int((40, 0, 0, 25)[kind] * min(dur, 4.0) * crng.uniform(0.8, 1.2))
        hits.append((0.0, crng.uniform(0.4, 0.9), 1.0))
        for _ in range(cnt):
            tm = crng.gamma(1.6, (0.5 if kind == 1 else 0.35))
            hits.append((tm, crng.uniform(0.2, 0.9), crng.uniform(0.2, 0.9) * np.exp(-tm / (1.2 if kind == 1 else 0.8))))
    mono = np.zeros(n)
    for tm, size, lvl in hits:
        if tm < dur - 0.05:
            c = _clack(rng, crng, n, sr, tm, size)
            mono += lvl * c / (np.abs(c).max() + 1e-12)
    mono = _norm(mono)
    if kind in (1, 2, 3):
        # gravel and grit carried along: a cloud of small grains
        env = np.zeros(n)
        if kind == 1:
            env = _attack(n, sr, 0.0, 0.15) * np.exp(-t / crng.uniform(1.2, 1.8))
        elif kind == 2:
            env = _attack(n, sr, 0.005, 0.03) * np.exp(-t / 0.5)
        else:
            env = _attack(n, sr, 0.0, 0.02) * np.exp(-t / 0.7)
        env = env * (0.6 + 0.4 * _smooth(crng, n, sr, 8.0))
        dens = (0, 1800.0, 900.0, 1200.0)[kind]
        gt = _times(crng, dens * env, sr)
        ga = np.minimum(crng.pareto(1.8, len(gt)) + 0.3, 10.0)
        grit = _cloud(rng, n, sr, gt, ga, 1200.0, 7000.0, 0.006, bins=20)
        mono = mono + (0.0, 0.7, 0.35, 0.6)[kind] * _norm(grit)
        if kind in (1, 2):
            rumble = _noise(rng, n, sr, 30.0, 220.0) * env
            mono = mono + (0.0, 0.45, 0.3)[kind] * rumble
    p["reverb"], p["reverb_decay"] = (0.15, 1.0) if kind != 2 else (0.2, 1.4)
    fo = _fade_out(n, sr, min(0.3, 0.2 * dur))
    return _space(mono, sr, crng, 0.01, 0.06, 0.1) * fo, _space(mono, sr, crng, 0.01, 0.06, 0.1) * fo


# -- fire crackle -------------------------------------------------------------------


def _fire_crackle(ev, sr, rng, crng, p, seed):
    """A wood fire. The crackle is steam and gas pockets in the wood bursting:
    each pop a sub-ms crack (heavy-tailed sizes: many tiny ticks, a few loud
    snaps) through the small resonance of the split it came from, often in
    bursts (one pocket opens a run of others), and big pops spit a little
    hiss of gas. Under it the flames' turbulence roars: low (most energy
    below 300 Hz), flickering a few times a second. A fireplace is smaller and
    in a room; a bonfire roars more; dying embers pop now and then.
    Measured on the 40 ESC-50 crackling_fire clips: a third of the energy is
    below 125 Hz (the roar), the crackle sits at 2-16 kHz, and there is
    almost nothing at 250 Hz - 2 kHz; about 4 onsets a second. Unlike the
    `fire` bed (a steady texture), this is an event with its own pops."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    t = np.arange(n) / sr
    rate_mean = (14.0, 9.0, 22.0, 4.0)[kind] * crng.uniform(0.8, 1.2)
    # bursts: a parent Poisson process, each with a run of children
    parents = _times(crng, np.full(n, rate_mean / 4.0), sr)
    tt = [np.array([0.0])]
    aa = [np.array([1.0])]
    for pt in parents:
        k = int(crng.integers(1, 9))
        tt.append(pt + np.sort(crng.gamma(1.0, 0.04, k)))
        aa.append(np.minimum(crng.pareto(1.4, k) + 0.15, 25.0))
    singles = _times(crng, np.full(n, rate_mean / 2.0), sr)
    tt.append(singles)
    aa.append(np.minimum(crng.pareto(1.3, len(singles)) + 0.1, 25.0))
    tt, aa = np.concatenate(tt), np.concatenate(aa)
    aa[0] = max(aa[1:].max() if len(aa) > 1 else 1.0, 1.0) * crng.uniform(0.4, 0.8)
    ok = tt < dur - 0.02
    tt, aa = tt[ok], aa[ok]
    pops = _cloud(rng, n, sr, tt, aa, 1800.0, 9000.0, 0.003, bins=24, t60_slope=0.5)
    edges = _band(_impulses(rng, n, sr, tt, aa), sr, 1500.0, 11000.0)
    # big pops: a thock of the log and a short spit of gas
    big = aa > np.quantile(aa, 0.9) if len(aa) > 5 else aa > 0
    thock = _cloud(rng, n, sr, tt[big], aa[big], 250.0, 700.0, 0.02, bins=8)
    spit_e = np.zeros(n)
    for at, am in zip(tt[big], aa[big]):
        _put(spit_e, sr, at + 0.001, 0.002, crng.uniform(0.008, 0.03), 0.12, am)
    spit = _band(rng.standard_normal(n) * spit_e, sr, 1500.0, 7000.0)
    # the roar: turbulence, flickering
    flick = 0.55 + 0.45 * (0.6 * _smooth(crng, n, sr, 3.0) + 0.4 * _smooth(crng, n, sr, 9.0))
    roar = _noise(rng, n, sr, 30.0, (110.0, 100.0, 150.0, 90.0)[kind]) * flick
    lap = _noise(rng, n, sr, 250.0, 1200.0) * flick ** 2
    level = (0.08, 0.05, 0.13, 0.03)[kind]
    roar_env = _attack(n, sr, 0.0, 0.0008) * (0.5 + 0.5 * _attack(n, sr, 0.0, 0.25))
    mix = (_norm(pops) + 0.5 * _norm(edges) + 0.15 * _norm(thock) + 0.15 * _norm(spit)
           + level * roar * roar_env + 0.08 * level * lap * roar_env)
    if kind == 1:
        p["reverb"], p["reverb_decay"] = 0.14, 0.6
        return _space(mix, sr, crng, 0.004, 0.025, 0.15), _space(mix, sr, crng, 0.004, 0.025, 0.15)
    p["reverb"], p["reverb_decay"] = 0.05, 0.5
    return _space(mix, sr, crng, 0.01, 0.04, 0.05), _space(mix, sr, crng, 0.01, 0.04, 0.05)


FNS = {
    "footsteps_gravel": _footsteps_gravel,
    "footsteps_snow": _footsteps_snow,
    "footsteps_wood": _footsteps_wood,
    "footsteps_leaves": _footsteps_leaves,
    "footsteps_metal": _footsteps_metal,
    "footsteps_water": _footsteps_water,
    "branch_snap": _branch_snap,
    "rock_fall": _rock_fall,
    "fire_crackle": _fire_crackle,
}

assert set(FNS) == set(ROLES) == set(VARIANTS) == set(PARAMS)
