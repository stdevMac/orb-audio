"""The game kit (v2, roadmap 2.2): physical sounds a game needs every few
seconds. Horses, bows and arrows, a gun being reloaded and its brass on the
floor, a sword drawn, a chest and a lever, a body falling and a player
landing.

Same contract as :mod:`orb.render.natural`: each generator is
``fn(ev, sr, rng, crng, p, seed) -> (left, right)``, each channel
``_n(ev, sr)`` samples long, and :func:`orb.render.foley.render_foley` does
the band limit, the fades, the reverb, the pan and the gain. ``crng`` picks
the object (the variant, its modes, its gait) from the seed alone; ``rng``
draws the fine detail. Every role starts with a contact at sample 0, so its
first audible sample lands on the event time. A part that is struck again (a
horse's hoof, a pawl, a latch) keeps its modes (``_desk_hit`` with a fixed
``mseed``), so a repeat is the same object again.

The impact levels and decays were set against the impact classes of ESC-50
(footsteps, door_wood_knock, door_wood_creaks, mouse_click, can_opening,
keyboard_typing), measured onset by onset; none of its audio is used.
"""

from __future__ import annotations

import numpy as np

from .dsp import LN1000, TAU, bandlimit, db_to_gain
from .foley import _fftconv, _modes_ir, _norm, _smooth, _step_env
from .natural import _bounces, _desk_add, _desk_hit, _hann_env, _n

ROLES = (
    "hooves",
    "bow_shot",
    "arrow_hit",
    "gun_reload",
    "shell_drop",
    "sword_draw",
    "chest_open",
    "lever_pull",
    "body_fall",
    "landing",
)

VARIANTS = {
    "hooves": "seed % 4 = 0 gallop on dirt, 1 canter on grass, 2 trot on cobbles, 3 gallop on a stone road",
    "bow_shot": "seed % 4 = 0 recurve bow, 1 longbow, 2 compound bow, 3 crossbow",
    "arrow_hit": "seed % 4 = 0 into a wooden post, 1 into a straw target, 2 into a tree, 3 into a wooden shield",
    "gun_reload": "seed % 4 = 0 pistol (magazine and slide), 1 rifle (magazine and charging handle), "
                  "2 pump shotgun (two shells and the pump), 3 bolt-action rifle",
    "shell_drop": "seed % 4 = 0 one pistol casing, 1 rifle casings, 2 shotgun hulls, 3 a burst's worth of brass",
    "sword_draw": "seed % 4 = 0 from a steel scabbard, 1 from a leather sheath, 2 a quick draw, 3 a slow draw",
    "chest_open": "seed % 4 = 0 latch, creak, lid open, 1 locked (rattle, unlock, open), 2 lid slammed shut, "
                  "3 a heavy old chest",
    "lever_pull": "seed % 4 = 0 ratchet lever, 1 rusty lever, 2 lever then chain machinery, 3 a heavy switch thrown",
    "body_fall": "seed % 4 = 0 on a wooden floor, 1 on concrete, 2 on dirt, 3 in armour on stone; "
                 "seed // 4 % 2 = falls forward (knees first) or back",
    "landing": "seed % 4 = 0 on concrete, 1 on a wooden floor, 2 on gravel, 3 on dirt and grass",
}

PARAMS: dict[str, dict[str, float]] = {
    "hooves": dict(width=0.4, reverb=0.12, reverb_decay=0.7),
    "bow_shot": dict(width=0.3, reverb=0.12, reverb_decay=0.7),
    "arrow_hit": dict(width=0.3, reverb=0.12, reverb_decay=0.7),
    "gun_reload": dict(width=0.3, reverb=0.08, reverb_decay=0.4),
    "shell_drop": dict(width=0.4, reverb=0.14, reverb_decay=0.6),
    "sword_draw": dict(width=0.3, reverb=0.14, reverb_decay=0.9),
    "chest_open": dict(width=0.3, reverb=0.18, reverb_decay=0.8),
    "lever_pull": dict(width=0.4, reverb=0.28, reverb_decay=1.5),
    "body_fall": dict(width=0.4, reverb=0.16, reverb_decay=0.7),
    "landing": dict(width=0.3, reverb=0.16, reverb_decay=0.6),
}

# Ringing brass and a ringing blade are lines by nature (see natural.TONAL).
TONAL = ("shell_drop", "sword_draw")


# -- helpers -----------------------------------------------------------------


def _put(dst: np.ndarray, sr: int, at: float, rise: float, tau: float, length: float, a: float) -> None:
    """Add a short envelope (raised-cosine rise, exponential fall) at `at` s."""
    s, e = _step_env(len(dst), sr, at, rise, tau, length)
    if len(e):
        dst[s : s + len(e)] += a * e


def _noise(rng: np.random.Generator, env: np.ndarray, sr: int, lo, hi, order: int = 2) -> np.ndarray:
    """White noise shaped by `env`, then band-limited once over the clip."""
    return bandlimit(rng.standard_normal(len(env)) * env, sr, lo, hi, order=order)


def _add(out: np.ndarray, sr: int, at: float, g: np.ndarray, a: float = 1.0) -> None:
    _desk_add(out, int(round(at * sr)), g, a)


def _crunch(rng: np.random.Generator, env: np.ndarray, sr: int, density: float, lo: float, hi: float) -> np.ndarray:
    """Many tiny impacts (gravel, soil, straw) at `density` per second, each
    scaled by `env` at its time: a granular crackle that follows the load."""
    n = len(env)
    cnt = max(1, int(density * n / sr))
    idx = rng.integers(0, n, cnt)
    amp = env[idx] * rng.uniform(0.2, 1.0, cnt) ** 2
    g = np.zeros(n)
    np.add.at(g, idx, amp * rng.choice((-1.0, 1.0), cnt))
    return bandlimit(g, sr, lo, hi, order=2)


def _early(x: np.ndarray, sr: int, crng: np.random.Generator, first: float, span: float, lvl: float,
           taps: int = 10, hi: float = 4000.0) -> np.ndarray:
    """`x` plus a few darkened early reflections (walls, the ground): a place."""
    n = len(x)
    er = np.zeros(n)
    for _ in range(taps):
        d = int(crng.uniform(first, first + span) * sr)
        if d < n:
            er[d:] += crng.uniform(0.4, 1.0) * lvl * x[: n - d]
    return x + bandlimit(er, sr, 80.0, hi, order=2)


def _metal(sr, rng, length, band, t60, mseed, count=10, contact=0.00005, body=None):
    """A small hard metal part struck (a pawl, a latch, a slide stop)."""
    return _desk_hit(sr, rng, length, band, t60, count=count, contact=contact, noise=1.0, noise_tau=0.00025,
                     mseed=mseed, body=body)


def _stick_slip(sr: int, crng: np.random.Generator, length: float, rate0: float, spread: float,
                wobble: float = 1.5, shape: float = 0.6) -> np.ndarray:
    """A friction joint (a hinge, a pivot) turning: the surfaces stick, then
    slip, `rate0`..`rate0 + spread` times a second (the pitch of the creak),
    the rate wandering as the load and the speed do. Returns the train of
    slips (a force), starting with one at sample 0."""
    k = max(2, int(length * sr))
    t = np.arange(k) / sr
    act = np.sin(np.pi * np.clip(t / length, 0.0, 1.0)) ** shape
    rate = rate0 + spread * _smooth(crng, k, sr, wobble)
    ph = np.cumsum(rate) / sr
    idx = np.nonzero(np.diff(np.floor(ph)) > 0)[0]
    slips = np.zeros(k)
    slips[0] = crng.uniform(0.6, 1.0)
    slips[idx] = act[idx] * crng.uniform(0.6, 1.0, len(idx))
    return slips


# -- hooves --------------------------------------------------------------------


def _hooves(ev, sr, rng, crng, p, seed):
    """A horse moving (no voice). A horse is about half a tonne on four
    hooves; each hoof is a hollow keratin capsule, and a shod one has a steel
    shoe nailed under it. The gait is the rhythm. A gallop is four beats (the
    two hind feet, then the two fore, ~70 ms apart) and then a moment with
    all four off the ground, ~2.3 strides a second: ba-da-da-dum, rest. A
    canter is three beats (one hind, a diagonal pair landing almost
    together, the leading fore) and a rest, ~1.6 strides a second. A trot is
    two beats, the diagonal pairs, each pair a doublet a few tens of ms apart:
    clip-clop. On stone each footfall is a hollow knock of the hoof (0.4-2.5
    kHz, a few tens of ms) with the shoe's sharp click and the weight's low
    thump; walls answer. On dirt it is a heavy dull thud (the body's weight
    into soft ground, below ~250 Hz) with clods of soil and sand thrown up; on
    grass, a softer thud and turf tearing. A gallop is a little uneven, and
    the leading fore lands hardest."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    hard = kind in (2, 3)
    if kind in (0, 3):  # gallop: hind, hind, fore, fore, suspension
        stride = crng.uniform(0.40, 0.46)
        beats = [(0.0, 0.8, 0), (0.16, 0.85, 1), (0.37, 0.8, 2), (0.53, 1.0, 3)]
    elif kind == 1:  # canter: hind, diagonal pair, leading fore, suspension
        stride = crng.uniform(0.58, 0.66)
        pair = crng.uniform(0.012, 0.03)
        beats = [(0.0, 0.85, 0), (0.24, 1.0, 1), (0.24 + pair / 0.62, 0.65, 2), (0.47, 0.9, 3)]
    else:  # trot: two diagonal pairs, each a doublet
        stride = crng.uniform(0.62, 0.72)
        s1, s2 = crng.uniform(0.015, 0.04), crng.uniform(0.015, 0.04)
        beats = [(0.0, 1.0, 0), (s1 / 0.67, 0.6, 1), (0.5, 0.95, 2), (0.5 + s2 / 0.67, 0.6, 3)]
    mb = int(crng.integers(1 << 30))
    soft_band = (crng.uniform(150, 190), crng.uniform(800, 1000))
    hard_band = (crng.uniform(380, 480), crng.uniform(2200, 2800))

    e_thud, e_crunch, e_swish, e_scrape = (np.zeros(n) for _ in range(4))
    knock, click = np.zeros(n), np.zeros(n)
    tm, k = 0.0, 0
    while tm < dur - 0.12 or k == 0:
        for off, a0, foot in beats:
            ts = tm + off * stride * (1.0 + rng.uniform(-0.04, 0.04)) if off > 0 else tm
            if ts >= dur - 0.04:
                continue
            a = a0 * db_to_gain(rng.uniform(-2.0, 1.0))
            if hard:
                _put(e_thud, sr, ts, 0.002, 0.03, 0.2, a)
                g = _desk_hit(sr, rng, 0.1, hard_band, 0.035, count=10, contact=0.00025, noise=0.5,
                              noise_tau=0.0006, mseed=mb + foot)
                _add(knock, sr, ts, g, a * rng.uniform(0.75, 1.0))
                g = _metal(sr, rng, 0.04, (2600.0, 7500.0), 0.012, mb + 10 + foot, count=8)
                _add(click, sr, ts + rng.uniform(0.0, 0.003), g, a * rng.uniform(0.3, 1.0))
                if rng.random() < 0.25:  # a shoe slips on a cobble
                    _put(e_scrape, sr, ts + 0.004, 0.006, 0.03, 0.1, a * rng.uniform(0.3, 0.7))
            else:
                _put(e_thud, sr, ts, 0.0025, 0.05 if kind == 0 else 0.04, 0.3, a)
                g = _desk_hit(sr, rng, 0.08, soft_band, 0.025, count=10, contact=0.0012, noise=0.3,
                              noise_tau=0.001, mseed=mb + foot)
                _add(knock, sr, ts, g, a)
                _put(e_crunch, sr, ts + 0.002, 0.003, 0.05 if kind == 0 else 0.03, 0.25, a)
                if kind == 1:
                    _put(e_swish, sr, ts, 0.008, 0.05, 0.2, a)
        tm += stride * rng.uniform(0.97, 1.03)
        k += 1
        if k > 40:
            break

    if hard:
        thud = _noise(rng, e_thud, sr, 35.0, 260.0)
        scrape = _noise(rng, e_scrape, sr, 800.0, 5000.0)
        mix = 1.3 * _norm(thud) + 1.0 * _norm(knock) + 0.3 * _norm(click) + 0.12 * _norm(scrape)
        mix = _early(mix, sr, crng, 0.006, 0.04, 0.2)
        p["reverb"], p["reverb_decay"] = 0.2, 0.9
    else:
        thud = _noise(rng, e_thud, sr, 30.0, 200.0)
        soil = _crunch(rng, e_crunch, sr, 2500.0, 350.0, 4500.0)
        mix = 2.0 * _norm(thud) + 0.55 * _norm(knock) + (0.45, 0.25)[kind] * _norm(soil)
        if kind == 1:
            mix = mix + 0.25 * _norm(_noise(rng, e_swish, sr, 700.0, 4000.0))
        mix = _early(mix, sr, crng, 0.01, 0.03, 0.06)
        p["reverb"], p["reverb_decay"] = 0.08, 0.5
    return mix, _early(mix, sr, crng, 0.003, 0.015, 0.12)


# -- bow and arrow -------------------------------------------------------------


def _bow_shot(ev, sr, rng, crng, p, seed):
    """An arrow loosed. Released, the string flies forward and is stopped
    by the limbs (or by the archer's bracer): a sharp, woody thwack. The
    stopped string then thrums at its own pitch (~80-230 Hz with a few
    harmonics, the pitch sagging as the limbs settle) and dies in a few
    tenths of a second; the riser kicks into the hand, a low thump. The arrow
    leaves at 55-100 m/s: its fletching tears the air (a band of noise
    around 1-4 kHz, fluttering as the arrow spins) that fades and darkens
    within half a second as it flies off. A longbow is deeper and slower; a
    compound bow's cams click and its string barely rings; a crossbow is a
    trigger click, then a heavy steel-and-wood snap and a short, high
    thrum."""
    n = _n(ev, sr)
    kind = seed % 4
    mb = int(crng.integers(1 << 30))
    out = np.zeros(n)
    t0 = 0.0
    if kind == 3:  # the trigger lets the string go
        trig = _metal(sr, rng, 0.04, (1800.0, 3500.0), 0.02, mb + 3, body=(300.0, 2000.0, 0.03, 8, 0.4))
        trig = trig + 0.5 * _metal(sr, rng, 0.04, (3500.0, 7000.0), 0.005, mb + 8, count=24)
        _add(out, sr, 0.0, trig, 0.35)
        t0 = crng.uniform(0.004, 0.007)
    if kind == 2:  # the cams turn over
        for j, dt in enumerate((0.0, crng.uniform(0.003, 0.006))):
            cam = _metal(sr, rng, 0.03, (2000.0, 3500.0), 0.015, mb + 4 + j)
            cam = cam + 0.5 * _metal(sr, rng, 0.03, (3500.0, 7500.0), 0.005, mb + 10 + j, count=24)
            _add(out, sr, dt, cam, 0.3)
        t0 = 0.002
    band = ((350.0, 4500.0), (250.0, 3200.0), (500.0, 6000.0), (300.0, 5000.0))[kind]
    thw = _desk_hit(sr, rng, 0.06, band, 0.02, count=14, contact=0.00015, noise=1.5, noise_tau=0.0008, mseed=mb)
    _add(out, sr, t0, thw, 1.0)

    # the string's thrum
    f0 = (crng.uniform(110, 150), crng.uniform(80, 105), crng.uniform(140, 190), crng.uniform(170, 230))[kind]
    t60 = (0.28, 0.38, 0.12, 0.15)[kind]
    L = min(n, int(0.7 * sr))
    tt = np.arange(L) / sr
    ph = TAU * np.cumsum(f0 * (1.0 + 0.05 * np.exp(-tt / 0.02))) / sr
    thrum = np.zeros(L)
    for h in range(1, 16):
        if h * f0 > 3500.0:
            break
        thrum += h ** -1.1 * np.sin(h * ph + crng.uniform(0, TAU)) * np.exp(-LN1000 * tt / (t60 / h ** 0.5))
    thrum *= 1.0 - np.exp(-tt / 0.001)
    _add(out, sr, t0, _norm(thrum), (0.45, 0.55, 0.2, 0.3)[kind])

    # the riser kicks into the hand
    e = np.zeros(n)
    _put(e, sr, t0, 0.002, (0.025, 0.035, 0.02, 0.03)[kind], 0.15, 1.0)
    out += (0.5, 0.6, 0.4, 0.6)[kind] * _norm(_noise(rng, e, sr, 40.0, 260.0))

    # the arrow flies off
    v = (65.0, 55.0, 90.0, 100.0)[kind] * crng.uniform(0.92, 1.08)
    t = np.arange(n) / sr - t0 - 0.003
    tp = np.maximum(t, 0.0)
    r = 1.0 + v * tp  # metres from the archer's ear
    # The tearing builds over ~20 ms as the fletching clears the string and
    # the riser. (A faster rise makes a 10 ms puff of hiss whose shape the
    # high-band buzz check reads as a period.)
    env = np.where(t > 0, (1.0 - np.exp(-tp / 0.02)) / r, 0.0)
    spin = crng.uniform(35.0, 60.0)
    flutter = 1.0 + 0.35 * np.sin(TAU * spin * tp)
    noise = rng.standard_normal(n)
    # The flutter (17-29 ms a turn) stays in the dark band: on the bright
    # band it would leak above 6 kHz as a periodic buzz. The bright band is
    # the tearing near the bow, broadband up to 8 kHz, gone in ~0.1 s.
    bright = bandlimit(noise * env * np.exp(-tp / 0.08), sr, 2000.0, 8000.0, order=2)
    dark = bandlimit(noise * env * flutter, sr, 600.0, 2500.0, order=2)
    fly = _norm(dark + 0.7 * bright / (np.abs(dark).max() + 1e-12) * np.abs(dark).max())
    out += (0.45, 0.4, 0.5, 0.45)[kind] * fly
    p["reverb"], p["reverb_decay"] = (0.12, 0.7) if kind != 3 else (0.16, 0.8)
    return out, _early(out, sr, crng, 0.003, 0.02, 0.12)


def _arrow_hit(ev, sr, rng, crng, p, seed):
    """An arrow striking home. The point punches in (a tiny, very short,
    bright crack), then the shaft's momentum is given up into the target in
    a few ms: a solid thock of the target's own modes (bright and ringing in
    a seasoned post or a wooden shield, deep and short in a living tree,
    dull with a crunch of straw in a butt). Stuck fast, the shaft quivers as
    a cantilever, ~45-75 Hz, rattling in its hole and buzzing the fletching
    for a few tenths of a second, with its second bending mode (~6x) a faint
    hollow tone."""
    n = _n(ev, sr)
    kind = seed % 4
    mb = int(crng.integers(1 << 30))
    out = np.zeros(n)
    tip = _metal(sr, rng, 0.03, (1500.0, 7000.0), 0.006, mb, count=10)
    _add(out, sr, 0.0, tip, (0.55, 0.25, 0.45, 0.55)[kind])
    band = ((250.0, 2400.0), (90.0, 600.0), (140.0, 1200.0), (180.0, 1600.0))[kind]
    t60 = (0.06, 0.04, 0.04, 0.1)[kind]
    body = _desk_hit(sr, rng, 0.4, band, t60, count=16, contact=(0.0003, 0.002, 0.0004, 0.0003)[kind],
                     noise=(0.8, 0.3, 0.6, 0.8)[kind], noise_tau=0.0008, mseed=mb + 1)
    _add(out, sr, 0.0005, body, 1.0)
    e = np.zeros(n)
    _put(e, sr, 0.0, 0.0015, (0.03, 0.05, 0.04, 0.035)[kind], 0.2, 1.0)
    out += (0.45, 0.9, 0.7, 0.5)[kind] * _norm(_noise(rng, e, sr, 40.0, 260.0))
    if kind == 1:  # straw crushed and rustling
        ec = np.zeros(n)
        _put(ec, sr, 0.001, 0.003, 0.07, 0.35, 1.0)
        out += 0.55 * _norm(_crunch(rng, ec, sr, 4000.0, 1000.0, 6000.0))

    # the shaft quivering in the hole
    fq = crng.uniform(45.0, 75.0)
    tau = crng.uniform(0.1, 0.2)
    t = np.arange(n) / sr - 0.004
    tp = np.maximum(t, 0.0)
    env = np.where(t > 0, np.exp(-tp / tau) * (1.0 - np.exp(-tp / 0.004)), 0.0)
    rattle = (0.5 + 0.5 * np.sin(TAU * fq * tp)) ** 3
    buzz = bandlimit(rng.standard_normal(n) * env * rattle, sr, 300.0, 1800.0, order=4)
    tone = np.sin(TAU * 6.27 * fq * crng.uniform(0.97, 1.03) * tp) * np.where(t > 0, np.exp(-tp / (0.5 * tau)), 0.0)
    tone *= 1.0 - np.exp(-tp / 0.003)
    q = (0.3, 0.12, 0.25, 0.3)[kind]
    out += q * _norm(buzz) + 0.4 * q * tone
    p["reverb"], p["reverb_decay"] = ((0.14, 0.7), (0.1, 0.6), (0.1, 0.6), (0.14, 0.7))[kind]
    return out, _early(out, sr, crng, 0.003, 0.02, 0.12)


# -- guns ---------------------------------------------------------------------


def _gun_reload(ev, sr, rng, crng, p, seed):
    """A firearm reloaded by hand. Every sound is steel on steel or steel on
    polymer, inside a frame that rings briefly: small parts (a magazine
    catch, a slide stop, a shell latch) are short bright clicks (2-8 kHz,
    a few tens of ms); a part driven home by a spring or a hand (a magazine
    seated, a slide or a bolt slamming forward, a pump racked) is a louder,
    fuller clack that rings the whole frame. Between them parts slide on
    rails: a dry friction hiss. The hands set the rhythm. A pistol: catch,
    magazine out, new magazine slapped in, slide pulled and let go. A rifle:
    the same with a charging handle and a heavier bolt slam. A pump shotgun:
    two shells thumbed into the tube, then the pump racked back and forth,
    chk-chk. A bolt action: lift, pull (the spent case flicks out; its ring
    on the floor is shell_drop's), push, turn down."""
    n = _n(ev, sr)
    kind = seed % 4
    mb = int(crng.integers(1 << 30))
    sp = crng.uniform(0.9, 1.1)  # the hands' pace
    out = np.zeros(n)
    fr_metal, fr_poly = np.zeros(n), np.zeros(n)
    frame = ((300.0, 2000.0, 0.03, 10, 0.5), (200.0, 1600.0, 0.05, 12, 0.6),
             (150.0, 1200.0, 0.07, 14, 0.8), (150.0, 1400.0, 0.08, 14, 0.7))[kind]

    def click(at, a, part, lo=1800.0):
        g = _metal(sr, rng, 0.06, (lo, 3500.0), 0.02, mb + part, body=frame[:4] + (0.35,))
        # steel is lossy up high: above 3.5 kHz the part only cracks, it does not ring
        g = g + 0.5 * _metal(sr, rng, 0.06, (3500.0, 8500.0), 0.005, mb + 70 + part, count=24)
        _add(out, sr, at * sp, g, a * rng.uniform(0.85, 1.0))

    def clack(at, a, part):
        g = _desk_hit(sr, rng, 0.14, (600.0, 3500.0), 0.045, count=16, contact=0.0001, noise=1.2,
                      noise_tau=0.0005, mseed=mb + part, body=frame)
        g = g + 0.35 * _desk_hit(sr, rng, 0.14, (3500.0, 8500.0), 0.006, count=30, contact=0.0001, noise=1.2,
                                 noise_tau=0.0003, mseed=mb + 50 + part)
        _add(out, sr, at * sp, g, a * rng.uniform(0.85, 1.0))

    def slide(at, length, a, metal=True):
        e = _hann_env(n, int(at * sp * sr), max(2, int(length * sp * sr)), rise=0.35)
        (fr_metal if metal else fr_poly)[:] += a * e

    if kind == 0:  # pistol
        click(0.0, 0.6, 1)
        slide(0.01, 0.08, 0.3, metal=False)
        slide(0.5, 0.06, 0.35, metal=False)
        clack(0.56, 1.0, 2)
        click(0.565, 0.4, 3)
        slide(0.82, 0.07, 0.4)
        click(0.89, 0.55, 4)
        slide(0.93, 0.03, 0.3)
        clack(0.96, 1.0, 5)
    elif kind == 1:  # rifle
        click(0.0, 0.6, 1)
        slide(0.02, 0.1, 0.35)
        for j in range(int(crng.integers(3, 6))):  # rounds shifting in the magazine
            click(crng.uniform(0.04, 0.15), 0.12, 10 + j, lo=2500.0)
        slide(0.55, 0.06, 0.35)
        clack(0.62, 1.0, 2)
        click(0.625, 0.45, 3)
        click(0.92, 0.4, 4)
        slide(0.93, 0.09, 0.5)
        clack(1.03, 0.7, 5)
        slide(1.12, 0.03, 0.35)
        clack(1.15, 1.0, 6)
        click(1.16, 0.3, 7)
    elif kind == 2:  # pump shotgun
        for j, at in enumerate((0.0, 0.33)):
            click(at, 0.5, 1)
            slide(at + 0.005, 0.05, 0.3, metal=False)
            clack(at + 0.06, 0.55, 2)
        slide(0.72, 0.07, 0.5)
        clack(0.8, 1.0, 3)
        click(0.805, 0.4, 4)
        slide(0.86, 0.06, 0.45)
        clack(0.93, 1.0, 5)
    else:  # bolt action
        click(0.0, 0.7, 1)
        slide(0.03, 0.12, 0.45)
        clack(0.16, 0.8, 2)
        slide(0.42, 0.1, 0.45)
        clack(0.53, 0.9, 3)
        click(0.62, 0.8, 4)
    metal = _noise(rng, fr_metal, sr, 1500.0, 7000.0)
    poly = _noise(rng, fr_poly, sr, 400.0, 3000.0)
    mono = _norm(out) + 0.18 * _norm(metal) + 0.15 * _norm(poly)
    return mono, _early(mono, sr, crng, 0.002, 0.012, 0.1)


def _casing(sr, rng, crng, length, f1, t60, rest, first_gap, hull=False):
    """One casing dropped on a hard floor, `length` s, peak 1. It lands on
    its rim and bounces, end over end (base, mouth, base...), each landing
    ringing the casing's modes (a thin brass tube: a few inharmonic lines,
    ringing for tenths of a second) and ticking the floor; restitution ~0.55,
    so the bounces come quicker and softer. Then it rolls on its side,
    unevenly (its neck is narrower than its base), the contacts slowing and
    fading until it stops. A shotgun hull is a plastic tube on a brass head:
    a dull tock and a short clink, few bounces, a hollow roll."""
    k = max(64, int(length * sr))
    ex_a, ex_b, ex_r = np.zeros(k), np.zeros(k), np.zeros(k)
    floor = np.zeros(k)
    times = _bounces(first_gap, rest, 9, crng)
    a = 1.0
    last = 0.0
    for i, tb in enumerate(times):
        j = int(tb * sr)
        if j >= k - 10:
            break
        (ex_a if i % 2 == 0 else ex_b)[j] += a * crng.uniform(0.7, 1.0)
        floor[j] += a
        last = tb
        a *= crng.uniform(0.5, 0.65)
    # rolling: contacts slowing from ~50/s, fading out
    t_roll = last + 0.01
    L = crng.uniform(0.25, 0.55) * (1.4 if hull else 1.0)
    tm = t_roll
    while tm < min(t_roll + L, length - 0.02):
        u = (tm - t_roll) / L
        j = int(tm * sr)
        ex_r[j] += 0.25 * a * (1.0 - u) * crng.uniform(0.3, 1.0)
        floor[j] += 0.15 * a * (1.0 - u)
        tm += 1.0 / (50.0 - 35.0 * u) * crng.uniform(0.6, 1.4)
    if hull:
        freqs = f1 * np.array((1.0, 1.6, 2.3))
        ir_a = _modes_ir(freqs, (0.06, 0.04, 0.03), (1.0, 0.5, 0.3), sr, k)
        brass = f1 * 2.6 * np.array((1.0, 1.43, 2.09))
        ir_b = 0.6 * _modes_ir(brass, (0.12, 0.09, 0.07), (1.0, 0.5, 0.4), sr, k)
        m = max(len(ir_a), len(ir_b))
        ir_a = np.pad(ir_a, (0, m - len(ir_a))) + 0.6 * np.pad(ir_b, (0, m - len(ir_b)))
    else:
        freqs = f1 * np.array((1.0, 1.43, 2.09, 2.67)) * (1.0 + crng.uniform(-0.01, 0.01, 4))
        freqs = freqs[freqs < 9500.0]
        t60s = t60 * np.array((1.0, 0.8, 0.6, 0.5))[: len(freqs)]
        # thin brass: the partials above ~6 kHz die within a few tens of ms
        t60s = np.where(freqs > 5800.0, np.minimum(t60s, 0.05), t60s)
        ir_a = _modes_ir(freqs, t60s, np.array((1.0, 0.5, 0.6, 0.3))[: len(freqs)], sr, k)
        ir_b = _modes_ir(freqs, t60s, np.array((0.6, 1.0, 0.4, 0.5))[: len(freqs)], sr, k)
    ring = _fftconv(ex_a + ex_r, ir_a, k) + _fftconv(ex_b, ir_b, k)
    tick = _fftconv(floor, _desk_hit(sr, rng, 0.02, (1200.0, 6000.0), 0.006, count=10, contact=0.00005,
                                    noise=1.0, noise_tau=0.0002), k)
    y = _norm(ring) + (0.7 if hull else 0.35) * _norm(tick)
    f = max(2, k // 20)
    y[-f:] *= 0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, f))
    return _norm(y)


def _shell_drop(ev, sr, rng, crng, p, seed):
    """Spent brass on a hard floor (see `_casing` for one casing). A pistol
    casing is small and high (its ring ~4-5 kHz); a rifle casing longer and
    lower (~3 kHz) and rings longer; a shotgun hull is dull plastic on a
    brass head. A burst of fire throws a casing every ~0.1 s, so the brass
    lands as a shower of overlapping tinkles, each casing a little
    different."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    out = np.zeros(n)
    if kind == 0:
        drops = [(0.0, crng.uniform(4200, 5200), 0.35, 1.0, False)]
    elif kind == 1:
        drops = [(0.0, crng.uniform(2800, 3500), 0.5, 1.0, False)]
        for _ in range(int(crng.integers(1, 3))):
            drops.append((crng.uniform(0.08, 0.3), crng.uniform(2800, 3500), 0.5, crng.uniform(0.6, 0.9), False))
    elif kind == 2:
        drops = [(0.0, crng.uniform(1100, 1400), 0.06, 1.0, True)]
        if crng.random() < 0.6:
            drops.append((crng.uniform(0.25, 0.45), crng.uniform(1100, 1400), 0.06, 0.8, True))
    else:
        drops = [(0.0, crng.uniform(4000, 5200), 0.35, 1.0, False)]
        tm = 0.0
        for _ in range(int(crng.integers(5, 9))):
            tm += crng.uniform(0.05, 0.11)
            drops.append((tm, crng.uniform(3800, 5400), 0.35, crng.uniform(0.5, 1.0), False))
    for at, f1, t60, a, hull in drops:
        if at >= dur - 0.05:
            continue
        rest = 0.4 if hull else crng.uniform(0.52, 0.62)
        gap = crng.uniform(0.07, 0.1) if hull else crng.uniform(0.1, 0.16)
        g = _casing(sr, rng, crng, min(1.6, dur - at), f1, t60, rest, gap, hull)
        _add(out, sr, at, g, a)
    p["reverb"], p["reverb_decay"] = 0.14, 0.6
    return out, _early(out, sr, crng, 0.003, 0.02, 0.12)


# -- swords --------------------------------------------------------------------


def _sword_draw(ev, sr, rng, crng, p, seed):
    """A sword drawn. The guard leaves the scabbard's mouth with a small
    click; then the blade slides out against the throat of the scabbard.
    That friction is a broadband stick-slip scrape whose rate rises with the
    speed of the draw, and it rings the blade itself: a long steel bar, its
    bending modes inharmonic (~1 : 2.76 : 5.40 : 8.93 : 13.3, each split in
    two close lines that beat), so the scrape is coloured into the bright
    shiing, and the point of contact runs up the blade, so the colour rises.
    When the tip leaves the throat the blade rings on, free, for a second or
    more. A steel-lined scabbard is bright and rings; a leather sheath is a
    soft dry hiss, and the ring is faint."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    mb = int(crng.integers(1 << 30))
    T = (crng.uniform(0.3, 0.42), crng.uniform(0.32, 0.45), crng.uniform(0.15, 0.22), crng.uniform(0.6, 0.85))[kind]
    T = min(T, 0.6 * dur)
    t = np.arange(n) / sr
    u = np.clip((t - 0.004) / T, 0.0, 1.0)
    v = np.where((t > 0.004) & (t < 0.004 + T), np.sin(np.pi * u) ** 0.8, 0.0)

    # the blade
    f1 = crng.uniform(230.0, 330.0)
    ratios = np.array((1.0, 2.76, 5.40, 8.93, 13.34, 18.64, 24.8, 31.9))
    freqs, t60s, gains = [], [], []
    for j, r in enumerate(ratios):
        f = f1 * r * crng.uniform(0.985, 1.015)
        if f > 9500.0:
            break
        # the pair beats at most 3-12 times a second: a faster beat on the high modes is a buzz
        for split in (1.0, 1.0 + min(crng.uniform(0.003, 0.009), crng.uniform(3.0, 12.0) / f)):
            freqs.append(f * split)
            # steel damps its highest modes fastest: a long clean line above 6 kHz is a whistle
            t60s.append(min(2.2 / r ** 0.35, 0.4) if f > 6000.0 else 2.2 / r ** 0.35)
            gains.append((0.25, 0.5, 0.9, 1.0, 0.9, 0.7, 0.5, 0.35)[j] * crng.uniform(0.7, 1.0))
    ir = _modes_ir(freqs, t60s, gains, sr, n)

    leather = kind == 1
    slips = np.zeros(n)
    rate = 300.0 + 1500.0 * v
    ph = np.cumsum(rate) / sr
    idx = np.nonzero(np.diff(np.floor(ph)) > 0)[0]
    slips[idx] = v[idx] ** 1.5 * rng.uniform(0.3, 1.0, len(idx))
    grit = rng.standard_normal(n) * v ** 1.5
    exc = bandlimit(grit + 2.0 * slips, sr, 1500.0, 9000.0, order=2)
    # the tip leaves the throat
    ex_end = np.zeros(n)
    je = int((0.004 + T) * sr)
    if je < n:
        ex_end[je] = 1.0
    exc_n = _norm(exc) + (0.15 if leather else 0.6) * ex_end
    ring = _fftconv(exc_n, ir, n)
    # the scrape heard directly, brightening as the contact runs up the blade
    noise = rng.standard_normal(n)
    if leather:
        direct = bandlimit(noise * v ** 1.2, sr, 400.0, 3500.0, order=2)
    else:
        lo = bandlimit(noise * v ** 1.5 * (1.0 - u), sr, 1500.0, 4000.0, order=2)
        hi = bandlimit(noise * v ** 1.5 * u, sr, 3500.0, 9000.0, order=2)
        direct = lo + hi
    start = _metal(sr, rng, 0.05, (1500.0, 7000.0) if not leather else (500.0, 3000.0), 0.03, mb)
    out = np.zeros(n)
    _add(out, sr, 0.0, start, 1.0)
    if leather:
        mono = 0.35 * out + 1.0 * _norm(direct) + 0.25 * _norm(ring)
    else:
        mono = 0.3 * out + 0.45 * _norm(direct) + 1.0 * _norm(ring)
    p["reverb"], p["reverb_decay"] = 0.14, 0.9
    return mono, _early(mono, sr, crng, 0.003, 0.02, 0.12)


# -- chests and levers ---------------------------------------------------------


def _creak(sr, rng, crng, length, rate0, spread, f_body, hinge_f, wobble=1.5):
    """A hinge turning under a wooden lid: stick-slip (`_stick_slip`) into
    the lid's modes and the iron hinge's own squeal, and a little grit."""
    slips = _stick_slip(sr, crng, length, rate0, spread, wobble)
    k = len(slips)
    wood = _fftconv(slips, _modes_ir(f_body * np.array((1.0, 1.9, 2.7, 3.8, 5.2)),
                                     (0.04, 0.03, 0.025, 0.018, 0.012), (1, 0.7, 0.5, 0.35, 0.2), sr, k), k)
    hinge = _fftconv(slips, _modes_ir(hinge_f * np.array((1.0, 2.3, 3.1)), (0.03, 0.02, 0.015), (1, 0.5, 0.3),
                                      sr, k), k)
    grit = bandlimit(slips * rng.standard_normal(k), sr, 1500.0, 4500.0, order=4)
    # a creak is a low, periodic sound (ESC-50 creaks: half the energy below
    # ~1.5 kHz); keep its slip train from repeating as a buzz above 6 kHz
    return _norm(bandlimit(_norm(wood) + 0.45 * _norm(hinge) + 0.15 * _norm(grit), sr, None, 4000.0, order=4))


def _chest_open(ev, sr, rng, crng, p, seed):
    """A wooden chest. The hasp is a small iron latch on a hollow wooden
    box: a bright click that the box answers. The lid swings on iron hinges:
    a creak (stick-slip in the hinge, 40-150 slips a second, through the
    lid's wooden modes and the hinge's squeal), slow and wandering as the lid
    is lifted. At the top the lid falls back against its stay or the wall: a
    hollow wooden thump, the box booming low (~80-700 Hz). Locked, the latch
    rattles in the hand before the lock's bolt clunks back. Slammed, the lid
    falls fast (a short creak rising in pitch as it speeds up) and the whole
    box booms, the hasp clattering. An old heavy chest creaks lower and
    longer."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    mb = int(crng.integers(1 << 30))
    out = np.zeros(n)
    box = (150.0, 1000.0, 0.06, 12, 0.7)

    def latch(at, a, part=0):
        if at < dur - 0.02:
            # an iron latch on wood: a blunt contact, no hard tick above 6 kHz
            g = _metal(sr, rng, 0.09, (1100.0, 3600.0), 0.035, mb + part, contact=0.00015, body=box)
            _add(out, sr, at, g, a)

    def thump(at, a, t60=0.12):
        if at >= dur - 0.05:
            return
        g = _desk_hit(sr, rng, 0.4, (80.0, 700.0), t60, count=18, contact=0.003, noise=0.4, noise_tau=0.002,
                      mseed=mb + 5)
        _add(out, sr, at, g, a)
        e = np.zeros(n)
        _put(e, sr, at, 0.003, 0.04, 0.25, 1.0)
        out[:] += 0.6 * a * _norm(_noise(rng, e, sr, 35.0, 220.0))

    def creak(at, length, rate0, spread, a, f_body, hinge_f):
        length = min(length, dur - at - 0.05)
        if length > 0.05:
            _add(out, sr, at, _creak(sr, rng, crng, length, rate0, spread, f_body, hinge_f), a)
        return at + max(length, 0.0)

    fb, fh = crng.uniform(380, 480), crng.uniform(900, 1300)
    if kind == 0:
        latch(0.0, 0.7)
        latch(crng.uniform(0.03, 0.06), 0.4, 1)
        end = creak(0.15, crng.uniform(0.6, 0.9), crng.uniform(70, 100), 40.0, 0.55, fb, fh)
        thump(end + 0.02, 0.6)
        latch(end + 0.05, 0.15, 1)
    elif kind == 1:
        tm = 0.0
        for j in range(int(crng.integers(3, 6))):
            latch(tm, crng.uniform(0.5, 0.8), j % 2)
            tm += crng.uniform(0.07, 0.12)
        g = _desk_hit(sr, rng, 0.15, (300.0, 3500.0), 0.06, count=14, contact=0.0003, noise=0.8,
                      noise_tau=0.0008, mseed=mb + 7, body=box)
        _add(out, sr, tm + 0.12, g, 0.9)  # the bolt clunks back
        latch(tm + 0.25, 0.5, 1)
        end = creak(tm + 0.38, crng.uniform(0.6, 0.8), crng.uniform(70, 100), 40.0, 0.55, fb, fh)
        thump(end + 0.02, 0.55)
    elif kind == 2:
        L = crng.uniform(0.18, 0.25)
        slips = _stick_slip(sr, crng, L, 50.0, 0.0, shape=0.3)
        # the lid speeds up as it falls: re-time the slips on a rising rate
        k = len(slips)
        tt = np.arange(k) / sr
        rate = 40.0 + 260.0 * (tt / L) ** 1.5
        ph = np.cumsum(rate) / sr
        idx = np.nonzero(np.diff(np.floor(ph)) > 0)[0]
        slips = np.zeros(k)
        slips[0] = 0.8
        slips[idx] = 0.4 + 0.6 * tt[idx] / L
        cr = _fftconv(slips, _modes_ir(fb * np.array((1.0, 1.9, 2.7, 3.8)), (0.04, 0.03, 0.025, 0.018),
                                       (1, 0.7, 0.5, 0.35), sr, k), k)
        _add(out, sr, 0.0, _norm(cr), 0.35)
        thump(L, 1.0, 0.18)
        latch(L + 0.004, 0.5, 1)
        latch(L + crng.uniform(0.03, 0.05), 0.3, 1)
        latch(L + crng.uniform(0.07, 0.1), 0.15, 1)
        thump(L + crng.uniform(0.07, 0.1), 0.3, 0.1)
    else:
        latch(0.0, 0.7)
        latch(crng.uniform(0.15, 0.22), 0.65, 1)
        end = creak(0.35, crng.uniform(1.0, 1.3), crng.uniform(35, 50), 25.0, 0.6, crng.uniform(250, 330),
                    crng.uniform(600, 800))
        thump(end + 0.02, 0.8, 0.16)
    p["reverb"], p["reverb_decay"] = 0.18, 0.8
    return out, _early(out, sr, crng, 0.003, 0.02, 0.12)


def _lever_pull(ev, sr, rng, crng, p, seed):
    """A heavy iron lever. A hand takes the handle (a dull knock), then
    pulls it through its arc. A ratchet's pawl drops off tooth after tooth
    (a bright click each, 10-25 a second, the same click each time, ringing
    the mechanism's housing); a rusty pivot groans instead, stick-slip at
    50-100 Hz through the iron's low modes and a high squeal. At the end of
    its travel the lever hits its stop: a heavy metal clunk with a ringing
    clank and loose parts rattling after. Some levers work a mechanism: a
    chain runs through its guides (a dense rattle of links), gears grind,
    and something heavy lands far off. A big switch is thrown in one
    movement and lands with a loud clunk."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    mb = int(crng.integers(1 << 30))
    out = np.zeros(n)
    housing = (150.0, 1200.0, 0.12, 14, 0.8)
    grip = _desk_hit(sr, rng, 0.05, (300.0, 2500.0), 0.02, count=10, contact=0.0004, noise=0.5,
                     noise_tau=0.0005, mseed=mb)
    _add(out, sr, 0.0, grip, 0.35)
    T = (crng.uniform(0.45, 0.7), crng.uniform(0.6, 0.9), crng.uniform(0.45, 0.7), crng.uniform(0.12, 0.18))[kind]
    T = min(T, 0.45 * dur)
    t0 = 0.03
    t_end = t0 + T
    t = np.arange(n) / sr
    u = np.clip((t - t0) / T, 0.0, 1.0)
    v = np.where((t > t0) & (t < t_end), np.sin(np.pi * u) ** 0.7, 0.0)

    if kind in (0, 2):  # the pawl over the teeth
        teeth = int(crng.integers(8, 14))
        disp = np.cumsum(v)
        disp = disp / max(disp[-1], 1e-12) * teeth
        idx = np.nonzero(np.diff(np.floor(disp)) > 0)[0]
        for j in idx:
            g = _metal(sr, rng, 0.08, (1500.0, 3500.0), 0.03, mb + 1, body=housing[:4] + (0.6,))
            _add(out, sr, j / sr, g, rng.uniform(0.5, 0.8))
    g_amt = (0.15, 0.7, 0.15, 0.1)[kind]
    L = T
    slips = _stick_slip(sr, crng, L, (60.0, 45.0, 60.0, 80.0)[kind], (30.0, 50.0, 30.0, 20.0)[kind], wobble=2.0)
    k = len(slips)
    f_iron = crng.uniform(160.0, 260.0)
    groan = _fftconv(slips, _modes_ir(f_iron * np.array((1.0, 2.3, 3.9, 5.6)), (0.06, 0.05, 0.04, 0.03),
                                      (1, 0.7, 0.5, 0.3), sr, k), k)
    if kind == 1:
        groan = _norm(groan) + 0.4 * _norm(_fftconv(slips, _modes_ir(crng.uniform(900, 1400) * np.array((1.0, 2.1)),
                                                                     (0.04, 0.03), (1, 0.4), sr, k), k))
    _add(out, sr, t0, _norm(groan), g_amt)
    fr = _noise(rng, v, sr, 300.0, 2500.0)
    out += 0.06 * _norm(fr)

    # the stop
    if t_end < dur - 0.05:
        clunk = _desk_hit(sr, rng, 0.5, (90.0, 1500.0), 0.25, count=20, contact=0.0006, noise=0.8,
                          noise_tau=0.001, mseed=mb + 2)
        clank = _desk_hit(sr, rng, 0.8, (400.0, 3500.0), 0.45, count=12, contact=0.0002, noise=0.5,
                          noise_tau=0.0005, mseed=mb + 3)
        _add(out, sr, t_end, clunk, 1.0)
        _add(out, sr, t_end, clank, (0.4, 0.35, 0.4, 0.5)[kind])
        e = np.zeros(n)
        _put(e, sr, t_end, 0.002, 0.05, 0.3, 1.0)
        out += 0.6 * _norm(_noise(rng, e, sr, 35.0, 250.0))
        for j in range(int(crng.integers(2, 4))):
            g = _metal(sr, rng, 0.05, (1500.0, 3500.0), 0.03, mb + 20 + j, contact=0.00015)
            # above 3.5 kHz the loose parts only tick; a ringing high mode reads as a whistle
            g = g + 0.5 * _metal(sr, rng, 0.05, (3500.0, 7000.0), 0.006, mb + 40 + j, count=24, contact=0.00015)
            _add(out, sr, t_end + crng.uniform(0.02, 0.14), g, rng.uniform(0.1, 0.25))
    if kind == 2 and t_end + 0.1 < dur - 0.2:  # the chain runs and gears turn
        c0 = t_end + 0.08
        c1 = min(dur - 0.15, c0 + crng.uniform(0.8, 1.2))
        tm = c0
        while tm < c1:
            w = np.sin(np.pi * (tm - c0) / (c1 - c0)) ** 0.5
            g = _desk_hit(sr, rng, 0.04, (1500.0, 5500.0), 0.02, count=8, contact=0.00005, noise=1.0,
                          noise_tau=0.0003)
            _add(out, sr, tm, g, 0.18 * w * rng.uniform(0.3, 1.0))
            tm += rng.uniform(0.008, 0.03)
        gear = crng.uniform(12.0, 18.0)
        tm = c0
        while tm < c1:
            g = _desk_hit(sr, rng, 0.06, (400.0, 3000.0), 0.03, count=10, contact=0.0002, noise=0.5,
                          noise_tau=0.0005, mseed=mb + 30)
            _add(out, sr, tm, g, 0.15)
            tm += 1.0 / gear
        e = _hann_env(n, int(c0 * sr), int((c1 - c0) * sr), rise=0.2)
        out += 0.08 * _norm(_noise(rng, e, sr, 150.0, 1200.0))
        far = _desk_hit(sr, rng, 0.6, (60.0, 600.0), 0.3, count=16, contact=0.002, noise=0.3, noise_tau=0.002,
                        mseed=mb + 31)
        _add(out, sr, c1, far, 0.4)
    p["reverb"], p["reverb_decay"] = ((0.28, 1.5), (0.28, 1.5), (0.32, 1.8), (0.3, 1.4))[kind]
    return out, _early(out, sr, crng, 0.004, 0.03, 0.14)


# -- bodies ----------------------------------------------------------------------


def _body_fall(ev, sr, rng, crng, p, seed):
    """A body hitting the floor. A falling body is not one impact but a
    sequence of soft, heavy ones, each a large contact spread over 10-20 ms
    (so mostly low: a thud below ~250 Hz, with a slap of flesh and cloth
    above): knees, then the hips, then the torso, the heaviest, then an arm
    slapping down and the head's dull knock, then limbs settling a beat
    later. Clothes rustle all through. The floor colours it: wooden boards
    boom and rattle, concrete is dead and gritty, dirt is a dull thump with
    soil scattering; armour adds the clatter and ring of plates and the
    jingle of mail at every contact. Falling backwards the hips and back
    land first."""
    n = _n(ev, sr)
    kind = seed % 4
    back = (seed // 4) % 2 == 1
    mb = int(crng.integers(1 << 30))
    if back:
        th = crng.uniform(0.05, 0.09)
        parts = [(0.0, 0.85, 0.05, "hip"), (th, 1.0, 0.07, "torso"), (th + crng.uniform(0.02, 0.05), 0.5, 0.0, "arm"),
                 (th + crng.uniform(0.03, 0.06), 0.35, 0.0, "head")]
    else:
        th = crng.uniform(0.04, 0.07)
        tt = th + crng.uniform(0.05, 0.09)
        parts = [(0.0, 0.65, 0.04, "knee"), (th, 0.8, 0.05, "hip"), (tt, 1.0, 0.07, "torso"),
                 (tt + crng.uniform(0.01, 0.05), 0.55, 0.0, "arm"), (tt + crng.uniform(0.04, 0.09), 0.3, 0.0, "head")]
    last = parts[-1][0]
    parts.append((last + crng.uniform(0.15, 0.25), 0.3, 0.03, "settle"))
    if crng.random() < 0.6:
        parts.append((last + crng.uniform(0.3, 0.45), 0.15, 0.03, "settle"))

    e_thud, e_slap, e_cloth, e_soil, e_mail = (np.zeros(n) for _ in range(5))
    floor, plates, out = np.zeros(n), np.zeros(n), np.zeros(n)
    for at, a, tau, part in parts:
        if part == "head":
            g = _desk_hit(sr, rng, 0.06, (300.0, 1500.0), 0.02, count=10, contact=0.0006, noise=0.3,
                          noise_tau=0.0006, mseed=mb + 9)
            _add(out, sr, at, g, a)
            if kind == 3:
                _add(plates, sr, at, _desk_hit(sr, rng, 0.3, (700.0, 3800.0), 0.2, count=12, contact=0.0001,
                                               noise=0.5, noise_tau=0.0004, mseed=mb + 8), a)
            continue
        if part == "arm":
            _put(e_slap, sr, at, 0.001, 0.012, 0.08, a)
            _put(e_thud, sr, at, 0.002, 0.02, 0.1, 0.4 * a)
        else:
            _put(e_thud, sr, at, 0.004, tau, 0.35, a)
            _put(e_slap, sr, at, 0.002, 0.02, 0.12, 0.6 * a)
        _put(e_cloth, sr, at, 0.004, 0.08, 0.3, a)
        _put(e_soil, sr, at, 0.002, 0.06, 0.3, a)
        _put(e_mail, sr, at, 0.002, 0.08, 0.3, a)
        if kind == 0:
            g = _desk_hit(sr, rng, 0.4, (70.0, 450.0), 0.15, count=16, contact=0.004, noise=0.3, noise_tau=0.002,
                          mseed=mb)
            _add(floor, sr, at, g, a)
        if kind == 3:
            g = _desk_hit(sr, rng, 0.4, (500.0, 3800.0), 0.18, count=14, contact=0.0002, noise=0.8,
                          noise_tau=0.0005, mseed=mb + 1 + len(part))
            g = g + 0.3 * _desk_hit(sr, rng, 0.4, (3800.0, 8000.0), 0.01, count=24, contact=0.0001, noise=0.8,
                                    noise_tau=0.0003, mseed=mb + 20 + len(part))
            _add(plates, sr, at + rng.uniform(0.0, 0.008), g, a * rng.uniform(0.6, 1.0))
    # clothes keep moving as the body settles
    _put(e_cloth, sr, 0.0, 0.02, 0.25, 0.8, 0.5)

    lo_hi = ((35.0, 230.0), (40.0, 250.0), (30.0, 180.0), (40.0, 250.0))[kind]
    thud = _noise(rng, e_thud, sr, *lo_hi)
    # flesh and cloth have nothing above ~4 kHz; a gentler filter lets a 10 ms puff of hiss through
    slap = _noise(rng, e_slap, sr, 250.0, (2500.0, 3000.0, 1500.0, 2500.0)[kind], order=4)
    cloth = _noise(rng, e_cloth, sr, 400.0, 3500.0)
    mix = 2.0 * _norm(thud) + 0.6 * _norm(slap) + 0.18 * _norm(cloth) + 0.25 * _norm(out)
    if kind == 0:
        mix += 0.7 * _norm(floor)
    elif kind == 1:
        mix += 0.15 * _norm(_crunch(rng, e_soil, sr, 1500.0, 800.0, 5000.0))
    elif kind == 2:
        mix += 0.35 * _norm(_crunch(rng, e_soil, sr, 2500.0, 300.0, 3500.0))
    else:
        mix += 0.55 * _norm(plates) + 0.3 * _norm(_crunch(rng, e_mail, sr, 3000.0, 2500.0, 8000.0))
    first, span, lvl = ((0.004, 0.03, 0.18), (0.004, 0.03, 0.2), (0.01, 0.03, 0.06), (0.005, 0.04, 0.22))[kind]
    p["reverb"], p["reverb_decay"] = ((0.18, 0.7), (0.2, 0.8), (0.08, 0.5), (0.24, 1.1))[kind]
    return _early(mix, sr, crng, first, span, lvl), _early(mix, sr, crng, first, span, lvl)


def _landing(ev, sr, rng, crng, p, seed):
    """A player landing from a jump. Both feet hit within 5-30 ms of each
    other, with several times the force of a step: a heavy low thud (the
    body's weight, caught by the floor), the soles' slap, and a hard heel's
    click on concrete. The knees bend and take the mass a few tens of ms
    later, a second, softer, lower push. Clothes and gear compress with a
    rustle. Then the feet settle: a short scuff, sometimes a balancing step.
    Wooden floors boom and rattle under it; gravel crunches heavily (stones
    crushed and shifting, a quarter second of crackle); dirt and grass give a
    dull, damped thud with a scatter of soil."""
    n = _n(ev, sr)
    kind = seed % 4
    mb = int(crng.integers(1 << 30))
    split = crng.uniform(0.005, 0.03)
    a2 = crng.uniform(0.6, 0.95)
    e_thud, e_slap, e_click, e_scuff, e_crunch, e_cloth = (np.zeros(n) for _ in range(6))
    boom = np.zeros(n)
    for at, a in ((0.0, 1.0), (split, a2)):
        _put(e_thud, sr, at, 0.002, 0.05, 0.3, a)
        _put(e_slap, sr, at, 0.0015, 0.02, 0.12, a)
        _put(e_click, sr, at, 0.0004, 0.003, 0.02, a)
        _put(e_crunch, sr, at, 0.002, 0.07, 0.35, a)
        if kind == 1:
            g = _desk_hit(sr, rng, 0.4, (80.0, 500.0), 0.12, count=16, contact=0.003, noise=0.3, noise_tau=0.002,
                          mseed=mb)
            _add(boom, sr, at, g, a)
    _put(e_thud, sr, crng.uniform(0.025, 0.045), 0.02, 0.06, 0.25, 0.45)  # the knees take the mass
    _put(e_cloth, sr, 0.004, 0.01, 0.09, 0.35, crng.uniform(0.6, 1.0))
    _put(e_scuff, sr, 0.006, 0.01, 0.03, 0.1, 0.4)
    ts = crng.uniform(0.18, 0.32)
    _put(e_scuff, sr, ts, 0.015, 0.04, 0.15, crng.uniform(0.25, 0.5))
    if crng.random() < 0.6:  # a balancing step
        tb = ts + crng.uniform(0.04, 0.08)
        _put(e_thud, sr, tb, 0.003, 0.03, 0.15, 0.2)
        _put(e_slap, sr, tb, 0.002, 0.015, 0.08, 0.25)
        _put(e_crunch, sr, tb, 0.003, 0.05, 0.2, 0.3)
        if kind == 1:
            _add(boom, sr, tb, _desk_hit(sr, rng, 0.4, (80.0, 500.0), 0.12, count=16, contact=0.003, noise=0.3,
                                         noise_tau=0.002, mseed=mb), 0.2)

    thud = _noise(rng, e_thud, sr, 35.0, (220.0, 200.0, 200.0, 160.0)[kind])
    slap = _noise(rng, e_slap, sr, (150.0, 150.0, 150.0, 120.0)[kind], (2200.0, 2000.0, 1400.0, 1200.0)[kind], order=4)
    click = _noise(rng, e_click, sr, 1500.0, 5000.0, order=4)
    scuff = _noise(rng, e_scuff, sr, 400.0, 3500.0, order=4)
    cloth = _noise(rng, e_cloth, sr, 400.0, 3000.0, order=4)
    mix = 2.0 * _norm(thud) + 0.12 * _norm(cloth)
    if kind == 0:
        mix += 0.9 * _norm(slap) + 0.25 * _norm(click) + 0.3 * _norm(scuff)
    elif kind == 1:
        mix += 0.7 * _norm(slap) + 0.12 * _norm(click) + 0.3 * _norm(scuff) + 0.9 * _norm(boom)
    elif kind == 2:
        mix += 0.35 * _norm(slap) + 0.2 * _norm(scuff)
        grav = _crunch(rng, e_crunch, sr, 3000.0, 500.0, 6000.0)
        mix += 1.3 * _norm(grav + 0.5 * bandlimit(grav, sr, 150.0, 900.0, order=2))
    else:
        mix += 0.4 * _norm(slap) + 0.2 * _norm(scuff)
        mix += 0.35 * _norm(_crunch(rng, e_crunch, sr, 2000.0, 300.0, 3000.0))
        mix += 0.15 * _norm(_noise(rng, e_crunch, sr, 700.0, 4000.0))
    first, span, lvl = ((0.004, 0.03, 0.18), (0.004, 0.03, 0.2), (0.008, 0.03, 0.08), (0.01, 0.03, 0.05))[kind]
    p["reverb"], p["reverb_decay"] = ((0.25, 0.7), (0.25, 0.8), (0.12, 0.5), (0.08, 0.5))[kind]
    return _early(mix, sr, crng, first, span, lvl), _early(mix, sr, crng, first, span, lvl)


FNS = {
    "hooves": _hooves,
    "bow_shot": _bow_shot,
    "arrow_hit": _arrow_hit,
    "gun_reload": _gun_reload,
    "shell_drop": _shell_drop,
    "sword_draw": _sword_draw,
    "chest_open": _chest_open,
    "lever_pull": _lever_pull,
    "body_fall": _body_fall,
    "landing": _landing,
}

assert set(FNS) == set(ROLES) == set(VARIANTS) == set(PARAMS)
assert set(TONAL) <= set(ROLES)
