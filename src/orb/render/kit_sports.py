"""Sport and play sounds: a basketball bouncing, a tennis racket hitting a
ball, a ping-pong rally, a bowling strike, a referee's pea whistle, a
skateboard rolling and a rubber ball bouncing.

Built like the other v2 kits and rendered through the same
`foley.render_foley` path (high-pass, smooth low-pass, peak normalisation, a
small reverb, fades to exactly zero, constant-power pan). Every model is a
physical description of the source. A ball meeting a surface is a half-sine
force pulse whose length is the contact time (Hertz contact: it gets a little
shorter the faster the ball comes in, ~ u^-1/5), driving the modes of the
surface (a sprung maple court, a table top, a racket's string bed) and of the
ball (an inflated ball's air cavity rings at x c / (2 pi a), x = 2.08, 3.34,
4.49, ...). A ball let go bounces by restitution: it leaves each bounce with
e times the speed it arrived with, so each flight lasts e times the one
before (2 e u / g), each impact is e times as hard, and e itself creeps up a
little as the ball slows. Rolling is surface roughness filtered by the
contact patch and the deck or ball it shakes. The whistle is an air jet
edge tone in a small cavity, its level and pitch chopped by the cork pea
spinning in the jet. No samples, no voices.

Where FSD50K has CC0 references (eval split: Skateboard, a ball dropped on a
bench), the numbers were measured on them: octave-band balance
of the active frames (63 Hz-8 kHz, dB re the loudest band: `_PROFILE`), the
per-onset decay to -20 dB, onset rates, bounce gaps and their ratios, and the
strongest partials after each onset. Elsewhere the numbers are the physics
(ball sizes and pressures, contact times from the sport-science literature).
They are quoted next to the code that uses them ("ref:"). No audio from the
references is in here.

Same contract as `natural.py`: fn(ev, sr, rng, crng, p, seed) -> (left,
right), `crng` picks the documented variant (`VARIANTS`, `seed % 4`), `rng`
is the event's own noise (so a repeated hit in a cue is the same ball, not a
copy). Every model is deterministic.
"""

from __future__ import annotations

import numpy as np

from .dsp import TAU
from .foley import _fade_out, _fftconv, _modes_ir, _norm, _smooth
from .kit_machines import _flyby, _lookahead, _place
from .kit_street import _CENTRES, _gate, _hits, _onset, _strike
from .natural import _air_band, _air_narrow, _decorrelate, _harmonic, _n

ROLES = (
    "basketball_bounce",
    "tennis_hit",
    "ping_pong",
    "bowling_strike",
    "whistle_blow",
    "skateboard_roll",
    "bouncing_ball",
)

VARIANTS = {
    "basketball_bounce": "seed % 4 = 0 one bounce and caught, 1 dribbling on a gym floor, "
                         "2 dropped and bouncing out on a gym floor, 3 dribbling outdoors on asphalt",
    "tennis_hit": "seed % 4 = 0 groundstroke, 1 serve (hard hit, swing follow-through), "
                  "2 rally (hit, court bounce, the far player's return), 3 ball bounces, then is hit",
    "ping_pong": "seed % 4 = 0 rally across the table, 1 serve, "
                 "2 ball dropped on the table (bounces faster and faster), "
                 "3 smash (the ball flies off and bounces on the floor)",
    "bowling_strike": "seed % 4 = 0 strike (roll, then all ten pins), 1 spare (roll, two or three pins), "
                      "2 gutter ball (drops in the gutter, rolls into the pit), "
                      "3 slow lofted ball, strike heard from the approach",
    "whistle_blow": "seed % 4 = 0 one short blast, 1 one long blast, 2 two short blasts, "
                    "3 short-short-long (full time)",
    "skateboard_roll": "seed % 4 = 0 cruising on smooth concrete, 1 rolling over pavement cracks (clack-clack), "
                       "2 pushing off and rolling, 3 skater rolling past the listener",
    "bouncing_ball": "seed % 4 = 0 rubber ball on a wooden floor, 1 rubber ball on concrete, "
                     "2 small hard superball, 3 bounces to rest and rolls away",
}

PARAMS: dict[str, dict[str, float]] = {
    "basketball_bounce": dict(width=0.3, reverb=0.16, reverb_decay=1.3),
    "tennis_hit": dict(width=0.25, reverb=0.08, reverb_decay=0.9),
    "ping_pong": dict(width=0.3, reverb=0.12, reverb_decay=0.8),
    "bowling_strike": dict(width=0.45, reverb=0.18, reverb_decay=1.5),
    "whistle_blow": dict(width=0.2, reverb=0.12, reverb_decay=1.0),
    "skateboard_roll": dict(width=0.35, reverb=0.06, reverb_decay=0.8),
    "bouncing_ball": dict(width=0.25, reverb=0.12, reverb_decay=0.9),
}

# A pea whistle is a tone by nature (the edge tone and its harmonic are the
# sound), so the "no whistle line" and "no buzz" checks do not apply to it.
TONAL = ("whistle_blow",)

# Octave-band balance of the CC0 references (63, 125, ..., 8000 Hz; dB re the
# loudest band, median over clips, active frames only).
_PROFILE = {
    "skateboard_roll": (-14.2, -8.1, -7.7, 0.0, -2.1, -6.3, -11.2, -15.4),  # 15 clips
    "bouncing_ball": (-17.5, -17.3, -4.9, -1.9, -4.4, -17.6, -26.6, -32.5),  # 2 clips
}

G = 9.81


# -- helpers -------------------------------------------------------------------


def _tint(x, sr, role, crng, amount=0.5, spread=1.5, cut=24.0, boost=10.0):
    """`kit_street._color` against this kit's `_PROFILE`: the long-term octave
    balance pulled part of the way towards the measured one, zero phase."""
    n = len(x)
    pad = 4096
    m = 1 << (n + 2 * pad - 1).bit_length()
    X = np.fft.rfft(np.pad(x, (pad, pad)), m)
    f = np.fft.rfftfreq(m, 1.0 / sr)
    P = np.abs(X) ** 2
    lo, hi = _CENTRES / np.sqrt(2.0), _CENTRES * np.sqrt(2.0)
    e = np.array([P[(f >= a) & (f < b)].sum() for a, b in zip(lo, hi)]) + 1e-30
    meas = 10 * np.log10(e / e.max())
    g = (np.asarray(_PROFILE[role]) - meas) * amount + crng.normal(0.0, spread, len(e))
    g = np.clip(g - g.max(), -cut, 0.0) + min(boost, g.max())
    gf = np.interp(np.log2(np.maximum(f, 1.0)), np.log2(_CENTRES), g)
    return np.fft.irfft(X * 10 ** (gf / 20), m)[pad : pad + n]


def _restitution(u0, e0, t0, t_end, rng, e_slow=0.05, min_gap=0.03, e_max=0.96):
    """Impact times and speeds of a ball let go onto a hard floor: it leaves
    each impact at e u, flies 2 e u / g, and lands at e u again; e creeps up
    by up to `e_slow` as the ball slows. Ends when a flight is shorter than
    `min_gap` (the ball is then all but at rest) or at `t_end`."""
    ts, us = [t0], [u0]
    t, u = t0, u0
    while True:
        e = min(e_max, e0 + e_slow * (1.0 - u / u0))
        gap = 2.0 * e * u / G * rng.uniform(0.985, 1.015)  # a spin, a scuff: a hair off ideal
        u = e * u
        t += gap
        if gap < min_gap or t > t_end:
            break
        ts.append(t)
        us.append(u)
    return np.array(ts), np.array(us)


def _contact(c0, u, u0):
    """Hertz contact time: a faster ball squashes in a little less time."""
    return c0 * (max(u, 0.02 * u0) / u0) ** -0.2


def _radiate(x):
    """Sound radiated by a moving surface goes as its acceleration: the
    derivative of the modal velocity (a pulse's lows are weak in air)."""
    return np.gradient(x)


def _sphere_modes(radius, c=343.0):
    """The first air-cavity modes of an inflated ball (l = 1, 2, 3, the first
    radial, l = 4): x c / (2 pi a)."""
    return np.array((2.082, 3.342, 4.493, 4.514, 5.647)) * c / (TAU * radius)


def _finish_mono(mono, sr, crng, dur, fade=0.12, taps=4, span=0.012):
    mono = mono * _onset(len(mono), sr) * _fade_out(len(mono), sr, min(fade, 0.1 * dur))
    return mono, _decorrelate(mono, sr, crng, taps=taps, span=span)


# =============================================================================
# Basketball
# =============================================================================


def _basketball_bounce(ev, sr, rng, crng, p, seed):
    """A basketball bouncing. A size-7 ball (radius 0.119 m, ~0.55 bar over
    atmospheric) meets a sprung maple court for ~8-10 ms: the long contact is
    the deep 'thump', mostly the floor's own low modes (60-250 Hz) and the
    ball's flattening. The start of the contact is sharp enough to ring the
    air inside the ball: its cavity modes at ~960, 1540, 2070, 2600 Hz are the
    hollow 'pang' that makes a basketball sound like one. A dribble is pushed
    by the hand at ~2 Hz (the palm slaps the pebbled leather, a soft pat), so
    the bounces keep time instead of shrinking. Let go, the ball bounces out
    by restitution (e ~0.75-0.85 on maple, the rule says 1.2-1.4 m from 1.8 m).
    Outdoors on asphalt the floor has no boom, the grit adds a scuff and there
    is no gym around it.
    ref (physics): cavity l=1 at 2.08 c / (2 pi 0.119) = 955 Hz, contact 8-10 ms at 4-5 m/s,
    gym slap echoes 30-90 ms."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    sc = min(1.0, dur / 2.0)
    radius = 0.119 * crng.uniform(0.98, 1.02)
    cav = _sphere_modes(radius) * crng.uniform(0.98, 1.02, 5)
    cav_t60 = np.array((0.22, 0.15, 0.11, 0.1, 0.08)) * crng.uniform(0.7, 1.3)
    cav_g = np.array((1.0, 0.45, 0.3, 0.25, 0.15)) * crng.uniform(0.7, 1.3, 5)
    if kind == 3:  # asphalt: a stiff, dead slab
        floor = np.array((95.0, 180.0, 310.0, 520.0)) * crng.uniform(0.85, 1.15, 4)
        fl_t60 = np.array((0.03, 0.025, 0.02, 0.015))
    else:  # sprung maple: boards on sleepers, a hollow low boom
        floor = np.array((62.0, 95.0, 140.0, 210.0, 330.0)) * crng.uniform(0.85, 1.15, 5)
        fl_t60 = np.array((0.16, 0.12, 0.09, 0.07, 0.05)) * crng.uniform(0.8, 1.2)
    fl_g = np.linspace(1.0, 0.4, len(floor)) * crng.uniform(0.7, 1.3, len(floor))
    u0 = crng.uniform(3.5, 5.0)
    c0 = crng.uniform(0.008, 0.010)
    if kind == 2:
        u0 = crng.uniform(5.0, 6.0)
        ts, us = _restitution(u0, crng.uniform(0.75, 0.83), 0.0, dur - 0.1, rng)
        pats = []
    elif kind == 0:
        ts, us = np.array([0.0]), np.array([u0])
        pats = [crng.uniform(0.33, 0.42) * sc]  # caught on the way up
    else:
        per = crng.uniform(0.42, 0.55) * sc
        k = max(1, int((dur - 0.15) / per) + 1)
        ts = np.arange(k) * per + np.r_[0.0, rng.uniform(-0.012, 0.012, k - 1)]
        us = u0 * rng.uniform(0.88, 1.08, k)
        us[0] = u0
        pats = list(ts[:-1] + per * crng.uniform(0.45, 0.55))  # the palm meets it at the top
    body = np.zeros(n)
    ring = np.zeros(n)
    for tm, u in zip(ts, us):
        at = int(tm * sr)
        a = u / u0
        c = _contact(c0, u, u0) * rng.uniform(0.93, 1.07)
        _strike(body, sr, at, a, c, floor * rng.uniform(0.97, 1.03), fl_t60, fl_g * rng.uniform(0.7, 1.3, len(floor)))
        # the cavity rings from the sharp start of the squash, not the whole push
        _strike(ring, sr, at, a * rng.uniform(0.8, 1.2), c / 7.0, cav * rng.uniform(0.995, 1.005), cav_t60,
                cav_g * rng.uniform(0.8, 1.2, 5))
    pat = np.zeros(n)
    for tm in pats:
        at = int(tm * sr)
        _strike(pat, sr, at, 0.5, crng.uniform(0.012, 0.018), cav[:2], (0.06, 0.04), (1.0, 0.4))
    pat = pat + _hits(rng, n, sr, pats, [0.6] * len(pats), 0.006, 300.0, 2500.0, rise=0.002)
    grit = _hits(rng, n, sr, ts, us / u0, 0.004, 600.0, 3500.0, rise=0.0008) if kind == 3 else np.zeros(n)
    b = _radiate(body)
    r = _radiate(ring)
    mono = _norm(b) + crng.uniform(0.35, 0.55) * _norm(r) + 0.12 * _norm(pat) + 0.08 * _norm(grit)
    if kind != 3:  # the gym's walls and bleachers: early slap echoes
        echo = np.zeros(n)
        for _ in range(4):
            d = int(crng.uniform(0.03, 0.09) * sr)
            if d < n:
                echo[d:] += crng.uniform(0.08, 0.16) * mono[: n - d]
        mono = mono + _air_band(echo, sr, (None, 3000.0, 2, 1.0))
    return _finish_mono(mono, sr, crng, dur)


# =============================================================================
# Tennis
# =============================================================================


def _tennis_hit(ev, sr, rng, crng, p, seed):
    """A tennis racket hitting a ball. The ball sinks into the string bed for
    ~4-5 ms; the bed is a stretched membrane whose first modes sit at 500-650
    Hz and ring for 50-100 ms (the 'thwock' pitch players tune their strings
    by), the frame's bending modes at 120-180 and 400-600 Hz are what the hand
    feels and the ear hears as body. The ball itself (pressurised, felt
    covered, radius 0.033 m) adds a short dull 'pock' of its rubber shell and
    felt, 800-3000 Hz. On the court the ball's contact is ~4 ms against a
    dead slab: a short pock, no string ring. A serve is a harder hit and the
    racket's follow-through swishes past; a rally adds the court bounce and
    the far player's return, quieter and darker over 20 m of court.
    ref (physics): string-bed mode 500-650 Hz (Brody), frame 120-180 Hz, dwell 4-5 ms."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    sc = min(1.0, dur / 1.5)
    bed = crng.uniform(500.0, 650.0) * np.array((1.0, 1.59, 2.14, 2.65)) * crng.uniform(0.97, 1.03, 4)
    bed_t60 = np.array((0.09, 0.06, 0.045, 0.035)) * crng.uniform(0.7, 1.3)
    frame = np.array((crng.uniform(120.0, 180.0), crng.uniform(400.0, 600.0), crng.uniform(900.0, 1200.0)))
    ball = np.array((1100.0, 1700.0, 2500.0)) * crng.uniform(0.85, 1.15, 3)
    out = np.zeros(n)
    near = np.ones(n)

    def racket(tm, force, far=False):
        at = int(tm * sr)
        if at >= n:
            return
        y = np.zeros(n)
        c = crng.uniform(0.0042, 0.0052) * force**-0.2 * rng.uniform(0.85, 1.15)
        # where the ball lands on the strings: in the sweet spot the bed sings and the frame barely moves;
        # off centre the frame takes the blow and the ball rings shorter
        off = rng.uniform(0.0, 1.0)
        _strike(y, sr, at, (1.0 - 0.6 * off) * force, c / 3.0, bed * rng.uniform(0.93, 1.07),
                bed_t60 * rng.uniform(0.7, 1.3), np.array((1.0, 0.55, 0.35, 0.2)) * rng.uniform(0.5, 1.5, 4))
        _strike(y, sr, at, (0.3 + 0.9 * off) * force, c, frame * rng.uniform(0.94, 1.06, 3), (0.06, 0.04, 0.025),
                np.array((1.0, 0.8, 0.4)) * rng.uniform(0.6, 1.4, 3))
        _strike(y, sr, at, rng.uniform(0.3, 0.7) * force, c / 4.0, ball * rng.uniform(0.94, 1.06, 3),
                (0.012, 0.01, 0.008), np.array((1.0, 0.7, 0.4)) * rng.uniform(0.6, 1.4, 3))
        y = _radiate(y)
        scuff = _hits(rng, n, sr, (tm,), (1.0,), 0.0015, 900.0, 4000.0)
        y = _norm(y) * force + rng.uniform(0.15, 0.3) * force * _norm(scuff)
        if far:
            y = 0.25 * _air_band(y, sr, (None, 1800.0, 2, 1.0))
        out[:] += y

    def court(tm, force, far=False):
        at = int(tm * sr)
        if at >= n:
            return
        y = np.zeros(n)
        _strike(y, sr, at, force, crng.uniform(0.0035, 0.0045), np.r_[ball, 180.0, 420.0],
                (0.012, 0.01, 0.008, 0.02, 0.015), (1.0, 0.7, 0.4, 0.6, 0.5))
        y = _norm(_radiate(y)) * force + 0.1 * force * _norm(_hits(rng, n, sr, (tm,), (1.0,), 0.002, 500.0, 3000.0))
        out[:] += (0.3 * _air_band(y, sr, (None, 2200.0, 2, 1.0))) if far else y

    if kind == 0:
        racket(0.0, 1.0)
    elif kind == 1:
        racket(0.0, 1.0)
        # the racket follows through past the player: a broad swish, falling as it slows
        t = np.arange(n) / sr
        sw = _air_band(rng.standard_normal(n), sr, (400.0, 2200.0, 2, 1.0))
        env = _gate(t, 0.005, 0.005 + 0.32 * sc, 0.03) * np.exp(-t / (0.12 * sc + 1e-3))
        out[:] += 0.1 * _norm(sw * env) * np.abs(out).max()
    elif kind == 2:
        racket(0.0, 1.0)
        tb = crng.uniform(0.55, 0.7) * sc
        court(tb, 0.35, far=True)
        racket(tb + crng.uniform(0.35, 0.45) * sc, 0.8, far=True)
    else:
        court(0.0, 0.55)
        racket(crng.uniform(0.28, 0.38) * sc, 1.0)
    return _finish_mono(out, sr, crng, dur)


# =============================================================================
# Ping pong
# =============================================================================


def _ping_pong(ev, sr, rng, crng, p, seed):
    """Table tennis. The ball is a 40 mm, 2.7 g plastic shell: on the table
    its contact lasts only ~1 ms, so it is a bright 'pock', its thin wall
    flexing in a spread of short-lived modes from 2 to 6 kHz over the
    table's own (25 mm board on a steel frame, 150-900 Hz) knock. A paddle is
    rubber on a sponge on a wooden blade: a longer, softer contact (~2 ms)
    and a duller 'tock' of the blade (700-1500 Hz). A rally alternates
    paddle, far half of the table, paddle; dropped on the table the ball
    bounces by restitution (e ~0.9: the famous accelerating patter, each
    bounce 10% sooner and softer). A smash sends it off the end to bounce on
    the floor.
    ref (physics): e 0.89-0.93 from 30 cm (ITTF), table contact ~1 ms, rally 0.6-1.0 s per return."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    sc = min(1.0, dur / 2.0)
    shell = np.sort(np.r_[crng.uniform(3200.0, 4200.0, 2), crng.uniform(4500.0, 5600.0, 4)])
    sh_t60 = crng.uniform(0.008, 0.016, 6)
    table = np.array((240.0, 420.0, 650.0, 900.0, 1250.0)) * crng.uniform(0.85, 1.15, 5)
    tb_t60 = np.array((0.03, 0.024, 0.02, 0.016, 0.013)) * crng.uniform(0.7, 1.3)
    blade = np.array((750.0, 1100.0, 1500.0)) * crng.uniform(0.85, 1.15, 3)
    floor = np.array((120.0, 240.0, 500.0)) * crng.uniform(0.85, 1.15, 3)
    out = np.zeros(n)

    def hit(tm, force, surf, far=False):
        at = int(tm * sr)
        if at >= n:
            return
        y = np.zeros(n)
        if surf == "table":
            _strike(y, sr, at, 1.0, 0.0009 * rng.uniform(0.9, 1.1), table * rng.uniform(0.95, 1.05, 5), tb_t60,
                    (1.0, 0.8, 0.6, 0.5, 0.35) * rng.uniform(0.6, 1.4, 5))
            s = np.zeros(n)
            _strike(s, sr, at, 1.0, 0.00025, shell * rng.uniform(0.98, 1.02, 6), sh_t60, rng.uniform(0.4, 1.0, 6))
            y = 0.4 * _norm(_radiate(y)) + rng.uniform(0.9, 1.2) * _norm(_radiate(s))
        elif surf == "paddle":
            _strike(y, sr, at, 1.0, 0.0018 * rng.uniform(0.9, 1.1), blade * rng.uniform(0.96, 1.04, 3),
                    (0.025, 0.02, 0.015), (1.0, 0.7, 0.4))
            s = np.zeros(n)
            _strike(s, sr, at, 1.0, 0.0005, shell[:3] * rng.uniform(0.98, 1.02, 3), sh_t60[:3], (0.6, 0.4, 0.3))
            y = _norm(_radiate(y)) + 0.25 * _norm(_radiate(s))
        else:  # floor (hard tiles or concrete)
            _strike(y, sr, at, 1.0, 0.0008, floor, (0.015, 0.012, 0.01), (0.6, 1.0, 0.8))
            s = np.zeros(n)
            _strike(s, sr, at, 1.0, 0.00025, shell * rng.uniform(0.98, 1.02, 6), sh_t60, rng.uniform(0.4, 1.0, 6))
            y = _norm(_radiate(y)) + 0.5 * _norm(_radiate(s))
        if far:
            y = 0.55 * _air_band(y, sr, (None, 3500.0, 2, 1.0))
        out[:] += force * y

    if kind == 0:  # paddle, far table, far paddle, near table, paddle ...
        per = crng.uniform(0.32, 0.42) * sc
        t, k = 0.0, 0
        seq = ("paddle", "table", "paddle", "table")
        while t < dur - 0.08:
            far = k % 4 in (1, 2)
            hit(t, rng.uniform(0.75, 1.0) * (0.8 if far else 1.0), seq[k % 4], far=far)
            t += per * (0.55 if k % 2 == 0 else 0.45) * 2 * rng.uniform(0.94, 1.06)
            k += 1
    elif kind == 1:  # serve: toss, hit, own half, far half, far paddle
        hit(0.0, 0.8, "paddle")
        t1 = crng.uniform(0.12, 0.16) * sc
        hit(t1, 0.75, "table")
        t2 = t1 + crng.uniform(0.2, 0.26) * sc
        hit(t2, 0.65, "table", far=True)
        hit(t2 + crng.uniform(0.18, 0.24) * sc, 0.7, "paddle", far=True)
    elif kind == 2:
        h = crng.uniform(0.25, 0.4)
        ts, us = _restitution(np.sqrt(2 * G * h), crng.uniform(0.88, 0.91), 0.0, dur - 0.06, rng,
                              e_slow=0.02, min_gap=0.035)
        for tm, u in zip(ts, us):
            hit(tm, u / us[0], "table")
    else:  # smash: hard hit, table, off the end onto the floor
        hit(0.0, 1.0, "paddle")
        t1 = crng.uniform(0.09, 0.13) * sc
        hit(t1, 1.0, "table", far=True)
        ts, us = _restitution(crng.uniform(3.0, 4.0), crng.uniform(0.82, 0.88), t1 + crng.uniform(0.3, 0.42) * sc,
                              dur - 0.06, rng, e_slow=0.03, min_gap=0.035)
        for tm, u in zip(ts, us):
            hit(tm, 0.5 * u / us[0], "floor", far=True)
    return _finish_mono(out, sr, crng, dur)


# =============================================================================
# Bowling
# =============================================================================


def _pin_crash(out, sr, rng, crng, t0, npins, power, n):
    """Pins scattering: the ball's crack on the head pin, then pin on pin,
    pin on the deck and the kickbacks, as a Poisson cascade whose rate and
    force decay over ~0.6 s; each pin (1.5 kg of maple under plastic) rings
    in its own few hollow modes; the pit's curtain swallows the end."""
    pin = np.array((780.0, 1350.0, 2050.0, 2900.0))
    deck = np.array((110.0, 190.0, 320.0, 520.0))
    at0 = int(t0 * sr)
    if at0 >= n:
        return
    _strike(out, sr, at0, 1.0 * power, 0.0012, np.r_[pin * crng.uniform(0.9, 1.1, 4), deck[:2]],
            (0.12, 0.09, 0.07, 0.05, 0.08, 0.06), (1.0, 0.8, 0.6, 0.4, 0.8, 0.6))
    k = max(int(npins * crng.uniform(4.5, 6.0)), 24)  # a few pins still knock about the deck and each other
    dt = np.sort(rng.exponential(0.16, k)) * crng.uniform(0.9, 1.2)
    rough = np.zeros(len(out))
    for d in dt:
        own = pin * rng.uniform(0.85, 1.15) * rng.uniform(0.97, 1.03, 4)
        a = power * rng.uniform(0.25, 0.8) * np.exp(-d / 0.45)
        at = at0 + int(d * sr)
        if at < len(out):
            rough[at] += a
        if rng.uniform() < 0.3:  # on the deck or a kickback: a wooden thunk
            _strike(out, sr, at0 + int(d * sr), a, 0.002, deck * rng.uniform(0.9, 1.1, 4), (0.05, 0.04, 0.03, 0.02),
                    (1.0, 0.8, 0.5, 0.3))
        else:
            _strike(out, sr, at0 + int(d * sr), a, rng.uniform(0.0006, 0.0012), own,
                    rng.uniform(0.05, 0.12, 4), rng.uniform(0.3, 1.0, 4))
    # the rough part of each knock: plastic coat and maple scuffing, a short noise burst each
    burst = _air_band(rng.standard_normal(len(out)), sr, (300.0, 2200.0, 2, 1.0))  # radiated (d/dt) later
    env = _fftconv(rough, np.exp(-np.arange(int(0.012 * sr)) / (0.003 * sr)), len(out))
    out += 0.35 * burst * env * float(np.abs(out).max()) / max(float(np.abs(burst * env).max()), 1e-12)
    # settling: a pin or two rolling and knocking in the pit
    for d in 0.6 + np.sort(rng.uniform(0.0, 0.6, int(crng.integers(2, 5)))):
        _strike(out, sr, at0 + int(d * sr), power * 0.08, 0.0015, pin * rng.uniform(0.85, 1.15),
                (0.06, 0.05, 0.04, 0.03),
                (1.0, 0.6, 0.4, 0.2))


def _bowling_strike(ev, sr, rng, crng, p, seed):
    """Ten-pin bowling. A 6-7 kg ball is set down (lofted) on the lane with
    a thud (the lane is maple or a synthetic board on a hollow deck, 60-200
    Hz), then rolls 18 m at 7-9 m/s: a rumble out of the lane's roughness and
    the ball's own (40-400 Hz), with a slight thump each turn from the
    finger holes (~11 turns a second), fading a little as it rolls away. It
    meets the pins after ~2-2.5 s: a crack on the head pin and a cascade of
    pin-on-pin and pin-on-deck clatter (maple pins under plastic: hollow
    modes 800-3000 Hz) over half a second, then the pit. A gutter ball drops
    into the gutter with a clunk, rattles along the trough and thuds into the
    pit curtain without touching a pin.
    ref (physics): lane 18.3 m, ball 7 kg, 0.218 m diameter, 7-9 m/s, so 2.0-2.6 s to the pins."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    sc = min(1.0, dur / 4.0)
    t = np.arange(n) / sr
    lane = np.array((62.0, 105.0, 165.0, 240.0)) * crng.uniform(0.85, 1.15, 4)
    out = np.zeros(n)
    rumble = np.zeros(n)
    v = crng.uniform(7.0, 9.0) if kind != 3 else crng.uniform(5.5, 6.5)
    t_pins = min(18.3 / v, 2.6) * sc
    _strike(out, sr, 0, 0.5 if kind != 3 else 0.9, 0.004, np.r_[lane, 520.0], (0.12, 0.1, 0.08, 0.06, 0.03),
            (1.0, 0.8, 0.6, 0.4, 0.3))
    # the roll: rumble from the lane, the ball's turns, receding a little
    roll = _air_band(rng.standard_normal(n), sr, (40.0, 380.0, 2, 1.0), (300.0, 1200.0, 2, 0.12))
    f_rot = v / (np.pi * 0.218)
    turn = 1.0 + 0.25 * np.maximum(0.0, np.cos(TAU * f_rot * t + crng.uniform(0, TAU))) ** 8
    t_end = t_pins if kind != 2 else t_pins + 0.15
    roll_env = _gate(t, 0.0, t_end, 0.05) * (1.0 - 0.45 * np.clip(t / max(t_end, 1e-3), 0, 1))
    roll_env = roll_env * (0.85 + 0.3 * _smooth(rng, n, sr, 3.0))
    if kind == 2:  # into the gutter: a clunk, then a harder, rattling ride in the trough
        tg = crng.uniform(0.6, 0.9) * sc
        _strike(out, sr, int(tg * sr), 0.6, 0.003, np.r_[lane[1:], 640.0, 980.0], (0.08, 0.06, 0.05, 0.04, 0.03),
                (1.0, 0.7, 0.5, 0.5, 0.3))
        gut = _air_band(rng.standard_normal(n), sr, (150.0, 900.0, 2, 1.0))
        roll_env = roll_env * (1.0 + 0.6 * _gate(t, tg, t_end, 0.05) * (0.7 + 0.6 * _smooth(rng, n, sr, 12.0)))
        rumble += 0.5 * gut * _gate(t, tg, t_end, 0.05) * (0.7 + 0.6 * _smooth(rng, n, sr, 12.0))
        # the pit curtain and the cushion: a dull, heavy thud
        _strike(out, sr, int(t_end * sr), 0.35, 0.012, (70.0, 120.0, 200.0), (0.15, 0.1, 0.06), (1.0, 0.6, 0.3))
    rumble += roll * turn * roll_env
    if kind == 0:
        _pin_crash(out, sr, rng, crng, t_pins, 10, 1.2, n)
    elif kind == 3:  # a slow, lofted ball heard from the approach: the pins far off down the lane
        pins = np.zeros(n)
        _pin_crash(pins, sr, rng, crng, t_pins, 10, 1.0, n)
        out = out + 0.7 * _air_band(pins, sr, (None, 2200.0, 2, 1.0))
    elif kind == 1:
        _pin_crash(out, sr, rng, crng, t_pins, int(crng.integers(2, 4)), 0.8, n)
    body = _radiate(out)
    mono = _norm(body) + crng.uniform(0.45, 0.6) * _norm(rumble)
    return _finish_mono(mono, sr, crng, dur, fade=0.4, taps=5, span=0.03)


# =============================================================================
# Referee's whistle
# =============================================================================


def _whistle_blow(ev, sr, rng, crng, p, seed):
    """A referee's pea whistle. Breath through the slot forms a jet that
    beats on the edge of a small cylindrical chamber: an edge tone locked to
    the chamber's resonance, ~2.7-3.8 kHz, with a weak second harmonic. The
    cork pea, blown round the chamber 20-40 times a second, keeps cutting the
    jet: that is the trill, a deep level and slight pitch warble. The pitch
    rises a few per cent with breath pressure (the blast's swell) and sags as
    it is let go. Every blast opens with a breathy chiff before the tone
    locks in (~10-20 ms) and leaves a little breath noise around the tone.
    ref (soccer whistle, CC-BY, analysis only): pitch up to ~3.7 kHz, harmonics -15..-25 dB."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    sc = min(1.0, dur / 2.0)
    t = np.arange(n) / sr
    if kind == 0:
        blasts = [(0.0, crng.uniform(0.25, 0.4))]
    elif kind == 1:
        blasts = [(0.0, crng.uniform(1.0, 1.4))]
    elif kind == 2:
        a = crng.uniform(0.18, 0.28)
        blasts = [(0.0, a), (a + crng.uniform(0.12, 0.2), crng.uniform(0.18, 0.28))]
    else:
        a, g = crng.uniform(0.16, 0.22), crng.uniform(0.1, 0.16)
        blasts = [(0.0, a), (a + g, a * crng.uniform(0.9, 1.1)), (2 * (a + g), crng.uniform(0.7, 0.9))]
    blasts = [(s * sc, ln * sc) for s, ln in blasts]
    f0 = crng.uniform(2700.0, 3700.0)
    press = np.zeros(n)
    chiff_t = []
    for s, ln in blasts:
        rise = rng.uniform(0.015, 0.03)
        fall = rng.uniform(0.03, 0.06)
        u = t - s
        env = np.clip(u / rise, 0.0, 1.0) ** 0.7 * np.clip((s + ln - t) / fall + 1.0, 0.0, 1.0) ** 1.5
        env = env * (u >= 0) * (1.0 + 0.08 * np.clip(u / max(ln, 1e-3), 0, 1))  # the blower leans into it
        press = np.maximum(press, env)
        chiff_t.append(s)
    trill_rate = crng.uniform(22.0, 34.0) * (0.85 + 0.3 * _smooth(rng, n, sr, 3.0)) * (0.6 + 0.4 * press)
    ph = TAU * np.cumsum(trill_rate) / sr + crng.uniform(0, TAU)
    pea = 0.5 + 0.5 * np.cos(ph)
    depth = crng.uniform(0.45, 0.7)
    am = 1.0 - depth * pea**2
    f = f0 * (1.0 + 0.04 * (press - 1.0)) * (1.0 + crng.uniform(0.006, 0.012) * (pea - 0.5))
    tone = _harmonic(f, sr, (1.0, crng.uniform(0.06, 0.14), 0.0), phase=crng.uniform(0, TAU))
    breath = _air_narrow(rng, n, sr, f, crng.uniform(250.0, 450.0))
    voice = (tone + crng.uniform(0.12, 0.2) * breath) * am * press
    chiff = np.zeros(n)
    for s in chiff_t:
        at = int(s * sr)
        if at < n:
            k = min(n - at, int(0.06 * sr))
            tt = np.arange(k) / sr
            chiff[at : at + k] += np.exp(-tt / 0.012) * (1 - np.exp(-tt / 0.0006))
    chiff = _air_band(rng.standard_normal(n) * chiff, sr, (1200.0, 6000.0, 2, 1.0))
    mono = _norm(voice) + 0.22 * _norm(chiff)
    # the tone must be audible from the first sample: the chiff is, and so is the tone's foot
    return _finish_mono(mono, sr, crng, dur, fade=0.05, taps=4, span=0.02)


# =============================================================================
# Skateboard
# =============================================================================


def _skateboard_roll(ev, sr, rng, crng, p, seed):
    """A skateboard rolling. Four urethane wheels (52-56 mm, hard 99A) roll
    over concrete: the surface's grain shakes them, and the contact patch
    (a few mm) filters that into a rush peaked in the 500 Hz-1 kHz octaves,
    louder and brighter with speed. The shaking goes through the trucks into
    the deck, seven plies of maple that boom in a few low modes (100-300 Hz),
    and the trucks' loose kingpin and bushings rattle faintly. Pavement
    cracks hit the front wheels then the back ones a wheelbase later (0.35-
    0.45 m: ~0.1 s at 4 m/s), the classic clack-clack, every slab (1.5-2 m).
    A push is the back foot scuffing the ground, the board surging and then
    slowly coasting down. Passing, it is placed on its path like a car: 1/r,
    Doppler, the ground.
    ref (Skateboard, 15 CC0 clips): bands 63/125/250/500/1k/2k/4k/8k = -14/-8.1/-7.7/0/-2.1/-6.3/-11/-15 dB,
    centroid 580-1210 Hz, onset rate 8-13/s, decay to -20 dB 30-60 ms."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    t = np.arange(n) / sr
    v = np.full(n, crng.uniform(3.0, 5.0))
    pushes = []
    if kind == 2:
        per = crng.uniform(1.3, 1.8)
        pushes = list(np.arange(0.0, dur - 0.6, per) + crng.uniform(0.0, 0.08))
        pushes[0] = 0.0
        v = np.full(n, crng.uniform(1.5, 2.2))
        for s in pushes:
            v = v + crng.uniform(0.8, 1.2) * np.clip((t - s) / 0.35, 0.0, 1.0)
        v = v * np.exp(-t / 12.0)
    v = v * (1.0 + 0.04 * (_smooth(rng, n, sr, 0.7) - 0.5))
    vr = v / 4.0
    ns = n
    if kind == 3:
        vp = float(v[0]) * crng.uniform(1.2, 1.5)
        x, dist = _flyby(t, crng, vp, crng.uniform(1.5, 3.0), crng.uniform(0.45, 0.55) * dur)
        ns = n + _lookahead(dist, sr)
        vr = np.interp(np.arange(ns), np.arange(n), vr * vp / float(v[0]))
    ts = np.arange(ns) / sr
    # rolling rush: the grain through the contact patch, brighter with speed
    grain = rng.standard_normal(ns)
    fc = 700.0 * vr**0.3
    lo_b = _air_band(grain, sr, (150.0, 700.0, 2, 1.0))
    hi_b = _air_band(grain, sr, (700.0, 2600.0, 2, 1.0))
    roll = (lo_b + np.clip(fc / 700.0, 0.5, 1.6) * 0.8 * hi_b) * vr**1.5
    roll = roll * (0.8 + 0.4 * _smooth(rng, ns, sr, 4.0))
    # pebbles and the deck: random small knocks (Poisson, rate with speed) through the deck modes
    deck = np.array((105.0, 170.0, 260.0, 380.0)) * crng.uniform(0.85, 1.15, 4)
    k = int(ns / sr * 45.0)
    knock = np.zeros(ns)
    for tm in np.sort(rng.uniform(0.0, ns / sr, k)):
        knock[int(tm * sr)] += rng.exponential(1.0)
    deck_ir = _modes_ir(deck, (0.08, 0.07, 0.05, 0.04), (1.0, 0.8, 0.6, 0.4), sr, ns)
    body = _fftconv(knock * np.interp(np.arange(ns), np.arange(len(vr)), vr) if len(vr) == ns else knock, deck_ir, ns)
    rattle = _air_band(rng.standard_normal(ns), sr, (1200.0, 3500.0, 2, 1.0)) * (0.5 + 0.5 * _smooth(rng, ns, sr, 9.0))
    # the wheels' rumble shakes the deck: the roar comes out through its modes
    f_wh = 4.0 * vr / (np.pi * 0.054)
    ph = TAU * np.cumsum(f_wh) / sr
    rum = _air_band(grain, sr, (50.0, 260.0, 2, 1.0)) * vr**1.5 * (1.0 + 0.15 * np.cos(ph + crng.uniform(0, TAU)))
    woody = _fftconv(rum, deck_ir, ns)
    src = (0.6 * _norm(roll) + crng.uniform(0.7, 0.9) * _norm(woody) + crng.uniform(0.6, 0.8) * _norm(body)
           + crng.uniform(0.03, 0.06) * _norm(rattle))
    clacks = np.zeros(ns)
    if True:  # every pavement has its joints; a smooth park run has them further apart
        slab = crng.uniform(1.5, 2.0) if kind in (1, 3) else crng.uniform(2.2, 3.0)
        wb = crng.uniform(0.35, 0.45)
        pos = np.cumsum(np.interp(np.arange(ns), np.arange(len(vr)), vr) * 4.0) / sr
        first = crng.uniform(0.15, 0.5) * slab
        for j in range(1, 200):
            for off in (0.0, wb):
                d = first + (j - 1) * slab + off
                idx = int(np.searchsorted(pos, d))
                if idx >= ns:
                    break
                a = rng.uniform(0.7, 1.0) * (1.0 if off == 0.0 else rng.uniform(0.7, 0.95))
                _strike(clacks, sr, idx, a, 0.0012, np.r_[deck, 900.0, 1500.0] * rng.uniform(0.97, 1.03),
                        (0.07, 0.06, 0.05, 0.04, 0.02, 0.015), (1.0, 0.8, 0.7, 0.5, 0.5, 0.3))
            if first + (j - 1) * slab > pos[-1]:
                break
        g_cl = crng.uniform(1.2, 1.8) if kind in (1, 3) else crng.uniform(0.8, 1.1)
        src = src + g_cl * _norm(_radiate(clacks)) * np.std(src) * 6.0
    if kind == 2:
        for s in pushes:
            g = _gate(ts, s, s + 0.25, 0.03) * np.exp(-np.clip(ts - s, 0, None) / 0.12)
            scuff = _air_band(rng.standard_normal(ns), sr, (300.0, 3000.0, 2, 1.0)) * g
            src = src + 0.5 * _norm(scuff) * (0.8 + 0.4 * rng.uniform())
    src = _tint(src, sr, "skateboard_roll", crng, amount=0.5)
    if kind == 3:
        left, right = _place(src, sr, x, dist, float(dist.min()), n, f_dark=3000.0, h_src=0.1, refl=0.5)
        env = _onset(n, sr) * _fade_out(n, sr, min(0.3, 0.1 * dur))
        return left * env, right * env
    return _finish_mono(src, sr, crng, dur, fade=0.25)


# =============================================================================
# Bouncing ball
# =============================================================================


def _bouncing_ball(ev, sr, rng, crng, p, seed):
    """A rubber ball let go: it bounces by restitution, each flight e times
    the one before, each impact e times softer and a little shorter (Hertz).
    A hollow play ball (radius 5-8 cm) rings its air cavity (1.5-2.5 kHz),
    and its contact (3-5 ms) knocks the floor's modes: a wooden floor's boards
    (180-700 Hz), concrete hardly at all (so the ball's own 'pock' and a
    brighter tick). A small solid superball (e ~0.9, contact ~1 ms) bounces
    on and on with a hard 'tik'. At rest it may roll away: a soft rumble
    from the floor's grain.
    ref (Ball dropping on bench, CC0): bands 63/125/250/500/1k/2k/4k/8k = -17.5/-17/-4.9/-1.9/-4.4/-18/-27/-32 dB,
    decay to -20 dB 36-75 ms, gaps shrink by a steady ratio."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    t = np.arange(n) / sr
    radius = crng.uniform(0.05, 0.08)
    cav = _sphere_modes(radius)[:3] * crng.uniform(0.97, 1.03, 3)
    if kind == 0:
        floor = np.array((230.0, 360.0, 520.0, 780.0)) * crng.uniform(0.85, 1.15, 4)
        fl_t60 = np.array((0.08, 0.06, 0.05, 0.035)) * crng.uniform(0.8, 1.2)
        e0, c0, ring = crng.uniform(0.76, 0.84), crng.uniform(0.004, 0.005), crng.uniform(0.2, 0.3)
    elif kind == 1:
        floor = np.array((240.0, 520.0, 900.0, 1400.0)) * crng.uniform(0.85, 1.15, 4)
        fl_t60 = np.array((0.02, 0.015, 0.012, 0.01))
        e0, c0, ring = crng.uniform(0.78, 0.85), crng.uniform(0.0035, 0.0045), crng.uniform(0.3, 0.4)
    elif kind == 2:  # solid: no cavity; the floor and a hard tick of its own
        floor = np.array((300.0, 650.0, 1300.0, 2400.0)) * crng.uniform(0.85, 1.15, 4)
        fl_t60 = np.array((0.04, 0.03, 0.02, 0.012)) * crng.uniform(0.8, 1.2)
        e0, c0, ring = crng.uniform(0.86, 0.9), crng.uniform(0.0009, 0.0013), 0.0
    else:
        floor = np.array((230.0, 360.0, 520.0, 780.0)) * crng.uniform(0.85, 1.15, 4)
        fl_t60 = np.array((0.08, 0.06, 0.05, 0.035)) * crng.uniform(0.8, 1.2)
        e0, c0, ring = crng.uniform(0.7, 0.76), crng.uniform(0.004, 0.005), crng.uniform(0.2, 0.3)
    h = crng.uniform(0.8, 1.4)
    u0 = np.sqrt(2 * G * h)
    ts, us = _restitution(u0, e0, 0.0, dur - 0.1, rng, e_slow=0.04, min_gap=0.035)
    out = np.zeros(n)
    rg = np.zeros(n)
    fl_g = np.array((1.0, 0.8, 0.6, 0.4))
    for tm, u in zip(ts, us):
        at = int(tm * sr)
        a = u / u0
        c = _contact(c0, u, u0) * rng.uniform(0.95, 1.05)
        _strike(out, sr, at, a, c, floor * rng.uniform(0.97, 1.03, 4), fl_t60, fl_g * rng.uniform(0.7, 1.3, 4))
        if ring > 0:
            _strike(rg, sr, at, a, c / 5.0, cav, (0.03, 0.022, 0.018), (1.0, 0.4, 0.25))
    mono = _norm(_radiate(out)) + ring * _norm(_radiate(rg)) if ring > 0 else _norm(_radiate(out))
    if kind == 3 and len(ts) > 1:  # rolls away over the boards
        tr = ts[-1] + 0.03
        roll = _air_band(rng.standard_normal(n), sr, (120.0, 900.0, 2, 1.0)) * _gate(t, tr, dur, 0.1)
        roll = roll * np.exp(-np.clip(t - tr, 0, None) / 0.8) * (0.7 + 0.6 * _smooth(rng, n, sr, 6.0))
        mono = mono + 0.06 * _norm(roll)
    mono = _tint(mono, sr, "bouncing_ball", crng, amount=0.6)
    return _finish_mono(mono, sr, crng, dur)


FNS = {
    "basketball_bounce": _basketball_bounce,
    "tennis_hit": _tennis_hit,
    "ping_pong": _ping_pong,
    "bowling_strike": _bowling_strike,
    "whistle_blow": _whistle_blow,
    "skateboard_roll": _skateboard_roll,
    "bouncing_ball": _bouncing_ball,
}

assert set(FNS) == set(ROLES) == set(VARIANTS) == set(PARAMS)
