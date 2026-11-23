"""Sounds of the home: keys, a doorbell, scissors, packing tape, a plastic bag,
a phone vibrating on a table, a light switch, a book shut.

Built like the v0.3 library in `natural.py` (rendered through the same
`foley.render_foley` path: high-pass, smooth low-pass, peak normalisation, a
room reverb, fades to exactly zero, constant-power pan). ESC-50 has no class
for any of these, so every level, band, rate and decay was measured on real
recordings of the thing: the FSD50K evaluation clips labelled with it (or, for
the weak classes, hand-picked by title), 3-95 clips per role. Measured per
role: the octave-band balance of the active frames, the spectral lines (a
motor, a chime bar), the onset rate, the rise and the decay of the loudest
transient, the length of the active bursts and the envelope modulation (the
hand). The numbers quoted in each docstring are those medians.

Every model is a physical description of the source: struck bars and plates
as banks of damped modes, friction and peeling as stick-slip point processes,
crumpling as a cloud of buckling clicks with a power-law size distribution.
No samples, no voices.

The seed picks a documented variant (`VARIANTS`) and seeds the noise; every
model is deterministic and starts sounding on its first sample.
"""

from __future__ import annotations

import numpy as np

from .dsp import TAU
from .foley import _fade_out, _fftconv, _modes_ir, _norm, _smooth
from .natural import _air_band, _decorrelate, _desk_hit, _harmonic, _n, _water_fast

ROLES = (
    "keys_jingle",
    "doorbell",
    "scissors_cut",
    "tape_pull",
    "plastic_bag_rustle",
    "phone_vibrate",
    "light_switch",
    "book_close",
)

VARIANTS = {
    "keys_jingle": "seed % 4 = 0 a bunch of keys shaken, 1 keys handled (turned over in the hand), "
                   "2 keys pulled out of a pocket and jingled, 3 keys tossed onto a table",
    "doorbell": "seed % 4 = 0 two-bar chime (ding on the press, dong on the release), 1 lower, larger chime, "
                "2 pressed twice by an impatient visitor, 3 electronic ding-dong through a small speaker",
    "scissors_cut": "seed % 4 = 0 cutting paper in snips, 1 cutting fabric, 2 snipping the air, "
                    "3 a long gliding cut through wrapping paper",
    "tape_pull": "seed % 4 = 0 one long pull off a packing-tape roll, 1 several quick pulls, "
                 "2 a tape gun run along a box and the tape cut, 3 a small roll of clear tape pulled and torn",
    "plastic_bag_rustle": "seed % 4 = 0 a carrier bag scrunched in the hands, 1 rummaging in a carrier bag, "
                          "2 a bag shaken open, 3 a thick bin bag handled",
    "phone_vibrate": "seed % 4 = 0 incoming call on a wooden table, 1 two short notification buzzes, "
                     "2 call on a hard glass table (rattling), 3 buzzing on a soft surface",
    "light_switch": "seed % 4 = 0 a rocker switch flicked, 1 a metal toggle switch, "
                    "2 switched off and on again, 3 a pull-cord ceiling switch",
    "book_close": "seed % 4 = 0 a hardback closed firmly, 1 a paperback closed, 2 a thick book slammed shut, "
                  "3 a book closed and put down on a table",
}

PARAMS: dict[str, dict[str, float]] = {
    "keys_jingle": dict(width=0.35, reverb=0.1, reverb_decay=0.4),
    "doorbell": dict(width=0.25, reverb=0.25, reverb_decay=0.8),
    "scissors_cut": dict(width=0.15, reverb=0.06, reverb_decay=0.35),
    "tape_pull": dict(width=0.25, reverb=0.1, reverb_decay=0.45),
    "plastic_bag_rustle": dict(width=0.4, reverb=0.08, reverb_decay=0.35),
    "phone_vibrate": dict(width=0.15, reverb=0.08, reverb_decay=0.4),
    "light_switch": dict(width=0.1, reverb=0.12, reverb_decay=0.45),
    "book_close": dict(width=0.15, reverb=0.12, reverb_decay=0.45),
}

# Lines by nature: ringing keys and chime bars, a motor. The "no whistle
# line" checks do not apply to them.
TONAL = ("keys_jingle", "doorbell", "phone_vibrate")


# -- helpers -----------------------------------------------------------------


def _oct_noise(rng, n, sr, pts, lo_slope=12.0, hi_slope=24.0):
    """Gaussian noise whose energy per octave follows `pts` [(Hz, dB), ...]
    (log-frequency interpolation, `lo_slope` / `hi_slope` dB per octave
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


def _oct_eq(x, sr, pts, lo_slope=12.0, hi_slope=24.0, pad=1024):
    """Filter `x` so a white input comes out with the octave balance `pts`
    [(Hz, dB per octave), ...] (zero phase)."""
    n = len(x)
    m = _water_fast(n + 2 * pad)
    f = np.fft.rfftfreq(m, 1.0 / sr)
    fp = np.log2(np.array([a for a, _ in pts], dtype=float))
    dp = np.array([b for _, b in pts], dtype=float)
    lf = np.log2(np.maximum(f, 1.0))
    db = np.interp(lf, fp, dp)
    db = db - lo_slope * np.clip(fp[0] - lf, 0.0, None) - hi_slope * np.clip(lf - fp[-1], 0.0, None)
    mag = 10.0 ** (db / 20.0) / np.sqrt(np.maximum(f, 1.0))
    mag[0] = 0.0
    xp = np.zeros(m)
    xp[pad : pad + n] = x
    return np.fft.irfft(np.fft.rfft(xp) * mag, m)[pad : pad + n]


def _place(out, at, y, g=1.0):
    """Add `g * y` into `out` from sample `at`, clipped to the buffer."""
    n = len(out)
    if at >= n or len(y) == 0:
        return
    if at < 0:
        y = y[-at:]
        at = 0
    k = min(len(y), n - at)
    if k > 0:
        out[at : at + k] += g * y[:k]


def _bump(sr, length, rise=0.3, power=1.0, k=None):
    """A one-shot envelope: raised-cosine rise over `rise` of it, cos fall
    (`length` s, or exactly `k` samples)."""
    k = max(4, int(length * sr) if k is None else int(k))
    a = int(np.clip(rise * k, 1, k - 2))
    e = np.empty(k)
    e[:a] = 0.5 - 0.5 * np.cos(np.pi * (np.arange(a) + 0.5) / a)
    e[a:] = 0.5 + 0.5 * np.cos(np.pi * (np.arange(k - a) + 0.5) / (k - a))
    return e**power


def _hit(sr, freqs, t60s, gains, rng, contact=0.0006, noise=0.3, length=None):
    """A small struck object (a latch, a bar, a cover) as a standalone clip:
    a half-sine contact force plus a short noise crack into damped modes."""
    L = int((length or 1.2 * max(t60s)) * sr) + 1
    c = max(2, int(contact * sr))
    exc = np.zeros(L)
    exc[: min(c, L)] = np.sin(np.pi * (np.arange(min(c, L)) + 0.5) / c)
    if noise > 0:
        k = min(L, max(2, int(3 * contact * sr)))
        exc[:k] += noise * rng.standard_normal(k) * np.exp(-np.arange(k) / max(1.0, contact * sr))
    return _fftconv(exc, _modes_ir(freqs, t60s, gains, sr, L), L)


def _train(n, sr, times, amps):
    """Impulses at `times` (s) with `amps` (signed or not)."""
    out = np.zeros(n)
    idx = (np.asarray(times) * sr).astype(int)
    ok = (idx >= 0) & (idx < n)
    np.add.at(out, idx[ok], np.asarray(amps, dtype=float)[ok])
    return out


def _dense_modes(crng, lo, hi, count, t60, spread=0.3):
    """`count` random modes over [lo, hi] (log-uniform), t60 around `t60`
    (shorter up high), random gains: a stiff plate or a body."""
    f = np.exp(crng.uniform(np.log(lo), np.log(hi), count))
    t = t60 * (lo / f) ** 0.35 * np.exp(crng.uniform(-spread, spread, count))
    g = crng.uniform(0.3, 1.0, count) * crng.choice((-1.0, 1.0), count)
    return f, t, g


def _rate_times(crng, rate, sr, jitter=0.0):
    """Event times of an inhomogeneous Poisson process with rate `rate`
    (per s, sampled at sr). `jitter` (0-1) blends towards a regular train
    (0 = Poisson, 1 = periodic at the local rate)."""
    cum = np.cumsum(rate) / sr
    total = cum[-1] if len(cum) else 0.0
    if total <= 0:
        return np.zeros(0)
    m = int(total + 10 * np.sqrt(total) + 10)
    if jitter <= 0:
        gaps = crng.exponential(1.0, m)
    else:
        shape = 1.0 / max(1e-3, (1.0 - jitter)) ** 2
        gaps = crng.gamma(shape, 1.0 / shape, m)
    u = np.cumsum(gaps)
    u = u[u < total]
    return np.interp(u, cum, np.arange(len(rate)) / sr)


def _onset(x, sr, level_db=-30.0):
    """Make sure `x` is audible from its first samples: a short fade-in of a
    faint copy of its first 2 ms where it starts too quietly (an object
    already touching or moving at the event time)."""
    a = max(2, int(0.0005 * sr))
    peak = float(np.max(np.abs(x))) + 1e-12
    if np.max(np.abs(x[: 2 * a])) < peak * 10 ** (level_db / 20.0):
        x = x.copy()
        x[: 2 * a] += peak * 10 ** (level_db / 20.0) * np.sin(np.pi * np.arange(2 * a) / (2 * a)) * np.hanning(2 * a)
    return x


# =============================================================================
# Keys
# =============================================================================


def _key_modes(crng):
    """One key: a thin brass plate ~5 cm long, ~2 mm thick, free at both ends
    (held on a ring). Free-free bar: f1 = 4.73^2/(2 pi L^2) sqrt(E h^2 / 12 rho)
    ~ 2.5-4 kHz for brass; overtones at 2.76, 5.40, 8.93 f1, plus the cut
    profile's torsional and plate modes in between. The class measures 8-16 kHz
    loudest (-5.6, -4.7 dB of the total), lows at -26 dB: a key's sound is its
    upper modes. In a bunch the keys lie on each other and the ring, which
    damps them: the class decays to -20 dB in ~32 ms (t60 ~0.07-0.16 s)."""
    f1 = crng.uniform(2300.0, 4200.0)
    fb = f1 * np.array([1.0, 2.756, 5.404, 8.933]) * (1.0 + crng.uniform(-0.02, 0.02, 4))
    ft = f1 * crng.uniform(1.5, 4.5, 3)  # torsion / plate modes of the cut blade
    fr = np.concatenate([fb, ft])
    t60 = np.concatenate([crng.uniform(0.07, 0.16, 4) * (fb[0] / fb) ** 0.3, crng.uniform(0.03, 0.08, 3)])
    g = np.concatenate([np.array([0.5, 0.9, 1.0, 0.8]), crng.uniform(0.2, 0.5, 3)]) * crng.uniform(0.7, 1.0, 7)
    return fr, t60, g


def _keys_jingle(ev, sr, rng, crng, p, seed):
    """A bunch of keys: 3-7 brass and steel keys and a split ring. Each key is
    a free-free plate (`_key_modes`); a shake throws the keys against each
    other, so every reversal of the hand is a cluster of 4-14 collisions over
    ~40-90 ms with falling force, and the hand reverses 3-5 times a second
    (the class: envelope modulation 2.4-4.6 Hz, 13 onsets/s, rise 8 ms,
    decay to -20 dB 32 ms). The contact between two keys lasts tens of
    microseconds, so it excites the upper modes most."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    nk = int(crng.integers(3, 8))
    keys = [_key_modes(crng) for _ in range(nk)]
    # the split ring: a steel torus, modes 1.6-3 kHz and up, short
    ring = (crng.uniform(1600, 2600) * np.array([1.0, 2.7, 5.1, 8.3]), (0.12, 0.08, 0.05, 0.03), (0.5, 0.6, 0.4, 0.3))
    objs = keys + [ring]
    trains = [np.zeros(n) for _ in objs]

    def cluster(t0, count, force, span):
        tt = t0 + np.sort(crng.uniform(0.0, span, count)) ** 1.3 / max(span, 1e-3) ** 0.3
        tt[0] = t0
        for i, t in enumerate(tt):
            a = force * np.exp(-2.2 * (t - t0) / max(span, 1e-3)) * crng.lognormal(0.0, 0.5)
            for j in crng.choice(len(objs), 2, replace=False):
                k = int(t * sr)
                if k < n:
                    trains[j][k] += a * crng.choice((-1.0, 1.0)) * crng.uniform(0.5, 1.0)

    t_end = dur - 0.25
    table = None
    if kind in (0, 2):
        t = 0.0
        if kind == 2:
            # the pocket: fabric rubbing, the keys chattering as they come out
            pk = min(crng.uniform(0.4, 0.7), 0.4 * dur)
            for t0 in np.sort(crng.uniform(0.0, pk, int(crng.integers(4, 9)))):
                cluster(t0, int(crng.integers(1, 4)), crng.uniform(0.15, 0.4), 0.03)
            cluster(0.0, 2, 0.3, 0.01)
            t = pk + crng.uniform(0.05, 0.15)
        f_shake = crng.uniform(3.0, 5.0)
        while t < t_end:
            cluster(t, int(crng.integers(4, 15)), crng.uniform(0.6, 1.0), crng.uniform(0.04, 0.09))
            t += 0.5 / f_shake * crng.uniform(0.8, 1.25)
    elif kind == 1:
        t = 0.0
        while t < t_end:
            cluster(t, int(crng.integers(1, 6)), crng.uniform(0.25, 0.8), crng.uniform(0.02, 0.12))
            t += crng.uniform(0.12, 0.45)
    else:
        # tossed onto a table: every key lands at once, then they settle
        cluster(0.0, int(crng.integers(10, 18)), 1.0, crng.uniform(0.04, 0.07))
        t = crng.uniform(0.08, 0.14)
        f = 0.6
        settle = min(0.8 * dur, crng.uniform(0.4, 0.8) + 0.2 * dur)
        while t < settle:
            cluster(t, int(crng.integers(1, 4)), f, 0.02)
            t += crng.uniform(0.04, 0.12) * (1.0 + 2.0 * t / settle)
            f *= crng.uniform(0.6, 0.85)
        # the table top under them: a short knock of a wooden panel
        tf, tt6, tg = _dense_modes(crng, 120.0, 1500.0, 14, 0.08)
        table = _hit(sr, tf, tt6, tg, crng, contact=0.0015, noise=0.4)
    out = np.zeros(n)
    for (fr, t60, g), tr in zip(objs, trains):
        if np.any(tr):
            exc = tr + 0.0  # a contact of ~30 us: an impulse at 48 kHz
            out += _fftconv(exc, _modes_ir(fr, t60, g, sr, n), n)
    # the collisions themselves: a tick of noise at each contact (the metal
    # surfaces scraping past each other)
    hits = np.sum(trains, axis=0)
    crack = _fftconv(np.abs(hits), rng.standard_normal(int(0.002 * sr)) * np.exp(-np.arange(int(0.002 * sr)) / (0.0003 * sr)), n)
    crack = _air_band(crack, sr, (3000.0, None, 2, 1.0))
    out = out / (np.abs(out).max() + 1e-12) + 0.25 * crack / (np.abs(crack).max() + 1e-12)
    if table is not None:
        _place(out, 0, table, 0.6 / (np.abs(table).max() + 1e-12))
    out = out * _fade_out(n, sr, min(0.15, 0.1 * dur))
    return out, _decorrelate(out, sr, crng, span=0.01)


# =============================================================================
# Doorbell
# =============================================================================


def _chime_bar(sr, f, length, rng, contact, t60=3.0, gain=1.0):
    """A tuned chime bar (a flat steel bar on felt, struck at its middle by
    a felt-tipped plunger): free-free bar modes 1, 2.756, 5.404, with the
    second weak (the strike is near its node), and a torsional mode near
    4.1 f (seen in the recordings), each decaying faster than the one
    below."""
    fr = f * np.array([1.0, 2.756, 4.12, 5.404])
    tt = (t60, 0.35 * t60, 0.22 * t60, 0.2 * t60)
    g = gain * np.array([1.0, 0.12, 0.18, 0.35])
    return _hit(sr, fr, tt, g, rng, contact=contact, noise=0.05, length=length)


def _doorbell(ev, sr, rng, crng, p, seed):
    """A mechanical door chime: pressing the button drives a solenoid
    plunger into the first bar (ding); letting go, the spring throws it back
    into the second bar (dong), a major third lower. The recordings show the
    two fundamentals a major third apart (ratio 1.26-1.29) between 490 and
    960 Hz, the bar's 5.4 f overtone near 2.6-4.5 kHz, nothing under 250 Hz
    (< -40 dB), and a ring that dies over 2-5 s. The plunger's felt tip
    makes a contact of ~0.5-1 ms (soft: the bars' high modes stay weak) and
    the plunger itself clacks against its stop. The electronic variant
    plays two decaying sine-ish tones through a small loudspeaker (300 Hz-5
    kHz, a little speaker distortion)."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    hi = crng.uniform(590.0, 760.0) if kind != 1 else crng.uniform(490.0, 560.0)
    lo = hi / crng.uniform(1.25, 1.28)
    gap = float(np.clip(0.22 * dur, 0.35, 0.9)) * crng.uniform(0.85, 1.15)
    out = np.zeros(n)
    L = n
    if kind == 3:
        t = np.arange(n) / sr

        def tone(f, at, t60):
            e = np.exp(-6.9 * np.clip(t - at, 0.0, None) / t60) * (t >= at)
            e = e * np.clip((t - at) / 0.003, 0.0, 1.0)
            ph = TAU * f * np.clip(t - at, 0.0, None)
            s = np.sin(ph) + 0.25 * np.sin(2 * ph + 0.3) + 0.12 * np.sin(3 * ph) + 0.15 * np.sin(5.404 * ph)
            return np.tanh(1.6 * s * e) / np.tanh(1.6)

        t60 = crng.uniform(1.0, 1.8)
        out += tone(hi, 0.0, t60) + tone(lo, gap * 0.8, t60 * 1.3)
        out = _air_band(out, sr, (350.0, 5000.0, 2, 1.0))
        out[: int(0.0005 * sr)] *= np.linspace(0.0, 1.0, int(0.0005 * sr))
    else:
        t60 = crng.uniform(2.5, 4.5) * (1.2 if kind == 1 else 1.0)
        contact = crng.uniform(0.0005, 0.001)
        presses = [(0.0, gap)]
        if kind == 2:
            p2 = gap + crng.uniform(0.35, 0.7)
            presses.append((p2, crng.uniform(0.25, 0.4)))
        for at, g in presses:
            d1 = _chime_bar(sr, hi, (L - int(at * sr)) / sr, crng, contact, t60)
            _place(out, int(at * sr), d1, 1.0)
            b = int((at + g) * sr)
            if b < n:
                d2 = _chime_bar(sr, lo, (L - b) / sr, crng, contact * 1.2, t60 * 1.1, gain=0.9)
                _place(out, b, d2, 1.0)
            # the plunger leaving and hitting its stop: a short clack
            for c in (at, at + g):
                ck = _hit(sr, crng.uniform(900, 1600) * np.array([1.0, 2.3, 3.7]), (0.012, 0.008, 0.005),
                          (1.0, 0.5, 0.3), crng, contact=0.0003, noise=0.5)
                _place(out, int(c * sr) + int(0.003 * sr), ck, 0.06 * np.abs(out).max() / (np.abs(ck).max() + 1e-12))
        out = _air_band(out, sr, (300.0, None, 2, 1.0))
    out = out * _fade_out(n, sr, min(0.4, 0.15 * dur))
    return out, _decorrelate(out, sr, crng, span=0.015)


# =============================================================================
# Scissors
# =============================================================================

_SCISSORS_OCT = [(125, -21.0), (250, -22.4), (500, -24.2), (1000, -20.3), (2000, -14.1), (4000, -8.4),
                 (8000, -4.8), (11000, -6.0)]


def _scissors_cut(ev, sr, rng, crng, p, seed):
    """Scissors: two steel blades ~10 cm long, pivoted, shearing. Closing,
    the cut point runs along the blades and the sheet fractures there (a
    dense crackle of tearing fibres, 2-12 kHz) while the blades rub (a
    bright hiss); at the end the blades or the handles meet (a metallic
    snip: blade modes, a free-free bar f1 ~ 1 kHz and 2.76, 5.4, 8.9 f1,
    damped by the hand to 20-40 ms). Opening is a softer swish and a tick
    of the pivot. The class is all top end (4-16 kHz octaves -8.4, -4.8,
    -10.6 dB; centroid 6.1 kHz), its clicks rise in 5 ms and fall in 7 ms,
    and a hand cuts 2-3 times a second (5.7 onsets/s)."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    b1 = crng.uniform(900.0, 1400.0)
    bf = np.concatenate([b1 * np.array([2.756, 5.404, 8.933]), _dense_modes(crng, 3000.0, 11000.0, 10, 0.02)[0]])
    bt = np.concatenate([(0.035, 0.025, 0.018), crng.uniform(0.008, 0.02, 10)])
    bg = np.concatenate([(0.3, 0.6, 0.5), crng.uniform(0.2, 0.6, 10) * crng.choice((-1.0, 1.0), 10)])
    blade_ir = _modes_ir(bf, bt, bg, sr, int(0.06 * sr))
    out = np.zeros(n)

    def snip(at, close, crackle, rate, rub, end=1.0):
        k = int(close * sr)
        if at >= n or k < 8:
            return
        k = min(k, n - at)
        tt = np.arange(k) / sr
        env = np.clip(tt / 0.004, 0.0, 1.0) * (0.6 + 0.4 * tt / close)
        if crackle > 0:
            times = _rate_times(crng, rate * env + 1.0, sr)
            amp = crng.pareto(2.2, len(times)) + 0.3
            tr = _train(k, sr, times, amp * crng.choice((-1.0, 1.0), len(times)))
            g = rng.standard_normal(int(0.0015 * sr)) * np.exp(-np.arange(int(0.0015 * sr)) / (0.00025 * sr))
            cr = _fftconv(tr, g, k)
            _place(out, at, _norm(cr) * env, crackle)
        if rub > 0:
            h = _oct_noise(rng, k, sr, _SCISSORS_OCT) * env
            _place(out, at, h / (np.abs(h).max() + 1e-12), rub)
        # the blades meet: a contact pulse into the blades
        e = at + k
        if end > 0 and e < n:
            exc = np.zeros(int(0.06 * sr))
            exc[0] = 1.0
            exc[1:6] += 0.4 * rng.standard_normal(5)
            sn = _fftconv(exc, blade_ir, len(exc))
            _place(out, e, _norm(sn), end)

    if kind == 3:
        # a gliding cut: the blades stay half open and are pushed through
        k = int(float(np.clip(0.6 * dur, 0.4, 1.6)) * sr)
        snip(0, k / sr, 0.25, 900.0, 0.5, end=0.0)
        # open at the start, a snip at the end
        snip(k + int(0.05 * sr), 0.08, 0.2, 600.0, 0.3, end=0.8)
    else:
        t = 0.0
        rate_hz = crng.uniform(2.0, 3.2)
        while t < dur - 0.25:
            close = crng.uniform(0.06, 0.14) * (1.6 if kind == 1 else 1.0)
            if kind == 0:
                snip(int(t * sr), close, 0.7, crng.uniform(600.0, 1500.0), 0.25, end=crng.uniform(0.6, 1.0))
            elif kind == 1:
                snip(int(t * sr), close, 0.25, crng.uniform(250.0, 500.0), 0.45, end=crng.uniform(0.25, 0.45))
            else:
                snip(int(t * sr), close * 0.7, 0.0, 0.0, 0.15, end=1.0)
            # opening: a swish and a pivot tick
            o = t + close + crng.uniform(0.03, 0.08)
            k = int(crng.uniform(0.05, 0.1) * sr)
            sw = _oct_noise(rng, k, sr, _SCISSORS_OCT) * _bump(sr, 0.0, 0.5, 1.0, k=k)
            _place(out, int(o * sr), sw / (np.abs(sw).max() + 1e-12), 0.08)
            tick = np.zeros(int(0.03 * sr))
            tick[0] = 1.0
            _place(out, int((o + k / sr) * sr), _norm(_fftconv(tick, blade_ir, len(tick))), 0.15)
            t += 1.0 / rate_hz * crng.uniform(0.8, 1.2)
    out = _onset(out, sr)
    out = out * _fade_out(n, sr, min(0.08, 0.06 * dur))
    return out, _decorrelate(out, sr, crng, span=0.006)


# =============================================================================
# Packing tape
# =============================================================================

_TAPE_OCT = [(125, -18.6), (250, -16.8), (500, -14.5), (1000, -14.3), (2000, -9.3), (4000, -6.8), (8000, -5.5),
             (11000, -7.0)]


def _peel(sr, rng, crng, speed, base_rate, roll_ir, roll_gain):
    """Adhesive peeling off the roll: the peel front sticks and slips. Each
    slip is a crack that drives the free span of tape (a wide film, a good
    radiator of the highs) and the roll; slips come at a few kHz, faster as
    the tape is pulled faster, never regular (`speed` is the pull speed
    curve, 0-1). Shaped to the class's octave balance."""
    k = len(speed)
    times = _rate_times(crng, base_rate * speed + 1.0, sr, jitter=0.35)
    amp = speed[np.minimum((times * sr).astype(int), k - 1)] ** 0.5 * crng.lognormal(0.0, 0.6, len(times))
    tr = _train(k, sr, times, amp * crng.choice((-1.0, 1.0), len(times)))
    crack = _oct_eq(tr, sr, _TAPE_OCT)
    crack = crack / (np.abs(crack).max() + 1e-12)
    roll = _fftconv(tr, roll_ir, k)
    roll = roll / (np.abs(roll).max() + 1e-12)
    return crack + roll_gain * roll


def _tape_pull(ev, sr, rng, crng, p, seed):
    """Tape pulled off a roll: the screech of peeling adhesive. The peel
    front of a pressure-sensitive tape pulled at 0.1-1 m/s goes into
    stick-slip at kHz rates (`_peel`); the free span of tape radiates the
    cracks (the class: 2-8 kHz loudest, octaves -9.3, -6.8, -5.5 dB;
    centroid 4.8 kHz; its peaks near 2.6-2.9, 3.7-4.1 and 5.2-5.9 kHz),
    and the roll (a cardboard core under layers of tape) rings at 500-1100
    Hz (the line many of the recordings have). Pulls last 0.1-0.6 s with a
    6.5 ms rise. A tape gun cuts the tape on a serrated blade (a short
    tearing crackle and a clack); a small roll's tape is torn by hand."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    rf = crng.uniform(480.0, 1100.0)
    small = kind == 3
    if small:
        rf *= 1.8
    roll_ir = _modes_ir(rf * np.array([1.0, 1.58, 2.1, 2.9]), (0.04, 0.03, 0.02, 0.015), (1.0, 0.5, 0.35, 0.2),
                        sr, int(0.08 * sr))
    roll_gain = crng.uniform(0.15, 0.45)
    out = np.zeros(n)
    pulls = []  # (start, length, rate)
    if kind == 0:
        pulls.append((0.0, float(np.clip(0.45 * dur, 0.3, 1.3)) * crng.uniform(0.8, 1.1), crng.uniform(2500, 4500)))
    elif kind == 1:
        t = 0.0
        while t < 0.85 * dur - 0.1:
            L = crng.uniform(0.1, 0.3)
            pulls.append((t, L, crng.uniform(2500, 5000)))
            t += L + crng.uniform(0.12, 0.35)
    elif kind == 2:
        pulls.append((0.0, float(np.clip(0.55 * dur, 0.4, 1.4)), crng.uniform(2000, 3500)))
    else:
        pulls.append((0.0, float(np.clip(0.3 * dur, 0.15, 0.5)), crng.uniform(4000, 6500)))
    for t0, L, rate in pulls:
        k = min(int(L * sr), n - int(t0 * sr))
        if k < 16:
            continue
        sp = _bump(sr, 0.0, crng.uniform(0.15, 0.35), 0.5, k=k)
        sp = np.maximum(sp, 0.3 * (np.arange(k) < int(0.004 * sr)))
        sp *= 1.0 + 0.4 * (_smooth(crng, k, sr, crng.uniform(6.0, 14.0)) - 0.5)
        y = _peel(sr, rng, crng, sp, rate, roll_ir, roll_gain)
        if kind == 2:
            # the tape laid onto the box: the panel takes the cracks too
            bf, bt, bg = _dense_modes(crng, 120.0, 600.0, 12, 0.06)
            box = _fftconv(y, _modes_ir(bf, bt, bg, sr, int(0.1 * sr)), k)
            y = y + 0.25 * box / (np.abs(box).max() + 1e-12)
        _place(out, int(t0 * sr), y * (0.4 if small else 1.0), 1.0 / (np.abs(y).max() + 1e-12))
    if kind in (2, 3):
        t0, L, _ = pulls[-1]
        e = int((t0 + L + crng.uniform(0.03, 0.12)) * sr)
        k = int(crng.uniform(0.03, 0.07) * sr)
        m = int(crng.integers(15, 40))
        tr = _train(k, sr, np.sort(crng.uniform(0.0, k / sr, m)), crng.lognormal(0.0, 0.5, m))
        tear = _oct_eq(tr, sr, _TAPE_OCT)
        _place(out, e, tear / (np.abs(tear).max() + 1e-12), 0.6 if small else 0.8)
        if kind == 2:
            cl = _hit(sr, *_dense_modes(crng, 300.0, 3000.0, 14, 0.05), crng, contact=0.0008, noise=0.4)
            _place(out, e + k, _norm(cl), 0.6)
    out = _onset(out, sr)
    out = out * _fade_out(n, sr, min(0.06, 0.05 * dur))
    return out, _decorrelate(out, sr, crng, span=0.008)


# =============================================================================
# Plastic bag
# =============================================================================

_BAG_OCT = [(125, -22.0), (250, -21.3), (500, -16.9), (1000, -11.8), (2000, -7.7), (4000, -5.6), (8000, -5.7),
            (11000, -8.0)]


def _crumple(sr, rng, crng, env, rate, alpha, tau, oct_pts):
    """Crumpling a thin film: the sheet holds, then a facet snaps through
    (buckles), many times a second; the snap sizes follow a power law (a few
    loud cracks, many small ones; Houle & Sethna, Kramer & Lobkovsky). Each
    snap is a broadband crack ringing a little patch of film (a resonance
    picked at random from 2-9 kHz, `tau` s), and the film rubbing on itself
    adds a soft hiss. `env` is the hand (0-1), `rate` the snaps per second
    at full squeeze."""
    n = len(env)
    times = _rate_times(crng, rate * env + 0.5, sr)
    amp = (crng.pareto(alpha, len(times)) + 1.0) ** 0.8
    amp *= np.interp(times, np.arange(n) / sr, env) ** 0.5
    sign = crng.choice((-1.0, 1.0), len(times))
    out = np.zeros(n)
    G = 6
    grp = crng.integers(0, G, len(times))
    m = int(6 * tau * sr) + 8
    tt = np.arange(m) / sr
    for g in range(G):
        sel = grp == g
        if not np.any(sel):
            continue
        tr = _train(n, sr, times[sel], amp[sel] * sign[sel])
        fc = np.exp(crng.uniform(np.log(1800.0), np.log(9000.0)))
        ir = rng.standard_normal(m) * np.exp(-tt / tau) + 1.5 * np.sin(TAU * fc * tt) * np.exp(-tt / tau)
        out += _fftconv(tr, ir, n)
    out = _oct_eq(out, sr, oct_pts)
    hiss = _oct_noise(rng, n, sr, oct_pts) * env
    return out / (np.abs(out).max() + 1e-12) + 0.08 * hiss / (np.abs(hiss).max() + 1e-12)


def _plastic_bag_rustle(ev, sr, rng, crng, p, seed):
    """A plastic carrier bag in the hands: a cloud of snapping facets
    (`_crumple`) whose rate follows the hands. The class measures the clicks
    as extremely short (a 2 ms rise, a 6 ms fall), 26 onsets a second, the
    energy at 2-8 kHz (octaves -7.7, -5.6, -5.7 dB, 16 kHz -12.8; centroid
    4.3 kHz), and the hands working at 2.5-4 Hz. Thin HDPE (a carrier bag)
    snaps crisply; a thick LDPE bin bag snaps softer and lower. Shaken open,
    the bag flaps (big, low air pushes at 5-8 Hz with a sharp snap each
    time the film goes taut)."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    t = np.arange(n) / sr
    hand = crng.uniform(2.5, 4.0)
    if kind == 0:
        env = 0.35 + 0.65 * np.abs(np.sin(np.pi * hand * t + crng.uniform(0, np.pi)))
        env *= 0.7 + 0.3 * _smooth(crng, n, sr, 2.0)
        y = _crumple(sr, rng, crng, env, crng.uniform(250, 450), 1.6, crng.uniform(0.0008, 0.0015), _BAG_OCT)
    elif kind == 1:
        env = _smooth(crng, n, sr, 5.0) ** 2.5
        for c in crng.uniform(0.0, dur, int(dur * crng.uniform(1.5, 3.0))):
            env += 0.7 * np.exp(-0.5 * ((t - c) / 0.06) ** 2)
        env = np.clip(env, 0.0, 1.0)
        y = _crumple(sr, rng, crng, env, crng.uniform(120, 250), 1.5, crng.uniform(0.0008, 0.0015), _BAG_OCT)
    elif kind == 2:
        fl = crng.uniform(4.5, 7.5)
        ph = np.sin(TAU * fl * t)
        env = 0.2 + 0.8 * np.abs(ph) ** 3
        y = _crumple(sr, rng, crng, env, crng.uniform(150, 300), 1.5, 0.001, _BAG_OCT)
        # the film going taut at each reversal: a sharp snap and a push of air
        flap = _oct_noise(rng, n, sr, [(60, -4), (150, 0), (400, -8), (1500, -20)]) * (0.5 + 0.5 * ph) ** 2
        y = y + 0.35 * flap / (np.abs(flap).max() + 1e-12)
        for k in np.arange(0.0, dur - 0.1, 1.0 / fl) + 0.5 / fl:
            sn = _train(int(0.01 * sr), sr, [0.0], [1.0])
            sn = _oct_eq(sn + 0.3 * rng.standard_normal(len(sn)) * np.exp(-np.arange(len(sn)) / (0.0008 * sr)),
                         sr, _BAG_OCT)
            _place(y, int(k * sr), sn / (np.abs(sn).max() + 1e-12), crng.uniform(0.3, 0.8))
    else:
        env = 0.3 + 0.7 * np.abs(np.sin(np.pi * hand * 0.8 * t + crng.uniform(0, np.pi))) ** 1.5
        oct_soft = [(f, d - (4.0 if f >= 4000 else 0.0) + (3.0 if f <= 500 else 0.0)) for f, d in _BAG_OCT]
        y = _crumple(sr, rng, crng, env, crng.uniform(150, 300), 2.0, crng.uniform(0.0015, 0.0025), oct_soft)
    y = _onset(y, sr)
    y = y * _fade_out(n, sr, min(0.15, 0.08 * dur))
    # two hands: each ear hears a different part of the bag
    return y, _decorrelate(y, sr, crng, span=0.012)


# =============================================================================
# Phone vibrating
# =============================================================================


def _phone_vibrate(ev, sr, rng, crng, p, seed):
    """A phone's vibration motor (an eccentric rotating mass) shaking the
    phone on a surface. The 15 recordings: the motor's line at 135-235 Hz
    (median ~175) with its 2nd harmonic 7-29 dB down, nearly everything in
    the 125-250 Hz octaves (-6.2, -3.2 dB; the rest under -25 dB), and the
    case rattling on the table at 1.3-2.7 kHz, 10-35 dB down. A call buzzes
    ~1.1 s in every 2 s; a notification is one or two short buzzes. The
    motor spins up in ~40 ms (the class's rise) and coasts down in ~30 ms.
    On a hard table the phone chatters against it once a turn (a click train
    through the case and the table); on a soft surface there is only the
    muffled hum."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    fm = crng.uniform(150.0, 215.0)
    pattern = []  # (start, on)
    if kind in (0, 2, 3):
        on = crng.uniform(0.9, 1.2)
        cyc = crng.uniform(1.8, 2.1)
        s = 0.0
        while s < dur - 0.3:
            pattern.append((s, min(on, dur - s - 0.1)))
            s += cyc
    else:
        s = 0.0
        while s < dur - 0.3:
            b = crng.uniform(0.18, 0.35)
            pattern.append((s, b))
            pattern.append((s + b + crng.uniform(0.12, 0.25), crng.uniform(0.18, 0.35)))
            s += crng.uniform(1.5, 2.2)
    rattle_db = {0: crng.uniform(-24, -14), 1: crng.uniform(-24, -14), 2: crng.uniform(-14, -6), 3: -60.0}[kind]
    tf = crng.uniform(170.0, 300.0) * np.array([1.0, 2.3, 3.9, 6.1])
    table = _modes_ir(tf, (0.1, 0.07, 0.05, 0.035), (1, 0.7, 0.5, 0.3), sr, int(0.15 * sr))
    cf, ct, cg = _dense_modes(crng, 1200.0, 2800.0 if kind != 2 else 5000.0, 10, 0.02)
    case = _modes_ir(cf, ct, cg, sr, int(0.05 * sr))
    hum = np.zeros(n)
    exc = np.zeros(n)
    h2 = crng.uniform(0.05, 0.4)
    for s, on in pattern:
        a = int(s * sr)
        k = min(int(on * sr), n - a)
        if k < int(0.05 * sr):
            continue
        tt = np.arange(k) / sr
        spin = 1.0 - np.exp(-tt / 0.03)
        stop = np.exp(-np.clip(tt - (k / sr - 0.04), 0.0, None) / 0.015)
        f = fm * (0.55 + 0.45 * spin) * (0.7 + 0.3 * stop) * (1.0 + 0.006 * np.sin(TAU * crng.uniform(2, 5) * tt))
        lev = spin * stop
        lev[: int(0.0005 * sr)] = np.maximum(lev[: int(0.0005 * sr)], 0.0)
        hum[a : a + k] += _harmonic(f, sr, (1.0, h2, 0.5 * h2 * h2, 0.08 * h2)) * np.maximum(lev, 0.03 * (tt > 0))
        ph = np.cumsum(f) / sr
        idx = np.nonzero(np.diff(np.floor(ph)) > 0)[0] + 1
        np.add.at(exc, a + idx, (lev[idx] ** 2) * crng.uniform(0.4, 1.0, len(idx)))
    if kind == 3:
        hum = _air_band(hum, sr, (None, 600.0, 2, 1.0))
    rattle = _fftconv(exc, case, n)
    knock = _fftconv(exc, table, n)
    out = _norm(hum) + 0.35 * _norm(knock) * (kind != 3)
    out = out + 10 ** (rattle_db / 20) * _norm(rattle)
    out = _onset(out, sr)
    out = out * _fade_out(n, sr, min(0.05, 0.05 * dur))
    return out, _decorrelate(out, sr, crng, span=0.006)


# =============================================================================
# Light switch
# =============================================================================


def _switch_click(sr, crng, rng, mseed, bright=1.0, body=0.4, ring=0.0):
    """One snap of a switch: the over-centre spring throws the rocker onto
    its stop (a hard plastic click, 2-10 kHz) and the contacts together a
    millisecond later; the back box and the wall plate ring under it (a few
    hundred Hz to 1.5 kHz, short)."""
    c = _desk_hit(sr, rng, 0.04, (2000.0 * bright, 10000.0), 0.006, count=14, mseed=mseed,
                  body=(300.0, 1500.0, 0.02, 10, body))
    c2 = _desk_hit(sr, rng, 0.03, (2500.0 * bright, 9000.0), 0.004, count=10, mseed=mseed + 7)
    y = np.zeros(int(0.06 * sr))
    _place(y, 0, c, 1.0)
    _place(y, int(crng.uniform(0.0008, 0.002) * sr), c2, crng.uniform(0.3, 0.6))
    if ring > 0:
        f, t, g = _dense_modes(crng, 3000.0, 7000.0, 6, 0.04)
        _place(y, 0, _norm(_hit(sr, f, t, g, rng, contact=0.0002, noise=0.2)), ring)
    return y


def _light_switch(ev, sr, rng, crng, p, seed):
    """A wall light switch: the finger pushes the rocker past its centre and
    a spring snaps it over (`_switch_click`). The recordings (3 clips, so
    loosely): all top end (2-8 kHz octaves -7.8, -3.5, -6.3 dB; centroid 4
    kHz), a 2 ms rise and a 7 ms decay. A metal toggle rings a little; a
    pull-cord switch is a ratchet in a ceiling box, a heavier clack with the
    cord's bead tapping back. The click has a physical length: the slot only
    places it."""
    n = _n(ev, sr)
    kind = seed % 4
    ms = int(crng.integers(1 << 30))
    out = np.zeros(n)
    if kind == 0:
        _place(out, 0, _switch_click(sr, crng, rng, ms), 1.0)
    elif kind == 1:
        _place(out, 0, _switch_click(sr, crng, rng, ms, bright=1.2, body=0.25, ring=0.25), 1.0)
    elif kind == 2:
        _place(out, 0, _switch_click(sr, crng, rng, ms), 1.0)
        gap = min(crng.uniform(0.25, 0.5), max(0.05, n / sr - 0.12))
        _place(out, int(gap * sr), _switch_click(sr, crng, rng, ms + 3), crng.uniform(0.8, 1.0))
    else:
        cl = _switch_click(sr, crng, rng, ms, bright=0.6, body=0.9)
        _place(out, 0, cl, 1.0)
        f, t, g = _dense_modes(crng, 600.0, 3000.0, 8, 0.02)
        bead = _norm(_hit(sr, f, t, g, rng, contact=0.0004, noise=0.4))
        for i in range(int(crng.integers(1, 3))):
            at = crng.uniform(0.08, 0.16) * (i + 1)
            if at < n / sr - 0.05:
                _place(out, int(at * sr), bead, 0.15 * 0.6**i)
    out = out * _fade_out(n, sr, min(0.02, 0.1 * n / sr))
    return out, _decorrelate(out, sr, crng, span=0.005)


# =============================================================================
# Book
# =============================================================================


def _book_close(ev, sr, rng, crng, p, seed):
    """A book shut: the pages riffle down (a soft papery flutter rising over
    50-150 ms), the cover sweeps the air out from between the leaves (a
    puff: the expelled volume, ~0.5-1 l in ~30 ms, radiates a low pressure
    pulse at 50-150 Hz) and the boards slap onto the block of paper (a
    damped knock of the board, 100-600 Hz, contact 2-4 ms). The one
    recording found measures it all at the bottom: 63 and 125 Hz octaves
    -2.8 and -4.3 dB, centroid 144 Hz, a 9 ms rise, a 24 ms decay."""
    n = _n(ev, sr)
    dur = n / sr
    kind = seed % 4
    heavy = {0: 1.0, 1: 0.45, 2: 1.4, 3: 0.9}[kind]
    out = np.zeros(n)
    riff = min(crng.uniform(0.05, 0.14), 0.4 * dur)
    k = int(riff * sr)
    rf = _oct_noise(rng, k, sr, [(250, -18), (1000, -6), (3000, 0), (7000, -6), (10000, -14)])
    rf *= np.linspace(0.15, 1.0, k) ** 2 * (0.6 + 0.4 * _smooth(crng, k, sr, 60.0))
    rf[: max(2, int(0.0005 * sr))] *= np.linspace(0.0, 1.0, max(2, int(0.0005 * sr)))
    _place(out, 0, rf / (np.abs(rf).max() + 1e-12), 0.12 * (1.4 if kind == 1 else 1.0))
    # the puff of air: one cycle of a low pressure pulse (raised cosine, its
    # derivative is what radiates)
    w = int(crng.uniform(0.006, 0.012) * sr)
    pulse = np.diff(np.concatenate([[0.0], _bump(sr, 0.0, 0.5, 2.0, k=w)]))
    pulse = _air_band(np.concatenate([pulse, np.zeros(int(0.05 * sr))]), sr, (40.0, 400.0, 2, 1.0))
    _place(out, k - w // 2, pulse / (np.abs(pulse).max() + 1e-12), 0.9 * heavy)
    f, t, g = _dense_modes(crng, 90.0, 700.0, 16, 0.06 if kind != 1 else 0.03)
    board = _norm(_hit(sr, f, t, g, rng, contact=crng.uniform(0.002, 0.004), noise=0.25))
    _place(out, k, board, 0.8 * heavy)
    # the pages and the cloth: a short slap of paper
    sl = _oct_noise(rng, int(0.02 * sr), sr, [(500, -12), (2000, 0), (6000, -6), (10000, -15)])
    sl *= np.exp(-np.arange(len(sl)) / (0.004 * sr))
    _place(out, k, sl / (np.abs(sl).max() + 1e-12), 0.25 * (1.6 if kind == 1 else 1.0))
    if kind == 3:
        # put down on a table
        at = k + int(float(np.clip(0.35 * dur, 0.25, 0.8)) * sr)
        tf, tt6, tg = _dense_modes(crng, 70.0, 900.0, 18, 0.1)
        _place(out, at, _norm(_hit(sr, tf, tt6, tg, rng, contact=0.004, noise=0.2)), 0.7)
    out = _onset(out, sr)
    out = out * _fade_out(n, sr, min(0.05, 0.1 * dur))
    return out, _decorrelate(out, sr, crng, span=0.008)


# -- the measured octave balance ---------------------------------------------

# Median octave-band levels (dB of the total, bands centred 63 Hz-8 kHz) of
# the active frames of the reference recordings of each class.
_OCT_C = (63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0)
_REF_OCT = {
    "book_close": (-2.8, -4.3, -15.7, -17.8, -16.0, -16.2, -22.0, -25.0),
    "doorbell": (-47.6, -44.2, -40.0, -17.8, -12.8, -16.5, -13.3, -19.2),
    "keys_jingle": (-26.9, -26.7, -25.3, -24.2, -20.2, -15.0, -12.8, -5.6),
    "light_switch": (-17.9, -18.7, -16.0, -15.7, -14.5, -7.8, -3.5, -6.3),
    "phone_vibrate": (-23.7, -6.2, -3.2, -25.9, -28.6, -27.5, -30.6, -34.1),
    "plastic_bag_rustle": (-24.6, -22.0, -21.3, -16.9, -11.8, -7.7, -5.6, -5.7),
    "scissors_cut": (-19.2, -21.0, -22.4, -24.2, -20.3, -14.1, -8.4, -4.8),
    "tape_pull": (-25.8, -18.6, -16.8, -14.5, -14.3, -9.3, -6.8, -5.5),
}
# How far each class is pulled toward its measured balance. The physics
# sets the lines and the time structure; this corrects what the models leave
# out (the room, the microphone, the table under the source).
_MATCH = {r: (0.6, 10.0) for r in _REF_OCT}
_MATCH["doorbell"] = (0.6, 14.0)


def _match_oct(x, sr, role, pad=4096):
    """Tilt `x` toward the class's measured octave balance with a smooth
    zero-phase EQ through the octave centres; the tail keeps its true zero."""
    strength, limit = _MATCH[role]
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    nz = np.nonzero(x)[0]
    if not len(nz):
        return x
    last = int(nz[-1]) + 1
    m = _water_fast(n + 2 * pad)
    xp = np.zeros(m)
    xp[pad : pad + n] = x
    X = np.fft.rfft(xp)
    f = np.fft.rfftfreq(m, 1.0 / sr)
    c = np.array(_OCT_C)
    P = np.abs(X) ** 2
    be = np.array([P[(f >= a / np.sqrt(2)) & (f < a * np.sqrt(2))].sum() for a in c]) + 1e-20
    cur = 10.0 * np.log10(be / be.sum())
    want = np.array(_REF_OCT[role])
    want = want - 10.0 * np.log10(np.sum(10.0 ** (want / 10.0)))
    g = np.clip(strength * (want - cur), -limit, limit)
    gdb = np.interp(np.log2(np.maximum(f, 1.0)), np.log2(c), g)
    y = np.fft.irfft(X * 10.0 ** (gdb / 20.0), m)[pad : pad + n]
    y[last:] = 0.0
    k = min(int(0.004 * sr), last)
    y[last - k : last] *= np.linspace(1.0, 0.0, k) ** 2
    return y


def _matched(role, fn):
    def run(ev, sr, rng, crng, p, seed):
        L, R = fn(ev, sr, rng, crng, p, seed)
        return _match_oct(L, sr, role), _match_oct(R, sr, role)

    run.__doc__ = fn.__doc__
    run.__name__ = fn.__name__
    return run


FNS = {
    "keys_jingle": _keys_jingle,
    "doorbell": _doorbell,
    "scissors_cut": _scissors_cut,
    "tape_pull": _tape_pull,
    "plastic_bag_rustle": _plastic_bag_rustle,
    "phone_vibrate": _phone_vibrate,
    "light_switch": _light_switch,
    "book_close": _book_close,
}

FNS = {r: _matched(r, fn) for r, fn in FNS.items()}

assert set(FNS) == set(ROLES) == set(VARIANTS) == set(PARAMS)
