"""Furniture and door sounds: a door creaking on its hinges, a chair dragged
on the floor, a sliding door on its track and a bed's springs. (A drawer on
its runners, curtain rings on a rail and a key turning in a lock were built
and dropped: none convinced the judges.)

Built like the other v2 kits and rendered through the same
`foley.render_foley` path (high-pass, smooth low-pass, peak normalisation, a
small reverb, fades to exactly zero, constant-power pan). Every model is a
physical description of the source. Most of these sounds are friction, and
friction is stick-slip: the two surfaces stick, the force builds, they slip,
they stick again. Each slip is a short force pulse into whatever rings (a
door panel, a chair frame, a spring). Slow, heavy sliding slips
a few dozen times a second, unevenly: a creak, a judder. Faster, or with
more grip, the slips lock into a steady rate of hundreds of times a second
and the pulse train becomes a tone, the squeal, whose pitch follows the
sliding speed and jumps between the resonances that hold it. One model
(`_slips`) covers the whole range, from a few ticks to the squeal; what
rings under it, how fast it runs and how regular it is makes each role.
Rolling (a sliding door's wheels) is a Poisson rain of tiny impacts, and
latches and stops are force pulses into banks of damped modes.
No samples, no voices.

The numbers were measured on small CC0 sets from the FSD50K eval split
(Door + Squeak titled creak/squeak/screech: 25 clips, Sliding_door: 12,
Squeak titled chair/floor/cupboard: 5) and on ESC-50 door_wood_creaks (40
clips, analysis only): octave-band balance of the active frames (63 Hz-8 kHz, dB re the loudest band:
`_PROFILE`), the centroid and 95 % roll-off, the active length, the
squeal's line track (f0 range) and the onset rate. They are quoted next to
the code that uses them ("ref:"). Like `kit_street`, the long-term spectrum
is pulled part of the way towards the measured profile, the way a
recordist's distance and microphone would colour it; no audio from the
references is in here.

Same contract as `natural.py`: fn(ev, sr, rng, crng, p, seed) -> (left,
right), `crng` picks the documented variant (`VARIANTS`, `seed % 4`), `rng`
is the event's own noise (so a repeated hit in a cue is the same object, not
a copy). Every model is deterministic.
"""

from __future__ import annotations

import numpy as np
try:
    from scipy.signal import resample_poly
except ImportError:  # Pyodide / numpy-only browser runtime
    resample_poly = None

from .foley import _fade_out, _fftconv, _modes_ir, _norm, _smooth
from .kit_street import _onset, _strike
from .natural import _air_band, _decorrelate, _n

ROLES = (
    "door_open_creak",
    "chair_scrape",
    "sliding_door",
    "bed_creak",
)

VARIANTS = {
    "door_open_creak": "seed % 4 = 0 old door opened slowly (latch, long creak), 1 creaky door swung shut "
                       "(squeal, then the latch), 2 quick squeaky door opened, 3 door creaked open and shut again",
    "chair_scrape": "seed % 4 = 0 chair pushed back from a table, 1 chair dragged across the floor, "
                    "2 metal chair scraped on a tiled floor, 3 chair pulled in and set down",
    "sliding_door": "seed % 4 = 0 glass patio door slid open, 1 patio door slid shut (bump, latch), "
                    "2 wardrobe sliding door, 3 heavy barn door on a steel track",
    "bed_creak": "seed % 4 = 0 someone sits down on an old bed, 1 rolling over in bed, "
                 "2 bouncing on the bed, 3 getting up off the bed",
}

PARAMS: dict[str, dict[str, float]] = {
    "door_open_creak": dict(width=0.3, reverb=0.14, reverb_decay=0.7),
    "chair_scrape": dict(width=0.25, reverb=0.12, reverb_decay=0.6),
    "sliding_door": dict(width=0.35, reverb=0.1, reverb_decay=0.6),
    "bed_creak": dict(width=0.3, reverb=0.08, reverb_decay=0.5),
}

# A hinge's squeal, a chair leg's judder and a spring's squeak are stick-slip
# locked into a steady rate: a tone by nature (like a bell's partials), so the
# "no whistle line" and "no buzz" checks do not apply to them.
TONAL = ("door_open_creak", "chair_scrape", "bed_creak")

# Octave-band balance of the CC0 references (63, 125, ..., 8000 Hz; dB re the
# loudest band, median over clips, active frames only).
_CENTRES = 63.0 * 2.0 ** np.arange(8)
_PROFILE = {
    # FSD door creaks (25) and ESC-50 door_wood_creaks (40), averaged
    "door_open_creak": (-19.0, -13.0, -9.0, -6.0, -4.3, -4.0, -8.3, -12.0),
    "sliding_door": (-5.5, -4.5, -2.7, -4.0, -6.9, -7.0, -10.4, -18.9),  # 12 clips
}


# -- helpers -------------------------------------------------------------------


def _color(x, sr, prof, crng, amount=0.6, spread=1.5, cut=24.0, boost=12.0):
    """Pull the long-term octave balance of `x` part of the way (`amount`)
    towards the measured profile `prof`, smooth in log frequency, zero phase,
    with `spread` dB of per-seed scatter per band. Outside the measured
    octaves the gain is held flat."""
    n = len(x)
    pad = 4096
    m = 1 << (n + 2 * pad - 1).bit_length()
    X = np.fft.rfft(np.pad(x, (pad, pad)), m)
    f = np.fft.rfftfreq(m, 1.0 / sr)
    P = np.abs(X) ** 2
    lo, hi = _CENTRES / np.sqrt(2.0), _CENTRES * np.sqrt(2.0)
    e = np.array([P[(f >= a) & (f < b)].sum() for a, b in zip(lo, hi)]) + 1e-30
    meas = 10 * np.log10(e / e.max())
    g = (np.asarray(prof) - meas) * amount + crng.normal(0.0, spread, len(e))
    g = np.clip(g - g.max(), -cut, 0.0) + min(boost, g.max())
    gf = np.interp(np.log2(np.maximum(f, 1.0)), np.log2(_CENTRES), g)
    return np.fft.irfft(X * 10 ** (gf / 20), m)[pad : pad + n]


def _slips(rng, n, sr, rate, amp, jit, shimmer=0.25, width=0.00012, up=4):
    """Stick-slip friction as a force signal. `rate` (Hz, per sample) is how
    often the surfaces slip, `amp` (per sample, >= 0) how hard; `jit` (per
    sample, a fraction of one period) how unevenly. Slip k fires where the
    integrated rate passes k, moved by its own jitter, with its own size
    (`shimmer`). Each slip is a raised-cosine pulse `width` s long, placed
    on a 4x finer grid and decimated, so a squeal at a kHz keeps a clean
    pitch. A slow rate with a large jitter is a creak; a fast, steady one is
    a squeal."""
    t = np.arange(n) / sr
    ph = np.cumsum(np.maximum(rate, 0.5)) / sr
    k = int(ph[-1])
    out = np.zeros(n)
    if k < 1:
        return out
    pos = np.arange(1, k + 1, dtype=float)
    jj = np.interp(pos, ph, np.broadcast_to(jit, (n,)))
    pos = pos + rng.normal(0.0, 1.0, k) * jj
    tm = np.interp(pos, ph, t)
    sh = np.interp(tm, t, np.broadcast_to(shimmer, (n,)))
    a = np.interp(tm, t, np.broadcast_to(amp, (n,))) * np.clip(1.0 + sh * rng.standard_normal(k), 0.15, None)
    srh = sr * up
    hi = np.zeros(n * up + 8)
    np.add.at(hi, np.clip((tm * srh).astype(int), 0, n * up - 1), a)
    w = max(3, int(width * srh))
    win = np.hanning(w + 2)[1:-1]
    hi = np.convolve(hi, win / win.sum())[: n * up]
    if resample_poly is not None:
        return resample_poly(hi, 1, up)[:n] * up
    # numpy-only anti-aliased decimation (exact Nyquist truncation via rFFT)
    spec = np.fft.rfft(hi)
    return np.fft.irfft(spec[: n // 2 + 1], n=n)


def _ring(x, sr, freqs, t60s, gains):
    """Drive a bank of damped modes with the force `x` (same length)."""
    n = len(x)
    return _fftconv(x, _modes_ir(freqs, t60s, gains, sr, n), n)


def _wood_modes(crng, f_lo, f_hi, k, t_lo=0.015, t_hi=0.06):
    """A wooden panel's modes: `k` log-spread frequencies, short decays."""
    f = np.sort(np.exp(crng.uniform(np.log(f_lo), np.log(f_hi), k)))
    return f, crng.uniform(t_lo, t_hi, k) * (f_lo / f) ** 0.25, crng.uniform(0.4, 1.0, k)


def _bump(t, t0, length, power=1.0):
    """A smooth 0 -> 1 -> 0 hump from t0 over `length` s (a push, a pull)."""
    u = np.clip((t - t0) / max(length, 1e-3), 0.0, 1.0)
    return np.sin(np.pi * u) ** power


def _band(rng, n, sr, lo, hi, order=2):
    return _air_band(rng.standard_normal(n), sr, (lo, hi, order, 1.0))


def _grains(rng, n, sr, rate, lo, hi, cap=60000):
    """A Poisson rain of tiny impacts (balls in a runner, a wheel on grit):
    `rate` per second per sample, each a one-sample pulse of random size,
    band-limited to [lo, hi]. Random in time, so it never buzzes."""
    lam = np.maximum(rate, 0.0) / sr
    hit = rng.random(n) < lam
    out = np.zeros(n)
    idx = np.nonzero(hit)[0][:cap]
    out[idx] = rng.uniform(0.2, 1.0, len(idx)) * rng.choice((-1.0, 1.0), len(idx))
    return _air_band(out, sr, (lo, hi, 2, 1.0))


def _finish(mono, sr, crng, dur, fade=0.12, taps=5):
    mono = mono * _onset(len(mono), sr) * _fade_out(len(mono), sr, min(fade, 0.1 * dur))
    return mono, _decorrelate(mono, sr, crng, taps=taps)


# =============================================================================
# Door creak
# =============================================================================


def _hinge(rng, crng, n, sr, t, t0, length, f_sq, speed, squeal=0.7, gain=1.0):
    """One swing of a door on a dry hinge: force signal of the pin rubbing in
    its knuckle. `speed` shapes the swing (0..1 over [t0, t0 + length]): below
    the threshold the hinge creaks (20-90 slips a second, very uneven), above
    it the stick-slip locks into a squeal near `f_sq` whose pitch rises with
    the speed and now and then hops to another resonance of the leaf."""
    v = speed
    vth = 1.0 - squeal  # how much of the swing squeals
    creak_rate = 18.0 + 85.0 * np.clip(v / max(vth, 0.05), 0, 1) ** 1.3
    # the squeal hops between the leaf's resonances (ratios seen in the
    # refs' line tracks: a jump of a fifth or so, then back)
    hop = np.ones(n)
    th = t0 + length * np.sort(crng.uniform(0.15, 0.85, int(crng.integers(1, 4))))
    for a, b in zip(th[::2], np.r_[th[1::2], t0 + length][: len(th[::2])]):
        hop[(t >= a) & (t < b)] = crng.choice((0.68, 0.8, 1.25, 1.4))
    hop = np.convolve(hop, np.ones(int(0.008 * sr)) / int(0.008 * sr), mode="same")
    wander = 1.0 + 0.04 * (_smooth(rng, n, sr, 5.0) - 0.5)
    sq_rate = f_sq * hop * (0.85 + 0.3 * v) * wander
    sq = np.clip((v - vth) / 0.08, 0.0, 1.0)  # how far the hinge is locked
    rate = creak_rate * (1 - sq) + sq_rate * sq
    jit = 0.28 * (1 - sq) + _DOOR["jit"] * sq
    act = (t >= t0) & (t <= t0 + length)
    amp = gain * act * (0.25 + 0.75 * v) ** 0.8 * (1.0 + 0.6 * sq)
    amp = amp * (0.7 + 0.3 * _smooth(rng, n, sr, 9.0))
    return _slips(rng, n, sr, rate, amp, jit, shimmer=0.35 * (1 - sq) + 0.08)


_DOOR = dict(jit=0.012, hinge=1.0, amount=0.8, prof="door_esc")  # door_esc: +0.02 esc, +0.02 fsd over the mixed profile
_PROFILE["door_esc"] = (-23.1, -15.2, -11.1, -7.5, -3.7, -0.8, -4.7, -12.2)  # ESC-50 door_wood_creaks only


def _door_open_creak(ev, sr, rng, crng, p, seed):
    """A door on dry hinges. The steel pin turns in the knuckle under the
    door's weight: stick-slip friction. Pushed slowly it slips a few dozen
    times a second (a creak); faster it locks into a squeal, hundreds of
    slips a second, whose pitch follows the swing and hops between the
    leaf's resonances. Every slip rings the hinge leaves (steel, 1-4 kHz,
    ~50 ms) and the door panel (a wooden slab: dense modes 150 Hz-3 kHz,
    15-60 ms), which is what makes it a door and not a violin. The latch:
    the handle turns (a spring and a small click), the bolt slides out of
    the strike; at the end of a closing swing the bolt rides the strike
    plate's ramp and snaps in (two steel clacks) as the door meets the stop
    (a soft wooden knock, not a slam).
    ref (FSD door creaks, 25 clips + ESC-50 door_wood_creaks, 40): bands
    63..8k ~ -19/-13/-9/-6/-4.3/-4/-8.3/-12 dB, centroid 0.9-3.5 kHz, squeal
    line f0 350-1600 Hz (median ~600), active 1-6 s."""
    n = _n(ev, sr)
    dur = n / sr
    t = np.arange(n) / sr
    kind = seed % 4
    f_sq = np.exp(crng.uniform(np.log(380.0), np.log(1100.0))) * (1.35 if kind == 2 else 1.0)
    pf, pt, pg = _wood_modes(crng, 140.0, 3200.0, 22)
    hinge_f = crng.uniform(1300.0, 1900.0) * np.array((1.0, 1.62, 2.35, 3.1)) * crng.uniform(0.95, 1.05, 4)
    force = np.zeros(n)
    latch = np.zeros(n)
    knock = np.zeros(n)
    lat_f = np.array((1500.0, 2300.0, 3300.0, 4200.0)) * crng.uniform(0.85, 1.15, 4)

    def unlatch(t0):
        # the lever handle: spring and a small click, the bolt slides back
        _strike(latch, sr, int(t0 * sr), 0.5, 0.0003, lat_f * 1.2, (0.012, 0.01, 0.008, 0.006), (1.0, 0.6, 0.4, 0.2))
        tb = t0 + crng.uniform(0.04, 0.08)
        _strike(latch, sr, int(tb * sr), 0.8, 0.0006, lat_f, (0.025, 0.02, 0.014, 0.01), (1.0, 0.7, 0.5, 0.3))
        _strike(knock, sr, int(tb * sr), 0.3, 0.002, pf[:6], pt[:6] * 1.5, pg[:6])
        return tb

    def latch_in(t0, force_):
        # the bolt rides the strike's ramp and snaps in as the door meets the stop
        _strike(knock, sr, int(t0 * sr), force_, crng.uniform(0.0025, 0.004), pf[:8], pt[:8] * 2.0, pg[:8])
        for dt, a in ((0.0, 1.0), (crng.uniform(0.006, 0.014), 0.6)):
            _strike(latch, sr, int((t0 + dt) * sr), force_ * a, 0.0003, lat_f, (0.03, 0.022, 0.016, 0.01), (1.0, 0.7, 0.5, 0.3))

    def swing(t0, length, squeal, gain=1.0, shape=0.8):
        sp = _bump(t, t0, length, shape) * (0.8 + 0.4 * _smooth(rng, n, sr, 2.5))
        return _hinge(rng, crng, n, sr, t, t0, length, f_sq * crng.uniform(0.9, 1.1), np.clip(sp, 0, 1), squeal, gain)

    if kind == 0:  # opened slowly: latch, long creak
        tb = unlatch(0.0)
        force += swing(tb + 0.03, (dur - tb) * crng.uniform(0.75, 0.9), crng.uniform(0.35, 0.6))
    elif kind == 1:  # swung shut: squeal, then the latch
        L = dur * crng.uniform(0.55, 0.7)
        # the hand (or the draught) sets it going: a soft push on the panel
        _strike(knock, sr, 0, 0.25, 0.004, pf[:8], pt[:8], pg[:8])
        force += swing(0.0, L, crng.uniform(0.5, 0.75), shape=0.6)
        latch_in(L * 0.97, 1.0)
    elif kind == 2:  # a quick squeaky door
        tb = unlatch(0.0)
        force += swing(tb + 0.02, max(0.15, min(dur - tb - 0.1, crng.uniform(0.4, 0.75))), crng.uniform(0.7, 0.85), shape=1.0)
    else:  # creaked open, then shut again
        tb = unlatch(0.0)
        L1 = (dur - tb) * crng.uniform(0.35, 0.42)
        force += swing(tb + 0.02, L1, crng.uniform(0.4, 0.6))
        t2 = tb + L1 + crng.uniform(0.1, 0.25)
        L2 = (dur - t2) * crng.uniform(0.6, 0.75)
        force += swing(t2, L2, crng.uniform(0.5, 0.7), gain=0.9, shape=0.6)
        latch_in(t2 + L2 * 0.97, 0.8)
    hinge = _ring(force, sr, hinge_f, (0.05, 0.04, 0.03, 0.02), (1.0, 0.6, 0.4, 0.25))
    panel = _ring(force, sr, pf, pt, pg)
    mono = _norm(panel) + crng.uniform(0.35, 0.6) * _DOOR["hinge"] * _norm(hinge)
    mono = _norm(mono) + 0.35 * _norm(latch) + 0.45 * _norm(knock) * (1.0 if kind in (1, 3) else 0.4)
    mono = _color(mono, sr, _PROFILE[_DOOR["prof"]], crng, amount=_DOOR["amount"])
    return _finish(mono, sr, crng, dur)


# =============================================================================
# Chair scrape
# =============================================================================


_CHAIR = dict(fj=3.0, scuff=0.5, floor=0.6, force=0.3, amount=0.0)
_PROFILE["squeak"] = (-15.2, -10.6, -7.3, -8.5, -4.9, -6.1, -6.9, -9.9)  # the 5 CC0 chair/floor squeaks


def _chair_scrape(ev, sr, rng, crng, p, seed):
    """A chair dragged on a floor. The feet stick and slip: pressed down by
    the chair's weight they judder 60-200 times a second, the 'honk' of a
    chair pushed back, every slip ringing the chair's frame (a wooden one:
    legs and rails, 150 Hz-2 kHz, short; a steel tube one rings longer and
    higher) and the floor under it (a wooden floor booms below 300 Hz). The
    feet also scuff: a rough friction noise that follows the speed. Pulled
    in jerks it is two or three strokes; set down, a leg knocks the floor.
    ref (CC0 Squeak clips of chairs and floors, 5): centroid 0.7-2 kHz,
    strokes 0.3-1 s; judder rates from the line tracks 80-300 Hz."""
    n = _n(ev, sr)
    dur = n / sr
    t = np.arange(n) / sr
    kind = seed % 4
    metal = kind == 2
    if metal:
        cf = crng.uniform(480.0, 700.0) * np.array((1.0, 2.76, 5.4, 8.9))
        ct, cg = np.array((0.12, 0.08, 0.05, 0.03)), np.array((1.0, 0.7, 0.5, 0.3))
        f_j = crng.uniform(160.0, 320.0) * _CHAIR["fj"]
    else:
        cf, ct, cg = _wood_modes(crng, 160.0, 2200.0, 14, 0.015, 0.05)
        f_j = crng.uniform(70.0, 150.0) * _CHAIR["fj"]
    fl_f, fl_t, fl_g = _wood_modes(crng, 70.0, 320.0, 6, 0.04, 0.1)
    force = np.zeros(n)
    scuff = np.zeros(n)
    knock = np.zeros(n)

    def stroke(t0, L, a=1.0):
        sp = _bump(t, t0, L, 0.6) * (0.8 + 0.4 * _smooth(rng, n, sr, 6.0))
        grip = np.clip((sp - 0.25) / 0.2, 0, 1)  # judders once it is moving
        rate = f_j * (0.8 + 0.4 * sp) * (1.0 + 0.05 * (_smooth(rng, n, sr, 12.0) - 0.5))
        force[:] += _slips(rng, n, sr, rate, a * sp * (0.15 + 0.85 * grip), 0.15 - 0.1 * grip,
                           shimmer=0.3, width=0.00025 if not metal else 0.00012)
        scuff[:] += a * sp * _band(rng, n, sr, 300.0, 4500.0) * (0.6 + 0.4 * _smooth(rng, n, sr, 25.0))

    # the feet grab the floor as the push starts: a light knock right at the event time
    grab = np.zeros(n)
    _strike(grab, sr, 0, 1.0, 0.002, np.r_[fl_f, cf[:6]], np.r_[fl_t, ct[:6]], np.r_[fl_g, cg[:6]])
    if kind == 0:
        stroke(0.0, dur * crng.uniform(0.35, 0.55))
    elif kind == 1:
        k = int(crng.integers(2, 4))
        t0 = 0.0
        for i in range(k):
            L = dur * crng.uniform(0.18, 0.26)
            stroke(t0, L, crng.uniform(0.7, 1.0))
            t0 += L + crng.uniform(0.05, 0.2)
            if t0 > 0.85 * dur:
                break
    elif kind == 2:
        stroke(0.0, dur * crng.uniform(0.3, 0.45))
        stroke(dur * 0.5, dur * crng.uniform(0.2, 0.3), 0.7)
    else:
        L = dur * crng.uniform(0.35, 0.5)
        stroke(0.0, L)
        tk = L + crng.uniform(0.05, 0.12)
        _strike(knock, sr, int(tk * sr), 1.0, 0.0018, np.r_[fl_f, cf[:6]], np.r_[fl_t, ct[:6]], np.r_[fl_g, cg[:6]])
        _strike(knock, sr, int((tk + crng.uniform(0.02, 0.05)) * sr), 0.6, 0.0018, np.r_[fl_f, cf[:6]], np.r_[fl_t, ct[:6]], np.r_[fl_g, cg[:6]])
    frame = _ring(force, sr, cf, ct, cg)
    floor = _ring(force, sr, fl_f, fl_t, fl_g)
    mono = _norm(frame) + _CHAIR["floor"] * _norm(floor) + _CHAIR["force"] * _norm(force) + _CHAIR["scuff"] * crng.uniform(0.25, 0.4) * _norm(scuff)
    if np.abs(knock).max() > 0:
        mono = _norm(mono) + 0.8 * _norm(knock)
    mono = _norm(mono) + 0.25 * _norm(grab)
    if _CHAIR["amount"] > 0:
        mono = _color(mono, sr, _PROFILE["squeak"], crng, amount=_CHAIR["amount"])
    return _finish(_norm(mono), sr, crng, dur)


# =============================================================================
# Sliding door
# =============================================================================


def _sliding_door(ev, sr, rng, crng, p, seed):
    """A sliding door rolls on two wheels along a track. Every speck of grit
    and every seam in the track knocks the wheel up and down: a random rain
    of small impacts into the door (a glass patio door: the glass and its
    aluminium frame, big low modes 40-400 Hz and a glassy rattle at 1-3
    kHz), the wheel's own once-a-turn bump (a few times a second), the
    brush seals hushing along the frame. It ends against the frame: a bump
    and, closing, the latch's hook clicking over. A wardrobe door is light,
    with plastic wheels; a barn door hangs from steel wheels on a steel
    rail, low and rumbling, its rollers ringing.
    ref (Sliding_door, 12 clips): bands 63..8k = -5.5/-4.5/-2.7/-4/-6.9/-7/
    -10.4/-18.9 dB, centroid 0.1-2 kHz (median ~0.75 kHz), runs 1-5 s."""
    n = _n(ev, sr)
    dur = n / sr
    t = np.arange(n) / sr
    kind = seed % 4
    if kind == 3:  # barn door: steel wheel on steel rail
        pf, pt, pg = _wood_modes(crng, 50.0, 900.0, 12, 0.05, 0.15)
        wheel_f = crng.uniform(900.0, 1300.0) * np.array((1.0, 2.7, 5.1))
        g_rate, g_lo, g_hi, spd_s = 1800.0, 60.0, 3500.0, (0.55, 0.75)
    elif kind == 2:  # wardrobe: light panel, plastic wheels
        pf, pt, pg = _wood_modes(crng, 120.0, 1800.0, 12, 0.02, 0.06)
        wheel_f = crng.uniform(1800.0, 2600.0) * np.array((1.0, 2.3))
        g_rate, g_lo, g_hi, spd_s = 900.0, 150.0, 4000.0, (0.4, 0.6)
    else:  # glass patio door
        pf, pt, pg = _wood_modes(crng, 45.0, 600.0, 10, 0.05, 0.14)
        wheel_f = crng.uniform(1100.0, 1700.0) * np.array((1.0, 2.6))
        g_rate, g_lo, g_hi, spd_s = 1200.0, 60.0, 3000.0, (0.5, 0.7)
    glass_f = crng.uniform(1100.0, 1600.0) * np.array((1.0, 1.7, 2.6, 3.4))
    L = dur * crng.uniform(*spd_s)
    t0 = crng.uniform(0.05, 0.1) if kind in (0, 3) else 0.0
    sp = _bump(t, t0, L, 0.5) ** 0.7 * (0.8 + 0.4 * _smooth(rng, n, sr, 3.0))
    if kind in (1, 2):  # pushed shut: still moving when it meets the frame
        sp = _bump(t, t0, 2 * L, 0.5) * (t < t0 + L) * (0.8 + 0.4 * _smooth(rng, n, sr, 3.0))
    grit = _grains(rng, n, sr, g_rate * sp, g_lo, g_hi)
    # the wheel's once-a-turn bump (a flat spot): 4-9 turns a second, uneven
    rev = _slips(rng, n, sr, crng.uniform(4.0, 9.0) * (0.3 + sp), sp, 0.12, shimmer=0.4, width=0.002)
    exc = grit + crng.uniform(0.5, 1.0) * rev * np.abs(grit).max() / (np.abs(rev).max() + 1e-12)
    body = _ring(exc, sr, pf, pt, pg)
    wheel = _ring(grit, sr, wheel_f, (0.03, 0.02, 0.015)[: len(wheel_f)], (1.0, 0.5, 0.3)[: len(wheel_f)])
    rum = _band(rng, n, sr, 40.0, 350.0) * sp
    brush = _band(rng, n, sr, 900.0, 4500.0) * sp * (0.6 + 0.4 * _smooth(rng, n, sr, 20.0))
    mono = (_norm(body) + 0.5 * _norm(rum) + (0.45 if kind == 3 else 0.25) * _norm(wheel)
            + (0.15 if kind != 3 else 0.05) * _norm(brush))
    hits = np.zeros(n)
    # start: the latch's hook released / the door lifted off its stop
    if kind in (0, 3):
        _strike(hits, sr, 0, 0.4, 0.0005, glass_f * 1.3, (0.02, 0.015, 0.01, 0.008), (1.0, 0.6, 0.4, 0.2))
    else:
        _strike(hits, sr, 0, 0.2, 0.002, pf[:5], pt[:5], pg[:5])
    te = t0 + L
    if kind in (1, 2, 3):  # it meets the frame
        a = {1: 1.0, 2: 0.8, 3: 1.0}[kind]
        _strike(hits, sr, int(te * sr), a, 0.004, pf, pt * 1.5, pg)
        rat = np.zeros(n)
        for _ in range(int(crng.integers(5, 10))):
            tt = te + rng.exponential(0.02)
            _strike(rat, sr, int(tt * sr), rng.uniform(0.2, 1.0) * np.exp(-(tt - te) / 0.05), 0.0003,
                    glass_f * rng.uniform(0.97, 1.03), (0.04, 0.03, 0.02, 0.015), (1.0, 0.6, 0.4, 0.25))
        hits += 0.3 * a * _norm(rat)
        if kind == 1:  # the latch hook clicks over
            _strike(hits, sr, int((te + crng.uniform(0.02, 0.04)) * sr), 0.5, 0.0003, glass_f * 1.6, (0.02, 0.015, 0.01, 0.008), (1.0, 0.6, 0.4, 0.2))
    else:  # opened: it slows to a stop against the end buffer
        _strike(hits, sr, int(te * sr), 0.3, 0.006, pf, pt, pg)
    mono = _norm(mono) * crng.uniform(0.6, 0.8) + 0.9 * _norm(hits)
    mono = _color(mono, sr, _PROFILE["sliding_door"], crng, amount=0.6)
    return _finish(mono, sr, crng, dur)


# =============================================================================
# Bed springs
# =============================================================================


def _bed_creak(ev, sr, rng, crng, p, seed):
    """An old sprung bed. A weight on it compresses the coil springs: where
    the coils rub on their wire frame and on each other, steel sticks and
    slips, a short squeak (0.1-0.3 s) whose pitch slides down as the
    springs give and up as they come back (stick-slip locked at 0.6-2 kHz,
    ringing the spring wire); the coils twang (their surge and bending
    modes, a few hundred Hz, ringing for a fraction of a second); the
    wooden frame creaks at its joints (slow, uneven slips); a body landing
    on the mattress is a soft low thump. The mattress then rocks a couple
    of times, each swing a smaller squeak.
    ref (CC0 squeak clips of beds, chairs and floors, 5): squeaks 0.1-0.4 s,
    line f0 0.6-2.3 kHz, centroid 0.7-2 kHz."""
    n = _n(ev, sr)
    dur = n / sr
    t = np.arange(n) / sr
    kind = seed % 4
    f_s = np.exp(crng.uniform(np.log(650.0), np.log(1500.0)))
    wire_f = f_s * np.array((1.0, 2.0, 3.0, 4.1)) * crng.uniform(0.97, 1.03, 4)
    coil_f = crng.uniform(170.0, 330.0) * np.array((1.0, 2.13, 3.4, 4.9))
    ff, ft_, fg = _wood_modes(crng, 120.0, 1600.0, 12, 0.02, 0.06)
    sq = np.zeros(n)
    fr = np.zeros(n)
    tw = np.zeros(n)
    th = np.zeros(n)

    def squeak(t0, L, down, a=1.0):
        env = _bump(t, t0, L, 1.3)
        u = np.clip((t - t0) / L, 0, 1)
        glide = (1.0 - 0.25 * u) if down else (0.8 + 0.25 * u)
        rate = f_s * crng.uniform(0.92, 1.08) * glide * (1.0 + 0.02 * (_smooth(rng, n, sr, 15.0) - 0.5))
        # it catches a moment after the motion starts, and lets go before it ends
        lock = np.clip((env - 0.3) / 0.15, 0, 1)
        sq[:] += _slips(rng, n, sr, rate * lock + 40.0 * (1 - lock), a * env * (0.2 + 0.8 * lock),
                        0.25 * (1 - lock) + 0.012, shimmer=0.15)
        _strike(tw, sr, int((t0 + 0.3 * L) * sr), a * rng.uniform(0.3, 0.7), 0.0015, coil_f * rng.uniform(0.98, 1.02),
                (0.35, 0.25, 0.18, 0.12), (1.0, 0.6, 0.4, 0.25))

    def creak(t0, L, a=0.6):
        env = _bump(t, t0, L, 1.0)
        fr[:] += _slips(rng, n, sr, 25.0 + 40.0 * env, a * env, 0.3, shimmer=0.5)

    if kind == 0:  # sits down: thump, a long down squeak, then the rocking
        _strike(th, sr, 0, 1.0, 0.008, np.array((70.0, 110.0, 160.0)), (0.15, 0.1, 0.08), (1.0, 0.6, 0.3))
        squeak(0.0, crng.uniform(0.22, 0.32), True)
        creak(0.02, 0.4)
        tt, a, down = 0.32, 0.55, False
        while tt < 0.8 * dur and a > 0.12:
            squeak(tt, crng.uniform(0.12, 0.2), down, a)
            tt += crng.uniform(0.18, 0.26)
            a *= crng.uniform(0.5, 0.7)
            down = not down
    elif kind == 1:  # rolling over: a few slow squeaks and creaks
        _strike(th, sr, 0, 0.5, 0.006, np.array((70.0, 110.0, 160.0)), (0.12, 0.08, 0.06), (1.0, 0.6, 0.3))
        tt = 0.0
        while tt < 0.85 * dur:
            L = crng.uniform(0.18, 0.4)
            squeak(tt, L, bool(crng.integers(2)), crng.uniform(0.5, 1.0))
            if crng.random() < 0.6:
                creak(tt + 0.05, L * 1.5, 0.5)
            tt += L + crng.uniform(0.1, 0.45)
    elif kind == 2:  # bouncing: down-up squeaks in a rhythm
        per = crng.uniform(0.42, 0.6)
        tt, a = 0.0, 1.0
        per = min(per, 0.8 * dur)
        while tt + per < dur:
            squeak(tt, per * 0.42, True, a)
            squeak(tt + per * 0.5, per * 0.38, False, 0.7 * a)
            _strike(th, sr, int((tt + 0.02) * sr), 0.5 * a, 0.03, np.array((70.0, 110.0, 160.0)), (0.12, 0.08, 0.06), (1.0, 0.6, 0.3))
            tt += per * rng.uniform(0.95, 1.05)
            a *= crng.uniform(0.85, 1.0)
    else:  # gets up: the springs come back up, the frame creaks, it settles
        _strike(th, sr, 0, 0.5, 0.006, np.array((70.0, 110.0, 160.0)), (0.12, 0.08, 0.06), (1.0, 0.6, 0.3))
        creak(0.0, 0.5, 0.8)
        squeak(0.0, crng.uniform(0.25, 0.4), False)
        tt, a, down = 0.42, 0.5, True
        while tt < 0.8 * dur and a > 0.12:
            squeak(tt, crng.uniform(0.1, 0.16), down, a)
            tt += crng.uniform(0.15, 0.22)
            a *= crng.uniform(0.45, 0.6)
            down = not down
    wire = _ring(sq, sr, wire_f, (0.04, 0.03, 0.02, 0.015), (1.0, 0.5, 0.3, 0.2))
    frame = _ring(fr, sr, ff, ft_, fg)
    mono = (_norm(wire) + 0.3 * _norm(sq) + crng.uniform(0.3, 0.5) * _norm(frame) + 0.3 * _norm(tw)
            + 0.4 * _norm(th))
    return _finish(_norm(mono), sr, crng, dur)


FNS = {
    "door_open_creak": _door_open_creak,
    "chair_scrape": _chair_scrape,
    "sliding_door": _sliding_door,
    "bed_creak": _bed_creak,
}

assert set(FNS) == set(ROLES) == set(VARIANTS) == set(PARAMS)
