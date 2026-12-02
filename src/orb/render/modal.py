"""Struck objects from fitted materials: a material table, a modal bank and a
contact model.

The physics is the usual one for a small struck body: a contact force (Hertz:
a pulse whose length is set by the stiffness of the two surfaces and the
striker's speed) drives a bank of damped modes, and the radiated sound is the
sum of those modes plus the contact's own short noise (the knuckle, the stick,
the clapper scraping on contact). What makes it sound like *wood* or *glass*
rather than a synth are the numbers, and those come from real recordings:
`scripts/fit_modes.py` fits damped sinusoids to every isolated hit in open
recordings (ESPRIT, per hit) and aggregates them per material into
`modal_fits.FITS`:

* a decay law T60(f) = t60_at_1k * (f / 1 kHz) ** -exponent, with the spread
  of real objects around it (wood dies in tens of ms and its highs die
  first; glass and metal ring an order of magnitude longer);
* the gain tilt (dB / octave) and mode density (modes per octave) of what is
  audible;
* prototype mode sets (ratios to the lowest mode, T60 relative to the law,
  gains) from CC0 / CC-BY hits, credited in `modal_fits.PROVENANCE`;
* contact numbers: duration, level relative to the modal part, centroid.

`strike()` is the one call the generators need. `declank()` is the 1.4
anti-clank rule for non-tonal roles: no lone mode may ring far above its
neighbours for long (a door is not a bell).
"""

from __future__ import annotations

import numpy as np

try:
    from scipy.signal import butter, sosfilt
except ImportError:  # Pyodide / numpy-only browser runtime
    butter = sosfilt = None

from .dsp import LN1000, TAU, bandlimit
from .modal_fits import FITS

MATERIALS = tuple(FITS)


def material(name: str) -> dict:
    return FITS[name]


def decay_law(name: str, f) -> np.ndarray:
    """The fitted T60 (s) of a mode at `f` Hz in material `name`."""
    d = FITS[name]["decay_law"]
    return d["t60_at_1k"] * (np.maximum(np.asarray(f, dtype=float), 20.0) / 1000.0) ** -d["exponent"]


def modes(name: str, f1: float, crng: np.random.Generator, count: int | None = None, damping: float = 1.0,
          proto: int | None = None, spread: float = 1.0, max_f: float = 16000.0):
    """A plausible mode set for one object of material `name` whose lowest
    audible mode is `f1` Hz: (freqs, t60s, gains).

    A prototype (a real hit's mode pattern, chosen by `crng` or by `proto`)
    gives the ratios and the gains; the T60s follow the fitted decay law times
    the prototype's own deviation from it (scaled by `spread`), and `damping`
    > 1 shortens everything (a hand on it, a softer mount). `count` caps the
    number of modes (strongest first)."""
    fit = FITS[name]
    protos = fit["protos"]
    if protos:
        i = int(crng.integers(0, len(protos))) if proto is None else int(proto) % len(protos)
        pr = protos[i]
        r = np.asarray(pr["ratio"], dtype=float) * crng.uniform(0.985, 1.015, len(pr["ratio"]))
        rel = np.asarray(pr["t60_rel"], dtype=float) ** spread
        g = np.asarray(pr["gain"], dtype=float) * crng.uniform(0.8, 1.2, len(r))
    else:
        # no open prototype: each mode at the fitted median ratio, moved
        # toward a random point of the inter-quartile range by `spread`; the
        # T60 around the law by the fitted spread, and the gains on the
        # fitted tilt
        q = np.asarray(fit["ratios_iqr"], dtype=float)
        r = np.r_[1.0, np.sort(q[:, 1] + spread * (crng.uniform(q[:, 0], q[:, 2]) - q[:, 1]))]
        sp = fit["decay_law"]["log10_spread"] * spread
        rel = 10 ** crng.normal(0.0, sp, len(r))
        g = 10 ** (fit["gain_db_per_oct"] * np.log2(r) / 20) * crng.uniform(0.6, 1.0, len(r))
    r[0] = 1.0
    f = f1 * r
    t60 = decay_law(name, f) * rel / damping
    keep = f < max_f
    f, t60, g = f[keep], t60[keep], g[keep]
    if count is not None and len(f) > count:
        # the lowest mode (the object's pitch) always stays
        o = np.sort(np.r_[0, 1 + np.argsort(-(g[1:] ** 2 * t60[1:]))[: count - 1]])
        f, t60, g = f[o], t60[o], g[o]
    return f, np.clip(t60, 0.002, 30.0), g


def declank(freqs, t60s, gains, cap: float = 0.25, lone_db: float = 12.0):
    """Anti-clank for non-tonal roles (roadmap 1.4).

    A clanky synthetic hit is one or two modes left ringing alone long after
    the rest have died. Real wood, a door or a body is dense and damped: no
    mode outlives its neighbours by much. Each mode's T60 is capped at `cap`
    s, and a mode whose energy stands more than `lone_db` over every other
    mode within a third of an octave is pulled down to that margin."""
    f = np.asarray(freqs, dtype=float)
    t = np.minimum(np.asarray(t60s, dtype=float), cap)
    g = np.asarray(gains, dtype=float).copy()
    e = g**2 * t
    for k in range(len(f)):
        near = (np.abs(np.log2(f / f[k])) < 1 / 3) & (np.arange(len(f)) != k)
        ref = e[near].max() if near.any() else e[np.arange(len(f)) != k].max() if len(f) > 1 else e[k]
        if e[k] > ref * 10 ** (lone_db / 10):
            g[k] *= np.sqrt(ref * 10 ** (lone_db / 10) / e[k])
    return f, t, g


def bank(freqs, t60s, gains, sr: int, length: int, block: int = 2048) -> np.ndarray:
    """Impulse response of the mode bank, `length` samples. Each mode is a
    complex exponential advanced block by block (no per-sample exp/sin), and
    only for as long as it rings (to -66 dB)."""
    out = np.zeros(length)
    for f, d, g in zip(freqs, t60s, gains):
        if not 20.0 < f < 0.45 * sr or g == 0:
            continue
        k = min(length, int(1.1 * d * sr) + 1)
        z = (-LN1000 / max(d, 1e-3) + 1j * TAU * f) / sr
        b = min(block, k)
        base = np.exp(z * np.arange(b))
        nb = -(-k // b)
        steps = np.exp(z * b * np.arange(nb))
        out[:k] += g * (steps[:, None] * base[None, :]).ravel()[:k].imag
    return out


def hertz_pulse(n: int, sr: int, at: int, contact: float) -> np.ndarray:
    """Hertzian contact force: a sin^1.5 half-wave `contact` s long. Its
    spectrum falls off above ~1.5 / contact Hz, so a soft or slow strike
    (long contact) excites only the low modes, a hard one all of them."""
    out = np.zeros(n)
    k = max(2, int(contact * sr))
    if at >= n:
        return out
    k = min(k, n - at)
    out[at : at + k] = np.sin(np.pi * (np.arange(k) + 0.5) / max(2, int(contact * sr))) ** 1.5
    return out


def contact_noise(rng: np.random.Generator, n: int, sr: int, at: int, length: float, centroid: float) -> np.ndarray:
    """The non-modal part of a hit: a noise burst `length` s long (1 ms
    raised-cosine rise, exponential fall), band-passed an octave either side
    of `centroid`."""
    out = np.zeros(n)
    if at >= n:
        return out
    k = min(n - at, max(4, int(4 * length * sr)))
    tt = np.arange(k) / sr
    env = np.exp(-tt / max(length, 2e-4))
    r = min(k, max(2, int(0.0006 * sr)))
    env[:r] *= 0.5 - 0.5 * np.cos(np.pi * (np.arange(r) + 0.5) / r)
    lo = max(80.0, centroid / 2.5)
    hi = min(0.45 * sr, centroid * 2.0)
    burst = np.r_[rng.standard_normal(k) * env, np.zeros(n - at - k)]
    if butter is not None:
        # causal band-pass on the burst alone: a zero-phase filter would smear
        # the contact ahead of the event time
        sos = butter(2, (lo, hi), btype="bandpass", fs=sr, output="sos")
        out[at:] = sosfilt(sos, burst)
    else:
        out[at:] = bandlimit(burst, sr, lo, hi)
    return out


def strike(n: int, sr: int, at: int, name: str, f1: float, crng: np.random.Generator, rng: np.random.Generator,
           hardness: float = 0.5, damping: float = 1.0, proto: int | None = None, count: int | None = None,
           contact_db: float | None = None, tonal: bool = True, cap: float = 0.25,
           fmodes=None) -> np.ndarray:
    """One strike on an object of material `name`, starting at sample `at`.

    `hardness` 0..1 is the striker (0 felt / flesh, 1 steel): it sets the
    contact time around the material's fitted value (x2.5 soft .. x0.4 hard)
    and with it how bright the hit is. `contact_db` overrides the fitted
    contact-to-modal level. `tonal=False` applies `declank` (non-tonal
    roles). `fmodes` = (freqs, t60s, gains) skips the table lookup."""
    fit = FITS[name]
    if fmodes is None:
        fmodes = modes(name, f1, crng, count=count, damping=damping, proto=proto)
    f, t60, g = fmodes
    if not tonal:
        f, t60, g = declank(f, t60, g, cap=cap)
    c_ms = fit["contact_ms"][1] * 1e-3
    contact = float(np.clip(c_ms * 2.5 ** (1.0 - 2.0 * hardness) * 0.5, 0.0002, 0.012))
    force = hertz_pulse(n, sr, at, contact)
    ir = bank(f, t60, g, sr, n)
    m = len(force)
    nfft = 1 << (2 * m - 1).bit_length()
    body = np.fft.irfft(np.fft.rfft(force, nfft) * np.fft.rfft(ir, nfft), nfft)[:m]
    body /= max(float(np.abs(body).max()), 1e-12)
    cdb = fit["contact_db"][1] if contact_db is None else contact_db
    if cdb <= -60:
        return body
    noise = contact_noise(rng, n, sr, at, max(contact, 0.0006), fit["contact_centroid"][1] * (0.6 + 0.8 * hardness))
    # energy ratio, not peak: scale the burst's energy to cdb under the body's
    eb = float(np.sum(body**2))
    en = float(np.sum(noise**2))
    if en > 0:
        noise *= np.sqrt(eb * 10 ** (cdb / 10) / en)
    return body + noise
