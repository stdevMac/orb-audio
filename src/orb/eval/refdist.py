"""Distance from a set of clips to real recordings of the same thing.

The question this answers: *does a set of rendered sounds look, statistically,
like a set of real recordings of that sound?* It is a distance between two
**sets** (never clip to clip), split into four components a sound designer
can act on, each made of named, level-invariant features:

``spectrum``
    long-term spectrum in 24 ERB bands (dB re total), centroid, spread,
    roll-off (85 / 95 %), flatness and tilt; and the spectrum *of the onset*
    (centroid, brightness against the whole sound, flatness, and how far the
    centroid drifts from the attack to the tail).
``envelope``
    rise time, time of the peak, effective duration, temporal centroid,
    length, crest factor, envelope spread, the decay (time to fall 10 and
    20 dB) broadband and in six bands, and the *shape* of the decay: its
    curvature broadband and below 200 Hz, how long the low end takes to fall
    10 dB, and how much of the low end arrives late (a thud, a footstep and a
    passing car differ there more than in their long-term spectrum).
``modulation``
    the modulation spectrum, 0.5-200 Hz in 8 bands, of four audio bands, and
    the periodicity of the envelope (strength of its autocorrelation peak and
    the rate it sits at: steps and engines repeat, rain does not).
``fine``
    tonal-versus-noise ratio, number of spectral peaks (modal density),
    spectral crest, pitch strength, main peak, inharmonicity, spectral flux,
    event rate and inter-onset statistics, and the strength and pitch of a
    harmonic comb (engines, horns and hums have one, impacts do not).

Real and rendered clips go through the *same* preparation (48 kHz mono, DC
removed, silence trimmed, impacts cut into isolated events, steady sounds cut
into windows, unit RMS), so the numbers compare like with like.

Per feature the distance is a 1-D Wasserstein distance between the two sets'
quantiles, in units of the reference class's own robust spread; a component is
the weighted mean of its features and ``combined`` the mean of the four
components. Every number is then reported in two units that make it readable:

* ``score``: raw distance divided by the **floor**, the distance a held-out
  set of *real* clips of that class gets (same number of clips). 1.0 means
  "indistinguishable from another handful of real recordings".
* ``ceiling``: the score real clips of *other* classes get (the median other
  class). A score near the ceiling means "no closer than a different sound".

``typicality`` is the clip-level cousin (how far a typical test item sits
from the class median, 1.0 = like a typical real clip): unlike the set
distance it does not penalise a set for being less varied than real life.

``nearest`` is the other clip-level number: the distance from each test item
to its nearest real items of the class, over what a real item of the class
gets against the other recordings (1.0 = as close to some real recording as
real recordings are to each other). It does not depend on how many clips are
scored, so six rendered seeds and three hundred recordings are on the same
footing; the set distance handles that by taking its floor from held-out real
sets of the same size (3 / 6 / 12 / 24 clips). ``nearest`` says whether each
render has a real neighbour; it is poor at telling classes apart (see the
validation report), so it is reported and never used to rank.

An optional embedding term (CLAP and AST clip embeddings: cosine distance to
the class centroid, in the same floor / ceiling units) is reported next to
these, never mixed into ``combined``.

**``fused`` is the ranking score**: use it to order roles, to compare two
versions of a role and to gate; read ``combined``, the components and the
reasons to find out *what* is off. It is the weighted mean (1 : 2) of the
signal distance and the CLAP distance, each divided by its own ceiling:

    fused = (raw_signal / ceiling_signal + 2 * raw_clap / ceiling_clap) / 3

so 1.0 means "as far from the class as real recordings of a different sound"
and ``fused_real`` (reported with it, typically 0.5-0.7) is where a held-out
set of real recordings of the class sits. Ceiling units and the CLAP weight
were chosen on real recordings only: six held-out clips of a class come out
closest to their own class 86 % of the time with it, against 71 % for the
mean of the two terms in floor units and 48 % for the signal term alone
(99 role classes; ``scripts/eval_refdist.py --validate`` reports this as
(b)). CLAP alone does as well there (91 % top-1, the same mean rank), so the
signal term is kept for what it adds on rendered sounds, which CLAP has never
been checked on, and because it is the part that explains itself. Dividing by
the floor, as ``score`` does, makes a number readable but ranks badly across
classes: at six clips the floor is noisy and close to the ceiling. ``fused``
needs the embedding term (``embeddings=`` / ``--embed``); without it there
is no ``fused`` and ``combined`` stands in.

The reference features live in a cache directory built once from the corpus
(``scripts/eval_refdist.py --build``); :func:`distance` then only analyses the
clips it is given. Everything here is numpy / scipy.
"""

from __future__ import annotations

import json
import math
import os
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SR = 48000
KINDS = ("impact", "event", "bed")
COMPONENTS = ("spectrum", "envelope", "modulation", "fine")
DEFAULT_CACHE = "~/orb-work/refs/cache"

# -- feature layout -----------------------------------------------------------

N_ERB = 24
F_LO, F_HI = 50.0, 16000.0
DECAY_EDGES = (50.0, 200.0, 500.0, 1200.0, 3000.0, 7000.0, 16000.0)
MOD_AUDIO_EDGES = (50.0, 400.0, 1600.0, 5000.0, 16000.0)
MOD_EDGES = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 200.0)
ENV_RATE = 500.0  # Hz: frame rate of the band envelopes

_SPEC_SUMMARY = ("centroid", "spread", "rolloff85", "rolloff95", "flatness", "slope")
# the spectrum of the first 10 ms (what the strike itself sounds like) and how
# the spectrum moves from there to the tail
_ONSET = ("onset_cent", "onset_bright", "onset_flat", "cent_drift")
# the low band (50-200 Hz) on its own: how fast it falls and whether it falls
# like one exponential (a thud) or holds and then drops (a body, a drum)
_LOW = ("lf_t10", "lf_curve", "decay_curve", "lf_late")
_ENV = ("rise", "t_peak", "eff_dur", "t_cent", "dur", "crest", "env_std", "t10", "t20") + tuple(
    f"t20_b{i}" for i in range(len(DECAY_EDGES) - 1)
) + _LOW
# is the level periodic (an engine's firing, a walk, a tick) and at what rate
_PERIOD = ("mod_per", "mod_rate")
# a comb of harmonics over a low fundamental (engines, motors, horns)
_COMB = ("comb", "comb_f0")
_FINE = (
    "tonal_ratio", "peak_density", "spec_crest", "pitch_strength", "f_peak", "inharm", "flux",
    "onset_rate", "ioi_med", "ioi_cv",
) + _COMB


def _layout():
    names, comp, w = [], [], []
    # the band shape weighs as much as the six summaries together; each onset
    # feature weighs as much as one summary (weights are normalised per component)
    for i in range(N_ERB):
        names.append(f"erb{i:02d}"); comp.append(0); w.append(0.5 / N_ERB)
    for n in _SPEC_SUMMARY + _ONSET:
        names.append(n); comp.append(0); w.append(0.5 / len(_SPEC_SUMMARY))
    for n in _ENV:
        names.append(n); comp.append(1); w.append(1.0)
    for b in range(len(MOD_AUDIO_EDGES) - 1):
        for m in range(len(MOD_EDGES) - 1):
            names.append(f"mod{b}_{m}"); comp.append(2); w.append(1.0)
    for n in _PERIOD:  # together they weigh as much as one audio band's modulation spectrum
        names.append(n); comp.append(2); w.append(4.0)
    for n in _FINE:
        names.append(n); comp.append(3); w.append(1.5 if n in _COMB else 1.0)
    return tuple(names), np.array(comp), np.array(w)


DIMS, DIM_COMP, DIM_W = _layout()
D = len(DIMS)
_IX = {n: i for i, n in enumerate(DIMS)}

# A feature that can be undefined for a good reason (never falls 20 dB, fewer
# than three peaks): how often it is undefined is itself compared.
_NAN_MATTERS = np.zeros(D, bool)
for _n in ("t10", "t20", "inharm", "ioi_med", "ioi_cv", "lf_t10", "lf_curve", "decay_curve", "mod_rate", "comb_f0") + tuple(
    f"t20_b{i}" for i in range(len(DECAY_EDGES) - 1)
):
    _NAN_MATTERS[_IX[_n]] = True

# Which features count for which kind of sound.
KIND_MASK = {k: np.ones(D, bool) for k in KINDS}
for _n in _ENV + _ONSET:  # a steady sound has no attack, length or decay of its own
    if _n not in ("crest", "env_std"):
        KIND_MASK["bed"][_IX[_n]] = False
for _n in ("onset_rate", "ioi_med", "ioi_cv") + _PERIOD:  # an isolated hit is one event by construction
    KIND_MASK["impact"][_IX[_n]] = False

# The smallest spread a feature is ever normalised by (in its own unit), so a
# class that happens to be uniform in one feature cannot blow that feature up.
_ABS = {"centroid": 0.1, "spread": 0.1, "rolloff85": 0.1, "rolloff95": 0.1, "flatness": 0.5, "slope": 0.3,
        "crest": 0.5, "env_std": 0.3, "tonal_ratio": 0.03, "peak_density": 0.15, "spec_crest": 1.0,
        "pitch_strength": 0.03, "f_peak": 0.1, "inharm": 0.02, "flux": 0.2, "onset_rate": 0.05,
        "ioi_med": 0.05, "ioi_cv": 0.05, "onset_cent": 0.1, "onset_bright": 0.1, "onset_flat": 0.5,
        "cent_drift": 0.1, "lf_curve": 0.1, "decay_curve": 0.1, "lf_late": 1.0, "mod_per": 0.03, "mod_rate": 0.15,
        "comb": 0.5, "comb_f0": 0.15}
ABS_MIN = np.array([_ABS.get(n, 1.0 if n.startswith(("erb", "mod")) else 0.05) for n in DIMS])

QGRID = np.linspace(0.05, 0.95, 19)
DIM_CAP = 8.0  # sigma: one wild feature cannot carry a component
FLOOR_SIZES = (3, 6, 12, 24)  # clips in a held-out real set
N_SPLITS = 24


# -- audio in -----------------------------------------------------------------


def load_wav(path: str | os.PathLike) -> tuple[np.ndarray, int]:
    """Read a PCM / float wav as float32 (any channel count) and its rate."""
    from scipy.io import wavfile

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sr, x = wavfile.read(str(path))
    if x.dtype.kind == "i":
        x = x.astype(np.float32) / float(2 ** (8 * x.dtype.itemsize - 1))
    elif x.dtype.kind == "u":
        x = (x.astype(np.float32) - 128.0) / 128.0
    return x.astype(np.float32), int(sr)


def to_mono48(x: np.ndarray, sr: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(1)
    if sr != SR:
        from scipy.signal import resample_poly

        g = math.gcd(SR, int(sr))
        x = resample_poly(x, SR // g, int(sr) // g)
    x = np.nan_to_num(x.astype(np.float64))
    return (x - x.mean()).astype(np.float32) if len(x) else x.astype(np.float32)


def _frame_power(x: np.ndarray, hop: int, win: int) -> np.ndarray:
    """Mean power in frames of ``win`` samples every ``hop`` (frame i starts at i*hop)."""
    c = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    n = max(1, 1 + (len(x) - win) // hop) if len(x) >= win else 1
    a = np.arange(n) * hop
    b = np.minimum(a + win, len(x))
    return (c[b] - c[a]) / np.maximum(b - a, 1)


def _db(p: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(p, floor))


def trim(x: np.ndarray, kind: str) -> np.ndarray:
    """Cut the silence (or, for an event, the recording's own noise) off both ends."""
    hop, win = 96, 480
    if len(x) < win:
        return x
    db = _db(_frame_power(x, hop, win))
    peak = float(db.max())
    if kind == "bed":
        thr = peak - 50.0
    else:
        floor = max(float(np.percentile(db, 5)), peak - 80.0)
        thr = max(peak - 40.0, min(floor + 10.0, peak - 15.0))
    idx = np.nonzero(db > thr)[0]
    if len(idx) == 0:
        return x
    a = max(0, int(idx[0]) * hop - int(0.005 * SR))
    b = min(len(x), int(idx[-1]) * hop + win + int(0.02 * SR))
    return x[a:b]


def onsets(x: np.ndarray, rise_db: float = 12.0, within_db: float = 25.0, merge_s: float = 0.12) -> np.ndarray:
    """Sample positions where the level jumps by ``rise_db`` within 10 ms.

    Same rule as ``scripts/fit_modes.py`` (2 ms level, rise over 10 ms, close
    onsets merged), with the thresholds as arguments.
    """
    hop, win, k = 96, 192, 5
    pad = int(0.02 * SR)
    xp = np.concatenate([np.zeros(pad, x.dtype), x])
    db = _db(_frame_power(xp, hop, win))
    peak = float(db.max())
    db = np.maximum(db, peak - 70.0)
    if len(db) <= k:
        return np.zeros(0, int)
    rise = db[k:] - db[:-k]
    cand = np.nonzero((rise >= rise_db) & (db[k:] >= peak - within_db))[0]
    out, last = [], -1e18
    for c in cand:
        if (c - last) * hop / SR >= merge_s:
            out.append(c)
            last = c
    return np.maximum(np.array(out, int) * hop - pad, 0)


def segment_impacts(x: np.ndarray, max_items: int = 4) -> list[np.ndarray]:
    """Cut a clip of hits into isolated events (the loudest ``max_items``)."""
    on = onsets(x)
    if len(on) == 0:
        return [x[: 3 * SR]]
    pre = int(0.005 * SR)
    segs = []
    for i, o in enumerate(on):
        a = max(0, int(o) - pre)
        b = int(on[i + 1]) - pre if i + 1 < len(on) else len(x)
        s = trim(x[a : min(b, a + 3 * SR)], "event")
        if len(s) >= int(0.02 * SR):
            segs.append((float(np.max(np.abs(s))), i, s))
    if not segs:
        return [x[: 3 * SR]]
    keep = sorted(sorted(segs, key=lambda t: -t[0])[:max_items], key=lambda t: t[1])
    return [s for _, _, s in keep]


def items_of(x: np.ndarray, sr: int, kind: str) -> list[np.ndarray]:
    """Prepare one clip: the unit-RMS pieces its features are measured on."""
    x = to_mono48(x, sr)
    if len(x) < int(0.02 * SR) or not np.isfinite(x).all() or float(np.max(np.abs(x))) < 1e-6:
        return []
    x = trim(x, kind)
    if kind == "impact":
        segs = segment_impacts(x)
    elif kind == "bed":
        w = 4 * SR
        if len(x) <= int(1.25 * w):
            segs = [x[:w]]
        else:
            starts = sorted({0, (len(x) - w) // 2, len(x) - w})
            segs = [x[s : s + w] for s in starts]
    else:
        segs = [x[: 10 * SR]]
    out = []
    for s in segs:
        r = float(np.sqrt(np.mean(s.astype(np.float64) ** 2)))
        if len(s) >= int(0.02 * SR) and r > 1e-7:
            out.append((s / r).astype(np.float32))
    return out


# -- features -----------------------------------------------------------------


def _erb(f):
    return 21.4 * np.log10(1.0 + 0.00437 * np.asarray(f, dtype=np.float64))


_CACHE: dict = {}


def _erb_matrix(n_fft: int) -> tuple[np.ndarray, np.ndarray]:
    """Triangular ERB-spaced band weights (N_ERB, n_bins) and the band centres in Hz."""
    key = ("erb", n_fft)
    if key not in _CACHE:
        f = np.fft.rfftfreq(n_fft, 1.0 / SR)
        e = _erb(f)
        lo, hi = _erb(F_LO), _erb(F_HI)
        step = (hi - lo) / (N_ERB + 1)
        cen = lo + step * (1 + np.arange(N_ERB))
        W = np.maximum(0.0, 1.0 - np.abs(e[None, :] - cen[:, None]) / step)
        W[:, (f < F_LO * 0.8) | (f > F_HI)] = 0.0
        cf = (10 ** (cen / 21.4) - 1.0) / 0.00437
        _CACHE[key] = (W, cf)
    return _CACHE[key]


def _rect_matrix(n_fft: int, edges: tuple[float, ...]) -> np.ndarray:
    key = ("rect", n_fft, edges)
    if key not in _CACHE:
        f = np.fft.rfftfreq(n_fft, 1.0 / SR)
        _CACHE[key] = np.array([(f >= a) & (f < b) for a, b in zip(edges[:-1], edges[1:])], dtype=np.float64)
    return _CACHE[key]


def _stft_power(x: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    """Power spectrogram (frames, bins), Hann window, frames centred on the samples."""
    key = ("hann", n_fft)
    if key not in _CACHE:
        _CACHE[key] = np.hanning(n_fft + 1)[:-1]
    w = _CACHE[key]
    xp = np.concatenate([np.zeros(n_fft // 2), x.astype(np.float64), np.zeros(n_fft // 2)])
    fr = np.lib.stride_tricks.sliding_window_view(xp, n_fft)[::hop]
    return np.abs(np.fft.rfft(fr * w, axis=1)) ** 2


def _fall_time(db: np.ndarray, drop: float, rate: float) -> float:
    """log10 ms from the peak of a level curve until it first sits ``drop`` dB below it."""
    i = int(np.argmax(db))
    below = np.nonzero(db[i:] < db[i] - drop)[0]
    if len(below) == 0:
        return float("nan")
    return float(np.log10(1000.0 * below[0] / rate + 1.0))


def _smooth(p: np.ndarray, n: int) -> np.ndarray:
    if len(p) < n:
        return p
    return np.convolve(p, np.ones(n) / n, mode="same")


def _curve(db: np.ndarray, rate: float) -> float:
    """Shape of a decay: log2 of (time to fall 20 dB / time to fall 10 dB).

    1.0 is one exponential; above it the sound drops fast and then lingers,
    below it it holds and then drops.
    """
    i = int(np.argmax(db))
    b10 = np.nonzero(db[i:] < db[i] - 10.0)[0]
    b20 = np.nonzero(db[i:] < db[i] - 20.0)[0]
    if len(b10) == 0 or len(b20) == 0:
        return float("nan")
    return float(np.log2((1000.0 * b20[0] / rate + 4.0) / (1000.0 * b10[0] / rate + 4.0)))


_COMB_F0 = np.geomspace(25.0, 1200.0, 96)
_COMB_K = np.arange(1, 11)


def _comb(x: np.ndarray) -> tuple[float, float]:
    """(strength in dB, log2 f0 or NaN) of the best comb of harmonics below 5 kHz.

    The long-term spectrum is whitened (peaks above a running median); for
    every candidate fundamental the level at its first ten harmonics is
    compared with the level half-way between them.
    """
    from scipy.ndimage import maximum_filter1d, median_filter

    n_fft = 16384
    S = _stft_power(x, n_fft, n_fft // 4).mean(0)
    df = SR / n_fft
    hi = int(5200.0 / df)
    SdB = _db(S[:hi] + 1e-12)
    W = np.clip(SdB - median_filter(SdB, size=51, mode="nearest"), 0.0, 30.0)
    W[: int(20.0 / df)] = 0.0
    Wm = maximum_filter1d(W, size=3, mode="nearest")
    fk = _COMB_F0[:, None] * _COMB_K[None, :]
    ok = fk <= 5000.0
    on = np.where(ok, Wm[np.minimum(np.rint(fk / df).astype(int), hi - 1)], 0.0).sum(1) / ok.sum(1)
    off = np.where(ok, W[np.minimum(np.rint((fk + 0.5 * _COMB_F0[:, None]) / df).astype(int), hi - 1)], 0.0).sum(1) / ok.sum(1)
    score = on - off
    j = int(np.argmax(score))
    s = float(max(score[j], 0.0))
    return s, (float(np.log2(_COMB_F0[j])) if s >= 6.0 else float("nan"))


def features(item: np.ndarray) -> np.ndarray:
    """All features of one prepared item (48 kHz mono, unit RMS) -> (D,) float32, NaN = undefined."""
    from scipy.ndimage import median_filter

    x = np.asarray(item, dtype=np.float64)
    out = np.full(D, np.nan)
    dur = len(x) / SR
    eps = 1e-12

    # ---- spectrum: long-term spectrum in ERB bands -------------------------
    PA = _stft_power(x, 2048, 512)  # (frames, 1025)
    W, cf = _erb_matrix(2048)
    BA = PA @ W.T  # (frames, N_ERB)
    ltas = BA.mean(0)
    tot = float(ltas.sum()) + eps
    band_db = np.maximum(_db(ltas / tot), -60.0)
    out[:N_ERB] = band_db
    p = ltas / tot
    lf = np.log2(cf)
    cen = float((p * lf).sum())
    out[_IX["centroid"]] = cen
    out[_IX["spread"]] = float(np.sqrt((p * (lf - cen) ** 2).sum()))
    cum = np.cumsum(p)
    out[_IX["rolloff85"]] = float(lf[min(int(np.searchsorted(cum, 0.85)), N_ERB - 1)])
    out[_IX["rolloff95"]] = float(lf[min(int(np.searchsorted(cum, 0.95)), N_ERB - 1)])
    out[_IX["flatness"]] = float(np.mean(_db(ltas + eps * tot)) - _db(np.mean(ltas) + eps))
    out[_IX["slope"]] = float(np.polyfit(lf, band_db, 1)[0])

    # ---- envelope ----------------------------------------------------------
    hop_b = int(SR / ENV_RATE)  # 96
    PB = _stft_power(x, 512, hop_b)
    env_p = PB.sum(1) + eps  # broadband power, 500 Hz rate
    pk = float(env_p.max())
    fine_p = _frame_power(np.concatenate([np.zeros(96), x]), 24, 96)  # 0.5 ms steps
    fa = np.sqrt(fine_p)
    ip = int(np.argmax(fa))
    i90 = int(np.argmax(fa[: ip + 1] >= 0.9 * fa[ip]))
    lows = np.nonzero(fa[: i90 + 1] < 0.1 * fa[ip])[0]
    i10 = int(lows[-1]) if len(lows) else 0
    out[_IX["rise"]] = np.log10(1000.0 * (i90 - i10) * 24 / SR + 0.5)
    out[_IX["t_peak"]] = np.log10(1000.0 * max(ip * 24 - 96, 0) / SR + 1.0)
    out[_IX["eff_dur"]] = np.log10(1000.0 * (env_p.sum() ** 2 / (env_p**2).sum()) / ENV_RATE + 1.0)
    t = np.arange(len(env_p)) / ENV_RATE
    out[_IX["t_cent"]] = np.log10(1000.0 * float((t * env_p).sum() / env_p.sum()) + 1.0)
    out[_IX["dur"]] = np.log10(1000.0 * dur)
    out[_IX["crest"]] = 20.0 * np.log10(float(np.max(np.abs(x))) / (float(np.sqrt(np.mean(x**2))) + eps) + eps)
    env_db = _db(env_p)
    act = env_db > _db(pk) - 40.0
    out[_IX["env_std"]] = float(np.std(env_db[act])) if act.sum() > 2 else 0.0
    sm = _db(_smooth(env_p, 5))
    out[_IX["t10"]] = _fall_time(sm, 10.0, ENV_RATE)
    out[_IX["t20"]] = _fall_time(sm, 20.0, ENV_RATE)
    BD = PB @ _rect_matrix(512, DECAY_EDGES).T  # (frames, 6)
    btot = BD.sum(0)
    for b in range(BD.shape[1]):
        if btot[b] > 1e-4 * btot.sum():  # the band holds real energy
            out[_IX[f"t20_b{b}"]] = _fall_time(_db(_smooth(BD[:, b], 5) + eps), 20.0, ENV_RATE)

    out[_IX["decay_curve"]] = _curve(sm, ENV_RATE)

    # the low band on its own, cut out exactly (one FFT of the whole item)
    Xf = np.fft.rfft(x)
    ff = np.fft.rfftfreq(len(x), 1.0 / SR)
    xl = np.fft.irfft(Xf * ((ff >= DECAY_EDGES[0]) & (ff < DECAY_EDGES[1])), len(x))
    if float(np.sum(xl**2)) > 1e-4 * float(np.sum(x**2)) and len(xl) >= 960:
        low_db = _db(_frame_power(np.concatenate([np.zeros(480), xl, np.zeros(480)]), hop_b, 960) + eps)  # 20 ms windows
        out[_IX["lf_t10"]] = _fall_time(low_db, 10.0, ENV_RATE)
        out[_IX["lf_curve"]] = _curve(low_db, ENV_RATE)
    ic = int(np.searchsorted(np.cumsum(env_p), 0.5 * env_p.sum()))  # half of the energy is before this frame
    if 1 <= ic < len(env_p) - 1:
        early = (BD[:ic, 0].sum() + eps) / (env_p[:ic].sum() + eps)
        late = (BD[ic:, 0].sum() + eps) / (env_p[ic:].sum() + eps)
        out[_IX["lf_late"]] = float(np.clip(_db(late) - _db(early), -30.0, 30.0))

    # ---- the onset's own spectrum (10 ms around the peak) ------------------
    fb = np.fft.rfftfreq(512, 1.0 / SR)
    selb = (fb >= 150.0) & (fb <= 16000.0)
    lfb = np.log2(fb[selb])
    ib = int(np.argmax(env_p))
    on_s = PB[max(ib - 2, 0) : ib + 3, selb].mean(0) + eps
    all_s = PB[:, selb].mean(0) + eps
    c_on = float((on_s * lfb).sum() / on_s.sum())
    out[_IX["onset_cent"]] = c_on
    out[_IX["onset_bright"]] = c_on - float((all_s * lfb).sum() / all_s.sum())
    out[_IX["onset_flat"]] = float(np.mean(_db(on_s)) - _db(np.mean(on_s)))
    tail = PB[ib + 10 :, selb]  # from 20 ms after the peak
    if len(tail) >= 5 and float(tail.sum()) > 1e-4 * float(PB[:, selb].sum()):
        tl = tail.mean(0) + eps
        out[_IX["cent_drift"]] = float((tl * lfb).sum() / tl.sum()) - c_on

    # ---- modulation spectrum of four audio bands ---------------------------
    BM = PB @ _rect_matrix(512, MOD_AUDIO_EDGES).T
    n = BM.shape[0]
    mtot = BM.sum(0)
    if n >= 16:
        win = np.hanning(n)
        fm = np.fft.rfftfreq(n, 1.0 / ENV_RATE)
        for b in range(BM.shape[1]):
            if mtot[b] <= 1e-5 * mtot.sum():
                continue
            a = np.sqrt(BM[:, b])
            a = a / (a.mean() + eps) - 1.0
            A = np.abs(np.fft.rfft(a * win)) ** 2
            for m, (lo, hi) in enumerate(zip(MOD_EDGES[:-1], MOD_EDGES[1:])):
                if dur < 1.9 / lo:  # fewer than two periods: not resolvable
                    continue
                sel = (fm >= lo) & (fm < hi)
                v = 2.0 * A[sel].sum() / (n * (win**2).sum()) if sel.any() else 0.0
                out[_IX[f"mod{b}_{m}"]] = float(np.clip(_db(v + 1e-6), -60.0, 20.0))

    # is the level periodic? autocorrelation of the detrended broadband envelope
    if n >= 200:  # 0.4 s
        a = np.sqrt(env_p)
        a = a - _smooth(a, min(251, 2 * (n // 4) + 1))
        A = np.abs(np.fft.rfft(a, 2 * n)) ** 2
        r = np.fft.irfft(A)[: n // 2]
        if r[0] > 0:
            r = r / r[0] * n / (n - np.arange(n // 2))  # unbiased: fewer products at long lags
            neg = np.nonzero(r < 0.0)[0]
            lo_lag = max(5, int(neg[0]) if len(neg) else n)  # past the central lobe, at most 100 Hz
            hi_lag = min(n // 2, int(2.0 * ENV_RATE))
            if hi_lag - lo_lag >= 3:
                j = lo_lag + int(np.argmax(r[lo_lag:hi_lag]))
                per = float(np.clip(r[j], 0.0, 1.0))
                out[_IX["mod_per"]] = per
                if per >= 0.15:
                    out[_IX["mod_rate"]] = float(np.log2(ENV_RATE / j))
            else:
                out[_IX["mod_per"]] = 0.0

    # ---- fine structure ----------------------------------------------------
    out[_IX["comb"]], out[_IX["comb_f0"]] = _comb(x)
    S = _stft_power(x, 4096, 1024).mean(0)
    f = np.fft.rfftfreq(4096, 1.0 / SR)
    sel = (f >= 100.0) & (f <= 12000.0)
    Ss, fs = S[sel], f[sel]
    SdB = _db(Ss + eps)
    bg = median_filter(SdB, size=41, mode="nearest")
    is_pk = np.zeros(len(SdB), bool)
    is_pk[1:-1] = (SdB[1:-1] > SdB[:-2]) & (SdB[1:-1] >= SdB[2:])
    is_pk &= (SdB - bg >= 10.0) & (SdB >= SdB.max() - 50.0)
    pidx = np.nonzero(is_pk)[0]
    mask = np.zeros(len(SdB), bool)
    for d_ in (-2, -1, 0, 1, 2):
        mask[np.clip(pidx + d_, 0, len(SdB) - 1)] = True
    out[_IX["tonal_ratio"]] = float(Ss[mask].sum() / (Ss.sum() + eps)) if len(pidx) else 0.0
    out[_IX["peak_density"]] = float(np.log1p(len(pidx)))
    out[_IX["spec_crest"]] = float(SdB.max() - _db(Ss.mean() + eps))
    out[_IX["f_peak"]] = float(np.log2(fs[int(np.argmax(Ss))]))
    r = np.fft.irfft(S)
    r = r / (r[0] + eps)
    neg = np.nonzero(r[:800] < 0.0)[0]
    out[_IX["pitch_strength"]] = float(max(0.0, r[max(int(neg[0]), 32) : 800].max())) if len(neg) and neg[0] < 799 else 0.0
    if len(pidx) >= 3:
        top = np.sort(pidx[np.argsort(-SdB[pidx])[:8]])
        ratio = fs[top[1:]] / fs[top[0]]
        out[_IX["inharm"]] = float(np.mean(np.abs(ratio - np.round(ratio))))
    fr_tot = BA.sum(1)
    live = fr_tot > fr_tot.max() * 1e-3
    if live.sum() >= 3:
        Bn = np.maximum(_db(BA[live] / (fr_tot[live][:, None] + eps)), -50.0)
        out[_IX["flux"]] = float(np.mean(np.abs(np.diff(Bn, axis=0))))
    on = onsets(item, rise_db=8.0, within_db=30.0, merge_s=0.05)
    out[_IX["onset_rate"]] = float(np.log10(len(on) / max(dur, 0.05) + 0.1))
    if len(on) >= 3:
        ioi = np.diff(on) / SR
        out[_IX["ioi_med"]] = float(np.log10(1000.0 * np.median(ioi)))
        out[_IX["ioi_cv"]] = float(np.std(ioi) / (np.mean(ioi) + eps))
    return out.astype(np.float32)


def clip_features(x: np.ndarray, sr: int, kind: str) -> np.ndarray:
    """Features of every item of one clip -> (n_items, D)."""
    its = items_of(x, sr, kind)
    if not its:
        return np.zeros((0, D), np.float32)
    return np.stack([features(it) for it in its])


def clip_for_embedding(x: np.ndarray, sr: int) -> np.ndarray:
    """The audio the embedding models see: 48 kHz mono, edges trimmed, first 10 s, peak 0.5."""
    x = to_mono48(x, sr)
    if len(x) == 0:
        return np.zeros(SR // 10, np.float32)
    x = trim(x, "bed")[: 10 * SR]
    return (0.5 * x / (float(np.max(np.abs(x))) + 1e-9)).astype(np.float32)


# -- set distance -------------------------------------------------------------


@dataclass
class RefSet:
    """What is kept of a reference set: per-feature quantiles and spread."""

    Q: np.ndarray  # (len(QGRID), D)
    nanfrac: np.ndarray  # (D,)
    valid: np.ndarray  # (D,) bool
    med: np.ndarray  # (D,)
    scale: np.ndarray  # (D,)
    n: int


def _nanq(X: np.ndarray, q) -> np.ndarray:
    """Column quantiles ignoring NaN (linear interpolation); an all-NaN column gives NaN."""
    X = np.asarray(X, dtype=np.float64)
    qa = np.atleast_1d(np.asarray(q, dtype=np.float64))
    if X.shape[0] == 0:
        out = np.full((len(qa), X.shape[1]), np.nan)
        return out if np.ndim(q) else out[0]
    S = np.sort(np.where(np.isfinite(X), X, np.nan), axis=0)  # NaN sorts last
    n = np.isfinite(S).sum(0)
    pos = qa[:, None] * np.maximum(n[None, :] - 1, 0)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, np.maximum(n[None, :] - 1, 0))
    frac = pos - lo
    cols = np.arange(X.shape[1])[None, :]
    out = S[lo, cols] * (1.0 - frac) + S[hi, cols] * frac
    out[:, n == 0] = np.nan
    return out if np.ndim(q) else out[0]


def robust_sigma(X: np.ndarray) -> np.ndarray:
    q = _nanq(X, [0.25, 0.75])
    return np.nan_to_num((q[1] - q[0]) / 1.349)


def make_ref(X: np.ndarray, scale: np.ndarray) -> RefSet:
    nv = np.isfinite(X).sum(0)
    nanfrac = 1.0 - nv / max(len(X), 1)
    Q = _nanq(X, np.concatenate([QGRID, [0.5]]))
    return RefSet(Q=Q[:-1], nanfrac=nanfrac, valid=(nv >= 5) & (nanfrac <= 0.7), med=Q[-1], scale=scale, n=len(X))


def class_scale(X: np.ndarray, sigma_global: np.ndarray) -> np.ndarray:
    """Spread used to normalise a class's features: its own, but never below half the typical class's."""
    return np.maximum(np.maximum(robust_sigma(X), 0.5 * sigma_global), ABS_MIN)


def raw_distance(ref: RefSet, X: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """-> (components (4,) + combined as a (5,) array, per-feature distance (D,), signed shift (D,))."""
    X = np.asarray(X, dtype=np.float64)
    comp = np.full(len(COMPONENTS) + 1, np.nan)
    if len(X) == 0:
        return comp, np.full(D, np.nan), np.full(D, np.nan)
    Qt = _nanq(X, np.concatenate([QGRID, [0.5]]))
    Qt, med_t = Qt[:-1], Qt[-1]
    nt = np.isfinite(X).sum(0)
    ft = 1.0 - nt / len(X)
    vt = nt >= max(1, int(math.ceil(0.3 * len(X))))
    both = ref.valid & vt
    d = np.full(D, np.nan)
    d[both] = np.mean(np.abs(ref.Q[:, both] - Qt[:, both]), axis=0) / ref.scale[both]
    pen = 2.0 * np.abs(ref.nanfrac - ft)
    add = _NAN_MATTERS & both
    d[add] += pen[add]
    only = _NAN_MATTERS & (ref.valid ^ vt)
    d[only] = pen[only]
    d[~KIND_MASK[kind]] = np.nan
    d = np.minimum(d, DIM_CAP)
    ok = np.isfinite(d)
    for c in range(len(COMPONENTS)):
        m = ok & (DIM_COMP == c)
        if m.any():
            comp[c] = float((DIM_W[m] * d[m]).sum() / DIM_W[m].sum())
    comp[-1] = float(np.nanmean(comp[:-1])) if np.isfinite(comp[:-1]).any() else np.nan
    shift = np.clip((med_t - ref.med) / ref.scale, -20.0, 20.0)
    shift[~KIND_MASK[kind]] = np.nan
    return comp, d, shift


def item_typicality(ref: RefSet, X: np.ndarray, kind: str) -> np.ndarray:
    """Per item: mean over components of the weighted |x - class median| in class sigmas."""
    X = np.asarray(X, dtype=np.float64)
    z = np.minimum(np.abs(X - ref.med[None, :]) / ref.scale[None, :], DIM_CAP)
    z[:, ~(ref.valid & KIND_MASK[kind])] = np.nan
    parts = []
    for c in range(len(COMPONENTS)):
        m = DIM_COMP == c
        w = np.where(np.isfinite(z[:, m]), DIM_W[m][None, :], 0.0)
        s = w.sum(1)
        parts.append(np.where(s > 0, np.nansum(z[:, m] * w, axis=1) / np.maximum(s, 1e-12), np.nan))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmean(np.stack(parts), axis=0)


NEAR_K = 3  # neighbours averaged
NEAR_PER_CLIP = 4  # reference items kept per recording
NEAR_MAX = 600  # reference items kept per class


def item_distances(A: np.ndarray, B: np.ndarray, scale: np.ndarray, kind: str) -> np.ndarray:
    """Distance between every item of ``A`` and every item of ``B`` -> (len(A), len(B)).

    Per component the weighted mean of |a - b| in class sigmas (capped; a
    feature defined on one side only costs 2 sigma where that matters, and is
    skipped otherwise), then the mean of the components: the item-to-item
    cousin of :func:`raw_distance`.
    """
    A = np.asarray(A, np.float64) / scale[None, :]
    B = np.asarray(B, np.float64) / scale[None, :]
    tot = np.zeros((len(A), len(B)))
    cnt = np.zeros((len(A), len(B)))
    for c in range(len(COMPONENTS)):
        m = KIND_MASK[kind] & (DIM_COMP == c)
        if not m.any():
            continue
        w, nm, Bm = DIM_W[m], _NAN_MATTERS[m], B[:, m]
        fb = np.isfinite(Bm)
        step = max(1, int(2_000_000 // max(1, len(B) * int(m.sum()))))
        for i in range(0, len(A), step):
            Am = A[i : i + step, m]
            fa = np.isfinite(Am)
            d = np.abs(Am[:, None, :] - Bm[None, :, :])
            d = np.where((fa[:, None, :] ^ fb[None, :, :]) & nm[None, None, :], 2.0, d)
            ok = np.isfinite(d)
            ws = (ok * w[None, None, :]).sum(-1)
            s = (np.where(ok, np.minimum(d, DIM_CAP), 0.0) * w[None, None, :]).sum(-1)
            good = ws > 0
            tot[i : i + step] += np.where(good, s / np.maximum(ws, 1e-12), 0.0)
            cnt[i : i + step] += good
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)


def knn_mean(Dm: np.ndarray, k: int = NEAR_K) -> np.ndarray:
    """Per row: mean of the ``k`` smallest finite distances (NaN when a row has none)."""
    Dm = np.where(np.isfinite(Dm), Dm, np.inf)
    k = max(1, min(k, Dm.shape[1])) if Dm.shape[1] else 0
    if k == 0:
        return np.full(len(Dm), np.nan)
    part = np.sort(np.partition(Dm, k - 1, axis=1)[:, :k], axis=1)
    part = np.where(np.isfinite(part), part, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmean(part, axis=1)


# What a signed shift means, for the people who will fix the engine.
_REASONS = {
    "centroid": ("too dark", "too bright"),
    "rolloff95": ("lacks highs", "too much top end"),
    "low_end": ("lacks low end", "too much low end"),
    "flatness": ("spectrum too peaky", "spectrum too flat / noisy"),
    "rise": ("attack too sharp", "attack too slow"),
    "eff_dur": ("too short", "too long"),
    "t20": ("decays too fast", "rings too long"),
    "crest": ("too flat / compressed", "too spiky"),
    "env_std": ("level too steady", "level too jumpy"),
    "mod_slow": ("too little slow movement (<8 Hz)", "too much slow movement (<8 Hz)"),
    "mod_fast": ("too smooth (no flutter / roughness)", "too rough / fluttery"),
    "tonal_ratio": ("too noisy (real is more tonal)", "too tonal"),
    "peak_density": ("too few partials", "too many partials"),
    "pitch_strength": ("less pitched than real", "too pitched"),
    "flux": ("spectrum too static over time", "spectrum changes too much"),
    "onset_rate": ("too few events", "too many events"),
    "f_peak": ("main peak too low", "main peak too high"),
    "onset_bright": ("attack too dull against the body", "attack too bright against the body"),
    "lf_t10": ("low end dies too fast", "low end booms too long"),
    "mod_per": ("less rhythmic / periodic than real", "too regular / periodic"),
    "comb": ("lacks a harmonic series (real has one)", "too harmonic / buzzy"),
}
_GROUPS = {
    "low_end": [i for i in range(N_ERB) if _erb_matrix(2048)[1][i] < 250.0],
    "mod_slow": [_IX[f"mod{b}_{m}"] for b in range(4) for m in range(4)],
    "mod_fast": [_IX[f"mod{b}_{m}"] for b in range(4) for m in range(5, 8)],
}


def reasons(shift: np.ndarray, top: int = 3, min_z: float = 1.0) -> list[dict]:
    """The largest signed shifts, in words."""
    out = []
    for key, (neg, pos) in _REASONS.items():
        if key in _GROUPS:
            v = shift[_GROUPS[key]]
            z = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
        else:
            z = float(shift[_IX[key]])
        if np.isfinite(z) and abs(z) >= min_z:
            out.append({"feature": key, "z": round(z, 2), "says": pos if z > 0 else neg})
    out.sort(key=lambda r: -abs(r["z"]))
    return out[:top]


def cosine_to_centroid(E_ref: np.ndarray, E: np.ndarray, loo: bool = False) -> np.ndarray:
    """1 - cosine of each row of ``E`` to the centroid of ``E_ref`` (leave-one-out when they are the same set)."""
    E_ref = np.asarray(E_ref, np.float64)
    E = np.asarray(E, np.float64)
    tot = E_ref.sum(0)
    out = []
    for e in E:
        c = tot - e if loo else tot
        out.append(1.0 - float(e @ c) / (float(np.linalg.norm(e)) * float(np.linalg.norm(c)) + 1e-12))
    return np.array(out)


# -- the reference store ------------------------------------------------------


def _feat_job(job):
    path, kinds = job
    try:
        x, sr = load_wav(path)
        x = to_mono48(x, sr)  # resample once for all kinds
        return [clip_features(x, SR, k) for k in kinds]
    except Exception:  # an unreadable download is skipped, not fatal
        return [np.zeros((0, D), np.float32) for _ in kinds]


def build_features(cache: Path, clips: list[dict], jobs: int = 1) -> None:
    """Analyse every clip under every kind and write ``clips.json`` + ``feat_<kind>.npz``."""
    import multiprocessing as mp

    cache.mkdir(parents=True, exist_ok=True)
    # clips analysed by an earlier build with this feature layout are taken from it (same path = same file)
    had: dict[str, list[np.ndarray]] = {}
    try:
        meta = json.loads((cache / "clips.json").read_text())
        if tuple(meta["dims"]) == DIMS:
            per: list[dict[int, np.ndarray]] = []
            for kind in KINDS:
                with np.load(cache / f"feat_{kind}.npz") as z:
                    X0, own = z["X"], z["clip"]
                order = np.argsort(own, kind="stable")
                cuts = np.nonzero(np.diff(own[order]))[0] + 1
                per.append({int(own[g[0]]): X0[g] for g in np.split(order, cuts) if len(g)})
            none = np.zeros((0, D), np.float32)
            had = {c["path"]: [p.get(i, none) for p in per] for i, c in enumerate(meta["clips"])}
    except (OSError, KeyError, ValueError):
        had = {}
    work = [(c["path"], KINDS) for c in clips if c["path"] not in had]
    if jobs > 1 and len(work) > 8:
        with mp.get_context("fork").Pool(jobs) as pool:
            new = pool.map(_feat_job, work, chunksize=8)
    else:
        new = [_feat_job(w) for w in work]
    fresh = dict(zip((w[0] for w in work), new))
    res = [had[c["path"]] if c["path"] in had else fresh[c["path"]] for c in clips]
    print(f"features: {len(work)} clips analysed, {len(clips) - len(work)} taken from the cache", flush=True)
    for ki, kind in enumerate(KINDS):
        X = np.concatenate([r[ki] for r in res]) if res else np.zeros((0, D), np.float32)
        owner = np.concatenate([np.full(len(r[ki]), i, np.int32) for i, r in enumerate(res)]) if res else np.zeros(0, np.int32)
        np.savez(cache / f"feat_{kind}.npz", X=X.astype(np.float32), clip=owner)
    (cache / "clips.json").write_text(json.dumps({"dims": list(DIMS), "clips": clips}))


class RefStore:
    """Cached reference features, floors and ceilings; see :func:`build_index`."""

    def __init__(self, cache: str | os.PathLike | None = None):
        self.cache = Path(cache or os.environ.get("ORB_REFS_CACHE", DEFAULT_CACHE)).expanduser()
        meta = json.loads((self.cache / "clips.json").read_text())
        if tuple(meta["dims"]) != DIMS:
            raise RuntimeError(
                f"{self.cache} holds {len(meta['dims'])} feature dims, this code expects {len(DIMS)}: the cache and the "
                "code are from different commits. Use the refdist code the cache was built with, or rebuild "
                "with `scripts/eval_refdist.py --build features` and `--build index`.")
        self.clips: list[dict] = meta["clips"]
        self._feat: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._rows: dict[str, dict[int, np.ndarray]] = {}
        self._refs: dict[str, RefSet] = {}
        self._emb: dict | None = None
        p = self.cache / "index.json"
        self.index: dict = json.loads(p.read_text()) if p.exists() else {"classes": {}}
        self.sigma_global = {k: np.array(v) for k, v in self.index.get("sigma_global", {}).items()}

    # features ---------------------------------------------------------------
    def feat(self, kind: str) -> tuple[np.ndarray, np.ndarray]:
        if kind not in self._feat:
            with np.load(self.cache / f"feat_{kind}.npz") as z:
                self._feat[kind] = (z["X"], z["clip"])
            order = np.argsort(self._feat[kind][1], kind="stable")
            owner = self._feat[kind][1][order]
            cuts = np.nonzero(np.diff(owner))[0] + 1
            self._rows[kind] = {int(owner[g[0]]): g for g in np.split(order, cuts) if len(g)}
        return self._feat[kind]

    def items(self, kind: str, clip_ids) -> np.ndarray:
        X, _ = self.feat(kind)
        rows = [self._rows[kind][int(c)] for c in clip_ids if int(c) in self._rows[kind]]
        return X[np.concatenate(rows)] if rows else np.zeros((0, D), np.float32)

    def near_set(self, kind: str, clip_ids) -> tuple[np.ndarray, np.ndarray]:
        """A few items of every clip (at most NEAR_MAX in all) and the clip each came from."""
        X, _ = self.feat(kind)
        rows, own = [], []
        for c in clip_ids:
            g = self._rows[kind].get(int(c))
            if g is None:
                continue
            pick = g[np.unique(np.rint(np.linspace(0, len(g) - 1, min(len(g), NEAR_PER_CLIP))).astype(int))]
            rows.append(pick)
            own.extend([int(c)] * len(pick))
        if not rows:
            return np.zeros((0, D), np.float32), np.zeros(0, int)
        r, o = np.concatenate(rows), np.array(own)
        if len(r) > NEAR_MAX:
            sel = np.unique(np.rint(np.linspace(0, len(r) - 1, NEAR_MAX)).astype(int))
            r, o = r[sel], o[sel]
        return X[r], o

    def nearest(self, name: str, X: np.ndarray, exclude=()) -> float:
        """Mean over the items of ``X`` of the distance to their nearest real items of ``name``."""
        e = self.info(name)
        ex = set(int(c) for c in exclude)
        R, _ = self.near_set(e["kind"], [c for c in e["clips"] if c not in ex] if ex else e["clips"])
        if not len(R) or not len(X):
            return float("nan")
        d = knn_mean(item_distances(X, R, self.ref(name).scale, e["kind"]))
        return float(np.nanmean(d)) if np.isfinite(d).any() else float("nan")

    def embeddings(self) -> dict | None:
        if self._emb is None and (self.cache / "embed.npz").exists():
            with np.load(self.cache / "embed.npz") as z:
                self._emb = {k: z[k] for k in z.files}
        return self._emb

    # classes ----------------------------------------------------------------
    def has(self, name: str) -> bool:
        return name in self.index["classes"]

    def info(self, name: str) -> dict:
        return self.index["classes"][name]

    def scale(self, name: str) -> np.ndarray:
        e = self.info(name)
        return class_scale(self.items(e["kind"], e["clips"]), self.sigma_global[e["kind"]])

    def ref(self, name: str) -> RefSet:
        if name not in self._refs:
            e = self.info(name)
            self._refs[name] = make_ref(self.items(e["kind"], e["clips"]), self.scale(name))
        return self._refs[name]

    def floor(self, name: str, n_clips: int) -> np.ndarray:
        fl = self.info(name)["floor"]
        k = min(fl, key=lambda s: abs(math.log(int(s) / max(n_clips, 1))))
        return np.array(fl[k], dtype=np.float64)

    # scoring ----------------------------------------------------------------
    def score(self, name: str, X: np.ndarray, n_clips: int, E: dict | None = None) -> dict:
        """Score item features ``X`` (from ``n_clips`` clips) against reference class ``name``."""
        e = self.info(name)
        kind = e["kind"]
        ref = self.ref(name)
        raw, d, shift = raw_distance(ref, X, kind)
        floor = np.maximum(self.floor(name, n_clips), 1e-3)
        ceil = np.array(e["ceiling"], dtype=np.float64)
        s = raw / floor
        c = ceil / floor
        rel = (raw - floor) / np.maximum(ceil - floor, 1e-3)

        def pack(i):
            return {"score": _r(s[i]), "ceiling": _r(c[i]), "rel": _r(rel[i]), "raw": _r(raw[i])}

        typ = item_typicality(ref, X, kind) if len(X) else np.array([np.nan])
        ok = np.isfinite(d)
        worst = sorted(((DIMS[i], float(d[i])) for i in np.nonzero(ok)[0]), key=lambda t: -t[1])[:6]
        out = {
            "ref": name,
            "kind": kind,
            "n_ref_clips": e["n_clips"],
            "n_ref_items": ref.n,
            "n_clips": int(n_clips),
            "n_items": int(len(X)),
            "combined": pack(len(COMPONENTS)),
            "components": {cn: pack(i) for i, cn in enumerate(COMPONENTS)},
            "typicality": _r(float(np.nanmedian(typ)) / max(e.get("typ_floor", 1.0), 1e-3)),
            "typicality_ceiling": _r(e.get("typ_ceiling", float("nan")) / max(e.get("typ_floor", 1.0), 1e-3)),
            "reasons": reasons(shift),
            "worst_features": [{"feature": n, "d": round(v, 2), "z": _r(shift[_IX[n]])} for n, v in worst],
        }
        if e.get("near_floor"):
            nr = self.nearest(name, X)
            nf = max(e["near_floor"], 1e-3)
            out["nearest"] = {"score": _r(nr / nf), "ceiling": _r(e.get("near_ceiling", float("nan")) / nf), "raw": _r(nr)}
        if E:
            emb = self.embeddings() or {}
            out["embedding"] = {}
            for m in ("clap", "ast"):
                if m in E and m in emb and m in e.get("emb", {}):
                    dist = float(np.mean(cosine_to_centroid(emb[m][e["clips"]], E[m])))
                    fl = max(e["emb"][m]["floor"], 1e-4)
                    out["embedding"][m] = {
                        "score": _r(dist / fl), "ceiling": _r(e["emb"][m]["ceiling"] / fl), "raw": _r(dist, 4),
                    }
            fused, real = fused_score(out["combined"], out["embedding"].get("clap"))
            if fused is not None:
                out["fused"], out["fused_real"] = fused, real
        return out


# Weights of the signal term and the CLAP term in the ranking score.
FUSED_W = (1.0, 2.0)


def fused_score(combined: dict, clap: dict | None) -> tuple[float | None, float | None]:
    """The ranking score and where real recordings sit on it -> (fused, fused_real).

    Takes the two packed scores of a result (``combined`` and
    ``embedding["clap"]``: ``score`` and ``ceiling`` in floor units, so
    ``score / ceiling`` is the raw distance over the raw ceiling) and returns
    their weighted mean in *ceiling* units: 1.0 = as far from the class as
    real recordings of a different sound. ``fused_real`` is the same mean for
    a held-out set of real recordings of the class (floor / ceiling).
    Works on results written before ``fused`` had this definition.
    """
    if not clap:
        return None, None
    terms = []
    for p in (combined, clap):
        s, c = p.get("score"), p.get("ceiling")
        if s is None or c is None or not c > 0:
            return None, None
        terms.append((s / c, 1.0 / c))
    w = np.array(FUSED_W) / sum(FUSED_W)
    return _r(sum(wi * t[0] for wi, t in zip(w, terms))), _r(sum(wi * t[1] for wi, t in zip(w, terms)))


def _r(v, nd: int = 3):
    v = float(v)
    return None if not np.isfinite(v) else round(v, nd)


def _split(rng, clips: list[int], groups: list[str], k: int) -> tuple[list[int], list[int]]:
    """Hold out about ``k`` clips, whole recording sources at a time when there are enough sources."""
    k = max(1, min(k, len(clips) // 3))
    by: dict[str, list[int]] = {}
    for c, g in zip(clips, groups):
        by.setdefault(g, []).append(c)
    if len(by) >= 6:
        held: list[int] = []
        for g in rng.permutation(sorted(by)):
            if len(held) >= k:
                break
            if len(held) + len(by[g]) <= max(k, len(clips) // 2):
                held.extend(by[g])
        if len(held) >= max(1, k // 2):
            hs = set(held)
            return held, [c for c in clips if c not in hs]
    perm = list(rng.permutation(clips))
    return [int(c) for c in perm[:k]], [int(c) for c in perm[k:]]


def overlap(a: list[int], b: list[int]) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / max(1, min(len(sa), len(sb)))


def build_index(cache: Path, classes: dict[str, dict], min_clips: int = 12, seed: int = 0, log=print) -> dict:
    """Floors, ceilings and typicality for every class with enough clips.

    ``classes`` maps name -> ``{"kind", "clips": [clip index, ...]}`` (already
    purity-filtered). Writes and returns ``index.json``.
    """
    store = RefStore(cache)
    rng = np.random.default_rng(seed)
    keep = {}
    for name, e in classes.items():
        store.feat(e["kind"])
        clips = [int(c) for c in e["clips"] if int(c) in store._rows[e["kind"]]]
        if len(clips) >= min_clips:
            keep[name] = {**e, "clips": clips, "n_clips": len(clips)}
    # the typical class's spread, per kind
    sig: dict[str, np.ndarray] = {}
    for kind in KINDS:
        s = [robust_sigma(store.items(kind, e["clips"])) for e in keep.values() if e["kind"] == kind]
        allk = [robust_sigma(store.items(e["kind"], e["clips"])) for e in keep.values()]
        sig[kind] = np.median(np.stack(s if len(s) >= 3 else allk), axis=0) if (s or allk) else np.ones(D)
    store.sigma_global = sig
    store.index = {"classes": keep}
    emb = store.embeddings()
    names = list(keep)
    for name in names:
        e = keep[name]
        kind = e["kind"]
        clips = e["clips"]
        groups = [store.clips[c].get("group", str(c)) for c in clips]
        X = store.items(kind, clips)
        scale = class_scale(X, sig[kind])
        full = make_ref(X, scale)
        e["n_items"] = int(len(X))
        e["floor"] = {}
        for k in FLOOR_SIZES:
            vals = []
            for _ in range(N_SPLITS):
                held, rest = _split(rng, clips, groups, k)
                vals.append(raw_distance(make_ref(store.items(kind, rest), scale), store.items(kind, held), kind)[0])
            e["floor"][str(k)] = [float(v) for v in np.nanmedian(np.stack(vals), axis=0)]
        typ = item_typicality(full, X, kind)
        e["typ_floor"] = float(np.nanmedian(typ))
        # nearest real items: what a real item gets against the other recordings
        R, own = store.near_set(kind, clips)
        gid = {c: g for c, g in zip(clips, groups)}
        og = np.array([gid[int(c)] for c in own])
        Dm = item_distances(R, R, scale, kind)
        Dm[og[:, None] == og[None, :]] = np.inf
        nn = knn_mean(Dm)
        e["near_floor"] = float(np.nanmean(nn)) if np.isfinite(nn).any() else None
        near_o = []
        others, typ_o = [], []
        for other in names:
            if other == name or overlap(clips, keep[other]["clips"]) >= 0.2:
                continue
            oc = [c for c in keep[other]["clips"] if c not in set(clips)]
            pick = [int(c) for c in rng.permutation(oc)[:6]]
            Xo = store.items(kind, pick)
            if len(Xo):
                others.append(raw_distance(full, Xo, kind)[0])
                typ_o.append(float(np.nanmedian(item_typicality(full, Xo, kind))))
                no = knn_mean(item_distances(store.near_set(kind, pick)[0], R, scale, kind))
                if np.isfinite(no).any():
                    near_o.append(float(np.nanmean(no)))
        e["near_ceiling"] = float(np.median(near_o)) if near_o else float("nan")
        e["ceiling"] = [float(v) for v in np.nanmedian(np.stack(others), axis=0)] if others else [float("nan")] * 5
        e["ceiling_p10"] = [float(v) for v in np.nanquantile(np.stack(others), 0.1, axis=0)] if others else [float("nan")] * 5
        e["typ_ceiling"] = float(np.median(typ_o)) if typ_o else float("nan")
        if emb is not None:
            e["emb"] = {}
            for m in ("clap", "ast"):
                if m not in emb:
                    continue
                own = cosine_to_centroid(emb[m][clips], emb[m][clips], loo=True)
                oth = []
                for other in names:
                    if other == name or overlap(clips, keep[other]["clips"]) >= 0.2:
                        continue
                    oc = [c for c in keep[other]["clips"] if c not in set(clips)][:6]
                    if oc:
                        oth.append(float(np.mean(cosine_to_centroid(emb[m][clips], emb[m][oc]))))
                e["emb"][m] = {"floor": float(np.mean(own)), "ceiling": float(np.median(oth)) if oth else float("nan")}
        log(f"  {name}: {e['n_clips']} clips, {e['n_items']} items, floor(6)={e['floor']['6'][-1]:.3f}, ceiling={e['ceiling'][-1]:.3f}")
    index = {"classes": keep, "sigma_global": {k: [float(x) for x in v] for k, v in sig.items()}}
    (cache / "index.json").write_text(json.dumps(index))
    return index


# -- public API ---------------------------------------------------------------

_STORE: dict[str, RefStore] = {}


def get_store(cache: str | os.PathLike | None = None) -> RefStore:
    key = str(Path(cache or os.environ.get("ORB_REFS_CACHE", DEFAULT_CACHE)).expanduser())
    if key not in _STORE:
        _STORE[key] = RefStore(key)
    return _STORE[key]


def resolve_family(name: str, store: RefStore) -> tuple[str | None, str, str]:
    """(reference class, match, why not) for a role, texture, engine family or reference class."""
    from . import refmap

    if name in refmap.ROLES_NOT_MEASURED:
        return None, "none", refmap.ROLES_NOT_MEASURED[name]
    if name in refmap.TEXTURES_NOT_MEASURED:
        return None, "none", refmap.TEXTURES_NOT_MEASURED[name]
    if name in refmap.ROLE_REFS:
        cands, why = refmap.ROLE_REFS[name], refmap.NO_REFERENT.get(name, "")
    elif name in refmap.TEXTURE_REFS:
        cands, why = refmap.TEXTURE_REFS[name], refmap.NO_REFERENT_TEXTURE.get(name, "")
    elif name in refmap.FAMILY_REFS:
        cands, why = [(refmap.FAMILY_REFS[name], "exact")], ""
    elif name in refmap.REF_CLASSES or store.has(name):
        cands, why = [(name, "exact")], ""
    else:
        raise KeyError(f"unknown role / texture / family / reference class: {name!r}")
    for ref, match in cands:
        if store.has(ref):
            return ref, match, ""
    if not why:
        why = "too few usable open recordings (" + ", ".join(r for r, _ in cands) + ")" if cands else "no real-world referent"
    return None, "none", why


def distance(synth_clips, family: str, sr: int = SR, store: RefStore | None = None, embeddings: dict | None = None) -> dict:
    """How far a set of clips is from real recordings of ``family``.

    ``synth_clips`` is a list of arrays (mono or (n, 2)) at ``sr``; ``family``
    is a role, a texture, an engine family or a reference class name.
    ``embeddings`` may hold ``{"clap": (n, 512), "ast": (n, 768)}`` for the
    same clips. Returns the dict described in the module docstring, or
    ``{"match": "none", "why": ...}`` when the family has no usable referent.
    """
    store = store or get_store()
    ref, match, why = resolve_family(family, store)
    if ref is None:
        return {"family": family, "ref": None, "match": "none", "why": why}
    kind = store.info(ref)["kind"]
    feats = [clip_features(np.asarray(c), sr, kind) for c in synth_clips]
    X = np.concatenate(feats) if feats else np.zeros((0, D), np.float32)
    out = store.score(ref, X, n_clips=len(synth_clips), E=embeddings)
    return {"family": family, "match": match, **out}
