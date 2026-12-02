"""The swell of a shore (or any sound that comes in slow, repeating cycles).

A wave sound is not noise with a generic slow modulation: its level rises and
falls in cycles of some seconds that resemble each other (the wash coming in,
the burst of the break, the hiss running out), each band group with its own
course through the cycle. The octave-band modulation weights of the texture
model give the right amount of slow movement but none of that: no repeating
cycle, no shape, and one or two spectral bins per render to draw it from.

Here the cycle is measured: the period from the autocorrelation of the
broadband level, the cycles cut at the level's crests, and the mean course of
every band group through a cycle (dB over 16 phase points, crest at phase 0),
with the spread of the cycle lengths and of their depths. Stored in a texture
preset as

    "sw": {"p": period s, "j": spread of log cycle length, "d": spread of the
           cycle depth (1 = the mean cycle), "ac": the autocorrelation at the
           period, "sh": [GROUPS][N_PHASE] dB}

and rendered by `core.render_texture` as a level cycle on the noise bands; the
rest of the level statistics is then refined around it by analysis by
synthesis like every other layer.
"""

from __future__ import annotations

import numpy as np

from ..render.engines import core
from . import texstats

FR = texstats.FS / 32.0  # level frames per second
LAG_LO, LAG_HI = 1.5, 16.0  # periods looked for, s
MIN_AC = 0.3  # a weaker repeat than this is not a cycle
MIN_SD = 0.7  # dB: nor is a level that hardly moves (the chance repeats of steady noise)


def levels(x: np.ndarray, sr: int):
    """(broadband level, level of each band group [GROUPS, T]) in dB about
    their means, at `FR` frames per second, smoothed over half a second."""
    E = texstats.envelopes(np.asarray(x, dtype=float), sr)
    t = E.shape[1] // 32
    E = E[:, : t * 32].reshape(E.shape[0], t, 32).mean(axis=2)
    per = E.shape[0] // texstats.GROUPS
    Eg = np.array([E[g * per : (g + 1) * per].sum(axis=0) for g in range(texstats.GROUPS)])
    w = np.hanning(int(0.5 * FR) + 3)[1:-1]
    w = w / w.sum()

    def db(p):
        p = np.convolve(p, w, mode="same")
        v = 10.0 * np.log10(p / max(float(p.mean()), 1e-30) + texstats.FLOOR)
        return v - v.mean()

    return db(E.sum(axis=0)), np.array([db(e) for e in Eg])


def autocorr(L: np.ndarray) -> np.ndarray:
    n = len(L)
    Lc = L - L.mean()
    ac = np.correlate(Lc, Lc, mode="full")[n - 1 :]
    return ac / max(float(ac[0]), 1e-12) * n / np.maximum(n - np.arange(n), 1)


def period(L: np.ndarray, fr: float = FR, cycles: float = 2.5):
    """(period s, autocorrelation there) of the level `L`: the first high
    crest of its autocorrelation between LAG_LO and LAG_HI (and a `cycles`-th
    of the length), past the first trough. (0, 0) when there is none."""
    ac = autocorr(L)
    lo, hi = int(LAG_LO * fr), int(min(LAG_HI * fr, len(L) / cycles))
    if hi <= lo + 2:
        return 0.0, 0.0
    down = np.nonzero(ac[1:hi] > ac[: hi - 1])[0]  # where it first turns up again
    k0 = max(lo, int(down[0]) if len(down) else hi)
    if k0 >= hi - 1:
        return 0.0, 0.0
    top = np.arange(k0, min(hi, len(ac) - 1))
    top = top[(ac[top] >= ac[top - 1]) & (ac[top] >= ac[top + 1])]  # (a value still rising at the end is no crest)
    if not len(top) or ac[top].max() <= 0.0:
        return 0.0, 0.0
    # the first crest about as high as the highest: a cycle repeats as well after two periods
    j = int(top[np.nonzero(ac[top] >= 0.85 * ac[top].max())[0][0]])
    return j / fr, float(ac[j])


def measure(x: np.ndarray, sr: int, at: float = 0.0) -> dict:
    """The swell statistics of `x`: `p`, `ac` (its own period and the
    autocorrelation there), `sd` (dB, spread of the smoothed level) and, with
    `at` > 0, `ac_at`: the autocorrelation at that lag (s)."""
    L, _ = levels(x, sr)
    p, ac = period(L)
    out = {"p": p, "ac": ac, "sd": float(L.std())}
    if at > 0:
        a = autocorr(L)
        k = int(round(at * FR))
        out["ac_at"] = float(a[k]) if 0 < k < len(a) // 2 else float("nan")
    return out


def crests(L: np.ndarray, p: float, fr: float = FR) -> np.ndarray:
    """Frames of the cycle crests: the maxima of the level smoothed over half
    a period, the highest first, none nearer than 0.6 periods to another."""
    k = max(3, int(0.5 * p * fr) | 1)
    w = np.hanning(k + 2)[1:-1]
    s = np.convolve(L, w / w.sum(), mode="same")
    cand = np.nonzero((s[1:-1] >= s[:-2]) & (s[1:-1] > s[2:]))[0] + 1
    keep: list[int] = []
    for i in cand[np.argsort(-s[cand])]:
        if all(abs(int(i) - j) >= 0.6 * p * fr for j in keep):
            keep.append(int(i))
    return np.array(sorted(keep), dtype=int)


def fit(x: np.ndarray, sr: int, min_ac: float = MIN_AC, min_cycles: int = 2):
    """The swell of `x`, or None when its level does not come in cycles."""
    L, Lg = levels(x, sr)
    p, ac = period(L)
    if p <= 0 or ac < min_ac or L.std() < MIN_SD:
        return None
    pk = crests(L, p)
    spans = [(a, b) for a, b in zip(pk[:-1], pk[1:]) if 0.6 * p * FR <= b - a <= 1.6 * p * FR]
    if len(spans) < min_cycles:
        return None
    K = core.N_PHASE
    cyc = np.array([[np.interp(a + (b - a) * np.arange(K) / K, np.arange(Lg.shape[1]), row) for row in Lg]
                    for a, b in spans])  # [cycles, groups, K]
    sh = cyc.mean(axis=0)
    sh = sh - sh.mean(axis=1, keepdims=True)
    wide = np.array([np.interp(a + (b - a) * np.arange(K) / K, np.arange(len(L)), L) for a, b in spans])
    ref = wide.mean(axis=0)
    ref = ref - ref.mean()
    den = float(np.sum(ref * ref))
    if den < K * 0.25**2:  # a mean cycle of under a quarter of a dB: nothing to render
        return None
    a_c = np.array([float(np.sum((w_ - w_.mean()) * ref)) / den for w_ in wide])
    ln = np.log(np.array([b - a for a, b in spans], dtype=float))
    return {"p": float(np.exp(ln.mean()) / FR), "j": float(min(ln.std(), 0.4)), "d": float(min(a_c.std(), 0.6)),
            "ac": float(ac), "sh": np.clip(sh, -24.0, 24.0)}
