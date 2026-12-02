"""What a texture's event layer is for, measured on the waveform.

The texture statistics (`texstats`) are averages of band envelopes on a
512 Hz grid. A crackle of a millisecond that stands 20 dB over its bed is
smeared over the band filter's response, moves a band's mean power by a few
hundredths of a dB, and shows in its level quantiles only at the 99.9 %
point; a distance built on them scores a texture with crackles and one
without nearly alike. These measures look at what a listener hears of
sparse events, on the waveform at a few milliseconds:

  rate      onsets per second: 2.5 ms frames of the first difference of the
            signal (which brings the clicks out of a low bed) at least 8 dB
            over their running median (0.25 s), local maxima 7.5 ms apart
  spread    how unevenly they fall: coefficient of variation of the onset
            count in 0.5 s windows
  crest     per band: peak over RMS in 1 s windows, the median, dB
  tail      per band and full band: 99th minus 50th percentile of the 2.5 ms
            frame level, dB (the upper tail of the level distribution)
  mod       per band: modulation depth of the level (5 ms frames, dB) in the
            octaves 2-4, 4-8, 8-16, 16-32 and 32-50 Hz, as the SD of the
            band-passed level, dB
  share     per band and full band: the share of the energy in events
            against the bed, the power of the 2.5 ms frames over twice their
            running median (0.25 s) above that median, over all the power
  bed       the bed's level: 25th percentile of the 5 ms frame power over
            the mean power, dB
  bed_sd    the bed's steadiness: SD over 0.5 s windows of that 25th
            percentile, dB

`distance` compares two measurements with each measure's own scale (by
default the spread of that measure over real recordings of the class).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter

BANDS = ((0.0, 500.0), (500.0, 2000.0), (2000.0, 6000.0), (6000.0, 1e9))
MOD_OCT = ((2.0, 4.0), (4.0, 8.0), (8.0, 16.0), (16.0, 32.0), (32.0, 50.0))
SHORT = 0.0025  # s, the frames of the onsets, the tail and the event share
LONG = 0.005  # s, the frames of the modulation and the bed
ONSET_DB = 8.0
GROUPS = ("rate", "spread", "crest", "tail", "mod", "share", "bed", "bed_sd")
# a fallback scale per measure (its unit: one step a listener notices), where no spread over real
# recordings is given
SCALE = {"rate": 0.5, "spread": 0.3, "crest": 2.0, "tail": 2.0, "mod": 1.0, "share": 0.05, "bed": 2.0, "bed_sd": 0.5}


def _frames(x: np.ndarray, hop: int) -> np.ndarray:
    n = len(x) // hop
    return (x[: n * hop] ** 2).reshape(n, hop).mean(axis=1) + 1e-14


def _bands(x: np.ndarray, sr: int) -> list[np.ndarray]:
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1.0 / sr)
    return [np.fft.irfft(np.where((f >= lo) & (f < hi), X, 0.0), len(x)) for lo, hi in BANDS]


def _runmed(p: np.ndarray, w: int) -> np.ndarray:
    return median_filter(p, size=w | 1, mode="reflect")


def onsets(x: np.ndarray, sr: int) -> np.ndarray:
    """Onset times (s) of the events in `x`."""
    hop = max(1, int(SHORT * sr))
    p = _frames(np.diff(x, prepend=x[:1]), hop)
    r = 10.0 * np.log10(p / _runmed(p, int(0.25 / SHORT)))
    pk = np.zeros(len(p), dtype=bool)
    if len(p) > 6:
        w = np.lib.stride_tricks.sliding_window_view(np.pad(r, 3, mode="edge"), 7)
        pk = (r >= ONSET_DB) & (r >= w.max(axis=1))
    i = np.nonzero(pk)[0]
    keep, last = [], -10
    for k in i:  # (two frames of one event at the same level: the first)
        if k - last >= 3:
            keep.append(k)
            last = k
    return (np.asarray(keep, dtype=float) + 0.5) * hop / sr


def _moddepth(L: np.ndarray, fr: float) -> np.ndarray:
    S = np.fft.rfft(L - L.mean())
    f = np.fft.rfftfreq(len(L), 1.0 / fr)
    return np.array([float(np.fft.irfft(np.where((f >= lo) & (f < hi), S, 0.0), len(L)).std()) for lo, hi in MOD_OCT])


def _share(p: np.ndarray) -> float:
    m = _runmed(p, int(0.25 / SHORT))
    ev = p > 2.0 * m
    return float(np.sum((p - m)[ev]) / max(float(np.sum(p)), 1e-30))


def measure(x: np.ndarray, sr: int) -> dict:
    """Every measure of the module's docstring for the (mono) signal `x`."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    x = x / max(float(np.sqrt(np.mean(x**2))), 1e-12)
    dur = len(x) / sr
    t = onsets(x, sr)
    nw = max(1, int(dur / 0.5))
    cnt = np.histogram(t, bins=nw, range=(0.0, nw * 0.5))[0].astype(float)
    spread = float(cnt.std() / cnt.mean()) if cnt.mean() > 0 else 0.0
    hs, hl = max(1, int(SHORT * sr)), max(1, int(LONG * sr))
    sec = max(1, int(sr))
    crest, tail, mod, share = [], [], [], []
    for xb in _bands(x, sr):
        w = [xb[i : i + sec] for i in range(0, len(xb) - sec + 1, sec)] or [xb]
        crest.append(float(np.median([20.0 * np.log10(np.abs(c).max() / max(np.sqrt(np.mean(c**2)), 1e-12) + 1e-12)
                                      for c in w])))
        ps = _frames(xb, hs)
        Ls = 10.0 * np.log10(ps)
        tail.append(float(np.percentile(Ls, 99.0) - np.percentile(Ls, 50.0)))
        mod.append(_moddepth(10.0 * np.log10(_frames(xb, hl)), 1.0 / LONG))
        share.append(_share(ps))
    ps = _frames(x, hs)
    Ls = 10.0 * np.log10(ps)
    tail.append(float(np.percentile(Ls, 99.0) - np.percentile(Ls, 50.0)))
    share.append(_share(ps))
    pl = _frames(x, hl)
    bed = float(10.0 * np.log10(np.percentile(pl, 25.0) / pl.mean()))
    k = int(0.5 / LONG)
    b = [10.0 * np.log10(np.percentile(pl[i : i + k], 25.0) / pl.mean()) for i in range(0, len(pl) - k + 1, k)]
    return {"rate": float(len(t) / max(dur, 1e-9)), "spread": spread, "crest": crest, "tail": tail,
            "mod": np.asarray(mod).tolist(), "share": share, "bed": bed,
            "bed_sd": float(np.std(b)) if len(b) > 1 else 0.0}


def average(ms: list[dict]) -> dict:
    """Mean of several measurements (renders with different seeds)."""
    return {k: (np.mean([np.asarray(m[k], dtype=float) for m in ms], axis=0).tolist()
                if isinstance(ms[0][k], list) else float(np.mean([m[k] for m in ms]))) for k in ms[0]}


def _val(m: dict, k: str) -> np.ndarray:
    v = np.atleast_1d(np.asarray(m[k], dtype=float)).ravel()
    return np.log2(np.maximum(v, 0.25)) if k == "rate" else v  # (a rate compares as a ratio: 0.25 /s is none)


def spread_of(real: list[dict]) -> dict:
    """The scale of every measure from measurements of real recordings of a
    class: half their interquartile range (at least a sixth of the fallback
    scale), element by element."""
    out = {}
    for k in GROUPS:
        V = np.array([_val(m, k) for m in real])
        iqr = np.percentile(V, 75.0, axis=0) - np.percentile(V, 25.0, axis=0)
        fb = SCALE[k] if k != "rate" else 1.0
        out[k] = np.maximum(0.5 * iqr, fb / 6.0).tolist()
    return out


def distance(t: dict, g: dict, scale: dict | None = None) -> dict:
    """How far measurement `g` (a render) is from `t` (a recording), per
    measure in units of its scale (`scale` from `spread_of`, or `SCALE`),
    and `total`, the mean over the measures."""
    out = {}
    for k in GROUPS:
        s = np.asarray(scale[k], dtype=float) if scale is not None else (1.0 if k == "rate" else SCALE[k])
        out[k] = float(np.mean(np.abs(_val(t, k) - _val(g, k)) / s))
    out["total"] = float(np.mean([out[k] for k in GROUPS]))
    return out
