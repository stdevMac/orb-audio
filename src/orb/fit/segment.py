"""Loading and segmentation: where the events of a recording are."""

from __future__ import annotations

from math import gcd

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from ..render.engines import core
from . import SR


def load(path: str, sr: int = SR, mono: bool = True) -> np.ndarray:
    """A recording as float64 at `sr`; mono (channel mean) unless `mono=False`
    (then `(n, channels)`)."""
    import soundfile as sf

    x, fs = sf.read(path, dtype="float64", always_2d=True)
    if fs != sr:
        g = gcd(int(fs), int(sr))
        x = resample_poly(x, sr // g, fs // g, axis=0)
    return x.mean(axis=1) if mono else x


SUBSONIC_HZ = 20.0  # where the renderer's lowest band ends: nothing under it can be rendered


def subsonic(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """`x` without what lies under the renderer's lowest band (DC, handling
    rumble, wind on the microphone): a 2nd-order Butterworth high-pass at
    SUBSONIC_HZ run forward and back (no phase shift: an onset stays where it
    is; -0.2 dB at 50 Hz). Left in, it leaks into the lowest band of the
    50 ms frames the background is estimated from, and that background then
    hides the low modes of the event."""
    x = np.asarray(x, dtype=float)
    if len(x) <= 64:
        return x
    return sosfiltfilt(butter(2, SUBSONIC_HZ, btype="highpass", fs=sr, output="sos"), x)


def envelope_db(x: np.ndarray, sr: int, hop: float = 0.001, win: float = 0.003, hp: float = 60.0):
    """Short-time RMS level (dB) every `hop` s, of the signal above `hp` Hz."""
    y = sosfiltfilt(butter(2, hp, btype="highpass", fs=sr, output="sos"), x) if len(x) > 64 else x
    h, w = max(1, int(hop * sr)), max(2, int(win * sr))
    c = np.concatenate([[0.0], np.cumsum(y * y)])
    idx = np.arange(0, max(len(y) - w, 1), h)
    return 10.0 * np.log10((c[np.minimum(idx + w, len(y))] - c[idx]) / w + 1e-14), h


def onsets(x: np.ndarray, sr: int, rise_db: float = 12.0, top_db: float = 36.0, over_floor: float = 18.0,
           min_gap: float = 0.06) -> list[int]:
    """Sample indices of the event onsets: the level rises `rise_db` within
    8 ms, to within `top_db` of the loudest event and `over_floor` over the
    recording's floor (10th percentile); onsets closer than `min_gap` s are
    one event. Each is then moved to the sample where the hit actually starts
    (the last point under 3 % of the local peak)."""
    e, h = envelope_db(x, sr)
    if len(e) < 16:
        return []
    floor = float(np.percentile(e, 10))
    lag = 8
    rise = e[lag:] - e[:-lag]
    cand = np.nonzero((rise > rise_db) & (e[lag:] > max(floor + over_floor, e.max() - top_db)))[0] + lag
    out: list[int] = []
    last = -10**9
    a = np.abs(x)
    k = max(2, int(0.00025 * sr))
    for c in cand:
        if (c - last) * h < min_gap * sr:
            last = c
            continue
        last = c
        lo, hi = max(0, (c - 2 * lag) * h), min(len(x), (c + 6) * h)
        seg = np.convolve(a[lo:hi], np.ones(k) / k, mode="same")
        pk = int(np.argmax(seg))
        below = np.nonzero(seg[:pk] < 0.03 * seg[pk])[0]
        out.append(lo + (int(below[-1]) if len(below) else 0))
    return out


def events(x: np.ndarray, sr: int, max_len: float = 4.0, min_len: float = 0.03, guard: float = 0.004,
           **kw) -> list[tuple[int, int]]:
    """(start, end) of every event: from its onset to where the level is back
    at the floor (within 4 dB, for 30 ms), the next onset, or `max_len` s."""
    on = onsets(x, sr, **kw)
    e, h = envelope_db(x, sr, win=0.01)
    floor = float(np.percentile(e, 10)) + 4.0
    out = []
    for i, s in enumerate(on):
        stop = min(len(x), s + int(max_len * sr), on[i + 1] - int(guard * sr) if i + 1 < len(on) else len(x))
        f0 = s // h + 10
        if stop // h - f0 < 30:  # an onset in the last frames of the file: no room for an event
            continue
        quiet = np.nonzero(np.convolve((e[f0 : stop // h] < floor).astype(float), np.ones(30), mode="valid") >= 30)[0]
        if len(quiet):
            stop = min(stop, (f0 + int(quiet[0]) + 30) * h)
        if stop - s >= min_len * sr:
            out.append((int(s), int(stop)))
    return out


def noise_floor(x: np.ndarray, sr: int, bands: int = core.N_BANDS, frame: float = 0.05) -> np.ndarray:
    """Band powers of the recording's background: the median over its
    quietest fifth of 50 ms frames."""
    k = int(frame * sr)
    nf = len(x) // k
    if nf < 3:
        return np.zeros(bands)
    p = np.array([core.band_power(x[i * k : (i + 1) * k], sr, bands) for i in range(nf)])
    tot = p.sum(axis=1)
    q = np.argsort(tot)[: max(1, nf // 5)]
    return np.median(p[q], axis=0)


def kind(x: np.ndarray, sr: int) -> str:
    """"event" for isolated hits, "texture" for sustained or dense material:
    a texture spends most of its time well above its floor, or has more than
    6 onsets a second."""
    e, h = envelope_db(x, sr, win=0.02)
    on = onsets(x, sr)
    dur = len(x) / sr
    if len(on) / max(dur, 1e-3) > 6.0 or not on:
        return "texture"
    active = float(np.mean(e > np.percentile(e, 95) - 20.0))
    return "texture" if active > 0.5 else "event"
