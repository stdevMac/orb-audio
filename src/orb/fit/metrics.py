"""Distances between a recording and a resynthesis.

Paired (same event, onsets aligned): `logmel_distance`, `decay_error`,
`rise_error`. Unpaired (two sounds of the same kind): `features` /
`feature_distance`, which only use statistics that do not depend on the
noise realisation, and `modspec_distance`.
"""

from __future__ import annotations

import numpy as np

from ..render.engines import core

GROUPS = 8  # ERB bands are pooled in groups of 5 for the decay / modulation measures


def _mel_fb(sr: int, nfft: int, mels: int = 64, fmin: float = 40.0, fmax: float = 20000.0) -> np.ndarray:
    def mel(f):
        return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=float) / 700.0)

    pts = 700.0 * (10 ** (np.linspace(mel(fmin), mel(min(fmax, 0.49 * sr)), mels + 2) / 2595.0) - 1.0)
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    fb = np.zeros((mels, len(f)))
    for i in range(mels):
        lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.clip(np.minimum((f - lo) / (c - lo), (hi - f) / (hi - c)), 0.0, None)
    return fb


def logmel(x: np.ndarray, sr: int, nfft: int = 2048, hop: int = 480, mels: int = 64) -> np.ndarray:
    """Mel power spectrogram in dB, frames x mels (Hann, hop 10 ms)."""
    x = np.r_[np.zeros(nfft // 2), x, np.zeros(nfft)]
    nf = 1 + (len(x) - nfft) // hop
    idx = np.arange(nfft)[None, :] + hop * np.arange(nf)[:, None]
    S = np.abs(np.fft.rfft(x[idx] * np.hanning(nfft), axis=1)) ** 2
    return 10.0 * np.log10(S @ _mel_fb(sr, nfft, mels).T + 1e-12)


def noise_logmel(x: np.ndarray, sr: int, margin_db: float = 6.0) -> np.ndarray:
    """Per-mel level (dB) of a recording's background plus `margin_db`: the
    median of its quietest fifth of frames. The `floor` of `logmel_distance`
    when an event is compared with a resynthesis that has no background."""
    L = logmel(x, sr)
    q = np.argsort(L.max(axis=1))[: max(1, len(L) // 5)]
    return np.median(L[q], axis=0) + margin_db


def logmel_distance(x: np.ndarray, y: np.ndarray, sr: int, range_db: float = 60.0,
                    floor: np.ndarray | None = None) -> float:
    """Mean absolute difference (dB) of the two log-mel spectrograms, over the
    cells where either is within `range_db` of the louder one's peak (and
    above `floor`, the recording's background per mel band, if given). Both
    are smoothed over 3 frames x 3 bands so that two realisations of the same
    noise do not count as different sounds."""
    n = max(len(x), len(y))
    A = logmel(np.r_[x, np.zeros(n - len(x))], sr)
    B = logmel(np.r_[y, np.zeros(n - len(y))], sr)

    def smooth(L):
        P = 10 ** (L / 10)
        P = (np.roll(P, 1, 0) + P + np.roll(P, -1, 0)) / 3
        P = (np.roll(P, 1, 1) + P + np.roll(P, -1, 1)) / 3
        return 10 * np.log10(P + 1e-12)

    A, B = smooth(A), smooth(B)
    top = max(A.max(), B.max())
    lo = np.full(A.shape[1], top - range_db)
    if floor is not None:
        lo = np.maximum(lo, np.asarray(floor, dtype=float))
    A, B = np.maximum(A, lo[None, :]), np.maximum(B, lo[None, :])
    mask = (A > lo[None, :]) | (B > lo[None, :])
    return float(np.mean(np.abs(A - B)[mask])) if mask.any() else 0.0


def band_decay(x: np.ndarray, sr: int, groups: int = GROUPS) -> np.ndarray:
    """Decay time (s, T60 extrapolated from the -5 .. -25 dB span of the
    backward-integrated energy) of each group of ERB bands; nan where the
    band never gets 30 dB above its end."""
    bk = core.Bank(core.fast_len(len(x)), sr)
    X = bk.spectrum(x)
    per = bk.bands // groups
    out = np.full(groups, np.nan)
    for g in range(groups):
        dt = 0.002
        m = int(len(x) / sr / dt)
        e = np.zeros(m)
        for b in range(g * per, (g + 1) * per):
            z = np.abs(bk.analyze(X, b)) ** 2
            tb = bk.times(b)
            e += np.interp(np.arange(m) * dt, tb, z)
        edc = np.cumsum(e[::-1])[::-1]
        if edc[0] <= 0:
            continue
        d = 10 * np.log10(edc / edc[0] + 1e-30)
        i5, i25 = int(np.argmax(d < -5.0)), int(np.argmax(d < -25.0))
        if i25 > i5 > 0 or (i25 > i5 and d[0] >= -5):
            out[g] = 60.0 * (i25 - i5) * dt / 20.0
    return out


def decay_error(x: np.ndarray, y: np.ndarray, sr: int) -> float:
    """Median |log2| ratio of the band decay times (octaves; 0.14 = 10 %),
    over the bands that carry energy in the reference."""
    a, b = band_decay(x, sr), band_decay(y, sr)
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.median(np.abs(np.log2(b[ok] / a[ok])))) if ok.any() else float("nan")


def rise_time(x: np.ndarray, sr: int) -> float:
    """10-90 % rise (s) of the envelope (0.5 ms smoothing) to its maximum."""
    k = max(2, int(0.0005 * sr))
    e = np.convolve(np.abs(x), np.ones(k) / k, mode="same")
    pk = int(np.argmax(e))
    if e[pk] <= 0:
        return 0.0
    a = np.nonzero(e[: pk + 1] >= 0.1 * e[pk])[0]
    b = np.nonzero(e[: pk + 1] >= 0.9 * e[pk])[0]
    return (int(b[0]) - int(a[0])) / sr


def rise_error(x: np.ndarray, y: np.ndarray, sr: int) -> float:
    """Difference of the rise times, ms."""
    return 1000.0 * abs(rise_time(x, sr) - rise_time(y, sr))


def modspec(x: np.ndarray, sr: int, groups: int = GROUPS) -> np.ndarray:
    """Modulation spectrum: for each group of ERB bands, the variance of the
    normalised envelope in octave bands of modulation frequency (dB),
    groups x N_MOD."""
    bk = core.Bank(core.fast_len(len(x)), sr)
    X = bk.spectrum(x)
    per = bk.bands // groups
    fm = core.mod_centers()
    rate = 1024.0
    m = int(len(x) / sr * rate)
    out = np.full((groups, len(fm)), -60.0)
    for g in range(groups):
        e = np.zeros(m)
        for b in range(g * per, (g + 1) * per):
            e += np.interp(np.arange(m) / rate, bk.times(b), np.abs(bk.analyze(X, b)) ** 2)
        if e.mean() <= 0:
            continue
        a = np.sqrt(e)
        a = a / a.mean() - 1.0
        S = np.abs(np.fft.rfft(a * np.hanning(m))) ** 2 / (m * m * 0.375) * 2.0
        f = np.fft.rfftfreq(m, 1.0 / rate)
        for j, c in enumerate(fm):
            sel = (f >= c / np.sqrt(2)) & (f < c * np.sqrt(2))
            if sel.any():
                out[g, j] = 10 * np.log10(S[sel].sum() + 1e-6)
    return out


def modspec_distance(x: np.ndarray, y: np.ndarray, sr: int) -> float:
    """Mean absolute difference (dB) of the modulation spectra."""
    n = min(len(x), len(y))
    return float(np.mean(np.abs(modspec(x[:n], sr) - modspec(y[:n], sr))))


def features(x: np.ndarray, sr: int) -> np.ndarray:
    """What a sound is, independent of level and of its noise realisation:
    the long-term ERB spectrum (dB re total, floored at -50), log band decay
    times, log rise time and the modulation spectrum. Scaled so that one unit
    is roughly one just-clear difference in each (3 dB, a third of an octave
    of decay, a factor 2 of rise, 4 dB of modulation)."""
    x = np.asarray(x, dtype=float)
    p = core.band_power(x, sr)
    spec = np.maximum(10 * np.log10(p / max(p.sum(), 1e-20) + 1e-12), -50.0) / 3.0
    d = band_decay(x, sr)
    d = np.where(np.isfinite(d), np.log2(np.maximum(d, 1e-3)), np.log2(0.05)) / 0.33
    r = np.log2(max(rise_time(x, sr), 1e-4) / 1e-3)
    ms = np.maximum(modspec(x, sr), -40.0).ravel() / 4.0
    return np.concatenate([spec / np.sqrt(len(spec)), d / np.sqrt(len(d)), [r], ms / np.sqrt(len(ms))])


def feature_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def set_spread(A: list[np.ndarray], B: list[np.ndarray] | None = None) -> tuple[float, float, float]:
    """Pairwise feature distances between the sounds of A (or from A to B):
    (10th percentile, median, 90th percentile)."""
    d = []
    if B is None:
        d = [feature_distance(A[i], A[j]) for i in range(len(A)) for j in range(i + 1, len(A))]
    else:
        d = [feature_distance(a, b) for a in A for b in B]
    if not d:
        return float("nan"), float("nan"), float("nan")
    return tuple(float(v) for v in np.percentile(d, [10, 50, 90]))


def spectrum_distance(x: np.ndarray, y: np.ndarray, sr: int) -> float:
    """Mean absolute difference (dB) of the long-term mel spectra (levels
    kept, 60 dB range): the unpaired counterpart of `logmel_distance` for
    sustained sounds."""
    A = 10 * np.log10(np.mean(10 ** (logmel(x, sr) / 10), axis=0) + 1e-12)
    B = 10 * np.log10(np.mean(10 ** (logmel(y, sr) / 10), axis=0) + 1e-12)
    top = max(A.max(), B.max())
    A, B = np.maximum(A, top - 60.0), np.maximum(B, top - 60.0)
    return float(np.mean(np.abs(A - B)))


def texture_features(x: np.ndarray, sr: int) -> np.ndarray:
    """`features` for a sustained sound: spectrum and modulation spectrum only."""
    x = np.asarray(x, dtype=float)
    p = core.band_power(x, sr)
    spec = np.maximum(10 * np.log10(p / max(p.sum(), 1e-20) + 1e-12), -50.0) / 3.0
    ms = np.maximum(modspec(x, sr), -40.0).ravel() / 4.0
    return np.concatenate([spec / np.sqrt(len(spec)), ms / np.sqrt(len(ms))])
