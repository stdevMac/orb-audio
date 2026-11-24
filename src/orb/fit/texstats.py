"""The statistics of a sustained sound, measured the same way on a recording
and on a render (the fit iterates the preset until the two agree, and the
proof compares them on audio the fit never saw).

Per ERB band, from the band's power envelope on a 512 Hz grid, in dB re its
own mean (floored at -40):

  lv    mean power, dB
  q     quantiles of the level at `core.Q_PROBS` (the envelope marginal:
        its spread, skew and tails in eight numbers)
  ms    variance of the level in octave bands of modulation rate,
        0.0625 .. 128 Hz (nan where the sound is too short to tell)
  cs    correlation of the level between bands below 4 Hz
  cf    the same from 4 to 64 Hz
  asym  per group of five bands: skewness of the level's 8 ms differences
        (onsets faster than decays give a positive value)
"""

from __future__ import annotations

import numpy as np

from ..render.engines import core

FS = 512.0  # the common envelope grid, Hz
FLOOR = 1e-4  # of the band's mean power
GROUPS = 8


def envelopes(x: np.ndarray, sr: int, bands: int = core.N_BANDS, fs: float = FS) -> np.ndarray:
    """Band power over time on a grid of `fs` Hz: bands x frames."""
    n = len(x)
    bk = core.Bank(core.fast_len(n), sr, bands)
    X = bk.spectrum(x)
    T = int(n / sr * fs)
    tg = (np.arange(T) + 0.5) / fs
    E = np.zeros((bands, T))
    for b in range(bands):
        if bk.k1[b] <= bk.k0[b]:
            continue
        p = 0.5 * np.abs(bk.analyze(X, b)) ** 2
        k = max(1, int(round(bk.rate(b) / fs)))
        if k > 1:
            p = np.convolve(p, np.ones(k) / k, mode="same")
        E[b] = np.interp(tg, bk.times(b), p)
    return E


def band_lv(x: np.ndarray, sr: int, bands: int = core.N_BANDS) -> np.ndarray:
    """Mean power per ERB band, dB: the `lv` of `measure` without the rest."""
    bk = core.Bank(core.fast_len(len(x)), sr, bands)
    X = bk.spectrum(x)
    out = np.full(bands, -300.0)
    for b in range(bands):
        if bk.k1[b] > bk.k0[b]:
            out[b] = 10.0 * np.log10(float(np.mean(0.5 * np.abs(bk.analyze(X, b)) ** 2)) + 1e-30)
    return out


def _octave_power(S: np.ndarray, f: np.ndarray, fm: np.ndarray, f_min: float) -> np.ndarray:
    out = np.full((S.shape[0], len(fm)), np.nan)
    for j, c in enumerate(fm):
        sel = (f >= c / np.sqrt(2.0)) & (f < c * np.sqrt(2.0))
        if sel.any() and c >= f_min:
            out[:, j] = S[:, sel].sum(axis=1)
    return out


def _corr(A: np.ndarray) -> np.ndarray:
    A = A - A.mean(axis=1, keepdims=True)
    sd = A.std(axis=1)
    Z = A / np.where(sd > 0, sd, 1.0)[:, None]
    C = (Z @ Z.T) / max(A.shape[1], 1)
    dead = sd <= 0
    C[dead, :] = 0.0
    C[:, dead] = 0.0
    return C


def measure(x: np.ndarray, sr: int, bands: int = core.N_BANDS) -> dict:
    """Every statistic of the module's docstring, plus `live` (bands within
    80 dB of the loudest), `crest` (peak / RMS) and `rms`."""
    x = np.asarray(x, dtype=float)
    E = envelopes(x, sr, bands)
    T = E.shape[1]
    mean = E.mean(axis=1)
    lv = 10.0 * np.log10(mean + 1e-30)
    live = mean > mean.max() * 1e-8
    L = 10.0 * np.log10(E / np.maximum(mean, 1e-30)[:, None] + FLOOR)
    L[~live] = 0.0
    q = np.quantile(L, core.Q_PROBS, axis=1).T
    Lc = L - L.mean(axis=1, keepdims=True)
    w = np.hanning(T)
    F = np.fft.rfft(Lc * w, axis=1)
    f = np.fft.rfftfreq(T, 1.0 / FS)
    S = 2.0 * np.abs(F) ** 2 / (float(np.sum(w * w)) * T)
    dur = T / FS
    ms = _octave_power(S, f, core.tex_mod_centers(), 1.5 / dur)
    F0 = np.fft.rfft(Lc, axis=1)
    slow = np.fft.irfft(np.where((f < core.MOD_SPLIT)[None, :], F0, 0.0), T, axis=1)
    fast = np.fft.irfft(np.where(((f >= core.MOD_SPLIT) & (f < 64.0))[None, :], F0, 0.0), T, axis=1)
    per = bands // GROUPS
    asym = np.zeros(GROUPS)
    for g in range(GROUPS):
        eg = E[g * per : (g + 1) * per].sum(axis=0)
        if eg.mean() <= 0:
            continue
        lg = 10.0 * np.log10(eg / eg.mean() + FLOOR)
        d = lg[4:] - lg[:-4]
        sd = float(d.std())
        asym[g] = float(np.mean((d - d.mean()) ** 3)) / sd**3 if sd > 0 else 0.0
    rms = float(np.sqrt(np.mean(x * x)))
    return {"lv": lv, "live": live, "q": q, "ms": ms, "cs": _corr(slow), "cf": _corr(fast), "asym": asym,
            "crest": float(np.abs(x).max() / max(rms, 1e-12)), "rms": rms, "dur": dur}


def average(stats: list[dict]) -> dict:
    """Mean of several measurements (of renders with different seeds)."""
    out = dict(stats[0])
    for k in ("lv", "q", "cs", "cf", "asym"):
        out[k] = np.mean([s[k] for s in stats], axis=0)
    with np.errstate(all="ignore"):
        out["ms"] = np.nanmean([s["ms"] for s in stats], axis=0)
    out["crest"] = float(np.mean([s["crest"] for s in stats]))
    return out


def mod_db(T: dict, G: dict) -> np.ndarray:
    """Target over render modulation power, dB; 0 where either has none."""
    with np.errstate(all="ignore"):
        d = 10.0 * np.log10(np.maximum(T["ms"], 1e-3) / np.maximum(G["ms"], 1e-3))
    return np.where(np.isfinite(d), d, 0.0)


def distance(T: dict, G: dict) -> dict:
    """How far a render's statistics are from the target's: mean absolute
    differences, in dB for `spectrum`, `quant`, `mod` and `slow` (the
    modulation bands below 0.7 Hz), in correlation for `corr`, in skewness
    for `asym`; `total` weighs them into one number (dB-like)."""
    live = T["live"]
    if not live.any():
        return {"spectrum": 0.0, "quant": 0.0, "mod": 0.0, "slow": 0.0, "corr": 0.0, "asym": 0.0, "total": 0.0}
    top = T["lv"].max()
    lt, lg = np.maximum(T["lv"], top - 60.0), np.maximum(G["lv"], top - 60.0)
    spectrum = float(np.mean(np.abs(lt - lg)[live]))
    quant = float(np.mean(np.abs(T["q"] - G["q"])[live]))
    ok = np.isfinite(T["ms"]) & np.isfinite(G["ms"]) & live[:, None]
    d = np.abs(mod_db(T, G))
    fm = core.tex_mod_centers()
    mod = float(np.mean(d[ok])) if ok.any() else 0.0
    oks = ok & (fm < 0.7)[None, :]
    slow = float(np.mean(d[oks])) if oks.any() else 0.0
    pair = np.outer(live, live) & ~np.eye(len(live), dtype=bool)
    corr = float(0.5 * (np.mean(np.abs(T["cs"] - G["cs"])[pair]) + np.mean(np.abs(T["cf"] - G["cf"])[pair]))) \
        if pair.any() else 0.0
    asym = float(np.mean(np.abs(T["asym"] - G["asym"])))
    total = spectrum + quant + 0.5 * mod + 10.0 * corr + 2.0 * asym
    return {"spectrum": spectrum, "quant": quant, "mod": mod, "slow": slow, "corr": corr, "asym": asym,
            "total": total}


def pool(a: np.ndarray, groups: int) -> np.ndarray:
    """Rows of `a` averaged in `groups` equal groups of bands."""
    a = np.asarray(a, dtype=float)
    per = a.shape[0] // groups
    with np.errstate(all="ignore"):
        return np.nanmean(a[: groups * per].reshape(groups, per, *a.shape[1:]), axis=1)


def loadings(C: np.ndarray, live: np.ndarray, rank: int = 2) -> np.ndarray:
    """The `rank` strongest shared modulators of a correlation matrix as
    loadings per band (row norm at most 0.98, mostly positive)."""
    out = np.zeros((len(C), rank))
    idx = np.nonzero(live)[0]
    if len(idx) < 3:
        return out
    Cl = C[np.ix_(idx, idx)].copy()
    np.fill_diagonal(Cl, 0.0)  # the diagonal says nothing about what is shared
    # iterate the communalities (principal-axis factoring), so that the off-diagonal is what is reproduced
    h = np.clip(np.abs(Cl).max(axis=1), 0.0, 0.98)
    L = np.zeros((len(idx), rank))
    for _ in range(12):
        M = Cl + np.diag(h)
        val, vec = np.linalg.eigh(M)
        L = vec[:, ::-1][:, :rank] * np.sqrt(np.maximum(val[::-1][:rank], 0.0))[None, :]
        h = np.clip(np.sum(L * L, axis=1), 0.0, 0.96)
    for k in range(rank):
        if L[:, k].sum() < 0:
            L[:, k] = -L[:, k]
    nrm = np.linalg.norm(L, axis=1)
    out[idx] = L / np.maximum(nrm / 0.98, 1.0)[:, None]
    return out
