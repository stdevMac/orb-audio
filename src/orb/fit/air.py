"""Fitting the air engine (`orb.render.engines.air`) from recordings.

Everything is analysis by synthesis: a statistic is measured on the
recording, the engine renders a candidate, the same code measures the
render, and the parameter is moved by the difference until the two agree.
So the noise that Gaussian band noise already has (a band's level wobbles by
itself, the more the narrower the band) is never imposed a second time: a
steady hiss ends with no modulation process at all.

bed     `measure_bed`: band levels; the common level process C(t) (mean of
        the bands' dB envelopes at 100 Hz), each band's coupling to it (slope
        below 2 Hz), the residual of eight groups of bands; the variances of
        C and of the residuals in octaves of modulation rate. `fit_bed`
        iterates the engine's `lv`, `k`, `vc`, `vr` on them. `detect_tones`
        finds whistles (narrow, persistent peaks over the 1/3-octave median).
whoosh  `whoosh_events`: the events of a clip (peaks 15 dB over its floor),
        each one's rise and fall times at -10 / -20 dB, its centroid at the
        peak and at the -10 dB points, its spectrum around the centroid, its
        tone; `fit_whoosh` corrects each row by rendering it.
burst   `burst_events`: attack, hold, release, spectrum of the hold, how much
        brighter the onset is and how fast that settles, the hold's drift.
"""

from __future__ import annotations

import warnings

import numpy as np

from ..render.engines import air as ea
from ..render.engines import core
from . import texstats

SR = 48000
ENV_FS = 100.0  # Hz, the bed's level envelopes
EV_FS = 200.0  # Hz, an event's envelopes
FLOOR = 1e-4  # -40 dB under a band's mean
LFC = np.log2(core.band_centers() / 1000.0)
NB = core.N_BANDS
PER = NB // ea.GROUPS


# -- shared measurements -------------------------------------------------------------------


def octvar(sig: np.ndarray, fs: float) -> np.ndarray:
    """Variance of each row of `sig` in the modulation octaves of the engine
    (`air.FM`), from a Hann-windowed periodogram; nan for an octave the
    signal is too short to show (its centre under 1.5 / duration)."""
    s = np.atleast_2d(np.asarray(sig, dtype=float))
    T = s.shape[1]
    s = s - s.mean(axis=1, keepdims=True)
    w = np.hanning(T)
    F = np.fft.rfft(s * w, axis=1)
    f = np.fft.rfftfreq(T, 1.0 / fs)
    S = 2.0 * np.abs(F) ** 2 / (float(np.sum(w * w)) * T)
    out = np.full((s.shape[0], ea.NMOD), np.nan)
    dur = T / fs
    for j, c in enumerate(ea.FM):
        sel = (f >= c / np.sqrt(2.0)) & (f < c * np.sqrt(2.0))
        if sel.any() and c >= 1.5 / dur and c * np.sqrt(2.0) < 0.5 * fs:
            out[:, j] = S[:, sel].sum(axis=1)
    return out


def _lowpass(a: np.ndarray, fs: float, fc: float) -> np.ndarray:
    a = np.atleast_2d(a)
    F = np.fft.rfft(a - a.mean(axis=1, keepdims=True), axis=1)
    f = np.fft.rfftfreq(a.shape[1], 1.0 / fs)
    return np.fft.irfft(np.where(f[None, :] < fc, F, 0.0), a.shape[1], axis=1)


def centroid(E: np.ndarray) -> np.ndarray:
    """log2(centroid / 1 kHz) of band powers over time (bands x frames), the
    power-weighted mean of the bands' log frequency."""
    s = E.sum(axis=0)
    return (LFC[:, None] * E).sum(axis=0) / np.maximum(s, 1e-30)


def norm_lv(lv: np.ndarray, live: np.ndarray, rms: float = core.REF_RMS) -> np.ndarray:
    """Band levels shifted so that the live bands add up to `rms` ** 2."""
    out = np.where(live, lv, -200.0)
    return out - 10.0 * np.log10(float(np.sum(10.0 ** (out[live] / 10.0)))) + 20.0 * np.log10(rms)


# -- bed -------------------------------------------------------------------------------------


def measure_bed(x: np.ndarray, sr: int = SR) -> dict:
    """The bed statistics of the module docstring."""
    E = texstats.envelopes(np.asarray(x, dtype=float), sr, fs=ENV_FS)
    mean = E.mean(axis=1)
    lv = 10.0 * np.log10(mean + 1e-30)
    live = lv > lv.max() - 60.0
    L = 10.0 * np.log10(E / np.maximum(mean, 1e-30)[:, None] + FLOOR)
    L[~live] = 0.0
    C = L[live].mean(axis=0)
    Cs = _lowpass(C, ENV_FS, 2.0)[0]
    Ls = _lowpass(L, ENV_FS, 2.0)
    vcs = float(np.mean(Cs * Cs))
    k = np.where(live, (Ls @ Cs) / max(len(Cs), 1) / vcs, 0.0) if vcs > 1e-6 else live.astype(float)
    R = np.zeros((ea.GROUPS, L.shape[1]))
    for g in range(ea.GROUPS):
        sl = slice(g * PER, (g + 1) * PER)
        lg = live[sl]
        if lg.any():
            R[g] = L[sl][lg].mean(axis=0) - k[sl][lg].mean() * C
    return {"lv": lv, "live": live, "k": k, "VC": octvar(C, ENV_FS)[0], "VR": octvar(R, ENV_FS),
            "dur": L.shape[1] / ENV_FS, "rms": float(np.sqrt(np.mean(np.asarray(x, dtype=float) ** 2)))}


def buffet_index(m: dict) -> float:
    """dB of fast (4-32 Hz) residual level variance in the lowest group of
    bands (under ~200 Hz: wind on the microphone) over the 1-4 kHz groups."""
    fast = (ea.FM >= 4.0) & (ea.FM <= 32.0)
    lo = np.nansum(m["VR"][0, fast])
    hi = np.nanmean([np.nansum(m["VR"][g, fast]) for g in (4, 5)])
    return float(10.0 * np.log10(max(lo, 1e-6) / max(hi, 1e-6)))


def _fill(v: np.ndarray) -> np.ndarray:
    """Unmeasured (nan) slow octaves take the lowest measured one's value."""
    v = np.array(v, dtype=float)
    ok = np.isfinite(v)
    if not ok.any():
        return np.zeros_like(v)
    first = int(np.argmax(ok))
    v[:first] = v[first]
    v[~np.isfinite(v)] = 0.0
    return v


def detect_tones(x: np.ndarray, sr: int = SR, top: int = 3) -> list[list[float]]:
    """Whistles of a sustained sound: [f Hz, level dB re the whole sound,
    half-width / f, pitch wander cents, pitch-speed exponent], at most `top`.
    A tone is a peak more than 10 dB over the median of its 1/3 octave,
    150-6000 Hz, present (6 dB over the local median) in at least 30 % of
    the 170 ms frames, and not a multiple of 50 / 60 Hz under 400 Hz."""
    x = np.asarray(x, dtype=float)
    nfft, hop = 8192, 4096
    if len(x) < 2 * nfft:
        return []
    w = np.hanning(nfft)
    idx = np.arange(0, len(x) - nfft + 1, hop)
    P = np.empty((len(idx), nfft // 2 + 1))
    for i, s in enumerate(idx):
        P[i] = np.abs(np.fft.rfft(x[s : s + nfft] * w)) ** 2
    S = P.mean(axis=0)
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    df = f[1]
    D = 10.0 * np.log10(S + 1e-30)
    Df = 10.0 * np.log10(P + 1e-30)
    k0, k1 = int(150.0 / df), int(6000.0 / df)
    med = np.full(len(f), np.nan)
    for kk in range(k0, k1 + 1):
        a, b = int(kk / 2 ** (1 / 6)), int(np.ceil(kk * 2 ** (1 / 6))) + 1
        med[kk] = np.median(D[a:b])
    exc = D - med
    cand = [kk for kk in range(k0 + 1, k1) if exc[kk] > 10.0 and D[kk] >= D[kk - 1] and D[kk] >= D[kk + 1]]
    out = []
    total = float(S.sum())
    for kk in sorted(cand, key=lambda q: -exc[q]):
        fk = f[kk]
        if fk < 400.0 and min(abs(fk - 50.0 * round(fk / 50.0)), abs(fk - 60.0 * round(fk / 60.0))) < 3.0:
            continue
        if any(abs(np.log2(fk / t[0])) < 0.04 for t in out):
            continue
        a, b = int(kk / 2 ** (1 / 6)), int(np.ceil(kk * 2 ** (1 / 6))) + 1
        fmed = np.median(Df[:, a:b], axis=1)
        pres = float(np.mean(Df[:, kk - 1 : kk + 2].max(axis=1) - fmed > 6.0))
        if pres < 0.3:
            continue
        # half-power width and the tone's power over the median
        lo = kk
        while lo > k0 and D[lo] > D[kk] - 3.0:
            lo -= 1
        hi = kk
        while hi < k1 and D[hi] > D[kk] - 3.0:
            hi += 1
        full = (hi - lo) * df
        bw = max(0.5 * (full - 1.44 * df), 0.3) / fk
        lo10, hi10 = kk, kk
        while lo10 > k0 and D[lo10] > D[kk] - 10.0:
            lo10 -= 1
        while hi10 < k1 and D[hi10] > D[kk] - 10.0:
            hi10 += 1
        pw = float(np.sum(np.maximum(S[lo10 : hi10 + 1] - 10.0 ** (med[lo10 : hi10 + 1] / 10.0), 0.0)))
        if pw <= 0:
            continue
        # the pitch per frame where the tone is there (parabolic peak), its spread in cents
        fr = []
        span = max(2, int(0.03 * fk / df))
        for i in range(len(P)):
            a2, b2 = max(kk - span, 1), min(kk + span + 1, len(f) - 1)
            j = a2 + int(np.argmax(Df[i, a2:b2]))
            if Df[i, j] - fmed[i] < 6.0:
                continue
            y0, y1, y2 = Df[i, j - 1], Df[i, j], Df[i, j + 1]
            dd = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) if (y0 - 2 * y1 + y2) != 0 else 0.0
            fr.append(f[j] + np.clip(dd, -0.5, 0.5) * df)
        fmj = float(np.std(1200.0 * np.log2(np.array(fr) / fk))) if len(fr) > 3 else 0.0
        out.append([float(fk), float(10.0 * np.log10(pw / total)), float(bw), min(fmj, 200.0), 1.0])
        if len(out) >= top:
            break
    return out


def bed_preset(lv, k, vc, vr, tones=(), controls: str = "wind") -> dict:
    return {"kind": "bed", "controls": controls, "protos": [{"lv": np.asarray(lv), "k": np.asarray(k),
            "vc": np.asarray(vc), "vr": np.asarray(vr), "tones": [list(t) for t in tones]}], "w": [1.0],
            "spread": {}, "rms": core.REF_RMS, "width": 0.8}


def render_bed(p: dict, n: int, seed: int, sr: int = SR, **ctl) -> np.ndarray:
    """A mono render of a bed preset at the reference level (fit and proof):
    the expected power held (hold=False), so the fit sees the fitted `lv`."""
    rng = np.random.default_rng(seed)
    crng = np.random.default_rng(seed + 7919)
    ctl.setdefault("variant", 0)
    return ea.bed_layers(p, n, sr, rng, crng, channels=1, ctl=ctl, hold=False)[0]


def _err(T: dict, G: dict) -> float:
    live = T["live"]
    sp = float(np.mean(np.abs((T["lv"] - G["lv"])[live])))
    with np.errstate(all="ignore"):
        dc = np.abs(10.0 * np.log10(np.maximum(T["VC"], 1e-4) / np.maximum(G["VC"], 1e-4)))
        dr = np.abs(10.0 * np.log10(np.maximum(T["VR"], 1e-4) / np.maximum(G["VR"], 1e-4)))
    m = float(np.nanmean(dc)) + float(np.nanmean(dr))
    return sp + 0.5 * m + 5.0 * float(np.mean(np.abs((T["k"] - G["k"])[live])))


def _avg(ms: list[dict]) -> dict:
    out = dict(ms[0])
    for key in ("lv", "k"):
        out[key] = np.mean([m[key] for m in ms], axis=0)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a band no clip measured stays NaN
        for key in ("VC", "VR"):
            out[key] = np.nanmean([m[key] for m in ms], axis=0)
    return out


def _ratio(t: np.ndarray, g: np.ndarray, step: float) -> np.ndarray:
    """Per octave update factor (t / g) ** step; where t is unmeasured, the
    factor of the lowest measured octave (the slow octaves move together)."""
    with np.errstate(all="ignore"):
        r = np.clip((np.maximum(t, 1e-5) / np.maximum(g, 1e-5)) ** step, 0.1, 10.0)
    ok = np.isfinite(t) & np.isfinite(g) & np.isfinite(r)
    if not ok.any():
        return np.ones_like(r)
    j = np.arange(len(r))
    return np.interp(j, j[ok], r[ok])  # held flat beyond the measured octaves


def fit_bed(x: np.ndarray, sr: int = SR, controls: str = "wind", iters: int = 8, seeds: int = 2,
            log=None) -> tuple[dict, dict]:
    """One recording -> a one-prototype bed preset whose renders measure as
    the recording does; (preset, diagnostics)."""
    x = np.asarray(x, dtype=float)
    T = measure_bed(x, sr)
    live = T["live"]
    tones = detect_tones(x, sr)
    lv = norm_lv(T["lv"], live)
    k = T["k"].copy()
    # the floor: what the same spectrum measures with no modulation at all.
    # Only the excess over it is modulation, and only where the excess is
    # larger than the floor's own scatter (`_significant`): a steady hiss
    # gets none, and so does not wobble more than noise does.
    z = np.zeros(ea.NMOD)
    F = _avg([measure_bed(render_bed(bed_preset(lv, k, z, np.zeros((ea.GROUPS, ea.NMOD)), (), controls), len(x),
                                     500 + s, sr), sr) for s in range(max(seeds, 2))])
    sig_c = _significant(T["VC"], F["VC"], T["dur"])
    sig_r = np.stack([_significant(T["VR"][g], F["VR"][g], T["dur"]) for g in range(ea.GROUPS)])
    vc = np.where(sig_c, _fill(np.maximum(T["VC"] - F["VC"], 0.0)), 0.0)
    vr = np.where(sig_r, np.stack([_fill(np.maximum(T["VR"][g] - F["VR"][g], 0.0)) for g in range(ea.GROUPS)]), 0.0)
    if tones:  # the gust process moves the whistle's pitch already: only the rest is its own wander
        sd = np.sqrt(np.sum(vc))
        for t in tones:
            t[3] = float(np.sqrt(max(t[3] ** 2 - (1200.0 * np.log2(10.0) / 60.0 * sd) ** 2, 0.0)))
    Tn = dict(T, lv=norm_lv(T["lv"], live))
    best, hist = None, []
    for it in range(iters):
        p = bed_preset(lv, k, vc, vr, tones, controls)
        G = _avg([measure_bed(render_bed(p, len(x), 1000 * it + s, sr), sr) for s in range(seeds)])
        Gn = dict(G, lv=norm_lv(G["lv"], live))
        e = _err(Tn, Gn)
        hist.append(e)
        if log:
            log(f"    bed it {it}: err {e:.2f}")
        if best is None or e < best[0]:
            best = (e, p, Gn)
        lv = np.where(live, lv + 0.8 * (Tn["lv"] - Gn["lv"]), -200.0)
        lv = norm_lv(lv, live)
        k = np.where(live, k + 0.7 * (T["k"] - G["k"]), 0.0)
        vc = np.where(sig_c, _step(vc, T["VC"], G["VC"]), 0.0)
        vr = np.where(sig_r, np.stack([_step(vr[g], T["VR"][g], G["VR"][g]) for g in range(ea.GROUPS)]), 0.0)
    e, p, G = best
    pr = p["protos"][0]
    pr["vc"] = np.where(pr["vc"] < 1e-4, 0.0, pr["vc"])
    pr["vr"] = np.where(pr["vr"] < 1e-4, 0.0, pr["vr"])
    diag = {"err": e, "hist": hist, "buffet": buffet_index(T), "T": T, "G": G, "F": F, "tones": tones,
            "sig": (sig_c, sig_r)}
    return p, diag


def _significant(t: np.ndarray, f: np.ndarray, dur: float) -> np.ndarray:
    """Octaves whose measured variance `t` is over the noise floor `f` by more
    than three standard errors of a periodogram sum over that octave (about
    0.7 * centre * duration bins, Hann-windowed: half as many independent)
    and by at least 25 %; unmeasured slow octaves follow the lowest measured
    one."""
    t, f = np.asarray(t, dtype=float), np.asarray(f, dtype=float)
    bins = np.maximum(0.35 * ea.FM * dur, 1.0)
    thr = f * (1.0 + np.maximum(3.0 / np.sqrt(bins), 0.25)) + 0.01
    ok = np.isfinite(t) & np.isfinite(f)
    s = ok & (t > thr)
    if ok.any():
        first = int(np.argmax(ok))
        s[:first] = s[first]
    return s


def _step(v: np.ndarray, t: np.ndarray, g: np.ndarray) -> np.ndarray:
    """One update of an imposed variance: additive in variance (the render's
    measured variance is the floor's plus the imposed one), multiplicative
    where the gap is large, held where unmeasured."""
    add = v + 0.8 * (np.nan_to_num(t, nan=0.0) - np.nan_to_num(g, nan=0.0))
    mul = v * _ratio(t, g, 0.7)
    ok = np.isfinite(t) & np.isfinite(g)
    out = np.where(ok, np.where(add > 0.0, add, mul), v * _ratio(t, g, 0.7))
    return np.clip(out, 0.0, 400.0)


def bed_features(pr: dict, T: dict) -> np.ndarray:
    """What the prototypes of a family are clustered on: the spectrum's shape
    in eight groups, slow and fast common modulation, buffeting."""
    lv = np.asarray(pr["lv"], dtype=float)
    g = np.array([np.mean(np.maximum(lv[i * PER : (i + 1) * PER], lv.max() - 60.0)) for i in range(ea.GROUPS)])
    vc = np.asarray(pr["vc"], dtype=float)
    slow = 10.0 * np.log10(np.sum(vc[ea.FM < 1.0]) + 1e-3)
    fast = 10.0 * np.log10(np.sum(vc[ea.FM >= 1.0]) + 1e-3)
    return np.r_[(g - g.mean()) / 6.0, slow / 6.0, fast / 6.0, buffet_index(T) / 6.0]


def cluster(F: np.ndarray, kmax: int = 4, min_size: int = 6, seed: int = 0) -> np.ndarray:
    """k-means labels (deterministic farthest-point start), k as large as
    every cluster keeps `min_size` members, at most `kmax`."""
    n = len(F)
    best = np.zeros(n, dtype=int)
    Z = (F - F.mean(axis=0)) / np.maximum(F.std(axis=0), 1e-6)
    for kk in range(2, kmax + 1):
        c0 = [int(np.argmin(((Z - np.median(Z, axis=0)) ** 2).sum(axis=1)))]
        while len(c0) < kk:
            d = np.min([((Z - Z[c]) ** 2).sum(axis=1) for c in c0], axis=0)
            c0.append(int(np.argmax(d)))
        C = Z[c0].copy()
        for _ in range(50):
            lab = np.argmin(((Z[:, None, :] - C[None]) ** 2).sum(axis=2), axis=1)
            Cn = np.stack([Z[lab == j].mean(axis=0) if np.any(lab == j) else C[j] for j in range(kk)])
            if np.allclose(Cn, C):
                break
            C = Cn
        if np.bincount(lab, minlength=kk).min() < min_size:
            break
        best = lab
    return best


def _robust_sd(x) -> float:
    """1.4826 x the median absolute deviation (the sd of a Gaussian, not of its
    outliers); 0 under three values."""
    x = np.asarray(x, dtype=float)
    if len(x) < 3:
        return 0.0
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def assemble_bed(name: str, fits: list[tuple[dict, dict]], controls: str, kmax: int = 4) -> dict:
    """Per-clip fits -> the family preset: prototypes (the medians of each
    cluster's members), their weights and tags, the spread within them."""
    prs = [p["protos"][0] for p, _ in fits]
    F = np.stack([bed_features(pr, d["T"]) for pr, d in zip(prs, (d for _, d in fits))])
    lab = cluster(F, kmax=kmax, min_size=max(4, len(fits) // 8))
    protos, w, tilts, gusts = [], [], [], []
    for j in range(int(lab.max()) + 1):
        mem = [i for i in range(len(prs)) if lab[i] == j]
        lvs = np.stack([np.asarray(prs[i]["lv"], dtype=float) for i in mem])
        live = np.median((lvs > -150.0).astype(float), axis=0) >= 0.5
        lv = norm_lv(np.median(np.maximum(lvs, -120.0), axis=0), live)
        k = np.median(np.stack([prs[i]["k"] for i in mem]), axis=0)
        vc = 10.0 ** np.median(np.log10(np.stack([np.maximum(prs[i]["vc"], 1e-5) for i in mem])), axis=0)
        vr = 10.0 ** np.median(np.log10(np.stack([np.maximum(prs[i]["vr"], 1e-5) for i in mem])), axis=0)
        vc, vr = np.where(vc < 1e-4, 0.0, vc), np.where(vr < 1e-4, 0.0, vr)
        med = np.median(F[mem], axis=0)
        rep = mem[int(np.argmin(((F[mem] - med) ** 2).sum(axis=1)))]
        has = np.mean([len(prs[i]["tones"]) > 0 for i in mem])
        tones = [list(t) for t in prs[rep]["tones"]] if has >= 0.5 else []
        buf = float(np.median([fits[i][1]["buffet"] for i in mem]))
        tag = ("mic" if buf > 6.0 else "scene") if controls == "wind" else "steady"
        protos.append({"lv": lv, "k": k, "vc": vc, "vr": vr, "tones": tones, "tag": tag, "n": len(mem),
                       "buffet": buf, "rep": fits[rep][1].get("id", "")})
        w.append(len(mem))
        vtot = np.sum(vc)
        for i in mem:
            d = np.asarray(prs[i]["lv"], dtype=float) - lv
            ok = live & (np.asarray(prs[i]["lv"]) > -150.0)
            if ok.sum() > 4:
                tilts.append(float(np.polyfit(LFC[ok], d[ok], 1)[0]))
            # a clip whose gusts were not significant (vc = 0) says nothing of their strength
            if np.sum(prs[i]["vc"]) > 1e-3 and vtot > 1e-3:
                gusts.append(0.5 * float(np.log(np.sum(prs[i]["vc"]) / vtot)))
    spread = {"tilt": _robust_sd(tilts), "gust": _robust_sd(gusts)}
    spread = {k_: min(v, {"tilt": 2.0, "gust": 0.8}[k_]) for k_, v in spread.items()}
    return {"kind": "bed", "controls": controls, "protos": protos, "w": list(np.array(w) / np.sum(w)),
            "spread": spread, "rms": core.REF_RMS, "width": 0.8 if controls == "wind" else 0.5,
            "pitch": float(np.median([t[0] for pr in prs for t in pr["tones"]])) if any(pr["tones"] for pr in prs)
            else (700.0 if controls == "wind" else 2500.0)}


# -- events (whoosh, burst) -------------------------------------------------------------------


def _event_regions(dB: np.ndarray, fs: float, over: float, reach: float, max_side: float, top: int):
    """Peaks `over` dB above the clip's floor (its 10th percentile), each with
    the frames around it down to `reach` dB under it (at most `max_side` s a
    side); the loudest first, no two overlapping, at most `top`."""
    floor = float(np.percentile(dB, 10))
    taken = np.zeros(len(dB), dtype=bool)
    out = []
    side = int(max_side * fs)
    for p in np.argsort(-dB):
        if dB[p] < floor + over or len(out) >= top:
            break
        if taken[p]:
            continue
        pk = dB[p]
        lo = p
        while lo > 0 and p - lo < side and dB[lo - 1] > pk - reach and dB[lo - 1] <= pk:
            lo -= 1
        hi = p
        while hi < len(dB) - 1 and hi - p < side and dB[hi + 1] > pk - reach and dB[hi + 1] <= pk:
            hi += 1
        if taken[lo : hi + 1].any():
            taken[lo : hi + 1] = True
            continue
        taken[lo : hi + 1] = True
        out.append((int(p), int(lo), int(hi), pk - floor))
    return sorted(out, key=lambda r: r[1])


def _cross(rel: np.ndarray, p: int, lvl: float, step: int, fs: float):
    """Time (s) from the peak to where `rel` first goes under `lvl` dB,
    walking by `step`; interpolated; None when it never does."""
    i = p
    while 0 <= i + step < len(rel):
        if rel[i + step] < lvl:
            a, b = rel[i], rel[i + step]
            fr = (a - lvl) / max(a - b, 1e-9)
            return (abs(i - p) + fr) / fs
        i += step
    return None


def event_envelopes(x: np.ndarray, sr: int = SR) -> tuple[np.ndarray, np.ndarray]:
    """(bands x frames power at EV_FS, total level dB smoothed over 15 ms)."""
    E = texstats.envelopes(np.asarray(x, dtype=float), sr, fs=EV_FS)
    tot = E.sum(axis=0)
    dB = 10.0 * np.log10(np.convolve(tot, np.ones(3) / 3.0, mode="same") + 1e-20)
    return E, dB


def _profile(E: np.ndarray, sel: np.ndarray, lc: float) -> np.ndarray:
    S = E[:, sel].mean(axis=1)
    sdb = 10.0 * np.log10(S + 1e-30)
    sdb -= sdb.max()
    pr = np.interp(lc + ea.OFFS, LFC, sdb, left=-80.0, right=-80.0)
    return np.maximum(pr, -80.0)


def _seg_tone(x: np.ndarray, sr: int, a: int, b: int, lc: float):
    """(level dB re the segment, octaves re the centroid) of a tone in the
    segment [a, b) samples, or (-200, 0): a peak 12 dB over its 1/3-octave
    median, 150-8000 Hz."""
    seg = np.asarray(x[a:b], dtype=float)
    nfft = 4096
    if len(seg) < nfft:
        seg = np.r_[seg, np.zeros(nfft - len(seg))]
    w = np.hanning(nfft)
    idx = np.arange(0, len(seg) - nfft + 1, nfft // 2)
    S = np.mean([np.abs(np.fft.rfft(seg[s : s + nfft] * w)) ** 2 for s in idx], axis=0)
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    D = 10.0 * np.log10(S + 1e-30)
    df = f[1]
    k0, k1 = int(150 / df), int(8000 / df)
    best = (-200.0, 0.0, 0.0)
    for kk in range(k0 + 1, k1):
        if not (D[kk] >= D[kk - 1] and D[kk] >= D[kk + 1]):
            continue
        a2, b2 = int(kk / 2 ** (1 / 6)), int(np.ceil(kk * 2 ** (1 / 6))) + 1
        m = np.median(D[a2:b2])
        if D[kk] - m > 12.0 and D[kk] - m > best[2]:
            pw = float(np.sum(np.maximum(S[kk - 2 : kk + 3] - 10 ** (m / 10), 0.0)))
            best = (10.0 * np.log10(max(pw, 1e-30) / float(S.sum())), float(np.log2(f[kk] / 1000.0)) - lc, D[kk] - m)
    return best[0], best[1]


def whoosh_events(x: np.ndarray, sr: int = SR, top: int = 6) -> list[dict]:
    """The analysed whooshes of a clip (see the module docstring)."""
    E, dB = event_envelopes(x, sr)
    rows = []
    for p, lo, hi, prom in _event_regions(dB, EV_FS, 15.0, 30.0, 4.0, top):
        rel = dB - dB[p]
        t10a, t10d = _cross(rel, p, -10.0, -1, EV_FS), _cross(rel, p, -10.0, 1, EV_FS)
        if t10a is None or t10d is None:
            continue
        deep = prom >= 25.0
        t20a = _cross(rel, p, -20.0, -1, EV_FS) if deep else None
        t20d = _cross(rel, p, -20.0, 1, EV_FS) if deep else None
        t10a, t10d = max(t10a, 0.004), max(t10d, 0.004)
        t20a = t20a if t20a is not None and t20a > t10a * 1.06 else t10a * np.sqrt(2.0)
        t20d = t20d if t20d is not None and t20d > t10d * 1.06 else t10d * np.sqrt(2.0)
        c = centroid(E)
        top3 = (np.arange(len(rel)) >= lo) & (np.arange(len(rel)) <= hi) & (rel > -3.0)
        lc = float(np.mean(c[top3]))
        ia, idd = int(round(p - t10a * EV_FS)), int(round(p + t10d * EV_FS))
        da = float(np.mean(c[max(ia - 1, 0) : ia + 2])) - lc
        dd = float(np.mean(c[max(idd - 1, 0) : idd + 2])) - lc
        prof = _profile(E, (np.arange(len(rel)) >= lo) & (np.arange(len(rel)) <= hi) & (rel > -6.0), lc)
        a_s, b_s = int((p - t10a * EV_FS) / EV_FS * sr), int((p + t10d * EV_FS) / EV_FS * sr)
        tl, tf = _seg_tone(x, sr, max(a_s, 0), min(max(b_s, a_s + 1), len(x)), lc)
        rows.append({"t10a": t10a, "t20a": t20a, "t10d": t10d, "t20d": t20d, "lc": lc, "da": da, "dd": dd,
                     "prof": prof, "tl": tl, "tf": tf, "prom": float(prom), "deep": bool(deep),
                     "span": (int(lo / EV_FS * sr), int((hi + 1) / EV_FS * sr)), "peak": int(p / EV_FS * sr)})
    return rows


def whoosh_preset(rows: list[dict], gain: float = 1.0) -> dict:
    keep = ("t10a", "t20a", "t10d", "t20d", "lc", "da", "dd", "prof", "tl", "tf")
    return {"kind": "whoosh", "rows": [{k: r[k] for k in keep} for r in rows], "jitter": {}, "rms": core.REF_RMS,
            "gain": gain, "width": 0.6}


def render_whoosh(row: dict, seed: int, sr: int = SR, n: int | None = None, **ctl) -> tuple[np.ndarray, int]:
    """A mono render of one analysed row; (audio, peak sample)."""
    p = whoosh_preset([row])
    env, lc, t60a, t60d = ea.whoosh_shape(row, ctl.get("speed") or 1.0, ctl.get("size") or 1.0)
    at = t60a + 0.05
    n = n or int((at + t60d + 0.1) * sr)
    y = ea.render(p, n, sr, np.random.default_rng(seed), crng=np.random.default_rng(seed + 1), channels=1, at=at,
                  variant=0, **ctl)
    return y, int(at * sr)


def _row_err(t: dict, g: dict) -> float:
    e = sum(abs(np.log2(g[k] / t[k])) for k in ("t10a", "t10d")) + 0.5 * sum(
        abs(np.log2(g[k] / t[k])) for k in ("t20a", "t20d"))
    e += abs(g["lc"] - t["lc"]) + 0.5 * (abs(g["da"] - t["da"]) + abs(g["dd"] - t["dd"]))
    ok = t["prof"] > -40.0
    return e + float(np.mean(np.abs(g["prof"] - t["prof"])[ok])) / 6.0


def fit_whoosh(row: dict, iters: int = 3, seed: int = 0) -> tuple[dict, float]:
    """Correct an analysed row until its render analyses as the row did."""
    tgt = row
    cur = {k: (np.array(v) if k == "prof" else v) for k, v in row.items()}
    best = None
    for it in range(iters):
        y, pk = render_whoosh(cur, seed + it)
        ev = whoosh_events(y, SR, top=1)
        if not ev:
            break
        g = ev[0]
        if not tgt["deep"]:  # the target's -20 dB points were not measured: compare like with like
            g = dict(g, t20a=g["t10a"] * np.sqrt(2.0), t20d=g["t10d"] * np.sqrt(2.0))
        e = _row_err(tgt, g)
        if best is None or e < best[1]:
            best = ({k: (np.array(v) if k == "prof" else v) for k, v in cur.items()}, e)
        for k in ("t10a", "t20a", "t10d", "t20d"):
            cur[k] = float(cur[k] * (tgt[k] / g[k]) ** 0.8)
        cur["t20a"] = max(cur["t20a"], cur["t10a"] * 1.06)
        cur["t20d"] = max(cur["t20d"], cur["t10d"] * 1.06)
        for k in ("lc", "da", "dd"):
            cur[k] = float(cur[k] + 0.8 * (tgt[k] - g[k]))
        ok = tgt["prof"] > -60.0
        cur["prof"] = np.where(ok, cur["prof"] + 0.8 * (tgt["prof"] - g["prof"]), cur["prof"])
        cur["prof"] = np.clip(cur["prof"] - cur["prof"].max(), -80.0, 0.0)
    if best is None:
        return row, float("nan")
    return best


def burst_events(x: np.ndarray, sr: int = SR, top: int = 4) -> list[dict]:
    """The analysed bursts (sprays, air releases) of a clip."""
    E, dB = event_envelopes(x, sr)
    c = centroid(E)
    rows = []
    for p, lo, hi, prom in _event_regions(dB, EV_FS, 15.0, 25.0, 12.0, top):
        rel = dB - dB[p]
        fr = np.arange(len(rel))
        reg = (fr >= lo) & (fr <= hi)
        up = np.nonzero(reg & (rel > -3.0))[0]
        on = int(lo)
        a3, z6 = int(up[0]), int(np.nonzero(reg & (rel > -6.0))[0][-1])
        ta = max((a3 - on) / EV_FS, 0.002)
        hold = max((z6 - a3) / EV_FS, 0.0)
        end = _cross(rel, z6, -25.0, 1, EV_FS)
        tr = max(((end if end is not None else (hi - z6) / EV_FS)) * 30.0 / 19.0, 0.005)
        hsel = reg & (fr >= a3) & (fr <= max(z6, a3))
        lv = 10.0 * np.log10(E[:, hsel].mean(axis=1) + 1e-30)
        ch = float(np.mean(c[hsel]))
        osel = reg & (fr >= on) & (fr < on + max(int(0.03 * EV_FS), 2))
        ob = float(np.mean(c[osel])) - ch
        # how fast the onset's brightness settles: where the offset first falls under 1/e of it
        obt = 0.05
        if abs(ob) > 0.1:
            tail = c[on:z6 + 1] - ch
            below = np.nonzero(np.abs(tail) < abs(ob) / np.e)[0]
            obt = float(np.clip(below[0] / EV_FS if len(below) else 0.5, 0.01, 0.5))
        rows.append({"ta": ta, "hold": hold, "tr": tr, "lv": lv, "ob": float(np.clip(ob, -1.5, 1.5)), "obt": obt,
                     "prom": float(prom), "span": (int(lo / EV_FS * sr), int((hi + 1) / EV_FS * sr)),
                     "hold_span": (int(a3 / EV_FS * sr), int((z6 + 1) / EV_FS * sr))})
    return rows


def burst_preset(rows: list[dict]) -> dict:
    keep = ("ta", "hold", "tr", "lv", "ob", "obt", "vc")
    return {"kind": "burst", "controls": "burst", "rows": [{k: r[k] for k in keep if k in r} for r in rows],
            "jitter": {}, "rms": core.REF_RMS, "width": 0.3}


def render_burst(row: dict, seed: int, sr: int = SR, **ctl) -> np.ndarray:
    p = burst_preset([row])
    hold = ctl.pop("duration", None)
    n = int((0.01 + row["ta"] + (row["hold"] if hold is None else hold) + 2.0 * row["tr"] + 0.1) * sr)
    return ea.render(p, n, sr, np.random.default_rng(seed), crng=np.random.default_rng(seed + 1), channels=1,
                     at=0.01, variant=0, duration=hold, **ctl)


def fit_burst(x: np.ndarray, row: dict, iters: int = 3, seed: int = 0) -> tuple[dict, float]:
    """Correct an analysed burst until its render analyses as the burst did;
    the hold's drift is the hold's common level process over what the
    render shows without one."""
    a, b = row["hold_span"]
    cur = dict(row)
    cur["lv"] = np.array(row["lv"], dtype=float)
    cur["vc"] = np.zeros(ea.NMOD)
    if (b - a) / SR >= 1.0:
        T = measure_bed(x[a:b], SR)
        y = render_burst(cur, seed)
        a2 = int((0.01 + cur["ta"]) * SR)
        B = measure_bed(y[a2 : a2 + (b - a)], SR)
        with np.errstate(all="ignore"):
            cur["vc"] = np.where(np.isfinite(T["VC"]) & np.isfinite(B["VC"]), np.maximum(T["VC"] - B["VC"], 0.0), np.nan)
        cur["vc"] = _fill(cur["vc"])
        cur["vc"] = np.where(cur["vc"] < 1e-3, 0.0, cur["vc"])
    best = None
    for it in range(iters):
        y = render_burst(cur, seed + it)
        ev = burst_events(y, SR, top=1)
        if not ev:
            break
        g = ev[0]
        e = abs(np.log2(max(g["ta"], 1e-3) / max(row["ta"], 1e-3))) + abs(np.log2((g["hold"] + 0.02) / (row["hold"] + 0.02)))
        e += abs(np.log2(g["tr"] / row["tr"])) + abs(g["ob"] - row["ob"])
        live = row["lv"] > row["lv"].max() - 60
        dl = (row["lv"] - row["lv"][live].max()) - (g["lv"] - g["lv"][live].max())
        e += float(np.mean(np.abs(dl[live]))) / 6.0
        if best is None or e < best[1]:
            best = ({k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in cur.items()}, e)
        cur["ta"] = float(cur["ta"] * (max(row["ta"], 1e-3) / max(g["ta"], 1e-3)) ** 0.8)
        cur["hold"] = float(max(cur["hold"] + 0.8 * (row["hold"] - g["hold"]), 0.0))
        cur["tr"] = float(cur["tr"] * (row["tr"] / g["tr"]) ** 0.8)
        cur["ob"] = float(np.clip(cur["ob"] + 0.8 * (row["ob"] - g["ob"]), -2.0, 2.0))
        cur["lv"] = np.where(live, cur["lv"] + 0.8 * dl, cur["lv"])
    return best if best is not None else (cur, float("nan"))


# -- calibration ------------------------------------------------------------------------------


def corners(p: dict) -> list[dict]:
    """The extreme control settings a preset is calibrated (and tested) at."""
    kind = p.get("controls", p["kind"])
    out = []
    for c in ea.CONTROLS[kind]:
        if c in ("at", "pitch"):
            continue
        lo, hi = ea.RANGES[c]
        if c == "duration":
            lo, hi = 0.05, 4.0
        if c == "decay":
            lo, hi = 0.5, 0.0
        for v in (lo, hi):
            d = {c: v}
            if c == "whistle" and v > 0:
                d["pitch"] = 1500.0
            out.append(d)
    if kind == "wind":
        out.append({"speed": 4.0, "gustiness": 2.0, "whistle": 1.0, "trees": 1.0})
    if kind == "jet":
        out.append({"pressure": 4.0, "gustiness": 2.0, "whistle": 1.0})
    if kind == "whoosh":
        out.append({"speed": 4.0, "size": 0.25, "tone": 1.0})
    return out


def active_rms(y: np.ndarray, sr: int = SR) -> float:
    """RMS over the 100 ms frames within 20 dB of the loudest (the level a
    listener names; the silence around an event does not count). The
    engine's own measure, which every render is levelled with."""
    return ea.active_rms(y, sr)


CEIL = 0.63  # the peak ceiling a render is levelled under (0.7 less a 10 % margin)


def calibrate(p: dict, n: int, seeds: int = 12, log=None, real_rms: float | None = None) -> dict:
    """The output level, no limiter anywhere. Every render is levelled on
    its own active RMS (`engines.air.render`), so the level is a target, not
    a gain: with `real_rms` (the median active RMS of the recordings the
    preset was fitted on, as uploaded) the default renders sit there.
    Without: the median default render peaks at 0.4. A render whose peak
    would then pass CEIL is put at CEIL instead (`ceil`), so no render,
    default or corner, peaks above it; `cal` records the levels and peaks
    reached, at full width and, for beds, looped as well, and the share of
    the default draws held at the ceiling."""
    key = "gain" if p["kind"] == "whoosh" else "rms"
    p = dict(p)
    p.pop("ceil", None)
    p[key] = core.REF_RMS if key == "rms" else 1.0
    nv = len(p.get("protos", p.get("rows", [1])))
    bed = p["kind"] == "bed"

    lv_rms = []

    def peak(ctl, s, loop=False, rms=False):
        y = ea.render(p, n, SR, np.random.default_rng(s), crng=np.random.default_rng(s + 3), loop=loop, width=1.0,
                      **ctl)
        if rms:
            lv_rms.append(active_rms(y[:, 0]))
        return float(np.abs(y).max())

    nd = max(seeds, min(2 * nv, 24))

    def defaults():
        lv_rms.clear()
        return [peak({"variant": s % nv}, s, rms=True) for s in range(nd)]

    # the level: renders are levelled, so one pass at the reference gives the scale
    dp = defaults()
    d_rms0 = float(np.median(lv_rms))
    want = (real_rms / max(d_rms0, 1e-12)) if real_rms else 0.4 / max(float(np.median(dp)), 1e-9)
    p[key] = float(p[key] * want)
    p["ceil"] = CEIL
    # what the preset now does: defaults (some held at the ceiling) and corners
    dp = defaults()
    d_med, d_max = float(np.median(dp)), max(dp)
    d_rms = float(np.median(lv_rms))
    held = float(np.mean(np.asarray(dp) >= CEIL * 0.999))
    cs = []
    for cc in corners(p):
        for s in range(max(4, min(nv, 8))):
            cs.append(peak({**cc, "variant": s % nv}, 100 + s))
            if bed and not cc.get("decay") and s < 2:
                cs.append(peak({**cc, "variant": s % nv}, 200 + s, loop=True))
    c = max(cs)
    p["cal"] = {"default_peak": d_med, "default_max": d_max, "corner_peak": c, "held": held,
                "default_rms_db": 20.0 * np.log10(max(d_rms, 1e-12))}
    if real_rms:
        p["cal"]["real_rms_db"] = 20.0 * np.log10(max(real_rms, 1e-12))
    if log:
        log(f"    calibrate: default peak median {d_med:.3f} max {d_max:.3f} ({held:.0%} at the ceiling), corner {c:.3f}, "
            f"rms {20 * np.log10(max(d_rms, 1e-12)):.1f} dBFS"
            + (f" (real {20 * np.log10(real_rms):.1f}: {20 * np.log10(max(d_rms, 1e-12) / real_rms):+.1f} dB)"
               if real_rms else ""))
    return p
