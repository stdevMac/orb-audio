"""Air engine: wind, whooshes, hiss, steam and sprays, from aeroacoustics and fitted statistics.

Every family is noise shaped in time and frequency on the core's ERB bank
(`core.Bank`: 40 bands, each handled at its own rate), plus narrow-band tones
where air whistles. What is physics and what is fitted:

bed      (wind, hiss, steam) a stationary Gaussian band noise with the fitted
         band levels `lv`, whose level is moved by two Gaussian processes in
         dB, never by anything else:
           gust   one common process X(t) (all bands, coupling `k` per band:
                  dB of the band per dB of X), its variance per octave of
                  modulation rate (0.03 - 32 Hz) in `vc`;
           local  eight independent processes (one per group of five bands,
                  interpolated between groups), variances per octave in `vr`.
         Both are fitted as the *excess* over what Gaussian noise of the same
         spectrum already shows (a render is measured exactly as the
         recording, and the variances are iterated until the two agree), so
         a steady hiss gets no imposed modulation at all and does not wobble,
         while wind gets its gusts (slow) and, for a microphone in the wind,
         its buffeting (fast, low bands). The physics links the controls:
         the gust process is the wind speed, U / U0 = 10 ** (X / 60) (flow
         noise power ~ U ** 6, Curle's dipole law); a whistle's pitch follows
         U (Strouhal: f = St U / d, St ~ 0.2) and its power U ** 6.
whoosh   one object passing or swung: a speed profile gives the level
         envelope (fitted rise / fall times and shapes, dB(t) = -10
         (|t| / t10) ** g on each side of the peak), the band follows the
         speed and the Doppler shift as a fitted trajectory of the spectral
         centroid (octaves at the -10 dB points of the rise and the fall), and
         the spectrum around the centroid is the fitted profile of real
         whooshes (dB on a 1/3-octave grid relative to the centroid). An
         Aeolian tone (vortex shedding, f = St u / d) rides on the same
         trajectory where the recordings have one, or with `tone`. Rows are
         the analysed events themselves (numbers only); a render draws one.
burst    a spray or air release: attack, hold, release of a jet, its fitted
         spectrum, a brighter onset (the pressure spike when the valve
         opens: the spectrum starts `ob` octaves higher and settles with time
         constant `obt`), and the slow drift of the hold.

Jets (hiss, steam, spray) follow Lighthill: the radiated power goes as U ** 8
and the spectrum peaks at St U / D, so `pressure` (U ~ sqrt of the pressure
ratio, Bernoulli) moves the spectrum up by log2(U) octaves and `size` (the
nozzle) moves it down by log2(size); `decay` lets the pressure fall
(U(t) = exp(-t / decay)): the hiss falls in level (80 log10 U dB) and in
pitch together, as a tyre or a can empties.

What is modelled: the sound as a microphone in the place hears it. The
FSD50K "Wind" class is mostly wind on an exposed microphone (buffeting below
300 Hz) mixed with wind in the scene; the fit keeps both as prototypes and
says which is which in `PRESETS["wind"]["protos"][i]["tag"]`. Wind in trees
(`trees`) is a hand-built layer of leaf flutter (impulses at a rate ~ U ** 3,
1.5-9 kHz) with no fitted reference: the corpus has no tree class.

Controls (keyword only; an unknown one raises TypeError, one the family does
not have raises TypeError too, an out-of-range value ValueError):

speed      wind: wind speed x (0.25-4): the spectrum moves as the fitted
           gust coupling says (k), gusts and buffeting x speed faster (frozen
           turbulence), whistles x speed higher, leaves x speed ** 3 denser.
           whoosh: object speed x: shorter, the band x speed higher.
gustiness  bed: the gust process x (0 = steady, 1 = as fitted, up to 2: the
           gusts' dB swing doubled; beyond that the fitted gusts of the
           gustier recordings clip any sane level). Every bed is levelled
           on its loud part (HOLD_Z sd of its level above the median), not
           its mean power, as a recordist levels a take: gustier air has
           deeper lulls, not louder peaks, and steady air sits at the
           gusts' level. A whistle or leaves share the level with the noise.
whistle    bed: 0-1, a tone at `pitch` from -30 dB (0) to as loud as the bed
           (1); without it the fitted tones play as fitted (often none).
pitch      bed: the whistle's frequency at mean speed, Hz; whoosh: the
           Aeolian tone's frequency at the peak.
trees      wind: 0-1, leaf flutter from -18 dB to -3 dB under the bed.
pressure   hiss, steam, spray: pressure ratio x (0.25-4).
size       hiss, steam, spray: nozzle size x; whoosh: object size x (the
           band x 1 / size lower, x size ** 0.5 slower).
decay      hiss, steam: pressure decay time constant, s (0 = steady).
tone       whoosh: 0-1, Aeolian tone level from none to as loud as the noise.
duration   spray: hold time, s.
at         whoosh: time of the peak; spray: onset, s.
variant    which prototype / analysed event (default: drawn by `crng`).
width      stereo spread 0-1 (hand default per family: the corpus is mono).
level      linear output gain. `loop=True` (beds): exactly periodic in n.

Loudness does not follow speed or pressure (the level is `level`, whatever
the distance); within one render it does (decay, gusts, the whoosh's own
envelope). Output level: every render is levelled on what was drawn, as a
recordist levels a take: its active RMS (`active_rms`: the 100 ms frames
within 20 dB of the loudest) is the preset's (`rms`, or `gain` x REF_RMS
for whooshes), unless that would put its peak over the preset's `ceil`,
then its peak is at `ceil`. One static gain per render, no limiter. The fit
puts `rms` at the median of its recordings' active RMS and `ceil` at 0.63.
Hand-set: the exponents named above
(physics), the tree layer, the widths. Everything else is fitted by
`orb.fit.air` / `scripts/fit_air.py`; `scripts/eval_air.py` is the proof.
Numpy only: this module runs in Pyodide.
"""

from __future__ import annotations

import numpy as np

from . import core

KINDS = ("bed", "whoosh", "burst")
FM0 = 0.03125  # first modulation octave centre, Hz
NMOD = 11  # octaves 0.03125 .. 32 Hz
FM = FM0 * 2.0 ** np.arange(NMOD)
MOD_TOP = 45.0  # no imposed modulation above this, Hz
GROUPS = 8
ALPHA = 6.0  # flow noise power ~ U ** ALPHA (dipole)
JET = 8.0  # jet noise power ~ U ** JET (Lighthill)
LN10 = np.log(10.0)
HOLD_Z = 2.0  # a bed is levelled this many sd of its level above the median (its loud part)
OFFS = np.arange(-5.0, 5.0 + 1e-9, 1.0 / 3.0)  # whoosh profile grid, octaves re the centroid
RANGES = {"speed": (0.25, 4.0), "gustiness": (0.0, 2.0), "whistle": (0.0, 1.0), "pitch": (40.0, 12000.0),
          "trees": (0.0, 1.0), "pressure": (0.25, 4.0), "size": (0.25, 4.0), "decay": (0.0, 60.0),
          "tone": (0.0, 1.0), "duration": (0.02, 30.0), "at": (0.0, 600.0), "width": (0.0, 1.0),
          "level": (0.0, 4.0)}
CONTROLS = {
    "wind": ("speed", "gustiness", "whistle", "pitch", "trees"),
    "jet": ("pressure", "size", "gustiness", "whistle", "pitch", "decay"),
    "whoosh": ("speed", "size", "tone", "pitch", "at"),
    "burst": ("pressure", "size", "duration", "at"),
}
COMMON = ("width", "level", "variant")
MAX_LEAVES = 400_000  # hand: cost guard per render


def _load_presets():
    from ..fits import air as fa

    return fa.PRESETS


PRESETS = _load_presets()


def source(name: str) -> tuple[str, ...]:
    """The credit lines (clip ids, uploaders, licences) of a shipped preset."""
    from ..fits import air as fa

    return fa.provenance(name)


def controls(p: dict) -> tuple[str, ...]:
    """The controls a preset takes (besides `loop`, `crng`, `channels`)."""
    return tuple(CONTROLS[p.get("controls", p["kind"])]) + COMMON


# -- random processes ------------------------------------------------------------------------


def _density(v, f: np.ndarray) -> np.ndarray:
    """Variance density (per Hz) at `f` of a process with variance v[j] in the
    octave around FM[j]: held below the first octave, zero above the last."""
    v = np.asarray(v, dtype=float)
    d = np.maximum(v, 0.0) / (FM * (np.sqrt(2.0) - np.sqrt(0.5)))
    j = np.log2(np.maximum(f, 1e-9) / FM0)
    out = np.interp(j, np.arange(len(d)), d)
    return np.where(j > len(d) - 0.5, 0.0, out)


def _coef(rng: np.random.Generator, v, dur: float, scale: float = 1.0, dc: bool = True):
    """Fourier coefficients (bins 1..K at k / dur Hz) of a Gaussian process with
    the octave variances `v` and its time axis sped up `scale` times. Returns
    (coefficients, the variance they carry, a constant for what is slower
    than the buffer can hold, or 0)."""
    K = int(np.floor(MOD_TOP * scale * dur))
    if K < 1 or not np.any(np.asarray(v) > 0):
        return np.zeros(0, dtype=complex), 0.0, 0.0
    f = np.arange(1, K + 1) / dur / scale
    s2 = _density(v, f) / (dur * scale)
    c = np.sqrt(s2) * (rng.standard_normal(K) - 1j * rng.standard_normal(K))
    var = float(np.sum(s2))
    off = 0.0
    if dc:  # the part slower than the buffer: a constant, different from render to render
        dv = _dc_var(v, dur, scale)
        if dv is not None:
            off = np.sqrt(dv) * float(rng.standard_normal())
            var += dv
    return c, var, off


def _dc_var(v, dur: float, scale: float):
    """The variance of the part of the process slower than the buffer (None: none)."""
    lo = FM0 / np.sqrt(2.0)
    hi = 1.0 / (dur * scale)
    if hi <= lo:
        return None
    ff = np.linspace(lo, hi, 33)
    dv = float(np.trapezoid(_density(v, ff), ff)) if hasattr(np, "trapezoid") else float(np.trapz(_density(v, ff), ff))
    return max(dv, 0.0)


def _eval(c: np.ndarray, m: int) -> np.ndarray:
    """The process of coefficients `c` on m points spanning the buffer (periodic)."""
    if len(c) == 0 or m < 4:
        return np.zeros(max(m, 1))
    K = min(len(c), m // 2 - 1)
    Z = np.zeros(m // 2 + 1, dtype=complex)
    Z[1 : K + 1] = c[:K] * (0.5 * m)
    return np.fft.irfft(Z, m)


def _at_rate(c: np.ndarray, off: float, n: int, sr: int, N: int, loop: bool) -> np.ndarray:
    """A process at the audio rate on the first n of N samples: evaluated at
    200 Hz and interpolated (it carries nothing above MOD_TOP)."""
    dur = N / sr
    m = max(8, int(np.ceil(200.0 * dur)))
    g = _eval(c, m) + off
    t = np.arange(n) / sr
    tg = np.arange(m + 1) * (dur / m)
    return np.interp(t, tg, np.r_[g, g[0]])


# -- layers -------------------------------------------------------------------------------


def _bank_noise(bk, rng: np.random.Generator, dbfun, ch: int, coh: np.ndarray, taper: bool = False) -> np.ndarray:
    """Band noise whose power in band b over time is 10 ** (dbfun(b, t) / 10)
    (t: the band's own time grid, s). Returns (ch, bk.n)."""
    Y = [np.zeros(bk.n // 2 + 1, dtype=complex) for _ in range(ch)]
    for b in range(bk.bands):
        if bk.k1[b] <= bk.k0[b]:
            continue
        z1 = bk.carrier(rng, b)
        z2 = bk.carrier(rng, b) if ch == 2 else None
        d = dbfun(b, bk.times(b))
        if d is None:
            continue
        a = np.where(d > -140.0, np.sqrt(10.0 ** (np.minimum(d, 60.0) / 10.0)), 0.0)
        if not np.any(a > 0.0):
            continue
        bk.add(Y[0], z1 * a, b, taper=taper)
        if ch == 2:
            c = float(coh[b])
            bk.add(Y[1], (c * z1 + np.sqrt(max(1.0 - c * c, 0.0)) * z2) * a, b, taper=taper)
    return np.stack([bk.synth(y) for y in Y])


def _narrow(rng: np.random.Generator, N: int, sr: int, bw: float) -> np.ndarray:
    """Complex low-pass Gaussian noise of unit power and -3 dB half-width
    `bw` Hz, periodic in N samples (the slow wander of a whistle's amplitude
    and phase)."""
    f = np.fft.fftfreq(N, 1.0 / sr)
    g = np.exp(-0.5 * (f / max(bw / 1.1774, 0.05)) ** 2)
    Z = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) * g
    z = np.fft.ifft(Z)
    p = float(np.mean(np.abs(z) ** 2))
    return z / np.sqrt(p) if p > 0 else z


def _tone(rng: np.random.Generator, n: int, N: int, sr: int, f: np.ndarray, bw: float, loop: bool) -> np.ndarray:
    """A whistle: narrow-band noise of unit power around the frequency track
    `f` (Hz, n samples), bandwidth bw x f."""
    f = np.clip(f, 20.0, 0.45 * sr)
    if loop:  # a whole number of cycles over the loop
        cyc = float(np.sum(f)) / sr
        f = f * (max(round(cyc), 1) / max(cyc, 1e-9))
    ph = core.TAU * np.cumsum(f) / sr
    z = _narrow(rng, N, sr, max(bw * float(np.median(f)), 0.3))[:n]
    return np.real(z * np.exp(1j * ph)) * np.sqrt(2.0)


def _leaves(rng: np.random.Generator, n: int, N: int, sr: int, rate: np.ndarray, amp: np.ndarray) -> np.ndarray:
    """Leaf flutter: a Poisson stream of 3 ms noise bursts (rate per s over
    time), 1.5-9 kHz, circular over N samples. Unit power (where rate > 0)."""
    lam = np.r_[rate, np.full(N - n, rate[-1] if len(rate) else 0.0)] if N > n else rate[:N]
    a_t = np.r_[amp, np.full(N - n, amp[-1] if len(amp) else 0.0)] if N > n else amp[:N]
    lmax = float(lam.max()) if len(lam) else 0.0
    if lmax <= 0.0:
        return np.zeros(n)
    k = int(min(rng.poisson(lmax * N / sr), MAX_LEAVES))
    pos = rng.integers(0, N, k)
    keep = rng.random(k) < lam[pos] / lmax
    pos = pos[keep]
    x = np.zeros(N)
    np.add.at(x, pos, a_t[pos] * rng.choice((-1.0, 1.0), len(pos)) * np.exp(0.5 * rng.standard_normal(len(pos))))
    kl = int(0.003 * sr)
    ker = rng.standard_normal(kl) * np.exp(-np.arange(kl) / (0.0006 * sr))
    X = np.fft.rfft(x)
    K = np.fft.rfft(ker, N)
    f = np.fft.rfftfreq(N, 1.0 / sr)
    bp = 1.0 / (1.0 + (1500.0 / np.maximum(f, 1.0)) ** 4) / (1.0 + (f / 9000.0) ** 4)
    y = np.fft.irfft(X * K * bp, N)[:n]
    p = float(np.mean(y**2))
    return y / np.sqrt(p) if p > 0 else y


# -- helpers ------------------------------------------------------------------------------


def _check(kind_controls: tuple[str, ...], ctl: dict) -> None:
    for k, v in ctl.items():
        if k not in RANGES and k != "variant":
            raise TypeError(f"unknown control {k!r}")
        if k not in kind_controls:
            raise TypeError(f"control {k!r} means nothing for this family; it takes {', '.join(kind_controls)}")
        if v is None:
            continue
        if k == "variant":
            if int(v) < 0:
                raise ValueError("variant must be >= 0")
            continue
        lo, hi = RANGES[k]
        if not (lo <= float(v) <= hi):
            raise ValueError(f"{k}={v} outside {lo}..{hi}")


def _coh(width: float, fc: np.ndarray) -> np.ndarray:
    """Inter-channel coherence per band for a stereo width (hand): the low
    bands stay more coherent (a wavelength longer than the head)."""
    return np.clip(1.0 - float(width) * np.minimum(1.0, fc / 400.0), 0.0, 1.0)


def _pick(items: list, w, crng: np.random.Generator, variant):
    if variant is not None:
        return int(variant) % len(items)
    w = np.asarray(w if w is not None else np.ones(len(items)), dtype=float)
    return int(crng.choice(len(items), p=w / w.sum()))


def _shift(lv: np.ndarray, lfc: np.ndarray, sh) -> np.ndarray:
    """Band levels moved up `sh` octaves (scalar, or one per time: then a
    matrix time x band is not built: `sh` must be scalar here)."""
    if abs(sh) < 1e-9:
        return lv
    # beyond the ends the spectrum continues with the slope of its last octave
    lo = (lv[3] - lv[0]) / max(lfc[3] - lfc[0], 1e-6)
    hi = (lv[-1] - lv[-4]) / max(lfc[-1] - lfc[-4], 1e-6)
    x = lfc - sh
    out = np.interp(x, lfc, lv)
    out = np.where(x < lfc[0], lv[0] + lo * (x - lfc[0]), out)
    return np.where(x > lfc[-1], lv[-1] + hi * (x - lfc[-1]), out)


def _fade(out: np.ndarray, sr: int, a: float = 0.002, b: float = 0.01) -> np.ndarray:
    n = out.shape[1]
    ka, kb = min(int(a * sr), n // 2), min(int(b * sr), n // 2)
    if ka > 0:
        out[:, :ka] *= core._ramp(ka)
    if kb > 0:
        out[:, n - kb :] *= core._ramp(kb)[::-1]
    return out


# -- bed ------------------------------------------------------------------------------------


def bed_layers(p: dict, n: int, sr: int, rng: np.random.Generator, crng: np.random.Generator, *, loop: bool = False,
               channels: int = 2, ctl: dict | None = None, layers=("noise", "tones", "leaves"),
               hold: bool = True) -> np.ndarray:
    """A bed at the reference level. hold=False (the fit): the noise's
    expected power is that of the fitted `lv`, at RMS core.REF_RMS before the
    preset's gain. hold=True (a render): the level HOLD_Z sd above the
    median, the loud part a recording is levelled on, sits there instead,
    and the whistles and leaves share that level with the noise. (ch, n)."""
    ctl = dict(ctl or {})
    protos = p["protos"]
    pr = protos[_pick(protos, p.get("w"), crng, ctl.get("variant"))]
    jet = p.get("controls") == "jet"
    fc = core.band_centers()
    lfc = np.log2(fc / 1000.0)
    lv = np.asarray(pr["lv"], dtype=float).copy()
    k = np.asarray(pr.get("k", np.ones(len(lv))), dtype=float)
    vc = np.asarray(pr.get("vc", np.zeros(NMOD)), dtype=float).copy()
    vr = np.asarray(pr.get("vr", np.zeros((GROUPS, NMOD))), dtype=float).copy()
    tones = [list(t) for t in pr.get("tones", ())]
    sp = p.get("spread", {})
    live = lv > lv.max() - 60.0
    p_ref = float(np.sum(10.0 ** (lv[live] / 10.0)))
    # the object: a tilt of the spectrum and a gust strength, as the recordings vary
    # (draws truncated at 2 sd: a 3-sd recording is an outlier the calibration cannot bound)
    lv = lv + float(np.clip(crng.normal(0.0, 1.0), -2.0, 2.0)) * sp.get("tilt", 0.0) * lfc
    gsc = float(np.exp(np.clip(crng.normal(0.0, 1.0), -2.0, 2.0) * sp.get("gust", 0.0)))
    speed = float(ctl.get("speed") or 1.0)
    mscale = speed
    psh = 0.0
    lv = np.maximum(lv, lv.max() - 80.0)
    if jet:
        u = np.sqrt(float(ctl.get("pressure") or 1.0))
        size = float(ctl.get("size") or 1.0)
        psh = np.log2(u / size)
        lv = _shift(lv, lfc, psh)
        mscale = u / size
    else:
        lv = lv + k * (10.0 * ALPHA * np.log10(speed))
    live = lv > lv.max() - 60.0
    lv = np.where(live, lv, -200.0)
    lv += 10.0 * np.log10(p_ref / max(float(np.sum(10.0 ** (lv[live] / 10.0))), 1e-30))
    g = ctl.get("gustiness")
    vc *= (gsc if g is None else float(g)) ** 2
    decay = float(ctl.get("decay") or 0.0)
    if decay > 0 and loop:
        raise ValueError("decay cannot loop")
    N = int(n) if loop else core.fast_len(n + int(0.05 * sr))
    dur = N / sr
    bk = core.Bank(N, sr)
    cc, vcar, occ = _coef(rng, vc, dur, mscale, dc=not loop)
    cr, rvar, roff = [], [], []
    for gi in range(GROUPS):
        c_, v_, o_ = _coef(rng, vr[gi], dur, mscale, dc=not loop)
        cr.append(c_), rvar.append(v_), roff.append(o_)
    width = float(ctl["width"]) if ctl.get("width") is not None else float(p.get("width", 0.8))
    coh = _coh(width, fc)
    out = np.zeros((channels, n))
    p_bed = float(np.sum(10.0 ** (lv[live] / 10.0)))
    # each band's two neighbouring residual groups (equal-power crossfade) and its level variance, dB^2
    pos = (np.arange(len(lv)) + 0.5) / (len(lv) / GROUPS) - 0.5
    g0s = np.clip(np.floor(pos), 0, GROUPS - 1).astype(int)
    g1s = np.minimum(g0s + 1, GROUPS - 1)
    frs = np.clip(pos - g0s, 0.0, 1.0)
    w0s, w1s = np.cos(0.5 * np.pi * frs), np.sin(0.5 * np.pi * frs)
    rvar_a = np.asarray(rvar, dtype=float)
    var_b = k**2 * vcar + w0s**2 * rvar_a[g0s] + w1s**2 * rvar_a[g1s]

    def ufun(t):  # U(t) / U0 of a falling pressure
        return np.exp(-t / decay) if decay > 0 else None

    if "noise" in layers:

        def dbfun(b, t):
            if not live[b]:
                return None
            m = len(t)
            x = k[b] * (_eval(cc, m) + occ)
            g0, g1, w0, w1 = int(g0s[b]), int(g1s[b]), float(w0s[b]), float(w1s[b])
            x = x + w0 * (_eval(cr[g0], m) + roff[g0]) + w1 * (_eval(cr[g1], m) + roff[g1])
            # the expected power of the band stays 10 ** (lv / 10) whatever the modulation
            d = lv[b] + x - 0.5 * (LN10 / 10.0) * float(var_b[b])
            if decay > 0:
                u = ufun(t)
                lu = np.log2(u)
                d = d + (np.interp(lfc[b] - lu, lfc, lv) - lv[b]) + 10.0 * JET * np.log10(u)
            return d

        y = _bank_noise(bk, rng, dbfun, channels, coh)[:, :n]
        out += y
    extra = 0.0  # the power of the whistles and leaves, re the noise's
    # the speed process at the audio rate (whistles, leaves)
    need = ("tones" in layers and (tones or ctl.get("whistle") is not None)) or (
        "leaves" in layers and float(ctl.get("trees") or 0.0) > 0)
    if need:
        X = _at_rate(cc, occ, n, sr, N, loop)
        u_t = 10.0 ** (X / (10.0 * ALPHA)) * speed
        if decay > 0:
            u_t = u_t * np.exp(-np.arange(n) / sr / decay)
        e_u6 = float(np.exp(0.5 * (LN10 / 10.0) ** 2 * vcar))  # E[(U / U0) ** 6]
    if "tones" in layers and (tones or ctl.get("whistle") is not None):
        wv = ctl.get("whistle")
        if wv is not None:
            if not tones:
                tones = [[float(p.get("pitch", 600.0)), 0.0, 0.004, 12.0, 1.0]]
            top = max(t[1] for t in tones)
            for t in tones:
                t[1] = t[1] - top + (-30.0 + 30.0 * float(wv)) if float(wv) > 0 else -200.0
        if ctl.get("pitch") is not None and tones:
            r = float(ctl["pitch"]) / float(tones[0][0])
            for t in tones:
                t[0] *= r
        elif jet:
            for t in tones:
                t[0] *= 2.0 ** psh
        for t in tones:
            f0, ldb, bw, fmj, kp = (list(t) + [12.0, 1.0])[:5]
            if ldb < -150.0:
                continue
            jit = 0.0
            if fmj > 0:  # the whistle's own pitch wander, cents (std), spread over the modulation octaves
                cj = _coef(rng, np.full(NMOD, (fmj / 1200.0) ** 2 / NMOD), dur, 1.0, dc=False)[0]
                jit = _at_rate(cj, 0.0, n, sr, N, loop)
            ft = f0 * (u_t / speed) ** kp * speed * 2.0 ** jit
            a = (u_t / speed) ** (ALPHA / 2.0) / np.sqrt(e_u6)
            extra += 10.0 ** (ldb / 10.0)
            if decay > 0:
                a = a * (np.exp(-np.arange(n) / sr / decay) ** (JET / 2.0 - ALPHA / 2.0))
            s = _tone(rng, n, N, sr, ft, bw, loop) * a * np.sqrt(p_bed * 10.0 ** (ldb / 10.0))
            out += s[None, :]
    if "leaves" in layers and float(ctl.get("trees") or 0.0) > 0:
        tr = float(ctl["trees"])
        rate = 2500.0 * (u_t / speed) ** 3 * speed**3
        amp = (u_t / speed) ** 2
        lv_db = -18.0 + 15.0 * tr
        for c in range(channels):
            out[c] += _leaves(rng, n, N, sr, rate, amp) * np.sqrt(p_bed * 10.0 ** (lv_db / 10.0))
        extra += 10.0 ** (lv_db / 10.0)
    if hold:
        out *= 10.0 ** (hold_db(lv, live, var_b) / 20.0) / np.sqrt(1.0 + extra)
    return out


def hold_db(lv: np.ndarray, live: np.ndarray, var_b: np.ndarray) -> float:
    """dB that moves a bed held at its expected power to one whose level
    HOLD_Z sd above the median sits at that power: the level variance is the
    bands' power-weighted mean (dB^2), the level log-normal."""
    w = np.where(live, 10.0 ** (np.where(live, lv, -200.0) / 10.0), 0.0)
    v = float(np.sum(w * var_b) / max(float(np.sum(w)), 1e-30))
    return 0.5 * (LN10 / 10.0) * v - HOLD_Z * np.sqrt(max(v, 0.0))


def active_rms(y: np.ndarray, sr: int) -> float:
    """RMS of (ch, n) over the 100 ms frames within 20 dB of the loudest
    (the level a listener names; the silence around an event and the deep
    lulls do not count). The level the fit measures real recordings with."""
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[None]
    h = sr // 10
    m = y.shape[1] // h * h
    if m < h:
        return float(np.sqrt(np.mean(y**2))) if y.size else 0.0
    e = np.mean(y[:, :m].reshape(y.shape[0], -1, h) ** 2, axis=(0, 2))
    if e.max() <= 0.0:
        return 0.0
    return float(np.sqrt(np.mean(e[e > e.max() * 0.01])))


def _bed(p: dict, n: int, sr: int, rng, crng, loop: bool, channels: int, ctl: dict) -> np.ndarray:
    out = bed_layers(p, n, sr, rng, crng, loop=loop, channels=channels, ctl=ctl)
    out *= float(p.get("rms", core.REF_RMS)) / core.REF_RMS
    return out if loop else _fade(out, sr, 0.01, 0.01)


# -- whoosh -------------------------------------------------------------------------------------


def _side(tau: np.ndarray, t10: float, t20: float) -> np.ndarray:
    """dB of one side of the envelope at |time| tau from the peak."""
    gam = float(np.clip(np.log(2.0) / np.log(max(t20 / max(t10, 1e-4), 1.05)), 0.4, 6.0))
    return -10.0 * (tau / max(t10, 1e-4)) ** gam


def whoosh_shape(row: dict, speed: float = 1.0, size: float = 1.0):
    """(env(t), lc(t), t60a, t60d) of an analysed whoosh: dB and log2(centroid
    / 1 kHz) as functions of time from the peak."""
    ts = size**0.5 / speed
    t10a, t20a = row["t10a"] * ts, row["t20a"] * ts
    t10d, t20d = row["t10d"] * ts, row["t20d"] * ts
    lcp = float(row["lc"]) + np.log2(speed / size)
    da, dd = float(row["da"]), float(row["dd"])

    def env(t):
        t = np.asarray(t, dtype=float)
        return np.where(t < 0, _side(np.maximum(-t, 0.0), t10a, t20a), _side(np.maximum(t, 0.0), t10d, t20d))

    def lc(t):
        t = np.asarray(t, dtype=float)
        r = np.where(t < 0, da * np.minimum(-t / max(t10a, 1e-4), 2.5), dd * np.minimum(t / max(t10d, 1e-4), 2.5))
        return lcp + r

    def t_at(t10, t20, db):
        gam = float(np.clip(np.log(2.0) / np.log(max(t20 / max(t10, 1e-4), 1.05)), 0.4, 6.0))
        return t10 * (db / 10.0) ** (1.0 / gam)

    return env, lc, t_at(t10a, t20a, 60.0), t_at(t10d, t20d, 60.0)


def _whoosh(p: dict, n: int, sr: int, rng, crng, channels: int, ctl: dict) -> np.ndarray:
    rows = p["rows"]
    row = dict(rows[_pick(rows, None, crng, ctl.get("variant"))])
    j = p.get("jitter", {})
    for key in ("t10a", "t20a", "t10d", "t20d"):  # the same gesture, never twice alike
        row[key] = float(row[key])
    tj = float(np.exp(crng.normal(0.0, j.get("t", 0.0))))
    for key in ("t10a", "t20a", "t10d", "t20d"):
        row[key] *= tj
    row["lc"] = float(row["lc"]) + float(crng.normal(0.0, j.get("lc", 0.0)))
    speed, size = float(ctl.get("speed") or 1.0), float(ctl.get("size") or 1.0)
    env, lc, t60a, t60d = whoosh_shape(row, speed, size)
    at = float(ctl["at"]) if ctl.get("at") is not None else min(t60a + 0.01, 0.45 * n / sr)
    fc = core.band_centers()
    lfc = np.log2(fc / 1000.0)
    prof = np.asarray(row["prof"], dtype=float)
    pk = np.interp(lfc - lc(0.0), OFFS, prof, left=-80.0, right=-80.0)
    norm = 10.0 * np.log10(max(float(np.sum(10.0 ** (pk / 10.0))), 1e-30))
    ref = 2.0 * float(p.get("rms", core.REF_RMS)) ** 2  # the peak's power (before the gain below)
    lref = 10.0 * np.log10(ref) - norm
    N = core.fast_len(n + int(0.05 * sr))
    bk = core.Bank(N, sr)
    width = float(ctl["width"]) if ctl.get("width") is not None else float(p.get("width", 0.6))
    lo, hi = at - t60a, at + t60d

    def dbfun(b, t):
        d = np.full(len(t), -200.0)
        s = (t >= lo) & (t <= hi)
        if not s.any():
            return None
        tt = t[s] - at
        d[s] = env(tt) + np.interp(lfc[b] - lc(tt), OFFS, prof, left=-80.0, right=-80.0) + lref
        return d

    out = _bank_noise(bk, rng, dbfun, 1, np.ones(len(fc)), taper=True)[0, :n]
    # the Aeolian tone: on the centroid's trajectory, as loud as the row says (or `tone`)
    tl = float(row.get("tl", -200.0))
    if ctl.get("tone") is not None:
        tl = -40.0 + 40.0 * float(ctl["tone"]) if float(ctl["tone"]) > 0 else -200.0
    if tl > -150.0:
        t = np.arange(n) / sr - at
        s = (t >= -t60a) & (t <= t60d)
        tt = np.clip(t, -t60a, t60d)
        rel = float(row.get("tf", 0.0))
        f = 1000.0 * 2.0 ** (lc(tt) + rel)
        if ctl.get("pitch") is not None:
            f = f * float(ctl["pitch"]) / (1000.0 * 2.0 ** (lc(0.0) + rel))
        a = np.where(s, 10.0 ** ((env(tt) + tl + 10.0 * np.log10(ref)) / 20.0), 0.0)
        out = out + _tone(rng, n, N, sr, f, 0.01, False) * a / np.sqrt(2.0)
    out = out[None, :]
    if channels == 2:  # a fly-by: from one side to the other through the peak
        side = float(crng.choice((-1.0, 1.0)))
        t = np.arange(n) / sr - at
        T = max(0.5 * (row["t10a"] + row["t10d"]) * size**0.5 / speed, 0.01)
        pan = side * width * np.tanh(t / T)
        th = 0.25 * np.pi * (pan + 1.0)
        out = np.stack([out[0] * np.cos(th), out[0] * np.sin(th)]) * np.sqrt(2.0)
    out *= float(p.get("gain", 1.0))
    return _fade(out, sr, 0.002, 0.01)


# -- burst --------------------------------------------------------------------------------------


def burst_env(row: dict, hold: float | None = None):
    """dB of a burst over time from its onset, and its length (s)."""
    ta, tr = max(float(row["ta"]), 0.002), max(float(row["tr"]), 0.005)
    h = float(row["hold"]) if hold is None else float(hold)

    def env(t):
        t = np.asarray(t, dtype=float)
        a = -30.0 * (1.0 - np.clip(t / ta, 0.0, 1.0)) ** 2
        r = -30.0 * np.clip((t - ta - h) / tr, 0.0, None)
        d = np.where(t < ta, a, 0.0) + np.where(t > ta + h, r, 0.0)
        return np.where((t < 0) | (t > ta + h + 2.0 * tr), -200.0, d)

    return env, ta + h + 2.0 * tr


def _burst(p: dict, n: int, sr: int, rng, crng, channels: int, ctl: dict) -> np.ndarray:
    rows = p["rows"]
    row = rows[_pick(rows, None, crng, ctl.get("variant"))]
    u = np.sqrt(float(ctl.get("pressure") or 1.0))
    size = float(ctl.get("size") or 1.0)
    psh = np.log2(u / size)
    hold = ctl.get("duration")
    hold = float(row["hold"]) * float(np.exp(crng.normal(0.0, p.get("jitter", {}).get("t", 0.0)))) if hold is None else hold
    env, length = burst_env(row, hold)
    at = float(ctl["at"]) if ctl.get("at") is not None else 0.01
    fc = core.band_centers()
    lfc = np.log2(fc / 1000.0)
    lv = np.asarray(row["lv"], dtype=float)
    lv = _shift(lv, lfc, psh)
    live = lv > lv.max() - 60.0
    lv = lv - 10.0 * np.log10(float(np.sum(10.0 ** (lv[live] / 10.0)))) + 10.0 * np.log10(core.REF_RMS**2)
    ob, obt = float(row.get("ob", 0.0)), max(float(row.get("obt", 0.05)), 0.005)
    N = core.fast_len(n + int(0.05 * sr))
    dur = N / sr
    bk = core.Bank(N, sr)
    vc = np.asarray(row.get("vc", np.zeros(NMOD)), dtype=float)
    cc, vcar, occ = _coef(rng, vc, dur, u / size, dc=True)
    width = float(ctl["width"]) if ctl.get("width") is not None else float(p.get("width", 0.3))
    coh = _coh(width, fc)

    def dbfun(b, t):
        if not live[b]:
            return None
        tt = t - at
        e = env(tt)
        if not np.any(e > -150.0):
            return None
        sh = ob * np.exp(-np.maximum(tt, 0.0) / obt)
        d = np.interp(lfc[b] - sh, lfc, lv) + e + _eval(cc, len(t)) + occ - 0.5 * (LN10 / 10.0) * vcar
        return d

    out = _bank_noise(bk, rng, dbfun, channels, coh, taper=True)[:, :n]
    out *= float(p.get("rms", core.REF_RMS)) / core.REF_RMS
    return _fade(out, sr, 0.001, 0.01)


# -- entry point --------------------------------------------------------------------------------


def render(name_or_params, n: int, sr: int, rng: np.random.Generator, *, crng: np.random.Generator | None = None,
           loop: bool = False, channels: int = 2, **ctl_in) -> np.ndarray:
    """Render an air preset (a name in PRESETS, or its dict). (n, 2), or (n,)
    with channels=1. See the module docstring for the controls."""
    p = PRESETS[name_or_params] if isinstance(name_or_params, str) else name_or_params
    n = int(n)
    kind = p["kind"]
    if kind not in KINDS:
        raise ValueError(f"unknown air kind {kind!r}")
    _check(controls(p), ctl_in)
    if loop and kind != "bed":
        raise TypeError("loop: only a bed (wind, hiss, steam) loops")
    if crng is None:
        crng = np.random.default_rng(int(rng.integers(1 << 32)))
    ctl = {k: v for k, v in ctl_in.items() if v is not None}
    level = float(ctl.pop("level", 1.0))
    if n <= 0:
        return np.zeros((0, 2)) if channels == 2 else np.zeros(0)
    if kind == "bed":
        out = _bed(p, n, sr, rng, crng, loop, channels, ctl)
    elif kind == "whoosh":
        out = _whoosh(p, n, sr, rng, crng, channels, ctl)
    else:
        out = _burst(p, n, sr, rng, crng, channels, ctl)
    # levelled on what was drawn, as a recordist levels a take: the render's
    # active RMS is the preset's, unless that would put its peak over the
    # preset's ceiling, then the peak is at the ceiling. One static gain per
    # render, no limiter: the dynamics within the render are untouched.
    g_p = float(p.get("gain", 1.0)) if kind == "whoosh" else float(p.get("rms", core.REF_RMS)) / core.REF_RMS
    a = active_rms(out, sr)
    if a > 1e-12:
        g = core.REF_RMS * g_p / a
        if p.get("ceil"):
            g = min(g, float(p["ceil"]) / max(float(np.abs(out).max()), 1e-30))
        out = out * g
    out = out * level
    if channels == 1:
        return out[0] if out.shape[0] == 1 else out.mean(axis=0)
    if out.shape[0] == 1:
        out = np.repeat(out, 2, axis=0)
    return np.ascontiguousarray(out.T)
