"""Granular engine: sounds made of many small events, with the grains modelled one by one.

Fire crackle, frying, boiling, rain (on the ground, on a surface, on a window),
hail, gravel / snow / leaves footsteps, sand, paper crumple and tear, a plastic
bag, typing, velcro and zippers: each is a stream of small events over (or
without) a continuous bed. Every part of the stream is a fitted statistic of
open recordings (`orb.fit.granular`, `scripts/fit_granular.py`):

grains    a per-family dictionary of *atoms* (k-means prototypes of the grains
          detected in the recordings, `orb.fit.microevents.detect`): the
          spectrum on 24 log bands (50 Hz - 20 kHz, dB re the excess over the
          local background at the grain), its spread from grain to grain, the
          decay (t60: median and spread), attack, tonality with its frequency
          and chirp, the decay of three band groups (under 1 kHz, 1-4 kHz,
          over 4 kHz) re the grain's, its ringing modes (per rank: the share
          of grains that ring, frequency law, energy 8-50 ms after the onset
          re the burst, t60), the atom's share of the grains and its level
          offset. A grain is band-shaped noise, each band group under its own
          attack / exponential-decay envelope, plus for tonal atoms a chirped
          partial and for ringing ones damped partials (glass, metal, key
          caps, bubbles), normalised so that its first 2 ms carry unit
          energy: the grain level law is then the level the detector measures.
arrivals  a point process fitted to the detected onsets: a gamma renewal
          process (inter-onset CV under 1: keyboard, zipper teeth) or a Hawkes
          process with an exponential kernel (rate, branching ratio, decay;
          maximum likelihood) for bursts, both under a slow log-normal rate
          modulation (an Ornstein-Uhlenbeck log-rate, sd and correlation time
          from the counts in 0.25 s windows).
levels    the grain level law: an absolute median `a0` (dB, the detector's
          units) and the law in dB re it: fitted quantiles up to 90 %
          and a generalised Pareto tail above (shape, scale), truncated at the
          largest level seen (at most +30 dB), then scaled by the calibrated
          spread. Heavy tails give the crest of sparse sounds.
bed       the continuous part under the grains: the texture model (`core`
          noise layer: band levels, level distributions, modulation spectra)
          fitted on the recording with its grains taken out (spectral median
          clipping), mixed at the fitted grain-to-bed energy ratio, its
          level distributions scaled by a fitted `depth` so that the bed
          alone shows almost none of the events (they are the grains'). Families
          whose recordings have no bed above their noise floor (typing,
          zippers, velcro, tearing, footsteps) have none.
gestures  (tear, zipper, velcro) one stroke over the whole render: the grain
          rate and the level follow the fitted profiles over the stroke.
steps     (footsteps) a compound: steps at the fitted pace (gamma renewal),
          each with a heel and a toe contact envelope fitted on the median
          step of the recordings; the grains of the surface arrive inside the
          step with the envelope as their intensity, over a band-shaped body
          noise with the step's own spectrum and envelope. A step's level is a
          Gaussian offset (the recordings' step-to-step sd, truncated at
          `STEP_TOP_SD` sd) on its grains and body; the grain level law is the
          residual within a step (the fit takes the step level and the
          envelope coupling out of the detected levels).

After the statistics are fitted, a closed loop (`orb.fit.granular.calibrate`)
renders the preset, measures it with the same detector and thresholds as the
recordings, and corrects the grain rate (event rate), the grain level (median
event level), the level spread (level width and crest factor), the top cut
(`cal["top"]`, dB taken off the loudest level the law can draw: crest factor;
the renders were 5-11 dB peakier than the recordings without it), the clustering
(inter-onset CV) and the bed or step-body level (bed-to-grain energy ratio, by
the same median clipping as the recordings); the iterate with the lowest
event distance is kept, then the bed is capped at the recordings' ratio less
2 dB (lowered, or dropped, until the render is at most there) and the grains
recalibrated with the bed held. `PRESETS[name]["cal"]` holds those factors. The output
gain then brings the render to the reference loudness, lowered so that the
default render peaks at most at 0.4 and a render at the loudest corners of
the controls at most at 0.7: peaks stay bounded without a limiter, and sparse
families stay quiet rather than lose their crest.

Controls (keyword only; an unknown one raises TypeError, one that means nothing
for the family raises TypeError too):

density    grain rate x (default 1, 0-8).
intensity  more of everything: grain rate x intensity, grain levels
           +2 dB per doubling, bed power x intensity (0.1-2).
size       grain scale: atom spectra shift down log2(size) octaves, decays
           x size, grain energy x size (0.25-2).
wetness    0-1 where it means something (fire, footsteps, sand, paper): damps
           the grains above 1 kHz (-4 dB / octave at 1), lengthens them (x 2 at
           1), thins them (rate x (1 - 0.5 wetness)) and raises the bed +4 dB.
pace       footsteps: steps per second x pace (0.25-4).
weight     footsteps: heel and body x weight (+6 dB per doubling on the
           body, +2 dB on the grains), grains per step x sqrt(weight), the
           grain spectra 0.25 octave lower per doubling, heel decay x weight^0.3.
width      stereo spread of the grains (equal-power pan, uniform in
           +-width). Hand-set default per family: the open corpus is mono.
level      linear output gain. bed: False drops the bed.

The hand-set constants are the control mappings above, the stereo width and
the kernel bank size; everything else is fitted. `scripts/eval_granular.py
--cost` measures the render cost on one core (target: at most 0.5x real time)
and the peaks over a grid of extreme controls (target: at most 1, no limiter).
Numpy only: this module runs in Pyodide.
"""

from __future__ import annotations

import numpy as np

from . import core

NB = 24
EDGES = np.geomspace(50.0, 20000.0, NB + 1)
FC = np.sqrt(EDGES[:-1] * EDGES[1:])
LFC = np.log2(FC)
LP = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9)  # level-law quantiles stored below the tail
TAIL = 0.9  # above this probability the level law is the fitted Pareto tail
TOP_P = 1e-6  # the tail stops at this exceedance probability: one grain in a million is the loudest drawn
STEP_TOP_SD = 2.0  # steps: a step's level offset is a Gaussian truncated at this many sd
T60_EDGES = (1000.0, 4000.0)  # decay groups: a grain's noise decays at its own rate below, between and above
T60B_MAX = 3.0  # a group's decay is at most this factor off the grain's
NMODES = 3  # ringing modes per grain at most
RING = (0.008, 0.050)  # s after the onset: the window where the modes are measured and matched
MODE_T60_MAX = 0.8  # s
VARIANTS = 6  # hand: kernels drawn per atom and render
PEAK_MS = 2.0  # a kernel's first 2 ms carry unit energy
MAX_GRAINS = 400_000  # hand: cost guard per render
KINDS = ("bed", "gesture", "steps")
WET_FAMILIES_DOC = "fire, footsteps, sand, paper"
RANGES = {"density": (0.0, 8.0), "intensity": (0.1, 2.0), "size": (0.25, 2.0), "wetness": (0.0, 1.0),
          "pace": (0.25, 4.0), "weight": (0.25, 2.0), "width": (0.0, 1.0)}


def _load_presets():
    from ..fits import granular as fg

    return fg.PRESETS


PRESETS = _load_presets()


def source(name: str) -> tuple[str, ...]:
    """The credit lines (clip ids, uploaders, licences) of a shipped preset."""
    from ..fits import granular as fg

    return fg.provenance(name)


# -- the parts ------------------------------------------------------------------------------


def _ou(rng: np.random.Generator, m: int, fs: float, tau: float) -> np.ndarray:
    """A unit-variance Ornstein-Uhlenbeck process, `m` points at `fs` Hz."""
    a = float(np.exp(-1.0 / max(fs * max(tau, 1e-3), 1e-6)))
    e = rng.standard_normal(m)
    g = np.empty(m)
    g[0] = e[0]
    s = np.sqrt(max(1.0 - a * a, 0.0))
    # a first-order recursion, written as a filter on the innovations
    for i in range(1, m):
        g[i] = a * g[i - 1] + s * e[i]
    return g


def _clock(proc: dict, dur: float, rng: np.random.Generator, env=None, fs: float = 50.0):
    """(grid times, expected-count clock) of the slowly modulated rate: unit
    mean rate, log-normal with the fitted sd and correlation time, times the
    optional envelope `env(t)`."""
    m = max(int(dur * fs) + 2, 4)
    tg = np.arange(m + 1) / fs
    sd, tau = (list(proc.get("mod", (0.0, 1.0))) + [1.0])[:2]
    sd = float(np.clip(sd, 0.0, 2.5))
    lam = np.ones(m)
    if sd > 0:
        lam = np.exp(sd * _ou(rng, m, fs, float(tau)) - 0.5 * sd * sd)
    if env is not None:
        lam = lam * env(tg[:-1] + 0.5 / fs)
    return tg, np.r_[0.0, np.cumsum(lam) / fs]


def arrivals(proc: dict, dur: float, rng: np.random.Generator, mult: float = 1.0, env=None) -> np.ndarray:
    """Onset times (s) of the fitted point process over `dur` s, rate x `mult`."""
    rate = float(proc["rate"]) * float(mult)
    if rate <= 0 or dur <= 0:
        return np.zeros(0)
    tg, L = _clock(proc, dur, rng, env)
    total = L[-1] * rate
    if total > MAX_GRAINS:
        rate *= MAX_GRAINS / total
        total = MAX_GRAINS
    if proc.get("type") == "renewal":
        k = 1.0 / max(float(proc.get("cv", 1.0)), 0.1) ** 2
        cnt = int(total * 1.3 + 4 * np.sqrt(total) + 8)
        gaps = rng.gamma(k, 1.0 / k, cnt)
        u = np.cumsum(gaps) - gaps[0] * rng.uniform()
        u = u[(u >= 0) & (u < total)]
        return np.interp(u / rate, L, tg)
    nb = float(np.clip(proc.get("n", 0.0), 0.0, 0.95))
    beta = max(float(proc.get("beta", 50.0)), 1e-3)
    imm = np.sort(rng.uniform(0.0, total * (1.0 - nb), rng.poisson(total * (1.0 - nb))))
    t = [np.interp(imm / (rate * (1.0 - nb)), L, tg)] if len(imm) else [np.zeros(0)]
    gen = t[0]
    for _ in range(40):
        if nb <= 0 or not len(gen):
            break
        kids = rng.poisson(nb, len(gen))
        if not kids.any():
            break
        gen = np.repeat(gen, kids) + rng.exponential(1.0 / beta, int(kids.sum()))
        gen = gen[gen < dur]
        t.append(gen)
    out = np.sort(np.concatenate(t))
    return out[out < dur]


def _tail(lev: dict, v):
    """The Pareto tail of the level law at conditional probability `v`,
    capped at `TOP_P`: dB above the top stored quantile."""
    v = np.minimum(v, 1.0 - TOP_P / (1.0 - TAIL))
    xi, sc = float(lev["xi"]), max(float(lev["sc"]), 1e-3)
    return -sc * np.log1p(-v) if abs(xi) < 1e-4 else sc / xi * ((1.0 - v) ** (-xi) - 1.0)


def levels(lev: dict, rng: np.random.Generator, m: int, spread: float = 1.0) -> np.ndarray:
    """`m` grain levels (dB re the median) from the fitted law."""
    u = rng.uniform(0.0, 1.0, m)
    q = np.asarray(lev["q"], dtype=float)
    lo, hi = float(lev["lo"]), float(lev["hi"])
    out = np.interp(u, (0.0,) + LP, np.r_[lo, q])
    up = u > TAIL
    if up.any():
        out[up] = q[-1] + _tail(lev, (u[up] - TAIL) / (1.0 - TAIL))
    # clipped, then spread: clipping after the spread piled every grain above hi / spread at hi
    return np.clip(out, lo, hi) * float(spread)


def level_top(lev: dict, spread: float = 1.0, cut: float = 0.0) -> float:
    """The loudest level (dB re the median) `levels` can draw: the tail at
    `TOP_P`, clipped at `hi`, scaled by `spread`; less `cut` (the calibrated
    top cut, `cal["top"]`, which the render applies), never under the median."""
    top = float(lev["q"][-1]) + float(_tail(lev, 1.0))
    top = float(np.clip(top, float(lev["lo"]), float(lev["hi"]))) * float(spread)
    return max(top - float(cut), 0.0) if cut > 0 else top


def step_top(lev: dict, spread: float, sd_db: float, cut: float = 0.0) -> float:
    """The loudest grain level of a step (dB re the median, before the
    envelope coupling and the weight term): the grain law's top (less the
    top cut) plus the largest step offset (the Gaussian is truncated at
    `STEP_TOP_SD` sd). The grain law of steps is the residual within a step
    (the step-to-step level and the envelope are taken out in the fit), so
    the two add."""
    return level_top(lev, spread, cut) + STEP_TOP_SD * float(sd_db)


def group_masks(f: np.ndarray) -> np.ndarray:
    """(groups, len(f)): smooth crossover weights (half an octave) of the
    decay groups split at `T60_EDGES`; they sum to 1 at every frequency."""
    lf = np.log2(np.maximum(np.asarray(f, dtype=float), 1.0))
    u = [np.clip((lf - np.log2(e)) / 0.5 + 0.5, 0.0, 1.0) for e in T60_EDGES]
    out, rest = [], np.ones_like(lf)
    for v in u:
        out.append(rest * (1.0 - v))
        rest = rest * v
    out.append(rest)
    return np.stack(out)


def _ring(atom: dict, L: int, sr: int, rng: np.random.Generator, size: float, wet: float, shift_oct: float,
          decay: float, burst: float, t: np.ndarray) -> np.ndarray | None:
    """The ringing modes of one grain (damped partials), each with its fitted
    energy in the `RING` window re the energy `burst` of the grain's burst."""
    md = atom.get("modes")
    if not md:
        return None
    u = rng.uniform()
    y = np.zeros(L)
    r0, r1 = int(RING[0] * sr), min(L, int(RING[1] * sr))
    for p, fm, fsd, db, t6 in md:
        if u >= p:  # the ranks are nested: a grain with the 2nd mode has the 1st
            break
        f0 = float(fm) * 2.0 ** (float(fsd) * rng.standard_normal() - np.log2(size) - shift_oct)
        if not 20.0 < f0 < 0.45 * sr:
            continue
        t60 = float(np.clip(float(t6) * size * decay, 0.005, MODE_T60_MAX))
        env = (1.0 - np.exp(-t / 3e-4)) * 10.0 ** (-3.0 * t / t60)
        s = np.sin(core.TAU * f0 * t + rng.uniform(0, core.TAU)) * env
        em = float(np.sum(s[r0:r1] ** 2))
        if em <= 0 or r1 <= r0:
            continue
        g = float(db) - (4.0 * wet * max(np.log2(f0 / 1000.0), 0.0) if wet > 0 else 0.0)
        y += s * np.sqrt(10.0 ** (g / 10.0) * burst / em)
    return y


def _shape_db(spec, sd, f: np.ndarray, rng, shift_oct: float, wet: float) -> np.ndarray:
    s = np.asarray(spec, dtype=float)
    if sd > 0:
        j = rng.normal(0.0, sd, NB)
        s = s + np.convolve(np.r_[j[0], j, j[-1]], (0.25, 0.5, 0.25), mode="valid")
    lf = np.log2(np.maximum(f, 1.0)) + shift_oct
    g = np.interp(lf, LFC, s, left=s[0], right=s[-1])
    g = g - 24.0 * np.clip(LFC[0] - lf, 0.0, None) - 24.0 * np.clip(lf - LFC[-1], 0.0, None)
    if wet > 0:
        g = g - 4.0 * wet * np.clip(np.log2(np.maximum(f, 1.0) / 1000.0), 0.0, None)
    return g


def kernel(atom: dict, sr: int, rng: np.random.Generator, size: float = 1.0, wet: float = 0.0,
           shift_oct: float = 0.0, decay: float = 1.0) -> np.ndarray:
    """One grain of `atom`: unit energy in its first `PEAK_MS` ms."""
    t60m, t60s = atom["t60"]
    t60 = float(np.clip(t60m * 10.0 ** (t60s * rng.standard_normal()) * size * (1.0 + wet) * decay, 0.002, 1.5))
    att = float(np.clip(atom.get("att", 0.0005), 5e-5, 0.05))
    tb = atom.get("t60b")
    tbm = float(max(tb)) if tb else 1.0
    L = int((t60 * tbm + 3.0 * att) * sr) + 16
    if atom.get("modes"):
        L = max(L, int(max(m[4] for m in atom["modes"]) * size * decay * sr) + 16, int(RING[1] * sr) + 16)
    L = min(L, int(1.6 * sr))
    t = np.arange(L) / sr
    rise = 1.0 - np.exp(-t / att)
    env = rise * 10.0 ** (-3.0 * t / t60)
    nf = core.fast_len(L)
    f = np.fft.rfftfreq(nf, 1.0 / sr)
    g = _shape_db(atom["spec"], float(atom.get("sd", 0.0)), f, rng, float(np.log2(size)) + shift_oct, wet)
    g = 10.0 ** (g / 20.0)
    g[f < 20.0] = 0.0
    g *= np.clip((0.49 * sr - f) / (0.02 * sr), 0.0, 1.0)
    X = np.fft.rfft(rng.standard_normal(nf))
    if tb:
        # each decay group of the noise with its own decay (high bands die sooner in most recordings)
        gm = group_masks(f * 2.0 ** (np.log2(size) + shift_oct))
        y = np.zeros(L)
        for r, m in zip(tb, gm):
            y += np.fft.irfft(X * g * m, nf)[:L] * rise * 10.0 ** (-3.0 * t / (t60 * float(r)))
    else:
        y = np.fft.irfft(X * g, nf)[:L] * env
    ton = float(atom.get("ton", 0.0))
    if ton > 0.02:
        fm, fsd = atom["f"]
        f0 = float(fm) * 2.0 ** (float(fsd) * rng.standard_normal() - np.log2(size) - shift_oct)
        if 20.0 < f0 < 0.45 * sr:
            fi = np.minimum(f0 * 2.0 ** (float(atom.get("chirp", 0.0)) * t), 0.45 * sr)
            s = np.sin(core.TAU * np.cumsum(fi) / sr + rng.uniform(0, core.TAU)) * env
            ey, es = float(np.sqrt(np.sum(y * y))), float(np.sqrt(np.sum(s * s)))
            if ey > 0 and es > 0:
                y = np.sqrt(1.0 - ton) * y / ey + np.sqrt(ton) * s / es
    if atom.get("modes"):
        burst = float(np.sum(y[: int(0.0065 * sr)] ** 2))
        ring = _ring(atom, L, sr, rng, size, wet, shift_oct, decay, burst, t)
        if ring is not None:
            y = y + ring
    k = min(L, max(8, int(PEAK_MS * 1e-3 * sr)))
    pk = float(np.sqrt(np.sum(y[: k + int(3 * att * sr)] ** 2)))
    y = y / max(pk, 1e-12)
    e = min(L // 4, max(4, int(0.001 * sr)))
    y[-e:] *= np.linspace(1.0, 0.0, e)
    return y


def bank(atoms: list, sr: int, rng: np.random.Generator, size: float = 1.0, wet: float = 0.0,
         shift_oct: float = 0.0, decay: float = 1.0, variants: int = VARIANTS) -> list[list[np.ndarray]]:
    return [[kernel(a, sr, rng, size, wet, shift_oct, decay) for _ in range(variants)] for a in atoms]


def place(out: np.ndarray, kernels: list[list[np.ndarray]], idx: np.ndarray, which: np.ndarray, var: np.ndarray,
          amp: np.ndarray, pan: np.ndarray) -> None:
    """Add every grain into `out` (channels x samples) at sample `idx`."""
    chans, N = out.shape
    if chans == 2:
        gl = np.cos((pan + 1.0) * np.pi / 4.0) * np.sqrt(2.0) * amp
        gr = np.sin((pan + 1.0) * np.pi / 4.0) * np.sqrt(2.0) * amp
        gains = (gl, gr)
    else:
        gains = (amp,)
    for k, vs in enumerate(kernels):
        for v, h in enumerate(vs):
            sel = np.nonzero((which == k) & (var == v))[0]
            if not len(sel):
                continue
            L = len(h)
            step = max(1, 3_000_000 // L)
            for c0 in range(0, len(sel), step):
                s = sel[c0 : c0 + step]
                pos = (idx[s][:, None] + np.arange(L)[None, :]).ravel()
                keep = pos < N
                for c in range(chans):
                    w = (gains[c][s][:, None] * h[None, :]).ravel()
                    out[c] += np.bincount(pos[keep], weights=w[keep], minlength=N)[:N]


def _env_fn(points, dur: float):
    """A profile over normalised time (len(points) values at bin centres) as a function of t."""
    p = np.asarray(points, dtype=float)
    x = (np.arange(len(p)) + 0.5) / len(p)
    return lambda t: np.interp(np.asarray(t) / max(dur, 1e-9), x, p)


def step_env(st: dict, t: np.ndarray, weight: float = 1.0) -> np.ndarray:
    """Energy envelope of one step (heel + toe contacts), peak about 1."""
    ah, ath, dh = st["heel"]
    at, dt, att, dtt = st["toe"]
    dh = dh * weight**0.3
    th = np.maximum(t, 0.0)
    tt = np.maximum(t - dt, 0.0)
    e = ah * (1.0 - np.exp(-th / max(ath, 1e-4))) * np.exp(-th / max(dh, 1e-4)) * (t >= 0)
    e = e + at * (1.0 - np.exp(-tt / max(att, 1e-4))) * np.exp(-tt / max(dtt, 1e-4)) * (t >= dt)
    return e


def _bed(p: dict, n: int, sr: int, rng, crng, channels: int) -> np.ndarray:
    b = p["bed"]
    y = core.render_texture(b["tex"], n, sr, rng, crng=crng, layers=("noise",), channels=channels,
                            depth=float(b.get("depth", 1.0)))
    y = np.asarray(y, dtype=float)
    return (y.T if channels == 2 else y[None, :]) * float(b["g"])


def _noise_shaped(spec, n: int, sr: int, rng, shift_oct: float, wet: float) -> np.ndarray:
    nf = core.fast_len(n)
    f = np.fft.rfftfreq(nf, 1.0 / sr)
    g = 10.0 ** (_shape_db(spec, 0.0, f, rng, shift_oct, wet) / 20.0)
    g[f < 20.0] = 0.0
    g *= np.clip((0.49 * sr - f) / (0.02 * sr), 0.0, 1.0)
    y = np.fft.irfft(np.fft.rfft(rng.standard_normal(nf)) * g, nf)[:n]
    return y / max(float(np.sqrt(np.mean(y * y))), 1e-12)


# -- the engine contract ----------------------------------------------------------------------


def _check(name: str, v, family: str):
    lo, hi = RANGES[name]
    v = float(v)
    if not (lo <= v <= hi) or not np.isfinite(v):
        raise ValueError(f"granular {family}: {name}={v} outside [{lo}, {hi}]")
    return v


def render(name_or_params, n: int, sr: int, rng: np.random.Generator, *, crng: np.random.Generator | None = None,
           channels: int = 2, level: float = 1.0, density: float = 1.0, intensity: float = 1.0, size: float = 1.0,
           wetness: float | None = None, pace: float | None = None, weight: float | None = None,
           width: float | None = None, bed: bool = True) -> np.ndarray:
    """A granular sound, `n` samples at `sr`: (n, 2), or (n,) with channels=1."""
    p = PRESETS[name_or_params] if isinstance(name_or_params, str) else name_or_params
    fam = p.get("family", "?")
    kind = p.get("kind", "bed")
    if kind not in KINDS:
        raise ValueError(f"granular {fam}: unknown kind {kind!r}")
    if wetness is not None and "wetness" not in p.get("controls", ()):
        raise TypeError(f"granular {fam}: wetness means nothing here (it does for {WET_FAMILIES_DOC})")
    if (pace is not None or weight is not None) and kind != "steps":
        raise TypeError(f"granular {fam}: pace and weight are footstep controls")
    if channels not in (1, 2):
        raise ValueError("channels must be 1 or 2")
    density = _check("density", density, fam)
    intensity = _check("intensity", intensity, fam)
    size = _check("size", size, fam)
    wet = _check("wetness", wetness, fam) if wetness is not None else 0.0
    pace = _check("pace", pace, fam) if pace is not None else 1.0
    weight = _check("weight", weight, fam) if weight is not None else 1.0
    width = _check("width", width if width is not None else p.get("width", 0.6), fam)
    n = int(n)
    crng = crng if crng is not None else rng
    out = np.zeros((channels, n))
    if n <= 0:
        return out[0] if channels == 1 else out.T.copy()
    dur = n / sr
    cal = p.get("cal", {})
    shift = -0.25 * np.log2(weight) if kind == "steps" else 0.0
    kers = bank(p["atoms"], sr, crng, size, wet, shift, 1.0)
    w = np.asarray([a["w"] for a in p["atoms"]], dtype=float)
    w = w / w.sum()
    adb = np.asarray([a.get("db", 0.0) for a in p["atoms"]], dtype=float)
    rate_mult = density * intensity * (1.0 - 0.5 * wet)
    spread = float(cal.get("spread", 1.0))
    cut = float(cal.get("top", 0.0))
    g_db = float(cal.get("grain", 0.0)) + 2.0 * np.log2(intensity) + 10.0 * np.log10(size)

    if kind == "steps":
        st = p["steps"]
        med, cv = st["ioi"]
        k = 1.0 / max(cv, 0.05) ** 2
        ioi = med / pace
        cnt = int(dur / ioi * 1.5) + 4
        gaps = rng.gamma(k, ioi / k, cnt)
        T = float(st.get("first", 0.03)) + np.r_[0.0, np.cumsum(gaps[1:])]
        T = T[T < dur - 0.05]
        tg = np.arange(int(st["len"] * 1000)) / 1000.0
        e = step_env(st, tg, weight)
        cdf = np.cumsum(e)
        cdf = cdf / max(cdf[-1], 1e-12)
        sd = float(st.get("sd_db", 2.0))
        sdb = np.clip(rng.normal(0.0, sd, len(T)), -STEP_TOP_SD * sd, STEP_TOP_SD * sd)
        G = float(st["grains"]) * float(cal.get("rate", 1.0)) * density * intensity * np.sqrt(weight) * (1.0 - 0.5 * wet)
        counts = rng.poisson(G, len(T)) if G > 0 else np.zeros(len(T), int)
        tt = np.concatenate([T[i] + np.interp(rng.uniform(0, 1, c), cdf, tg) for i, c in enumerate(counts)]) if counts.sum() else np.zeros(0)
        owner = np.repeat(np.arange(len(T)), counts)
        lv = np.minimum(levels(p["lev"], rng, len(tt), spread) + (sdb[owner] if len(tt) else 0.0),
                        step_top(p["lev"], spread, sd, cut))
        if len(tt):
            ee = np.interp(tt - T[owner], tg, e)
            lv = lv + float(st.get("couple", 0.5)) * 10.0 * np.log10(np.maximum(ee / max(e.max(), 1e-12), 1e-3))
        lv = lv + 2.0 * np.log2(weight)
        t = tt
        # the body: band-shaped noise under each step's envelope
        body = st.get("body")
        if body is not None and len(T):
            bn = _noise_shaped(body["spec"], n, sr, rng, shift, wet)
            ga = np.zeros(n)
            ts = np.arange(int(st["len"] * sr)) / sr
            es = np.sqrt(np.maximum(step_env(st, ts, weight), 0.0))
            for i, T0 in enumerate(T):
                s0 = int(T0 * sr)
                e1 = min(n, s0 + len(es))
                if s0 < n:
                    ga[s0:e1] += es[: e1 - s0] * 10.0 ** (sdb[i] / 20.0)
            bg = float(body["g"]) * float(cal.get("body", 1.0)) * 10.0 ** (6.0 * np.log2(weight) / 20.0)
            b = bn * ga * bg * 10.0 ** (4.0 * wet / 20.0)
            if channels == 2:
                out += b[None, :]
            else:
                out[0] += b
    else:
        env = None
        lenv = None
        if kind == "gesture":
            gs = p["gest"]
            env = _env_fn(gs["rate"], dur)
            lenv = _env_fn(gs["lev"], dur)
        t = arrivals({**p["proc"], "rate": p["proc"]["rate"] * float(cal.get("rate", 1.0))}, dur, rng, rate_mult, env)
        lv = levels(p["lev"], rng, len(t), spread)
        if cut > 0:
            lv = np.minimum(lv, level_top(p["lev"], spread, cut))
        if lenv is not None and len(t):
            lv = lv + lenv(t)
    m = len(t)
    if m:
        which = rng.choice(len(w), m, p=w)
        var = rng.integers(0, VARIANTS, m)
        # levels are the detector's (dB of peak power over the background, in the
        # recordings' units: RMS 0.1); a kernel has unit energy over k samples
        k = max(8, int(PEAK_MS * 1e-3 * sr))
        amp = 10.0 ** ((float(p["lev"].get("a0", 0.0)) + lv + adb[which] + g_db) / 20.0) * np.sqrt(k)
        pan = rng.uniform(-1.0, 1.0, m) * width
        idx = np.minimum((t * sr).astype(np.int64), n - 1)
        place(out, kers, idx, which, var, amp, pan)
    if bed and p.get("bed") is not None and kind != "steps":
        y = _bed(p, n, sr, rng, crng, channels) * np.sqrt(intensity) * 10.0 ** (4.0 * wet / 20.0)
        if kind == "gesture":
            y = y * 10.0 ** (lenv(np.arange(n) / sr) / 20.0)[None, :]
        out += y * float(cal.get("bed", 1.0))
    out *= float(p["gain"]) * float(level)
    e = min(n, max(2, int(0.002 * sr)))
    out[:, :e] *= np.linspace(0.0, 1.0, e)
    e = min(n, max(2, int(0.01 * sr)))
    out[:, -e:] *= np.linspace(1.0, 0.0, e)
    return out[0] if channels == 1 else out.T.copy()
