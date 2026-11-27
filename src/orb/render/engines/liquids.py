"""Liquids engine: drops, drips, pours, splashes, bubbles, boiling, flow, filling, flushing.

Almost every sound a liquid makes is the sound of air in it. A bubble that is
born, or pinched off, rings at its Minnaert resonance (Minnaert 1933)

    f0 = (1 / 2 pi r) sqrt(3 gamma p0 / rho)  ~  3.26 / r  Hz  (r in metres: 3.3 kHz at 1 mm)

and dies away at the rate of its thermal, viscous and radiation losses,
which van den Doel (2005) writes as

    d(r) = 0.13 / r + 0.0072 r^-3/2   (1/s)

while its pitch rises as it nears the surface, f(t) = f0 (1 + xi d t)
(van den Doel 2005; the strong rise of a drop's "plink" is the entrained
bubble of the impact cavity, Pumphrey & Elmore 1990, Prosperetti & Oguz
1993). A stream, a tap or a boil is a population of such bubbles (Moss et al.
2010: the radius distribution and the rate set what one hears) over the
broadband noise of the turbulent flow and of the surface; Zheng & James
(2009) show the same parts in their simulated splashes. This engine renders
those parts and fits every number of them on open recordings
(`orb.fit.liquids`, `scripts/fit_liquids.py`):

bubbles   a point process (Poisson, its log-rate a slow Ornstein-Uhlenbeck
          process: bursts) of bubbles with a log-normal radius
          distribution (fitted from the frequencies of the tonal events the
          detector finds, by Minnaert's law), van den Doel's damping times a
          fitted factor `kd` (the room, the vessel and the recording chain
          lump into it), a fitted rise factor `xi`, a level law in the
          radius (`alpha`: dB per doubling of radius / 6.02) with a fitted
          spread, and, in the fitted share, broadband "splats" (the
          non-tonal micro-events: droplets hitting the surface) with their
          own fitted spectrum and decay.
bed       the broadband part: noise with the fitted 40-band ERB spectrum, in
          eight frequency groups whose levels move with fitted slow (an OU
          process, correlation time `ts`, shared across groups by `rho`)
          and fast (2-20 Hz: the flutter of a flow) modulation.
drops     (drips) impacts at a renewal process (a leaky tap is a relaxation
          oscillator: a regular period with a fitted spread) or Poisson: a
          contact tick (fitted 24-band spectrum and decay) and, with the
          fitted probability, the entrained bubble a few ms later (its own
          radius law and rise: the plink).
shape     (splash, flush, pour, fill) the level of every group follows a
          fitted envelope over the event (absolute log-spaced time for a
          splash, normalised time for the longer gestures) and so does the
          bubble rate.
vessel    (pour, fill) the air column over the liquid is a quarter-wave
          resonator, f1 = c / 4 (L + 0.61 a), whose length L shrinks as the
          vessel fills: the rising pitch of a filling glass. Its odd modes
          (1, 3, 5) shape the sound with the fitted gain and Q; the start
          and end frequencies are fitted on the recordings' rising ridge.

After the statistics are fitted, a closed loop renders each prototype,
measures it with the same detector and thresholds as its recording, and
corrects the bubble rate and level, the bed spectrum, the modulation depths
and the envelopes (`orb.fit.liquids.calibrate`).

Controls (keyword only; unknown ones raise TypeError, and so does one that
means nothing for the family):

size      bubble and drop radius x size (pitch / size), longer rings and
          tails; a splash: a bigger object (lower, longer).
rate      event rate x rate (drops, bubbles: 0-8).
flow      flowing families (stream, trickle, tap, bath, shower, drain, pour,
          fill, flush): bubble rate x flow, bed power (0.1-4).
heat      boiling: 0 simmer .. 1 rolling boil, along the fitted relation
          between the rate and the size of the bubbles across recordings
          (default: the median recording, 0.5).
fill      pour / fill: start and end fill level of the vessel (0-0.97);
fill_to   defaults from the fit.
vessel    pour / fill: vessel height x vessel (0.25-4).
width     stereo spread of the events (hand-set default 0.6; corpus is mono).
vary      0..1 scale of the prototype-to-prototype variation (1 = as fitted).
proto     pick one prototype (default: drawn with `crng`).
loop      continuous families: the output is exactly periodic in n samples.
level     linear output gain (before the guard).
guard     False: no peak guard (the fit and the eval measure the raw render).

The controls mostly change the character; the loudness follows gently
(`gentle_db`, hand-set `LOUD`): under 1 a control's energy goes as the
control (half the flow, half the power), over 1 as control ** LOUD (four
times the flow: +2.4 dB, not +6). Over 1 the events get quieter one by one
as they get denser (rate, flow) or longer (size: a ring of a bigger bubble
decays slower, by van den Doel's damping; a tick's or a splat's tail is
size ** 0.5 longer), so that the layer's energy follows the same law. The
default (every control 1) is the fitted sound; more water is always louder.

Peak guard (`guard`, default on): a render whose peak is over `CEILING`
is scaled down as a whole by one constant (no time-varying gain, no
limiter; deterministic; never louder). The fit's gain keeps the default and
its +-1 sd spreads under the ceiling (`orb.fit.liquids.set_gain`), so the
guard only acts at the far corners of the controls.

Levels of the events are drawn from a two-piece normal (the fitted spread
under and over the median, `asd` and `asu`: the detected levels of a
recording are skewed), clipped at 2.5 sd. Every prototype carries its own
output trim `g` (dB, set by the fit: the prototypes of a family play at one
loudness), its own spreads `var` (of the clips of its cluster) and is drawn
with the fitted share of the clips it stands for (`weights`).

Hand-set constants: the control mappings above (`LOUD`), the guard's
`CEILING`, the stereo width and coherence, the kernel bank resolution, the
vessel's assumed end correction (0.15 of its height) and start fill (5 %);
everything else is fitted.
Numpy only: this module runs in Pyodide.
"""

from __future__ import annotations

import numpy as np

from . import core

TAU = core.TAU
C_MINNAERT = 3.26  # f0 * r (m/s) of an air bubble in water at one atmosphere
C_AIR = 343.0
REF_RMS = core.REF_RMS
GROUP_EDGES = (250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 14000.0)  # crossovers of the 8 groups
NG = len(GROUP_EDGES) + 1
NB = 24  # log bands of the tick / splat spectra (50 Hz - 20 kHz)
FC24 = np.sqrt(np.geomspace(50.0, 20000.0, NB + 1)[:-1] * np.geomspace(50.0, 20000.0, NB + 1)[1:])
ENV_RATE = 200.0  # Hz, the grid of the modulation and shape envelopes
ZCLIP = 2.5  # sd: the level draws of the events, and the surges of the bed's modulation, are clipped here
R_MIN, R_MAX = 0.12e-3, 25e-3  # m: bubbles outside this range are not drawn
KER_STEP = 1.0 / 24.0  # octaves of radius between the kernels of the bank
MAX_EVENTS = 300_000  # cost guard per render
VESSEL_END = 0.15  # hand: end correction of the vessel mouth, x its height
VESSEL_START = 0.05  # hand: fill level at which a fitted pour began
LOUD = 0.4  # hand: over 1, a control's energy goes as control ** LOUD (size 4, flow 4: +2.4 dB; rate 8: +3.6 dB)
CEILING = 0.95  # hand: the peak guard scales a render down to this peak (about -0.4 dBFS)
KINDS = ("bed", "shaped", "drops")
RANGES = {"size": (0.25, 4.0), "rate": (0.0, 8.0), "flow": (0.1, 4.0), "heat": (0.0, 1.0), "fill": (0.0, 0.97),
          "fill_to": (0.0, 0.97), "vessel": (0.25, 4.0), "width": (0.0, 1.0), "vary": (0.0, 1.0),
          "level": (0.0, 16.0)}
FLOWING = ("stream", "trickle", "tap_running", "bathtub", "shower", "drain", "pour", "fill", "toilet_flush")


def _load_presets():
    from ..fits import liquids as fl

    return fl.PRESETS


PRESETS = _load_presets()


def source(name: str) -> tuple[str, ...]:
    """The credit lines (clip ids, uploaders, licences) of a shipped preset."""
    from ..fits import liquids as fl

    return fl.provenance(name)


# -- physics -----------------------------------------------------------------------------------


def minnaert(r):
    """Resonance (Hz) of a bubble of radius `r` (m)."""
    return C_MINNAERT / np.asarray(r, dtype=float)


def radius_of(f):
    """Radius (m) of the bubble that rings at `f` Hz."""
    return C_MINNAERT / np.asarray(f, dtype=float)


def damping(r, kd: float = 1.0):
    """Decay rate (1/s, amplitude e^-d t) of a bubble of radius `r` (m): van den Doel (2005)."""
    r = np.asarray(r, dtype=float)
    return float(kd) * (0.13 / r + 0.0072 * r**-1.5)


# -- the loudness law of the controls ------------------------------------------------------------


def gentle_db(x: float) -> float:
    """dB of the energy a control `x` (size, rate, flow) gives: 10 log10(x) up to 1, LOUD times it over 1."""
    x = max(float(x), 1e-12)
    return float(10.0 * np.log10(x) * (1.0 if x <= 1.0 else LOUD))


def per_event_db(x: float) -> float:
    """dB per event that keeps `x` times as many events at `gentle_db(x)`: 0 up to 1."""
    x = float(x)
    return 0.0 if x <= 1.0 else float(-(1.0 - LOUD) * 10.0 * np.log10(x))


def _tail_energy(t60: float) -> float:
    """Energy of a `noise_kernel` decaying in `t60` s (its first 3 ms at unit RMS)."""
    k = 0.003
    a = 3.0 * np.log(10.0) / float(np.clip(t60, 0.001, 2.0))
    return float(k / -np.expm1(-2.0 * a * k))


def tail_size_db(size: float, t60: float) -> float:
    """dB per tick / splat of median decay `t60` s at `size`: up to 1, 10 log10(size); over it, the
    energy at `gentle_db(size)` (its tail is size ** 0.5 longer)."""
    size = float(size)
    if size <= 1.0:
        return float(10.0 * np.log10(size))
    return float(LOUD * 10.0 * np.log10(size) - 10.0 * np.log10(_tail_energy(t60 * size**0.5) / _tail_energy(t60)))


def ring_size_db(lr: float, size: float) -> float:
    """dB per bubble of median log radius `lr` (m, before `size`) at `size`: up to 1, 10 log10(size);
    over it, the energy at `gentle_db(size)` (a bigger bubble rings longer, by `damping`)."""
    size = float(size)
    if size <= 1.0:
        return float(10.0 * np.log10(size))
    r = float(np.exp(lr))
    return float(LOUD * 10.0 * np.log10(size) + 10.0 * np.log10(float(damping(r * size) / damping(r))))


def column_f(length: float, end: float) -> float:
    """First resonance (Hz) of an air column `length` m long over the liquid, closed by it, with mouth end correction `end`."""
    return C_AIR / (4.0 * max(length + end, 1e-4))


# -- kernels -----------------------------------------------------------------------------------


def bubble_kernel(r: float, sr: int, xi: float, kd: float, att: float = 0.5) -> np.ndarray | None:
    """One bubble of radius `r` (m), peak about 1: a damped sinusoid at
    Minnaert's frequency rising as f0 (1 + xi d t), from zero phase, with a
    raised-cosine onset `att` cycles long (no click)."""
    f0 = float(minnaert(r))
    if not 20.0 < f0 < 0.45 * sr:
        return None
    d = float(damping(r, kd))
    L = int(min(7.0 / d, 1.5) * sr) + 8
    t = np.arange(L) / sr
    f = np.minimum(f0 * (1.0 + float(xi) * d * t), 0.47 * sr)
    y = np.sin(TAU * np.cumsum(f) / sr - TAU * f[0] / sr) * np.exp(-d * t)
    k = max(4, int(att * sr / f0))
    if k < L:
        y[:k] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(k) / k)
    e = min(L // 4, max(4, int(0.002 * sr)))
    y[-e:] *= np.linspace(1.0, 0.0, e)
    return y


def _spec_gain(spec_db, f: np.ndarray, shift_oct: float = 0.0) -> np.ndarray:
    """Linear gain per frequency of a 24-band spectrum (dB) moved up by `shift_oct` octaves."""
    s = np.asarray(spec_db, dtype=float)
    lf = np.log2(np.maximum(f, 1.0)) - shift_oct
    l24 = np.log2(FC24)
    g = np.interp(lf, l24, s, left=s[0], right=s[-1])
    g = g - 24.0 * np.clip(l24[0] - lf, 0.0, None) - 24.0 * np.clip(lf - l24[-1], 0.0, None)
    return 10.0 ** (g / 20.0)


def noise_kernel(spec_db, t60: float, sr: int, rng: np.random.Generator, att: float = 0.0003,
                 shift_oct: float = 0.0) -> np.ndarray:
    """A burst of noise with the 24-band spectrum `spec_db`, attack `att` s and
    decay `t60` s; its first 3 ms carry unit RMS (the detector's view of a
    peak)."""
    t60 = float(np.clip(t60, 0.001, 2.0))
    L = int((t60 * 1.1 + 4.0 * att) * sr) + 16
    nf = core.fast_len(L)
    f = np.fft.rfftfreq(nf, 1.0 / sr)
    g = _spec_gain(spec_db, f, shift_oct)
    g[f < 20.0] = 0.0
    g *= np.clip((0.49 * sr - f) / (0.02 * sr), 0.0, 1.0)
    y = np.fft.irfft(np.fft.rfft(rng.standard_normal(nf)) * g, nf)[:L]
    t = np.arange(L) / sr
    y *= (1.0 - np.exp(-t / att)) * 10.0 ** (-3.0 * t / t60)
    k = min(L, int(0.003 * sr))
    y /= max(float(np.sqrt(np.mean(y[:k] ** 2))), 1e-12)
    e = min(L // 4, max(4, int(0.001 * sr)))
    y[-e:] *= np.linspace(1.0, 0.0, e)
    return y


# -- the bed: band noise in eight groups -------------------------------------------------------


def group_masks(f: np.ndarray, width: float = 0.25) -> np.ndarray:
    """(NG, len(f)) amplitude masks whose squares sum to one: the eight groups,
    with raised-cosine crossovers `width` octaves wide."""
    lf = np.log2(np.maximum(f, 1.0))
    steps = [np.sin(0.5 * np.pi * np.clip((lf - np.log2(e)) / width + 0.5, 0.0, 1.0)) ** 2 for e in GROUP_EDGES]
    c = [np.ones_like(f)] + steps + [np.zeros_like(f)]
    return np.sqrt(np.maximum(np.array([c[g] - c[g + 1] for g in range(NG)]), 0.0))


def psd_of(lv, f: np.ndarray) -> np.ndarray:
    """Power per rfft bin from 40 ERB band powers (dB): each band spread over
    its own half-cosine window (core.Bank's), so that independent bands add
    up to the band powers."""
    fc = core.band_centers(len(lv))
    e = core.hz_to_erb(f)
    ec = core.hz_to_erb(fc)
    de = ec[1] - ec[0]
    P = 10.0 ** (np.asarray(lv, dtype=float) / 10.0)
    S = np.zeros(len(f))
    for b in range(len(lv)):
        u = (e - ec[b]) / de
        w = np.where(np.abs(u) < 1.0, np.cos(0.5 * np.pi * np.clip(u, -1.0, 1.0)) ** 2, 0.0)
        if b == 0:
            w = np.where(u < 0.0, np.clip((f - 20.0) / 10.0, 0.0, 1.0), w)
        if b == len(lv) - 1:
            w = np.where(u > 0.0, np.clip((21500.0 - f) / 1000.0, 0.0, 1.0), w)
        sw = float(w.sum())
        if sw > 0:
            S += P[b] * w / sw
    return S


def _gp(rng: np.random.Generator, M: int, fs: float, kind: str, a: float, b: float = 0.0) -> np.ndarray:
    """A unit-variance Gaussian process on a periodic grid of M points at fs Hz:
    'ou' (Lorentzian spectrum, correlation time a s) or 'band' (flat from a to b Hz)."""
    if M < 4:
        return np.zeros(M)
    nu = np.fft.rfftfreq(M, 1.0 / fs)
    if kind == "ou":
        S = 1.0 / (1.0 + (TAU * nu * max(a, 1e-3)) ** 2)
    else:
        S = ((nu >= a) & (nu <= b)).astype(float)
    S[0] = 0.0
    if not S.any():
        return np.zeros(M)
    Z = (rng.standard_normal(len(nu)) + 1j * rng.standard_normal(len(nu))) * np.sqrt(S)
    g = np.fft.irfft(Z, M)
    sd = float(np.std(g))
    return g / sd if sd > 0 else g


def _to_samples(g: np.ndarray, N: int) -> np.ndarray:
    """Periodic linear interpolation of an M-point envelope onto N samples."""
    M = len(g)
    if M == 0:
        return np.zeros(N)
    pos = np.arange(N) * (M / N)
    i0 = np.floor(pos).astype(np.int64)
    fr = pos - i0
    return g[i0 % M] * (1.0 - fr) + g[(i0 + 1) % M] * fr


def mod_envelopes(mod: dict, N: int, sr: int, rng: np.random.Generator, depth: float = 1.0) -> np.ndarray:
    """(NG, M) dB level of each group: slow OU part (shared by `rho`) + fast 2-20 Hz part."""
    M = max(4, int(round(N / sr * ENV_RATE)))
    fs = M * sr / N
    s = np.asarray(mod.get("s", [0.0] * NG), dtype=float) * depth
    fa = np.asarray(mod.get("f", [0.0] * NG), dtype=float) * depth
    ts = float(mod.get("ts", 1.0))
    rho = float(np.clip(mod.get("rho", 0.0), 0.0, 0.99))
    com = _gp(rng, M, fs, "ou", ts)
    comf = _gp(rng, M, fs, "band", 2.0, 20.0)
    rf = float(np.clip(mod.get("rf", 0.0), 0.0, 0.99))
    out = np.zeros((NG, M))
    for g in range(NG):
        own = _gp(rng, M, fs, "ou", ts)
        ownf = _gp(rng, M, fs, "band", 2.0, 20.0)
        out[g] = (s[g] * (np.sqrt(rho) * com + np.sqrt(1.0 - rho) * own)
                  + fa[g] * (np.sqrt(rf) * comf + np.sqrt(1.0 - rf) * ownf))
        # the surges are clipped at ZCLIP sd, as the event levels are: with a deep slow
        # modulation the loudest moment of a render is otherwise a matter of luck (a +3 sd
        # excursion of 12 dB is +36 dB), so its peak; the dips (the gaps) are left as drawn
        out[g] = np.minimum(out[g], ZCLIP * float(np.hypot(s[g], fa[g])))
    return out


def bed(lv, mod: dict, N: int, sr: int, rng: np.random.Generator, channels: int, coh: float = 0.5,
        shape: np.ndarray | None = None, tilt: float = 0.0, depth: float = 1.0) -> np.ndarray:
    """(channels, N) bed noise, periodic in N. `shape` (NG, N) dB is the
    event envelope of each group (shaped families)."""
    f = np.fft.rfftfreq(N, 1.0 / sr)
    S = psd_of(np.asarray(lv, dtype=float) + tilt * np.log2(core.band_centers(len(lv)) / 1000.0), f)
    S[f < 20.0] = 0.0
    amp = np.sqrt(S) * (N / 2.0)
    masks = group_masks(f)
    env = mod_envelopes(mod, N, sr, rng, depth)
    Z1 = rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))
    Z2 = rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f)) if channels == 2 else None
    out = np.zeros((channels, N))
    for g in range(NG):
        if not masks[g].any():
            continue
        e_db = _to_samples(env[g], N)
        if shape is not None:
            e_db = e_db + shape[g]
        a = 10.0 ** (e_db / 20.0)
        # unit mean power of the modulation itself (the shape carries its own level)
        a /= max(float(np.sqrt(np.mean(10.0 ** (_to_samples(env[g], N) / 10.0)))), 1e-12)
        x1 = np.fft.irfft(Z1 * amp * masks[g], N)
        out[0] += x1 * a
        if channels == 2:
            x2 = np.fft.irfft((coh * Z1 + np.sqrt(1.0 - coh * coh) * Z2) * amp * masks[g], N)
            out[1] += x2 * a
    return out


# -- events ------------------------------------------------------------------------------------


def poisson_times(rng: np.random.Generator, dur: float, rate: float, burst=(0.0, 1.0), prof=None) -> np.ndarray:
    """Onsets (s) over [0, dur): Poisson at `rate`, its log-rate an OU process
    (sd, correlation time `burst`), times an optional intensity profile
    `prof(t)` (mean 1 over the render)."""
    if rate <= 0 or dur <= 0:
        return np.zeros(0)
    fs = 100.0
    M = max(int(dur * fs) + 1, 4)
    sd, tau = float(burst[0]), float(burst[1])
    lam = np.ones(M)
    if sd > 0:
        lam = np.exp(sd * _gp(rng, M, M / dur, "ou", tau) - 0.5 * sd * sd)
    tg = (np.arange(M) + 0.5) * dur / M
    if prof is not None:
        lam = lam * prof(tg)
    Lc = np.r_[0.0, np.cumsum(lam)] * (dur / M)
    total = Lc[-1] * rate
    if total > MAX_EVENTS:
        rate *= MAX_EVENTS / total
        total = MAX_EVENTS
    k = rng.poisson(total)
    u = np.sort(rng.uniform(0.0, total, k)) / rate
    return np.interp(u, Lc, np.r_[0.0, tg + 0.5 * dur / M])


def renewal_times(rng: np.random.Generator, dur: float, period: float, cv: float) -> np.ndarray:
    """A relaxation oscillator: gamma intervals, mean `period`, spread `cv`, random phase."""
    if period <= 0 or dur <= 0:
        return np.zeros(0)
    k = 1.0 / max(cv, 0.03) ** 2
    cnt = int(dur / period * 1.5) + 6
    g = rng.gamma(k, period / k, cnt)
    t = np.cumsum(g) - g[0] * rng.uniform()
    return t[(t >= 0) & (t < dur)]


def place(out: np.ndarray, kernels: list, idx: np.ndarray, which: np.ndarray, amp: np.ndarray, pan: np.ndarray,
          wrap: bool) -> None:
    """Add every event (kernel `which`, gain `amp`, pan) at sample `idx` into
    `out` (channels x N); with `wrap` the tails go round to the start."""
    chans, N = out.shape
    if chans == 2:
        gains = (np.cos((pan + 1.0) * np.pi / 4.0) * np.sqrt(2.0) * amp, np.sin((pan + 1.0) * np.pi / 4.0) * np.sqrt(2.0) * amp)
    else:
        gains = (amp,)
    order = np.argsort(which, kind="stable")
    w_sorted = which[order]
    cuts = np.searchsorted(w_sorted, np.arange(len(kernels) + 1))
    for k, h in enumerate(kernels):
        sel = order[cuts[k] : cuts[k + 1]]
        if h is None or not len(sel):
            continue
        L = len(h)
        step = max(1, 2_000_000 // L)
        for c0 in range(0, len(sel), step):
            s = sel[c0 : c0 + step]
            pos = (idx[s][:, None] + np.arange(L)[None, :]).ravel()
            if wrap:
                pos = pos % N
                keep = slice(None)
            else:
                keep = pos < N
            for c in range(chans):
                w = (gains[c][s][:, None] * h[None, :]).ravel()
                out[c] += np.bincount(pos[keep], weights=w[keep], minlength=N)[:N]


def _radius_bank(lr_lo: float, lr_hi: float) -> np.ndarray:
    n = max(1, int(np.ceil((lr_hi - lr_lo) / (KER_STEP * np.log(2.0)))) + 1)
    return np.linspace(lr_lo, lr_hi, n)


def two_piece(rng: np.random.Generator, m: int, lo: float, hi: float | None = None) -> np.ndarray:
    """`m` draws (dB about the median) of a two-piece normal: spread `lo`
    under the median, `hi` over it (default `lo`), clipped at `ZCLIP` sd."""
    z = np.clip(rng.standard_normal(m), -ZCLIP, ZCLIP)
    return z * np.where(z > 0.0, float(lo if hi is None else hi), float(lo))


def bubbles(b: dict, out: np.ndarray, sr: int, rng: np.random.Generator, crng: np.random.Generator, *,
            size: float = 1.0, rate: float = 1.0, width: float = 0.6, prof=None, wrap: bool = False,
            gain_db: float = 0.0, times=None, base=None) -> int:
    """Add the bubble population `b` into `out`. Returns the number of events.
    `times` replaces the drawn onsets, `base` (dB per event) the level a0."""
    N = out.shape[1]
    dur = N / sr
    t = poisson_times(rng, dur, float(b["rate"]) * rate, b.get("burst", (0.0, 1.0)), prof) if times is None else times
    m = len(t)
    if not m:
        return 0
    lr_med, lr_sd = float(b["r"][0]) + np.log(size), float(b["r"][1])
    p_ton = float(b.get("ton", 1.0))
    ton = rng.uniform(size=m) < p_ton
    z = np.clip(rng.standard_normal(m), -2.5, 2.5)
    lr = np.clip(lr_med + lr_sd * z, np.log(R_MIN), np.log(R_MAX))
    # the level law: a0 at the median radius, alpha * 6 dB per doubling of the radius
    alpha = float(b.get("alpha", 1.0))
    a0 = float(b["a0"]) if base is None else np.asarray(base, dtype=float)
    lev = (a0 + alpha * 20.0 * np.log10(np.exp(lr - lr_med)) + ring_size_db(float(b["r"][0]), size)
           + two_piece(rng, m, b.get("asd", 3.0), b.get("asu")) + gain_db)
    sp = b.get("splat")
    if sp and (~ton).any() and "a0" in sp:  # splats: their own level
        ns = int((~ton).sum())
        lev[~ton] = (float(sp["a0"]) + two_piece(rng, ns, sp.get("asd", 3.0), sp.get("asu"))
                     + tail_size_db(size, float(sp["t60"][0])) + gain_db)
    amp = 10.0 ** (lev / 20.0)
    pan = rng.uniform(-1.0, 1.0, m) * width
    idx = np.minimum((np.asarray(t) * sr).astype(np.int64), N - 1)
    kers: list = []
    which = np.zeros(m, dtype=np.int64)
    if ton.any():
        grid = _radius_bank(float(lr[ton].min()), float(lr[ton].max()))
        xi, xsd = float(b.get("xi", 0.1)), float(b.get("xsd", 0.0))
        kd = float(b.get("kd", 1.0))
        for g in grid:
            kers.append(bubble_kernel(float(np.exp(g)), sr, max(xi * 2.0 ** (xsd * crng.standard_normal()), 0.0), kd))
        which[ton] = np.clip(np.rint((lr[ton] - grid[0]) / max(grid[1] - grid[0], 1e-9)).astype(np.int64) if len(grid) > 1
                             else 0, 0, len(grid) - 1)
    if (~ton).any() and b.get("splat"):
        sp = b["splat"]
        base = len(kers)
        nv = 8
        tm, tsd = sp["t60"]
        for _ in range(nv):
            t60 = float(tm) * 10.0 ** (float(tsd) * float(np.clip(crng.standard_normal(), -2.0, 2.0))) * size**0.5
            kers.append(noise_kernel(sp["spec"], t60, sr, crng, shift_oct=-np.log2(size)))
        which[~ton] = base + rng.integers(0, nv, int((~ton).sum()))
        amp[~ton] *= 10.0 ** (float(sp.get("db", 0.0)) / 20.0)
    elif (~ton).any():
        amp[~ton] = 0.0
    place(out, kers, idx, which, amp, pan, wrap)
    return m


def drops(d: dict, out: np.ndarray, sr: int, rng: np.random.Generator, crng: np.random.Generator, *,
          size: float = 1.0, rate: float = 1.0, width: float = 0.2, wrap: bool = False, gain_db: float = 0.0) -> int:
    """Add the drop impacts of `d` into `out`: tick + (often) the entrained bubble, both `gain_db` louder."""
    N = out.shape[1]
    dur = N / sr
    pr = d["proc"]
    if pr.get("type") == "renewal":
        t = renewal_times(rng, dur, float(pr["period"]) / max(rate, 1e-6), float(pr["cv"]))
    else:
        t = poisson_times(rng, dur, float(pr["rate"]) * rate, pr.get("burst", (0.0, 1.0)))
    m = len(t)
    if not m:
        return 0
    tk = d["tick"]
    nv = 8
    tm, tsd = tk["t60"]
    kers = [noise_kernel(tk["spec"], float(tm) * 10.0 ** (float(tsd) * float(np.clip(crng.standard_normal(), -2, 2))) * size**0.5,
                         sr, crng, att=float(tk.get("att", 0.0002)), shift_oct=-0.5 * np.log2(size)) for _ in range(nv)]
    lev_m, lev_sd = d["lev"]
    tick_db = tail_size_db(size, float(tm))
    lev = float(lev_m) + two_piece(rng, m, lev_sd, d.get("lsu")) + tick_db + gain_db
    pan_c = (crng.uniform(-1.0, 1.0) * width) if d.get("fixed_pan", True) else 0.0
    pan = np.clip(pan_c + rng.normal(0.0, 0.1 * width, m), -1.0, 1.0)
    idx = np.minimum((np.asarray(t) * sr).astype(np.int64), N - 1)
    place(out, kers, idx, rng.integers(0, nv, m), 10.0 ** (lev / 20.0), pan, wrap)
    b = d.get("bub")
    if b and float(d.get("p", 0.0)) > 0:
        hit = rng.uniform(size=m) < float(d["p"])
        if hit.any():
            dl_m, dl_sd = d.get("delay", (0.004, 0.3))
            dl = float(dl_m) * 10.0 ** (float(dl_sd) * np.clip(rng.standard_normal(int(hit.sum())), -2, 2)) * size**0.5
            tb = np.minimum(np.asarray(t)[hit] + dl, dur - 1.0 / sr)
            # each bubble follows its own drop's level, plus the fitted bubble-over-tick gap; its
            # own spread is what is left of the bubbles' spread (the drops' spread is in `lev`)
            asd = float(np.sqrt(max(float(b.get("asd", 3.0)) ** 2 - float(lev_sd) ** 2, 1.0)))
            asu = float(np.sqrt(max(float(b.get("asu", b.get("asd", 3.0))) ** 2 - float(d.get("lsu", lev_sd)) ** 2, 1.0)))
            bb = {**b, "rate": 1.0, "ton": 1.0, "asd": asd, "asu": asu}
            sub = np.zeros_like(out)
            bubbles(bb, sub, sr, rng, crng, size=size, width=0.0, wrap=wrap, times=tb,
                    # (`lev` holds the tick's size law; `bubbles` adds the ring's)
                    base=lev[hit] + float(d.get("gap", 0.0)) - tick_db)
            if out.shape[0] == 2:  # at the drop's position
                pc = float(np.mean(pan[hit]))
                sub[0] *= np.cos((pc + 1.0) * np.pi / 4.0) * np.sqrt(2.0)
                sub[1] *= np.sin((pc + 1.0) * np.pi / 4.0) * np.sqrt(2.0)
            out += sub
    return m


# -- shapes and the vessel ---------------------------------------------------------------------


def shape_fn(sh: dict, dur: float):
    """(t -> (NG, len(t)) dB group envelope, t -> bubble-rate factor) of a shaped family."""
    lv = np.asarray(sh["lv"], dtype=float)  # NG x K, dB
    br = np.asarray(sh.get("br", np.zeros(lv.shape[1])), dtype=float)  # K, dB
    if sh.get("axis") == "log":
        tk = np.asarray(sh["t"], dtype=float)
        x = np.log(np.maximum(tk, 1e-4))

        def pos(t):
            return np.log(np.maximum(np.asarray(t, dtype=float), 1e-4))
    else:  # fractions of the duration
        x = np.asarray(sh["t"], dtype=float)

        def pos(t):
            return np.asarray(t, dtype=float) / max(dur, 1e-9)

    def env(t):
        p = pos(t)
        return np.array([np.interp(p, x, lv[g], left=lv[g, 0], right=lv[g, -1]) for g in range(NG)])

    def rate(t):
        return 10.0 ** (np.interp(pos(t), x, br, left=br[0], right=br[-1] - 30.0 if sh.get("axis") == "log" else br[-1]) / 10.0)

    return env, rate


def vessel_filter(x: np.ndarray, sr: int, f_track: np.ndarray, gain_db: float, q: float, modes: int = 3) -> np.ndarray:
    """Shape (channels, N) `x` by a quarter-wave column whose first resonance
    follows `f_track` (Hz per sample): odd modes 1, 3, 5 with peak gain
    `gain_db` and quality `q`, by overlap-add of 2048-sample frames."""
    if gain_db <= 0.0:
        return x
    G = 10.0 ** (gain_db / 20.0) - 1.0
    nf, hop = 2048, 512
    win = np.sqrt(np.hanning(nf + 1)[:nf])
    C, N = x.shape
    pad = nf
    xp = np.concatenate([np.zeros((C, pad)), x, np.zeros((C, pad + nf))], axis=1)
    out = np.zeros_like(xp)
    f = np.fft.rfftfreq(nf, 1.0 / sr)
    starts = np.arange(0, xp.shape[1] - nf, hop)
    for s0 in starts:
        c = min(max(s0 + nf // 2 - pad, 0), N - 1)
        f1 = float(f_track[c])
        H = np.ones(len(f))
        for k in range(modes):
            fk = (2 * k + 1) * f1
            if fk > 0.45 * sr:
                break
            bw = max(fk / max(q, 0.5), 5.0)
            H += G * 0.7**k / (1.0 + ((f - fk) / (0.5 * bw)) ** 2)
        seg = xp[:, s0 : s0 + nf] * win
        out[:, s0 : s0 + nf] += np.fft.irfft(np.fft.rfft(seg, axis=1) * H, nf, axis=1) * win
    return out[:, pad : pad + N] * (hop / (0.5 * nf)) * 1.0


# -- the engine contract ------------------------------------------------------------------------


def _check(name: str, v, fam: str) -> float:
    lo, hi = RANGES[name]
    v = float(v)
    if not np.isfinite(v) or not lo <= v <= hi:
        raise ValueError(f"liquids {fam}: {name}={v} outside [{lo}, {hi}]")
    return v


def _pick(p: dict, crng: np.random.Generator, proto, vary: float) -> dict:
    """One prototype of the family (drawn with the fitted weights), with the
    fitted spreads drawn (x vary): the prototype's own (`var` of the clips of its
    cluster), else the family's."""
    protos = p["protos"]
    if proto is None:
        w = np.asarray(p.get("weights") or [1.0] * len(protos), dtype=float)[: len(protos)]
        if len(w) != len(protos) or w.sum() <= 0 or np.allclose(w, w[0]):
            i = int(crng.integers(0, len(protos)))  # equal shares: the draw of before
        else:
            i = int(min(np.searchsorted(np.cumsum(w / w.sum()), crng.uniform()), len(protos) - 1))
    else:
        i = int(proto) % len(protos)
    q = protos[i]
    var = q.get("var", p.get("var", {}))
    out = {k: v for k, v in q.items() if k != "var"}
    if vary > 0 and var:
        z = np.clip(crng.standard_normal(4), -2.0, 2.0) * vary
        if q.get("bed") is not None:
            tilt = float(var.get("tilt", 0.0)) * z[0]
            fc = core.band_centers(len(q["bed"]["lv"]))
            out["bed"] = {**q["bed"], "lv": (np.asarray(q["bed"]["lv"]) + tilt * np.log2(fc / 1000.0)).tolist()}
        if q.get("bub") is not None:
            bb = dict(q["bub"])
            bb["rate"] = float(bb["rate"]) * 2.0 ** (float(var.get("rate", 0.0)) * z[1])
            bb["r"] = [float(bb["r"][0]) + float(var.get("r", 0.0)) * z[2], float(bb["r"][1])]
            out["bub"] = bb
        if q.get("drop") is not None:
            dd = dict(q["drop"])
            pr = dict(dd["proc"])
            if pr.get("type") == "renewal":
                pr["period"] = float(pr["period"]) * 2.0 ** (float(var.get("rate", 0.0)) * z[1])
            else:
                pr["rate"] = float(pr["rate"]) * 2.0 ** (float(var.get("rate", 0.0)) * z[1])
            dd["proc"] = pr
            if dd.get("bub"):
                dd["bub"] = {**dd["bub"], "r": [float(dd["bub"]["r"][0]) + float(var.get("r", 0.0)) * z[2],
                                                float(dd["bub"]["r"][1])]}
            out["drop"] = dd
        if q.get("dur") is not None:
            out["dur"] = float(q["dur"]) * 2.0 ** (float(var.get("dur", 0.0)) * z[3])
    return out


def render(name_or_params, n: int, sr: int, rng: np.random.Generator, *, crng: np.random.Generator | None = None,
           channels: int = 2, level: float = 1.0, loop: bool = False, size: float = 1.0, rate: float | None = None,
           flow: float | None = None, heat: float | None = None, fill: float | None = None, fill_to: float | None = None,
           vessel: float | None = None, width: float | None = None, vary: float = 1.0, proto: int | None = None,
           layers: tuple[str, ...] = ("bed", "bubbles", "drops"), guard: bool = True) -> np.ndarray:
    """A liquid sound, `n` samples at `sr`: (n, 2), or (n,) with channels=1."""
    p = PRESETS[name_or_params] if isinstance(name_or_params, str) else name_or_params
    fam = str(p.get("family", "?"))
    kind = p.get("kind", "bed")
    if kind not in KINDS:
        raise ValueError(f"liquids {fam}: unknown kind {kind!r}")
    ctl = set(p.get("controls", ()))
    for nm, v in (("rate", rate), ("flow", flow), ("heat", heat), ("fill", fill), ("fill_to", fill_to), ("vessel", vessel)):
        if v is not None and nm not in ctl:
            raise TypeError(f"liquids {fam}: {nm} means nothing here (controls: {', '.join(sorted(ctl)) or 'none'})")
    if loop and kind != "bed":
        raise TypeError(f"liquids {fam}: loop is for the continuous families (this one is an event)")
    if channels not in (1, 2):
        raise ValueError("channels must be 1 or 2")
    size = _check("size", size, fam)
    rate = _check("rate", 1.0 if rate is None else rate, fam)
    flow = _check("flow", 1.0 if flow is None else flow, fam)
    vary = _check("vary", vary, fam)
    level = _check("level", level, fam)
    width = _check("width", p.get("width", 0.6) if width is None else width, fam)
    n = int(n)
    crng = crng if crng is not None else rng
    if n <= 0:
        return np.zeros(n) if channels == 1 else np.zeros((n, 2))
    q = _pick(p, crng, proto, vary)
    N = n
    dur = N / sr
    out = np.zeros((channels, N))
    # the loudness law (`gentle_db`): the bed's power, and the events' level per event as they get denser
    bub_rate = rate * flow
    bed_db = gentle_db(flow)
    bub_db = 0.0
    if heat is not None:
        h = _check("heat", heat, fam)
        hh = p.get("heat", {"rate": 0.0, "r": 0.0})
        # along the fitted cross-recording relation: log2 rate, log radius and bubble level
        # (over the bed) per unit of heat; the level gently (LOUD) above the middle
        bub_rate *= 2.0 ** (float(hh["rate"]) * (h - 0.5))
        size *= float(np.exp(float(hh["r"]) * (h - 0.5)))
        bub_db += float(hh.get("a0", 0.0)) * (h - 0.5) * (LOUD if h > 0.5 else 1.0)
        size = float(np.clip(size, 0.2, 5.0))
    bub_db += per_event_db(bub_rate)

    shape = None
    prof = None
    if kind == "shaped":
        # a splash (log axis) keeps its fitted time course, stretched by size^0.5 (a bigger
        # body splashes for longer, louder: gentle_db); a gesture's shape spans the render
        env_fn, rate_fn = shape_fn(q["shape"], dur)
        stretch = size**0.5 if q["shape"].get("axis") == "log" else 1.0
        tt = np.arange(int(np.ceil(dur * ENV_RATE)) + 2) / ENV_RATE
        E = env_fn(tt / stretch)
        if q["shape"].get("axis") == "log":
            E = E + gentle_db(size)
        shape = np.array([np.interp(np.arange(N) / sr, tt, E[g]) for g in range(NG)])
        # the bubble-rate profile is a density over the render: mean one
        tg = np.arange(0, N, max(1, N // 2000)) / sr
        pm = float(np.mean(rate_fn(tg / stretch)))

        def prof(t, _f=rate_fn, _s=stretch, _m=max(pm, 1e-12)):
            return _f(np.asarray(t, dtype=float) / _s) / _m

    if "bed" in layers and q.get("bed") is not None:
        bd = q["bed"]
        out += bed(bd["lv"], bd.get("mod", {}), N, sr, rng, channels, float(p.get("coh", 0.5)), shape=shape) * 10.0 ** (bed_db / 20.0)
    if "bubbles" in layers and q.get("bub") is not None:
        bubbles(q["bub"], out, sr, rng, crng, size=size, rate=bub_rate, width=width, prof=prof, wrap=loop, gain_db=bub_db)
    if "drops" in layers and q.get("drop") is not None:
        drops(q["drop"], out, sr, rng, crng, size=size, rate=rate, width=width, wrap=loop, gain_db=per_event_db(rate))

    if kind == "shaped" and q.get("vessel") is not None and float(q["vessel"].get("g", 0.0)) > 0:
        vs = q["vessel"]
        H = float(vs["H"]) * (1.0 if vessel is None else _check("vessel", vessel, fam))
        f0 = _check("fill", vs.get("fill", VESSEL_START) if fill is None else fill, fam)
        f1 = _check("fill_to", vs.get("fill_to", 0.8) if fill_to is None else fill_to, fam)
        # constant flow into a straight vessel: the column shortens linearly in time
        u = np.arange(N) / max(N - 1, 1)
        fl = f0 + (f1 - f0) * u
        track = C_AIR / (4.0 * (H * (1.0 - fl) + VESSEL_END * H))
        out = vessel_filter(out, sr, track, float(vs["g"]), float(vs["q"]))
    elif vessel is not None or fill is not None or fill_to is not None:
        for nm, v in (("vessel", vessel), ("fill", fill), ("fill_to", fill_to)):
            if v is not None:
                _check(nm, v, fam)

    out *= float(p.get("gain", 1.0)) * 10.0 ** (float(q.get("g", 0.0)) / 20.0) * level
    if not loop:
        e = min(N, max(2, int(0.002 * sr)))
        out[:, :e] *= core._ramp(e)
        e = min(N, max(2, int(0.01 * sr)))
        out[:, -e:] *= core._ramp(e)[::-1]
    if guard:  # the peak guard: the whole render down by one constant, never up
        pk = float(np.abs(out).max())
        if pk > CEILING:
            out *= CEILING / pk
    return out[0] if channels == 1 else out.T.copy()
