"""The fitted synthesis core: one model for every physical sound.

    sound = modes (ringing partials) + residual (band noise over time) + transient

and, for sustained material, the statistics path

    texture = band noise with imposed modulation statistics + micro-events + harmonics

numpy only (the renderer runs in Pyodide). All parameters are numbers fitted
from recordings by `orb.fit` / `scripts/fit_sound.py` and stored in
`orb.render.fits`; nothing here reads audio. The format is described in
`docs/internal/ENGINES.md`; this module is its reference implementation.

Conventions
-----------
* Every time is in seconds and every decay is a T60 (time to fall 60 dB),
  frequencies are in Hz, levels in dB. A preset is independent of the sample
  rate.
* A preset is normalised so that the event peaks near 1.0 at `effort=1`.
* `render_event` / `render_texture` return float64 `(n, 2)` (left, right), or
  `(n,)` with `channels=1`. No pan, no reverb, no normalisation: a role
  adapter passes `out[:, 0], out[:, 1]` on to `foley.render_foley`, which does
  those.
* Two random streams, as everywhere in the renderer: `rng` draws the noise,
  `crng` draws the object (which prototype, which variation). Same seeds, same
  samples.
"""

from __future__ import annotations

import copy

import numpy as np

TAU = 2.0 * np.pi
LN1000 = 6.907755278982137

N_BANDS = 40  # ERB bands of the residual / texture model
F_LO = 50.0  # centre of the first band (it is flat down to 20 Hz)
F_HI = 20000.0  # centre of the last band (flat up to F_TOP)
F_TOP = 21500.0
MOD_F0 = 0.5  # first modulation band centre, Hz; bands are octaves
N_MOD = 10  # 0.5 .. 256 Hz
TRANS_T60 = 0.03  # a damped sinusoid shorter than this is a transient wavelet, not a mode


# -- ERB filter bank ----------------------------------------------------------


def hz_to_erb(f):
    return 21.4 * np.log10(1.0 + 0.00437 * np.asarray(f, dtype=float))


def erb_to_hz(e):
    return (10.0 ** (np.asarray(e, dtype=float) / 21.4) - 1.0) / 0.00437


def band_centers(bands: int = N_BANDS) -> np.ndarray:
    """Centre frequencies (Hz) of the model's ERB bands."""
    return erb_to_hz(np.linspace(hz_to_erb(F_LO), hz_to_erb(F_HI), bands))


N_FINE = 4 * N_BANDS  # points of a texture's fine spectral shape `sp`


def fine_pos(f, k: int = N_FINE):
    """Position of frequency `f` (Hz) on the `k`-point ERB grid of `sp`
    (20 Hz .. F_TOP + 1 kHz, about a quarter of a band apart)."""
    e0, e1 = hz_to_erb(20.0), hz_to_erb(F_TOP + 1000.0)
    return np.clip((hz_to_erb(np.maximum(f, 0.0)) - e0) / (e1 - e0), 0.0, 1.0) * (k - 1)


def fine_freqs(k: int = N_FINE) -> np.ndarray:
    """The frequencies (Hz) of the `k` points of `sp`."""
    return erb_to_hz(np.linspace(hz_to_erb(20.0), hz_to_erb(F_TOP + 1000.0), k))


def fine_gain(sp, f) -> np.ndarray:
    """Linear zero-phase gain at the frequencies `f` for the fine shape `sp` (dB)."""
    sp = np.asarray(sp, dtype=float)
    return 10.0 ** (np.interp(fine_pos(f, len(sp)), np.arange(len(sp)), sp) / 20.0)


def fast_len(n: int) -> int:
    """The next length >= n whose only prime factors are 2, 3 and 5."""
    n = max(int(n), 16)
    best = 1 << (n - 1).bit_length()
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            q = p35
            while q < n:
                q *= 2
            best = min(best, q)
            p35 *= 3
        p5 *= 5
    return best


class Bank:
    """Half-cosine ERB filter bank on the rfft grid of an `n`-sample signal.

    Neighbouring bands overlap by half and their squared magnitudes sum to
    one from 30 Hz to F_TOP, so band powers add up to the signal's power and
    independent band noises add up to a flat spectrum. Each band is handled at
    its own low sample rate (a complex baseband of `m` samples spanning the
    same `n / sr` seconds), which is what makes shaping 40 bands cost about
    as much as two FFTs of the full signal.
    """

    _cache: dict = {}

    def __new__(cls, n: int, sr: int, bands: int = N_BANDS, os: int = 4):
        key = (int(n), int(sr), int(bands), int(os))
        hit = cls._cache.get(key)
        if hit is not None:
            return hit
        self = super().__new__(cls)
        self._build(*key)
        if len(cls._cache) > 24:
            cls._cache.pop(next(iter(cls._cache)))
        cls._cache[key] = self
        return self

    def _build(self, n: int, sr: int, bands: int, os: int) -> None:
        self.n, self.sr, self.bands = n, sr, bands
        f = np.fft.rfftfreq(n, 1.0 / sr)
        e = hz_to_erb(f)
        ec = np.linspace(hz_to_erb(F_LO), hz_to_erb(F_HI), bands)
        de = ec[1] - ec[0]
        top = min(F_TOP, 0.47 * sr)
        self.fc = erb_to_hz(ec)
        self.k0 = np.zeros(bands, dtype=int)
        self.k1 = np.zeros(bands, dtype=int)
        self.kc = np.zeros(bands, dtype=int)
        self.m = np.zeros(bands, dtype=int)
        self.w: list[np.ndarray] = []
        for b in range(bands):
            u = (e - ec[b]) / de
            w = np.where(np.abs(u) < 1.0, np.cos(0.5 * np.pi * np.clip(u, -1.0, 1.0)), 0.0)
            if b == 0:  # flat below the first centre, down to 30 Hz, zero at 20 Hz
                w = np.where(u < 0.0, np.clip((f - 20.0) / 10.0, 0.0, 1.0), w)
            if b == bands - 1:  # flat above the last centre, zero 1 kHz above `top`
                w = np.where(u > 0.0, np.clip((top + 1000.0 - f) / 1000.0, 0.0, 1.0), w)
            nz = np.nonzero(w > 0.0)[0]
            if nz.size == 0:
                self.w.append(np.zeros(0))
                continue
            k0, k1 = int(nz[0]), int(nz[-1]) + 1
            self.k0[b], self.k1[b] = k0, k1
            self.kc[b] = (k0 + k1) // 2
            self.m[b] = min(fast_len(os * (k1 - k0)), fast_len(n))
            self.w.append(w[k0:k1])

    def rate(self, b: int) -> float:
        """Sample rate (Hz) of band `b`'s baseband."""
        return self.m[b] * self.sr / self.n

    def times(self, b: int) -> np.ndarray:
        return np.arange(self.m[b]) * (self.n / (self.m[b] * self.sr))

    # analysis: the complex envelope of one band (|z| is the Hilbert envelope)
    def analyze(self, X: np.ndarray, b: int) -> np.ndarray:
        m, k0, k1, kc = int(self.m[b]), int(self.k0[b]), int(self.k1[b]), int(self.kc[b])
        if k1 <= k0:
            return np.zeros(max(m, 1), dtype=complex)
        Z = np.zeros(m, dtype=complex)
        Z[(np.arange(k0, k1) - kc) % m] = X[k0:k1] * self.w[b]
        return np.fft.ifft(Z) * (2.0 * m)  # = 2 (m / n) * (unnormalised inverse) for X = rfft(x) / n ... see `spectrum`

    def spectrum(self, x: np.ndarray) -> np.ndarray:
        """rfft scaled so that `analyze` returns envelopes in the units of `x`."""
        return np.fft.rfft(x, self.n) / self.n

    def carrier(self, rng: np.random.Generator, b: int) -> np.ndarray:
        """Unit-power band noise at the band's own rate (mean |z|^2 = 2)."""
        m, k0, k1, kc = int(self.m[b]), int(self.k0[b]), int(self.k1[b]), int(self.kc[b])
        g = rng.standard_normal(2 * (k1 - k0))
        Z = np.zeros(m, dtype=complex)
        Z[(np.arange(k0, k1) - kc) % m] = (g[: k1 - k0] + 1j * g[k1 - k0 :]) * self.w[b]
        z = np.fft.ifft(Z)
        p = float(np.mean(np.abs(z) ** 2))
        return z * np.sqrt(2.0 / p) if p > 0 else z

    def add(self, Y: np.ndarray, z: np.ndarray, b: int, taper: bool = False) -> None:
        """Add band signal `z` (baseband, the band's rate) into the full spectrum `Y`.
        With `taper` the outer half of the baseband spectrum is rolled off
        (raised cosine): a band whose envelope has a sharp onset fills its
        whole baseband, and the hard edge at half the band rate would ring
        over the whole buffer as a sinc tail (a floor some 70 dB under an
        event, seconds after it). An event is rendered with it."""
        m, kc = int(self.m[b]), int(self.kc[b])
        Zb = np.fft.fft(z) * (0.5 / m)
        if taper:
            # (the lowest and the highest band end at 0 Hz and at half the sample rate before
            # they end at half their own rate: the roll-off ends there, and starts no earlier
            # than the edge of the band itself)
            d = np.fft.fftfreq(m) * m  # bins from the band's centre
            hw = 0.5 * float(self.k1[b] - self.k0[b])
            g = np.ones(m)
            for side, L in ((d >= 0, min(0.5 * m, len(Y) - 1 - kc)), (d < 0, min(0.5 * m, float(kc)))):
                s = min(max(0.5 * L, hw), 0.9 * L)
                g[side] = np.cos(0.5 * np.pi * np.clip((np.abs(d[side]) - s) / max(L - s, 1.0), 0.0, 1.0)) ** 2
            Zb = Zb * g
        h = m // 2
        nb = len(Y)
        lo, hi = kc, min(kc + h, nb)
        if hi > lo:
            Y[lo:hi] += Zb[: hi - lo]
        lo2 = max(kc - (m - h), 1)
        if kc > lo2:
            Y[lo2:kc] += Zb[m - (kc - lo2) :]

    def synth(self, Y: np.ndarray) -> np.ndarray:
        return np.fft.irfft(Y, self.n) * self.n


def band_power(x: np.ndarray, sr: int, bands: int = N_BANDS) -> np.ndarray:
    """Mean power of `x` in each ERB band."""
    bk = Bank(fast_len(len(x)), sr, bands, 2)
    X = bk.spectrum(x)
    sc = bk.n / max(len(x), 1)
    return np.array([0.5 * float(np.mean(np.abs(bk.analyze(X, b)) ** 2)) * sc for b in range(bands)])


# -- modes ----------------------------------------------------------------------


def contact_gain(f, contact: float):
    """Spectrum of a Hertzian contact pulse `contact` s long, without its
    nulls: flat to about 1 / contact Hz, then -15 dB per octave."""
    x = np.asarray(f, dtype=float) * max(float(contact), 1e-5)
    return (1.0 + (x / 1.2) ** 2) ** -1.25


def _ramp(k: int) -> np.ndarray:
    """sin^2 rise over k samples, 0 at the first one."""
    return np.sin(0.5 * np.pi * np.arange(k) / max(k, 1)) ** 2


def modal_bank(f, t60, a, ph, sr: int, n: int, at: int = 0, block: int = 2048, glide_c=None, glide_t=None) -> np.ndarray:
    """sum_k a_k exp(-ln(1000) t / t60_k) cos(2 pi f_k t + ph_k), t = 0 at sample
    `at`. Each mode is a complex exponential advanced block by block, and only
    for as long as it rings (to -70 dB). A mode with a glide (`glide_c` cents
    at t = 0, relaxing to 0 with time constant `glide_t`) is evaluated sample
    by sample."""
    out = np.zeros(n)
    room = n - at
    if room <= 0:
        return out
    f = np.asarray(f, dtype=float)
    for i in range(len(f)):
        fi, di, ai = float(f[i]), max(float(t60[i]), 1e-4), float(a[i])
        if not 15.0 < fi < 0.48 * sr or ai == 0.0:
            continue
        k = min(room, int(1.17 * di * sr) + 2)
        gc = 0.0 if glide_c is None else float(glide_c[i])
        if gc != 0.0:
            t = np.arange(k) / sr
            tg = max(float(glide_t[i]), 1e-4)
            g = 2.0 ** (gc / 1200.0) - 1.0
            out[at : at + k] += ai * np.exp(-LN1000 * t / di) * np.cos(
                TAU * fi * (t + g * tg * (1.0 - np.exp(-t / tg))) + float(ph[i]))
            continue
        z = (-LN1000 / di + 1j * TAU * fi) / sr
        b = min(block, k)
        base = np.exp(z * np.arange(b))
        nb = -(-k // b)
        steps = (ai * np.exp(1j * float(ph[i]))) * np.exp(z * b * np.arange(nb))
        out[at : at + k] += (steps[:, None] * base[None, :]).real.ravel()[:k]
    return out


# -- presets ----------------------------------------------------------------------


def _arr(d: dict, k: str, n: int | None = None, fill: float = 0.0) -> np.ndarray:
    v = d.get(k)
    if v is None:
        return np.full(0 if n is None else n, fill, dtype=float)
    return np.asarray(v, dtype=float)


def is_family(p: dict) -> bool:
    return "protos" in p


def instance(preset: dict, crng: np.random.Generator | None = None, hit_rng: np.random.Generator | None = None,
             vary: float = 1.0, proto: int | None = None) -> dict:
    """One concrete event from a family preset: an object (which prototype, how
    big, how its modes sit) drawn from `crng`, then one hit on it (where and
    how hard) drawn from `hit_rng`. The spreads are the fitted `var` block
    times `vary`. A preset that is already an instance is copied and only gets
    the hit variation."""
    var = preset.get("var", {})
    if is_family(preset):
        protos = preset["protos"]
        if proto is None:
            i = int(crng.integers(0, len(protos))) if crng is not None else 0
        else:
            i = int(proto) % len(protos)
        inst = copy.deepcopy(protos[i])
        inst.setdefault("kind", "event")
    else:
        inst = copy.deepcopy(preset)
        var = inst.get("var", var)
    if vary <= 0.0 or not var:
        return inst
    if is_family(preset):
        inst["_proto"] = i  # (which prototype was drawn: a drawn hit peaks as it does, see drawn_peak)
    md = inst.get("modes", {})
    k = len(md.get("f", ()))
    if crng is not None and is_family(preset):
        # the object: its size, and each mode a little off the prototype's
        scale = 2.0 ** (vary * 0.35 * float(var.get("f_obj", 0.0)) * float(np.clip(crng.standard_normal(), -2, 2)))
        inst["size"] = float(inst.get("size", 1.0)) / scale
        if k:
            det = 2.0 ** (vary * float(var.get("f_mode", 0.0)) * crng.standard_normal(k) / 1200.0)
            md["f"] = (np.asarray(md["f"], dtype=float) * det).tolist()
            md["t60"] = (np.asarray(md["t60"], dtype=float)
                         * 10.0 ** (vary * float(var.get("t60_obj", 0.0)) * crng.standard_normal(k))).tolist()
    if hit_rng is not None:
        r = hit_rng
        if k:
            f = np.asarray(md["f"], dtype=float)
            md["f"] = (f * 2.0 ** (vary * float(var.get("f_jit", 0.0)) * r.standard_normal(k) / 1200.0)).tolist()
            # where it is struck: each mode's level moves on its own, plus a common tilt (how hard)
            # (the tilt turns about the sound's own centre, so that it changes colour, not level)
            tilt = vary * float(var.get("tilt", 0.0)) * float(np.clip(r.standard_normal(), -2, 2))
            w = np.asarray(md["a"], dtype=float) ** 2 * np.asarray(md["t60"], dtype=float)
            lf = np.log2(np.maximum(f, 20.0))
            inst["_pivot"] = float(2.0 ** (np.sum(w * lf) / max(float(np.sum(w)), 1e-30))) if np.sum(w) > 0 else 1000.0
            oct_ = lf - np.log2(inst["_pivot"])
            g = vary * float(var.get("a_jit", 0.0)) * r.standard_normal(k) + tilt * oct_
            md["a"] = (np.asarray(md["a"], dtype=float) * 10.0 ** (g / 20.0)).tolist()
            md["t60"] = (np.asarray(md["t60"], dtype=float)
                         * 10.0 ** (vary * float(var.get("t60_jit", 0.0)) * r.standard_normal(k))).tolist()
            inst["_tilt"] = tilt
        # (every hit draw is held within two standard deviations, as the level and the tilt always were)
        inst["_resid_db"] = vary * float(var.get("resid", 0.0)) * float(np.clip(r.standard_normal(), -2, 2))
        inst["_trans_db"] = vary * float(var.get("trans", 0.0)) * float(np.clip(r.standard_normal(), -2, 2))
        inst["_level_db"] = vary * float(var.get("level", 0.0)) * float(np.clip(r.standard_normal(), -2, 2))
        inst["_contact"] = 10.0 ** (vary * float(var.get("contact", 0.0)) * float(np.clip(r.standard_normal(), -2, 2)))
    return inst


NOMINAL_SEED = 0  # the noise stream a prototype's own peak is taken on (the one the fitter renders its fits on)


def drawn_peak(preset: dict, inst: dict, n: int, sr: int, **controls) -> float:
    """Where a drawn hit `inst` of `preset` peaks: at its prototype's peak (no
    variation, noise stream NOMINAL_SEED, the same controls and placement),
    moved by its level draw `_level_db` alone.

    The spreads of a family are measured on fits that are each normalised to
    their recording's peak: the level spread `var.level` is the spread of the
    peaks of real hits of one object (variation.spreads), and the other
    spreads are changes of colour, balance and object between fits of equal
    peak. Drawn on their own they also moved the peak, and by more than the
    level spread itself: a contact 2.5 times shorter lifts a residual above
    its corner frequency by up to 20 dB (`excite`), and a residual drawn 8 dB
    up adds 8 dB to a hit whose peak is the residual's (a glass draw at 3.3
    times full scale with its level drawn +1 dB, a door at 9.6). With those
    held, a new noise stream still moved the peak of one wood knock from -4
    to +4 dB and a smaller drawn object up to 4 dB more (a wood draw at 1.03
    of full scale where 400 calibration draws had found 0.8): the peak of a
    recording already holds the crest of its own noise, so the model's draw
    of it was a second, unfitted level spread. `render_event` renders the
    drawn hit with every drawn colour, balance and object and sets it to
    this peak; the controls (effort, size, hardness, position, damping,
    parts and their gains) act on the prototype's peak as on any render.
    The prototype itself (vary 0) on another noise stream is set to its own
    peak the same way (a gravel step's prototype peaked at up to twice that,
    1.41 of full scale, on 64 other streams)."""
    one = instance(preset, None, None, 0.0, inst.get("_proto"))  # (the prototype, as vary 0 renders it)
    return nominal_peak(one, n, sr, controls) * 10.0 ** (float(inst.get("_level_db", 0.0)) / 20.0)


_PEAK_CACHE: dict = {}


def nominal_peak(one: dict, n: int, sr: int, controls: dict) -> float:
    """The peak of instance `one` rendered with no variation on NOMINAL_SEED.
    It depends on nothing else, so it is kept (keyed on the instance's
    parameters and the controls): every drawn hit used to render its
    prototype a second time for it, half the time of an event."""
    key = (repr(one), int(n), int(sr), repr(sorted(controls.items())))
    pk = _PEAK_CACHE.get(key)
    if pk is None:
        pk = float(np.abs(render_event(one, n, sr, np.random.default_rng(NOMINAL_SEED), vary=0.0, **controls)).max())
        if len(_PEAK_CACHE) > 512:
            _PEAK_CACHE.pop(next(iter(_PEAK_CACHE)))
        _PEAK_CACHE[key] = pk
    return pk


def morph(p: dict, q: dict, x: float) -> dict:
    """The preset `x` of the way from instance `p` to instance `q` (0 = p,
    1 = q), interpolated in parameter space: log frequency, log decay, dB.
    Modes are paired by nearest log-frequency (strongest first, within an
    octave); a mode without a partner fades
    out (or in). Works for event instances and for texture presets."""
    x = float(np.clip(x, 0.0, 1.0))
    if p.get("kind", "event") == "texture":
        return _morph_texture(p, q, x)
    out: dict = {"kind": "event"}

    def lerp(a, b):
        return (1.0 - x) * np.asarray(a, dtype=float) + x * np.asarray(b, dtype=float)

    def glog(a, b):
        return np.exp(lerp(np.log(np.maximum(a, 1e-9)), np.log(np.maximum(b, 1e-9))))

    out["contact"] = float(glog(p.get("contact", 0.001), q.get("contact", 0.001)))
    out["dur"] = float(glog(p.get("dur", 1.0), q.get("dur", 1.0)))
    out["size"] = float(glog(p.get("size", 1.0), q.get("size", 1.0)))
    for part in ("modes", "trans"):
        a, b = p.get(part, {}), q.get(part, {})
        fa, fb = _arr(a, "f"), _arr(b, "f")
        keys = ("t60", "a", "ph", "t60b", "xb", "gc", "gt")
        cols: dict[str, list] = {k_: [] for k_ in ("f",) + keys}

        def get(d, k_, i, fnum):
            v = d.get(k_)
            if v is None:
                return {"t60b": float(d["t60"][i]), "xb": 120.0, "gc": 0.0, "gt": 0.05}.get(k_, 0.0)
            return float(v[i])

        used = np.zeros(len(fb), dtype=bool)
        pairs = []
        for i in np.argsort(-_arr(a, "a") if len(fa) else np.zeros(0)):
            if len(fb) and not used.all():
                d = np.abs(np.log2(fb / fa[i])) + 10.0 * used
                j = int(np.argmin(d))
                if d[j] < 1.0:
                    used[j] = True
                    pairs.append((int(i), j))
                    continue
            pairs.append((int(i), None))
        pairs += [(None, int(j)) for j in np.nonzero(~used)[0]]
        for i, j in pairs:
            src_a = a if i is not None else b
            src_b = b if j is not None else a
            ia = i if i is not None else j
            ib = j if j is not None else i
            cols["f"].append(float(glog(src_a["f"][ia], src_b["f"][ib])))
            cols["t60"].append(float(glog(src_a["t60"][ia], src_b["t60"][ib])))
            wa = 1.0 if i is not None else 0.0
            wb = 1.0 if j is not None else 0.0
            # dB interpolation between partners; a lone mode fades linearly
            if wa and wb:
                amp = float(glog(abs(float(a["a"][i])) + 1e-9, abs(float(b["a"][j])) + 1e-9))
            else:
                amp = (1.0 - x) * wa * abs(float(src_a["a"][ia])) + x * wb * abs(float(src_b["a"][ib]))
            cols["a"].append(amp)
            cols["ph"].append(get(src_a if x < 0.5 else src_b, "ph", ia if x < 0.5 else ib, 0))
            cols["t60b"].append(float(glog(get(src_a, "t60b", ia, 0), get(src_b, "t60b", ib, 0))))
            cols["xb"].append(float(lerp(get(src_a, "xb", ia, 0), get(src_b, "xb", ib, 0))))
            cols["gc"].append(float(lerp(get(src_a, "gc", ia, 0), get(src_b, "gc", ib, 0))))
            cols["gt"].append(float(glog(get(src_a, "gt", ia, 0), get(src_b, "gt", ib, 0))))
        if part == "trans":
            cols = {k_: cols[k_] for k_ in ("f", "t60", "a", "ph")}
        out[part] = cols
    ra, rb = p.get("resid"), q.get("resid")
    if ra and rb:
        out["resid"] = {
            "lv": lerp(ra["lv"], rb["lv"]).tolist(),
            "t1": glog(ra["t1"], rb["t1"]).tolist(),
            "xb": lerp(ra["xb"], rb["xb"]).tolist(),
            "t2": glog(ra["t2"], rb["t2"]).tolist(),
            "atk": float(glog(ra.get("atk", 0.001), rb.get("atk", 0.001))),
        }
        if "coh" in ra and "coh" in rb:
            out["resid"]["coh"] = lerp(ra["coh"], rb["coh"]).tolist()
        if "pk" in ra or "pk" in rb:
            out["resid"]["pk"] = float(lerp(ra.get("pk", 0.0), rb.get("pk", 0.0)))
            out["resid"]["tp"] = float(glog(ra.get("tp", 0.002), rb.get("tp", 0.002)))
    elif ra or rb:
        src = copy.deepcopy(ra or rb)
        src["lv"] = (np.asarray(src["lv"], dtype=float) + 20.0 * np.log10(max(1.0 - x if ra else x, 1e-4))).tolist()
        out["resid"] = src
    return out


# -- one event ----------------------------------------------------------------------


def _shift_bands(v: np.ndarray, octaves: float, fc: np.ndarray, fill: str = "edge") -> np.ndarray:
    """Band values moved up by `octaves` along the frequency axis."""
    if octaves == 0.0:
        return v
    src = np.log2(fc)
    return np.interp(src - octaves, src, v)


def _default_coh(fc: np.ndarray) -> np.ndarray:
    """Inter-channel coherence of the residual when the source was mono: one
    point source below 150 Hz, widening to 0.6 above 2 kHz."""
    return 1.0 - 0.4 * np.clip(np.log2(np.maximum(fc, 1.0) / 150.0) / np.log2(2000.0 / 150.0), 0.0, 1.0)


def resid_envelope(rs: dict, b: int, t: np.ndarray, stretch: float = 1.0) -> np.ndarray:
    """Power envelope of residual band `b` at times `t` (s after the onset),
    without the onset ramp: two exponentials, P0 [(1 - c) 10^(-6 t / t1) +
    c 10^(-6 t / t2)], c = 10^(-xb / 10)."""
    p0 = 10.0 ** (float(rs["lv"][b]) / 10.0)
    c = 10.0 ** (-float(rs["xb"][b]) / 10.0)
    t1 = max(float(rs["t1"][b]) * stretch, 1e-4)
    t2 = max(float(rs["t2"][b]) * stretch, 1e-4)
    tt = np.maximum(t, 0.0)
    return p0 * ((1.0 - c) * np.exp(-2.0 * LN1000 * tt / t1) + c * np.exp(-2.0 * LN1000 * tt / t2))


# -- stored residual envelope (phase 5) -----------------------------------------------
#
# An event instance may carry `renv`: the measured power envelope of its whole residual, every
# ERB band frame by frame, from the start of the render (sample `at`) to the end of the event. It
# holds what the two-stage decays of `resid` cannot: the noise of each contact after the first
# (the next grains of a step, a coin's bounces) and the sound's own content between the contacts.
# The recording's stationary floor is taken out before it is stored (`orb.fit.event.fit_renv`):
# a cell that does not stand clear of the floor is stored silent. When an instance has one, it
# replaces the residual of every contact of the instance (`resid` of the main contact and of
# each `hits` entry is then not rendered); modes and transients are unchanged.
#
#     "renv": {"bands": B, "hop": h, "frames": F, "lo": dB, "step": dB, "data": "<base64>"}
#
# B ERB bands (`Bank(.., B)`, centres `band_centers(B)`), F frames of h seconds; frame k is the
# mean band power (the units of `resid_envelope`, at the instance's peak-1 scale) over
# [k h, (k + 1) h). `data` is base64 of zlib of F x B bytes, frame-major: byte (k, b) is code
# c[k, b] - c[k - 1, b] mod 256 (c[-1] = 0); code 0 is silence, code c >= 1 is lo + (c - 1) step
# dB. Rendering: each band's power is interpolated linearly between frame centres (held before
# the first, falling to zero at F h), its square root shapes the band's noise carrier, under the
# attack ramp `resid.atk`; size, damping, effort, hardness, tilt and the residual's level draw act
# on it as on the parametric residual.

RENV_STEP = 0.5  # dB per code
RENV_RANGE = 120.0  # dB under the loudest cell that are kept (255 codes of 0.5 dB hold 127)
_RENV_CACHE: dict = {}


def renv_encode(power: np.ndarray, hop: float, step: float = RENV_STEP) -> dict:
    """Store a (bands, frames) band power envelope (0 = silent) as `renv`."""
    import base64
    import zlib

    P = np.asarray(power, dtype=float)
    B, F = P.shape
    live = P > 0.0
    top = 10.0 * np.log10(P[live].max()) if live.any() else 0.0
    live &= P >= 10.0 ** ((top - RENV_RANGE) / 10.0)
    lo = float(np.floor(top - RENV_RANGE))
    db = 10.0 * np.log10(np.where(live, P, 1.0))
    c = np.where(live, np.clip(np.round((db - lo) / step) + 1.0, 1, 255), 0).astype(np.int16).T  # frames x bands
    d = (np.diff(c, axis=0, prepend=np.zeros((1, B), dtype=np.int16)) % 256).astype(np.uint8)
    data = base64.b64encode(zlib.compress(d.tobytes(), 9)).decode("ascii")
    return {"bands": int(B), "hop": float(hop), "frames": int(F), "lo": lo, "step": float(step), "data": data}


def renv_decode(renv: dict) -> np.ndarray:
    """The (bands, frames) band power of a stored `renv` (0 = silent)."""
    key = renv["data"]
    hit = _RENV_CACHE.get(key)
    if hit is not None:
        return hit
    import base64
    import zlib

    B, F = int(renv["bands"]), int(renv["frames"])
    d = np.frombuffer(zlib.decompress(base64.b64decode(key)), dtype=np.uint8).reshape(F, B)
    c = (np.cumsum(d.astype(np.int64), axis=0) % 256).T
    P = np.where(c > 0, 10.0 ** ((float(renv["lo"]) + (c - 1) * float(renv["step"])) / 10.0), 0.0)
    if len(_RENV_CACHE) > 256:
        _RENV_CACHE.pop(next(iter(_RENV_CACHE)))
    _RENV_CACHE[key] = P
    return P


def renv_band_env(P_b: np.ndarray, hop: float, t: np.ndarray) -> np.ndarray:
    """Power of one stored band at times `t` (s): linear between the frame
    centres, held before the first, down to zero at the end of the last frame."""
    F = len(P_b)
    tc = np.r_[(np.arange(F) + 0.5) * hop, F * hop]
    return np.interp(t, tc, np.r_[P_b, 0.0], left=float(P_b[0]) if F else 0.0, right=0.0)


def render_renv(renv: dict, room: int, sr: int, rng: np.random.Generator, *, amp_db=None, stretch: float = 1.0,
                octaves: float = 0.0, atk: float = 0.0005, coh=None, channels: int = 2):
    """The noise of a stored residual envelope, `room` samples from its start:
    (left, right) or (mono, None). `amp_db(fc)` is the gain (dB) per band
    centre, `stretch` scales its time axis, `octaves` moves it along the
    bands, `coh` (per band of the envelope) is the coherence of the two
    channels."""
    P = renv_decode(renv)
    B = P.shape[0]
    hop = float(renv["hop"]) * max(float(stretch), 1e-3)
    N = fast_len(room + int(0.02 * sr))
    bk = Bank(N, sr, B)
    fc = bk.fc
    if octaves != 0.0:  # moved in dB; a cell that lands under the stored range is silent
        lo = float(renv["lo"])
        db = 10.0 * np.log10(np.where(P > 0.0, P, 10.0 ** ((lo - 60.0) / 10.0)))
        db = np.stack([_shift_bands(db[:, k], octaves, fc) for k in range(db.shape[1])], axis=1)
        P = np.where(db >= lo, 10.0 ** (db / 10.0), 0.0)
    amp = 10.0 ** (np.asarray(amp_db(fc) if amp_db is not None else np.zeros(B), dtype=float) / 20.0)
    coh = _default_coh(fc) if coh is None else np.asarray(coh, dtype=float)
    atk = max(float(atk), 1.0 / sr)
    Y = np.zeros(N // 2 + 1, dtype=complex)
    Y2 = np.zeros(N // 2 + 1, dtype=complex) if channels == 2 else None
    for b in range(B):
        if bk.k1[b] <= bk.k0[b] or not P[b].any():
            if bk.k1[b] > bk.k0[b]:  # keep the random stream independent of the levels
                rng.standard_normal((2 if channels == 1 else 4) * int(bk.k1[b] - bk.k0[b]))
            continue
        t = bk.times(b)
        env = np.sqrt(renv_band_env(P[b], hop, t)) * amp[b]
        env *= np.sin(0.5 * np.pi * np.clip(t / atk, 0.0, 1.0)) ** 2
        env[t > room / sr] = 0.0
        z1 = bk.carrier(rng, b)
        bk.add(Y, z1 * env, b, taper=True)
        if Y2 is not None:
            z2 = bk.carrier(rng, b)
            bk.add(Y2, (coh[b] * z1 + np.sqrt(max(1.0 - coh[b] ** 2, 0.0)) * z2) * env, b, taper=True)
    e = min(room, max(8, int(0.0003 * sr)))
    r1 = bk.synth(Y)[:room]
    r1[:e] *= _ramp(e)
    r2 = None
    if Y2 is not None:
        r2 = bk.synth(Y2)[:room]
        r2[:e] *= _ramp(e)
    return r1, r2


def _event_renv(inst: dict, renv: dict, n: int, sr: int, rng: np.random.Generator, *, effort: float, size: float,
                hardness: float, damping: float, at: int, gains: dict | None, channels: int) -> np.ndarray:
    """The stored residual of `inst` placed at `at`, at the level and under the
    controls the main contact of `inst` is rendered with."""
    gains = gains or {}
    size = float(size) * float(inst.get("size", 1.0))
    effort = max(float(effort), 1e-3)
    c_fit = float(inst.get("contact", 0.001))
    c_new = float(np.clip(c_fit * 2.5 ** (1.0 - 2.0 * float(np.clip(hardness, 0.0, 1.0))) * effort ** -0.2 * size
                          * float(inst.get("_contact", 1.0)), 5e-5, 0.03))
    level = (effort ** float(inst.get("vel_exp", 1.0)) * 10.0 ** (float(inst.get("_level_db", 0.0)) / 20.0)
             * float(inst.get("gain", 1.0)))
    rs = inst.get("resid") or {}

    def amp_db(fc):
        g = contact_gain(fc, c_new) / contact_gain(np.asarray(fc, dtype=float) * size, c_fit)
        return (float(gains.get("resid", 0.0)) + float(inst.get("_resid_db", 0.0))
                + 20.0 * float(inst.get("resid_exp", 0.3)) * np.log10(effort)
                + float(inst.get("_tilt", 0.0)) * np.log2(fc / float(inst.get("_pivot", 1000.0)))
                + 20.0 * np.log10(np.clip(g, 1e-6, 16.0)))

    fcB = band_centers(int(renv["bands"]))
    if rs.get("coh") is not None:
        c40 = np.asarray(rs["coh"], dtype=float)
        coh = np.interp(np.log2(fcB), np.log2(band_centers(len(c40))), c40)
    else:
        coh = None
    room = n - at
    out = np.zeros((n, 2)) if channels == 2 else np.zeros(n)
    if room <= 0:
        return out
    atk = max(float(rs.get("atk", 0.0005)) * size * c_new / max(c_fit * size, 1e-6), 1.0 / sr)
    r1, r2 = render_renv(renv, room, sr, rng, amp_db=amp_db, stretch=size / max(damping, 1e-3) ** 0.5,
                         octaves=-np.log2(size), atk=atk, coh=coh, channels=channels)
    e = min(n, max(2, int(0.008 * sr)))
    fade = _ramp(e)[::-1]
    if channels == 2:
        out[at:, 0], out[at:, 1] = r1, r2
        out *= level
        out[-e:] *= fade[:, None]
    else:
        out[at:] = r1
        out *= level
        out[-e:] *= fade
    return out


def render_event(preset: dict, n: int, sr: int, rng: np.random.Generator, *, crng: np.random.Generator | None = None,
                 effort: float = 1.0, size: float = 1.0, hardness: float = 0.5, position: float | None = None,
                 damping: float = 1.0, vary: float = 1.0, proto: int | None = None, at: int = 0,
                 parts: tuple[str, ...] = ("modes", "resid", "trans"), gains: dict | None = None,
                 channels: int = 2, hit_rng: np.random.Generator | None = None) -> np.ndarray:
    """One fitted event, `n` samples at `sr`, starting at sample `at`.

    preset    a family (`protos` + `var`) or one instance (`modes`, `resid`,
              `trans`, `contact`).
    effort    how hard, 1 = as recorded. Level goes with effort (6 dB per
              doubling, `vel_exp` in the preset overrides), the contact gets
              shorter as effort^-0.2 (Hertz), so the hit gets brighter, the
              rough part of the contact grows a little faster than the ringing
              (`resid_exp`), and with `nl` > 0 in the preset the modes start
              sharp and relax (tension modulation).
    size      linear size of the object, 1 = as recorded. Frequencies scale as
              1 / size and decays as size (constant Q); the contact lasts
              `size` times longer.
    hardness  0 soft .. 1 hard striker, 0.5 = as recorded: contact time x2.5
              .. x0.4. It filters modes, residual and transient alike with
              the contact pulse's spectrum.
    position  0..1 along the object, None = as recorded. Mode k (by rising
              frequency) is weighted |sin(pi k x)| against the recorded hit.
    damping   > 1 shortens every ring (a hand on it).
    vary      scale of the fitted variation (0 = the prototype itself).
    parts     which of the three parts to render; `gains` adds dB per part.
    """
    if hit_rng is None and vary > 0.0:
        # the hit's own stream, taken from the noise stream so that it stays deterministic
        hit_rng = np.random.default_rng(int(rng.integers(1 << 31)))
    inst = instance(preset, crng, hit_rng, vary, proto)
    if (vary > 0.0 and "_contact" in inst) or (vary <= 0.0 and is_family(preset) and preset.get("var")):
        # a drawn hit: rendered as drawn (on the same noise), then set to where its level draw puts it; the
        # prototype of a family with spreads (vary 0) likewise to its own peak, whatever the noise stream
        # (on NOMINAL_SEED the factor is exactly 1: that render is unchanged)
        kw = dict(effort=effort, size=size, hardness=hardness, position=position, damping=damping, at=at, parts=parts,
                  gains=gains, channels=channels)
        y = render_event(inst, n, sr, rng, vary=0.0, **kw)
        if vary > 0.0:
            want = drawn_peak(preset, inst, n, sr, **kw)
        else:  # (the prototype as instance() picked it: its peak on its own stream)
            want = nominal_peak(inst, n, sr, kw)
        pk = float(np.abs(y).max())
        return y * (want / pk) if pk > 0.0 and want > 0.0 else y
    renv = inst.get("renv")
    if renv and "resid" in parts:
        # a stored residual envelope: the contacts without their residuals, then the envelope's noise once
        rest = {k: v for k, v in inst.items() if k != "renv"}
        kw = dict(effort=effort, size=size, hardness=hardness, damping=damping, at=at, gains=gains, channels=channels)
        others = tuple(p for p in parts if p != "resid")
        y = (render_event(rest, n, sr, rng, position=position, vary=0.0, parts=others, **kw) if others
             else (np.zeros((n, 2)) if channels == 2 else np.zeros(n)))
        return y + _event_renv(inst, renv, n, sr, rng, **kw)
    if inst.get("hits") or inst.get("lead"):
        # more than one contact on the same object: the main one `lead` s after the event starts,
        # the others at their own time and level, each a hit of its own (a softer one is duller)
        one = {k: v for k, v in inst.items() if k not in ("hits", "lead", "gain")}
        cal = float(inst.get("gain", 1.0))  # (the calibrated level is the whole event's)
        kw = dict(size=size, hardness=hardness, position=position, damping=damping, vary=0.0, parts=parts,
                  gains=gains, channels=channels)
        out = render_event(one, n, sr, rng, effort=effort, at=at + int(round(float(inst.get("lead", 0.0)) * sr)), **kw)
        for dt, sub in inst.get("hits") or ():
            if isinstance(sub, dict):  # a contact fitted on its own: its own modes, residual and transient
                out = out + render_event(sub, n, sr, rng, effort=effort, at=at + int(round(float(dt) * sr)), **kw)
            else:  # a level in dB: the main contact again, softer
                out = out + render_event(one, n, sr, rng, effort=effort * 10.0 ** (float(sub) / 20.0),
                                         at=at + int(round(float(dt) * sr)), **kw)
        return out * cal
    gains = gains or {}
    size = float(size) * float(inst.get("size", 1.0))
    effort = max(float(effort), 1e-3)
    c_fit = float(inst.get("contact", 0.001))
    c_new = (c_fit * 2.5 ** (1.0 - 2.0 * float(np.clip(hardness, 0.0, 1.0))) * effort ** -0.2 * size
             * float(inst.get("_contact", 1.0)))
    c_new = float(np.clip(c_new, 5e-5, 0.03))

    def excite(f):  # how the changed contact re-weights a component at f (as recorded: 1)
        g = contact_gain(f, c_new) / contact_gain(np.asarray(f, dtype=float) * size, c_fit)
        return np.clip(g, 0.0, 16.0)

    # `gain`: the prototype's calibrated level (its loudest fitted draw peaks under full scale)
    level = (effort ** float(inst.get("vel_exp", 1.0)) * 10.0 ** (float(inst.get("_level_db", 0.0)) / 20.0)
             * float(inst.get("gain", 1.0)))
    room = n - at
    mono = np.zeros(n)
    if room <= 0:
        return np.zeros((n, 2)) if channels == 2 else mono
    kr = max(2, int(round(c_new * sr)))

    # -- modes and transient wavelets: damped sinusoids under one contact ramp
    det = np.zeros(n)
    md = inst.get("modes") or {}
    if "modes" in parts and len(md.get("f", ())):
        f = _arr(md, "f") / size
        t60 = _arr(md, "t60") * size / max(damping, 1e-3)
        a = _arr(md, "a") * excite(f) * 10.0 ** (float(gains.get("modes", 0.0)) / 20.0)
        ph = _arr(md, "ph", len(f))
        if position is not None:
            x0 = float(inst.get("x_ref", 0.31))
            rank = np.argsort(np.argsort(f)) + 1.0
            wgt = np.abs(np.sin(np.pi * rank * float(position))) / np.maximum(np.abs(np.sin(np.pi * rank * x0)), 0.2)
            a = a * np.clip(wgt, 0.05, 4.0)
        gc = _arr(md, "gc", len(f)).copy() if md.get("gc") is not None else np.zeros(len(f))
        gt = _arr(md, "gt", len(f), 0.05) * size if md.get("gt") is not None else np.full(len(f), 0.05 * size)
        nl = float(inst.get("nl", 0.0))
        if nl > 0.0 and effort > 1.0:
            gc = gc + nl * (effort**2 - 1.0)
        det += modal_bank(f, t60, a, ph, sr, n, at, glide_c=gc if np.any(gc) else None, glide_t=gt)
        if md.get("t60b") is not None:  # the second stage of a double decay
            c2 = 10.0 ** (-_arr(md, "xb") / 20.0)
            on = c2 > 1e-5
            if on.any():
                det += modal_bank(f[on], _arr(md, "t60b")[on] * size / max(damping, 1e-3), (a * c2)[on], ph[on], sr, n, at)
    tr = inst.get("trans") or {}
    if "trans" in parts and len(tr.get("f", ())):
        f = _arr(tr, "f") / size
        g = 10.0 ** ((float(gains.get("trans", 0.0)) + float(inst.get("_trans_db", 0.0))) / 20.0)
        det += modal_bank(f, _arr(tr, "t60") * size, _arr(tr, "a") * excite(f) * g, _arr(tr, "ph", len(f)), sr, n, at)
    k = min(kr, room)
    det[at : at + k] *= _ramp(kr)[:k]
    mono += det

    # -- residual: band noise under fitted envelopes
    out2 = None
    rs = inst.get("resid")
    if "resid" in parts and rs:
        bands = len(rs["lv"])
        N = fast_len(room + int(0.02 * sr))
        bk = Bank(N, sr, bands)
        fc = bk.fc
        lv = np.asarray(rs["lv"], dtype=float)
        g_db = (float(gains.get("resid", 0.0)) + float(inst.get("_resid_db", 0.0))
                + 20.0 * float(inst.get("resid_exp", 0.3)) * np.log10(effort)
                + float(inst.get("_tilt", 0.0)) * np.log2(fc / float(inst.get("_pivot", 1000.0))))
        octs = -np.log2(size)
        rs_s = dict(rs)
        if octs != 0.0:
            for key in ("lv", "t1", "xb", "t2"):
                rs_s[key] = _shift_bands(np.asarray(rs[key], dtype=float), octs, fc)
            lv = rs_s["lv"]
        amp = 10.0 ** (g_db / 20.0) * excite(fc)
        atk = max(float(rs.get("atk", 0.0005)) * size * c_new / max(c_fit * size, 1e-6), 1.0 / sr)
        coh = np.asarray(rs["coh"], dtype=float) if rs.get("coh") is not None else _default_coh(fc)
        burst = 10.0 ** (float(rs.get("pk", 0.0)) / 10.0) - 1.0
        burst_t = max(float(rs.get("tp", 0.002)) * size, 1e-4)
        Y = np.zeros(N // 2 + 1, dtype=complex)
        Y2 = np.zeros(N // 2 + 1, dtype=complex) if channels == 2 else None
        floor = lv.max() - 90.0
        for b in range(bands):
            if bk.k1[b] <= bk.k0[b] or lv[b] < floor:
                if bk.k1[b] > bk.k0[b]:  # keep the random stream independent of the levels
                    rng.standard_normal((2 if channels == 1 else 4) * int(bk.k1[b] - bk.k0[b]))
                continue
            t = bk.times(b)
            env = np.sqrt(resid_envelope(rs_s, b, t, size / max(damping, 1e-3) ** 0.5)) * amp[b]
            env *= np.sin(0.5 * np.pi * np.clip(t / atk, 0.0, 1.0)) ** 2
            if burst > 0.0:  # the first instants of the contact, louder than the decay that follows
                env *= np.sqrt(1.0 + burst * np.exp(-t / burst_t))
            # nothing rings past the buffer: the tail of the padded FFT must be silent (it is circular)
            env[t > room / sr] = 0.0
            z1 = bk.carrier(rng, b)
            bk.add(Y, z1 * env, b, taper=True)
            if Y2 is not None:
                z2 = bk.carrier(rng, b)
                bk.add(Y2, (coh[b] * z1 + np.sqrt(max(1.0 - coh[b] ** 2, 0.0)) * z2) * env, b, taper=True)
        r1 = bk.synth(Y)[:room]
        e = min(room, max(8, int(0.0003 * sr)))  # the band filters ring a little ahead of the onset
        r1[:e] *= _ramp(e)
        if Y2 is not None:
            r2 = bk.synth(Y2)[:room]
            r2[:e] *= _ramp(e)
            out2 = mono.copy()
            out2[at:] += r2
        mono[at:] += r1

    def finish(x):
        x = x * level
        e = min(n, max(2, int(0.008 * sr)))
        x[-e:] *= _ramp(e)[::-1]
        return x

    if channels == 1:
        return finish(mono)
    return np.stack([finish(mono), finish(out2 if out2 is not None else mono.copy())], axis=1)



# -- textures -------------------------------------------------------------------------

REF_RMS = 0.1  # a texture is fitted, and its levels are stored, at this RMS
MOD_LO = 0.0625  # first modulation band of the texture model, Hz (octave bands)
N_MODS = 12  # 0.0625 .. 128 Hz
MOD_SPLIT = 4.0  # shared modulators: one set below this rate (gusts, swells), one above (bursts)
Q_PROBS = (0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.999)  # where a band's level distribution is stored
# The largest shimmer (std of the harmonic's level, dB) a texture renders with. The shimmer is a
# lognormal gain: its power over M independent values varies from render to render by
# sqrt(exp(s^2) - 1) / sqrt(M), s = shim ln10 / 10, so that at M ~ 3000 (a few seconds at 100 to
# 300 Hz) 9.4 dB holds the level of a render within +-0.8 dB, 12 dB within +-2.6 dB, and from about
# 14 dB a few values carry all the power: the level and the peak of a render are then down to luck
# (one fit, 21 dB, came out of one render at 42 dB crest and of another above full scale).
# 9.4 dB is also the 90th percentile over the 93 clean harmonic clips of the texture corpus
# (periodicity >= 0.35, persistence >= 0.4, at least two harmonics clear of the noise, not mains
# hum): median 3.1, p95 13.7, max 31.7, the top ones all drill and engine clips where the level
# swings are the tool's load, not shimmer. Every preset fitted before shipped 4 dB or less.
SHIM_MAX = 9.4
# How far the harmonic's level rises above its mean at most, dB. The shimmer is drawn symmetric in
# dB, a recording's is not: over the same 93 clean clips the largest rise of the 8-cycle block level
# above its mean is 1.5 SD in the median (p90 2.5, max 4.1), the largest fall 3.0 SD (p90 5.0): a
# harmonic dips deep and rises little. A Gaussian of a few thousand values reaches 3.5 to 4 SD, and
# at SHIM_MAX that one rise sets the peak (from 0.7 to 1.9 of full scale over 48 draws of one fit).
# 14.2 dB is the 90th percentile of the largest rise over the clean clips (median 3.9, p95 19.2):
# a preset with 4 dB of shimmer or less reaches it only at 3.5 SD.
SWING_MAX = 14.2
Q_Z = np.array([-2.3263, -1.2816, -0.5244, 0.0, 0.5244, 1.2816, 2.3263, 3.0902])  # their normal scores
# where the level distribution of a texture's micro-events is stored (law 2 of `ev.amp`)
EV_PROBS = np.array([0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.97, 0.99, 0.999])
_GZ = np.linspace(-4.5, 4.5, 91)
_GW = np.exp(-0.5 * _GZ**2)
_GW /= _GW.sum()


def mod_centers(nm: int = N_MOD) -> np.ndarray:
    """Centres of the ruler's modulation bands (`orb.fit.metrics.modspec`)."""
    return MOD_F0 * 2.0 ** np.arange(nm)


def tex_mod_centers(nm: int = N_MODS) -> np.ndarray:
    """Centres of the texture model's modulation bands, Hz."""
    return MOD_LO * 2.0 ** np.arange(nm)


def _mod_density(ms_db: np.ndarray, fm: np.ndarray, nbin: int, df: float):
    """Per-bin variance of a band's unit-variance driver from its octave-band
    weights (dB): flat inside each octave band. Returns (density over bins
    1..nbin, the share of the variance that lies below the first bin)."""
    v = 10.0 ** (np.asarray(ms_db, dtype=float) / 10.0)
    v = v / max(float(v.sum()), 1e-30)
    f = np.arange(1, nbin + 1) * df
    j = np.clip(np.round(np.log2(np.maximum(f, 1e-9) / fm[0])).astype(int), 0, len(fm) - 1)
    counts = np.bincount(j, minlength=len(fm)).astype(float)
    inside = (f >= fm[0] / np.sqrt(2.0)) & (f <= fm[-1] * np.sqrt(2.0))
    dens = np.where(inside, v[j] / np.maximum(counts[j], 1.0), 0.0)
    # an octave that has no bin at all in a render this short is a state that does not change in it
    slow = (counts == 0) & (fm < df)
    return dens, float(v[slow].sum())


def _gauss_spec(rng: np.random.Generator, nbin: int) -> np.ndarray:
    g = rng.standard_normal(2 * nbin)
    return g[:nbin] + 1j * g[nbin:]


def _even_spec(S: np.ndarray, f: np.ndarray, fm: np.ndarray, few: int = 16) -> np.ndarray:
    """`S` (a draw of `_gauss_spec`, bins at `f`) with the power of every
    modulation octave that has at most `few` bins set to its expectation. A
    render of some tens of seconds has one or two bins in the slowest
    octaves, so what it shows there is a draw (a chi-square of 2 to 4 degrees
    of freedom: +-5 dB); a fit that compares renders with a recording must
    not fit its weights to those draws."""
    j = np.clip(np.round(np.log2(np.maximum(f, 1e-9) / fm[0])).astype(int), 0, len(fm) - 1)
    cnt = np.bincount(j, minlength=len(fm))
    pw = np.bincount(j, np.abs(S) ** 2, minlength=len(fm))
    gain = np.where((cnt > 0) & (cnt <= few) & (pw > 0), np.sqrt(2.0 * cnt / np.maximum(pw, 1e-30)), 1.0)
    return S * gain[j]


N_PHASE = 16  # points of a swell's cycle shape `sw.sh`


def swell_cycles(sw: dict, dur: float, rng: np.random.Generator, loop: bool = False):
    """The cycles of a swell `sw` over `dur` seconds: (their bounds in s, one
    more than the cycles; the depth of each, 1 = the fitted mean cycle).
    Cycle lengths are log-normal about the period; a loop holds a whole
    number of them."""
    p, j, d = float(sw["p"]), float(sw.get("j", 0.0)), float(sw.get("d", 0.0))
    if loop:
        k = max(1, int(round(dur / p)))
        ln = np.exp(j * rng.standard_normal(k))
        bounds = np.r_[0.0, np.cumsum(ln)] * (dur / float(ln.sum()))
    else:
        k = int(np.ceil(dur / p * 1.6)) + 3
        ln = p * np.exp(j * rng.standard_normal(k) - 0.5 * j * j)
        bounds = np.cumsum(np.r_[-float(rng.uniform(0.0, 1.0)) * ln[0], ln])
        k = int(np.searchsorted(bounds, dur)) + 1
        bounds = bounds[: k + 1]
    return bounds, np.clip(1.0 + d * rng.standard_normal(len(bounds) - 1), 0.2, 2.5)


def swell_db(row, bounds: np.ndarray, deep: np.ndarray, t: np.ndarray, loop_dur: float = 0.0) -> np.ndarray:
    """Level (dB) at the times `t` of a band group whose course through a
    cycle is `row` (crest at phase 0): the depth moves smoothly from one
    cycle's to the next between their middles."""
    row = np.asarray(row, dtype=float)
    k = len(row)
    c = np.clip(np.searchsorted(bounds, t, side="right") - 1, 0, len(bounds) - 2)
    ph = np.clip((t - bounds[c]) / np.maximum(bounds[c + 1] - bounds[c], 1e-6), 0.0, 1.0)
    mid = 0.5 * (bounds[:-1] + bounds[1:])
    a = np.interp(t, mid, deep, period=loop_dur) if loop_dur > 0 else np.interp(t, mid, deep)
    return a * np.interp(ph * k, np.arange(k + 1), np.r_[row, row[0]])


def _from_spec(S: np.ndarray, m: int) -> np.ndarray:
    """Real periodic signal of `m` samples from its positive-frequency bins
    1.. (bin 0 = 0); the same bins give the same curve at any `m`. Bin k with
    E|S_k|^2 = 2 v contributes a variance of 4 v."""
    full = np.zeros(m // 2 + 1, dtype=complex)
    k = min(len(S), m // 2 - 1) if m >= 4 else 0
    full[1 : k + 1] = S[:k]
    return np.fft.irfft(full, m) * m


def level_curve(q_row, depth: float = 1.0):
    """A band's stored level distribution as the map from a unit normal to dB
    (`np.interp(g, Q_Z, curve)`), and the mean power that map gives: the
    curve is scaled about its median by `depth` and held at its ends, so no
    level beyond the recording's own 0.1 % loudest is ever produced."""
    q = np.asarray(q_row, dtype=float)
    q = q[3] + float(depth) * (q - q[3])
    mean = float(np.sum(_GW * 10.0 ** (np.interp(_GZ, Q_Z, q) / 10.0)))
    return q, max(mean, 1e-30)


def micro_kernel(ev: dict, sr: int, rng: np.random.Generator, f: float, t60: float, chirp: float, ton: float,
                 bands: int = N_BANDS) -> np.ndarray:
    """One micro-event of the texture's event layer, unit energy (sum of
    squares / sr = 1): a damped, chirped sinusoid (a bubble, a ping) mixed
    with a decaying noise burst that has the fitted event spectrum moved to
    `f` (a crackle, a grain, a drop). `ton` is the tonal share of the energy."""
    k = int(np.clip(1.3 * t60 * sr, 48, 2.0 * sr))
    t = np.arange(k) / sr
    env = np.exp(-LN1000 * t / max(t60, 1e-4))
    atk = float(ev.get("atk", 0.0))
    r = int(atk * sr) if atk > 0.0 else int(0.1 / max(f, 50.0) * sr) + 2
    r = max(2, min(k // 3, r))
    env[:r] *= _ramp(r)
    out = np.zeros(k)
    # `eq` (dB per ERB band, at most 0) is where the layer as a whole is held back so that it never
    # puts more into a band than the recording has there; it is applied after the unit-energy scaling
    eq = np.asarray(ev["eq"], dtype=float) if ev.get("eq") is not None else None
    if ton > 0.0:
        ph = TAU * f * (t + 0.5 * chirp * np.log(2.0) * t * t)  # f(t) = f 2^(chirp t), to first order
        s = np.sin(ph) * env
        e = float(np.sum(s * s)) / sr
        if e > 0:
            ge = 1.0
            if eq is not None:
                fcs = band_centers(len(eq))
                ge = 10.0 ** (float(np.interp(np.log2(max(f, 20.0)), np.log2(fcs), eq)) / 20.0)
            out += np.sqrt(ton) * ge * s / np.sqrt(e)
    if ton < 1.0:
        N = fast_len(k)
        bk = Bank(N, sr, bands, 2)
        prof = np.asarray(ev.get("prof", np.zeros(bands)), dtype=float)
        fmed = float(ev.get("f", (1000.0, 0.0))[0])
        g = 10.0 ** (_shift_bands(prof, float(np.log2(max(f, 20.0) / max(fmed, 20.0))), bk.fc) / 20.0)
        ge = 10.0 ** (eq / 20.0) if eq is not None and len(eq) == bands else np.ones(bands)
        Y = np.zeros(N // 2 + 1, dtype=complex)
        Ye = np.zeros(N // 2 + 1, dtype=complex)
        for b in range(bands):
            if bk.k1[b] > bk.k0[b]:
                kk = int(bk.k1[b] - bk.k0[b])
                gq = rng.standard_normal(2 * kk)
                part = (gq[:kk] + 1j * gq[kk:]) * bk.w[b] * g[b]
                Y[bk.k0[b] : bk.k1[b]] += part
                Ye[bk.k0[b] : bk.k1[b]] += part * ge[b]
        s = np.fft.irfft(Y, N)[:k] * env
        e = float(np.sum(s * s)) / sr
        if e > 0:
            if eq is not None:
                s = np.fft.irfft(Ye, N)[:k] * env
            out += np.sqrt(1.0 - ton) * s / np.sqrt(e)
    return out


def event_times(rng: np.random.Generator, dur: float, rate: float, c: float = 1.0, fb: float = 1.0) -> np.ndarray:
    """Onset times of `rate` events / s over `dur` s.

    c <= 1  a renewal process whose intervals (gamma) have coefficient of
            variation `c`: 1 = Poisson, less = more regular.
    c > 1   in bursts: a Poisson process whose rate is log-normal in time,
            rate(t) = rate exp(s g(t) - s^2 / 2) with s = c - 1 and g a unit
            1/f process below `fb` Hz (a doubly stochastic, Cox, process).
    """
    if rate <= 0.0 or dur <= 0.0:
        return np.zeros(0)
    if c > 1.0:
        s = min(float(c) - 1.0, 3.0)
        fs = max(8.0 * float(fb), 16.0)
        m = max(int(dur * fs) + 2, 16)
        nb = m // 2 - 1
        f = np.arange(1, nb + 1) * fs / m
        g = _from_spec(_gauss_spec(rng, nb) / np.sqrt(f) / (1.0 + (f / max(float(fb), 1e-3)) ** 2), m)
        sd = float(np.std(g))
        g = g / sd if sd > 0 else g
        lam = rate * np.exp(s * g - 0.5 * s * s)
        L = np.r_[0.0, np.cumsum(lam) / fs]  # the expected count up to each grid edge
        u = np.sort(rng.uniform(0.0, L[-1], int(rng.poisson(L[-1]))))
        t = np.interp(u, L, np.arange(m + 1) / fs)
        return t[t < dur]
    count = int(rate * dur * 1.5 + 8)
    shape = 1.0 / max(float(c), 0.05) ** 2
    gaps = rng.gamma(shape, 1.0 / (shape * rate), count)
    t = np.cumsum(gaps) - gaps[0] * rng.uniform()
    return t[t < dur]


def event_levels(rng: np.random.Generator, amp, count: int) -> np.ndarray:
    """Energies (dB) of `count` micro-events from the fitted law `amp` =
    (law, mu, sd, lo, hi): law 0 is normal in dB (log-normal energy), law 1
    exponential in dB above `lo` with mean `sd` (a power law in energy);
    both held inside the recording's own range [lo, hi]. Law 2 is the
    distribution itself, `amp` = (2, levels at the probabilities EV_PROBS):
    the loud tail of a sparse sound (the one crackle in fifty that carries
    the peak) is in neither of the two shapes."""
    if int(amp[0]) == 2:
        v = np.asarray(amp[1:], dtype=float)
        return np.interp(rng.uniform(0.0, 1.0, count), EV_PROBS[: len(v)], v)
    law, mu, sd, lo, hi = (list(amp) + [0.0, 6.0, -1e9, 1e9])[:5] if len(amp) < 5 else amp[:5]
    if int(law) == 1:
        a = float(lo) + rng.exponential(max(float(sd), 1e-3), count)
    else:
        a = float(mu) + float(sd) * rng.standard_normal(count)
    return np.clip(a, float(lo), float(hi))


def texture_instance(preset: dict, crng: np.random.Generator | None = None, vary: float = 1.0,
                     proto: int | None = None):
    """One concrete texture from a family preset (`protos` + `var`), and the
    draw's own offsets: (texture, {tilt dB / octave, band dB per ERB band or
    None, depth, rate, pitch}). The place is one of the fitted clips, moved a
    little towards another, then shifted by the spreads between the family's
    clips times `vary`. A plain texture preset is returned as it is."""
    mods = {"tilt": 0.0, "band": None, "depth": 1.0, "rate": 1.0, "pitch": 1.0}
    if "protos" not in preset:
        return preset, mods
    protos, var = preset["protos"], preset.get("var", {})
    if proto is None:
        i = int(crng.integers(0, len(protos))) if crng is not None else 0
    else:
        i = int(proto) % len(protos)
    tex = protos[i]
    if vary <= 0.0 or crng is None:
        return tex, mods
    j = int(crng.integers(0, max(len(protos) - 1, 1)))
    x = float(crng.uniform(0.0, 1.0))
    z = np.clip(crng.standard_normal(8), -2.0, 2.0)
    phi = crng.uniform(0.0, TAU, 3)
    mix = float(var.get("mix", 0.0)) * vary
    if len(protos) > 1 and mix > 0.0:
        j += j >= i
        tex = _morph_texture(tex, protos[j], min(x * mix, 0.49))
    bands = len(tex["lv"])
    u = np.arange(bands) / max(bands - 1, 1)
    mods["tilt"] = vary * float(var.get("tilt", 0.0)) * float(z[0])
    mods["band"] = vary * float(var.get("band", 0.0)) * np.sqrt(2.0 / 3.0) * sum(
        float(z[1 + k]) * np.cos(np.pi * (k + 1) * u + phi[k]) for k in range(3))
    mods["depth"] = float(2.0 ** (vary * float(var.get("depth", 0.0)) * z[4]))
    mods["rate"] = float(2.0 ** (vary * float(var.get("rate", 0.0)) * z[5]))
    mods["pitch"] = float(2.0 ** (vary * float(var.get("f0", 0.0)) * z[6] / 1200.0))
    return tex, mods


def _morph_texture(p: dict, q: dict, x: float) -> dict:
    """Texture `x` of the way from `p` to `q`: levels, level distributions,
    modulation weights and loadings are interpolated; the event and harmonic
    layers are those of the nearer one, with the event rate and level moved."""
    out = copy.deepcopy(p if x < 0.5 else q)

    def lerp(a, b):
        return ((1.0 - x) * np.asarray(a, dtype=float) + x * np.asarray(b, dtype=float)).tolist()

    for k in ("lv", "q", "ms", "cs", "cf", "sp"):
        if k in p and k in q and np.shape(p[k]) == np.shape(q[k]):
            out[k] = lerp(p[k], q[k])
    sa, sb = p.get("sw"), q.get("sw")
    if sa and sb:
        out["sw"] = {k: lerp(sa[k], sb[k]) for k in ("j", "d", "ac", "sh") if k in sa and k in sb}
        out["sw"]["p"] = float(np.exp((1 - x) * np.log(sa["p"]) + x * np.log(sb["p"])))
    elif sa or sb:  # the swell of one flattens out towards the other
        out["sw"] = copy.deepcopy(sa or sb)
        out["sw"]["sh"] = (np.asarray(out["sw"]["sh"], dtype=float) * ((1.0 - x) if sa else x)).tolist()
    if "rms" in p and "rms" in q:
        out["rms"] = float(np.exp((1 - x) * np.log(max(p["rms"], 1e-6)) + x * np.log(max(q["rms"], 1e-6))))
    ea, eb = p.get("ev"), q.get("ev")
    if ea and eb:
        ev = out["ev"]
        ev["rate"] = float(np.exp((1 - x) * np.log(max(ea["rate"], 1e-3)) + x * np.log(max(eb["rate"], 1e-3))))
        a, b = list(ea["amp"]), list(eb["amp"])
        if int(a[0]) == int(b[0]) and len(a) == len(b):
            ev["amp"] = [a[0]] + lerp(a[1:], b[1:])
    elif ea or eb:  # the events of one fade out towards the other
        w = (1.0 - x) if ea else x
        if "ev" in out:
            out["ev"]["rate"] = float(out["ev"]["rate"]) * w
        elif w > 0.0:
            out["ev"] = copy.deepcopy(ea or eb)
            out["ev"]["rate"] = float(out["ev"]["rate"]) * w
    return out


def render_texture(preset: dict, n: int, sr: int, rng: np.random.Generator, *, crng: np.random.Generator | None = None,
                   loop: bool = False, level: float = 1.0, rate: float = 1.0, pitch: float = 1.0, rpm: float = 1.0,
                   tilt: float = 0.0, depth: float = 1.0, vary: float = 1.0, proto: int | None = None,
                   layers: tuple[str, ...] = ("noise", "events", "harm"), gains: dict | None = None,
                   channels: int = 2, kernel_fn=None, even: bool = False) -> np.ndarray:
    """A sustained sound from its fitted statistics, `n` samples at `sr`.

    preset  a family (`protos` + `var`: fitted clips of one class and the
            spreads between them, drawn with `crng`) or one texture.

    noise   every ERB band at its fitted level `lv`. Its level over time is a
            unit Gaussian process with the fitted modulation weights `ms`
            (octave bands of modulation rate, 0.06-128 Hz) and shared
            modulators (`cs` below 4 Hz: gusts, swells, level and tilt moving
            together; `cf` above: bursts across bands), mapped point by point
            onto the band's fitted level distribution `q`.
    events  the micro-event layer `ev`: onsets at the fitted rate, regular,
            Poisson or in bursts, each a small kernel drawn from the fitted
            distributions of energy, frequency, decay and chirp.
            `kernel_fn(rng, i) -> np.ndarray` replaces the built-in kernel
            (e.g. a fitted three-part event).
    harm    the periodic layer `har` of a rotary source: harmonics of f0 with
            jitter, shimmer and drift, and the noise bands pulsing with the
            cycle (`cyd` / `cyp`).
    (A swell `sw`, the slow cycle of a shore, belongs to the noise layer:
    cycles of the fitted period with their spread of length and depth, every
    band group following its fitted course through the cycle.)
    even   (for fitting) the slowest modulation octaves at their expected
            power and not at this draw's.

    loop    the output is exactly periodic in `n` samples (no fades): it can
            be played end to end. Otherwise both ends get a short fade.
    level   linear gain; `rate` scales the event rate and the f0 drift speed.
    pitch   transposes f0 with its harmonics, and the event frequencies.
    rpm     runs a rotary source faster or slower (1 = as recorded): f0 and
            the cycle-locked pulsing follow, the harmonics are re-read from
            the recorded spectral envelope (the body does not change size),
            and the level rises 3 dB per doubling.
    tilt    dB / octave around 1 kHz on the noise; `depth` scales the level
            distributions about their medians (0 = stationary noise).
    vary    scale of the family's clip-to-clip spreads (0 = the fitted clip).
    """
    gains = gains or {}
    crng = crng if crng is not None else rng
    tex, mods = texture_instance(preset, crng, vary, proto)
    preset = tex
    rate = float(rate) * mods["rate"]
    pitch = float(pitch) * mods["pitch"]
    depth = float(depth) * mods["depth"]
    rpm = max(float(rpm), 0.05)
    bands = len(preset["lv"])
    N = int(n) if loop else fast_len(n + int(0.05 * sr))
    bk = Bank(N, sr, bands)
    fc = bk.fc
    dur = N / sr
    df = 1.0 / dur
    out = np.zeros((channels, N))
    # the recording's long-term spectrum inside the bands (`sp`): forty half-overlapping bands
    # of noise cannot follow a spectrum that falls off a cliff within one band, and without it
    # the loud side's noise stands in the quiet side (up to 30 dB over the source)
    gsp = fine_gain(preset["sp"], np.fft.rfftfreq(N, 1.0 / sr)) if preset.get("sp") is not None else None

    # -- the cycle of a rotary source (shared by the harmonic layer and the pulsing noise)
    har = preset.get("har") if "harm" in layers else None
    phase = None
    if har:
        f_fit = float(har["f0"])
        f0 = f_fit * pitch * rpm
        cycles = max(1, int(round(f0 * dur)))
        f0 = cycles / dur if loop else f0
        nb_ = int(min(N // 2 - 1, max(4, 4.0 * f0 * dur)))
        fdr = np.arange(1, nb_ + 1) * df
        d_c, d_r = (list(har.get("drift", (0.0, 1.0))) + [1.0])[:2]
        d_r = max(float(d_r) * rate, 0.05)
        S = _gauss_spec(crng, nb_) / (1.0 + (fdr / d_r) ** 2)  # slow drift
        drift = _from_spec(S, N)
        sd = float(np.std(drift))
        drift = drift * (float(d_c) / sd) if sd > 0 else drift
        Sj = _gauss_spec(crng, nb_) * (fdr > d_r)  # cycle-to-cycle jitter, up to 4 f0
        jit = _from_spec(Sj, N)
        sj = float(np.std(jit))
        jit = jit * (float(har.get("jit", 0.0)) / 100.0 / sj) if sj > 0 else jit
        fi = f0 * 2.0 ** (drift / 1200.0) * (1.0 + jit)
        phase = np.cumsum(fi) / sr
        if loop:
            phase += (cycles - (phase[-1] + fi[0] / sr - phase[0])) * np.arange(N) / N
            phase -= phase[0]
        h_db = np.asarray(har["h"], dtype=float)
        hp = np.asarray(har.get("ph", np.zeros(len(h_db))), dtype=float)
        if rpm != 1.0:
            # source-filter: harmonic k now sits at k f0 rpm and takes the level the recording has there
            k_new = np.arange(1, int(max(1, np.floor(len(h_db) / rpm))) + 1)
            h_db = np.interp(k_new * rpm, np.arange(1, len(h_db) + 1), h_db) + 10.0 * np.log10(rpm)
            hp = np.r_[hp, np.zeros(max(0, len(h_db) - len(hp)))][: len(h_db)]
        hmax = int(min(len(h_db), np.floor(0.45 * sr / (f0 * 2.0 ** (3 * abs(float(d_c)) / 1200.0)))))
        if hmax >= 1:
            tab_n = 4096
            spec = np.zeros(tab_n // 2 + 1, dtype=complex)
            hh = np.arange(1, hmax + 1)
            spec[hh] = 10.0 ** (h_db[:hmax] / 20.0) * np.exp(1j * hp[:hmax]) * 0.5 * tab_n
            table = np.fft.irfft(spec, tab_n)
            table = np.r_[table, table[0]]
            x = np.interp((phase % 1.0) * tab_n, np.arange(tab_n + 1), table)
            Ss = _gauss_spec(crng, nb_) * (fdr < 0.5 * f0)
            sh = _from_spec(Ss, N)
            ss = float(np.std(sh))
            if ss > 0:
                x *= 10.0 ** (np.minimum(sh * (min(float(har.get("shim", 0.0)), SHIM_MAX) / ss), SWING_MAX) / 20.0)
            out += x * 10.0 ** (float(gains.get("harm", 0.0)) / 20.0)

    # -- noise bands with imposed envelope statistics
    if "noise" in layers:
        lv = (np.asarray(preset["lv"], dtype=float) + (tilt + mods["tilt"]) * np.log2(fc / 1000.0)
              + float(gains.get("noise", 0.0)) + (10.0 * np.log10(rpm) if har else 0.0))
        if mods["band"] is not None:
            lv = lv + mods["band"]
        q = np.asarray(preset["q"], dtype=float) if preset.get("q") is not None else None
        ms = np.asarray(preset["ms"], dtype=float) if preset.get("ms") is not None else None
        cs = np.asarray(preset["cs"], dtype=float) if preset.get("cs") is not None else np.zeros((bands, 0))
        cf = np.asarray(preset["cf"], dtype=float) if preset.get("cf") is not None else np.zeros((bands, 0))
        coh = np.asarray(preset["coh"], dtype=float) if preset.get("coh") is not None else _default_coh(fc) * 0.6
        fm = tex_mod_centers(ms.shape[1]) if ms is not None else tex_mod_centers()
        nmod = int(min(N // 2 - 1, fm[-1] * np.sqrt(2.0) * dur))
        fbin = np.arange(1, nmod + 1) * df
        is_slow = fbin < MOD_SPLIT
        com_s = [_gauss_spec(rng, nmod) for _ in range(cs.shape[1])]
        com_f = [_gauss_spec(rng, nmod) for _ in range(cf.shape[1])]
        dc_s = rng.standard_normal(cs.shape[1])
        cyd = np.asarray(har["cyd"], dtype=float) if har and har.get("cyd") is not None else None
        cyp = np.asarray(har["cyp"], dtype=float) if har and har.get("cyp") is not None else None
        Y = [np.zeros(N // 2 + 1, dtype=complex) for _ in range(channels)]
        floor = lv.max() - 80.0
        sw = preset.get("sw") if depth > 0.0 else None
        if sw:  # the cycles of a swell (drawn only when there is one: other presets render as before)
            sw_b, sw_a = swell_cycles(sw, dur, rng, loop)
            sw_sh = np.asarray(sw["sh"], dtype=float)
        for b in range(bands):
            m = int(bk.m[b])
            own = _gauss_spec(rng, nmod)
            dc_own = float(rng.standard_normal())
            if bk.k1[b] <= bk.k0[b]:
                continue
            carr = [bk.carrier(rng, b) for _ in range(channels)]
            if lv[b] < floor:  # nothing is added where the recording has nothing
                continue
            env2 = np.ones(m)
            if q is not None and depth > 0.0:
                gi = b * len(q) // bands
                curve, mean = level_curve(q[gi], depth)
                if curve[-1] - curve[0] > 0.05:
                    w_db = ms[b * len(ms) // bands] if ms is not None else np.zeros(len(fm))
                    dens, held = _mod_density(w_db, fm, nmod, df)
                    ls, lf = cs[b], cf[b]
                    S = np.where(is_slow, np.sqrt(max(1.0 - float(np.sum(ls**2)), 0.0)),
                                 np.sqrt(max(1.0 - float(np.sum(lf**2)), 0.0))) * own
                    for kq in range(len(ls)):
                        S = S + np.where(is_slow, ls[kq], 0.0) * com_s[kq]
                    for kq in range(len(lf)):
                        S = S + np.where(is_slow, 0.0, lf[kq]) * com_f[kq]
                    if even:
                        S = _even_spec(S, fbin, fm)
                    g = _from_spec(S * np.sqrt(0.25 * dens), m)
                    if held > 0.0 and not loop:
                        g = g + np.sqrt(held) * (float(np.sum(ls * dc_s))
                                                 + np.sqrt(max(1.0 - float(np.sum(ls**2)), 0.0)) * dc_own)
                    else:
                        held = 0.0
                    # the driver has unit variance whatever part of the modulation range this band
                    # (its own rate) and this length can carry: the level distribution is then the
                    # fitted one, and the band's mean power its fitted level
                    kept = float(np.sum(dens[: max(0, min(nmod, m // 2 - 1))])) + held
                    # (up to a factor two: beyond that the missing part is the band noise's own flutter)
                    g = g / np.sqrt(max(kept, 0.25))
                    env2 = 10.0 ** (np.interp(g, Q_Z, curve) / 10.0) / mean
            if sw:
                row = sw_sh[b * len(sw_sh) // bands]
                # (over the mean power of the mean cycle: the band keeps its fitted level)
                env2 = env2 * (10.0 ** (swell_db(row, sw_b, sw_a * depth, bk.times(b), dur if loop else 0.0) / 10.0)
                               / float(np.mean(10.0 ** (depth * row / 10.0))))
            if cyd is not None and phase is not None:
                php = np.interp(bk.times(b) * sr, np.arange(N), phase)
                cyc = np.ones(m)
                for hq in range(cyd.shape[1]):
                    cyc += 2.0 * cyd[b, hq] * np.cos(TAU * (hq + 1) * php + cyp[b, hq])
                cyc = np.maximum(cyc, 0.05)
                env2 = env2 * cyc / float(np.mean(cyc))
            a = np.sqrt(env2 * 10.0 ** (lv[b] / 10.0))
            bk.add(Y[0], carr[0] * a, b)
            if channels == 2:
                bk.add(Y[1], (coh[b] * carr[0] + np.sqrt(max(1.0 - coh[b] ** 2, 0.0)) * carr[1]) * a, b)
        for c in range(channels):
            out[c] += bk.synth(Y[c] * gsp if gsp is not None else Y[c])

    # -- micro-events
    ev = preset.get("ev") if "events" in layers else None
    if ev and float(ev.get("rate", 0.0)) * rate > 0.0:
        lam = float(ev["rate"]) * rate
        times = event_times(rng, dur, lam, float(ev.get("c", 1.0)), float(ev.get("fb", 1.0)))
        cnt = len(times)
        if cnt:
            f_med, f_sd = ev.get("f", (2000.0, 0.5))
            t_med, t_sd, t_sl = (list(ev.get("t60", (0.02, 0.2))) + [0.0])[:3]
            c_med, c_sd = ev.get("chirp", (0.0, 0.0))
            ton = float(ev.get("ton", 0.0))
            nk = int(min(cnt, ev.get("kernels", 40)))
            kernels = []
            for i in range(nk):
                if kernel_fn is not None:
                    kernels.append(np.asarray(kernel_fn(crng, i), dtype=float))
                    continue
                zf = float(np.clip(crng.standard_normal(), -2.5, 2.5))
                fk = float(f_med) * pitch * 2.0 ** (float(f_sd) * zf)
                # a higher event is a shorter one by the fitted law (bubbles: Minnaert / van den Doel)
                tk = (float(t_med) * 2.0 ** (float(t_sl) * float(f_sd) * zf)
                      * 10.0 ** (float(t_sd) * float(np.clip(crng.standard_normal(), -2.5, 2.5))))
                ck = float(c_med) + float(c_sd) * float(np.clip(crng.standard_normal(), -2.5, 2.5))
                # each kernel is either mostly tonal or mostly noise, in the fitted proportion
                tk_ton = float(crng.uniform() < ton) if 0.0 < ton < 1.0 else ton
                kernels.append(micro_kernel(ev, sr, crng, fk, tk, ck, tk_ton, bands))
            amps = 10.0 ** ((event_levels(rng, ev.get("amp", (0, -40.0, 6.0, -60.0, -20.0)), cnt)
                             + float(gains.get("events", 0.0))) / 20.0)
            which = rng.integers(0, nk, cnt)
            pans = rng.uniform(-1.0, 1.0, cnt) * float(ev.get("width", 0.6)) if channels == 2 else np.zeros(cnt)
            lay = np.zeros((channels, N))
            pos = (times * sr).astype(int)
            for i in range(cnt):
                ker = kernels[int(which[i])]
                p0 = int(pos[i])
                kl = min(len(ker), N)
                gl = [1.0] if channels == 1 else [np.cos((pans[i] + 1.0) * np.pi / 4.0) * np.sqrt(2.0),
                                                  np.sin((pans[i] + 1.0) * np.pi / 4.0) * np.sqrt(2.0)]
                e1 = min(N, p0 + kl)
                for c in range(channels):
                    lay[c, p0:e1] += amps[i] * gl[c] * ker[: e1 - p0]
                    if loop and e1 - p0 < kl:  # wrap the tail round to the start
                        lay[c, : kl - (e1 - p0)] += amps[i] * gl[c] * ker[e1 - p0 : kl]
            if gsp is not None:
                lay = np.fft.irfft(np.fft.rfft(lay, axis=1) * gsp[None, :], N, axis=1)
            out += lay

    out = out[:, :n] * (level * float(preset.get("rms", REF_RMS)) / REF_RMS)
    if not loop:
        e = min(n, max(2, int(0.01 * sr)))
        out[:, :e] *= _ramp(e)
        out[:, -e:] *= _ramp(e)[::-1]
    return out[0] if channels == 1 else out.T.copy()



# -- the engine interface ---------------------------------------------------------------


from ..fits import PRESETS  # noqa: E402  (every fitted preset, each loaded on first use)


def render(name_or_params, n: int, sr: int, rng: np.random.Generator, **controls) -> np.ndarray:
    """The engine contract: a preset name (or a params dict) to `(n, 2)`
    audio. Dispatches on the preset's `kind`."""
    p = PRESETS[name_or_params] if isinstance(name_or_params, str) else name_or_params
    if p.get("kind", "event") == "texture":
        return render_texture(p, n, sr, rng, **controls)
    return render_event(p, n, sr, rng, **controls)
