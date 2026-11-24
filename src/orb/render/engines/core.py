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

    def add(self, Y: np.ndarray, z: np.ndarray, b: int) -> None:
        """Add band signal `z` (baseband, the band's rate) into the full spectrum `Y`."""
        m, kc = int(self.m[b]), int(self.kc[b])
        Zb = np.fft.fft(z) * (0.5 / m)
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
        inst["_resid_db"] = vary * float(var.get("resid", 0.0)) * float(r.standard_normal())
        inst["_trans_db"] = vary * float(var.get("trans", 0.0)) * float(r.standard_normal())
        inst["_level_db"] = vary * float(var.get("level", 0.0)) * float(np.clip(r.standard_normal(), -2, 2))
        inst["_contact"] = 10.0 ** (vary * float(var.get("contact", 0.0)) * float(r.standard_normal()))
    return inst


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
    elif ra or rb:
        src = copy.deepcopy(ra or rb)
        src["lv"] = (np.asarray(src["lv"], dtype=float) + 20.0 * np.log10(max(1.0 - x if ra else x, 1e-4))).tolist()
        out["resid"] = src
    return out


def _morph_texture(p: dict, q: dict, x: float) -> dict:
    out = copy.deepcopy(p if x < 0.5 else q)

    def lerp(a, b):
        return ((1.0 - x) * np.asarray(a, dtype=float) + x * np.asarray(b, dtype=float)).tolist()

    out["lv"] = lerp(p["lv"], q["lv"])
    if "ms" in p and "ms" in q:
        out["ms"] = lerp(p["ms"], q["ms"])
    if "cc" in p and "cc" in q and np.shape(p["cc"]) == np.shape(q["cc"]):
        out["cc"] = lerp(p["cc"], q["cc"])
    ea, eb = p.get("ev"), q.get("ev")
    if ea and eb:
        ev = {}
        for k in ea:
            if k in eb:
                if k == "rate":
                    ev[k] = float(np.exp((1 - x) * np.log(max(ea[k], 1e-3)) + x * np.log(max(eb[k], 1e-3))))
                else:
                    ev[k] = lerp(ea[k], eb[k]) if np.ndim(ea[k]) else float((1 - x) * ea[k] + x * eb[k])
        out["ev"] = ev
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
    if inst.get("hits") or inst.get("lead"):
        # more than one contact on the same object: the main one `lead` s after the event starts,
        # the others at their own time and level, each a hit of its own (a softer one is duller)
        one = {k: v for k, v in inst.items() if k not in ("hits", "lead")}
        kw = dict(size=size, hardness=hardness, position=position, damping=damping, vary=0.0, parts=parts,
                  gains=gains, channels=channels)
        out = render_event(one, n, sr, rng, effort=effort, at=at + int(round(float(inst.get("lead", 0.0)) * sr)), **kw)
        for dt, g_db in inst.get("hits") or ():
            out = out + render_event(one, n, sr, rng, effort=effort * 10.0 ** (float(g_db) / 20.0),
                                     at=at + int(round(float(dt) * sr)), **kw)
        return out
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

    level = effort ** float(inst.get("vel_exp", 1.0)) * 10.0 ** (float(inst.get("_level_db", 0.0)) / 20.0)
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
            # nothing rings past the buffer: the tail of the padded FFT must be silent (it is circular)
            env[t > room / sr] = 0.0
            z1 = bk.carrier(rng, b)
            bk.add(Y, z1 * env, b)
            if Y2 is not None:
                z2 = bk.carrier(rng, b)
                bk.add(Y2, (coh[b] * z1 + np.sqrt(max(1.0 - coh[b] ** 2, 0.0)) * z2) * env, b)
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


def mod_centers(nm: int = N_MOD) -> np.ndarray:
    return MOD_F0 * 2.0 ** np.arange(nm)


def _mod_density(ms_db: np.ndarray, fm: np.ndarray, nbin: int, df: float) -> np.ndarray:
    """Per-bin variance density of a band's modulator from its octave-band
    modulation variances (dB): flat inside each octave band."""
    f = np.arange(1, nbin + 1) * df
    j = np.clip(np.round(np.log2(np.maximum(f, 1e-9) / fm[0])).astype(int), 0, len(fm) - 1)
    v = 10.0 ** (np.asarray(ms_db, dtype=float) / 10.0)
    counts = np.bincount(j, minlength=len(fm)).astype(float)
    inside = (f >= fm[0] / np.sqrt(2.0)) & (f <= fm[-1] * np.sqrt(2.0))
    return np.where(inside, v[j] / np.maximum(counts[j], 1.0), 0.0)


def _gauss_spec(rng: np.random.Generator, nbin: int) -> np.ndarray:
    g = rng.standard_normal(2 * nbin)
    return g[:nbin] + 1j * g[nbin:]


def _from_spec(S: np.ndarray, m: int) -> np.ndarray:
    """Real periodic signal of `m` samples from its positive-frequency bins
    1.. (bin 0 = 0); the same bins give the same curve at any `m`."""
    full = np.zeros(m // 2 + 1, dtype=complex)
    k = min(len(S), m // 2 - 1) if m >= 4 else 0
    full[1 : k + 1] = S[:k]
    return np.fft.irfft(full, m) * m


def micro_kernel(ev: dict, sr: int, rng: np.random.Generator, f: float, t60: float, chirp: float, ton: float,
                 bands: int = N_BANDS) -> np.ndarray:
    """One micro-event of the texture's event layer: a damped, chirped
    sinusoid (a bubble, a ping) mixed with a decaying noise burst that has the
    fitted event spectrum moved to `f` (a crackle, a grain, a drop)."""
    k = int(np.clip(1.3 * t60 * sr, 64, 2.0 * sr))
    t = np.arange(k) / sr
    env = np.exp(-LN1000 * t / max(t60, 1e-4))
    r = max(2, min(k // 4, int(0.1 / max(f, 50.0) * sr) + 2))
    env[:r] *= _ramp(r)
    out = np.zeros(k)
    if ton > 0.0:
        ph = TAU * f * (t + 0.5 * chirp * np.log(2.0) * t * t)  # f(t) = f 2^(chirp t), to first order
        s = np.sin(ph) * env
        e = float(np.sum(s * s))
        if e > 0:
            out += np.sqrt(ton) * s / np.sqrt(e)
    if ton < 1.0:
        N = fast_len(k)
        bk = Bank(N, sr, bands, 2)
        prof = np.asarray(ev.get("prof", np.zeros(bands)), dtype=float)
        fmed = float(ev.get("f", (1000.0, 0.0))[0])
        g = 10.0 ** (_shift_bands(prof, float(np.log2(max(f, 20.0) / max(fmed, 20.0))), bk.fc) / 20.0)
        Y = np.zeros(N // 2 + 1, dtype=complex)
        for b in range(bands):
            if bk.k1[b] > bk.k0[b]:
                kk = int(bk.k1[b] - bk.k0[b])
                gq = rng.standard_normal(2 * kk)
                Y[bk.k0[b] : bk.k1[b]] += (gq[:kk] + 1j * gq[kk:]) * bk.w[b] * g[b]
        s = np.fft.irfft(Y, N)[:k] * env
        e = float(np.sum(s * s))
        if e > 0:
            out += np.sqrt(1.0 - ton) * s / np.sqrt(e)
    return out


def event_times(rng: np.random.Generator, dur: float, rate: float, ioi_cv: float = 1.0) -> np.ndarray:
    """Onset times of a renewal process with `rate` events / s whose
    inter-onset intervals have coefficient of variation `ioi_cv` (1 = Poisson,
    < 1 regular, > 1 in bursts). Gamma intervals."""
    count = int(rate * dur * 1.5 + 8)
    if rate <= 0.0:
        return np.zeros(0)
    shape = 1.0 / max(ioi_cv, 0.05) ** 2
    gaps = rng.gamma(shape, 1.0 / (shape * rate), count)
    t = np.cumsum(gaps) - gaps[0] * rng.uniform()
    return t[t < dur]


def render_texture(preset: dict, n: int, sr: int, rng: np.random.Generator, *, crng: np.random.Generator | None = None,
                   loop: bool = False, level: float = 1.0, rate: float = 1.0, pitch: float = 1.0,
                   tilt: float = 0.0, depth: float = 1.0, layers: tuple[str, ...] = ("noise", "events", "harm"),
                   gains: dict | None = None, channels: int = 2, kernel_fn=None) -> np.ndarray:
    """A sustained sound from its fitted statistics, `n` samples at `sr`.

    noise   every ERB band at its fitted level `lv`, its envelope a log-normal
            process with the fitted modulation spectrum `ms` (dB variance of
            the log amplitude per octave of modulation frequency, 0.5-256 Hz,
            in excess of plain band noise) and the fitted
            cross-band envelope correlation (`cc`: loadings on shared
            modulators).
    events  the micro-event layer `ev`: onsets at the fitted rate and
            regularity, each a small kernel drawn from the fitted
            distributions of level, frequency, decay and chirp.
            `kernel_fn(rng, i) -> np.ndarray` replaces the built-in kernel
            (e.g. a fitted three-part event).
    harm    the periodic layer `har` for rotary machines: harmonics of f0 with
            jitter, shimmer and drift, and the noise bands pulsing with the
            cycle (`cyd` / `cyp`).

    loop    the output is exactly periodic in `n` samples (no fades): it can
            be played end to end. Otherwise both ends get a short fade.
    level   linear gain; `rate` scales the event rate and f0 drift speed;
    pitch   scales f0 and the event frequencies; `tilt` dB / octave around
            1 kHz on the noise; `depth` scales the modulation depth.
    """
    gains = gains or {}
    crng = crng if crng is not None else rng
    bands = len(preset["lv"])
    N = int(n) if loop else fast_len(n + int(0.05 * sr))
    bk = Bank(N, sr, bands)
    fc = bk.fc
    dur = N / sr
    df = 1.0 / dur
    fm = mod_centers(np.shape(preset["ms"])[1]) if preset.get("ms") is not None else mod_centers()
    out = np.zeros((channels, N))

    # -- the cycle of a rotary source (shared by the harmonic layer and the pulsing noise)
    har = preset.get("har") if "harm" in layers else None
    phase = None
    if har:
        f0 = float(har["f0"]) * pitch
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
        if "harm" in layers:
            h_db = np.asarray(har["h"], dtype=float)
            hp = np.asarray(har.get("ph", np.zeros(len(h_db))), dtype=float)
            hmax = int(min(len(h_db), np.floor(0.45 * sr / (f0 * 2.0 ** (3 * abs(float(d_c)) / 1200.0)))))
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
                x *= 10.0 ** (sh * (float(har.get("shim", 0.0)) / ss) / 20.0)
            out += x * 10.0 ** (float(gains.get("harm", 0.0)) / 20.0)

    # -- noise bands with imposed modulation statistics
    if "noise" in layers:
        lv = np.asarray(preset["lv"], dtype=float) + tilt * np.log2(fc / 1000.0) + float(gains.get("noise", 0.0))
        ms = preset.get("ms")
        cc = np.asarray(preset["cc"], dtype=float) if preset.get("cc") is not None else np.zeros((bands, 0))
        coh = np.asarray(preset["coh"], dtype=float) if preset.get("coh") is not None else _default_coh(fc) * 0.6
        nmod = int(min(N // 2 - 1, fm[-1] * np.sqrt(2.0) * dur))
        common = [_gauss_spec(rng, nmod) for _ in range(cc.shape[1])]
        cyd = np.asarray(har["cyd"], dtype=float) if har and har.get("cyd") is not None else None
        cyp = np.asarray(har["cyp"], dtype=float) if har and har.get("cyp") is not None else None
        Y = [np.zeros(N // 2 + 1, dtype=complex) for _ in range(channels)]
        floor = lv.max() - 80.0
        for b in range(bands):
            m = int(bk.m[b])
            own = _gauss_spec(rng, nmod)
            if bk.k1[b] <= bk.k0[b]:
                continue
            carr = [bk.carrier(rng, b) for _ in range(channels)]
            if lv[b] < floor:
                continue
            env2 = np.ones(m)
            if ms is not None and depth > 0.0:
                dens = _mod_density(ms[b], fm, nmod, df)
                # a slow band cannot carry the fast modulations: only what fits under its rate counts
                var = float(dens[: max(m // 2 - 1, 0)].sum()) * depth * depth
                if var > 1e-6:
                    load = cc[b] if cc.shape[1] else np.zeros(0)
                    rest = np.sqrt(max(1.0 - float(np.sum(load**2)), 0.02))
                    S = rest * own
                    for kq in range(len(load)):
                        S = S + load[kq] * common[kq]
                    g = _from_spec(S * np.sqrt(dens), m)
                    sg = float(np.std(g))
                    if sg > 0:
                        # amplitude modulator exp(g): `ms` is the variance of the log
                        # amplitude (nepers^2) in excess of what band noise has anyway
                        g = g * (np.sqrt(var) / sg)
                        env2 = np.exp(2.0 * g)
                        env2 /= float(np.mean(env2))
            if cyd is not None and phase is not None:
                php = np.interp(bk.times(b) * sr, np.arange(N), phase)
                cyc = np.ones(m)
                for hq in range(cyd.shape[1]):
                    cyc += 2.0 * cyd[b, hq] * np.cos(TAU * (hq + 1) * php + cyp[b, hq])
                env2 = env2 * np.maximum(cyc, 0.05)
                env2 /= float(np.mean(env2))
            a = np.sqrt(env2 * 10.0 ** (lv[b] / 10.0))
            bk.add(Y[0], carr[0] * a, b)
            if channels == 2:
                bk.add(Y[1], (coh[b] * carr[0] + np.sqrt(max(1.0 - coh[b] ** 2, 0.0)) * carr[1]) * a, b)
        for c in range(channels):
            out[c] += bk.synth(Y[c])

    # -- micro-events
    ev = preset.get("ev") if "events" in layers else None
    if ev and float(ev.get("rate", 0.0)) * rate > 0.0:
        lam = float(ev["rate"]) * rate
        times = event_times(rng, dur, lam, float(ev.get("ioi_cv", 1.0)))
        cnt = len(times)
        if cnt:
            a_mu, a_sd = ev.get("amp", (0.0, 6.0))
            f_med, f_sd = ev.get("f", (2000.0, 0.5))
            t_med, t_sd = ev.get("t60", (0.02, 0.2))
            c_med, c_sd = ev.get("chirp", (0.0, 0.0))
            ton = float(ev.get("ton", 0.0))
            nk = int(min(cnt, ev.get("kernels", 24)))
            kernels = []
            for i in range(nk):
                if kernel_fn is not None:
                    kernels.append(np.asarray(kernel_fn(crng, i), dtype=float))
                    continue
                fk = float(f_med) * pitch * 2.0 ** (float(f_sd) * float(np.clip(crng.standard_normal(), -2.5, 2.5)))
                tk = float(t_med) * 10.0 ** (float(t_sd) * float(np.clip(crng.standard_normal(), -2.5, 2.5)))
                ck = float(c_med) + float(c_sd) * float(crng.standard_normal())
                # each kernel is either mostly tonal or mostly noise, in the fitted proportion
                tk_ton = float(np.clip(ton + 0.25 * crng.standard_normal(), 0.0, 1.0)) if 0.0 < ton < 1.0 else ton
                kernels.append(micro_kernel(ev, sr, crng, fk, tk, ck, tk_ton, bands))
            # (the loud tail of a normal in dB is not in the recordings: no burst beyond +2 SD)
            amps = 10.0 ** ((float(a_mu) + float(a_sd) * np.clip(rng.standard_normal(cnt), -3.0, 2.0)) / 20.0)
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
            # set the layer's power to its fitted share of the texture
            target = 10.0 ** ((float(ev.get("lv", -20.0)) + float(gains.get("events", 0.0))) / 10.0) * rate
            p = float(np.mean(lay[0] ** 2))
            if p > 0:
                out += lay * np.sqrt(target / p)

    out = out[:, :n] * level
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
