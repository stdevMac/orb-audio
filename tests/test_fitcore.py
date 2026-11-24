"""The fitted three-part model: analysis recovers what synthesis put in, the
renderer is deterministic, click-free and numpy-only."""

from __future__ import annotations

import ast
import json
import pathlib

import numpy as np
import pytest

from orb.render.engines import core

SR = 48000
TAU = 2.0 * np.pi
ROOT = pathlib.Path(__file__).resolve().parents[1]
FC = core.band_centers()


def _event_preset() -> dict:
    B = core.N_BANDS
    return {
        "kind": "event", "contact": 0.0006, "dur": 1.0,
        "modes": {"f": [412.0, 987.0, 1630.0, 2890.0, 4470.0, 7120.0],
                  "t60": [0.9, 0.7, 0.45, 0.3, 0.2, 0.12],
                  "a": [0.30, 0.22, 0.18, 0.12, 0.10, 0.06],
                  "ph": [0.3, -1.2, 2.0, 0.7, -2.5, 1.1]},
        "trans": {"f": [5200.0], "t60": [0.006], "a": [0.25], "ph": [0.4]},
        "resid": {"lv": (-34.0 - 5.0 * np.abs(np.log2(FC / 3000.0))).tolist(),
                  "t1": np.interp(np.log2(FC), [np.log2(50), np.log2(20000)], [0.25, 0.04]).tolist(),
                  "xb": [60.0] * B, "t2": np.interp(np.log2(FC), [np.log2(50), np.log2(20000)], [0.25, 0.04]).tolist(),
                  "atk": 0.0005},
    }


def _texture_preset() -> dict:
    B = core.N_BANDS
    ms = np.full((B, core.N_MOD), -30.0)
    ms[:, 2:5] = -8.0  # modulated around 2-8 Hz
    return {"kind": "texture", "lv": (-32.0 - 4.0 * np.abs(np.log2(FC / 800.0))).tolist(), "ms": ms.tolist(),
            "cc": np.full((B, 1), 0.8).tolist(),
            "ev": {"rate": 12.0, "ioi_cv": 1.0, "lv": -30.0, "amp": (0.0, 5.0), "f": (2500.0, 0.6),
                   "t60": (0.03, 0.2), "chirp": (0.0, 0.0), "ton": 0.3, "prof": [0.0] * B},
            "har": {"f0": 31.0, "h": [-22.0, -25.0, -30.0, -34.0, -40.0], "ph": [0.0, 1.0, 2.0, 0.5, 0.2],
                    "jit": 0.8, "shim": 1.0, "drift": (12.0, 0.4)}}


def test_filter_bank_is_power_complementary():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(SR)
    p = core.band_power(x, SR)
    # white noise: the bands hold all the power between 30 Hz and 21.5 kHz
    assert abs(p.sum() / (21470.0 / 24000.0) - 1.0) < 0.03
    t = np.arange(SR) / SR
    assert abs(core.band_power(0.5 * np.cos(core.TAU * 1234.0 * t), SR).sum() - 0.125) < 1e-3


def test_event_is_deterministic_and_click_free():
    p = _event_preset()
    a = core.render_event(p, SR, SR, np.random.default_rng(7), crng=np.random.default_rng(1))
    b = core.render_event(p, SR, SR, np.random.default_rng(7), crng=np.random.default_rng(1))
    c = core.render_event(p, SR, SR, np.random.default_rng(8), crng=np.random.default_rng(1))
    assert a.shape == (SR, 2) and np.array_equal(a, b) and not np.array_equal(a, c)
    assert np.isfinite(a).all() and 0.3 < np.abs(a).max() < 3.0
    # starts and ends at zero, and no step anywhere larger than the signal's own slope allows
    assert np.abs(a[0]).max() == 0.0 and np.abs(a[-1]).max() < 1e-6
    assert np.abs(a[:4]).max() < 0.02 * np.abs(a).max()
    # an event that is cut by the buffer still ends without a click
    cut = core.render_event(p, SR // 10, SR, np.random.default_rng(7), vary=0.0)
    assert np.abs(cut[-1]).max() < 1e-6 and np.abs(np.diff(cut[-48:], axis=0)).max() < 0.05
    # delayed start: silence before `at`
    late = core.render_event(p, SR, SR, np.random.default_rng(7), at=4800, vary=0.0)
    assert np.abs(late[:4800]).max() == 0.0 and np.abs(late[4800:4803]).max() < 0.02


def test_event_controls_act_physically():
    p = _event_preset()

    def centroid(y):
        s = np.abs(np.fft.rfft(y[:, 0])) ** 2
        return float(np.sum(s * np.fft.rfftfreq(len(y), 1 / SR)) / np.sum(s))

    def r(**kw):
        return core.render_event(p, SR, SR, np.random.default_rng(3), vary=0.0, **kw)

    base = r()
    assert np.abs(r(effort=2.0)).max() > 1.6 * np.abs(base).max()
    assert centroid(r(effort=4.0)) > centroid(base) > centroid(r(effort=0.25))  # harder = shorter contact = brighter
    assert centroid(r(hardness=0.9)) > centroid(base) > centroid(r(hardness=0.1))
    assert centroid(r(size=2.0)) < 0.7 * centroid(base)  # twice the size: an octave down
    # ... and rings twice as long
    def t30(y):
        e = np.cumsum((y[:, 0] ** 2)[::-1])[::-1]
        return int(np.argmax(e < e[0] * 1e-3))
    big = core.render_event(p, 3 * SR, SR, np.random.default_rng(3), vary=0.0, size=2.0, parts=("modes",))
    one = core.render_event(p, 3 * SR, SR, np.random.default_rng(3), vary=0.0, parts=("modes",))
    assert 1.6 < t30(big) / t30(one) < 2.4
    assert t30(r(damping=4.0)) < 0.5 * t30(base)
    assert not np.allclose(r(position=0.5), r(position=0.12))


def test_morph_goes_from_one_preset_to_the_other():
    p = _event_preset()
    q = _event_preset()
    q["modes"]["f"] = [f * 1.5 for f in q["modes"]["f"]]
    q["resid"]["lv"] = [v - 12.0 for v in q["resid"]["lv"]]
    m0, m1, mh = core.morph(p, q, 0.0), core.morph(p, q, 1.0), core.morph(p, q, 0.5)
    assert np.allclose(sorted(m0["modes"]["f"]), p["modes"]["f"]) and np.allclose(sorted(m1["modes"]["f"]), q["modes"]["f"])
    assert np.allclose(sorted(mh["modes"]["f"]), np.asarray(p["modes"]["f"]) * 1.5**0.5)
    assert np.allclose(mh["resid"]["lv"], np.asarray(p["resid"]["lv"]) - 6.0)
    y = core.render_event(mh, SR // 2, SR, np.random.default_rng(0), vary=0.0)
    assert np.isfinite(y).all() and np.abs(y).max() > 0.1


def test_family_draws_vary_within_the_fitted_spread():
    fam = {"kind": "event", "protos": [_event_preset(), _event_preset()],
           "var": {"f_jit": 4.0, "a_jit": 2.0, "tilt": 0.5, "t60_jit": 0.03, "resid": 1.5, "trans": 2.0, "level": 1.0,
                   "contact": 0.05, "f_obj": 0.2, "f_mode": 6.0, "t60_obj": 0.05}}
    f0 = np.asarray(fam["protos"][0]["modes"]["f"])
    devs = []
    for s in range(40):
        inst = core.instance(fam, np.random.default_rng(s), np.random.default_rng(100 + s), proto=0)
        devs.append(1200 * np.log2(np.asarray(inst["modes"]["f"]) / f0))
    sd = float(np.std(np.concatenate(devs)))
    assert 3.0 < sd < 12.0  # f_mode and f_jit together: ~7 cents
    a = core.render_event(fam, SR // 2, SR, np.random.default_rng(1), crng=np.random.default_rng(5))
    b = core.render_event(fam, SR // 2, SR, np.random.default_rng(1), crng=np.random.default_rng(5))
    c = core.render_event(fam, SR // 2, SR, np.random.default_rng(2), crng=np.random.default_rng(5))
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert np.array_equal(core.render_event(fam, 4800, SR, np.random.default_rng(1), vary=0.0, proto=0),
                          core.render_event(fam["protos"][0], 4800, SR, np.random.default_rng(1), vary=0.0))


def test_texture_is_deterministic_loops_and_has_the_fitted_spectrum():
    p = _texture_preset()
    n = 2 * SR
    a = core.render_texture(p, n, SR, np.random.default_rng(4), loop=True)
    b = core.render_texture(p, n, SR, np.random.default_rng(4), loop=True)
    assert a.shape == (n, 2) and np.array_equal(a, b) and np.isfinite(a).all()
    # loop: the wrap is as smooth as the inside (noise and harmonics; events are placed circularly)
    q = dict(p)
    q.pop("ev")
    y = core.render_texture(q, n, SR, np.random.default_rng(4), loop=True)[:, 0]
    inner = np.abs(np.diff(y))
    assert abs(y[0] - y[-1]) < 1.5 * np.percentile(inner, 99.9)
    # two periods of the loop are one continuous signal: no energy at non-multiples of 1/n beyond leakage
    # not a loop: fades at both ends
    z = core.render_texture(p, n, SR, np.random.default_rng(4))
    assert np.abs(z[0]).max() == 0.0 and np.abs(z[-1]).max() < 1e-9
    # the noise layer alone has the fitted band levels
    only = core.render_texture(p, 4 * SR, SR, np.random.default_rng(5), layers=("noise",), channels=1)
    got = 10 * np.log10(core.band_power(only, SR))
    assert np.abs(got - np.asarray(p["lv"]))[2:-1].max() < 2.0
    # the harmonic layer alone is periodic at f0
    h = core.render_texture(p, 2 * SR, SR, np.random.default_rng(5), layers=("harm",), channels=1)
    s = np.abs(np.fft.rfft(h * np.hanning(len(h))))
    assert abs(np.argmax(s) * SR / len(h) - 31.0) < 1.5


def test_engines_are_numpy_only():
    """Nothing under src/orb/render/engines or fits may import beyond numpy
    and the standard library (the renderer runs in Pyodide)."""
    allowed = {"numpy", "__future__", "copy", "importlib", "math"}
    for sub in ("engines", "fits"):
        for path in (ROOT / "src" / "orb" / "render" / sub).glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                names = []
                if isinstance(node, ast.Import):
                    names = [a.name.split(".")[0] for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    names = [(node.module or "").split(".")[0]]
                for nm in names:
                    assert nm in allowed, f"{path.name} imports {nm}"


def test_engine_registry_contract():
    from orb.render import engines

    assert "core" in engines.available()
    y = engines.render(_event_preset(), 4800, SR, np.random.default_rng(0))
    assert y.shape == (4800, 2)
    y = engines.engine("core").render(_texture_preset(), 4800, SR, np.random.default_rng(0))
    assert y.shape == (4800, 2)
    for name, (eng, params) in engines.presets().items():
        out = engines.render(name, 9600, SR, np.random.default_rng(0))
        assert out.shape == (9600, 2) and np.isfinite(out).all(), name


# -- analysis (scipy) ---------------------------------------------------------------

scipy = pytest.importorskip("scipy")


def test_fit_recovers_a_known_event():
    from orb.fit.event import fit_event

    p = _event_preset()
    x = core.render_event(p, SR, SR, np.random.default_rng(11), vary=0.0, channels=1)
    inst, diag = fit_event(x, SR)
    f_fit, t_fit, a_fit = (np.asarray(inst["modes"][k]) for k in ("f", "t60", "a"))
    for f, t60, a in zip(p["modes"]["f"], p["modes"]["t60"], p["modes"]["a"]):
        i = int(np.argmin(np.abs(f_fit - f)))
        assert abs(f_fit[i] - f) < 0.002 * f, (f, f_fit[i])
        assert abs(np.log(t_fit[i] / t60)) < 0.15, (f, t60, t_fit[i])
        assert abs(20 * np.log10(a_fit[i] / (a / np.abs(x).max()))) < 1.5, (f, a, a_fit[i])
    assert abs(np.log(inst["contact"] / p["contact"])) < 0.7
    # the residual: band levels and decay times where the residual is audible
    lv = np.asarray(inst["resid"]["lv"]) + 20 * np.log10(np.abs(x).max())
    sel = np.asarray(p["resid"]["lv"]) > -50.0
    assert np.abs(lv - np.asarray(p["resid"]["lv"]))[sel].mean() < 3.0
    t1 = np.asarray(inst["resid"]["t1"])
    eff = np.where(np.asarray(inst["resid"]["xb"]) < 6.0, np.asarray(inst["resid"]["t2"]), t1)
    assert np.median(np.abs(np.log(eff[sel] / np.asarray(p["resid"]["t1"])[sel]))) < 0.35
    # and the resynthesis is the same sound
    from orb.fit import metrics

    y = core.render_event(inst, SR, SR, np.random.default_rng(12), vary=0.0, channels=1) * diag["peak"]
    assert metrics.logmel_distance(x, y, SR) < 3.0


def test_noise_is_not_fitted_as_modes():
    from orb.fit import modes as M

    rng = np.random.default_rng(3)
    x = rng.standard_normal(SR // 2) * np.exp(-np.arange(SR // 2) / (0.05 * SR))
    from orb.fit.event import fit_event
    from orb.fit.variation import part_db

    # the pole finder over-models on purpose; the significance test of the event fit is what
    # keeps a noise burst in the residual
    inst, diag = fit_event(x, SR)
    modes_db, resid_db, _ = part_db(inst)
    assert modes_db < resid_db - 6.0, (modes_db, resid_db, diag["modes"])


def _coloured(rng, n: int) -> np.ndarray:
    """Noise with a spectrum that falls away from 800 Hz."""
    S = np.fft.rfft(rng.standard_normal(n))
    f = np.maximum(np.fft.rfftfreq(n, 1 / SR), 20.0)
    return np.fft.irfft(S * 10.0 ** (-4.0 * np.abs(np.log2(f / 800.0)) / 20.0), n)


def test_fit_imposes_spectrum_level_distribution_and_modulation():
    from orb.fit import metrics, texstats
    from orb.fit.texture import fit_texture

    rng = np.random.default_rng(21)
    n = 6 * SR
    t = np.arange(n) / SR
    gust = np.exp(1.2 * np.sin(TAU * 3.0 * t + 2.0 * np.sin(TAU * 0.4 * t)))  # every band swells together at 3 Hz
    x = _coloured(rng, n) * gust
    q, diag = fit_texture(x, SR, events=False, harmonic=False, iters=4)
    assert q["v"] == 2 and "ev" not in q and "har" not in q
    ref = x * (0.1 / np.sqrt(np.mean(x**2)))
    y = core.render_texture(q, n, SR, np.random.default_rng(3), channels=1) * (0.1 / q["rms"])
    flat =core.render_texture({"kind": "texture", "v": 2, "lv": q["lv"]}, n, SR, np.random.default_rng(3), channels=1,
                               depth=0.0)
    # long-term spectrum as good as plain band noise, modulation spectrum far better
    assert metrics.spectrum_distance(ref, y, SR) < metrics.spectrum_distance(ref, flat, SR) + 0.5
    assert metrics.modspec_distance(ref, y, SR) < 0.6 * metrics.modspec_distance(ref, flat, SR)
    T, G = texstats.measure(ref, SR), texstats.measure(y, SR)
    live = T["live"]
    assert np.abs(T["lv"] - G["lv"])[live].mean() < 1.5
    # the level distributions (10 % to 90 % spread) and the common movement of the bands
    spread = lambda s: float(np.mean((s["q"][:, 5] - s["q"][:, 1])[live]))  # noqa: E731
    assert abs(spread(T) - spread(G)) < 0.25 * spread(T)
    assert float(np.mean(np.abs(np.asarray(q["cs"])[8:32]).max(axis=1))) > 0.5
    # no limiter needed: the level it is played at keeps the peaks under full scale
    st = core.render_texture(q, n, SR, np.random.default_rng(4))
    assert float(np.abs(st).max()) < 1.0 and abs(q["crest"] - np.abs(ref).max() / 0.1) < 0.01


def test_fit_recovers_harmonic_layer_with_rpm_control():
    from orb.fit.texture import find_f0, fit_texture

    rng = np.random.default_rng(22)
    n = 6 * SR
    t = np.arange(n) / SR
    ph = TAU * 31.0 * t + 0.3 * np.sin(TAU * 0.5 * t)
    x = sum(np.sin(k * ph + k) / k for k in range(1, 13)) + 0.3 * _coloured(rng, n) * (1.0 + 0.6 * np.sin(ph))
    q, diag = fit_texture(x, SR, events=False, select=False, iters=3)
    assert abs(q["har"]["f0"] / 31.0 - 1.0) < 0.03
    y = core.render_texture(q, 4 * SR, SR, np.random.default_rng(1), channels=1)
    f0, per = find_f0(y, SR)
    assert abs(f0 / 31.0 - 1.0) < 0.05 and per > 0.3
    fast, _ = find_f0(core.render_texture(q, 4 * SR, SR, np.random.default_rng(1), channels=1, rpm=2.0), SR)
    assert abs(fast / 62.0 - 1.0) < 0.06
    # without the layer nothing periodic is left (the noise bands alone do not carry f0)
    _, bare = find_f0(core.render_texture(q, 4 * SR, SR, np.random.default_rng(1), channels=1, layers=("noise",)), SR)
    assert bare < 0.5 * per


def _clicks(rng, n: int, rate: float) -> np.ndarray:
    x = 0.02 * _coloured(rng, n)
    k = np.arange(int(0.02 * SR))
    for s in np.sort(rng.integers(0, n - len(k), int(rate * n / SR))):
        f = 2500.0 * 2.0 ** rng.normal(0.0, 0.4)
        x[s : s + len(k)] += 10.0 ** (rng.normal(0.0, 4.0) / 20.0) * np.sin(TAU * f * k / SR) * np.exp(-k / (0.003 * SR))
    return x


def test_micro_events_are_detected_fitted_and_rendered_at_their_rate():
    from orb.fit import microevents
    from orb.fit.texture import fit_texture

    rng = np.random.default_rng(23)
    x = _clicks(rng, 6 * SR, 14.0)
    x *= 0.1 / np.sqrt(np.mean(x**2))
    det = microevents.detect(x, SR)
    sm = microevents.summary(det)
    assert 9.0 < sm["rate"] < 18.0 and 0.6 < sm["cv"] < 1.4  # Poisson onsets: CV near 1
    q, diag = fit_texture(x, SR, harmonic=False, select=False, iters=3)
    assert "ev" in q and 5.0 < q["ev"]["rate"] < 40.0
    lo, hi = q["ev"]["amp"][3], q["ev"]["amp"][4]
    assert hi - lo < 60.0  # the level law is cut at the data's own quantiles
    y = core.render_texture(q, 6 * SR, SR, np.random.default_rng(2), channels=1) * (0.1 / q["rms"])
    got = microevents.summary(microevents.detect(y, SR, det["thr"]))
    d = microevents.distance(sm, got)
    assert d["rate"] < 1.0 and d["total"] < 3.0, (sm, got)
    # the same detector on stationary noise finds (next to) nothing
    flat = _coloured(rng, 6 * SR)
    assert microevents.summary(microevents.detect(flat * (0.1 / np.sqrt(np.mean(flat**2))), SR))["rate"] < 1.0


def test_layers_that_do_not_help_held_out_statistics_are_dropped():
    from orb.fit.texture import fit_texture

    rng = np.random.default_rng(24)
    n = 8 * SR
    x = _coloured(rng, n) * np.exp(0.5 * np.sin(TAU * 0.7 * np.arange(n) / SR))  # wind-like: no events, no pitch
    q, diag = fit_texture(x, SR, iters=2)
    assert diag["picked"] == "noise" and "ev" not in q and "har" not in q, diag.get("select")


def test_texture_family_pools_clips_and_slow_modulation():
    from orb.fit import library

    base = {"kind": "texture", "v": 2, "lv": (-32.0 - 4.0 * np.abs(np.log2(FC / 800.0))).tolist(),
            "q": (np.outer(np.ones(20), core.Q_Z) * 3.0).tolist(), "ms": np.zeros((20, core.N_MODS)).tolist(),
            "cs": np.zeros((core.N_BANDS, 2)).tolist(), "cf": np.zeros((core.N_BANDS, 2)).tolist(), "rms": 0.1}
    insts = []
    for i in range(6):
        p = json.loads(json.dumps(base))
        p["lv"] = (np.asarray(p["lv"]) + (i - 2.5) * 0.8 * np.log2(FC / 1000.0)).tolist()  # clips differ in tilt
        ms = np.zeros((20, core.N_MODS))
        ms[:, :3] = -12.0 if i < 3 else -30.0  # the long clips (first three) saw strong slow movement
        p["ms"] = ms.tolist()
        insts.append(p)
    durs = [30.0, 30.0, 30.0, 4.0, 4.0, 4.0]
    library.pool_slow(insts, durs)
    ms = np.asarray(insts[4]["ms"])
    assert np.allclose(ms[:, :2], -12.0)  # under 1.5 / 4 s the short clip takes the class's slow bands
    assert np.allclose(ms[:, 3:], 0.0)
    var = library.texture_spreads(insts)
    assert 0.3 < var["tilt"] <= 1.5 and var["rate"] == 0.0
    fam = {"kind": "texture", "protos": insts[:3], "var": var}
    a = core.render(fam, SR, SR, np.random.default_rng(1), crng=np.random.default_rng(5), channels=1)
    b = core.render(fam, SR, SR, np.random.default_rng(1), crng=np.random.default_rng(6), channels=1)
    c = core.render(fam, SR, SR, np.random.default_rng(1), crng=np.random.default_rng(5), channels=1)
    assert np.array_equal(a, c) and not np.array_equal(a, b)
    tilt = lambda y: np.polyfit(np.log2(FC[4:36]), 10 * np.log10(core.band_power(y, SR))[4:36], 1)[0]  # noqa: E731
    assert abs(tilt(a) - tilt(b)) < 6.0  # another clip of the class, not another class


def test_label_filter_and_outliers():
    from orb.fit import library

    assert library.label_clash({"classes": ["metal_hit", "drip"]}, ("metal_hit",))
    assert not library.label_clash({"classes": ["metal_hit"]}, ("metal_hit",))
    assert not library.label_clash({"classes": ["steam", "hiss"]}, ("steam", "hiss"))
    feats = np.random.default_rng(0).normal(0.0, 1.0, (20, 6))
    feats[7] += 25.0
    odd = library.outliers(feats)
    assert odd[7] and odd.sum() <= 2


def test_recording_noise_stays_out_of_a_fitted_event():
    from orb.fit.event import T60_MAX, fit_event

    p = _event_preset()
    rng = np.random.default_rng(9)
    n = SR
    hiss = 2e-3 * rng.standard_normal(n + SR // 4)
    x = hiss.copy()
    x[SR // 4 :] += core.render_event(p, n, SR, np.random.default_rng(5), vary=0.0, channels=1)
    noise = core.band_power(hiss[: SR // 4], SR)
    inst, diag = fit_event(x[SR // 4 - 480 :], SR, noise=noise)
    rs = inst["resid"]
    assert max(max(rs["t1"]), max(rs["t2"])) <= 1.25 * T60_MAX
    y = core.render_event(inst, 11 * SR, SR, np.random.default_rng(6), vary=0.0, channels=1)
    tail = 20 * np.log10(max(float(np.abs(y[-SR // 4 :]).max()), 1e-12) / float(np.abs(y).max()))
    assert tail < -90.0, tail
    # one second in, the residual is far below the recording's hiss (it was not fitted as a slow decay)
    r = core.render_event(inst, 2 * SR, SR, np.random.default_rng(6), vary=0.0, channels=1, parts=("resid",))
    late = np.sqrt(np.mean(r[int(1.5 * SR) :] ** 2)) * diag["peak"]
    assert late < 0.1 * 2e-3, late


def test_second_contact_is_fitted_and_rendered():
    from orb.fit.event import fit_event

    p = _event_preset()
    one = core.render_event(p, SR // 2, SR, np.random.default_rng(5), vary=0.0, channels=1)
    lead = int(0.03 * SR)
    x = np.r_[0.5 * one[:lead], one[: len(one) - lead]]  # a lighter touch 30 ms before the hit
    inst, diag = fit_event(x, SR)
    assert abs(diag["offset"] - lead) < 0.004 * SR
    # the lighter contact is an event of its own, fitted on its own stretch
    sub = inst["hits"][0][1]
    assert abs(inst["lead"] - 0.03) < 0.004 and isinstance(sub, dict) and abs(sub["dur"] - 0.03) < 0.004
    y = core.render_event(inst, len(x), SR, np.random.default_rng(6), vary=0.0, channels=1)
    early, main = np.abs(y[: lead // 2]).max(), np.abs(y[lead : 2 * lead]).max()
    assert 0.2 * main < early < 0.9 * main
    z = core.render_event(inst, len(x), SR, np.random.default_rng(6), vary=0.0, channels=1)
    assert np.array_equal(y, z)


def test_coherence_of_stereo_material():
    from orb.fit.texture import coherence

    rng = np.random.default_rng(8)
    s, u = rng.standard_normal(2 * SR), rng.standard_normal(2 * SR)
    same = coherence(s, s, SR)
    apart = coherence(s, u, SR)
    assert same.shape == (core.N_BANDS,)
    assert float(np.median(same)) > 0.95 and float(np.median(apart)) < 0.35
