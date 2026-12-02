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
    nom = core.render_event(fam["protos"][0], 4800, SR, np.random.default_rng(core.NOMINAL_SEED), vary=0.0)
    assert np.array_equal(core.render_event(fam, 4800, SR, np.random.default_rng(core.NOMINAL_SEED), vary=0.0, proto=0), nom)
    # (on another noise stream: the same prototype, at its own peak)
    one = core.render_event(fam["protos"][0], 4800, SR, np.random.default_rng(1), vary=0.0)
    assert np.allclose(core.render_event(fam, 4800, SR, np.random.default_rng(1), vary=0.0, proto=0),
                       one * (np.abs(nom).max() / np.abs(one).max()), rtol=0.0, atol=1e-12)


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
    allowed = {"numpy", "__future__", "copy", "importlib", "math", "base64", "zlib"}  # (stored envelopes; both in Pyodide)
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
    amp = q["ev"]["amp"]
    assert int(amp[0]) == 2 and len(amp) == 1 + len(core.EV_PROBS)  # the level distribution itself
    assert all(b >= a for a, b in zip(amp[1:], amp[2:])) and amp[-1] - amp[1] < 60.0
    lv = core.event_levels(np.random.default_rng(0), amp, 4000)
    assert lv.min() >= amp[1] and lv.max() <= amp[-1] and abs(np.median(lv) - amp[4]) < 1.0
    y = core.render_texture(q, 6 * SR, SR, np.random.default_rng(2), channels=1) * (0.1 / q["rms"])
    got = microevents.summary(microevents.detect(y, SR, det["thr"]))
    d = microevents.distance(sm, got)
    assert d["rate"] < 1.0 and d["total"] < 3.0, (sm, got)
    # the same detector on stationary noise finds (next to) nothing
    flat = _coloured(rng, 6 * SR)
    assert microevents.summary(microevents.detect(flat * (0.1 / np.sqrt(np.mean(flat**2))), SR))["rate"] < 1.0


def test_event_levels_are_calibrated_on_events_per_second_above_a_level():
    from orb.fit import microevents

    rng = np.random.default_rng(5)
    real = rng.normal(-20.0, 6.0, 3000)  # 100 events / s over 30 s
    same = rng.normal(-20.0, 6.0, 1000)  # the same over 10 s
    assert np.abs(microevents.exceedance_steps(real, 30.0, same, 10.0)[1:-1]).max() < 2.0
    # 6 dB too quiet: every level up by about that
    st = microevents.exceedance_steps(real, 30.0, same - 6.0, 10.0)
    assert np.all(np.abs(st[1:-1] - 6.0) < 2.0)
    # the right events among many weak detections of the noise: the loud levels stay where they
    # are (the quantiles of that sample would call them 10 dB too loud)
    ripple = np.r_[same, rng.normal(-45.0, 3.0, 4000)]
    st = microevents.exceedance_steps(real, 30.0, ripple, 10.0)
    assert np.abs(st[4:-1]).max() < 2.0 and np.all(st[:2] <= 0.0)
    assert np.percentile(real, 90) - np.percentile(ripple, 90) > 5.0
    # too few events at any level: up
    assert np.all(microevents.exceedance_steps(real, 30.0, same[:100], 10.0)[:6] > 2.0)
    ev = {"rate": 100.0, "amp": [2.0] + list(np.percentile(real, 100 * core.EV_PROBS)), "c": 1.0, "t60": (0.01, 0.1, 0.0)}
    sm = {"n": 1000, "lam": 100.0, "cv": float("nan"), "t60": float("nan")}
    out = microevents.calibrate(ev, sm, sm, levels=(real, 30.0, same - 6.0, 10.0))
    assert out["rate"] == 100.0 and 3.0 < out["amp"][5] - ev["amp"][5] < 7.0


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


def test_nothing_stands_over_the_source_at_a_spectral_cliff():
    from orb.fit import texstats
    from orb.fit.texture import fit_texture

    rng = np.random.default_rng(31)
    n = 6 * SR
    f = np.fft.rfftfreq(n, 1 / SR)
    # a recording that ends at 6 kHz (a low-pass 70 dB deep within a tenth of an octave) and bursts
    S = np.fft.rfft(_coloured(rng, n)) * 10.0 ** (-70.0 * np.clip(np.log2(np.maximum(f, 1.0) / 6000.0) * 10.0, 0.0, 1.0) / 20.0)
    x = np.fft.irfft(S, n) * np.exp(1.0 * np.sin(TAU * 5.0 * np.arange(n) / SR))
    x *= 0.1 / np.sqrt(np.mean(x**2))
    q, _ = fit_texture(x, SR, events=False, harmonic=False, iters=4)
    assert len(q["sp"]) == core.N_FINE
    ta = texstats.band_lv(x, SR)
    low = ta < ta.max() - 40.0
    assert low.sum() >= 4

    def over(p):
        ys = [core.render_texture(p, n, SR, np.random.default_rng(s), channels=1) * (0.1 / q["rms"]) for s in (1, 2)]
        tg = 10.0 * np.log10(np.mean([10.0 ** (texstats.band_lv(y, SR) / 10.0) for y in ys], axis=0))
        return float(np.max((tg - np.maximum(ta, ta.max() - 90.0))[low]))

    bare = {k: v for k, v in q.items() if k != "sp"}
    assert over(bare) > 10.0  # forty half-overlapping bands alone: the loud side's noise in the quiet side
    assert over(q) < 3.0
    # ... and the bands that carry the sound keep their level
    y = core.render_texture(q, n, SR, np.random.default_rng(1), channels=1) * (0.1 / q["rms"])
    assert np.abs(texstats.band_lv(y, SR) - ta)[ta > ta.max() - 30.0].mean() < 1.5


def test_event_family_level_is_calibrated_not_limited():
    from orb.fit import library

    fam = {"kind": "event", "protos": [_event_preset(), _event_preset()],
           "var": {"f_jit": 4.0, "a_jit": 2.0, "tilt": 0.5, "t60_jit": 0.03, "resid": 1.5, "trans": 2.0, "level": 3.0,
                   "contact": 0.05, "f_obj": 0.2, "f_mode": 6.0, "t60_obj": 0.05}}
    fam["protos"][1]["modes"]["a"] = [4.0 * a for a in fam["protos"][1]["modes"]["a"]]
    found = library.calibrate_level(fam, draws=30, dur=0.5)
    assert max(found) > 1.0  # as fitted, draws of the loud prototype leave full scale
    assert all(0.0 < p["gain"] for p in fam["protos"]) and fam["protos"][1]["gain"] < fam["protos"][0]["gain"]
    pk = [float(np.abs(core.render(fam, SR // 2, SR, np.random.default_rng(500 + s), crng=np.random.default_rng(900 + s))).max())
          for s in range(60)]
    assert max(pk) < 1.0 and max(pk) > 0.3
    # a draw peaks at its prototype's peak moved by its level draw alone: no draw is louder than the calibrated one
    assert max(pk) <= library.PEAK_MAX * (1.0 + 1e-9)
    top = [float(np.abs(core.render_event(fam, SR // 2, SR, np.random.default_rng(core.NOMINAL_SEED), proto=i, vary=0.0)).max())
           * 10.0 ** (2.0 * fam["var"]["level"] / 20.0) for i in range(2)]
    assert top == pytest.approx([library.PEAK_MAX] * 2, rel=1e-9)
    # the prototypes themselves (vary 0) peak there on any noise stream, under PEAK_MAX
    for i in range(2):
        v0 = [float(np.abs(core.render_event(fam, SR // 2, SR, np.random.default_rng(700 + s), proto=i, vary=0.0)).max())
              for s in range(12)]
        assert v0 == pytest.approx([top[i] / 10.0 ** (2.0 * fam["var"]["level"] / 20.0)] * 12, rel=1e-9)
    # the gain is a level: the same draw without it is the same waveform, scaled
    one = json.loads(json.dumps(fam["protos"][0]))
    g = one.pop("gain")
    a = core.render_event(fam["protos"][0], 4800, SR, np.random.default_rng(1), vary=0.0)
    assert np.allclose(a, g * core.render_event(one, 4800, SR, np.random.default_rng(1), vary=0.0))


def test_family_keeps_the_layers_that_win_on_held_out_audio():
    from orb.fit import library

    ev_wins = [{"select": {"noise": 10.0, "noise+ev": 8.0}, "layers": ["ev"]} for _ in range(5)]
    ev_wins += [{"select": {"noise": 10.0}, "layers": []} for _ in range(4)]  # (no events could be fitted there)
    assert library.family_layers(ev_wins) == frozenset({"ev"})
    no_gain = [{"select": {"noise": 10.0, "noise+ev": 9.8, "noise+ev+har": 9.9, "noise+har": 10.5}, "layers": []}] * 6
    assert library.family_layers(no_gain) == frozenset()
    both = [{"select": {"noise": 10.0, "noise+ev": 9.0, "noise+ev+har": 6.0, "noise+har": 7.0}, "layers": ["ev", "har"]}] * 6
    assert library.family_layers(both) == frozenset({"ev", "har"})
    short = [{"layers": ["ev"]}, {"layers": ["ev"]}, {"layers": []}]  # nothing long enough to be split
    assert library.family_layers(short) == frozenset({"ev"})


def test_family_keeps_the_events_by_what_they_are_for():
    """The event layer is kept by the event measures (onsets, crest, tail, modulation, share, bed),
    with the fused score only as a guard: crackles that the averaged band envelopes cannot see."""
    from orb.fit import library

    def m(rate, tail, bed):
        return {"rate": rate, "spread": 0.5, "crest": [12.0] * 4, "tail": [tail] * 5, "mod": [[2.0] * 5] * 4,
                "share": [0.1] * 5, "bed": bed, "bed_sd": 1.0}

    def clip(i, tot_ev, ev_like_real):
        real = m(8.0 + i, 30.0 + i, -10.0 - i)
        near, far = m(7.5 + i, 29.0 + i, -10.5 - i), m(1.0, 12.0, -3.0)
        return {"select": {"noise": 10.0, "noise+ev": tot_ev}, "layers": [],
                "evm": {"noise": far, "noise+ev": near if ev_like_real else far}, "evm_real": real}

    seen_alike = [clip(i, 10.0, True) for i in range(6)]  # the fused score cannot tell: the events decide
    assert library.family_layers(seen_alike) == frozenset({"ev"})
    t = library.event_layer_test(seen_alike)
    assert len(t["ev"]) == 6 and max(t["ev"]) < 0.5 and t["with"][0]["tail"] < t["without"][0]["tail"]
    worse = [clip(i, 11.0, True) for i in range(6)]  # closer by the events, worse by the fused score
    assert library.family_layers(worse) == frozenset()
    no_help = [clip(i, 9.0, False) for i in range(6)]  # better fused score, the events no nearer
    assert library.family_layers(no_help) == frozenset()
    old = [{k: v for k, v in d.items() if k not in ("evm", "evm_real")} for d in no_help]  # fits made before
    assert library.family_layers(old) == frozenset({"ev"})


def _shore(rng, n: int, period: float) -> np.ndarray:
    """Noise whose level comes in cycles: a fast rise to a crest, a slow run-out."""
    t = np.arange(n) / SR
    ph = (t / period + 0.02 * np.cumsum(rng.standard_normal(n)) / np.sqrt(SR)) % 1.0
    db = np.where(ph < 0.2, -12.0 + 60.0 * ph, 0.0 - 15.0 * (ph - 0.2))
    return _coloured(rng, n) * 10.0 ** (db / 20.0)


def test_swell_is_fitted_as_a_cycle_and_rendered_as_one():
    from orb.fit import swell, texstats
    from orb.fit.texture import init_noise

    rng = np.random.default_rng(31)
    n = 24 * SR
    x = _shore(rng, n, 3.0)
    x *= 0.1 / np.sqrt(np.mean(x**2))
    sw = swell.fit(x, SR)
    assert sw is not None and abs(sw["p"] - 3.0) < 0.3 and sw["ac"] > 0.5
    sh = np.asarray(sw["sh"])
    assert sh.shape == (texstats.GROUPS, core.N_PHASE)
    mid = sh[2:6].mean(axis=0)
    assert mid.max() - mid.min() > 6.0 and int(np.argmax(mid) + 2) % core.N_PHASE <= 4  # crest at phase 0
    # steady noise has no cycle
    flat = _coloured(rng, n)
    flat *= 0.1 / np.sqrt(np.mean(flat**2))
    assert swell.fit(flat, SR) is None
    # rendered (on steady noise): the level repeats at the period with the swell, and does not without it
    p = init_noise(texstats.measure(flat, SR))
    p = {k: v for k, v in p.items() if not k.startswith("_")}
    p.update({"kind": "texture", "v": 2, "sw": sw})
    y = core.render_texture(p, n, SR, np.random.default_rng(3), channels=1)
    got = swell.measure(y, SR, at=sw["p"])
    assert abs(got["p"] - 3.0) < 0.5 and got["ac_at"] > 0.4
    bare = core.render_texture({k: v for k, v in p.items() if k != "sw"}, n, SR, np.random.default_rng(3), channels=1)
    assert swell.measure(bare, SR, at=sw["p"])["ac_at"] < 0.5 * got["ac_at"]
    # the band keeps its level, a loop holds whole cycles, and a preset without a swell renders as before
    assert abs(10 * np.log10(np.mean(y**2) / np.mean(bare**2))) < 1.5
    b, a = core.swell_cycles(sw, 6.0, np.random.default_rng(1), loop=True)
    assert b[0] == 0.0 and abs(b[-1] - 6.0) < 1e-9 and len(a) == len(b) - 1
    ends = core.swell_db(sh[3], b, a, np.array([0.0, 6.0 - 1e-6]), 6.0)
    assert abs(ends[0] - ends[1]) < 0.05  # the level cycle closes on itself


def test_fit_does_not_learn_the_draw_of_the_slowest_modulation():
    """A render of some seconds has one or two spectral bins in the slowest
    modulation octaves; fitting renders compare at the expected power there."""
    f = np.arange(1, 200) / 20.0
    fm = core.tex_mod_centers()
    pw = []
    for s in range(6):
        g = np.random.default_rng(s).standard_normal(2 * len(f))
        S = core._even_spec(g[: len(f)] + 1j * g[len(f) :], f, fm)
        pw.append([float(np.sum(np.abs(S[(f >= c / np.sqrt(2)) & (f < c * np.sqrt(2))]) ** 2)) for c in fm[:3]])
    pw = np.array(pw)
    assert np.allclose(pw, pw[0], rtol=1e-9) and pw[0, 0] > 0  # the same power whatever the seed
    from orb.fit import texstats
    from orb.fit.texture import init_noise

    x = _shore(np.random.default_rng(2), 8 * SR, 2.0)
    q = {k: v for k, v in init_noise(texstats.measure(x * (0.1 / np.sqrt(np.mean(x**2))), SR)).items() if not k.startswith("_")}
    q.update({"kind": "texture", "v": 2})
    a = core.render_texture(q, 4 * SR, SR, np.random.default_rng(5), channels=1)
    b = core.render_texture(q, 4 * SR, SR, np.random.default_rng(5), channels=1, even=True)
    assert a.shape == b.shape and not np.array_equal(a, b)
    assert abs(10 * np.log10(np.mean(a**2) / np.mean(b**2))) < 1.5


def test_label_check_of_the_reference_corpus_is_used(tmp_path):
    from orb.fit import library

    (tmp_path / "clips.json").write_text(json.dumps({"clips": [{"key": f"fsd:{i}"} for i in (11, 12, 13)] + [{"key": "esc:x"}]}))
    (tmp_path / "index.json").write_text(json.dumps({"classes": {"rain": {"clips": [0, 3]}, "wind": {"clips": [1]}}}))
    kept, dropped = library.heard_as(("rain",), str(tmp_path))
    assert kept == {"11"} and dropped == {"12", "13"}
    assert library.heard_as(("hail",), str(tmp_path)) == (set(), set())  # a class the corpus does not hold
    assert library.heard_as(("rain",), str(tmp_path / "none")) == (set(), set())  # no corpus on this machine
    ok = library.typical_enough([str(i) for i in range(12)], {str(i): float(i) for i in range(12)})
    assert ok[:9].all() and not ok[9:].any()
    assert library.typical_enough(["a", "b"], {}).all()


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


def _bounces(times=(0.12, 0.25), gains=(0.5, 0.3)):
    p = _event_preset()
    p["modes"]["t60"] = [0.25 * t for t in p["modes"]["t60"]]
    n = SR // 2
    one = core.render_event(p, n, SR, np.random.default_rng(5), vary=0.0, channels=1)
    x = one.copy()
    for t, g in zip(times, gains):
        k = int(t * SR)
        x[k:] += g * one[: n - k]
    return p, one, x


def test_later_contacts_are_found_where_the_fit_does_not_hold_them():
    """Known answer: a contact and two bounces of it at 120 and 250 ms, 6 and 10.5 dB softer (a coin
    dropped, the next grains of a step). Phase 3 fitted the first contact only: 0 to 1 onsets in the
    fits of gravel steps, splashes, coins and metal hits, 2 to 3 in their recordings."""
    from orb.fit.event import later_contacts

    p, one, x = _bounces()
    found = later_contacts(x, one, SR)
    assert len(found) == 2, found
    for (t, db), t0, g in zip(found, (0.12, 0.25), (0.5, 0.3)):
        assert abs(t - t0) < 0.006 and abs(db - 20.0 * np.log10(g)) < 2.5, found
    assert later_contacts(one, one, SR) == []  # (one contact and its own fit: nothing later)
    # one contact on a ring of close partials (62 and 98 Hz beat at 36 Hz, 150 and 170 Hz at 20 Hz):
    # its level climbs out of every null by more than 6 dB, but nothing comes later
    t = np.arange(SR) / SR
    ring = sum(np.exp(-6.9078 * t / d) * np.cos(TAU * fi * t + ph)
               for fi, d, ph in zip((62.0, 98.0, 150.0, 170.0), (0.4, 0.35, 0.3, 0.3), (0.3, 2.1, 4.0, 1.2)))
    assert later_contacts(ring, None, SR) == []
    assert len(later_contacts(ring + np.roll(np.where(t < 0.3, ring, 0.0), int(0.2 * SR)) * 0.5, None, SR)) == 1


def test_a_bounced_event_is_fitted_with_its_bounces():
    from orb.fit import metrics
    from orb.fit.event import fit_event

    _, _, x = _bounces()
    inst, diag = fit_event(x, SR)
    flat, _ = fit_event(x, SR, later_hits=False)
    assert diag["later"] == 2 and "hits" not in flat
    assert [round(t, 2) for t, _ in inst["hits"]] == pytest.approx([0.12, 0.25], abs=0.011)
    at = int(diag["offset"])
    y = np.zeros(len(x))
    y[at:] = core.render_event(inst, len(x) - at, SR, np.random.default_rng(0), vary=0.0, channels=1)
    z = np.zeros(len(x))
    z[at:] = core.render_event(flat, len(x) - at, SR, np.random.default_rng(0), vary=0.0, channels=1)
    assert metrics.logmel_distance(x, y * diag["peak"], SR) < metrics.logmel_distance(x, z * diag["peak"], SR) - 1.0
    assert metrics.event_measures(y, SR)[2] == metrics.event_measures(x, SR)[2] == 2.0  # (the onsets)


def test_event_measures_of_a_known_ring():
    """A 1 kHz ring (t60 0.3 s: 20 dB down in 100 ms) after 50 ms of silence: tonal, one onset,
    t20 = log2(100 ms), centroid log2(1000 Hz)."""
    from orb.fit import metrics

    t = np.arange(SR // 2) / SR
    ring = np.sin(TAU * 1000.0 * t) * 10.0 ** (-3.0 * t / 0.3)
    x = np.r_[np.zeros(SR // 20), ring]
    tonal, t20, on, cen = metrics.event_measures(x, SR)
    assert tonal > 0.5 and on == 1.0, (tonal, on)
    assert abs(t20 - np.log2(100.0)) < 0.1 and abs(cen - np.log2(1000.0)) < 0.05, (t20, cen)


def test_prototypes_are_heard_as_their_family():
    """The event measures of a prototype's fit are judged against the inner half of the family's
    recordings, in widths of that half (phase 4: the water drips shipped rang, tonal ratio 0.6
    against 0.03 in the held-out recordings)."""
    from orb.fit import library

    ref = np.stack([np.linspace(0.0, 0.2, 21), np.linspace(5.0, 7.0, 21), np.linspace(0.0, 4.0, 21),
                    np.linspace(10.0, 11.0, 21)], axis=1)
    # inner halves 0.05..0.15 (w 0.1), 5.5..6.5 (w 1), 1..3 (w 2), 10.25..10.75 (w 0.5 >= the least, 0.25)
    nan = float("nan")
    out = library.ev_outside([[0.1, 6.0, 2.0, 10.5], [0.6, 6.0, 2.0, 10.5], [0.1, 4.5, 0.0, 11.75], [nan] * 4], ref)
    assert out == pytest.approx([0.0, 4.5, 1.0 + 0.5 + 2.0, 0.0])
    assert library.ev_outside([[9.0, 9.0, 9.0, 9.0]], ref[:5]).tolist() == [0.0]  # (too few recordings to judge)


def test_coherence_of_stereo_material():
    from orb.fit.texture import coherence

    rng = np.random.default_rng(8)
    s, u = rng.standard_normal(2 * SR), rng.standard_normal(2 * SR)
    same = coherence(s, s, SR)
    apart = coherence(s, u, SR)
    assert same.shape == (core.N_BANDS,)
    assert float(np.median(same)) > 0.95 and float(np.median(apart)) < 0.35


def _peak(p: dict, seeds, dur: float) -> float:
    return max(float(np.abs(core.render_texture(p, int(dur * SR), SR, np.random.default_rng(s))).max()) for s in seeds)


def test_shimmer_is_bounded_in_the_fitter_and_the_renderer():
    """A drill clip (FSD50K 386257, the fit of its first half, stored as numbers only) whose harmonic
    level swings 21 dB from one 8-cycle block to the next: rendered with that shimmer, one draw of
    it peaked at 285 times full scale. The renderer holds the shimmer at SHIM_MAX and its rise above
    the mean at SWING_MAX, the fitter does not measure more than SHIM_MAX, and the playback level is
    set by the worst of several renders."""
    from orb.fit.texture import _clean, harmonic_layer

    p = json.loads((ROOT / "tests" / "data" / "fit_drill_386257.json").read_text())
    assert p["har"]["shim"] > 2.0 * core.SHIM_MAX and p["rms"] < 0.005  # (the fit as it was made)
    assert _peak(p, range(1, 7), 5.0) < 1.0
    # the harmonic rises at most SWING_MAX over its level without shimmer
    kw = dict(channels=1, vary=0.0, layers=("harm",))
    a = core.render_texture(p, 5 * SR, SR, np.random.default_rng(1), **kw)
    b = core.render_texture({**p, "har": {**p["har"], "shim": 0.0}}, 5 * SR, SR, np.random.default_rng(1), **kw)
    assert np.abs(a).max() <= np.abs(b).max() * 10.0 ** (core.SWING_MAX / 20.0) * 1.01
    q = _clean(p, p["crest"], p["crest"], 10 * SR, SR)
    assert _peak(q, range(101, 107), 5.0) < 1.0
    # a harmonic whose level jumps 20 dB (std) every 8 cycles is measured at the bound, not above it
    rng = np.random.default_rng(3)
    f0, n = 200.0, 6 * SR
    t = np.arange(n) / SR
    lev = np.repeat(20.0 * rng.standard_normal(n // int(8 * SR / f0) + 1), int(8 * SR / f0))[:n]
    x = sum(np.cos(TAU * k * f0 * t + k) / k for k in range(1, 9)) * 10.0 ** ((lev - lev.max()) / 20.0)
    x = x + 1e-4 * rng.standard_normal(n)
    har, _, _ = harmonic_layer(x / np.sqrt(np.mean(x**2)) * 0.1, SR, f0)
    assert har is not None and har["shim"] == pytest.approx(core.SHIM_MAX)


def test_no_fit_of_any_corpus_clip_renders_above_full_scale():
    """Every texture fit in the corpus cache (when this machine has one) played at its fitted level,
    on draws the fitter did not see, stays under full scale."""
    from orb.fit import library

    root = pathlib.Path(library.CACHE)
    files = sorted(root.glob("texture*/*.json")) if root.is_dir() else []
    if not files:
        pytest.skip("no corpus fit cache on this machine")
    over = []
    for f in files:
        rows = json.loads(f.read_text())
        for i, e in enumerate(rows if isinstance(rows, list) else ()):
            if isinstance(e, dict) and e.get("inst"):
                pk = _peak(e["inst"], (1, 2), 3.0)
                if pk >= 1.0:
                    over.append((f.parent.name, f.stem, i, round(pk, 2)))
    assert not over, over


def _pink(rng, n: int) -> np.ndarray:
    f = np.fft.rfftfreq(n, 1.0 / SR)
    X = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) / np.sqrt(np.maximum(f, 1.0))
    X[0] = 0.0
    y = np.fft.irfft(X, n)
    return y / y.std()


def test_infrasound_does_not_hide_the_low_modes_of_an_event(monkeypatch):
    """Known answer: a hit with modes at 62, 98 and 150 Hz (and three higher), on a pink background
    45 dB down, with rumble under 15 Hz 25 dB over that background (handling noise, wind on the
    microphone). The rumble lies under every band the renderer has, but in the 50 ms frames the
    background is estimated from it leaks into the lowest band: that band's background came out
    12 dB high, and the fit took the three low modes for background (phase 4, the low-band error).
    The event fit now removes what lies under 20 Hz before it looks at the recording."""
    from orb.fit import library, segment

    rng = np.random.default_rng(2)
    n_bg, n_ev = int(0.4 * SR), int(1.2 * SR)
    t = np.arange(n_ev) / SR
    f = [62.0, 98.0, 150.0, 420.0, 1300.0, 3100.0]
    ev = sum(np.exp(-6.9078 * t / d) * np.cos(TAU * fi * t + rng.uniform(0.0, TAU))
             for fi, d in zip(f, [0.4, 0.35, 0.3, 0.25, 0.15, 0.08]))
    ev = (ev + 0.5 * _pink(rng, n_ev) * np.exp(-6.9078 * t / 0.15)) * np.sin(0.5 * np.pi * np.clip(t / 0.001, 0, 1)) ** 2
    ev *= 0.5 / np.abs(ev).max()
    m = 2 * n_bg + n_ev
    clean = 0.5 * 10.0 ** (-45.0 / 20.0) * _pink(rng, m)
    clean[n_bg : n_bg + n_ev] += ev
    fq = np.fft.rfftfreq(m, 1.0 / SR)
    rum = np.fft.irfft((rng.standard_normal(len(fq)) + 1j * rng.standard_normal(len(fq))) * ((fq > 3.0) & (fq < 15.0)), m)
    x = clean + 0.05 * rum / rum.std()

    def floor0(y):
        return 10.0 * np.log10(segment.noise_floor(y, SR)[0])

    assert floor0(x) > floor0(clean) + 8.0  # (the mechanism)
    assert abs(floor0(segment.subsonic(x, SR)) - floor0(clean)) < 2.0
    # the high-pass takes nothing the renderer can play: 50 Hz, the centre of its lowest band, -0.2 dB
    s50 = np.sin(TAU * 50.0 * np.arange(2 * SR) / SR)
    assert -0.3 < 10.0 * np.log10(core.band_power(segment.subsonic(s50, SR), SR).sum() / core.band_power(s50, SR).sum()) < 0.0
    # the fit of the recording with the rumble keeps every low mode, and its low band is the recording's
    monkeypatch.setattr(segment, "load", lambda path, sr=SR, mono=True: x.copy())
    evs = library.fit_clip_events("rumble.wav", SR)
    e = max(evs, key=lambda e: e["end"] - e["start"])
    got = np.asarray(e["inst"]["modes"]["f"], dtype=float)
    for fi in f[:3]:
        assert np.min(np.abs(got - fi)) < 0.01 * fi, (fi, sorted(got))
    assert abs(e["diag"]["low_fit"] - e["diag"]["low_rec"]) < 3.0, e["diag"]


def test_prototypes_are_typical_in_their_low_band():
    from orb.fit import library

    ref = np.linspace(-30.0, -20.0, 21)  # inner half -27.5 .. -22.5 dB
    ok = library.low_typical([-25.0, -33.0, -28.0, -21.0, -10.0], ref)
    assert ok.tolist() == [True, False, True, False, False]
    assert library.low_typical([-80.0], ref[:5]).tolist() == [True]  # (too few recordings to judge)


def _drawn_family() -> dict:
    return {"kind": "event", "protos": [_event_preset()],
            "var": {"f_jit": 4.0, "a_jit": 4.0, "tilt": 2.0, "t60_jit": 0.05, "resid": 6.0, "trans": 6.0, "level": 2.0,
                    "contact": 0.2, "f_obj": 0.2, "f_mode": 6.0, "t60_obj": 0.05}}


def _pk(y) -> float:
    return float(np.abs(y).max())


def test_a_drawn_hit_peaks_where_its_level_draw_puts_it():
    """The spreads of a family were measured between fits of equal peak: from hit to hit its colour,
    balance and object change, and its peak by the level spread alone. A drawn hit therefore peaks at
    its prototype's peak moved by its level draw, whatever else was drawn (phase 4: a glass draw with
    its level drawn +1 dB peaked at 3.3 times full scale; with the balance draws held to the peak of
    the same hit without them, a new noise stream and a smaller object still took a wood knock from
    0.8 to 1.03 of full scale)."""
    fam = _drawn_family()
    n = SR // 2
    p0 = _pk(core.render_event(fam, n, SR, np.random.default_rng(core.NOMINAL_SEED), vary=0.0, channels=1))
    for s in range(8):
        y = core.render_event(fam, n, SR, np.random.default_rng(300 + s), crng=np.random.default_rng(100 + s), channels=1)
        # the same draw, made by hand: the hit stream comes first out of the noise stream
        rng = np.random.default_rng(300 + s)
        hit = np.random.default_rng(int(rng.integers(1 << 31)))
        inst = core.instance(fam, np.random.default_rng(100 + s), hit, 1.0)
        assert _pk(y) == pytest.approx(p0 * 10.0 ** (inst["_level_db"] / 20.0), rel=1e-9)
        r2 = np.random.default_rng(300 + s)
        r2.integers(1 << 31)
        proto = core.render_event(fam, n, SR, r2, vary=0.0, channels=1)  # (the prototype on the same noise)
        raw = core.render_event(inst, n, SR, rng, vary=0.0, channels=1)  # (the hit as drawn)
        assert np.allclose(y, raw * (_pk(y) / _pk(raw)), rtol=0.0, atol=1e-12)  # its colour is the drawn one
        assert not np.allclose(y / _pk(y), proto / _pk(proto), atol=1e-3)
    # the controls act on its peak as on the prototype's
    for kw in (dict(effort=0.5), dict(size=1.5), dict(hardness=0.9), dict(position=0.2), dict(gains={"resid": -6.0})):
        y = core.render_event(fam, n, SR, np.random.default_rng(400), crng=np.random.default_rng(401), channels=1, **kw)
        rng = np.random.default_rng(400)
        inst = core.instance(fam, np.random.default_rng(401), np.random.default_rng(int(rng.integers(1 << 31))), 1.0)
        q = core.render_event(fam, n, SR, np.random.default_rng(core.NOMINAL_SEED), vary=0.0, channels=1, **kw)
        assert _pk(y) == pytest.approx(_pk(q) * 10.0 ** (inst["_level_db"] / 20.0), rel=1e-9), kw
    # the level draw is held within two standard deviations, so the loudest draw is that far up
    pk = [_pk(core.render_event(fam, n, SR, np.random.default_rng(500 + s), crng=np.random.default_rng(600 + s)))
          for s in range(60)]
    p2 = _pk(core.render_event(fam, n, SR, np.random.default_rng(core.NOMINAL_SEED), vary=0.0))
    assert max(pk) <= p2 * 10.0 ** (2.0 * fam["var"]["level"] / 20.0) * (1.0 + 1e-9), (p2, max(pk))


def test_a_hit_without_variation_renders_as_before(monkeypatch):
    """vary=0 renders the prototype itself, nothing drawn: on its own noise stream (NOMINAL_SEED) exactly as
    the prototype alone renders, and on any other stream the same prototype set to that peak, as a drawn hit
    is set to its own (phase 4: a gravel step's prototype peaked at up to 1.41 of full scale, twice its
    calibrated peak, on 64 other streams). A family without spreads (its level is the loudest of many noise
    streams) and an instance render as before."""
    fam = _drawn_family()
    n = SR // 2
    assert "_proto" not in core.instance(fam, np.random.default_rng(1), None, 0.0)

    def no_ref(*a, **k):
        raise AssertionError("a hit without variation draws nothing")

    monkeypatch.setattr(core, "drawn_peak", no_ref)
    a = core.render_event(fam, n, SR, np.random.default_rng(core.NOMINAL_SEED), vary=0.0, channels=1)
    c = core.render_event(fam["protos"][0], n, SR, np.random.default_rng(core.NOMINAL_SEED), vary=0.0, channels=1)
    assert np.array_equal(a, c)
    raws = []
    for s in range(1, 9):
        y = core.render_event(fam, n, SR, np.random.default_rng(s), vary=0.0, channels=1)
        raw = core.render_event(fam["protos"][0], n, SR, np.random.default_rng(s), vary=0.0, channels=1)
        raws.append(_pk(raw))
        assert _pk(y) == pytest.approx(_pk(a), rel=1e-12)
        assert np.allclose(y, raw * (_pk(a) / _pk(raw)), rtol=0.0, atol=1e-12)
    assert max(raws) / min(raws) > 1.05  # (the noise alone moves the prototype's own peak)
    for kw in (dict(effort=0.5), dict(size=1.5), dict(hardness=0.9), dict(gains={"resid": -6.0})):
        y = core.render_event(fam, n, SR, np.random.default_rng(3), vary=0.0, channels=1, **kw)
        q = core.render_event(fam["protos"][0], n, SR, np.random.default_rng(core.NOMINAL_SEED), vary=0.0, channels=1, **kw)
        assert _pk(y) == pytest.approx(_pk(q), rel=1e-12), kw
    bare = {"kind": "event", "protos": fam["protos"]}
    for s in (1, 2):
        b = core.render_event(bare, n, SR, np.random.default_rng(s), vary=0.0, channels=1)
        assert np.array_equal(b, core.render_event(fam["protos"][0], n, SR, np.random.default_rng(s), vary=0.0, channels=1))


def _band_noise(rng, n: int, lo: float, hi: float) -> np.ndarray:
    f = np.fft.rfftfreq(n, 1.0 / SR)
    y = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * ((f >= lo) & (f < hi)), n)
    return y / y.std()


def test_modulation_depth_is_measured_per_band():
    """Known answer: a 6 Hz wobble of +-3 dB in the middle band only (a fan's flutter) is an SD of
    3/sqrt(2) = 2.1 dB there; the steady low and high bands stay at what steady noise gives."""
    from orb.fit import metrics

    rng = np.random.default_rng(5)
    n = 12 * SR
    t = np.arange(n) / SR
    steady = _band_noise(rng, n, 30.0, 500.0) + _band_noise(rng, n, 4000.0, 20000.0)
    mid = _band_noise(rng, n, 500.0, 4000.0)
    lo, md, hi = metrics.mod_depth(steady + mid * 10.0 ** (3.0 * np.sin(TAU * 6.0 * t) / 20.0), SR)
    assert 1.8 < md < 2.5 and hi < 0.4 and lo < 1.6, (lo, md, hi)
    lo0, md0, hi0 = metrics.mod_depth(steady + mid, SR)
    assert md0 < 0.7 and abs(lo0 - lo) < 0.3 and abs(hi0 - hi) < 0.2, (lo0, md0, hi0)


def test_prototypes_wobble_as_much_as_their_family():
    """A prototype's 2-20 Hz modulation depth is judged per band against the inner half of the
    family's recordings: the dB outside it, summed over the bands (phase 4: two of the fan's three
    prototypes fluttered more from 1 to 4 kHz than any but the most unsteady quarter of real fans)."""
    from orb.fit import library

    ref = np.stack([np.linspace(1.0, 2.0, 21), np.linspace(0.5, 1.5, 21), np.linspace(0.2, 0.6, 21)], axis=1)
    # inner halves 1.25..1.75, 0.75..1.25, 0.3..0.5
    out = library.mod_outside([[1.5, 1.0, 0.4], [1.5, 2.0, 0.4], [1.0, 0.5, 0.6], [np.nan, np.nan, np.nan]], ref)
    assert out == pytest.approx([0.0, 0.75, 0.25 + 0.25 + 0.1, 0.0])  # (no measurement: not judged)
    assert library.mod_outside([[9.0, 9.0, 9.0]], ref[:5]).tolist() == [0.0]  # (too few recordings to judge)


def test_events_survive_an_onset_at_the_very_end():
    """An onset within 10 envelope frames of the end of the clip (or of the next onset) left `events`
    with an empty slice to convolve (`a cannot be empty`)."""
    from orb.fit import segment

    sr = 48000
    rng = np.random.default_rng(0)
    x = 1e-4 * rng.standard_normal(sr)
    t = np.arange(int(0.2 * sr)) / sr
    x[int(0.3 * sr) : int(0.5 * sr)] += np.exp(-t / 0.03) * np.sin(2 * np.pi * 900 * t)
    k = int(0.004 * sr)  # a click 4 ms before the end: its onset has no room behind it
    x[-k:] += 0.8 * np.sin(2 * np.pi * 3000 * np.arange(k) / sr)
    ev = segment.events(x, sr)
    assert ev and abs(ev[0][0] - int(0.3 * sr)) < int(0.01 * sr)
    assert all(0 <= s < e <= len(x) for s, e in ev)
    # and the degenerate inputs
    assert segment.events(np.zeros(sr), sr) == []
    for m in (1, 3, 9):
        y = x.copy()
        y[-m * 240 :] += 0.9  # a step m envelope frames before the end
        segment.events(y, sr)
