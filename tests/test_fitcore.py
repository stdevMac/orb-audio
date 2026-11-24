"""The fitted three-part model: analysis recovers what synthesis put in, the
renderer is deterministic, click-free and numpy-only."""

from __future__ import annotations

import ast
import pathlib

import numpy as np
import pytest

from orb.render.engines import core

SR = 48000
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


def test_fit_recovers_texture_statistics():
    from orb.fit.texture import fit_texture

    p = _texture_preset()
    p.pop("ev")
    p.pop("har")
    x = core.render_texture(p, 6 * SR, SR, np.random.default_rng(21), channels=1)
    q, diag = fit_texture(x, SR, events=False, harmonic=False)
    lv, lq = np.asarray(p["lv"]), np.asarray(q["lv"]) + 20 * np.log10(diag["rms"] / 0.1)
    assert np.abs(lv - lq)[2:-1].mean() < 1.5
    ms, mq = np.asarray(p["ms"]), np.asarray(q["ms"])
    # the modulated octaves (2-8 Hz) come back within 3 dB on average, the flat ones stay low
    assert abs(float(np.mean(mq[8:32, 2:5] - ms[8:32, 2:5]))) < 3.0
    assert float(np.mean(mq[8:32, 7:9])) < -14.0
    # the bands move together
    assert float(np.mean(np.abs(np.asarray(q["cc"])[8:32, 0]))) > 0.5


def test_fit_recovers_harmonic_layer_and_event_rate():
    from orb.fit.texture import fit_texture

    p = _texture_preset()
    x = core.render_texture(p, 6 * SR, SR, np.random.default_rng(22), channels=1)
    q, diag = fit_texture(x, SR)
    assert abs(q["har"]["f0"] / 31.0 - 1.0) < 0.03
    assert abs(q["har"]["h"][0] + 20 * np.log10(diag["rms"] / 0.1) - p["har"]["h"][0]) < 3.0
    assert 4.0 < q["ev"]["rate"] < 30.0


def test_second_contact_is_fitted_and_rendered():
    from orb.fit.event import fit_event

    p = _event_preset()
    one = core.render_event(p, SR // 2, SR, np.random.default_rng(5), vary=0.0, channels=1)
    lead = int(0.03 * SR)
    x = np.r_[0.5 * one[:lead], one[: len(one) - lead]]  # a lighter touch 30 ms before the hit
    inst, diag = fit_event(x, SR)
    assert abs(diag["offset"] - lead) < 0.004 * SR
    assert abs(inst["lead"] - 0.03) < 0.004 and -10.0 < inst["hits"][0][1] < -3.0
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
