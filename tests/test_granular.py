"""The granular engine: contract, determinism, controls, point processes and
level law; the fitting side recovers what synthesis put in."""

from __future__ import annotations

import ast
import pathlib

import numpy as np
import pytest

from orb.render.engines import granular as G

SR = 48000
ROOT = pathlib.Path(__file__).resolve().parents[1]


def _atom(fc_oct: float, t60: float, ton: float = 0.0) -> dict:
    spec = -6.0 * np.abs(G.LFC - fc_oct)
    return {"w": 0.5, "db": 0.0, "spec": (spec - spec.max()).tolist(), "sd": 2.0, "t60": [t60, 0.1], "att": 0.0005,
            "ton": ton, "f": [2000.0, 0.2], "chirp": 0.0}


def _preset(kind: str = "bed", proc: str = "hawkes") -> dict:
    p = {"kind": kind, "family": "test", "atoms": [_atom(np.log2(3000.0), 0.01), _atom(np.log2(800.0), 0.03, 0.4)],
         "lev": {"q": [-20.0, -12.0, -8.0, -4.0, 0.0, 4.0, 8.0], "lo": -30.0, "hi": 25.0, "xi": 0.1, "sc": 4.0, "a0": -30.0},
         "width": 0.6, "controls": ["density", "intensity", "size", "wetness"], "gain": 1.0, "bed": None,
         "cal": {"rate": 1.0, "spread": 1.0, "grain": 0.0, "bed": 1.0, "body": 1.0},
         "proc": {"type": proc, "rate": 40.0, "cv": 0.3, "n": 0.5, "beta": 30.0, "mod": [0.3, 0.5]}}
    if kind == "gesture":
        p["gest"] = {"rate": [0.5, 1.0, 1.5, 1.0, 0.5], "lev": [-6.0, 0.0, 0.0, -3.0, -9.0], "dur": [1.0, 0.1]}
    if kind == "steps":
        p.pop("proc")
        p["controls"] += ["pace", "weight"]
        p["steps"] = {"ioi": [0.55, 0.1], "heel": [1.0, 0.004, 0.05], "toe": [0.6, 0.12, 0.006, 0.06], "len": 0.4,
                      "grains": 30.0, "sd_db": 2.0, "couple": 0.5, "first": 0.03,
                      "body": {"spec": (-3.0 * np.abs(G.LFC - np.log2(400.0))).tolist(), "g": 0.02}}
    return p


def _r(p, n=SR, seed=0, **kw):
    return G.render(p, n, SR, np.random.default_rng(seed), **kw)


def test_numpy_only():
    """The renderer and its presets run in Pyodide: numpy and the standard library only."""
    allowed = {"numpy", "__future__", "copy", "importlib", "math"}
    paths = [ROOT / "src/orb/render/engines/granular.py", *sorted((ROOT / "src/orb/render/fits/granular").glob("*.py"))]
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [(node.module or "").split(".")[0]]
            for nm in names:
                assert nm in allowed, f"{path.name} imports {nm}"


@pytest.mark.parametrize("kind,proc", [("bed", "hawkes"), ("bed", "renewal"), ("gesture", "hawkes"), ("steps", None)])
def test_contract_shapes_determinism(kind, proc):
    p = _preset(kind, proc or "hawkes")
    y = _r(p)
    assert y.shape == (SR, 2) and np.isfinite(y).all() and np.abs(y).max() > 0
    assert _r(p, channels=1).shape == (SR,)
    assert np.array_equal(y, _r(p))
    assert not np.array_equal(y, _r(p, seed=1))
    assert _r(p, n=0).shape == (0, 2)
    # no click at the edges
    assert np.abs(y[0]).max() == 0.0 and np.abs(y[-1]).max() == 0.0


def test_controls_are_checked():
    p = _preset()
    with pytest.raises(ValueError):
        _r(p, density=9.0)
    with pytest.raises(ValueError):
        _r(p, intensity=0.0)
    with pytest.raises(TypeError):
        _r(p, pace=1.0)  # a footstep control on a bed
    with pytest.raises(TypeError):
        _r(p, colour=1.0)
    q = _preset()
    q["controls"] = ["density", "intensity", "size"]
    with pytest.raises(TypeError):
        _r(q, wetness=0.5)  # wetness means nothing for this family
    _r(_preset("steps"), pace=2.0, weight=0.5, wetness=1.0)


@pytest.mark.parametrize("proc", ["hawkes", "renewal"])
def test_arrivals_have_the_fitted_rate_and_density_scales_it(proc):
    pr = _preset(proc=proc)["proc"]
    pr = {**pr, "mod": [0.0, 1.0]}
    n1 = np.mean([len(G.arrivals(pr, 20.0, np.random.default_rng(s))) for s in range(8)])
    n3 = np.mean([len(G.arrivals(pr, 20.0, np.random.default_rng(s), mult=3.0)) for s in range(8)])
    assert abs(n1 / (pr["rate"] * 20.0) - 1.0) < 0.1
    assert abs(n3 / n1 - 3.0) < 0.3


def test_renewal_is_regular_and_hawkes_is_bursty():
    def cv(t):
        d = np.diff(t)
        return float(np.std(d) / np.mean(d))

    p = _preset()["proc"]
    reg = G.arrivals({**p, "type": "renewal", "cv": 0.2, "mod": [0.0, 1.0]}, 30.0, np.random.default_rng(0))
    hk = G.arrivals({**p, "type": "hawkes", "n": 0.8, "beta": 100.0, "mod": [0.0, 1.0]}, 30.0, np.random.default_rng(0))
    assert cv(reg) < 0.35 and cv(hk) > 1.2


def test_level_law_quantiles_and_bounded_tail():
    lev = _preset()["lev"]
    v = G.levels(lev, np.random.default_rng(0), 200_000)
    assert abs(np.median(v) - 0.0) < 0.3
    assert abs(np.quantile(v, 0.1) - lev["q"][2]) < 0.5
    assert v.max() <= lev["hi"] and v.min() >= lev["lo"]
    assert np.quantile(v, 0.999) > lev["q"][-1] + 2 * lev["sc"]  # a heavy tail above the quantiles
    # the loudest level drawn is the law's stated top, whatever the spread
    for s in (0.4, 1.0, 2.0):
        w = G.levels(lev, np.random.default_rng(1), 200_000, s)
        assert w.max() <= G.level_top(lev, s) + 1e-9
    assert G.level_top(lev, 0.4) <= G.level_top(lev, 1.0) <= lev["hi"]
    short = {**lev, "xi": -0.2, "sc": 3.0}  # a bounded tail ends under `hi`, nearer still at a small spread
    assert G.level_top(short, 0.4) < G.level_top(short, 1.0) < lev["hi"]
    # the calibrated top cut takes dB off the top (never under the median), and off a step's top too
    top = G.level_top(lev, 1.0)
    assert abs(G.level_top(lev, 1.0, 3.0) - (top - 3.0)) < 1e-9
    assert G.level_top(lev, 1.0, top + 10.0) == 0.0
    assert abs(G.step_top(lev, 1.0, 2.0, 3.0) - (G.step_top(lev, 1.0, 2.0) - 3.0)) < 1e-9


def test_spread_does_not_pile_levels_at_the_clip():
    """The spread scales a clipped law: no mass piles at the top (gravel had its
    grains stacked at `hi`)."""
    lev = _preset()["lev"]
    pile = []
    for s in (1.0, 2.0):
        v = G.levels(lev, np.random.default_rng(2), 200_000, s)
        pile.append(np.mean(v >= G.level_top(lev, s) - 1e-9))
        assert abs(np.median(v)) < 0.3
    assert pile[1] <= pile[0] + 1e-4  # the share at the top is the law's own, whatever the spread


def test_step_levels_are_bounded_by_step_top():
    """A step grain (grain level + its step's truncated Gaussian offset) never
    exceeds `step_top`, for every shipped step preset."""
    rng = np.random.default_rng(4)
    for nm, p in [("test", _preset("steps"))] + [(k, v) for k, v in G.PRESETS.items() if v["kind"] == "steps"]:
        sp, sd = float(p["cal"].get("spread", 1.0)), float(p["steps"].get("sd_db", 2.0))
        off = np.clip(rng.normal(0.0, sd, 500_000), -G.STEP_TOP_SD * sd, G.STEP_TOP_SD * sd)
        v = G.levels(p["lev"], rng, 500_000, sp) + off
        assert v.max() <= G.step_top(p["lev"], sp, sd) + 1e-9, nm


def test_decay_groups_and_ringing_modes():
    """The decay groups cross over smoothly and sum to one; a grain of an atom
    with a ringing mode rings at its frequency, the high group of an atom
    with a short high-band decay dies sooner."""
    f = np.linspace(0.0, 24000.0, 2001)
    gm = G.group_masks(f)
    assert gm.shape == (len(G.T60_EDGES) + 1, len(f)) and np.allclose(gm.sum(axis=0), 1.0)
    a = {**_atom(np.log2(3000.0), 0.01), "modes": [[1.0, 2500.0, 0.02, 0.0, 0.3]]}
    h = G.kernel(a, SR, np.random.default_rng(0))
    assert len(h) >= int(0.3 * SR)
    tail = h[int(0.06 * SR): int(0.2 * SR)]
    S = np.abs(np.fft.rfft(tail * np.hanning(len(tail))))
    fq = np.fft.rfftfreq(len(tail), 1 / SR)
    assert abs(fq[int(np.argmax(S))] / 2500.0 - 1.0) < 0.1
    b = {**_atom(np.log2(3000.0), 0.03), "t60b": [1.0, 1.0, 0.3]}
    c = {**_atom(np.log2(3000.0), 0.03), "t60b": [1.0, 1.0, 1.0]}
    e = lambda h: float(np.sum(h[int(0.01 * SR): int(0.03 * SR)] ** 2))  # noqa: E731
    hb = [G.kernel(b, SR, np.random.default_rng(s)) for s in range(4)]
    hc = [G.kernel(c, SR, np.random.default_rng(s)) for s in range(4)]
    assert np.mean([e(x) for x in hb]) < 0.8 * np.mean([e(x) for x in hc])


def test_controls_act():
    p = _preset()
    rms = lambda y: float(np.sqrt(np.mean(y**2)))  # noqa: E731
    base = rms(_r(p, 2 * SR))
    assert rms(_r(p, 2 * SR, density=4.0)) > 1.5 * base
    assert rms(_r(p, 2 * SR, density=0.0)) == 0.0
    assert rms(_r(p, 2 * SR, intensity=2.0)) > base
    # bigger grains are lower: the spectral centroid falls
    def centroid(y):
        S = np.abs(np.fft.rfft(y[:, 0]))
        f = np.fft.rfftfreq(len(y), 1 / SR)
        return float(np.sum(f * S) / np.sum(S))

    assert centroid(_r(p, 2 * SR, size=2.0)) < centroid(_r(p, 2 * SR, size=0.5))
    assert centroid(_r(p, 2 * SR, wetness=1.0)) < centroid(_r(p, 2 * SR, wetness=0.0))
    st = _preset("steps")
    # pace: more steps per second, more energy over a fixed span
    assert rms(_r(st, 4 * SR, pace=2.0)) > rms(_r(st, 4 * SR, pace=0.5))
    assert rms(_r(st, 4 * SR, weight=2.0)) > rms(_r(st, 4 * SR, weight=0.5))
    # width 0: both channels equal
    y = _r(p, SR, width=0.0)
    assert np.allclose(y[:, 0], y[:, 1])


# -- the shipped presets --------------------------------------------------------------


def test_shipped_presets_contract_credits_and_peaks():
    from orb.fit import pack

    names = list(G.PRESETS)
    if not names:
        pytest.skip("no granular preset written")
    for nm in names:
        p = G.PRESETS[nm]
        assert p["kind"] in G.KINDS
        prov = G.source(nm)
        assert len(prov) >= 3, nm
        assert all(any(lic in s for lic in pack.OPEN_LICENCES) for s in prov), nm
        y = G.render(nm, 2 * SR, SR, np.random.default_rng(0))
        assert y.shape == (2 * SR, 2) and np.isfinite(y).all(), nm
        assert np.abs(y).max() <= 1.0, nm
        top = {"intensity": 2.0, "size": 2.0, "density": 8.0}
        if p["kind"] == "steps":
            top.update(pace=4.0, weight=2.0)
        z = G.render(nm, 2 * SR, SR, np.random.default_rng(1), **top)
        assert np.isfinite(z).all() and np.abs(z).max() <= 1.0, nm


# -- fitting (scipy) -------------------------------------------------------------------

scipy = pytest.importorskip("scipy")


def test_shipped_presets_bound_their_loudest_grain():
    """The rarest, loudest grain the level law allows stays under the peak bound
    (a render of a few seconds rarely draws it, a long one does)."""
    from orb.fit import granular as fg

    for nm, p in G.PRESETS.items():
        assert p["gain"] * fg.top_grain(p) <= fg.GRAIN_SHARE * fg.PEAK_BOUND * 1.001, nm


def test_hawkes_fit_recovers_branching_ratio():
    from orb.fit import granular as fg

    pr = {"type": "hawkes", "rate": 30.0, "n": 0.5, "beta": 40.0, "mod": [0.0, 1.0]}
    t = G.arrivals(pr, 120.0, np.random.default_rng(3))
    h = fg.fit_hawkes(t, 120.0)
    assert abs(h["n"] - 0.5) < 0.12
    assert abs(h["rate"] / 30.0 - 1.0) < 0.15
    assert 20.0 < h["beta"] < 80.0


def test_process_choice():
    from orb.fit import granular as fg

    p = _preset()["proc"]
    reg = G.arrivals({**p, "type": "renewal", "cv": 0.25, "mod": [0.0, 1.0]}, 60.0, np.random.default_rng(0))
    assert fg.fit_process(reg, 60.0)["type"] == "renewal"
    hk = G.arrivals({**p, "type": "hawkes", "n": 0.6, "mod": [0.0, 1.0]}, 60.0, np.random.default_rng(0))
    assert fg.fit_process(hk, 60.0)["type"] == "hawkes"


def test_level_law_fit_recovers_a_pareto_tail():
    from orb.fit import granular as fg

    lev = {"q": [-20.0, -12.0, -8.0, -4.0, 0.0, 4.0, 8.0], "lo": -40.0, "hi": 60.0, "xi": 0.2, "sc": 4.0}
    v = G.levels(lev, np.random.default_rng(0), 50_000)
    f = fg.level_law(v)
    assert np.allclose(f["q"], lev["q"], atol=0.5)
    assert abs(f["sc"] - 4.0) < 0.8 and abs(f["xi"] - 0.2) < 0.12
    assert f["hi"] <= 30.0


def test_mode_fit_recovers_a_ring():
    """`_modes` finds a damped partial after a click: its frequency, its energy
    in the ring window re the burst, its t60; and nothing on plain noise."""
    from orb.fit import granular as fg

    rng = np.random.default_rng(0)
    n = SR
    x = 1e-4 * rng.standard_normal(n)
    on = SR // 2
    t = np.arange(n - on) / SR
    x[on: on + 48] += 0.3 * rng.standard_normal(48)
    x[on:] += 0.05 * np.sin(2 * np.pi * 3100.0 * t) * 10 ** (-3 * t / 0.25)
    m = fg._modes(x, on, int(0.0065 * SR), SR)
    assert np.isfinite(m[0]).all()
    assert abs(m[0, 0] / 3100.0 - 1.0) < 0.01
    assert 0.12 < m[0, 2] < 0.5
    noise = rng.standard_normal(n)
    assert not np.isfinite(fg._modes(noise, on, int(0.0065 * SR), SR)[:, 0]).any()


def test_detected_rate_of_a_render_matches_its_process():
    """The grains of a render are what the detector of the fit sees, at the rate of the process."""
    from orb.fit import microevents

    p = _preset(proc="renewal")
    p["atoms"] = [_atom(np.log2(3000.0), 0.005)]
    p["proc"] = {**p["proc"], "rate": 12.0, "cv": 0.4, "mod": [0.0, 1.0]}
    p["lev"] = {**p["lev"], "q": [-3.0, -2.0, -1.5, -1.0, 0.0, 1.0, 2.0], "lo": -4.0, "hi": 4.0, "sc": 0.5, "a0": -10.0}
    y = G.render(p, 10 * SR, SR, np.random.default_rng(0), channels=1)
    y = y + 1e-4 * np.random.default_rng(1).standard_normal(len(y))
    sm = microevents.summary(microevents.detect(y, SR))
    # the detector splits some grains (about +40 % here): `calibrate` corrects
    # for it in the fitted presets; this only checks that it is the same order
    assert 0.8 < sm["rate"] / 12.0 < 1.6
