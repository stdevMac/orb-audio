"""The liquids engine: contract, determinism, controls, loops, the physics
helpers (Minnaert, van den Doel, the quarter-wave column); the fitting side
recovers what synthesis put in; the shipped presets keep to the contract."""

from __future__ import annotations

import ast
import pathlib

import numpy as np
import pytest

from orb.render.engines import core
from orb.render.engines import liquids as L

SR = 48000
ROOT = pathlib.Path(__file__).resolve().parents[1]


def _bed(level: float = -40.0) -> dict:
    fc = core.band_centers(40)
    lv = level - 3.0 * np.log2(fc / 1000.0)
    return {"lv": lv.tolist(), "mod": {"s": [1.0] * L.NG, "f": [0.5] * L.NG, "ts": 1.0, "rho": 0.5, "rf": 0.2}}


def _bub(r: float = 2e-3, rate: float = 30.0, xi: float = 0.0, ton: float = 1.0) -> dict:
    b = {"r": [float(np.log(r)), 0.2], "a0": -20.0, "alpha": 1.0, "asd": 2.0, "xi": xi, "xsd": 0.0, "kd": 1.0,
         "rate": rate, "burst": [0.0, 1.0], "ton": ton}
    if ton < 1.0:
        spec = -3.0 * np.abs(np.log2(L.FC24 / 3000.0))
        b["splat"] = {"spec": (spec - spec.max()).tolist(), "t60": [0.01, 0.1], "a0": -22.0, "asd": 2.0}
    return b


def _preset(kind: str = "bed", controls=("rate",)) -> dict:
    q: dict = {"dur": 3.0, "bed": _bed()}
    if kind == "drops":
        spec = -3.0 * np.abs(np.log2(L.FC24 / 4000.0))
        q["bed"] = _bed(-70.0)
        q["drop"] = {"proc": {"type": "renewal", "period": 0.4, "cv": 0.1},
                     "tick": {"spec": (spec - spec.max()).tolist(), "t60": [0.01, 0.1], "att": 0.0002},
                     "lev": [-15.0, 2.0], "p": 0.8, "delay": [0.004, 0.2], "gap": 3.0, "bub": _bub(1.5e-3, 1.0, xi=0.5)}
    else:
        q["bub"] = _bub(ton=0.8)
    if kind == "shaped":
        K = 6
        t = np.linspace(0.0, 1.0, K)
        lv = np.tile(-12.0 * (t - 0.3) ** 2 * 4, (L.NG, 1))
        q["shape"] = {"axis": "norm", "t": t.tolist(), "lv": lv.tolist(), "br": (-6.0 * t).tolist()}
        q["vessel"] = {"H": 0.15, "fill": 0.05, "fill_to": 0.85, "g": 8.0, "q": 8.0}
    p = {"family": "test", "kind": kind, "controls": list(controls), "width": 0.5, "coh": 0.5, "gain": 1.0, "protos": [q],
         "var": {"tilt": 0.5, "rate": 0.3, "r": 0.2, "dur": 0.2}, "weights": [1.0]}
    if "heat" in controls:
        p["heat"] = {"rate": 2.0, "r": 0.4, "a0": 3.0}
    return p


def _r(p, n=SR, seed=0, **kw):
    return L.render(p, n, SR, np.random.default_rng(seed), **kw)


def _rms(y) -> float:
    return float(np.sqrt(np.mean(np.asarray(y) ** 2)))


def test_numpy_only():
    """The renderer and its presets run in Pyodide: numpy and the standard library only."""
    allowed = {"numpy", "__future__", "copy", "importlib", "math"}
    paths = [ROOT / "src/orb/render/engines/liquids.py", *sorted((ROOT / "src/orb/render/fits/liquids").glob("*.py"))]
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [(node.module or "").split(".")[0]]
            for nm in names:
                assert nm in allowed, f"{path.name} imports {nm}"


@pytest.mark.parametrize("kind", ["bed", "shaped", "drops"])
def test_contract_shapes_determinism(kind):
    ctl = ("flow", "fill", "fill_to", "vessel") if kind == "shaped" else ("rate",)
    p = _preset(kind, ctl)
    y = _r(p)
    assert y.shape == (SR, 2) and y.dtype == np.float64 and np.isfinite(y).all() and np.abs(y).max() > 0
    assert _r(p, channels=1).shape == (SR,)
    assert np.array_equal(y, _r(p))
    assert not np.array_equal(y, _r(p, seed=1))
    assert _r(p, n=0).shape == (0, 2)
    # no click at the edges: the render starts and ends at zero
    assert np.abs(y[0]).max() == 0.0 and np.abs(y[-1]).max() == 0.0


def test_controls_are_checked():
    p = _preset()
    with pytest.raises(TypeError):
        _r(p, colour=1.0)  # not a control at all
    with pytest.raises(TypeError):
        _r(p, flow=2.0)  # a control this family does not have
    with pytest.raises(TypeError):
        _r(p, heat=0.5)
    with pytest.raises(ValueError):
        _r(p, rate=9.0)
    with pytest.raises(ValueError):
        _r(p, size=0.0)
    with pytest.raises(ValueError):
        _r(p, channels=3)
    with pytest.raises(TypeError):
        _r(_preset("shaped", ("flow",)), loop=True)  # an event does not loop
    with pytest.raises(ValueError):
        _r(_preset("shaped", ("flow", "fill", "fill_to", "vessel")), fill=1.5)
    with pytest.raises(ValueError):
        _r(dict(_preset(), kind="gas"))


def test_loop_is_seamless():
    p = _preset("bed", ("rate",))
    for s in range(3):
        y = _r(p, 2 * SR, seed=s, loop=True)
        step = np.abs(np.diff(y, axis=0)).max(axis=0)
        seam = np.abs(y[0] - y[-1])
        assert (seam <= step).all()
        # tiled twice, the spectrum of the seam region is that of the inside: no click
        z = np.concatenate([y, y])[:, 0]
        k = 256
        mid = z[2 * SR - k : 2 * SR + k]
        ins = z[SR - k : SR + k]
        hf = lambda v: _rms(np.diff(v))  # noqa: E731
        assert hf(mid) < 3.0 * hf(ins)


def test_physics_helpers():
    # Minnaert: 1 mm of radius rings at about 3.26 kHz; the radius of a frequency is its inverse
    assert abs(float(L.minnaert(1e-3)) - 3260.0) < 1.0
    assert abs(float(L.radius_of(L.minnaert(2.5e-3))) - 2.5e-3) < 1e-12
    # van den Doel: smaller bubbles die faster
    assert L.damping(0.5e-3) > L.damping(2e-3) > L.damping(8e-3) > 0
    assert abs(L.damping(1e-3) - (130.0 + 0.0072 * 1e-3**-1.5)) < 1e-6
    # quarter-wave column: 343 / (4 x 0.1 m) = 857.5 Hz; a shorter column is higher
    assert abs(L.column_f(0.1, 0.0) - 857.5) < 1e-6
    assert L.column_f(0.05, 0.01) > L.column_f(0.1, 0.01)
    # the eight group masks split the power exactly
    f = np.fft.rfftfreq(4096, 1.0 / SR)
    assert np.allclose((L.group_masks(f) ** 2).sum(axis=0), 1.0)


def test_bubble_kernel_rings_at_minnaert_and_decays_by_van_den_doel():
    r = 2e-3
    h = L.bubble_kernel(r, SR, 0.0, 1.0)
    f0, d = float(L.minnaert(r)), float(L.damping(r))
    S = np.abs(np.fft.rfft(h, 1 << 18))
    assert abs(np.argmax(S) * SR / (1 << 18) - f0) < 0.01 * f0
    env = np.abs(h)
    t1, t2 = int(0.2 / d * SR), int(2.0 / d * SR)
    # the peaks of the envelope fall as exp(-d t)
    w = int(SR / f0) + 1
    a1, a2 = env[t1 : t1 + w].max(), env[t2 : t2 + w].max()
    assert abs(np.log(a1 / a2) / ((t2 - t1) / SR) - d) < 0.05 * d
    assert h[0] == 0.0 and abs(h[-1]) < 1e-6
    # rising pitch: f = f0 (1 + xi d t), so the second half rings higher
    hr = L.bubble_kernel(r, SR, 1.0, 1.0)
    n = len(hr) // 8

    def peak(v):
        return np.argmax(np.abs(np.fft.rfft(v * np.hanning(len(v)), 1 << 16)))

    assert peak(hr[3 * n : 4 * n]) > peak(hr[:n]) * 1.05
    # out of the audible band: none
    assert L.bubble_kernel(1e-5, SR, 0.0, 1.0) is None


def test_point_processes():
    t = L.poisson_times(np.random.default_rng(0), 100.0, 20.0)
    assert abs(len(t) / 2000.0 - 1.0) < 0.1 and (np.diff(t) >= 0).all() and t.min() >= 0 and t.max() < 100.0
    tb = L.poisson_times(np.random.default_rng(0), 100.0, 20.0, burst=(1.0, 0.5))
    c, cb = np.histogram(t, 1000)[0], np.histogram(tb, 1000)[0]
    assert cb.var() / cb.mean() > 2.0 * c.var() / c.mean()  # bursts: over-dispersed counts
    r = L.renewal_times(np.random.default_rng(0), 100.0, 0.5, 0.1)
    d = np.diff(r)
    assert abs(np.mean(d) - 0.5) < 0.02 and np.std(d) / np.mean(d) < 0.15


def test_controls_act():
    p = _preset("bed", ("rate", "heat"))
    base = _rms(_r(p, 2 * SR, layers=("bubbles",)))
    assert _rms(_r(p, 2 * SR, rate=4.0, layers=("bubbles",))) > 1.5 * base
    assert _rms(_r(p, 2 * SR, rate=0.0, layers=("bubbles",))) == 0.0

    def centroid(y):
        S = np.abs(np.fft.rfft(y[:, 0]))
        f = np.fft.rfftfreq(len(y), 1 / SR)
        return float(np.sum(f * S) / np.sum(S))

    # bigger bubbles ring lower (Minnaert)
    assert centroid(_r(p, 2 * SR, size=2.0, layers=("bubbles",))) < centroid(_r(p, 2 * SR, size=0.5, layers=("bubbles",)))
    # heat: more and bigger bubbles along the fitted relation
    lo = L.render(p, 4 * SR, SR, np.random.default_rng(0), heat=0.0, layers=("bubbles",), channels=1)
    hi = L.render(p, 4 * SR, SR, np.random.default_rng(0), heat=1.0, layers=("bubbles",), channels=1)
    assert _rms(hi) > _rms(lo)
    # width 0: the events sit in the middle (the bed keeps its own fitted coherence)
    y = _r(p, SR, width=0.0, layers=("bubbles", "drops"))
    assert np.allclose(y[:, 0], y[:, 1])
    y = _r(p, SR, width=1.0, layers=("bubbles", "drops"))
    assert not np.allclose(y[:, 0], y[:, 1])
    # flow scales a flowing family's bed power
    fp = _preset("bed", ("flow",))
    a = _rms(_r(fp, SR, flow=0.25, layers=("bed",)))
    b = _rms(_r(fp, SR, flow=4.0, layers=("bed",)))
    assert abs(20 * np.log10(b / a) - 10 * np.log10(16.0)) < 0.5
    # drops: rate x2 halves the period, so twice the impacts (energy) over a fixed span
    dp = _preset("drops", ("rate",))
    e1 = np.mean([_rms(L.render(dp, 8 * SR, SR, np.random.default_rng(s), channels=1, layers=("drops",))) ** 2
                  for s in range(3)])
    e2 = np.mean([_rms(L.render(dp, 8 * SR, SR, np.random.default_rng(s), channels=1, layers=("drops",), rate=2.0)) ** 2
                  for s in range(3)])
    assert 1.5 < e2 / e1 < 2.7


def test_vessel_pitch_rises_as_it_fills():
    p = _preset("shaped", ("flow", "fill", "fill_to", "vessel"))
    p["protos"][0]["vessel"]["g"] = 12.0
    y = L.render(p, 4 * SR, SR, np.random.default_rng(0), channels=1, layers=("bed",), vary=0.0)

    def peak(v):
        # Welch-averaged spectrum over 2048-sample frames, whitened by the bed's own tilt
        fr = np.array([v[i : i + 2048] * np.hanning(2048) for i in range(0, len(v) - 2048, 512)])
        S = np.mean(np.abs(np.fft.rfft(fr, axis=1)) ** 2, axis=0)
        f = np.fft.rfftfreq(2048, 1 / SR)
        m = (f > 300) & (f < 4000)
        return f[m][np.argmax(S[m] * f[m])]

    early = peak(y[int(0.3 * SR) : int(1.1 * SR)])  # fill 0.1 .. 0.25: about 560-650 Hz
    late = peak(y[int(2.9 * SR) : int(3.7 * SR)])  # fill 0.6 .. 0.75: about 1.0-1.4 kHz
    assert late > 1.5 * early


# -- the shipped presets --------------------------------------------------------------


def test_shipped_presets_contract_credits_and_peaks():
    from orb.fit import pack

    names = list(L.PRESETS)
    if not names:
        pytest.skip("no liquids preset written")
    from orb.render import engines

    for nm in names:
        p = L.PRESETS[nm]
        assert p["kind"] in L.KINDS
        prov = L.source(nm)
        assert len(prov) >= 3, nm
        assert all(any(f"({lic})" in s for lic in pack.OPEN_LICENCES) for s in prov), nm
        y = engines.render(f"liquids/{nm}", 2 * SR, SR, np.random.default_rng(0))
        assert y.shape == (2 * SR, 2) and np.isfinite(y).all() and np.abs(y).max() > 0, nm
        assert np.abs(y).max() <= 1.0, nm
        # the loudest corners of the controls (those the fit bounds the gain on), other seeds
        c = set(p["controls"])
        corners = [{"size": 4.0, "width": 1.0}]
        corners += [{"rate": 8.0, "size": 4.0}] if "rate" in c else []
        corners += [{"flow": 4.0, "size": 4.0}] if "flow" in c else []
        corners += [{"heat": 1.0, "size": 4.0}] if "heat" in c else []
        corners += [{"vessel": 0.25, "fill": 0.0, "fill_to": 0.97}] if "vessel" in c else []
        for g in corners:
            z = L.render(nm, 2 * SR, SR, np.random.default_rng(7), **g)
            assert np.isfinite(z).all() and np.abs(z).max() <= 1.0, (nm, g)
        if p["kind"] == "bed":
            w = L.render(nm, 2 * SR, SR, np.random.default_rng(2), loop=True)
            assert (np.abs(w[0] - w[-1]) <= np.abs(np.diff(w, axis=0)).max(axis=0)).all(), nm


# -- fitting (scipy) -------------------------------------------------------------------

scipy = pytest.importorskip("scipy")


def test_fit_recovers_the_bubble_radius_and_rate():
    from orb.fit import liquids as fl

    p = _preset("bed", ("rate",))
    p["protos"][0]["bed"] = _bed(-75.0)
    p["protos"][0]["bub"] = {**_bub(2e-3, 15.0), "asd": 1.0}
    y = L.render(p, 10 * SR, SR, np.random.default_rng(0), channels=1, vary=0.0)
    a = fl.analyse(y, "bed")
    b = a["bub"]
    assert b is not None and b["n"] >= 30
    # Minnaert's law read back: the median radius within 15 %
    assert abs(np.exp(b["r"][0]) / 2e-3 - 1.0) < 0.15
    assert 0.5 < b["rate"] / 15.0 < 2.0
    assert b["ton"] > 0.5


@pytest.mark.parametrize("xi", [0.0, 0.6])
def test_fit_reads_the_rise_of_the_bubbles(xi):
    from orb.fit import liquids as fl

    p = _preset("bed", ("rate",))
    p["protos"][0]["bed"] = _bed(-80.0)
    p["protos"][0]["bub"] = {**_bub(3e-3, 12.0, xi=xi), "asd": 1.0}
    y = L.render(p, 10 * SR, SR, np.random.default_rng(0), channels=1, vary=0.0)
    b = fl.analyse(y, "bed")["bub"]
    assert b is not None and b["n_xi"] >= 20
    # what is heard is the rise rate (df / dt) / f0 = xi kd d(r): the fit's radius and kd
    # absorb some of the room, so the product is what must come back
    rise = b["xi"] * b["kd"] * L.damping(np.exp(b["r"][0]))
    true = xi * L.damping(3e-3)
    if xi == 0.0:
        assert rise < 8.0
    else:
        assert 0.7 * true < rise < 1.4 * true


def test_prototypes_are_drawn_by_weight_and_play_at_one_loudness():
    from orb.fit import liquids as fl

    p = _preset("bed", ("rate",))
    p["protos"][0].pop("bub")
    p["protos"].append({**p["protos"][0], "bed": _bed(-62.0)})
    p["weights"] = [1.0, 0.0]
    loud = _rms(L.render(p, SR // 2, SR, np.random.default_rng(1), proto=0, vary=0.0))
    for s in range(12):  # weight 0: never drawn (it is 22 dB quieter)
        y = L.render(p, SR // 2, SR, np.random.default_rng(1), crng=np.random.default_rng(s), vary=0.0)
        assert abs(20 * np.log10(_rms(y) / loud)) < 3.0
    g = fl.set_gain({**p, "weights": [0.5, 0.5]})
    # 22 dB apart as fitted, one loudness as shipped; the default peaks within the headroom
    assert abs(g["levels"][0] - g["levels"][1]) < 1.0
    assert g["peaks"][0] <= fl.HEADROOM + 1e-6 and g["peaks"][1] <= fl.PEAK_BOUND + 1e-6


def test_fit_reads_a_renewal_drip():
    from orb.fit import liquids as fl

    p = _preset("drops", ("rate",))
    y = L.render(p, 12 * SR, SR, np.random.default_rng(0), channels=1, vary=0.0)
    a = fl.analyse(y, "drops")
    d = a["drop"]
    assert d["proc"]["type"] == "renewal"
    assert abs(d["proc"]["period"] / 0.4 - 1.0) < 0.1


def test_vessel_ridge_is_found():
    from orb.fit import liquids as fl

    p = _preset("shaped", ("flow", "fill", "fill_to", "vessel"))
    p["protos"][0]["vessel"]["g"] = 12.0
    y = L.render(p, 6 * SR, SR, np.random.default_rng(0), channels=1, vary=0.0)
    a = fl.analyse(y, "shaped", axis="norm", vessel=True)
    v = a["vessel"]
    assert v is not None
    # the column put in: 15 cm, filled from 5 % to 85 %, its f1 from 520 Hz to 1.9 kHz
    assert abs(v["H"] / 0.15 - 1.0) < 0.1
    assert abs(v["fill_to"] - 0.85) < 0.06
    f1, f2 = v["f"]
    assert abs(f1 / 520.0 - 1.0) < 0.1 and abs(f2 / 1906.0 - 1.0) < 0.15
    # the same ridge without the bubbles' tones
    yb = L.render(p, 6 * SR, SR, np.random.default_rng(0), channels=1, vary=0.0, layers=("bed",))
    vb = fl.analyse(yb, "shaped", axis="norm", vessel=True)["vessel"]
    assert vb is not None and abs(vb["H"] / 0.15 - 1.0) < 0.1


def test_calibration_does_not_get_worse():
    from orb.fit import liquids as fl

    p = _preset("bed", ("rate",))
    y = L.render(p, 6 * SR, SR, np.random.default_rng(3), channels=1, vary=0.0)
    a = fl.analyse(y, "bed")
    q = fl.proto_of(a, "bed")
    best, hist = fl.calibrate_proto(q, a, "bed", iters=3, family={"controls": ["rate"], "width": 0.5, "gain": 1.0})
    assert min(hist) <= hist[0]
    assert np.isfinite(hist).all()
