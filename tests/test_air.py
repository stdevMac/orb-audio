"""The air engine: contract, determinism, controls, seamless loops, steady
air that does not wobble and gusty air that does; the fitting side recovers
what synthesis put in; the shipped presets keep their peaks."""

from __future__ import annotations

import ast
import pathlib

import numpy as np
import pytest

from orb.render.engines import air as A
from orb.render.engines import core

SR = 48000
ROOT = pathlib.Path(__file__).resolve().parents[1]
LFC = np.log2(core.band_centers() / 1000.0)


def _lv(slope: float = -3.0, top: float = 3.5) -> np.ndarray:
    lv = slope * LFC - np.where(LFC > top, 30.0 * (LFC - top), 0.0)
    return lv - 10 * np.log10(np.sum(10 ** (lv / 10))) + 10 * np.log10(core.REF_RMS**2)


def _bed(controls: str = "wind", vc=None, vr=None, tones=()) -> dict:
    return {"kind": "bed", "controls": controls, "protos": [{
        "lv": _lv(-6.0 if controls == "wind" else 1.0), "k": np.ones(core.N_BANDS),
        "vc": np.zeros(A.NMOD) if vc is None else np.asarray(vc, dtype=float),
        "vr": np.zeros((A.GROUPS, A.NMOD)) if vr is None else np.asarray(vr, dtype=float),
        "tones": [list(t) for t in tones], "tag": "scene"}], "w": [1.0], "spread": {}, "rms": core.REF_RMS,
        "width": 0.8, "pitch": 700.0}


GUSTY = np.r_[np.full(4, 8.0), np.full(3, 2.0), np.full(4, 0.2)]  # dB^2 per octave: slow gusts


def _whoosh() -> dict:
    prof = -3.0 * np.abs(A.OFFS) ** 1.5
    return {"kind": "whoosh", "rows": [{"t10a": 0.12, "t20a": 0.18, "t10d": 0.08, "t20d": 0.13, "lc": 0.0, "da": -0.4,
                                        "dd": -0.6, "prof": prof, "tl": -200.0, "tf": 0.0}],
            "jitter": {"t": 0.1, "lc": 0.1}, "rms": core.REF_RMS, "gain": 1.0, "width": 0.6}


def _burst() -> dict:
    return {"kind": "burst", "controls": "burst", "rows": [{"ta": 0.02, "hold": 0.6, "tr": 0.1, "lv": _lv(2.0),
                                                           "ob": 0.5, "obt": 0.05, "vc": np.zeros(A.NMOD)}],
            "jitter": {"t": 0.1}, "rms": core.REF_RMS, "width": 0.3}


def _r(p, n=9600, seed=0, **kw):
    return A.render(p, n, SR, np.random.default_rng(seed), **kw)


def env_db(x: np.ndarray, hop: int = 480) -> np.ndarray:
    f = x[: len(x) // hop * hop].reshape(-1, hop)
    return 10 * np.log10(np.mean(f * f, axis=1) + 1e-20)


def test_numpy_only():
    """The renderer and its presets run in Pyodide: numpy and the standard library only."""
    allowed = {"numpy", "__future__", "importlib", "math"}
    paths = [ROOT / "src/orb/render/engines/air.py", *sorted((ROOT / "src/orb/render/fits/air").glob("*.py"))]
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [(node.module or "").split(".")[0]]
            for nm in names:
                assert nm in allowed, f"{path.name} imports {nm}"


@pytest.mark.parametrize("make", [lambda: _bed("wind", GUSTY), lambda: _bed("jet"), _whoosh, _burst])
def test_contract_shapes_determinism(make):
    p = make()
    y = _r(p)
    assert y.shape == (9600, 2) and y.dtype == np.float64 and np.isfinite(y).all() and np.abs(y).max() > 0
    assert _r(p, channels=1).shape == (9600,)
    assert np.array_equal(y, _r(p))
    assert not np.array_equal(y, _r(p, seed=1))
    assert _r(p, n=0).shape == (0, 2)
    assert np.abs(y[0]).max() < 1e-3 and np.abs(y[-1]).max() < 1e-3  # faded edges: no click


def test_controls_are_checked():
    with pytest.raises(TypeError):
        _r(_bed("wind"), pressure=2.0)  # a jet control on wind
    with pytest.raises(TypeError):
        _r(_bed("jet"), trees=1.0)
    with pytest.raises(TypeError):
        _r(_whoosh(), gustiness=1.0)
    with pytest.raises(TypeError):
        _r(_bed(), colour=1.0)
    with pytest.raises(ValueError):
        _r(_bed(), speed=10.0)
    with pytest.raises(ValueError):
        _r(_bed("jet"), whistle=2.0)
    with pytest.raises(TypeError):
        _r(_whoosh(), loop=True)  # only beds loop
    with pytest.raises(ValueError):
        _r(_bed("jet"), loop=True, decay=1.0)
    _r(_bed("wind"), speed=2.0, gustiness=0.5, whistle=0.5, pitch=900.0, trees=0.5, width=0.2, level=0.5, variant=0)
    _r(_bed("jet"), pressure=2.0, size=0.5, decay=0.5)
    _r(_whoosh(), speed=2.0, size=0.5, tone=1.0, pitch=500.0, at=0.1)
    _r(_burst(), pressure=2.0, size=0.5, duration=0.1, at=0.01)


def test_loop_is_seamless():
    """A looped bed played twice has no seam: the level and the spectrum across
    the join are as anywhere else in the loop."""
    n = 2 * SR
    for p, ctl in ((_bed("wind", GUSTY), {"whistle": 0.8, "trees": 0.6}), (_bed("jet"), {"whistle": 0.5})):
        y = _r(p, n, 3, loop=True, **ctl)[:, 0]
        yy = np.r_[y, y]
        d = np.abs(np.diff(yy))
        seam = d[n - 8 : n + 8].max()
        assert seam < 4.0 * np.percentile(d, 99), "a click at the loop point"
        e = env_db(yy, 240)
        j = len(y) // 240
        jump = abs(e[j] - e[j - 1])
        assert jump < np.percentile(np.abs(np.diff(e)), 99.5) + 0.5


def test_steady_air_does_not_wobble_and_gusty_air_does():
    """Without fitted modulation, the level of a jet over 50 ms frames moves no
    more than Gaussian noise's does; with gusts, by several dB, slowly."""
    rng = np.random.default_rng(9)
    n = 8 * SR
    steady = _r(_bed("jet"), n, 1, channels=1)
    ref = np.convolve(rng.standard_normal(n), np.ones(3) / 3.0, mode="same")  # broadband Gaussian noise
    s_st = np.std(env_db(steady[SR // 2 : -SR // 2], 2400))
    s_g = np.std(env_db(ref[SR // 2 : -SR // 2], 2400))
    assert s_st < s_g + 0.3
    gust = _r(_bed("wind", GUSTY), 20 * SR, 1, channels=1)
    e = env_db(gust[SR // 2 : -SR // 2], 4800)
    assert np.std(e) > 2.0
    assert np.std(np.diff(e)) < 0.6 * np.std(e)  # slow: neighbouring 100 ms frames agree
    # gustiness 0: as steady as the same spectrum with no modulation at all (a
    # low-heavy spectrum has few independent bands, so its own floor is ~1 dB)
    calm = _r(_bed("wind", GUSTY), 20 * SR, 1, channels=1, gustiness=0.0)
    flat = _r(_bed("wind"), 20 * SR, 1, channels=1)
    s_flat = np.std(env_db(flat[SR // 2 : -SR // 2], 4800))
    assert np.std(env_db(calm[SR // 2 : -SR // 2], 4800)) < s_flat + 0.3


def test_controls_act():
    def centroid(y):
        S = np.abs(np.fft.rfft(y if y.ndim == 1 else y[:, 0])) ** 2
        f = np.fft.rfftfreq(len(y), 1 / SR)
        return float(np.sum(f * S) / np.sum(S))

    rms = lambda y: float(np.sqrt(np.mean(y**2)))  # noqa: E731
    n = 2 * SR
    jet = _bed("jet")
    assert centroid(_r(jet, n, pressure=4.0)) > 1.3 * centroid(_r(jet, n, pressure=0.25))
    assert centroid(_r(jet, n, size=4.0)) < centroid(_r(jet, n, size=0.25))
    # loudness is the level control's, not the pressure's
    assert abs(20 * np.log10(rms(_r(jet, n, pressure=4.0)) / rms(_r(jet, n)))) < 1.5
    assert abs(rms(_r(jet, n, level=0.5)) / rms(_r(jet, n)) - 0.5) < 1e-9
    # decay: the hiss falls in level and in pitch
    y = _r(jet, 3 * SR, 1, channels=1, decay=1.0)
    a, b = y[int(0.1 * SR) : int(0.6 * SR)], y[int(2.0 * SR) : int(2.5 * SR)]
    assert rms(b) < 0.1 * rms(a) and centroid(b) < centroid(a)
    # whistle: a tone at the pitch
    w = _r(jet, n, 1, channels=1, whistle=1.0, pitch=3000.0)
    S = np.abs(np.fft.rfft(w)) ** 2
    f = np.fft.rfftfreq(len(w), 1 / SR)
    pk = f[np.argmax(S * (f > 500))]
    assert abs(np.log2(pk / 3000.0)) < 0.1
    # wind speed: brighter with k > 0 and leaves add the top octaves
    wind = _bed("wind")
    wind["protos"][0]["k"] = np.linspace(0.0, 1.0, core.N_BANDS)
    assert centroid(_r(wind, n, speed=3.0)) > centroid(_r(wind, n, speed=0.5))
    assert centroid(_r(wind, n, 1, trees=1.0)) > centroid(_r(wind, n, 1))
    # whoosh: faster is shorter and higher, at the requested peak
    wh = _whoosh()
    y1, y2 = _r(wh, n, 1, channels=1, at=1.0, variant=0), _r(wh, n, 1, channels=1, at=1.0, speed=2.0, variant=0)
    e1, e2 = env_db(y1), env_db(y2)
    assert abs(np.argmax(e1) - 100) <= 3
    assert np.sum(e2 > e2.max() - 10) < np.sum(e1 > e1.max() - 10)
    assert centroid(y2) > centroid(y1)
    # burst: the hold is the duration
    b1 = env_db(_r(_burst(), 3 * SR, 1, channels=1, duration=0.3))
    b2 = env_db(_r(_burst(), 3 * SR, 1, channels=1, duration=1.5))
    assert 0.8 < (np.sum(b2 > b2.max() - 6) - np.sum(b1 > b1.max() - 6)) / 120.0 < 1.2
    # width 0: both channels equal
    z = _r(_bed("wind", GUSTY), SR, width=0.0)
    assert np.allclose(z[:, 0], z[:, 1])


def test_expected_level_is_the_fitted_one():
    """For the fit, modulation does not change the expected power of a bed (the
    log-normal correction); a render is levelled on its loud part instead."""
    from orb.fit import air as fa

    rms = lambda y: float(np.sqrt(np.mean(y**2)))  # noqa: E731
    a = np.mean([rms(fa.render_bed(_bed("wind"), 4 * SR, s)) for s in range(4)])
    # power averaged; gusts milder than GUSTY, whose heavy-tailed power a dozen clips cannot pin to a dB
    b = np.sqrt(np.mean([rms(fa.render_bed(_bed("wind", GUSTY / 4), 8 * SR, s)) ** 2 for s in range(12)]))
    assert abs(a / core.REF_RMS - 1.0) < 0.05
    assert abs(20 * np.log10(b / a)) < 1.0
    # the render is levelled on its active RMS (the level real recordings are
    # measured with): steady air at the reference, gusty air's active level
    # there exactly, its lulls below it and its gusts above
    flat = np.mean([rms(_r(_bed("wind"), 4 * SR, s, channels=1)) for s in range(4)])
    assert abs(flat / core.REF_RMS - 1.0) < 0.05
    gy = [_r(_bed("wind", GUSTY), 20 * SR, s, channels=1) for s in range(4)]
    for y in gy:
        assert abs(A.active_rms(y, SR) / core.REF_RMS - 1.0) < 1e-6
    assert np.mean([rms(y) for y in gy]) < 0.9 * core.REF_RMS
    hi = np.mean([np.percentile(env_db(y[SR // 2 : -SR // 2], 4800), 97) for y in gy])
    assert 20 * np.log10(core.REF_RMS) < hi < 20 * np.log10(core.REF_RMS) + 9.0


def test_ceiling_holds_every_peak():
    """A preset's `ceil` bounds the peak of every render, whatever the draw or
    the controls; a render under it keeps its active level."""
    p = {**_bed("wind", GUSTY), "rms": 0.2, "ceil": 0.5}
    for s in range(6):
        for ctl in ({}, {"gustiness": 2.0}, {"speed": 4.0, "whistle": 1.0, "pitch": 900.0}):
            y = _r(p, 4 * SR, s, **ctl)
            assert np.abs(y).max() <= 0.5 + 1e-9, (s, ctl)
    q = {**_bed("wind"), "rms": 0.01, "ceil": 0.5}
    y = _r(q, 4 * SR, 0, channels=1)
    assert abs(A.active_rms(y, SR) / 0.01 - 1.0) < 1e-6


def test_gustier_than_fitted_holds_the_peaks_not_the_mean():
    """gustiness 2 deepens the lulls; the loud end of the level stays near the fitted one."""
    n = 20 * SR

    def lev(y, q):
        return float(np.percentile(env_db(y[SR // 2 : -SR // 2], 4800), q))

    one = [_r(_bed("wind", GUSTY), n, s, channels=1) for s in range(3)]
    two = [_r(_bed("wind", GUSTY), n, s, channels=1, gustiness=2.0) for s in range(3)]
    hi1, hi2 = np.mean([lev(y, 97) for y in one]), np.mean([lev(y, 97) for y in two])
    lo1, lo2 = np.mean([lev(y, 10) for y in one]), np.mean([lev(y, 10) for y in two])
    assert abs(hi2 - hi1) < 2.5
    assert lo2 < lo1 - 3.0


# -- the shipped presets --------------------------------------------------------------


def test_shipped_presets_contract_credits_and_peaks():
    from orb.fit import air as fa
    from orb.fit import pack

    names = list(A.PRESETS)
    if not names:
        pytest.skip("no air preset written")
    for nm in names:
        p = A.PRESETS[nm]
        assert p["kind"] in A.KINDS
        prov = A.source(nm)
        assert len(prov) >= 3, nm
        assert all(any(lic in s for lic in pack.OPEN_LICENCES) for s in prov), nm
        assert not any("ESC" in s for s in prov), nm
        y = A.render(nm, 2 * SR, SR, np.random.default_rng(0))
        assert y.shape == (2 * SR, 2) and np.isfinite(y).all() and np.abs(y).max() <= 0.7, nm
        cal = p.get("cal", {})
        if "real_rms_db" in cal:  # the default sits at the level of the real recordings
            assert abs(cal["default_rms_db"] - cal["real_rms_db"]) <= 3.0, (nm, cal)
        for c in fa.corners(p):
            z = A.render(nm, 2 * SR, SR, np.random.default_rng(1), **c)
            assert np.isfinite(z).all() and np.abs(z).max() <= 1.0, (nm, c)
        if p["kind"] == "bed":
            z = A.render(nm, SR, SR, np.random.default_rng(2), loop=True)
            assert z.shape == (SR, 2) and np.abs(z).max() <= 1.0


def test_engine_is_registered():
    from orb.render import engines

    assert "air" in engines.ENGINES


# -- fitting ---------------------------------------------------------------------------


def test_bed_fit_recovers_gusts_and_finds_none_in_steady_noise():
    from orb.fit import air as fa

    n = 20 * SR
    x = fa.render_bed(_bed("wind", GUSTY), n, 5)
    p, d = fa.fit_bed(x, SR, "wind", iters=5, seeds=1)
    vc = p["protos"][0]["vc"]
    slow = 10 * np.log10(np.sum(vc[2:5]) / np.sum(GUSTY[2:5]))
    assert abs(slow) < 3.0, slow
    y = fa.render_bed(_bed("jet"), n, 6)
    q, _ = fa.fit_bed(y, SR, "jet", iters=4, seeds=1)
    pr = q["protos"][0]
    assert np.sum(pr["vc"]) < 0.3 and np.sum(pr["vr"]) < 0.3 * A.GROUPS  # no imposed modulation: no wobble


def test_whoosh_analysis_reads_back_a_render():
    from orb.fit import air as fa

    row = dict(_whoosh()["rows"][0], deep=True)
    y, pk = fa.render_whoosh(row, 3)
    ev = fa.whoosh_events(y, SR, top=1)
    assert ev
    g = ev[0]
    assert abs(g["peak"] - pk) < 0.03 * SR
    assert abs(np.log2(g["t10a"] / row["t10a"])) < 0.35 and abs(np.log2(g["t10d"] / row["t10d"])) < 0.35
    assert abs(g["lc"] - row["lc"]) < 0.5


def test_tone_detection_finds_a_whistle():
    from orb.fit import air as fa

    x = fa.render_bed(_bed("wind", tones=[[1200.0, -6.0, 0.004, 10.0, 1.0]]), 10 * SR, 2)
    t = fa.detect_tones(x, SR)
    assert t and abs(np.log2(t[0][0] / 1200.0)) < 0.05
    assert not fa.detect_tones(fa.render_bed(_bed("wind"), 10 * SR, 2), SR)
