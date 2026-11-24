"""The rotary engine: contract, determinism, controls (speed / rpm / load /
ramps), numpy-only render path, presets that are numbers with credits."""

from __future__ import annotations

import ast
import pathlib

import numpy as np
import pytest

from orb.render import engines
from orb.render.engines import core, rotary
from orb.render.fits import rotary as fits

SR = 48000
ROOT = pathlib.Path(__file__).resolve().parents[1]
NAMES = list(fits.NAMES)
pytestmark = pytest.mark.skipif(not NAMES, reason="no rotary preset fitted yet")


def _f0(x: np.ndarray, sr: int, lo: float, hi: float) -> float:
    """Fundamental by autocorrelation (numpy), for the controllability checks."""
    x = x - x.mean()
    n = len(x)
    S = np.abs(np.fft.rfft(x * np.hanning(n), 2 * n)) ** 2
    ac = np.fft.irfft(S)[:n]
    l0, l1 = int(sr / hi), int(sr / lo)
    seg = ac[l0:l1]
    best = seg.max()
    pk = np.nonzero((seg[1:-1] > seg[:-2]) & (seg[1:-1] >= seg[2:]) & (seg[1:-1] >= 0.9 * best))[0] + 1
    return sr / (l0 + pk[0])


def test_render_path_is_numpy_only():
    allowed = {"numpy", "__future__", "copy", "importlib", "math"}
    for path in [ROOT / "src/orb/render/engines/rotary.py", *sorted((ROOT / "src/orb/render/fits/rotary").glob("*.py"))]:
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [(node.module or "").split(".")[0]]
            for nm in names:
                assert nm in allowed, f"{path.name} imports {nm}"


def test_presets_are_numbers_with_credits():
    import importlib

    for name in NAMES:
        mod = importlib.import_module(f"orb.render.fits.rotary.{name}")
        assert mod.PROVENANCE and all(f"{name}: clip " in c for c in mod.PROVENANCE)
        assert all(("CC0" in c or "CC-BY" in c) and "NC" not in c for c in mod.PROVENANCE)
        p = mod.PRESET
        assert p["kind"] == "rotary" and p["f0"] > 0 and len(p["nz"]) == core.N_BANDS


@pytest.mark.parametrize("name", NAMES)
def test_contract(name):
    y = engines.render(f"rotary/{name}", 24000, SR, np.random.default_rng(3))
    assert y.shape == (24000, 2) and y.dtype == np.float64 and np.isfinite(y).all()
    assert np.abs(y).max() <= 1.0
    z = engines.render(f"rotary/{name}", 24000, SR, np.random.default_rng(3))
    assert np.array_equal(y, z)
    w = engines.render(f"rotary/{name}", 24000, SR, np.random.default_rng(4))
    assert not np.array_equal(y, w)
    with pytest.raises(TypeError):
        engines.render(f"rotary/{name}", 2400, SR, np.random.default_rng(0), wetness=1.0)
    with pytest.raises(ValueError):
        engines.render(f"rotary/{name}", 2400, SR, np.random.default_rng(0), ramp="sideways")


@pytest.mark.parametrize("name", NAMES)
def test_level_stays_bounded_across_speed(name):
    """No preset explodes away from its nominal speed (the body / source split is not degenerate):
    a rev or a fast steady render stays within 12 dB of the nominal one and under full scale."""
    ref = np.sqrt(np.mean(rotary.render(name, SR * 2, SR, np.random.default_rng(5), ramp="steady", vary=0.0) ** 2))
    for kw in ({"ramp": "rev"}, {"rpm": 1.6, "ramp": "steady"}, {"rpm": 0.6, "ramp": "steady"}):
        y = rotary.render(name, SR * 3, SR, np.random.default_rng(5), vary=0.0, **kw)
        assert np.abs(y).max() <= 1.0, kw
        w = SR // 10
        top = max(np.sqrt(np.mean(y[i : i + w] ** 2)) for i in range(0, len(y) - w, w))
        assert 20 * np.log10(top / ref) < 12.0, kw


def test_level_reference_and_short_buffers():
    name = "fan" if "fan" in NAMES else NAMES[0]
    y = rotary.render(name, SR * 4, SR, np.random.default_rng(0), ramp="steady", vary=0.0)
    rms = float(np.sqrt(np.mean(y**2)))
    assert 0.5 * core.REF_RMS < rms < 2.0 * core.REF_RMS
    for n in (0, 1, 63, 64, 1000):
        assert rotary.render(name, n, SR, np.random.default_rng(0)).shape == (n, 2)


def test_rpm_sets_the_pitch():
    name = "fan" if "fan" in NAMES else NAMES[0]
    p = fits.PRESETS[name]
    f = []
    for r in (0.7, 1.0, 1.4):
        y = rotary.render(name, SR * 2, SR, np.random.default_rng(1), rpm=r, ramp="steady", vary=0.0)
        tc, rr = rotary.speed_track(name, SR * 2, SR, np.random.default_rng(1), rpm=r, ramp="steady")
        assert np.allclose(rr, r)
        f.append(_f0(y[SR // 2 :, 0], SR, 0.5 * p["f0"] * 0.7, 2.0 * p["f0"] * 1.4))
    assert f[0] < f[1] < f[2]
    assert abs(np.log2(f[2] / f[0]) - np.log2(2.0)) < 0.1


def test_start_and_stop_follow_inertia():
    name = "drill" if "drill" in NAMES else NAMES[0]
    n = SR * 4
    tc, r = rotary.speed_track(name, n, SR, np.random.default_rng(0), ramp="start_stop")
    assert r[0] == 0.0 and r.max() > 0.9 and r[-1] < 0.05
    y = rotary.render(name, n, SR, np.random.default_rng(0), ramp="start_stop", vary=0.0)
    mid = np.sqrt(np.mean(y[n // 3 : n // 2] ** 2))
    tail = np.sqrt(np.mean(y[-n // 20 :] ** 2))
    assert 20 * np.log10(tail / mid + 1e-12) < -40.0
    # a rev goes up and comes back
    tc, r = rotary.speed_track(name, n, SR, np.random.default_rng(0), ramp="rev")
    assert r.max() > 1.4 and r[-1] < 1.2


def test_load_slows_the_shaft():
    name = "drill" if "drill" in NAMES else NAMES[0]
    tc, r0 = rotary.speed_track(name, SR * 2, SR, np.random.default_rng(0), load=0.0, ramp="steady")
    tc, r1 = rotary.speed_track(name, SR * 2, SR, np.random.default_rng(0), load=1.0, ramp="steady")
    assert r1[-1] < r0[-1]
    tc, r2 = rotary.speed_track(name, SR * 2, SR, np.random.default_rng(0), load=[(0.0, 0.0), (1.0, 0.0), (1.2, 1.0)],
                                ramp="steady")
    assert r2[int(0.9 * rotary.CR)] == pytest.approx(1.0) and r2[-1] < 0.999


def test_speed_breakpoints():
    name = NAMES[0]
    tc, r = rotary.speed_track(name, SR * 3, SR, np.random.default_rng(0), speed=[(0.0, 0.2), (3.0, 0.9)], ramp="steady")
    assert np.all(np.diff(r) >= -1e-12) and r[-1] > r[0]
    with pytest.raises(ValueError):
        rotary.render(name, 4800, SR, np.random.default_rng(0), speed=0.5, rpm=1.0)


def test_bank_noise_calibration():
    """NZ_CAL: Bank noise at unit amplitude has unit power (the presets' band levels rely on it)."""
    n = core.fast_len(SR * 2)
    bk = core.Bank(n, SR)
    for b in (4, 20, 34):
        Y = np.zeros(n // 2 + 1, dtype=complex)
        bk.add(Y, bk.carrier(np.random.default_rng(b), b), b)
        assert np.mean(bk.synth(Y) ** 2) == pytest.approx(rotary.NZ_CAL, rel=0.02)
