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


PEAK_CONTROLS = ([{"ramp": "steady", "rpm": r} for r in (0.6, 0.8, 1.0, 1.25, 1.6, 2.0, 8.0)]
                 + [{"ramp": x} for x in ("auto", "start", "stop", "start_stop", "rev")]
                 + [{"ramp": "steady", "speed": s} for s in (0.25, 1.0)]
                 + [{"ramp": "steady", "load": 1.0}, {"rpm": [(0.0, 0.6), (1.0, 2.0), (2.0, 0.6)]}])


@pytest.mark.parametrize("name", NAMES)
def test_no_peak_above_the_ceiling(name):
    """Every preset, every vary, every rpm / speed / ramp / load setting: no sample above
    the engine's ceiling (the clipping seen at vary 2 on engine_idle, helicopter and
    lawn_mower must not come back)."""
    for kw in PEAK_CONTROLS:
        for vary in (0.0, 1.0, 2.0):
            for seed in range(3):
                y = rotary.render(name, SR * 2, SR, np.random.default_rng(seed), vary=vary, **kw)
                assert np.abs(y).max() <= rotary.CEILING + 1e-12, (kw, vary, seed)


@pytest.mark.parametrize("name", NAMES)
def test_vary_keeps_the_level_reference(name):
    """The level law normalises the realised spectrum: an instance drawn at vary 2 (f0,
    tilt and noise-ratio draws) renders at the reference RMS like the centre one, so the
    ceiling is not reached by the draws (the tilt draw used to be counted twice in the
    firing pulses: 4x the reference on lawn_mower)."""
    ref = core.REF_RMS * 10.0 ** (min(float(fits.PRESETS[name].get("head_db", 0.0)), 0.0) / 20.0)
    for seed in range(8):
        y = rotary.render(name, SR * 3, SR, np.random.default_rng(seed), ramp="steady", vary=2.0)
        rms = float(np.sqrt(np.mean(y**2)))
        assert abs(20.0 * np.log10(rms / ref)) < 3.0, (seed, rms, ref)


def test_level_reference_and_short_buffers():
    name = "fan" if "fan" in NAMES else NAMES[0]
    y = rotary.render(name, SR * 4, SR, np.random.default_rng(0), ramp="steady", vary=0.0)
    rms = float(np.sqrt(np.mean(y**2)))
    assert 0.5 * core.REF_RMS < rms < 2.0 * core.REF_RMS
    for n in (0, 1, 63, 64, 1000):
        assert rotary.render(name, n, SR, np.random.default_rng(0)).shape == (n, 2)


def _lines(x: np.ndarray, sr: int, grid: np.ndarray) -> np.ndarray:
    """The tonal lines (dB over the local floor, >= 0) on a log-frequency grid."""
    n = len(x)
    P = 10 * np.log10(np.abs(np.fft.rfft(x * np.hanning(n))) ** 2 + 1e-20)
    f = np.fft.rfftfreq(n, 1 / sr)
    k = 201
    pad = np.r_[np.full(k // 2, P[0]), P, np.full(k // 2, P[-1])]
    floor = np.median(np.lib.stride_tricks.sliding_window_view(pad, k), axis=1)
    L = np.maximum(P - floor, 0.0)
    idx = np.searchsorted(f, grid)
    return np.array([L[max(i - 2, 0) : i + 3].max() for i in idx])


def _shift_oct(a: np.ndarray, b: np.ndarray, step: float) -> float:
    """The log-frequency shift (octaves) that best lays line pattern `a` onto `b`."""
    best, arg = -np.inf, 0.0
    for s in range(-int(1.5 / step), int(1.5 / step) + 1):
        u, v = (a[: len(a) - s], b[s:]) if s >= 0 else (a[-s:], b[: len(b) + s])
        c = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))
        if c > best:
            best, arg = c, s * step
    return arg


def test_rpm_sets_the_pitch():
    # every rotation-locked line (harmonics and the non-integer blade / gear lines) moves with
    # rpm: the line pattern at rpm 1.4 is the one at 0.7 one octave up (an ACF period is not
    # defined once a non-integer whine order is present)
    name = "fan" if "fan" in NAMES else NAMES[0]
    p = fits.PRESETS[name]
    step = 1 / 96
    grid = 2.0 ** np.arange(np.log2(max(10.0, 0.5 * p["f0"])), np.log2(min(4000.0, 40 * p["f0"])), step)
    L = []
    for r in (0.7, 1.0, 1.4):
        y = rotary.render(name, SR * 2, SR, np.random.default_rng(1), rpm=r, ramp="steady", vary=0.0)
        tc, rr = rotary.speed_track(name, SR * 2, SR, np.random.default_rng(1), rpm=r, ramp="steady")
        assert np.allclose(rr, r)
        L.append(_lines(y[SR // 2 :, 0], SR, grid))
    s01, s12, s02 = _shift_oct(L[0], L[1], step), _shift_oct(L[1], L[2], step), _shift_oct(L[0], L[2], step)
    assert s01 > 0 and s12 > 0
    assert abs(s02 - 1.0) < 0.1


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


# -- the firing source (pulse train) ------------------------------------------------------


def test_pulse_template_adds_up_to_the_periodic_waveform():
    """Laid out every cycle at typical speed, the pulses rebuild the harmonic waveform."""
    f, sr = 50.0, SR
    amp = 1.0 / np.arange(1, 41)
    ph = np.random.default_rng(1).uniform(-np.pi, np.pi, 40)
    lo, hi, u0 = rotary.pulse_template(amp, ph, f, sr)
    tmpl = lo + hi
    n = int(sr * 0.5)
    y = np.zeros(n + 2 * len(tmpl))
    P0 = sr / f
    for c in range(-2, int(n / P0) + 3):
        s = int(round((c + u0) * P0)) + len(tmpl)
        if 0 <= s < len(y) - len(tmpl):
            y[s : s + len(tmpl)] += tmpl
    y = y[len(tmpl) : len(tmpl) + n]
    t = np.arange(n) / sr
    ref = (amp[None, :] * np.cos(2 * np.pi * np.outer(t * f, np.arange(1, 41)) + ph[None, :])).sum(axis=1)
    mid = slice(n // 4, 3 * n // 4)
    assert np.sqrt(np.mean((y[mid] - ref[mid]) ** 2)) < 0.02 * np.sqrt(np.mean(ref[mid] ** 2))


PULSED = [nm for nm in NAMES if fits.PRESETS[nm].get("pulse")]


@pytest.mark.skipif(not PULSED, reason="no fitted pulse preset")
@pytest.mark.parametrize("name", PULSED)
def test_pulse_presets_render_clean(name):
    p = fits.PRESETS[name]["pulse"]
    assert int(p["n"]) >= 1 and len(p["lvl"]) == int(p["n"]) and np.asarray(p["nenv"]).shape == (4, 32)
    a = rotary.render(name, SR * 2, SR, np.random.default_rng(3), ramp="steady")
    b = rotary.render(name, SR * 2, SR, np.random.default_rng(3), ramp="steady")
    assert np.array_equal(a, b) and np.all(np.isfinite(a)) and np.abs(a).max() < 1.0
    rms = np.sqrt(np.mean(a[SR // 2 :] ** 2))
    assert 0.03 < rms < 0.3  # around the 0.1 reference


def test_pitch_tracker_on_missing_fundamental():
    pitch = pytest.importorskip("orb.fit.pitch")
    rng = np.random.default_rng(0)
    for kind in ("strong", "missing_f1", "odd_only", "pulses"):
        x, f = pitch.synthetic(kind, 60.0, SR, 2.0, rng)
        c = np.arange(4096, len(x) - 4096, 2048)
        tr, _ = pitch.track(x, SR, 15.0, 400.0, c)
        v = np.isfinite(tr)
        assert v.mean() > 0.8
        assert np.mean(np.abs(np.log2(tr[v] / f[c[v]])) < 0.2) > 0.95


def test_grain_mask_passes_unity_and_wavers_bands():
    n = 3 * SR
    x = np.random.default_rng(3).standard_normal(n)
    tc = np.arange(int(np.ceil(n / SR * rotary.CR)) + 2) / rotary.CR
    m = rotary._grain_mask(np.random.default_rng(0), n, SR, tc, 1e-12)
    assert np.allclose(rotary._apply_mask(x, np.ones_like(m)), x, atol=1e-9)
    m = rotary._grain_mask(np.random.default_rng(0), n, SR, tc, 12.0)
    d = 20 * np.log10(m)
    assert 2.0 < float(np.std(d[:, 5])) < 5.0  # a low bin wavers by about sqrt(12) dB
    k = int(np.searchsorted(np.fft.rfftfreq(rotary.GRAIN_NF, 1 / SR), rotary.GRAIN_TOP * 2 ** 0.5))
    assert k >= m.shape[1]  # the mask stops above GRAIN_TOP: higher bins pass


def test_grain_only_where_the_preset_has_it():
    name = NAMES[0]
    p = dict(rotary.PRESETS[name])
    p.pop("grain", None)
    a = rotary.render(p, SR, SR, np.random.default_rng(5), ramp="steady")
    b = rotary.render(dict(p), SR, SR, np.random.default_rng(5), ramp="steady")
    assert np.array_equal(a, b)
    p["grain"] = 10.0
    c = rotary.render(p, SR, SR, np.random.default_rng(5), ramp="steady")
    assert np.all(np.isfinite(c)) and not np.array_equal(a, c)


def _band_share(x: np.ndarray, f: float) -> float:
    """dB of the power within +-8 % of f over the power of the whole spectrum."""
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    fr = np.fft.rfftfreq(len(x), 1 / SR)
    s = (fr > f / 1.08) & (fr < f * 1.08)
    return float(10 * np.log10(X[s].sum() / X.sum()))


def test_blade_pass_is_its_own_order():
    # "blades": [B, dB] takes the comb's harmonic B out and renders it as its own line at the
    # level of the first harmonics plus dB: up with a positive excess, gone with a large negative one
    name = next(nm for nm in NAMES if not rotary.PRESETS[nm].get("pulse"))
    p = dict(rotary.PRESETS[name])
    p.pop("blades", None)
    f = 3 * float(p["f0"])
    render = lambda q: rotary.render(q, 2 * SR, SR, np.random.default_rng(3), ramp="steady", vary=0.0).mean(axis=1)
    base = _band_share(render(p), f)
    up = _band_share(render(dict(p, blades=[3, 15.0])), f)
    down = _band_share(render(dict(p, blades=[3, -60.0])), f)
    assert up > base + 3.0
    assert down < base
    assert np.array_equal(render(p), render(dict(p)))  # no "blades": the comb as it was
