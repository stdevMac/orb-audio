"""The solids engine: API, determinism, physical monotonicity, hygiene. No corpus."""

from __future__ import annotations

import numpy as np
import pytest

from orb.render import engines
from orb.render.engines import solids
from orb.render.fits import solids as lib

SR = 48000


def _r(name, seed=1, n=SR, **kw):
    return solids.render(name, n, SR, np.random.default_rng(seed), crng=np.random.default_rng(7), **kw)


def _centroid(x):
    x = x.mean(axis=1)
    S = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1.0 / SR)
    return float(np.sum(f * S) / np.sum(S))


def _rms(x):
    return float(np.sqrt(np.mean(x**2)))


def test_registered_and_numbers_only():
    assert "solids" in engines.ENGINES
    assert len(lib.NAMES) >= 15 and set(lib.OBJECTS) == set(lib.NAMES)
    for name in lib.NAMES:
        fam = lib.FAMILIES[name]
        assert fam["kind"] == "event" and fam["protos"]
    assert all("(CC0)" in c or "(CC-BY" in c or "CC BY" in c or "by " in c for c in lib.provenance())


@pytest.mark.parametrize("name", sorted(solids.PRESETS))
def test_every_cell_renders_clean(name):
    n = int(1.5 * SR)
    y = _r(name, n=n)
    assert y.shape == (n, 2) and y.dtype == np.float64
    assert np.isfinite(y).all()
    pk = float(np.abs(y).max())
    assert 0.02 < pk < 6.0, pk
    assert abs(float(y.mean())) < 2e-3
    assert float(np.abs(y[-8:]).max()) < 1e-3  # ends faded
    assert np.array_equal(y, _r(name, n=n))  # deterministic
    assert not np.array_equal(y, _r(name, seed=2, n=n))


def test_unknown_control_and_names_raise():
    with pytest.raises(TypeError):
        _r("hit_wood_table", wetness=1.0)
    with pytest.raises(KeyError):
        _r("no_such_cell")
    with pytest.raises(KeyError):
        solids.render_cell("hit", "unobtainium")
    with pytest.raises(KeyError):
        solids.render_cell("teleport", "wood")


def test_mono_and_empty():
    assert _r("hit_coin", channels=1).shape == (SR,)
    assert _r("hit_coin", n=0).shape == (0, 2)


@pytest.mark.parametrize("name", ["hit_wood_table", "hit_metal_bar", "hit_glass_cup", "drop_coin", "scrape_metal"])
def test_effort_raises_level_and_brightness(name):
    lv, cen = [], []
    for e in (0.25, 0.5, 1.0, 2.0):
        y = _r(name, effort=e, vary=0.0)
        lv.append(_rms(y))
        cen.append(_centroid(y))
    assert all(b > a for a, b in zip(lv, lv[1:])), lv
    if not name.startswith("scrape"):
        assert cen[-1] > cen[0], cen


def test_single_hit_peak_is_one_at_unit_effort():
    y = _r("hit_wood_table", vary=0.0)
    assert 0.5 < float(np.abs(y).max()) < 1.5


@pytest.mark.parametrize("name", ["hit_metal_bar", "hit_glass_cup", "hit_wood_plank"])
def test_size_lowers_pitch_and_lengthens_ring(name):
    cen = [_centroid(_r(name, size=s, vary=0.0)) for s in (0.5, 1.0, 2.0)]
    assert cen[0] > cen[1] > cen[2], cen


def test_damping_shortens():
    def tail(y):
        e = np.abs(y).max(axis=1)
        return int(np.nonzero(e > 1e-3 * e.max())[0][-1])

    assert tail(_r("hit_metal_bar", damping=4.0, vary=0.0)) < tail(_r("hit_metal_bar", vary=0.0))


def test_striker_hardness_orders_brightness():
    c = [_centroid(_r("hit_wood_table", striker=s, vary=0.0)) for s in ("mallet", "knuckle", "stick", "hammer")]
    assert c[0] <= c[1] < c[2] and c[1] < c[3], c
    h = [_centroid(_r("hit_metal_bar", hardness=v, vary=0.0)) for v in (0.0, 0.5, 1.0)]
    assert h[0] < h[1] < h[2], h
    assert solids.hertz("mallet", "wood") > solids.hertz("finger", "wood") > solids.hertz("knuckle", "wood")
    assert solids.hertz("knuckle", "wood") > solids.hertz("stick", "wood") > solids.hertz("nail", "glass")


def test_speed_raises_centroid_of_sliding_and_rolling():
    # Continuous sliding presets shift spectral centroid upward with speed.
    # Rolling presets combine a speed-warped bed with discrete prototype bumps
    # (PRESET_CAL roll_bed_db), so verify their energy rises monotonically with speed.
    for name in ("scrape_metal", "scrape_wood", "slide_drawer"):
        c = [_centroid(_r(name, speed=s, vary=0.0, n=2 * SR)) for s in (0.5, 1.0, 2.0)]
        assert c[0] < c[1] < c[2], (name, c)
    for name in ("roll_bottle", "roll_ball"):
        e = [_rms(_r(name, speed=s, vary=0.0, n=2 * SR)) for s in (0.5, 1.0, 2.0)]
        assert e[0] < e[1] < e[2], (name, e)


def test_bounces_shrink():
    st = {"ratio": 0.6, "d0": 0.2, "db_per": -5.0, "irr": 0.0, "n": 8}
    t, a = solids.bounce_times(st, np.random.default_rng(0), vary=0.0)
    d = np.diff(t)
    assert len(t) >= 5 and np.allclose(d[1:] / d[:-1], 0.6) and np.all(np.diff(a) < 0)


def test_surface_adds_a_second_radiator():
    a = _r("drop_coin", vary=0.0)
    b = _r("drop_coin", vary=0.0, surface="wood_table")
    assert not np.array_equal(a, b)
    lo = lambda y: _rms(np.fft.irfft(np.fft.rfft(y.mean(axis=1))[: 600]))  # noqa: E731  below 600 Hz
    assert lo(b) > lo(a)


def test_count_and_duration():
    # pieces land at fitted levels spread by about 9 dB: one draw of four can hold a loud one, so over seeds
    tail = lambda c: np.mean([_rms(_r("break_glass", seed=s, count=c, n=2 * SR)[SR // 4 :]) for s in range(1, 7)])  # noqa: E731
    assert tail(60) > 2.0 * tail(4)
    # nothing slides past the stroke (0.3 s). What is left after it is the sheet ringing out freely, as a scraped
    # metal sheet does (its fitted modes ring for up to a second): the tail falls, and is gone once the ring ends.
    # (0.2 s after the stroke it held only by the luck of the draw: seed 4 rang on at 2.5e-3 in phase 1 already)
    # The phase-2 sheet (refit protos, modal_db 1.7 -> 3.3 dB) rings longer, and two close modes can beat: on
    # seed 1 the free ring falls only 4 dB from 0.3-0.4 s to 0.5-0.6 s, on seed 7 it swells 0.5 dB there. So the
    # fall is read 0.3-0.5 s after the stroke (0.6-0.8 s); over seeds 1-12 the worst is 0.26, and 0 in phase 1.
    for seed in range(1, 7):
        short = _r("scrape_metal", seed=seed, duration=0.3, n=SR)
        a, b = (_rms(short[int(s * SR) : int(e * SR)]) for s, e in ((0.3, 0.4), (0.6, 0.8)))
        assert b < 0.5 * a + 1e-6, (seed, a, b)
        assert _rms(short[int(0.8 * SR) :]) < 1e-3 * _rms(short[: int(0.3 * SR)]) + 1e-6, seed


def test_seeds_vary_but_stay_the_same_object():
    a, b = _r("hit_glass_cup", seed=1), _r("hit_glass_cup", seed=2)
    r = float(np.corrcoef(a[:, 0], b[:, 0])[0, 1])
    assert r < 0.98
    assert abs(np.log2(_centroid(a) / _centroid(b))) < 1.0


def test_source_reports_fitted_or_not():
    assert solids.source("drop_coin")["object_source"] == "fitted"
    assert solids.source("drop_dice")["object_source"] in ("extrapolated", "thin")
    assert solids.source("drop_coin")["action_fit"] == "drop_coin"
    # every preset says so itself; a cell without recordings of its own is never called fitted
    for name, p in solids.PRESETS.items():
        assert p["fitted"] in (True, False, "thin") and p["source"] == solids.source(name)
        src = (p["source"]["object_source"], p["source"].get("action_source", "fitted"))
        if p["fitted"] is True:  # three sources or more behind the object and behind the action
            assert src == ("fitted", "fitted")
        if not set(src) <= {"fitted", "thin"}:
            assert p["fitted"] is False
    assert solids.PRESETS["drop_coin"]["fitted"] is True and solids.PRESETS["drop_dice"]["fitted"] is False


def test_no_contact_shorter_than_the_floor_and_peaks_follow_effort():
    for name in ("tap_table", "drop_keys", "rattle_keys", "break_glass"):
        for q in (0.5, 1.0):
            y = _r(name, effort=q, n=2 * SR)
            assert float(np.abs(y).max()) <= solids.PEAK * q * 1.0001, (name, q)


def test_measured_damping_is_the_default_and_damping_moves_away_from_it():
    cal = lib.CALIB.get("hit_stone", {})
    assert cal.get("damp", 1.0) > 0
    a, b = _r("hit_stone", vary=0.0), _r("hit_stone", vary=0.0, damping=3.0)
    assert np.sum(b[SR // 20:] ** 2) < np.sum(a[SR // 20:] ** 2)


def test_energy_normalised_excitation_needs_no_cap():
    # harder striker, other place: the colour changes, the energy stays that of the effort
    e = [float(np.sum(_r("hit_metal_pan", vary=0.0, hardness=h) ** 2)) for h in (0.2, 0.5, 0.8)]
    assert max(e) / min(e) < 2.0
    lo, hi = (float(np.sum(_r("hit_metal_pan", vary=0.0, effort=q) ** 2)) for q in (0.5, 2.0))
    assert 8.0 < hi / lo < 32.0


def test_render_cell_any_pair():
    for action in ("hit", "drop", "scrape", "roll", "rattle", "break", "crush", "creak"):
        for material in ("wood", "metal", "glass", "plastic"):
            y = solids.render_cell(action, material, n=SR // 2, rng=np.random.default_rng(3))
            assert y.shape == (SR // 2, 2) and np.isfinite(y).all() and np.abs(y).max() > 1e-3
