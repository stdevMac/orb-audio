"""The fitted material table and the modal toolkit (orb.render.modal)."""

import numpy as np
import pytest

from orb.render import modal
from orb.render.modal_fits import FITS, PROVENANCE

SR = 48000


def test_table_is_numbers_with_provenance():
    assert {"wood", "glass", "metal"} <= set(FITS)
    for name, fit in FITS.items():
        law = fit["decay_law"]
        assert 0.001 < law["t60_at_1k"] < 30.0, name
        assert -1.0 < law["exponent"] < 2.0, name
        assert fit["n_hits"] >= 5 and fit["sources"], name
        for p in fit["protos"]:
            assert len(p["ratio"]) == len(p["t60_rel"]) == len(p["gain"]) >= 4
            assert p["ratio"][0] == pytest.approx(1.0)
    # every prototype is credited, and only open licences are used for them
    n_protos = sum(len(f["protos"]) for f in FITS.values())
    assert len(PROVENANCE) == n_protos
    assert all(("CC0" in p or "CC-BY-3.0" in p or "CC-BY-4.0" in p) and "NC" not in p for p in PROVENANCE)


def test_wood_dies_faster_than_glass_and_metal():
    for f in (500.0, 2000.0):
        w = float(modal.decay_law("wood", f))
        assert w < float(modal.decay_law("glass", f))
        assert w < float(modal.decay_law("metal", f))


@pytest.mark.parametrize("name", sorted(FITS))
def test_modes_are_sane(name):
    rng = np.random.default_rng(0)
    for _ in range(5):
        f, t, g = modal.modes(name, 300.0, rng, count=8)
        assert 1 <= len(f) <= 8
        assert f.min() == pytest.approx(300.0, rel=0.02)
        assert np.all(t > 0) and np.all(g >= 0)


def test_declank_caps_and_pulls_down_a_lone_mode():
    f = np.array([200.0, 210.0, 900.0, 3000.0])
    t = np.array([0.1, 0.1, 2.0, 0.05])
    g = np.array([1.0, 1.0, 1.0, 0.5])
    f2, t2, g2 = modal.declank(f, t, g, cap=0.25, lone_db=12.0)
    assert t2.max() <= 0.25
    e = g2**2 * t2
    assert e[2] <= 10 ** 1.2 * e[[0, 1, 3]].max() * 1.0001


def test_strike_starts_on_the_event():
    rng = np.random.default_rng(1)
    for name in sorted(FITS):
        for tonal in (True, False):
            at = 480
            x = modal.strike(SR, SR, at, name, 400.0, np.random.default_rng(2), rng, tonal=tonal)
            assert np.all(np.isfinite(x))
            assert np.abs(x[: at - 64]).max() < 1e-4 * np.abs(x).max()
            assert np.abs(x[at : at + int(0.003 * SR)]).max() > 0.1 * np.abs(x).max()


def test_hardness_brightens():
    def centroid(h):
        x = modal.strike(SR // 2, SR, 0, "wood", 200.0, np.random.default_rng(3), np.random.default_rng(4),
                         hardness=h, contact_db=-80.0)
        s = np.abs(np.fft.rfft(x)) ** 2
        fr = np.fft.rfftfreq(len(x), 1 / SR)
        return float((fr * s).sum() / s.sum())

    assert centroid(0.9) > centroid(0.1)
