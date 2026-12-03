"""The bed under the bursts of a texture (fire): the full-band measure, the two
knobs, and the search moving a prototype towards a recording's levels."""
import numpy as np

from orb.fit import library, texture
from orb.render import fits

SR = 48000


def _proto():
    return dict(fits.PRESETS["fire_crackle"]["protos"][0])


def test_bed_burst_of_steady_noise_and_of_bursts():
    rng = np.random.default_rng(0)
    steady = rng.standard_normal(4 * SR)
    b, u = texture.bed_burst(steady, SR)
    assert -1.5 < b < 0.0 and u < 3.0  # 5 ms frames of white noise hardly move
    bursty = steady * np.where(rng.random(4 * SR // 240).repeat(240) < 0.05, 10.0, 0.3)[: 4 * SR]
    b2, u2 = texture.bed_burst(bursty, SR)
    assert b2 < b - 6.0 and u2 > u + 15.0


def test_the_knobs_lower_the_bed_and_raise_the_bursts():
    p = _proto()
    n = 6 * SR
    b0, u0 = texture.bed_burst(texture._render(p, n, SR, 0), SR)
    b1, u1 = texture.bed_burst(texture._render(texture.with_bed_burst(p, 1.0, 1.8), n, SR, 0), SR)
    assert b1 < b0 - 1.0 and u1 > u0 + 1.0
    same = texture.with_bed_burst(p, 0.0, 1.0)
    assert same["q"] is p["q"] and same["cf"] is p["cf"]  # (no change at all at the neutral point)


def test_the_search_moves_towards_the_recording_and_keeps_the_rest():
    p = _proto()
    goal = texture._render(texture.with_bed_burst(p, 1.0, 1.6), 6 * SR, SR, 7)  # a "recording" it can reach
    out, rep = texture.match_bed_burst(p, goal, SR, n_s=6.0, seeds=(0,), shares=(0.0, 1.0), depths=(1.0, 1.6))
    assert rep["after"]["err"] < rep["before"]["err"] - texture.BB_GAIN
    assert (rep["share"], rep["depth"]) != (0.0, 1.0)
    assert np.allclose(out["lv"], p["lv"]) and 0.0 < out["rms"] <= texture.REF_RMS


def test_only_fire_has_the_option():
    assert [n for n, f in library.FAMILIES.items() if f.get("bedburst")] == ["fire_crackle"]
