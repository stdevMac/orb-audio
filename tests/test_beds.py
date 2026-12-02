"""The v2 beds (P12, `orb.render.beds`): every recipe renders, is deterministic, loops, sits at the
old beds' level, uses only its listed sources, and changes its content with the bed level."""

from __future__ import annotations

import re

import numpy as np
import pytest

from orb.render import beds
from orb.render.resolve import ENGINE, STAND_IN, render_resolved_bed, resolve_bed, table
from orb.score import Texture

SR = 48000
NAMES = list(beds.RECIPES)
LEVELS = (None, "vlow", "low", "high", "vhigh")
DUR = 4.0
VOCAL_WORDS = ("voice", "speech", "talk", "crowd", "babble", "murmur", "laugh", "cough", "sing", "chatter",
               "applause", "cheer", "scream", "baby", "child")
ANIMAL_WORDS = ("bird", "gull", "dog", "cat", "insect", "cricket", "frog", "owl", "bat", "horse", "hooves",
                "bee", "fly", "cow", "rooster")


def _rms(x) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=float) ** 2)))


def test_the_18_beds():
    assert len(NAMES) == 18
    assert set(NAMES) == set(beds.SOURCES)


@pytest.mark.parametrize("name", NAMES)
def test_sources_are_allowed(name):
    src = beds.SOURCES[name]
    for s in src:
        kind, _, what = s.partition(":")
        assert kind in ("noise", "hum", "tick", "role", "engine"), s
        if kind == "role":
            assert what in beds.ALLOWED_ROLES and what not in beds.FORBIDDEN_ROLES, s
        if kind == "engine":
            assert what in beds.ALLOWED_ENGINES, s
        words = set(re.split(r"[^a-z]+", s.lower()))
        assert not any(w in words or w + "s" in words for w in VOCAL_WORDS + ANIMAL_WORDS), s
    assert not beds.ALLOWED_ROLES & beds.FORBIDDEN_ROLES


@pytest.mark.parametrize("name", NAMES)
def test_renders_deterministic_level_and_sources(name):
    n = int(DUR * SR)
    for lv in LEVELS:
        b = beds.build(name, n, SR, seed=3, level=lv)
        y = b.out
        assert y.shape == (n, 2) and np.isfinite(y).all()
        assert set(b.used) <= beds.SOURCES[name], (lv, sorted(set(b.used) - beds.SOURCES[name]))
        assert abs(20 * np.log10(_rms(y) / beds.BED_RMS)) < 0.5, lv
        assert np.max(np.abs(y)) <= beds.CEIL
        if lv in (None, "low", "high"):  # BRIEF-exit: the guard does not engage at default and +-1 step
            assert np.max(np.abs(y)) <= beds.KNEE, lv
        assert abs(float(y.mean())) < 1e-3
    a = beds.render(name, n, SR, seed=3)
    assert np.array_equal(a, beds.render(name, n, SR, seed=3))
    assert not np.array_equal(a, beds.render(name, n, SR, seed=4))


@pytest.mark.parametrize("name", NAMES)
def test_level_changes_the_content(name):
    """A bed level is more (or less) of the place, not only a gain: at the same output level (0.08 RMS)
    the vlow and vhigh beds are different sounds (layer mix, event density), not one scaled copy."""
    n = int(12.0 * SR)
    lo = beds.build(name, n, SR, seed=0, level="vlow").out
    hi = beds.build(name, n, SR, seed=0, level="vhigh").out
    a, b = lo / _rms(lo), hi / _rms(hi)
    assert _rms(a - b) > 0.05


@pytest.mark.parametrize("name", NAMES)
def test_loops(name):
    """Loop mode: continuous across the join, and no event placed on the seam."""
    n = int(12.0 * SR)
    b = beds.build(name, n, SR, seed=0, loop=True)
    x = b.out
    d = float(np.abs(np.diff(x, axis=0)).mean())
    assert np.max(np.abs(x[0] - x[-1])) < 8 * d
    g = int(beds.SEAM_GUARD * SR)
    assert not np.any(b.ev[:g]) and not np.any(b.ev[-g:])
    assert np.array_equal(x, beds.render(name, n, SR, seed=0, loop=True))


@pytest.mark.parametrize("name", NAMES)
def test_resolver_renders_the_bed(name):
    res = resolve_bed(name)
    row = table()[f"bed:{name}"]
    assert row.stand_in
    if row.status == "active":
        assert res.via == ENGINE and res.sound == beds.recipe_ref(name)
    else:
        assert res.via == STAND_IN and res.sound == row.stand_in
    y = render_resolved_bed(Texture(t=0.0, dur=2.0, character=name, gain_db=-30.0), SR, seed=1)
    assert y.shape == (2 * SR, 2) and np.isfinite(y).all() and np.any(y)
    y2 = render_resolved_bed(Texture(t=0.0, dur=2.0, character=name, gain_db=-30.0), SR, seed=1)
    assert np.array_equal(y, y2)
