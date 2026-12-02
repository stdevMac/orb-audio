"""Fixes to the place reader (2026-11-27): a material is not a forest, a purpose is not a place,
and the place words of LABELLING section 15 rule 6 are read. Every prompt is invented."""

from __future__ import annotations

import pytest

from orb.spacewords import read_space


@pytest.mark.parametrize("text", [
    "a marble rolling on a wood floor", "a cup set down on the wood table", "footsteps on a wood deck",
    "a coin spinning on a wood surface",
])
def test_wood_as_a_material_is_not_a_forest(text):
    assert read_space(text)[1].space != "forest"


@pytest.mark.parametrize("text,space", [
    ("an owl hoots in the wood", "forest"), ("twigs snap in a dark wood", "forest"), ("birds in the woods", "forest"),
])
def test_a_wood_is_still_a_forest(text, space):
    assert read_space(text)[1].space == space


@pytest.mark.parametrize("text", [
    "a door slam in my theatre play", "a gong in my theatre play", "a bell in our church scene",
    "a click in the office game", "a swoosh in my room animation",
])
def test_a_purpose_is_not_a_place(text):
    assert not read_space(text)[1], read_space(text)[1].space


@pytest.mark.parametrize("text,space", [
    ("an applause in the theatre", "hall"), ("a hammer in the garage", "hall"), ("a tool drops in my garage", "hall"),
    ("footsteps in the church", "cathedral"), ("a whisper in a chapel", "cathedral"), ("typing in the office", "living_room"),
    ("water in the shower", "bathroom"), ("a dog in the park", "field"),
])
def test_place_words(text, space):
    assert read_space(text)[1].space == space


def test_church_bell_is_not_a_place():
    assert not read_space("a church bell rings twice")[1]


def test_legacy_reading_is_the_old_one():
    # the legacy template generator keeps the old reading (the v10 digest)
    assert read_space("a marble rolling on a wood floor", legacy=True)[1].space == "forest"
    assert read_space("a door slam in my theatre play", legacy=True)[1].space == "hall"
    assert not read_space("a hammer in the garage", legacy=True)[1]
    from orb.spacewords import _COMPILED, _COMPILED_LEGACY
    changed = [a[0] for a, b in zip(_COMPILED, _COMPILED_LEGACY) if a[1].pattern != b[1].pattern]
    assert changed == ["cathedral", "hall", "living_room", "forest"]
