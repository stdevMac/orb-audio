"""The data package's place-reader fixes (2026-11-27), checked against the rules package's
reader (`read_space(text, rules=V2_RULES)`): a material is not a forest, a purpose is not a
place, and the place words of LABELLING section 15 rule 6 are read. Every prompt is invented.

The fixes now live with the rules package: a case V2_RULES reads otherwise is kept here as
an expected failure with the reason, for the rules agent to decide."""

from __future__ import annotations

import pytest

from orb.spacewords import LEGACY_RULES, V2_RULES, read_space


def v2(text):
    return read_space(text, rules=V2_RULES)[1]


_WOOD = ("V2_RULES reads 'wood <noun>' as a forest unless the noun is in its C7 thing guard; "
         "{} is not in the guard (data package: wood is a material here, no place)")
_PURPOSE = ("V2_RULES reads '<place> <noun>' as the place unless the noun is in its C7 thing guard; "
            "'{}' is a purpose, not in the guard (data package: no place)")
XFAIL = {  # text -> why V2_RULES reads it otherwise (2026-11-28, for the rules agent)
    "a marble rolling on a wood floor": _WOOD.format("'floor'"),
    "footsteps on a wood deck": _WOOD.format("'deck'"),
    "a coin spinning on a wood surface": _WOOD.format("'surface'"),
    "a door slam in my theatre play": _PURPOSE.format("play"),
    "a gong in my theatre play": _PURPOSE.format("play"),
    "a bell in our church scene": _PURPOSE.format("scene"),
    "a swoosh in my room animation": _PURPOSE.format("animation"),
}


def _cases(pairs):
    return [pytest.param(*p, marks=pytest.mark.xfail(reason=XFAIL[p[0]], strict=True)) if p[0] in XFAIL
            else pytest.param(*p) for p in pairs]


WOOD_MATERIAL = ["a marble rolling on a wood floor", "a cup set down on the wood table", "footsteps on a wood deck",
                 "a coin spinning on a wood surface"]
WOOD_PLACE = [("an owl hoots in the wood", "forest"), ("twigs snap in a dark wood", "forest"),
              ("birds in the woods", "forest")]
PURPOSE = ["a door slam in my theatre play", "a gong in my theatre play", "a bell in our church scene",
           "a click in the office game", "a swoosh in my room animation"]
PLACES = [("an applause in the theatre", "hall"), ("a hammer in the garage", "hall"), ("a tool drops in my garage", "hall"),
          ("footsteps in the church", "cathedral"), ("a whisper in a chapel", "cathedral"),
          ("typing in the office", "living_room"), ("water in the shower", "bathroom"), ("a dog in the park", "field")]


@pytest.mark.parametrize("text", _cases([(t,) for t in WOOD_MATERIAL]))
def test_wood_as_a_material_is_not_a_forest(text):
    assert v2(text).space != "forest"


@pytest.mark.parametrize("text,space", _cases(WOOD_PLACE))
def test_a_wood_is_still_a_forest(text, space):
    assert v2(text).space == space


@pytest.mark.parametrize("text", _cases([(t,) for t in PURPOSE]))
def test_a_purpose_is_not_a_place(text):
    assert not v2(text), v2(text).space


@pytest.mark.parametrize("text,space", _cases(PLACES))
def test_place_words(text, space):
    assert v2(text).space == space


def test_church_bell_is_not_a_place():
    assert not v2("a church bell rings twice")


def test_legacy_reading_is_the_old_one():
    # the legacy template generator keeps the old reading (the v10 digest)
    assert read_space("a marble rolling on a wood floor", rules=LEGACY_RULES)[1].space == "forest"
    assert read_space("a door slam in my theatre play", rules=LEGACY_RULES)[1].space == "hall"
    assert not read_space("a hammer in the garage", rules=LEGACY_RULES)[1]
    assert read_space("a hammer in the garage")[1] == read_space("a hammer in the garage", rules=LEGACY_RULES)[1]
