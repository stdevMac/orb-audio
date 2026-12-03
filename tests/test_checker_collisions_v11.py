"""Tranche-2 checker word collisions: each v11 mask or own-sound licence, and the rejects that stay.

Written on the stage repo; first run is on the box (see the commit message).
"""

from __future__ import annotations

import pytest

from orb import natural_prompts as nat
from orb import natural_v11 as nv
from orb.freetext import Intent, Item
from orb.grammar import NO_BED
from orb.semantics import ACT_ROLE


def _intent(items, texture=NO_BED, bed_mode="none", **words):
    return Intent([[x] for x in items], texture, "neutral", None,
                  {"v11": True, "bed_mode": bed_mode, "classes": ["act"], "style": "plain", **words})


def _foreign(text, *items, **kw):
    return nv.check_foreign_v11(text, _intent(list(items), **kw))


# -- 1 to 11: own-sound licences and masks: the foreign-sound check now passes ------------------------

@pytest.mark.parametrize("role,text", [
    ("kettle_whistle", "a kettle on the stove starts to whistle"),
    ("wind_whistle", "wind whistles through a gap in the window"),
])
def test_whistle_is_the_rows_own(role, text):
    assert _foreign(text, Item(role)) is None


def test_a_blown_whistle_still_names_whistle_blow():
    assert _foreign("a kettle whistling while the referee's whistle blows", Item("kettle_whistle")) is not None


@pytest.mark.parametrize("role,text", [
    ("hiss", "a slow gas leak hissing from a pipe"),
    ("steam", "steam leaking out of a valve"),
])
def test_leak_with_hiss_or_steam(role, text):
    assert _foreign(text, Item(role)) is None


def test_a_dripping_leak_still_names_the_tap():
    assert _foreign("a leaking tap dripping", Item("hiss")) is not None


def test_rain_that_drums_on_something_is_not_music():
    i = _intent([Item("rain_on_roof", on="metal")])
    assert nv.check_unknowns_v11("rain drums on a tin roof", i) is None
    assert nat.check_unknowns("rain drums on a tin roof", i)  # tranche 1 is untouched
    assert nv.check_unknowns_v11("rain on a tin roof while drums play", i).startswith("mentions music")


def test_bubbles_popping_is_the_rows_own():
    assert _foreign("bubbles rising, a bubble pops at the top", Item("bubbles")) is None


def test_gurgling_water_with_a_water_role():
    assert _foreign("a thin trickle of water gurgling softly", Item("trickle")) is None
    # no water sound in the row: gurgling still names the drain
    assert _foreign("a door slams while something gurgles", Item("door_slam")).startswith("names drain")


def test_book_with_an_act_on_a_book():
    assert _foreign("a hardback notebook slides across a table, pages and all",
                    Item(ACT_ROLE, action="slide", obj="book")) is None


def test_placed_with_act_place():
    assert _foreign("a glass bottle placed on a wooden table", Item(ACT_ROLE, action="place", obj="bottle")) is None


def test_stirring():
    assert _foreign("someone stirring a cup, stirrings round and round", Item(ACT_ROLE, action="stir", obj="cup")) is None
    assert _foreign("a gust of wind stirring the air", Item("wind_gust")) is None


def test_cuts_out_and_slicing_air():
    assert _foreign("a motor hums and then cuts out abruptly", Item("motor_hum")) is None
    assert _foreign("something fast slicing through the air", Item("whoosh")) is None
    # a cut-out shape is still a cut
    assert _foreign("then it cuts out a paper star", Item("whoosh")).startswith("names scissors_cut")


def test_water_dribbling():
    assert _foreign("water dribbling slowly", Item("trickle")) is None


def test_chest_of_drawers_and_in_your_chest():
    assert _foreign("a drawer of a chest of drawers slides shut", Item(ACT_ROLE, action="slide", obj="drawer")) is None
    assert _foreign("a deep hum you feel in your chest", Item("motor_hum")) is None


# -- 12 to 14: words that are not sounds at all ---------------------------------------------------------

@pytest.mark.parametrize("text", [
    "a hair dryer, the same type as mine",
    "a hair dryer, the type with two speeds",
])
def test_type_is_a_kind(text):
    assert _foreign(text, Item("hair_dryer")) is None


def test_splash_screen():
    assert _foreign("a soft hair dryer for an app's splash screen", Item("hair_dryer")) is None


def test_sentence_initial_can_in_a_question():
    assert _foreign("Can the hair dryer run for a while?", Item("hair_dryer")) is None
    # a can that is opened is still a can
    assert _foreign("A hair dryer runs. Can opens slowly.", Item("hair_dryer")).startswith("names can_opening")


# -- 15: "kitchen" inside the row's own sound name -------------------------------------------------------

def test_kitchen_in_the_blender_name_is_not_a_place():
    i = _intent([Item("blender")])
    assert nv.check_space_v11("a kitchen blender whirring", i) is None
    assert nv.check_foreign_v11("a kitchen blender whirring", i) is None
    # the place is still read when it is said as a place
    assert nv.check_space_v11("in the kitchen, a blender whirring", i).startswith("place read as")


# -- 16: a force flag fired by the row's own gloss ---------------------------------------------------------

def test_force_flag_ignores_the_rows_own_gloss():
    assert nv.flags_v11("a door slamming shut", _intent([Item("door_slam")])) == []
    assert nv.flags_v11("a door slams hard", _intent([Item("door_slam")])) == ["force word"]
    assert nv.flags_v11("a bottle slammed down", _intent([Item(ACT_ROLE, action="drop", obj="bottle")])) == ["force word"]


# -- 17: 0007-001, asked-for unknowns matched by label and kind ---------------------------------------------

def test_unknowns_matched_by_label_and_kind():
    ask = [{"text": "a crowd chatting", "label": "crowd voices", "kind": "voice"}]
    i = _intent([Item("door_slam")], unsupported=ask)
    assert nv.check_unknowns_v11("a door slams over crowd chatter", i) is None
    # a second voice the row did not ask for still rejects
    assert nv.check_unknowns_v11("a door slams over crowd chatter and someone laughing", i)
    # an animal is not a voice
    assert nv.check_unknowns_v11("a door slams and a dog barks", i).startswith("mentions dog")


# -- kept rejects ---------------------------------------------------------------------------------------------

def test_traffic_light_still_rejects():
    assert _foreign("traffic light changing while a hair dryer runs", Item("hair_dryer")) is not None


def test_hammer_on_something_not_a_nail_still_rejects():
    assert _foreign("hammering on a wooden table", Item(ACT_ROLE, action="knock", obj="table")) \
        .startswith("names hammer_nail")


def test_many_still_reads_as_six():
    i = _intent([Item(ACT_ROLE, action="tap", obj="cup", count=3)])
    assert "means 6" in nv.check_numbers_v11("many taps on a cup, three in all", i)
