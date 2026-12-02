"""The v11 lexicon: every table covers its frozen list, one phrase gives one label, and the
readers follow LABELLING.md (examples invented)."""

from __future__ import annotations

import pytest

from orb import lexicon_v11 as lx
from orb.semantics import (
    ACTIONS, LEGACY_EXACT, LEVELS, MATERIALS, MODIFIERS, MOTIONS, NEW_ROLES, NEW_TEXTURES, OBJECT_MATERIAL,
    OBJECTS, UNKNOWN_KINDS,
)


def test_tables_are_complete_and_consistent():
    assert lx.check_tables() == []


def test_every_frozen_value_has_words():
    assert set(lx.NOUN_OBJECT.values()) == set(OBJECTS)
    assert set(lx.WORD_MATERIAL.values()) == set(MATERIALS)
    assert set(lx.SURFACE_MATERIAL.values()) == set(MATERIALS)
    assert set(lx.VERB_ACTION.values()) == set(ACTIONS)
    assert set(lx.MOTION_OF.values()) == set(MOTIONS)
    assert set(lx.UNKNOWN_KIND.values()) == set(UNKNOWN_KINDS)
    assert set(NEW_TEXTURES) <= set(lx.BED_OF.values())
    assert {f for f, _ in lx.LEVEL_OF.values()} == set(MODIFIERS)


def test_one_phrase_one_label_across_tables():
    # a word may not be both an object noun and a material word / surface / bed word
    nouns = set(lx.NOUN_OBJECT)
    for name, words in (("material", lx.WORD_MATERIAL), ("bed", lx.BED_OF), ("unknown", lx.UNKNOWN_KIND)):
        assert not nouns & set(words), (name, nouns & set(words))
    assert not set(lx.LEVEL_OF) & set(lx.VERB_ACTION)


@pytest.mark.parametrize("noun,obj", [("mug", "cup"), ("window", "pane"), ("spoon", "cutlery"),
                                      ("knives", "cutlery"), ("cupboard", "cabinet"), ("light bulbs", "lightbulb"),
                                      ("skillet", "pan"), ("rod", "bar")])
def test_synonyms(noun, obj):
    assert lx.NOUN_OBJECT[noun] == obj


@pytest.mark.parametrize("word,mat", [("steel", "metal"), ("iron", "metal"), ("aluminium", "metal"),
                                      ("cement", "concrete"), ("asphalt", "concrete"), ("cloth", "fabric"),
                                      ("cotton", "fabric"), ("porcelain", "ceramic"), ("wooden", "wood")])
def test_material_synonyms(word, mat):
    assert lx.WORD_MATERIAL[word] == mat


def test_pavement_is_a_concrete_surface():
    assert lx.SURFACE_MATERIAL["the pavement"] == "concrete"
    assert lx.SURFACE_MATERIAL["a tiled floor"] == "ceramic"


@pytest.mark.parametrize("verb,action", [("shattered", "break"), ("rapping", "knock"), ("scribbles", "scratch"),
                                         ("swept", "rub"), ("teetering", "wobble"), ("jangled", "rattle"),
                                         ("shut", "close"), ("unlocks", "lock"), ("stomped on", "crush"),
                                         ("set down", "place"), ("fell", "drop")])
def test_verbs(verb, action):
    assert lx.VERB_ACTION[verb] == action


@pytest.mark.parametrize("phrase,want", [
    ("soft", ("force", "low")), ("very loud", ("force", "vhigh")), ("extremely quiet", ("force", "vlow")),
    ("really big", ("size", "vhigh")), ("slightly muffled", ("tone", "low")), ("a bit fast", ("rate", "high")),
    ("very slow", ("rate", "vlow")), ("low", ("pitch", "low")), ("piercing", ("pitch", "vhigh")),
    ("heavy", ("force", "high")), ("tiny", ("size", "vlow")), ("crisp", ("tone", "high")),
    ("slightly huge", ("size", "high")),
])
def test_level_words_and_intensifier_rule(phrase, want):
    assert lx.read_level(phrase) == want


def test_mood_words_are_not_levels():
    for w in ("dark", "warm", "in the background", "distant"):
        assert lx.read_level(w) is None, w


def test_level_phrases_read_back():
    for fld in MODIFIERS:
        for lv in LEVELS:
            ph = lx.level_phrases(fld, lv)
            assert ph, (fld, lv)
            assert all(lx.read_level(p) == (fld, lv) for p in ph)


def test_legacy_exact_addresses_become_the_legacy_role():
    for (action, obj, mat), role in LEGACY_EXACT.items():
        assert lx.canonical("act", action, obj, mat) == (role, None, None, None)
        if obj is not None:  # the material left unsaid is the object's default
            want = role if OBJECT_MATERIAL[obj] == mat else "act"
            assert lx.canonical("act", action, obj, None)[0] == want
    # "a cup breaking" (a cup is ceramic): act; "a glass cup breaking": glass_break
    assert lx.canonical("act", "break", "cup", None) == ("act", "break", "cup", None)
    # "a metal door creaking": a different material keeps the act address
    assert lx.canonical("act", "creak", "door", "metal") == ("act", "creak", "door", "metal")
    # "a glass bottle smashing": not an address
    assert lx.canonical("act", "break", "bottle", "glass") == ("act", "break", "bottle", "glass")


def test_named_material_copy_rule():
    assert lx.named_material("glass_break", "glass") is None  # the role's own name
    assert lx.named_material("rain_on_window", "glass") is None
    assert lx.named_material("knock", "metal") == "metal"  # a knock on a metal door
    assert lx.named_material("chair_scrape", "metal") == "metal"
    assert lx.named_material("knock", None) is None


def test_unknown_kinds_and_bed_words():
    assert lx.UNKNOWN_KIND["a dog barking"] == "animal"
    assert lx.UNKNOWN_KIND["a printer"] == "machine"
    assert lx.UNKNOWN_KIND["a laser blast"] == "other"
    assert lx.BED_OF["a dungeon"] == "drone" and lx.BED_OF["in space"] == "sci_fi"
    assert lx.BED_OF["a garage"] == "workshop" and lx.BED_OF["a diner"] == "cafe"
    assert lx.BED_LEVEL_NOUNS["drizzle"] == ("rain", "low") and lx.BED_LEVEL_OF["torrential"] == "vhigh"


def test_counts():
    assert lx.COUNT_WORDS["a few"] == (3, 2, 4)
    assert lx.COUNT_WORDS["several"] == (4, 3, 6)
    assert lx.COUNT_WORDS["a volley of"] == (6, 4, 8)
    assert lx.MAX_EXACT_COUNT == 16
    for w, (n, lo, hi) in lx.COUNT_WORDS.items():
        assert lo <= n <= hi, w


def test_new_home_follows_section_10():
    assert lx.NEW_HOME["engine_rev"] == "traffic" and lx.NEW_HOME["hail"] == "rain"
    assert lx.NEW_HOME["trees_rustle"] == "forest" and lx.NEW_HOME["act"] == "room_cold"
    assert "hiss" in lx.NEW_DRY and "unknown" not in lx.NEW_HOME
    assert set(lx.NEW_HOME) | set(lx.NEW_DRY) == set(NEW_ROLES) | {"act"}


# -- LABELLING section 15 (rulings of 2026-11-27), one invented prompt per ruling ----------

@pytest.mark.parametrize("prefix,slammed,want", [
    # 17.66 (wins over 15.1): "a cabinet closing" is cabinet_close's own phrase; 17.51: "the cabinet slammed"
    # -> cabinet_close, no FORCE
    ("cabinet", False, {"role": "cabinet_close"}), ("cabinet", True, {"role": "cabinet_close"}),
    ("gate", True, {"role": "act", "action": "close", "obj": "gate", "force": "high"}),  # "a gate slams"
    ("fridge", False, {"role": "act", "action": "close", "obj": "door"}),  # "a fridge door closes"
    ("oven", True, {"role": "door_slam"}),  # "an oven door slams"
    (None, False, {"role": "act", "action": "close", "obj": "door"}),  # "the door shuts"
    (None, True, {"role": "door_slam"}),  # "the door slams"
    ("drawer", True, {"role": "act", "action": "close", "obj": "drawer", "force": "high"}),  # "a drawer slams"
])
def test_rule1_door_and_own_object(prefix, slammed, want):
    assert lx.close_event(prefix, slammed) == want
    assert lx.ROLE_OWN_OBJECT["knock"] == "door" and lx.ROLE_OWN_OBJECT["door_slam"] == "door"
    assert lx.ROLE_OWN_OBJECT["coin_drop"] == "coin" and "metal_clang" not in lx.ROLE_OWN_OBJECT


@pytest.mark.parametrize("word,on_thing,want", [
    ("heavy", True, ("size", "high")),  # "a heavy box dropped"
    ("small", True, ("size", "low")),  # "a small crate falls"
    ("heavy", False, ("force", "high")),  # "a heavy thud"
    ("heavily", False, ("force", "high")),  # "dropped heavily"
    ("light", False, ("force", "low")),  # "a light tap"
    ("big", False, ("force", "high")),  # "a big bang"
    ("very heavy", True, ("size", "vhigh")),  # "a very heavy chest drops"
    ("quiet", True, ("force", "low")),  # "a quiet box dropped": quiet is FORCE wherever it sits
    ("loud", True, ("force", "high")),
    ("hard", False, ("force", "high")),
])
def test_rule2_position_decides(word, on_thing, want):
    assert lx.positional_level(word, on_thing) == want


@pytest.mark.parametrize("phrase,want", [
    ("super quiet", ("force", "vlow")),  # "super quiet tapping"
    ("kinda loud", ("force", "high")),  # "kinda loud knocking"
    ("insanely fast", ("rate", "vhigh")), ("way too loud", ("force", "vhigh")),
    ("as quiet as possible", ("force", "vlow")), ("pretty muffled", ("tone", "low")),
    ("sort of small", ("size", "low")), ("a little bright", ("tone", "high")), ("so deep", ("pitch", "vlow")),
])
def test_rule3_two_intensifier_lists(phrase, want):
    assert lx.read_level(phrase) == want
    assert lx.read_level_tagged(phrase) == (*want, False)


def test_rule3_unlisted_modifier_is_plain_level_and_rule_gap():
    # "moderately loud knocks": neither list -> plain level, tagged
    assert lx.read_level("moderately loud") is None
    assert lx.read_level_tagged("moderately loud") == ("force", "high", True)
    assert lx.read_level_tagged("moderately") is None


def test_rule4_warm_and_dark_are_mood_not_tone():
    # "a warm crackle", "a dark rumble": no TONE
    from orb.freetext import MOOD_WORDS
    for w in ("warm", "dark"):
        assert lx.read_level(w) is None and w in MOOD_WORDS[w]
        assert all(w not in ws for ws in lx.LEVEL_WORDS["tone"].values())


def test_rule5_soft_on_a_v3_row_is_force_only():
    # "a soft knock": FORCE low, the gain is the role default
    from orb import freetext as ft
    plain = ft.compose(ft.Intent([[ft.Item("knock")]], ft.NO_BED, "neutral"), ft.V11).events[0]
    soft = ft.compose(ft.Intent([[ft.Item("knock", level="soft")]], ft.NO_BED, "neutral"), ft.V11).events[0]
    assert soft.force == "low" and soft.gain_db == plain.gain_db


@pytest.mark.parametrize("text,space", [
    ("a car door slams in a garage", "hall"), ("boxes stacked in a warehouse", "hall"),
    ("footsteps in a church", "cathedral"), ("a stapler in an office", "living_room"),
    ("water running in the shower", "bathroom"), ("kids playing ball in the park", "field"),
    ("footsteps in a small chapel", "cathedral"), ("a cough in a big hall", "hall"),
])
def test_rule6_places_take_the_nearest_space(text, space):
    from orb.spacewords import V2_RULES, read_space
    assert read_space(text, rules=V2_RULES)[1].space == space


def test_rule6_no_near_space_is_none():
    # "a thud on the moon": no space (the label adds rule_gap)
    from orb.spacewords import V2_RULES, read_space
    assert not read_space("a thud on the moon", rules=V2_RULES)[1]


def test_spacing_scale():
    assert lx.RATE_SPACING == {"vlow": 2.0, "low": 1.5, "high": 0.6, "vhigh": 0.4}
    assert lx.LENGTH_SCALE == {"quick": 0.6, "long": 1.6}
