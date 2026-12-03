"""LABELLING section 17 in the generator: the law's tables are read (not copied), the stay-hit
roles count in v11 only, and rows whose label disagrees with a ruling on their own text are
dropped (examples invented)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from orb import freetext as ft
from orb import lawtables as law
from orb import natural_v11 as nv
from orb.freetext import COUNTABLE, CONTINUOUS, LEGACY, V11, Intent, Item
from orb.semantics import NEW_ROLES, role_kind

EIGHT = {"toilet_flush", "shell_drop", "bottle_open_fizz", "car_pass", "door_open_creak", "chair_scrape",
         "sliding_door", "bed_creak"}  # the list 17.64 names


def test_tables_are_the_law_export():
    assert law.CODE_ACT["door_slam"] == ("close", "door") and law.CODE_ACT["glass_break"] == ("break", "pane")
    assert law.ACT_CODE[("place", "cup")] == "cup_set_down"
    assert law.ROLE_OWN_NOUN["cabinet_close"] == ("cabinet", "cupboard") and law.ROLE_OWN_NOUN["metal_clang"] == ()


def test_17_64_stay_hit_is_the_eight_and_counts_in_v11_only():
    assert ft.STAY_HIT == EIGHT and not EIGHT & COUNTABLE
    it = Item("toilet_flush", 2)  # "two toilet flushes"
    assert ft._n(it, V11) == 2 and ft._n(it, LEGACY) == 1
    assert [e.role for e in ft.compose(Intent([[Item("toilet_flush", 2)]], ft.NO_BED, "neutral"), V11).events] \
        == ["toilet_flush"] * 2
    assert len(ft.compose(Intent([[Item("toilet_flush", 2)]], ft.NO_BED, "neutral"), LEGACY).events) == 1
    assert nv.countable(Item("car_pass")) and nv.countable(Item("knock"))
    ts = sorted(e.t for e in ft.compose(Intent([[Item("toilet_flush", 3)]], ft.NO_BED, "neutral"), V11).events)
    assert min(b - a for a, b in zip(ts, ts[1:])) >= 4.0  # one whole flush after another


def test_17_62_the_data_counts_each_role_as_the_law_does():
    for role, kind in law.ROLE_KIND.items():
        if role in ("act", "unknown"):
            continue
        if role in NEW_ROLES:
            assert role_kind(role) == kind, role
        elif kind == "hit":
            assert role in COUNTABLE or role in ft.STAY_HIT, role
        else:
            assert role not in COUNTABLE and role not in ft.STAY_HIT, role


def test_17_66_no_act_is_sampled_whose_gloss_says_a_code_role():
    for (a, o), code in law.ACT_CODE.items():
        own = law.ROLE_OWN_MATERIAL.get(code)
        for (ta, to, tm) in nv.TRIPLES:
            if (ta, to) == (a, o) and tm in (own, None):
                g = nv.act_gloss(Item("act", action=a, obj=o, material=tm))
                assert not law.SOUND_WORDS[code].search(g), (code, g)


def test_17_66_each_code_role_gloss_says_its_own_sound_word():
    for code in law.CODE_ACT:
        assert law.SOUND_WORDS[code].search(nv.ROLE_GLOSS[code]), (code, nv.ROLE_GLOSS[code])
    assert "door" not in nv.ROLE_GLOSS["cabinet_close"]  # "the cupboard door slams" names obj door


def test_17_67_no_material_only_thing_is_said_as_a_sheet_or_paper():
    for (a, o, m) in nv.TRIPLES:
        if o is None:
            g = nv.act_gloss(Item("act", action=a, material=m))
            assert nv.section17_conflict(g, [ev("act", action=a, material=m)]) is None, g


def ev(role, **kw):
    base = dict(role=role, action=None, obj=None, material=None, on=None, size=None, force=None, motion=None)
    base.update(kw)
    return SimpleNamespace(**base)


@pytest.mark.parametrize("text,events,bad", [
    ("rain drumming on a tent", [ev("rain_on_umbrella")], True),  # 17.63
    ("rain drumming on a tent", [ev("rain_on_roof", on="fabric")], False),
    ("rain on a tin roof", [ev("rain_on_roof")], True),
    ("rain on a tin roof", [ev("rain_on_roof", on="metal")], False),
    ("rain on a tarp", [ev("rain_on_roof", on="plastic")], False),
    ("rain tapping on an umbrella", [ev("rain_on_umbrella")], False),
    ("someone shattering a pane", [ev("act", action="break", obj="pane")], True),  # 17.66
    ("a window pane breaking", [ev("act", action="break", obj="pane")], False),
    ("the door shuts", [ev("door_slam")], True),
    ("the door slams", [ev("door_slam")], False),
    ("the door shuts", [ev("act", action="close", obj="door")], False),
    ("a metal door slamming shut", [ev("door_slam", material="metal")], False),  # 17.65
    ("a door slams against a metal frame", [ev("door_slam", material="metal")], True),
    ("footsteps on tarmac", [ev("footsteps")], True),  # 17.43
    ("footsteps on tarmac", [ev("footsteps", on="concrete")], False),
    ("a vinyl record hissing", [ev("footsteps")], False),
    ("a clock ticking, over vinyl hiss", [ev("act", action="hit")], False),
    ("a metal door slasm shut", [ev("door_slam", material="metal")], False),  # typo'd slam
    ("a mettal door slamming shut", [ev("door_slam", material="metal")], False),  # typo'd material
    ("a sharp metal chsir scraping", [ev("chair_scrape", material="metal")], False),  # typo'd noun
    ("a tinny clank", [ev("act", action="hit", tone="high")], True),  # 17.41
    ("a tinny clank", [ev("act", action="hit", material="metal")], False),
    ("a tinny clank", [ev("act", action="hit", material="metal", tone="high")], True),
    ("a bright, tinny clank", [ev("act", action="hit", material="metal", tone="high")], False),
    ("ka-ching!", [ev("coin_drop"), ev("bell")], True),  # 17.47
    ("coins and a ka-ching", [ev("coin_drop"), ev("bell")], False),
    ("a sheet of foil crumpling", [ev("act", action="crumple", material="foil")], True),  # 17.67
    ("a piece of foil crumpling", [ev("act", action="crumple", material="foil")], False),
    ("paper being crumpled", [ev("act", action="crumple", material="paper")], True),
    ("sheets of rain on the glass", [ev("act", action="hit", material="glass")], False),
    ("something dropped on the floor", [ev("act", action="drop")], False),
])
def test_section17_conflicts(text, events, bad):
    assert (nv.section17_conflict(text.lower(), events) is not None) == bad, nv.section17_conflict(text, events)


@pytest.mark.parametrize("text,texture,bad", [  # 17.34: a beach or shore -> ocean bed
    ("steps on the beach", "ocean", False), ("steps on the beach", "none", True),
    ("a beach ball bouncing", "none", False), ("waves on the shore", "wind", True),
])
def test_17_34_beach(text, texture, bad):
    assert (nv.section17_conflict(text, [ev("footsteps")], texture) is not None) == bad
