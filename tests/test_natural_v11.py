"""Tranche 2 of the natural prompts (orb.natural_v11). Every text here is invented."""

from __future__ import annotations

import json

import numpy as np
import pytest

from orb import freetext as ft
from orb import natural_prompts as nat
from orb import natural_v11 as nv
from orb.freetext import Intent, Item
from orb.grammar import NO_BED
from orb.semantics import ACT_ROLE, ACTIONS, NEW_ROLES, NEW_TEXTURES, OBJECTS, event_semantic_errors


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(7)
    bal = nv.BalanceV11()
    out = []
    for cls in nv.class_plan(800, rng):
        it = nv.sample_v11(rng, cls, bal)
        bal.add(it)
        out.append(it)
    return out, bal


def test_tables_cover_the_vocabulary():
    assert set(nv.ROLE_GLOSS_NEW) == set(NEW_ROLES) and set(nv.BED_GLOSS_NEW) == set(NEW_TEXTURES)
    assert {a for a, _, _ in nv.TRIPLES} == set(ACTIONS)
    assert {o for _, o, _ in nv.TRIPLES if o} == set(OBJECTS)
    for a, o, m in nv.TRIPLES:  # never a legacy role in disguise
        it = Item(ACT_ROLE, action=a, obj=o, material=m)
        assert ft.v11_item(it).role == ACT_ROLE, (a, o, m)


def test_no_gloss_says_a_distance():
    texts = list(nv.ROLE_GLOSS.values()) + list(nv.BED_GLOSS.values()) + list(nv.NAMED_MATERIAL_GLOSS.values())
    texts += list(nv.LEVEL_GLOSS.values()) + list(nv.MOTION_GLOSS.values()) + list(nv.BED_LEVEL_GLOSS.values())
    texts += [g for d in nv.MOD_GLOSS.values() for g in d.values()]
    texts += [p for ps in nat.SPACE_SAY.values() for p in ps[:3]] + list(nat.SPACE_GLOSS.values())
    assert [t for t in texts if nv.distance_word(t)] == []


def test_material_check_with_two_items_on_one_object():
    i = _intent([Item(ACT_ROLE, action="drop", obj="plate", material="glass"), Item(ACT_ROLE, action="tap", obj="plate")])
    assert nv.check_material_v11("a glass plate dropped, then a plate tapped", i) is None
    assert nv.check_material_v11("a ceramic plate tapped", i) is None  # the default is never wrong
    assert nv.check_material_v11("a wooden plate tapped", i)


def test_every_intent_labels_under_v11(sample):
    for intent in sample[0]:
        spec = ft.label(" ", intent, ft.V11)
        assert len(spec.events) <= nv.MAX_EVENTS


def test_fields_are_valid_and_no_distance_levels(sample):
    for intent in sample[0]:
        for it in nv._items(intent):
            v = ft.v11_item(it)
            assert not event_semantic_errors(v.role, ft._fields(v))
            assert it.level not in ("distant", "close")
            assert not (it.level and it.force)
            if it.rate:  # never a rate on a single hit
                assert nv.is_cont(it) or it.count > 1
        if intent.bed_level:
            assert intent.words["bed_mode"] == "said" and intent.texture != NO_BED


def test_order_never_contradicts(sample):
    for i, intent in enumerate(sample[0]):
        assert nat.when_conflict(nv.writer_row(f"t-{i}", intent)) is None


def test_writer_sees_no_tokens(sample):
    # a token with an underscore never reaches the writer (plain words like "trickle" may)
    tokens = {t for t in set(nv.ROLE_GLOSS) | set(nv.BED_GLOSS) if "_" in t}
    for intent in sample[0][:300]:
        row = json.dumps(nv.writer_row("t", intent))
        for t in tokens:
            assert t not in row, t
        assert "vlow" not in row and "vhigh" not in row and '"act"' not in row


def test_unspecified_bed_has_no_background_instruction(sample):
    seen = 0
    for intent in sample[0]:
        row = nv.writer_row("t", intent)
        if intent.words["bed_mode"] == "unspecified":
            seen += 1
            assert "background" not in row and nv.BG_UNSPECIFIED in row["must_not"]
        if intent.words["bed_mode"] == "none":
            assert row["background"].startswith("none")
    assert seen > 50


def test_round_trip(sample):
    for intent in sample[0][:200]:
        d = nv.intent_to_dict(intent)
        back = nv.intent_from_dict(json.loads(json.dumps(d)))
        assert nv.intent_to_dict(back) == d and nv.is_v11(d)
        assert ft.label(" ", back, ft.V11) == ft.label(" ", intent, ft.V11)


def test_coverage_grows_to_the_minimums():
    rng = np.random.default_rng(2111)
    bal = nv.BalanceV11()
    for _ in range(11):
        for cls in nv.class_plan(400, rng):
            bal.add(nv.sample_v11(rng, cls, bal))
    assert not any(bal.short().values()), {k: v[:5] for k, v in bal.short().items()}


def _intent(items, texture=NO_BED, bed_mode="none", **words):
    it = Intent([[x] for x in items], texture, "neutral", None, {"v11": True, "bed_mode": bed_mode, "classes": ["act"],
                                                                  "style": "plain", **words})
    return it


def test_checks_accept_a_good_text():
    i = _intent([Item(ACT_ROLE, action="drop", obj="bottle", material="glass")])
    assert nv.check_text_v11("a glass bottle dropped, nothing behind it", i) is None


def test_checks_reject_unspecified_said_dry():
    i = _intent([Item(ACT_ROLE, action="drop", obj="bottle")], bed_mode="unspecified")
    assert nv.check_text_v11("a bottle dropped, dry, no background", i).startswith("says there is no background")
    assert nv.check_bg_unspecified("a door slam with no ambience", "unspecified")
    assert nv.check_bg_unspecified("a door slam with no ambience", "none") is None
    assert nv.check_bg_unspecified("dry leaves crunching", "unspecified") is None


def test_checks_reject_wrong_material_distance_and_count():
    i = _intent([Item(ACT_ROLE, action="drop", obj="bottle", material="glass")])
    assert "material" in nv.check_text_v11("a plastic bottle dropped", i)
    assert "distance" in nv.check_text_v11("a glass bottle dropped far away in the distance", i)
    j = _intent([Item(ACT_ROLE, action="tap", obj="cup", count=3)])
    assert nv.check_text_v11("a cup tapped three times", j) is None
    assert nv.check_text_v11("a cup tapped four times", j)


def test_checks_reject_a_foreign_new_role():
    i = _intent([Item(ACT_ROLE, action="drop", obj="bottle")])
    assert nv.check_text_v11("a bottle dropped while a hair dryer runs", i).startswith("names hair_dryer")
    j = _intent([Item("hair_dryer")])
    assert nv.check_text_v11("a hair dryer blowing", j) is None


def test_flags():
    i = _intent([Item(ACT_ROLE, action="drop", obj="bottle")])
    assert nv.flags_v11("a bottle slammed down, nothing else", i) == ["force word", "exclusivity phrase"]
    i2 = _intent([Item(ACT_ROLE, action="drop", obj="bottle", force="high")])
    assert nv.flags_v11("a bottle dropped hard", i2) == []


def test_tranche_one_is_untouched():
    # the tranche-1 sampler keeps its own tables (no v11 field, no new role)
    assert not set(nat.ROLE_GLOSS) & set(NEW_ROLES)
    assert set(nat.BED_GLOSS) <= set(nv.BED_GLOSS)


def _with(a: Item, b: Item, texture=NO_BED, bed_mode="none", **words) -> Intent:
    b.after = "with"
    return Intent([[a, b]], texture, "neutral", None, {"v11": True, "bed_mode": bed_mode, "classes": ["act"],
                                                       "style": "plain", **words})


def test_rule4_with_links():
    knock = lambda **k: Item(ACT_ROLE, action="knock", obj="table", material="wood", **k)  # noqa: E731
    assert nv.rule4_reasons(_with(Item("dog_bark"), Item("door_slam"))) == []
    assert nv.rule4_reasons(_with(Item("dog_bark", count=3), Item("door_slam"))) == ["with_counted"]
    assert nv.rule4_reasons(_with(Item("door_slam"), Item("dog_bark", count=2))) == ["with_counted"]
    assert nv.rule4_reasons(_with(knock(), knock())) == ["with_identical"]
    assert nv.rule4_reasons(_with(knock(count=2), knock())) == ["with_counted", "with_identical"]
    assert nv.rule4_reasons(_with(knock(), Item(ACT_ROLE, action="knock", obj="table", material="metal"))) == []
    # the same pair one after the other is fine: only a "with" link counts
    assert nv.rule4_reasons(_intent([knock(count=2), knock()])) == []


def test_rule4_single_items():
    assert nv.rule4_reasons(_intent([Item("footsteps")])) == []
    assert nv.rule4_reasons(_intent([Item("footsteps", on="carpet")])) == ["footsteps_on"]
    assert nv.rule4_reasons(_intent([Item("footsteps_gravel", on="stone")])) == ["footsteps_on"]
    assert nv.rule4_reasons(_intent([Item("hand_clap")])) == []
    assert nv.rule4_reasons(_intent([Item("hand_clap", count=3)])) == ["clap_count"]
    assert nv.rule4_reasons(_intent([Item("door_slam", force="high")])) == []
    assert nv.rule4_reasons(_intent([Item("door_slam", force="low")])) == ["slam_soft"]
    assert nv.rule4_reasons(_intent([Item("door_slam", level="soft")])) == ["slam_soft"]
    assert nv.rule4_reasons(_intent([Item(ACT_ROLE, action="close", obj="door", force="low")])) == []


def test_rule4_beds_and_places():
    clap = [Item("hand_clap")]
    assert nv.rule4_reasons(_intent(clap, "city_night", "said")) == []
    j = _intent(clap, "city_night", "said")
    j.bed_level = "low"
    assert nv.rule4_reasons(j) == ["city_night_level"]
    assert nv.place_sets_bed("kitchen") == "kitchen" and nv.place_sets_bed("corridor") is None
    assert nv.rule4_reasons(_intent(clap, "room_cold", "unspecified", space="kitchen")) == ["place_bed"]
    assert nv.rule4_reasons(_intent(clap, NO_BED, "none", space="cave")) == ["place_bed"]
    assert nv.rule4_reasons(_intent(clap, "kitchen", "said", space="kitchen")) == []
    assert nv.rule4_reasons(_intent(clap, "room_cold", "unspecified", space="corridor")) == []
    assert nv.rule4_reasons(_intent(clap, "ocean", "said", space="street")) == ["place_bed"]
    assert nv.rule4_reasons(_intent(clap, "room_cold", "said", space="car")) == ["place_bed"]
    assert nv.rule4_reasons(_intent(clap, "room_cold", "unspecified", space="car")) == []
    assert nv.rule4_reasons(_intent(clap, "drone", "said", space="hall")) == []
