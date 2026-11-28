"""Generator v3 (the next tranche): the tranche-2 audit's generator fixes, and GEN 2 left as dumped.

Written on the stage repo; first run is on the box (see the commit message).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from orb import natural_prompts as nat
from orb import natural_v11 as nv
from orb.freetext import Intent, Item
from orb.grammar import NO_BED
from orb.semantics import ACT_ROLE

G3 = nv.GEN_NEXT


def _draw(gen, n=600, seed=7):
    rng = np.random.default_rng(seed)
    bal = nv.BalanceV11()
    out = []
    for cls in nv.class_plan(n, rng):
        it = nv.sample_v11(rng, cls, bal, gen=gen)
        bal.add(it)
        out.append(it)
    return out


@pytest.fixture(scope="module")
def g3():
    return _draw(G3)


@pytest.fixture(scope="module")
def g2():
    return _draw(nv.GEN_LEGACY, n=300)


def _intent(items, texture=NO_BED, bed_mode="none", gen=G3, **words):
    w = {"v11": True, "bed_mode": bed_mode, "classes": ["act"], "style": "plain", **words}
    if gen >= G3:
        w["gen"] = gen
    return Intent([[x] for x in items], texture, "neutral", None, w)


# -- GEN 2 is untouched ------------------------------------------------------------------------

def test_gen2_is_the_default_and_carries_no_gen_word(g2):
    rng_a, rng_b = np.random.default_rng(11), np.random.default_rng(11)
    bal_a, bal_b = nv.BalanceV11(), nv.BalanceV11()
    for cls in ["act", "new_role", "count", "mixed", "bed_level", "long"] * 5:
        a = nv.sample_v11(rng_a, cls, bal_a)
        b = nv.sample_v11(rng_b, cls, bal_b, gen=nv.GEN_LEGACY)
        bal_a.add(a), bal_b.add(b)
        assert nv.writer_row("x", a) == nv.writer_row("x", b)
        assert nv.key_row("x", a) == nv.key_row("x", b)
    for it in g2:
        assert "gen" not in it.words and nv.row_gen(it) == nv.GEN_LEGACY


def test_gen2_glosses_are_the_legacy_ones():
    assert nv.gloss(Item("hand_clap")) == "a single clap of the hands"
    assert nv.gloss(Item("footsteps", on="carpet")).startswith("a person's footsteps on a hard floor on ")
    assert nv.bed_gloss("city_night") == nv.BED_GLOSS["city_night"]
    row = nv.writer_row("x", _intent([Item("hand_clap")], gen=nv.GEN_LEGACY))
    assert row["sounds"][0]["sound"] == "a single clap of the hands"


# -- 1: footsteps on one surface ----------------------------------------------------------------

def test_footsteps_have_one_surface():
    g = nv.gloss(Item("footsteps", on="carpet"), G3)
    assert g.startswith("a person's footsteps on ") and "hard floor" not in g
    assert nv.rule4_reasons(_intent([Item("footsteps", on="carpet")])) == []
    assert nv.rule4_reasons(_intent([Item("footsteps", on="carpet")], gen=nv.GEN_LEGACY)) == ["footsteps_on"]


# -- 2: a door slam never takes a force, never soft ----------------------------------------------

def test_door_slam_has_no_force(g3):
    seen = 0
    for intent in g3:
        for it in nv._items(intent):
            if it.role == "door_slam":
                seen += 1
                assert it.force is None and it.level not in ("soft", "very_soft")
    assert seen
    assert nv.gloss(Item("door_slam"), G3) == "a door slamming shut"


# -- 3: a sound that moves by itself is not banned from moving -------------------------------------

def test_own_motion_is_not_a_banned_movement():
    row = nv.writer_row("x", _intent([Item("car_pass")]))
    mv = [m for m in row["must_not"] if m.startswith("a movement")]
    assert mv and "passing by" not in mv[0] and "own description" in mv[0]
    row2 = nv.writer_row("x", _intent([Item("hand_clap")]))
    assert "a movement (coming closer, moving away, passing by, fading)" in row2["must_not"]


# -- 4, 6, 7 and the gloss additions ----------------------------------------------------------------

@pytest.mark.parametrize("role,bad", [
    ("hand_clap", "single"), ("click", "crisp"), ("ui_pop", "little"), ("paper_tear", "sheet"), ("engine", "rev"),
])
def test_gen3_glosses_drop_the_misleading_word(role, bad):
    assert bad not in nv.gloss(Item(role), G3)
    assert bad in nv.gloss(Item(role))  # GEN 2 keeps it


def test_bed_glosses_and_levels():
    assert "spaceship" not in nv.bed_gloss("sci_fi", G3)
    assert "quiet" not in nv.bed_gloss("city_night", G3) and "light" not in nv.bed_gloss("city_night", G3)
    assert "tent" not in nv.gloss(Item("rain_on_roof", on="fabric"), G3)
    for v in nv.BED_LEVEL_GLOSS_G3.values():
        assert not nv._FORCE_WORDS.search(v) and "loud" not in v and "gentle" not in v
    assert nv.read_space(nv.bed_gloss("sci_fi", G3))[1] is None or not nv.read_space(nv.bed_gloss("sci_fi", G3))[1].space


def test_a_clap_is_never_counted(g3):
    for intent in g3:
        for it in nv._items(intent):
            if it.role == "hand_clap":
                assert it.count == 1


def test_own_size_word_is_allowed():
    row = nv.writer_row("x", _intent([Item("small_motor")]))
    size = [m for m in row["must_not"] if m.startswith("a size")]
    assert size and "own description" in size[0]
    row2 = nv.writer_row("x", _intent([Item("hand_clap")]))
    assert "a size, speed, pitch or tone" in row2["must_not"]


# -- 5: a place agrees with the background --------------------------------------------------------

def test_place_options():
    assert all(nv.place_sets_bed(s) is None for s in nv.place_options(None))
    assert "kitchen" in nv.place_options("kitchen")
    assert "street" not in nv.place_options("ocean") and "car" not in nv.place_options("room_cold")


def test_no_place_without_a_background_and_no_rule4_reason(g3):
    for intent in g3:
        if intent.words["bed_mode"] == "none":
            assert not intent.words.get("space")
        assert nv.rule4_reasons(intent) == []


# -- 8: terse only with three sounds or fewer --------------------------------------------------------

def test_terse_only_with_few_sounds(g3):
    for intent in g3:
        if intent.words["style"] == "terse":
            assert len(nv._items(intent)) <= 3


# -- 9: no bed level on city_night -------------------------------------------------------------------

def test_city_night_has_no_bed_level(g3):
    for intent in g3:
        if intent.texture == "city_night":
            assert intent.bed_level is None


# -- 10: "with" only between two single, different hits ------------------------------------------------

def test_with_links(g3):
    seen = 0
    for intent in g3:
        for st in intent.steps:
            for i, it in enumerate(st):
                if it.after == "with" and i > 0:
                    seen += 1
                    assert it.count == 1 and st[i - 1].count == 1 and not nv._same_event(it, st[i - 1])
    assert seen


# -- the whole GEN 3 draw is still valid -----------------------------------------------------------------

def test_gen3_rows_are_valid(g3):
    from orb import freetext as ft
    for i, intent in enumerate(g3):
        assert intent.words["gen"] == G3
        ft.label(" ", intent, ft.V11)
        row = nv.writer_row(f"t-{i}", intent)
        assert nat.when_conflict(row) is None
        d = nv.intent_to_dict(intent)
        back = nv.intent_from_dict(json.loads(json.dumps(d)))
        assert nv.writer_row("t", back) == nv.writer_row("t", intent)
