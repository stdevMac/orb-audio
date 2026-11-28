"""Label schema v3, its scorer and its validator (orb.labelscore).

Every prompt here is invented for this file; none comes from an evaluation file.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from orb.api import dict_to_spec, spec_to_dict
from orb.grammar import EVENT_STYLE, Spec, SpecEvent
from orb.labelscore import (
    NEW_ROLE_HOME,
    canon,
    check_row,
    count_range,
    fit_counts,
    score,
    score_old,
)
from orb.semantics import NEW_ROLE_STYLE

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_freetext  # noqa: E402

PY = sys.executable


def ev(role, t=0.5, dur=0.6, gain=None, **kw):
    if gain is None:
        from orb.grammar import event_style

        gain = event_style(role, kw.get("action"))[2]
    return SpecEvent(role=role, t=t, dur=dur, gain_db=gain, pan=kw.pop("pan", 0.0), seed=0, **kw)


def spec(events, texture="room_cold", mood="neutral", duration=4.0, **kw):
    return Spec(duration=duration, texture=texture, mood=mood, events=list(events), **kw)


def v3(sounds, **kw):
    return {"schema": 3, "prompt": "invented", "tags": kw.pop("tags", ["t"]), "sounds": sounds,
            "bed": kw.pop("bed", "unsaid"), **kw}


# ------------------------------------------------------------------ old schema, unchanged


def _fixture():
    return [json.loads(ln) for ln in open(ROOT / "tests" / "data" / "labelscore_old_fixture.jsonl") if ln.strip()]


def test_old_rows_score_exactly_as_the_old_scorer():
    # "expect" was written by scripts/eval_freetext.py at 226e110 (before schema v3) on these invented rows
    rows = _fixture()
    assert len(rows) >= 12
    for d in rows:
        s = dict_to_spec(d["spec"])
        assert score_old(d["row"], s) == d["expect"], d["row"]["prompt"]
        assert score(d["row"], s) == d["expect"]
        assert eval_freetext.score(d["row"], s) == d["expect"]


def test_an_unknown_event_is_neutral_on_an_old_row():
    for d in _fixture():
        s = dict_to_spec(d["spec"])
        s.events.append(ev("unknown", kind="voice"))
        assert score(d["row"], s) == d["expect"]


def test_old_summary_keys_are_unchanged():
    assert eval_freetext.CHECKS[:6] == ("roles", "extras", "texture", "mood", "intensity", "duration")
    assert eval_freetext.DETAIL_CHECKS[:7] == ("present", "counts", "extras", "texture", "mood", "intensity",
                                               "duration")


# ------------------------------------------------------------------ section 4: canonical forms


def test_canonical_forms():
    # an act address in LEGACY_EXACT is the legacy role
    assert canon("act", "break", "cup", "glass") == canon("glass_break", None, None, None)
    # a missing material on an act event takes the object's default: a cup is ceramic, so not glass_break
    assert canon("act", "break", "cup", None) == ("act", "break", "cup", "ceramic")
    assert canon("act", "knock", "door", None) == canon("knock", None, None, None)
    # a legacy-exact role with its own material is the plain role
    assert canon("knock", None, None, "wood") == canon("knock", None, None, None)
    # ... with another material, the act address with it
    assert canon("knock", None, None, "metal") == canon("act", "knock", "door", "metal")
    # a role outside LEGACY_EXACT keeps its material
    assert canon("door_slam", None, None, "metal") == ("door_slam", None, None, "metal")


def test_d5_a_roles_own_material_is_the_bare_role():
    from orb.labelscore import ROLE_OWN_MATERIAL, ROLE_OWN_MATERIAL_NONE
    from orb.score import EVENT_ROLES
    from orb.semantics import OBJECT_MATERIAL, OBJECTS

    # the table is OBJECT_MATERIAL of the OBJECTS noun in the role's name, except car_door and sliding_door
    derived = {}
    for r in EVENT_ROLES:
        for t in r.split("_"):
            if t in OBJECTS:
                derived[r] = OBJECT_MATERIAL[t]
                break
    named = {r: m for r, m in ROLE_OWN_MATERIAL.items() if r in derived}
    assert named == {r: m for r, m in derived.items() if r not in ("car_door", *ROLE_OWN_MATERIAL_NONE)} | {
        "car_door": "metal"}
    assert not set(ROLE_OWN_MATERIAL) & set(ROLE_OWN_MATERIAL_NONE)
    assert set(ROLE_OWN_MATERIAL) <= set(EVENT_ROLES)
    # "a wooden door slams" (invented): MAT wood equals the bare role, in the label and in the plan
    assert canon("door_slam", None, None, "wood") == canon("door_slam", None, None, None)
    assert canon("door_slam", None, None, "metal") != canon("door_slam", None, None, None)
    assert canon("sliding_door", None, None, "wood") != canon("sliding_door", None, None, None)
    row = v3([{"role": ["door_slam"], "material": ["wood"], "count": [1, 1]}])
    assert score(row, spec([ev("door_slam")]))["all"]
    assert score(row, spec([ev("door_slam", material="wood")]))["all"]
    assert not score(row, spec([ev("door_slam", material="metal")]))["all"]
    metal = v3([{"role": ["door_slam"], "material": ["metal"], "count": [1, 1]}])
    assert not score(metal, spec([ev("door_slam")]))["all"]


def test_a_knock_on_a_metal_door_in_each_form():
    # "someone bangs twice on the steel bunker door" (invented): knock, MAT metal, 2
    row = v3([{"role": ["knock"], "material": ["metal"], "count": [2, 2]}])
    two = lambda **kw: spec([ev("knock", t=0.5, **kw), ev("knock", t=1.2, **kw)])  # noqa: E731
    assert score(row, two(material="metal"))["all"]
    act = spec([ev("act", t=0.5, action="knock", obj="door", material="metal"),
                ev("act", t=1.2, action="knock", obj="door", material="metal")])
    assert score(row, act)["all"]
    plain = score(row, two())
    assert not plain["all"] and not plain["roles"] and not plain["extras"]


def test_a_legacy_role_accepts_the_act_spelling():
    # "a crystal goblet shatters" (invented) -> glass_break
    row = v3([{"role": ["glass_break"], "count": [1, 1]}])
    assert score(row, spec([ev("act", action="break", obj="cup", material="glass")]))["all"]
    assert not score(row, spec([ev("act", action="break", obj="cup")]))["all"]  # a ceramic cup


# ------------------------------------------------------------------ assignment


def test_each_event_counts_for_one_sound_and_the_best_assignment_wins():
    # "a man pacing, and boots on the jetty planks" (invented): two footstep sounds
    row = v3([{"role": ["footsteps", "footsteps_wood"], "count": [1, 1]},
              {"role": ["footsteps_wood"], "count": [1, 1]}])
    ok = score(row, spec([ev("footsteps_wood", t=0.2), ev("footsteps_wood", t=2.0)]))
    assert ok["all"] and ok["counts"]
    ok = score(row, spec([ev("footsteps_wood", t=0.2)]))
    assert not ok["roles"] and not ok["present"]
    ok = score(row, spec([ev("footsteps", t=0.2), ev("footsteps_wood", t=2.0)]))
    assert ok["all"]
    # a third event must still count for one of them: too many, never an extra
    ok = score(row, spec([ev("footsteps_wood", t=0.2), ev("footsteps_wood", t=1.0), ev("footsteps", t=2.0)]))
    assert not ok["roles"] and ok["extras"]


def test_extras_and_optional_sounds():
    row = v3([{"role": ["door_slam"], "count": [1, 1]}], optional=["wind_gust"])
    assert score(row, spec([ev("door_slam"), ev("wind_gust", t=1.0)]))["all"]
    bad = score(row, spec([ev("door_slam"), ev("glass_break", t=1.0)]))
    assert not bad["extras"] and bad["roles"] and not bad["all"]
    # an optional sound takes no field it was not given
    assert not score(row, spec([ev("door_slam"), ev("wind_gust", t=1.0, force="high")]))["fields"]


# ------------------------------------------------------------------ fields


def test_a_missing_field_and_a_needless_field_both_fail():
    # "a tiny bell tinkles" (invented): bell, SIZE vlow
    row = v3([{"role": ["bell"], "size": ["vlow"], "count": [1, 1]}])
    assert score(row, spec([ev("bell", size="vlow")]))["all"]
    miss = score(row, spec([ev("bell")]))
    assert not miss["fields"] and miss["roles"]
    # "a bell" (invented): nothing said, so a size is needless
    row = v3([{"role": ["bell"], "count": [1, 1]}])
    assert not score(row, spec([ev("bell", size="high")]))["fields"]
    # absent can be one of the accepted values
    row = v3([{"role": ["bell"], "pitch": ["high", None], "count": [1, 1]}])
    assert score(row, spec([ev("bell")]))["all"] and score(row, spec([ev("bell", pitch="high")]))["all"]


def test_motion_accepts_both_directions_when_undirected():
    # "a train goes by" (invented): MOVE pass_lr, the label accepts both
    row = v3([{"role": ["train"], "motion": ["pass_lr", "pass_rl"], "count": [1, 1]}], bed=["city_hum", "none"])
    for m in ("pass_lr", "pass_rl"):
        assert score(row, spec([ev("train", dur=3.0, motion=m)], texture="city_hum"))["all"]
    assert not score(row, spec([ev("train", dur=3.0, motion="approach")], texture="city_hum"))["all"]


# ------------------------------------------------------------------ unknown


def test_unknown_sounds():
    # "a cow moos by the gate as it creaks" (invented)
    row = v3([{"role": ["wood_creak"], "count": [1, 1]}, {"role": ["unknown"], "kind": ["animal"], "count": [1, 1]}])
    good = spec([ev("wood_creak"), ev("unknown", t=1.0, kind="animal")])
    assert score(row, good)["all"]
    missing = score(row, spec([ev("wood_creak")]))
    assert not missing["unknown"] and missing["roles"] and not missing["all"]
    wrong_kind = score(row, spec([ev("wood_creak"), ev("unknown", t=1.0, kind="voice")]))
    assert not wrong_kind["unknown"] and wrong_kind["extras"]
    # a needless unknown fails the unknown check, never the extras check
    row = v3([{"role": ["wood_creak"], "count": [1, 1]}])
    needless = score(row, spec([ev("wood_creak"), ev("unknown", t=1.0, kind="other")]))
    assert not needless["unknown"] and needless["extras"]


# ------------------------------------------------------------------ section 10: beds


def test_new_role_home_beds_are_the_labelling_table():
    assert set(NEW_ROLE_HOME) == set(NEW_ROLE_STYLE) | {"act", "unknown"}
    assert NEW_ROLE_HOME["hail"] == "rain" and NEW_ROLE_HOME["engine_rev"] == "traffic"
    assert NEW_ROLE_HOME["hiss"] is None and NEW_ROLE_HOME["unknown"] is None


def test_the_unsaid_bed():
    # "hailstones pelting" (invented): home bed rain
    row = v3([{"role": ["hail"], "count": [1, 1]}])
    for bed in ("rain", "room_cold", "none"):
        assert score(row, spec([ev("hail", dur=3.0)], texture=bed))["texture"], bed
    assert not score(row, spec([ev("hail", dur=3.0)], texture="ocean"))["texture"]
    # a legacy role takes its home bed from orb.freetext.HOME
    row = v3([{"role": ["wave_crash"], "count": [1, 1]}])
    assert score(row, spec([ev("wave_crash", dur=3.0)], texture="ocean"))["texture"]
    assert not score(row, spec([ev("wave_crash", dur=3.0)], texture="traffic"))["texture"]
    # a said bed is exact
    row = v3([{"role": ["hail"], "count": [1, 1]}], bed=["storm"])
    assert not score(row, spec([ev("hail", dur=3.0)], texture="rain"))["texture"]


def test_bed_level():
    # "a downpour" (invented): rain, high
    row = v3([], bed=["rain"], bed_level=["high"])
    assert score(row, spec([], texture="rain", bed_level="high"))["all"]
    assert not score(row, spec([], texture="rain"))["bed_level"]
    # unsaid level: must be absent
    row = v3([], bed=["rain"])
    assert not score(row, spec([], texture="rain", bed_level="low"))["bed_level"]


# ------------------------------------------------------------------ section 11


def test_space_counts_only_when_stated():
    row = v3([{"role": ["knock"], "count": [1, 1]}])
    ok = score(row, spec([ev("knock")], space="hall"))
    assert ok["all"] and ok["space"] is False  # reported against "none", not in "all"
    stated = v3([{"role": ["knock"], "count": [1, 1]}], space=["hall"])
    assert score(stated, spec([ev("knock")], space="hall"))["all"]
    assert not score(stated, spec([ev("knock")]))["all"]


def test_distance_with_no_place_either_form():
    # "a distant church bell" (invented): far, no place
    row = v3([{"role": ["church_bell"], "distance": "far", "count": [1, 1]}], bed=["city_hum", "none"])
    d0 = EVENT_STYLE["church_bell"][2]
    by_gain = spec([ev("church_bell", dur=2.5, gain=d0 - 10)], texture="city_hum")
    by_metres = spec([ev("church_bell", dur=2.5, distance=4.0)], texture="city_hum")  # -12 dB free field
    plain = spec([ev("church_bell", dur=2.5)], texture="city_hum")
    assert score(row, by_gain)["all"] and score(row, by_metres)["all"]
    assert not score(row, plain)["distance"]
    # very far is the same as far
    very = v3([{"role": ["church_bell"], "distance": "very_far", "count": [1, 1]}], bed=["city_hum", "none"])
    assert score(very, by_gain)["distance"] and score(very, by_metres)["distance"]
    # "close" is +1..+8 dB
    near = v3([{"role": ["church_bell"], "distance": "near", "count": [1, 1]}], bed=["city_hum", "none"])
    assert score(near, spec([ev("church_bell", dur=2.5, gain=d0 + 2)], texture="city_hum"))["distance"]
    assert not score(near, plain)["distance"]


def test_distance_with_a_place():
    # "far off down the lane, a car door" (invented): street, far = 32 m
    row = v3([{"role": ["car_door"], "distance": "far", "count": [1, 1]}], space=["street"], bed=["traffic", "none"])
    assert score(row, spec([ev("car_door", distance=32.0)], texture="traffic", space="street"))["all"]
    assert score(row, spec([ev("car_door", distance=26.0)], texture="traffic", space="street"))["distance"]
    assert not score(row, spec([ev("car_door")], texture="traffic", space="street"))["distance"]
    # metres are labelled only with a place
    assert check_row(v3([{"role": ["car_door"], "distance": 9, "count": [1, 1]}], space=["hall"])) == []
    assert check_row(v3([{"role": ["car_door"], "distance": 9, "count": [1, 1]}]))


def test_order_only_where_stated():
    # "a rap, then the gate creaks open" (invented)
    row = v3([{"role": ["knock"], "count": [1, 1]}, {"role": ["door_open_creak"], "count": [1, 1]}],
             order=[[0, 1]])
    assert score(row, spec([ev("knock", t=0.2), ev("door_open_creak", t=1.0)]))["all"]
    bad = score(row, spec([ev("knock", t=1.5), ev("door_open_creak", t=0.2)]))
    assert not bad["order"] and not bad["all"]
    unordered = dict(row)
    del unordered["order"]
    ok = score(unordered, spec([ev("knock", t=1.5), ev("door_open_creak", t=0.2)]))
    assert ok["all"] and "order" not in ok


def test_pan():
    # "a woodpecker on the left" (invented, approximated as knock for the test)
    row = v3([{"role": ["knock"], "pan": "left", "count": [1, 1]}])
    assert score(row, spec([ev("knock", pan=-0.6)]))["all"]
    assert not score(row, spec([ev("knock", pan=0.1)]))["pan"]


def test_soft_or_loud_is_checked_once_by_force():
    # LABELLING.md 15.5. "quiet footsteps and a loud slam" (invented)
    row = v3([{"role": ["footsteps"], "force": ["low"], "count": [1, 1]},
              {"role": ["door_slam"], "force": ["high"], "count": [1, 1]}])
    good = spec([ev("footsteps", dur=2.0, force="low"), ev("door_slam", t=3.0, force="high")])
    ok = score(row, good)
    assert ok["all"] and "intensity" not in ok  # the gain-based check never runs on a v3 row
    # a gain offset alone does not satisfy the FORCE word
    by_gain = spec([ev("footsteps", dur=2.0, gain=EVENT_STYLE["footsteps"][2] - 6),
                    ev("door_slam", t=3.0, gain=EVENT_STYLE["door_slam"][2] + 3)])
    ok = score(row, by_gain)
    assert not ok["fields"] and not ok["all"] and "intensity" not in ok
    # a gain offset next to the right FORCE is not an error
    both = spec([ev("footsteps", dur=2.0, force="low", gain=EVENT_STYLE["footsteps"][2] - 6),
                 ev("door_slam", t=3.0, force="high", gain=EVENT_STYLE["door_slam"][2] + 3)])
    assert score(row, both)["all"]
    # an old row keeps the old gain-based intensity check
    old = {"prompt": "invented", "tags": [], "roles": {"door_slam": [1, 1]}, "texture": ["none"], "intensity": "loud"}
    assert score(old, spec([ev("door_slam", gain=EVENT_STYLE["door_slam"][2] + 3)]))["intensity"]


# ------------------------------------------------------------------ section 15 rulings (invented prompts)


def test_15_1_a_roles_own_object():
    # "a cabinet door shuts" -> act close, obj cabinet: door_slam does not pass, nor act close door
    row = v3([{"role": ["act"], "action": ["close"], "obj": ["cabinet"], "count": [1, 1]}])
    assert score(row, spec([ev("act", action="close", obj="cabinet")]))["all"]
    assert not score(row, spec([ev("door_slam")]))["all"]
    assert not score(row, spec([ev("act", action="close", obj="door")]))["all"]
    # "a gate slams" -> act close, obj gate, FORCE high
    row = v3([{"role": ["act"], "action": ["close"], "obj": ["gate"], "force": ["high"], "count": [1, 1]}])
    assert score(row, spec([ev("act", action="close", obj="gate", force="high")]))["all"]
    assert not score(row, spec([ev("act", action="close", obj="gate")]))["fields"]
    # "the oven door bangs shut" -> door_slam; "the oven door closes" -> act close, obj door
    assert score(v3([{"role": ["door_slam"], "count": [1, 1]}]), spec([ev("door_slam")]))["all"]
    row = v3([{"role": ["act"], "action": ["close"], "obj": ["door"], "count": [1, 1]}])
    assert score(row, spec([ev("act", action="close", obj="door")]))["all"]
    assert not score(row, spec([ev("door_slam")]))["all"]
    assert check_row(row) == []


def test_15_2_thing_or_sound_adjective():
    # "a heavy box dropped" -> SIZE high on the box; "a box dropped heavily" -> FORCE high
    size = v3([{"role": ["act"], "action": ["drop"], "obj": ["box"], "size": ["high"], "count": [1, 1]}])
    force = v3([{"role": ["act"], "action": ["drop"], "obj": ["box"], "force": ["high"], "count": [1, 1]}])
    by_size = spec([ev("act", action="drop", obj="box", size="high")])
    by_force = spec([ev("act", action="drop", obj="box", force="high")])
    assert score(size, by_size)["all"] and not score(size, by_force)["fields"]
    assert score(force, by_force)["all"] and not score(force, by_size)["fields"]
    # "a quiet box dropped": quiet is always about the sound -> FORCE low
    quiet = v3([{"role": ["act"], "action": ["drop"], "obj": ["box"], "force": ["low"], "count": [1, 1]}])
    assert score(quiet, spec([ev("act", action="drop", obj="box", force="low")]))["all"]


def test_15_3_intensifiers():
    # "super quiet tapping" -> FORCE vlow; "kinda loud tapping" -> FORCE high
    vlow = v3([{"role": ["act"], "action": ["tap"], "force": ["vlow"], "count": [2, 4]}])
    evs = [ev("act", t=0.2 + 0.4 * k, action="tap", force="vlow") for k in range(3)]
    assert score(vlow, spec(evs))["all"]
    assert not score(vlow, spec([ev("act", t=0.2 + 0.4 * k, action="tap", force="low") for k in range(3)]))["fields"]
    high = v3([{"role": ["act"], "action": ["tap"], "force": ["high"], "count": [2, 4]}])
    assert not score(high, spec([ev("act", t=0.2 + 0.4 * k, action="tap", force="vhigh") for k in range(3)]))["fields"]


def test_15_4_warm_is_mood_not_tone():
    # "a warm crackle" -> the crackle with no tone, mood warm
    row = v3([{"role": ["fire_crackle"], "count": [1, 1]}], mood=["warm"])
    assert score(row, spec([ev("fire_crackle", dur=2.0)], mood="warm"))["all"]
    toned = score(row, spec([ev("fire_crackle", dur=2.0, tone="low")], mood="warm"))
    assert not toned["fields"] and not toned["all"]


def test_15_6_a_place_that_is_not_a_space():
    # "a door slams in a garage" -> hall or tunnel; either passes
    row = v3([{"role": ["door_slam"], "count": [1, 1]}], space=["hall", "tunnel"])
    assert check_row(row) == []
    for sp in ("hall", "tunnel"):
        assert score(row, spec([ev("door_slam")], space=sp))["all"], sp
    assert not score(row, spec([ev("door_slam")], space="cave"))["space"]
    assert not score(row, spec([ev("door_slam")]))["all"]
    # with a distance, the target is read in the Spec's accepted space
    from orb.spacewords import metres

    far = v3([{"role": ["door_slam"], "distance": "far", "count": [1, 1]}], space=["hall", "tunnel"])
    for sp in ("hall", "tunnel"):
        assert score(far, spec([ev("door_slam", distance=metres(sp, "far"))], space=sp))["distance"], sp
    # "on the moon" -> space none, tagged rule_gap
    moon = v3([{"role": ["door_slam"], "count": [1, 1]}], space=["none"], tags=["rule_gap"])
    assert check_row(moon) == [] and score(moon, spec([ev("door_slam")]))["all"]
    assert check_row(v3([{"role": ["door_slam"], "count": [1, 1]}], space=["hall", "hall"]))  # duplicate


def test_home_bed_reads_freetext_first_and_tables_agree():
    from orb.freetext import DRY, HOME
    from orb.labelscore import home_bed

    for r, b in NEW_ROLE_HOME.items():
        if r in HOME:
            assert HOME[r] == b, f"{r}: freetext.HOME {HOME[r]!r} vs labelscore.NEW_ROLE_HOME {b!r}"
        if r in DRY:
            assert b is None, f"{r}: dry in freetext.DRY, home bed {b!r} in labelscore.NEW_ROLE_HOME"
        assert home_bed(r) == b
    for r, b in HOME.items():
        assert home_bed(r) == b


def test_v3_alternative_roles_are_not_extras():
    # the old route counts an any_of role as an extra (kept, for the proof); the v3 route does not:
    # "a rap or a creak" (invented) -> one sound with two accepted roles
    row = v3([{"role": ["knock", "wood_creak"], "count": [1, 1]}])
    for r in ("knock", "wood_creak"):
        ok = score(row, spec([ev(r)]))
        assert ok["extras"] and ok["all"], r
    both = score(row, spec([ev("knock"), ev("wood_creak", t=1.0)]))
    assert both["extras"] and not both["roles"]  # one too many, counted against the sound, not as an extra


def test_alt_takes_the_best_whole_labelling():
    # "a crackling hearth" (invented): the fire bed, or crackle events over a night bed
    row = v3([], bed=["fire"], alt=[{"sounds": [{"role": ["fire_crackle"], "count": [1, 2]}], "bed": ["night", "none"]}])
    assert score(row, spec([], texture="fire"))["all"]
    assert score(row, spec([ev("fire_crackle", dur=3.0)], texture="night"))["all"]
    assert not score(row, spec([ev("fire_crackle", dur=3.0)], texture="ocean"))["all"]


# ------------------------------------------------------------------ section 9


def test_count_words():
    assert count_range("a") == [1, 1] and count_range("twice") == [2, 2]
    assert count_range("a few") == [2, 4] and count_range("plural") == [2, 4]
    assert count_range("several") == [3, 6] and count_range("a flurry") == [4, 8]
    assert count_range(7) == [7, 7]
    with pytest.raises(ValueError):
        count_range(17)
    assert sorted(fit_counts([6, 6, 6])) == [5, 5, 6] and fit_counts([10, 3, 4]) == [9, 3, 4] and sum(fit_counts([12, 9, 1])) == 16
    assert min(fit_counts([1] * 16)) == 1


# ------------------------------------------------------------------ resolver report


def test_resolver_report_is_never_in_all():
    row = v3([{"role": ["knock"], "count": [1, 1]}, {"role": ["glass_break"], "count": [1, 1]}])
    ok = score(row, spec([ev("knock")]))
    assert not ok["all"]
    rep = ok.get("resolve")
    if rep is not None:  # the resolver is optional
        assert rep["missing"] == 1 and sum(rep.values()) == 2


# ------------------------------------------------------------------ validator and commands


def test_validator_catches_defects():
    good = v3([{"role": ["knock"], "material": ["metal"], "count": [2, 2]},
               {"role": ["unknown"], "kind": ["voice"], "count": [1, 1]}], optional=["wind_gust"], mood=["tense"])
    assert check_row(good) == []
    bad = [
        v3([{"role": ["knok"], "count": [1, 1]}]),  # not a role
        v3([{"role": ["knock"]}]),  # no count
        v3([{"role": ["knock"], "action": ["hit"], "count": [1, 1]}]),  # action without act
        v3([{"role": ["act"], "count": [1, 1]}]),  # act without action
        v3([{"role": ["knock"], "kind": ["voice"], "count": [1, 1]}]),  # kind on a named role
        v3([{"role": ["knock"], "size": ["huge"], "count": [1, 1]}]),  # not a level
        v3([{"role": ["knock"], "count": [1, 1]}], bed=["air"]),  # not a bed
        v3([], bed=["none"], bed_level=["low"]),  # a bed level needs a bed
        v3([{"role": ["knock"], "count": [1, 1]}], colour="red"),  # unknown key
        v3([{"role": ["knock"], "count": [9, 9]}, {"role": ["bell"], "count": [8, 8]}]),  # over 16
        v3([{"role": ["knock"], "count": [1, 1]}], order=[[0, 3]]),  # no sound 3
        v3([{"role": ["knock"], "pan": "up", "count": [1, 1]}]),
        v3([{"role": ["knock"], "count": [1, 1]}], mood=["grumpy"]),
        {**v3([{"role": ["knock"], "count": [1, 1]}]), "tags": "t"},
    ]
    for row in bad:
        assert check_row(row), row
    assert check_row({"prompt": "x", "tags": [], "roles": {"knock": [1, 1]}, "texture": ["air"]})


def test_check_labels_command(tmp_path):
    good = tmp_path / "good.jsonl"
    good.write_text(json.dumps(v3([{"role": ["knock"], "count": [1, 1]}])) + "\n")
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps(v3([{"role": ["knok"], "count": [1, 1]}])) + "\n")
    cmd = [PY, str(ROOT / "scripts" / "check_labels.py")]
    assert subprocess.run(cmd + [str(good)], capture_output=True).returncode == 0
    r = subprocess.run(cmd + [str(bad)], capture_output=True, text=True)
    assert r.returncode != 0 and "bad.jsonl:1" in r.stdout


def test_adjudicate_two_labelers(tmp_path):
    def row(p, sounds, **kw):
        r = v3(sounds, **kw)
        r["prompt"] = p
        return r

    a = [row("p1", [{"role": ["knock"], "count": [2, 2]}, {"role": ["bell"], "count": [1, 1]}], note="x"),
         row("p2", [{"role": ["glass_break"], "count": [1, 1]}]),
         row("p3", [{"role": ["footsteps"], "force": ["low"], "count": [1, 1]}])]
    b = [row("p1", [{"role": ["bell"], "count": [1, 1]}, {"role": ["knock"], "count": [2, 2]}]),  # same, reordered
         row("p2", [{"role": ["act"], "action": ["break"], "obj": ["cup"], "count": [1, 1]}]),
         row("p3", [{"role": ["footsteps"], "force": ["vlow"], "count": [1, 1]}])]
    fa, fb = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    fa.write_text("".join(json.dumps(r) + "\n" for r in a))
    fb.write_text("".join(json.dumps(r) + "\n" for r in b))
    script = str(ROOT / "scripts" / "adjudicate_labels.py")
    r = subprocess.run([PY, script, "compare", str(fa), str(fb), "--out", str(tmp_path / "o")],
                       capture_output=True, text=True, check=True)
    rep = json.loads(r.stdout)
    assert rep["rows"] == 3 and rep["agree"] == 1
    assert rep["disagreement_classes"]["named role vs act"] == 1
    assert rep["disagreement_classes"]["force one step apart"] == 1
    differ = [json.loads(ln) for ln in open(tmp_path / "o" / "differ.jsonl")]
    assert [d["line_a"] for d in differ] == [2, 3]
    settled = tmp_path / "c.jsonl"
    settled.write_text("".join(json.dumps(r) + "\n" for r in a[1:]))
    subprocess.run([PY, script, "merge", str(tmp_path / "o" / "agree.jsonl"), str(settled), "--order", str(fa),
                    "--out", str(tmp_path / "final.jsonl")], check=True)
    assert [json.loads(ln)["prompt"] for ln in open(tmp_path / "final.jsonl")] == ["p1", "p2", "p3"]
    r = subprocess.run([PY, script, "classes", str(tmp_path / "final.jsonl")], capture_output=True, text=True,
                       check=True)
    assert json.loads(r.stdout)["counts"] == round(1 / 3, 3)


def test_adjudicate_matches_by_id_and_flags_a_miscopied_prompt(tmp_path):
    a = v3([{"role": ["knock"], "count": [1, 1]}])
    a.update(prompt="invented knock", id="b3-001")
    b = {**a, "prompt": "invented knock."}
    fa, fb = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    fa.write_text(json.dumps(a) + "\n")
    fb.write_text(json.dumps(b) + "\n")
    assert not check_row(a)
    r = subprocess.run([PY, str(ROOT / "scripts" / "adjudicate_labels.py"), "compare", str(fa), str(fb),
                        "--out", str(tmp_path / "o")], capture_output=True, text=True, check=True)
    rep = json.loads(r.stdout)
    assert rep["rows"] == 1 and rep["missing_in_b"] == 0 and rep["disagreement_classes"] == {"defect": 1}


def test_conformance_compare_and_merge(tmp_path):
    """Two conformance readers per merged batch, a third settles (all rows invented)."""
    def row(i, sounds, **kw):
        r = v3(sounds, **kw)
        r.update(prompt=f"invented prompt {i}", id=f"b3-{i:03d}")
        return r

    k1 = {"role": ["knock"], "count": [1, 1]}
    merged = [row(1, [k1]),
              row(2, [{"role": ["glass_break"], "count": [1, 1]}]),
              row(3, [{"role": ["footsteps"], "force": ["low"], "count": [1, 1]}]),
              # an alt that replaces sounds and inherits the base order: the A2 defect
              row(4, [k1, {"role": ["wood_creak"], "count": [1, 1]}], order=[[0, 1]],
                  alt=[{"sounds": [k1, {"role": ["door_open_creak"], "count": [1, 1]}]}])]
    assert check_row(merged[3]) and not any(check_row(r) for r in merged[:3])
    fixed4 = json.loads(json.dumps(merged[3]))
    fixed4["alt"][0]["order"] = [[0, 1]]
    vlow = {**merged[2], "sounds": [{"role": ["footsteps"], "force": ["vlow"], "count": [1, 1]}]}
    u = lambda r: {"id": r["id"], "verdict": "unchanged"}  # noqa: E731
    c = lambda r, rul: {"id": r["id"], "verdict": "changed", "label": r, "rulings": [rul]}  # noqa: E731
    r1 = [u(merged[0]), u(merged[1]), c(vlow, "16 B4"), c(fixed4, "16 A2")]
    r2 = [u(merged[0]), u(merged[1]), u(merged[2]), c(fixed4, "16 A2")]
    fm, f1, f2 = tmp_path / "m.jsonl", tmp_path / "r1.jsonl", tmp_path / "r2.jsonl"
    for f, rows in ((fm, merged), (f1, r1), (f2, r2)):
        f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    script = str(ROOT / "scripts" / "adjudicate_labels.py")
    r = subprocess.run([PY, script, "conform-compare", str(fm), str(f1), str(f2), "--out", str(tmp_path / "o")],
                       capture_output=True, text=True, check=True)
    rep = json.loads(r.stdout)
    assert (rep["agree unchanged"], rep["agree changed"], rep["differ"]) == (2, 1, 1)
    differ = [json.loads(ln) for ln in open(tmp_path / "o" / "differ.jsonl")]
    assert [d["line"] for d in differ] == [3] and differ[0]["classes"] == ["force one step apart"]
    # a reader who calls the A2 row unchanged keeps the defect: that row differs
    r2bad = r2[:3] + [u(merged[3])]
    f2.write_text("".join(json.dumps(x) + "\n" for x in r2bad))
    r = subprocess.run([PY, script, "conform-compare", str(fm), str(f1), str(f2), "--out", str(tmp_path / "o2")],
                       capture_output=True, text=True, check=True)
    d2 = [json.loads(ln) for ln in open(tmp_path / "o2" / "differ.jsonl")]
    assert [d["line"] for d in d2] == [3, 4] and d2[1]["classes"] == ["defect"]
    # the settler keeps row 3 as it is
    settled = tmp_path / "s.jsonl"
    settled.write_text(json.dumps(u(merged[2])) + "\n")
    out = tmp_path / "final.jsonl"
    r = subprocess.run([PY, script, "conform-merge", str(fm), str(tmp_path / "o" / "agree.jsonl"), str(settled),
                        "--out", str(out)], capture_output=True, text=True, check=True)
    assert json.loads(r.stdout.splitlines()[-1]) == {"rows": 4, "changed": 1, "defects": 0}
    final = [json.loads(ln) for ln in open(out)]
    assert final[:3] == merged[:3] and final[3] == fixed4 and not any(check_row(x) for x in final)
    assert open(str(out) + ".changes.tsv").read().splitlines()[1:] == ["4\tb3-004\t16 A2"]
    # a missing settled row fails the merge
    settled.write_text("")
    r = subprocess.run([PY, script, "conform-merge", str(fm), str(tmp_path / "o" / "agree.jsonl"), str(settled),
                        "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 1 and "m.jsonl:3: no conformance line" in r.stdout


def test_conformance_compare_keeps_tags(tmp_path):
    """LABELLING.md 17.94: a tag change is a change and the compare keeps tags (rows invented)."""
    def row(i, tags):
        r = v3([{"role": ["knock"], "count": [1, 1]}], tags=tags)
        r.update(prompt=f"invented prompt {i}", id=f"b3-{i:03d}")
        return r

    merged = [row(1, ["blind", "rule_gap"]), row(2, ["blind"]), row(3, ["blind", "rule_gap"])]
    untag = lambda r: {**r, "tags": ["blind"]}  # noqa: E731
    u = lambda r: {"id": r["id"], "verdict": "unchanged"}  # noqa: E731
    c = lambda r: {"id": r["id"], "verdict": "changed", "label": r, "rulings": ["17.94"]}  # noqa: E731
    # row 1: both readers remove the tag (agreed tag-only change); row 2: both unchanged;
    # row 3: one reader removes the tag, the other keeps it (differ, class "tags differ")
    r1 = [c(untag(merged[0])), u(merged[1]), c(untag(merged[2]))]
    r2 = [c(untag(merged[0])), u(merged[1]), u(merged[2])]
    fm, f1, f2 = tmp_path / "m.jsonl", tmp_path / "r1.jsonl", tmp_path / "r2.jsonl"
    for f, rows in ((fm, merged), (f1, r1), (f2, r2)):
        f.write_text("".join(json.dumps(x) + "\n" for x in rows))
    script = str(ROOT / "scripts" / "adjudicate_labels.py")
    r = subprocess.run([PY, script, "conform-compare", str(fm), str(f1), str(f2), "--out", str(tmp_path / "o")],
                       capture_output=True, text=True, check=True)
    rep = json.loads(r.stdout)
    assert (rep["agree unchanged"], rep["agree changed"], rep["differ"]) == (1, 1, 1)
    agree = [json.loads(ln) for ln in open(tmp_path / "o" / "agree.jsonl")]
    assert agree[0]["verdict"] == "changed" and agree[0]["label"]["tags"] == ["blind"]
    differ = [json.loads(ln) for ln in open(tmp_path / "o" / "differ.jsonl")]
    assert [d["line"] for d in differ] == [3] and differ[0]["classes"] == ["tags differ"]
    # the settler keeps the tag on row 3; the merged file carries the agreed and settled tags
    settled = tmp_path / "s.jsonl"
    settled.write_text(json.dumps(u(merged[2])) + "\n")
    out = tmp_path / "final.jsonl"
    r = subprocess.run([PY, script, "conform-merge", str(fm), str(tmp_path / "o" / "agree.jsonl"), str(settled),
                        "--out", str(out)], capture_output=True, text=True, check=True)
    assert json.loads(r.stdout.splitlines()[-1]) == {"rows": 3, "changed": 1, "defects": 0}
    assert [x["tags"] for x in map(json.loads, open(out))] == [["blind"], ["blind"], ["blind", "rule_gap"]]


def test_touch_lists_rows_and_splice_puts_a_subset_back(tmp_path):
    rows = [v3([{"role": ["knock"], "count": [1, 1]}], space=["kitchen"]),
            v3([{"role": ["footsteps"], "force": ["low"], "count": [1, 1]}], tags=["t", "rule_gap"]),
            v3([{"role": ["knock"], "count": [2, 4]}], optional=[{"role": ["unknown"], "kind": ["voice"]}])]
    for i, r in enumerate(rows, 1):
        r.update(prompt=f"invented prompt {i}" + (" upstairs" if i == 1 else ""), id=f"b3-{i:03d}")
    f = tmp_path / "m.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    script = str(ROOT / "scripts" / "adjudicate_labels.py")

    def run(*a):
        out = subprocess.run([PY, script, "touch", str(f), *a], capture_output=True, text=True, check=True).stdout
        return [ln.split("\t")[1] for ln in out.splitlines()[:-1]]

    assert run("--role", "knock") == ["b3-001", "b3-003"]
    assert run("--prompt", "upstairs") == ["b3-001"]
    assert run("--field", "force=low") == ["b3-002"] and run("--field", "space") == ["b3-001"]
    assert run("--tag", "rule_gap") == ["b3-002"] and run("--unknown-optional") == ["b3-003"]
    assert run("--role", "knock", "--field", "space=kitchen") == ["b3-001"]
    out = subprocess.run([PY, script, "touch", str(f), "--role", "knock", "--out", str(tmp_path / "s.jsonl")],
                         capture_output=True, text=True, check=True).stdout
    assert "invented" not in out  # never a prompt
    sub = [json.loads(ln) for ln in open(tmp_path / "s.jsonl")]
    sub[0]["sounds"][0]["count"] = [2, 2]
    (tmp_path / "s.jsonl").write_text(json.dumps(sub[0]) + "\n")
    r = subprocess.run([PY, script, "splice", str(f), str(tmp_path / "s.jsonl"), "--out", str(tmp_path / "o.jsonl")],
                       capture_output=True, text=True)
    rep = json.loads(r.stdout.splitlines()[-1])
    assert rep["rows"] == 3 and rep["replaced"] == 1
    from check_labels import label_defects
    assert rep["defects"] == sum(len(label_defects(x)) for x in rows[1:])  # splice re-checks every row
    assert run("--id", "b3-002", "--id", "b3-003") == ["b3-002", "b3-003"]
    assert run("--role", "footsteps,knock", "--count", "2,4") == ["b3-003"] and run("--role", "knock", "--count", "1,1") == ["b3-001"]
    assert run("--role", "footsteps", "--count", "2,4") == []  # role and count on the same sound
    assert run("--mixed-kind") == [] and run("--multi-kind") == [] and run("--alt-field", "bed") == []
    got = [json.loads(ln) for ln in open(tmp_path / "o.jsonl")]
    assert got[0]["sounds"][0]["count"] == [2, 2] and got[1:] == rows[1:]


def test_check_labels_writes_the_labeler_tables(tmp_path):
    out = tmp_path / "t.json"
    subprocess.run([PY, str(ROOT / "scripts" / "check_labels.py"), "--tables", str(out)], check=True)
    t = json.loads(out.read_text())
    assert {"EVENT_ROLES", "MOOD_WORDS", "PLACE_WORDS_READ", "SPACES", "BEDS"} <= set(t) and "none" in t["BEDS"]
    # the final rulings' lists (LABELLING.md section 16)
    assert {"ROLE_KIND", "ACTION_KIND", "SIZE_WORDS", "FORCE_WORDS", "ONE_SHOT_VERBS", "REPEAT_VERBS", "HEDGES",
            "STRENGTHENERS", "BED_EVENT", "ROLE_OWN_MATERIAL"} <= set(t)
    assert set(t["ROLE_KIND"]) == set(t["EVENT_ROLES"]) - {"act"} and set(t["ACTION_KIND"]) == set(t["ACTIONS"])
    k = t["ROLE_KIND"]
    assert k["footsteps"] == k["fire_crackle"] == k["rain_on_roof"] == k["hooves"] == "continuous"  # hooves: 17.62
    assert k["knock"] == k["wave_crash"] == k["thunder"] == k["whoosh"] == "hit"  # whoosh: 17.62
    assert t["ACTION_KIND"]["stir"] == "continuous" and t["ACTION_KIND"]["creak"] == "hit"
    assert all(t["BED_EVENT"][b] in t["EVENT_ROLES"] and b in t["BEDS"] for b in t["BED_EVENT"])
    assert set(t["SIZE_WORDS"]) == set(t["FORCE_WORDS"]) == {"vlow", "low", "high", "vhigh"}
    assert not set(t["ONE_SHOT_VERBS"]) & set(t["REPEAT_VERBS"])


# ------------------------------------------------------------------ final rulings (LABELLING.md section 16)


def test_a_duration_bound_passes_every_allowed_value():
    # "under 2 seconds" (invented) -> [0, 2]; "at least 3 s" -> [3, null]; "about 2 s" stays a number
    under = v3([{"role": ["knock"], "count": [1, 1]}], duration=[0, 2])
    for d, want in ((0.3, True), (1.0, True), (2.0, True), (2.3, False)):
        assert score(under, spec([ev("knock", t=0.1, dur=0.2)], duration=d))["duration"] is want
    least = v3([{"role": ["knock"], "count": [1, 1]}], duration=[3, None])
    assert score(least, spec([ev("knock")], duration=9.0))["duration"]
    assert not score(least, spec([ev("knock")], duration=2.9))["duration"]
    assert score(v3([{"role": ["knock"], "count": [1, 1]}], duration=2), spec([ev("knock")], duration=2.4))["duration"]
    assert not check_row(under) and not check_row(least)
    for bad in ([2, 1], [0, None], [-1, 2], [1], "2", [1, "3"]):
        assert check_row(v3([{"role": ["knock"], "count": [1, 1]}], duration=bad)), bad


def test_an_alt_that_replaces_ordered_sounds_restates_order():
    # A2: "a knock, then a creak" (invented) with an alt reading of the sounds
    s = [{"role": ["knock"], "count": [1, 1]}, {"role": ["wood_creak"], "count": [1, 1]}]
    alt_sounds = [{"role": ["door_open_creak"], "count": [1, 1]}]
    errs = check_row(v3(s, order=[[0, 1]], alt=[{"sounds": alt_sounds}]))
    assert any("restate order" in e for e in errs)
    assert not check_row(v3(s, order=[[0, 1]], alt=[{"sounds": alt_sounds, "order": []}]))
    assert not check_row(v3(s, order=[[0, 1]], alt=[{"bed": ["night"]}]))  # not replacing sounds: inherits
    assert not check_row(v3(s, alt=[{"sounds": alt_sounds}]))  # no base order: nothing to restate


def test_long_scene_label():
    # L1-L5: 16 wanted sounds, an order chain between neighbouring groups, over-limit sounds in optional
    from orb.score import EVENT_ROLES

    roles = [r for r in EVENT_ROLES if r not in ("act", "unknown")]
    keep, over = roles[:16], roles[16:18]
    sounds = [{"role": [r], "count": [1, 1]} for r in keep]
    order = [[i, i + 1] for i in range(len(sounds) - 1)]
    row = v3(sounds, order=order, optional=over, tags=["over_limit"])
    assert not check_row(row)
    evs = [ev(r, t=0.2 * k + 0.1, dur=0.1) for k, r in enumerate(keep)]
    assert score(row, spec(evs, duration=6.0))["all"]
    assert not score(row, spec(evs[1:] + [ev(keep[0], t=5.0, dur=0.1)], duration=6.0))["order"]
    heavy = v3([{"role": [r], "count": [2, 4]} for r in keep], tags=["over_limit"])
    assert any("over" in e for e in check_row(heavy))  # lower bounds over 16: lower the largest first (L4)


def test_eval_scores_stored_specs_without_weights(tmp_path):
    rows = [v3([{"role": ["knock"], "count": [1, 1]}], tags=["a"]),
            {"prompt": "invented old", "roles": {"knock": [1, 1]}, "texture": ["room_cold"], "tags": ["b"]}]
    rows[0]["prompt"] = "invented new"
    data = tmp_path / "d.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    s = spec([ev("knock")])
    out = tmp_path / "o.jsonl"
    out.write_text("".join(json.dumps({"route": "raw", "prompt": r["prompt"], "caption": r["prompt"],
                                       "spec": spec_to_dict(s)}) + "\n" for r in rows))
    r = subprocess.run([PY, str(ROOT / "scripts" / "eval_freetext.py"), "--data", str(data), "--specs", str(out),
                        "--planner", "nowhere.pt", "--by-tag", "--detail"], capture_output=True, text=True, check=True)
    summary = json.loads(r.stdout)
    assert summary["raw/all"]["pass"] == 1.0
    assert summary["raw/by_tag/checks"]["a"]["fields"] == "1/1" and "fields" not in summary["raw/by_tag/checks"]["b"]


def test_relabel_converts_an_old_row_mechanically():
    import relabel_v3

    old = {"prompt": "invented: two loud knocks and a dog", "roles": {"knock": [2, 2]}, "optional": ["wood_creak"],
           "accept": {"knock": ["door_knock"]}, "texture": ["none", "room_cold"], "mood": None, "intensity": "loud",
           "duration": None, "tags": ["count"], "unknown": ["dog"],
           "alt": [{"texture": ["night"]}], "v2_note": "invented note"}
    row = relabel_v3.convert(old)
    assert row["schema"] == 3 and row["tags"] == ["count"] and row["note"] == "invented note"
    assert row["sounds"] == [{"role": ["knock", "door_knock"], "count": [2, 2], "force": ["high"]},
                             {"role": ["unknown"], "kind": ["other"], "count": [1, 1]}]
    assert row["bed"] == ["none", "room_cold"] and row["alt"] == [{"bed": ["night"]}]
    assert relabel_v3.apply(row, {"sounds": [], "note": None})["sounds"] == [] and "note" not in relabel_v3.apply(row, {"note": None})


@pytest.mark.parametrize("name", ["freetext_eval", "freetext_blind", "freetext_blind_v2", "feedback_eval"])
def test_the_v3_label_files_are_clean_and_line_up_with_their_sources(name):
    import relabel_v3

    path = ROOT / "data" / f"{name}_v3labels.jsonl"
    if not path.exists():
        pytest.skip("not built")
    rows = [json.loads(ln) for ln in open(path)]
    src = [json.loads(ln) for ln in open(ROOT / "data" / f"{relabel_v3.SETS[name][0]}.jsonl")]
    assert [r["prompt"] for r in rows] == [r["prompt"] for r in src]
    assert all(r["schema"] == 3 and not check_row(r) for r in rows)


def test_check_labels_takes_an_unknown_possibility_and_an_over_limit_act_in_optional(tmp_path):
    """LABELLING.md 17.29 and 17.30: the label checker and the rule agree; the scorer is unchanged."""
    from check_labels import label_defects

    maybe = v3([{"role": ["knock"], "count": [1, 1]}],
               optional=[{"role": ["unknown"], "kind": ["animal"]},  # "a knock, maybe a dog" (invented)
                         {"role": ["act"], "action": ["drop"], "obj": ["cup"]},  # a 17th act (L3)
                         "wind_gust"])
    assert label_defects(maybe) == []
    assert [e for e in check_row(maybe) if "cannot be optional" in e]  # the frozen shared checker still says it
    bad = v3([{"role": ["knock"], "count": [1, 1]}],
             optional=[{"role": ["unknown"], "kind": ["animal"], "count": [1, 1]}, "act",
                       {"role": ["unknown"], "kind": ["bird"]}])
    errs = label_defects(bad)
    assert any("optional[0]: an optional sound has no count" in e for e in errs)
    assert any("optional[1]: 'act' is not a named role" in e for e in errs)
    assert any("optional[2].kind" in e for e in errs)
    alt = v3([{"role": ["knock"], "count": [1, 1]}], alt=[{"optional": [{"role": ["unknown"], "kind": ["voice"]}]}])
    assert label_defects(alt) == []
    f = tmp_path / "m.jsonl"
    f.write_text(json.dumps(maybe) + "\n" + json.dumps(bad) + "\n")
    out = subprocess.run([PY, str(ROOT / "scripts" / "check_labels.py"), str(f)], capture_output=True, text=True)
    assert out.returncode == 1 and f"{f}:1:" not in out.stdout and f"{f}:2:" in out.stdout
    assert out.stdout.strip().endswith("2 rows (2 v3), 1 with defects")
    t = check_labels_tables(tmp_path)
    assert {"hit", "lock", "pass"} <= set(t["ONE_SHOT_VERBS"]) and {"tick", "clank", "chime"} <= set(t["REPEAT_VERBS"])
    assert not set(t["ONE_SHOT_VERBS"]) & set(t["REPEAT_VERBS"])
    rows = [v3([{"role": ["water_drop", "dripping_tap"], "count": [1, 4]}], id="x1"),
            v3([{"role": ["unknown"], "kind": ["machine", "other"], "count": [1, 1]}], id="x2"),
            v3([{"role": ["fire_crackle"], "count": [1, 1]}], alt=[{"sounds": [], "bed": ["fire"]}], id="x3")]
    g = tmp_path / "k.jsonl"
    g.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def touch(*a):
        out = subprocess.run([PY, str(ROOT / "scripts" / "adjudicate_labels.py"), "touch", str(g), *a],
                             capture_output=True, text=True, check=True).stdout
        return [ln.split("\t")[1] for ln in out.splitlines()[:-1]]
    assert touch("--mixed-kind") == ["x1"] and touch("--multi-kind") == ["x2"]
    assert touch("--alt-field", "bed=fire") == ["x3"] and touch("--alt-field", "bed=campfire") == []
    assert touch("--null", "rate") == []
    g.write_text(json.dumps(v3([{"role": ["footsteps"], "count": [1, 1], "rate": ["low", None]}], id="x4")) + "\n")
    assert touch("--null", "rate") == ["x4"] and touch("--null", "force") == []


def check_labels_tables(tmp_path):
    out = tmp_path / "t.json"
    subprocess.run([PY, str(ROOT / "scripts" / "check_labels.py"), "--tables", str(out)], check=True)
    return json.loads(out.read_text())


def test_label_tables_carry_the_training_data_rulings(tmp_path):
    """LABELLING.md 17.61, 17.62, 17.65, 17.66: home beds as the scorer reads them, the counting
    kind, the role-noun table and the code-versus-act table; the scorer and vocabulary are unchanged."""
    from orb import labelscore, semantics
    t = check_labels_tables(tmp_path)
    hb = t["HOME_BED"]
    assert {r: hb[r] for r in ("engine_rev", "hail", "rain_on_roof", "wind_howl", "wind_whistle", "trees_rustle")} == {
        "engine_rev": "traffic", "hail": "rain", "rain_on_roof": "rain", "wind_howl": "wind",
        "wind_whistle": "wind", "trees_rustle": "forest"}
    assert all(hb[r] == labelscore.home_bed(r) for r in hb)  # one definition: what the scorer accepts
    k = t["ROLE_KIND"]
    assert [k[r] for r in ("whoosh", "swell", "noise_sweep")] == ["hit"] * 3
    assert all(k[r] == "continuous" for r in ("hooves", "coins_jingle", "microwave_beep", "drill", "hammer_nail",
                                               "skateboard_roll", "ping_pong", "bouncing_ball"))
    assert all(k[r] == "hit" for r in ("toilet_flush", "shell_drop", "car_pass", "sliding_door", "door_open_creak"))
    assert set(t["ROLE_OWN_NOUN"]) == set(labelscore.ROLE_OWN_MATERIAL)
    assert all(n in semantics.OBJECTS for n in ("door", "cup", "book", "ball", "coin", "bottle", "chair", "cabinet"))
    for role, (action, obj) in t["CODE_ACT"].items():
        assert role in t["EVENT_ROLES"] and action in semantics.ACTIONS and obj in semantics.OBJECTS
