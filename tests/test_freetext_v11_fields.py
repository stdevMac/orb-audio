"""The v11 GenMode writes the frozen fields (LABELLING.md); every example is invented."""

from __future__ import annotations

import pytest

from orb import freetext as ft
from orb import lexicon_v11 as lx
from orb.freetext import LEGACY, V11, Intent, Item
from orb.grammar import event_style
from orb.semantics import LEGACY_EXACT


def _spec(items, mode=V11, texture=ft.NO_BED, **kw):
    return ft.compose(Intent([items] if isinstance(items, list) else items, texture, "neutral", **kw), mode)


def _gaps(spec, role):
    ts = sorted(e.t for e in spec.events if e.role == role)
    return [round(b - a, 3) for a, b in zip(ts, ts[1:])]


def test_soft_and_loud_set_force_and_keep_the_gain():
    # "a quiet knock" / "a very loud knock"
    base = _spec([Item("knock")]).events[0]
    for lv, want in lx.INTENSITY_FORCE.items():
        e = _spec([Item("knock", level=lv)]).events[0]
        assert e.force == want and e.gain_db == pytest.approx(base.gain_db)
    assert _spec([Item("knock", level="soft")], LEGACY).events[0].force is None


def test_speed_word_on_a_run_is_rate_and_scales_spacing():
    # "four quick knocks" -> RATE high, spacing x0.6; "four slow knocks" -> RATE low, x1.5
    plain = _gaps(_spec([Item("knock", 4)]), "knock")
    for length, rate in (("quick", "high"), ("long", "low")):
        spec = _spec([Item("knock", 4, length=length)])
        assert {e.rate for e in spec.events} == {rate}
        got = _gaps(spec, "knock")
        assert got == pytest.approx([g * lx.RATE_SPACING[rate] for g in plain], abs=0.011)
        # duration of each hit is the role's own: a speed word is not a length
        assert {e.dur for e in spec.events} == {e.dur for e in _spec([Item("knock", 4)]).events}


def test_explicit_rate_very_fast():
    # "a very rapid burst of six taps on a table"
    it = Item("act", 6, action="tap", obj="table", rate="vhigh")
    spec = _spec([it])
    assert len(spec.events) == 6 and {e.rate for e in spec.events} == {"vhigh"}
    base = _gaps(_spec([Item("act", 6, action="tap", obj="table")]), "act")
    assert _gaps(spec, "act") == pytest.approx([g * 0.4 for g in base], abs=0.011)


def test_length_word_on_one_hit_changes_duration_only():
    # "a short whoosh" / "a long drawn-out creak"
    for role in ("whoosh", "wood_creak"):
        d0 = event_style(role)[3]
        for length, k in lx.LENGTH_SCALE.items():
            e = _spec([Item(role, length=length)]).events[0]
            assert e.dur == pytest.approx(d0 * k, abs=0.011) and e.rate is None, (role, length)


def test_rate_on_a_single_hit_is_an_error():
    with pytest.raises(ValueError):
        _spec([Item("knock", rate="high")])


def test_legacy_exact_address_becomes_the_legacy_role():
    # "a glass breaking" written as an act address -> glass_break, no fields
    for (action, obj, mat), role in LEGACY_EXACT.items():
        e = _spec([Item("act", action=action, obj=obj, material=mat)]).events[0]
        assert e.role == role and e.action is None and e.obj is None and e.material is None


def test_act_keeps_its_address():
    # "a metal pan dropped on a tiled floor"
    e = _spec([Item("act", action="drop", obj="pan", material="metal", on="ceramic")]).events[0]
    assert (e.role, e.action, e.obj, e.material, e.on) == ("act", "drop", "pan", "metal", "ceramic")


def test_named_role_drops_its_own_material():
    # "a knock on a metal door" keeps metal; "glass breaking" drops glass
    assert _spec([Item("knock", material="metal")]).events[0].material == "metal"
    assert _spec([Item("glass_break", material="glass")]).events[0].material is None


def test_unknown_mention_is_an_unknown_event_and_negation_is_nothing():
    # "a knock, and a dog barking" / "a knock, no music"
    intent = Intent([[Item("knock")]], ft.NO_BED, "neutral",
                    words={"unsupported": [{"text": "a dog barking", "label": "dog", "negated": False}]})
    spec = ft.label("a knock, and a dog barking", intent, V11)
    unk = [e for e in spec.events if e.role == "unknown"]
    assert len(unk) == 1 and unk[0].kind == "animal" and unk[0].force is None
    neg = Intent([[Item("knock")]], ft.NO_BED, "neutral",
                 words={"unsupported": [{"text": "music", "label": "music", "negated": True}]})
    assert [e.role for e in ft.label("a knock, no music", neg, V11).events] == ["knock"]
    assert [e.role for e in ft.label("a knock, and a dog barking", intent, LEGACY).events] == ["knock"]


def test_new_roles_have_a_home_and_hiss_is_dry():
    for role, bed in lx.NEW_HOME.items():
        assert ft.HOME[role] == bed
    assert "hiss" in ft.DRY and "unknown" in ft.DRY


def test_cap_is_sixteen_and_never_cut():
    # "sixteen knocks" fits; seventeen raises
    assert len(_spec([Item("knock", 16)]).events) == 16
    assert ft.n_events(Intent([[Item("knock", 16)]], ft.NO_BED, "neutral"), V11) == 16
    with pytest.raises(ValueError):
        _spec([Item("knock", 17)])
    with pytest.raises(ValueError):  # legacy keeps its cap of 8
        _spec([Item("knock", 9)], LEGACY)


def test_long_scene_of_twelve_events():
    # "a door creaks, footsteps, three knocks, a zipper, a spray, ..., rain on the roof"
    steps = [[Item("door_open_creak")], [Item("footsteps")], [Item("knock", 3)], [Item("zipper")], [Item("spray")],
             [Item("act", 2, action="tap", obj="cup")], [Item("hand_clap", 2)], [Item("rain_on_roof")]]
    spec = ft.compose(Intent(steps, "rain", "neutral"), V11)
    assert 9 <= len(spec.events) <= 16
    assert all(0 <= e.t < spec.duration for e in spec.events)


def test_motion_and_bed_level():
    # "a car passing left to right in light rain"
    spec = ft.compose(Intent([[Item("car_pass", motion="pass_lr")]], "rain", "neutral", bed_level="low"), V11)
    assert spec.events[0].motion == "pass_lr" and spec.bed_level == "low"
    with pytest.raises(ValueError):
        ft.compose(Intent([[Item("knock")]], ft.NO_BED, "neutral", bed_level="low"), V11)


def test_legacy_ignores_the_new_fields():
    spec = ft.compose(Intent([[Item("knock", level="soft")]], ft.NO_BED, "neutral", bed_level="low"), LEGACY)
    assert spec.bed_level is None and spec.events[0].force is None
