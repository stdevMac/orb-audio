"""The resolver's lookup chain, quality, level controls and force trim (review C1-C8)."""

from __future__ import annotations

import numpy as np
import pytest

from orb.render import engines
from orb.render import resolve as rs
from orb.score import Event
from orb.semantics import ACTIONS, LEVELS, MODIFIERS

SR = 48000


def _ev(role="act", **kw):
    return Event(0.5, role, kw.pop("dur", 0.3), apex=0.5, **kw)


def _rows(*extra: rs.Row) -> dict[str, rs.Row]:
    rows = dict(rs.table())
    for r in extra:
        rows[r.key] = r
    return rows


def _all_candidate() -> dict[str, rs.Row]:
    """The table with every row demoted to candidate, for testing legacy/stand-in fallback rules."""
    return {k: rs.Row(r.key, r.candidate, "candidate", r.stand_in, r.note) for k, r in rs.table().items()}


# core presets stand in for the engine packages, which this build does not have
EV_PRESET, TX_PRESET = "core/glass_clink", "core/fan"


def test_core_presets_used_here_exist():
    p = engines.engine("core").PRESETS
    assert p["glass_clink"].get("kind", "event") == "event"
    assert p["fan"].get("kind", "event") == "texture"


# ---------------------------------------------------------------- C1 / C2 / C3


def test_material_is_filled_from_the_object():
    res = rs.resolve_event(_ev(action="drop", obj="coin"), _all_candidate())
    assert res.address == "act:drop/coin/metal"
    assert res.via == "legacy" and res.sound == "coin_drop" and res.quality == "exact"
    assert res.ignored == ()  # the filled material is not "said", so not reported either


def test_exact_legacy_address_and_on_reported():
    res = rs.resolve_event(_ev(action="drop", obj="coin", on="wood"), _all_candidate())
    assert res.sound == "coin_drop" and res.quality == "exact" and res.ignored == ("on",)


def test_live_active_solids_rows_resolve_to_engine():
    res = rs.resolve_event(_ev(action="drop", obj="coin"))
    assert res.via == "engine" and res.sound == "solids/drop_coin" and res.quality == "exact"
    res2 = rs.resolve_event(_ev(action="hit", obj="table", material="wood"))
    assert res2.via == "engine" and res2.sound == "solids/hit_wood_table" and res2.quality == "exact"


def test_engine_row_at_the_exact_address_wins():
    rows = _rows(rs.Row("act:drop/coin/metal/wood", EV_PRESET, "active"))
    res = rs.resolve_event(_ev(action="drop", obj="coin", on="wood"), rows)
    assert res.via == "engine" and res.sound == EV_PRESET and res.quality == "exact" and "on" not in res.ignored


def test_same_object_other_material_is_family():
    rows = _rows(rs.Row("act:hit/cup/glass", EV_PRESET, "active"))
    res = rs.resolve_event(_ev(action="hit", obj="cup", material="metal"), rows)
    assert res.via == "engine" and res.row == "act:hit/cup/glass" and res.quality == "family"
    assert "material" in res.ignored and "obj" not in res.ignored


def test_same_material_other_object_is_family():
    rows = _rows(rs.Row("act:hit/pan/metal", EV_PRESET, "active"))
    res = rs.resolve_event(_ev(action="hit", obj="pipe", material="metal"), rows)
    assert res.via == "engine" and res.row == "act:hit/pan/metal" and res.quality == "family"
    assert "obj" in res.ignored and "material" not in res.ignored


def test_related_action_is_nearest():
    rows = _rows(rs.Row("act:rattle/box/cardboard", EV_PRESET, "active"))
    res = rs.resolve_event(_ev(action="shake", obj="box"), rows)
    assert res.via == "engine" and res.row == "act:rattle/box/cardboard" and res.quality == "nearest"


def test_an_engine_at_a_later_step_beats_a_stand_in_at_an_earlier_one():
    # act:hit/-/wood has a stand-in (knock); an active same-material row elsewhere wins
    rows = _rows(rs.Row("act:hit/plank/wood", EV_PRESET, "active"))
    res = rs.resolve_event(_ev(action="hit", material="wood"), rows)
    assert res.via == "engine" and res.row == "act:hit/plank/wood"


def test_stand_ins_then_the_action_then_silence():
    cand = _all_candidate()
    res = rs.resolve_event(_ev(action="hit", material="wood"), cand)
    assert res.via == "stand_in" and res.row == "act:hit/-/wood" and res.quality == "nearest"
    res = rs.resolve_event(_ev(action="tap", material="paper"), cand)
    assert res.via == "stand_in" and res.row == "act:tap" and res.quality == "nearest"
    rows = {k: v for k, v in cand.items() if k != "act:tap"}
    res = rs.resolve_event(_ev(action="tap", material="paper"), rows)
    assert res.via == "silence" and res.quality == "none"


def test_the_action_engine_row_beats_its_silence():
    # step 5 as an engine: an active bare act:<action> row renders before silence
    assert rs.resolve_event(_ev(action="stir")).via == "silence"
    rows = _rows(rs.Row("act:stir", EV_PRESET, "active"))
    res = rs.resolve_event(_ev(action="stir", obj="cup", material="paper"), rows)
    assert res.via == "engine" and res.row == "act:stir" and res.quality == "nearest"


def test_a_related_action_beats_the_action_stand_in():
    # crack/cup/glass: no crack row says cup or glass; break/cup/glass is the legacy
    # role "glass_break" (the action's own stand-in would be branch_snap)
    res = rs.resolve_event(_ev(action="crack", obj="cup", material="glass"))
    assert res.via == "legacy" and res.sound == "glass_break" and res.quality == "nearest"
    assert res.row == "act:break/cup/glass" and res.ignored == ()


def test_an_exact_address_stand_in_beats_a_sibling_legacy_role():
    # drop/cutlery/metal has its own stand-in; drop/coin/metal (coin_drop) is only a sibling
    cand = _all_candidate()
    res = rs.resolve_event(_ev(action="drop", obj="cutlery"), cand)
    assert res.via == "stand_in" and res.sound == "cutlery_clink" and res.row == "act:drop/cutlery/metal"
    # a sibling's legacy role, where the exact address has no stand-in: family
    res = rs.resolve_event(_ev(action="drop", obj="lid", material="metal"),
                           {k: v for k, v in cand.items() if k != "act:drop/lid/metal"})
    assert res.via == "legacy" and res.sound == "coin_drop" and res.quality == "family"


def test_related_pairs():
    assert rs.related_actions("shake") == ["rattle"]
    assert rs.related_actions("scrape") == ["scratch", "rub", "drag", "slide"]
    assert rs.related_actions("hit") == ["tap", "knock", "place", "clink"]
    assert rs.related_actions("crumple") == ["rustle"]
    assert rs.related_actions("open") == []


def test_quality_on_every_path_and_in_the_report():
    assert rs.resolve_event(_ev("unknown", kind="voice")).quality == "none"
    assert rs.resolve_bed("cafe").quality in ("nearest", "none", "exact")
    assert rs.resolve_bed("rain").quality == "exact"
    for a in ACTIONS:
        assert rs.resolve_event(_ev(action=a)).quality in rs.QUALITIES
    from orb.api import dict_to_spec
    from orb.tools import validate_spec

    v = validate_spec({"duration": 3.0, "texture": "cafe", "mood": "neutral",
                       "events": [{"role": "act", "t": 0.5, "action": "drop", "obj": "coin"}]})
    assert v["valid"], v["errors"]
    rep = rs.resolve_spec_report(dict_to_spec(v["spec"]))
    assert all("quality" in r for r in rep)
    assert {r["event"]: r["quality"] for r in rep}[0] == "exact"


# ---------------------------------------------------------------- C4 / C5 / C8


def test_level_controls_table():
    every = {"force": "high", "size": "low", "tone": "vhigh", "rate": "high", "pitch": "low"}
    # the first keyword per field, when every keyword is accepted
    assert rs.level_controls("core", every) == {"effort": 1.343, "size": 0.765, "hardness": 0.681,
                                                "rate": 1.4, "pitch": 0.85}
    # narrowed to what a texture preset takes: level for force, tilt for tone
    assert rs.level_controls("core", {"force": "low", "tone": "low", "rate": "high"},
                             frozenset({"level", "tilt", "rate"})) == {"level": 0.398, "tilt": -3.0, "rate": 1.4}
    assert rs.level_controls("core", every, hit=True).get("rate") is None  # a hit's rate is its event times
    assert rs.level_controls("liquids", {"force": "vhigh", "size": "high"}) == {"level": 2.613}  # no size keyword
    assert rs.level_controls("air", {"force": "low", "size": "vlow"}) == {"level": 0.398, "size": 0.703}
    with pytest.raises(TypeError):
        rs.level_controls("core", {"loudness": "high"})
    with pytest.raises(TypeError):
        rs.level_controls("nosuch", {"force": "high"})
    for eng, fields in rs.LEVEL_CONTROLS.items():
        assert eng in ("core", "solids", "granular", "liquids", "rotary", "air")
        for f, opts in fields.items():
            assert f in MODIFIERS and opts
            for kw, vals in opts:
                assert set(vals) == set(LEVELS) and all(isinstance(v, float) for v in vals.values())
                order = [vals[lv] for lv in ("vlow", "low", "high", "vhigh")]
                assert order == sorted(order), (eng, f, kw)  # monotone in the level


def test_core_takes_exactly_the_accepted_controls():
    rng = np.random.default_rng(0)
    for ref in (EV_PRESET, TX_PRESET):
        kws = rs.level_controls("core", {f: "high" for f in MODIFIERS}, rs.accepted(ref))
        assert kws
        x = engines.render(ref, SR // 4, SR, rng, **kws)
        assert np.isfinite(x).all()
    assert "rate" not in rs.accepted(EV_PRESET) and "effort" not in rs.accepted(TX_PRESET)
    with pytest.raises(TypeError):  # an event takes no rate
        engines.render(EV_PRESET, SR // 4, SR, rng, rate=1.4)
    with pytest.raises(TypeError):  # a texture takes no effort
        engines.render(TX_PRESET, SR // 4, SR, rng, effort=1.6)


def test_levels_reach_the_engine_as_numbers_by_preset():
    rows = _rows(rs.Row("role:fan", TX_PRESET, "active"), rs.Row("act:hit/cup/glass", EV_PRESET, "active"))
    tx = rs.resolve_event(_ev("fan", dur=1.0, force="high", rate="low", size="high", pitch="vhigh"), rows)
    acc = rs.accepted(TX_PRESET)
    want = rs.level_controls("core", {"force": "high", "rate": "low", "size": "high", "pitch": "vhigh"}, acc)
    assert dict(tx.controls) == want and want.get("level") == 1.585 and want.get("rate") == 0.7
    assert "force" not in tx.ignored and "size" not in tx.ignored  # size: a control, else a gain trim
    if "size" not in want:
        assert tx.trim_db == rs.SIZE_TRIM_DB["high"]
    ev = rs.resolve_event(_ev(action="hit", obj="cup", material="glass", force="vlow", tone="high"), rows)
    assert dict(ev.controls) == {"effort": 0.356, "hardness": 0.59}
    assert all(isinstance(v, float) for v in dict(ev.controls).values())
    assert ev.trim_db == 0.0 and "force" not in ev.ignored and "tone" not in ev.ignored


def test_engine_render_gets_the_numbers(monkeypatch):
    seen = {}

    def fake(ref, n, sr, rng, **controls):
        seen.update(controls)
        return np.ones((n, 2)) * 0.1

    rows = _rows(rs.Row("act:hit/cup/glass", EV_PRESET, "active"))
    monkeypatch.setattr(rs, "table", lambda: rows)
    monkeypatch.setattr(engines, "render", fake)
    rs.render_resolved_event(_ev(action="hit", obj="cup", material="glass", size="vhigh"), SR)
    assert seen == {"size": 1.708}


@pytest.mark.parametrize("level", LEVELS)
def test_force_is_a_trim_on_legacy_and_stand_in(level):
    leg = rs.resolve_event(_ev("click", dur=0.05, force=level, size="high"))
    assert leg.via == "legacy" and leg.trim_db == rs.FORCE_TRIM_DB[level] + rs.SIZE_TRIM_DB["high"]
    assert "force" not in leg.ignored and "size" not in leg.ignored
    assert rs.resolve_event(_ev("click", dur=0.05, size=level)).trim_db == rs.SIZE_TRIM_DB[level]
    st = rs.resolve_event(_ev(action="scrape", force=level))
    assert st.via == "stand_in" and st.trim_db == rs.FORCE_TRIM_DB[level] and "force" not in st.ignored


def test_force_trim_is_heard():
    base = rs.render_resolved_event(_ev("click", dur=0.05, motion="fade_in"), SR, seed=1)
    loud = rs.render_resolved_event(_ev("click", dur=0.05, motion="fade_in", force="vhigh"), SR, seed=1)
    assert np.allclose(loud, base * 10 ** (8.0 / 20.0))
    plain = rs.render_resolved_event(_ev(action="scrape"), SR, seed=1)
    soft = rs.render_resolved_event(_ev(action="scrape", force="vlow"), SR, seed=1)
    assert np.allclose(soft, plain * 10 ** (-14.0 / 20.0))


def test_rate_on_a_hit_kind_event_is_not_ignored():
    hit = rs.resolve_event(_ev(action="tap", rate="high"))
    assert "rate" not in hit.ignored
    cont = rs.resolve_event(_ev(action="shake", rate="high"))  # continuous, on a stand-in
    assert "rate" in cont.ignored
    assert "rate" not in rs.resolve_event(_ev("coin_drop", rate="high")).ignored  # its image is a drop (hit)
    assert "rate" in rs.resolve_event(_ev("click", dur=0.05, rate="high")).ignored  # no image: kind unknown


# ---------------------------------------------------------------- C6 / C7


def test_far_stand_ins_are_gone_and_render_silence():
    rows = rs.table()
    for a in rs.FAR_STAND_INS:
        r = rows[f"act:{a}"]
        assert r.stand_in == "" and r.status != "active", a  # an engine row, once proved, or silence
        res = rs.resolve_event(_ev(action=a))
        assert res.via in ("silence", "engine"), (a, res)
        assert res.sound != rs.FAR_STAND_INS[a].partition(":")[0]


def test_legacy_role_with_a_different_on_looks_up_the_act_address():
    ev = _ev("coin_drop", on="wood")
    res = rs.resolve_event(ev)  # nothing better yet: the legacy role, with `on` reported
    assert res.via == "legacy" and res.sound == "coin_drop" and res.address == "role:coin_drop"
    assert res.ignored == ("on",)
    rows = _rows(rs.Row("act:drop/coin/metal/wood", EV_PRESET, "active"))
    res = rs.resolve_event(ev, rows)
    assert res.via == "engine" and res.address == "act:drop/coin/metal/wood" and res.quality == "exact"
    assert res.ignored == ()


def test_legacy_role_with_a_different_material():
    res = rs.resolve_event(_ev("knock", material="metal"))
    assert res.via == "legacy" and res.sound == "knock" and res.ignored == ("material",)
    rows = _rows(rs.Row("act:knock/door/metal", EV_PRESET, "active"))
    res = rs.resolve_event(_ev("knock", material="metal"), rows)
    assert res.via == "engine" and res.address == "act:knock/door/metal"
    # a family row that does not say the metal is not better than the role itself
    rows = _rows(rs.Row("act:knock/door/wood", EV_PRESET, "active"))
    assert rs.resolve_event(_ev("knock", material="metal"), rows).sound == "knock"


def test_legacy_role_with_its_own_fields_is_itself():
    res = rs.resolve_event(_ev("coin_drop", obj="coin", material="metal"))
    assert res.via == "legacy" and res.sound == "coin_drop" and res.ignored == ()
    res = rs.resolve_event(_ev("wood_creak", obj="door"))  # creak/door/wood is door_open_creak
    assert res.via == "legacy" and res.sound == "door_open_creak" and res.quality == "exact"


def test_plain_legacy_with_motion_only_is_untouched():
    res = rs.resolve_event(_ev("click", dur=0.05, motion="pass_lr"))
    assert res.via == "legacy" and res.trim_db == 0.0 and res.controls == () and res.ignored == ()


def test_a_new_bed_in_loop_mode_is_its_stand_in_loop():
    # Loop mode (`orb.export`) has to reach a v11 bed through the resolver.
    from dataclasses import replace

    from orb.render.texture import render_texture
    from orb.score import Texture

    res = rs.resolve_bed("cafe")
    if res.via != rs.STAND_IN:
        pytest.skip("cafe is rendered by an engine preset")
    tx = Texture(0.0, 1.0, "cafe", gain_db=-20.0)
    got = render_texture(tx, 48000, seed=3, loop=True)
    want = render_texture(replace(tx, character=res.sound), 48000, seed=3, loop=True)
    assert got.shape == (48000, 2) and np.array_equal(got, want)
    assert not np.array_equal(got, render_texture(tx, 48000, seed=3))
