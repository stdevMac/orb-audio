"""Natural-prompt intents, glosses and text checks (P14 1d)."""

from __future__ import annotations

import re

import numpy as np

from orb import freetext as ft
from orb import natural_prompts as nat
from orb.grammar import MOODS, NO_BED
# The natural-prompt tables are the legacy (v10) ones: 120 roles, 13 beds.
from orb.score import LEGACY_EVENT_ROLES as EVENT_ROLES, LEGACY_TEXTURES as TEXTURES
from orb.phrase_stems import may_say, roles_named
from orb.natural_prompts import read_space  # the checks' reader (V2_RULES)
from orb.unknowns import find_unknowns


def _norm(s):
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))


def test_tables_cover_everything():
    assert set(nat.ROLE_GLOSS) == set(EVENT_ROLES)
    assert set(nat.BED_GLOSS) == set(TEXTURES) | {NO_BED}
    assert set(nat.MOOD_GLOSS) == set(MOODS)
    assert set(nat.SPACE_GLOSS) == set(ft.SPACE_PLACES)
    assert len(nat.STYLE_CARDS) >= 12 and len(nat.PURPOSES) >= 40 and len(nat.UNSUPPORTED_POOL) >= 10


def test_role_glosses_are_not_generator_phrases_and_name_only_their_role():
    phrases = {_norm(f) for ps in ft.ROLE_PHRASES.values() for p in ps for f in p.split("|") if f}
    bad = []
    for role, g in nat.ROLE_GLOSS.items():
        if _norm(g) in phrases:
            bad.append(f"{role}: gloss is a generator phrase")
        extra = set(roles_named(g)) - may_say({role})
        if extra:
            bad.append(f"{role}: {g!r} names {sorted(extra)}")
    assert not bad, "\n".join(bad)


def test_bed_mood_space_purpose_glosses_name_no_sound():
    bad = []
    for kind, table in (("bed", nat.BED_GLOSS), ("mood", nat.MOOD_GLOSS)):
        for k, g in table.items():
            if roles_named(g):
                bad.append(f"{kind} {k}: {g!r} names {roles_named(g)}")
    for p in nat.PURPOSES:
        if roles_named(nat.mask_false_friends(p)) or find_unknowns(p)[1] or read_space(p)[1]:
            bad.append(f"purpose {p!r} names a sound, unknown or place")
        if nat.check_mood(p, ft.Intent([], NO_BED, "neutral")):
            bad.append(f"purpose {p!r} has a mood word")
    assert not bad, "\n".join(bad)


def test_place_examples_read_as_their_space():
    # the writer is shown these; a place word that names a sound (a cathedral's
    # church) is masked by check_foreign, so only the reading matters here
    for s, ps in nat.SPACE_SAY.items():
        for p in ps[:3]:
            assert read_space(p)[1].space == s, (s, p)


def test_unsupported_pool_adds_nothing():
    for x in nat.UNSUPPORTED_POOL:
        notes = find_unknowns(x)[1]
        assert notes and all(n.closest == "" for n in notes) and not roles_named(x), x


def _batch(n=400, seed=0):
    rng = np.random.default_rng(seed)
    bal = nat.Balance()
    out = []
    for cls in nat.class_plan(n, rng):
        it = nat.sample_natural(rng, cls, bal)
        bal.add(it)
        out.append(it)
    return out, bal


def test_sampler_rules():
    intents, bal = _batch()
    for it in intents:
        assert ft.n_events(it) <= ft.MAX_EVENTS
        items = nat._items(it)
        assert items
        if it.words.get("space"):
            assert not any(x.level in ("distant", "close") for x in items)
        roles = [x.role for x in items]
        if len(set(roles)) < len(roles):
            assert not any(x.level in ("distant", "close") for x in items)
        if "long" in it.words["classes"]:
            assert len(items) >= 5
        if it.duration is not None:
            assert it.duration >= ft.compose(it).duration - 1e-6
        spec = ft.compose(it)
        assert spec.events
    assert min(bal.roles.values()) >= 1


def test_round_trip_and_label():
    intents, _ = _batch(60, seed=3)
    for i, it in enumerate(intents):
        d = nat.intent_to_dict(it)
        back = nat.intent_from_dict(d)
        assert nat.intent_to_dict(back) == d
        row = nat.writer_row(f"0000-{i:03d}", it)
        assert row["sounds"] and row["must_not"]
        assert nat.natural_label("a sound", back).events


def test_checks_reject_what_the_intent_lacks():
    it = ft.Intent([[ft.Item("knock", 3)]], NO_BED, "tense", None, {"classes": ["plain"], "bed_mode": "none"})
    assert nat.check_text("three knocks on the door, nothing behind it", it) is None
    assert nat.check_text("knock knock knock, dry", it) is None
    assert "count" in nat.check_text("two knocks on the door", it)
    assert nat.check_text("three knocks then a dog barking", it)  # unknown not in the intent
    assert nat.check_text("three knocks in a cathedral", it)  # place not in the intent
    assert nat.check_text("three knocks, 5 seconds", it)  # length not in the intent
    assert nat.check_text("three knocks and a car horn", it)  # foreign sound
    assert nat.check_text("three cheerful knocks", it)  # mood against the intent
    assert nat.check_text("three knocks", it, banned={"three knocks"}) == "is an evaluation prompt"


def test_duration_and_vague():
    it = ft.Intent([[ft.Item("knock", 3)]], NO_BED, "neutral", 10.0,
                   {"classes": ["vague"], "bed_mode": "none", "vague": {"item": 0, "say": "a few"}})
    assert nat.check_text("a few knocks on a door, 10 seconds long", it) is None
    assert nat.check_text("a few knocks on a door, ten seconds", it) is None
    assert nat.check_text("a few knocks, 8 seconds long", it)
    assert nat.check_text("a few knocks", it)  # length not said
    assert nat.check_text("several knocks, 10 seconds", it)


def test_false_friends_are_masked():
    it = ft.Intent([[ft.Item("bell")]], NO_BED, "neutral", None, {"classes": ["plain"], "bed_mode": "none"})
    for t in ["can you make a soft chime type of sound", "a wide shot of the title card, one chime",
              "for the next slide, a chime", "camera pans over the logo, a chime"]:
        assert nat.check_foreign(t, it) is None, t
    thunder = ft.Intent([[ft.Item("thunder")]], NO_BED, "neutral", None, {"classes": ["plain"], "bed_mode": "none"})
    assert nat.check_foreign("a thunder clap", thunder) is None


def test_distance_lands_on_its_sound():
    it = ft.Intent([[ft.Item("church_bell", level="distant", said="far away")], [ft.Item("footsteps")]], "night",
                   "calm", None, {"classes": ["soft_loud"], "bed_mode": "said"})
    assert nat.check_space("a church bell far away, then footsteps, at night", it) is None


# -- 1g: the writer pilot ---------------------------------------------------------


def _it(*items, bed=NO_BED, mode="none", **words):
    steps = [[ft.Item(*x) if isinstance(x, tuple) else ft.Item(x)] for x in items]
    return ft.Intent(steps, bed, "neutral", None, {"classes": ["plain"], "bed_mode": mode, "style": "plain", **words})


# each word below reads as a sound's name but is not one in its text
_NOT_A_SOUND = {
    "picture_at_start": ("Picture a toilet being flushed. Nothing behind it, dry.", _it("toilet_flush")),
    "picture_a_midtext": ("For the edit: picture a toilet being flushed, dry.", _it("toilet_flush")),
    "shot_for_a_film": ("Shot for a student film: a bathtub filling up for a while.", _it("bath_filling")),
    "pickup_asset": ("Pickup asset for my game: a crisp button click.", _it("click")),
    "picks_up_again": ("A leaky faucet drips slow and steady, and then the dripping picks up again.",
                       _it("dripping_tap")),
    "gust_sweeps_through": ("A single gust of wind sweeps through and fades.", _it("wind_gust")),
    "onboarding_swipe":("Onboarding swipe sound: a skateboard rolling along pavement.", _it("skateboard_roll")),
    "toggle_feedback": ("Toggle feedback idea: a ping pong ball rallying across a table.", _it("ping_pong")),
    "fist_raps": ("A fist raps on the door 3 times. Dry, no background.", _it(("knock", 3))),
    "landing_same_moment": ("One knock on a door with two twig snaps landing at the exact same moment.",
                            _it("knock", ("branch_snap", 2))),
    "each_landing": ("Three coins drop onto a table, each landing in turn.", _it(("coin_drop", 3))),
    "one_landing_after_another": ("Several arrows thunk into a target, one landing after another.",
                                  _it(("arrow_hit", 4), vague={"item": 0, "say": "several"})),
    "cheers_sign_off": ("Hiya, could I get a cupboard door bumping shut? Cheers!", _it("cabinet_close")),
    "cheers_mate": ("a cupboard door bumping shut pls. cheers mate", _it("cabinet_close")),
    "vinyl_record_player_crackle": ("Bed springs creaking, with the record player crackle and pops behind.",
                                    _it("bed_creak", bed="vinyl", mode="said")),
    "vinyl_crackle_hiss_pops": ("Bed springs creaking. Under it all, the crackle, hiss and pops of a vinyl record.",
                                _it("bed_creak", bed="vinyl", mode="said")),
    "hearth_crackling": ("A sliding door glides open. Behind it, a fire burns in the hearth, crackling softly.",
                         _it("sliding_door", bed="fire", mode="said")),
}


def test_words_that_are_not_sounds_pass():
    bad = {k: r for k, (t, it) in _NOT_A_SOUND.items() if (r := nat.check_text(t, it))}
    assert not bad, bad


# and these are real: each must still be rejected, for the reason given
_REAL = {
    "wind_word_on_forest_bed": ("A big splash in the water, and trees swishing in the wind behind it.",
                                _it("splash", bed="forest", mode="said"), "whoosh"),
    "sea_going_swoosh": ("Can you do a plastic bag crinkle? With the sea going swoosh behind it!",
                         _it("plastic_bag_rustle", bed="ocean", mode="said"), "whoosh"),
    "clang_for_sword_clash": ("Can I have a pair of sword clashes! Clang clang!", _it(("sword_clash", 2)), "metal_clang"),
    "sliding_door_whoosh": ("Can you make a sliding door going whoosh open? And a mouse click with it!",
                            _it("sliding_door", "mouse_click"), "whoosh"),
    "whoosh_of_wind_for_gust": ("Three big waves crashing, then a whoosh of wind.",
                                _it(("wave_crash", 3), "wind_gust"), "whoosh"),
    "body_thuds": ("A body thuds to the ground.", _it("body_fall"), "impact"),
    "knock_of_a_mug": ("The soft knock of a mug being set down on a table.", _it("cup_set_down"), "knock"),
    "just_two_of_three": ("Old wood creaking, then white noise sweeping up, then footsteps on a hard floor. "
                          "Nothing else, just those two sounds.",
                          _it("wood_creak", "noise_sweep", "footsteps"), "total of 2 sounds"),
    "count_by_pasting_the_sound": ("car door shut, car door shut, car door shut, car door shut, car door shut",
                                   _it(("car_door", 5)), "count 5 not said"),
    "a_burst_of_without_six": ("Imagine a burst of bowling balls crashing into the pins.", _it("bowling_strike"),
                               "'a burst of' means 6"),
    "take_a_picture": ("Take a picture of a toilet being flushed.", _it("toilet_flush"), "camera_shutter"),
    "feet_landing_not_in_intent": ("A knock on a door, then feet landing after a jump.", _it("knock"), "landing"),
    "noise_sweeps_across": ("A knock on a door, then white noise sweeps across.", _it("knock"), "noise_sweep"),
    "crowd_cheers":("A cupboard door bumping shut, and the crowd cheers!", _it("cabinet_close"), "scream"),
    "fire_on_vinyl_bed": ("Bed springs creaking, logs crackling in a fire, vinyl hiss behind.",
                          _it("bed_creak", bed="vinyl", mode="said"), "fire_crackle"),
    "crackle_without_a_said_bed": ("Bed springs creaking, with crackle and pops.", _it("bed_creak"), "fire_crackle"),
}


def test_real_mistakes_are_still_rejected():
    bad = {}
    for k, (t, it, want) in _REAL.items():
        r = nat.check_text(t, it)
        if not r or want not in r:
            bad[k] = r
    assert not bad, bad


def test_a_total_of_sounds_that_is_right_passes():
    it = _it("wood_creak", "noise_sweep")
    assert nat.check_text("Old wood creaking, then white noise sweeping up. Nothing else, just those two sounds.",
                          it) is None


def _row(*whens):
    return {"sounds": [{"n": i + 1, "sound": "x", "when": w} for i, w in enumerate(whens)]}


def test_when_conflicts():
    start, end = nat.AT_GLOSS["start"], nat.AT_GLOSS["end"]
    assert nat.when_conflict(_row("first", "after sound 1", end)) is None
    assert nat.when_conflict(_row(start, "together with sound 1", "after sound 1")) is None
    assert "comes after" in nat.when_conflict(_row("first", end, "after sound 2"))  # 0001-159
    assert "very start" in nat.when_conflict(_row("first", "after sound 1", start))  # 0001-027
    assert "very start" in nat.when_conflict(_row("first", start))  # 0003-302


def test_sampler_has_no_contradictions():
    intents, _ = _batch(800, seed=7)
    for i, it in enumerate(intents):
        row = nat.writer_row(f"0000-{i:03d}", it)
        assert nat.when_conflict(row) is None, row
        roles = {x.role for x in nat._items(it)}
        w = it.words
        if w["bed_mode"] == "said" and it.texture == "fire":
            assert "fire_crackle" not in roles and w.get("space") not in ("street", "forest", "field"), row
        if w.get("mood_said"):
            assert it.mood in nat.moods_for(roles), row
        if w.get("purpose") and w["style"] in nat.STYLE_PURPOSES:
            assert nat.purpose_kinds(w["purpose"]) & nat.STYLE_PURPOSES[w["style"]], row
    for st in nat.STYLE_PURPOSES:
        assert len(nat.purposes_for(st)) >= 4, st


def test_paste_counts():
    row = {"sounds": [{"n": 1, "sound": "a crisp button click"}, {"n": 2, "sound": "an owl hooting"}],
           "background": "steady rainfall"}
    assert nat.pasted(row, "A crisp button click, then an owl, over steady rainfall.") == (2, 1, 1, 1)
    assert nat.pasted({**row, "background": "none: say there is no background"}, "x") == (2, 0, 0, 0)


def test_check_natural_writes_place_misses_and_drops(tmp_path, capsys):
    import importlib
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    cn = importlib.import_module("check_natural")
    owl = _it("owl", space="stairwell")
    good = _it("owl")
    bad_when = _it("owl", "frog")
    # (V2_RULES reads a bare scene heading "INT. STAIRWELL." as the place, so the miss says none)
    rows = {"0009-000": (owl, "INT. NIGHT. An owl hoots."), "0009-001": (good, "An owl hooting."),
            "0009-002": (bad_when, "An owl hooting, then a frog croaking.")}
    with open(tmp_path / "key_0009.jsonl", "w") as fk, open(tmp_path / "batch_0009.jsonl", "w") as fb, \
            open(tmp_path / "out_0009.jsonl", "w") as fo:
        for rid, (it, text) in rows.items():
            fk.write(json.dumps(nat.key_row(rid, it)) + "\n")
            v = nat.writer_row(rid, it)
            if rid == "0009-002":
                v["sounds"][0]["when"] = nat.AT_GLOSS["end"]
            fb.write(json.dumps(v) + "\n")
            fo.write(json.dumps({"id": rid, "text": text}) + "\n")
    c = cn.check_batch(tmp_path, 9, set())
    assert (c["ok"], c["rejected"], c["dropped"], c["placemiss"]) == (1, 1, 1, 1)
    miss = [json.loads(x) for x in open(tmp_path / "placemiss_0009.jsonl")]
    assert [m["id"] for m in miss] == ["0009-000"] and miss[0]["want"] == "stairwell"
    out = capsys.readouterr().out
    assert "paste: descriptions 3/4 = 75%" in out and "WARNING" in out  # two of three texts paste
