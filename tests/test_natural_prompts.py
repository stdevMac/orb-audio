"""Natural-prompt intents, glosses and text checks (P14 1d)."""

from __future__ import annotations

import re

import numpy as np

from orb import freetext as ft
from orb import natural_prompts as nat
from orb.grammar import EVENT_ROLES, MAX_EVENTS, MOODS, NO_BED, TEXTURES
from orb.phrase_stems import may_say, roles_named
from orb.spacewords import read_space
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
        assert ft.n_events(it) <= MAX_EVENTS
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
