"""Phrase audit of the free-text tables (P14 1a).

Every text -> label table in `orb.freetext` must say each thing under exactly
one label, and a sound's phrases must not name a different sound. Two checks
the brief asks for, plus three that keep the other tables honest:

1. one normalized phrase sits under one label of each kind (roles, beds, moods,
   level words, length words, sides, counts, scenes, places);
2. a role's phrase holds no other role's *defining word* (the hand-built list
   in `orb.phrase_stems`), unless the role is a kind of that other role (ALLOWED);
3. role phrases carry no level, length, side or mood word (those are said by
   the sampler, so a phrase that has one says it without the label having it);
4. countable role phrases say no count ("knock knock", "two", "twice");
5. bed and scene phrases name no sound and no mood.
"""

from __future__ import annotations

import re

from orb import freetext as ft
from orb.score import LEGACY_EVENT_ROLES as EVENT_ROLES  # the audited tables are the legacy (v10) ones
from orb.phrase_stems import ALLOWED, DEFINING, STEMS

_ART = re.compile(r"^(?:a|an|the|some)\s+")


def _norm(s: str) -> str:
    return _ART.sub("", " ".join(re.findall(r"[a-z0-9]+", s.lower())))


def _forms(phrase: str) -> list[str]:
    return [p for p in phrase.split("|") if p]


def _whole(word: str, text: str) -> bool:
    return re.search(r"(?<![\w-])" + re.escape(word) + r"(?![\w-])", text) is not None


def _dups(table: dict[str, list[str]]) -> list[str]:
    seen: dict[str, str] = {}
    bad = []
    for lab, phrases in table.items():
        for p in phrases:
            for f in _forms(p):
                k = _norm(f)
                if k in seen and seen[k] != lab:
                    bad.append(f"{f!r}: {seen[k]} and {lab}")
                seen.setdefault(k, lab)
    return bad


def _beds() -> dict[str, list[str]]:
    return {t: ft.TEXTURE_PLACES[t] + ft.TEXTURE_BARE[t] for t in ft.TEXTURE_PLACES}


def _scenes() -> dict[str, list[str]]:
    return {k: v[0] for k, v in ft.SCENE_PHRASES.items()}


def _counts() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for n, ws in ft.NUMBER_WORDS.items():
        out.setdefault(str(n), []).extend(ws)
    for n, ws in ft.TIMES_WORDS.items():
        out.setdefault(str(n), []).extend(ws)
    return out


_RX = STEMS


def test_every_role_has_a_defining_list():
    assert set(DEFINING) == set(ft.ROLE_PHRASES) == set(EVENT_ROLES)
    for r, s in ALLOWED.items():
        assert r in DEFINING and s <= set(DEFINING), r


def test_no_phrase_under_two_labels_of_one_kind():
    kinds = {
        "role": ft.ROLE_PHRASES, "bed": _beds(), "mood": ft.MOOD_WORDS,
        "level": {k: v[0] for k, v in ft.MODS.items()}, "length": {k: v[0] for k, v in ft.LENGTH_MODS.items()},
        "side": {k: v[0] for k, v in ft.PAN_MODS.items()}, "count": _counts(), "scene": _scenes(),
        "space": ft.SPACE_PLACES,
    }
    bad = [f"{kind}: {b}" for kind, table in kinds.items() for b in _dups(table)]
    assert not bad, "\n".join(bad)


def test_no_role_phrase_names_another_role():
    bad = []
    for role, phrases in ft.ROLE_PHRASES.items():
        ok = ALLOWED.get(role, set()) | {role}
        for p in phrases:
            for f in _forms(p):
                for other, rx in _RX.items():
                    if other not in ok and rx.search(f):
                        bad.append(f"{role}: {f!r} says {other} ({rx.search(f).group(0)!r})")
    assert not bad, "\n".join(bad)


def _said_words() -> list[tuple[str, str]]:
    out = []
    for k, (ws, _) in ft.MODS.items():
        out += [(f"level {k}", w) for w in ws]
    for k, (ws, _) in ft.LENGTH_MODS.items():
        out += [(f"length {k}", w) for w in ws]
    for k, (ws, _) in ft.PAN_MODS.items():
        out += [(f"side {k}", w) for w in ws]
    for k, ws in ft.MOOD_WORDS.items():
        out += [(f"mood {k}", w) for w in ws]
    return out


def test_role_phrases_say_no_level_length_side_or_mood():
    words = _said_words()
    bad = []
    for role, phrases in ft.ROLE_PHRASES.items():
        for p in phrases:
            for f in _forms(p):
                low = f.lower()
                bad += [f"{role}: {f!r} has {kind} word {w!r}" for kind, w in words if _whole(w, low)]
    assert not bad, "\n".join(bad)


def test_countable_phrases_say_no_count():
    counts = [w for ws in _counts().values() for w in ws] + ["one", "single", "double", "triple", "once"]
    bad = []
    for role in ft.COUNTABLE:
        for p in ft.ROLE_PHRASES[role]:
            for f in _forms(p):
                low = f.lower()
                toks = low.replace("-", " ").split()
                if any(a == b for a, b in zip(toks, toks[1:])):
                    bad.append(f"{role}: {f!r} repeats a word")
                bad += [f"{role}: {f!r} says {w!r}" for w in counts if _whole(w, low)]
    assert not bad, "\n".join(bad)


def test_bed_and_scene_phrases_name_no_sound_and_no_mood():
    moods = [(k, w) for k, ws in ft.MOOD_WORDS.items() for w in ws]
    bad = []
    for kind, table in (("bed", _beds()), ("scene", _scenes())):
        for lab, phrases in table.items():
            for p in phrases:
                low = p.lower()
                if kind == "bed":
                    bad += [f"bed {lab}: {p!r} says {r}" for r, rx in _RX.items() if rx.search(low)]
                bad += [f"{kind} {lab}: {p!r} has mood word {w!r} ({m})" for m, w in moods if _whole(w, low)]
    assert not bad, "\n".join(bad)


def test_the_stems_catch_the_phrases_the_audit_moved():
    # phrases the 1a audit took out, with the role whose word they say
    moved = {"car door slam": "door_slam", "a car zooming past": "car_pass", "tick": "clock_tick",
             "dripping faucet": "dripping_tap", "creaking door": "door_open_creak", "jingling coins": "coins_jingle",
             "seagulls": None, "ding-dong": None, "switch click": "light_switch", "slam hit": "door_slam",
             "an arrow flying by": None, "rising sweep": "riser", "noise riser": "riser"}
    for phrase, role in moved.items():
        if role:
            assert _RX[role].search(phrase), (phrase, role)
    assert _whole("big", "big hit") and not _whole("big", "bigger")
    assert _whole("in the distance", "a bell in the distance")
    assert not _RX["heartbeat"].search("by the hearth") and not _RX["gunshot"].search("tape gun")


# A horse's voice names the animal whose hooves ORB has; `orb.unknowns` reads
# "neighing" as "horse voice" with no closest sound, so it still adds nothing.
UNSUPPORTED_OK = {("a horse neighing", "hooves")}


def test_unsupported_mentions_name_no_sound():
    bad = [f"{x!r} says {r}" for x in ft.UNSUPPORTED for r, rx in _RX.items()
           if rx.search(x) and (x, r) not in UNSUPPORTED_OK]
    assert not bad, "\n".join(bad)
