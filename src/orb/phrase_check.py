"""Checks a new role or bed phrase must pass before it joins a v11 table (P14 1c).

The same rules as the 1a phrase audit (`tests/test_phrase_audit.py`) and the
1a text checks (`natural_prompts.check_text`), applied one phrase at a time so
`scripts/build_phrases_v11.py` can say why each rejected phrase was dropped.
A phrase is said with no label of its own besides its role (or bed), so it may
carry no other role's word, no loudness, length, side, mood, count, clip
length, place, distance or join, and nothing ORB cannot make.
"""

from __future__ import annotations

import re

from . import freetext as ft
from .natural_prompts import OK_SPACES, read_numbers
from .phrase_stems import STEMS, may_say
from functools import partial

from .spacewords import _FAR, _NEAR, _VERY_FAR, V2_RULES
from .spacewords import read_space as _read_space

read_space = partial(_read_space, rules=V2_RULES)  # the phrase checks read places as the prompt path does
from .unknowns import find_unknowns

_ART = re.compile(r"^(?:a|an|the|some)\s+")


def norm(s: str) -> str:
    return _ART.sub("", " ".join(re.findall(r"[a-z0-9]+", s.lower())))


def _whole(word: str, text: str) -> bool:
    return re.search(r"(?<![\w-])" + re.escape(word) + r"(?![\w-])", text) is not None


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


SAID_WORDS = _said_words()
LOUD_WORDS = ["deafening", "booming", "light", "lightly", "hard", "sharp", "strong", "little", "small", "large",
              "giant", "mighty", "violent", "massive", "powerful", "faint", "gentle", "gently", "muffled", "muted",
              "barely", "blaring", "thunderous", "roaring", "piercing", "shrill", "ear-splitting", "tiny", "huge"]
COUNT_WORDS = ["one", "single", "double", "triple", "once", "twice", "thrice", "again", "another", "repeated",
               "repeating", "series", "multiple", "lots", "many", "several", "few", "couple", "pair", "more",
               "second", "dozen"] + [w for ws in ft.NUMBER_WORDS.values() for w in ws] \
    + [w for ws in ft.TIMES_WORDS.values() for w in ws]
JOIN_RX = re.compile(r",|;|\bthen\b|\band\b|\bwith\b|\bwhile\b|\bafter\b|\bbefore\b|\bfollowed\b|\bduring\b"
                     r"|\bstart\b|\bend\b|\bfinally\b|\bplus\b|&|\+")
DIST_RX = re.compile(r"\b(?:far|distant|away|nearby|close|across|next\s+to|beside)\b")
NO_SAY = ["sfx", "audio", "noise", "foley", "ambience", "ambient", "clip", "sound effect"]
# Place, room and weather words: a role phrase may carry one only when the role's
# own v10 phrases already do (church for church_bell, rain for rain_on_window).
PLACE_WORDS = ["kitchen", "bathroom", "room", "hall", "hallway", "corridor", "street", "road", "city", "forest",
               "woods", "park", "field", "outside", "outdoors", "indoors", "inside", "cave", "tunnel", "church",
               "car", "office", "house", "garden", "beach", "sea", "ocean", "river", "lake", "rain", "wind",
               "night", "space", "underwater", "station", "airport", "garage", "basement", "attic", "warehouse",
               "stadium", "arena", "factory", "farm", "jungle", "desert", "mountain", "cathedral", "studio"]
MAX_WORDS = 7


def _legacy_text(role: str) -> str:
    """The words a role already owns: its v10 phrases, or for a new role its plain gloss."""
    if role in ft.ROLE_PHRASES:
        return " ".join(ft.ROLE_PHRASES[role]).lower()
    from .natural_v11 import ROLE_GLOSS_NEW
    return ROLE_GLOSS_NEW.get(role, "").lower()


def all_stems() -> dict:
    """The legacy stems plus the stems of the 27 new roles (`natural_v11.NEW_STEMS`)."""
    from .natural_v11 import _NEW_RX
    return {**STEMS, **_NEW_RX}


def countable(role: str) -> bool:
    """A plural form is allowed for the v10 countable roles and for every new hit role."""
    from .semantics import role_kind
    return role in ft.COUNTABLE or role_kind(role) == "hit"


# False friends: a legacy role or bed whose own words match a new role's stem without
# meaning that sound ("soda hiss" is a fizz, "steam train" a train, "a crowd clapping"
# applause). key -> {new role: a regex the phrase must also match, or None for always}.
# Every other match of a new stem in a legacy phrase means the new sound and is dropped
# from the v11 tables ("engine revving" is engine_rev, "howling wind" is wind_howl).
_CROWD = r"\b(?:crowd|audience|people|guests|folks|everybody|everyone|spectators|fans)\b"
NEW_FALSE_FRIENDS: dict[str, dict[str, str | None]] = {
    "applause": {"hand_clap": _CROWD},
    "boiling_water": {"bubbles": None, "steam": None, "kettle_whistle": r"^(?!.*whistl)"},
    "bath_filling": {"bubbles": None},
    "bottle_open_fizz": {"hiss": None},
    "can_opening": {"hiss": None},
    "match_strike": {"hiss": None, "electric_spark": None},
    "lighter_flick": {"electric_spark": None},
    "fire_crackle": {"electric_spark": None},
    "noise_sweep": {"hiss": None},
    "cork_pop": {"bubbles": None},
    "ui_pop": {"bubbles": None},
    "train": {"steam": None},
    "siren": {"wind_howl": None},
    "whoosh": {"zipper": None},
    "washing_machine": {"drain": None},
    "pouring_water": {"kettle_whistle": None},
    "shower": {"hiss": None, "spray": None, "steam": None},
    "footsteps_leaves": {"trees_rustle": r"underfoot|\bfeet\b|\bstep"},
    "chainsaw": {"engine_rev": None},
    "lawn_mower": {"engine_rev": None},
    # beds
    "vinyl": {"hiss": None},
    "stream": {"bubbles": r"\b(?:brook|stream|creek)\b", "drain": r"\b(?:brook|stream|creek)\b",
               "trickle": r"\b(?:brook|stream|creek)\b"},
}


def false_friend(key: str, other: str, f: str) -> bool:
    rx = NEW_FALSE_FRIENDS.get(key, {}).get(other, False)
    return rx is None or (isinstance(rx, str) and re.search(rx, f) is not None)


def names_new_role(key: str, phrase: str) -> str | None:
    """The new role a legacy phrase of role or bed `key` names (not a false friend), or None."""
    from .natural_v11 import _NEW_RX
    for f in phrase.split("|"):
        own = _NEW_RX.get(key) or STEMS.get(key)
        spans = [m.span() for m in own.finditer(f)] if own is not None else []
        for other, rx in _NEW_RX.items():
            if other == key:
                continue
            for m in rx.finditer(f):
                if not any(a <= m.start() and m.end() <= b for a, b in spans) and not false_friend(key, other, f):
                    return other
    return None


def _other_role(role: str, f: str, ok: set, stems: dict) -> str | None:
    """The first other role `f` names. A match that sits inside this role's own stem match
    is not another role (rain on a roof says "rain"; a kettle whistle says "whistle")."""
    own = stems.get(role)
    spans = [m.span() for m in own.finditer(f)] if own is not None else []
    for other, rx in stems.items():
        if other == role or other in ok or false_friend(role, other, f):
            continue
        for m in rx.finditer(f):
            if not any(a <= m.start() and m.end() <= b for a, b in spans):
                return f"names {other} ({m.group(0)!r})"
    return None


def role_problem(role: str, phrase: str) -> str | None:
    """None if `phrase` may name `role` in a v11 table; else the reason."""
    if not isinstance(phrase, str) or phrase != phrase.strip() or not phrase:
        return "empty or padded"
    if phrase != phrase.lower():
        return "not lower case"
    forms = phrase.split("|")
    if len(forms) > 2 or not all(forms):
        return "bad singular|plural form"
    if len(forms) == 2 and not countable(role):
        return "plural on a role that is not countable"
    ok = may_say({role})
    legacy = _legacy_text(role)
    stems = all_stems()
    for f in forms:
        toks = f.replace("-", " ").split()
        if not 1 <= len(toks) <= MAX_WORDS:
            return f"{len(toks)} words"
        if re.search(r"[.!?:;\"()]$|[\"()]", f):
            return "punctuation"
        why = _other_role(role, f, ok, stems)
        if why:
            return why
        for kind, w in SAID_WORDS:
            if _whole(w, f):
                return f"{kind} word {w!r}"
        for w in LOUD_WORDS:
            if _whole(w, f):
                return f"loudness word {w!r}"
        if any(a == b for a, b in zip(toks, toks[1:])):
            return "repeats a word"
        for w in COUNT_WORDS:
            if _whole(w, f):
                return f"count word {w!r}"
        nb = read_numbers(f)
        if re.search(r"\d", f) or nb.counts or nb.times or nb.vague or nb.bare_unit:
            return "a number or a clip length"
        if JOIN_RX.search(f):
            return f"join or timing word ({JOIN_RX.search(f).group(0)!r})"
        if DIST_RX.search(f) or _FAR.search(f) or _NEAR.search(f) or _VERY_FAR.search(f):
            return "distance word"
        if read_space(f)[1]:
            return f"reads as a place ({read_space(f)[1].space})"
        for w in PLACE_WORDS:
            if _whole(w, f) and not _whole(w, legacy):
                return f"place word {w!r}"
        for w in NO_SAY:
            if _whole(w, f):
                return f"says {w!r}"
        notes = find_unknowns(f)[1]
        if notes:
            return f"something ORB cannot make ({notes[0].label})"
    return None


def bed_problem(bed: str, phrase: str, kind: str) -> str | None:
    """None if `phrase` may say bed `bed` (kind "places" or "bare"); else the reason."""
    if not isinstance(phrase, str) or not phrase.strip() or phrase != phrase.lower():
        return "empty or not lower case"
    toks = phrase.split()
    if not 1 <= len(toks) <= 10:
        return f"{len(toks)} words"
    for r, rx in all_stems().items():
        if rx.search(phrase) and not false_friend(bed, r, phrase):
            return f"names {r} ({rx.search(phrase).group(0)!r})"
    for k, w in SAID_WORDS:
        if _whole(w, phrase):
            return f"{k} word {w!r}"
    nb = read_numbers(phrase)
    if re.search(r"\d", phrase) or nb.counts or nb.times or nb.vague or nb.bare_unit:
        return "a number or a clip length"
    if DIST_RX.search(phrase) or _FAR.search(phrase) or _NEAR.search(phrase) or _VERY_FAR.search(phrase):
        return "distance word"
    if re.search(r",|;|\bthen\b|\bwhile\b|\bfollowed\b", phrase):
        return "join or timing word"
    hint = read_space(phrase)[1]
    from .natural_v11 import OK_SPACES as OK_SPACES_V11
    if hint and hint.space not in OK_SPACES_V11.get(bed, OK_SPACES.get(bed, set())):
        return f"reads as place {hint.space}, not one of this bed's"
    if kind == "bare" and hint:
        return f"a bare bed phrase that reads as a place ({hint.space})"
    for w in ("sfx", "foley", "sound effect", "clip"):
        if _whole(w, phrase):
            return f"says {w!r}"
    if find_unknowns(phrase)[1]:
        return f"something ORB cannot make ({find_unknowns(phrase)[1][0].label})"
    return None
