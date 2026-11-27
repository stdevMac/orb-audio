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
from .spacewords import _FAR, _NEAR, _VERY_FAR, read_space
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
    return " ".join(ft.ROLE_PHRASES.get(role, [])).lower()


def role_problem(role: str, phrase: str) -> str | None:
    """None if `phrase` may name `role` in a v11 table; else the reason."""
    if not isinstance(phrase, str) or phrase != phrase.strip() or not phrase:
        return "empty or padded"
    if phrase != phrase.lower():
        return "not lower case"
    forms = phrase.split("|")
    if len(forms) > 2 or not all(forms):
        return "bad singular|plural form"
    if len(forms) == 2 and role not in ft.COUNTABLE:
        return "plural on a role that is not countable"
    ok = may_say({role})
    legacy = _legacy_text(role)
    for f in forms:
        toks = f.replace("-", " ").split()
        if not 1 <= len(toks) <= MAX_WORDS:
            return f"{len(toks)} words"
        if re.search(r"[.!?:;\"()]$|[\"()]", f):
            return "punctuation"
        for other, rx in STEMS.items():
            if other not in ok and rx.search(f):
                return f"names {other} ({rx.search(f).group(0)!r})"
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
    for r, rx in STEMS.items():
        if rx.search(phrase):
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
    if hint and hint.space not in OK_SPACES.get(bed, set()):
        return f"reads as place {hint.space}, not one of this bed's"
    if kind == "bare" and hint:
        return f"a bare bed phrase that reads as a place ({hint.space})"
    for w in ("sfx", "foley", "sound effect", "clip"):
        if _whole(w, phrase):
            return f"says {w!r}"
    if find_unknowns(phrase)[1]:
        return f"something ORB cannot make ({find_unknowns(phrase)[1][0].label})"
    return None
