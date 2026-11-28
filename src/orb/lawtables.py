"""The law's tables, read from `docs/internal/label-tables.json` (the ruler's export at b45534d,
LABELLING.md section 17), never copied by hand.

* `CODE_ACT` (17.66): the eight roles that each name one action on one object;
* `ROLE_OWN_NOUN` (17.65): the nouns a role's own material may be said of;
* `ROLE_KIND` (17.62, amended): hit or continuous, as the scorer counts;
* `STAY_HIT` (17.64): legacy roles the law counts as hits that the legacy `COUNTABLE` leaves out.

`SOUND_WORDS` is the one list not in the tables: 17.66 names each code role's own sound word in
prose ("slam, knock, tear, shatter, bounce, set down, a book or cabinet closing"), so it is
written here from that sentence, with the slam verbs from `lexicon_v11.SLAM_VERBS` (rule 15.1).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

PATH = Path(__file__).resolve().parents[2] / "docs" / "internal" / "label-tables.json"
TABLES: dict = json.loads(PATH.read_text())

CODE_ACT: dict[str, tuple[str, str]] = {r: (v[0], v[1]) for r, v in TABLES["CODE_ACT"].items()}
ACT_CODE: dict[tuple[str, str], str] = {v: r for r, v in CODE_ACT.items()}
ROLE_OWN_NOUN: dict[str, tuple[str, ...]] = {r: tuple(v) for r, v in TABLES["ROLE_OWN_NOUN"].items()}
ROLE_OWN_MATERIAL: dict[str, str] = dict(TABLES["ROLE_OWN_MATERIAL"])
ROLE_KIND: dict[str, str] = dict(TABLES["ROLE_KIND"])


def stay_hit(countable, new_roles) -> frozenset[str]:
    """17.64: legacy roles that count as hits (ROLE_KIND) but are not in `countable`."""
    return frozenset(r for r, k in ROLE_KIND.items()
                     if k == "hit" and r not in countable and r not in new_roles and r not in ("act", "unknown"))


def _sound_words() -> dict[str, re.Pattern]:
    from .lexicon_v11 import SLAM_VERBS
    slam = "|".join(re.escape(v) for v in sorted(SLAM_VERBS, key=len, reverse=True))
    close = r"clos(?:e|es|ed|ing)|shut(?:s|ting)?"
    words = {
        "door_slam": slam, "knock": r"knock(?:s|ed|ing)?", "paper_tear": r"tear(?:s|ing)?|tore|torn",
        "glass_break": r"shatter(?:s|ed|ing)?", "bouncing_ball": r"bounc(?:e|es|ed|ing)",
        "cup_set_down": r"(?:set|sets|setting)(?:\s+\w+){0,3}\s+down|set-down",
        "cabinet_close": close, "book_close": close,
    }
    assert set(words) == set(CODE_ACT), set(words) ^ set(CODE_ACT)
    return {r: re.compile(rf"\b(?:{w})\b", re.I) for r, w in words.items()}


SOUND_WORDS = _sound_words()
