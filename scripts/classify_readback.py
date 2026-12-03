#!/usr/bin/env python3
"""Sort the rows the read-back kept out into classes, by written patterns (no judging by hand).

    PYTHONPATH=src python scripts/classify_readback.py --score-dir ~/orb-work/gen/v11/natural2/score3 \\
        [--out classes.jsonl]

Each reader that departs from the intent is split into parts (a sound swapped for another,
a sound missing or added, a count, a loudness, the background, the duration). Each part
gets a class from the first pattern that matches it:

* ``c`` the intent or its gloss is at fault (the generator): the gloss names a thing the
  law turns into another label, or the intent fails rule 4 (`natural_v11.rule4_reasons`);
* ``b`` the text is fine and the reader chose another code that the law does not give
  (the law's label is the intent's): the part names the law's label;
* ``a`` anything else: the text is at fault (it says something else, leaves a sound out,
  or says it loosely).

A reader's class is ``c`` if any part is ``c``, else ``b`` if every part is ``b``, else ``a``;
a row's class is the same rule over its departing readers. A row whose intent fails rule 4
is ``c`` whatever the readers said.

The ``b`` patterns marked ``equal`` are equal under the scorer's own canonicalisation
(`lexicon_v11.canonical` and ROLE_OWN_OBJECT). Each row's ``agrees_if_equal_counts`` says
whether it would reach ``--min-agree`` matches if a reader whose every part is ``equal:``
counted as a match, with rule 4 passed (the proposed entry rule; the build does not use it).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
_spec = importlib.util.spec_from_file_location("check_readback", ROOT / "scripts" / "check_readback.py")
cr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cr)

from orb import lexicon_v11 as lx  # noqa: E402
from orb import natural_v11 as nv  # noqa: E402
from orb.semantics import LEGACY_EXACT  # noqa: E402

_SLAM = re.compile(r"\bslam\w*", re.I)
_SHEET = re.compile(r"\bsheets?\b", re.I)
PAPER_ROLES = {"paper_tear", "paper_rustle"}


def _split(code: str) -> tuple[str, str | None, str | None]:
    if code.startswith("act:"):
        _, a, o = code.split(":")
        return "act", a, (None if o == "-" else o)
    return code, None, None


def _legacy_of(action: str | None, obj: str | None) -> set[str]:
    return {r for (a, o, _), r in LEGACY_EXACT.items() if a == action and o == obj}


def swap_class(m: str, x: str, text: str, intent) -> tuple[str, str, str | None]:
    """(class, pattern, the law's label) for the intent's code `m` read as `x`."""
    rm, am, om = _split(m)
    rx, ax, ox = _split(x)
    if rm == "act" and om is None and rx == "act" and ax == am and ox == "sheet" and _SHEET.search(text):
        return "c", "material_thing_sheet", None  # MATERIAL_THING: "a sheet of foil" names obj sheet
    if m in PAPER_ROLES and rx == "act" and ox == "sheet" and _SHEET.search(text):
        return "c", "paper_role_sheet", None  # the paper glosses say "a sheet of paper"
    if m == "engine" and x == "engine_rev":
        return "c", "engine_gloss_revving", None  # the engine gloss says "revving"
    if m == "rain_on_roof" and x == "rain_on_umbrella":
        return "c", "tent_roof", None  # ROOF fabric -> "a tent": no law entry, a rule gap
    if m == "door_slam" and x == "act:close:door":
        if _SLAM.search(text):
            return "b", "slam_read_as_close", "door_slam"  # section 15.1: slam -> door_slam
        # the writer brief bans "force words (slamming, ...)" the row does not give, so a
        # door_slam with no force is written as a door shutting
        return "c", "brief_bans_slam_word", None
    if rx == "act" and ox is not None and lx.ROLE_OWN_OBJECT.get(m) == ox:
        return "b", "equal:role_own_object", m  # section 3: the role's own object
    if rm == "act" and om is not None and x in _legacy_of(am, om):
        return "b", "equal:legacy_exact", m  # the scorer's canonicalisation
    if m == "act:break:pane" and x == "glass_break":
        return "b", "pane_not_glass_break", m  # section 3 table: a window smashing -> act break pane
    if (rm == "act" and om is not None and rx != "act" and x in nv.ROLE_GLOSS
            and lx.ROLE_OWN_OBJECT.get(x) != om and re.search(rf"\b{re.escape(om)}s?\b", text, re.I)):
        return "b", "object_said_act_not_role", m  # section 3: another object named -> act
    if rm == "act" and om is None and rx == "act" and ax == am and ox is not None:
        if re.search(rf"\b{re.escape(ox)}s?\b", text, re.I):
            return "a", "object_said_not_in_intent", None
        return "b", "loose_noun_as_object", m  # section 4: not in OBJECTS -> act + MAT, no obj
    return "a", "other_swap", None


def reader_parts(row: dict, ans: dict, intent) -> list[tuple[str, str, str | None]]:
    e = cr.expected(row["intent"])
    g = cr.answered(ans, True)
    text = row["text"]
    parts: list[tuple[str, str, str | None]] = []
    if e["sounds"] != g["sounds"]:
        miss = list((e["sounds"] - g["sounds"]).elements())
        extra = list((g["sounds"] - e["sounds"]).elements())
        for m in list(miss):  # pair each missing code with an added one, best class first
            best = None
            for x in extra:
                c = swap_class(m, x, text, intent)
                if best is None or (c[0] != "a" and best[1][0] == "a"):
                    best = (x, c)
            if best is not None:
                extra.remove(best[0])
                miss.remove(m)
                parts.append(tuple(best[1]) + (m, best[0]))  # with the two codes, for `settled17`
        parts += [("a", "sound_missing", None)] * len(miss) + [("a", "sound_added", None)] * len(extra)
    elif e["count"] != g["count"]:
        parts.append(("a", "count", None))
    if e["sounds"] == g["sounds"] and e["loud"] != g["loud"]:
        parts.append(("c", "bed_level_gloss", None) if intent.bed_level else ("a", "loudness", None))
    if g["bed"] not in e["bed"]:
        if intent.texture == "sci_fi" and g["bed"] == "spaceship":
            parts.append(("c", "sci_fi_gloss_spaceship", None))  # gloss: "a spaceship interior"
        else:
            parts.append(("a", "background", None))
    if (e["duration"] is None) != (g["duration"] is None) or (
            e["duration"] is not None and abs(e["duration"] - g["duration"]) > 0.5):
        parts.append(("a", "duration", None))
    return parts


def settled17(part, text: str) -> str | None:
    """The section 17 ruling that settles a reader's swap as a split the law allows (the
    intent's label is the law's), or None. Only swaps (parts carrying both codes) can be."""
    from orb import lawtables as law

    if len(part) < 5:
        return None
    pat, m, x = part[1], part[3], part[4]
    if pat == "tent_roof":
        return "17.63"
    if pat == "slam_read_as_close":
        return "17.66"
    if pat == "pane_not_glass_break":
        return "17.66"  # shatter not said (section17_conflict passed on the intent)
    if pat == "paper_role_sheet" and m == "paper_tear" and law.SOUND_WORDS["paper_tear"].search(text):
        return "17.66"
    if pat == "equal:role_own_object" and m in law.CODE_ACT and law.SOUND_WORDS[m].search(text):
        return "17.66"
    if pat in ("equal:legacy_exact", "object_said_act_not_role") and x in law.CODE_ACT:
        return "17.66"
    if pat == "loose_noun_as_object":
        return "17.67"
    return None


def entry17(row: dict, cl: dict, need: int = 2) -> tuple[bool, str]:
    """The section 17 read-back entry rule: the row enters when its intent passes rule 4, the
    intent's label is the law's for the text (`natural_label` + `section17_conflict`), every
    departing reader's every part is a split a ruling settles (17.63, 17.66, 17.67), and with
    those readers counted as matches it reaches `need`. Returns (enters, reason)."""
    if cl["rule4"]:
        return False, "rule4"
    intent = nv.intent_from_dict(row["intent"])
    try:
        spec = nv.natural_label(row["text"], intent)
    except Exception as e:  # noqa: BLE001
        return False, f"label_error:{type(e).__name__}"
    why = nv.section17_conflict(row["text"].lower(), list(spec.events), spec.texture)
    if why:
        return False, "intent_not_law:" + why.split(":")[0]
    ok = 0
    for rd in cl["readers"]:
        if rd is None:
            continue
        if rd["class"] is None:
            ok += 1
            continue
        if not rd["parts"]:
            return False, "unsettled:no_parts"
        for p in rd["parts"]:
            if settled17(p, row["text"]) is None:
                return False, "unsettled:" + p[1]
        ok += 1
    if ok < need:
        return False, "too_few_readers"
    return True, "enters"


def _fold(classes: list[str]) -> str:
    return "c" if "c" in classes else ("b" if classes and all(c == "b" for c in classes) else "a")


def classify_row(row: dict, need: int = 2) -> dict:
    intent = nv.intent_from_dict(row["intent"])
    r4 = nv.rule4_reasons(intent)
    readers, matched, matched_equal = [], 0, 0
    for diffs, ans in zip(row["differs_by_reader"], row["answer"]):
        if ans is None or diffs == ["no answer"]:
            readers.append(None)
            continue
        if not diffs:
            matched += 1
            matched_equal += 1
            readers.append({"class": None, "parts": []})
            continue
        parts = reader_parts(row, ans, intent)
        cls = _fold([p[0] for p in parts]) if parts else "a"
        if parts and all(p[1].startswith("equal:") for p in parts):
            matched_equal += 1
        readers.append({"class": cls, "parts": [list(p) for p in parts]})
    dep = [r["class"] for r in readers if r and r["class"]]
    cls = "c" if r4 else _fold(dep)
    return {"id": row["id"], "class": cls, "rule4": r4, "readers": readers,
            "agrees_if_equal_counts": not r4 and matched_equal >= need}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--score-dir", required=True, help="the folder with disagreed_NNNN.jsonl")
    ap.add_argument("--min-agree", type=int, default=2)
    ap.add_argument("--out", default=None, help="one line per row: id, class, parts")
    a = ap.parse_args()
    rows = [json.loads(ln) for p in sorted(Path(a.score_dir).expanduser().glob("disagreed_*.jsonl"))
            for ln in open(p) if ln.strip()]
    res = [classify_row(r, a.min_agree) for r in rows]
    by_cls = Counter(r["class"] for r in res)
    pats = Counter()
    for r in res:
        for rd in r["readers"]:
            for p in (rd or {}).get("parts", []):
                pats[(r["class"], p[0], p[1], p[2])] += 1
        for x in r["rule4"]:
            pats[(r["class"], "c", "rule4:" + x, None)] += 1
    print(f"{len(res)} rows: " + ", ".join(f"({k}) {by_cls[k]}" for k in "abc"))
    print("parts (row class, part class, pattern, law label): count")
    for k, v in sorted(pats.items(), key=lambda kv: (kv[0][0], -kv[1])):
        print(f"  {k[0]} {k[1]} {k[2]:28s} {k[3] or '':16s} {v}")
    print(f"rows that would reach {a.min_agree} matches if an equal: part counted: "
          f"{sum(r['agrees_if_equal_counts'] for r in res)}")
    ent = [entry17(row, r, a.min_agree) for row, r in zip(rows, res)]
    for r, (ok, why) in zip(res, ent):
        r["entry17"] = why
    reasons = Counter(why for _, why in ent)
    print(f"section 17 entry rule: {sum(ok for ok, _ in ent)} of {len(res)} enter; "
          + ", ".join(f"{k} {v}" for k, v in reasons.most_common()))
    rul = Counter(settled17(p, row["text"]) for row, r in zip(rows, res) for rd in r["readers"] if rd
                  for p in rd["parts"])
    print("parts settled by ruling: " + ", ".join(f"{k or 'none'} {v}" for k, v in rul.most_common()))
    if a.out:
        with open(a.out, "w") as f:
            for r in res:
                f.write(json.dumps(r) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
