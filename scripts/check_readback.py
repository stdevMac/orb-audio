"""Compare a blind reader's answers with the intents (P14 1d).

    PYTHONPATH=src python scripts/check_readback.py --dir DIR 1 2 3
    PYTHONPATH=src python scripts/check_readback.py --dir DIR --answers READER_A --answers READER_B 1 2 3

Reads ``ok_NNNN.jsonl`` (text + intent) and ``answers_NNNN.jsonl`` (the
reader's {"id", "sounds": [{"code", "count", "loudness"}], "background",
"duration"}). A row agrees when the reader found the same sounds (as a
multiset of codes), the same count for every countable sound, the same
loudness (soft / loud / normal), the same background (code, "none" or
"not_said") and the same clip length. Agreeing rows go to
``agreed_NNNN.jsonl``; disagreeing ones to ``disagreed_NNNN.jsonl`` with the
fields that differ. Prints disagreement rates per class and field and the role
pairs the reader confused.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from orb.freetext import COUNTABLE
from orb.grammar import NO_BED

_SOFT = {"very_soft", "soft", "distant"}
_LOUD = {"loud", "very_loud", "close"}
# Tranche 2 (v11): a level is read from level words only; distance and place never imply one.
_SOFT_V11 = {"very_soft", "soft"}
_LOUD_V11 = {"loud", "very_loud"}


def _v11_countable(code: str) -> bool:
    from orb.semantics import ACT_ROLE, UNKNOWN_ROLE, role_kind
    if code.startswith("act:"):
        return role_kind(ACT_ROLE, code.split(":")[1]) == "hit"
    if code == UNKNOWN_ROLE:
        return False
    try:
        k = role_kind(code)
    except (KeyError, ValueError):
        k = None
    return k == "hit" if k is not None else code in COUNTABLE


def expected_v11(intent: dict) -> dict:
    """Tranche 2: an act event is `act:<action>:<object or ->` as the label writes it."""
    from orb import freetext as ft
    from orb import natural_v11 as nv
    from orb.semantics import UNKNOWN_ROLE
    sounds, count, loud = Counter(), Counter(), {}
    for st in nv.intent_from_dict(intent).steps:
        for it in st:
            v = ft.v11_item(it)
            if v.role == UNKNOWN_ROLE:  # the reader has no code for it and leaves it out
                continue
            c = nv.readback_key(v.role, v.action, v.obj)
            sounds[c] += 1
            if _v11_countable(c):
                count[c] += it.count
            lv = it.level
            loud[c] = "soft" if lv in _SOFT_V11 else ("loud" if lv in _LOUD_V11 else loud.get(c, "normal"))
    return {"sounds": sounds, "count": count, "loud": loud, "bed": expected_bed(intent), "duration": intent.get("duration")}


def answer_code(s: dict) -> str | None:
    """A reader's sound code; `act` with its action and object becomes `act:<action>:<object or ->`."""
    c = s.get("code")
    if c == "act":
        return f"act:{s.get('action')}:{s.get('object') or '-'}"
    return c


def expected(intent: dict) -> dict:
    if (intent.get("words") or {}).get("v11"):
        return expected_v11(intent)
    items = [s for st in intent["steps"] for s in st]
    sounds = Counter()
    count = Counter()
    loud = {}
    for s in items:
        sounds[s["role"]] += 1
        if s["role"] in COUNTABLE:
            count[s["role"]] += s.get("count", 1)
        lv = s.get("level")
        loud[s["role"]] = "soft" if lv in _SOFT else ("loud" if lv in _LOUD else loud.get(s["role"], "normal"))
    return {"sounds": sounds, "count": count, "loud": loud, "bed": expected_bed(intent), "duration": intent.get("duration")}


def expected_bed(intent: dict) -> set[str]:
    """The background answers that agree. A bed the text left unsaid is `not_said`, also when
    the label's bed is none (dry roles): the text says nothing about it, so `none` is accepted
    there as well (read-back pilot, 2026-11-27)."""
    mode = intent["words"].get("bed_mode")
    if mode == "said":
        return {intent["texture"]}
    if mode == "none":
        return {"none"}
    return {"not_said", "none"} if intent["texture"] == NO_BED else {"not_said"}


def answered(ans: dict, v11: bool = False) -> dict:
    sounds, count, loud = Counter(), Counter(), {}
    for s in ans.get("sounds") or []:
        c = answer_code(s) if v11 else s.get("code")
        sounds[c] += 1
        if (_v11_countable(c) if v11 and c else c in COUNTABLE):
            count[c] += int(s.get("count") or 1)
        lv = s.get("loudness") or "normal"
        loud[c] = lv if lv != "normal" else loud.get(c, "normal")
    dur = ans.get("duration")
    return {"sounds": sounds, "count": count, "loud": loud, "bed": ans.get("background") or "not_said",
            "duration": float(dur) if dur not in (None, "") else None}


def compare(e: dict, g: dict) -> list[str]:
    bad = []
    if e["sounds"] != g["sounds"]:
        bad.append("sounds")
    elif e["count"] != g["count"]:
        bad.append("count")
    if e["sounds"] == g["sounds"] and e["loud"] != g["loud"]:
        bad.append("loudness")
    if g["bed"] not in e["bed"]:
        bad.append("background")
    if (e["duration"] is None) != (g["duration"] is None) or (
            e["duration"] is not None and abs(e["duration"] - g["duration"]) > 0.5):
        bad.append("duration")
    return bad


def between_readers(g1: dict, g2: dict) -> list[str]:
    """Fields where two readers answered differently (reader 1 taken as the reference)."""
    return compare({**g1, "bed": {g1["bed"]}}, g2)


def judge(row: dict, answers: list[dict]) -> tuple[list[list[str]], list[str]]:
    """Per reader: the fields that differ from the intent ("no answer" when missing); and the
    fields where the readers differ from each other (empty with one reader)."""
    e = expected(row["intent"])
    v11 = bool((row["intent"].get("words") or {}).get("v11"))
    rid = row["id"]
    diffs, gs = [], []
    for ans in answers:
        if rid not in ans:
            diffs.append(["no answer"])
            continue
        g = answered(ans[rid], v11)
        gs.append(g)
        diffs.append(compare(e, g))
    apart = sorted({f for g in gs[1:] for f in between_readers(gs[0], g)}) if len(gs) > 1 else []
    return diffs, apart


def _load_answers(d: Path, b: int) -> dict:
    ans = {}
    for x in open(d / f"answers_{b:04d}.jsonl"):
        if x.strip():
            r = json.loads(x)
            ans[r.get("id")] = r
    return ans


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="holds ok_NNNN.jsonl; outputs are written here")
    ap.add_argument("--answers", action="append", default=None,
                    help="a directory of answers_NNNN.jsonl, one per reader (repeat for two readers; default --dir). "
                         "A row is agreed only when every reader agrees with the intent (see --min-agree).")
    ap.add_argument("--min-agree", type=int, default=None,
                    help="agreed when at least this many readers match the intent (default: all of them). "
                         "A reader with no answer for a row does not match it.")
    ap.add_argument("batches", nargs="+", type=int)
    a = ap.parse_args()
    d = Path(a.dir)
    adirs = [Path(p) for p in (a.answers or [a.dir])]
    need = len(adirs) if a.min_agree is None else a.min_agree
    if not 1 <= need <= len(adirs):
        ap.error(f"--min-agree must be between 1 and the number of readers ({len(adirs)})")
    by_class: Counter = Counter()
    bad_class: Counter = Counter()
    fields: Counter = Counter()
    apart_fields: Counter = Counter()
    pairs: Counter = Counter()
    n_ok = n_all = n_missing = n_apart = 0
    for b in a.batches:
        oks = {json.loads(x)["id"]: json.loads(x) for x in open(d / f"ok_{b:04d}.jsonl") if x.strip()}
        answers = [_load_answers(ad, b) for ad in adirs]
        agreed, disagreed = [], []
        for rid, row in oks.items():
            n_all += 1
            diffs, apart = judge(row, answers)
            if apart:
                n_apart += 1
                apart_fields.update(apart)
            if any(df == ["no answer"] for df in diffs):
                n_missing += 1
            diff = sorted({f for df in diffs for f in df})
            for c in row["classes"]:
                by_class[c] += 1
                if diff:
                    bad_class[c] += 1
            fields.update(diff)
            e = expected(row["intent"])
            for ans in answers:
                v11 = bool((row["intent"].get("words") or {}).get("v11"))
                if rid in ans and "sounds" in compare(e, g := answered(ans[rid], v11)):
                    miss, extra = e["sounds"] - g["sounds"], g["sounds"] - e["sounds"]
                    for m in miss:
                        for x in extra or {"(nothing)": 1}:
                            pairs[(m, x)] += 1
                    if not miss:
                        for x in extra:
                            pairs[("(nothing)", x)] += 1
            if sum(1 for df in diffs if not df) < need:
                out = {**row, "differs": diff, "answer": [ans.get(rid) for ans in answers] if len(answers) > 1
                       else answers[0].get(rid)}
                if len(answers) > 1:
                    out["differs_by_reader"] = diffs
                    out["readers_differ"] = apart
                disagreed.append(out)
            else:
                agreed.append(row)
                n_ok += 1
        for name, rows in ((f"agreed_{b:04d}.jsonl", agreed), (f"disagreed_{b:04d}.jsonl", disagreed)):
            with open(d / name, "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
        print(f"batch {b:04d}: {len(agreed)} agree, {len(disagreed)} disagree")
    print(f"total: {n_ok} of {n_all} agree ({n_missing} unanswered by at least one reader"
          + (f"; agreed = at least {need} of {len(adirs)} readers match" if need < len(adirs) else "") + ")")
    if len(adirs) > 1:
        print(f"readers differ from each other on {n_apart} rows; by field: {dict(apart_fields.most_common())}")
    print("disagreement by class:")
    for c in sorted(by_class):
        print(f"  {c:12s} {bad_class[c]:5d} / {by_class[c]:5d}  {bad_class[c] / max(1, by_class[c]):.1%}")
    print("disagreement by field:", dict(fields.most_common()))
    print("confused roles (intent -> reader):")
    for (x, y), n in pairs.most_common(25):
        print(f"  {n:4d}  {x} -> {y}")


if __name__ == "__main__":
    main()
