"""Compare a blind reader's answers with the intents (P14 1d).

    PYTHONPATH=src python scripts/check_readback.py --dir DIR 1 2 3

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


def expected(intent: dict) -> dict:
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
    mode = intent["words"].get("bed_mode")
    bed = intent["texture"] if mode == "said" else ("none" if mode == "none" or intent["texture"] == NO_BED else "not_said")
    return {"sounds": sounds, "count": count, "loud": loud, "bed": bed, "duration": intent.get("duration")}


def answered(ans: dict) -> dict:
    sounds, count, loud = Counter(), Counter(), {}
    for s in ans.get("sounds") or []:
        c = s.get("code")
        sounds[c] += 1
        if c in COUNTABLE:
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
    if e["bed"] != g["bed"]:
        bad.append("background")
    if (e["duration"] is None) != (g["duration"] is None) or (
            e["duration"] is not None and abs(e["duration"] - g["duration"]) > 0.5):
        bad.append("duration")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("batches", nargs="+", type=int)
    a = ap.parse_args()
    d = Path(a.dir)
    by_class: Counter = Counter()
    bad_class: Counter = Counter()
    fields: Counter = Counter()
    pairs: Counter = Counter()
    n_ok = n_all = n_missing = 0
    for b in a.batches:
        oks = {json.loads(x)["id"]: json.loads(x) for x in open(d / f"ok_{b:04d}.jsonl") if x.strip()}
        ans = {}
        for x in open(d / f"answers_{b:04d}.jsonl"):
            if x.strip():
                r = json.loads(x)
                ans[r.get("id")] = r
        agreed, disagreed = [], []
        for rid, row in oks.items():
            n_all += 1
            e = expected(row["intent"])
            if rid not in ans:
                n_missing += 1
                disagreed.append({**row, "differs": ["no answer"]})
                continue
            g = answered(ans[rid])
            diff = compare(e, g)
            for c in row["classes"]:
                by_class[c] += 1
                if diff:
                    bad_class[c] += 1
            fields.update(diff)
            if "sounds" in diff:
                miss, extra = e["sounds"] - g["sounds"], g["sounds"] - e["sounds"]
                for m in miss:
                    for x in extra or {"(nothing)": 1}:
                        pairs[(m, x)] += 1
                if not miss:
                    for x in extra:
                        pairs[("(nothing)", x)] += 1
            if diff:
                disagreed.append({**row, "differs": diff, "answer": ans[rid]})
            else:
                agreed.append(row)
                n_ok += 1
        for name, rows in ((f"agreed_{b:04d}.jsonl", agreed), (f"disagreed_{b:04d}.jsonl", disagreed)):
            with open(d / name, "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
        print(f"batch {b:04d}: {len(agreed)} agree, {len(disagreed)} disagree")
    print(f"total: {n_ok} of {n_all} agree ({n_missing} unanswered)")
    print("disagreement by class:")
    for c in sorted(by_class):
        print(f"  {c:12s} {bad_class[c]:5d} / {by_class[c]:5d}  {bad_class[c] / max(1, by_class[c]):.1%}")
    print("disagreement by field:", dict(fields.most_common()))
    print("confused roles (intent -> reader):")
    for (x, y), n in pairs.most_common(25):
        print(f"  {n:4d}  {x} -> {y}")


if __name__ == "__main__":
    main()
