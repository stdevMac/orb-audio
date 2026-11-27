"""Check writers' texts against their intents (P14 1d).

    PYTHONPATH=src python scripts/check_natural.py --dir DIR 1 2 3

For each batch N reads ``key_NNNN.jsonl`` and the writer's ``out_NNNN.jsonl``
(``{"id", "text"}`` per line) and writes ``ok_NNNN.jsonl`` (id, text, classes,
intent: the stored pair the build labels) and ``rejects_NNNN.jsonl`` (id, text,
reason). Ids must match one to one: a missing, extra or repeated id is a
reject with that reason. A text equal (normalised) to any evaluation or blind
prompt is rejected; those files are read by path only. Prints the counts and
reasons per batch.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from orb import natural_prompts as nat

ROOT = Path(__file__).resolve().parents[1]


def _read(path: Path) -> list[dict]:
    rows = []
    with open(path) as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                rows.append({"id": None, "text": line, "_bad": f"line {ln} is not JSON"})
    return rows


def check_batch(d: Path, b: int, banned: set[str]) -> Counter:
    keys = {r["id"]: r for r in _read(d / f"key_{b:04d}.jsonl")}
    outs = _read(d / f"out_{b:04d}.jsonl")
    seen: Counter = Counter(r.get("id") for r in outs)
    ok, rej = [], []
    for r in outs:
        rid, text = r.get("id"), r.get("text")
        if r.get("_bad"):
            reason = r["_bad"]
        elif rid not in keys:
            reason = "id not in the batch"
        elif seen[rid] > 1:
            reason = "id written more than once"
        else:
            reason = nat.check_text(text, nat.intent_from_dict(keys[rid]["intent"]), banned)
        if reason:
            rej.append({"id": rid, "text": text, "reason": reason})
        else:
            ok.append({"id": rid, "text": text, "classes": keys[rid]["classes"], "intent": keys[rid]["intent"]})
    for rid in sorted(set(keys) - set(seen)):
        rej.append({"id": rid, "text": None, "reason": "no text for this id"})
    for name, rows in ((f"ok_{b:04d}.jsonl", ok), (f"rejects_{b:04d}.jsonl", rej)):
        with open(d / name, "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
    reasons = Counter(_kind(r["reason"]) for r in rej)
    print(f"batch {b:04d}: {len(ok)} ok, {len(rej)} rejected of {len(keys)}" +
          ("".join(f"\n  {n:4d}  {k}" for k, n in reasons.most_common()) if rej else ""))
    return Counter(ok=len(ok), rejected=len(rej), rows=len(keys))


def _kind(reason: str) -> str:
    """The reason without its specifics, for counting."""
    for stem in ("names ", "number ", "count ", "place read", "distances read", "mood word", "mentions ",
                 "clip length", "length ", "label failed", "'"):
        if reason.startswith(stem):
            return stem.strip() + " ..."
    return reason


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("batches", nargs="+", type=int)
    a = ap.parse_args()
    banned = nat.load_banned_any(nat.eval_paths(ROOT))
    print(f"{len(banned)} evaluation prompts loaded (not shown)")
    tot: Counter = Counter()
    for b in a.batches:
        tot += check_batch(Path(a.dir), b, banned)
    print(f"total: {tot['ok']} ok, {tot['rejected']} rejected of {tot['rows']}")


if __name__ == "__main__":
    main()
