"""Build the schema-v3 copies of the old label files (never edits an old file).

    python scripts/relabel_v3.py            # writes data/<set>_v3labels.jsonl for the four sets
    python scripts/relabel_v3.py --review DIR   # also DIR/<set>.review.jsonl: line, old label, mechanical v3, final v3

Each row is first converted mechanically from its source (below), then the
row's patches from ``data/relabel_v3.tsv`` are applied in order. A patch is a
JSON object merged into the row's top level (a ``null`` value removes the key);
the TSV says, per patch, what changed and which rule of LABELLING.md decided it.

Mechanical conversion of an old row:

* each required role -> a wanted sound ``{"role": [role, *accept[role]], "count": [lo, hi]}``;
* ``any_of`` -> one wanted sound with those roles, ``count`` [1, MAX_EVENTS];
* ``optional`` -> ``optional``; ``texture`` -> ``bed`` (the list as it is);
  ``mood``, ``duration`` copied;
* ``intensity`` soft / loud -> ``force`` ["low"] / ["high"] on every wanted named sound;
* the old ``unknown`` names -> one ``unknown`` sound each, kind "other" (the patch sets the kind);
* ``alt`` -> v3 alternatives (the keys that differ after converting);
* ``note`` / ``v2_note`` -> ``note``; ``source`` and ``tags`` kept.

Sources: ``freetext_eval_v2labels``, ``freetext_blind_v2labels``, ``feedback_eval_v2labels``
(the newest corrected labels of those sets) and ``freetext_blind_v2`` with
``freetext_blind_v2.fixes`` applied by prompt (the audited loosenings,
docs/internal/BLIND-V2-AUDIT.md). Line numbers are the same in source and copy.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orb.grammar import MAX_EVENTS  # noqa: E402
from orb.labelscore import ALT_KEYS, check_row  # noqa: E402

DATA = ROOT / "data"
SETS = {
    "freetext_eval": ("freetext_eval_v2labels", None),
    "freetext_blind": ("freetext_blind_v2labels", None),
    "freetext_blind_v2": ("freetext_blind_v2", "freetext_blind_v2.fixes"),
    "feedback_eval": ("feedback_eval_v2labels", None),
}
TSV = DATA / "relabel_v3.tsv"
TSV_COLS = ("file", "line", "change", "rule", "patch")


def _load(name: str) -> list[dict]:
    return [json.loads(ln) for ln in open(DATA / f"{name}.jsonl") if ln.strip()]


def _sounds(row: dict) -> tuple[list, list]:
    accept = row.get("accept") or {}
    force = {"soft": ["low"], "loud": ["high"]}.get(row.get("intensity"))
    sounds = []
    for r, (lo, hi) in (row.get("roles") or {}).items():
        d = {"role": [r, *[a for a in accept.get(r, ()) if a != r]], "count": [lo, hi]}
        sounds.append(d)
    if row.get("any_of"):
        sounds.append({"role": list(row["any_of"]), "count": [1, MAX_EVENTS]})
    if force:
        for d in sounds:
            d["force"] = list(force)
    for _ in row.get("unknown") or ():
        sounds.append({"role": ["unknown"], "kind": ["other"], "count": [1, 1]})
    return sounds, list(row.get("optional") or [])


def _body(row: dict) -> dict:
    sounds, optional = _sounds(row)
    out = {"sounds": sounds}
    if optional:
        out["optional"] = optional
    out["bed"] = list(row.get("texture") or [])
    if row.get("mood"):
        out["mood"] = list(row["mood"])
    if row.get("duration"):
        out["duration"] = row["duration"]
    return out


def convert(row: dict) -> dict:
    out = {"schema": 3, "prompt": row["prompt"], "tags": list(row.get("tags") or [])}
    out.update(_body(row))
    alts = []
    for a in row.get("alt") or ():
        b = _body({**row, **a, "alt": None})
        diff = {k: v for k, v in b.items() if k in ALT_KEYS and out.get(k) != v}
        for k in ALT_KEYS:
            if k in out and k not in b:
                diff[k] = [] if k in ("optional",) else None
        diff = {k: v for k, v in diff.items() if v is not None}
        if diff:
            alts.append(diff)
    if alts:
        out["alt"] = alts
    notes = [row[k] for k in ("note", "v2_note") if row.get(k)]
    if notes:
        out["note"] = " / ".join(notes)
    if row.get("source"):
        out["source"] = row["source"]
    return out


def load_patches() -> dict[tuple[str, int], list[dict]]:
    out: dict[tuple[str, int], list[dict]] = {}
    if not TSV.exists():
        return out
    with open(TSV, newline="") as f:
        rd = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        assert tuple(rd.fieldnames) == TSV_COLS, rd.fieldnames
        for i, r in enumerate(rd, 2):
            key = (r["file"], int(r["line"]))
            out.setdefault(key, []).append({"patch": json.loads(r["patch"]), "tsv_line": i})
    return out


def apply(row: dict, patch: dict) -> dict:
    out = dict(row)
    for k, v in patch.items():
        if v is None:
            out.pop(k, None)
        else:
            out[k] = v
    return out


def build(review: Path | None) -> int:
    patches = load_patches()
    used = set()
    bad = 0
    for name, (src, fixes) in SETS.items():
        rows = _load(src)
        if fixes:
            fx = {r["prompt"]: r for r in _load(fixes)}
            rows = [fx.get(r["prompt"], r) for r in rows]
        out_name = f"{name}_v3labels.jsonl"
        lines, rev = [], []
        for i, old in enumerate(rows, 1):
            mech = convert(old)
            row = mech
            for p in patches.get((out_name, i), ()):
                row = apply(row, p["patch"])
                used.add((out_name, i))
            for e in check_row(row):
                print(f"{out_name}:{i}: {e}")
                bad += 1
            lines.append(json.dumps(row) + "\n")
            if review:
                rev.append(json.dumps({"line": i, "old": {k: v for k, v in old.items() if k != "prompt"},
                                       "mech": {k: v for k, v in mech.items() if k != "prompt"},
                                       "final": {k: v for k, v in row.items() if k != "prompt"},
                                       "prompt": old["prompt"]}) + "\n")
        (DATA / out_name).write_text("".join(lines))
        if review:
            review.mkdir(parents=True, exist_ok=True)
            (review / f"{name}.review.jsonl").write_text("".join(rev))
    for k in patches:
        if k not in used:
            print(f"relabel_v3.tsv: patch for {k[0]}:{k[1]} matches no row")
            bad += 1
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--review", type=Path)
    args = ap.parse_args()
    sys.exit(1 if build(args.review) else 0)


if __name__ == "__main__":
    main()
