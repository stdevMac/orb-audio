"""Check label files (either schema) for defects; exit 1 when any row has one.

Every name is checked against the frozen lists (orb.semantics, orb.score,
orb.grammar); the v3 rules are docs/internal/LABEL-SCHEMA.md. Prints
``file:line: defect`` per defect (never the prompt) and a one-line total.

    python scripts/check_labels.py data/freetext_eval_v3labels.jsonl [more.jsonl ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orb.labelscore import check_row, is_v3  # noqa: E402


def check_file(path: str) -> tuple[int, int, Counter]:
    n = bad = 0
    schemas: Counter = Counter()
    seen: dict[str, int] = {}
    for i, ln in enumerate(open(path), 1):
        if not ln.strip():
            continue
        n += 1
        try:
            row = json.loads(ln)
        except json.JSONDecodeError as e:
            print(f"{path}:{i}: not JSON ({e.msg})")
            bad += 1
            continue
        errs = check_row(row)
        if isinstance(row, dict):
            schemas["v3" if is_v3(row) else "old"] += 1
            p = row.get("prompt")
            if isinstance(p, str):
                if p in seen:
                    errs.append(f"prompt repeats line {seen[p]}")
                seen.setdefault(p, i)
        for e in errs:
            print(f"{path}:{i}: {e}")
        bad += bool(errs)
    return n, bad, schemas


def kinds() -> dict:
    """ROLE_KIND (every event role: continuous or hit) and ACTION_KIND (every action), LABELLING 9 and 16 B1."""
    from orb import freetext, score, semantics
    from orb.render import events

    cont = set(freetext.CONTINUOUS) | set(events.CONTINUOUS_ROLES)
    cont |= {r for r, k in semantics.V11_ROLE_KIND.items() if k == semantics.CONTINUOUS}
    role_kind = {r: ("continuous" if r in cont else "hit") for r in score.EVENT_ROLES if r != semantics.ACT_ROLE}
    action_kind = {a: ("continuous" if semantics.ACTION_STYLE[a][0] == semantics.CONTINUOUS else "hit")
                   for a in semantics.ACTIONS}
    return {"ROLE_KIND": role_kind, "ACTION_KIND": action_kind}


def tables() -> dict:
    """Every closed list a labeler needs, as one JSON object (for a labeler who cannot run code)."""
    from orb import freetext, grammar, labelscore, score, semantics, spacewords
    from orb.render import events

    return {
        **kinds(),
        "ROLE_OWN_MATERIAL": labelscore.ROLE_OWN_MATERIAL,
        "ONE_SHOT_VERBS": list(labelscore.ONE_SHOT_VERBS), "REPEAT_VERBS": list(labelscore.REPEAT_VERBS),
        "SIZE_WORDS": labelscore.SIZE_WORDS, "FORCE_WORDS": labelscore.FORCE_WORDS,
        "FORCE_WORDS_NOTE": ("by position (LABELLING 15.2, 16 E18, S1): hard/soft directly before a surface noun "
                             "describe the surface (no FORCE); a level word on a place is that bed's bed_level "
                             "(16 C10); a SIZE_WORDS word on a sound noun with no thing noun is SIZE (16 S1)"),
        "STRENGTHENERS": list(labelscore.STRENGTHENERS), "HEDGES": list(labelscore.HEDGES),
        "BED_EVENT": labelscore.BED_EVENT,
        "CONTINUOUS_RENDER_ROLES": list(events.CONTINUOUS_ROLES),
        "EVENT_ROLES": list(score.EVENT_ROLES), "BEDS": list(score.TEXTURES) + [grammar.NO_BED],
        "ACTIONS": list(semantics.ACTIONS), "OBJECTS": list(semantics.OBJECTS), "MATERIALS": list(semantics.MATERIALS),
        "LEVELS": list(semantics.LEVELS), "MOTIONS": list(semantics.MOTIONS), "UNKNOWN_KINDS": list(semantics.UNKNOWN_KINDS),
        "MOODS": list(grammar.MOODS), "MOOD_WORDS": freetext.MOOD_WORDS, "SPACES": list(grammar.SPACES),
        "PLACE_WORDS_READ": [[s, p] for s, p, _keep, _d in spacewords._PLACES],
        "OBJECT_MATERIAL": semantics.OBJECT_MATERIAL,
        "LEGACY_EXACT": {"|".join(map(str, k)) if isinstance(k, tuple) else str(k): v
                         for k, v in semantics.LEGACY_EXACT.items()},
        "HOME_BED": {r: freetext.HOME.get(r) for r in score.EVENT_ROLES}, "MAX_EVENTS": grammar.MAX_EVENTS,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--tables", help="write the closed lists a labeler needs to this JSON file and exit")
    args = ap.parse_args()
    if args.tables:
        Path(args.tables).write_text(json.dumps(tables(), indent=1, default=list) + "\n")
        return
    total = total_bad = 0
    for f in args.files:
        n, bad, schemas = check_file(f)
        total += n
        total_bad += bad
        print(f"{f}: {n} rows ({', '.join(f'{v} {k}' for k, v in sorted(schemas.items()))}), {bad} with defects")
    sys.exit(1 if total_bad or total == 0 else 0)


if __name__ == "__main__":
    main()
