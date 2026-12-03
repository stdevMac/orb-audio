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

# LABELLING.md 17.29 and 17.30: an unknown sound said as a possibility, or an over-limit unknown
# with none of its kind kept, goes to `optional` as {"role": ["unknown"], "kind": [...]} with no
# count. The scorer already lets an optional unknown take unknown events of its kind; only the
# shared checker in orb.labelscore (frozen with the scoring code) still reports it, so the label
# checker drops exactly that one defect. Every other defect of the sound (a count, a pan, a
# distance, a bad kind) is still reported.
_UNKNOWN_OPTIONAL = ": an unknown sound cannot be optional"

# LABELLING.md 17.3: verbs added to section 16 B4's lists (the lists in orb.labelscore stay frozen).
ONE_SHOT_ADDED = ("hit", "slap", "flop", "lock", "unlock", "pass")
REPEAT_ADDED = ("tick", "clank", "clang", "jingle", "flap", "chime")

# LABELLING.md 17.62: the counting kind of section 16 B1 (labelers and data only; the renderer's
# kinds and the scorer are unchanged). A whoosh, swell or noise sweep is one gesture each, counted
# like a hit; a gallop, a jingle, a drill run, a hammering, a roll, a rally, a bounce run and a
# microwave's beep sequence are one event each, counted like a continuous sound.
COUNT_AS_HIT = ("whoosh", "swell", "noise_sweep")
COUNT_AS_CONTINUOUS = ("hooves", "coins_jingle", "microwave_beep", "drill", "hammer_nail",
                       "skateboard_roll", "ping_pong", "bouncing_ball")

# LABELLING.md 17.65: the noun a role's own material (ROLE_OWN_MATERIAL, 16 D5) must be said on
# before a label or the data treats that material as the bare role. An empty list: the role
# names no thing (the material is the sound itself).
ROLE_OWN_NOUN = {
    "door_slam": ["door"], "cabinet_close": ["cabinet", "cupboard"], "chair_scrape": ["chair"],
    "can_opening": ["can", "tin"], "cutlery_clink": ["cutlery", "fork", "knife", "spoon"],
    "book_close": ["book"], "rock_fall": ["rock", "stone", "boulder"], "cup_set_down": ["cup", "mug"],
    "bottle_open_fizz": ["bottle"], "bottle_fill": ["bottle"], "bouncing_ball": ["ball"],
    "branch_snap": ["branch", "stick", "twig"], "coin_drop": ["coin"], "door_open_creak": ["door"],
    "plastic_bag_rustle": ["bag"], "car_door": ["door"], "sword_draw": ["sword", "blade"],
    "sword_clash": ["sword", "blade"], "hammer_nail": ["hammer", "nail"], "shell_drop": ["shell", "casing"],
    "bell": ["bell"], "church_bell": ["bell"], "bicycle_bell": ["bell"], "metal_clang": [],
}

# LABELLING.md 17.66: a named role whose sound is one action on one object. The role is the label;
# the same sound also lists `act` with that action and object (role [R, "act"]).
CODE_ACT = {
    "door_slam": ["close", "door"], "cup_set_down": ["place", "cup"], "paper_tear": ["tear", "sheet"],
    "cabinet_close": ["close", "cabinet"], "book_close": ["close", "book"], "glass_break": ["break", "pane"],
    "bouncing_ball": ["bounce", "ball"], "knock": ["knock", "door"],
}


def label_defects(row) -> list[str]:
    """check_row under the addendum (LABELLING.md section 17): every defect of one label row."""
    return [e for e in check_row(row) if not (e.endswith(_UNKNOWN_OPTIONAL) and ".optional[" in e)]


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
        errs = label_defects(row)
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
    cont = (cont - set(COUNT_AS_HIT)) | set(COUNT_AS_CONTINUOUS)  # 17.62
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
        "ONE_SHOT_VERBS": list(labelscore.ONE_SHOT_VERBS) + list(ONE_SHOT_ADDED),
        "REPEAT_VERBS": list(labelscore.REPEAT_VERBS) + list(REPEAT_ADDED),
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
        # 17.61: the home bed the scorer reads (labelscore.home_bed: freetext.HOME, then NEW_ROLE_HOME)
        "HOME_BED": {r: labelscore.home_bed(r) for r in score.EVENT_ROLES}, "MAX_EVENTS": grammar.MAX_EVENTS,
        "ROLE_OWN_NOUN": ROLE_OWN_NOUN, "CODE_ACT": CODE_ACT,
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
