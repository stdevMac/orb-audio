"""Write readback sheets: accepted texts plus the closed list of glosses (P14 1d).

    PYTHONPATH=src python scripts/dump_readback.py --dir DIR 1 2 3

A reader who has not seen the intent reads each accepted text
(``ok_NNNN.jsonl``) and fills in, from a closed list, the sounds with their
counts and loudness, the background and the clip length. Writes
``readback_NNNN.jsonl`` ({"id", "text"} only) and ``readback_codes.json`` (the
closed lists). The reader's answers go to ``answers_NNNN.jsonl``; see
docs/internal/natural-reader-brief.md and scripts/check_readback.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from orb import natural_prompts as nat
from orb.grammar import NO_BED


def codes_v11() -> dict:
    """Tranche 2: every sound and bed, `act` with its action and object, the level fields; no distance."""
    from orb import natural_v11 as nv
    from orb.semantics import ACTIONS, OBJECTS
    return {
        "sounds": nv.readback_sound_codes(),
        "act_actions": {a: nv.ACT_GLOSS[a].format(thing="something") for a in ACTIONS},
        "act_objects": sorted(OBJECTS) + ["-"],
        "backgrounds": {**{k: v for k, v in sorted(nv.BED_GLOSS.items()) if k != NO_BED},
                        "none": "the text says there is no background",
                        "not_said": "the text does not say anything about a background"},
        "loudness": {"soft": "said to be quiet, soft or faint",
                     "loud": "said to be loud or strong",
                     "normal": "nothing said about how loud it is (distance, size or force do not count)"},
    }


def codes() -> dict:
    return {
        "sounds": dict(sorted(nat.ROLE_GLOSS.items())),
        "backgrounds": {**{k: v for k, v in sorted(nat.BED_GLOSS.items()) if k != NO_BED},
                        "none": "the text says there is no background",
                        "not_said": "the text does not say anything about a background"},
        "loudness": {"soft": "said to be quiet, soft, faint or far away",
                     "loud": "said to be loud, strong or up close",
                     "normal": "nothing said about how loud it is"},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--v11", action="store_true", help="tranche 2 codes (new sounds and beds, act, no distance)")
    ap.add_argument("batches", nargs="+", type=int)
    a = ap.parse_args()
    d = Path(a.dir)
    (d / "readback_codes.json").write_text(json.dumps(codes_v11() if a.v11 else codes(), indent=1) + "\n")
    for b in a.batches:
        n = 0
        with open(d / f"ok_{b:04d}.jsonl") as f, open(d / f"readback_{b:04d}.jsonl", "w") as fo:
            for line in f:
                r = json.loads(line)
                fo.write(json.dumps({"id": r["id"], "text": r["text"]}) + "\n")
                n += 1
        print(f"batch {b:04d}: {n} texts to read back")


if __name__ == "__main__":
    main()
