"""Write free-text training rows: {"caption": <prompt>, "spec": <Spec dict>}.

    python scripts/gen_freetext.py --n 150000 --seed 11 --out data/freetext_150k.jsonl

A prompt that is in one of the hand-written evaluation sets is never written
(``--exclude``, by default every set in DEFAULT_EXCLUDE). Prompts are compared
after ``norm``: lowercase, punctuation dropped, whitespace collapsed.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orb.freetext import sample_pair  # noqa: E402

# Every hand-written evaluation set. None of their prompts may reach training.
DEFAULT_EXCLUDE = (
    ROOT / "data" / "freetext_eval.jsonl",
    ROOT / "data" / "freetext_blind.jsonl",
    ROOT / "data" / "freetext_blind_v2.jsonl",
    ROOT / "data" / "feedback_eval.jsonl",
)


def norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def load_banned(paths: Iterable[str | Path]) -> set[str]:
    """The normalised prompts of every row in the given jsonl files."""
    banned: set[str] = set()
    for path in paths:
        path = Path(path)
        if not path.exists():
            print(f"warning: exclude file not found, nothing excluded for it: {path}", file=sys.stderr)
            continue
        with open(path) as f:
            banned |= {norm(json.loads(ln)["prompt"]) for ln in f if ln.strip()}
    return banned


def spec_dict(spec) -> dict:
    return {
        "duration": float(spec.duration), "texture": spec.texture, "mood": spec.mood,
        "events": [{"role": e.role, "t": float(e.t), "dur": float(e.dur), "gain_db": float(e.gain_db),
                    "pan": float(e.pan), "seed": int(e.seed),
                    **({"distance": float(e.distance)} if e.distance is not None else {})} for e in spec.events],
        **({"space": spec.space} if spec.space != "none" else {}),
    }


def generate(n: int, seed: int, banned: set[str] | frozenset[str] = frozenset()) -> Iterator[dict | None]:
    """Yield ``n`` training rows; yield None for each sampled prompt that was banned."""
    rng = np.random.default_rng(seed)
    done = 0
    while done < n:
        text, spec = sample_pair(rng)
        if norm(text) in banned:
            yield None
            continue
        yield {"caption": text, "spec": spec_dict(spec)}
        done += 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150000)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", nargs="*", default=[str(p) for p in DEFAULT_EXCLUDE],
                    help="jsonl files whose prompts are never written (default: every hand-written "
                         "evaluation set: ours, both blind sets and the feedback set)")
    args = ap.parse_args()
    banned = load_banned(args.exclude)
    n = skipped = 0
    with open(args.out, "w") as f:
        for row in generate(args.n, args.seed, banned):
            if row is None:
                skipped += 1
                continue
            f.write(json.dumps(row) + "\n")
            n += 1
    print(f"wrote {n} rows to {args.out} (skipped {skipped} eval prompts)")


if __name__ == "__main__":
    main()
