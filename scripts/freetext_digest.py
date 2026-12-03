"""Print a digest of the legacy template source, to prove a change leaves it bit for bit.

    PYTHONPATH=src python scripts/freetext_digest.py --seeds 0 1 2 --n 3000

The digest covers the prompt text and every field of its label, for `n` pairs from
each seed, in order. `tests/test_freetext_modes.py` holds the value the current
legacy generator must reproduce.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orb.freetext import sample_pair  # noqa: E402


def digest(seeds, n: int) -> str:
    h = hashlib.sha256()
    for seed in seeds:
        rng = np.random.default_rng(seed)
        for _ in range(n):
            text, spec = sample_pair(rng)
            ev = [(e.role, e.t, e.dur, e.gain_db, e.pan, e.seed, e.distance) for e in spec.events]
            h.update(json.dumps([text, spec.duration, spec.texture, spec.mood, spec.space, ev]).encode())
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n", type=int, default=3000)
    args = ap.parse_args()
    print(digest(args.seeds, args.n))


if __name__ == "__main__":
    main()
