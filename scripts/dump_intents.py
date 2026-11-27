"""Write natural-prompt intent batches for writers (P14 1d).

    PYTHONPATH=src python scripts/dump_intents.py --out OUT --first 1 --last 34

Each batch holds 400 rows: ``batch_NNNN.jsonl`` (what the writer sees) and
``key_NNNN.jsonl`` (the machine intent). One balance runs over all batches so
every role and every bed is used often; batches 31..34 are the dev set and are
dumped by the same run, so they come from the same distribution. Prints the
coverage of roles, beds and classes, and fails if a role or bed is used fewer
than --min-uses times.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from orb import natural_prompts as nat

ROWS = 400


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--first", type=int, default=1)
    ap.add_argument("--last", type=int, default=34)
    ap.add_argument("--seed", type=int, default=1411)
    ap.add_argument("--rows", type=int, default=ROWS)
    ap.add_argument("--min-uses", type=int, default=60)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    bal = nat.Balance()
    classes: Counter = Counter()
    styles: Counter = Counter()
    for b in range(a.first, a.last + 1):
        with open(out / f"batch_{b:04d}.jsonl", "w") as fw, open(out / f"key_{b:04d}.jsonl", "w") as fk:
            for i, cls in enumerate(nat.class_plan(a.rows, rng)):
                it = nat.sample_natural(rng, cls, bal)
                bal.add(it)
                rid = f"{b:04d}-{i:03d}"
                fw.write(json.dumps(nat.writer_row(rid, it)) + "\n")
                fk.write(json.dumps(nat.key_row(rid, it)) + "\n")
                classes.update(it.words["classes"])
                styles[it.words["style"]] += 1
    n = (a.last - a.first + 1) * a.rows
    summary = {
        "batches": [a.first, a.last], "rows": n, "seed": a.seed,
        "role_uses_min": min(bal.roles.values()), "role_uses_max": max(bal.roles.values()),
        "bed_uses_min": min(bal.beds.values()), "bed_uses_max": max(bal.beds.values()),
        "classes": {k: round(v / n, 3) for k, v in sorted(classes.items())},
        "styles": dict(sorted(styles.items())),
        "rare_roles": sorted(bal.roles.items(), key=lambda kv: kv[1])[:5],
    }
    (out / "dump_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    low = [r for r, c in bal.roles.items() if c < a.min_uses] + [t for t, c in bal.beds.items() if c < a.min_uses]
    if low:
        raise SystemExit(f"used fewer than {a.min_uses} times: {low}")


if __name__ == "__main__":
    main()
