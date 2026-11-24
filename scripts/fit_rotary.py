"""Fit the rotary engine's machine families from open recordings.

    PYTHONPATH=src:scripts python scripts/fit_rotary.py [family ...] [--jobs 4] [--dry]

Each family is fitted from its clips (CC0 / CC-BY, FSD50K) minus a quarter
of the uploaders, held out for `scripts/eval_rotary.py`, and written to
`src/orb/render/fits/rotary/<family>.py`. Per-clip analyses are cached in
~/orb-work/rotary/cache.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from orb.fit import rotary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("families", nargs="*", default=list(rotary.FAMILIES))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--dry", action="store_true", help="fit, but do not write presets")
    ap.add_argument("--diag", default=os.path.expanduser("~/orb-work/rotary/diag.json"))
    a = ap.parse_args(argv)
    man = rotary.manifest()
    diags = {}
    for name in a.families:
        t0 = time.time()
        fit, held = rotary.split(name, man)
        print(f"{name}: {len(fit)} clips to fit, {len(held)} held out ({len({c['uploader'] for c in held})} uploaders)", flush=True)
        _, d = rotary.build(name, jobs=a.jobs, man=man, write=not a.dry)
        d["secs"] = round(time.time() - t0, 1)
        diags[name] = d
        sys.stdout.flush()
    os.makedirs(os.path.dirname(a.diag), exist_ok=True)
    old = {}
    if os.path.exists(a.diag):
        with open(a.diag) as fh:
            old = json.load(fh)
    old.update(diags)
    with open(a.diag, "w") as fh:
        json.dump(old, fh, indent=1, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
