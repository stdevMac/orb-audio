"""Fit the rotary engine's machine families from open recordings.

    PYTHONPATH=src:scripts python scripts/fit_rotary.py [family ...] [--jobs 4] [--dry]
    PYTHONPATH=src:scripts python scripts/fit_rotary.py family ... --rehead   (head_db only, no fit)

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
    ap.add_argument("--out", default=None, help="write the presets here instead of src/orb/render/fits/rotary")
    ap.add_argument("--diag", default=os.path.expanduser("~/orb-work/rotary/diag.json"))
    ap.add_argument("--resume", action="store_true",
                    help="skip families whose preset and diagnostics this run already wrote (after a crash)")
    ap.add_argument("--rehead", action="store_true",
                    help="no fit: recompute head_db (rotary.headroom) of the presets as installed and rewrite them")
    a = ap.parse_args(argv)
    out_dir = a.out or rotary.OUT
    if a.rehead:
        return rehead(a.families, out_dir)
    man = rotary.manifest()
    os.makedirs(os.path.dirname(a.diag), exist_ok=True)
    for name in a.families:
        old = {}
        if os.path.exists(a.diag):
            with open(a.diag) as fh:
                old = json.load(fh)
        if a.resume and name in old and os.path.exists(os.path.join(out_dir, f"{name}.py")):
            print(f"{name}: done before, skipped (--resume)", flush=True)
            continue
        t0 = time.time()
        fit, held = rotary.split(name, man)
        print(f"{name}: {len(fit)} clips to fit, {len(held)} held out ({len({c['uploader'] for c in held})} uploaders)", flush=True)
        _, d = rotary.build(name, jobs=a.jobs, man=man, write=not a.dry, out_dir=out_dir)
        d["secs"] = round(time.time() - t0, 1)
        # written after every family (the per-clip analyses are cached too): a crash loses one family at most
        old[name] = d
        tmp = a.diag + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(old, fh, indent=1, default=str)
        os.replace(tmp, a.diag)
        sys.stdout.flush()
    return 0


def rehead(families: list[str], out_dir: str) -> int:
    """head_db of each installed preset recomputed by `rotary.headroom` (every other number
    kept as written) and the preset rewritten through `rotary.write_preset`, provenance
    and note kept. For a fix of the headroom alone, without refitting."""
    import importlib

    for name in families:
        mod = importlib.import_module(f"orb.render.fits.rotary.{name}")
        preset = dict(mod.PRESET)
        old = float(preset.get("head_db", 0.0))
        preset["head_db"], peak = rotary.headroom(preset)
        note = mod.__doc__.split("Numbers only (no audio). ", 1)[1].rstrip("\n")
        print(f"{name}: head_db {old:g} -> {preset['head_db']:g} (probe peak before the ceiling {peak:.4f})", flush=True)
        if preset["head_db"] != old:
            rotary.write_preset(name, preset, list(mod.PROVENANCE), out_dir, note=note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
