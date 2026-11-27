"""Record the v11 render baseline: tests/data/render_baseline_v11.json.

The v10 baseline (``record_render_baseline.py``) is never re-recorded for v11.
This second file holds the v11 sounds as they render today: every new role,
every new bed, every act row of the resolver table, unknown, each motion and
each bed level. Today all of them render through their legacy stand-ins (no
engine row is active), so re-record this file when an engine row goes active:
``python scripts/record_render_baseline_v11.py``.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from record_render_baseline import fingerprint, render_spec_case, sha  # noqa: E402

OUT = ROOT / "tests" / "data" / "render_baseline_v11.json"


def _spec(events: list[dict], texture: str = "none", **kw) -> dict:
    from orb.tools import validate_spec

    v = validate_spec({"duration": 3.0, "texture": texture, "mood": "neutral", "events": events, **kw})
    if not v["valid"]:
        raise ValueError(f"{events} {texture}: {v['errors']}")
    return v["spec"]


def baseline_specs() -> list[tuple[str, dict]]:
    from orb.render.resolve import load_table
    from orb.semantics import LEVELS, MOTIONS, NEW_ROLES, NEW_TEXTURES

    out = []
    for r in NEW_ROLES:
        out.append((f"role/{r}", _spec([{"role": r, "t": 0.5, "seed": 3}])))
    for t in NEW_TEXTURES:
        out.append((f"bed/{t}", _spec([], texture=t)))
    for key in sorted(k for k in load_table() if k.startswith("act:")):
        parts = key[4:].split("/") + ["-"] * 3
        ev = {"role": "act", "t": 0.5, "seed": 3, "action": parts[0]}
        for f, v in zip(("obj", "material", "on"), parts[1:4]):
            if v != "-":
                ev[f] = v
        out.append((f"act/{key[4:]}", _spec([ev])))
    out.append(("unknown", _spec([{"role": "unknown", "t": 0.5, "kind": "other"}])))
    for m in MOTIONS:
        out.append((f"motion/{m}", _spec([{"role": "click", "t": 0.5, "dur": 1.5, "seed": 3, "motion": m}])))
    for lv in LEVELS:
        out.append((f"bed_level/{lv}", _spec([{"role": "click", "t": 0.5, "seed": 3}], texture="rain", bed_level=lv)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="compare against the stored file, write nothing")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    cases = []
    for name, spec in baseline_specs():
        x = render_spec_case(spec)
        cases.append({"name": name, "kind": "spec", "spec": spec, "sha256": sha(x), "fp": fingerprint(x)})

    if args.check:
        stored = {c["name"]: c for c in json.loads(Path(args.out).read_text())["cases"]}
        bad = [c["name"] for c in cases if stored.get(c["name"], {}).get("sha256") != c["sha256"]]
        print(f"{len(cases) - len(bad)}/{len(cases)} bit-identical")
        for b in bad:
            print("  DIFF", b)
        return 1 if bad else 0

    payload = {
        "platform": {"system": platform.system(), "machine": platform.machine(),
                     "numpy": np.__version__, "python": platform.python_version()},
        "cases": cases,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    print(f"wrote {len(cases)} cases -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
