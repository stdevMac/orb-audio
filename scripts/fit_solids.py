#!/usr/bin/env python
"""Fit the solids engine from the curated open recordings.

    python scripts/fit_solids.py curate            # resolve the rules, freeze the clip ids, print the counts
    python scripts/fit_solids.py fit --jobs 6      # objects + material laws + action statistics -> render/fits/solids/
    python scripts/fit_solids.py hits              # per object: damping state, hit-to-hit spread (closed loop)
    python scripts/fit_solids.py calibrate         # per action cell: the engine's remaining parameters (closed loop)

Reads `~/orb-work/refs/fsd50k` (CC0 / CC-BY clips only; `pack.credit` refuses
anything else). Writes numbers only: one family per object, `_meta.py`
(materials, actions) and `_credits.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from orb.fit import solids, solids_cells  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("curate", "fit", "actions", "hits", "calibrate", "tasks"))
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--only", default="", help="calibrate: comma-separated action cells")
    ap.add_argument("--keys", default="", help="calibrate: only these fits, comma-separated cell|fold (`tasks` lists them)")
    ap.add_argument("--no-cv", action="store_true", help="calibrate: the shipped fit only, no cross-validation folds")
    ap.add_argument("--state", default=os.path.expanduser("~/orb-work/solids/fit_state.json"))
    ap.add_argument("--cal-state", default=os.path.expanduser("~/orb-work/solids/cal_state.json"),
                    help="calibrate: checkpoint of the finished fits; a later call runs only what is missing")
    ap.add_argument("--fresh", action="store_true", help="calibrate: forget the checkpoint")
    a = ap.parse_args()
    if a.cmd == "curate":
        for k, v in solids_cells.freeze().items():
            print(f"{k:16s} {len(v)}")
        return
    if a.cmd == "tasks":
        for t in solids.cal_tasks(only=tuple(q for q in a.only.split(",") if q), cv=not a.no_cv):
            print(f"{t[0]}|{t[2]}")
        return
    if a.cmd == "calibrate":
        if a.fresh and os.path.exists(a.cal_state):
            os.remove(a.cal_state)
        solids.calibrate(a.jobs, only=tuple(q for q in a.only.split(",") if q), cv=not a.no_cv, state=a.cal_state,
                         keys=tuple(q for q in a.keys.split(",") if q))
        return
    if a.cmd == "hits":
        solids.calibrate_hits(a.jobs)
        return
    if a.cmd == "fit":
        objects, bags, credits = solids.fit_objects(a.jobs)
        materials = {m: solids.material_law(b) for m, b in bags.items()}
        with open(a.state, "w") as fh:
            json.dump({"objects": objects, "materials": materials, "credits": credits}, fh)
    with open(a.state) as fh:
        st = json.load(fh)
    for m, law in st["materials"].items():
        print(f"{m:10s} T60(1 kHz) {law['t60_1k']:.3f} s  slope {law['slope']:+.2f}  modes {law['modes']:.0f}  "
              f"modal {law['modal_db']:.1f} dB  contact {1000 * law['contact']:.2f} ms  ({law['events']} events)")
    actions, cr = solids.fit_actions(a.jobs)
    solids.write_meta(solids.mark_sources(st["objects"]), st["materials"], actions, st["credits"] + cr)


if __name__ == "__main__":
    main()
