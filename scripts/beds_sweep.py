"""Event-to-bed balance sweep for the v2 beds (P12): how far each bed is from its real place as its
event layers (the ev and wet buses) are scaled, before the bed is levelled to 0.08 RMS.

    ORB_REFS_CACHE=~/orb-work/beds/refs/cache python scripts/beds_sweep.py cafe kitchen --scales 0.5,1,2,4

Per bed and scale: fused distance to the reference class (median over sets of 6 renders, the
evidence table's measure), the CLAP place-prompt share and the label CLAP hears most, and the peak.
12 renders per point (seeds 1000..), the same seeds and length as ``evidence_beds.py``.
Writes ``<out>/sweep.json`` and prints one line per point. Nothing in the recipes is changed.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter

import numpy as np

import evidence_beds as evb
from orb.render import beds

SCALE = {"f": 1.0}
_finish = beds.Bed.finish


def _scaled_finish(self, *a, **k):
    self.ev = self.ev * SCALE["f"]
    self.wet = self.wet * SCALE["f"]
    return _finish(self, *a, **k)


beds.Bed.finish = _scaled_finish


def main() -> None:
    from orb.eval.refdist import distance, get_store

    ap = argparse.ArgumentParser()
    ap.add_argument("beds", nargs="+")
    ap.add_argument("--scales", default="0.5,1,2,4")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--out", default=os.path.expanduser("~/orb-work/beds/sweep"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    store = get_store()
    pnames, T = evb.text_embeddings()
    n = int(evb.DUR * evb.SR)
    res = {}
    for name in a.beds:
        ref, _ = evb.ref_of(name, store)
        for f in (float(s) for s in a.scales.split(",")):
            SCALE["f"] = f
            xs, pk = [], 0.0
            for s in range(a.n):
                y = evb.bed_audio(name, evb.DUR, 1000 + s)
                pk = max(pk, float(np.abs(y).max()))
                xs.append(evb._mono(y, n).astype(np.float32))
            _, C = evb.embed_all(xs)
            top = [pnames[i] for i in (C @ T.T).argmax(axis=1)]
            fs = []
            if ref:
                for k in range(len(xs) // evb.SET):
                    jj = list(range(k * evb.SET, (k + 1) * evb.SET))
                    d = distance([xs[j] for j in jj], ref, evb.SR, store=store, embeddings={"clap": C[jj]})
                    fs.append(d.get("fused"))
            fs = [v for v in fs if v is not None]
            r = {"fused": float(np.median(fs)) if fs else None, "fused_sets": fs,
                 "clap": float(np.mean([t == name for t in top])), "clap_top": Counter(top).most_common(2), "peak": pk}
            res.setdefault(name, {})[str(f)] = r
            print(f"{name:15s} x{f:<4g} fused {r['fused'] if r['fused'] is None else round(r['fused'], 3)}  "
                  f"clap {r['clap']:.2f}  top {r['clap_top']}  peak {pk:.2f}", flush=True)
            with open(os.path.join(a.out, "sweep.json"), "w") as fh:
                json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
