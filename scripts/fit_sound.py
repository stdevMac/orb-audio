#!/usr/bin/env python
"""Fit recordings to presets of the three-part model (`src/orb/render/fits/`).

    # a known family (see orb.fit.library.FAMILIES), from the open reference set
    python scripts/fit_sound.py family glass_clink --jobs 6

    # any class of the reference manifest
    python scripts/fit_sound.py family bell --kind event --classes bell,bicycle_bell

    # your own files (must be CC0 / CC-BY; one credit per file)
    python scripts/fit_sound.py files mug_tap --kind event \
        --clip a.wav:1234:someone:CC0-1.0 --clip b.wav:5678:other:CC-BY-3.0

    # look at one recording without writing anything
    python scripts/fit_sound.py inspect a.wav

Analysis needs scipy and soundfile; the presets it writes need numpy only.
Format and conventions: docs/internal/ENGINES.md.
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

import numpy as np  # noqa: E402

from orb.fit import SR, library, pack, segment, variation  # noqa: E402

FITS = os.path.join(ROOT, "src", "orb", "render", "fits")


def cmd_family(a) -> None:
    fam = library.FAMILIES.get(a.name, {})
    kind = a.kind or fam.get("kind")
    classes = tuple(a.classes.split(",")) if a.classes else fam.get("classes")
    if not kind or not classes:
        sys.exit(f"{a.name}: not in orb.fit.library.FAMILIES; pass --kind and --classes")
    ids = [s for s in a.ids.split(",") if s] if a.ids else None
    if a.curated and ids is None:
        cur = library.curated(a.name)
        if cur is None:
            sys.exit(f"{a.name}: no curated list in {library.CURATED_FILE}")
        ids = cur["fit"]
    rep = library.build(a.name, kind, classes, a.out, a.jobs, a.refs, a.cache, a.limit, a.protos, ids=ids, renv=a.renv,
                        dense=a.dense or bool(fam.get("dense")))
    print(json.dumps(rep))


def cmd_files(a) -> None:
    fits, by_id = {}, {}
    for spec in a.clip:
        path, cid, uploader, lic = spec.rsplit(":", 3)
        clip = {"id": cid, "uploader": uploader, "license": lic, "path": path}
        pack.credit(a.name, clip)  # refuses a closed licence before any work
        by_id[cid] = clip
        fits[cid] = library.fit_clip_events(path) if a.kind == "event" else library.fit_clip_texture(path)
    if a.kind == "event":
        preset, used = library.build_event(fits, by_id, a.protos)
    else:
        preset, used = library.build_texture(fits, by_id)
    path = pack.write(a.name, preset, [pack.credit(a.name, c) for c in used], a.out,
                      f"Fitted from {len(by_id)} files.")
    print(json.dumps({"name": a.name, "path": path, "bytes": os.path.getsize(path), "protos": [c["id"] for c in used]}))


def cmd_inspect(a) -> None:
    x = segment.load(a.path, SR)
    kind = a.kind or segment.kind(x, SR)
    print(f"{a.path}: {len(x) / SR:.2f} s, {kind}")
    if kind == "event":
        for e in library.fit_clip_events(a.path, max_events=a.events):
            i, d = e["inst"], e["diag"]
            m, r, t = variation.part_db(i)
            print(f"  event {e['start'] / SR:7.3f}-{e['end'] / SR:7.3f} s  modes {len(i['modes']['f']):2d}  "
                  f"wavelets {len(i['trans']['f'])}  contact {1e3 * i['contact']:.2f} ms  "
                  f"energy dB modes {m:.1f} resid {r:.1f} trans {t:.1f}  log-mel {d['dist']:.2f} dB  "
                  f"{pack.size(i)} bytes")
            if a.verbose:
                for f, t60, amp in sorted(zip(i["modes"]["f"], i["modes"]["t60"], i["modes"]["a"])):
                    print(f"      {f:9.1f} Hz  T60 {t60:6.3f} s  {20 * np.log10(max(amp, 1e-9)):6.1f} dB")
    else:
        for e in library.fit_clip_texture(a.path):
            p, d = e["inst"], e["diag"]
            print(f"  texture {d['dur']:.1f} s  f0 {d.get('f0', 0):.1f} Hz (periodicity {d.get('periodicity', 0):.2f})  "
                  f"layers kept: {d.get('picked') or '+'.join(['noise'] + list(d.get('layers', [])))}  "
                  + (f"harmonics at {p['har']['f0']:.1f} Hz  " if "har" in p else "")
                  + (f"micro-events {p['ev']['rate']:.1f}/s  " if "ev" in p else "")
                  + f"crest {p.get('crest', 0):.1f}  rms {p.get('rms', 0.1):.3f}  statistics distance {d['dist']:.2f}  "
                  f"{pack.size(p)} bytes")


def cmd_index(a) -> None:
    print(pack.write_index(a.out))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--out", default=FITS)
        p.add_argument("--protos", type=int, default=4)

    p = sub.add_parser("family")
    p.add_argument("name")
    p.add_argument("--kind", choices=("event", "texture"))
    p.add_argument("--classes")
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--ids", default="", help="curated clip ids (comma-separated) instead of the class labels")
    p.add_argument("--renv", default="", help="event families: stored residual envelopes, bands x hop ms (80x8)")
    p.add_argument("--curated", action="store_true", help="fit on the fit part of the sound's curated list "
                   "(orb/fit/curated.json, library.curated)")
    p.add_argument("--dense", action="store_true", help="event families: take the events of clips that are a "
                   "run of them too (a walk; the family's own `dense` flag does the same), see library.clip_events")
    p.add_argument("--refs", default=library.REFS)
    p.add_argument("--cache", default=library.CACHE)
    common(p)
    p.set_defaults(fn=cmd_family)

    p = sub.add_parser("files")
    p.add_argument("name")
    p.add_argument("--kind", choices=("event", "texture"), required=True)
    p.add_argument("--clip", action="append", required=True, help="path:id:uploader:licence")
    common(p)
    p.set_defaults(fn=cmd_files)

    p = sub.add_parser("inspect")
    p.add_argument("path")
    p.add_argument("--kind", choices=("event", "texture"))
    p.add_argument("--events", type=int, default=4)
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(fn=cmd_inspect)

    p = sub.add_parser("index")
    common(p)
    p.set_defaults(fn=cmd_index)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
