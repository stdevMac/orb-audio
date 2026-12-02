#!/usr/bin/env python
"""The hand_clap reference class and its fit split (roles package).

The reference store has no hand-clap class: the FSD50K "Clapping" clips sit in
the store (features and embeddings are there) under the crowd class
"applause". This builds a single-clap class from them, by hand-curated id lists
(slaps, finger snaps, reverb impulse claps, long takes and rounds of applause
left out), in a copy of the store whose index has one more class. Its floors,
ceilings and embedding calibration are computed exactly as
`orb.eval.refdist.build_index` computes them for every other class (same seed
logic, the other classes as the ceiling set). Nothing in the shared store is
written: the copy links the store's feature and embedding files and holds its
own index.json.

The class is split by uploader: one half (open licences only) is what
`scripts/fit_sound.py family hand_clap --ids ...` fits, the other half is
held out; the evidence run removes the fit half from the reference.

    PYTHONPATH=src:scripts python scripts/roles_handclap.py --store ~/orb-work/refs/cache \
        --out ~/orb-work/roles/refcache --split ~/orb-work/roles/hand_clap_split.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

# Clips labelled Clapping that are not one or a few hand claps (listened / read by title).
EXCLUDE = {
    # slaps
    "387756", "387749", "387753", "148997", "388274",
    # finger snaps
    "187956", "187958", "349893", "349896", "371633", "369525", "139334", "212464", "174509", "412157", "210802",
    # reverb impulse-response claps
    "160139", "160140", "160143", "160145", "73088", "175536", "187963", "154399",
    # long takes / rounds of clapping
    "34330", "164435", "428892", "371624", "343407", "231893", "180773",
}
NOT_LABELS = {"Applause", "Crowd", "Cheering", "Speech", "Male_speech_and_man_speaking", "Female_speech_and_woman_speaking",
              "Music", "Singing", "Laughter", "Chatter", "Human_group_actions", "Child_speech_and_kid_speaking"}
MAX_DUR = 6.0
KIND = "impact"
NAME = "hand_clap"


def curated(manifest: str) -> list[dict]:
    out = []
    with open(manifest) as fh:
        for line in fh:
            if not line.strip():
                continue
            c = json.loads(line)
            labs = set(c.get("labels", ()))
            if "Clapping" not in labs or labs & NOT_LABELS or str(c["id"]) in EXCLUDE:
                continue
            if float(c.get("duration", 99)) > MAX_DUR:
                continue
            out.append(c)
    return out


def split(clips: list[dict]) -> tuple[list[dict], list[dict]]:
    """Whole uploaders to one side, by a hash of the uploader name (stable)."""
    fit, held = [], []
    for c in clips:
        h = hashlib.md5(str(c["uploader"]).encode()).digest()[0]
        (fit if h % 2 == 0 else held).append(c)
    if len(held) < 6 or len(fit) < 6:  # degenerate: alternate uploaders instead
        ups = sorted({c["uploader"] for c in clips})
        side = {u: i % 2 for i, u in enumerate(ups)}
        fit = [c for c in clips if side[c["uploader"]] == 0]
        held = [c for c in clips if side[c["uploader"]] == 1]
    return fit, held


def build_class(store, clip_ids: list[int], rng) -> dict:
    """One class entry, as build_index does it (same calibration code path)."""
    from orb.eval.refdist import (FLOOR_SIZES, N_SPLITS, _split, class_scale, cosine_to_centroid, item_distances,
                                  item_typicality, knn_mean, make_ref, overlap, raw_distance)

    kind = KIND
    store.feat(kind)
    clips = [int(c) for c in clip_ids if int(c) in store._rows[kind]]
    sig = store.sigma_global
    groups = [store.clips[c].get("group", str(c)) for c in clips]
    X = store.items(kind, clips)
    scale = class_scale(X, sig[kind])
    full = make_ref(X, scale)
    e = {"kind": kind, "clips": clips, "n_clips": len(clips), "n_items": int(len(X)), "floor": {}}
    for k in FLOOR_SIZES:
        vals = []
        for _ in range(N_SPLITS):
            held, rest = _split(rng, clips, groups, k)
            vals.append(raw_distance(make_ref(store.items(kind, rest), scale), store.items(kind, held), kind)[0])
        e["floor"][str(k)] = [float(v) for v in np.nanmedian(np.stack(vals), axis=0)]
    e["typ_floor"] = float(np.nanmedian(item_typicality(full, X, kind)))
    R, own = store.near_set(kind, clips)
    gid = dict(zip(clips, groups))
    og = np.array([gid[int(c)] for c in own])
    Dm = item_distances(R, R, scale, kind)
    Dm[og[:, None] == og[None, :]] = np.inf
    nn = knn_mean(Dm)
    e["near_floor"] = float(np.nanmean(nn)) if np.isfinite(nn).any() else None
    names = list(store.index["classes"])
    others, typ_o, near_o = [], [], []
    for other in names:
        oe = store.index["classes"][other]
        if overlap(clips, oe["clips"]) >= 0.2:
            continue
        oc = [c for c in oe["clips"] if c not in set(clips)]
        pick = [int(c) for c in rng.permutation(oc)[:6]]
        Xo = store.items(kind, pick)
        if len(Xo):
            others.append(raw_distance(full, Xo, kind)[0])
            typ_o.append(float(np.nanmedian(item_typicality(full, Xo, kind))))
            no = knn_mean(item_distances(store.near_set(kind, pick)[0], R, scale, kind))
            if np.isfinite(no).any():
                near_o.append(float(np.nanmean(no)))
    e["near_ceiling"] = float(np.median(near_o)) if near_o else float("nan")
    e["ceiling"] = [float(v) for v in np.nanmedian(np.stack(others), axis=0)]
    e["ceiling_p10"] = [float(v) for v in np.nanquantile(np.stack(others), 0.1, axis=0)]
    e["typ_ceiling"] = float(np.median(typ_o)) if typ_o else float("nan")
    emb = store.embeddings()
    if emb is not None:
        e["emb"] = {}
        for m in ("clap", "ast"):
            if m not in emb:
                continue
            own_d = cosine_to_centroid(emb[m][clips], emb[m][clips], loo=True)
            oth = []
            for other in names:
                oe = store.index["classes"][other]
                if overlap(clips, oe["clips"]) >= 0.2:
                    continue
                oc = [c for c in oe["clips"] if c not in set(clips)][:6]
                if oc:
                    oth.append(float(np.mean(cosine_to_centroid(emb[m][clips], emb[m][oc]))))
            e["emb"][m] = {"floor": float(np.mean(own_d)), "ceiling": float(np.median(oth)) if oth else float("nan")}
    return e


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default="~/orb-work/refs/cache")
    ap.add_argument("--refs", default="~/orb-work/refs/fsd50k")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", required=True)
    a = ap.parse_args()
    from orb.eval.refdist import RefStore

    src = Path(os.path.expanduser(a.store))
    out = Path(os.path.expanduser(a.out))
    out.mkdir(parents=True, exist_ok=True)
    for f in ("clips.json", "feat_bed.npz", "feat_event.npz", "feat_impact.npz", "embed.npz", "ast_labels.json"):
        p = out / f
        if not p.exists():
            os.symlink(src / f, p)
    store = RefStore(src)
    cl = curated(os.path.join(os.path.expanduser(a.refs), "manifest.jsonl"))
    key_ix = {c["key"]: i for i, c in enumerate(store.clips)}
    cl = [c for c in cl if f"fsd:{c['id']}" in key_ix]
    fit, held = split(cl)
    open_fit = [c for c in fit if c["license"] in ("CC0-1.0", "CC-BY-3.0", "CC-BY-4.0")]
    e = build_class(store, [key_ix[f"fsd:{c['id']}"] for c in cl], np.random.default_rng(0))
    index = json.loads((src / "index.json").read_text())
    index["classes"][NAME] = e
    (out / "index.json").write_text(json.dumps(index))
    info = {"name": NAME, "kind": KIND, "n_curated": len(cl), "n_class": e["n_clips"],
            "fit_ids": [str(c["id"]) for c in open_fit], "held_ids": [str(c["id"]) for c in held],
            "fit_uploaders": sorted({c["uploader"] for c in open_fit}), "held_uploaders": sorted({c["uploader"] for c in held}),
            "licences": sorted({c["license"] for c in cl}), "excluded_by_hand": sorted(EXCLUDE)}
    Path(os.path.expanduser(a.split)).write_text(json.dumps(info, indent=1))
    print(f"{NAME}: {len(cl)} curated clips, class {e['n_clips']} clips / {e['n_items']} items, "
          f"floor(6) {e['floor']['6'][-1]:.3f} ceiling {e['ceiling'][-1]:.3f}, emb {e.get('emb')}; "
          f"fit {len(open_fit)} clips ({len(info['fit_uploaders'])} uploaders), held {len(held)} "
          f"({len(info['held_uploaders'])} uploaders)", flush=True)


if __name__ == "__main__":
    main()
