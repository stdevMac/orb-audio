"""Reference recordings for the v2 background beds (P12): who is in each place class.

    python scripts/beds_refs.py survey --refs ~/orb-work/refs --out ~/orb-work/beds/refs
    python scripts/beds_refs.py ast    --refs ~/orb-work/refs --out ~/orb-work/beds/refs
    python scripts/beds_refs.py cache  --refs ~/orb-work/refs --out ~/orb-work/beds/refs

``survey`` matches every FSD50K clip (labels + Freesound tags / title /
description) against the place classes of ``refmap.PLACE_CLASSES`` and
writes, per class, the clips on disk, how many more the full FSD50K holds
(open licences only, nothing is downloaded), the uploaders, the clips the
vocal rules turned away, and sample titles: ``survey.json`` / ``survey.md``.

``cache`` builds a private reference cache in ``<out>/cache``: the shared
cache's features and embeddings are linked (never written), the place
classes are added to a copy of its ``index.json`` after the AST purity check
(speech >= 0.5 out), and their floors / ceilings are computed the way
``refdist.build_index`` does. The shared cache is not touched.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from orb.eval import refdist, refmap


def load_fsd(refs: Path):
    fsd = refs / "fsd50k"
    meta: dict[str, dict] = {}
    for part in ("dev", "eval"):
        meta.update(json.loads((fsd / f"FSD50K.metadata/{part}_clips_info_FSD50K.json").read_text()))
    labels: dict[str, list[str]] = {}
    for part in ("dev", "eval"):
        with open(fsd / f"FSD50K.ground_truth/{part}.csv", newline="") as fh:
            for r in csv.DictReader(fh):
                labels[r["fname"]] = r["labels"].split(",")
    disk = {}
    with open(fsd / "manifest.jsonl") as fh:
        for line in fh:
            it = json.loads(line)
            if it.get("bytes"):
                disk[it["id"]] = it
    return meta, labels, disk


def survey(refs: Path, out: Path) -> dict:
    meta, labels, disk = load_fsd(refs)
    res = {}
    for name in refmap.PLACE_CLASSES:
        rc = refmap.REF_CLASSES[name]
        # the same class with no voice / animal / music rule: what the place words alone would take
        open_rc = refmap.replace(rc, no_tags=tuple(w for w in rc.no_tags if w not in refmap.PLACE_NO), animal=True)
        on, full, vocal_turned, upl = [], 0, 0, Counter()
        for cid, m in meta.items():
            lab = labels.get(cid, [])
            if refmap.fsd_match(rc, lab, m):
                full += 1
                if cid in disk:
                    on.append(cid)
                    upl[m.get("uploader", "?")] += 1
            elif refmap.fsd_match(open_rc, [x for x in lab if x not in refmap.VOCAL_LABELS], m):
                vocal_turned += 1  # turned away for voices / animals / music (by label or by word)
        esc = [c for c in rc.esc]
        res[name] = {
            "on_disk": sorted(on, key=int), "n_on_disk": len(on), "n_full_fsd50k": full, "uploaders": len(upl),
            "top_uploaders": upl.most_common(5), "vocal_turned_away": vocal_turned, "esc": esc,
            "titles": [meta[c]["title"][:70] for c in sorted(on, key=int)[:25]],
            "dur_s": round(sum(float(disk[c].get("duration") or 0) for c in on), 1),
        }
        print(f"{name:15s} disk {len(on):4d} (uploaders {len(upl):3d}, {res[name]['dur_s']:7.1f} s)  full {full:4d}  "
              f"turned away (voices/animals) {vocal_turned:4d}  esc {esc}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "survey.json").write_text(json.dumps(res, indent=1))
    lines = ["| class | on disk | uploaders | seconds | full FSD50K (open) | turned away (voice/animal) | ESC-50 |", "|---|---|---|---|---|---|---|"]
    for n, r in res.items():
        lines.append(f"| {n} | {r['n_on_disk']} | {r['uploaders']} | {r['dur_s']} | {r['n_full_fsd50k']} | {r['vocal_turned_away']} | {', '.join(r['esc']) or '-'} |")
    for n, r in res.items():
        lines += ["", f"## {n}", ""] + [f"- {t}" for t in r["titles"]]
    (out / "survey.md").write_text("\n".join(lines) + "\n")
    return res


def _members(refs: Path, out: Path) -> tuple[list[dict], dict[str, list[int]]]:
    sv = json.loads((out / "survey.json").read_text())
    clips = json.loads((refs / "cache" / "clips.json").read_text())["clips"]
    pos = {c["key"]: i for i, c in enumerate(clips)}
    member = {}
    for name in refmap.PLACE_CLASSES:
        ids = [pos[f"fsd:{c}"] for c in sv[name]["on_disk"] if f"fsd:{c}" in pos]
        for cat in refmap.REF_CLASSES[name].esc:
            ids += [i for i, c in enumerate(clips) if c["src"] == "esc50" and _esc_cat(refs, c["key"]) == cat]
        member[name] = sorted(set(ids))
    return clips, member


def fill_ast(refs: Path, out: Path, jobs: int = 2, chunk: int = 64, also: tuple[str, ...] = ()) -> None:
    """AST label probabilities for the place-class clips the shared AST pass never reached.

    The shared ``embed.npz`` has AST rows for 9,216 of its 14,214 clips; most place-class clips
    (the FSD50K clips added under the 12 GB cap) are NaN there, so the purity check kept them
    unchecked and the AST judge read them as label 0 ("Speech"). This computes those rows only,
    resumably (``<out>/ast_places.npz``), and writes a private ``<out>/cache/embed.npz``: the shared
    one with these rows filled. The shared cache is not touched.
    """
    import multiprocessing as mp
    import time

    sys.path.insert(0, str(Path(__file__).parent))
    import eval_refdist  # noqa: E402

    shared = refs / "cache"
    clips, member = _members(refs, out)
    with np.load(shared / "embed.npz") as z:
        data = {k: z[k] for k in z.files}
    P = data["probs"].astype(np.float32)
    labels = json.loads((shared / "ast_labels.json").read_text())
    part = out / "ast_places.npz"
    done: dict[int, np.ndarray] = {}
    if part.exists():
        with np.load(part) as z:
            done = {int(i): p for i, p in zip(z["ids"], z["probs"])}
    # also every clip of the indexed classes named in `also` (the shared classes the beds evidence
    # measures against: wind, waves, traffic, fire, airplane, ...); the real AST judge reads them too
    idx = out / "cache" / "index.json"
    if also and idx.exists():
        classes = json.loads(idx.read_text())["classes"]
        for name in also:
            if name in classes and name not in member:
                member[name] = [int(c) for c in classes[name]["clips"]]
    want = sorted({i for ids in member.values() for i in ids if not np.isfinite(P[i, 0])})
    todo = [i for i in want if i not in done]
    print(f"ast: {len(want)} place clips without AST rows, {len(done)} done, {len(todo)} to do", flush=True)
    t0 = time.time()
    for a in range(0, len(todo), chunk):
        ids = todo[a : a + chunk]
        with mp.get_context("fork").Pool(jobs) as pool:
            xs = pool.map(eval_refdist._load_for_embed, [clips[i]["path"] for i in ids])
        _, probs, lab = eval_refdist.ast_embed(xs)
        if list(lab) != labels:
            raise RuntimeError("AST label order differs from the shared ast_labels.json")
        done.update({i: p for i, p in zip(ids, probs)})
        tmp = out / "ast_places.tmp.npz"
        np.savez(tmp, ids=np.array(sorted(done)), probs=np.stack([done[i] for i in sorted(done)]))
        os.replace(tmp, part)
        print(f"ast {min(a + chunk, len(todo))}/{len(todo)}  {time.time() - t0:.0f} s", flush=True)
    for i, p in done.items():
        P[i] = p
    data["probs"] = P.astype(data["probs"].dtype)
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    tmp = cache / "embed_tmp.npz"
    np.savez(tmp, **data)
    dst = cache / "embed.npz"
    if dst.is_symlink():
        dst.unlink()
    os.replace(tmp, dst)
    left = sum(not np.isfinite(P[i, 0]) for ids in member.values() for i in ids)
    for name in also:
        ids = member.get(name, [])
        top = [labels[int(np.argmax(P[i]))] for i in ids if np.isfinite(P[i, 0])]
        vocal = sum(t in ("Speech", "Music", "Singing", "Conversation") for t in top)
        print(f"ast: {name}: {len(top)}/{len(ids)} clips with rows, top-1 speech/music/singing on {vocal}", flush=True)
    print(f"ast: private {dst} written; place and measured-class clips still without AST rows: {left}", flush=True)


def build_cache(refs: Path, out: Path, also: tuple[str, ...] = ()) -> None:
    """Private index: the place classes, plus the shared classes in `also` purity-checked again
    with the AST rows `fill_ast` added (the shared pass kept their unreached clips unchecked)."""
    shared = refs / "cache"
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    for f in ("clips.json", "feat_bed.npz", "feat_event.npz", "feat_impact.npz", "embed.npz", "ast_labels.json"):
        dst = cache / f
        if not dst.exists():
            os.symlink(shared / f, dst)
    clips, member = _members(refs, out)
    shared_classes = json.loads((shared / "index.json").read_text())["classes"]
    for name in also:
        if name in shared_classes and name not in member:
            member[name] = [int(c) for c in shared_classes[name]["clips"]]
    sys.path.insert(0, str(Path(__file__).parent))
    import eval_refdist  # noqa: E402  (the purity rule, unchanged)

    kept, report = eval_refdist.purity(cache, member)
    index = json.loads((shared / "index.json").read_text())
    store = refdist.RefStore(cache)
    store.index = index
    store.sigma_global = {k: np.array(v) for k, v in index["sigma_global"].items()}
    add = {}
    for name, ids in kept.items():
        rc = refmap.REF_CLASSES[name]
        store.feat(rc.kind)
        ids = [int(c) for c in ids if int(c) in store._rows[rc.kind]]
        if len(ids) >= refmap.MIN_CLIPS:
            add[name] = {"kind": rc.kind, "clips": ids, "n_clips": len(ids)}
        print(f"{name}: {len(member[name])} clips, {len(ids)} after purity ({report['classes'][name]})", flush=True)
    _index_classes(store, index, add)
    (cache / "index.json").write_text(json.dumps(index))
    (out / "purity_places.json").write_text(json.dumps(report, indent=1))
    print(f"cache: {len(add)} place classes added to {cache / 'index.json'}", flush=True)


_ESC: dict[str, str] = {}


def _esc_cat(refs: Path, key: str) -> str:
    if not _ESC:
        with open(refs / "ESC-50-master/meta/esc50.csv", newline="") as fh:
            for r in csv.DictReader(fh):
                _ESC[f"esc:{r['filename']}"] = r["category"]
    return _ESC.get(key, "")


def _index_classes(store, index: dict, add: dict) -> None:
    """Floors, ceilings, typicality and embedding floors of the classes in ``add``,
    measured as ``refdist.build_index`` measures them (the other classes are the
    shared index's, unchanged)."""
    rng = np.random.default_rng(12)
    keep = index["classes"]
    sig = store.sigma_global
    emb = store.embeddings()
    for name, e in add.items():
        keep[name] = e
    for name in add:
        e = keep[name]
        kind, clips = e["kind"], e["clips"]
        groups = [store.clips[c].get("group", str(c)) for c in clips]
        X = store.items(kind, clips)
        scale = refdist.class_scale(X, sig[kind])
        full = refdist.make_ref(X, scale)
        e["n_items"] = int(len(X))
        e["floor"] = {}
        for k in refdist.FLOOR_SIZES:
            vals = []
            for _ in range(refdist.N_SPLITS):
                held, rest = refdist._split(rng, clips, groups, k)
                vals.append(refdist.raw_distance(refdist.make_ref(store.items(kind, rest), scale), store.items(kind, held), kind)[0])
            e["floor"][str(k)] = [float(v) for v in np.nanmedian(np.stack(vals), axis=0)]
        e["typ_floor"] = float(np.nanmedian(refdist.item_typicality(full, X, kind)))
        R, own = store.near_set(kind, clips)
        gid = {c: g for c, g in zip(clips, groups)}
        og = np.array([gid[int(c)] for c in own])
        Dm = refdist.item_distances(R, R, scale, kind)
        Dm[og[:, None] == og[None, :]] = np.inf
        nn = refdist.knn_mean(Dm)
        e["near_floor"] = float(np.nanmean(nn)) if np.isfinite(nn).any() else None
        others, typ_o, near_o = [], [], []
        sc = set(clips)
        for other, eo in keep.items():
            if other == name or refdist.overlap(clips, eo["clips"]) >= 0.2:
                continue
            oc = [c for c in eo["clips"] if c not in sc]
            pick = [int(c) for c in rng.permutation(oc)[:6]]
            Xo = store.items(kind, pick)
            if len(Xo):
                others.append(refdist.raw_distance(full, Xo, kind)[0])
                typ_o.append(float(np.nanmedian(refdist.item_typicality(full, Xo, kind))))
                no = refdist.knn_mean(refdist.item_distances(store.near_set(kind, pick)[0], R, scale, kind))
                if np.isfinite(no).any():
                    near_o.append(float(np.nanmean(no)))
        e["near_ceiling"] = float(np.median(near_o)) if near_o else float("nan")
        e["ceiling"] = [float(v) for v in np.nanmedian(np.stack(others), axis=0)]
        e["ceiling_p10"] = [float(v) for v in np.nanquantile(np.stack(others), 0.1, axis=0)]
        e["typ_ceiling"] = float(np.median(typ_o)) if typ_o else float("nan")
        if emb is not None:
            e["emb"] = {}
            for m in ("clap", "ast"):
                if m not in emb:
                    continue
                own_d = refdist.cosine_to_centroid(emb[m][clips], emb[m][clips], loo=True)
                oth = []
                for other, eo in keep.items():
                    if other == name or refdist.overlap(clips, eo["clips"]) >= 0.2:
                        continue
                    oc = [c for c in eo["clips"] if c not in sc][:6]
                    if oc:
                        oth.append(float(np.mean(refdist.cosine_to_centroid(emb[m][clips], emb[m][oc]))))
                e["emb"][m] = {"floor": float(np.mean(own_d)), "ceiling": float(np.median(oth)) if oth else float("nan")}
        print(f"  {name}: {e['n_clips']} clips, {e['n_items']} items, floor(6)={e['floor']['6'][-1]:.3f}, "
              f"ceiling={e['ceiling'][-1]:.3f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("survey", "ast", "cache"))
    ap.add_argument("--refs", default=os.path.expanduser("~/orb-work/refs"))
    ap.add_argument("--out", default=os.path.expanduser("~/orb-work/beds/refs"))
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--also", default="", help="ast: indexed classes (comma list) whose clips also get AST rows")
    a = ap.parse_args()
    if a.what == "survey":
        survey(Path(a.refs), Path(a.out))
    elif a.what == "ast":
        fill_ast(Path(a.refs), Path(a.out), a.jobs, also=tuple(a.also.split(",")) if a.also else ())
    else:
        build_cache(Path(a.refs), Path(a.out), also=tuple(a.also.split(",")) if a.also else ())


if __name__ == "__main__":
    main()
