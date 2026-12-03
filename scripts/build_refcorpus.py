#!/usr/bin/env python3
"""Build the FSD50K half of the reference corpus (the other half is ESC-50).

    python -I scripts/build_refcorpus.py select   --root ~/orb-work/refs/fsd50k
    python -I scripts/build_refcorpus.py download --root ~/orb-work/refs/fsd50k --jobs 4 --max-gb 10.0

``select`` reads the FSD50K metadata and ground truth (unpacked under ROOT as
``FSD50K.metadata/`` and ``FSD50K.ground_truth/``) and writes
``ROOT/manifest.jsonl``: one line per clip that a reference class of
``orb.eval.refmap`` wants, with its labels, licence, uploader and Freesound
URL. Only CC0 and CC-BY clips are ever listed; CC-BY-NC and Sampling+ clips
are skipped at this step, so they are never downloaded.

``download`` fetches the listed clips one file at a time from the public
Hugging Face mirror into ``ROOT/clips/``, at most ``--jobs`` at once, with
retries, and stops at the size budget. Clips are taken class by class in
turn (best clip of every class first), so stopping early costs every class
the same. The manifest is rewritten with duration and size of what arrived.

The audio is for analysis only and is never committed. The manifest is what
a CC-BY attribution list is made from (``attribution`` prints one).

Standard library only: nothing downloaded is ever imported or executed.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
MIRROR = "https://huggingface.co/datasets/Fhrozen/FSD50k/resolve/main/clips/{split}/{id}.wav"
USER_AGENT = "orb-refdist/0.1"


def _refmap():
    # refmap is plain data; load it by path so this script needs no numpy.
    import importlib.util

    spec = importlib.util.spec_from_file_location("_refmap", HERE.parent / "src/orb/eval/refmap.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_refmap"] = mod
    spec.loader.exec_module(mod)
    return mod


def read_fsd(root: Path):
    """-> ({id: info}, [(id, split, labels)], {id: present-and-predominant?})"""
    info: dict = {}
    rows = []
    for split in ("dev", "eval"):
        info.update(json.loads((root / f"FSD50K.metadata/{split}_clips_info_FSD50K.json").read_text()))
        with open(root / f"FSD50K.ground_truth/{split}.csv", newline="") as fh:
            for r in csv.DictReader(fh):
                rows.append((r["fname"], split, r["labels"].split(",")))
    pp = {}
    p = root / "FSD50K.metadata/pp_pnp_ratings_FSD50K.json"
    if p.exists():
        for fid, by_mid in json.loads(p.read_text()).items():
            votes = [v for vs in by_mid.values() for v in vs]
            pp[fid] = bool(votes) and min(votes) >= 1.0
    return info, rows, pp


def read_ids(path: Path | None) -> set[str]:
    """Clip ids from a text file (any line holding ``clip <id>`` or a bare id)."""
    if path is None:
        return set()
    import re

    out = set()
    for line in path.expanduser().read_text().splitlines():
        m = re.search(r"(?:clip\s+)?(\d+)", line)
        if m:
            out.add(m.group(1))
    return out


def select(root: Path, cap: int, protect: set[str] = frozenset()) -> list[dict]:
    R = _refmap()
    info, rows, pp = read_fsd(root)
    ranked: dict[str, list[str]] = {}
    member: dict[str, list[str]] = {}
    meta = {fid: (split, labels) for fid, split, labels in rows}
    for name, rc in R.REF_CLASSES.items():
        hits = [fid for fid, _, labels in rows if R.fsd_match(rc, labels, info[fid])]
        hits.sort(key=lambda f: R.fsd_rank(rc, f, meta[f][1], pp.get(f, False)))
        ranked[name] = hits[: R.cap_of(name, cap)]
    # class by class in turn: every class's best clip, then every second best...
    order: list[str] = []
    seen = set()
    for i in range(max(cap, R.CAP_WIDE)):
        for name in ranked:
            if i < len(ranked[name]) and ranked[name][i] not in seen:
                seen.add(ranked[name][i])
                order.append(ranked[name][i])
    # clips a committed preset credits stay listed whatever the caps say
    for fid in sorted(protect):
        if fid in meta and fid not in seen and R.OPEN_LICENSES.get(info[fid].get("license", "")):
            seen.add(fid)
            order.append(fid)
    for name, rc in R.REF_CLASSES.items():
        for fid in order:
            if R.fsd_match(rc, meta[fid][1], info[fid]):
                member.setdefault(fid, []).append(name)
    out = []
    for fid in order:
        split, labels = meta[fid]
        m = info[fid]
        out.append(
            {
                "id": fid,
                "split": split,
                "labels": labels,
                "license": R.OPEN_LICENSES[m["license"]],
                "license_url": m["license"],
                "uploader": m.get("uploader", ""),
                "title": m.get("title", ""),
                "url": f"https://freesound.org/s/{fid}/",
                "classes": member.get(fid, []),
                "selected_for": [n for n in ranked if fid in set(ranked[n])],
                "protected": fid in protect,
                "duration": None,
                "bytes": None,
            }
        )
    # what is already on disk keeps its size and duration
    for it in out:
        wi = wav_info(root / "clips" / f"{it['id']}.wav")
        if wi:
            it["duration"], it["bytes"] = round(wi[0], 3), wi[1]
    return out


def prune(root: Path, protect: set[str], dry: bool) -> None:
    """Delete clips on disk that the manifest no longer lists (never a protected one)."""
    listed = {it["id"] for it in read_manifest(root)}
    n = size = kept = 0
    for p in sorted((root / "clips").glob("*.wav")):
        if p.stem in listed:
            continue
        if p.stem in protect:
            kept += 1
            continue
        n += 1
        size += p.stat().st_size
        if not dry:
            p.unlink()
    print(f"{'would delete' if dry else 'deleted'} {n} unlisted clips, {size / 1e9:.2f} GB; {kept} protected clips kept")


def write_manifest(root: Path, items: list[dict]) -> None:
    tmp = root / "manifest.jsonl.tmp"
    with open(tmp, "w") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    os.replace(tmp, root / "manifest.jsonl")


def read_manifest(root: Path) -> list[dict]:
    with open(root / "manifest.jsonl") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def wav_info(path: Path) -> tuple[float, int] | None:
    """(seconds, bytes) of a PCM wav, or None when it is not one."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(12)
        if head[:4] != b"RIFF" or head[8:12] != b"WAVE":
            return None
        with wave.open(str(path), "rb") as w:
            return w.getnframes() / float(w.getframerate()), path.stat().st_size
    except (wave.Error, OSError, EOFError, ZeroDivisionError):
        return None


def fetch(url: str, dest: Path, tries: int = 5) -> str:
    part = dest.with_suffix(".part")
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as fh:
                while True:
                    chunk = r.read(1 << 16)
                    if not chunk:
                        break
                    fh.write(chunk)
            if wav_info(part) is None:
                part.unlink(missing_ok=True)
                return "not-wav"
            os.replace(part, dest)
            return "ok"
        except urllib.error.HTTPError as e:
            part.unlink(missing_ok=True)
            if e.code in (404, 403, 401):
                return f"http-{e.code}"
            time.sleep(min(60.0, 2.0 * 2**attempt))
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            part.unlink(missing_ok=True)
            time.sleep(min(60.0, 2.0 * 2**attempt))
    return "failed"


def download(root: Path, jobs: int, max_gb: float) -> None:
    items = read_manifest(root)
    clips = root / "clips"
    clips.mkdir(exist_ok=True)
    budget = int(max_gb * 1e9)
    lock = threading.Lock()
    state = {"bytes": 0, "ok": 0, "bad": 0, "stop": False}
    for it in items:
        p = clips / f"{it['id']}.wav"
        if p.exists():
            state["bytes"] += p.stat().st_size

    def work(it: dict) -> None:
        p = clips / f"{it['id']}.wav"
        if not p.exists():
            with lock:
                if state["stop"] or state["bytes"] >= budget:
                    state["stop"] = True
                    return
            status = fetch(MIRROR.format(split=it["split"], id=it["id"]), p)
            with lock:
                if status == "ok":
                    state["bytes"] += p.stat().st_size
                    state["ok"] += 1
                else:
                    state["bad"] += 1
                    it["error"] = status
                n = state["ok"] + state["bad"]
                if n % 200 == 0:
                    print(f"{n} fetched, {state['bad']} failed, {state['bytes'] / 1e9:.2f} GB", flush=True)
        wi = wav_info(p) if p.exists() else None
        if wi:
            it["duration"], it["bytes"] = round(wi[0], 3), wi[1]
            it.pop("error", None)

    with ThreadPoolExecutor(max_workers=max(1, min(jobs, 8))) as ex:
        list(ex.map(work, items))
    write_manifest(root, items)
    have = [it for it in items if it["bytes"]]
    print(
        f"done: {len(have)}/{len(items)} clips on disk, {sum(it['bytes'] for it in have) / 1e9:.2f} GB, "
        f"{state['bad']} failed, budget stop: {state['stop']}"
    )


def summary(root: Path) -> None:
    items = read_manifest(root)
    have = [it for it in items if it["bytes"]]
    lic: dict[str, int] = {}
    per: dict[str, int] = {}
    for it in have:
        lic[it["license"]] = lic.get(it["license"], 0) + 1
        for c in it["classes"]:
            per[c] = per.get(c, 0) + 1
    print(f"{len(have)} clips, {sum(it['bytes'] for it in have) / 1e9:.2f} GB, "
          f"{sum(it['duration'] for it in have) / 3600:.1f} h; licences {lic}")
    print(json.dumps(dict(sorted(per.items())), indent=0))


def attribution(root: Path) -> None:
    for it in read_manifest(root):
        if it["bytes"]:
            print(f"freesound:{it['id']} by {it['uploader']} ({it['license']}) {it['url']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["select", "prune", "download", "summary", "attribution"])
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--cap", type=int, default=150, help="clips per reference class (refmap.CLASS_CAP lowers it per class, refmap.WIDE_CELLS take up to CAP_WIDE)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--max-gb", type=float, default=10.0, help="stop when the listed clips on disk reach this size")
    ap.add_argument("--protect", type=Path, help="text file of clip ids that presets credit: always listed, never pruned")
    ap.add_argument("--dry-run", action="store_true", help="prune: only say what would go")
    a = ap.parse_args()
    root = a.root.expanduser()
    if a.cmd == "select":
        items = select(root, a.cap, read_ids(a.protect))
        if a.dry_run:
            have = [it for it in items if it["bytes"]]
            print(f"{len(items)} clips would be listed; {len(have)} of them on disk, {sum(it['bytes'] for it in have) / 1e9:.2f} GB")
            per: dict[str, list[int]] = {}
            for it in items:
                for c in it["classes"]:
                    n = per.setdefault(c, [0, 0])
                    n[0] += 1
                    n[1] += bool(it["bytes"])
            for c, (n, h) in sorted(per.items()):
                print(f"  {c:26s} listed {n:4d}  on disk {h:4d}  to fetch {n - h:4d}")
            for it in items:  # for a look at what the keyword rules would bring in
                if not it["bytes"]:
                    print(f"  new {it['id']} [{', '.join(it['selected_for'])}] {it['title'][:60]} | {','.join(it['labels'])[:60]}")
            return
        if (root / "manifest.jsonl").exists():
            os.replace(root / "manifest.jsonl", root / f"manifest.{time.strftime('%Y%m%d-%H%M%S')}.bak.jsonl")
        write_manifest(root, items)
        print(f"{len(items)} clips listed in {root / 'manifest.jsonl'}")
    elif a.cmd == "prune":
        prune(root, read_ids(a.protect), a.dry_run)
    elif a.cmd == "download":
        download(root, a.jobs, a.max_gb)
    elif a.cmd == "summary":
        summary(root)
    else:
        attribution(root)


if __name__ == "__main__":
    main()
