#!/usr/bin/env python3
"""Build the planner v10 training and validation sets.

    python scripts/build_planner_v10_data.py --out-dir ~/orb-work/p14/data

Writes ``planner_v10_train.jsonl`` (320k rows by default) and
``planner_v10_val.jsonl`` (2k rows), both shuffled, plus ``planner_v10_data.json``
with the counts, sizes, seeds and the leak check.

The mix (v9 was 150k grammar + 300k free-text, from scratch roles):

* 100k grammar pairs (`gen_scores` rows, no music), 30 % of them in a space with
  some event distances. v10 warm-starts from v9, which already writes grammar
  captions at 100 % exact, so a third of v9's grammar share keeps that skill
  while the space and distance tokens are learned where the caption states
  them exactly.
* 200k free-text pairs (`orb.freetext`, with the v10 additions: vague counts,
  "strikes four", clauses that ask for nothing, framed three-to-five-sound
  requests, places and distances read by the same rules as the prompt path).
  This is where v9 fails blind v2 (34 %), so it is the bulk of the set.
* 20k focus pairs: more free-text rows, kept only when they carry what blind v2
  measures worst: three or more different sounds (long mixed: 20 % in v9), a
  counted sound (counts: 44 %), or a place. Rejection-sampled from their own
  seed, so they are not copies of the 200k.

Every part has its own seed (``--seed`` * 100 + part), so the build is
deterministic. No prompt of a hand-written evaluation set (ours, both blind sets,
feedback; `gen_freetext.DEFAULT_EXCLUDE`) is ever written; the leak check
re-reads both outputs and fails the build on any hit, or on a training caption
that is also in the validation set or in ``--heldout`` (`data/heldout_v8.jsonl`,
which `eval_spec` reports on).

Rows are written to part files by worker processes, then shuffled through a
byte-offset index, so memory stays small (offsets, not rows).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from gen_freetext import DEFAULT_EXCLUDE, load_banned, norm, spec_dict  # noqa: E402

from orb.data.spec_dataset import index_jsonl, spec_from_row  # noqa: E402
from orb.freetext import sample_pair  # noqa: E402
from orb.grammar import NO_SPACE, caption, sample_score  # noqa: E402
from orb.model.spec_tokenizer import DIST_MARK, SPACE_MARK, SpecTokenizer  # noqa: E402

PARTS = ("grammar", "freetext", "focus", "val_grammar", "val_freetext")


def _focus(spec) -> bool:
    roles = Counter(e.role for e in spec.events)
    return len(roles) >= 3 or (roles and max(roles.values()) >= 2) or spec.space != NO_SPACE


def write_part(name: str, n: int, seed: int, space_p: float, banned: frozenset[str], path: str,
               chunk: tuple[int, int] = (0, 1)) -> dict:
    """Write rows of one part (the `chunk[0]`-th of `chunk[1]` slices: its own seed) and their stats."""
    rng = np.random.default_rng([seed, chunk[0]])
    tok = SpecTokenizer()
    stats: Counter = Counter()
    lengths = []
    t0 = time.time()
    with open(path, "w") as f:
        done = 0
        while done < n:
            if name in ("grammar", "val_grammar"):
                score = sample_score(rng, with_music=False, space_p=space_p)
                score.validate()
                row = {"caption": caption(score), "score": score.to_dict()}
            else:
                text, spec = sample_pair(rng)
                if norm(text) in banned:
                    stats["banned_skipped"] += 1
                    continue
                if name == "focus" and not _focus(spec):
                    stats["focus_rejected"] += 1
                    continue
                row = {"caption": text, "spec": spec_dict(spec)}
            spec = spec_from_row(row)
            ids = tok.encode_spec(spec)
            lengths.append(len(tok.prompt(row["caption"])) + len(ids))
            stats["space"] += SPACE_MARK in ids
            stats["distance"] += DIST_MARK in ids
            stats["events"] += len(spec.events)
            f.write(json.dumps(row) + "\n")
            done += 1
    lengths = np.asarray(lengths)
    return {"part": name, "chunk": chunk[0], "rows": n, "seconds": time.time() - t0, "stats": dict(stats),
            "len_max": int(lengths.max(initial=0)), "len_sum": int(lengths.sum()),
            "over_1024": int((lengths > 1024).sum())}


def shuffle_concat(paths: list[str], out: Path, seed: int, skip: set[str] = frozenset()) -> tuple[int, int]:
    """Concatenate the part files into `out` in a random (seeded) row order, leaving out
    rows whose normalised caption is in `skip`. Returns (rows written, rows left out)."""
    index = [(p, int(o)) for p in paths for o in index_jsonl(p)]
    order = np.random.default_rng(seed).permutation(len(index))
    handles = {p: open(p, "rb") for p in paths}
    written = dropped = 0
    try:
        with open(out, "wb") as f:
            for k in order:
                p, o = index[k]
                h = handles[p]
                h.seek(o)
                line = h.readline()
                if skip and norm(json.loads(line)["caption"]) in skip:
                    dropped += 1
                    continue
                written += 1
                f.write(line if line.endswith(b"\n") else line + b"\n")
    finally:
        for h in handles.values():
            h.close()
    return written, dropped


def captions(path: Path) -> list[str]:
    with open(path) as f:
        return [json.loads(ln)["caption"] for ln in f if ln.strip()]


def leak_check(train: Path, val: Path, heldout: list[Path], exclude: list[str]) -> dict:
    banned = load_banned(exclude)
    tr = [norm(c) for c in captions(train)]
    va = {norm(c) for c in captions(val)}
    held = set()
    for p in heldout:
        if p.exists():
            held |= {norm(c) for c in captions(p)}
    tr_set = set(tr)
    return {
        "train_rows": len(tr), "train_unique_captions": len(tr_set),
        "eval_prompts_checked": len(banned),
        "train_eval_hits": len(tr_set & banned), "val_eval_hits": len(va & banned),
        "train_val_hits": len(tr_set & va), "train_heldout_hits": len(tr_set & held),
        "heldout_rows_checked": len(held),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--grammar", type=int, default=100_000)
    ap.add_argument("--freetext", type=int, default=200_000)
    ap.add_argument("--focus", type=int, default=20_000)
    ap.add_argument("--val-grammar", type=int, default=1_000)
    ap.add_argument("--val-freetext", type=int, default=1_000)
    ap.add_argument("--space-p", type=float, default=0.3, help="share of grammar rows in a space")
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=2, help="worker processes")
    ap.add_argument("--heldout", nargs="*", default=[str(ROOT / "data" / "heldout_v8.jsonl")])
    ap.add_argument("--exclude", nargs="*", default=[str(p) for p in DEFAULT_EXCLUDE])
    args = ap.parse_args()

    t0 = time.time()
    out = Path(args.out_dir).expanduser()
    parts_dir = out / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    for p in args.exclude:
        if not Path(p).exists():
            sys.exit(f"exclude file missing: {p} (the leak check needs every evaluation set)")
    banned = frozenset(load_banned(args.exclude))
    sizes = dict(grammar=args.grammar, freetext=args.freetext, focus=args.focus,
                 val_grammar=args.val_grammar, val_freetext=args.val_freetext)
    # Large parts are cut into chunks, each with its own seed, so `--jobs` workers share them.
    # The chunk count is fixed (not tied to --jobs), so the output does not depend on it.
    n_chunks = {name: (8 if n >= 50_000 else 1) for name, n in sizes.items()}
    jobs = []
    for i, name in enumerate(PARTS):
        n, k = sizes[name], n_chunks[name]
        for c in range(k):
            m = n // k + (1 if c < n % k else 0)
            jobs.append((name, m, args.seed * 100 + i, args.space_p, banned,
                         str(parts_dir / f"{name}.{c}.jsonl"), (c, k)))
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        results = list(ex.map(write_part, *zip(*jobs)))
    gen_s = time.time() - t0

    train, val = out / "planner_v10_train.jsonl", out / "planner_v10_val.jsonl"
    train_parts = [j[5] for j in jobs if not j[0].startswith("val_")]
    val_parts = [j[5] for j in jobs if j[0].startswith("val_")]
    # A training row with a caption of the held-out set is left out (eval_spec reports on it), and
    # so is a validation row with a training caption (short free-text prompts such as "rain" repeat).
    held = set()
    for p in args.heldout:
        if Path(p).exists():
            held |= {norm(c) for c in captions(Path(p))}
        else:
            print(f"warning: heldout file not found: {p}", file=sys.stderr)
    n_train, train_dropped = shuffle_concat(train_parts, train, args.seed * 100 + 98, held)
    n_val, val_dropped = shuffle_concat(val_parts, val, args.seed * 100 + 99, {norm(c) for c in captions(train)})
    leaks = leak_check(train, val, [Path(p) for p in args.heldout], args.exclude)
    for p in train_parts + val_parts:
        os.remove(p)
    parts_dir.rmdir()

    per_part: dict[str, dict] = {}
    for r in results:
        d = per_part.setdefault(r["part"], {"rows": 0, "seconds": 0.0, "len_max": 0, "len_sum": 0, "over_1024": 0,
                                             "stats": Counter()})
        d["rows"] += r["rows"]
        d["seconds"] += r["seconds"]
        d["len_max"] = max(d["len_max"], r["len_max"])
        d["len_sum"] += r["len_sum"]
        d["over_1024"] += r["over_1024"]
        d["stats"].update(r["stats"])
    for d in per_part.values():
        d["mean_tokens"] = round(d.pop("len_sum") / max(d["rows"], 1), 1)
        d["stats"] = dict(d["stats"])
        d["seconds"] = round(d["seconds"], 1)
    report = {
        "seed": args.seed, "space_p": args.space_p, "jobs": args.jobs,
        "train": {"path": str(train), "rows": n_train, "bytes": train.stat().st_size},
        "val": {"path": str(val), "rows": n_val, "bytes": val.stat().st_size},
        "parts": per_part, "leaks": leaks,
        "train_dropped_heldout_captions": train_dropped, "val_dropped_train_captions": val_dropped,
        "generate_seconds": round(gen_s, 1), "total_seconds": round(time.time() - t0, 1),
    }
    (out / "planner_v10_data.json").write_text(json.dumps(report, indent=2) + "\n")
    for name, d in per_part.items():
        print(f"{name:13s} {d['rows']:7d} rows  space {d['stats'].get('space', 0):6d}  "
              f"dist {d['stats'].get('distance', 0):6d}  mean {d['mean_tokens']:6.1f} tok  max {d['len_max']:4d}  "
              f">1024 {d['over_1024']}  cpu {d['seconds']:.0f}s  {d['stats']}")
    print(f"train {n_train} rows  {train.stat().st_size / 1e6:.1f} MB  {train}")
    print(f"val   {n_val} rows  {val.stat().st_size / 1e6:.1f} MB  {val}")
    print(f"left out: {train_dropped} train rows with a held-out caption, {val_dropped} val rows with a train caption")
    print("leak check", json.dumps(leaks))
    print(f"time  generate {gen_s:.0f}s  total {time.time() - t0:.0f}s")
    bad = leaks["train_eval_hits"] + leaks["val_eval_hits"] + leaks["train_val_hits"] + leaks["train_heldout_hits"]
    if bad:
        sys.exit(f"LEAK: {bad} shared prompts, see {out / 'planner_v10_data.json'}")
    print("leak check OK")


if __name__ == "__main__":
    main()
