#!/usr/bin/env python3
"""Build the planner's training sources, one file per source (P14 1e).

    PYTHONPATH=src python scripts/build_planner_data.py --name v11 --out-dir ~/orb-work/p14/data \\
        --natural-dir ~/orb-work/gen/natural

Sources (each `{name}_{source}.jsonl`, rows ``{"caption", "spec", "source"[, "classes"]}``,
shuffled, with `{name}_{source}.manifest.json`):

* ``grammar``  grammar captions (`gen_scores` rows, no music), ``--space-p`` of them in a space;
* ``legacy``   the v10 template source (`freetext.sample_pair`, bit for bit as v10);
* ``v11``      the v11 template source (`freetext_v11.sample_v11`, its class shares);
* ``natural``  written texts of the training batches (``--natural-train``, default 1..30),
  stored as (intent, text) and labelled here with `natural_label`, so they follow the
  rules and vocabulary of the tree that builds them. ``agreed_NNNN.jsonl`` (passed the
  blind read-back) is used when present, else ``ok_NNNN.jsonl`` (``--need-readback``
  makes the read-back compulsory);
* ``natural_dev`` the development batches (``--natural-dev``, default 31..34): model
  selection only, never in training;
* ``val_<source>`` a validation split per generated source, its own seed.

The mix is not baked in: `scripts/mix_planner_data.py` picks rows per source from the
manifest at train time. Labels go through `orb.api.spec_to_dict` (via `gen_freetext.spec_dict`),
so a new Spec field needs no change here, and nothing here depends on the vocabulary size:
lengths come from the tokenizer of the tree.

Lengths. ``--max-len`` defaults to the tokenizer's context when it states one, else 1024. A
row that does not fit (longer than max-len, a caption over the tokenizer's caption cap, or
an `encode_pair` / `check_caption` that raises) stops the build with exit code 2 and names
the row. Each manifest has p50 / p99 / p99.9 / max token lengths and the share above 1024.

Leak check (fails the build, exit 3): no training or validation text equals (after `norm`)
an evaluation, blind, feedback or held-out prompt (every file `natural_prompts.eval_paths`
lists; read by path only), no training text equals a natural development text, and no
training text is in a validation split. Generators skip those texts while sampling; the
check re-reads the written files.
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

from gen_freetext import spec_dict  # noqa: E402

from orb import natural_prompts as nat  # noqa: E402
from orb import natural_v11 as nv  # noqa: E402
from orb.data.spec_dataset import index_jsonl, spec_from_row  # noqa: E402
from orb.freetext import sample_pair  # noqa: E402
from orb.grammar import NO_SPACE, caption, sample_score  # noqa: E402
from orb.model import spec_tokenizer as st  # noqa: E402

GENERATED = ("grammar", "legacy", "v11")
FALLBACK_CTX = 1024
REPORT_AT = 1024  # the share of rows above this is reported for every source (the v10 context)


def tokenizer_limits() -> dict:
    """What the tree's tokenizer states: its context and caption cap (the frozen vocabulary
    has them); today's tree states neither, so the build falls back to 1024 and no cap."""
    ctx = next((int(getattr(st, k)) for k in ("CTX", "CONTEXT", "MAX_CTX", "MAX_LEN", "MAX_SEQ_LEN")
                if isinstance(getattr(st, k, None), int)), None)
    cap = getattr(st, "MAX_CAPTION_BYTES", None)
    return {"ctx": ctx, "max_caption_bytes": cap if isinstance(cap, int) else None,
            "check_caption": callable(getattr(st, "check_caption", None)),
            "vocab_size": int(st.SpecTokenizer.vocab_size), "from": "tokenizer" if ctx else "fallback"}


class TooLong(Exception):
    pass


def _fit(tok, text: str, spec, max_len: int, cap: int | None, where: str) -> int:
    """The row's token length; raises TooLong naming the row when it does not fit."""
    try:
        if cap is not None and len(text.encode("utf-8")) > cap:
            raise ValueError(f"caption is {len(text.encode('utf-8'))} bytes, cap {cap}")
        if callable(getattr(st, "check_caption", None)):
            st.check_caption(text)
        n = len(tok.encode_pair(text, spec).input_ids)
    except TooLong:
        raise
    except Exception as e:  # noqa: BLE001 - the tokenizer refusing the row is a row that does not fit
        raise TooLong(f"{where}: {e}: {text[:160]!r}") from e
    if n > max_len:
        raise TooLong(f"{where}: {n} tokens > max-len {max_len}: {text[:160]!r}")
    return n


def write_part(source: str, n: int, seed: int, chunk: tuple[int, int], space_p: float,
               banned: frozenset[str], path: str, max_len: int, cap: int | None) -> dict:
    """Write `n` rows of a generated source (chunk `chunk[0]` of `chunk[1]`, its own seed)."""
    from orb import freetext_v11 as v11

    rng = np.random.default_rng([seed, chunk[0]])
    tok = st.SpecTokenizer()
    skipped: Counter = Counter()
    stats = v11.Stats()
    bal = nat.Balance()
    plan = v11.class_plan(n, rng) if source == "v11" else None
    lengths: list[int] = []
    flags: Counter = Counter()
    t0 = time.time()
    with open(path, "w") as f:
        done = 0
        while done < n:
            classes = None
            if source == "grammar":
                score = sample_score(rng, with_music=False, space_p=space_p)
                score.validate()
                row = {"caption": caption(score), "score": score.to_dict()}
                if nat.norm(row["caption"]) in banned:
                    skipped["banned"] += 1
                    continue
                spec = spec_from_row(row)
                row = {"caption": row["caption"], "spec": spec_dict(spec)}
            elif source == "legacy":
                text, spec = sample_pair(rng)
                if nat.norm(text) in banned:
                    skipped["banned"] += 1
                    continue
                row = {"caption": text, "spec": spec_dict(spec)}
            else:
                text, spec, classes = v11.sample_v11(rng, plan[done], bal, stats, banned)
                row = {"caption": text, "spec": spec_dict(spec), "classes": classes}
            spec = spec_from_row(row)
            lengths.append(_fit(tok, row["caption"], spec, max_len, cap,
                                f"{source} chunk {chunk[0]} row {done}"))
            flags["space"] += spec.space != NO_SPACE
            flags["distance"] += any(e.distance is not None for e in spec.events)
            flags["events"] += len(spec.events)
            row["source"] = source
            f.write(json.dumps(row) + "\n")
            done += 1
    return {"rows": n, "lengths": lengths, "skipped": dict(skipped), "flags": dict(flags),
            "class_rows": dict(stats.rows), "class_tags": dict(stats.tags), "rejects": dict(stats.rejects),
            "seconds": time.time() - t0}


def natural_rows(d: Path, batches: list[int], need_readback: bool, banned: frozenset[str],
                 skip: frozenset[str] = frozenset(), rule4: bool = False) -> tuple[list[dict], dict]:
    """(rows, info) for written batches: re-checked with today's rules, labelled here. With
    `rule4`, a v11 row whose intent fails rule 4 (`natural_v11.rule4_reasons`) is left out."""
    rows, used, dropped = [], {}, Counter()
    for b in batches:
        agreed, ok = d / f"agreed_{b:04d}.jsonl", d / f"ok_{b:04d}.jsonl"
        p = agreed if agreed.exists() else (None if need_readback else (ok if ok.exists() else None))
        if p is None:
            used[b] = None
            continue
        used[b] = p.name
        with open(p) as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                v11_row = nv.is_v11(r["intent"])  # tranche 2: v11 fields, v11 checks
                intent = (nv.intent_from_dict if v11_row else nat.intent_from_dict)(r["intent"])
                why = (nv.check_text_v11 if v11_row else nat.check_text)(r["text"], intent, banned)
                if why is None and not v11_row and nat.when_conflict(nat.writer_row(r["id"], intent)):
                    why = "when fields contradict"
                if why is None and not v11_row:
                    why = nv.check_bg_unspecified(r["text"], intent.words.get("bed_mode"))
                if why is None:
                    why = nv.also_mention_conflict(intent)
                if why is None:
                    why = nv.b4_conflict(r["text"], intent)
                if why is None and rule4 and v11_row:
                    r4 = nv.rule4_reasons(intent)
                    why = f"rule 4 {r4[0]}" if r4 else None
                if why:
                    dropped[why.split(" (")[0].split("'")[0][:48]] += 1
                    continue
                if nat.norm(r["text"]) in skip:
                    dropped["a natural development text"] += 1
                    continue
                spec = (nv.natural_label if v11_row else nat.natural_label)(r["text"], intent)
                why = nv.ruling_conflict(r["text"], spec)
                if why:
                    dropped[why.split(" (")[0].split("'")[0][:48]] += 1
                    continue
                rows.append({"caption": r["text"], "spec": spec_dict(spec), "classes": r.get("classes") or [],
                             "id": r["id"], "source": "natural"})
    return rows, {"batches": {str(k): v for k, v in used.items()}, "dropped": dict(dropped)}


def _merge_info(infos: list[dict]) -> dict:
    """One tranche's info as it was; two tranches as {"batches": {"1": ..., "2": ...}, "dropped": summed}."""
    if len(infos) == 1:
        return infos[0]
    dropped: Counter = Counter()
    for i in infos:
        dropped.update(i["dropped"])
    return {"batches": {f"tranche{k + 1}": i["batches"] for k, i in enumerate(infos)},
            "dropped": dict(dropped), "dropped_by_tranche": [i["dropped"] for i in infos]}


def shuffle_concat(paths: list[str], out: Path, seed: int, skip: set[str] = frozenset()) -> tuple[int, int]:
    """Concatenate part files into `out` in a seeded random row order, leaving out rows
    whose normalised caption is in `skip`. Returns (rows written, rows left out)."""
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
                if skip and nat.norm(json.loads(line)["caption"]) in skip:
                    dropped += 1
                    continue
                written += 1
                f.write(line if line.endswith(b"\n") else line + b"\n")
    finally:
        for h in handles.values():
            h.close()
    return written, dropped


def _write_rows(rows: list[dict], out: Path, seed: int) -> None:
    order = np.random.default_rng(seed).permutation(len(rows))
    with open(out, "w") as f:
        for k in order:
            f.write(json.dumps(rows[k]) + "\n")


def percentiles(lengths) -> dict:
    a = np.asarray(lengths, dtype=np.int64)
    if not a.size:
        return {"p50": 0, "p99": 0, "p99_9": 0, "max": 0, "over_1024": 0, "share_over_1024": 0.0}
    return {"p50": int(np.percentile(a, 50)), "p99": int(np.percentile(a, 99)),
            "p99_9": int(np.percentile(a, 99.9)), "max": int(a.max()),
            "over_1024": int((a > REPORT_AT).sum()), "share_over_1024": round(float((a > REPORT_AT).mean()), 6)}


def _norms(path: Path) -> list[str]:
    with open(path) as f:
        return [nat.norm(json.loads(ln)["caption"]) for ln in f if ln.strip()]


def leak_check(train: list[Path], val: list[Path], dev: Path | None, banned_eval: frozenset[str]) -> dict:
    tr: set[str] = set()
    n_tr = 0
    for p in train:
        xs = _norms(p)
        n_tr += len(xs)
        tr |= set(xs)
    va: set[str] = set()
    for p in val:
        va |= set(_norms(p))
    de = set(_norms(dev)) if dev and dev.exists() else set()
    return {"train_rows": n_tr, "train_unique": len(tr), "eval_prompts_checked": len(banned_eval),
            "dev_texts_checked": len(de), "train_eval_hits": len(tr & banned_eval),
            "val_eval_hits": len(va & banned_eval), "dev_eval_hits": len(de & banned_eval),
            "train_dev_hits": len(tr & de), "train_val_hits": len(tr & va)}


def _batches(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="the build's name, in every file name (v11, ...)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--grammar", type=int, default=100_000)
    ap.add_argument("--legacy", type=int, default=120_000)
    ap.add_argument("--v11", type=int, default=240_000)
    ap.add_argument("--val", type=int, default=1_000, help="validation rows per generated source")
    ap.add_argument("--space-p", type=float, default=0.3, help="share of grammar rows in a space")
    ap.add_argument("--natural-dir", default=None)
    ap.add_argument("--natural-train", default="1-30")
    ap.add_argument("--natural-dev", default="31-34")
    ap.add_argument("--natural2-dir", default=None, help="a second tranche, read like --natural-dir")
    ap.add_argument("--natural2-train", default="1-11")
    ap.add_argument("--natural2-dev", default="12")
    ap.add_argument("--rule4", action="store_true", help="leave out v11 natural rows whose intent fails rule 4")
    ap.add_argument("--need-readback", action="store_true", help="natural rows only from agreed_NNNN.jsonl")
    ap.add_argument("--max-len", type=int, default=None, help="default: the tokenizer's context, else 1024")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()

    t0 = time.time()
    lim = tokenizer_limits()
    max_len = a.max_len or lim["ctx"] or FALLBACK_CTX
    out = Path(a.out_dir).expanduser()
    parts = out / f"{a.name}_parts"
    parts.mkdir(parents=True, exist_ok=True)
    eval_files = nat.eval_paths(ROOT)
    banned_eval = frozenset(nat.load_banned_any(eval_files))
    print(f"{len(banned_eval)} evaluation prompts from {len(eval_files)} files (not shown); "
          f"max-len {max_len} ({lim['from']}), caption cap {lim['max_caption_bytes']}, vocab {lim['vocab_size']}")

    # natural development texts first: no generator may write one into training
    dev_path, dev_info, dev_norms = None, None, frozenset()
    nat_rows: list[dict] = []
    dev_rows: list[dict] = []
    nat_info = None
    tok = st.SpecTokenizer()
    if a.natural_dir:
        tranches = [(Path(a.natural_dir).expanduser(), a.natural_train, a.natural_dev)]
        if a.natural2_dir:
            tranches.append((Path(a.natural2_dir).expanduser(), a.natural2_train, a.natural2_dev))
        devs = [natural_rows(nd, _batches(dv), a.need_readback, banned_eval, rule4=a.rule4) for nd, _, dv in tranches]
        dev_rows = [r for rows, _ in devs for r in rows]
        dev_norms = frozenset(nat.norm(r["caption"]) for r in dev_rows)
        trs = [natural_rows(nd, _batches(tr), a.need_readback, banned_eval, dev_norms, a.rule4)
               for nd, tr, _ in tranches]
        if len(tranches) > 1:  # the two tranches number their ids alike
            for rows, _ in devs[1:] + trs[1:]:
                for r in rows:
                    r["id"] = f"t2:{r['id']}"
        nat_rows = [r for rows, _ in trs for r in rows]
        dev_info, nat_info = _merge_info([i for _, i in devs]), _merge_info([i for _, i in trs])
        for src, rows in (("natural_dev", dev_rows), ("natural", nat_rows)):
            try:
                lens = [_fit(tok, r["caption"], spec_from_row(r), max_len, lim["max_caption_bytes"],
                             f"{src} id {r['id']}") for r in rows]
            except TooLong as e:
                print(f"ROW DOES NOT FIT: {e}", file=sys.stderr)
                return 2
            for r, n in zip(rows, lens):
                r["_len"] = n
        dev_path = out / f"{a.name}_natural_dev.jsonl"
    banned = banned_eval | dev_norms

    sizes = {"grammar": a.grammar, "legacy": a.legacy, "v11": a.v11}
    jobs = []
    for i, src in enumerate(GENERATED):
        for split, n, s in (("train", sizes[src], a.seed * 100 + i), ("val", a.val, a.seed * 100 + 50 + i)):
            if n <= 0:
                continue
            k = 8 if n >= 50_000 else 1  # fixed, not tied to --jobs: the output does not depend on it
            for c in range(k):
                m = n // k + (1 if c < n % k else 0)
                jobs.append(((src, split), (src, m, s, (c, k), a.space_p, banned,
                                            str(parts / f"{src}.{split}.{c}.jsonl"), max_len,
                                            lim["max_caption_bytes"])))
    try:
        with ProcessPoolExecutor(max_workers=a.jobs) as ex:
            futs = [(key, ex.submit(write_part, *args)) for key, args in jobs]
            results = [(key, args, f.result()) for (key, f), (_, args) in zip(futs, jobs)]
    except TooLong as e:
        print(f"ROW DOES NOT FIT: {e}", file=sys.stderr)
        return 2
    gen_s = time.time() - t0

    manifests: dict[str, dict] = {}
    train_files: list[Path] = []
    val_files: list[Path] = []
    if a.natural_dir:
        for src, rows, info, seed in (("natural", nat_rows, nat_info, a.seed * 100 + 7),
                                      ("natural_dev", dev_rows, dev_info, a.seed * 100 + 8)):
            path = out / f"{a.name}_{src}.jsonl"
            lens = [r.pop("_len") for r in rows]
            _write_rows(rows, path, seed)
            cls = Counter(c for r in rows for c in r["classes"])
            manifests[src] = {"source": src, "path": str(path), "rows": len(rows), "seed": seed,
                              "tokens": percentiles(lens), **info,
                              "class_tag_shares": {c: round(v / max(len(rows), 1), 4) for c, v in sorted(cls.items())}}
            if src == "natural":
                train_files.append(path)
    train_norms: set[str] = set()
    for split in ("train", "val"):
        if split == "val":  # a validation row with the caption of any training row is left out
            for p in train_files:
                train_norms |= set(_norms(p))
        for i, src in enumerate(GENERATED):
            got = [(args, r) for key, args, r in results if key == (src, split)]
            if not got:
                continue
            name = src if split == "train" else f"val_{src}"
            path = out / f"{a.name}_{name}.jsonl"
            skip = train_norms if split == "val" else set()
            n, dropped = shuffle_concat([args[6] for args, _ in got], path, a.seed * 1000 + 10 * i + len(split), skip)
            lens = [x for _, r in got for x in r["lengths"]]
            agg = {k: Counter() for k in ("skipped", "flags", "class_rows", "class_tags", "rejects")}
            for _, r in got:
                for k in agg:
                    agg[k].update(r[k])
            m = {"source": name, "path": str(path), "rows": n, "seed": got[0][0][2],
                 "chunks": len(got), "left_out_train_captions": dropped, "tokens": percentiles(lens),
                 "skipped_while_sampling": dict(agg["skipped"]), "flags": dict(agg["flags"]),
                 "seconds": round(sum(r["seconds"] for _, r in got), 1)}
            if src == "v11":
                tot = max(sum(agg["class_rows"].values()), 1)
                m["class_shares"] = {c: round(v / tot, 4) for c, v in sorted(agg["class_rows"].items())}
                m["class_tag_shares"] = {c: round(v / tot, 4) for c, v in sorted(agg["class_tags"].items())}
                m["rejected_draws"] = dict(Counter(agg["rejects"]).most_common(20))
            elif src == "grammar":
                m["space_p"] = a.space_p
            manifests[name] = m
            (train_files if split == "train" else val_files).append(path)
    for p in parts.glob("*.jsonl"):
        os.remove(p)
    parts.rmdir()

    leaks = leak_check(train_files, val_files, dev_path, banned_eval)
    for name, m in manifests.items():
        Path(m["path"]).with_suffix(".manifest.json").write_text(
            json.dumps({**m, "name": a.name, "max_len": max_len, "tokenizer": lim}, indent=1) + "\n")
    report = {"name": a.name, "seed": a.seed, "max_len": max_len, "tokenizer": lim,
              "eval_files_checked": len(eval_files), "sources": manifests, "leaks": leaks,
              "train_sources": [p.name for p in train_files], "val_sources": [p.name for p in val_files],
              "dev_source": dev_path.name if dev_path else None,
              "generate_seconds": round(gen_s, 1), "total_seconds": round(time.time() - t0, 1)}
    (out / f"{a.name}_data.json").write_text(json.dumps(report, indent=1) + "\n")
    for name, m in manifests.items():
        t = m["tokens"]
        print(f"{name:12s} {m['rows']:7d} rows  tokens p50 {t['p50']:4d}  p99 {t['p99']:4d}  p99.9 {t['p99_9']:4d}  "
              f"max {t['max']:4d}  >1024 {t['share_over_1024']:.4%}")
    print("leak check", json.dumps(leaks))
    bad = sum(leaks[k] for k in leaks if k.endswith("_hits"))
    if bad:
        print(f"LEAK: {bad} shared texts, see {out / (a.name + '_data.json')}", file=sys.stderr)
        return 3
    print(f"leak check OK  ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
