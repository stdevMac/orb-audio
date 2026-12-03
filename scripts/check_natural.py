"""Check writers' texts against their intents (P14 1d, 1g).

    PYTHONPATH=src python scripts/check_natural.py --dir DIR 1 2 3

For each batch N reads ``key_NNNN.jsonl``, the writer view ``batch_NNNN.jsonl``
and the writer's ``out_NNNN.jsonl`` (``{"id", "text"}`` per line) and writes

* ``ok_NNNN.jsonl``       id, text, classes, intent: the stored pair the build labels;
* ``rejects_NNNN.jsonl``  id, text, reason;
* ``placemiss_NNNN.jsonl`` the rejects whose place the text says but the
  place reader does not read (id, text, want, reason): still rejects, kept
  apart so they can be counted.

Ids must match one to one: a missing, extra or repeated id is a reject with
that reason. A row whose ``when`` fields contradict each other (dumps before
1g) is dropped, as a reject with that reason, and counted on its own. A text
equal (normalised) to any evaluation or blind prompt is rejected; those files
are read by path only. Prints per batch the counts and reasons, and the paste
share: the descriptions and backgrounds found word for word in the texts,
overall and per style, with a warning above 20 % of descriptions.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from orb import natural_prompts as nat
from orb import natural_v11 as nv

ROOT = Path(__file__).resolve().parents[1]
PASTE_WARN = 0.20
WHEN = "when fields contradict"
BG_NONE = "says there is no background"


def _read(path: Path) -> list[dict]:
    rows = []
    with open(path) as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                rows.append({"id": None, "text": line, "_bad": f"line {ln} is not JSON"})
    return rows


def paste_share(views: dict[str, dict], outs: list[dict]) -> dict:
    """Paste counts over every written text that has a writer view."""
    tot = Counter()
    by_style: dict[str, Counter] = defaultdict(Counter)
    for r in outs:
        v = views.get(r.get("id"))
        if v is None or not isinstance(r.get("text"), str):
            continue
        n_d, p_d, n_b, p_b = nat.pasted(v, r["text"])
        c = Counter(rows=1, descs=n_d, desc_pasted=p_d, bgs=n_b, bg_pasted=p_b, rows_pasted=int(p_d > 0 or p_b > 0))
        tot += c
        by_style[v.get("style", "?")] += c
    return {"all": tot, "styles": dict(by_style)}


def _share(c: Counter) -> str:
    d = c["desc_pasted"] / c["descs"] if c["descs"] else 0.0
    b = c["bg_pasted"] / c["bgs"] if c["bgs"] else 0.0
    r = c["rows_pasted"] / c["rows"] if c["rows"] else 0.0
    return (f"descriptions {c['desc_pasted']}/{c['descs']} = {d:.0%}, backgrounds {c['bg_pasted']}/{c['bgs']} = {b:.0%}, "
            f"rows with a paste {r:.0%}")


def check_batch(d: Path, b: int, banned: set[str], out: Path | None = None) -> Counter:
    keys = {r["id"]: r for r in _read(d / f"key_{b:04d}.jsonl")}
    vpath = d / f"batch_{b:04d}.jsonl"
    views = {r["id"]: r for r in _read(vpath)} if vpath.exists() else {}
    outs = _read(d / f"out_{b:04d}.jsonl")
    seen: Counter = Counter(r.get("id") for r in outs)
    ok, rej, miss = [], [], []
    flags: Counter = Counter()
    for r in outs:
        rid, text = r.get("id"), r.get("text")
        conflict = nat.when_conflict(views[rid]) if rid in views else None
        if r.get("_bad"):
            reason = r["_bad"]
        elif rid not in keys:
            reason = "id not in the batch"
        elif seen[rid] > 1:
            reason = "id written more than once"
        elif conflict:
            reason = f"{WHEN}: {conflict}"
        else:
            kd = keys[rid]["intent"]
            if nv.is_v11(kd):
                intent = nv.intent_from_dict(kd)
                reason = nv.check_text_v11(text, intent, banned)
                if not reason:
                    flags.update(nv.flags_v11(text, intent))
            else:
                intent = nat.intent_from_dict(kd)
                # 2026-11-27: an unsaid bed must not be said to be none, in tranche 1 too
                reason = (nv.check_bg_unspecified(text, intent.words.get("bed_mode")) if isinstance(text, str)
                          else None) or nat.check_text(text, intent, banned)
            want = intent.words.get("space")
            if reason and want and reason.lower().startswith(f"place read as none, intent has {want}"):
                miss.append({"id": rid, "text": text, "want": want, "reason": reason})
        if reason:
            rej.append({"id": rid, "text": text, "reason": reason})
        else:
            ok.append({"id": rid, "text": text, "classes": keys[rid]["classes"], "intent": keys[rid]["intent"]})
    for rid in sorted(set(keys) - set(seen)):
        rej.append({"id": rid, "text": None, "reason": "no text for this id"})
    for name, rows in ((f"ok_{b:04d}.jsonl", ok), (f"rejects_{b:04d}.jsonl", rej), (f"placemiss_{b:04d}.jsonl", miss)):
        with open((out or d) / name, "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
    dropped = sum(1 for r in rej if r["reason"].startswith(WHEN))
    reasons = Counter(_kind(r["reason"]) for r in rej if not r["reason"].startswith(WHEN))
    print(f"batch {b:04d}: {len(ok)} ok, {len(rej) - dropped} rejected, {dropped} dropped ({WHEN}) of {len(keys)}; "
          f"{len(miss)} place misses (in placemiss_{b:04d}.jsonl)" +
          ("".join(f"\n  {n:4d}  {k}" for k, n in reasons.most_common()) if reasons else ""))
    ps = paste_share(views, outs)
    if views:
        print(f"  paste: {_share(ps['all'])}")
        for st, c in sorted(ps["styles"].items()):
            print(f"    {st:16s} {_share(c)}")
        a = ps["all"]
        if a["descs"] and a["desc_pasted"] / a["descs"] > PASTE_WARN:
            print(f"  WARNING: batch {b:04d} pastes {a['desc_pasted'] / a['descs']:.0%} of descriptions "
                  f"(over {PASTE_WARN:.0%})")
    else:
        print(f"  paste: no batch_{b:04d}.jsonl, not measured")
    bg = sum(1 for r in rej if r["reason"].startswith(BG_NONE))
    print(f"  unsaid background said to be none: {bg}"
          + (f"; flags on kept rows: {dict(flags)}" if flags else ""))
    return Counter(ok=len(ok), rejected=len(rej) - dropped, dropped=dropped, placemiss=len(miss), rows=len(keys),
                   bg_none=bg, **{f"f_{k}": v for k, v in flags.items()},
                   **{f"p_{k}": v for k, v in ps["all"].items()})


def _kind(reason: str) -> str:
    """The reason without its specifics, for counting."""
    for stem in ("names ", "number ", "count ", "place read", "distances read", "mood word", "mentions ",
                 "clip length", "length ", "label failed", "total of ", "'", BG_NONE, "material ", "distance word",
                 "vague count"):
        if reason.startswith(stem):
            return stem.strip() + " ..."
    return reason


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", help="where ok_/rejects_/placemiss_ go (default: --dir); read-only checks of a "
                                  "frozen tranche pass another directory")
    ap.add_argument("batches", nargs="+", type=int)
    a = ap.parse_args()
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
    banned = nat.load_banned_any(nat.eval_paths(ROOT))
    print(f"{len(banned)} evaluation prompts loaded (not shown)")
    tot: Counter = Counter()
    for b in a.batches:
        if not (Path(a.dir) / f"out_{b:04d}.jsonl").exists():
            print(f"batch {b:04d}: no out_{b:04d}.jsonl yet, skipped")
            continue
        tot += check_batch(Path(a.dir), b, banned, Path(a.out) if a.out else None)
    pt = Counter({k[2:]: v for k, v in tot.items() if k.startswith("p_")})
    print(f"total: {tot['ok']} ok, {tot['rejected']} rejected, {tot['dropped']} dropped of {tot['rows']}; "
          f"{tot['placemiss']} place misses; paste: {_share(pt) if pt['rows'] else 'not measured'}")
    fl = {k[2:]: v for k, v in tot.items() if k.startswith("f_")}
    print(f"unsaid background said to be none: {tot['bg_none']} rejected; flags on kept rows: {fl or 'none'}")


if __name__ == "__main__":
    main()
