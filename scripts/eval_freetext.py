"""Score the planner on hand-written free-text prompts (data/freetext_eval.jsonl).

Each row says what a reasonable Spec must contain. A prompt passes when every
stated check holds; nothing else is scored, so any sensible layout passes. The
scoring itself lives in `orb.labelscore`; this is the command.

Two label schemas:

* old (``roles {role: [lo, hi]}``, ``optional``, ``accept``, ``alt``,
  ``any_of``, ``texture``, ``mood``, ``intensity``, ``duration``): scored by the
  old rules, unchanged (an ``unknown`` event is neutral on such a row).
  Checks: roles, extras, texture, mood, intensity, duration.
* v3 (``"schema": 3``, a list of wanted sounds; ``docs/internal/LABEL-SCHEMA.md``):
  roles, extras, texture, bed_level, fields, unknown always; mood, duration,
  space, distance, order, pan where the label states them. A soft or loud word
  is a FORCE value, checked by ``fields`` only (LABELLING.md 15.5): the old
  gain-based ``intensity`` check never runs on a v3 row.
  ``resolve`` (exact / family / nearest / none / missing per wanted sound, from
  `orb.render.resolve`) is reported next to them and never counts in "all".

Routes:
  raw     the prompt goes straight to the planner (what `orb.generate` does)
  helper  the site's keyword helper (site/app.js `translate`, run in node)
          writes a grammar caption first, which then goes through the same
          routing as `orb.generate` (no-bed captions read exactly, the rest
          planned). A prompt the helper cannot read fails.

The set is split by a hash of the prompt into "dev" and "test" halves; report
both, tune nothing on "test".

    python scripts/eval_freetext.py --planner weights/planner.pt --route raw helper

``--detail`` adds, without changing the numbers above: a 95% Wilson interval
and the k/n behind every rate, "present" (every required sound is there,
counts ignored) and "counts" (the count ranges hold, over the rows where the
sounds are present), and per-tag counts. ``--by-tag`` adds the rate of every
check per tag. ``--specs`` scores the Specs of an earlier ``--out`` file
instead of planning (no weights needed).

    python scripts/eval_freetext.py --data data/freetext_blind_v2.jsonl --detail
    python scripts/eval_freetext.py --data data/freetext_blind_v2_v3labels.jsonl --specs out.jsonl --by-tag
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orb.grammar import NO_BED, parse_caption  # noqa: E402
from orb.labelscore import (  # noqa: E402
    OLD_CHECKS,
    OLD_DETAIL_CHECKS,
    RESOLVE_KEYS,
    V3_CHECKS,
    V3_DETAIL_CHECKS,
    no_spec,
    score,
)
from orb.unknowns import find_unknowns  # noqa: E402

# Old checks first, so an old-schema file prints exactly what it printed before v3.
CHECKS = OLD_CHECKS + tuple(c for c in V3_CHECKS if c not in OLD_CHECKS)
DETAIL_CHECKS = OLD_DETAIL_CHECKS + tuple(c for c in V3_DETAIL_CHECKS if c not in OLD_DETAIL_CHECKS)


def split_of(prompt: str, blind: bool = False) -> str:
    if blind:
        return "test"
    return "dev" if int(hashlib.md5(prompt.encode()).hexdigest(), 16) % 2 == 0 else "test"


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """The Wilson score interval for k successes in n trials (95% by default)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def rate(xs: list[bool]) -> dict:
    k, n = sum(xs), len(xs)
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "ci95": [round(lo, 4), round(hi, 4)]}


def detail(results: list[dict]) -> dict:
    line = {"pass": rate([r["ok"]["all"] for r in results])}
    for c in DETAIL_CHECKS:
        xs = [r["ok"][c] for r in results if c in r["ok"]]
        if xs:
            line[c] = rate(xs)
    return line


def resolve_shares(results: list[dict]) -> dict | None:
    """Share of wanted sounds (v3 rows) whose first matched event resolves exact / family / nearest / none,
    or that is missing. Not part of "all"."""
    tot = dict.fromkeys(RESOLVE_KEYS, 0)
    seen = False
    for r in results:
        rep = r["ok"].get("resolve")
        if rep:
            seen = True
            for k in RESOLVE_KEYS:
                tot[k] += rep.get(k, 0)
    n = sum(tot.values())
    if not seen or not n:
        return None
    return {"n_sounds": n, **{k: round(v / n, 4) for k, v in tot.items()}}


def by_check(results: list[dict]) -> dict:
    line = {"n": len(results), "pass": round(sum(r["ok"]["all"] for r in results) / len(results), 4)}
    for c in DETAIL_CHECKS:
        xs = [r["ok"][c] for r in results if c in r["ok"]]
        if xs:
            line[c] = f"{sum(xs)}/{len(xs)}"
    return line


def helper_captions(prompts: list[str]) -> list[str | None]:
    out = subprocess.run(
        ["node", str(ROOT / "scripts" / "helper_translate.mjs")],
        input="\n".join(json.dumps(p) for p in prompts) + "\n",
        capture_output=True, text=True, check=True,
    ).stdout.strip().split("\n")
    return [None if json.loads(ln) is None else json.loads(ln)["caption"] for ln in out]


def load_specs(path: str, rows: list[dict], routes: list[str]) -> dict:
    """(route, row index) -> (caption, Spec or None) from an earlier --out file."""
    from orb.api import dict_to_spec

    seen: dict[str, int] = defaultdict(int)
    out = {}
    for ln in open(path):
        if not ln.strip():
            continue
        r = json.loads(ln)
        route = r["route"]
        if route not in routes:
            continue
        i = seen[route]
        seen[route] += 1
        if i >= len(rows) or rows[i]["prompt"] != r["prompt"]:
            raise SystemExit(f"--specs: {path} row {i} of route {route} is not data row {i}")
        out[(route, i)] = (r["caption"], None if r["spec"] is None else dict_to_spec(r["spec"]))
    for route in routes:
        if seen[route] != len(rows):
            raise SystemExit(f"--specs: {path} has {seen[route]} rows for route {route}, the data {len(rows)}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "freetext_eval.jsonl"))
    ap.add_argument("--planner", default=str(ROOT / "weights" / "planner.pt"))
    ap.add_argument("--route", nargs="+", default=["raw"], choices=["raw", "helper"])
    ap.add_argument("--out", default=None, help="write per-prompt results (jsonl)")
    ap.add_argument("--specs", default=None,
                    help="score the Specs of an earlier --out file instead of planning (no planner needed)")
    ap.add_argument("--show-fails", type=int, default=0)
    ap.add_argument("--no-unknowns", action="store_true",
                    help="raw route: plan the prompt as typed, without taking out sounds ORB cannot make")
    ap.add_argument("--detail", action="store_true",
                    help="also print k/n and a 95%% Wilson interval for every rate, the roles check split "
                         "into present / counts, and per-tag counts")
    ap.add_argument("--by-tag", action="store_true", help="also print k/n of every check per tag")
    args = ap.parse_args()

    rows = [json.loads(ln) for ln in open(args.data) if ln.strip()]
    stored = load_specs(args.specs, rows, args.route) if args.specs else None
    if stored is None:
        from orb.api import load_planner, plan

        tok, planner = load_planner(args.planner)
    from orb.api import spec_to_dict

    results = []
    for route in args.route:
        if stored is not None:
            caps = [stored[(route, i)][0] for i in range(len(rows))]
        else:
            caps = helper_captions([r["prompt"] for r in rows]) if route == "helper" else [r["prompt"] for r in rows]
            if route == "raw" and not args.no_unknowns:  # what `orb.generate` does (orb.unknowns)
                caps = [find_unknowns(c)[0] or None for c in caps]
        for i, (row, cap) in enumerate(zip(rows, caps)):
            spec = None
            if stored is not None:
                spec = stored[(route, i)][1]
            elif cap is not None:
                direct = None
                if route == "helper":
                    try:
                        direct = parse_caption(cap)
                    except ValueError:
                        direct = None
                spec = direct if direct is not None and direct.texture == NO_BED else plan(cap, tok, planner)
            ok = score(row, spec) if spec is not None else no_spec(row)
            results.append({"route": route, "split": split_of(row["prompt"], "blind" in row["tags"]), "prompt": row["prompt"],
                            "tags": row["tags"], "caption": cap, "ok": ok,
                            "spec": spec_to_dict(spec) if spec is not None else None})

    summary = {}
    for route in args.route:
        for split in ("dev", "test", "all"):
            rs = [r for r in results if r["route"] == route and (split == "all" or r["split"] == split)]
            if not rs:
                continue
            line = {"n": len(rs), "pass": round(sum(r["ok"]["all"] for r in rs) / len(rs), 4)}
            for c in CHECKS:
                xs = [r["ok"][c] for r in rs if c in r["ok"]]
                if xs:
                    line[c] = round(sum(xs) / len(xs), 4)
            summary[f"{route}/{split}"] = line
            if args.detail:
                summary[f"{route}/{split}/detail"] = detail(rs)
            res = resolve_shares(rs)
            if res is not None:
                summary[f"{route}/{split}/resolve"] = res
        tags = defaultdict(list)
        for r in results:
            if r["route"] == route:
                for t in r["tags"]:
                    tags[t].append(r)
        summary[f"{route}/by_tag"] = {t: round(sum(r["ok"]["all"] for r in v) / len(v), 3) for t, v in sorted(tags.items())}
        if args.detail:
            summary[f"{route}/by_tag/detail"] = {t: detail(v) for t, v in sorted(tags.items())}
        if args.by_tag:
            summary[f"{route}/by_tag/checks"] = {t: by_check(v) for t, v in sorted(tags.items())}
    head = {"planner": args.planner}
    if args.detail:
        head["data"] = args.data
    print(json.dumps({**head, **summary}, indent=1))
    if args.show_fails:
        for r in [r for r in results if not r["ok"]["all"] and r["split"] == "dev"][: args.show_fails]:
            s = r["spec"]
            brief = None if s is None else (s["texture"], s["mood"], s["duration"], [e["role"] for e in s["events"]])
            print(r["route"], "|", r["prompt"], "|", {k: v for k, v in r["ok"].items() if v is False}, "|", brief)
    if args.out:
        with open(args.out, "w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
