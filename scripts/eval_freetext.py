"""Score the planner on hand-written free-text prompts (data/freetext_eval.jsonl).

Each row says what a reasonable Spec must contain: required roles with a count
range, optional roles that may appear, accepted textures ("none" = no bed), an
optional mood set, an optional intensity (soft / loud) and an optional stated
duration. A prompt passes when every stated check holds; nothing else is
scored, so any sensible layout passes.

Routes:
  raw     the prompt goes straight to the planner (what `orb.generate` does)
  helper  the site's keyword helper (site/app.js `translate`, run in node)
          writes a grammar caption first, which then goes through the same
          routing as `orb.generate` (no-bed captions read exactly, the rest
          planned). A prompt the helper cannot read fails.

The set is split by a hash of the prompt into "dev" and "test" halves; report
both, tune nothing on "test".

    python scripts/eval_freetext.py --planner weights/planner.pt --route raw helper

Label files written for the 120-role vocabulary (data/*_v2labels.jsonl,
data/freetext_blind_v2.jsonl) may carry two more fields. Rows without them
score exactly as before.

  accept  {required role: [roles that count as it]}; "a car drives past" asks
          for car_pass and accepts engine. An accepted role counts towards the
          required role's range and is never an extra.
  alt     a list of other whole labelings, each a dict of the fields it
          replaces (roles, optional, texture, ...). The row passes when the
          base labeling or any alternative passes; "a campfire crackling" is
          the fire bed, or a fire_crackle event over a night bed.

``--detail`` adds, without changing the numbers above: a 95% Wilson interval
and the k/n behind every rate, "present" (every required role is there, counts
ignored) and "counts" (the count ranges hold, over the rows where the roles are
present) next to the old checks, and per-tag counts.

    python scripts/eval_freetext.py --data data/freetext_blind_v2.jsonl --detail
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

from orb.grammar import EVENT_STYLE, NO_BED, parse_caption  # noqa: E402
from orb.unknowns import find_unknowns  # noqa: E402

CHECKS = ("roles", "extras", "texture", "mood", "intensity", "duration")
DETAIL_CHECKS = ("present", "counts", "extras", "texture", "mood", "intensity", "duration")
NO_SPEC = {"all": False, "roles": False, "extras": False, "texture": False, "present": False}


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


def _score_one(row: dict, spec) -> dict[str, bool]:
    counts: dict[str, int] = defaultdict(int)
    for e in spec.events:
        counts[e.role] += 1
    req = row["roles"]
    accept = {r: list(a) for r, a in (row.get("accept") or {}).items() if r in req}

    def got(r: str) -> int:
        return counts.get(r, 0) + sum(counts.get(a, 0) for a in accept.get(r, ()))

    any_ok = True
    if row.get("any_of"):  # at least one of these (e.g. "a notification blip": pop, chime or click)
        any_ok = any(counts.get(r, 0) > 0 for r in row["any_of"])
    ok = {"roles": all(lo <= got(r) <= hi for r, (lo, hi) in req.items()) and any_ok}
    accepted = {a for alts in accept.values() for a in alts}
    allowed = set(req) | set(row.get("optional") or []) | accepted
    ok["extras"] = all(r in allowed for r in counts)
    ok["texture"] = spec.texture in row["texture"]
    if row.get("mood"):
        ok["mood"] = spec.mood in row["mood"]
    if row.get("intensity"):
        evs = [e for e in spec.events if e.role in req or e.role in accepted] or list(spec.events)
        if not evs:
            ok["intensity"] = False
        else:
            rel = sum(e.gain_db - EVENT_STYLE[e.role][2] for e in evs) / len(evs)
            ok["intensity"] = rel <= -3.0 if row["intensity"] == "soft" else rel >= 2.0
    if row.get("duration"):
        d = float(row["duration"])
        ok["duration"] = abs(spec.duration - d) <= max(0.5, 0.1 * d)
    ok["all"] = all(ok.values())
    # not part of "all": the split of "roles" into which sounds and how many
    ok["present"] = all(got(r) >= 1 for r, (lo, _) in req.items() if lo >= 1) and any_ok
    if ok["present"]:
        ok["counts"] = ok["roles"]
    return ok


def score(row: dict, spec) -> dict[str, bool]:
    """Score ``spec`` against the row; with ``alt`` labelings, against the one it fits best."""
    best = _score_one(row, spec)
    for alt in row.get("alt") or ():
        if best["all"]:
            break
        ok = _score_one({**row, **alt, "alt": None}, spec)
        if ok["all"] or sum(ok.values()) / len(ok) > sum(best.values()) / len(best):
            best = ok
    return best


def detail(results: list[dict]) -> dict:
    line = {"pass": rate([r["ok"]["all"] for r in results])}
    for c in DETAIL_CHECKS:
        xs = [r["ok"][c] for r in results if c in r["ok"]]
        if xs:
            line[c] = rate(xs)
    return line


def helper_captions(prompts: list[str]) -> list[str | None]:
    out = subprocess.run(
        ["node", str(ROOT / "scripts" / "helper_translate.mjs")],
        input="\n".join(json.dumps(p) for p in prompts) + "\n",
        capture_output=True, text=True, check=True,
    ).stdout.strip().split("\n")
    return [None if json.loads(ln) is None else json.loads(ln)["caption"] for ln in out]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "freetext_eval.jsonl"))
    ap.add_argument("--planner", default=str(ROOT / "weights" / "planner.pt"))
    ap.add_argument("--route", nargs="+", default=["raw"], choices=["raw", "helper"])
    ap.add_argument("--out", default=None, help="write per-prompt results (jsonl)")
    ap.add_argument("--show-fails", type=int, default=0)
    ap.add_argument("--no-unknowns", action="store_true",
                    help="raw route: plan the prompt as typed, without taking out sounds ORB cannot make")
    ap.add_argument("--detail", action="store_true",
                    help="also print k/n and a 95%% Wilson interval for every rate, the roles check split "
                         "into present / counts, and per-tag counts")
    args = ap.parse_args()

    from orb.api import load_planner, plan, spec_to_dict

    rows = [json.loads(ln) for ln in open(args.data) if ln.strip()]
    tok, planner = load_planner(args.planner)
    results = []
    for route in args.route:
        caps = helper_captions([r["prompt"] for r in rows]) if route == "helper" else [r["prompt"] for r in rows]
        if route == "raw" and not args.no_unknowns:  # what `orb.generate` does (orb.unknowns)
            caps = [find_unknowns(c)[0] or None for c in caps]
        for row, cap in zip(rows, caps):
            spec = None
            if cap is not None:
                direct = None
                if route == "helper":
                    try:
                        direct = parse_caption(cap)
                    except ValueError:
                        direct = None
                spec = direct if direct is not None and direct.texture == NO_BED else plan(cap, tok, planner)
            ok = score(row, spec) if spec is not None else dict(NO_SPEC)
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
        tags = defaultdict(list)
        for r in results:
            if r["route"] == route:
                for t in r["tags"]:
                    tags[t].append(r)
        summary[f"{route}/by_tag"] = {t: round(sum(r["ok"]["all"] for r in v) / len(v), 3) for t, v in sorted(tags.items())}
        if args.detail:
            summary[f"{route}/by_tag/detail"] = {t: detail(v) for t, v in sorted(tags.items())}
    head = {"planner": args.planner}
    if args.detail:
        head["data"] = args.data
    print(json.dumps({**head, **summary}, indent=1))
    if args.show_fails:
        for r in [r for r in results if not r["ok"]["all"] and r["split"] == "dev"][: args.show_fails]:
            s = r["spec"]
            brief = None if s is None else (s["texture"], s["mood"], s["duration"], [e["role"] for e in s["events"]])
            print(r["route"], "|", r["prompt"], "|", {k: v for k, v in r["ok"].items() if not v}, "|", brief)
    if args.out:
        with open(args.out, "w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
