"""Check helper-written phrases and write src/orb/phrases_v11.py (P14 1c).

    python scripts/build_phrases_v11.py --inp DIR [--out src/orb/phrases_v11.py] [--report report.json]

DIR holds out_roles_*.json ({role: [phrase, ...]}) and out_beds.json
({bed: {"places": [...], "bare": [...]}}). Every phrase goes through
`orb.phrase_check` (the 1a rules); a phrase that another role or bed already
says, or that two roles both got, is dropped. The report counts kept phrases per
role and bed (before and after) and every removal reason.
"""

from __future__ import annotations

import argparse
import json
import pprint
from collections import Counter, defaultdict
from pathlib import Path

from orb import freetext as ft
from orb.phrase_check import bed_problem, norm, role_problem
from orb.semantics import NEW_ROLES, NEW_TEXTURES

MIN_PER_TABLE = 40
ROLES = list(ft.ROLE_PHRASES) + [r for r in NEW_ROLES if r not in ft.ROLE_PHRASES]
BEDS = list(ft.TEXTURE_PLACES) + [t for t in NEW_TEXTURES if t not in ft.TEXTURE_PLACES]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", default="src/orb/phrases_v11.py")
    ap.add_argument("--report", default=None)
    a = ap.parse_args()
    inp = Path(a.inp)

    owner: dict[str, str] = {}  # normalized form -> "role:x" / "bed:y" that has it
    for r, ps in ft.ROLE_PHRASES.items():
        for p in ps:
            for f in p.split("|"):
                owner.setdefault(norm(f), f"role:{r}")
    for t in ft.TEXTURE_PLACES:
        for p in ft.TEXTURE_PLACES[t] + ft.TEXTURE_BARE[t]:
            owner.setdefault(norm(p), f"bed:{t}")

    cand: dict[str, list[str]] = defaultdict(list)
    for f in sorted(inp.glob("out_roles_*.json")):
        for r, ps in json.loads(f.read_text()).items():
            cand[r] += [p for p in ps if isinstance(p, str)]
    reasons: Counter = Counter()
    examples: dict[str, list] = defaultdict(list)
    first: dict[str, str] = {}  # normalized form -> first new owner, to drop forms two tables got
    kept_r: dict[str, list[str]] = {}

    def drop(why: str, where: str, p: str) -> None:
        key = why.split(" (")[0].split(" '")[0]
        reasons[key] += 1
        if len(examples[key]) < 4:
            examples[key].append(f"{where}: {p}")

    for r in sorted(cand):
        if r not in ROLES:
            for p in cand[r]:
                drop("unknown role", r, p)
            continue
        out = []
        for p in cand[r]:
            p = " ".join(p.split())
            why = role_problem(r, p)
            if why is None:
                for f in p.split("|"):
                    o = owner.get(norm(f)) or first.get(norm(f))
                    if o and o != f"role:{r}":
                        why = f"already said by {o}"
                        break
                    if o == f"role:{r}":
                        why = "already in this role"
                        break
            if why is None and sum(1 for q in out if q.endswith(" sound")) >= 3 and p.endswith(" sound"):
                why = "more than three ending in sound"
            if why:
                drop(why, r, p)
                continue
            for f in p.split("|"):
                first[norm(f)] = f"role:{r}"
            out.append(p)
        kept_r[r] = out

    places: dict[str, list[str]] = {}
    bare: dict[str, list[str]] = {}
    bf = inp / "out_beds.json"
    beds = json.loads(bf.read_text()) if bf.exists() else {}
    for t in sorted(beds):
        if t not in BEDS:
            drop("unknown bed", t, str(beds[t])[:40])
            continue
        for kind, dest in (("places", places), ("bare", bare)):
            out = []
            for p in beds[t].get(kind, []):
                p = " ".join(str(p).split())
                why = bed_problem(t, p, kind)
                o = owner.get(norm(p)) or first.get(norm(p))
                if why is None and o:
                    why = f"already said by {o}"
                if why:
                    drop(why, f"{t}/{kind}", p)
                    continue
                first[norm(p)] = f"bed:{t}"
                out.append(p)
            dest[t] = out

    sizes = {}
    for r in ROLES:
        n = len(ft.ROLE_PHRASES.get(r, []))
        sizes[f"role:{r}"] = [n, n + len(kept_r.get(r, []))]
    for t in BEDS:
        b = len(ft.TEXTURE_PLACES.get(t, [])) + len(ft.TEXTURE_BARE.get(t, []))
        sizes[f"bed:{t}"] = [b, b + len(places.get(t, [])) + len(bare.get(t, []))]
    # a new bed needs both kinds: places for "in a cafe ..." and bare for "... over cafe ambience"
    for t in NEW_TEXTURES:
        if t not in ft.TEXTURE_PLACES and (len(places.get(t, [])) < 15 or len(bare.get(t, [])) < 15):
            sizes[f"bed:{t}"][1] = min(sizes[f"bed:{t}"][1], MIN_PER_TABLE - 1)
    short = {k: v for k, v in sizes.items() if v[1] < MIN_PER_TABLE}

    head = ('"""Extra phrase tables for the v11 template source (P14 1c). Written by\n'
            'scripts/build_phrases_v11.py from checked helper output; do not edit by hand.\n'
            'The v10 tables in `orb.freetext` stay as they are."""\n\n')
    body = (f"ROLE_EXTRA: dict[str, list[str]] = {pprint.pformat({k: v for k, v in kept_r.items() if v}, width=118)}\n\n"
            f"PLACES_EXTRA: dict[str, list[str]] = {pprint.pformat({k: v for k, v in places.items() if v}, width=118)}\n\n"
            f"BARE_EXTRA: dict[str, list[str]] = {pprint.pformat({k: v for k, v in bare.items() if v}, width=118)}\n")
    Path(a.out).write_text(head + body)
    rep = {"candidates": sum(len(v) for v in cand.values()) + sum(len(b.get(k, [])) for b in beds.values() for k in ("places", "bare")),
           "kept_roles": sum(len(v) for v in kept_r.values()),
           "kept_beds": sum(len(v) for v in places.values()) + sum(len(v) for v in bare.values()),
           "removed": dict(reasons.most_common()), "examples": examples, "sizes": sizes, "short": short}
    if a.report:
        Path(a.report).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("candidates", "kept_roles", "kept_beds", "removed", "short")}, indent=1))
    lo = min(v[1] for v in sizes.values())
    print(f"tables: {len(sizes)}; smallest after: {lo}; below {MIN_PER_TABLE}: {len(short)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
