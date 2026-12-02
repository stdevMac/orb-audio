"""Compare two labelers' v3 label files for the same prompts; settle the differences with a third.

    # 1. two independent labelings -> agreement per field, agree.jsonl, differ.jsonl, classes.tsv
    python scripts/adjudicate_labels.py compare A.jsonl B.jsonl --out DIR
    # 2. a third labeler labels the prompts of DIR/differ.jsonl (seeing both labels) -> C.jsonl
    # 3. the final file: the agreeing rows plus the settled ones, in the order of A
    python scripts/adjudicate_labels.py merge DIR/agree.jsonl C.jsonl --order A.jsonl --out final.jsonl
    # the share of each prompt class in a label file (to compare with docs/internal/blind-v3-plan.md)
    python scripts/adjudicate_labels.py classes final.jsonl
    # conformance (a merged file read again against the final law; L/conform-instructions.md)
    python scripts/adjudicate_labels.py conform-compare merged.jsonl R1.jsonl R2.jsonl --out DIR
    python scripts/adjudicate_labels.py conform-merge merged.jsonl DIR/agree.jsonl S.jsonl --out conformed.jsonl

Rows are matched by prompt. Two labels agree when they are the same after normalising (list
order, sound order, unmentioned fields written out, notes dropped). A row with a defect
(`scripts/check_labels.py`) in either file is a difference. Disagreements are also sorted
into classes (named role vs act, a field set by one only, a level one step apart, ...): a
class that keeps coming back is a finding about LABELLING.md. Prompts are never printed.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from check_labels import label_defects as check_row  # noqa: E402  (the label checker, LABELLING.md 17)
from orb.labelscore import FIELDS, LEVEL_FIELDS, UNSAID, is_v3  # noqa: E402
from orb.semantics import LEVELS  # noqa: E402

ROW_FIELDS = ("bed", "bed_level", "mood", "duration", "space", "order", "optional", "alt")
SOUND_FIELDS = ("role", "count", "action", "obj", "material", *FIELDS, "kind", "distance", "pan")


def _key(x) -> str:
    return json.dumps(x, sort_keys=True)


def _vals(v):
    v = v if isinstance(v, list) else [v]
    return sorted(v, key=_key)


def norm_sound(d) -> dict:
    if isinstance(d, str):
        d = {"role": [d]}
    out = {"role": _vals(d.get("role", [])), "count": list(d.get("count", (1, 1)))}
    for k in ("action", "obj", "material", "kind"):
        out[k] = _vals(d[k]) if k in d else None
    for f in FIELDS:
        out[f] = _vals(d.get(f, [None]))
    out["distance"] = d.get("distance")
    out["pan"] = d.get("pan")
    return out


def norm(row: dict) -> dict:
    """A label with every default written out and every list in a fixed order."""
    sounds = [norm_sound(d) for d in row.get("sounds") or []]
    order_idx = sorted(range(len(sounds)), key=lambda i: _key(sounds[i]))
    pos = {old: new for new, old in enumerate(order_idx)}
    out = {
        "sounds": [sounds[i] for i in order_idx],
        "optional": sorted((norm_sound(d) for d in row.get("optional") or []), key=_key),
        "bed": row.get("bed") if row.get("bed") == UNSAID else _vals(row.get("bed") or []),
        "bed_level": _vals(row.get("bed_level", [None])),
        "mood": _vals(row["mood"]) if row.get("mood") else None,
        "duration": row.get("duration"),
        "space": _vals(row.get("space", ["none"])),
        "order": sorted([pos[a], pos[b]] for a, b in row.get("order") or []),
        "alt": sorted((_key(norm({**row, **a, "alt": None})) for a in row.get("alt") or [])),
    }
    return out


def field_views(n: dict) -> dict[str, str]:
    """One comparable string per field: row fields as they are; a sound field as the sorted
    list of (sound's roles, value) pairs, so it compares across sound order."""
    v = {f: _key(n[f]) for f in ROW_FIELDS}
    v["sounds"] = _key(sorted(_key(s["role"]) for s in n["sounds"]))
    for f in SOUND_FIELDS:
        v[f"sound.{f}"] = _key(sorted(_key([s["role"], s[f]]) for s in n["sounds"]))
    v["n_sounds"] = str(len(n["sounds"]))
    return v


def classes(a: dict, b: dict) -> list[str]:
    """Why two normalised labels differ, as recurring classes."""
    out = []
    ra = {_key(s["role"]): s for s in a["sounds"]}
    rb = {_key(s["role"]): s for s in b["sounds"]}
    acts = lambda n: sum("act" in s["role"] for s in n["sounds"])  # noqa: E731
    unk = lambda n: sum(s["role"] == ["unknown"] for s in n["sounds"])  # noqa: E731
    if acts(a) != acts(b):
        out.append("named role vs act")
    if unk(a) != unk(b):
        out.append("unknown vs named (or a sound left out)")
    if len(a["sounds"]) != len(b["sounds"]):
        out.append("number of sounds")
    if set(ra) != set(rb) and acts(a) == acts(b) and unk(a) == unk(b):
        out.append("role choice")
    for k in set(ra) & set(rb):
        sa, sb = ra[k], rb[k]
        if sa["count"] != sb["count"]:
            out.append("count range")
        for f in ("action", "obj", "material", "kind", "distance", "pan"):
            if sa[f] != sb[f]:
                out.append(f"{f} differs")
        for f in FIELDS:
            if sa[f] == sb[f]:
                continue
            na, nb = [x for x in sa[f] if x is not None], [x for x in sb[f] if x is not None]
            if not na or not nb:
                out.append(f"{f} set by one only")
            elif f in LEVEL_FIELDS and len(na) == len(nb) == 1 and abs(LEVELS.index(na[0]) - LEVELS.index(nb[0])) == 1:
                out.append(f"{f} one step apart")
            elif (None in sa[f]) != (None in sb[f]):
                out.append(f"{f} absent accepted by one only")
            else:
                out.append(f"{f} value")
    if a["bed"] != b["bed"]:
        out.append("bed unsaid vs said" if UNSAID in (a["bed"], b["bed"]) else "bed choice")
    for f in ("bed_level", "mood", "duration", "space", "order", "optional", "alt"):
        if a[f] != b[f]:
            out.append(f"{f} differs")
    return sorted(set(out)) or ["other"]


def _load(path: str) -> list[dict]:
    return [json.loads(ln) for ln in open(path) if ln.strip()]


def _rid(r: dict) -> str:
    """Rows are matched by `id` when they carry one (blind v3: b3-001...), else by the prompt."""
    return r.get("id") or r["prompt"]


def compare(args) -> None:
    a_rows, b_rows = _load(args.a), _load(args.b)
    b_by = {_rid(r): r for r in b_rows}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    agree_n = Counter()
    seen = Counter()
    cls = Counter()
    n = n_agree = 0
    missing = []
    with open(out / "agree.jsonl", "w") as fa, open(out / "differ.jsonl", "w") as fd:
        for i, ra in enumerate(a_rows, 1):
            rb = b_by.get(_rid(ra))
            if rb is None:
                missing.append(i)
                continue
            n += 1
            errs = check_row(ra) + check_row(rb)
            if ra["prompt"] != rb["prompt"]:
                errs.append("the two labels copy the prompt differently")
            if not (is_v3(ra) and is_v3(rb)):
                errs.append("not schema 3")
            na, nb = (norm(ra), norm(rb)) if not errs else (None, None)
            if na is not None:
                va, vb = field_views(na), field_views(nb)
                for f in va:
                    seen[f] += 1
                    agree_n[f] += va[f] == vb[f]
            if na is not None and na == nb:
                n_agree += 1
                fa.write(json.dumps(ra) + "\n")
                continue
            why = ["defect"] if errs else classes(na, nb)
            cls.update(why)
            fd.write(json.dumps({"line_a": i, "id": ra.get("id"), "prompt": ra["prompt"], "tags": ra.get("tags", []),
                                 "a": ra, "b": rb, "classes": why, "defects": errs}) + "\n")
    with open(out / "classes.tsv", "w") as f:
        f.write("class\trows\n")
        for c, k in cls.most_common():
            f.write(f"{c}\t{k}\n")
    report = {
        "rows": n, "agree": n_agree, "agree_rate": round(n_agree / n, 4) if n else None,
        "missing_in_b": len(missing),
        "field_agreement": {f: round(agree_n[f] / seen[f], 4) for f in seen},
        "disagreement_classes": dict(cls.most_common()),
    }
    print(json.dumps(report, indent=1))
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")


def merge(args) -> None:
    rows = {_rid(r): r for f in (args.agree, args.settled) for r in _load(f)}
    bad = 0
    with open(args.out, "w") as f:
        for i, r in enumerate(_load(args.order), 1):
            got = rows.get(_rid(r))
            if got is None:
                print(f"{args.order}:{i}: no settled label")
                bad += 1
                continue
            errs = check_row(got)
            for e in errs:
                print(f"{args.order}:{i}: {e}")
            bad += bool(errs)
            f.write(json.dumps(got) + "\n")
    sys.exit(1 if bad else 0)


# -- conformance: a merged label file read again against the final law ----------------------
#
# A conformance reader writes one line per row of a merged file, in its order:
#   {"id": ..., "verdict": "unchanged"}
#   {"id": ..., "verdict": "changed", "label": {complete schema-3 row}, "rulings": ["16 C7", ...]}
# Two readers per file; a third settles the rows where they differ and writes the same format.

def _conform_label(base: dict, line: dict) -> tuple[dict | None, list[str]]:
    """A reader's line -> (the label it stands for, format errors of the line)."""
    errs = []
    if line.get("id") != base.get("id"):
        errs.append("id does not match the merged row")
    v = line.get("verdict")
    if v == "unchanged":
        if "label" in line:
            errs.append("an unchanged line carries a label")
        return base, errs
    if v != "changed":
        return None, errs + [f"verdict {v!r} is neither unchanged nor changed"]
    lab = line.get("label")
    if not isinstance(lab, dict):
        return None, errs + ["a changed line has no label"]
    if not line.get("rulings"):
        errs.append("a changed line names no ruling")
    if lab.get("prompt") != base.get("prompt") or lab.get("id") != base.get("id"):
        errs.append("the label copies the id or the prompt differently")
    # A format-only fix of a defective row (an alt's inherited order written out) normalises
    # to the same label, so the test applies only to a clean merged row.
    if not check_row(base) and not check_row(lab) and norm(lab) == norm(base) and _tags(lab) == _tags(base):
        errs.append("a changed line whose label equals the merged one")
    return lab, errs


def _tags(r: dict) -> list:
    """A row's tags as a set. A tag change is a change, and the compare keeps tags (LABELLING 17.94)."""
    return sorted(set(r.get("tags") or []))


def _same(a: dict, b: dict) -> bool:
    return norm(a) == norm(b) and _tags(a) == _tags(b)


def _conform_lines(merged: list[dict], path: str) -> list[tuple[dict | None, list[str], dict]]:
    lines = _load(path)
    if len(lines) != len(merged):
        raise SystemExit(f"{path}: {len(lines)} lines for {len(merged)} merged rows")
    return [(*_conform_label(b, ln), ln) for b, ln in zip(merged, lines)]


def conform_compare(args) -> None:
    merged = _load(args.merged)
    ra, rb = _conform_lines(merged, args.a), _conform_lines(merged, args.b)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cnt = Counter()
    rulings = Counter()
    with open(out / "agree.jsonl", "w") as fa, open(out / "differ.jsonl", "w") as fd:
        for i, (base, (la, ea, xa), (lb, eb, xb)) in enumerate(zip(merged, ra, rb), 1):
            for x in (xa, xb):
                rulings.update(x.get("rulings") or [])
            errs = [f"a: {e}" for e in ea + (check_row(la) if la else [])] + \
                   [f"b: {e}" for e in eb + (check_row(lb) if lb else [])]
            if not errs and _same(la, lb):
                # a defective merged row is never "unchanged", even when the fix normalises equal
                kind = "unchanged" if not check_row(base) and _same(la, base) else "changed"
                cnt[f"agree {kind}"] += 1
                line = {"id": base.get("id"), "verdict": "unchanged"} if kind == "unchanged" else \
                    {"id": base.get("id"), "verdict": "changed", "label": la,
                     "rulings": sorted(set((xa.get("rulings") or []) + (xb.get("rulings") or [])))}
                fa.write(json.dumps(line) + "\n")
                continue
            cnt["differ"] += 1
            if errs:
                why = ["defect"]
            elif norm(la) == norm(lb):
                why = ["tags differ"]
            else:
                why = classes(norm(la), norm(lb)) + (["tags differ"] if _tags(la) != _tags(lb) else [])
            fd.write(json.dumps({"line": i, "id": base.get("id"), "prompt": base["prompt"], "tags": base.get("tags", []),
                                 "current": base, "a": la, "b": lb, "rulings_a": xa.get("rulings") or [],
                                 "rulings_b": xb.get("rulings") or [], "verdict_a": xa.get("verdict"),
                                 "verdict_b": xb.get("verdict"), "classes": why, "defects": errs}) + "\n")
    report = {"rows": len(merged), **dict(sorted(cnt.items())), "rulings_named": dict(rulings.most_common())}
    print(json.dumps(report, indent=1))
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")


def conform_merge(args) -> None:
    """The conformed file: every merged row, replaced where the readers agreed on a change or
    the settler changed it. Rows absent from both agree and settled are an error."""
    merged = _load(args.merged)
    by = {}
    for f in (args.agree, args.settled):
        for ln in _load(f):
            by[ln.get("id")] = ln
    bad = changed = 0
    with open(args.out, "w") as f, open(str(args.out) + ".changes.tsv", "w") as ft:
        ft.write("line\tid\trulings\n")
        for i, base in enumerate(merged, 1):
            ln = by.get(base.get("id"))
            if ln is None:
                print(f"{args.merged}:{i}: no conformance line")
                bad += 1
                continue
            lab, errs = _conform_label(base, ln)
            errs += check_row(lab) if lab else []
            for e in errs:
                print(f"{args.merged}:{i}: {e}")
            bad += bool(errs)
            if lab is None:
                continue
            if ln.get("verdict") == "changed":
                changed += 1
                ft.write(f"{i}\t{base.get('id')}\t{','.join(ln.get('rulings') or [])}\n")
            f.write(json.dumps(lab) + "\n")
    print(json.dumps({"rows": len(merged), "changed": changed, "defects": bad}))
    sys.exit(1 if bad else 0)


# -- a last re-check pass: the rows a new ruling could touch, and splicing them back -----------

def _all_sounds(row: dict) -> list[dict]:
    out = [norm_sound(d) for d in (row.get("sounds") or []) + (row.get("optional") or [])]
    for a in row.get("alt") or []:
        out += [norm_sound(d) for d in (a.get("sounds") or []) + (a.get("optional") or [])]
    return out


def touches(row: dict, args) -> bool:
    """True when the row meets every condition given (AND); see `touch --help`."""
    import re
    if args.prompt and not re.search(args.prompt, row.get("prompt", ""), re.I):
        return False
    if args.tag and args.tag not in (row.get("tags") or []):
        return False
    if args.id and row.get("id") not in args.id:
        return False
    snds = _all_sounds(row)
    if args.role:
        snds = [s for s in snds if any(r in s["role"] for r in args.role.split(","))]
        if not snds:
            return False
    if args.count:  # with --role: the same sound has that role and that count
        want = [int(x) for x in args.count.split(",")]
        if not any(list(s.get("count") or []) == want for s in snds):
            return False
    snds = _all_sounds(row)
    for fv in args.field or []:
        name, _, val = fv.partition("=")
        vals = [row.get(name)] + [a.get(name) for a in row.get("alt") or []] + [s.get(name) for s in snds]
        flat = [x for v in vals for x in (v if isinstance(v, list) else [v]) if x is not None]
        if not flat or (val and val not in [str(x) for x in flat]):
            return False
    for fv in args.alt_field or []:
        name, _, val = fv.partition("=")
        vals = [a.get(name) for a in row.get("alt") or []]
        flat = [x for v in vals for x in (v if isinstance(v, list) else [v]) if x is not None]
        if not flat or (val and val not in [str(x) if not isinstance(x, dict) else "" for x in flat]):
            return False
    if args.unknown_optional and not any(norm_sound(d)["role"] == ["unknown"] for d in row.get("optional") or []):
        return False
    raw = [d for d in (row.get("sounds") or []) + (row.get("optional") or []) if isinstance(d, dict)]
    raw += [d for a in row.get("alt") or [] for d in (a.get("sounds") or []) + (a.get("optional") or []) if isinstance(d, dict)]
    if args.null and not any(isinstance(d.get(args.null), list) and None in d[args.null] for d in raw):  # as written
        return False
    if args.mixed_kind and not any(len(_kinds_of(s)) > 1 for s in snds):
        return False
    if args.multi_kind and not any(s["role"] == ["unknown"] and len(s.get("kind") or []) > 1 for s in snds):
        return False
    return True


_KINDS = None


def _kinds_of(s: dict) -> set:
    """The kinds (hit, continuous) of the roles and actions one sound accepts (LABELLING 16 B1)."""
    global _KINDS
    if _KINDS is None:
        from check_labels import kinds
        _KINDS = kinds()
    k = _KINDS
    out = {k["ROLE_KIND"][r] for r in s["role"] if r in k["ROLE_KIND"]}
    if "act" in s["role"]:
        out |= {k["ACTION_KIND"][a] for a in s.get("action") or [] if a in k["ACTION_KIND"]}
    return out


def touch(args) -> None:
    """Lists the rows a ruling could touch: file:line and id only, never a prompt. With --out,
    also writes those rows (a subset in merged format, for a re-check by the conformance
    readers; `splice` puts the conformed subset back)."""
    hits = []
    for path in args.files:
        for i, r in enumerate(_load(path), 1):
            if touches(r, args):
                hits.append(r)
                print(f"{path}:{i}\t{r.get('id')}")
    if args.out:
        Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in hits))
    print(json.dumps({"rows": len(hits)}))


def splice(args) -> None:
    """FULL with every row whose id is in SUBSET replaced by the SUBSET row; checks the result."""
    sub = {r.get("id"): r for r in _load(args.subset)}
    full = _load(args.full)
    bad = 0
    seen = set()
    with open(args.out, "w") as f:
        for i, r in enumerate(full, 1):
            got = sub.get(r.get("id"), r)
            if got is not r:
                seen.add(r.get("id"))
                if got.get("prompt") != r.get("prompt"):
                    print(f"{args.subset}: {r.get('id')}: the prompt differs from {args.full}:{i}")
                    bad += 1
            for e in check_row(got):
                print(f"{args.full}:{i}: {e}")
                bad += 1
            f.write(json.dumps(got) + "\n")
    for k in set(sub) - seen:
        print(f"{args.subset}: {k}: no such id in {args.full}")
        bad += 1
    print(json.dumps({"rows": len(full), "replaced": len(seen), "defects": bad}))
    sys.exit(1 if bad else 0)


def prompt_classes(row: dict) -> list[str]:
    """The plan's classes a v3 label falls in (docs/internal/blind-v3-plan.md)."""
    sounds = [norm_sound(d) for d in row.get("sounds") or []]
    named = [s for s in sounds if s["role"] != ["unknown"]]
    out = set()
    for s in named:
        if s["obj"] or s["material"] or "act" in s["role"]:
            out.add("objects_materials")
        if s["on"] != [None]:
            out.add("surfaces")
        if any(s[f] != [None] for f in LEVEL_FIELDS):
            out.add("modifiers")
        if s["motion"] != [None] or s["pan"] or s["distance"]:
            out.add("movement")
        if (s["count"] or [1])[0] > 1:
            out.add("counts")
    if any(s["role"] == ["unknown"] for s in sounds):
        out.add("cannot_make")
    if sum((s["count"] or [1])[0] for s in sounds) > 8:
        out.add("long_scene")
    if len(sounds) == 1 and not out and sounds[0]["count"] == [1, 1]:
        out.add("plain_single")
    return sorted(out) or ["other"]


def class_report(args) -> None:
    rows = [r for r in _load(args.file) if is_v3(r)]
    c = Counter(x for r in rows for x in prompt_classes(r))
    print(json.dumps({"rows": len(rows), **{k: round(v / len(rows), 3) for k, v in sorted(c.items())}}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=compare)
    p = sub.add_parser("merge")
    p.add_argument("agree")
    p.add_argument("settled")
    p.add_argument("--order", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=merge)
    p = sub.add_parser("classes")
    p.add_argument("file")
    p.set_defaults(fn=class_report)
    p = sub.add_parser("conform-compare", help="two conformance readers' outputs for one merged file")
    p.add_argument("merged")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=conform_compare)
    p = sub.add_parser("conform-merge", help="the conformed file: agree.jsonl plus the settler's lines")
    p.add_argument("merged")
    p.add_argument("agree")
    p.add_argument("settled")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=conform_merge)
    p = sub.add_parser("touch", help="rows a new ruling could touch (file:line, id; never a prompt)")
    p.add_argument("files", nargs="+")
    p.add_argument("--prompt", help="regex on the prompt (case-insensitive)")
    p.add_argument("--role", help="a role (or any of R1,R2,...) in any sound, optional sound or alt sound")
    p.add_argument("--count", help="LO,HI: a sound, optional sound or alt sound with that count (with --role: that sound)")
    p.add_argument("--id", action="append", help="this row id (repeatable: any of them)")
    p.add_argument("--field", action="append", help="NAME or NAME=VALUE set on the row, an alt or a sound (repeatable)")
    p.add_argument("--tag")
    p.add_argument("--unknown-optional", action="store_true", help="an unknown sound in optional")
    p.add_argument("--alt-field", action="append", help="NAME or NAME=VALUE set on an alt (repeatable)")
    p.add_argument("--null", metavar="NAME", help="a sound whose NAME field (a level, on) holds null")
    p.add_argument("--mixed-kind", action="store_true", help="a sound whose roles or actions mix hit and continuous kinds")
    p.add_argument("--multi-kind", action="store_true", help="an unknown sound with more than one kind")
    p.add_argument("--out", help="also write the matching rows here (a subset for a re-check)")
    p.set_defaults(fn=touch)
    p = sub.add_parser("splice", help="put a conformed subset back into the full file, by id")
    p.add_argument("full")
    p.add_argument("subset")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=splice)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
