"""Fit the air engine's families from open recordings and write the presets.

    PYTHONPATH=src:scripts python scripts/fit_air.py [--family wind ...] [--jobs 4] [--write]

The clips are the CC0 / CC-BY FSD50K recordings of the reference corpus
(`~/orb-work/refs/fsd50k/manifest.jsonl`, the classes of `orb.eval.refmap`;
ESC-50, CC BY-NC, is never used for a fit) that are on disk. Every clip is
fitted on its own, by analysis by synthesis (`orb.fit.air`), and the fit is
cached (`~/orb-work/air/cache`, numbers only), so a fit on a subset of the
clips (a fold of `scripts/eval_air.py`) costs what the shipped fit costs and
is fitted the same way. `--write` assembles each family from its first
`FIT_CAP` clips (one per uploader first) and writes
`src/orb/render/fits/air/<family>.py` with the credit of every clip.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import pickle
import re
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from orb.fit import SR, library, pack, segment  # noqa: E402
from orb.fit import air as fa  # noqa: E402

CACHE = os.path.expanduser("~/orb-work/air/cache")
OUT = os.path.join(ROOT, "src", "orb", "render", "fits", "air")
FIT_CAP = 60  # clips a preset is fitted on (shipped and fold fits alike)
MAX_DUR = 30.0  # s of a clip analysed
ROWS_PER_CLIP = 3  # events a clip gives a whoosh / burst family at most
MEM_CAP = 2_400_000_000  # address space per worker, bytes (a 30 s clip peaks ~0.9 GB virtual, ~0.7 GB resident)

# name -> kind, engine controls, manifest classes (in priority: a clip goes to the
# first family that claims it), an optional title rule (a regex on the uploader's
# title, lower case: the manifest carries no finer label than the class), classes
# that exclude a clip, the hand-written roles and the fitcore preset it is
# compared with, the CLAP prompt. The three title families come first so their
# clips leave the broad families.
FAMILIES: dict[str, dict] = {
    # steam whistles: kettles (3 clips, 3 uploaders: too few on their own) and factory / train whistles
    "whistle": dict(kind="bed", controls="jet", classes=("steam", "hiss", "train", "whistle_sport"),
                    title=r"whistl", title_not=r"\btoy\b", exclude=("whoosh", "wind", "car_horn"),
                    fitcore="steam_hiss",
                    prompt="a steam whistle or a whistling kettle"),
    # wind through gaps: windows, doors, howling and whistling wind, wind heard indoors
    "howl": dict(kind="bed", controls="wind", classes=("wind",),
                 title=r"howl|whistl|moan|wail|\bwindow|\bdoors?\b|indoors|draft|draught|chimney|keyhole",
                 exclude=("whoosh", "rain", "waves", "fan", "car_door"), role="texture:wind", role2="wind_gust",
                 fitcore="wind", prompt="wind howling through a gap"),
    # wind in trees: leaves rustling in the wind (no footsteps, no traffic)
    "trees": dict(kind="bed", controls="wind", classes=("wind",), title=r"tree|leav|rustl|forest|foliage",
                  exclude=("whoosh", "rain", "waves", "fan", "footsteps", "footsteps_leaves", "footsteps_wood",
                           "traffic"), role="texture:wind", fitcore="wind", prompt="wind rustling the leaves of trees"),
    "wind": dict(kind="bed", controls="wind", classes=("wind",), exclude=("whoosh", "rain", "waves", "fan"),
                 role="texture:wind", role2="wind_gust", fitcore="wind", prompt="wind blowing"),
    "steam": dict(kind="bed", controls="jet", classes=("steam",), exclude=("whoosh",), fitcore="steam_hiss",
                  prompt="steam hissing"),
    "hiss": dict(kind="bed", controls="jet", classes=("hiss",), exclude=("steam", "whoosh", "fizz"),
                 fitcore="steam_hiss", prompt="air hissing out of a valve"),
    "whoosh": dict(kind="whoosh", classes=("whoosh",), exclude=("wind",), role="whoosh",
                   prompt="a whoosh of something swung fast through the air"),
    "spray": dict(kind="burst", controls="burst", classes=("spray",), exclude=("whoosh",),
                  prompt="an aerosol can spraying"),
}


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def limit_memory() -> None:
    try:
        resource.setrlimit(resource.RLIMIT_AS, (MEM_CAP, MEM_CAP))
    except (ValueError, OSError):  # pragma: no cover
        pass


def free_banks() -> None:
    """Drop the core's filter-bank cache: it keeps up to 25 banks, one per
    signal length, and every clip has its own lengths (a worker grew past
    2 GB on long clips without this)."""
    from orb.render.engines import core

    core.Bank._cache.clear()


def _h(s: str) -> str:
    return hashlib.md5(s.encode()).hexdigest()


def claims(name: str, c: dict) -> bool:
    """Whether family `name` would take manifest entry `c` (before priority)."""
    cfg = FAMILIES[name]
    cl = set(c.get("classes", ()))
    if not cl & set(cfg["classes"]) or cl & set(cfg.get("exclude", ())):
        return False
    t = (c.get("title") or "").lower()
    if cfg.get("title_not") and re.search(cfg["title_not"], t):
        return False
    return not cfg.get("title") or re.search(cfg["title"], t) is not None


def family_clips(name: str, every: bool = True) -> list[dict]:
    """The open clips of a family on disk: {id, path, uploader, license}, one
    per uploader first (in a fixed hashed order); all of them (the proof
    scores every one), or the first FIT_CAP."""
    order = list(FAMILIES)
    out = []
    for c in library.manifest():
        if not claims(name, c) or c.get("license") not in pack.OPEN_LICENCES:
            continue
        # a clip two families claim belongs to the first of them
        if next(f for f in order if claims(f, c)) != name:
            continue
        path = os.path.join(library.REFS, "clips", f"{c['id']}.wav")
        if not os.path.exists(path):
            continue
        out.append({"id": str(c["id"]), "path": path, "uploader": c["uploader"], "license": c["license"],
                    "title": c.get("title", ""), "url": c.get("url", "")})
    out.sort(key=lambda c: _h(c["id"]))
    seen, first_, rest = set(), [], []
    for c in out:
        (rest if c["uploader"] in seen else first_).append(c)
        seen.add(c["uploader"])
    out = first_ + rest
    return out if every else out[:FIT_CAP]


def bed_unit(x: np.ndarray):
    """The analysed part of a sustained clip: 0.3 s edges dropped, the middle
    MAX_DUR s, None when under 3 s or mostly silent (under 60 % of its 100 ms
    frames within 30 dB of its loud ones). Gusts are kept: no evenness test."""
    e = int(0.3 * SR)
    x = x[e : len(x) - e]
    if len(x) < 3 * SR:
        return None
    n = min(len(x), int(MAX_DUR * SR))
    s = (len(x) - n) // 2
    x = x[s : s + n]
    f = x[: len(x) // 4800 * 4800].reshape(-1, 4800)
    db = 10.0 * np.log10(np.mean(f * f, axis=1) + 1e-20)
    if np.mean(db > np.percentile(db, 95) - 30.0) < 0.6:
        return None
    return x


def unit(x: np.ndarray, kind: str):
    if kind == "bed":
        return bed_unit(x)
    x = x[: int(MAX_DUR * SR)]
    return x if len(x) >= int(0.1 * SR) else None


def load_unit(clip: dict, kind: str):
    x = segment.load(clip["path"], SR)
    return unit(x / max(float(np.sqrt(np.mean(x * x))), 1e-9) * 0.1, kind)


def _seed(cid: str) -> int:
    return int(_h(cid)[:6], 16)


def analyse(name: str, clip: dict) -> dict | None:
    """One clip's fit (numbers only)."""
    cfg = FAMILIES[name]
    kind = cfg["kind"]
    x = load_unit(clip, kind)
    if x is None:
        return None
    seed = _seed(clip["id"])
    if kind == "bed":
        p, d = fa.fit_bed(x, SR, controls=cfg["controls"], iters=8, seeds=2)
        d["id"] = clip["id"]
        return {"clip": clip, "kind": kind, "proto": p["protos"][0], "diag": d}
    if kind == "whoosh":
        rows = fa.whoosh_events(x, SR)
        rows = sorted(rows, key=lambda r: -r["prom"])[:ROWS_PER_CLIP]
        out = []
        for i, r in enumerate(rows):
            fr, e = fa.fit_whoosh(r, iters=3, seed=seed + i)
            out.append({**{k: r[k] for k in ("span", "peak", "prom", "deep")}, "target": {k: r[k] for k in (
                "t10a", "t20a", "t10d", "t20d", "lc", "da", "dd", "prof", "tl", "tf")}, "row": fr, "err": e})
        return {"clip": clip, "kind": kind, "rows": out} if out else None
    rows = fa.burst_events(x, SR)
    rows = sorted(rows, key=lambda r: -r["prom"])[:ROWS_PER_CLIP]
    out = []
    for i, r in enumerate(rows):
        fr, e = fa.fit_burst(x, r, iters=3, seed=seed + i)
        out.append({"span": r["span"], "prom": r["prom"], "target": {k: r[k] for k in ("ta", "hold", "tr", "lv", "ob",
                    "obt")}, "row": fr, "err": e})
    return {"clip": clip, "kind": kind, "rows": out} if out else None


def _analyse_job(job):
    name, clip = job
    path = os.path.join(CACHE, name, f"{clip['id']}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as fh:  # our own cache of numbers, written below
            return pickle.load(fh)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    t0 = time.process_time()
    try:
        res = analyse(name, clip)
    except MemoryError as e:  # the worker's cap, not the clip: not cached, so a rerun retries it
        print(f"  {name} {clip['id']}: MemoryError (not cached): {e}", flush=True)
        return None
    except Exception as e:  # noqa: BLE001 - one bad file must not stop a family
        print(f"  {name} {clip['id']}: {type(e).__name__}: {e}", flush=True)
        res = None
    finally:
        free_banks()
    if res is not None:
        res["cpu"] = time.process_time() - t0
    with open(path + ".tmp", "wb") as fh:
        pickle.dump(res, fh)
    os.replace(path + ".tmp", path)
    return res


def analyse_all(names, jobs: int, every: bool = True) -> dict[str, list[dict]]:
    todo = [(n, c) for n in names for c in family_clips(n, every)]
    out: dict[str, list[dict]] = {n: [] for n in names}
    log(f"analysing {len(todo)} clips")
    done = 0
    if jobs > 1:
        with ProcessPoolExecutor(jobs, initializer=limit_memory) as ex:
            for (n, _), r in zip(todo, ex.map(_analyse_job, todo, chunksize=1)):
                done += 1
                if r is not None:
                    out[n].append(r)
                if done % 20 == 0:
                    log(f"  {done}/{len(todo)}")
    else:
        for (n, c) in todo:
            r = _analyse_job((n, c))
            if r is not None:
                out[n].append(r)
    for n in names:
        log(f"  {n}: {len(out[n])} usable clips ({len({a['clip']['uploader'] for a in out[n]})} uploaders)")
    return out


def assemble(name: str, an: list[dict]) -> dict:
    """The family preset from clip fits `an` (the first FIT_CAP), uncalibrated."""
    cfg = FAMILIES[name]
    an = an[:FIT_CAP]
    if cfg["kind"] == "bed":
        fits = [({"protos": [a["proto"]]}, a["diag"]) for a in an]
        p = fa.assemble_bed(name, fits, cfg["controls"])
        for pr in p["protos"]:
            pr.pop("rep", None)
    elif cfg["kind"] == "whoosh":
        rows = [r["row"] for a in an for r in a["rows"] if np.isfinite(r["err"])]
        p = fa.whoosh_preset(rows)
        # hand: the same analysed gesture never twice alike (time x exp(N(0, 0.1)), centroid N(0, 0.1) oct)
        p["jitter"] = {"t": 0.1, "lc": 0.1}
    else:
        rows = [r["row"] for a in an for r in a["rows"] if np.isfinite(r["err"])]
        p = fa.burst_preset(rows)
        p["jitter"] = {"t": 0.1}
    return p


CAL_N = {"bed": 8 * SR, "whoosh": 3 * SR, "burst": 6 * SR}


def real_level(clips: list[dict]) -> float:
    """The median active RMS of the recordings as uploaded (their first 30 s):
    the level the family's default render is put at. Taken over every clip of
    the family (the population the proof scores), not only the FIT_CAP the
    preset is fitted on: the uploader-first cap undercounts prolific, often
    louder uploaders (steam, hiss and spray read 4-5 dB quiet on the cap)."""
    out = []
    for c in clips:
        try:
            x = segment.load(c["path"], SR)[: int(30 * SR)]
        except Exception:  # noqa: BLE001 - an unreadable file says nothing of the level
            continue
        if len(x):
            out.append(fa.active_rms(x))
    return float(np.median(out)) if out else 0.0


def fit_family(name: str, an: list[dict], verbose: bool = False) -> dict:
    p = assemble(name, an)
    real = real_level(family_clips(name))
    p = fa.calibrate(p, CAL_N[FAMILIES[name]["kind"]], log=log if verbose else None, real_rms=real or None)
    p["source"] = [a["clip"]["id"] for a in an[:FIT_CAP]]
    return p


def credit(name: str, clip: dict) -> str:
    return pack.credit(name, clip)


def write(name: str, p: dict, an: list[dict]) -> str:
    prov = [credit(name, a["clip"]) for a in an[:FIT_CAP]]
    body = pack.literal(pack.pack(p))
    provs = "\n".join(f"    {s!r}," for s in prov)
    src = (f'"""Air preset `{name}`. GENERATED by `scripts/fit_air.py`; do not edit by hand.\n\n'
           f"Numbers only (no audio), fitted on {len(prov)} open FSD50K recordings credited below.\n"
           '"""\n\n# fmt: off\n' f"PRESET = {body}\n\nPROVENANCE = (\n{provs}\n)\n")
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{name}.py")
    with open(path, "w") as fh:
        fh.write(src)
    names = sorted(f[:-3] for f in os.listdir(OUT) if f.endswith(".py") and not f.startswith("_"))
    with open(os.path.join(OUT, "_index.py"), "w") as fh:
        fh.write('"""GENERATED by `scripts/fit_air.py`: the air presets."""\n\nNAMES = (\n')
        fh.write("".join(f'    "{n}",\n' for n in names) + ")\n")
    return path


def _fit_job(job):
    name, an = job
    t0 = time.time()
    p = fit_family(name, an, verbose=True)
    return name, p, time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", nargs="*", default=None)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--count", action="store_true", help="only print the clips per family")
    a = ap.parse_args()
    names = a.family or list(FAMILIES)
    if a.count:
        for n in names:
            cl = family_clips(n)
            log(f"{n}: {len(cl)} clips, {len({c['uploader'] for c in cl})} uploaders")
        return
    A = analyse_all(names, a.jobs, every=False)
    if not a.write:
        return
    jobs = [(n, A[n]) for n in names if len(A[n]) >= 3]
    with ProcessPoolExecutor(max(1, min(a.jobs, len(jobs))), initializer=limit_memory) as ex:
        for name, p, dt in ex.map(_fit_job, jobs):
            path = write(name, p, A[name])
            log(f"{name}: wrote {path} ({dt:.0f} s); cal {p['cal']}")


if __name__ == "__main__":
    main()
