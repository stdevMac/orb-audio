"""Fit the liquids engine's families from open recordings and write the presets.

    PYTHONPATH=src:scripts python scripts/fit_liquids.py [--family pour ...] [--jobs 4] [--write]

The clips are every CC0 / CC-BY FSD50K recording of the fitcore manifest
(`~/orb-work/refs/fsd50k`) whose labels make it the family (ESC-50 clips, CC
BY-NC, are never used). Per clip analyses are cached
(`~/orb-work/liquids/cache`, numbers only, never audio). `--write` fits each
family on all its clips and writes `src/orb/render/fits/liquids/<family>.py`
with the credit of every clip. `scripts/eval_liquids.py` fits the same way on
training folds only.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import pickle
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from orb.fit import SR, library, pack, segment  # noqa: E402
from orb.fit import liquids as fl  # noqa: E402

CACHE = os.path.expanduser("~/orb-work/liquids/cache")
OUT = os.path.join(ROOT, "src", "orb", "render", "fits", "liquids")
MEM_CAP = int(float(os.environ.get("LIQUIDS_MEM_GB", "1.5")) * 2**30)  # address space of one worker (bytes)

_DOM = {"Domestic_sounds_and_home_sounds", "Sink_(filling_or_washing)", "Bathtub_(filling_or_washing)",
        "Water_tap_and_faucet", "Toilet_flush"}

# Analysis sources: the clips (by FSD50K labels / fitcore classes) and how they are analysed.
SOURCES: dict[str, dict] = {
    "drip": dict(kind="drops", sel=lambda L, C: "Drip" in L and not L & {"Rain", "Raindrop"}),
    "pour": dict(kind="shaped", axis="norm", vessel=True, sel=lambda L, C: "Pour" in L),
    "fill": dict(kind="shaped", axis="norm", vessel=True, sel=lambda L, C: "Fill_(with_liquid)" in L),
    "splash": dict(kind="shaped", axis="log", sel=lambda L, C: "Splash_and_splatter" in L),
    "toilet_flush": dict(kind="shaped", axis="norm", sel=lambda L, C: "Toilet_flush" in L),
    "bubbles": dict(kind="bed", sel=lambda L, C: "Gurgling" in L and not L & _DOM and "Boiling" not in L),
    "drain": dict(kind="bed", sel=lambda L, C: "Gurgling" in L and bool(L & _DOM) and "Boiling" not in L),
    "boiling": dict(kind="bed", sel=lambda L, C: "Boiling" in L),
    "stream": dict(kind="bed", sel=lambda L, C: "Stream" in L),
    "trickle": dict(kind="bed", sel=lambda L, C: "Trickle_and_dribble" in L),
    # bath, shower and tap share many clips in FSD50K (a shower is labelled Bathtub or tap, a
    # bath Water_tap): each family keeps only the clips that are not also one of the others,
    # so that a prototype is not the same recording in two families
    "tap_running": dict(kind="bed", sel=lambda L, C: "tap_running" in C and "shower" not in C
                        and "Bathtub_(filling_or_washing)" not in L),
    "bathtub": dict(kind="bed", sel=lambda L, C: "Bathtub_(filling_or_washing)" in L and "shower" not in C),
    "shower": dict(kind="bed", sel=lambda L, C: "shower" in C),
}


def _wet(a) -> bool:
    return bool(a.get("drop")) and float(a["drop"].get("p", 0.0)) >= 0.3


# family -> its source, which of the source's analyses (`keep`), the controls, the role and
# fitcore preset it is compared with, the refdist reference class, the stereo width (hand:
# the corpus is mono), the CLAP prompt, the level target of the default render (dBFS,
# active RMS: `fl.set_gain`; the level each family had before the control loudness law,
# the fit of 2026-11-25, so a refit changes the character, not how loud a family is).
FAMILIES: dict[str, dict] = {
    "drip_water": dict(src="drip", keep=_wet, controls=("rate",), role="water_drop", fitcore="water_drip", ref="drip",
                       width=0.2, prompt="water dripping into water", level=-35.1),
    "drip_surface": dict(src="drip", keep=lambda a: not _wet(a), controls=("rate",), role="dripping_tap",
                         fitcore="water_drip", ref="drip", width=0.2, prompt="water dripping onto a hard surface",
                         level=-32.2),
    "pour": dict(src="pour", controls=("flow", "fill", "fill_to", "vessel"), role="pouring_water",
                 fitcore="pouring_water", ref="pour", width=0.3, prompt="water being poured into a glass", level=-35.4),
    "fill": dict(src="fill", controls=("flow", "fill", "fill_to", "vessel"), role="pouring_water",
                 fitcore="pouring_water", ref="fill", width=0.3, prompt="a container filling with water", level=-28.7),
    "splash": dict(src="splash", controls=(), role="splash", fitcore="splash", ref="splash", width=0.6,
                   prompt="a splash of water", level=-41.0),
    "toilet_flush": dict(src="toilet_flush", controls=("flow",), role="toilet_flush", ref="toilet_flush", width=0.4,
                         prompt="a toilet flushing", level=-33.7),
    "bubbles": dict(src="bubbles", controls=("rate",), role="boiling_water", fitcore="bubbles", ref="bubbles", width=0.5,
                    prompt="water bubbling and gurgling", level=-31.1),
    "boiling": dict(src="boiling", controls=("rate", "heat"), role="boiling_water", fitcore="bubbles", ref="boiling",
                    width=0.5, prompt="water boiling in a pot", level=-30.8),
    "stream": dict(src="stream", controls=("flow",), role="texture:stream", fitcore="stream", ref="stream", width=0.9,
                   prompt="a stream of water flowing", level=-27.4),
    "trickle": dict(src="trickle", controls=("flow",), role="texture:stream", ref="trickle", width=0.5,
                    prompt="water trickling", level=-34.4),
    "tap_running": dict(src="tap_running", controls=("flow",), role="tap_running", ref="tap_running", width=0.4,
                        prompt="water running from a tap into a sink", level=-33.0),
    "bathtub": dict(src="bathtub", controls=("flow",), role="bath_filling", ref="bathtub", width=0.5,
                    prompt="a bathtub filling with water", level=-34.8),
    "shower": dict(src="shower", controls=("flow",), role="shower", ref="shower", width=0.8, prompt="a shower running",
                   level=-35.4),
    "drain": dict(src="drain", controls=("flow",), role=None, ref="bubbles", width=0.4,
                  prompt="water gurgling down a drain", level=-34.1),
}


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def cap_memory() -> None:
    try:
        resource.setrlimit(resource.RLIMIT_AS, (MEM_CAP, MEM_CAP))
    except (ValueError, OSError):  # pragma: no cover
        pass


def free_banks() -> None:
    """Drop the core's filter-bank cache: it keeps up to 25 banks, one per signal
    length, and every clip has its own lengths (a worker grows past 2 GB on long
    clips without this)."""
    from orb.render.engines import core

    core.Bank._cache.clear()


_MAN: list = []


def source_clips(src: str) -> list[dict]:
    """Every open clip of a source: {id, path, uploader, license}, in a fixed hashed order."""
    if not _MAN:
        _MAN.extend(library.manifest())
    sel = SOURCES[src]["sel"]
    out = []
    for c in _MAN:
        if c["license"] not in pack.OPEN_LICENCES or not sel(set(c["labels"]), set(c.get("classes", ()))):
            continue
        path = os.path.join(library.REFS, "clips", f"{c['id']}.wav")
        if os.path.exists(path):
            out.append({"id": str(c["id"]), "path": path, "uploader": c["uploader"], "license": c["license"]})
    return sorted(out, key=lambda c: hashlib.md5(c["id"].encode()).hexdigest())


def unit(x: np.ndarray, src: str):
    return fl.unit(x, SOURCES[src]["kind"], SR)


def load_unit(clip: dict, src: str):
    return unit(segment.load(clip["path"], SR), src)


def _analyse_job(job):
    src, clip = job
    cfg = SOURCES[src]
    path = os.path.join(CACHE, src, f"{clip['id']}.pkl")
    if os.path.exists(path):
        try:
            with open(path, "rb") as fh:  # our own cache of numbers, written below
                res = pickle.load(fh)
            if res is None or "crest" in res:
                return res
            # an entry from before the crest and the level as recorded were analysed: add them
            u = load_unit(clip, src)
            if u is None or len(u) == 0:
                res["crest"], res["raw_db"] = float("nan"), float("nan")
            else:
                res["crest"] = fl.crest_db(fl.norm(u))
                res["raw_db"] = float(20.0 * np.log10(max(fl.active_rms(u), 1e-12)))
            free_banks()
            with open(path + ".tmp", "wb") as fh:
                pickle.dump(res, fh)
            os.replace(path + ".tmp", path)
            return res
        except (EOFError, pickle.UnpicklingError):  # cut short by a killed run: analyse again
            pass
    os.makedirs(os.path.dirname(path), exist_ok=True)
    res = None
    try:
        u = load_unit(clip, src)
        if u is not None:
            res = fl.analyse(u, cfg["kind"], axis=cfg.get("axis", "norm"), vessel=cfg.get("vessel", False))
            if res is not None:
                res["clip"] = clip
                res["src"] = src
    except MemoryError:
        print(f"  {src} {clip['id']}: MemoryError (over the worker cap)", flush=True)
        res = None
    except Exception as e:  # noqa: BLE001 - one bad file must not stop a family
        print(f"  {src} {clip['id']}: {type(e).__name__}: {e}", flush=True)
        res = None
    free_banks()
    with open(path + ".tmp", "wb") as fh:
        pickle.dump(res, fh)
    os.replace(path + ".tmp", path)  # atomic: a killed run leaves no half-written entry
    return res


def analyse_all(srcs, jobs: int) -> dict[str, list[dict]]:
    todo = [(s, c) for s in srcs for c in source_clips(s)]
    out: dict[str, list[dict]] = {s: [] for s in srcs}
    log(f"analysing {len(todo)} clips of {len(srcs)} sources")
    done = 0
    with ProcessPoolExecutor(jobs, initializer=cap_memory) as ex:
        for (s, _), r in zip(todo, ex.map(_analyse_job, todo, chunksize=2)):
            done += 1
            if r is not None:
                out[s].append(r)
            if done % 200 == 0:
                log(f"  {done}/{len(todo)}")
    for s in srcs:
        log(f"  {s}: {len(out[s])} usable of {len(source_clips(s))} clips "
            f"({len({a['clip']['uploader'] for a in out[s]})} uploaders)")
    return out


def family_analyses(name: str, A: dict[str, list[dict]]) -> list[dict]:
    cfg = FAMILIES[name]
    keep = cfg.get("keep", lambda a: True)
    return [a for a in A.get(cfg["src"], []) if a is not None and keep(a)]


def fit_family(name: str, an: list[dict], verbose: bool = False) -> dict:
    """The calibrated preset of `name` from the analyses `an` (all of them)."""
    cfg = FAMILIES[name]
    kind = SOURCES[cfg["src"]]["kind"]
    p = fl.assemble(name, kind, an, cfg)
    p = fl.calibrate(p, an, log=log if verbose else None)
    p["source"] = [an[i]["clip"]["id"] for i in p["_med"]]
    return p


def write(name: str, p: dict, an: list[dict]) -> str:
    prov = [pack.credit(name, a["clip"]) for a in an]
    body = pack.literal(pack.pack(fl.finish(p)))
    provs = "\n".join(f"    {s!r}," for s in prov)
    src = (f'"""Liquids preset `{name}`. GENERATED by `scripts/fit_liquids.py`; do not edit by hand.\n\n'
           f"Numbers only (no audio), fitted on {len(prov)} open FSD50K recordings credited below\n"
           f"(the prototypes are the medoid clips {', '.join(p.get('source', []))}).\n"
           '"""\n\n# fmt: off\n' f"PRESET = {body}\n\nPROVENANCE = (\n{provs}\n)\n")
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{name}.py")
    with open(path, "w") as fh:
        fh.write(src)
    write_index()
    return path


def write_index() -> None:
    names = sorted(f[:-3] for f in os.listdir(OUT) if f.endswith(".py") and not f.startswith("_"))
    with open(os.path.join(OUT, "_index.py"), "w") as fh:
        fh.write('"""GENERATED by `scripts/fit_liquids.py`: the liquids presets."""\n\nNAMES = (\n')
        fh.write("".join(f'    "{n}",\n' for n in names) + ")\n")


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
    a = ap.parse_args()
    names = a.family or list(FAMILIES)
    srcs = sorted({FAMILIES[n]["src"] for n in names})
    A = analyse_all(srcs, a.jobs)
    for n in names:
        an = family_analyses(n, A)
        log(f"{n}: {len(an)} clips, {len({x['clip']['uploader'] for x in an})} uploaders")
    if not a.write:
        return
    jobs = [(n, family_analyses(n, A)) for n in names]
    jobs = [j for j in jobs if len(j[1]) >= 3]
    with ProcessPoolExecutor(min(a.jobs, len(jobs)), initializer=cap_memory) as ex:
        for name, p, dt in ex.map(_fit_job, jobs):
            an = dict(jobs)[name]
            path = write(name, p, an)
            log(f"{name}: wrote {path} ({dt:.0f} s); cal {p['cal']} peaks {p.get('peaks')} levels {p.get('levels')} "
                f"level {p.get('level')} target {p.get('target')} var {[q.get('var') for q in p['protos']]} "
                f"crest {p.get('_crest')} reach {p.get('_reach')}"
                + (f"; under the target by > {fl.LEVEL_SPAN} dB (peak-bound): protos {p['_under']}" if p.get("_under") else ""))


if __name__ == "__main__":
    main()
