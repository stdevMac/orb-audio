"""Fit the granular engine's families from open recordings and write the presets.

    PYTHONPATH=src:scripts python scripts/fit_granular.py [--family fire ...] [--jobs 4] [--write]

The clips are the CC0 / CC-BY FSD50K recordings of a reference class of the
refdist store (`~/orb-work/refs/cache`; ESC-50 clips, CC BY-NC, are never
used), or for hail, of the fitcore manifest. Per clip analyses are cached
(`~/orb-work/granular/cache`, numbers only). `--write` fits each family on
its clips (at most `CAP` of them, one per uploader first) and writes
`src/orb/render/fits/granular/<family>.py` with the credit of every clip.
`scripts/eval_granular.py` fits the same way on the training folds only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from orb.fit import SR, library, pack, segment  # noqa: E402
from orb.fit import granular as fg  # noqa: E402

STORE = os.path.expanduser("~/orb-work/refs/cache")
CACHE = os.path.expanduser("~/orb-work/granular/cache2")  # 2: ring modes, decay groups, step-relative levels
OUT = os.path.join(ROOT, "src", "orb", "render", "fits", "granular")
CAP = 40  # clips analysed per family
FIT_CAP = 24  # clips a preset is fitted on

# name -> kind, clips (refdist class, or ("lib", manifest class)), the role and
# fitcore preset it is compared with, whether wetness means something, whether
# it has a bed, the stereo width (hand: the corpus is mono), the CLAP prompt.
FAMILIES: dict[str, dict] = {
    "fire": dict(kind="bed", ref="fire", role="fire_crackle", fitcore="fire_crackle", wet=True, bed=True, width=0.7,
                 prompt="a crackling fire"),
    "frying": dict(kind="bed", ref="frying", role="frying_sizzle", wet=False, bed=True, width=0.5,
                   prompt="food frying and sizzling in a pan"),
    "boiling": dict(kind="bed", ref="boiling", role="boiling_water", fitcore="bubbles", bed=True, modes=True, width=0.5,
                    prompt="water boiling and bubbling"),
    "rain": dict(kind="bed", ref="rain", role="texture:rain", fitcore="rain", bed=True, width=0.9, prompt="rain falling"),
    "rain_on_surface": dict(kind="bed", ref="rain_on_surface", role="rain_on_umbrella", bed=True, width=0.8,
                            prompt="rain drops hitting a surface"),
    "rain_on_window": dict(kind="bed", ref="rain_on_window", role="rain_on_window", bed=True, width=0.8,
                           prompt="rain on a window"),
    "hail": dict(kind="bed", lib="hail", fitcore="hail", bed=True, width=0.9, prompt="hail falling"),
    "footsteps_gravel": dict(kind="steps", ref="footsteps_gravel", role="footsteps_gravel", fitcore="gravel_step",
                             wet=True, width=0.2, prompt="footsteps on gravel"),
    "footsteps_snow": dict(kind="steps", ref="footsteps_snow", role="footsteps_snow", fitcore="snow_step", wet=True,
                           width=0.2, prompt="footsteps in snow"),
    "footsteps_leaves": dict(kind="steps", ref="footsteps_leaves", role="footsteps_leaves", fitcore="leaves_step",
                             wet=True, width=0.2, prompt="footsteps on dry leaves"),
    "sand": dict(kind="bed", ref="sand", fitcore="sand", wet=True, bed=True, width=0.5, prompt="sand pouring and shifting"),
    "paper_crumple": dict(kind="bed", ref="paper_crumple", role="paper_rustle", fitcore="paper_crumple", wet=True,
                          bed=True, width=0.4, prompt="paper being crumpled"),
    "plastic_bag": dict(kind="bed", ref="plastic_rustle", role="plastic_bag_rustle", bed=True, width=0.4,
                        prompt="a plastic bag rustling"),
    "paper_tear": dict(kind="gesture", ref="paper_tear", role="paper_tear", bed=True, width=0.3, prompt="paper tearing"),
    "velcro": dict(kind="gesture", ref="velcro", role="velcro_rip", bed=True, width=0.3, prompt="velcro being ripped open"),
    "zipper": dict(kind="gesture", ref="zipper", bed=True, width=0.3, prompt="a zipper being zipped"),
    "keyboard": dict(kind="bed", ref="keyboard", role="keyboard_typing", bed=False, modes=True, width=0.5,
                     prompt="typing on a computer keyboard"),
    # no bed: what the median clipping leaves of cutlery is the ring tails, and noise in their place is heard as hiss
    "cutlery": dict(kind="bed", ref="cutlery", role="cutlery_clink", bed=False, modes=True, width=0.6,
                    prompt="cutlery and dishes clinking"),
}


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def family_clips(name: str) -> list[dict]:
    """The open clips of a family: {id, path, uploader, license}, one per uploader
    first (in a fixed hashed order), at most `CAP`."""
    cfg = FAMILIES[name]
    out = []
    if "ref" in cfg:
        idx = json.load(open(os.path.join(STORE, "index.json")))["classes"][cfg["ref"]]["clips"]
        clips = json.load(open(os.path.join(STORE, "clips.json")))["clips"]
        for i in idx:
            c = clips[i]
            if c["src"] != "fsd50k" or c["license"] not in pack.OPEN_LICENCES:
                continue
            out.append({"id": c["key"].split(":", 1)[1], "path": c["path"], "uploader": c["group"].split(":", 1)[1],
                        "license": c["license"]})
    else:
        for c in library.manifest():
            if cfg["lib"] in c["classes"] and c["license"] in pack.OPEN_LICENCES:
                out.append({"id": str(c["id"]), "path": os.path.join(library.REFS, "clips", f"{c['id']}.wav"),
                            "uploader": c["uploader"], "license": c["license"]})
    h = lambda s: hashlib.md5(s.encode()).hexdigest()  # noqa: E731
    out.sort(key=lambda c: h(c["id"]))
    seen, first, rest = set(), [], []
    for c in out:
        (rest if c["uploader"] in seen else first).append(c)
        seen.add(c["uploader"])
    return (first + rest)[:CAP]


def unit(x: np.ndarray, kind: str):
    """The part of a clip that is analysed and compared: the steady middle of
    a bed (`library.texture_span`, else its active part), the active part of
    footsteps, the strokes of a gesture laid end to end. At most 20 s."""
    if kind == "gesture":
        return fg.stroke_audio(x, SR)[0]
    if kind == "bed":
        y = library.texture_span(x, SR, max_dur=20.0, min_dur=3.0)
        if y is not None:
            return y
    return fg.active(x, SR, max_dur=20.0, min_dur=1.5 if kind == "steps" else 2.0)


def _analyse_job(job):
    name, clip = job
    kind = FAMILIES[name]["kind"]
    path = os.path.join(CACHE, name, f"{clip['id']}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    res = None
    try:
        x = segment.load(clip["path"], SR)
        u = unit(x, kind)
        if u is not None:
            f = {"bed": fg.analyse, "steps": fg.analyse_steps, "gesture": fg.analyse_gesture}[kind]
            res = f(u, SR, seed=int(hashlib.md5(clip["id"].encode()).hexdigest()[:6], 16))
            if res is not None:
                res["clip"] = clip
                for k in ("x", "bed", "E"):  # audio: recomputed when needed, never cached
                    res.pop(k, None)
    except Exception as e:  # noqa: BLE001 - one bad file must not stop a family
        print(f"  {name} {clip['id']}: {type(e).__name__}: {e}", flush=True)
        res = None
    # our own cache of numbers, written above by this script: safe to unpickle
    with open(path, "wb") as fh:
        pickle.dump(res, fh)
    return res


def load_unit(clip: dict, kind: str):
    return unit(segment.load(clip["path"], SR), kind)


def bed_of(a: dict) -> np.ndarray:
    """The bed of an analysed clip, recomputed from its recording."""
    return fg.bed_split(fg.norm(load_unit(a["clip"], a["kind"])), SR)


def analyse_all(names, jobs: int) -> dict[str, list[dict]]:
    todo = [(n, c) for n in names for c in family_clips(n)]
    out: dict[str, list[dict]] = {n: [] for n in names}
    log(f"analysing {len(todo)} clips")
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as ex:
            for (n, _), r in zip(todo, ex.map(_analyse_job, todo, chunksize=1)):
                if r is not None:
                    out[n].append(r)
    else:
        for (n, c) in todo:
            r = _analyse_job((n, c))
            if r is not None:
                out[n].append(r)
    for n in names:
        log(f"  {n}: {len(out[n])} usable clips ({len({a['clip']['uploader'] for a in out[n]})} uploaders)")
    return out


def fit_family(name: str, an: list[dict], verbose: bool = False) -> dict:
    """The calibrated preset of `name` from the analyses `an` (at most `FIT_CAP`)."""
    cfg = FAMILIES[name]
    an = an[:FIT_CAP]
    p = fg.assemble(name, cfg["kind"], an, {**cfg, "ref": cfg.get("ref", name)}, bed_of=bed_of)
    p = fg.calibrate(p, an, 8 * SR, log=log if verbose else None)
    p["source"] = [a["clip"]["id"] for a in an]
    return p


def _floor4(v: float) -> float:
    """`v` rounded down to 4 significant digits (what `pack` keeps)."""
    e = 10.0 ** (np.floor(np.log10(v)) - 3)
    return float(f"{np.floor(v / e) * e:.4g}")


def write(name: str, p: dict, an: list[dict]) -> str:
    """Write the preset module. The output gain is set again on the rounded
    numbers that ship (the rounding moves the level-law top, and with it
    `top_grain`) and rounded down, so the shipped preset keeps its bounds."""
    prov = [pack.credit(name, a["clip"]) for a in an[:FIT_CAP]]
    q = pack.pack({k: v for k, v in p.items() if k not in ("cal_log",)})
    q = fg.set_gain(q, 8 * SR)
    q["gain"] = _floor4(q["gain"])
    body = pack.literal(q)
    provs = "\n".join(f"    {s!r}," for s in prov)
    src = (f'"""Granular preset `{name}`. GENERATED by `scripts/fit_granular.py`; do not edit by hand.\n\n'
           f"Numbers only (no audio), fitted on {len(prov)} open FSD50K recordings credited below.\n"
           '"""\n\n# fmt: off\n' f"PRESET = {body}\n\nPROVENANCE = (\n{provs}\n)\n")
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{name}.py")
    with open(path, "w") as fh:
        fh.write(src)
    names = sorted(f[:-3] for f in os.listdir(OUT) if f.endswith(".py") and not f.startswith("_"))
    with open(os.path.join(OUT, "_index.py"), "w") as fh:
        fh.write('"""GENERATED by `scripts/fit_granular.py`: the granular presets."""\n\nNAMES = (\n')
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
    ap.add_argument("--regain", action="store_true",
                    help="only redo the output gain (`set_gain`) of the written presets, keep everything else")
    a = ap.parse_args()
    names = a.family or list(FAMILIES)
    A = analyse_all(names, a.jobs)
    if a.regain:
        import copy

        from orb.render.engines import granular as G

        for name in names:
            if name in G.PRESETS:
                p = copy.deepcopy(G.PRESETS[name])
                old = p["gain"]
                path = write(name, p, A[name])  # `write` sets the gain
                log(f"{name}: gain was {old:.4g}, wrote {path}")
        return
    if not a.write:
        return
    jobs = [(n, A[n]) for n in names if len(A[n]) >= 3]
    with ProcessPoolExecutor(min(a.jobs, len(jobs))) as ex:
        for name, p, dt in ex.map(_fit_job, jobs):
            path = write(name, p, A[name])
            log(f"{name}: wrote {path} ({dt:.0f} s); cal {p['cal']} last {p['cal_log'][-1] if p.get('cal_log') else ''}")


if __name__ == "__main__":
    main()
