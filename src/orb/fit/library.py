"""From a labelled set of open recordings to fitted presets: which clips, the
per-clip fits (cached as JSON, numbers only) and the choice of prototypes.

The reference set is the CC0 / CC-BY slice of FSD50K described by a
`manifest.jsonl` (one object per clip: id, classes, license, uploader) next
to a `clips/` directory. A quarter of the clips, chosen by a hash of the id,
is held out: never a prototype, never in a spread, only in the proof
(`scripts/eval_fit.py`).
"""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from ..render.engines import core
from . import SR, metrics, pack, segment, variation
from .event import fit_event
from .texture import fit_texture

REFS = os.path.expanduser("~/orb-work/refs/fsd50k")
CACHE = os.path.expanduser("~/orb-work/fitcore/cache")

# family -> kind, manifest classes, the hand-written role it is compared with
FAMILIES: dict[str, dict] = {
    "glass_clink": {"kind": "event", "classes": ("glass_clink",), "role": "cutlery_clink"},
    "metal_hit": {"kind": "event", "classes": ("metal_hit",), "role": "metal_clang"},
    "wood_knock": {"kind": "event", "classes": ("knock", "wood_hit"), "role": "knock"},
    "ceramic_clink": {"kind": "event", "classes": ("ceramic_hit",), "role": "cup_set_down"},
    "coin_drop": {"kind": "event", "classes": ("coin_drop",), "role": "coin_drop"},
    "door_slam": {"kind": "event", "classes": ("slam",), "role": "door_slam"},
    "water_drip": {"kind": "event", "classes": ("drip",), "role": "water_drop"},
    "gravel_step": {"kind": "event", "classes": ("footsteps_gravel", "gravel"), "role": "footsteps_gravel"},
    "pouring_water": {"kind": "texture", "classes": ("pour",), "role": "pouring_water"},
    "rain": {"kind": "texture", "classes": ("rain",), "role": "texture:rain"},
    "fire_crackle": {"kind": "texture", "classes": ("fire", "crackle"), "role": "fire_crackle"},
    "wind": {"kind": "texture", "classes": ("wind",), "role": "texture:wind"},
    "engine_idle": {"kind": "texture", "classes": ("engine_idle",), "role": "engine"},
    "paper_crumple": {"kind": "texture", "classes": ("paper_crumple",), "role": "paper_rustle"},
}


def manifest(refs: str = REFS) -> list[dict]:
    with open(os.path.join(refs, "manifest.jsonl")) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def held_out(clip_id: str) -> bool:
    return hashlib.md5(str(clip_id).encode()).digest()[0] % 4 == 0


def clips(classes, refs: str = REFS, man: list[dict] | None = None) -> list[dict]:
    """The downloaded open clips of any of `classes`, by id."""
    out = []
    for c in man if man is not None else manifest(refs):
        if set(classes) & set(c.get("classes", ())) and c["license"] in pack.OPEN_LICENCES:
            path = os.path.join(refs, "clips", f"{c['id']}.wav")
            if os.path.exists(path):
                out.append({**c, "path": path})
    return sorted(out, key=lambda c: str(c["id"]))


def resynth(inst: dict, n: int, sr: int = SR, seed: int = 0, **kw) -> np.ndarray:
    """The fitted event itself (no variation), mono."""
    return core.render_event(inst, n, sr, np.random.default_rng(seed), vary=0.0, channels=1, **kw)


def clip_events(x: np.ndarray, sr: int = SR, max_events: int = 4, max_len: float = 3.0, min_len: float = 0.06):
    """(start, end) of the clip's `max_events` loudest events, in time order;
    [] when the clip is not a set of isolated events."""
    if len(x) < min_len * sr or segment.kind(x, sr) != "event":
        return []
    ev = [se for se in segment.events(x, sr, max_len=max_len) if se[1] - se[0] >= min_len * sr]
    ev = sorted(ev, key=lambda se: -float(np.abs(x[se[0] : se[1]]).max()))[:max_events]
    return sorted(ev)


def fit_clip_events(path: str, sr: int = SR, max_events: int = 4) -> list[dict]:
    """Every event of a clip, fitted: [{start, end, inst, diag, feat}]. `diag`
    carries `dist`, the log-mel distance (dB) of the resynthesis."""
    x = segment.load(path, sr)
    noise = segment.noise_floor(x, sr)
    floor = metrics.noise_logmel(x, sr)
    out = []
    for s, e in clip_events(x, sr, max_events):
        seg = x[s:e]
        try:
            inst, dg = fit_event(seg, sr, noise)
        except (ValueError, IndexError, np.linalg.LinAlgError):
            continue
        # (an instance with a `lead` places its main contact itself; without one the fit began there)
        y = resynth(inst, len(seg), sr, at=0 if inst.get("lead") else int(dg["offset"])) * dg["peak"]
        dg = {k: (float(v) if np.isscalar(v) else v) for k, v in dg.items()}
        dg["dist"] = metrics.logmel_distance(seg, y, sr, floor=floor)
        out.append({"start": int(s), "end": int(e), "inst": pack.pack(inst), "diag": pack.pack(dg),
                    "feat": [round(float(v), 4) for v in metrics.features(seg, sr)]})
    return out


def texture_span(x: np.ndarray, sr: int = SR, max_dur: float = 16.0, min_dur: float = 3.0):
    """The steady middle of a sustained clip (edges of 0.3 s dropped), at most
    `max_dur` s; None when it is too short or not sustained."""
    edge = int(0.3 * sr)
    x = x[edge : len(x) - edge]
    if len(x) < min_dur * sr:
        return None
    n = min(len(x), int(max_dur * sr))
    s = (len(x) - n) // 2
    x = x[s : s + n]
    # a sustained sound holds its level: no quarter more than 12 dB under the whole
    q = [float(np.sqrt(np.mean(c**2))) for c in np.array_split(x, 4)]
    if min(q) <= 0 or 20 * np.log10(min(q) / np.sqrt(np.mean(x**2))) < -12.0:
        return None
    return x


def fit_clip_texture(path: str, sr: int = SR) -> list[dict]:
    x = segment.load(path, sr)
    x = texture_span(x, sr)
    if x is None:
        return []
    try:
        preset, dg = fit_texture(x, sr)
    except (ValueError, np.linalg.LinAlgError):
        return []
    dg = {k: float(v) for k, v in dg.items() if np.isscalar(v)}
    y = core.render_texture(preset, len(x), sr, np.random.default_rng(0), channels=1)
    xn = x * (0.1 / max(float(np.sqrt(np.mean(x**2))), 1e-12))
    dg["dist"] = metrics.spectrum_distance(xn, y, sr) + 0.5 * metrics.modspec_distance(xn, y, sr)
    return [{"start": 0, "end": len(x), "inst": pack.pack(preset), "diag": pack.pack(dg),
             "feat": [round(float(v), 4) for v in metrics.texture_features(x, sr)]}]


def fit_clip(clip: dict, kind: str, cache: str = CACHE, redo: bool = False) -> list[dict]:
    """Cached per-clip fit."""
    path = os.path.join(cache, kind, f"{clip['id']}.json")
    if os.path.exists(path) and not redo:
        with open(path) as fh:
            return json.load(fh)
    out = fit_clip_events(clip["path"]) if kind == "event" else fit_clip_texture(clip["path"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as fh:
        json.dump(out, fh)
    os.replace(path + ".tmp", path)
    return out


def _job(args):
    clip, kind, cache, redo = args
    try:
        return clip["id"], fit_clip(clip, kind, cache, redo)
    except Exception as exc:  # one bad file must not stop a library run
        return clip["id"], {"error": repr(exc)}


def fit_many(cl: list[dict], kind: str, jobs: int = 6, cache: str = CACHE, redo: bool = False) -> dict[str, list[dict]]:
    """{clip id: fitted events} for many clips, `jobs` processes."""
    import multiprocessing as mp

    args = [(c, kind, cache, redo) for c in cl]
    if jobs > 1:
        with mp.get_context("fork").Pool(jobs) as pool:
            res = pool.map(_job, args, chunksize=1)
    else:
        res = [_job(a) for a in args]
    return {str(k): v for k, v in res if isinstance(v, list)}


def _medoid_order(feats: np.ndarray) -> np.ndarray:
    """Indices from the most to the least typical (distance to the median vector)."""
    return np.argsort(np.linalg.norm(feats - np.median(feats, axis=0), axis=1))


def build_event(fits: dict[str, list[dict]], by_id: dict[str, dict], max_protos: int = 4):
    """Family preset from the training clips' fits. Prototypes: the most
    typical events (nearest the class median in feature space) among those
    the model reproduces better than the class median, one per clip.
    Returns (preset, clips of the prototypes)."""
    rows = [(cid, e) for cid, evs in fits.items() for e in evs if len(e["inst"].get("modes", {}).get("f", ())) or
            e["inst"].get("resid")]
    if not rows:
        raise ValueError("no fitted events")
    dist = np.array([e["diag"]["dist"] for _, e in rows])
    feats = np.array([e["feat"] for _, e in rows])
    # ... and whose modes carry at least the family's usual share: a ringing family is not
    # represented by its dullest hit (in a family without modes the median share is nothing)
    share = np.array([float(e["diag"].get("modal_db", -140.0)) for _, e in rows])
    good = (dist <= np.median(dist)) & (share >= min(np.median(share), -3.0))
    if not good.any():
        good = dist <= np.median(dist)
    chosen, seen = [], set()
    for i in _medoid_order(feats):
        cid = rows[i][0]
        if good[i] and cid not in seen:
            seen.add(cid)
            chosen.append(i)
        if len(chosen) == max_protos:
            break
    groups = {cid: [(e["inst"], e["diag"]) for e in evs] for cid, evs in fits.items() if evs}
    preset = {"kind": "event", "protos": [rows[i][1]["inst"] for i in chosen], "var": variation.spreads(groups)}
    return preset, [by_id[rows[i][0]] for i in chosen]


def build_texture(fits: dict[str, list[dict]], by_id: dict[str, dict]):
    """Texture preset: the fit of the most typical clip among those the model
    reproduces better than the class median. Returns (preset, [clip])."""
    rows = [(cid, evs[0]) for cid, evs in fits.items() if evs]
    if not rows:
        raise ValueError("no fitted textures")
    dist = np.array([e["diag"]["dist"] for _, e in rows])
    feats = np.array([e["feat"] for _, e in rows])
    for i in _medoid_order(feats):
        if dist[i] <= np.median(dist):
            return rows[i][1]["inst"], [by_id[rows[i][0]]]
    raise ValueError("no usable clip")


def build(name: str, kind: str, classes, out_dir: str, jobs: int = 6, refs: str = REFS, cache: str = CACHE,
          limit: int = 0, max_protos: int = 4) -> dict:
    """Fit a class and write `out_dir/<name>.py`. Returns a small report."""
    cl = [c for c in clips(classes, refs) if not held_out(c["id"])]
    if limit:
        cl = cl[:limit]
    fits = fit_many(cl, kind, jobs, cache)
    by_id = {str(c["id"]): c for c in cl}
    if kind == "event":
        preset, used = build_event(fits, by_id, max_protos)
    else:
        preset, used = build_texture(fits, by_id)
    prov = [pack.credit(name, c) for c in used]
    n_ev = sum(len(v) for v in fits.values())
    note = (f"Fitted from {n_ev} {'events' if kind == 'event' else 'clips'} of {sum(1 for v in fits.values() if v)} "
            f"open clips (FSD50K, classes {', '.join(classes)}); prototypes credited below.")
    path = pack.write(name, preset, prov, out_dir, note)
    return {"name": name, "path": path, "bytes": os.path.getsize(path), "clips": len(cl), "fitted": n_ev,
            "protos": [c["id"] for c in used]}
