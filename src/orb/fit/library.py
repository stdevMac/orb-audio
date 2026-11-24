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
from .event import SNR_PROTO, SNR_STATS, fit_event, tail_check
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
    "stream": {"kind": "texture", "classes": ("stream",), "role": "texture:stream"},
    "waves": {"kind": "texture", "classes": ("waves",), "role": "texture:ocean"},
    "bubbles": {"kind": "texture", "classes": ("bubbles",), "role": "boiling_water"},
    "steam_hiss": {"kind": "texture", "classes": ("steam", "hiss"), "role": None},
    "fan": {"kind": "texture", "classes": ("fan",), "role": None},
    "drill": {"kind": "texture", "classes": ("drill",), "role": "drill"},
    "vacuum": {"kind": "texture", "classes": ("vacuum",), "role": "vacuum_cleaner"},
    "hail": {"kind": "texture", "classes": ("hail",), "role": None, "also": ("rain",)},
    "sand": {"kind": "texture", "classes": ("sand",), "role": None},
    "splash": {"kind": "event", "classes": ("splash",), "role": "splash"},
    "leaves_step": {"kind": "event", "classes": ("footsteps_leaves",), "role": "footsteps_leaves"},
    "snow_step": {"kind": "event", "classes": ("footsteps_snow",), "role": "footsteps_snow"},
}
MAX_TEX_PROTOS = 3


def manifest(refs: str = REFS) -> list[dict]:
    with open(os.path.join(refs, "manifest.jsonl")) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def held_out(clip_id: str) -> bool:
    return hashlib.md5(str(clip_id).encode()).digest()[0] % 4 == 0


def _family_of() -> dict[str, str]:
    return {c: name for name, fam in FAMILIES.items() for c in fam["classes"]}


def label_clash(clip: dict, classes) -> bool:
    """True when the clip also carries the class of another family: one
    recording labelled both a metal hit and a water drip is neither."""
    own = _family_of()
    mine = {own[c] for c in classes if c in own}
    # (a family may name classes that go with it: every hail clip is also labelled rain)
    mine |= {own[c] for m in tuple(mine) for c in FAMILIES[m].get("also", ()) if c in own}
    return any(own[c] not in mine for c in clip.get("classes", ()) if c in own) if mine else False


def clips(classes, refs: str = REFS, man: list[dict] | None = None, ids=None, strict: bool = True) -> list[dict]:
    """The downloaded open clips of any of `classes`, by id. `strict` leaves
    out the clips whose labels also name another family (`label_clash`).
    `ids` is a curated list instead: exactly those clips (still open
    licences only), whatever their labels."""
    out = []
    ids = None if ids is None else {str(i) for i in ids}
    for c in man if man is not None else manifest(refs):
        if c["license"] not in pack.OPEN_LICENCES:
            continue
        if ids is not None:
            if str(c["id"]) not in ids:
                continue
        elif not (set(classes) & set(c.get("classes", ()))) or (strict and label_clash(c, classes)):
            continue
        path = os.path.join(refs, "clips", f"{c['id']}.wav")
        if os.path.exists(path):
            out.append({**c, "path": path})
    return sorted(out, key=lambda c: str(c["id"]))


def outliers(feats: np.ndarray, k: float = 3.0) -> np.ndarray:
    """Which rows are not this class at all: further from the class median
    (feature distance) than the median distance plus `k` robust deviations."""
    feats = np.asarray(feats, dtype=float)
    if len(feats) < 8:
        return np.zeros(len(feats), dtype=bool)
    d = np.linalg.norm(feats - np.median(feats, axis=0), axis=1)
    med = float(np.median(d))
    return d > med + k * 1.4826 * float(np.median(np.abs(d - med)))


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


def texture_span(x: np.ndarray, sr: int = SR, max_dur: float = 32.0, min_dur: float = 3.0):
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
    except (ValueError, IndexError, np.linalg.LinAlgError):
        return []
    keep ={k: float(v) for k, v in dg.items() if np.isscalar(v) and not isinstance(v, (str, bool))}
    keep["dist"] = float(dg["dist"]["total"])  # how far the fit's own renders are from the clip's statistics
    keep["layers"] = list(dg.get("layers", ()))
    keep["picked"] = str(dg.get("picked", ""))
    dg = keep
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
    feats = np.array([e["feat"] for _, e in rows])
    odd = outliers(feats)  # not this class at all (label noise): neither a prototype nor in a spread
    rows = [r for r, o in zip(rows, odd) if not o]
    feats = feats[~odd]
    dist = np.array([e["diag"]["dist"] for _, e in rows])
    # ... and whose modes carry at least the family's usual share: a ringing family is not
    # represented by its dullest hit (in a family without modes the median share is nothing)
    share = np.array([float(e["diag"].get("modal_db", -140.0)) for _, e in rows])
    # ... and that stand clear of their recording's background: a noisy recording is no prototype
    snr = np.array([float(e["diag"].get("snr", 120.0)) for _, e in rows])
    good = (dist <= np.median(dist)) & (share >= min(np.median(share), -3.0))
    clean = snr >= SNR_PROTO
    if not (good & clean).any():  # no clean one: the cleanest quarter of what there is
        clean = snr >= np.percentile(snr, 75)
    good = good & clean if (good & clean).any() else clean
    chosen, seen = [], set()
    for i in _medoid_order(feats):
        cid = rows[i][0]
        # (a prototype ends in silence: under -90 dBFS ten seconds on, no stationary floor)
        if good[i] and cid not in seen and tail_check(rows[i][1]["inst"], SR)["ok"]:
            seen.add(cid)
            chosen.append(i)
        if len(chosen) == max_protos:
            break
    if not chosen:
        raise ValueError("no fitted event ends in silence")
    groups: dict[str, list] = {}
    for cid, e in rows:
        if float(e["diag"].get("snr", 120.0)) >= SNR_STATS:
            groups.setdefault(cid, []).append((e["inst"], e["diag"]))
    if not groups:
        groups = {cid: [(e["inst"], e["diag"])] for cid, e in rows}
    preset = {"kind": "event", "protos": [rows[i][1]["inst"] for i in chosen], "var": variation.spreads(groups)}
    return preset, [by_id[rows[i][0]] for i in chosen]


def _rsd(v) -> float:
    """Robust standard deviation (from the median absolute deviation)."""
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if len(v) >= 3 else 0.0


def texture_spreads(insts: list[dict], share: float = 0.7) -> dict:
    """The `var` block of a texture family: how the clips of the class differ
    from one another once their level is taken out. Robust spreads, of which
    `share` is used (a draw stays inside the class), each capped."""
    fc = core.band_centers(len(insts[0]["lv"]))
    oct_ = np.log2(fc / 1000.0)
    tilts, rest, depth, rates, f0s = [], [], [], [], []
    for p in insts:
        lv = np.asarray(p["lv"], dtype=float)
        live = lv > lv.max() - 50.0
        sl, ic = np.polyfit(oct_[live], lv[live], 1)
        tilts.append(sl)
        rest.append(np.where(live, lv - (sl * oct_ + ic), np.nan))
        q = np.asarray(p["q"], dtype=float)
        depth.append(np.log2(max(float(np.mean(q[:, 5] - q[:, 1])), 0.25)))
        if p.get("ev"):
            rates.append(np.log2(max(float(p["ev"]["rate"]), 1e-3)))
        if p.get("har"):
            f0s.append(1200.0 * np.log2(float(p["har"]["f0"])))
    rest = np.array(rest)
    with np.errstate(all="ignore"):
        band = float(np.nanmedian([_rsd(rest[:, b]) for b in range(rest.shape[1])])) if len(insts) >= 3 else 0.0
    return {"tilt": float(min(share * _rsd(tilts), 1.5)), "band": float(min(share * (band if np.isfinite(band) else 0.0), 4.0)),
            "depth": float(min(share * _rsd(depth), 0.5)), "rate": float(min(share * _rsd(rates), 0.7)),
            "f0": float(min(share * _rsd(f0s), 400.0)), "mix": 1.0}


def pool_slow(insts: list[dict], durs: list[float]) -> None:
    """Give the clips too short to show them the slow modulation bands of the
    class (in place): below the slowest band a clip could measure (1.5
    periods), its weights continue with the median slope of the clips that
    were long enough (gusts and swells need tens of seconds to be seen)."""
    fm = core.tex_mod_centers()
    first = [int(np.searchsorted(fm, 1.5 / max(d, 1e-3))) for d in durs]
    ms = [np.asarray(p["ms"], dtype=float) for p in insts]
    for i, p in enumerate(insts):
        j0 = min(first[i], len(fm) - 1)
        if j0 == 0:
            continue
        long_ = [m for m, f in zip(ms, first) if f == 0]
        if len(long_) < 2:
            long_ = [m for m, f in zip(ms, first) if f < j0]
        if not long_:
            continue
        m = ms[i].copy()
        for j in range(j0):
            m[:, j] = m[:, j0] + np.median([lm[:, j] - lm[:, j0] for lm in long_], axis=0)
        p["ms"] = np.maximum(m - m.max(axis=1, keepdims=True), -40.0).tolist()


def build_texture(fits: dict[str, list[dict]], by_id: dict[str, dict], max_protos: int = MAX_TEX_PROTOS):
    """Texture family from the training clips' fits: the `max_protos` most
    typical clips among those the model reproduces better than the class
    median (label outliers left out), the slow modulation pooled over the
    long clips, and the spreads between all the clips of the class.
    Returns (preset, clips of the prototypes)."""
    rows = [(cid, evs[0]) for cid, evs in fits.items() if evs]
    if not rows:
        raise ValueError("no fitted textures")
    feats = np.array([e["feat"] for _, e in rows])
    odd = outliers(feats)
    rows = [r for r, o in zip(rows, odd) if not o]
    feats = feats[~odd]
    dist = np.array([e["diag"]["dist"] for _, e in rows])
    insts = [json.loads(json.dumps(e["inst"])) for _, e in rows]
    pool_slow(insts, [float(e["diag"].get("dur", 0.0)) for _, e in rows])
    chosen = [int(i) for i in _medoid_order(feats) if dist[i] <= np.median(dist)][:max_protos]
    if not chosen:
        raise ValueError("no usable clip")
    preset = {"kind": "texture", "protos": [insts[i] for i in chosen], "var": texture_spreads(insts)}
    return preset, [by_id[rows[i][0]] for i in chosen]


def build(name: str, kind: str, classes, out_dir: str, jobs: int = 6, refs: str = REFS, cache: str = CACHE,
          limit: int = 0, max_protos: int = 4, ids=None) -> dict:
    """Fit a class and write `out_dir/<name>.py`. Returns a small report.
    `ids` is a curated list of clip ids to use instead of the class labels."""
    cl = [c for c in clips(classes, refs, ids=ids) if ids is not None or not held_out(c["id"])]
    if limit:
        if kind == "texture":  # the long clips first: only they show the slow modulation (gusts, swells)
            cl = sorted(cl, key=lambda c: ((c.get("duration") or 0) < 16.0, str(c["id"])))
        cl = cl[:limit]
    fits = fit_many(cl, kind, jobs, cache)
    by_id = {str(c["id"]): c for c in cl}
    if kind == "event":
        preset, used = build_event(fits, by_id, max_protos)
    else:
        preset, used = build_texture(fits, by_id, min(max_protos, MAX_TEX_PROTOS))
    prov = [pack.credit(name, c) for c in used]
    n_ev = sum(len(v) for v in fits.values())
    note = (f"Fitted from {n_ev} {'events' if kind == 'event' else 'clips'} of {sum(1 for v in fits.values() if v)} "
            f"open clips (FSD50K, classes {', '.join(classes)}); prototypes credited below.")
    path = pack.write(name, preset, prov, out_dir, note)
    return {"name": name, "path": path, "bytes": os.path.getsize(path), "clips": len(cl), "fitted": n_ev,
            "protos": [c["id"] for c in used]}
