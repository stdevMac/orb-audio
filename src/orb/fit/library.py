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
from . import SR, evstats, metrics, pack, segment, texture, variation
from .event import SNR_PROTO, SNR_STATS, fit_event, tail_check
from .texture import fit_texture

REFS = os.path.expanduser("~/orb-work/refs/fsd50k")
CACHE = os.path.expanduser(os.environ.get("ORB_FIT_CACHE", "~/orb-work/fitcore/cache"))

# family -> kind, manifest classes, the hand-written role it is compared with
FAMILIES: dict[str, dict] = {
    "glass_clink": {"kind": "event", "classes": ("glass_clink",), "role": "cutlery_clink"},
    "metal_hit": {"kind": "event", "classes": ("metal_hit",), "role": "metal_clang"},
    "wood_knock": {"kind": "event", "classes": ("knock", "wood_hit"), "role": "knock"},
    "ceramic_clink": {"kind": "event", "classes": ("ceramic_hit",), "role": "cup_set_down"},
    "coin_drop": {"kind": "event", "classes": ("coin_drop",), "role": "coin_drop"},
    "door_slam": {"kind": "event", "classes": ("slam",), "role": "door_slam"},
    "water_drip": {"kind": "event", "classes": ("drip",), "role": "water_drop"},
    "gravel_step": {"kind": "event", "classes": ("footsteps_gravel", "gravel"), "role": "footsteps_gravel",
                    "dense": True},
    "pouring_water": {"kind": "texture", "classes": ("pour",), "role": "pouring_water"},
    "rain": {"kind": "texture", "classes": ("rain",), "role": "texture:rain"},
    # (bedburst: the bed under the crackles set against the recordings after the fit, see
    # `texture.match_bed_burst`: the fitted fire's bed stood 6 dB too high, its bursts 7 dB short)
    "fire_crackle": {"kind": "texture", "classes": ("fire", "crackle"), "role": "fire_crackle", "bedburst": True},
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
    # (dense: a walk is one step after another, its events are taken all the same, see `clip_events`)
    "leaves_step": {"kind": "event", "classes": ("footsteps_leaves",), "role": "footsteps_leaves", "dense": True},
    "snow_step": {"kind": "event", "classes": ("footsteps_snow",), "role": "footsteps_snow", "dense": True},
}
MAX_TEX_PROTOS = 3
MOD_S = 12  # s of each of the two renders of a texture fit its modulation depth is measured on


def manifest(refs: str = REFS) -> list[dict]:
    with open(os.path.join(refs, "manifest.jsonl")) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def held_out(clip_id: str) -> bool:
    return hashlib.md5(str(clip_id).encode()).digest()[0] % 4 == 0


CURATED_FILE = os.path.join(os.path.dirname(__file__), "curated.json")


def curated(name: str) -> dict | None:
    """The curated reference list of a sound with too few held-out clips by
    its labels alone (phase 5: hail, sand, leaves, snow, ceramic, paper,
    gravel), from the store already downloaded, metadata only:
    {"fit": ids, "held": ids, "added": ids, "moved_to_held": ids}. The
    family's own clips keep their `held_out` split; the clips added (title
    and tags name the material and the action, read one by one) are all held
    out, never fitted; a family with under 3 held out (hail) moves its first
    fit clips in hash order over. None for a sound without a list. Opt-in
    (`fit_sound.py family --curated`, `eval_fit_real.py --curated`): without
    it nothing changes."""
    try:
        with open(CURATED_FILE) as fh:
            return json.load(fh).get(name)
    except (OSError, ValueError):
        return None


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


REF_CACHE = os.path.expanduser(os.environ.get("ORB_REFS_CACHE", "~/orb-work/refs/cache"))
_PURE: dict[str, object] = {}


def heard_as(classes, cache: str | None = None):
    """What the reference corpus's label check (`scripts/eval_refdist.py`:
    the AST judge on every clip of a reference class) says of `classes`:
    (ids kept, ids dropped). A dropped clip was heard as speech or music, or
    as nothing like its label. Classes the corpus index does not hold, and a
    machine without the corpus cache, give two empty sets (nothing is known)."""
    cache = cache or REF_CACHE
    if cache not in _PURE:
        try:
            with open(os.path.join(cache, "clips.json")) as fh:
                keys = [c["key"] for c in json.load(fh)["clips"]]
            with open(os.path.join(cache, "index.json")) as fh:
                kept = {n: {keys[i] for i in e["clips"]} for n, e in json.load(fh)["classes"].items()}
            _PURE[cache] = (set(keys), kept)
        except (OSError, KeyError, ValueError):
            _PURE[cache] = (set(), {})
    known, kept = _PURE[cache]  # type: ignore[misc]
    ok = set().union(*[kept.get(c, set()) for c in classes])
    have = [c for c in classes if c in kept]
    return ({k[4:] for k in ok if k.startswith("fsd:")},
            {k[4:] for k in known - ok if k.startswith("fsd:")} if have else set())


def typicality(classes, cache: str | None = None) -> dict[str, float]:
    """{clip id: how typical the clip is of its reference class}: the median
    over its items of `orb.eval.refdist.item_typicality` (class sigmas from
    the class median), over the class's own median (1 = a typical clip). The
    least of the values when a clip is in several of `classes`; {} without
    the corpus cache."""
    try:
        from ..eval import refdist

        store = refdist.get_store(cache or REF_CACHE)
    except (OSError, KeyError, ValueError, RuntimeError):
        return {}
    out: dict[str, float] = {}
    for name in classes:
        if not store.has(name):
            continue
        e = store.info(name)
        ref = store.ref(name)
        base = max(float(e.get("typ_floor") or 1.0), 1e-6)
        for c in e["clips"]:
            key = store.clips[c]["key"]
            X = store.items(e["kind"], [c])
            if key.startswith("fsd:") and len(X):
                v = float(np.nanmedian(refdist.item_typicality(ref, X, e["kind"]))) / base
                if np.isfinite(v):
                    out[key[4:]] = min(v, out.get(key[4:], np.inf))
    return out


def typical_enough(ids: list[str], typ: dict[str, float]) -> np.ndarray:
    """Which of `ids` may be a prototype by the reference distance: not in
    the least typical quarter of the clips it knows (unknown clips pass)."""
    v = np.array([typ.get(str(i), np.nan) for i in ids], dtype=float)
    if np.isfinite(v).sum() < 8:
        return np.ones(len(ids), dtype=bool)
    return ~(v > np.nanpercentile(v, 75.0))


def clips(classes, refs: str = REFS, man: list[dict] | None = None, ids=None, strict: bool = True) -> list[dict]:
    """The downloaded open clips of any of `classes`, by id. `strict` leaves
    out the clips whose labels also name another family (`label_clash`) and
    the ones the corpus's label check dropped from every one of `classes`
    (`heard_as`). `ids` is a curated list instead: exactly those clips (still
    open licences only), whatever their labels."""
    out = []
    ids = None if ids is None else {str(i) for i in ids}
    kept, dropped = heard_as(classes) if strict and ids is None and man is None else (set(), set())
    for c in man if man is not None else manifest(refs):
        if c["license"] not in pack.OPEN_LICENCES:
            continue
        if ids is not None:
            if str(c["id"]) not in ids:
                continue
        elif not (set(classes) & set(c.get("classes", ()))) or (strict and label_clash(c, classes)):
            continue
        elif str(c["id"]) in dropped and str(c["id"]) not in kept:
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


def clip_events(x: np.ndarray, sr: int = SR, max_events: int = 4, max_len: float = 3.0, min_len: float = 0.06,
                dense: bool = False):
    """(start, end) of the clip's `max_events` loudest events, in time order;
    [] when the clip is not a set of isolated events. `dense`: the events
    are taken from a clip `segment.kind` calls a texture too (a walk is one
    step after another: by that test, 19 of the 23 snow and 23 of the 28
    leaves training clips held no event, and the step families were fitted
    from 4 and 5 clips)."""
    if len(x) < min_len * sr or (not dense and segment.kind(x, sr) != "event"):
        return []
    ev = [se for se in segment.events(x, sr, max_len=max_len) if se[1] - se[0] >= min_len * sr]
    ev = sorted(ev, key=lambda se: -float(np.abs(x[se[0] : se[1]]).max()))[:max_events]
    return sorted(ev)


def fit_clip_events(path: str, sr: int = SR, max_events: int = 4, dense: bool = False) -> list[dict]:
    """Every event of a clip, fitted: [{start, end, inst, diag, feat}]. `diag`
    carries `dist`, the log-mel distance (dB) of the resynthesis, the low
    band (`metrics.low_db`) of the recording (`low_rec`) and of the fit
    (`low_fit`), and their event measures (`metrics.event_measures`: `ev_rec`,
    `ev_fit`)."""
    x = segment.subsonic(segment.load(path, sr), sr)  # (what no band can render must not hide the low modes)
    noise = segment.noise_floor(x, sr)
    floor = metrics.noise_logmel(x, sr)
    out = []
    for s, e in clip_events(x, sr, max_events, dense=dense):
        seg = x[s:e]
        try:
            inst, dg = fit_event(seg, sr, noise)
        except (ValueError, IndexError, np.linalg.LinAlgError):
            continue
        # (an instance with a `lead` places its main contact itself; without one the fit began there)
        y = resynth(inst, len(seg), sr, at=0 if inst.get("lead") else int(dg["offset"])) * dg["peak"]
        dg = {k: (float(v) if np.isscalar(v) else v) for k, v in dg.items()}
        dg["dist"] = metrics.logmel_distance(seg, y, sr, floor=floor)
        dg["low_rec"], dg["low_fit"] = metrics.low_db(seg, sr), metrics.low_db(y, sr)
        dg["ev_rec"], dg["ev_fit"] = metrics.event_measures(seg, sr), metrics.event_measures(y, sr)
        out.append({"start": int(s), "end": int(e), "inst": pack.pack(inst), "diag": pack.pack(dg),
                    "feat": [round(float(v), 4) for v in metrics.features(seg, sr)]})
    return out


def renv_kind(kind: str) -> tuple[int, float]:
    """(bands, hop in ms) of a fit kind "<event kind>+renv<bands>x<hop ms>"."""
    b, h = kind.split("+renv")[1].split("x")
    return int(b), float(h)


def fit_clip_renv(path: str, events: list[dict], bands: int = 80, hop: float = 0.008, sr: int = SR) -> list[dict]:
    """The event fits of a clip (`fit_clip_events`) each with its stored
    residual envelope (`event.fit_renv`, the clip's floor taken out), and
    `diag` measured again on the new resynthesis (`dist`, `low_fit`,
    `ev_fit`; `dist0` keeps the distance without the envelope)."""
    from .event import fit_renv

    x = segment.subsonic(segment.load(path, sr), sr)
    floor_b = segment.noise_floor(x, sr, bands)
    floor = metrics.noise_logmel(x, sr)
    out = []
    for ev in events:
        seg = x[int(ev["start"]) : int(ev["end"])]
        inst, dg = dict(ev["inst"]), dict(ev["diag"])
        at = 0 if inst.get("lead") else int(dg["offset"])
        inst["renv"] = fit_renv(seg, inst, float(dg["peak"]), at, sr, floor_b, bands, hop)
        y = resynth(inst, len(seg), sr, at=at) * dg["peak"]
        dg["dist0"] = dg.get("dist")
        dg["dist"] = metrics.logmel_distance(seg, y, sr, floor=floor)
        dg["low_fit"], dg["ev_fit"] = metrics.low_db(y, sr), metrics.event_measures(y, sr)
        out.append(dict(ev, inst=pack.pack(inst), diag=pack.pack(dg)))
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


def fit_clip_texture(path: str, sr: int = SR, layers=None) -> list[dict]:
    """The texture fit of one clip; `layers` fixes its layers (the family's)."""
    x = segment.load(path, sr)
    x = texture_span(x, sr)
    if x is None:
        return []
    try:
        preset, dg = fit_texture(x, sr, layers=layers, select=layers is None)
    except (ValueError, IndexError, np.linalg.LinAlgError):
        return []
    keep ={k: float(v) for k, v in dg.items() if np.isscalar(v) and not isinstance(v, (str, bool))}
    keep["dist"] = float(dg["dist"]["total"])  # how far the fit's own renders are from the clip's statistics
    keep["low_rec"] = metrics.low_db(x, sr)  # (the recording's low band: the prototype check)
    inst = pack.pack(preset)
    # ... and its 2-20 Hz modulation depth against that of the fit's renders (the same check)
    keep["mod_rec"] = metrics.mod_depth(x, sr)
    keep["mod_fit"] = np.median([metrics.mod_depth(core.render_texture(inst, MOD_S * sr, sr, np.random.default_rng(s),
                                                                       channels=1), sr) for s in (1, 2)], axis=0).tolist()
    keep["layers"] = list(dg.get("layers", ()))
    keep["picked"] = str(dg.get("picked", ""))
    # the held-out scores of the layer sets tried (first half fitted, second half scored)
    keep["select"] = {k: float(v) for k, v in (dg.get("select") or {}).items()}
    # ... and what the event layer is for (`evstats`), on the same unseen half: the renders of every
    # layer set tried and the recording itself (the family's keep rule for the events reads them)
    if dg.get("evm") and dg.get("evm_real"):
        keep["evm"] = dg["evm"]
        keep["evm_real"] = dg["evm_real"]
    dg = keep
    return [{"start": 0, "end": len(x), "inst": inst, "diag": pack.pack(dg),
             "feat": [round(float(v), 4) for v in metrics.texture_features(x, sr)]}]


def fit_clip(clip: dict, kind: str, cache: str = CACHE, redo: bool = False) -> list[dict]:
    """Cached per-clip fit. `kind` is "event", "texture", or "texture:" and
    the layers the fit must have ("texture:ev+sw"; "texture:" = noise only)."""
    path = os.path.join(cache, kind.replace(":", "_"), f"{clip['id']}.json")
    if os.path.exists(path) and not redo:
        with open(path) as fh:
            return json.load(fh)
    if "+renv" in kind:  # the event fits (their own cache) with a stored residual envelope
        base = kind.split("+renv")[0]
        bands, hop_ms = renv_kind(kind)
        out = fit_clip_renv(clip["path"], fit_clip(clip, base, cache), bands, hop_ms / 1000.0)
    elif kind in ("event", "event_dense"):  # (dense: the events of a walk too, see `clip_events`)
        out = fit_clip_events(clip["path"], dense=kind == "event_dense")
    elif ":" in kind:
        out = fit_clip_texture(clip["path"], layers=frozenset(k for k in kind.split(":")[1].split("+") if k))
    else:
        out = fit_clip_texture(clip["path"])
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


LOW_SLACK_DB = 1.0  # how far outside the family's inner half a prototype's low band may lie


def _low(e: dict, key: str) -> float:
    """A fit's low band (`metrics.low_db`): `key` of its diag ("low_rec" the
    recording, "low_fit" the fit), from its features when the cache predates it."""
    v = e["diag"].get(key, e["diag"].get("low_rec"))
    return float(v) if v is not None else metrics.low_db_feat(e["feat"])


def low_typical(v, ref) -> np.ndarray:
    """Which of the low-band levels `v` (dB re the whole) lie in the inner half
    of the family's recordings `ref` (25th to 75th percentile, LOW_SLACK_DB
    either side). The feature distance that orders the prototypes cannot make
    this check: the three bands under 130 Hz are 3 of its 40, floored at
    -50 dB, so a recording with 20 dB more boom or 20 dB less body than its
    family is still "typical" there, and the preset carries that boom or lack
    to every render (the 8-21 dB low-band errors of phase 3: preset and
    prototype recordings agreed, the training median did not)."""
    v, ref = np.asarray(v, dtype=float), np.asarray(ref, dtype=float)
    ref = ref[np.isfinite(ref)]
    if len(ref) < 8:
        return np.ones(len(v), dtype=bool)
    lo, hi = np.percentile(ref, [25.0, 75.0])
    return (v >= lo - LOW_SLACK_DB) & (v <= hi + LOW_SLACK_DB)


def _mod(e: dict, key: str) -> list[float]:
    v = e["diag"].get(key)
    return [float(a) for a in v] if v is not None else [np.nan] * len(metrics.MOD_BANDS)


def mod_reference(cl: list[dict], cache: str = CACHE, sr: int = SR) -> list[list[float]]:
    """The 2-20 Hz modulation depth (`metrics.mod_depth`) of every clip of `cl`
    that holds a steady span: its first MOD_S s, as long as each render of a
    fit it is compared with (cached per clip). The modulation gate of
    `build_texture` reads it: the depth of the training clips that were fitted
    (the longest 24, whole spans of up to 32 s) is not the family's (phase 4:
    their inner half reached 2.31 dB in the fan's 0.5-4 kHz band, that of all
    its clips 1.82, so a fan prototype fluttering at 2.2 passed)."""
    out = []
    for c in cl:
        path = os.path.join(cache, "modref", f"{c['id']}.json")
        if os.path.exists(path):
            with open(path) as fh:
                v = json.load(fh)
        else:
            x = texture_span(segment.load(c["path"], sr), sr)
            v = None if x is None else metrics.mod_depth(x[: MOD_S * sr], sr)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path + ".tmp", "w") as fh:
                json.dump(v, fh)
            os.replace(path + ".tmp", path)
        if v is not None:
            out.append([float(a) for a in v])
    return out


def mod_outside(v, ref) -> np.ndarray:
    """How far (dB, summed over `metrics.MOD_BANDS`) the 2-20 Hz modulation
    depth of each fit `v` (its renders') lies outside the inner half of the
    family's recordings `ref` (25th to 75th percentile per band); 0 inside, and
    for fits that carry no such measurement (made before it was kept)."""
    v, ref = np.asarray(v, dtype=float), np.asarray(ref, dtype=float)
    ok = np.isfinite(ref).all(axis=1)
    if ok.sum() < 8:
        return np.zeros(len(v))
    lo, hi = np.percentile(ref[ok], [25.0, 75.0], axis=0)
    out = np.maximum(lo - v, 0.0) + np.maximum(v - hi, 0.0)
    return np.where(np.isfinite(out), out, 0.0).sum(axis=1)


EV_KEEP = 25.0  # percent of the candidates: those whose event measures lie nearest the family's


def _ev(e: dict, key: str) -> list[float]:
    v = e["diag"].get(key)
    if v is None:
        return [np.nan] * len(metrics.EV_MEASURES)
    return [np.nan if a is None else float(a) for a in v]


def ev_outside(v, ref) -> np.ndarray:
    """How far the event measures (`metrics.event_measures`) of each fit `v`
    lie outside the inner half of the family's recordings `ref` (25th to 75th
    percentile per measure), in widths of that half (at least
    `metrics.EV_SCALE`), summed over the measures; 0 inside, and for what was
    not measured (fits made before it was kept, a measure with fewer than 8
    recordings). The phase 3 water drips rang (tonal ratio 0.6 in the draws,
    0.03 in the held-out recordings), the splashes were an octave too bright
    and the coins and metal hits had no second contact: the prototypes were
    the most typical in their band spectrum and the best fitted, and a clean
    ring is what fits best."""
    v, ref = np.asarray(v, dtype=float), np.asarray(ref, dtype=float)
    out = np.zeros(len(v))
    if v.ndim != 2 or ref.ndim != 2:
        return out
    for m in range(v.shape[1]):
        r = ref[:, m][np.isfinite(ref[:, m])]
        if len(r) < 8:
            continue
        lo, hi = np.percentile(r, [25.0, 75.0])
        w = max(float(hi - lo), metrics.EV_SCALE[m])
        d = (np.maximum(lo - v[:, m], 0.0) + np.maximum(v[:, m] - hi, 0.0)) / w
        out += np.where(np.isfinite(d), d, 0.0)
    return out


def build_event(fits: dict[str, list[dict]], by_id: dict[str, dict], max_protos: int = 4, typ: dict | None = None,
                share_band: tuple[float, float] | None = None):
    """Family preset from the training clips' fits. Prototypes: the most
    typical events (nearest the class median in feature space) among those
    the model reproduces better than the class median, one per clip.
    `share_band` (percentiles, e.g. (25, 75)): the prototypes' modal share
    must lie in that band of the class's instead of at or above its median,
    so that the family rings as much as the class does, not as much as its
    more ringing half (solids: the upper half made glass and ice over-tonal).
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
    if share_band is None:
        good = (dist <= np.median(dist)) & (share >= min(np.median(share), -3.0))
    else:
        lo, hi = np.percentile(share, share_band)
        good = (dist <= np.median(dist)) & (share >= lo) & (share <= hi)
    clean = snr >= SNR_PROTO
    if not (good & clean).any():  # no clean one: the cleanest quarter of what there is
        clean = snr >= np.percentile(snr, 75)
    good = good & clean if (good & clean).any() else clean
    near = good & typical_enough([cid for cid, _ in rows], typ or {})  # (the reference distance agrees it is one)
    good = near if near.any() else good
    # ... whose fit's low band lies where the family's recordings lie (the fit's: a fit that lost the
    # body of its hit carries the loss to every render, as a booming recording carries its boom)
    low = good & low_typical([_low(e, "low_fit") for _, e in rows], [_low(e, "low_rec") for _, e in rows])
    good = low if low.any() else good
    # ... and whose fit is heard as the family's recordings are: as tonal, as long, as many contacts,
    # as bright (the EV_KEEP share of the candidates nearest the family's inner half, at least
    # `max_protos` of them)
    ev = ev_outside([_ev(e, "ev_fit") for _, e in rows], [_ev(e, "ev_rec") for _, e in rows])
    wide = good.copy()
    if good.any() and ev[good].max() > 0.0:
        eg = np.sort(ev[good])
        good = good & (ev <= max(float(np.percentile(eg, EV_KEEP)), float(eg[min(max_protos, len(eg)) - 1])))
    chosen, seen = [], set()
    for pool in (good, wide):  # (the wider set only when no event of the nearest ends in silence)
        for i in _medoid_order(feats):
            cid = rows[i][0]
            # (a prototype ends in silence: under -90 dBFS ten seconds on, no stationary floor)
            if pool[i] and cid not in seen and tail_check(rows[i][1]["inst"], SR)["ok"]:
                seen.add(cid)
                chosen.append(i)
            if len(chosen) == max_protos:
                break
        if chosen:
            break
    if not chosen:
        raise ValueError("no fitted event ends in silence")
    groups: dict[str, list] = {}
    for cid, e in rows:
        if float(e["diag"].get("snr", 120.0)) >= SNR_STATS:
            groups.setdefault(cid, []).append((e["inst"], e["diag"]))
    if not groups:
        groups = {cid: [(e["inst"], e["diag"])] for cid, e in rows}
    preset = {"kind": "event", "protos": [json.loads(json.dumps(rows[i][1]["inst"])) for i in chosen],
              "var": variation.spreads(groups)}
    calibrate_level(preset)
    return preset, [by_id[rows[i][0]] for i in chosen]


PEAK_MAX = 0.8  # where the loudest of a prototype's calibration draws peaks (of full scale)


CAL_DRAWS = 400  # (a family without spreads: its renders differ by their noise alone)


def calibrate_level(preset: dict, draws: int = CAL_DRAWS, dur: float = 2.5, sr: int = SR) -> list[float]:
    """Store each prototype's `gain` (in place): the level at which its
    loudest draw (objects and hits with the family's full variation, both
    channels, as recorded effort) peaks at PEAK_MAX. A drawn hit peaks at its
    prototype's peak moved by its level draw alone (`core.drawn_peak`), and
    the level draw is held within two standard deviations, so the loudest draw
    is the prototype two standard deviations up, exactly (before phase 4 the
    loudest of 120, then 400, draws was taken: the next 2,000 found a glass
    draw at 3.3 times full scale, then a wood knock at 1.03). A family without
    spreads only draws new noise: the loudest of `draws` renders. Nothing is
    limited afterwards: the level is a stored number. Returns the peaks found
    before calibration."""
    n = int(dur * sr)
    var = preset.get("var") or {}
    up = 10.0 ** (2.0 * float(var.get("level", 0.0)) / 20.0)  # (the loudest level draw)
    found = []
    for i, pr in enumerate(preset["protos"]):
        pr.pop("gain", None)
        if var:
            pk = float(np.abs(core.render_event(preset, n, sr, np.random.default_rng(core.NOMINAL_SEED), proto=i,
                                                vary=0.0)).max()) * up
        else:
            pk = max(float(np.abs(core.render_event(preset, n, sr, np.random.default_rng(7000 + s), proto=i,
                                                    vary=0.0)).max()) for s in range(draws))
        found.append(pk)
        pr["gain"] = float(PEAK_MAX / pk) if pk > 0 else 1.0
    return found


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


def event_layer_test(diags: list[dict]) -> dict | None:
    """The keep test of a texture family's event layer, on the unseen half of
    every training clip where it could be fitted and tested: the best layer
    set with the events (by the fused score) against the best one without,
    compared by what the layer is for (`evstats`: onset density and its
    spread, crest and level tail per band, 2-50 Hz modulation, the events'
    share against the bed, the bed's level and steadiness), each measure on
    the scale of its spread over the class's recordings, and by the fused
    score. Returns the per-clip ratios (with over without) and per-measure
    distances, or None when the fits carry no such measurements (made before
    they were kept)."""
    rows = [d for d in diags if d.get("select") and d.get("evm") and d.get("evm_real")]
    if not rows:
        return None
    scale = evstats.spread_of([d["evm_real"] for d in rows])
    out = {"clips": len([d for d in diags if d.get("select")]), "ev": [], "total": [], "with": [], "without": []}
    for d in rows:
        s, m = d["select"], d["evm"]
        with_ = [k for k in s if "ev" in k.split("+") and k in m]
        without = [k for k in s if "ev" not in k.split("+") and k in m]
        if not with_ or not without:
            continue
        a, b = min(with_, key=s.get), min(without, key=s.get)
        da, db = evstats.distance(d["evm_real"], m[a], scale), evstats.distance(d["evm_real"], m[b], scale)
        out["ev"].append(da["total"] / max(db["total"], 1e-9))
        out["total"].append(s[a] / max(s[b], 1e-9))
        out["with"].append(da)
        out["without"].append(db)
    return out


def family_layers(diags: list[dict], margin: float = 0.05) -> frozenset:
    """Which layers (`ev`, `har`, `sw`) a texture family keeps, decided on
    held-out audio over the whole class (at least a third of the clips long
    enough to be split must be able to test a layer).

    The events stay when, in the median over those clips, the best layer set
    with them is closer to the recording than the best one without by the
    measures of what they are for (`event_layer_test`) and not worse by the
    fused score. The fused score is a distance between averaged band
    envelopes: a crackle of a millisecond 20 dB over its bed moves it by
    hundredths of a dB, so on it alone a texture with crackles and one without
    score alike (and the bed under a crackle layer, which must leave room for
    it, scores worse). Fits made before the event measures were kept are
    decided like the other layers.

    The harmonic and the swell stay when the best layer set with them scores
    better on the unseen half than the best one without, by `margin` in the
    median. With no clip long enough, the layers most of the fits ended with."""
    sel = [d["select"] for d in diags if d.get("select")]
    if not sel:
        votes: dict[frozenset, int] = {}
        for d in diags:
            k = frozenset(d.get("layers", ()))
            votes[k] = votes.get(k, 0) + 1
        return max(votes, key=lambda k: (votes[k], -len(k)))
    out = set()
    evt = event_layer_test(diags)
    for layer in ("ev", "har", "sw"):
        if layer == "ev" and evt is not None:
            if (3 * len(evt["ev"]) >= len(sel) and float(np.median(evt["ev"])) < 1.0
                    and float(np.median(evt["total"])) <= 1.0):
                out.add(layer)
            continue
        ratios = []
        for s in sel:
            with_ = [v for k, v in s.items() if layer in k.split("+")]
            without = [v for k, v in s.items() if layer not in k.split("+")]
            if with_ and without:
                ratios.append(min(with_) / max(min(without), 1e-9))
        if 3 * len(ratios) >= len(sel) and float(np.median(ratios)) < 1.0 - margin:
            out.add(layer)
    return frozenset(out)


MIN_TEX_PROTOS = 2  # a texture family with fewer prototypes inside the modulation gate widens its score check


def build_texture(fits: dict[str, list[dict]], by_id: dict[str, dict], max_protos: int = MAX_TEX_PROTOS,
                  typ: dict | None = None, want: frozenset | None = None, mod_ref=None):
    """Texture family from the training clips' fits: the `max_protos` most
    typical clips among those the model reproduces better than the class
    median (label outliers left out), the slow modulation pooled over the
    long clips, and the spreads between all the clips of the class.
    `mod_ref`: the modulation depths of the family's recordings
    (`mod_reference`; default, those of the fitted clips).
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
    want = want if want is not None else family_layers([e["diag"] for _, e in rows])
    have = [frozenset(e["diag"].get("layers", ())) for _, e in rows]
    # the clips fitted with the layers the family keeps (failing that, the nearest set there is)
    gap = np.array([len(h ^ want) for h in have])
    fit_ = gap == gap.min()
    # ... that the model reproduces better than the class median, by the score on the half of the
    # clip the fit did not see (the criterion of the proof); a clip too short to be split has only
    # its own fit's distance, which is compared among the clips like it
    sel = np.array([e["diag"].get("select", {}).get(e["diag"].get("picked", ""), np.nan) for _, e in rows], dtype=float)
    good = np.zeros(len(rows), dtype=bool)
    for grp, val in ((np.isfinite(sel), sel), (~np.isfinite(sel), dist)):
        g = grp & fit_
        if g.any():
            good |= g & (val <= np.median(val[g]))
    near_ = typical_enough([cid for cid, _ in rows], typ or {})  # (the reference distance agrees it is one)
    near = good & near_
    good = near if near.any() else good
    low = [_low(e, "low_rec") for _, e in rows]  # (and whose low band is the family's: `low_typical`)
    low_ = low_typical(low, low)
    lowok = good & low_
    good = lowok if lowok.any() else good
    # ... and whose renders wobble as much as the family's recordings do, from 2 to 20 Hz in each band
    # (a fan whose flutter is twice its family's, a drill steadier than any real one): inside the
    # recordings' inner half; with fewer than MIN_TEX_PROTOS of those, the inside ones of the clips
    # fitted with the family's layers that fail only the score check join them (after them), and
    # with none inside at all, the nearest there are
    ref = mod_ref if mod_ref is not None and len(mod_ref) >= 8 else [_mod(e, "mod_rec") for _, e in rows]
    out = mod_outside([_mod(e, "mod_fit") for _, e in rows], ref)
    inside = out <= 1e-9
    order = [int(i) for i in _medoid_order(feats)]
    chosen = [i for i in order if good[i] and inside[i]]
    if len(chosen) < MIN_TEX_PROTOS:
        wider = fit_.copy()
        for m in (near_, low_):  # (the typicality and low-band checks still hold where they leave any)
            if (wider & m & inside).any():
                wider &= m
        chosen += [i for i in order if wider[i] and inside[i] and i not in chosen]
    if not chosen and good.any():
        chosen = [i for i in order if good[i] and out[i] <= out[good].min() + 1e-9]
    chosen = chosen[:max_protos]
    if not chosen:
        raise ValueError("no usable clip")
    preset = {"kind": "texture", "protos": [insts[i] for i in chosen], "var": texture_spreads(insts)}
    return preset, [by_id[rows[i][0]] for i in chosen]


def build(name: str, kind: str, classes, out_dir: str, jobs: int = 6, refs: str = REFS, cache: str = CACHE,
          limit: int = 0, max_protos: int = 4, ids=None, renv: str = "", dense: bool = False) -> dict:
    """Fit a class and write `out_dir/<name>.py`. Returns a small report.
    `ids` is a curated list of clip ids to use instead of the class labels;
    `renv` ("80x8": bands x hop ms) gives an event family stored residual
    envelopes (`fit_clip_renv`)."""
    cl = [c for c in clips(classes, refs, ids=ids) if ids is not None or not held_out(c["id"])]
    if limit:
        if kind == "texture":  # the long clips first: only they show the slow modulation (gusts, swells)
            cl = sorted(cl, key=lambda c: ((c.get("duration") or 0) < 16.0, str(c["id"])))
        cl = cl[:limit]
    fkind = kind
    if kind == "event":
        fkind = "event_dense" if dense else "event"
        fkind += f"+renv{renv}" if renv else ""
    fits = fit_many(cl, fkind, jobs, cache)
    if kind == "texture":
        # the family's layers are decided over the class; a clip whose own fit ended with other
        # layers is fitted again with the family's (or the prototypes would come only from the
        # clips that happened to agree, and a family whose events win on unseen audio ship without)
        want = family_layers([v[0]["diag"] for v in fits.values() if v])
        again = [c for c in cl if fits.get(str(c["id"])) and
                 frozenset(fits[str(c["id"])][0]["diag"].get("layers", ())) != want]
        key = "+".join(["noise"] + sorted(want))
        for cid, new in fit_many(again, "texture:" + "+".join(sorted(want)), jobs, cache).items():
            if not new:
                continue
            old = fits[cid][0]["diag"]  # (its scores on unseen audio were measured by the first fit)
            new[0]["diag"]["select"] = old.get("select", {})
            new[0]["diag"]["picked"] = key if key in old.get("select", {}) else ""
            for k in ("evm", "evm_real"):
                if k in old:
                    new[0]["diag"][k] = old[k]
            fits[cid] = new
    typ = typicality(classes) if ids is None else {}
    by_id = {str(c["id"]): c for c in cl}
    if kind == "event":
        preset, used = build_event(fits, by_id, max_protos, typ)
    else:
        train = [c for c in clips(classes, refs) if not held_out(c["id"])] if ids is None else cl
        preset, used = build_texture(fits, by_id, min(max_protos, MAX_TEX_PROTOS), typ, want, mod_reference(train, cache))
    bb = []
    if kind == "texture" and FAMILIES.get(name, {}).get("bedburst"):
        # the bed under the bursts, per prototype against its own recording (`texture.match_bed_burst`)
        for i, c in enumerate(used):
            span = texture_span(segment.load(c["path"], SR), SR)
            if span is None:
                continue
            preset["protos"][i], r = texture.match_bed_burst(preset["protos"][i], span, SR)
            bb.append({"id": str(c["id"]), **r})
    prov = [pack.credit(name, c) for c in used]
    n_ev = sum(len(v) for v in fits.values())
    note = (f"Fitted from {n_ev} {'events' if kind == 'event' else 'clips'} of {sum(1 for v in fits.values() if v)} "
            f"open clips (FSD50K, classes {', '.join(classes)}); prototypes credited below.")
    path = pack.write(name, preset, prov, out_dir, note)
    return {"name": name, "path": path, "bytes": os.path.getsize(path), "clips": len(cl), "fitted": n_ev,
            "protos": [c["id"] for c in used], **({"bedburst": bb} if bb else {})}
