#!/usr/bin/env python
"""Proof for the solids engine (action x material x object).

    python scripts/eval_actions.py --jobs 6 --out ~/orb-work/solids/eval_actions.json
    python scripts/eval_actions.py --no-judges          # skip AST / CLAP
    python scripts/eval_actions.py --listen ~/orb-work/listen/solids   # synthetic audio only

1. Cells with recordings: the engine's cell, the hand-written role nearest
   to it and other real recordings of the same cell, each against a
   recording the engine's numbers never saw. Action cells are scored by
   leave-one-source-out cross-validation (`cv`): for every fold the engine
   runs on the calibration and the schedule statistics fitted without that
   source (`_calib.py` keeps one per fold) and is scored on the source left
   out; the real-against-real unit is a recording of another source. A cell
   with one source, or without folds, is scored in-sample (`in`). Single
   contacts are scored on the md5 held-out clips (`out`). Single contacts:
   paired log-mel (dB), band decay (octaves), rise (ms), modulation spectrum
   (dB), feature distance. Whole actions: long-term mel spectrum (dB),
   modulation spectrum, features, plus the contact schedule statistics the
   fit measures (bounce interval ratio, fragment count, collision rate, ...)
   as |engine - real| per fold in spreads of all the cell's recordings: the
   mean over the folds is the target (z <= 2), the worst fold is printed.
   Target per cell: engine better than the role and within 1.25x of
   real-against-real on the spectral and the feature distance.
   A cell recorded by fewer than three sources is `thin`: its checks run,
   its failures are listed apart (what it needs is recordings).
   `refdist` (diagnostic, no target): the fused distance of the engine's,
   the role's and the cell's own recordings to the reference class.
2. Physics, every cell: level and brightness rise with effort; frequencies
   fall with size; decay order across materials follows the decay measured
   on the recordings; rendered bounce trains keep the fitted restitution;
   brightness rises with sliding / rolling speed; CLAP / AST agreement and
   cell identifiability (optional).
3. Variation: successive hits on one engine object against successive real
   hits of one recording: waveform correlation and feature spread.
4. Hygiene: DC, clicks, peaks, a silent tail (below -90 dBFS), render cost.

Prints the grid and `targets: OK` or every failure.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np  # noqa: E402

import eval_fit as ef  # noqa: E402
from orb.fit import SR, library, metrics, segment  # noqa: E402
from orb.fit import solids as fs  # noqa: E402
from orb.fit import solids_cells as cells  # noqa: E402
from orb.render.engines import solids as eng  # noqa: E402
from orb.render.fits import solids as lib  # noqa: E402

# the hand-written role nearest to a cell (what the engine would replace)
HIT_ROLE = {"wood_door": "knock", "wood_table": "knock", "wood_plank": "chopping", "wood_box": "cabinet_close",
            "metal_sheet": "metal_clang", "metal_bar": "metal_clang", "metal_small": "cutlery_clink",
            "metal_pan": "metal_clang", "metal_can": "metal_clang", "glass_bottle": "cutlery_clink",
            "glass_cup": "cutlery_clink", "glass_pane": "impact", "ceramic_cup": "cup_set_down",
            "ceramic_plate": "cup_set_down", "ceramic_tile": "cup_set_down", "stone": "rock_fall",
            "plastic_hard": "light_switch", "coin": "coin_drop", "keys": "coins_jingle"}
ACT_ROLE = {"drop_coin": "coin_drop", "drop_cutlery": "cutlery_clink", "drop_plank": "landing", "drop_bottle": "cup_set_down",
            "drop_marble": "bouncing_ball", "spin_coin": "coin_drop", "roll_bottle": "skateboard_roll",
            "roll_wheel": "skateboard_roll", "scrape_wood": "chair_scrape", "scrape_metal": "chair_scrape",
            "scrape_glass": "chair_scrape", "scrape_stone": "chair_scrape", "rattle_keys": "coins_jingle",
            "rattle_coins": "coins_jingle", "rattle_pills": "coins_jingle", "rattle_can": "coins_jingle",
            "break_glass": "glass_break", "break_bottle": "glass_break", "break_ceramic": "glass_break",
            "break_wood": "branch_snap", "break_ice": "glass_break", "crush_can": "can_opening",
            "crush_bottle": "plastic_bag_rustle", "creak_wood": "wood_creak", "squeak_rub": "door_open_creak",
            "knock_door": "knock"}
TIMING = {"bounce": ("d0", "ratio", "n"), "rattle": ("rate", "cv"), "break": ("n", "tau"), "cont": ("centroid", "depth"),
          "spin": ("centroid", "db_s"), "creak": ("f0", "voiced")}
EXPECTED = ("metal", "glass", "ceramic", "wood", "plastic", "cardboard")  # the brief's decay order, longest first


def _med(rows: list[dict]) -> dict:
    return {k: float(np.median([r[k] for r in rows])) for k in rows[0]} if rows else {}


def _natural(name: str, cap: float = 3.0) -> int:
    a = eng.PRESETS[name]["action"]
    return int(min(eng._LEN.get(eng._SAME.get(a, a), 2.0), cap) * SR)


def _r(name, n, seed, obj=None, **kw):
    return eng.render(name, n, SR, np.random.default_rng(seed), crng=np.random.default_rng(7 if obj is None else obj),
                      channels=1, **kw)


def centroid(y: np.ndarray) -> float:
    S = np.abs(np.fft.rfft(y)) ** 2
    return float(np.sum(np.fft.rfftfreq(len(y), 1.0 / SR) * S) / max(np.sum(S), 1e-30))


def t30(y: np.ndarray) -> float:
    """Seconds from the peak until the 5 ms envelope is 30 dB down for good."""
    w = int(0.005 * SR)
    e = np.sqrt(np.convolve(y**2, np.ones(w) / w, mode="same"))
    k = int(np.argmax(e))
    on = np.nonzero(e[k:] > e[k] * 10 ** (-1.5))[0]
    return float(on[-1] / SR) if len(on) else 0.0


def _events(x: np.ndarray) -> list:
    return segment.events(x, SR)


def _loudest(path: str, long: float = 1.2):
    x = segment.load(path, SR)
    ev = _events(x)
    if not ev:
        return None
    s, e = max(ev, key=lambda se: float(np.abs(x[se[0] : se[1]]).max()))
    y = x[s : min(e, s + int(long * SR))]
    return y if len(y) > 0.03 * SR else None


# -- 1. cells with recordings ------------------------------------------------------


def _verdict(res: dict) -> None:
    """Composite: every distance in units of real-against-real (of the mean of the two candidates
    where the cell has no second recording), averaged. Engine below the role, and within 1.25."""
    e, r, x = res["engine"], res["role"], res["real"]
    if not e:
        res.update(beats_role=False, near_real=False, score={})
        return
    unit = {k: max(x[k] if x else 0.5 * (e[k] + r[k]), 1e-6) for k in e}
    ks = [k for k in e if np.isfinite(e[k]) and np.isfinite(r.get(k, np.nan)) and np.isfinite(unit[k])]
    sc = {"engine": float(np.mean([e[k] / unit[k] for k in ks])), "role": float(np.mean([r[k] / unit[k] for k in ks]))}
    res["score"] = sc
    res["beats_role"] = sc["engine"] < sc["role"]
    res["near_real"] = (sc["engine"] <= 1.25) if x else None


def hit_cell(cell: str) -> tuple[str, dict]:
    man = library.manifest()
    train, held, _ = fs.split(cell, man)
    sources = len(fs.by_source(cells.cell_clips(cell, man=man)))
    thin = sources < fs.MIN_SOURCES
    refs = [y for y in (_loudest(c["path"]) for c in (held or train)[:10]) if y is not None]
    role = HIT_ROLE.get(cell, "impact")
    rows: dict = {"engine": [], "role": [], "real": []}
    for i, ref in enumerate(refs):
        n, fref = len(ref), metrics.features(ref, SR)
        for sd in range(3):
            rows["engine"].append(ef.event_scores(ref, fs.match(ref, fs.engine_audio(f"hit_{cell}", n, 10 * i + sd)), fref))
        for sd in range(2):
            rows["role"].append(ef.event_scores(ref, fs.match(ref, ef.role_event(role, n, sd)), fref))
        for j in [j for j in range(len(refs)) if j != i][:3]:
            rows["real"].append(ef.event_scores(ref, fs.match(ref, refs[j]), fref))
    res = {"kind": "hit", "n": len(refs), "insample": not held, "thin": thin, "sources": sources, "folds": 0,
           **{k: _med(v) for k, v in rows.items()}, "role_name": role}
    _verdict(res)
    return f"hit_{cell}", res


def _fold_params(v: dict) -> dict:
    return {k: x for k, x in v.items() if k not in ("fold", "out", "cost", "evals")}


def act_cell(name: str) -> tuple[str, dict]:
    """One action cell, leave-one-source-out: per fold the engine runs on what was fitted without the
    fold's sources (calibration and pooled schedule statistics) and is scored on them."""
    action = "knock" if name == "knock_door" else cells.ACTIONS[name][0]
    clips = fs.action_clips(name, library.manifest())
    sources = len(fs.by_source(clips))
    preset, role = fs.CAL_PRESET.get(name, name), ACT_ROLE.get(name, "impact")
    stat = fs.STATS[fs.STAT[action]]
    cal0, act0 = lib.CALIB.get(name), lib.ACTIONS.get(name)
    cvp = {int(v["fold"]): v for v in (cal0 or {}).get("cv", [])} if fs.action_rows(name) else {}
    fl = fs.folds(clips)
    parts = [(i, f, fs.spread(f, 6)) for i, f in enumerate(fl) if i in cvp]
    crossed = bool(parts)
    if not crossed:
        parts = [(-1, [], fs.spread(clips, 8))]
    rows: dict = {"engine": [], "role": [], "real": []}
    st: dict = {}

    def score(ref, y):
        y = fs.match(ref, y)
        return {**fs.whole_scores(ref, y), "logmel": metrics.logmel_distance(ref, y, SR)}

    def stats(y):
        try:
            return stat(y, SR)
        except Exception:
            return {}

    flat = []  # (fold, recording)
    for i, _, use in parts:
        for c in use:
            r = fs.trim(segment.load(c["path"], SR))
            if len(r) > 0.15 * SR:
                flat.append((i, r))
    try:
        for g, (i, ref) in enumerate(flat):
            if crossed:
                gone = {str(c["id"]) for c in fl[i]}
                lib.CALIB[name] = _fold_params(cvp[i])
                lib.ACTIONS[name] = fs.pooled_actions(name, [c for c in clips if str(c["id"]) not in gone], act0)
            row = st.setdefault(i, {"engine": [], "real": []})
            row["real"].append(stats(ref))
            for sd in range(2):
                y = fs.engine_audio(preset, len(ref), 10 * g + sd, action)
                rows["engine"].append(score(ref, y))
                row["engine"].append(stats(y))
            rows["role"].append(score(ref, ef.role_audio(role, len(ref), g)))
            # real against real: a recording of another source (of another fold)
            cand = [h for h, (j, _) in enumerate(flat) if (j != i if crossed else h != g)]
            for q in range(min(3, len(cand))):
                rows["real"].append(score(ref, flat[cand[(g + q) % len(cand)]][1]))
    finally:
        if cal0 is not None:
            lib.CALIB[name] = cal0
        if act0 is not None:
            lib.ACTIONS[name] = act0

    def col(rs, k):
        return np.array([s[k] for s in rs if np.isfinite(s.get(k, np.nan))], dtype=float)

    timing = {}
    for k in TIMING[fs.STAT[action]]:
        a = col([s for v in st.values() for s in v["real"]], k)
        b = col([s for v in st.values() for s in v["engine"]], k)
        if not len(a) or not len(b):
            continue
        sd = max(float(np.median(np.abs(a - np.median(a))) * 1.4826), 0.1 * abs(float(np.median(a))), 1e-9)
        zs = [float(abs(np.median(col(v["engine"], k)) - np.median(col(v["real"], k))) / sd) for v in st.values()
              if len(col(v["engine"], k)) and len(col(v["real"], k))]
        if zs:
            timing[k] = {"real": float(np.median(a)), "engine": float(np.median(b)), "z": float(np.mean(zs)),
                         "z_worst": float(np.max(zs)), "folds": len(zs)}
    res = {"kind": action, "n": len(flat), "insample": not crossed, "thin": sources < fs.MIN_SOURCES, "sources": sources,
           "folds": len(parts) if crossed else 0, "preset": preset, "fit": name, "timing": timing,
           **{k: _med(v) for k, v in rows.items()}, "role_name": role}
    _verdict(res)
    return preset if name != "knock_door" else "knock_door", res


# -- refdist (diagnostic) ----------------------------------------------------------

REF_ACTION = {"knock": "solid_knock", "tap": "solid_tap", "rattle": "solid_rattle", "squeak": "solid_squeak",
              "shatter": "solid_glass_shatter", "crack": "solid_crack", "snap": "solid_crack", "crush": "solid_crushing"}


def refcol(res: dict) -> dict:
    """`refdist.distance(...)["fused"]` per cell with recordings: six engine renders, six renders of the
    nearest role and up to six of the cell's own recordings, each set against the reference class of the
    cell's material and action (1 = like a held-out handful of that class's recordings). No target."""
    try:
        import eval_refdist as er
        from orb.eval import refdist

        store = refdist.get_store()
    except Exception as e:  # the cache is another package's: built with another layout, or not there
        return {"unavailable": f"{type(e).__name__}: {e}"}
    man = library.manifest()
    sets, own = [], []
    for name, r in res.items():
        p = eng.PRESETS[name]
        base = eng._SAME.get(p["action"], p["action"])
        fam = None
        for cand in (f"{p['material']}_{p['action']}", f"{p['material']}_{base}", REF_ACTION.get(p["action"]),
                     "solid_glass_shatter" if base == "break" and p["material"] == "glass" else None, r["role_name"]):
            try:
                if cand and refdist.resolve_family(cand, store)[0]:
                    fam = cand
                    break
            except KeyError:
                continue
        if fam is None:
            continue
        n = _natural(name, 4.0)
        hit = r["kind"] == "hit"
        e = [_r(name, n, sd, obj=20 + sd) for sd in range(6)]
        ro = [(ef.role_event if hit else ef.role_audio)(r["role_name"], n, sd) for sd in range(6)]
        cl = cells.cell_clips(name[4:], man=man) if hit else fs.action_clips(r.get("fit", name), man)
        re_ = [x if hit else fs.trim(x) for x in (segment.load(c["path"], SR) for c in fs.spread(cl, 6))]
        for tag, xs in (("engine", e), ("role", ro), ("real", [x for x in re_ if len(x) > 0.05 * SR])):
            if xs:
                sets.append(xs)
                own.append((name, fam, tag))
    # the pool is done: the embedding model may use its threads (ORB_EMBED_THREADS on a box with a smaller budget)
    os.environ["OMP_NUM_THREADS"] = os.environ.get("ORB_EMBED_THREADS", "6")
    try:
        E = er.clap_embed([refdist.clip_for_embedding(x, SR) for xs in sets for x in xs])
    except Exception as e:
        return {"unavailable": f"CLAP: {type(e).__name__}: {e}"}
    out: dict = {}
    at = 0
    for xs, (name, fam, tag) in zip(sets, own):
        try:
            d = refdist.distance(xs, fam, SR, store=store, embeddings={"clap": E[at : at + len(xs)]})
        except Exception as e:
            d = {"match": "none", "why": f"{type(e).__name__}: {e}"}
        at += len(xs)
        row = out.setdefault(name, {"family": fam, "ref": d.get("ref"), "match": d.get("match")})
        row[tag] = d.get("fused")
        row[tag + "_signal"] = (d.get("combined") or {}).get("score")
    return out


# -- 3. variation ------------------------------------------------------------------


def _pair(a: np.ndarray, b: np.ndarray) -> float:
    """Peak normalised cross-correlation of two onsets-aligned hits (first 100 ms, lags within 1 ms)."""
    n = min(len(a), len(b), int(0.1 * SR))
    a, b = a[:n], b[:n]
    d = np.sqrt(np.sum(a**2) * np.sum(b**2)) + 1e-30
    return float(max(abs(np.sum(a[max(0, -k) : n - max(0, k)] * b[max(0, k) : n - max(0, -k)])) for k in range(-48, 49)) / d)


def _succ(hits: list[np.ndarray]) -> tuple[list, list]:
    f = [metrics.features(h, SR) for h in hits]
    return ([_pair(hits[i], hits[i + 1]) for i in range(len(hits) - 1)],
            [metrics.feature_distance(f[i], f[i + 1]) for i in range(len(hits) - 1)])


def var_cell(cell: str) -> tuple[str, dict]:
    n = int(0.25 * SR)
    out: dict = {"real": ([], []), "engine": ([], []), "role": ([], [])}
    clips = 0
    for c in cells.cell_clips(cell, man=library.manifest())[:40]:
        x = segment.load(c["path"], SR)
        ev = [x[s : min(e, s + n)] for s, e in _events(x)]
        pk = max((float(np.abs(h).max()) for h in ev), default=0.0)
        ev = [h for h in ev if len(h) > 0.05 * SR and np.abs(h).max() > 0.1 * pk][:6]
        if len(ev) >= 3:
            clips += 1
            c_, f_ = _succ(ev)
            out["real"][0].extend(c_), out["real"][1].extend(f_)
    for ob in range(3):
        c_, f_ = _succ([_r(f"hit_{cell}", n, sd, obj=50 + ob) for sd in range(6)])
        out["engine"][0].extend(c_), out["engine"][1].extend(f_)
    role = HIT_ROLE.get(cell, "impact")
    c_, f_ = _succ([ef.role_event(role, n, sd) for sd in range(6)])
    out["role"][0].extend(c_), out["role"][1].extend(f_)
    res = {"clips": clips, "role": role}
    for k, (c_, f_) in out.items():
        res[k] = {"corr": float(np.median(c_)) if c_ else float("nan"), "feat": float(np.median(f_)) if f_ else float("nan")}
    return cell, res


# -- 2. physics --------------------------------------------------------------------


def physics() -> tuple[dict, list[str]]:
    fails: list[str] = []
    out: dict = {"effort": {}, "size": {}, "speed": {}, "bounce": {}}
    for name, p in eng.PRESETS.items():
        n = _natural(name, 2.0)
        base = eng._SAME.get(p["action"], p["action"])
        ys = [_r(name, n, 1, effort=e, vary=0.0) for e in (0.5, 1.0, 2.0)]
        lv, cen = [20 * np.log10(fs._rms(y) + 1e-12) for y in ys], [centroid(y) for y in ys]
        out["effort"][name] = {"level_db": lv, "centroid": cen}
        if not (lv[0] < lv[1] < lv[2]):
            fails.append(f"effort->level not monotonic: {name} {np.round(lv, 1).tolist()}")
        if cen[2] <= cen[0]:
            fails.append(f"effort->brightness does not rise: {name} {np.round(cen).tolist()}")
        if base in ("hit", "drop"):
            kw = {"count": 4} if base == "drop" else {}  # a fixed schedule: no chatter drawn
            c = [centroid(_r(name, n, 1, size=s, vary=0.0, **kw)) for s in (0.6, 1.0, 1.6)]
            out["size"][name] = c
            if not (c[0] > c[1] > c[2]):
                fails.append(f"size->pitch not monotonic: {name} {np.round(c).tolist()}")
        if base in ("scrape", "roll", "creak"):
            c = [centroid(_r(name, n, 1, speed=s, vary=0.0, load=1.0)) for s in (0.5, 1.0, 2.0)]  # load 1: no stick-slip
            out["speed"][name] = c
            if not (c[0] < c[1] < c[2]):
                fails.append(f"speed->centroid not monotonic: {name} {np.round(c).tolist()}")
        if base == "drop" and "ratio" in lib.ACTIONS.get(p.get("fit") or "", {}):
            want = float(np.clip(lib.ACTIONS[p["fit"]]["ratio"], 0.2, 0.95))
            got = [fs.stats_bounce(_r(name, int(2.5 * SR), sd, count=6, vary=0.0), SR).get("ratio", np.nan) for sd in range(4)]
            got = float(np.nanmedian(got)) if np.isfinite(got).any() else float("nan")
            out["bounce"][name] = {"fitted": want, "rendered": got}
            if not abs(got - want) < 0.15:
                fails.append(f"bounce ratio: {name} fitted {want:.2f} rendered {got:.2f}")
    # decay order across objects and materials: each fitted object against its own recordings
    man = library.manifest()
    dec: dict = {}
    for cell, meta in lib.OBJECTS.items():
        real = [t30(y) for y in (_loudest(c["path"], 2.0) for c in fs.split(cell, man)[0][:16]) if y is not None]
        if len(real) < 5:
            continue
        e = [t30(_r(f"hit_{cell}", 2 * SR, s, obj=90 + s)) for s in range(16)]
        dec[cell] = {"material": meta["material"], "engine": float(np.median(e)), "real": float(np.median(real)), "n": len(real)}
    ra = np.argsort(np.argsort([v["engine"] for v in dec.values()]))
    rb = np.argsort(np.argsort([v["real"] for v in dec.values()]))
    rho = float(np.corrcoef(ra, rb)[0, 1]) if len(dec) > 2 else float("nan")
    mat = {m: {k: float(np.median([v[k] for v in dec.values() if v["material"] == m])) for k in ("engine", "real")}
           for m in dict.fromkeys(v["material"] for v in dec.values())}
    exp = [m for m in EXPECTED if m in mat]
    pairs = [(a, b) for i, a in enumerate(exp) for b in exp[i + 1 :]]
    out["decay"] = {"cells": dec, "materials": mat, "spearman_vs_real": rho,
                    "expected_pairs_engine": sum(mat[a]["engine"] > mat[b]["engine"] for a, b in pairs),
                    "expected_pairs_real": sum(mat[a]["real"] > mat[b]["real"] for a, b in pairs), "pairs": len(pairs)}
    if not rho >= 0.7:
        fails.append(f"decay order across objects: Spearman engine vs recordings {rho:.2f} < 0.7")
    mo = [m for m in mat]
    if sorted(mo, key=lambda m: -mat[m]["engine"]) != sorted(mo, key=lambda m: -mat[m]["real"]):
        fails.append("decay order across materials: engine " + " > ".join(sorted(mo, key=lambda m: -mat[m]["engine"]))
                     + "; recordings " + " > ".join(sorted(mo, key=lambda m: -mat[m]["real"])))
    return out, fails


# -- judges ------------------------------------------------------------------------

VERB = {"hit": "hitting a {o}", "tap": "tapping on a {o}", "knock": "knocking on a {o}", "drop": "a {o} dropped on the floor",
        "spin": "a {o} spinning on a table", "scrape": "scraping a {o}", "slide": "a {o} sliding open",
        "drag": "dragging a {o} across the floor", "roll": "a {o} rolling", "rattle": "rattling a {o}",
        "break": "a {o} breaking", "shatter": "a {o} shattering", "crack": "a {o} cracking", "snap": "a {o} snapping",
        "crush": "crushing a {o}", "creak": "a creaking {o}", "squeak": "a squeaking {o}"}
BAD_AST = ("Static", "White noise", "Pink noise", "Silence", "Speech", "Music", "Hum", "Sine wave", "Noise")


def prompt(name: str) -> str:
    p = eng.PRESETS[name]
    m, o = p["material"].replace("_", " "), p.get("obj") or ""
    o = {"small": "object", "block": "object", "hard": "object", "cube": "cube"}.get(o, o)
    thing = o if o in ("coin", "keys", "cutlery", "dice", "marble", "pebble") else f"{m} {o}".strip()
    return VERB[p["action"]].format(o=thing)


def judges(real: bool = True) -> tuple[dict, list[str]]:
    import torch
    from scipy.signal import resample_poly
    from transformers import ASTForAudioClassification, AutoFeatureExtractor

    import eval_quality as eq

    names = sorted(eng.PRESETS)
    audio, own = [], []
    for nm in names:
        for sd in range(3):
            y = _r(nm, _natural(nm, 4.0), sd, obj=20 + sd)
            audio.append((y / max(np.abs(y).max(), 1e-9) * 0.5).astype("float32"))
            own.append(nm)
    cm, cp = eq._load_clap()

    def nrm(a):
        a = getattr(a, "pooler_output", a)
        return a / a.norm(dim=-1, keepdim=True)

    E = eq._clap_embed(cm, cp, audio)
    with torch.no_grad():
        T = nrm(cm.get_text_features(**eq._to(cp(text=["the sound of " + prompt(n) for n in names], return_tensors="pt",
                                                 padding=True), cm.device))).cpu()
    base = [eng._SAME.get(eng.PRESETS[n]["action"], eng.PRESETS[n]["action"]) for n in names]

    def zero_shot(Em, owners):
        S = (Em @ T.T).numpy()
        top = S.argmax(axis=1)
        idx = np.array([names.index(o) for o in owners])
        rank = (S > S[np.arange(len(idx)), idx][:, None]).sum(axis=1)
        per: dict = {}
        conf: dict = {}
        for t, i, rk in zip(top, idx, rank):
            row = per.setdefault(base[i], [0, 0, 0, 0])
            row[0] += 1
            row[1] += int(t == i)
            row[2] += int(rk < 5)
            row[3] += int(base[t] == base[i])
            if t != i:
                conf[f"{names[i]} -> {names[t]}"] = conf.get(f"{names[i]} -> {names[t]}", 0) + 1
        return {"top1": float(np.mean(top == idx)), "top5": float(np.mean(rank < 5)),
                "action": float(np.mean([base[t] == base[i] for t, i in zip(top, idx)])),
                "per_action": {a: {"n": v[0], "top1": v[1] / v[0], "top5": v[2] / v[0], "action": v[3] / v[0]} for a, v in sorted(per.items())},
                "confused": dict(sorted(conf.items(), key=lambda kv: -kv[1])[:25])}

    out: dict = {"clap_engine": zero_shot(E, own), "chance_action": float(np.mean([base.count(b) for b in base]) / len(base))}
    if real:
        man = library.manifest()
        ra, ro = [], []
        for name in cells.ACTIONS:
            preset = fs.CAL_PRESET.get(name, name)
            if preset not in eng.PRESETS:
                continue
            for c in fs.spread(fs.action_clips(name, man), 6):
                x = fs.trim(segment.load(c["path"], SR))
                if len(x) > 0.15 * SR:
                    ra.append((x / max(np.abs(x).max(), 1e-9) * 0.5).astype("float32"))
                    ro.append(preset)
        out["clap_real"] = {**zero_shot(eq._clap_embed(cm, cp, ra), ro), "n": len(ra)}
        sub = [i for i, o in enumerate(own) if o in set(ro)]
        out["clap_engine_same_cells"] = zero_shot(E[sub], [own[i] for i in sub])
    # identifiability: is a render's nearest other render (CLAP audio space) the same cell?
    G = (E @ E.T).numpy()
    np.fill_diagonal(G, -1.0)
    nn = G.argmax(axis=1)
    conf: dict = {}
    for i, j in enumerate(nn):
        if own[i] != own[j]:
            conf[f"{own[i]} -> {own[j]}"] = conf.get(f"{own[i]} -> {own[j]}", 0) + 1
    out["identify"] = {"same_cell": float(np.mean([own[i] == own[j] for i, j in enumerate(nn)])),
                       "same_action": float(np.mean([base[names.index(own[i])] == base[names.index(own[j])]
                                                     for i, j in enumerate(nn)])), "confusions": conf}
    am = "MIT/ast-finetuned-audioset-10-10-0.4593"
    model, fe = ASTForAudioClassification.from_pretrained(am).eval(), AutoFeatureExtractor.from_pretrained(am)
    ast = {}
    with torch.no_grad():
        for i in range(0, len(audio), 3):
            x = resample_poly(audio[i], 1, 3).astype("float32")
            lg = model(**fe([x], sampling_rate=16000, return_tensors="pt")).logits[0]
            ast[own[i]] = [model.config.id2label[int(k)] for k in lg.topk(3).indices]
    out["ast_top3"] = ast
    fails = [f"AST hears {v[0]!r} in {k}" for k, v in ast.items() if v[0] in BAD_AST]
    if out["identify"]["same_action"] < 0.7:
        fails.append(f"cells not distinguishable: nearest render has the same action only {out['identify']['same_action']:.2f}")
    return out, fails


# -- 4. hygiene --------------------------------------------------------------------


def hygiene() -> tuple[dict, list[str]]:
    from orb.eval.quality import dc_and_clicks

    out, fails = {}, []
    for name in sorted(eng.PRESETS):
        n = 9 * SR  # longer than any cell's natural length: what is left at the end is hiss
        row = {"peak": [], "dc": [], "clicks": [], "tail_db": [], "ms": []}
        for sd in range(3):
            t = time.time()
            y = eng.render(name, n, SR, np.random.default_rng(sd), crng=np.random.default_rng(30 + sd))
            row["ms"].append(1000 * (time.time() - t))
            q = dc_and_clicks(y, SR)
            row["peak"].append(float(np.abs(y).max()))
            row["dc"].append(abs(q["dc"]))
            row["clicks"].append(int(q["n_clicks"]))
            row["tail_db"].append(20 * np.log10(float(np.sqrt(np.mean(y[-int(0.25 * SR) : -int(0.05 * SR)] ** 2))) + 1e-12))
        out[name] = {"peak": max(row["peak"]), "peak_min": min(row["peak"]), "dc": max(row["dc"]), "clicks": sum(row["clicks"]),
                     "tail_db": max(row["tail_db"]), "ms": float(np.median(row["ms"])), "seconds": n / SR}
        o = out[name]
        if not (0.05 < o["peak_min"] and o["peak"] < 4.0):
            fails.append(f"peak: {name} {o['peak_min']:.2f}..{o['peak']:.2f}")
        if o["dc"] > 1e-3:
            fails.append(f"DC: {name} {o['dc']:.1e}")
        if o["clicks"]:
            fails.append(f"clicks: {name} {o['clicks']}")
        if o["tail_db"] > -90.0:
            fails.append(f"tail: {name} {o['tail_db']:.0f} dBFS")
    return out, fails


# -- report ------------------------------------------------------------------------


def table(cells_: dict, var: dict) -> str:
    def f(d, k, w=5):
        return f"{d[k]:{w}.1f}" if d and k in d else " " * (w - 1) + "-"

    L = ["cell               src   n   | spectral dB eng/role/real | feature eng/role/real | modspec eng/role/real | "
         "schedule (engine/real, z mean<worst fold) | composite (1 = real vs real): engine vs role, verdict",
         "(src: cvN leave-one-source-out over N folds, out md5 held-out clips, in in-sample; * thin: under 3 sources)"]
    for name, r in cells_.items():
        k = "logmel" if r["kind"] == "hit" else "spectrum"
        tim = " ".join(f"{a} {v['engine']:.3g}/{v['real']:.3g}" for a, v in r.get("timing", {}).items())
        ok = ("ok" if r["beats_role"] and r["near_real"] is not False else
              ("ROLE BETTER " if not r["beats_role"] else "") + ("FAR FROM REAL" if r["near_real"] is False else ""))
        src = ("in " if r["insample"] else ("cv%d" % r["folds"] if r.get("folds") else "out")) + ("*" if r["thin"] else " ")
        tim = " ".join(f"{a} {v['engine']:.3g}/{v['real']:.3g} z{v['z']:.1f}<{v['z_worst']:.1f}"
                       for a, v in r.get("timing", {}).items())
        L.append(f"{name:18s} {src} {r['n']:3d} | {f(r['engine'], k)} {f(r['role'], k)} "
                 f"{f(r['real'], k)}         | {f(r['engine'], 'feat')} {f(r['role'], 'feat')} {f(r['real'], 'feat')}     | "
                 f"{f(r['engine'], 'modspec')} {f(r['role'], 'modspec')} {f(r['real'], 'modspec')}     | {tim:40s} | "
                 f"{r['score'].get('engine', float('nan')):.2f} vs {r['role_name']} {r['score'].get('role', float('nan')):.2f} {ok}")
    L.append("")
    L.append("variation (successive hits)   corr real/engine/role     feature step real/engine/role   clips")
    for name, r in var.items():
        L.append(f"{name:18s}            {r['real']['corr']:5.2f} {r['engine']['corr']:5.2f} {r['role']['corr']:5.2f}"
                 f"         {r['real']['feat']:5.2f} {r['engine']['feat']:5.2f} {r['role']['feat']:5.2f}        {r['clips']}")
    return "\n".join(L)


def listen(out_dir: str) -> None:
    import soundfile as sf

    out_dir = os.path.expanduser(out_dir)
    os.makedirs(os.path.join(out_dir, "grid"), exist_ok=True)
    gap = np.zeros((int(0.35 * SR), 2))
    idx = ["# Solids engine: listening set", "", "Synthetic audio only (48 kHz, 24 bit, each file peak -6 dBFS).", ""]

    def save(fn, parts):
        y = np.concatenate([q for p in parts for q in (p, gap)])
        sf.write(os.path.join(out_dir, fn), 0.5 * y / max(float(np.abs(y).max()), 1e-9), SR, subtype="PCM_24")

    idx += ["## Named cells (3 seeds each, 3 different objects)", "", "| cell | object | action statistics | file |", "|---|---|---|---|"]
    for name in sorted(eng.PRESETS):
        n = _natural(name, 6.0)
        save(f"{name}.wav", [eng.render(name, n, SR, np.random.default_rng(s), crng=np.random.default_rng(40 + s))
                             for s in range(3)])
        src = eng.source(name)
        idx.append(f"| {name} | {src['object']} ({src['object_source']}) | {src.get('action_fit') or '-'} "
                   f"({src.get('action_source', '-')}) | {name}.wav |")
    acts = ("hit", "drop", "scrape", "roll", "rattle", "break", "crush", "creak")
    mats = list(lib.MATERIALS)
    idx += ["", "## Grid action x material (default object, 3 seeds)", "", "| | " + " | ".join(acts) + " |",
            "|---|" + "---|" * len(acts)]
    for m in mats:
        row = []
        for a in acts:
            n = int(min(eng._LEN[a], 3.0) * SR)
            save(f"grid/{a}_{m}.wav", [eng.render_cell(a, m, n=n, rng=np.random.default_rng(s),
                                                       crng=np.random.default_rng(60 + s)) for s in range(3)])
            row.append(f"grid/{a}_{m}.wav")
        idx.append(f"| {m} | " + " | ".join(row) + " |")
    idx += ["", "## Sweeps (one object, one seed)", ""]
    for name in ("hit_wood_table", "hit_metal_bar", "hit_glass_cup", "hit_ceramic_plate", "drop_coin", "scrape_metal",
                 "roll_bottle", "break_glass", "rattle_keys", "creak_wood"):
        n = _natural(name, 4.0)
        save(f"sweep_effort_{name}.wav", [eng.render(name, n, SR, np.random.default_rng(1), crng=np.random.default_rng(7),
                                                     effort=e) * e for e in (0.25, 0.5, 1.0, 2.0)])
        idx.append(f"- effort 0.25, 0.5, 1, 2 (levels kept): sweep_effort_{name}.wav")
    for name in ("hit_wood_table", "hit_metal_bar", "hit_glass_cup", "hit_metal_pan", "drop_coin", "hit_stone", "break_glass",
                 "roll_bottle"):
        n = _natural(name, 4.0)
        save(f"sweep_size_{name}.wav", [eng.render(name, n, SR, np.random.default_rng(1), crng=np.random.default_rng(7),
                                                   size=s) for s in (0.5, 0.7, 1.0, 1.4, 2.0)])
        idx.append(f"- size 0.5, 0.7, 1, 1.4, 2: sweep_size_{name}.wav")
    for name, ctl, vals in (("hit_wood_table", "striker", ("finger", "nail", "knuckle", "mallet", "stick", "hammer", "metal")),
                            ("hit_metal_bar", "damping", (0.5, 1.0, 2.0, 4.0)), ("scrape_metal", "speed", (0.4, 0.7, 1.0, 1.6)),
                            ("creak_wood", "speed", (0.4, 0.7, 1.0, 1.6)), ("drop_coin", "surface", (None, "wood_table", "stone")),
                            ("hit_metal_pan", "position", (0.0, 0.3, 0.6, 1.0))):
        n = _natural(name, 4.0)
        save(f"sweep_{ctl}_{name}.wav", [eng.render(name, n, SR, np.random.default_rng(1), crng=np.random.default_rng(7),
                                                    **{ctl: v}) for v in vals])
        idx.append(f"- {ctl} {', '.join(str(v) for v in vals)}: sweep_{ctl}_{name}.wav")
    with open(os.path.join(out_dir, "index.md"), "w") as fh:
        fh.write("\n".join(idx) + "\n")
    print(f"wrote {out_dir}")


def main() -> None:
    import multiprocessing as mp

    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", default=os.path.expanduser("~/orb-work/solids/eval_actions.json"))
    ap.add_argument("--no-judges", action="store_true")
    ap.add_argument("--listen")
    a = ap.parse_args()
    if a.listen:
        listen(a.listen)
        return
    man = library.manifest()
    hits = [c for c in lib.NAMES if cells.cell_clips(c, man=man)]
    acts = [k for k in list(cells.ACTIONS) + ["knock_door"]
            if (k == "knock_door" or fs.CAL_PRESET.get(k, k) in eng.PRESETS) and (k == "knock_door" or cells.cell_clips(k, man=man))]
    with mp.get_context("fork").Pool(a.jobs) as pool:
        res = dict(pool.map(hit_cell, hits, chunksize=1) + pool.map(act_cell, acts, chunksize=1))
        var = dict(pool.map(var_cell, hits, chunksize=1))
    res = {k: v for k, v in res.items() if v["n"]}
    fails = []
    for k, r in res.items():
        if not r["beats_role"]:
            fails.append(f"role {r['role_name']} is nearer the recordings than the engine: {k}")
        if r["near_real"] is False:
            fails.append(f"engine farther than 1.25x real-against-real: {k}")
        for s, v in r.get("timing", {}).items():
            if v["z"] > 2.0:
                fails.append(f"schedule {s}: {k} engine {v['engine']:.3g} real {v['real']:.3g} (z {v['z']:.1f} mean of "
                             f"{v['folds']} folds, worst {v['z_worst']:.1f})")
    for k, r in var.items():
        if r["clips"] >= 2 and np.isfinite(r["real"]["corr"]):
            if abs(r["engine"]["corr"] - r["real"]["corr"]) > 0.25:
                fails.append(f"variation corr: {k} engine {r['engine']['corr']:.2f} real {r['real']['corr']:.2f}")
            if not 0.5 <= r["engine"]["feat"] / max(r["real"]["feat"], 1e-9) <= 2.0:
                fails.append(f"variation spread: {k} engine {r['engine']['feat']:.2f} real {r['real']['feat']:.2f}")
    print(table(res, var), flush=True)
    phys, f2 = physics()
    d = phys["decay"]
    print("\ndecay t30 (s) engine/real: " + "  ".join(f"{m} {v['engine']:.2f}/{v['real']:.2f}" for m, v in d["materials"].items()))
    print(f"decay order: Spearman engine vs recordings {d['spearman_vs_real']:.2f}; brief's order "
          f"({' > '.join(EXPECTED)}) holds for {d['expected_pairs_engine']}/{d['pairs']} pairs in the engine, "
          f"{d['expected_pairs_real']}/{d['pairs']} in the recordings")
    print("bounce ratio fitted/rendered: " + "  ".join(f"{k} {v['fitted']:.2f}/{v['rendered']:.2f}" for k, v in phys["bounce"].items()))
    hyg, f4 = hygiene()
    ms = sorted(hyg.items(), key=lambda kv: -kv[1]["ms"])
    print(f"hygiene: worst tail {max(v['tail_db'] for v in hyg.values()):.0f} dBFS, worst DC {max(v['dc'] for v in hyg.values()):.1e}, "
          f"clicks {sum(v['clicks'] for v in hyg.values())}, peaks {min(v['peak_min'] for v in hyg.values()):.2f}.."
          f"{max(v['peak'] for v in hyg.values()):.2f}")
    print("render cost (ms, median): single hits " + f"{np.median([v['ms'] for k, v in hyg.items() if k.startswith('hit_')]):.0f}"
          + "; slowest " + ", ".join(f"{k} {v['ms']:.0f}" for k, v in ms[:6]))
    ref = {} if a.no_judges else refcol(res)
    if "unavailable" in ref:
        print("refdist: unavailable (" + ref["unavailable"] + ")")
    elif ref:
        def g(v):
            return "   -" if v is None else f"{v:5.2f}"

        print("refdist fused (1 = like held-out recordings of the reference class; diagnostic): cell [class] engine / role / "
              "the cell's own recordings")
        for k, v in ref.items():
            print(f"   {k:18s} [{v['family']:20s}] {g(v.get('engine'))} {g(v.get('role'))} {g(v.get('real'))}")
        ok = [v for v in ref.values() if v.get("engine") is not None and v.get("role") is not None]
        if ok:
            print(f"   engine nearer than the role in {sum(v['engine'] < v['role'] for v in ok)}/{len(ok)} cells; medians engine "
                  f"{np.median([v['engine'] for v in ok]):.2f} role {np.median([v['role'] for v in ok]):.2f} real "
                  f"{np.median([v['real'] for v in ok if v.get('real') is not None] or [np.nan]):.2f}")
    jud, f5 = ({}, []) if a.no_judges else judges()
    if jud:
        for key in ("clap_engine", "clap_real", "clap_engine_same_cells"):
            j = jud.get(key)
            if not j:
                continue
            print(f"CLAP zero-shot {key[5:]}: top1 {j['top1']:.2f} top5 {j['top5']:.2f} action {j['action']:.2f}"
                  + (f" (n {j['n']})" if "n" in j else ""))
            print("   per action (n top1 top5 action): " + "; ".join(
                f"{k} {v['n']} {v['top1']:.2f} {v['top5']:.2f} {v['action']:.2f}" for k, v in j["per_action"].items()))
            print("   most confused: " + "; ".join(f"{k} x{v}" for k, v in list(j["confused"].items())[:12]))
        print(f"chance(action) {jud['chance_action']:.2f}")
        print(f"identify: nearest render same cell {jud['identify']['same_cell']:.2f}, same action {jud['identify']['same_action']:.2f}")
        print("AST top-1: " + "; ".join(f"{k} {v[0]}" for k, v in jud["ast_top3"].items()))
    fails += f2 + f4 + f5
    # a failure of a cell with fewer than three sources is listed apart: what it needs is recordings
    import re

    thin = {k for k, r in res.items() if r["thin"]} | {k[4:] for k, r in res.items() if r["thin"] and r["kind"] == "hit"}
    thin |= {k for k, p in eng.PRESETS.items() if p["fitted"] == "thin"}
    lean = [f for f in fails if thin & set(re.findall(r"[a-z][a-z0-9_]*", f))]
    fails = [f for f in fails if f not in lean]
    with open(a.out, "w") as fh:
        json.dump({"cells": res, "variation": var, "physics": phys, "hygiene": hyg, "judges": jud, "refdist": ref,
                   "failures": fails, "failures_thin": lean}, fh, indent=1)
    print("\ntargets: OK" if not fails + lean else "\ntargets: " + str(len(fails)) + " FAILED\n  " + "\n  ".join(fails))
    if lean:
        print(f"\nthin cells (fewer than {fs.MIN_SOURCES} sources; counted apart): " + str(len(lean)) + " FAILED\n  "
              + "\n  ".join(lean))


if __name__ == "__main__":
    main()
