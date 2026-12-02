#!/usr/bin/env python
"""Every solids sound against every real recording it can be compared with.

    python scripts/eval_solids_full.py --jobs 4             # resumes: finished cells are not run again
    python scripts/eval_solids_full.py --jobs 4 --fresh
    python scripts/eval_solids_full.py --only drop_coin,glass_cup --no-judges

Nothing is sampled on the side that is tested: every shipped preset, and for
each one every recording of its reference set.

Reference set of a preset
    single contacts (`hit_*`, `tap_*`): the object cell's md5 held-out clips
    (`out`); all its clips when it has no held-out ones (`in`: the fit saw
    them). The unit is the loudest contact of a clip.
    actions: every clip of the action cell the preset takes its statistics
    from, by leave-one-source-out (`cvN`): a clip is compared with the engine
    running on the calibration and the pooled schedule statistics fitted
    without that clip's source. `in` when the cell has no folds.
    A preset that borrows another cell's statistics (drop_keys reads
    drop_cutlery) is compared with that cell's recordings: `~`, the
    recordings are of another object, the flags are indications.

Per recording: one engine render of the same length (the seed changes with
the recording), and
    measured on each side      floor (level of the quietest tenth of the
        frames re the loudest), hiss (the same above 6 kHz), top end (share
        above 8 kHz), centroid, flatness (noise against tone), crest factor,
        30 dB decay, activity (share of frames within 20 dB of the loudest),
        level modulation depth, contacts per second, rise time, and the
        cell's own schedule statistics (bounce ratio, fragment count, ...).
        Reported as engine median / real median and z: their difference in
        spreads of the cell's recordings (all of them).
    distances engine to recording   long-term spectrum (paired log-mel for a
        single contact), modulation spectrum, feature distance, band decay;
        as a multiple of what the recording gets against three recordings of
        other sources (x; 1 = like another recording).
Per preset, over all its renders: `refdist` fused distance to the reference
class (and the cell's own recordings on the same ruler), CLAP (distance to
the centroid of the cell's recordings over the recordings' own leave-one-out
distance; nearest real recording of any solids cell: same cell? same action?;
zero-shot rank of the preset's prompt), AST (top label against the labels the
recordings get), and hygiene (clicks, DC, level 9 s in).

A flag is what a listener would hear: the measure is at least two spreads off
and past a just-noticeable step (`STEP`). The flags are a report, not a gate.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np  # noqa: E402

import eval_actions as ea  # noqa: E402
import eval_fit as ef  # noqa: E402
from orb.fit import SR, library, metrics, segment  # noqa: E402
from orb.fit import solids as fs  # noqa: E402
from orb.fit import solids_cells as cells  # noqa: E402
from orb.render.engines import solids as eng  # noqa: E402
from orb.render.fits import solids as lib  # noqa: E402

OUT = os.path.expanduser("~/orb-work/solids/full")
HOP, NFFT = 480, 2048

# least spread a measure is given (its unit) and the step a difference must pass to be flagged
MIN_SD = {"floor": 3.0, "floor_hf": 3.0, "hf": 2.0, "cent": 0.15, "flat": 1.5, "crest": 1.5, "t30": 0.3, "activity": 0.05,
          "moddepth": 1.0, "rate": 0.2, "rise": 0.5}
STEP = {"floor": 6.0, "floor_hf": 6.0, "hf": 6.0, "cent": 0.5, "flat": 3.0, "crest": 4.0, "t30": 0.58, "activity": 0.15,
        "moddepth": 3.0, "rate": 0.58, "rise": 1.0}
# the other gates of the flags (`fa.py` in docs/internal/solids-results.md measures them on real recordings);
# Z is the least |z| of a measured difference, per measure
Z = {k: 2.0 for k in STEP}
THR = {"floor_abs": -60.0, "floor_hf_abs": -70.0, "ev_z": 2.0, "colour_x": 1.25, "texture_x": 1.25, "decay_x": 1.25,
       "decay_min": 0.5, "refdist_abs": 1.0, "refdist_x": 1.25, "reason_z": 2.0, "clap_x": 1.5, "clap_nn": 0.5,
       "ast_bad": 0.25, "ast_agree": 0.5}
UNIT = {"floor": "dB", "floor_hf": "dB", "hf": "dB", "cent": "oct", "flat": "dB", "crest": "dB", "t30": "log2 s",
        "activity": "", "moddepth": "dB", "rate": "log2(1+/s)", "rise": "log2 ms"}
SAYS = {  # (category, engine above the recordings, engine below)
    "hf": ("top", "too much top end, hissy (above 8 kHz {d:+.0f} dB)", "muffled (above 8 kHz {d:+.0f} dB)"),
    "cent": ("bright", "brighter than the recordings ({d:+.1f} oct)", "duller than the recordings ({d:+.1f} oct)"),
    "flat": ("tonal", "noisier, less tonal than the recordings", "more tonal, ringing than the recordings"),
    "crest": ("crest", "spikier, clickier (crest {d:+.0f} dB)", "less punch (crest {d:+.0f} dB)"),
    "t30": ("decay", "rings on too long ({e2:.2f} s against {r2:.2f} s)", "dies too fast ({e2:.2f} s against {r2:.2f} s)"),
    "activity": ("density", "denser, more sustained than the recordings", "sparser, more gaps than the recordings"),
    "moddepth": ("mod", "level flutters more than the recordings ({d:+.0f} dB)", "too steady, machine-like ({d:+.0f} dB)"),
    "rate": ("events", "more separate contacts than the recordings", "fewer separate contacts than the recordings"),
    "rise": ("attack", "softer attack than the recordings", "harder, clickier attack than the recordings"),
}
EV_SAYS = {"d0": "first bounce interval", "ratio": "bounce interval ratio", "n": "number of contacts / fragments",
           "rate": "collision rate", "cv": "collision irregularity", "tau": "fragment fall time", "centroid": "centroid",
           "depth": "modulation depth", "db_s": "level slope", "f0": "pitch", "voiced": "voiced share"}


# -- what is measured on one sound ----------------------------------------------------

_FC: dict = {}


def _fc() -> np.ndarray:
    if "fc" not in _FC:
        fb = metrics._mel_fb(SR, NFFT)
        _FC["fc"] = (fb @ np.fft.rfftfreq(NFFT, 1.0 / SR)) / np.maximum(fb.sum(axis=1), 1e-12)
    return _FC["fc"]


def desc(x: np.ndarray) -> dict:
    """Level-free descriptors of one sound (mono, 48 kHz)."""
    x = np.asarray(x, dtype=float)
    if len(x) < 0.05 * SR or not np.any(x):
        return {}
    P = 10.0 ** (metrics.logmel(x, SR, NFFT, HOP) / 10.0)
    P = P[: max(3, len(x) // HOP - 1)]  # frames inside the sound (the rest is the padding)
    fc = _fc()
    pf = P.sum(axis=1)
    lv = 10.0 * np.log10(pf + 1e-12)
    top = float(lv.max())
    quiet = lv <= np.percentile(lv, 20)
    lt = P.mean(axis=0)
    sel = (fc >= 200.0) & (fc <= 16000.0)
    t = np.arange(len(pf)) * HOP / SR
    on, _ = fs.contacts(x, SR)
    return {
        "floor": max(float(np.percentile(lv, 10)) - top, -100.0),
        "floor_hf": max(10.0 * np.log10(float(np.median(P[quiet][:, fc >= 6000.0].sum(axis=1))) + 1e-12) - top, -110.0),
        "hf": max(10.0 * np.log10(float(lt[fc >= 8000.0].sum()) / max(float(lt.sum()), 1e-30) + 1e-12), -80.0),
        "cent": float(np.log2(np.sum(fc * lt) / max(float(np.sum(lt)), 1e-30))),
        "flat": float(10.0 * np.log10(np.exp(np.mean(np.log(lt[sel] + 1e-14))) / max(float(np.mean(lt[sel])), 1e-14))),
        "crest": float(20.0 * np.log10(np.abs(x).max() / max(fs._rms(x), 1e-12))),
        "t30": float(np.log2(max(fs.t30(x, SR), 1e-3))),
        "activity": float(np.mean(lv > top - 20.0)),
        "moddepth": float(np.std(lv[lv > top - 30.0])),
        "rate": float(np.log2(1.0 + len(on) / (len(x) / SR))),
        "rise": float(np.log2(max(metrics.rise_time(x, SR), 1e-5) * 1000.0)),
    }


def _stats(stat, x) -> dict:
    try:
        return {"ev_" + k: float(v) for k, v in stat(x, SR).items() if isinstance(v, (int, float)) and np.isfinite(v)}
    except Exception:
        return {}


def _whole(ref, y) -> dict:
    return dict(fs.whole_scores(ref, y))


def _hit(ref, y, fref) -> dict:
    return ef.event_scores(ref, fs.match(ref, y), fref)


# -- reference class (refdist) --------------------------------------------------------

_ST: dict = {}


def _store():
    if "s" not in _ST:
        try:
            from orb.eval import refdist

            _ST["s"] = refdist.get_store()
        except Exception as e:  # the cache is another package's
            _ST["s"], _ST["why"] = None, f"{type(e).__name__}: {e}"
    return _ST["s"]


def family_of(name: str, role: str) -> tuple[str | None, str | None, str | None]:
    """(family asked for, reference class, kind) of a preset, as `eval_actions.refcol` picks it."""
    store = _store()
    if store is None:
        return None, None, None
    from orb.eval import refdist

    p = eng.PRESETS[name]
    base = eng._SAME.get(p["action"], p["action"])
    for cand in (f"{p['material']}_{p['action']}", f"{p['material']}_{base}", ea.REF_ACTION.get(p["action"]),
                 "solid_glass_shatter" if base == "break" and p["material"] == "glass" else None, role):
        try:
            ref = refdist.resolve_family(cand, store)[0] if cand else None
        except KeyError:
            continue
        if ref:
            return cand, ref, store.info(ref)["kind"]
    return None, None, None


def _feat(x, kind):
    from orb.eval import refdist

    try:
        return refdist.clip_features(np.asarray(x), SR, kind)
    except Exception:
        return np.zeros((0, refdist.D), np.float32)


def _emb(x):
    from orb.eval import refdist

    return refdist.clip_for_embedding(np.asarray(x, dtype=float), SR)


# -- one reference set: its recordings, and every preset that is compared with them -----


def presets_of() -> tuple[dict, dict]:
    """(object cell -> single-contact presets, action cell -> presets reading its statistics)."""
    hits: dict = {}
    acts: dict = {}
    for name, p in eng.PRESETS.items():
        if p.get("fit"):
            acts.setdefault(p["fit"], []).append(name)
        else:
            hits.setdefault(eng.source(name)["object"], []).append(name)
    return hits, acts


def _partners(g: int, units: list[dict], crossed: bool) -> list[int]:
    """Three other recordings: of another fold (another source) where there is one."""
    u = units[g]
    cand = [h for h, v in enumerate(units) if h != g and (v["fold"] != u["fold"] if crossed else v["src"] != u["src"])]
    if not cand:
        cand = [h for h in range(len(units)) if h != g]
    return [cand[(g + q) % len(cand)] for q in range(min(3, len(cand)))]


def _job(task) -> str:
    kind, key, names, out_dir = task
    path = os.path.join(out_dir, f"{kind}_{key}.pkl")
    if os.path.exists(path):
        return path
    t0 = time.time()
    man = library.manifest()
    hit = kind == "hit"
    if hit:
        clips = cells.cell_clips(key, man=man)
        _, held, _ = fs.split(key, man)
        use, action, role = (held or clips), "hit", ea.HIT_ROLE.get(key, "impact")
        fl, cvp, stat = [], {}, None
    else:
        clips = fs.action_clips(key, man)
        use = clips
        action = "knock" if key == "knock_door" else cells.ACTIONS[key][0]
        role = ea.ACT_ROLE.get(key, "impact")
        stat = fs.STATS[fs.STAT[action]]
        fl = fs.folds(clips)
        cvp = {int(v["fold"]): v for v in (lib.CALIB.get(key) or {}).get("cv", [])} if fs.action_rows(key) else {}
    fold_of = {str(c["id"]): i for i, f in enumerate(fl) for c in f if i in cvp}
    crossed = bool(fold_of)
    used = {str(c["id"]) for c in use}
    units, every, skipped = [], [], 0
    for c in sorted(clips, key=lambda c: str(c["id"])):
        try:
            x = ea._loudest(c["path"]) if hit else fs.trim(segment.load(c["path"], SR))
        except Exception:
            x = None
        if x is None or len(x) <= (0.03 if hit else 0.15) * SR:
            skipped += str(c["id"]) in used
            continue
        d = {**desc(x), **({} if hit else _stats(stat, x))}
        every.append(d)
        if str(c["id"]) in used:
            units.append({"id": str(c["id"]), "src": fs.source_of(c), "fold": fold_of.get(str(c["id"]), -1), "x": x, "desc": d})
    units.sort(key=lambda u: (u["fold"], u["id"]))
    fref = [metrics.features(u["x"], SR) for u in units] if hit else None
    rr = []
    for g, u in enumerate(units):
        for h in _partners(g, units, crossed):
            rr.append(_hit(u["x"], units[h]["x"], fref[g]) if hit else _whole(u["x"], units[h]["x"]))
    fams = {nm: family_of(nm, role) for nm in names}
    kinds = sorted({(ref, k) for _, ref, k in fams.values() if ref})
    real = {"ids": [u["id"] for u in units], "src": [u["src"] for u in units], "fold": [u["fold"] for u in units],
            "desc": [u["desc"] for u in units], "rr": rr, "emb": [_emb(u["x"]) for u in units],
            "feat": {ref: [_feat(u["x"], k) for u in units] for ref, k in kinds}}
    cal0, act0 = lib.CALIB.get(key), lib.ACTIONS.get(key)
    pooled: dict = {}
    P: dict = {}
    try:
        for nm in names:
            fam, ref, k = fams[nm]
            row = {"family": fam, "refclass": ref, "desc": [], "dist": [], "emb": [], "X": [], "errors": []}
            for g, u in enumerate(units):
                if not hit and crossed and u["fold"] >= 0:
                    i = u["fold"]
                    if i not in pooled:
                        gone = {str(c["id"]) for c in fl[i]}
                        pooled[i] = fs.pooled_actions(key, [c for c in clips if str(c["id"]) not in gone], act0)
                    lib.CALIB[key], lib.ACTIONS[key] = ea._fold_params(cvp[i]), pooled[i]
                elif not hit:
                    if cal0 is not None:
                        lib.CALIB[key] = cal0
                    if act0 is not None:
                        lib.ACTIONS[key] = act0
                try:
                    y = fs.engine_audio(nm, len(u["x"]), 7000 + g, "" if hit else action)
                    row["desc"].append({**desc(y), **({} if hit else _stats(stat, y))})
                    row["dist"].append(_hit(u["x"], y, fref[g]) if hit else _whole(u["x"], y))
                    row["emb"].append(_emb(y))
                    row["X"].append(_feat(y, k) if ref else None)
                except Exception as e:  # MemoryError included: the sound is reported as not rendered
                    row["errors"].append(f"{u['id']}: {type(e).__name__}: {e}")
                    row["desc"].append({}), row["dist"].append({}), row["emb"].append(np.zeros(SR // 10, np.float32))
                    row["X"].append(None)
            P[nm] = row
    finally:
        if cal0 is not None:
            lib.CALIB[key] = cal0
        if act0 is not None:
            lib.ACTIONS[key] = act0
    res = {"kind": kind, "key": key, "action": action, "role": role,
           "ref": {"clips": len(clips), "n": len(units), "sources": len(fs.by_source(clips)), "skipped": skipped,
                   "folds": len(set(fold_of.values())), "crossed": sum(u["fold"] >= 0 for u in units),
                   "mode": ("cv%d" % len(set(fold_of.values())) if crossed else "in") if not hit else ("out" if hit and
                           len(use) < len(clips) else "in")},
           "real": real, "all_desc": every, "presets": P, "seconds": time.time() - t0}
    with open(path + ".tmp", "wb") as fh:
        pickle.dump(res, fh, protocol=4)
    os.replace(path + ".tmp", path)
    return path


# -- judges: CLAP and AST on every render and every recording --------------------------


def embed_all(paths: list[str], threads: int, log=print) -> list[str]:
    """`<job>.emb.pkl` next to every job file: CLAP embeddings and AST top-3 labels of its recordings and renders."""
    todo = [p for p in paths if not os.path.exists(p[:-4] + ".emb.pkl")]
    if not todo:
        return []
    import torch
    from scipy.signal import resample_poly
    from transformers import ASTForAudioClassification, AutoFeatureExtractor

    import eval_quality as eq
    import eval_refdist as er

    torch.set_num_threads(threads)
    cm, cp = eq._load_clap()
    am = ASTForAudioClassification.from_pretrained(er.AST_ID).eval()
    fe = AutoFeatureExtractor.from_pretrained(er.AST_ID)
    labels = [am.config.id2label[i] for i in range(len(am.config.id2label))]

    def both(xs):
        if not xs:
            return np.zeros((0, 512), np.float32), np.zeros((0, 3), int)
        xs = [x if len(x) >= SR // 10 else np.r_[x, np.zeros(SR // 10 - len(x), np.float32)] for x in xs]
        E = eq._clap_embed(cm, cp, xs).numpy().astype(np.float32)
        top = []
        with torch.no_grad():
            for i in range(0, len(xs), 8):
                b = [resample_poly(x, 1, 3).astype("float32") for x in xs[i : i + 8]]
                top.append(am(**fe(b, sampling_rate=16000, return_tensors="pt")).logits.topk(3).indices.numpy())
        return E, np.concatenate(top)

    for p in todo:
        with open(p, "rb") as fh:
            job = pickle.load(fh)
        out = {"labels": labels, "real": both(job["real"]["emb"]), "presets": {k: both(v["emb"]) for k, v in job["presets"].items()}}
        with open(p[:-4] + ".emb.tmp", "wb") as fh:
            pickle.dump(out, fh, protocol=4)
        os.replace(p[:-4] + ".emb.tmp", p[:-4] + ".emb.pkl")
        log(f"   embedded {os.path.basename(p)[:-4]} ({len(job['real']['emb'])} recordings, {len(job['presets'])} presets)", flush=True)
    names = sorted(eng.PRESETS)
    with torch.no_grad():
        T = cm.get_text_features(**eq._to(cp(text=["the sound of " + ea.prompt(n) for n in names], return_tensors="pt",
                                             padding=True), cm.device))
        T = getattr(T, "pooler_output", T)
        T = (T / T.norm(dim=-1, keepdim=True)).cpu().numpy()
    return [names, T]


# -- one row per sound -----------------------------------------------------------------


def _col(rows, k) -> np.ndarray:
    return np.array([r[k] for r in rows if r and np.isfinite(r.get(k, np.nan))], dtype=float)


def _mad(a) -> float:
    return float(np.median(np.abs(a - np.median(a))) * 1.4826) if len(a) else 0.0


def summarise(name: str, job: dict, emb: dict | None, glob: dict, hyg: dict) -> dict:
    P, real, ref = job["presets"][name], job["real"], job["ref"]
    hit = job["kind"] == "hit"
    p = eng.PRESETS[name]
    own = (name == f"hit_{job['key']}") if hit else (name == ("knock_door" if job["key"] == "knock_door" else
                                                              fs.CAL_PRESET.get(job["key"], job["key"])))
    row: dict = {"preset": name, "ref_cell": job["key"], "kind": job["kind"], "own": own, "n": ref["n"], "clips": ref["clips"],
                 "sources": ref["sources"], "mode": ref["mode"], "thin": ref["sources"] < fs.MIN_SOURCES,
                 "fitted": p.get("fitted"), "source": p.get("source"), "errors": P["errors"], "desc": {}, "dist": {}, "flags": []}
    F = row["flags"]
    if P["errors"]:
        F.append(("render", f"{len(P['errors'])} of {ref['n']} renders failed ({P['errors'][0]})"))
    if not ref["n"]:
        F.append(("data", "no recording to compare with"))
        return row
    keys = sorted({k for d in real["desc"] for k in d})
    for k in keys:
        r, e, a = _col(real["desc"], k), _col(P["desc"], k), _col(job["all_desc"], k)
        if not len(r) or not len(e):
            if k.startswith("ev_") and len(r):
                row["desc"][k] = {"engine": None, "real": float(np.median(r)), "z": None}
                F.append(("events", f"{EV_SAYS.get(k[3:], k[3:])}: not measurable on the renders"))
            continue
        sd = max(_mad(a if len(a) >= 3 else r), MIN_SD.get(k, 0.1 * abs(float(np.median(r)))), 1e-9)
        me, mr = float(np.median(e)), float(np.median(r))
        row["desc"][k] = {"engine": me, "real": mr, "z": (me - mr) / sd, "sd": sd}
    for k in sorted({k for d in P["dist"] for k in d}):
        e, r = _col(P["dist"], k), _col(real["rr"], k)
        if len(e):
            me, mr = float(np.median(e)), (float(np.median(r)) if len(r) else None)
            row["dist"][k] = {"engine": me, "real": mr, "x": me / max(mr, 1e-6) if mr is not None else None}
    # what a listener would hear
    d = row["desc"]
    v = d.get("floor")
    if v and v["engine"] - v["real"] > STEP["floor"] and v["z"] > Z["floor"] and v["engine"] > THR["floor_abs"]:
        F.append(("noise", f"noise bed under the sound (floor {v['engine']:.0f} dB re peak, recordings {v['real']:.0f})"))
    v = d.get("floor_hf")
    if v and v["engine"] - v["real"] > STEP["floor_hf"] and v["z"] > Z["floor_hf"] and v["engine"] > THR["floor_hf_abs"]:
        F.append(("hiss", f"hiss in the quiet parts (above 6 kHz {v['engine']:.0f} dB re peak, recordings {v['real']:.0f})"))
    for k, (cat, up, down) in SAYS.items():
        v = d.get(k)
        if not v:
            continue
        df = v["engine"] - v["real"]
        if abs(df) > STEP[k] and abs(v["z"]) > Z[k]:
            F.append((cat, (up if df > 0 else down).format(d=df, e2=2.0 ** v["engine"], r2=2.0 ** v["real"])))
    for k, v in d.items():
        if k.startswith("ev_") and v.get("z") is not None and abs(v["z"]) > THR["ev_z"] and k[3:] in ea.TIMING.get(fs.STAT.get(job["action"], ""), ()):
            F.append(("events", f"{EV_SAYS.get(k[3:], k[3:])} {v['engine']:.3g} against {v['real']:.3g} (z {v['z']:+.1f})"))
    v = row["dist"].get("logmel" if hit else "spectrum")
    if v and v["x"] is not None and v["x"] > THR["colour_x"]:
        F.append(("colour", f"tone colour off: {v['engine']:.1f} dB from the recording, {v['x']:.1f}x what two recordings differ by"))
    v = row["dist"].get("modspec")
    if v and v["x"] is not None and v["x"] > THR["texture_x"]:
        F.append(("texture", f"envelope texture off: modulation spectrum {v['x']:.1f}x what two recordings differ by"))
    v = row["dist"].get("decay")
    if v and v["real"] is not None and v["engine"] > max(THR["decay_min"], THR["decay_x"] * v["real"]):
        F.append(("decay", f"band decays off by {v['engine']:.1f} octaves (recordings among themselves {v['real']:.1f})"))
    # refdist
    store = _store()
    if emb is not None and store is not None and P["refclass"]:
        Ee, _ = emb["presets"][name]
        Er, _ = emb["real"]
        ok = [i for i, x in enumerate(P["X"]) if x is not None and len(x)]
        rd: dict = {"family": P["family"], "class": P["refclass"]}
        try:
            if ok:
                s = store.score(P["refclass"], np.concatenate([P["X"][i] for i in ok]), n_clips=len(ok), E={"clap": Ee[ok]})
                rd.update(engine=s.get("fused"), class_real=s.get("fused_real"), signal=(s.get("combined") or {}).get("score"),
                          reasons=[q for q in s.get("reasons", []) if abs(q["z"]) >= THR["reason_z"]][:3])
            Xr = real["feat"].get(P["refclass"], [])
            okr = [i for i, x in enumerate(Xr) if len(x)]
            if okr:
                s = store.score(P["refclass"], np.concatenate([Xr[i] for i in okr]), n_clips=len(okr), E={"clap": Er[okr]})
                rd["cell_real"] = s.get("fused")
        except Exception as e:
            rd["error"] = f"{type(e).__name__}: {e}"
        row["refdist"] = rd
        if rd.get("engine") is not None:
            base = max(rd.get("cell_real") or 0.0, rd.get("class_real") or 0.0)
            if rd["engine"] >= THR["refdist_abs"]:
                F.append(("refdist", f"as far from real {P['refclass']} as a different sound (fused {rd['engine']:.2f}, "
                                     f"the cell's recordings {rd.get('cell_real') or float('nan'):.2f})"))
            elif base and rd["engine"] > THR["refdist_x"] * base:
                F.append(("refdist", f"farther from real {P['refclass']} than the recordings (fused {rd['engine']:.2f} against {base:.2f})"))
            for q in rd.get("reasons", []):
                F.append(("refdist", f"{q['says']} ({q['feature']} z {q['z']:+.1f})"))
    # CLAP / AST
    if emb is not None:
        from orb.eval import refdist

        Ee, Ae = emb["presets"][name]
        Er, Ar = emb["real"]
        good = [i for i, x in enumerate(P["desc"]) if x]
        Ee, Ae = Ee[good], Ae[good]
        cl: dict = {}
        if len(Er) >= 2 and len(Ee):
            de = float(np.mean(refdist.cosine_to_centroid(Er, Ee)))
            dr = float(np.mean(refdist.cosine_to_centroid(Er, Er, loo=True)))
            cl.update(to_real=de, real_loo=dr, x=de / max(dr, 1e-6))
        G, gk, ga = glob["E"], glob["group"], glob["action"]
        grp = "wood_door" if job["key"] == "knock_door" else job["key"]
        if len(Ee) and len(G):
            nn = (Ee @ G.T).argmax(axis=1)
            cl.update(nn_cell=float(np.mean([gk[j] == grp for j in nn])), nn_action=float(np.mean([ga[j] == job["action"] or
                      (ga[j] in ("hit", "knock") and job["action"] in ("hit", "knock")) for j in nn])))
        rk = (glob["rr_cell"].get(job["kind"] + ":" + job["key"]), glob["rr_action"].get(job["kind"] + ":" + job["key"]))
        cl.update(real_nn_cell=rk[0], real_nn_action=rk[1])
        if glob.get("T") is not None and len(Ee):
            S = Ee @ glob["T"].T
            own_i = glob["names"].index(name)
            rank = (S > S[:, own_i][:, None]).sum(axis=1)
            cl.update(zs_top1=float(np.mean(rank == 0)), zs_top5=float(np.mean(rank < 5)))
            if len(Er):
                Sr = Er @ glob["T"].T
                rr_ = (Sr > Sr[:, own_i][:, None]).sum(axis=1)
                cl.update(real_zs_top1=float(np.mean(rr_ == 0)), real_zs_top5=float(np.mean(rr_ < 5)))
        row["clap"] = cl
        if cl.get("x") is not None and cl["x"] > THR["clap_x"]:
            F.append(("clap", f"CLAP: {cl['x']:.1f}x as far from the cell's recordings as they are from each other"))
        if cl.get("nn_action") is not None and cl["nn_action"] < THR["clap_nn"] and (cl.get("real_nn_action") or 0) >= 0.5:
            F.append(("clap", f"CLAP: the nearest real recording is of another action for {100 * (1 - cl['nn_action']):.0f} % of the renders"))
        lab = emb["labels"]
        ast: dict = {}
        if len(Ae):
            t1 = [lab[i] for i in Ae[:, 0]]
            mode = max(set(t1), key=t1.count)
            ast.update(engine=mode, share=t1.count(mode) / len(t1))
            if len(Ar):
                cnt: dict = {}
                for r3 in Ar:
                    for i in r3:
                        cnt[lab[i]] = cnt.get(lab[i], 0) + 1
                heard = {k for k, c in cnt.items() if c >= max(1.0, 0.1 * len(Ar))}
                r1 = [lab[i] for i in Ar[:, 0]]
                ast.update(real=sorted(set(r1), key=lambda k: -r1.count(k))[:3], agree=float(np.mean([t in heard for t in t1])))
                bad = [t for t in t1 if t in ea.BAD_AST and t not in heard]
                if len(bad) > THR["ast_bad"] * len(t1):
                    F.append(("ast", f"AST hears {max(set(bad), key=bad.count)!r} in {100 * len(bad) / len(t1):.0f} % of the renders "
                                     f"(recordings: {', '.join(ast['real'])})"))
                elif ast["agree"] < THR["ast_agree"]:
                    F.append(("ast", f"AST hears {mode!r}; the recordings are heard as {', '.join(ast['real'])}"))
        row["ast"] = ast
    h = hyg.get(name)
    if h:
        row["hygiene"] = h
        if h["clicks"]:
            F.append(("hygiene", f"{h['clicks']} clicks in 3 renders"))
        if h["tail_db"] > -90.0:
            F.append(("hygiene", f"not silent 9 s in ({h['tail_db']:.0f} dBFS)"))
        if h["dc"] > 1e-3:
            F.append(("hygiene", f"DC {h['dc']:.1e}"))
    return row


def real_retrieval(jobs: dict, embs: dict) -> dict:
    """Every recording's CLAP embedding, and how often a recording's nearest recording of another source is of its cell."""
    E, group, action, src, owner = [], [], [], [], []
    for key, job in jobs.items():
        Er, _ = embs[key]["real"]
        grp = "wood_door" if job["key"] == "knock_door" else job["key"]
        for i in range(len(Er)):
            E.append(Er[i]), group.append(grp), action.append(job["action"]), src.append(job["real"]["src"][i]), owner.append(key)
    G = np.array(E, dtype=np.float32).reshape(-1, 512)
    out = {"E": G, "group": group, "action": action, "rr_cell": {}, "rr_action": {}}
    if not len(G):
        return out
    S = G @ G.T
    grp_a, src_a = np.array(group), np.array(src)
    same = {"hit": ("hit", "knock"), "knock": ("hit", "knock")}
    hitc: dict = {}
    for i in range(len(G)):
        s = S[i].copy()
        s[(src_a == src_a[i]) | (np.arange(len(G)) == i)] = -2.0  # never its own source: one session sounds like itself
        j = int(s.argmax())
        row = hitc.setdefault(owner[i], [0, 0, 0])
        row[0] += 1
        row[1] += int(grp_a[j] == grp_a[i])
        row[2] += int(action[j] == action[i] or action[j] in same.get(action[i], ()))
    for k, (n, c, a) in hitc.items():
        out["rr_cell"][k], out["rr_action"][k] = c / n, a / n
    return out


def _f(v, spec="5.1f", w=5):
    return format(v, spec) if v is not None and np.isfinite(v) else " " * (w - 1) + "-"


def table(rows: list[dict]) -> str:
    L = ["sound              ref cell (how, n rec / sources) | floor dB e/r | hiss dB e/r | >8k dB e/r | centroid oct e/r | "
         "flat dB e/r | crest dB e/r | t30 s e/r | mod dB e/r | spectrum x | modspec x | feat x | events worst z | "
         "fused e/cell/class | CLAP x, nn cell e/r, zero-shot top5 e/r | AST engine (recordings)",
         "(how: cvN leave-one-source-out, out md5 held-out, in in-sample; ~ borrowed statistics: recordings of another object; "
         "* under 3 sources)"]
    for r in rows:
        d, ds = r["desc"], r["dist"]

        def er(k, spec="5.1f", f=lambda q: q):
            v = d.get(k)
            return f"{_f(f(v['engine']), spec)}/{_f(f(v['real']), spec)}" if v and v["engine"] is not None else "    -/    -"

        def x(k):
            v = ds.get(k)
            return _f(v["x"], "4.2f", 4) if v and v["x"] is not None else "   -"

        ev = [(abs(v["z"]), k[3:], v["z"]) for k, v in d.items() if k.startswith("ev_") and v.get("z") is not None
              and k[3:] in ea.TIMING.get(fs.STAT.get(r.get("action", ""), ""), ())]
        evs = f"{max(ev)[1]} {max(ev)[2]:+.1f}" if ev else "-"
        rd, cl, ast = r.get("refdist", {}), r.get("clap", {}), r.get("ast", {})
        how = r["mode"] + ("" if r["own"] else "~") + ("*" if r["thin"] else "")
        L.append(f"{r['preset']:18s} {r['ref_cell']:14s} ({how:6s} {r['n']:3d}/{r['sources']:3d}) | {er('floor', '4.0f')} | "
                 f"{er('floor_hf', '4.0f')} | {er('hf', '5.1f')} | {er('cent', '5.2f')} | {er('flat', '5.1f')} | {er('crest', '5.1f')} | "
                 f"{er('t30', '5.2f', lambda q: 2.0 ** q)} | {er('moddepth', '4.1f')} | {x('logmel' if r['kind'] == 'hit' else 'spectrum')} | "
                 f"{x('modspec')} | {x('feat')} | {evs:12s} | {_f(rd.get('engine'), '4.2f', 4)}/{_f(rd.get('cell_real'), '4.2f', 4)}/"
                 f"{_f(rd.get('class_real'), '4.2f', 4)} | {_f(cl.get('x'), '4.2f', 4)} {_f(cl.get('nn_cell'), '4.2f', 4)}/"
                 f"{_f(cl.get('real_nn_cell'), '4.2f', 4)} {_f(cl.get('zs_top5'), '4.2f', 4)}/{_f(cl.get('real_zs_top5'), '4.2f', 4)} | "
                 f"{ast.get('engine', '-')} ({', '.join(ast.get('real', [])) or '-'})")
    L.append("")
    L.append("what a listener would hear, per sound")
    for r in rows:
        tag = ("" if r["own"] else " [the object's hit recordings, another gesture: indication]" if r["kind"] == "hit"
               else " [borrowed statistics: indication]") + (" [under 3 sources]" if r["thin"] else "") + (
            " [in-sample]" if r["mode"] == "in" else "") + (f" [{r['n']} recordings]" if r["n"] < 5 else "")
        L.append(f"  {r['preset']:18s}{tag}: " + ("nothing flagged" if not r["flags"] else "; ".join(t for _, t in r["flags"])))
    return "\n".join(L)


def main() -> None:
    import concurrent.futures as cf
    import multiprocessing as mp

    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--only", default="", help="object / action cells, comma separated")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--no-judges", action="store_true")
    a = ap.parse_args()
    out_dir = os.path.expanduser(a.out)
    os.makedirs(out_dir, exist_ok=True)
    if a.fresh:
        for f in os.listdir(out_dir):
            if f.endswith((".pkl", ".tmp")) or f == "text.pkl":
                os.remove(os.path.join(out_dir, f))
    only = {k for k in a.only.split(",") if k}
    hits, acts = presets_of()
    tasks = [("hit", k, sorted(v), out_dir) for k, v in sorted(hits.items()) if not only or k in only]
    tasks += [("act", k, sorted(v), out_dir) for k, v in sorted(acts.items()) if not only or k in only]
    known = set(lib.NAMES) | set(cells.ACTIONS) | {"knock_door"}
    lost = [(t[1], t[2]) for t in tasks if t[1] not in known]
    tasks = [t for t in tasks if t[1] in known]
    print(f"full eval: {sum(len(t[2]) for t in tasks)} presets on {len(tasks)} reference sets ({a.jobs} processes)", flush=True)
    paths = []
    # the biggest sets first; a worker that is killed fails the run instead of hanging it (run again: it resumes)
    with cf.ProcessPoolExecutor(a.jobs, mp_context=mp.get_context("fork"), initializer=fs._limit_memory) as pool:
        futs = {pool.submit(_job, t): t for t in tasks}
        for fut in cf.as_completed(futs):
            paths.append(fut.result())
            print(f"   measured {futs[fut][0]} {futs[fut][1]} ({len(paths)}/{len(tasks)})", flush=True)
    paths.sort()
    text = None
    tp = os.path.join(out_dir, "text.pkl")
    if not a.no_judges:
        os.environ["OMP_NUM_THREADS"] = str(a.jobs)
        got = embed_all(paths, a.jobs)
        if got:
            with open(tp, "wb") as fh:
                pickle.dump(got, fh)
        if not os.path.exists(tp):  # every set was embedded by an earlier run that died before the prompts
            for p in paths[:1]:
                os.remove(p[:-4] + ".emb.pkl")
            got = embed_all(paths, a.jobs)
            with open(tp, "wb") as fh:
                pickle.dump(got, fh)
        with open(tp, "rb") as fh:
            text = pickle.load(fh)
    jobs, embs = {}, {}
    for p in paths:
        with open(p, "rb") as fh:
            job = pickle.load(fh)
        for v in [job["real"]] + list(job["presets"].values()):
            v["emb"] = None  # the audio is not needed any more
        key = job["kind"] + ":" + job["key"]
        jobs[key] = job
        if not a.no_judges:
            with open(p[:-4] + ".emb.pkl", "rb") as fh:
                embs[key] = pickle.load(fh)
    glob = real_retrieval(jobs, embs) if embs else {"E": np.zeros((0, 512)), "group": [], "action": [], "rr_cell": {}, "rr_action": {}}
    if text:
        glob["names"], glob["T"] = text
    hyg, _ = ea.hygiene()
    rows = []
    for key, job in jobs.items():
        for name in job["presets"]:
            r = summarise(name, job, embs.get(key), glob, hyg)
            r["action"] = job["action"]
            rows.append(r)
    rows.sort(key=lambda r: (r["kind"] != "hit", r["ref_cell"], not r["own"], r["preset"]))
    print(table(rows), flush=True)
    for cell, names in lost:
        print(f"  no reference set: {', '.join(names)} (statistics of {cell}: not a fitted cell)")
    cats: dict = {}
    for r in rows:
        for c in {c for c, _ in r["flags"]}:
            cats.setdefault(c, []).append(r["preset"])
    own = [r for r in rows if r["own"] and not r["thin"]]
    print(f"\nfull eval: {len(rows)} sounds on {sum(j['ref']['n'] for j in jobs.values())} recordings of {len(jobs)} cells; "
          f"{sum(len(j['presets']) * j['ref']['n'] for j in jobs.values())} renders compared")
    print(f"flagged: {sum(bool(r['flags']) for r in rows)} of {len(rows)} sounds; of the {len(own)} with their own recordings from "
          f"3 sources or more: {sum(bool(r['flags']) for r in own)}")
    print("by cause (sounds): " + "; ".join(f"{c} {len(v)}" for c, v in sorted(cats.items(), key=lambda kv: -len(kv[1]))))
    st = _ST.get("why")
    if st:
        print("refdist: unavailable (" + st + ")")
    per = {}
    for key, job in jobs.items():
        per[key] = {"ref": job["ref"], "ids": job["real"]["ids"], "src": job["real"]["src"], "fold": job["real"]["fold"],
                    "real": job["real"]["desc"], "presets": {n: {"desc": v["desc"], "dist": v["dist"], "errors": v["errors"]}
                                                             for n, v in job["presets"].items()}}
    with open(os.path.join(out_dir, "eval_solids_full.json"), "w") as fh:
        json.dump({"rows": rows, "by_cause": cats, "per_recording": per, "min_sd": MIN_SD, "step": STEP, "z": Z, "thr": THR}, fh, indent=1,
                  default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))
    print(f"wrote {os.path.join(out_dir, 'eval_solids_full.json')}")


if __name__ == "__main__":
    main()
