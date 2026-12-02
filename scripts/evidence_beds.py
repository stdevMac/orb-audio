"""Evidence table of the v2 beds (P12, `orb.render.beds`): one row per bed, the stand-in as incumbent.

A bed has no prototypes, so each has the one row `proto` = `all`: the default render path
(`render_resolved_bed` of the bed at the default bed level, seeds 1000..).

Two phases, so the DSP runs in a pool on one thread each and the embeddings on several:

  audio   per bed: N_RENDER renders of the bed and as many of its stand-in (the old bed the
          resolver serves today, `resolve_table.tsv`), the hygiene battery (every bed level,
          plain and loop mode, the loop played twice) and the listening set. Kept per bed in
          --stage (resumable).
  score   CLAP / AST embeddings of the renders (cached by the audio bytes), the fused refdist
          distance per set of SET renders against the bed's reference class in the beds' own
          reference cache (`ORB_REFS_CACHE`, built by `beds_refs.py`: the place classes, clips
          with speech or music in them dropped), the judges, the TSV and a JSON with every raw
          number.

Every real clip of the class is used (no sampling). The real clips' judges come from the
cache's own embeddings (`embed.npz`: CLAP audio embedding and AST label probabilities of every
cached clip). The layer levels and spectra of a bed were fitted to the class median of the same
clips (`beds_fit.py`); the classes are too small for a held-out split, which the note says.

Judges: CLAP zero-shot top-1 over the 18 place prompts (PROMPTS); AST top-1 in the reference
class's AudioSet labels (`refmap.REF_CLASSES[ref].ast`). A bed is `best` = `engine` (its row
turns active) when its hygiene is ok, its fused distance is below the stand-in's, and it is not
below the stand-in on either judge (the beds brief: closer to the real place, not worse on the
judges). The tier is BRIEF-exit's, recorded as well.

    ORB_REFS_CACHE=~/orb-work/beds/refs/cache PYTHONPATH=src:scripts \\
        python scripts/evidence_beds.py audio --stage DIR [--listen DIR] [--jobs 3]
    ORB_REFS_CACHE=... PYTHONPATH=src:scripts python scripts/evidence_beds.py score --stage DIR \\
        --out evidence_beds.tsv [--noise-log noise.log] [--listen DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from multiprocessing import get_context

import numpy as np

SR = 48000
DUR = 10.0  # seconds per measured render (clip_for_embedding takes 10 s)
N_RENDER = 24  # renders per bed and per stand-in (seeds 1000..)
SET = 6  # renders per fused set (a calibrated floor size)
LEVELS = (None, "vlow", "low", "high", "vhigh")
H_SEEDS = 4
LOOP_DUR = 12.0  # the game runtime's bed length (eval_pack BED_DUR)
LISTEN_DUR = 30.0
LEVEL_BEDS = ("storm", "cafe", "city_night", "campfire", "workshop", "harbor")  # the four levels, listened to
RMS_TOL_DB = 0.5  # the bed level (0.08 RMS, as the old beds) within this
TIER = {"a_ratio": 1.25, "judge_pts": 0.10, "b_fused": 0.8}  # BRIEF-exit (provisional)
EMB_CACHE = os.path.expanduser("~/orb-work/beds/emb_cache")
COLS = ("engine", "preset", "proto", "ref_class", "n_real", "n_render", "fused", "floor", "ratio", "judge_render",
        "judge_real", "confused_with", "level_db", "peak", "hygiene", "incumbent", "inc_fused", "inc_judge", "tier",
        "best", "note")
PROMPTS = {
    "office_hvac": "the air conditioning hum of a quiet office",
    "server_room": "the loud fans of a server room",
    "airplane_cabin": "the engine drone inside an airplane cabin",
    "car_interior": "the road noise inside a moving car",
    "underwater": "the muffled sound underwater",
    "spaceship": "the hum inside a spaceship",
    "desert_wind": "wind blowing over a desert",
    "blizzard": "a howling blizzard",
    "cafe": "cups and cutlery in a cafe",
    "kitchen": "cooking in a kitchen",
    "workshop": "tools in a workshop",
    "subway": "a subway train running",
    "train_interior": "the rumble inside a train carriage",
    "harbor": "water and boats in a harbour",
    "storm": "a thunderstorm with heavy rain",
    "cave": "dripping water echoing in a cave",
    "city_night": "a city street at night",
    "campfire": "a crackling campfire",
}


def _rms(x) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=float) ** 2)))


def _db(v: float) -> float:
    return float(20 * np.log10(max(v, 1e-12)))


def _mono(x: np.ndarray, n: int | None = None) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x.mean(axis=1) if x.ndim == 2 else x
    if n is not None:
        x = np.r_[x, np.zeros(max(0, n - len(x)))][:n]
    return x


def _tx(character: str, dur: float, level=None):
    from orb.score import Texture

    return Texture(t=0.0, dur=dur, character=character, gain_db=0.0, level=level)


def bed_audio(name: str, dur: float, seed: int, level=None, loop: bool = False) -> np.ndarray:
    """The bed as `render_resolved_bed` renders it when its row is active (whatever the row says now)."""
    from orb.render import beds
    from orb.render.texture import _edge_fades

    tx = _tx(name, dur, level)
    n = max(1, int(dur * SR))
    out = beds.render(name, n, SR, seed=seed, level=level, loop=loop)
    mid = 0.5 * (out[:, 0] + out[:, 1])
    side = 0.5 * (out[:, 0] - out[:, 1]) * min(1.0, tx.width / 0.7)
    out = np.stack([mid + side, mid - side], axis=1)
    return out if loop else _edge_fades(out, SR)


def stand_in(name: str) -> str:
    from orb.render import resolve

    return resolve.table()[f"bed:{name}"].stand_in


def stand_in_audio(name: str, dur: float, seed: int, level=None, loop: bool = False) -> np.ndarray:
    from orb.render.texture import render_texture

    return render_texture(_tx(stand_in(name), dur, level), SR, seed=seed, loop=loop)


def ref_of(name: str, store) -> tuple[str | None, str]:
    from orb.eval.refmap import TEXTURE_REFS

    for r, m in TEXTURE_REFS.get(name, []):
        if store.has(r):
            return r, m
    return None, "-"


# -- phase 1: audio and hygiene ----------------------------------------------------


def _seam(x: np.ndarray) -> dict:
    """The loop played twice: clicks around the join, the join step against the typical step."""
    from orb.eval.quality import dc_and_clicks

    y = np.concatenate([x, x])
    j, w = len(x), int(0.25 * SR)
    q = dc_and_clicks(y[j - w : j + w], SR)
    d = float(np.abs(np.diff(x, axis=0)).mean())
    return {"clicks": int(q["n_clicks"]), "step": float(np.max(np.abs(x[0] - x[-1])) / max(d, 1e-12))}


def hygiene(name: str) -> dict:
    from orb.eval.quality import dc_and_clicks
    from orb.render import beds

    h = {"finite": True, "deterministic": True, "clicks": 0, "click_at": [], "dc": 0.0, "edge": 0.0,
         "rms_db": {}, "peak": {}, "knee_default": [], "knee_other": [], "seam_clicks": 0, "seam_at": [],
         "seam_step": 0.0, "events_on_seam": [], "sources_extra": [], "levels_differ": True}
    n, nl = int(LOOP_DUR * SR), int(LOOP_DUR * SR)
    g = int(beds.SEAM_GUARD * SR)
    layers = {}
    for lv in LEVELS:
        key = lv or "default"
        rms, pk = [], 0.0
        for s in range(H_SEEDS):
            b = beds.build(name, n, SR, seed=s, level=lv)
            a = bed_audio(name, LOOP_DUR, s, level=lv)
            if s == 0:
                h["deterministic"] &= bool(np.array_equal(a, bed_audio(name, LOOP_DUR, s, level=lv)))
                layers[key] = b.out / max(_rms(b.out), 1e-12)
            h["finite"] &= bool(np.isfinite(a).all())
            h["sources_extra"] += sorted(set(b.used) - beds.SOURCES[name])
            q = dc_and_clicks(a, SR)
            if q["n_clicks"]:
                h["clicks"] += int(q["n_clicks"])
                h["click_at"].append(f"{key}/seed{s}")
            h["dc"] = max(h["dc"], abs(float(q["dc"])))
            h["edge"] = max(h["edge"], float(np.abs(a[0]).max()), float(np.abs(a[-1]).max()))
            rms.append(_db(_rms(b.out)))
            p = float(np.abs(b.out).max())
            pk = max(pk, p)
            if p > beds.KNEE:
                # BRIEF-exit: no guard engaging at default and at +-1 sd (for a bed: the low and high levels)
                h["knee_default" if lv in (None, "low", "high") else "knee_other"].append(f"{key}/seed{s}")
            # loop mode at the runtime's length
            bl = beds.build(name, nl, SR, seed=s, level=lv, loop=True)
            x = bed_audio(name, LOOP_DUR, s, level=lv, loop=True)
            if s == 0:
                h["deterministic"] &= bool(np.array_equal(x, bed_audio(name, LOOP_DUR, s, level=lv, loop=True)))
            sm = _seam(x)
            if sm["clicks"]:
                h["seam_clicks"] += sm["clicks"]
                h["seam_at"].append(f"{key}/seed{s}")
            h["seam_step"] = max(h["seam_step"], sm["step"])
            evb = bl.ev
            if np.any(evb[:g]) or np.any(evb[-g:]):
                h["events_on_seam"].append(f"{key}/seed{s}")
        h["rms_db"][key] = [float(np.min(rms)), float(np.max(rms))]
        h["peak"][key] = pk
    # a level is a different sound, not a scaled copy: at the same RMS, each step away from the
    # previous one (vlow < low < default < high < vhigh) differs, and vlow differs clearly from vhigh
    order = ["vlow", "low", "default", "high", "vhigh"]
    diff = {f"{a}-{c}": float(_rms(layers[a] - layers[c])) for a, c in zip(order, order[1:])}
    diff["vlow-vhigh"] = float(_rms(layers["vlow"] - layers["vhigh"]))
    h["level_diff"] = diff
    h["levels_differ"] = min(v for k, v in diff.items() if k != "vlow-vhigh") > 0.02 and diff["vlow-vhigh"] > 0.05
    h["sources_extra"] = sorted(set(h["sources_extra"]))
    return h


def _wav(path: str, x: np.ndarray, note: list[str]) -> None:
    """float32 wav as rendered (the bed level, RMS 0.08); lowered only if a peak would pass 0.99."""
    from scipy.io import wavfile

    y = np.asarray(x, dtype=np.float64)
    pk = float(np.abs(y).max()) if y.size else 0.0
    if pk > 0.99:
        y = y * 0.99 / pk
        note.append(f"{os.path.basename(path)} lowered {_db(0.99 / pk):.1f} dB (peak)")
    wavfile.write(path, SR, y.astype(np.float32))


def real_listen(name: str, store, k: int = 3) -> list[dict]:
    """Up to k open-licence (FSD50K) clips of the bed's class, one per uploader group first. ESC-50
    clips are for analysis and judging only, so never in the listening set."""
    ref, _ = ref_of(name, store)
    if ref is None:
        return []
    cl = [dict(store.clips[c], idx=int(c)) for c in store.info(ref)["clips"]]
    cl = [c for c in cl if not c["key"].startswith("esc:")]
    out, seen = [], set()
    for c in cl:
        if c["group"] not in seen:
            out.append(c)
            seen.add(c["group"])
        if len(out) >= k:
            break
    return out


def audio_job(args) -> str:
    name, stage, listen = args
    npz, meta_p = os.path.join(stage, f"{name}.npz"), os.path.join(stage, f"{name}.json")
    if os.path.exists(npz) and os.path.exists(meta_p):
        return name
    from orb.eval.refdist import get_store
    from orb.fit import segment

    n = int(DUR * SR)
    levels, peaks, eng, inc = [], [], [], []
    for s in range(N_RENDER):
        y = bed_audio(name, DUR, 1000 + s)
        levels.append(_db(_rms(y)))
        peaks.append(float(np.abs(y).max()))
        eng.append(_mono(y, n).astype(np.float32))
        inc.append(_mono(stand_in_audio(name, DUR, 1000 + s), n).astype(np.float32))
    lis, lnote = [], []
    if listen:
        d = os.path.join(listen, name)
        os.makedirs(d, exist_ok=True)
        _wav(os.path.join(d, f"{name}_30s.wav"), bed_audio(name, LISTEN_DUR, 0), lnote)
        _wav(os.path.join(d, f"standin_{stand_in(name)}_30s.wav"), stand_in_audio(name, LISTEN_DUR, 0), lnote)
        x = bed_audio(name, LOOP_DUR, 0, loop=True)
        _wav(os.path.join(d, f"{name}_loop12s_x2.wav"), np.concatenate([x, x]), lnote)
        if name in LEVEL_BEDS:
            for lv in ("vlow", "low", "high", "vhigh"):
                _wav(os.path.join(d, f"{name}_level_{lv}_20s.wav"), bed_audio(name, 20.0, 0, level=lv), lnote)
        store = get_store()
        for c in real_listen(name, store):
            r = segment.load(c["path"], SR)
            r = r[: int(LISTEN_DUR * SR)]
            r = 0.08 * r / (_rms(r) + 1e-12)
            _wav(os.path.join(d, f"real_{c['key'].replace(':', '-').replace('.wav', '')}.wav"), r, lnote)
            lis.append({"key": c["key"], "license": c.get("license"), "group": c.get("group")})
    meta = {"bed": name, "stand_in": stand_in(name), "levels_db": levels, "peaks": peaks, "hygiene": hygiene(name),
            "listen_real": lis, "listen_note": lnote}
    tmp = npz + ".tmp.npz"
    np.savez(tmp, eng=np.stack(eng), inc=np.stack(inc))
    os.replace(tmp, npz)
    with open(meta_p, "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"{name}: audio done", flush=True)
    return name


# -- phase 2: embeddings, scores, the table -------------------------------------------


def embed_all(clips: list[np.ndarray]):
    """(AST label probabilities, CLAP audio embeddings) of every clip, cached by the audio bytes."""
    os.makedirs(EMB_CACHE, exist_ok=True)
    keys = [hashlib.sha1(np.ascontiguousarray(x, dtype=np.float32).tobytes()).hexdigest() for x in clips]
    todo = [i for i, k in enumerate(keys) if not os.path.exists(os.path.join(EMB_CACHE, k + ".npz"))]
    print(f"embedding {len(todo)} new clips ({len(clips) - len(todo)} cached)", flush=True)
    if todo:
        import torch
        from eval_refdist import CLAP_ID, ast_embed
        from transformers import ClapModel, ClapProcessor

        from orb.eval.refdist import clip_for_embedding

        torch.set_num_threads(min(4, int(os.environ.get("EMB_THREADS", "4"))))
        xs = [clip_for_embedding(clips[i], SR) for i in todo]
        _, P, _ = ast_embed(xs)
        model = ClapModel.from_pretrained(CLAP_ID).eval()
        proc = ClapProcessor.from_pretrained(CLAP_ID)
        C = []
        with torch.no_grad():
            for i in range(0, len(xs), 8):
                e = model.get_audio_features(**proc(audio=xs[i : i + 8], sampling_rate=SR, return_tensors="pt"))
                e = getattr(e, "pooler_output", e)
                C.append((e / e.norm(dim=-1, keepdim=True)).numpy())
        C = np.concatenate(C)
        for j, i in enumerate(todo):
            np.savez(os.path.join(EMB_CACHE, keys[i] + ".npz"), P=P[j].astype(np.float32), C=C[j].astype(np.float32))
    P, C = [], []
    for k in keys:
        with np.load(os.path.join(EMB_CACHE, k + ".npz")) as z:
            P.append(z["P"])
            C.append(z["C"])
    return np.array(P, np.float32), np.array(C, np.float32)


def text_embeddings() -> tuple[list[str], np.ndarray]:
    import torch
    from eval_refdist import CLAP_ID
    from transformers import ClapModel, ClapProcessor

    model = ClapModel.from_pretrained(CLAP_ID).eval()
    proc = ClapProcessor.from_pretrained(CLAP_ID)
    names = list(PROMPTS)
    with torch.no_grad():
        t = model.get_text_features(**proc(text=[PROMPTS[k] for k in names], return_tensors="pt", padding=True))
        t = getattr(t, "pooler_output", t)
    return names, (t / t.norm(dim=-1, keepdim=True)).numpy()


def _share(labels, want) -> float:
    return float(np.mean([t in want for t in labels])) if len(labels) else float("nan")


def _f(v, nd=3) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    return f"{v:.{nd}f}"


def hygiene_verdict(h: dict, noise_ok) -> str:
    why = []
    if not h["finite"]:
        why.append("non-finite")
    if not h["deterministic"]:
        why.append("not deterministic")
    if h["clicks"]:
        why.append(f"clicks {h['clicks']} ({', '.join(h['click_at'][:3])})")
    if h["seam_clicks"]:
        why.append(f"loop-join clicks {h['seam_clicks']} ({', '.join(h['seam_at'][:3])})")
    if h["events_on_seam"]:
        why.append(f"events on the loop seam ({', '.join(h['events_on_seam'][:3])})")
    if h["edge"] > 1e-3:
        why.append(f"edge sample {h['edge']:.2g}")
    if h["dc"] > 1e-3:
        why.append(f"dc {h['dc']:.2g}")
    if h["knee_default"]:
        why.append(f"soft cap engaged at the default/low/high level ({', '.join(h['knee_default'][:3])})")
    lo, hi = h["rms_db"]["default"]
    if abs(lo - _db(0.08)) > RMS_TOL_DB or abs(hi - _db(0.08)) > RMS_TOL_DB:
        why.append(f"level {lo:.1f}..{hi:.1f} dBFS (old beds {_db(0.08):.1f})")
    if h["sources_extra"]:
        why.append(f"sources outside the recipe's list: {h['sources_extra']}")
    if not h["levels_differ"]:
        why.append("bed levels do not change the content")
    if noise_ok is False:
        why.append("eval_noise not OK")
    return "ok" if not why else "fail:" + "; ".join(why)


def score_all(names: list[str], stage: str, noise_ok, noise_cues: dict) -> list[dict]:
    from orb.eval.refdist import distance, get_store
    from orb.eval.refmap import REF_CLASSES

    store = get_store()
    emb = store.embeddings()
    ast_names = json.load(open(store.cache / "ast_labels.json"))
    pnames, T = text_embeddings()
    outs = []
    for name in names:
        z = np.load(os.path.join(stage, f"{name}.npz"))
        meta = json.load(open(os.path.join(stage, f"{name}.json")))
        sets = {"bed": list(z["eng"]), "stand_in": list(z["inc"])}
        P, C = embed_all(sets["bed"] + sets["stand_in"])
        ctop = [pnames[i] for i in (C @ T.T).argmax(axis=1)]
        atop = [ast_names[i] for i in P.argmax(axis=1)]
        ref, match = ref_of(name, store)
        o = {"bed": name, "ref": ref, "match": match, "stand_in": meta["stand_in"], "meta": meta, "sets": {}}
        want_ast = set(REF_CLASSES[ref].ast) if ref else set()
        if ref:
            ids = [int(c) for c in store.info(ref)["clips"]]
            rc = [pnames[i] for i in (emb["clap"][ids] @ T.T).argmax(axis=1)]
            # only clips the AST pass reached: a NaN row's argmax is label 0 ("Speech"), not a judgement
            heard = [i for i in ids if np.isfinite(emb["probs"][i, 0])]
            ra = [ast_names[i] for i in emb["probs"][heard].argmax(axis=1)] if heard else []
            src = Counter(store.clips[c]["key"].split(":", 1)[0] for c in ids)
            o["real"] = {"n": len(ids), "ast_n": len(heard), "clap": _share(rc, {name}), "ast": _share(ra, want_ast),
                         "clap_labels": dict(Counter(rc)), "ast_top": Counter(ra).most_common(3)}
            lab = "+".join(REF_CLASSES[ref].fsd) if REF_CLASSES[ref].fsd else "+".join(REF_CLASSES[ref].esc)
            o["ref_class"] = (f"{ref} [{'exact' if match == 'E' else 'near'}] "
                              f"({', '.join(f'{k} {v}' for k, v in sorted(src.items()))}; {lab}; speech/music clips dropped)")
        else:
            o["real"] = {"n": 0, "clap": float("nan"), "ast": None, "clap_labels": {}, "ast_top": []}
            o["ref_class"] = "-"
        off = 0
        for k, xs in sets.items():
            ii = list(range(off, off + len(xs)))
            off += len(xs)
            cl = [ctop[j] for j in ii]
            wrong = Counter(t for t in cl if t != name)
            conf = wrong.most_common(1)[0] if wrong else None
            r = {"n": len(ii), "clap": _share(cl, {name}), "ast": _share([atop[j] for j in ii], want_ast) if ref else None,
                 "confused": [conf[0], conf[1] / len(ii)] if conf else None,
                 "confused_real": (o["real"]["clap_labels"].get(conf[0], 0) / max(o["real"]["n"], 1)) if conf and ref else None,
                 "clap_labels": dict(Counter(cl)), "ast_top": Counter(atop[j] for j in ii).most_common(3),
                 "fused_sets": [], "floor": None, "fused": None}
            if ref:
                for s in range(len(ii) // SET):
                    jj = ii[s * SET : (s + 1) * SET]
                    d = distance([xs[j - ii[0]] for j in jj], ref, SR, store=store, embeddings={"clap": C[jj]})
                    r["fused_sets"].append(d.get("fused"))
                    r["floor"] = d.get("fused_real")
                fs = [v for v in r["fused_sets"] if v is not None]
                r["fused"] = float(np.median(fs)) if fs else None
            o["sets"][k] = r
        h = meta["hygiene"]
        cue_bad = [c for c in noise_cues.get(name, []) if c]
        o["hygiene"] = hygiene_verdict(h, noise_ok)
        if cue_bad and o["hygiene"] == "ok":
            o["hygiene"] = "fail:eval_noise " + ", ".join(cue_bad)
        e, rl, c = o["sets"]["bed"], o["real"], o["sets"]["stand_in"]
        ratio = e["fused"] / e["floor"] if ref and e["fused"] is not None and e["floor"] else None
        o["ratio"] = ratio
        judge_ok = bool(ref) and e["clap"] >= rl["clap"] - TIER["judge_pts"]
        ast_ok = bool(ref) and rl["ast"] is not None and e["ast"] >= rl["ast"] - TIER["judge_pts"]
        conf_ok = e["confused"] is None or (e["confused_real"] is not None and e["confused"][1] <= e["confused_real"])
        if o["hygiene"] != "ok":
            tier = "F"
        elif ratio is not None and ratio <= TIER["a_ratio"] and judge_ok and ast_ok:
            tier = "A"
        elif e["fused"] is not None and e["fused"] < TIER["b_fused"] and conf_ok:
            tier = "B"
        else:
            tier = "C"
        o["tier"] = tier
        closer = ref is not None and e["fused"] is not None and c["fused"] is not None and e["fused"] < c["fused"]
        clap_ge = e["clap"] >= c["clap"]
        ast_ge = e["ast"] is None or c["ast"] is None or e["ast"] >= c["ast"]
        why = []
        if o["hygiene"] != "ok":
            why.append("hygiene fails")
        if ref is None:
            why.append("no real reference: cannot be shown closer to the place than its stand-in")
        elif not closer:
            why.append(f"not closer than the stand-in (fused {_f(e['fused'])} vs {_f(c['fused'])})")
        if not clap_ge:
            why.append(f"CLAP judge below the stand-in ({_f(e['clap'], 2)} vs {_f(c['clap'], 2)})")
        if not ast_ge:
            why.append(f"AST judge below the stand-in ({_f(e['ast'], 2)} vs {_f(c['ast'], 2)})")
        o["best"] = "engine" if not why else "incumbent"
        o["why_not"] = why
        note = []
        if match == "N":
            note.append(f"no exact class with enough clean clips: near class '{ref}'")
        if ref is None:
            note.append("no reference class with open recordings: fused / floor / AST judge not computable, tier capped at C")
        else:
            note.append("fused per set " + "/".join(_f(v) for v in e["fused_sets"]))
            note.append(f"AST judge {_f(e['ast'], 2)} vs real {_f(rl['ast'], 2)} (real over {rl['ast_n']}/{rl['n']} clips "
                        f"with AST rows), stand-in {_f(c['ast'], 2)}")
            note.append("layers fitted to the class median of the same clips (no held-out split)")
        if tier in ("B", "C"):
            na = []
            if ratio is None or ratio > TIER["a_ratio"]:
                na.append(f"fused/floor {_f(ratio, 2)} > {TIER['a_ratio']}")
            if not judge_ok:
                na.append(f"CLAP {_f(e['clap'], 2)} < real {_f(rl['clap'], 2)} - {TIER['judge_pts']}")
            if not ast_ok:
                na.append(f"AST {_f(e['ast'], 2)} < real {_f(rl['ast'], 2)} - {TIER['judge_pts']}")
            note.append("not A: " + ", ".join(na))
        if tier == "C":
            nb = []
            if e["fused"] is None or e["fused"] >= TIER["b_fused"]:
                nb.append(f"fused {_f(e['fused'])} >= {TIER['b_fused']}")
            if not conf_ok:
                nb.append(f"CLAP hears '{e['confused'][0]}' on {_f(e['confused'][1], 2)} of renders vs "
                          f"{_f(e['confused_real'], 2)} of real clips")
            note.append("not B: " + ", ".join(nb))
        if e["confused"]:
            note.append(f"real clips on '{e['confused'][0]}' {_f(e['confused_real'], 2)}" if ref else "")
        if why:
            note.append("stays candidate: " + "; ".join(why))
        if h["knee_other"]:
            note.append(f"soft cap engaged off the default level: {', '.join(h['knee_other'][:4])}")
        note.append(f"loop seam step max {h['seam_step']:.1f}x typical")
        o["note"] = " | ".join(t for t in note if t)
        o["level_db"], o["peak"] = float(np.median(meta["levels_db"])), float(np.max(meta["peaks"]))
        outs.append(o)
        print(f"{name}: ref {ref} fused {_f(e['fused'])} floor {_f(e['floor'])} stand-in {_f(c['fused'])} "
              f"clap {_f(e['clap'], 2)}/{_f(c['clap'], 2)}/{_f(rl['clap'], 2)} ast {_f(e['ast'], 2)}/{_f(c['ast'], 2)}/"
              f"{_f(rl['ast'], 2)} tier {tier} best {o['best']} {o['hygiene']}", flush=True)
    return outs


def row(o: dict) -> list[str]:
    e, rl, c = o["sets"]["bed"], o["real"], o["sets"]["stand_in"]
    conf = f"{e['confused'][0]} {e['confused'][1]:.2f}" if e["confused"] else "-"
    return ["beds", o["bed"], "all", o["ref_class"], str(rl["n"]) if o["ref"] else "-", str(e["n"]), _f(e["fused"]),
            _f(e["floor"]), _f(o["ratio"], 2), _f(e["clap"], 2), _f(rl["clap"], 2), conf, f"{o['level_db']:.1f}",
            f"{o['peak']:.3f}", o["hygiene"], f"bed:{o['stand_in']}", _f(c["fused"]), _f(c["clap"], 2), o["tier"],
            o["best"], o["note"].replace("\t", " ")]


def noise_by_bed(path: str | None) -> tuple[bool | None, dict]:
    """eval_noise's verdict, and per bed the problem lines of its bed/<name> cues."""
    if not path:
        return None, {}
    txt = open(path).read()
    per: dict = {}
    for ln in txt.splitlines():
        s = ln.strip()
        if s.startswith("bed/") and s.split()[0].endswith(":"):  # a problem line, not a table row
            per.setdefault(s.split()[0][4:-1].replace("_default", ""), []).append(s)
    return "targets: OK" in txt, per


def write_feedback(listen: str, outs: list[dict]) -> None:
    lines = ["# Beds (P12): listening set", "",
             "Prepared only: nobody runs a listening test without the user. Audio is never committed.", "",
             "Per bed, in `<bed>/`:", "",
             "- `<bed>_30s.wav`: the new bed, 30 s at the normal bed level (RMS 0.08, as every bed leaves the renderer)",
             "- `standin_<old bed>_30s.wav`: the old bed the resolver serves for it today",
             "- `real_*.wav`: up to 3 real recordings of the reference class (FSD50K, open licences; ESC-50 clips are",
             "  for measurement only and are not here), cut to 30 s and set to the same RMS",
             "- `<bed>_loop12s_x2.wav`: the 12 s game loop played twice end to end (the join is at 12 s)",
             f"- for {', '.join(LEVEL_BEDS)}: `<bed>_level_<vlow|low|high|vhigh>_20s.wav`, the four bed levels",
             "  (content only: the planner's bed gain, -12 / -6 / +6 / +12 dB, is not applied here, so the",
             "  difference you hear is what the level changes in the place itself)", "",
             "What to listen for: does it sound like the place; anything that sounds like a voice, a crowd, an",
             "animal or music (none should be there); clicks; the loop join; an event that repeats too often.", "",
             "| bed | tier | best | fused (stand-in) | CLAP judge bed / stand-in / real | your notes |",
             "|---|---|---|---|---|---|"]
    for o in outs:
        e, c = o["sets"]["bed"], o["sets"]["stand_in"]
        lines.append(f"| {o['bed']} | {o['tier']} | {o['best']} | {_f(e['fused'])} ({_f(c['fused'])}) | "
                     f"{_f(e['clap'], 2)} / {_f(c['clap'], 2)} / {_f(o['real']['clap'], 2)} |  |")
    lines += ["", "## Real clips used", ""]
    for o in outs:
        for r in o["meta"]["listen_real"]:
            lines.append(f"- {o['bed']}: `{r['key']}` ({r['license']})")
        for t in o["meta"]["listen_note"]:
            lines.append(f"  - {o['bed']}: {t}")
    with open(os.path.join(listen, "FEEDBACK.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


def main() -> None:
    from orb.render import beds

    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("audio", "score"))
    ap.add_argument("beds", nargs="*")
    ap.add_argument("--stage", required=True)
    ap.add_argument("--listen", default=None)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--noise-log", default=None, help="eval_noise output on this tree (the noise gate)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    names = a.beds or list(beds.RECIPES)
    os.makedirs(a.stage, exist_ok=True)
    if a.phase == "audio":
        with get_context("fork").Pool(a.jobs) as pool:
            for _ in pool.imap_unordered(audio_job, [(nm, a.stage, a.listen) for nm in names]):
                pass
        print("audio: all done", flush=True)
        return
    noise_ok, cues = noise_by_bed(a.noise_log)
    outs = score_all(names, a.stage, noise_ok, cues)
    out = a.out or os.path.join(a.stage, "evidence_beds.tsv")
    with open(out, "w") as fh:
        fh.write("\t".join(COLS) + "\n")
        for o in outs:
            fh.write("\t".join(row(o)) + "\n")
    with open(os.path.splitext(out)[0] + ".json", "w") as fh:
        json.dump(outs, fh, indent=1, default=float)
    if a.listen:
        write_feedback(a.listen, outs)
    t = Counter(o["tier"] for o in outs)
    act = [o["bed"] for o in outs if o["best"] == "engine"]
    print(f"tiers: {dict(sorted(t.items()))}; active ({len(act)}): {','.join(act)}")
    print("candidate: " + ", ".join(f"{o['bed']} ({'; '.join(o['why_not'])})" for o in outs if o["best"] != "engine"))


if __name__ == "__main__":
    main()
