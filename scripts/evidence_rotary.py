"""Evidence table of the rotary engine (the engines' exit brief): one row per preset.

The rotary presets have no prototypes (one parameter set per family, instances drawn by
`vary` and the seed), so every preset has the one row `proto` = `all`: the default render
path, `rotary.render(family, n, sr, rng)` (ramp "auto", level 1, vary 1).

Two phases, so the DSP runs in a pool on one thread each and the embeddings on several:

  audio   per family: N_RENDER engine renders and as many of every comparator of
          `eval_rotary.COMPARE` (the hand-written role that covers the sound, and the
          fitcore bed where there is one), every real clip of the family (fit and held-out
          uploaders: the CLAP judge has never seen them, so all are used), the hygiene
          battery and the listening set. Kept per family in --stage (resumable).
  score   CLAP / AST embeddings (eval_rotary's cache), the fused refdist distance per set of
          SET renders against the family's reference class with every fitted clip removed
          (as eval_rotary: floors and ceilings are the full class's), the judges, tiers,
          the TSV and a JSON with every raw number.

Columns as in the brief. `fused` is the median over the N_RENDER / SET disjoint sets of the
set distance (refdist's ranking score is a set distance; its floor is taken at the set's
size), `floor` is refdist's `fused_real` for the same set size (held-out real clips of the
class against the rest, signal floor over held-out splits, CLAP floor leave-one-out), so
`ratio` = fused / floor. The judge is CLAP zero-shot top-1 over the 14 rotary prompts (as
eval_rotary); the AST judge (top-1 in the reference class's AudioSet labels) is in the note
and in the JSON and counts for tier A as well.

    PYTHONPATH=src:scripts python scripts/evidence_rotary.py audio --stage DIR [--listen DIR] [--jobs 3]
    PYTHONPATH=src:scripts python scripts/evidence_rotary.py score --stage DIR --out evidence_rotary.tsv \
        [--eval eval.json] [--noise-log gate_noise.log] [--listen DIR]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from multiprocessing import get_context

import numpy as np

from eval_rotary import (COMPARE, DUR, PROMPTS, _fit, comparator_audio, embed_all, excluding_store, fitted_ids, pick,
                         real_clip)
from orb.fit import SR
from orb.fit import rotary as R
from orb.render.engines import rotary as E

N_RENDER = 24  # renders per preset and per comparator (seeds 1000..; the first SET are eval_rotary's)
SET = 8  # renders per fused set (eval_rotary's N_SYN)
VARY = (0.0, 1.0, 2.0)  # centre, default, the spread's +-1 sd draws (vary 2: 0.5 * vary * sd * N(0,1))
H_SEEDS = 8
H_RAMPS = ("auto", "steady", "start_stop", "rev")
DEFAULT_RAMPS = ("auto", "steady")  # the default path: the peak / guard rule applies here
TIER = {"a_ratio": 1.25, "judge_pts": 0.10, "b_fused": 0.8}  # provisional (brief)
COLS = ("engine", "preset", "proto", "ref_class", "n_real", "n_render", "fused", "floor", "ratio", "judge_render",
        "judge_real", "confused_with", "level_db", "peak", "hygiene", "incumbent", "inc_fused", "inc_judge", "tier",
        "best", "note")


def _rms(x) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=float) ** 2)))


def _db(v: float) -> float:
    return float(20 * np.log10(max(v, 1e-12)))


# -- phase 1: audio and hygiene (one family per worker) ----------------------------------


def hygiene(fam: str) -> dict:
    """Clicks (dc_and_clicks, every render), first / last sample, DC, determinism, the peak
    and whether the ceiling's static gain engaged, at vary 0 / 1 / 2 over seeds and ramps;
    the stop tail (the machine switched off falls to silence, no hiss left)."""
    from orb.eval.quality import dc_and_clicks

    n = 4 * SR
    k = int(0.0005 * SR)
    h = {"finite": True, "deterministic": True, "clicks": 0, "click_at": [], "dc": 0.0, "edge": 0.0,
         "edge_step_dbfs": -240.0, "peak": {}, "guard_default": [], "guard_other": []}
    for v in VARY:
        pk = {}
        for ramp in H_RAMPS:
            for s in range(H_SEEDS):
                a = E.render(fam, n, SR, np.random.default_rng(s), ramp=ramp, vary=v)
                if s < 2:
                    b = E.render(fam, n, SR, np.random.default_rng(s), ramp=ramp, vary=v)
                    h["deterministic"] &= bool(np.array_equal(a, b))
                h["finite"] &= bool(np.isfinite(a).all())
                q = dc_and_clicks(a, SR)
                if q["n_clicks"]:
                    h["clicks"] += int(q["n_clicks"])
                    h["click_at"].append(f"{ramp}/vary{v:g}/seed{s}")
                h["dc"] = max(h["dc"], abs(float(q["dc"])))
                h["edge"] = max(h["edge"], float(np.abs(a[0]).max()), float(np.abs(a[-1]).max()))
                h["edge_step_dbfs"] = max(h["edge_step_dbfs"], _db(float(max(np.abs(a[:k]).max(), np.abs(a[-k:]).max()))))
                p = float(np.abs(a).max())
                pk[ramp] = max(pk.get(ramp, 0.0), p)
                if p >= E.CEILING * (1.0 - 1e-9):
                    h["guard_default" if ramp in DEFAULT_RAMPS else "guard_other"].append(f"{ramp}/vary{v:g}/seed{s}")
        h["peak"][f"{v:g}"] = pk
    y = E.render(fam, n, SR, np.random.default_rng(0), ramp="start_stop", vary=0.0).mean(axis=1)
    h["stop_tail_db"] = _db(_rms(y[-n // 20 :]) / (_rms(y[n // 3 : n // 2]) + 1e-12))
    return h


def _wav(path: str, x: np.ndarray, note: list[str]) -> None:
    """float32 wav at half the reference level (RMS 0.05); lowered further only if a real
    clip's peak would pass 0.99 (said in the index)."""
    from scipy.io import wavfile

    y = 0.5 * np.asarray(x, dtype=np.float64)
    pk = float(np.abs(y).max()) if y.size else 0.0
    if pk > 0.99:
        y *= 0.99 / pk
        note.append(f"{os.path.basename(path)} lowered {_db(0.99 / pk):.1f} dB (peak)")
    wavfile.write(path, SR, y.astype(np.float32))


def audio_job(args) -> str:
    fam, stage, listen = args
    npz, meta_p = os.path.join(stage, f"{fam}.npz"), os.path.join(stage, f"{fam}.json")
    if os.path.exists(npz) and os.path.exists(meta_p):
        return fam
    n = int(DUR * SR)
    arr, levels, peaks = {}, [], []
    ldir = os.path.join(listen, fam) if listen else None
    lnote: list[str] = []
    if ldir:
        os.makedirs(ldir, exist_ok=True)
    eng = []
    for s in range(N_RENDER):
        y = E.render(fam, n, SR, np.random.default_rng(1000 + s))  # the default render path, stereo
        levels.append(_db(_rms(y)))
        peaks.append(float(np.abs(y).max()))
        eng.append(_fit(y, n).astype(np.float32))  # = eval_rotary.engine_audio (mono), same cache key
        if ldir and s < 3:
            _wav(os.path.join(ldir, f"engine_seed{1000 + s}.wav"), y, lnote)
    arr["eng"] = np.stack(eng)
    comps = COMPARE[fam][1]
    for i, spec in enumerate(comps):
        xs = [np.asarray(comparator_audio(spec, n, 1000 + s), dtype=np.float32) for s in range(N_RENDER)]
        arr[f"c{i}"] = np.stack(xs)
        if ldir:
            _wav(os.path.join(ldir, f"incumbent_{spec.replace(':', '-')}_seed1000.wav"), xs[0], lnote)
    fit, held = R.split(fam)
    clips = fit + held
    for i, c in enumerate(clips):
        arr[f"r{i}"] = real_clip(c).astype(np.float32)
    lis = []
    if ldir:
        for c in pick(held if held else fit, 3):
            _wav(os.path.join(ldir, f"real_{c['id']}.wav"), real_clip(c), lnote)
            lis.append({"id": str(c["id"]), "uploader": c.get("uploader"), "license": c.get("license"),
                        "side": "held-out" if held else "fit (no held-out set)"})
    meta = {"family": fam, "comparators": comps, "n_real_clips": len(clips), "n_fit": len(fit), "n_held": len(held),
            "real_ids": [str(c["id"]) for c in clips], "levels_db": levels, "peaks": peaks, "hygiene": hygiene(fam),
            "listen_real": lis, "listen_note": lnote, "thin": bool(R.is_thin(fam))}
    tmp = npz + ".tmp.npz"
    np.savez(tmp, **arr)
    os.replace(tmp, npz)
    with open(meta_p, "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"{fam}: audio done ({len(clips)} real clips)", flush=True)
    return fam


# -- phase 2: scores, tiers, the table ----------------------------------------------------


def _share(labels, want) -> float:
    return float(np.mean([t in want for t in labels])) if len(labels) else float("nan")


def _f(v, nd=3) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    return f"{v:.{nd}f}"


def score_family(fam: str, stage: str, ev: dict, noise_ok: bool | None) -> dict:
    from orb.eval.refdist import distance
    from orb.eval.refmap import REF_CLASSES

    z = np.load(os.path.join(stage, f"{fam}.npz"))
    meta = json.load(open(os.path.join(stage, f"{fam}.json")))
    sets = {"engine": list(z["eng"])}
    for i, spec in enumerate(meta["comparators"]):
        sets[spec] = list(z[f"c{i}"])
    real = [z[f"r{i}"] for i in range(meta["n_real_clips"])]
    flat, where = [], []
    for k, xs in sets.items():
        flat += xs
        where += [k] * len(xs)
    flat += real
    where += ["real"] * len(real)
    A, C, top, ctop = embed_all(flat)
    idx = {k: [j for j, w in enumerate(where) if w == k] for k in list(sets) + ["real"]}
    ref = COMPARE[fam][0]
    store = excluding_store(ref, fitted_ids(fam)) if ref else None
    ast_labels = set(REF_CLASSES[ref].ast) if ref else set()
    out = {"family": fam, "ref": ref, "sets": {}, "meta": meta}
    real_clap = [ctop[j] for j in idx["real"]]
    real_ast = [top[j] for j in idx["real"]]
    out["real"] = {"n": len(real), "clap": _share(real_clap, {fam}), "ast": _share(real_ast, ast_labels) if ref else None,
                   "clap_labels": dict(Counter(real_clap)), "ast_top": Counter(real_ast).most_common(3)}
    for k in sets:
        ii = idx[k]
        cl = [ctop[j] for j in ii]
        wrong = Counter(t for t in cl if t != fam)
        conf = wrong.most_common(1)[0] if wrong else None
        r = {"n": len(ii), "clap": _share(cl, {fam}), "ast": _share([top[j] for j in ii], ast_labels) if ref else None,
             "confused": [conf[0], conf[1] / len(ii)] if conf else None,
             "confused_real": float(np.mean([t == conf[0] for t in real_clap])) if conf and real_clap else None,
             "clap_labels": dict(Counter(cl)), "ast_top": Counter(top[j] for j in ii).most_common(3),
             "fused_sets": [], "floor": None}
        if ref:
            for s in range(len(ii) // SET):
                jj = ii[s * SET : (s + 1) * SET]
                d = distance([flat[j] for j in jj], ref, SR, store=store, embeddings={"clap": C[jj], "ast": A[jj]})
                r["fused_sets"].append(d.get("fused"))
                r["floor"] = d.get("fused_real")
            fs = [v for v in r["fused_sets"] if v is not None]
            r["fused"] = float(np.median(fs)) if fs else None
        else:
            r["fused"] = None
        out["sets"][k] = r
    if ref:
        info = store.info(ref)
        src = Counter(store.clips[c]["key"].split(":", 1)[0] for c in info["clips"])
        rc = REF_CLASSES[ref]
        lab = "+".join(rc.fsd) if rc.fsd else ("esc:" + "+".join(rc.esc) if rc.esc else "tags")
        out["n_ref"] = int(info["n_clips"])
        out["ref_class"] = f"{ref} ({', '.join(f'{k} {v}' for k, v in sorted(src.items()))}; {lab}; fit clips excluded: {store.n_excluded})"
    # hygiene
    h = meta["hygiene"]
    why = []
    if not h["finite"]:
        why.append("non-finite")
    if not h["deterministic"]:
        why.append("not deterministic")
    if h["clicks"]:
        why.append(f"clicks {h['clicks']} ({', '.join(h['click_at'][:3])})")
    if h["edge"] > 1e-3:
        why.append(f"edge sample {h['edge']:.2g}")
    if h["dc"] > 1e-3:
        why.append(f"dc {h['dc']:.2g}")
    if h["guard_default"]:
        why.append(f"ceiling gain engaged ({', '.join(h['guard_default'][:3])})")
    hit = [1000 + s for s, p in enumerate(meta["peaks"]) if p >= E.CEILING * (1.0 - 1e-9)]
    if hit:
        why.append(f"ceiling gain engaged on {len(hit)} of the {len(meta['peaks'])} table renders (seeds {hit[:3]})")
    pk_def = max(max(p.get(r, 0.0) for r in DEFAULT_RAMPS) for p in h["peak"].values())
    if pk_def > E.CEILING:
        why.append(f"peak {pk_def:.3f}")
    if not h["stop_tail_db"] <= -40.0:
        why.append(f"stop tail {h['stop_tail_db']:.1f} dB")
    if noise_ok is False:
        why.append("eval_noise not OK")
    out["hygiene"] = "ok" if not why else "fail:" + "; ".join(why)
    out["peak_default_path"] = pk_def
    # tier
    e = out["sets"]["engine"]
    rl = out["real"]
    inc = next((k for k in meta["comparators"] if k.startswith("role:")), meta["comparators"][0] if meta["comparators"] else None)
    out["incumbent"] = inc
    ratio = e["fused"] / e["floor"] if ref and e["fused"] is not None and e["floor"] else None
    out["ratio"] = ratio
    judge_ok = e["clap"] >= rl["clap"] - TIER["judge_pts"] if np.isfinite(rl["clap"]) else False
    ast_ok = (e["ast"] >= rl["ast"] - TIER["judge_pts"]) if ref and rl["ast"] is not None else False
    conf_ok = e["confused"] is None or (e["confused_real"] is not None and e["confused"][1] <= e["confused_real"])
    if out["hygiene"] != "ok":
        tier = "F"
    elif ratio is not None and ratio <= TIER["a_ratio"] and judge_ok and ast_ok:
        tier = "A"
    elif e["fused"] is not None and e["fused"] < TIER["b_fused"] and conf_ok:
        tier = "B"
    else:
        tier = "C"
    out["tier"] = tier
    out["judge_ok"], out["ast_ok"], out["conf_ok"] = judge_ok, ast_ok, conf_ok
    beats = []
    for k in meta["comparators"]:
        c = out["sets"][k]
        closer = e["fused"] is not None and c["fused"] is not None and e["fused"] < c["fused"]
        ast_ge = e["ast"] is None or c["ast"] is None or e["ast"] >= c["ast"]
        beats.append(bool(closer and e["clap"] >= c["clap"] and ast_ge))
    if tier in ("A", "B") and all(beats):
        best = "engine"
    elif inc:
        best = "incumbent"
    else:
        best = "none"
    out["best"] = best
    # note
    note = []
    if meta["thin"]:
        note.append("thin family (fewer than 3 uploaders or no held-out set): listed, not counted by the eval")
    if not ref:
        note.append("no reference class with enough open recordings: fused / floor / AST judge not computable, tier capped at C")
    if ref:
        note.append("fused per set " + "/".join(_f(v) for v in e["fused_sets"]))
        note.append(f"AST judge {_f(e['ast'], 2)} vs real {_f(rl['ast'], 2)}"
                    + (f", incumbent {_f(out['sets'][inc]['ast'], 2)}" if inc else ""))
    note.append(f"judge_real over all {rl['n']} family clips (fit {meta['n_fit']} + held {meta['n_held']})")
    if e["confused"]:
        note.append(f"real clips on '{e['confused'][0]}' {_f(e['confused_real'], 2)}")
    for k in meta["comparators"]:
        if k != inc:
            c = out["sets"][k]
            note.append(f"also {k}: fused {_f(c['fused'])} judge {_f(c['clap'], 2)}")
    if tier in ("A", "B") and best != "engine" and inc:
        note.append("engine not closer than the incumbent on fused, or worse on the judge")
    if h["guard_other"]:
        note.append(f"ceiling gain engaged off the default path: {', '.join(h['guard_other'][:3])}")
    r = ev.get(fam)
    if r:
        note.append(f"eval_rotary fails {len(r['fails'])}: " + "; ".join(r["fails"]))
    out["note"] = " | ".join(note)
    lv = meta["levels_db"]
    out["level_db"], out["peak"] = float(np.median(lv)), float(np.max(meta["peaks"]))
    return out


def row(o: dict) -> list[str]:
    e, rl = o["sets"]["engine"], o["real"]
    inc = o["incumbent"]
    c = o["sets"].get(inc) if inc else None
    conf = f"{e['confused'][0]} {e['confused'][1]:.2f}" if e["confused"] else "-"
    return ["rotary", o["family"], "all", o.get("ref_class", "-"), str(o.get("n_ref", "-")), str(e["n"]), _f(e["fused"]),
            _f(e["floor"]), _f(o["ratio"], 2), _f(e["clap"], 2), _f(rl["clap"], 2), conf, f"{o['level_db']:.1f}",
            f"{o['peak']:.3f}", o["hygiene"], inc or "-", _f(c["fused"]) if c else "-", _f(c["clap"], 2) if c else "-",
            o["tier"], o["best"], o["note"].replace("\t", " ")]


def write_index(listen: str, outs: list[dict]) -> None:
    lines = ["# Rotary engine: listening set (exit evidence)", "",
             "Per preset: 3 engine renders (default render path, seeds 1000-1002, stereo), 3 real clips of the",
             "family (held-out uploaders where there are any; open licences), and one render of each incumbent.",
             "All at half the reference level (RMS 0.05), float32; a clip lowered for its peak is said below.",
             "Prepared only: nobody runs a listening test without the user.", ""]
    for o in outs:
        m, e = o["meta"], o["sets"]["engine"]
        lines.append(f"## {o['family']}  (tier {o['tier']}, best {o['best']})")
        lines.append(f"fused {_f(e['fused'])} (real floor {_f(e['floor'])}), CLAP judge {_f(e['clap'], 2)} "
                     f"(real {_f(o['real']['clap'], 2)}), hygiene {o['hygiene']}")
        d = os.path.join(listen, o["family"])
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            lines.append(f"- `{o['family']}/{f}`")
        for c in m["listen_real"]:
            lines.append(f"  - real {c['id']}: {c['side']}, licence {c['license']}")
        for t in m["listen_note"]:
            lines.append(f"  - {t}")
        lines.append("")
    with open(os.path.join(listen, "index.md"), "w") as fh:
        fh.write("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("audio", "score"))
    ap.add_argument("families", nargs="*")
    ap.add_argument("--stage", required=True)
    ap.add_argument("--listen", default=None)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--eval", default=None, help="eval_rotary JSON: its failed targets go in the note")
    ap.add_argument("--noise-log", default=None, help="eval_noise output on this tree (the noise gate)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from orb.render.fits import rotary as fits

    fams = a.families or [f for f in COMPARE if f in fits.NAMES]
    os.makedirs(a.stage, exist_ok=True)
    if a.phase == "audio":
        with get_context("fork").Pool(a.jobs) as pool:
            for f in pool.imap_unordered(audio_job, [(f, a.stage, a.listen) for f in fams]):
                pass
        print("audio: all done", flush=True)
        return
    ev = {r["family"]: r for r in json.load(open(a.eval))} if a.eval else {}
    noise_ok = ("targets: OK" in open(a.noise_log).read()) if a.noise_log else None
    outs = []
    for fam in fams:
        o = score_family(fam, a.stage, ev, noise_ok)
        outs.append(o)
        e = o["sets"]["engine"]
        chk = ev.get(fam, {}).get("fused", {}).get("engine")
        print(f"{fam}: fused {_f(e['fused'])} sets {e['fused_sets']} (eval set {chk}) floor {_f(e['floor'])} "
              f"judge {_f(e['clap'], 2)}/{_f(o['real']['clap'], 2)} tier {o['tier']} best {o['best']} {o['hygiene']}", flush=True)
    out = a.out or os.path.join(a.stage, "evidence_rotary.tsv")
    with open(out, "w") as fh:
        fh.write("\t".join(COLS) + "\n")
        for o in outs:
            fh.write("\t".join(row(o)) + "\n")
    with open(os.path.splitext(out)[0] + ".json", "w") as fh:
        json.dump(outs, fh, indent=1, default=float)
    if a.listen:
        write_index(a.listen, outs)
    tiers = Counter(o["tier"] for o in outs)
    print("tiers: " + ", ".join(f"{t} {tiers.get(t, 0)}" for t in "ABCF"))
    print("best: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(o["best"] for o in outs).items())))
    print(f"wrote {out}")


if __name__ == "__main__":
    sys.exit(main())
