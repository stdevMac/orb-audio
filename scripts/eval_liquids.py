"""Evaluate the liquids engine against real recordings, the hand-written roles
and the fitcore presets, leaving one group of uploaders out at a time.

    PYTHONPATH=src:scripts python scripts/eval_liquids.py --stage folds [--family pour ...] [--jobs 4]
    PYTHONPATH=src:scripts python scripts/eval_liquids.py --stage judge      # CLAP / AST / refdist
    PYTHONPATH=src:scripts taskset -c 3 python scripts/eval_liquids.py --stage cost   # one core
    PYTHONPATH=src:scripts python scripts/eval_liquids.py --stage listen     # ~/orb-work/listen/liquids
    PYTHONPATH=src:scripts python scripts/eval_liquids.py --stage report     # table, outliers, targets

Per family (`fit_liquids.FAMILIES`), the uploaders of its open clips are
dealt into `--folds` groups (a fixed hashed order). For each group the family
is fitted exactly as the shipped preset is (`fit_liquids.fit_family`: the same
prototypes, calibration iterations and gain; on the clips of the *other*
uploaders only), and **every** clip of the group is compared with the
candidates at its length, mono, RMS 0.1 (its unit: the steady middle of a
continuous sound, at most `--dur` s; the whole gesture of a splash / pour /
fill / flush, at most 20 s):

    engine   the fold's fit, rendered
    shipped  the committed preset; its rows on its own training clips are
             flagged `leak` and left out of its medians and judges
    role     the hand-written role it would replace (`eval_fit.role_audio`)
    fitcore  the fitcore preset of the same sound, if any
    real     a recording of the same family by an uploader of another fold
             (real-vs-real: the yardstick)

Metrics (medians over the held-out clips):

    logmel / spectrum / modspec   `orb.fit.metrics` (lower is better); the
              table also gives spectrum and modspec as a multiple of real-real
    events    `microevents.distance` with the *held-out recording's* detector
              thresholds
    rate      log2 of the candidate's event rate over the clip's, signed
    ton       |tonal share of the events (bubbles ring) - the clip's|
    crest     |crest factor error|, dB
    hiss      the floor (20th percentile of the 10 ms group levels over their
              mean) minus the clip's, dB, signed: > 0 = a steadier, hissier
              bed than the real recording
    wobble    2-20 Hz envelope modulation depth minus the clip's, dB, signed
    harm      |periodicity difference| (harmonic-to-noise), + f0 error if tonal
    fused     refdist of the set of renders against the family's reference
              class (1.0 = as far as a different sound), CLAP + AST embeddings
    clap      CLAP zero-shot over the families' prompts: top-1 / top-5
    ast       AST top-1; one in `BAD_AST` (static, noise, speech...) fails

Stages and resuming: `folds` saves every finished fold in `<out>_folds/`
(rows) and the audio the judges need in `<out>_audio/` (float16, at most 10 s
per render, the trimmed 48 kHz clip the embedders see); `judge` embeds them
file by file (`<out>_emb/`) and writes `<out>_judges.json`; `cost` writes
`<out>_cost.json`; `report` reads all of them. A stage that was cut off
resumes; delete the directories after a code or preset change. The audio
files are this script's own output, local only, never committed.

The targets are fixed in `TARGETS` below, before any result was seen. The
report ends with `targets: OK` or `targets: N FAILED`. ESC-50 is never used.
"""

from __future__ import annotations

import argparse
import glob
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
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import fit_liquids as F  # noqa: E402

from orb.fit import SR, metrics, microevents  # noqa: E402
from orb.fit import liquids as fl  # noqa: E402

CANDS = ("engine", "shipped", "role", "fitcore", "real")
MKEYS = ("logmel", "spectrum", "modspec", "events", "rate", "ton", "crest", "hiss", "wobble", "harm")
# what a listener hears as wrong, per clip (flags, not targets)
FLAG = {"hiss": 3.0, "wobble": 3.0, "harm": 0.3, "clap_rank": 5}
BAD_AST = ("Static", "White noise", "Pink noise", "Silence", "Speech", "Music", "Hum", "Sine wave", "Noise",
           "Speech synthesizer", "Narration, monologue", "Conversation")

# Fixed 2026-11-24 before the first result was seen. Never loosened.
TARGETS = {
    "events_vs_real": 2.0,  # every family: engine events <= 2.0 x real-real events
    "events_vs_incumbent": True,  # every family with a role or fitcore preset: engine events < the best of them
    "crest_db": 6.0,  # every family: engine |crest error| <= 6 dB
    "modspec_vs_real": (1.5, 0.8),  # engine modspec <= 1.5 x real-real in >= 80 % of the families
    "spectrum_vs_real": (1.5, 0.8),  # same for the long-term spectrum
    "hiss_db": 1.5,  # every family: engine median hiss (floor vs real, signed) <= +1.5 dB (noise blocks a release)
    "wobble_db": 3.0,  # every family: engine median wobble (signed) <= +3 dB
    "fused_vs_role": 0.7,  # engine fused < role fused in >= 70 % of the families with a role and a referent
    "fused_max": 1.0,  # every family with a referent: engine fused < 1.0
    "clap_top5": 0.6,  # engine renders: CLAP top-5 rate over all families
    "clap_top1_vs_real": 0.8,  # engine top-1 rate >= 0.8 x the real recordings' top-1 rate
    "ast_bad": 0,  # engine renders whose AST top-1 is in BAD_AST
    "cost_rt": 0.5,  # every preset, default controls, one core: CPU time <= 0.5 x real time
    "peak": 1.0,  # every preset, extreme-control grid, no limiter: max |y| <= 1.0, all finite
    "loop_seam": 1.0,  # continuous presets, loop=True: seam step <= the largest step inside the render
}


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def _h(s: str) -> str:
    return hashlib.md5(s.encode()).hexdigest()


def _paths(out: str) -> dict:
    b = os.path.splitext(out)[0]
    return {"folds": b + "_folds", "audio": b + "_audio", "emb": b + "_emb", "judges": b + "_judges.json",
            "cost": b + "_cost.json", "tsv": b + "_clips.tsv", "listen_src": b + "_listen"}


def folds(an: list[dict], k: int) -> list[tuple[list[dict], list[dict]]]:
    """(train, held-out) per fold: uploaders in a fixed hashed order dealt into `k` groups."""
    ups = sorted({a["clip"]["uploader"] for a in an}, key=_h)
    group = {u: i % k for i, u in enumerate(ups)}
    return [([a for a in an if group[a["clip"]["uploader"]] != f], [a for a in an if group[a["clip"]["uploader"]] == f])
            for f in range(k)]


def _fit(x, n: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x.mean(axis=1) if x.ndim == 2 else x
    return np.r_[x, np.zeros(max(0, n - len(x)))][:n]


def _kind(name: str) -> str:
    return F.SOURCES[F.FAMILIES[name]["src"]]["kind"]


def candidates(name: str, p: dict, ref: np.ndarray, other: np.ndarray | None, seed: int) -> dict:
    """The candidates for one held-out unit `ref`, mono, its length, RMS 0.1."""
    from eval_fit import role_audio

    from orb.render.engines import liquids as L

    cfg = F.FAMILIES[name]
    n = len(ref)
    out = {"engine": fl.render_like(p, n, seed)}
    if name in L.PRESETS:
        out["shipped"] = fl.render_like(L.PRESETS[name], n, seed)
    if cfg.get("role"):
        out["role"] = role_audio(cfg["role"], n, seed)
    if cfg.get("fitcore"):
        from orb.render.engines import core

        if cfg["fitcore"] in core.PRESETS:
            out["fitcore"] = core.render(cfg["fitcore"], n, SR, np.random.default_rng(seed), channels=1)
    if other is not None:
        out["real"] = other
    return {k: fl.norm(_fit(v, n)) for k, v in out.items() if v is not None and np.abs(v).max() > 0}


def _ton(x: np.ndarray, thr) -> tuple[float, float]:
    """(event rate /s, tonal share) with the detector thresholds `thr`."""
    det = microevents.detect(x, SR, thr)
    ev = fl._details(x, det, cap=300)
    rate = len(det["t"]) / max(len(x) / SR, 1e-6)
    return rate, (sum(1 for e in ev if e[5]) / len(ev)) if ev else 0.0


def _floor(x: np.ndarray) -> float:
    return fl.floor_db(fl.groups(fl.stft_power(x)))


def ref_measures(ref: np.ndarray) -> dict:
    from eval_fit import texture_ref

    R = texture_ref(ref)
    R["floor_db"] = _floor(ref)
    R["wobble"] = fl.wobble_db(ref)
    R["rate"], R["ton"] = _ton(ref, R["det"]["thr"])
    return R


def scores(R: dict, y: np.ndarray) -> dict:
    from eval_fit import texture_scores

    s = texture_scores(R, y)
    rate, ton = _ton(y, R["det"]["thr"])
    return {"logmel": float(metrics.logmel_distance(R["x"], y, SR)), "spectrum": s["spectrum"], "modspec": s["modspec"],
            "events": s["events"], "rate": float(np.log2(max(rate, 0.1) / max(R["rate"], 0.1))),
            "ton": float(abs(ton - R["ton"])), "crest": s["crest"],
            # signed, dB: > 0 = the candidate's floor sits higher against its mean (hiss) than the real clip's
            "hiss": _floor(y) - R["floor_db"], "hiss_ref": R["floor_db"],
            "wobble": fl.wobble_db(y) - R["wobble"], "harm": s["harm"]}


def _other(name: str, a: dict, others: list[dict], i: int, n: int) -> tuple[dict | None, np.ndarray | None]:
    """A recording of another fold's uploader at length `n`: for a gesture the one closest in
    duration (padded with silence or cut), for a continuous sound the next one (cycled)."""
    if not others:
        return None, None
    if _kind(name) == "shaped":
        o = min(others, key=lambda b: (abs(np.log(b["dur"] / max(a["dur"], 1e-3))), _h(b["clip"]["id"] + a["clip"]["id"])))
    else:
        o = others[i % len(others)]
    v = F.load_unit(o["clip"], F.FAMILIES[name]["src"])
    if v is None or len(v) < SR // 4:
        return o, None
    if _kind(name) == "shaped":
        return o, np.r_[v, np.zeros(max(0, n - len(v)))][:n]
    return o, (np.resize(v, n) if len(v) < n else v[:n])


def _fold_job(job):
    """Fit one fold, score every held-out clip. Saves the rows and the judges' audio."""
    from orb.eval import refdist
    from orb.render.engines import liquids as L

    F.cap_memory()
    name, fold, train, test, others, dur, paths, listen_first = job
    done = os.path.join(paths["folds"], f"{name}_{fold}.pkl")
    if os.path.exists(done):  # another run finished this fold since the list was made
        with open(done, "rb") as fh:  # this script's own output (numbers and strings)
            return pickle.load(fh)
    t0 = time.time()
    p = F.fit_family(name, train)
    credits = " ".join(L.source(name)) if name in L.PRESETS else ""
    rows, audio, keep = [], {}, {}
    for i, a in enumerate(test):
        u = F.load_unit(a["clip"], F.FAMILIES[name]["src"])
        if u is None or len(u) < SR // 4:
            continue
        lim = 20.0 if _kind(name) == "shaped" else dur
        ref = fl.norm(u[: int(lim * SR)])
        o, other = _other(name, a, others, i, len(ref))
        seed = int(_h(a["clip"]["id"])[:6], 16)
        C = candidates(name, p, ref, other, seed)
        R = ref_measures(ref)
        cid = a["clip"]["id"]
        for c, y in C.items():
            rows.append({"family": name, "fold": fold, "clip": cid, "uploader": a["clip"]["uploader"],
                         "dur": round(len(ref) / SR, 2), "other": o["clip"]["id"] if (c == "real" and o) else None,
                         "cand": c, "leak": c == "shipped" and f"clip {cid} by" in credits, **scores(R, y)})
            audio[f"{cid}|{c}"] = refdist.clip_for_embedding(y.astype(np.float32), SR).astype(np.float16)
        if listen_first and i == 0:  # the listening set: the first held-out clip of fold 0, full length
            keep = {c: y.astype(np.float16) for c, y in C.items()}
            keep["ref"] = ref.astype(np.float16)
            keep["_clip"] = np.frombuffer(cid.encode(), dtype=np.uint8)
            if o is not None:
                keep["_other"] = np.frombuffer(o["clip"]["id"].encode(), dtype=np.uint8)
        F.free_banks()  # one filter bank per signal length is cached: drop them clip by clip
    np.savez(os.path.join(paths["audio"], f"{name}_{fold}.npz"), **audio)
    if keep:
        os.makedirs(paths["listen_src"], exist_ok=True)
        np.savez(os.path.join(paths["listen_src"], f"{name}.npz"), **keep)
    info = {"cal": p["cal"], "n_train": len(train), "n_test": len(test), "s": round(time.time() - t0, 1),
            "peaks": p.get("peaks")}
    res = (name, fold, rows, info)
    tmp = os.path.join(paths["folds"], f"{name}_{fold}.pkl.tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(res, fh)
    os.replace(tmp, tmp[:-4])
    return res


def run_folds(names: list[str], jobs: int, k: int, dur: float, paths: dict) -> None:
    for d in ("folds", "audio"):
        os.makedirs(paths[d], exist_ok=True)
    srcs = sorted({F.FAMILIES[n]["src"] for n in names})
    A = F.analyse_all(srcs, jobs)
    todo = []
    for name in names:
        an = F.family_analyses(name, A)
        if len({a["clip"]["uploader"] for a in an}) < k + 1:
            log(f"{name}: {len(an)} clips, too few uploaders for {k} folds; skipped")
            continue
        fo = folds(an, k)
        log(f"{name}: {len(an)} clips, {len({a['clip']['uploader'] for a in an})} uploaders, "
            f"held out per fold {[len(t) for _, t in fo]}")
        for f, (train, test) in enumerate(fo):
            if os.path.exists(os.path.join(paths["folds"], f"{name}_{f}.pkl")):
                continue
            others = [b for g, (_, t) in enumerate(fo) if g != f for b in t]
            todo.append((name, f, train, test, others, dur, paths, f == 0))
    # the longest families first, so the pool does not wait on one at the end
    todo.sort(key=lambda j: -len(j[3]))
    log(f"{len(todo)} folds to run")
    with ProcessPoolExecutor(jobs) as ex:
        for name, fold, rows, inf in ex.map(_fold_job, todo, chunksize=1):
            log(f"  {name} fold {fold}: {len(rows)} rows, fit on {inf['n_train']} clips, {inf['n_test']} held out, "
                f"{inf['s']} s, cal {inf['cal']}")


def load_folds(paths: dict) -> tuple[list[dict], dict]:
    rows, info = [], {}
    for pth in sorted(glob.glob(os.path.join(paths["folds"], "*.pkl"))):
        with open(pth, "rb") as fh:  # this script's own output (numbers and strings)
            name, fold, r, inf = pickle.load(fh)
        rows.extend(r)
        info[f"{name}/{fold}"] = inf
    return rows, info


# -- judges ---------------------------------------------------------------------------


def _ast_model():
    import eval_refdist as er
    from transformers import ASTForAudioClassification, AutoFeatureExtractor

    model = ASTForAudioClassification.from_pretrained(er.AST_ID).eval()
    fe = AutoFeatureExtractor.from_pretrained(er.AST_ID)
    return model, fe, [model.config.id2label[i] for i in range(len(model.config.id2label))]


def _ast(model, fe, xs):
    import torch
    from scipy.signal import resample_poly

    E, P = [], []
    with torch.no_grad():
        for i in range(0, len(xs), 8):
            batch = [resample_poly(x, 1, 3).astype("float32") for x in xs[i : i + 8]]
            inp = fe(batch, sampling_rate=16000, return_tensors="pt")
            pooled = model.audio_spectrogram_transformer(**inp).pooler_output
            E.append(pooled.numpy())
            P.append(torch.sigmoid(model.classifier(pooled)).numpy())
    return np.concatenate(E).astype(np.float32), np.concatenate(P).astype(np.float32)


def embed_all(paths: dict) -> None:
    """CLAP and AST embeddings and refdist features of every saved render, file by file (resumable)."""
    import torch

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    import eval_quality as eq

    from orb.eval import refdist

    os.makedirs(paths["emb"], exist_ok=True)
    files = sorted(glob.glob(os.path.join(paths["audio"], "*.npz")))
    todo = [f for f in files if not os.path.exists(os.path.join(paths["emb"], os.path.basename(f)))]
    log(f"embedding {len(todo)} of {len(files)} fold files")
    if not todo:
        return
    store = refdist.get_store()
    cm, cp = eq._load_clap()
    am, afe, labels = _ast_model()
    with open(os.path.join(paths["emb"], "ast_labels.json"), "w") as fh:
        json.dump(labels, fh)
    for f in todo:
        name = os.path.basename(f).rsplit("_", 1)[0]
        Z = np.load(f)
        keys = list(Z.files)
        xs = [Z[k].astype(np.float32) for k in keys]
        if not xs:
            np.savez(os.path.join(paths["emb"], os.path.basename(f)), keys=np.array([], dtype=str))
            continue
        Ec = eq._clap_embed(cm, cp, xs).numpy().astype(np.float32)
        Ea, Pa = _ast(am, afe, xs)
        ref, _, _ = refdist.resolve_family(F.FAMILIES[name].get("ref", name), store)
        feats = []
        if ref is not None:
            kind = store.info(ref)["kind"]
            feats = [refdist.clip_features(x, refdist.SR, kind) for x in xs]
        nf = np.array([len(v) for v in feats], dtype=int)
        X = np.concatenate(feats).astype(np.float32) if feats else np.zeros((0, 1), np.float32)
        tmp = os.path.join(paths["emb"], os.path.basename(f)[:-4] + ".tmp.npz")
        np.savez(tmp, keys=np.array(keys), clap=Ec, ast=Ea, astp=Pa.astype(np.float16), feat=X, nfeat=nf)
        os.replace(tmp, os.path.join(paths["emb"], os.path.basename(f)))
        log(f"  {os.path.basename(f)}: {len(keys)} renders")
    del cm, am


def judge(paths: dict, rows: list[dict], names: list[str]) -> dict:
    """refdist fused per family x candidate, CLAP zero-shot rank, AST top-3, from the saved embeddings."""
    import torch

    import eval_quality as eq

    from orb.eval import refdist

    leaked = {(r["family"], r["clip"]) for r in rows if r.get("leak")}
    prompts = [F.FAMILIES[n]["prompt"] for n in names]
    cm, cp = eq._load_clap()
    with torch.no_grad():
        T = cm.get_text_features(**eq._to(cp(text=["the sound of " + s for s in prompts], return_tensors="pt", padding=True),
                                          cm.device))
        T = getattr(T, "pooler_output", T)
        T = (T / T.norm(dim=-1, keepdim=True)).cpu().numpy()
    del cm
    labels = json.load(open(os.path.join(paths["emb"], "ast_labels.json")))
    store = refdist.get_store()
    out: dict = {"fused": {}, "clap": {}, "ast": {}, "clip": {}, "prompts": prompts}
    for nm in names:
        own = names.index(nm)
        per: dict = {c: {"clap": [], "ast": [], "astp": [], "feat": [], "clip": []} for c in CANDS}
        for f in sorted(glob.glob(os.path.join(paths["emb"], f"{nm}_[0-9]*.npz"))):
            Z = np.load(f)
            keys = [str(k) for k in Z["keys"]]
            off = np.r_[0, np.cumsum(Z["nfeat"])] if len(Z["nfeat"]) else None
            for i, kk in enumerate(keys):
                cid, c = kk.split("|")
                if c == "shipped" and (nm, cid) in leaked:
                    continue
                d = per[c]
                d["clap"].append(Z["clap"][i])
                d["ast"].append(Z["ast"][i])
                d["astp"].append(Z["astp"][i].astype(np.float32))
                d["clip"].append(cid)
                if off is not None:
                    d["feat"].append(Z["feat"][off[i] : off[i + 1]])
        ref, _, why = refdist.resolve_family(F.FAMILIES[nm].get("ref", nm), store)
        for c, d in per.items():
            if not d["clip"]:
                continue
            Ec, Ea, Pa = np.array(d["clap"]), np.array(d["ast"]), np.array(d["astp"])
            if ref is not None and d["feat"]:
                sc = store.score(ref, np.concatenate(d["feat"]), n_clips=len(d["clip"]), E={"clap": Ec, "ast": Ea})
                out["fused"][f"{nm}/{c}"] = {"fused": sc.get("fused"), "fused_real": sc.get("fused_real"),
                                             "combined": (sc.get("combined") or {}).get("score"), "ref": ref}
            else:
                out["fused"][f"{nm}/{c}"] = {"fused": None, "why": why}
            s = Ec @ T.T
            rank = (s > s[:, own][:, None]).sum(axis=1)
            top3 = [[labels[j] for j in np.argsort(-Pa[i])[:3]] for i in range(len(Pa))]
            out["clap"][f"{nm}/{c}"] = {"n": len(rank), "top1": float(np.mean(rank == 0)), "top5": float(np.mean(rank < 5)),
                                        "heard": max(set(prompts[j] for j in s.argmax(axis=1)),
                                                     key=list(prompts[j] for j in s.argmax(axis=1)).count)}
            a1 = [t[0] for t in top3]
            out["ast"][f"{nm}/{c}"] = {"top1": max(set(a1), key=a1.count), "bad": int(sum(t in BAD_AST for t in a1)),
                                       "n": len(a1)}
            for i, cid in enumerate(d["clip"]):
                out["clip"][f"{nm}/{cid}/{c}"] = {"clap_rank": int(rank[i]), "heard": prompts[int(s[i].argmax())],
                                                  "ast1": top3[i][0], "ast3": top3[i], "ast_bad": top3[i][0] in BAD_AST}
        log(f"  judged {nm}")
    return out


# -- cost, peaks, loops --------------------------------------------------------------


def _bench() -> float:
    r = np.random.default_rng(0).standard_normal(1 << 20)
    t0 = time.process_time()
    for _ in range(20):
        np.fft.irfft(np.fft.rfft(r) * 0.5)
    return time.process_time() - t0


def cost_and_peaks(names: list[str]) -> dict:
    """CPU time of a 10 s default render on this core; peaks over the extreme controls (no
    limiter); the loop seam of the continuous presets; the first and last samples."""
    from orb.render.engines import liquids as L

    out = {"bench_s": round(_bench(), 3), "presets": {}}
    for nm in names:
        if nm not in L.PRESETS:
            continue
        p = L.PRESETS[nm]
        n = 10 * SR
        L.render(nm, SR, SR, np.random.default_rng(0))  # warm
        t0, c0 = time.time(), time.process_time()
        y = L.render(nm, n, SR, np.random.default_rng(1))
        cpu, wall = time.process_time() - c0, time.time() - t0
        pk, finite = float(np.abs(y).max()), bool(np.isfinite(y).all())
        grid = fl.extremes(p) + [{"size": 4.0, "width": 1.0}, {"vary": 0.0}]
        for g in grid:
            for s in range(3):
                z = L.render(nm, 6 * SR, SR, np.random.default_rng(100 + s), **g)
                finite &= bool(np.isfinite(z).all())
                pk = max(pk, float(np.abs(z).max()))
        for j in range(len(p["protos"])):
            for s in range(3):
                z = L.render(nm, 6 * SR, SR, np.random.default_rng(200 + s), proto=j)
                pk = max(pk, float(np.abs(z).max()))
        c = {"cpu_rt": round(cpu / 10.0, 4), "wall_rt": round(wall / 10.0, 4), "peak": round(pk, 3), "finite": finite,
             "rms": round(float(np.sqrt(np.mean(y**2))), 4), "edges": round(float(max(np.abs(y[0]).max(), np.abs(y[-1]).max())), 6)}
        if p["kind"] == "bed":
            seam = []
            for s in range(3):
                z = L.render(nm, 4 * SR, SR, np.random.default_rng(300 + s), loop=True)
                d = np.abs(np.diff(z, axis=0)).max(axis=0)
                seam.append(float((np.abs(z[0] - z[-1]) / np.maximum(d, 1e-12)).max()))
            c["loop_seam"] = round(max(seam), 3)
        out["presets"][nm] = c
        log(f"  {nm}: cpu {c['cpu_rt']:.3f} x RT, wall {c['wall_rt']:.3f} x RT, peak over the grid {pk:.3f}, "
            f"loop seam {c.get('loop_seam', '-')}")
    return out


# -- report --------------------------------------------------------------------------


def aggregate(rows: list[dict]) -> dict:
    agg: dict = {}
    for r in rows:
        if r.get("leak"):
            continue
        agg.setdefault(r["family"], {}).setdefault(r["cand"], []).append(r)
    return {f: {c: {"n": len(v), **{k: float(np.nanmedian([x[k] for x in v])) for k in MKEYS + ("hiss_ref",)}}
                for c, v in d.items()} for f, d in agg.items()}


def outliers(rows: list[dict], J: dict | None) -> list[str]:
    out = []
    pc = (J or {}).get("clip", {})
    for r in rows:
        if r["cand"] not in ("engine", "shipped") or r.get("leak"):
            continue
        why = []
        if r["hiss"] > FLAG["hiss"]:
            why.append(f"hiss: floor {r['hiss']:+.1f} dB vs real")
        if np.isfinite(r["wobble"]) and r["wobble"] > FLAG["wobble"]:
            why.append(f"wobble: 2-20 Hz {r['wobble']:+.1f} dB vs real")
        if r["harm"] > FLAG["harm"]:
            why.append(f"harmonic-to-noise off by {r['harm']:.2f}")
        j = pc.get(f"{r['family']}/{r['clip']}/{r['cand']}")
        if j and (j["clap_rank"] >= FLAG["clap_rank"] or j["ast_bad"]):
            why.append(f"character: CLAP rank {j['clap_rank']} (hears {j['heard']}), AST {j['ast1']}")
        if why:
            out.append(f"{r['family']:13s} {r['cand']:8s} clip {r['clip']}: " + "; ".join(why))
    return out


def check(agg: dict, J: dict | None, cost: dict | None) -> list[str]:
    fails = []
    T = TARGETS
    mod_ok, spec_ok = [], []
    for f, d in agg.items():
        e, r = d.get("engine"), d.get("real")
        if e is None:
            fails.append(f"{f}: no engine rows")
            continue
        if r is not None:
            if e["events"] > T["events_vs_real"] * r["events"]:
                fails.append(f"{f}: events {e['events']:.2f} > {T['events_vs_real']} x real {r['events']:.2f}")
            mod_ok.append(e["modspec"] <= T["modspec_vs_real"][0] * r["modspec"])
            spec_ok.append(e["spectrum"] <= T["spectrum_vs_real"][0] * r["spectrum"])
        inc = [d[c]["events"] for c in ("role", "fitcore") if c in d]
        if inc and not e["events"] < min(inc):
            fails.append(f"{f}: events {e['events']:.2f} not below the incumbents' {min(inc):.2f}")
        if e["crest"] > T["crest_db"]:
            fails.append(f"{f}: crest error {e['crest']:.1f} dB > {T['crest_db']}")
        if e["hiss"] > T["hiss_db"]:
            fails.append(f"{f}: hiss {e['hiss']:+.1f} dB vs real > +{T['hiss_db']}")
        if e["wobble"] > T["wobble_db"]:
            fails.append(f"{f}: wobble {e['wobble']:+.1f} dB vs real > +{T['wobble_db']}")
    for key, ok in (("modspec_vs_real", mod_ok), ("spectrum_vs_real", spec_ok)):
        if ok and np.mean(ok) < T[key][1]:
            fails.append(f"{key}: {np.mean(ok):.2f} of the families within {T[key][0]} x real < {T[key][1]}")
    if J:
        fu = J["fused"]
        wins = []
        for f in agg:
            e, r = fu.get(f"{f}/engine", {}).get("fused"), fu.get(f"{f}/role", {}).get("fused")
            if e is not None and e >= T["fused_max"]:
                fails.append(f"{f}: fused {e:.2f} >= {T['fused_max']}")
            if e is not None and r is not None:
                wins.append(e < r)
        if wins and np.mean(wins) < T["fused_vs_role"]:
            fails.append(f"fused: engine beats the role in {np.mean(wins):.2f} of the families < {T['fused_vs_role']}")
        cl = J["clap"]
        ce = [v for k, v in cl.items() if k.endswith("/engine")]
        crl = [v for k, v in cl.items() if k.endswith("/real")]

        def w(vs, key):
            return sum(v[key] * v["n"] for v in vs) / max(sum(v["n"] for v in vs), 1)

        if ce and w(ce, "top5") < T["clap_top5"]:
            fails.append(f"CLAP top-5 of the engine {w(ce, 'top5'):.2f} < {T['clap_top5']}")
        if ce and crl and w(ce, "top1") < T["clap_top1_vs_real"] * w(crl, "top1"):
            fails.append(f"CLAP top-1 of the engine {w(ce, 'top1'):.2f} < {T['clap_top1_vs_real']} x real {w(crl, 'top1'):.2f}")
        bad = sum(v["bad"] for k, v in J["ast"].items() if k.endswith("/engine"))
        if bad > T["ast_bad"]:
            fails.append(f"AST hears static / noise / speech first in {bad} engine renders")
    if cost:
        for nm, c in cost["presets"].items():
            if c["cpu_rt"] > T["cost_rt"]:
                fails.append(f"{nm}: render cost {c['cpu_rt']:.2f} x RT > {T['cost_rt']}")
            if c["peak"] > T["peak"] or not c["finite"]:
                fails.append(f"{nm}: peak {c['peak']:.2f} (finite {c['finite']}) over the control grid")
            if c.get("loop_seam") is not None and c["loop_seam"] > T["loop_seam"]:
                fails.append(f"{nm}: loop seam step {c['loop_seam']:.2f} x the largest step inside")
    return fails


def table(agg: dict, J: dict | None) -> str:
    lines = ["family        cand     n  logmel  spec(xR) modspec(xR) events  rate  ton crest  hiss wobble harm  fused clap1 clap5  ast top-1"]
    for f in sorted(agg):
        rr = agg[f].get("real")
        for c in CANDS:
            if c not in agg[f]:
                continue
            m = agg[f][c]
            xs = f"({m['spectrum'] / rr['spectrum']:.1f})" if rr and rr["spectrum"] > 0 else "(-)"
            xm = f"({m['modspec'] / rr['modspec']:.1f})" if rr and rr["modspec"] > 0 else "(-)"
            fu = cl = ast = None
            if J:
                fu = J["fused"].get(f"{f}/{c}", {}).get("fused")
                cl = J["clap"].get(f"{f}/{c}")
                ast = (J["ast"].get(f"{f}/{c}") or {}).get("top1")
            lines.append(f"{f:13s} {c:8s} {m['n']:3d} {m['logmel']:6.2f} {m['spectrum']:5.2f}{xs:6s} {m['modspec']:5.2f}{xm:6s} "
                         f"{m['events']:6.2f} {m['rate']:+5.1f} {m['ton']:4.2f} {m['crest']:5.1f} {m['hiss']:+5.1f} "
                         f"{m['wobble']:+6.1f} {m['harm']:4.2f} "
                         + (f"{fu:6.2f}" if fu is not None else "     -")
                         + (f" {cl['top1']:5.2f} {cl['top5']:5.2f}" if cl else "     -     -") + f"  {ast or '-'}")
    lines.append("medians over every held-out clip. engine = fitted without the clip's uploader; shipped = the committed "
                 "preset on the clips it was not fitted on; (xR) = a multiple of real-vs-real. hiss = floor vs real, dB "
                 "(> 0 = hissier); wobble = 2-20 Hz modulation vs real, dB; rate = log2 event rate vs real; ton = |tonal "
                 "share difference|; harm = |periodicity difference|")
    return "\n".join(lines)


def beats(agg: dict, J: dict | None) -> list[str]:
    """Per family: does the engine beat the role (and fitcore) on events, spectrum, modspec, fused?"""
    out = []
    for f in sorted(agg):
        e = agg[f].get("engine")
        if e is None:
            continue
        for c in ("role", "fitcore"):
            r = agg[f].get(c)
            if r is None:
                continue
            w = [k for k in ("events", "spectrum", "modspec", "logmel") if e[k] < r[k]]
            fe = (J or {}).get("fused", {}).get(f"{f}/engine", {}).get("fused")
            fr = (J or {}).get("fused", {}).get(f"{f}/{c}", {}).get("fused")
            if fe is not None and fr is not None and fe < fr:
                w.append("fused")
            out.append(f"{f:13s} vs {c:8s}: engine better on {', '.join(w) or 'nothing'}")
    return out


def report(paths: dict, out: str, names: list[str]) -> None:
    rows, info = load_folds(paths)
    agg = aggregate(rows)
    J = json.load(open(paths["judges"])) if os.path.exists(paths["judges"]) else None
    cost = json.load(open(paths["cost"])) if os.path.exists(paths["cost"]) else None
    fails = check(agg, J, cost)
    with open(out, "w") as fh:
        json.dump({"targets": TARGETS, "agg": agg, "judges": {k: v for k, v in (J or {}).items() if k != "clip"},
                   "cost": cost, "folds": info, "failures": fails}, fh, indent=1, default=str)
    print(table(agg, J))
    print("\n".join(beats(agg, J)))
    cols = ("family", "fold", "clip", "uploader", "dur", "cand", "leak", "other") + MKEYS
    pc = (J or {}).get("clip", {})
    with open(paths["tsv"], "w") as fh:
        fh.write("\t".join(cols + ("clap_rank", "clap_heard", "ast_top1")) + "\n")
        for r in rows:
            j = pc.get(f"{r['family']}/{r['clip']}/{r['cand']}", {})
            fh.write("\t".join(f"{r[k]:.3f}" if isinstance(r[k], float) else str(r[k]) for k in cols)
                     + f"\t{j.get('clap_rank', '')}\t{j.get('heard', '')}\t{j.get('ast1', '')}\n")
    print(f"per-clip rows: {paths['tsv']}")
    ol = outliers(rows, J)
    nclips = len({(r["family"], r["clip"]) for r in rows})
    print(f"outliers ({len(ol)} engine/shipped renders over {nclips} held-out clips; flags at hiss > +{FLAG['hiss']} dB, "
          f"wobble > +{FLAG['wobble']} dB, harm > {FLAG['harm']}, CLAP rank >= {FLAG['clap_rank']} or AST noise/speech):")
    per: dict = {}
    for line in ol:
        per.setdefault(line.split()[0], {}).setdefault(line.split()[1], 0)
        per[line.split()[0]][line.split()[1]] += 1
    print("outliers per family: " + (", ".join(f"{k} {v}" for k, v in sorted(per.items())) or "none"))
    with open(os.path.splitext(out)[0] + "_outliers.txt", "w") as fh:
        fh.write("\n".join(ol) + "\n")
    print(f"every outlier: {os.path.splitext(out)[0]}_outliers.txt")
    if cost:
        for nm, c in sorted(cost["presets"].items()):
            print(f"cost {nm:13s} cpu {c['cpu_rt']:.3f} x RT  peak {c['peak']:.3f}  loop seam {c.get('loop_seam', '-')}  "
                  f"edges {c['edges']}")
    print("caveats: the refdist reference set contains the held-out recordings (favours `real`); the fitcore presets "
          "may have been fitted on held-out clips (favours `fitcore`); trickle clips are all also labelled Pour.")
    if cost is None:
        print("no cost file: run --stage cost first (under taskset) to include the cost, peak and loop targets")
    if J is None:
        print("no judges file: run --stage judge to include fused, CLAP and AST")
    for f in fails:
        print("FAIL", f)
    print("targets: OK" if not fails else f"targets: {len(fails)} FAILED")


# -- listening set ---------------------------------------------------------------------


def _wav(path: str, y: np.ndarray) -> None:
    import soundfile as sf

    y = np.asarray(y, dtype=np.float64)
    r = float(np.sqrt(np.mean(y**2)))
    y = y * (0.1 / r) if r > 0 else y
    pk = float(np.abs(y).max())
    if pk > 0.9:
        y = y * (0.9 / pk)
    sf.write(path, y.astype(np.float32), SR)


SWEEPS = {"rate": (0.3, 3.0), "flow": (0.3, 3.0), "heat": (0.0, 1.0), "vessel": (0.5, 2.0), "fill_to": (0.4, 0.95)}


def listen(out_dir: str, paths: dict, names: list[str]) -> None:
    """Per family: the shipped preset at 2 seeds, control sweeps, the role, and the first
    held-out recording of fold 0 with the fold's engine render and a real one by another uploader."""
    from eval_fit import role_audio

    from orb.render.engines import liquids as L

    os.makedirs(out_dir, exist_ok=True)
    idx = ["# Liquids engine: listening set (local only, never committed)", "",
           "Every file at RMS 0.1 (peak at most 0.9). `engine s1/s2`: the shipped preset, two seeds, default controls; "
           "sweeps: one control at a low and a high value; `role`: the hand-written role it would replace; "
           "`held-out`: a recording the fold's engine was fitted without (its uploader left out), `fold engine`: that "
           "fit at the recording's length, `real-other`: another uploader's recording.", "",
           "| family | engine s1 | engine s2 | sweeps | role | held-out | fold engine | real-other |",
           "|---|---|---|---|---|---|---|---|"]
    for nm in names:
        if nm not in L.PRESETS:
            continue
        p = L.PRESETS[nm]
        cfg = F.FAMILIES[nm]
        if p["kind"] == "shaped":
            dur = float(np.clip(np.median([q.get("dur", 3.0) for q in p["protos"]]), 1.0, 12.0))
        else:
            dur = 8.0
        n = int(dur * SR)
        cells = []
        for s in (1, 2):
            fn = f"{nm}__engine_s{s}.wav"
            _wav(os.path.join(out_dir, fn), L.render(nm, n, SR, np.random.default_rng(s)))
            cells.append(f"[s{s}]({fn})")
        sw = []
        for c in list(p["controls"]) + ["size"]:
            lo, hi = SWEEPS.get(c, (0.5, 2.0))
            if c == "fill":
                continue
            for v in (lo, hi):
                fn = f"{nm}__{c}_{v:g}.wav"
                _wav(os.path.join(out_dir, fn), L.render(nm, n, SR, np.random.default_rng(1), **{c: v}))
                sw.append(f"[{c} {v:g}]({fn})")
        cells.append(" ".join(sw))
        if cfg.get("role"):
            fn = f"{nm}__role.wav"
            _wav(os.path.join(out_dir, fn), role_audio(cfg["role"], n, 1))
            cells.append(f"[{cfg['role']}]({fn})")
        else:
            cells.append("-")
        src = os.path.join(paths["listen_src"], f"{nm}.npz")
        if os.path.exists(src):
            Z = np.load(src)
            cid = bytes(Z["_clip"]).decode()
            oth = bytes(Z["_other"]).decode() if "_other" in Z.files else None
            for key, label in (("ref", f"fsd {cid}"), ("engine", "fold engine"), ("real", f"fsd {oth}")):
                if key in Z.files:
                    fn = f"{nm}__{'heldout' if key == 'ref' else key}.wav"
                    _wav(os.path.join(out_dir, fn), Z[key].astype(np.float32))
                    cells.append(f"[{label}]({fn})")
                else:
                    cells.append("-")
        else:
            cells += ["-", "-", "-"]
        idx.append(f"| {nm} | " + " | ".join(cells) + " |")
        log(f"  listen {nm}")
    with open(os.path.join(out_dir, "index.md"), "w") as fh:
        fh.write("\n".join(idx) + "\n")
    log(f"listening set: {out_dir}")


def wait_for_memory(need_gb: float) -> None:
    """On a shared box, start only once MemAvailable >= need + 1 GB, one starter at a time.

    The same protocol as the box's waitmem.sh (the lock ~/orb-work/queue/start.lock is held
    180 s after a start so the new job's memory is counted before the next check). Nothing
    happens where there is no /proc/meminfo or no queue directory."""
    qdir = os.path.expanduser("~/orb-work/queue")
    if not (os.path.exists("/proc/meminfo") and os.path.isdir(qdir)):
        return
    import fcntl
    import threading

    fh = open(os.path.join(qdir, "start.lock"), "w")
    while True:
        fcntl.flock(fh, fcntl.LOCK_EX)
        with open("/proc/meminfo") as m:
            avail = next(int(x.split()[1]) for x in m if x.startswith("MemAvailable")) / 1048576
        if avail >= need_gb + 1:
            log(f"memory: {avail:.1f} GB available, {need_gb} GB needed; starting")
            threading.Timer(180, lambda: (fcntl.flock(fh, fcntl.LOCK_UN), fh.close())).start()
            return
        fcntl.flock(fh, fcntl.LOCK_UN)
        time.sleep(120)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("folds", "judge", "cost", "listen", "report"), default="report")
    ap.add_argument("--family", nargs="*", default=None)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--dur", type=float, default=10.0, help="at most this long per continuous clip (s)")
    ap.add_argument("--out", default=os.path.expanduser("~/orb-work/liquids/eval.json"))
    ap.add_argument("--listen", default=os.path.expanduser("~/orb-work/listen/liquids"))
    a = ap.parse_args()
    names = a.family or list(F.FAMILIES)
    paths = _paths(a.out)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    if a.stage == "folds":
        run_folds(names, a.jobs, a.folds, a.dur, paths)
    elif a.stage == "judge":
        wait_for_memory(2.0)  # CLAP and AST loaded together
        embed_all(paths)
        rows, _ = load_folds(paths)
        J = judge(paths, rows, [n for n in names if any(r["family"] == n for r in rows)])
        with open(paths["judges"], "w") as fh:
            json.dump(J, fh, default=str)
        log(f"judges: {paths['judges']}")
    elif a.stage == "cost":
        c = cost_and_peaks(names)
        with open(paths["cost"], "w") as fh:
            json.dump(c, fh, indent=1)
        fails = check({}, None, c)
        for f in fails:
            print("FAIL", f)
        print("targets: OK" if not fails else f"targets: {len(fails)} FAILED")
    elif a.stage == "listen":
        listen(os.path.expanduser(a.listen), paths, names)
    else:
        report(paths, a.out, names)


if __name__ == "__main__":
    main()
