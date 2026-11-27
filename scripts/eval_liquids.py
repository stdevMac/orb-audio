"""Evaluate the liquids engine against real recordings, the hand-written roles
and the fitcore presets, leaving one group of uploaders out at a time.

    PYTHONPATH=src:scripts python scripts/eval_liquids.py --stage folds [--family pour ...] [--jobs 4]
    PYTHONPATH=src:scripts python scripts/eval_liquids.py --stage judge [--reuse PREFIX]  # CLAP / AST / refdist
    PYTHONPATH=src:scripts taskset -c 3 python scripts/eval_liquids.py --stage cost   # one core
    PYTHONPATH=src:scripts python scripts/eval_liquids.py --stage guard [--jobs 4]    # levels, raw peaks, guard
    PYTHONPATH=src:scripts python scripts/eval_liquids.py --stage evidence   # evidence_liquids.tsv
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
per render, the trimmed 48 kHz clip the embedders see; not the shipped
preset's renders on its own training clips, which are never judged); `judge`
embeds them file by file (`<out>_emb/`; with `--reuse PREFIX`, a render whose
audio is bit-identical to one in `PREFIX_audio/` takes its embeddings from
`PREFIX_emb/`: the role, fitcore and real candidates do not change with the
engine) and writes `<out>_judges.json`; `cost` writes `<out>_cost.json`;
`guard` writes `<out>_guard.json`: per preset and prototype, raw renders (no
peak guard), the default level, the peak at default, at every corner of the
spreads at +-1 sd and at the corners of the controls, and how far the peak
guard would turn each down; `evidence` renders every prototype of every
shipped preset, its default path and the incumbents `EV_N` times, judges them
(`<out>_evidence/`) and writes `evidence_liquids.tsv` next to `<out>` (one row
per preset and prototype and one `all` row per preset: distance to the real
class, judges, level, hygiene, tier); `report` reads all of them. A stage that
was cut off resumes; delete the directories after a code or preset change.
The audio files are this script's own output, local only, never committed.

The targets are fixed in `TARGETS` below, before any result was seen. The
report ends with `targets: OK` or `targets: N FAILED`. No ESC-50 audio is
rendered, saved or listened to here; the refdist reference classes of drip,
pour and toilet_flush include ESC-50 clips' features (analysis only: the
distance a render is from its class).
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
    # Added 2026-11-26 with the peak guard and the control loudness law (`liquids.LOUD`), before
    # the refit they gate. `peak` above is the render as shipped (guard on); these read the raw
    # render (no guard), per preset and prototype, `--stage guard`:
    "guard_default_db": 0.0,  # the guard does not engage at default or at +-1 sd of the spreads (raw peak <= CEILING)
    "guard_corner_db": 3.0,  # at the corners of the controls (`fit.liquids.extremes`) it turns a render down <= 3 dB
    "level_vs_target_db": 1.0,  # every preset: default level within 1 dB of its family's target (`FAMILIES` level)
    "proto_level_db": 4.0,  # every prototype: default level within 4 dB of the median of its family's prototypes
}


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def _h(s: str) -> str:
    return hashlib.md5(s.encode()).hexdigest()


def _paths(out: str) -> dict:
    b = os.path.splitext(out)[0]
    return {"folds": b + "_folds", "audio": b + "_audio", "emb": b + "_emb", "judges": b + "_judges.json",
            "cost": b + "_cost.json", "guard": b + "_guard.json", "tsv": b + "_clips.tsv", "listen_src": b + "_listen",
            "ev": b + "_evidence", "evidence": os.path.join(os.path.dirname(b), "evidence_liquids.tsv")}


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
    rows, audio, keep, reals = [], {}, {}, []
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
            leak = c == "shipped" and f"clip {cid} by" in credits
            rows.append({"family": name, "fold": fold, "clip": cid, "uploader": a["clip"]["uploader"],
                         "dur": round(len(ref) / SR, 2), "other": o["clip"]["id"] if (c == "real" and o) else None,
                         "cand": c, "leak": leak, **scores(R, y)})
            if not leak:  # the judges leave the leaks out
                audio[f"{cid}|{c}"] = refdist.clip_for_embedding(y.astype(np.float32), SR).astype(np.float16)
        if listen_first and len(reals) < 3:  # the listening set: the first three held-out clips of fold 0, full length
            if not keep:  # and every candidate at the first one
                keep = {c: y.astype(np.float16) for c, y in C.items()}
                keep["_clip"] = np.frombuffer(cid.encode(), dtype=np.uint8)
                if o is not None:
                    keep["_other"] = np.frombuffer(o["clip"]["id"].encode(), dtype=np.uint8)
                    om = {"id": o["clip"]["id"], "uploader": o["clip"]["uploader"], "license": o["clip"].get("license", "")}
                    keep["_other_meta"] = np.frombuffer(json.dumps(om).encode(), dtype=np.uint8)
            keep[f"ref{len(reals)}"] = ref.astype(np.float16)
            reals.append({"id": cid, "uploader": a["clip"]["uploader"], "license": a["clip"].get("license", "")})
        F.free_banks()  # one filter bank per signal length is cached: drop them clip by clip
    np.savez(os.path.join(paths["audio"], f"{name}_{fold}.npz"), **audio)
    if keep:
        keep["_reals"] = np.frombuffer(json.dumps(reals).encode(), dtype=np.uint8)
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


def _reused(prev: str | None, base: str, Z) -> dict:
    """{key: (clap, ast, astp, feat)} of the renders in fold file `base` whose audio is bit-identical
    to the same key's in a previous run (`prev`_audio/, embedded in `prev`_emb/): the embedders and
    the refdist features are functions of the audio alone."""
    if not prev:
        return {}
    pa, pe = os.path.join(prev + "_audio", base), os.path.join(prev + "_emb", base)
    if not (os.path.exists(pa) and os.path.exists(pe)):
        return {}
    A, E = np.load(pa), np.load(pe)
    keys = [str(k) for k in E["keys"]]
    if not keys or "nfeat" not in E.files:
        return {}
    off = np.r_[0, np.cumsum(E["nfeat"])]
    out = {}
    for i, k in enumerate(keys):
        if k in Z.files and k in A.files and np.array_equal(A[k], Z[k]):
            out[k] = (E["clap"][i], E["ast"][i], E["astp"][i], E["feat"][off[i] : off[i + 1]])
    return out


def embed_all(paths: dict, prev: str | None = None) -> None:
    """CLAP and AST embeddings and refdist features of every saved render, file by file (resumable);
    a render bit-identical to one of a previous run (`prev`) takes that one's (`_reused`)."""
    import torch

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    import eval_quality as eq

    from orb.eval import refdist

    os.makedirs(paths["emb"], exist_ok=True)
    files = sorted(glob.glob(os.path.join(paths["audio"], "*.npz")))
    todo = [f for f in files if not os.path.exists(os.path.join(paths["emb"], os.path.basename(f)))]
    log(f"embedding {len(todo)} of {len(files)} fold files" + (f" (reusing bit-identical renders of {prev})" if prev else ""))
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
        if not keys:
            np.savez(os.path.join(paths["emb"], os.path.basename(f)), keys=np.array([], dtype=str))
            continue
        ref, _, _ = refdist.resolve_family(F.FAMILIES[name].get("ref", name), store)
        old = _reused(prev, os.path.basename(f), Z) if ref is not None else {}
        new = [k for k in keys if k not in old]
        xs = [Z[k].astype(np.float32) for k in new]
        got = dict(old)
        if xs:
            Ec = eq._clap_embed(cm, cp, xs).numpy().astype(np.float32)
            Ea, Pa = _ast(am, afe, xs)
            feats = [np.zeros((0, 1), np.float32)] * len(xs)
            if ref is not None:
                kind = store.info(ref)["kind"]
                feats = [refdist.clip_features(x, refdist.SR, kind) for x in xs]
            for i, k in enumerate(new):
                got[k] = (Ec[i], Ea[i], Pa[i].astype(np.float16), feats[i])
        feats = [np.asarray(got[k][3], dtype=np.float32) for k in keys]
        nf = np.array([len(v) for v in feats], dtype=int)
        X = np.concatenate([v for v in feats if len(v)]).astype(np.float32) if nf.sum() else np.zeros((0, 1), np.float32)
        tmp = os.path.join(paths["emb"], os.path.basename(f)[:-4] + ".tmp.npz")
        np.savez(tmp, keys=np.array(keys), clap=np.stack([got[k][0] for k in keys]).astype(np.float32),
                 ast=np.stack([got[k][1] for k in keys]).astype(np.float32),
                 astp=np.stack([got[k][2] for k in keys]).astype(np.float16), feat=X, nfeat=nf)
        os.replace(tmp, os.path.join(paths["emb"], os.path.basename(f)))
        log(f"  {os.path.basename(f)}: {len(keys)} renders, {len(old)} reused")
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
        grid = fl.extremes(p)  # with {size 4, width 1} and {vary 0}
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


# -- levels, raw peaks and the peak guard ------------------------------------------------

GUARD_SEEDS = 6  # default renders per prototype and length (seeds the fit's gain never saw)
GUARD_LENS = (10.0, 6.0, 2.0, 1.0)  # s: a shaped family fits its whole event into the length asked
CORNER_SEEDS = 3  # renders per corner of the controls and length (6 s and 1 s)
MONOTONE = {"size": (0.25, 4.0), "rate": (0.0, 8.0), "flow": (0.1, 4.0)}  # low < default < high, in level
MONO_TOL_DB = 0.5  # seeds differ between the corners and the default: a level this close counts as in order


def _gdb(pk: float) -> float:
    """How far the peak guard turns a render of raw peak `pk` down, dB (0: it does not engage)."""
    from orb.render.engines import liquids as L

    return round(float(20.0 * np.log10(pk / L.CEILING)), 2) if pk > L.CEILING else 0.0


def _raw(p: dict, n: int, seed: int, proto, **kw) -> np.ndarray:
    """A raw render (no peak guard), stereo, as the engine makes it."""
    from orb.render.engines import liquids as L

    return L.render(p, n, SR, np.random.default_rng(seed), crng=np.random.default_rng(seed + 7919), proto=proto,
                    guard=False, **kw)


def _pdb(e: list[float]) -> float:
    """dBFS of the mean of the powers `e`."""
    return round(float(10.0 * np.log10(max(float(np.mean(e)), 1e-12))), 2)


def _guard_job(job) -> dict:
    """Prototype `j` of preset `nm` (j None: the preset as shipped, its prototypes drawn by weight):
    the default level (active RMS at 6 s), the raw peak at default (spreads drawn, `GUARD_SEEDS` x
    `GUARD_LENS`), at every +-1 sd corner of the prototype's spreads (`fl.SPREAD_CORNERS`) and at
    every corner of the controls (`fl.extremes`), and how far the guard would turn each down. For
    j None also: same inputs, same bytes (raw and as shipped), the first and last samples and the
    first 0.5 ms of the shipped render."""
    from orb.render.engines import liquids as L

    nm, j = job
    p = L.PRESETS[nm]
    n6, n1 = 6 * SR, SR
    fin = True
    lev, pk = [], 0.0
    for s in range(GUARD_SEEDS):
        for ln in GUARD_LENS:
            y = _raw(p, int(ln * SR), 500 + s, j)
            fin &= bool(np.isfinite(y).all())
            pk = max(pk, float(np.abs(y).max()))
            if ln == 6.0:
                lev.append(fl.active_rms(y) ** 2)
    out = {"preset": nm, "proto": j, "level_db": _pdb(lev), "peak_default": round(pk, 4), "guard_default_db": _gdb(pk)}
    if j is None:
        a, b = _raw(p, 2 * SR, 77, None), _raw(p, 2 * SR, 77, None)
        c, d = (L.render(nm, 2 * SR, SR, np.random.default_rng(78)) for _ in range(2))
        out["deterministic"] = bool(a.tobytes() == b.tobytes() and c.tobytes() == d.tobytes())
        edges, onset = 0.0, 0.0
        for s in range(16):
            y = L.render(nm, 2 * SR, SR, np.random.default_rng(800 + s))
            edges = max(edges, float(np.abs(y[0]).max()), float(np.abs(y[-1]).max()))
            onset = max(onset, float(np.abs(y[: int(0.0005 * SR)]).max()))
        out["edges"] = round(edges, 7)
        out["onset_db"] = round(float(20.0 * np.log10(max(onset, 1e-9))), 1)  # the first 0.5 ms, dBFS, worst of 16
        out["finite"] = fin
        return out
    q = p["protos"][j]
    sp = 0.0
    out["spread"] = bool(q.get("var", p.get("var")) or {})
    if out["spread"]:
        for k, z in enumerate(fl.SPREAD_CORNERS):
            pz = fl.at_spread(p, j, z)
            for nn in (n6, n1):
                y = _raw(pz, nn, 600 + k, 0)
                fin &= bool(np.isfinite(y).all())
                sp = max(sp, float(np.abs(y).max()))
    out["peak_spread"] = round(sp, 4)
    out["guard_spread_db"] = _gdb(sp)
    corners = []
    for g in fl.extremes(p):
        cp, cl = 0.0, []
        for s in range(CORNER_SEEDS):
            for nn in (n6, n1):
                y = _raw(p, nn, 700 + s, j, **g)
                fin &= bool(np.isfinite(y).all())
                cp = max(cp, float(np.abs(y).max()))
                if nn == n6:
                    cl.append(fl.active_rms(y) ** 2)
        corners.append({"ctl": g, "peak": round(cp, 4), "guard_db": _gdb(cp), "vs_default_db": round(_pdb(cl) - out["level_db"], 2)})
    out["corners"] = corners
    w = max(corners, key=lambda c: c["peak"])
    out["peak_corner"], out["guard_corner_db"], out["worst_corner"] = w["peak"], w["guard_db"], w["ctl"]
    lo = max(corners, key=lambda c: c["vs_default_db"])
    out["loud_max_db"], out["loud_max_ctl"] = lo["vs_default_db"], lo["ctl"]
    bad = []
    for ctl, (a, b) in MONOTONE.items():
        va = [c["vs_default_db"] for c in corners if c["ctl"] == {ctl: a}]
        vb = [c["vs_default_db"] for c in corners if c["ctl"] == {ctl: b}]
        if va and vb and not (va[0] <= MONO_TOL_DB and vb[0] >= -MONO_TOL_DB and va[0] <= vb[0]):
            bad.append(f"{ctl} {a:g} {va[0]:+.1f} / {b:g} {vb[0]:+.1f} dB")
    out["nonmonotone"] = bad
    out["finite"] = fin
    return out


def guard_and_levels(names: list[str], jobs: int) -> dict:
    """`_guard_job` over every preset and prototype; per preset: the default level (the power mean
    of the prototypes' by their weights, as the fit takes it), its family's target, the median of
    the prototypes' levels, and the worst of each peak."""
    from orb.render.engines import liquids as L

    names = [nm for nm in names if nm in L.PRESETS]
    todo = [(nm, j) for nm in names for j in [None] + list(range(len(L.PRESETS[nm]["protos"])))]
    res: dict = {}
    with ProcessPoolExecutor(jobs) as ex:
        for r in ex.map(_guard_job, todo, chunksize=1):
            res.setdefault(r["preset"], {})[r["proto"]] = r
            log(f"  guard {r['preset']} proto {r['proto']}: level {r['level_db']:.1f} dBFS, raw peak {r['peak_default']:.3f}"
                + (f", +-1 sd {r['peak_spread']:.3f}, corners {r['peak_corner']:.3f} ({r['guard_corner_db']:.1f} dB at "
                   f"{r['worst_corner']})" if r["proto"] is not None else ""))
    out = {"ceiling": L.CEILING, "loud": L.LOUD, "presets": {}}
    for nm in names:
        p, R = L.PRESETS[nm], res[nm]
        P = [R[j] for j in range(len(p["protos"]))]
        lv = np.array([r["level_db"] for r in P])
        w = np.asarray(p.get("weights") or [1.0] * len(lv), dtype=float)[: len(lv)]
        w = w / w.sum() if len(w) == len(lv) and w.sum() > 0 else np.full(len(lv), 1.0 / len(lv))
        tgt = F.FAMILIES[nm].get("level", p.get("target"))
        wc = max(P, key=lambda r: r["peak_corner"])
        lo = max(P, key=lambda r: r["loud_max_db"])
        out["presets"][nm] = {
            "level_db": round(float(10.0 * np.log10(np.sum(w * 10.0 ** (lv / 10.0)))), 2),
            "level_drawn_db": R[None]["level_db"],  # the default render itself, its prototype drawn per seed
            "target_db": None if tgt is None else float(tgt), "median_db": round(float(np.median(lv)), 2),
            "levels": [round(float(v), 2) for v in lv], "weights": [round(float(v), 3) for v in w],
            "fit_levels": p.get("levels"), "fit_target": p.get("target"),
            "peak_default": max([R[None]["peak_default"]] + [r["peak_default"] for r in P]),
            "peak_spread": max(r["peak_spread"] for r in P),
            "guard_default_db": max([R[None]["guard_default_db"]] + [max(r["guard_default_db"], r["guard_spread_db"]) for r in P]),
            "guard_corner_db": wc["guard_corner_db"], "peak_corner": wc["peak_corner"], "worst_corner": wc["worst_corner"],
            "worst_proto": wc["proto"], "loud_max_db": lo["loud_max_db"], "loud_max_ctl": lo["loud_max_ctl"],
            "nonmonotone": [f"proto {r['proto']}: {b}" for r in P for b in r["nonmonotone"]],
            "finite": bool(R[None]["finite"] and all(r["finite"] for r in P)), "deterministic": R[None]["deterministic"],
            "edges": R[None]["edges"], "onset_db": R[None]["onset_db"],
            "protos": P,
        }
    return out


def guard_lines(guard: dict) -> list[str]:
    out = [f"levels and the peak guard (raw renders, no guard; CEILING {guard['ceiling']}, LOUD {guard['loud']}): level = "
           "active RMS of the default render, dBFS; guard = how far the guard turns the worst render down, dB"]
    for nm, g in sorted(guard["presets"].items()):
        tg = "-" if g["target_db"] is None else f"{g['target_db']:.1f}"
        out.append(f"guard {nm:13s} level {g['level_db']:6.1f} (target {tg}, drawn {g['level_drawn_db']:.1f}) protos "
                   + " ".join(f"{v:.1f}" for v in g["levels"]) + f" (median {g['median_db']:.1f})  raw peak default "
                   f"{g['peak_default']:.3f} +-1sd {g['peak_spread']:.3f} -> {g['guard_default_db']:.1f} dB; corners "
                   f"{g['peak_corner']:.3f} -> {g['guard_corner_db']:.1f} dB (proto {g['worst_proto']} {g['worst_corner']}); "
                   f"loudest corner {g['loud_max_db']:+.1f} dB {g['loud_max_ctl']}; onset {g['onset_db']:.0f} dBFS; "
                   f"edges {g['edges']:.1e}" + (f"; out of order: {'; '.join(g['nonmonotone'])}" if g["nonmonotone"] else ""))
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


def check(agg: dict, J: dict | None, cost: dict | None, guard: dict | None = None) -> list[str]:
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
    if guard:
        for nm, g in sorted(guard["presets"].items()):
            if g["guard_default_db"] > T["guard_default_db"]:
                fails.append(f"{nm}: the peak guard engages at default or +-1 sd of the spreads (raw peak "
                             f"{max(g['peak_default'], g['peak_spread']):.3f}, {g['guard_default_db']:.2f} dB)")
            if g["guard_corner_db"] > T["guard_corner_db"]:
                fails.append(f"{nm}: the peak guard turns a corner of the controls down {g['guard_corner_db']:.2f} dB > "
                             f"{T['guard_corner_db']} (proto {g['worst_proto']}, {g['worst_corner']})")
            if not g["finite"] or not g["deterministic"]:
                fails.append(f"{nm}: finite {g['finite']}, deterministic {g['deterministic']}")
            if g["target_db"] is not None and abs(g["level_db"] - g["target_db"]) > T["level_vs_target_db"]:
                fails.append(f"{nm}: default level {g['level_db']:.1f} dBFS, {g['level_db'] - g['target_db']:+.1f} dB from "
                             f"its target {g['target_db']:.1f}")
            for j, v in enumerate(g["levels"]):
                if abs(v - g["median_db"]) > T["proto_level_db"]:
                    fails.append(f"{nm} proto {j}: default level {v:.1f} dBFS, {v - g['median_db']:+.1f} dB from the "
                                 f"median of its family's prototypes {g['median_db']:.1f}")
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
    guard = json.load(open(paths["guard"])) if os.path.exists(paths["guard"]) else None
    fails = check(agg, J, cost, guard)
    with open(out, "w") as fh:
        json.dump({"targets": TARGETS, "agg": agg, "judges": {k: v for k, v in (J or {}).items() if k != "clip"},
                   "cost": cost, "guard": guard, "folds": info, "failures": fails}, fh, indent=1, default=str)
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
    if guard:
        print("\n".join(guard_lines(guard)))
    if os.path.exists(paths["evidence"]):
        with open(paths["evidence"]) as fh:
            hd = fh.readline().rstrip("\n").split("\t")
            print("\n".join(evidence_lines([dict(zip(hd, ln.rstrip("\n").split("\t"))) for ln in fh if ln.strip()])))
        print(f"evidence table: {paths['evidence']}")
    print("caveats: the refdist reference set contains the held-out recordings (favours `real`); the fitcore presets "
          "may have been fitted on held-out clips (favours `fitcore`); trickle clips are all also labelled Pour.")
    if cost is None:
        print("no cost file: run --stage cost first (under taskset) to include the cost, peak and loop targets")
    if guard is None:
        print("no guard file: run --stage guard to include the level and peak-guard targets")
    if J is None:
        print("no judges file: run --stage judge to include fused, CLAP and AST")
    for f in fails:
        print("FAIL", f)
    print("targets: OK" if not fails else f"targets: {len(fails)} FAILED")


# -- evidence: every prototype of every shipped preset against its real class ---------------

EV_N = 12  # renders per row: a refdist floor size (the real class's floor is read at 12 clips)
EV_SEED = 9000
NOISE_AST = ("Static", "White noise", "Pink noise", "Noise", "Hum")
EV_COLS = ("engine", "preset", "proto", "ref_class", "n_real", "n_render", "fused", "floor", "ratio", "judge_render",
           "judge_real", "confused_with", "level_db", "peak", "hygiene", "incumbent", "inc_fused", "inc_judge", "tier",
           "best", "note")


def _ev_rows(nm: str) -> list[str]:
    """The rows of preset `nm`: each prototype, the preset as shipped (`all`: its prototypes drawn
    by their weights), and the incumbents it would replace."""
    from orb.render.engines import core
    from orb.render.engines import liquids as L

    cfg = F.FAMILIES[nm]
    rows = [str(j) for j in range(len(L.PRESETS[nm]["protos"]))] + ["all"]
    if cfg.get("role"):
        rows.append("role")
    if cfg.get("fitcore") and cfg["fitcore"] in core.PRESETS:
        rows.append("fitcore")
    return rows


def _ev_lens(nm: str, rows: list[dict]) -> list[int]:
    """`EV_N` lengths (samples): the held-out clips' of the folds (a gesture's whole, a continuous
    sound's unit), in a fixed hashed order, cycled."""
    d = sorted({(r["clip"], r["dur"]) for r in rows if r["family"] == nm and r["cand"] == "engine"}, key=lambda t: _h(t[0]))
    d = d or [("", 6.0)]
    return [max(int(d[i % len(d)][1] * SR), SR // 4) for i in range(EV_N)]


def _ev_job(job):
    """Render every evidence row of one preset `EV_N` times (mono, RMS 0.1; seeds `EV_SEED` + i, the
    same per row) and save the audio the judges see; the median floor of each row's renders."""
    from eval_fit import role_audio

    from orb.eval import refdist
    from orb.render.engines import core
    from orb.render.engines import liquids as L

    nm, lens, paths = job
    dst = os.path.join(paths["ev"], "audio", f"{nm}_ev.npz")
    if os.path.exists(dst) and os.path.exists(dst[:-4] + ".json"):
        with open(dst[:-4] + ".json") as fh:
            return nm, json.load(fh)
    cfg = F.FAMILIES[nm]
    p = L.PRESETS[nm]
    audio, floors = {}, {}
    for row in _ev_rows(nm):
        fls = []
        for i, n in enumerate(lens):
            s = EV_SEED + i
            if row == "role":
                y = role_audio(cfg["role"], n, s)
            elif row == "fitcore":
                y = core.render(cfg["fitcore"], n, SR, np.random.default_rng(s), channels=1)
            else:
                y = fl.render_like(p, n, s, proto=None if row == "all" else int(row))
            y = fl.norm(_fit(np.zeros(n) if y is None else y, n))
            fls.append(_floor(y))
            audio[f"{row}|{i}"] = refdist.clip_for_embedding(y.astype(np.float32), SR).astype(np.float16)
        floors[row] = float(np.median(fls))
        F.free_banks()
    np.savez(dst[:-4] + ".tmp.npz", **audio)
    os.replace(dst[:-4] + ".tmp.npz", dst)
    with open(dst[:-4] + ".json", "w") as fh:
        json.dump(floors, fh)
    return nm, floors


def _f(v, fmt: str = ".3f") -> str:
    return "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else format(v, fmt)


def _ref_label(ref: str | None) -> str:
    from orb.eval import refmap

    if ref is None:
        return "-"
    rc = refmap.REF_CLASSES.get(ref)
    if rc is None:
        return ref
    lab = [f"fsd:{'|'.join(rc.fsd)}"] if rc.fsd else []
    lab += [f"esc:{'|'.join(rc.esc)}"] if rc.esc else []
    return f"{ref}({';'.join(lab)})" if lab else ref


def evidence(paths: dict, names: list[str], jobs: int) -> list[dict]:
    """The evidence table (`EV_COLS`): render (`_ev_job`), embed (`embed_all`), score each row's
    `EV_N` renders against the real class (refdist fused, its real floor at that set size), CLAP
    zero-shot over the families' prompts, the hygiene of the render (`--stage guard` and `cost`,
    the floor vs the held-out recordings'), the tier and the incumbent."""
    import torch

    import eval_quality as eq

    from orb.eval import refdist
    from orb.render.engines import liquids as L

    rows, _ = load_folds(paths)
    names = [nm for nm in names if nm in L.PRESETS]
    os.makedirs(os.path.join(paths["ev"], "audio"), exist_ok=True)
    with ProcessPoolExecutor(jobs) as ex:
        floors = dict(ex.map(_ev_job, [(nm, _ev_lens(nm, rows), paths) for nm in names], chunksize=1))
    log(f"evidence renders: {sum(len(_ev_rows(nm)) for nm in names) * EV_N}")
    epaths = {"audio": os.path.join(paths["ev"], "audio"), "emb": os.path.join(paths["ev"], "emb")}
    wait_for_memory(2.0)
    embed_all(epaths)
    J = json.load(open(paths["judges"]))
    G = json.load(open(paths["guard"]))
    C = json.load(open(paths["cost"])) if os.path.exists(paths["cost"]) else {"presets": {}}
    agg = aggregate(rows)
    ol = outliers(rows, J)
    prompts = J["prompts"]
    fam_of = {F.FAMILIES[n]["prompt"]: n for n in F.FAMILIES}
    cm, cp = eq._load_clap()
    with torch.no_grad():
        T = cm.get_text_features(**eq._to(cp(text=["the sound of " + s for s in prompts], return_tensors="pt", padding=True),
                                          cm.device))
        T = getattr(T, "pooler_output", T)
        T = (T / T.norm(dim=-1, keepdim=True)).cpu().numpy()
    del cm
    labels = json.load(open(os.path.join(epaths["emb"], "ast_labels.json")))
    store = refdist.get_store()
    table_rows = []
    for nm in names:
        cfg = F.FAMILIES[nm]
        own = prompts.index(cfg["prompt"])
        Z = np.load(os.path.join(epaths["emb"], f"{nm}_ev.npz"))
        keys = [str(k) for k in Z["keys"]]
        off = np.r_[0, np.cumsum(Z["nfeat"])]
        ref, _, why = refdist.resolve_family(cfg.get("ref", nm), store)
        rv = [v for k, v in J["clip"].items() if k.split("/")[0] == nm and k.split("/")[-1] == "real"]
        rh = [v["heard"] for v in rv]
        real_share = {pr: rh.count(pr) / len(rh) for pr in set(rh)} if rh else {}
        real_noise = sum(1 for v in rv if v["ast1"] in NOISE_AST) / max(len(rv), 1)  # AST hears noise in real clips too
        judge_real = (J["clap"].get(f"{nm}/real") or {}).get("top1")
        res = {}
        for row in _ev_rows(nm):
            ix = [i for i, k in enumerate(keys) if k.split("|")[0] == row]
            Ec, Ea, Pa = Z["clap"][ix], Z["ast"][ix], Z["astp"][ix].astype(np.float32)
            r = {"n": len(ix), "fused": None, "floor": None}
            if ref is not None:
                X = np.concatenate([Z["feat"][off[i] : off[i + 1]] for i in ix])
                sc = store.score(ref, X, n_clips=len(ix), E={"clap": Ec, "ast": Ea})
                r["fused"], r["floor"] = sc.get("fused"), sc.get("fused_real")
            heard = (Ec @ T.T).argmax(axis=1)
            r["judge"] = float(np.mean(heard == own))
            oth = [prompts[h] for h in heard if h != own]
            r["conf"] = max(sorted(set(oth)), key=oth.count) if oth else None
            r["conf_share"] = oth.count(r["conf"]) / len(heard) if oth else 0.0
            a1 = [labels[int(np.argmax(Pa[i]))] for i in range(len(Pa))]
            r["ast_bad"] = int(sum(t in BAD_AST for t in a1))
            r["ast_noise"] = int(sum(t in NOISE_AST for t in a1))
            r["ast_top"] = max(sorted(set(a1)), key=a1.count)
            res[row] = r
        inc = [(c, res[c]) for c in ("role", "fitcore") if c in res and res[c]["fused"] is not None]
        inc_c, inc_r = min(inc, key=lambda t: t[1]["fused"]) if inc else (None, None)
        if inc_c is None and any(c in res for c in ("role", "fitcore")):  # no referent: the role's judges only
            inc_c = "role" if "role" in res else "fitcore"
            inc_r = res[inc_c]
        inc_name = None if inc_c is None else (cfg["role"] if inc_c == "role" else "fitcore:" + cfg["fitcore"])
        g = G["presets"][nm]
        c = C["presets"].get(nm, {})
        e_agg = agg.get(nm, {}).get("engine", {})
        hiss_ref = e_agg.get("hiss_ref")
        fe = J["fused"].get(f"{nm}/engine", {})
        fc = J["clap"].get(f"{nm}/engine", {})
        n_ol = sum(1 for x in ol if x.split()[0] == nm)
        for row in [r for r in _ev_rows(nm) if r not in ("role", "fitcore")]:
            r = res[row]
            pj = None if row == "all" else g["protos"][int(row)]
            bad = []
            pk = g["peak_default"] if pj is None else max(pj["peak_default"], pj["peak_spread"])
            gd = g["guard_default_db"] if pj is None else max(pj["guard_default_db"], pj["guard_spread_db"])
            if gd > TARGETS["guard_default_db"]:
                bad.append(f"clip(raw peak {pk:.3f})")
            if not (g["finite"] if pj is None else pj["finite"]):
                bad.append("nonfinite")
            if not g["deterministic"]:
                bad.append("nondeterministic")
            if g["edges"] > 1e-4:
                bad.append(f"edge({g['edges']:.1e})")
            if c.get("loop_seam") is not None and c["loop_seam"] > TARGETS["loop_seam"]:
                bad.append(f"seam({c['loop_seam']:.2f})")
            hiss = None if hiss_ref is None else floors[nm][row] - hiss_ref
            if hiss is not None and hiss > TARGETS["hiss_db"]:
                bad.append(f"hiss({hiss:+.1f}dB)")
            if r["ast_noise"] / max(r["n"], 1) > real_noise:
                bad.append(f"noise(AST {r['ast_noise']}/{r['n']} vs real {real_noise:.2f})")
            hyg = "ok" if not bad else "fail:" + "+".join(bad)
            fu, flo = r["fused"], r["floor"]
            ratio = fu / flo if fu is not None and flo else None
            if bad:
                tier = "F"
            elif (ratio is not None and ratio <= 1.25 and judge_real is not None
                  and r["judge"] >= judge_real - 0.10):
                tier = "A"
            elif fu is not None and fu < 0.8 and (r["conf"] is None or r["conf_share"] <= real_share.get(r["conf"], 0.0)):
                tier = "B"
            else:
                tier = "C"
            if inc_r is None:
                best = "engine" if tier != "F" else "none"
            elif (tier != "F" and fu is not None and inc_r["fused"] is not None and fu < inc_r["fused"]
                  and r["judge"] >= inc_r["judge"]):
                best = "engine"
            elif tier != "F" and fu is None and inc_r["fused"] is None and r["judge"] >= inc_r["judge"]:
                best = "engine"
            else:
                best = "incumbent"
            note = []
            if row == "all":
                note.append(f"level {g['level_db']:.1f} dBFS vs target {_f(g['target_db'], '.1f')}")
                note.append(f"held-out folds: engine fused {_f(fe.get('fused'), '.2f')} (real floor "
                            f"{_f(fe.get('fused_real'), '.2f')}), CLAP top-1 {_f(fc.get('top1'), '.2f')}")
                note.append(f"folds hiss {_f(e_agg.get('hiss'), '+.1f')} dB, {n_ol} outlier renders")
                note.append(f"worst corner guard {g['guard_corner_db']:.1f} dB (proto {g['worst_proto']} {g['worst_corner']})")
                if g["nonmonotone"]:
                    note.append("out of order: " + "; ".join(g["nonmonotone"]))
            else:
                note.append(f"level {pj['level_db'] - g['median_db']:+.1f} dB vs the family median")
                note.append(f"corner guard {pj['guard_corner_db']:.1f} dB {pj['worst_corner']}, loudest corner "
                            f"{pj['loud_max_db']:+.1f} dB {pj['loud_max_ctl']}")
            if hiss is not None:
                note.append(f"floor {hiss:+.1f} dB vs real")
            note.append(f"AST {r['ast_top']}" + (f", {r['ast_bad']} bad" if r["ast_bad"] else ""))
            if r["conf"] is not None:
                note.append(f"real clips hear {fam_of.get(r['conf'], r['conf'])} {real_share.get(r['conf'], 0.0):.2f}")
            if ref is None:
                note.append(f"no referent: {why}")
            table_rows.append({
                "engine": "liquids", "preset": nm, "proto": row, "ref_class": _ref_label(ref),
                "n_real": store.info(ref)["n_clips"] if ref is not None else "-", "n_render": r["n"],
                "fused": _f(fu), "floor": _f(flo), "ratio": _f(ratio, ".2f"), "judge_render": _f(r["judge"], ".2f"),
                "judge_real": _f(judge_real, ".2f"),
                "confused_with": "-" if r["conf"] is None else f"{fam_of.get(r['conf'], r['conf'])}:{r['conf_share']:.2f}",
                "level_db": _f(g["level_db"] if pj is None else pj["level_db"], ".1f"), "peak": _f(pk), "hygiene": hyg,
                "incumbent": inc_name or "-", "inc_fused": _f(None if inc_r is None else inc_r["fused"]),
                "inc_judge": _f(None if inc_r is None else inc_r["judge"], ".2f"), "tier": tier, "best": best,
                "note": "; ".join(note)})
        log(f"  evidence {nm}: " + ", ".join(f"{t['proto']} {t['tier']}" for t in table_rows if t["preset"] == nm))
    with open(paths["evidence"], "w") as fh:
        fh.write("\t".join(EV_COLS) + "\n")
        for t in table_rows:
            fh.write("\t".join(str(t[k]).replace("\t", " ") for k in EV_COLS) + "\n")
    log(f"evidence: {paths['evidence']} ({len(table_rows)} rows)")
    return table_rows


def evidence_lines(table_rows: list[dict]) -> list[str]:
    out = ["preset        proto tier  fused  floor ratio judge(real) confused_with      hygiene  best      incumbent"]
    for t in table_rows:
        out.append(f"{t['preset']:13s} {t['proto']:5s} {t['tier']:4s} {t['fused']:>6s} {t['floor']:>6s} {t['ratio']:>5s} "
                   f"{t['judge_render']:>4s}({t['judge_real']:>4s}) {t['confused_with']:18s} {t['hygiene'][:30]:8s} "
                   f"{t['best']:9s} {t['incumbent']} {t['inc_fused']}")
    alls = [t for t in table_rows if t["proto"] == "all"]
    tiers = {k: sum(1 for t in alls if t["tier"] == k) for k in "ABCF"}
    out.append("presets by tier (all rows): " + ", ".join(f"{k} {v}" for k, v in tiers.items())
               + f"; engine best in {sum(1 for t in alls if t['best'] == 'engine')} of {len(alls)}")
    return out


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
    """One folder per family: the shipped preset at 3 seeds next to 3 real recordings (the first
    three held-out clips of fold 0, FSD50K, open licences, credited in INDEX.md), control sweeps,
    and every candidate at the first held-out clip's length (the fold's engine, the shipped
    preset, the role, the fitcore preset) with a real one by another uploader."""
    from orb.render.engines import liquids as L

    os.makedirs(out_dir, exist_ok=True)
    idx = ["# Liquids engine: listening set (local only, never committed)", "",
           "Every file at RMS 0.1 (peak at most 0.9). `engine s1-s3`: the shipped preset as it ships (peak guard on), "
           "three seeds, default controls; `real 1-3`: recordings of the family (FSD50K, the first three held out of "
           "fold 0; credits below); sweeps: one control at a low and a high value; `at real 1`: the candidates at real "
           "1's length (`engine`: the fold's fit, made without real 1's uploader; `shipped`: the committed preset; "
           "`role`: the hand-written role it would replace; `fitcore`: the fitted core preset), and `real-other`: "
           "another uploader's recording.", "",
           "| family | engine s1 | engine s2 | engine s3 | real 1 | real 2 | real 3 | sweeps | at real 1 | real-other |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    credits = ["", "## Recordings (FSD50K)", "", "| file | clip | uploader | licence |", "|---|---|---|---|"]
    for nm in names:
        if nm not in L.PRESETS:
            continue
        p = L.PRESETS[nm]
        os.makedirs(os.path.join(out_dir, nm), exist_ok=True)
        if p["kind"] == "shaped":
            dur = float(np.clip(np.median([q.get("dur", 3.0) for q in p["protos"]]), 1.0, 12.0))
        else:
            dur = 8.0
        n = int(dur * SR)
        cells = []
        for s in (1, 2, 3):
            fn = f"{nm}/engine_s{s}.wav"
            _wav(os.path.join(out_dir, fn), L.render(nm, n, SR, np.random.default_rng(s)))
            cells.append(f"[s{s}]({fn})")
        src = os.path.join(paths["listen_src"], f"{nm}.npz")
        Z = np.load(src) if os.path.exists(src) else None
        reals = json.loads(bytes(Z["_reals"]).decode()) if Z is not None and "_reals" in Z.files else []
        for k in range(3):
            if k < len(reals) and f"ref{k}" in Z.files:
                fn = f"{nm}/real{k + 1}.wav"
                _wav(os.path.join(out_dir, fn), Z[f"ref{k}"].astype(np.float32))
                cells.append(f"[fsd {reals[k]['id']}]({fn})")
                credits.append(f"| {fn} | freesound {reals[k]['id']} | {reals[k]['uploader']} | {reals[k]['license']} |")
            else:
                cells.append("-")
        sw = []
        for c in list(p["controls"]) + ["size"]:
            lo, hi = SWEEPS.get(c, (0.5, 2.0))
            if c == "fill":
                continue
            for v in (lo, hi):
                fn = f"{nm}/{c}_{v:g}.wav"
                _wav(os.path.join(out_dir, fn), L.render(nm, n, SR, np.random.default_rng(1), **{c: v}))
                sw.append(f"[{c} {v:g}]({fn})")
        cells.append(" ".join(sw))
        if Z is not None:
            at = []
            for key in ("engine", "shipped", "role", "fitcore"):
                if key in Z.files:
                    fn = f"{nm}/at_real1_{key}.wav"
                    _wav(os.path.join(out_dir, fn), Z[key].astype(np.float32))
                    at.append(f"[{key}]({fn})")
            cells.append(" ".join(at) or "-")
            oth = bytes(Z["_other"]).decode() if "_other" in Z.files else None
            if oth is not None and "real" in Z.files:
                fn = f"{nm}/real_other.wav"
                _wav(os.path.join(out_dir, fn), Z["real"].astype(np.float32))
                cells.append(f"[fsd {oth}]({fn})")
                om = json.loads(bytes(Z["_other_meta"]).decode()) if "_other_meta" in Z.files else {}
                credits.append(f"| {fn} | freesound {oth} | {om.get('uploader', '-')} | {om.get('license', '-')} |")
            else:
                cells.append("-")
        else:
            cells += ["-", "-"]
        idx.append(f"| {nm} | " + " | ".join(cells) + " |")
        log(f"  listen {nm}")
    with open(os.path.join(out_dir, "INDEX.md"), "w") as fh:
        fh.write("\n".join(idx + credits) + "\n")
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
    ap.add_argument("--stage", choices=("folds", "judge", "cost", "guard", "evidence", "listen", "report"), default="report")
    ap.add_argument("--reuse", default=None, help="judge: a previous run's prefix (PREFIX_audio/, PREFIX_emb/)")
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
        embed_all(paths, a.reuse and os.path.expanduser(a.reuse))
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
    elif a.stage == "guard":
        g = guard_and_levels(names, a.jobs)
        with open(paths["guard"], "w") as fh:
            json.dump(g, fh, indent=1)
        print("\n".join(guard_lines(g)))
        fails = check({}, None, None, g)
        for f in fails:
            print("FAIL", f)
        print("targets: OK" if not fails else f"targets: {len(fails)} FAILED")
    elif a.stage == "evidence":
        print("\n".join(evidence_lines(evidence(paths, names, a.jobs))))
    elif a.stage == "listen":
        listen(os.path.expanduser(a.listen), paths, names)
    else:
        report(paths, a.out, names)


if __name__ == "__main__":
    main()
