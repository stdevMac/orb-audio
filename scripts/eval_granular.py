"""Evaluate the granular engine against real recordings, the hand-written roles
and the fitcore presets, leaving one group of uploaders out at a time.

    PYTHONPATH=src:scripts python scripts/eval_granular.py [--family fire ...] [--jobs 4] [--out eval.json]
        [--listen ~/orb-work/listen/granular] [--no-judges]
    PYTHONPATH=src:scripts taskset -c 3 python scripts/eval_granular.py --cost   # render cost and peaks, one core

Per family, the uploaders of its open clips (`fit_granular.family_clips`) are
split into `--folds` groups. For each group the family is fitted
(`fit_granular.fit_family`) on the clips of the *other* uploaders only, and
every held-out clip (by default every clip of the family: each is held out
once; its analysed unit: the steady middle of a bed, the active part of
footsteps, the strokes of a gesture, at most `--dur` s) is compared with the
candidates of the same length, all at RMS 0.1:

    engine   the fold's fit, rendered (`fit.granular.render_like`)
    shipped  the committed preset; its rows on its own training clips are
             flagged `leak` and left out of its medians and judges
    role     the hand-written role it would replace (`eval_fit.role_audio`)
    fitcore  the fitcore texture preset of the same sound, if any
    real     a recording of the same class by another uploader (real-real)

Metrics (lower is better; medians over held-out clips):

    logmel / spectrum / modspec   `orb.fit.metrics`
    events    `microevents.distance` of the micro-events, detected with the
              *held-out recording's* thresholds (the detector of eval_fit)
    crest     |crest factor error| in dB
    bed       bed-to-grain energy ratio minus the clip's, dB, signed (> 0: hiss)
    wobble    2-20 Hz envelope modulation depth minus the clip's, dB, signed
    harm      |periodicity difference| (harmonic-to-noise), + f0 error if tonal
    fused     `refdist.distance(...)["fused"]` of the set of renders, with
              CLAP and AST embeddings (1.0 = as far as a different sound)
    clap      CLAP zero-shot over the families' prompts: top-1 / top-5
    ast       AST top-3; a top-1 in `BAD_AST` (static, noise, speech...) fails

Caveats printed with the table: the refdist store's reference set contains
the held-out recordings (it favours `real`), and the fitcore presets were
fitted on library clips that may include held-out ones (it favours
`fitcore`). ESC-50 is never used.

`--cost` renders each written preset for 10 s at default controls on the
current core (run it under `taskset -c N`, `OMP_NUM_THREADS=1`) and reports
CPU time over audio time (process CPU time: not inflated by other load on the
box; the wall time is printed too), then renders a grid of extreme controls
and checks the peaks stay at or under 1.0 with no limiter.

Every clip and candidate is written as one row to `<out>_clips.tsv`, and the
engine / shipped renders a listener would hear as wrong (hiss, wobble,
harmonic-to-noise, character: `FLAG`) are listed one per clip. Folds are
checkpointed in `<out>_folds/`, the CLAP / AST embeddings chunk by chunk in
`<out>_emb/` and the judges in `<out>_judges.json`: a run that was cut off
resumes (delete all three after a code or preset change; candidates are
loudness-normalised, so a gain-only change of the presets leaves them valid).

The targets are fixed in `TARGETS` below, before any result was seen. The
script ends with `targets: OK` or `targets: N FAILED`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import fit_granular as F  # noqa: E402

from orb.fit import SR, metrics, microevents  # noqa: E402
from orb.fit import granular as fg  # noqa: E402

CANDS = ("engine", "shipped", "role", "fitcore", "real")
MKEYS = ("logmel", "spectrum", "modspec", "events", "crest", "bed", "bed_ref", "wobble", "harm")
# what a listener hears as wrong, per clip (flags, not targets): bed louder than real (hiss),
# 2-20 Hz modulation stronger than real (wobble), periodicity off (harmonic-to-noise), not recognised
FLAG = {"bed": 3.0, "wobble": 3.0, "harm": 0.3, "clap_rank": 5}


def wobble_db(x: np.ndarray, sr: int = SR) -> float:
    """2-20 Hz envelope modulation depth, dB: the RMS of the 2-20 Hz part of
    each octave band's 10 ms envelope over its mean, averaged over 6 bands
    from 125 Hz."""
    hop = sr // 100
    nf = (len(x) - 2 * hop) // hop
    if nf < 64:
        return float("nan")
    win = np.hanning(2 * hop)
    fr = np.stack([x[i * hop : i * hop + 2 * hop] * win for i in range(nf)])
    P = np.abs(np.fft.rfft(fr, axis=1)) ** 2
    f = np.fft.rfftfreq(2 * hop, 1 / sr)
    mf = np.fft.rfftfreq(nf, 0.01)
    sel = (mf >= 2) & (mf <= 20)
    out = []
    for lo in 125 * 2.0 ** np.arange(6):
        b = (f >= lo) & (f < 2 * lo)
        if not b.any():
            continue
        e = np.sqrt(P[:, b].sum(axis=1))
        m = e.mean()
        if m <= 0:
            continue
        S = np.abs(np.fft.rfft((e - m) * np.hanning(nf))) ** 2
        out.append(np.sqrt(S[sel].sum() / max(S[1:].sum(), 1e-30)) * np.std(e) / m)
    return float(20 * np.log10(max(np.mean(out), 1e-6))) if out else float("nan")


BAD_AST = ("Static", "White noise", "Pink noise", "Silence", "Speech", "Music", "Hum", "Sine wave", "Noise")

# Fixed before the first result was seen. Never loosened.
TARGETS = {
    "events_vs_real": 2.0,  # every family: engine events <= 2.0 x real-real events
    "events_vs_incumbent": True,  # every family with a role or fitcore preset: engine events < the best of them
    "crest_db": 6.0,  # every family: engine |crest error| <= 6 dB
    "modspec_vs_real": (1.5, 0.8),  # engine modspec <= 1.5 x real-real in >= 80 % of families
    "spectrum_vs_real": (1.5, 0.8),  # same for the long-term spectrum
    "fused_vs_role": 0.7,  # engine fused < role fused in >= 70 % of the families with a role and a referent
    "fused_max": 1.0,  # every family with a referent: engine fused < 1.0 (closer than a different sound)
    "clap_top5": 0.6,  # engine renders: CLAP top-5 rate over all families
    "clap_top1_vs_real": 0.8,  # engine top-1 rate >= 0.8 x the real recordings' top-1 rate
    "ast_bad": 0,  # engine renders whose AST top-1 is in BAD_AST
    "cost_rt": 0.5,  # every preset, default controls, one core: CPU time <= 0.5 x real time
    "peak": 1.0,  # every preset, extreme-control grid: max |y| <= 1.0, all finite
    # Added 2026-11-24 before this eval's first result, after a listener heard the fitcore fire's hiss bed
    # as noise: the engine fire's median bed-to-grain ratio may not exceed the real clips' (signed error <= 0 dB).
    "fire_bed_db": 0.0,
}


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def _h(s: str) -> str:
    return hashlib.md5(s.encode()).hexdigest()


def folds(an: list[dict], k: int, held: int) -> list[tuple[list[dict], list[dict]]]:
    """(train, held-out) per fold: uploaders in a fixed hashed order, dealt
    into `k` groups; the held-out set is at most `held` clips of the group,
    one per uploader first."""
    ups = sorted({a["clip"]["uploader"] for a in an}, key=_h)
    group = {u: i % k for i, u in enumerate(ups)}
    out = []
    for f in range(k):
        test = [a for a in an if group[a["clip"]["uploader"]] == f]
        train = [a for a in an if group[a["clip"]["uploader"]] != f]
        seen, first, rest = set(), [], []
        for a in test:
            (rest if a["clip"]["uploader"] in seen else first).append(a)
            seen.add(a["clip"]["uploader"])
        out.append((train, (first + rest)[: held or None]))
    return out


def _fit(x: np.ndarray, n: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x.mean(axis=1) if x.ndim == 2 else x
    return np.r_[x, np.zeros(max(0, n - len(x)))][:n]


def candidates(name: str, p: dict, ref: np.ndarray, other: np.ndarray | None, seed: int) -> dict:
    """The four candidates for one held-out unit `ref`, mono, its length, RMS 0.1."""
    from eval_fit import role_audio

    cfg = F.FAMILIES[name]
    n = len(ref)
    from orb.render.engines import granular as G

    out = {"engine": fg.render_like(p, n, seed)}
    if name in G.PRESETS:  # the preset that ships (fitted on all the clips: see the `leak` flag)
        out["shipped"] = fg.render_like(G.PRESETS[name], n, seed)
    if cfg.get("role"):
        out["role"] = role_audio(cfg["role"], n, seed)
    if cfg.get("fitcore"):
        from orb.render.engines import core

        out["fitcore"] = core.render(cfg["fitcore"], n, SR, np.random.default_rng(seed), channels=1)
    if other is not None:
        out["real"] = other
    return {k: fg.norm(_fit(v, n)) for k, v in out.items() if v is not None and np.abs(v).max() > 0}


def scores(R: dict, y: np.ndarray) -> dict:
    from eval_fit import texture_scores

    s = texture_scores(R, y)
    if "split" not in R:
        R["split"] = fg.split_ratio(R["x"], SR)
        R["wobble"] = wobble_db(R["x"], SR)
    # bed-to-grain energy ratio of the candidate minus the held-out recording's, dB, signed:
    # > 0 means the bed (hiss) is louder against the grains than in the real clip
    return {"logmel": float(metrics.logmel_distance(R["x"], y, SR)), "spectrum": s["spectrum"], "modspec": s["modspec"],
            "events": s["events"], "crest": s["crest"], "bed": fg.split_ratio(y, SR) - R["split"], "bed_ref": R["split"],
            # signed, dB: > 0 = more 2-20 Hz wobble than the real clip; harm: |periodicity difference| (+ f0 error)
            "wobble": wobble_db(y, SR) - R["wobble"], "harm": s["harm"]}


def _fold_job(job):
    """Fit one fold, score its held-out clips. Returns rows and the audio to embed."""
    from eval_fit import texture_ref

    name, fold, train, test, others, dur, keep_audio = job
    t0 = time.time()
    p = F.fit_family(name, train)
    kind = F.FAMILIES[name]["kind"]
    from orb.render.engines import granular as G

    # the shipped preset's training clips: its rows on those clips are flagged `leak` and left out of its summary
    credits = " ".join(G.source(name)) if name in G.PRESETS else ""
    rows, audio = [], []
    for i, a in enumerate(test):
        u = F.load_unit(a["clip"], kind)
        if u is None or len(u) < SR:
            continue
        ref = fg.norm(u[: int(dur * SR)])
        o = others[i % len(others)] if others else None
        other = None
        if o is not None:
            v = F.load_unit(o["clip"], kind)
            if v is not None and len(v) >= SR // 2:
                other = np.resize(v, len(ref)) if len(v) < len(ref) else v[: len(ref)]
        seed = int(_h(a["clip"]["id"])[:6], 16)
        C = candidates(name, p, ref, other, seed)
        R = texture_ref(ref)
        for c, y in C.items():
            rows.append({"family": name, "fold": fold, "clip": a["clip"]["id"], "uploader": a["clip"]["uploader"],
                         "other": o["clip"]["id"] if (c == "real" and o) else None, "cand": c,
                         "leak": c == "shipped" and f"clip {a['clip']['id']} by" in credits, **scores(R, y)})
            # float16 (RMS 0.1, peaks well under 1): every clip of every family is kept for the judges
            audio.append(((name, fold, a["clip"]["id"], c), y.astype(np.float16) if keep_audio else None))
        if keep_audio:
            audio.append(((name, fold, a["clip"]["id"], "ref"), ref.astype(np.float16)))
    return name, fold, rows, audio, {"cal": p["cal"], "n_train": len(train), "s": round(time.time() - t0, 1)}


def run(names: list[str], jobs: int, k: int, held: int, dur: float, ckpt: str = "") -> tuple[list[dict], dict, dict]:
    """Fit and score every fold. With `ckpt`, each finished fold is saved there
    (`<family>_<fold>_k<k>_h<held>_d<dur>.pkl`) and reloaded on a rerun, so a run
    that was cut off resumes. Delete the directory after a change to the code or the presets.
    The pickles are this script's own local output (float arrays and dicts), never downloaded."""
    import pickle

    A = F.analyse_all(names, jobs)
    todo = []
    for name in names:
        an = A[name]
        if len({a["clip"]["uploader"] for a in an}) < k + 1:
            log(f"{name}: {len(an)} clips, too few uploaders for {k} folds; skipped")
            continue
        fl = folds(an, k, held)
        for f, (train, test) in enumerate(fl):
            others = [b for g, (_, t) in enumerate(fl) if g != f for b in t]  # other uploaders' held-out clips
            todo.append((name, f, train[: F.FIT_CAP], test, others, dur, True))
    rows, audio, info = [], {}, {}

    def path(name, fold):
        return os.path.join(ckpt, f"{name}_{fold}_k{k}_h{held}_d{dur:g}.pkl")

    def take(res, saved):
        name, fold, r, au, inf = res
        rows.extend(r)
        audio.update(dict(au))
        info[f"{name}/{fold}"] = inf
        log(f"  {name} fold {fold}: {len(r)} rows, fit on {inf['n_train']} clips in {inf['s']} s{saved}, cal {inf['cal']}")

    if ckpt:
        os.makedirs(ckpt, exist_ok=True)
        left = []
        for job in todo:
            pth = path(job[0], job[1])
            if os.path.exists(pth):
                with open(pth, "rb") as fh:
                    take(pickle.load(fh), " (checkpoint)")
            else:
                left.append(job)
        todo = left
    log(f"{len(todo)} folds to run")
    with ProcessPoolExecutor(jobs) as ex:
        for res in ex.map(_fold_job, todo, chunksize=1):
            if ckpt:
                tmp = path(res[0], res[1]) + ".tmp"
                with open(tmp, "wb") as fh:
                    pickle.dump(res, fh)
                os.replace(tmp, path(res[0], res[1]))
            take(res, "")
    return rows, audio, info


# -- judges ---------------------------------------------------------------------------


def chunked(tag: str, keys: list, xs: list, fn, emb_dir: str = "", size: int = 96) -> np.ndarray:
    """`fn` over `xs` in chunks of `size`; with `emb_dir`, each chunk's rows are
    saved (`<tag>_<i>_<hash of its keys>.npy`, numbers only) and reused on a rerun."""
    out = []
    for i in range(0, len(xs), size):
        h = hashlib.md5(repr(keys[i: i + size]).encode()).hexdigest()[:12]
        pth = os.path.join(emb_dir, f"{tag}_{i // size}_{h}.npy") if emb_dir else ""
        if pth and os.path.exists(pth):
            out.append(np.load(pth))
            continue
        e = np.asarray(fn(xs[i: i + size]), dtype=np.float32)
        if pth:
            os.makedirs(emb_dir, exist_ok=True)
            np.save(pth + ".tmp.npy", e)
            os.replace(pth + ".tmp.npy", pth)
        out.append(e)
        log(f"  {tag}: {min(i + size, len(xs))}/{len(xs)} clips")
    return np.concatenate(out, axis=0)


def judge(rows: list[dict], audio: dict, names: list[str], emb_dir: str = "") -> dict:
    """refdist fused per family x candidate, CLAP zero-shot, AST top-3. With
    `emb_dir`, the embeddings are saved chunk by chunk, so a cut-off run resumes."""
    import torch

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    import eval_quality as eq
    import eval_refdist as er

    from orb.eval import refdist

    leaked = {(r["family"], r["clip"]) for r in rows if r.get("leak")}
    keys = [kk for kk in audio if kk[3] != "ref" and audio[kk] is not None
            and not (kk[3] == "shipped" and (kk[0], kk[2]) in leaked)]
    # what the embedders see (48 kHz, trimmed, peak 0.5); the fold audio is dropped as it is converted
    # (all but fold 0, which the listening set needs) to keep the memory at one copy
    xs = []
    for kk in keys:
        xs.append(refdist.clip_for_embedding(audio[kk].astype(np.float32), SR))
        if kk[1] != 0:
            audio[kk] = None
    for kk in [kk for kk in audio if kk[3] == "ref" and kk[1] != 0]:
        audio[kk] = None
    log(f"embedding {len(xs)} clips")
    cm, cp = eq._load_clap()
    Ec = chunked("clap", keys, xs, lambda c: eq._clap_embed(cm, cp, c).numpy(), emb_dir)
    Ec = torch.from_numpy(Ec)
    prompts = [F.FAMILIES[n]["prompt"] for n in names]
    with torch.no_grad():
        T = cm.get_text_features(**eq._to(cp(text=["the sound of " + s for s in prompts], return_tensors="pt", padding=True),
                                          cm.device))
        T = getattr(T, "pooler_output", T)
        T = (T / T.norm(dim=-1, keepdim=True)).cpu()
    S = (Ec @ T.T).numpy()
    Ec = Ec.numpy()
    del cm
    labels = []

    def ast(c):
        ea, pa, lab = er.ast_embed(c)
        labels[:] = list(lab)
        return np.concatenate([np.asarray(ea, dtype=np.float32), np.asarray(pa, dtype=np.float32)], axis=1)

    EP = chunked("ast", keys, xs, ast, emb_dir)
    if not labels:  # every chunk came from the cache: the label names of one tiny call
        ast(xs[:1])
    na = EP.shape[1] - len(labels)
    Ea, Pa = EP[:, :na], EP[:, na:]
    out: dict = {"fused": {}, "clap": {}, "ast": {}, "clip": {}}
    store = refdist.get_store()
    for nm in names:
        own = names.index(nm)
        for c in CANDS:
            ix = [i for i, kk in enumerate(keys) if kk[0] == nm and kk[3] == c]
            if not ix:
                continue
            fam = F.FAMILIES[nm].get("ref", nm)
            try:
                d = refdist.distance([xs[i] for i in ix], fam, refdist.SR, store=store,
                                     embeddings={"clap": Ec[ix], "ast": Ea[ix]})
                out["fused"][f"{nm}/{c}"] = {"fused": d.get("fused"), "fused_real": d.get("fused_real"),
                                             "combined": (d.get("combined") or {}).get("score"), "match": d.get("match")}
            except KeyError as e:
                out["fused"][f"{nm}/{c}"] = {"fused": None, "why": str(e)}
            s = S[ix]
            rank = (s > s[:, own][:, None]).sum(axis=1)
            top3 = [[labels[j] for j in np.argsort(-Pa[i])[:3]] for i in ix]
            out["clap"][f"{nm}/{c}"] = {"n": len(ix), "top1": float(np.mean(rank == 0)), "top5": float(np.mean(rank < 5)),
                                        "heard": [prompts[j] for j in s.argmax(axis=1)]}
            out["ast"][f"{nm}/{c}"] = {"top3": top3, "bad": int(sum(t[0] in BAD_AST for t in top3))}
            for i, ii in enumerate(ix):  # every clip on its own
                out["clip"][f"{nm}/{keys[ii][2]}/{c}"] = {"clap_rank": int(rank[i]), "heard": prompts[int(s[i].argmax())],
                                                          "ast1": top3[i][0], "ast_bad": top3[i][0] in BAD_AST}
    return out


# -- cost and peaks ------------------------------------------------------------------


def _bench() -> float:
    """CPU seconds of a fixed numpy workload (a yardstick of this core)."""
    r = np.random.default_rng(0).standard_normal(1 << 20)
    t0 = time.process_time()
    for _ in range(20):
        np.fft.irfft(np.fft.rfft(r) * 0.5)
    return time.process_time() - t0


def cost_and_peaks(names: list[str]) -> dict:
    from orb.render.engines import granular as G

    out = {"bench_s": round(_bench(), 3), "presets": {}}
    for nm in names:
        if nm not in G.PRESETS:
            continue
        p = G.PRESETS[nm]
        n = 10 * SR
        G.render(nm, SR, SR, np.random.default_rng(0))  # warm
        t0, c0 = time.time(), time.process_time()
        y = G.render(nm, n, SR, np.random.default_rng(1))
        cpu, wall = time.process_time() - c0, time.time() - t0
        grid = [{}, {"intensity": 2.0, "size": 2.0}, {"density": 8.0}, {"density": 8.0, "intensity": 2.0, "size": 2.0},
                {"density": 0.0}, {"intensity": 0.1, "size": 0.25}, {"width": 1.0}]
        if "wetness" in p["controls"]:
            grid += [{"wetness": 1.0, "intensity": 2.0}, {"wetness": 0.0}]
        if p["kind"] == "steps":
            grid += [{"pace": 4.0, "weight": 2.0, "intensity": 2.0, "size": 2.0}, {"pace": 0.25, "weight": 0.25}]
        pk, finite = float(np.abs(y).max()), bool(np.isfinite(y).all())
        for g in grid:
            for s in range(3):
                z = G.render(nm, 6 * SR, SR, np.random.default_rng(100 + s), **g)
                finite &= bool(np.isfinite(z).all())
                pk = max(pk, float(np.abs(z).max()))
        out["presets"][nm] = {"cpu_rt": round(cpu / 10.0, 4), "wall_rt": round(wall / 10.0, 4), "peak": round(pk, 3),
                              "finite": finite, "rms": round(float(np.sqrt(np.mean(y**2))), 4)}
        log(f"  {nm}: cpu {cpu / 10:.3f} x RT, wall {wall / 10:.3f} x RT, peak over the grid {pk:.3f}")
    return out


# -- report --------------------------------------------------------------------------


def aggregate(rows: list[dict]) -> dict:
    agg: dict = {}
    for r in rows:
        if r.get("leak"):  # the shipped preset on one of its own training clips: not a held-out score
            continue
        agg.setdefault(r["family"], {}).setdefault(r["cand"], []).append(r)
    return {f: {c: {"n": len(v), **{k: float(np.nanmedian([x[k] for x in v])) for k in MKEYS}} for c, v in d.items()}
            for f, d in agg.items()}


def outliers(rows: list[dict], J: dict | None) -> list[str]:
    """Every engine / shipped render a listener would hear as wrong, one line per clip."""
    out = []
    pc = (J or {}).get("clip", {})
    for r in rows:
        if r["cand"] not in ("engine", "shipped") or r.get("leak"):
            continue
        why = []
        if r["bed"] > FLAG["bed"]:
            why.append(f"hiss: bed {r['bed']:+.1f} dB vs real")
        if np.isfinite(r["wobble"]) and r["wobble"] > FLAG["wobble"]:
            why.append(f"wobble: 2-20 Hz {r['wobble']:+.1f} dB vs real")
        if r["harm"] > FLAG["harm"]:
            why.append(f"harmonic-to-noise off by {r['harm']:.2f}")
        j = pc.get(f"{r['family']}/{r['clip']}/{r['cand']}")
        if j and (j["clap_rank"] >= FLAG["clap_rank"] or j["ast_bad"]):
            why.append(f"character: CLAP rank {j['clap_rank']} (hears {j['heard']}), AST {j['ast1']}")
        if why:
            out.append(f"{r['family']:17s} {r['cand']:8s} clip {r['clip']}: " + "; ".join(why))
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
        if f == "fire" and e["bed"] > T["fire_bed_db"]:
            fails.append(f"fire: bed-to-grain {e['bed']:+.1f} dB vs the real clips > {T['fire_bed_db']:+.1f}")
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
        w = lambda vs, key: sum(v[key] * v["n"] for v in vs) / max(sum(v["n"] for v in vs), 1)  # noqa: E731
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
    return fails


def table(agg: dict, J: dict | None) -> str:
    lines = ["family            cand     n  logmel spectrum modspec events crest   bed wobble harm  fused  clap1 clap5  ast top-1"]
    for f in sorted(agg):
        for c in CANDS:
            if c not in agg[f]:
                continue
            m = agg[f][c]
            fu = cl = ast = None
            if J:
                fu = J["fused"].get(f"{f}/{c}", {}).get("fused")
                cl = J["clap"].get(f"{f}/{c}")
                a = J["ast"].get(f"{f}/{c}")
                ast = a["top3"][0][0] if a and a["top3"] else None
            lines.append(f"{f:17s} {c:8s} {m['n']:2d} {m['logmel']:7.2f} {m['spectrum']:8.2f} {m['modspec']:7.2f} "
                         f"{m['events']:6.2f} {m['crest']:5.1f} {m['bed']:+5.1f} {m['wobble']:+6.1f} {m['harm']:4.2f} "
                         + (f"{fu:6.2f}" if fu is not None else "     -")
                         + (f" {cl['top1']:5.2f} {cl['top5']:5.2f}" if cl else "     -     -") + f"  {ast or '-'}")
    if "fire" in agg:
        d = agg["fire"]
        lines.append("fire bed-to-grain (dB, median): real clips " + f"{d[next(iter(d))]['bed_ref']:+.1f}; error vs real "
                     + ", ".join(f"{c} {d[c]['bed']:+.1f}" for c in CANDS if c in d) + " (> 0 = hiss louder than real)")
    lines.append("medians over every held-out clip. engine = fitted without the clip's uploader; shipped = the committed "
                 "preset, on the clips it was not fitted on. bed = bed-to-grain ratio minus the clip's, dB (> 0 = hiss "
                 "louder than real); wobble = 2-20 Hz envelope modulation minus the clip's, dB; harm = |periodicity "
                 "difference| (harmonic-to-noise)")
    return "\n".join(lines)


def listen(out_dir: str, audio: dict, rows: list[dict]) -> None:
    """Fold 0, first held-out clip per family: ref, engine, role, fitcore, real-other."""
    import soundfile as sf

    os.makedirs(out_dir, exist_ok=True)
    idx = ["# Granular engine: listening set (not committed)", "",
           "Per family, the first held-out recording of fold 0 (the engine was fitted without its uploader) and the "
           "candidates at the same length, each peak-normalised to 0.5, mono. `real-other` is another uploader's recording.", "",
           "| family | ref (held out) | engine | shipped | role | fitcore | real-other |", "|---|---|---|---|---|---|---|"]
    first: dict[str, str] = {}
    for r in rows:
        if r["fold"] == 0:
            first.setdefault(r["family"], r["clip"])
    for nm, cid in sorted(first.items()):
        for c in ("ref",) + CANDS:
            y = audio.get((nm, 0, cid, c))
            if y is not None:
                y = np.asarray(y, dtype=np.float32)
                sf.write(os.path.join(out_dir, f"{nm}__{c}.wav"), np.clip(y * 0.5 / max(np.abs(y).max(), 1e-9), -1, 1), SR)
        oth = next((r["other"] for r in rows if r["family"] == nm and r["clip"] == cid and r["cand"] == "real"), None)
        cfg = F.FAMILIES[nm]
        cell = lambda c, label: f"[{label}]({nm}__{c}.wav)" if os.path.exists(os.path.join(out_dir, f"{nm}__{c}.wav")) else "-"  # noqa: E731
        idx.append(f"| {nm} | {cell('ref', 'fsd ' + cid)} | {cell('engine', 'engine')} | {cell('shipped', 'shipped')} "
                   f"| {cell('role', cfg.get('role') or '-')} "
                   f"| {cell('fitcore', cfg.get('fitcore') or '-')} | {cell('real', 'fsd ' + str(oth))} |")
    with open(os.path.join(out_dir, "index.md"), "w") as fh:
        fh.write("\n".join(idx) + "\n")
    log(f"listening set: {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", nargs="*", default=None)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--held", type=int, default=0,
                    help="held-out clips per fold (0 = all: every clip of every uploader is scored once, held out)")
    ap.add_argument("--dur", type=float, default=10.0)
    ap.add_argument("--no-judges", action="store_true")
    ap.add_argument("--cost", action="store_true", help="only the render cost and the peak grid of the written presets")
    ap.add_argument("--out", default=os.path.expanduser("~/orb-work/granular/eval.json"))
    ap.add_argument("--listen", default="")
    ap.add_argument("--no-resume", action="store_true",
                    help="do not save or reuse the per-fold checkpoints in <out>_folds/ (delete them after a code change)")
    a = ap.parse_args()
    names = a.family or list(F.FAMILIES)
    if a.cost:
        c = cost_and_peaks(names)
        fails = check({}, None, c)
        path = os.path.splitext(a.out)[0] + "_cost.json"
        with open(path, "w") as fh:
            json.dump(c, fh, indent=1)
        for f in fails:
            print("FAIL", f)
        print("targets: OK" if not fails else f"targets: {len(fails)} FAILED")
        return
    ckpt = "" if a.no_resume else os.path.splitext(a.out)[0] + "_folds"
    rows, audio, info = run(names, a.jobs, a.folds, a.held, a.dur, ckpt)
    agg = aggregate(rows)
    J = None
    jpath = os.path.splitext(a.out)[0] + "_judges.json"  # resumable: delete it with the fold checkpoints
    if not a.no_judges:
        if ckpt and os.path.exists(jpath):
            J = json.load(open(jpath))
        else:
            J = judge(rows, audio, [n for n in names if n in agg], ckpt and os.path.splitext(a.out)[0] + "_emb")
            with open(jpath, "w") as fh:
                json.dump(J, fh, default=str)
    cost = None
    cpath = os.path.splitext(a.out)[0] + "_cost.json"
    if os.path.exists(cpath):
        cost = json.load(open(cpath))
    if a.listen:
        listen(os.path.expanduser(a.listen), audio, rows)
    fails = check(agg, J, cost)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump({"targets": TARGETS, "agg": agg, "judges": J, "cost": cost, "folds": info, "rows": rows, "failures": fails},
                  fh, indent=1, default=str)
    print(table(agg, J))
    # every clip, every candidate: one row each
    tsv = os.path.splitext(a.out)[0] + "_clips.tsv"
    cols = ("family", "fold", "clip", "uploader", "cand", "leak") + MKEYS
    pc = (J or {}).get("clip", {})
    with open(tsv, "w") as fh:
        fh.write("\t".join(cols + ("clap_rank", "clap_heard", "ast_top1")) + "\n")
        for r in rows:
            j = pc.get(f"{r['family']}/{r['clip']}/{r['cand']}", {})
            fh.write("\t".join(str(r[k]) if not isinstance(r[k], float) else f"{r[k]:.3f}" for k in cols)
                     + f"\t{j.get('clap_rank', '')}\t{j.get('heard', '')}\t{j.get('ast1', '')}\n")
    print(f"per-clip rows: {tsv}")
    ol = outliers(rows, J)
    nclips = len({(r["family"], r["clip"]) for r in rows})
    print(f"outliers a listener would hear ({len(ol)} engine/shipped renders over {nclips} held-out clips; flags at "
          f"bed > +{FLAG['bed']} dB, wobble > +{FLAG['wobble']} dB, harm > {FLAG['harm']}, CLAP rank >= {FLAG['clap_rank']} or AST noise/speech):")
    for line in ol:
        print("  " + line)
    per = {}
    for line in ol:
        per[line.split()[0]] = per.get(line.split()[0], 0) + 1
    print("outliers per family: " + (", ".join(f"{k} {v}" for k, v in sorted(per.items())) or "none"))
    print("caveats: the refdist reference set contains the held-out recordings (favours `real`); the fitcore presets "
          "may have been fitted on held-out clips (favours `fitcore`).")
    if cost is None:
        print("no cost file: run with --cost first (under taskset) to include the cost and peak targets")
    for f in fails:
        print("FAIL", f)
    print("targets: OK" if not fails else f"targets: {len(fails)} FAILED")


if __name__ == "__main__":
    main()
