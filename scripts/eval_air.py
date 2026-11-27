"""Evaluate the air engine against real recordings, the hand-written roles and
the fitcore presets, leaving one group of uploaders out at a time.

    PYTHONPATH=src:scripts python scripts/eval_air.py [--family wind ...] [--jobs 4] [--out eval.json] [--no-judges]
    PYTHONPATH=src:scripts taskset -c 3 python scripts/eval_air.py --cost      # render cost and peaks, one core
    PYTHONPATH=src:scripts python scripts/eval_air.py --listen ~/orb-work/listen/air   # the listening set

Per family, the uploaders of its open clips (`fit_air.family_clips`, every
clip on disk) are dealt into `--folds` groups. For each group the family is
fitted (`fit_air.fit_family`, from the cached per-clip fits of the *other*
uploaders' clips only, the first FIT_CAP of them as for the shipped fit) and
every clip of the group is scored: every clip of every family is held out
once. The held-out unit is the analysed part of the clip (a bed's middle, at
most `--dur` s; for whooshes and sprays the window around its strongest
analysed event). The candidates, same length, RMS 0.1, mono:

    engine   the fold's fit, rendered at default controls (for an event at the
             real event's peak / onset)
    shipped  the committed preset; its rows on its own training clips are
             flagged `leak` and left out of its medians and judges
    role     the hand-written role it would replace (`eval_fit.role_audio`,
             `role_event` aligned at the peak), when there is one
    fitcore  the fitcore texture preset of the same sound, if any
    real     a recording of the same family by another uploader (real-real)

Metrics (medians over the held-out clips):

    logmel / spectrum / modspec   `orb.fit.metrics` (lower is better)
    events   beds: `microevents.distance` of the micro-events with the held-out
             recording's thresholds; whooshes / bursts: the analysed event's
             error (`orb.fit.air._row_err`: rise / fall times, centroid and
             its trajectory, profile; or the burst's attack / hold / release /
             spectrum), the candidate re-analysed as the recording was
    crest    |crest factor error|, dB
    hiss     share of the power above 4 kHz minus the clip's, dB, signed (> 0: hissier than real)
    floor    10th percentile of the 10 ms frame levels re the 95th, minus the
             clip's, dB, signed (> 0: a noise floor where the real is quieter)
    wobble   2-20 Hz envelope modulation depth minus the clip's, dB, signed
             (> 0: wobbles more than real; "bubbles")
    harm     |periodicity difference| (harmonic-to-noise), + f0 error if tonal
    fused    `refdist.distance(...)["fused"]` of the renders (1.0 = as far as a different sound)
    clap     CLAP zero-shot over the families' prompts and `DISTRACT`: top-1 / top-5
    ast      AST top-3; a top-1 in `BAD_AST` (static, noise, speech...) is counted

Every clip and candidate is one row of `<out>_clips.tsv`; the engine /
shipped renders a listener would hear as wrong (`FLAG`) are listed one per
clip. Folds are checkpointed in `<out>_folds/`, the judges in
`<out>_judges.json` (delete both after a code or preset change). The targets
are fixed in `TARGETS` below, before any result was seen; the script ends
with `targets: OK` or `targets: N FAILED`. ESC-50 is never used.
"""

from __future__ import annotations

import argparse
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

import fit_air as F  # noqa: E402

from orb.fit import SR, metrics  # noqa: E402
from orb.fit import air as fa  # noqa: E402

CANDS = ("engine", "shipped", "role", "fitcore", "real")
MKEYS = ("logmel", "spectrum", "modspec", "events", "crest", "hiss", "floor", "wobble", "harm")
# what a listener hears as wrong, per clip (flags, not targets)
FLAG = {"hiss": 3.0, "floor": 6.0, "wobble": 3.0, "harm": 0.3, "clap_rank": 5}
BAD_AST = ("Static", "White noise", "Pink noise", "Silence", "Speech", "Music", "Hum", "Sine wave", "Noise",
           "Male speech, man speaking", "Female speech, woman speaking", "Conversation", "Narration, monologue")
STEADY = ("hiss", "steam", "whistle")  # steady air: must not wobble
# CLAP ranks a render's own prompt among the five families' and these (five
# alone would make top-5 trivial): the sounds air is most often mistaken for.
DISTRACT = ("rain falling", "ocean waves", "an electric fan", "a car engine idling", "applause", "frying food",
            "water running from a tap", "radio static", "white noise", "a crowd murmuring", "traffic on a road",
            "a fire crackling", "a waterfall", "an airplane flying overhead", "a vacuum cleaner")

# Fixed 2026-11-24 before the first result was seen. Never loosened.
TARGETS = {
    "events_vs_real": 2.0,  # every family: engine events <= 2.0 x real-real
    "crest_db": 6.0,  # every family: engine |crest error| <= 6 dB
    "modspec_vs_real": (1.5, 0.8),  # engine modspec <= 1.5 x real-real in >= 80 % of the families
    "spectrum_vs_real": (1.5, 0.8),  # same for the long-term spectrum
    "logmel_vs_role": True,  # every family with a role or fitcore preset: engine logmel < the best of them
    "hiss_db": 3.0,  # every family: engine median HF-share error <= +3 dB
    "wobble_steady_db": 1.0,  # hiss, steam: engine median wobble error <= +1 dB (steady air does not wobble)
    "wobble_wind_db": 3.0,  # wind: |engine median wobble error| <= 3 dB (gusty air wobbles as real wind does)
    "fused_vs_role": 0.7,  # engine fused < role fused in >= 70 % of the families with a role
    "fused_max": 1.0,  # every family: engine fused < 1.0
    "clap_top5": 0.6,  # engine renders: CLAP top-5 rate over all families
    "clap_top1_vs_real": 0.8,  # engine top-1 rate >= 0.8 x the real recordings' top-1 rate
    "ast_bad_vs_real": 0.1,  # per family: engine AST-noise/speech rate <= the real recordings' rate + 0.1
    "cost_rt": 0.5,  # every preset, default controls, one core: CPU time <= 0.5 x real time
    "peak": 1.0,  # every preset, extreme-control grid and loops: max |y| <= 1.0, all finite
}


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def _h(s: str) -> str:
    return hashlib.md5(s.encode()).hexdigest()


def norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    r = float(np.sqrt(np.mean(x * x)))
    return x * (0.1 / r) if r > 0 else x


def _mono(x: np.ndarray, n: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x.mean(axis=1) if x.ndim == 2 else x
    return np.r_[x, np.zeros(max(0, n - len(x)))][:n]


# -- measures -------------------------------------------------------------------------


def wobble_db(x: np.ndarray, sr: int = SR) -> float:
    """2-20 Hz envelope modulation depth, dB: the RMS of the 2-20 Hz part of
    each octave band's 10 ms envelope over its mean, averaged over 6 bands
    from 125 Hz (the measure of eval_granular)."""
    hop = sr // 100
    nf = (len(x) - 2 * hop) // hop
    if nf < 64:
        return float("nan")
    win = np.hanning(2 * hop)
    idx = np.arange(nf)[:, None] * hop + np.arange(2 * hop)[None, :]
    P = np.abs(np.fft.rfft(x[idx] * win, axis=1)) ** 2
    f = np.fft.rfftfreq(2 * hop, 1 / sr)
    mf = np.fft.rfftfreq(nf, 0.01)
    sel = (mf >= 2) & (mf <= 20)
    out = []
    for lo in 125 * 2.0 ** np.arange(6):
        b = (f >= lo) & (f < 2 * lo)
        e = np.sqrt(P[:, b].sum(axis=1))
        m = e.mean()
        if m <= 0:
            continue
        S = np.abs(np.fft.rfft((e - m) * np.hanning(nf))) ** 2
        out.append(np.sqrt(S[sel].sum() / max(S[1:].sum(), 1e-30)) * np.std(e) / m)
    return float(20 * np.log10(max(np.mean(out), 1e-6))) if out else float("nan")


def hiss_db(x: np.ndarray, sr: int = SR) -> float:
    """Share of the power above 4 kHz, dB."""
    S = np.abs(np.fft.rfft(np.asarray(x, dtype=float))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / sr)
    return float(10 * np.log10(max(S[f >= 4000].sum(), 1e-30) / max(S[f >= 20].sum(), 1e-30)))


def floor_db(x: np.ndarray, sr: int = SR) -> float:
    """10th percentile of the 10 ms frame levels re their 95th percentile, dB."""
    h = sr // 100
    fr = np.asarray(x[: len(x) // h * h], dtype=float).reshape(-1, h)
    d = 10 * np.log10(np.mean(fr * fr, axis=1) + 1e-20)
    return float(np.percentile(d, 10) - np.percentile(d, 95))


def ev_err(kind: str, t: dict, y: np.ndarray) -> float:
    """The analysed event's error of a candidate (re-analysed as the recording was); 6.0 when none is found."""
    if kind == "whoosh":
        ev = fa.whoosh_events(y, SR, top=1)
        if not ev:
            return 6.0
        g = ev[0]
        if not t["deep"]:
            g = dict(g, t20a=g["t10a"] * np.sqrt(2.0), t20d=g["t10d"] * np.sqrt(2.0))
        return float(fa._row_err(t, g))
    ev = fa.burst_events(y, SR, top=1)
    if not ev:
        return 6.0
    g = ev[0]
    e = abs(np.log2(max(g["ta"], 1e-3) / max(t["ta"], 1e-3))) + abs(np.log2((g["hold"] + 0.02) / (t["hold"] + 0.02)))
    e += abs(np.log2(g["tr"] / t["tr"])) + abs(g["ob"] - t["ob"])
    live = t["lv"] > t["lv"].max() - 60
    dl = (t["lv"] - t["lv"][live].max()) - (g["lv"] - g["lv"][live].max())
    return float(e + np.mean(np.abs(dl[live])) / 6.0)


# -- units and candidates -------------------------------------------------------------


def event_window(x: np.ndarray, kind: str, dur: float):
    """(window, anchor sample, analysed row) around the strongest event of a clip, or None.
    The anchor is the peak (whoosh) or the onset (burst)."""
    rows = fa.whoosh_events(x, SR) if kind == "whoosh" else fa.burst_events(x, SR)
    if not rows:
        return None
    r = max(rows, key=lambda r: r["prom"])
    a, b = r["span"]
    pad = int(0.15 * SR)
    a, b = max(a - pad, 0), min(b + pad, len(x))
    if b - a > dur * SR:  # keep the event's middle part
        anchor = r["peak"] if kind == "whoosh" else r["span"][0]
        a = max(min(anchor - int(0.4 * dur * SR), len(x) - int(dur * SR)), 0)
        b = a + int(dur * SR)
    if b - a < SR // 4:
        c = (a + b) // 2
        a, b = max(c - SR // 8, 0), min(max(c - SR // 8, 0) + SR // 4, len(x))
    w = x[a:b]
    rr = fa.whoosh_events(w, SR, top=1) if kind == "whoosh" else fa.burst_events(w, SR, top=1)
    if not rr:
        return None
    anchor = rr[0]["peak"] if kind == "whoosh" else rr[0]["span"][0]
    return w, int(anchor), rr[0]


def unit(clip: dict, kind: str, dur: float):
    """(held-out audio at RMS 0.1, anchor, analysed row) or None."""
    x = F.load_unit(clip, kind)
    if x is None:
        return None
    if kind == "bed":
        return (norm(x[: int(dur * SR)]), 0, None) if len(x) >= SR else None
    w = event_window(x, kind, dur)
    if w is None:
        return None
    return norm(w[0]), w[1], w[2]


def _align(y: np.ndarray, kind: str, anchor: int, n: int) -> np.ndarray:
    """A candidate event moved so its peak (whoosh) / onset (burst) is at `anchor`."""
    y = _mono(y, max(len(y), 1))
    rr = fa.whoosh_events(y, SR, top=1) if kind == "whoosh" else fa.burst_events(y, SR, top=1)
    if rr:
        at = rr[0]["peak"] if kind == "whoosh" else rr[0]["span"][0]
    else:
        e = np.convolve(y * y, np.ones(480) / 480, mode="same")
        at = int(np.argmax(e))
    s = at - anchor
    if s >= 0:
        y = y[s:]
    else:
        y = np.r_[np.zeros(-s), y]
    return _mono(y, n)


def render_engine(p: dict, kind: str, n: int, anchor: int, seed: int) -> np.ndarray:
    from orb.render.engines import air as ea

    rng, crng = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    if kind == "bed":
        return _mono(ea.render(p, n, SR, rng, crng=crng, channels=1), n)
    if kind == "whoosh":
        return _mono(ea.render(p, n, SR, rng, crng=crng, channels=1, at=anchor / SR), n)
    # a burst at the real onset; its analysed onset sits a little after `at` (the attack)
    y = ea.render(p, n + SR, SR, rng, crng=crng, channels=1, at=0.5)
    return _align(y, kind, anchor, n)


def candidates(name: str, p: dict, ref: np.ndarray, anchor: int, other, seed: int) -> dict:
    from eval_fit import role_audio, role_event

    from orb.render.engines import air as ea
    from orb.render.engines import core

    cfg = F.FAMILIES[name]
    kind = cfg["kind"]
    n = len(ref)
    out = {"engine": render_engine(p, kind, n, anchor, seed)}
    if name in ea.PRESETS:
        out["shipped"] = render_engine(ea.PRESETS[name], kind, n, anchor, seed)
    if cfg.get("role"):
        if kind == "bed":
            out["role"] = role_audio(cfg["role"], n, seed)
        else:
            out["role"] = _align(role_event(cfg["role"], max(n, 2 * SR), seed), kind, anchor, n)
    if cfg.get("role2") and kind == "bed":
        out["role2"] = role_audio(cfg["role2"], n, seed)
    if cfg.get("fitcore"):
        try:
            out["fitcore"] = _mono(core.render(cfg["fitcore"], n, SR, np.random.default_rng(seed), channels=1), n)
        except (KeyError, ValueError):
            pass
    if other is not None:
        out["real"] = other
    return {k: norm(_mono(v, n)) for k, v in out.items() if v is not None and np.abs(v).max() > 0}


def scores(R: dict, y: np.ndarray, kind: str, row) -> dict:
    from eval_fit import texture_scores

    s = texture_scores(R, y)
    if "wob" not in R:
        R["wob"], R["hiss"], R["floor"] = wobble_db(R["x"]), hiss_db(R["x"]), floor_db(R["x"])
    return {"logmel": float(metrics.logmel_distance(R["x"], y, SR)), "spectrum": s["spectrum"], "modspec": s["modspec"],
            "events": s["events"] if kind == "bed" else ev_err(kind, row, y), "crest": s["crest"],
            "hiss": hiss_db(y) - R["hiss"], "floor": floor_db(y) - R["floor"], "wobble": wobble_db(y) - R["wob"],
            "harm": s["harm"]}


# -- folds ----------------------------------------------------------------------------


def folds(an: list[dict], k: int) -> list[tuple[list[dict], list[dict]]]:
    """(train, held-out) per fold: uploaders in a fixed hashed order dealt into `k` groups."""
    ups = sorted({a["clip"]["uploader"] for a in an}, key=_h)
    group = {u: i % k for i, u in enumerate(ups)}
    return [([a for a in an if group[a["clip"]["uploader"]] != f], [a for a in an if group[a["clip"]["uploader"]] == f])
            for f in range(k)]


def _fold_job(job):
    from eval_fit import texture_ref

    from orb.render.engines import air as ea

    name, fold, train, test, others, dur = job
    F.limit_memory()
    t0 = time.time()
    p = F.fit_family(name, train)
    kind = F.FAMILIES[name]["kind"]
    credits = " ".join(ea.source(name)) if name in ea.PRESETS else ""
    rows, audio = [], []
    for i, a in enumerate(test):
        u = unit(a["clip"], kind, dur)
        if u is None:
            continue
        ref, anchor, row = u
        other, oid = None, None
        for j in range(len(others)):  # the next other-uploader clip that has a unit
            o = others[(i + j) % len(others)]
            v = unit(o["clip"], kind, dur)
            if v is None:
                continue
            oid = o["clip"]["id"]
            if kind == "bed":
                other = np.resize(v[0], len(ref))
            else:
                other = _align(v[0], kind, anchor, len(ref))
            break
        seed = int(_h(a["clip"]["id"])[:6], 16)
        C = candidates(name, p, ref, anchor, other, seed)
        R = texture_ref(ref)
        for c, y in C.items():
            rows.append({"family": name, "fold": fold, "clip": a["clip"]["id"], "uploader": a["clip"]["uploader"],
                         "other": oid if c == "real" else None, "cand": c,
                         "leak": c == "shipped" and f"clip {a['clip']['id']} by" in credits, **scores(R, y, kind, row)})
            audio.append(((name, fold, a["clip"]["id"], c), y.astype(np.float16)))
        audio.append(((name, fold, a["clip"]["id"], "ref"), ref.astype(np.float16)))
        F.free_banks()
    return name, fold, rows, audio, {"cal": p["cal"], "n_train": min(len(train), F.FIT_CAP), "s": round(time.time() - t0, 1)}


def run(names: list[str], jobs: int, k: int, dur: float, ckpt: str, resume: bool = True):
    """Fit and score every fold; each finished fold is saved in `ckpt` and
    reloaded on a rerun (this script's own pickles of floats, never
    downloaded). The audio stays on disk in those files (a few GB for every
    clip of every candidate) and the judges read it back one fold at a time:
    returns (rows, checkpoint paths, info)."""
    A = F.analyse_all(names, jobs, every=True)
    todo = []
    for name in names:
        an = A[name]
        if len({a["clip"]["uploader"] for a in an}) < k + 1:
            log(f"{name}: {len(an)} clips, too few uploaders for {k} folds; skipped")
            continue
        fl = folds(an, k)
        for f, (train, test) in enumerate(fl):
            others = [b for g, (_, t) in enumerate(fl) if g != f for b in t]
            todo.append((name, f, train[: F.FIT_CAP], test, others, dur))
    rows, paths, info = [], [], {}

    def path(name, fold):
        return os.path.join(ckpt, f"{name}_{fold}_k{k}_d{dur:g}.pkl")

    def take(res, p, saved):
        name, fold, r, _au, inf = res
        rows.extend(r)
        paths.append(p)
        info[f"{name}/{fold}"] = inf
        log(f"  {name} fold {fold}: {len(r)} rows, fit on {inf['n_train']} clips in {inf['s']} s{saved}, cal {inf['cal']}")

    os.makedirs(ckpt, exist_ok=True)
    left = []
    for job in todo:
        p = path(job[0], job[1])
        if resume and os.path.exists(p):
            with open(p, "rb") as fh:  # our own checkpoint
                take(pickle.load(fh), p, " (checkpoint)")
        else:
            left.append(job)
    todo = left
    log(f"{len(todo)} folds to run")
    with ProcessPoolExecutor(max(1, jobs)) as ex:
        for res in ex.map(_fold_job, todo, chunksize=1):
            p = path(res[0], res[1])
            with open(p + ".tmp", "wb") as fh:
                pickle.dump(res, fh)
            os.replace(p + ".tmp", p)
            take(res, p, "")
            del res
    return rows, paths, info


def fold_audio(paths: list[str], name: str, cand: str):
    """[(clip id, audio)] of one family's candidate, read from the fold checkpoints."""
    out = []
    for p in paths:
        with open(p, "rb") as fh:
            res = pickle.load(fh)
        if res[0] != name:
            continue
        out.extend((kk[2], y) for kk, y in res[3] if kk[3] == cand and y is not None)
        del res
    return out


# -- judges ---------------------------------------------------------------------------


def judge(rows: list[dict], paths: list[str], names: list[str], log_every: bool = True) -> dict:
    """refdist fused per family x candidate, CLAP zero-shot, AST top-3, per
    clip too. One family x candidate is in memory at a time."""
    import torch

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    import eval_quality as eq
    import eval_refdist as er

    from orb.eval import refdist

    leaked = {(r["family"], r["clip"]) for r in rows if r.get("leak")}
    cm, cp = eq._load_clap()
    prompts = [F.FAMILIES[n]["prompt"] for n in names] + list(DISTRACT)
    with torch.no_grad():
        T = cm.get_text_features(**eq._to(cp(text=["the sound of " + s for s in prompts], return_tensors="pt", padding=True),
                                          cm.device))
        T = getattr(T, "pooler_output", T)
        T = (T / T.norm(dim=-1, keepdim=True)).cpu()
    out: dict = {"fused": {}, "clap": {}, "ast": {}, "clip": {}}
    store = refdist.get_store()
    cands = CANDS + ("role2",)
    for nm in names:
        own = names.index(nm)
        for c in cands:
            got = [(cid, y) for cid, y in fold_audio(paths, nm, c) if not (c == "shipped" and (nm, cid) in leaked)]
            if not got:
                continue
            ids = [cid for cid, _ in got]
            xs = [refdist.clip_for_embedding(y.astype(np.float32), SR) for _, y in got]
            del got
            if log_every:
                log(f"  judging {nm}/{c}: {len(xs)} clips")
            Ec = eq._clap_embed(cm, cp, xs)
            s = (Ec @ T.T).numpy()
            Ec = Ec.numpy()
            Ea, Pa, labels = er.ast_embed(xs)
            try:
                d = refdist.distance(xs, nm, refdist.SR, store=store, embeddings={"clap": Ec, "ast": Ea})
                out["fused"][f"{nm}/{c}"] = {"fused": d.get("fused"), "fused_real": d.get("fused_real"),
                                             "combined": (d.get("combined") or {}).get("score"), "match": d.get("match")}
            except KeyError as e:
                out["fused"][f"{nm}/{c}"] = {"fused": None, "why": str(e)}
            rank = (s > s[:, own][:, None]).sum(axis=1)
            top3 = [[labels[j] for j in np.argsort(-Pa[i])[:3]] for i in range(len(xs))]
            out["clap"][f"{nm}/{c}"] = {"n": len(xs), "top1": float(np.mean(rank == 0)), "top5": float(np.mean(rank < 5))}
            out["ast"][f"{nm}/{c}"] = {"top3": top3[:5], "first": _counts([t[0] for t in top3]),
                                       "bad": int(sum(t[0] in BAD_AST for t in top3)), "n": len(xs)}
            for i, cid in enumerate(ids):
                out["clip"][f"{nm}/{cid}/{c}"] = {"clap_rank": int(rank[i]), "heard": prompts[int(s[i].argmax())],
                                                  "ast1": top3[i][0], "ast_bad": top3[i][0] in BAD_AST}
            del xs, Ea, Pa, s
    return out


def _counts(xs: list[str]) -> dict:
    d: dict = {}
    for x in xs:
        d[x] = d.get(x, 0) + 1
    return dict(sorted(d.items(), key=lambda kv: -kv[1])[:5])


# -- cost and peaks -------------------------------------------------------------------


def cost_and_peaks(names: list[str]) -> dict:
    from orb.render.engines import air as ea

    out = {"presets": {}}
    for nm in names:
        if nm not in ea.PRESETS:
            continue
        p = ea.PRESETS[nm]
        bed = p["kind"] == "bed"
        dur = 10.0 if bed else 2.0
        n = int(dur * SR)
        ea.render(nm, SR, SR, np.random.default_rng(0))  # warm
        cpu, wall = [], []
        for s in range(3):
            t0, c0 = time.time(), time.process_time()
            y = ea.render(nm, n, SR, np.random.default_rng(1 + s))
            cpu.append(time.process_time() - c0)
            wall.append(time.time() - t0)
        cpu_s, wall_s = float(np.median(cpu)), float(np.median(wall))
        pk, finite, worst = float(np.abs(y).max()), bool(np.isfinite(y).all()), "default"
        grid = [{}] + fa.corners(p)
        for g in grid:
            for s in range(3):
                for loop in ((False, True) if bed else (False,)):
                    if loop and g.get("decay"):
                        continue
                    z = ea.render(nm, (8 if bed else 4) * SR, SR, np.random.default_rng(100 + s), loop=loop,
                                  width=1.0, **g)
                    finite &= bool(np.isfinite(z).all())
                    if float(np.abs(z).max()) > pk:
                        pk, worst = float(np.abs(z).max()), f"{g} loop={loop}"
        out["presets"][nm] = {"cpu_rt": round(cpu_s / dur, 4), "wall_rt": round(wall_s / dur, 4), "peak": round(pk, 3),
                              "worst": worst, "finite": finite, "rms": round(float(np.sqrt(np.mean(y**2))), 4)}
        log(f"  {nm}: cpu {cpu_s / dur:.3f} x RT, wall {wall_s / dur:.3f} x RT, peak {pk:.3f} at {worst}")
    return out


# -- report ---------------------------------------------------------------------------


def aggregate(rows: list[dict]) -> dict:
    agg: dict = {}
    for r in rows:
        if r.get("leak"):
            continue
        agg.setdefault(r["family"], {}).setdefault(r["cand"], []).append(r)
    return {f: {c: {"n": len(v), **{k: float(np.nanmedian([x[k] for x in v])) for k in MKEYS}} for c, v in d.items()}
            for f, d in agg.items()}


def outliers(rows: list[dict], J: dict | None) -> list[str]:
    out = []
    pc = (J or {}).get("clip", {})
    for r in rows:
        if r["cand"] not in ("engine", "shipped") or r.get("leak"):
            continue
        why = []
        if r["hiss"] > FLAG["hiss"]:
            why.append(f"hiss: HF share {r['hiss']:+.1f} dB vs real")
        if r["floor"] > FLAG["floor"]:
            why.append(f"floor: {r['floor']:+.1f} dB vs real")
        if np.isfinite(r["wobble"]) and r["wobble"] > FLAG["wobble"]:
            why.append(f"wobble: 2-20 Hz {r['wobble']:+.1f} dB vs real")
        if r["harm"] > FLAG["harm"]:
            why.append(f"harmonic-to-noise off by {r['harm']:.2f}")
        j = pc.get(f"{r['family']}/{r['clip']}/{r['cand']}")
        if j and (j["clap_rank"] >= FLAG["clap_rank"] or j["ast_bad"]):
            why.append(f"character: CLAP rank {j['clap_rank']} (hears {j['heard']}), AST {j['ast1']}")
        if why:
            out.append(f"{r['family']:7s} {r['cand']:8s} clip {r['clip']}: " + "; ".join(why))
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
        inc = [d[c]["logmel"] for c in ("role", "role2", "fitcore") if c in d]
        if inc and not e["logmel"] < min(inc):
            fails.append(f"{f}: logmel {e['logmel']:.2f} not below the incumbents' {min(inc):.2f}")
        if e["crest"] > T["crest_db"]:
            fails.append(f"{f}: crest error {e['crest']:.1f} dB > {T['crest_db']}")
        if e["hiss"] > T["hiss_db"]:
            fails.append(f"{f}: HF share {e['hiss']:+.1f} dB vs real > +{T['hiss_db']}")
        if f in STEADY and e["wobble"] > T["wobble_steady_db"]:
            fails.append(f"{f}: wobble {e['wobble']:+.1f} dB vs real > +{T['wobble_steady_db']} (steady air)")
        if F.FAMILIES.get(f, {}).get("controls") == "wind" and abs(e["wobble"]) > T["wobble_wind_db"]:
            fails.append(f"{f}: wobble {e['wobble']:+.1f} dB vs real, |.| > {T['wobble_wind_db']}")
    for key, ok in (("modspec_vs_real", mod_ok), ("spectrum_vs_real", spec_ok)):
        if ok and np.mean(ok) < T[key][1]:
            fails.append(f"{key}: {np.mean(ok):.2f} of the families within {T[key][0]} x real < {T[key][1]}")
    if J:
        fu = J["fused"]
        wins = []
        for f in agg:
            e = fu.get(f"{f}/engine", {}).get("fused")
            rs = [fu.get(f"{f}/{c}", {}).get("fused") for c in ("role", "role2")]
            rs = [x for x in rs if x is not None]
            if e is not None and e >= T["fused_max"]:
                fails.append(f"{f}: fused {e:.2f} >= {T['fused_max']}")
            if e is not None and rs:
                wins.append(e < min(rs))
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
        for f in agg:
            ae, ar = J["ast"].get(f"{f}/engine"), J["ast"].get(f"{f}/real")
            if ae and ar and ae["bad"] / ae["n"] > ar["bad"] / ar["n"] + T["ast_bad_vs_real"]:
                fails.append(f"{f}: AST hears noise / speech first in {ae['bad']}/{ae['n']} engine renders "
                             f"(real {ar['bad']}/{ar['n']})")
    if cost:
        for nm, c in cost["presets"].items():
            if c["cpu_rt"] > T["cost_rt"]:
                fails.append(f"{nm}: render cost {c['cpu_rt']:.2f} x RT > {T['cost_rt']}")
            if c["peak"] > T["peak"] or not c["finite"]:
                fails.append(f"{nm}: peak {c['peak']:.2f} (finite {c['finite']}) over the control grid")
    return fails


def table(agg: dict, J: dict | None) -> str:
    lines = ["family  cand      n  logmel spectrum modspec events crest  hiss floor wobble harm  fused clap1 clap5  ast top-1"]
    for f in sorted(agg):
        for c in CANDS + ("role2",):
            if c not in agg[f]:
                continue
            m = agg[f][c]
            fu = cl = ast = None
            if J:
                fu = J["fused"].get(f"{f}/{c}", {}).get("fused")
                cl = J["clap"].get(f"{f}/{c}")
                a = J["ast"].get(f"{f}/{c}")
                ast = next(iter(a["first"])) if a and a["first"] else None
            lines.append(f"{f:7s} {c:8s} {m['n']:3d} {m['logmel']:7.2f} {m['spectrum']:8.2f} {m['modspec']:7.2f} "
                         f"{m['events']:6.2f} {m['crest']:5.1f} {m['hiss']:+5.1f} {m['floor']:+5.1f} {m['wobble']:+6.1f} "
                         f"{m['harm']:4.2f} " + (f"{fu:6.2f}" if fu is not None else "     -")
                         + (f" {cl['top1']:5.2f} {cl['top5']:5.2f}" if cl else "     -     -") + f"  {ast or '-'}")
        d = agg[f]
        if "engine" in d and "real" in d:
            lines.append(f"{f:7s} engine / real-real: spectrum x{d['engine']['spectrum'] / d['real']['spectrum']:.2f}, "
                         f"modspec x{d['engine']['modspec'] / d['real']['modspec']:.2f}, "
                         f"logmel x{d['engine']['logmel'] / d['real']['logmel']:.2f}")
    lines.append("medians over every held-out clip (the engine fitted without the clip's uploader). hiss = share of "
                 "power above 4 kHz minus the clip's, dB; floor = quiet-frame level re loud minus the clip's, dB; wobble "
                 "= 2-20 Hz envelope modulation minus the clip's, dB (> 0: more than real); harm = |periodicity diff|")
    return "\n".join(lines)


# -- listening set --------------------------------------------------------------------

SWEEPS = {
    "wind": [{"speed": 0.5}, {"speed": 2.0}, {"gustiness": 0.0}, {"gustiness": 2.0}, {"whistle": 1.0, "pitch": 900.0},
             {"trees": 1.0}, {"speed": 3.0, "gustiness": 2.0, "trees": 1.0}],
    "jet": [{"pressure": 0.5}, {"pressure": 2.5}, {"size": 0.5}, {"size": 3.0}, {"decay": 2.0}, {"gustiness": 2.0},
            {"whistle": 1.0, "pitch": 3000.0}],
    "whoosh": [{"speed": 0.5}, {"speed": 2.0}, {"size": 0.5}, {"size": 2.5}, {"tone": 1.0}, {"tone": 1.0, "pitch": 600.0}],
    "burst": [{"duration": 0.3}, {"duration": 2.0}, {"pressure": 0.5}, {"pressure": 2.5}, {"size": 3.0}],
}


def _strip(name: str, seed: int, ctl: dict, kind: str) -> np.ndarray:
    """What a listener hears of a preset: 8 s of a bed (stereo), or three events in 6 s."""
    from orb.render.engines import air as ea

    if kind == "bed":
        return ea.render(name, 8 * SR, SR, np.random.default_rng(seed), crng=np.random.default_rng(seed + 1), **ctl)
    out = np.zeros((6 * SR, 2))
    for i, t in enumerate((0.8, 2.6, 4.4)):
        r = np.random.default_rng(seed * 10 + i)
        key = "at"
        out += ea.render(name, 6 * SR, SR, r, crng=np.random.default_rng(seed * 10 + i + 5), **{key: t}, **ctl)
    return out


def listen(out_dir: str, names: list[str], k: int, dur: float) -> None:
    import soundfile as sf
    from eval_fit import role_audio, role_event

    from orb.render.engines import air as ea
    from orb.render.engines import core

    os.makedirs(out_dir, exist_ok=True)
    A = F.analyse_all(names, 1, every=True)
    idx = ["# Air engine: listening set (not committed)", "",
           "Shipped presets. Beds: 8 s stereo; whoosh / spray: three events in 6 s. `ref` is a held-out FSD50K "
           "recording (fold 0's first clip; its unit as scored). Roles at the same length. Peaks as rendered "
           "(engine renders are not normalised: they show the calibrated level); roles and refs at peak 0.5.", ""]

    def wr(fn, y, normalise):
        y = np.asarray(y, dtype=np.float32)
        if normalise:
            y = y * 0.5 / max(float(np.abs(y).max()), 1e-9)
        sf.write(os.path.join(out_dir, fn), np.clip(y, -1, 1), SR)
        return fn

    for nm in names:
        if nm not in ea.PRESETS:
            continue
        p = ea.PRESETS[nm]
        kind = p["kind"]
        idx += [f"## {nm}", ""]
        for s in (1, 2):
            idx.append(f"- engine seed {s}: [{nm}__engine_s{s}.wav]({wr(f'{nm}__engine_s{s}.wav', _strip(nm, s, {}, kind), False)})")
        for ctl in SWEEPS[p.get("controls", kind)]:
            tag = "_".join(f"{k_}{v}" for k_, v in ctl.items())
            idx.append(f"- {ctl}: [{nm}__{tag}.wav]({wr(f'{nm}__{tag}.wav', _strip(nm, 1, ctl, kind), False)})")
        if kind == "bed":
            y = ea.render(nm, 4 * SR, SR, np.random.default_rng(3), loop=True)
            idx.append(f"- loop (4 s loop played 3 times): [{nm}__loop.wav]({wr(f'{nm}__loop.wav', np.tile(y, (3, 1)), False)})")
        cfg = F.FAMILIES[nm]
        n = 8 * SR if kind == "bed" else 6 * SR
        for rk in ("role", "role2"):
            if cfg.get(rk):
                y = role_audio(cfg[rk], n, 1) if kind == "bed" else role_event(cfg[rk], n, 1)
                idx.append(f"- role `{cfg[rk]}`: [{nm}__{rk}.wav]({wr(f'{nm}__{rk}.wav', y, True)})")
        if cfg.get("fitcore"):
            try:
                y = core.render(cfg["fitcore"], n, SR, np.random.default_rng(1))
                idx.append(f"- fitcore `{cfg['fitcore']}`: [{nm}__fitcore.wav]({wr(f'{nm}__fitcore.wav', y, True)})")
            except (KeyError, ValueError):
                pass
        an = A.get(nm, [])
        if len({a["clip"]["uploader"] for a in an}) > k:
            test = folds(an, k)[0][1]
            for a in test:
                u = unit(a["clip"], kind, dur)
                if u is not None:
                    c = a["clip"]
                    idx.append(f"- ref (held out) FSD50K {c['id']} by {c['uploader']} ({c['license']}): "
                               f"[{nm}__ref.wav]({wr(f'{nm}__ref.wav', u[0], True)})")
                    break
        idx.append("")
    with open(os.path.join(out_dir, "index.md"), "w") as fh:
        fh.write("\n".join(idx) + "\n")
    log(f"listening set: {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", nargs="*", default=None)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--dur", type=float, default=10.0)
    ap.add_argument("--no-judges", action="store_true")
    ap.add_argument("--cost", action="store_true")
    ap.add_argument("--listen", default="")
    ap.add_argument("--out", default=os.path.expanduser("~/orb-work/air/eval.json"))
    ap.add_argument("--no-resume", action="store_true")
    a = ap.parse_args()
    names = a.family or list(F.FAMILIES)
    base = os.path.splitext(a.out)[0]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    if a.cost:
        c = cost_and_peaks(names)
        fails = check({}, None, c)
        with open(base + "_cost.json", "w") as fh:
            json.dump(c, fh, indent=1)
        for f in fails:
            print("FAIL", f)
        print("targets: OK" if not fails else f"targets: {len(fails)} FAILED")
        return
    if a.listen:
        listen(os.path.expanduser(a.listen), names, a.folds, a.dur)
        return
    ckpt = base + "_folds"
    rows, paths, info = run(names, a.jobs, a.folds, a.dur, ckpt, resume=not a.no_resume)
    agg = aggregate(rows)
    J = None
    jpath = base + "_judges.json"
    if not a.no_judges:
        if not a.no_resume and os.path.exists(jpath):
            with open(jpath) as fh:
                J = json.load(fh)
        else:
            J = judge(rows, paths, [n for n in names if n in agg])
            with open(jpath, "w") as fh:
                json.dump(J, fh, default=str)
    cost = None
    if os.path.exists(base + "_cost.json"):
        with open(base + "_cost.json") as fh:
            cost = json.load(fh)
    fails = check(agg, J, cost)
    with open(a.out, "w") as fh:
        json.dump({"targets": TARGETS, "agg": agg, "judges": J, "cost": cost, "folds": info, "rows": rows,
                   "failures": fails}, fh, indent=1, default=str)
    print(table(agg, J))
    cols = ("family", "fold", "clip", "uploader", "cand", "leak") + MKEYS
    pc = (J or {}).get("clip", {})
    with open(base + "_clips.tsv", "w") as fh:
        fh.write("\t".join(cols + ("clap_rank", "clap_heard", "ast_top1")) + "\n")
        for r in rows:
            j = pc.get(f"{r['family']}/{r['clip']}/{r['cand']}", {})
            fh.write("\t".join(f"{r[k]:.3f}" if isinstance(r[k], float) else str(r[k]) for k in cols)
                     + f"\t{j.get('clap_rank', '')}\t{j.get('heard', '')}\t{j.get('ast1', '')}\n")
    print(f"per-clip rows: {base}_clips.tsv")
    ol = outliers(rows, J)
    nclips = len({(r["family"], r["clip"]) for r in rows})
    print(f"outliers ({len(ol)} engine/shipped renders over {nclips} held-out clips; flags: hiss > +{FLAG['hiss']} dB, "
          f"floor > +{FLAG['floor']} dB, wobble > +{FLAG['wobble']} dB, harm > {FLAG['harm']}, CLAP rank >= "
          f"{FLAG['clap_rank']} or AST noise/speech):")
    for line in ol:
        print("  " + line)
    per: dict = {}
    for line in ol:
        key = " ".join(line.split()[:2])
        per[key] = per.get(key, 0) + 1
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
