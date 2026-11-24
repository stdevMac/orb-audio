"""Held-out evaluation of the rotary engine (P9).

For every rotary family the engine (`rotary/<family>`) is compared with
today's hand-written role(s) and fitcore texture preset for the same sound,
and with real recordings: whole uploaders were held out of the fit
(`orb.fit.rotary.split`), and "real-real" is the same metric between the
clips the fit used and those held-out clips (two disjoint sets of
uploaders), so it is the spread of real recordings of the family.

Metrics (each vs the held-out clips; lower is better):
  spec     long-term mel spectrum distance (dB), mean over pairs
  logmel   log-mel spectrogram distance (dB), mean over pairs
  modspec  modulation spectrum distance (dB), mean over pairs
  per      |median periodicity - held-out median periodicity|
  f0       median |log2 f0 / held-out median f0| (octaves)
  crest    |median crest factor - held-out median| (dB)
  fused    refdist distance(...)["fused"] (ceiling units; real = fused_real)
  clap     CLAP zero-shot top-1 accuracy over the rotary families (higher is better)
  ast_bad  share of clips whose AST top-1 label is generic noise/hum/speech/music

Plus controllability (rpm -> f0 law, rev, stop tail), hygiene (finite,
deterministic, clicks, DC, peak) and render cost on one core.

The targets below were fixed before any result was seen and are never loosened.

    PYTHONPATH=src:scripts python scripts/eval_rotary.py [families...] [--listen DIR] [--jobs 4]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

from orb.fit import SR, segment
from orb.fit import metrics as M
from orb.fit import rotary as R
from orb.render import engines
from orb.render.engines import rotary as E

DUR = 6.0  # seconds per clip
N_SYN = 8  # engine / role renders per family
N_REAL = 8  # real clips per side
NEAR = 1.25  # "as close as real recordings are to each other", with this slack

# -- targets (fixed before results; never loosened) -------------------------------
TARGETS = {
    "fused_max": 0.85,  # and strictly below every comparator's fused
    "dist_factor": NEAR,  # spec / logmel / modspec <= NEAR x real-real
    "f0_factor": NEAR,  # f0 error <= NEAR x real-real (octaves), floor 0.05 oct
    "f0_floor": 0.05,
    "per_slack": 0.05,  # periodicity diff <= NEAR x real-real + 0.05
    "crest_slack_db": 0.5,  # crest diff <= NEAR x real-real + 0.5 dB
    "rpm_slope": (0.95, 1.05),  # d log f0 / d log rpm over RPMS, and monotonic
    "rev_peak": 1.4,  # a rev reaches >= 1.4x the running speed
    "stop_tail_db": -40.0,  # start_stop ends >= 40 dB below its running level
    "clap_slack": 0.15,  # CLAP top-1 >= real held-out top-1 - 0.15
    "ast_bad": 0.0,  # no AST top-1 in BAD_AST
    "dc_max": 1e-3,
    "clicks_max": 0,
    "cost_rt": 0.5,  # CPU seconds per second of audio, one core
}
RPMS = (0.6, 0.8, 1.0, 1.25, 1.6)
BAD_AST = {"Static", "White noise", "Pink noise", "Silence", "Speech", "Music", "Hum", "Sine wave", "Noise"}

# family -> (refdist reference class or None, comparators: "role:<event role>" / "core:<texture preset>")
COMPARE = {
    "engine_idle": ("engine_idle", ["role:engine", "core:engine_idle"]),
    "engine_rev": ("engine_rev", ["role:engine"]),
    "fan": ("fan", ["core:fan"]),
    "drill": ("drill", ["role:drill", "core:drill"]),
    "vacuum": ("vacuum", ["role:vacuum_cleaner", "core:vacuum"]),
    "motor": ("motor", ["role:washing_machine"]),
    "lawn_mower": ("lawn_mower", ["role:lawn_mower"]),
    "chainsaw": ("chainsaw", ["role:chainsaw"]),
    "toothbrush": ("toothbrush", ["role:brushing_teeth"]),
    "circular_saw": ("power_tool", ["role:hand_saw"]),
    "helicopter": ("helicopter", ["role:helicopter"]),
    "blender": (None, []),
    "hair_dryer": (None, []),
}
PROMPTS = {
    "engine_idle": "a car engine idling",
    "engine_rev": "an engine revving",
    "fan": "an electric fan running",
    "drill": "a power drill",
    "vacuum": "a vacuum cleaner",
    "motor": "a small electric motor whirring",
    "lawn_mower": "a lawn mower",
    "chainsaw": "a chainsaw",
    "toothbrush": "an electric toothbrush",
    "circular_saw": "a circular saw cutting",
    "helicopter": "a helicopter",
    "blender": "a kitchen blender",
    "hair_dryer": "a hair dryer",
}


# -- audio ------------------------------------------------------------------------


def _fit(x: np.ndarray, n: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x.mean(axis=1) if x.ndim == 2 else x
    return np.r_[x, np.zeros(max(0, n - len(x)))][:n]


def real_clip(clip: dict) -> np.ndarray:
    """The middle DUR seconds of a recording (or all of it), unit RMS x REF level."""
    x = segment.load(clip["path"], SR)
    n = int(DUR * SR)
    if len(x) > n:
        s = (len(x) - n) // 2
        x = x[s : s + n]
    return 0.1 * x / (np.sqrt(np.mean(x**2)) + 1e-12)


def pick(clips: list[dict], k: int) -> list[dict]:
    """Up to k clips, one per uploader first (manifest order), so no uploader dominates."""
    out, seen = [], set()
    for c in clips:
        if c["uploader"] not in seen:
            out.append(c)
            seen.add(c["uploader"])
    for c in clips:
        if len(out) >= k:
            break
        if c not in out:
            out.append(c)
    return out[:k]


def comparator_audio(spec: str, n: int, seed: int) -> np.ndarray:
    kind, name = spec.split(":", 1)
    if kind == "role":
        from eval_fit import role_audio

        return role_audio(name, n, seed)
    return _fit(engines.render(name, n, SR, np.random.default_rng(seed)), n)


def engine_audio(fam: str, n: int, seed: int) -> np.ndarray:
    return _fit(E.render(fam, n, SR, np.random.default_rng(seed)), n)


# -- per-clip descriptors ---------------------------------------------------------


def describe(x: np.ndarray, fam: str) -> dict:
    lo, hi, kind = R.FAMILIES[fam]["lo"], R.FAMILIES[fam]["hi"], R.FAMILIES[fam]["kind"]
    x = np.asarray(x, dtype=float)
    centres = np.arange(R.NF // 2, len(x) - R.NF // 2, R.HOP)
    out = {"f0": float("nan"), "per": 0.0}
    if len(centres) >= 2 and np.any(x):
        f0, per = R.f0_track(x, SR, lo, hi, centres, fold=(kind == "bed"))
        out["per"] = float(np.median(per))
        v = np.isfinite(f0)
        if v.any():
            out["f0"] = float(np.median(f0[v]))
    rms = np.sqrt(np.mean(x**2)) + 1e-12
    out["crest"] = float(20 * np.log10(np.max(np.abs(x)) / rms + 1e-12))
    out["mod"] = M.modspec(x, SR) if np.any(x) else None
    return out


def set_metrics(S: list[np.ndarray], dS: list[dict], H: list[np.ndarray], dH: list[dict]) -> dict:
    spec, lm, ms = [], [], []
    for x, dx in zip(S, dS):
        for y, dy in zip(H, dH):
            spec.append(M.spectrum_distance(x, y, SR))
            lm.append(M.logmel_distance(x, y, SR))
            if dx["mod"] is not None and dy["mod"] is not None:
                ms.append(float(np.mean(np.abs(dx["mod"] - dy["mod"]))))
    f0H = np.nanmedian([d["f0"] for d in dH]) if any(np.isfinite(d["f0"]) for d in dH) else float("nan")
    f0S = np.array([d["f0"] for d in dS])
    f0e = np.where(np.isfinite(f0S), np.abs(np.log2(f0S / f0H)), 2.0) if np.isfinite(f0H) else np.array([np.nan])
    return {
        "spec": float(np.mean(spec)),
        "logmel": float(np.mean(lm)),
        "modspec": float(np.mean(ms)) if ms else float("nan"),
        "per": float(abs(np.median([d["per"] for d in dS]) - np.median([d["per"] for d in dH]))),
        "f0": float(np.median(f0e)),
        "crest": float(abs(np.median([d["crest"] for d in dS]) - np.median([d["crest"] for d in dH]))),
    }


# -- controllability & hygiene ----------------------------------------------------


def acf_f0(x: np.ndarray, lo: float, hi: float) -> float:
    """Fundamental of a steady render: full-rate autocorrelation, the shortest-lag peak within
    0.9 of the best in [lo, hi], refined by parabolic interpolation (sub-sample lag)."""
    x = x - x.mean()
    n = len(x)
    ac = np.fft.irfft(np.abs(np.fft.rfft(x * np.hanning(n), 2 * n)) ** 2)[:n]
    l0, l1 = max(int(SR / hi), 2), min(int(SR / lo) + 1, n - 2)
    seg = ac[l0:l1]
    pk = np.nonzero((seg[1:-1] > seg[:-2]) & (seg[1:-1] >= seg[2:]))[0] + 1
    if not len(pk):
        return float("nan")
    best = seg[pk].max()
    j = l0 + int(pk[seg[pk] >= 0.9 * best][0])
    a, b, c = ac[j - 1], ac[j], ac[j + 1]
    d = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
    return SR / (j + d)


def controls(fam: str) -> dict:
    lo, hi = R.FAMILIES[fam]["lo"], R.FAMILIES[fam]["hi"]
    f = []
    for r in RPMS:
        y = _fit(E.render(fam, 3 * SR, SR, np.random.default_rng(1), rpm=r, ramp="steady", vary=0.0), 3 * SR)[SR:]
        f.append(acf_f0(y, lo * r, hi * r))
    f = np.array(f)
    ok = np.isfinite(f).all()
    slope = float(np.polyfit(np.log2(RPMS), np.log2(f), 1)[0]) if ok else float("nan")
    mono = bool(ok and np.all(np.diff(f) > 0))
    _, rr = E.speed_track(fam, 4 * SR, SR, np.random.default_rng(0), ramp="rev")
    n = 4 * SR
    y = _fit(E.render(fam, n, SR, np.random.default_rng(0), ramp="start_stop", vary=0.0), n)
    mid = np.sqrt(np.mean(y[n // 3 : n // 2] ** 2))
    tail = np.sqrt(np.mean(y[-n // 20 :] ** 2))
    return {"rpm_f0": f.round(2).tolist(), "rpm_slope": slope, "rpm_mono": mono, "rev_peak": float(rr.max()),
            "stop_tail_db": float(20 * np.log10(tail / (mid + 1e-12) + 1e-12))}


def hygiene(fam: str) -> dict:
    from orb.eval.quality import dc_and_clicks

    worst = {"finite": True, "deterministic": True, "dc": 0.0, "clicks": 0, "peak": 0.0}
    for seed in range(4):
        for ramp in ("auto", "start_stop", "rev"):
            a = engines.render(f"rotary/{fam}", 4 * SR, SR, np.random.default_rng(seed), ramp=ramp)
            b = engines.render(f"rotary/{fam}", 4 * SR, SR, np.random.default_rng(seed), ramp=ramp)
            worst["finite"] &= bool(np.isfinite(a).all())
            worst["deterministic"] &= bool(np.array_equal(a, b))
            q = dc_and_clicks(a, SR)
            worst["dc"] = max(worst["dc"], abs(q["dc"]))
            worst["clicks"] = max(worst["clicks"], int(q["n_clicks"]))
            worst["peak"] = max(worst["peak"], float(np.abs(a).max()))
    return worst


def cost(fam: str, secs: float = 10.0) -> float:
    """CPU seconds per second of audio, process time on one pinned core (load-independent)."""
    n = int(secs * SR)
    engines.render(f"rotary/{fam}", SR, SR, np.random.default_rng(0))  # warm caches
    t = time.process_time()
    for seed in range(2):
        engines.render(f"rotary/{fam}", n, SR, np.random.default_rng(seed))
    return (time.process_time() - t) / (2 * secs)


# -- one family (DSP part, runs in a worker) -------------------------------------


def family_job(fam: str) -> dict:
    n = int(DUR * SR)
    fit, held = R.split(fam)
    ref_side = held if held else fit
    H = [real_clip(c) for c in pick(ref_side, N_REAL)]
    F = [real_clip(c) for c in pick(fit, N_REAL)] if held else []
    sets = {"engine": [engine_audio(fam, n, 1000 + s) for s in range(N_SYN)]}
    for spec in COMPARE[fam][1]:
        sets[spec] = [comparator_audio(spec, n, 1000 + s) for s in range(N_SYN)]
    dH = [describe(x, fam) for x in H]
    res = {"family": fam, "n_fit": len(fit), "n_held": len(held), "in_sample": not held, "metrics": {}}
    for k, S in sets.items():
        res["metrics"][k] = set_metrics(S, [describe(x, fam) for x in S], H, dH)
    if F:
        res["metrics"]["real"] = set_metrics(F, [describe(x, fam) for x in F], H, dH)
    res["controls"] = controls(fam)
    res["hygiene"] = hygiene(fam)
    res["held_ids"] = [c["id"] for c in pick(ref_side, N_REAL)]
    audio = {k: [x.astype(np.float32) for x in v] for k, v in sets.items()}
    audio["held"] = [x.astype(np.float32) for x in H]
    return {"res": res, "audio": audio}


def cost_job(fam: str) -> float:
    os.sched_setaffinity(0, {sorted(os.sched_getaffinity(0))[0]})
    return cost(fam)


# -- embeddings (main process, <= 4 threads) -------------------------------------


def embed_all(clips: list[np.ndarray]):
    import torch
    from eval_refdist import CLAP_ID, ast_embed
    from transformers import ClapModel, ClapProcessor

    from orb.eval.refdist import clip_for_embedding

    torch.set_num_threads(min(4, int(os.environ.get("OMP_NUM_THREADS", "4"))))
    xs = [clip_for_embedding(x, SR) for x in clips]
    A, P, labels = ast_embed(xs)
    model = ClapModel.from_pretrained(CLAP_ID).eval()
    proc = ClapProcessor.from_pretrained(CLAP_ID)
    C = []
    with torch.no_grad():
        for i in range(0, len(xs), 8):
            e = model.get_audio_features(**proc(audio=xs[i : i + 8], sampling_rate=SR, return_tensors="pt"))
            e = getattr(e, "pooler_output", e)
            C.append((e / e.norm(dim=-1, keepdim=True)).numpy())
        names = list(PROMPTS)
        t = model.get_text_features(**proc(text=[PROMPTS[k] for k in names], return_tensors="pt", padding=True))
        t = getattr(t, "pooler_output", t)
        T = (t / t.norm(dim=-1, keepdim=True)).numpy()
    C = np.concatenate(C).astype(np.float32)
    top = [labels[i] for i in P.astype(np.float32).argmax(axis=1)]
    clap_top = [names[i] for i in (C @ T.T).argmax(axis=1)]
    return A, C, top, clap_top


# -- report -----------------------------------------------------------------------


def judge(r: dict) -> list[str]:
    """The failed targets of one family (empty = all met)."""
    T, fails = TARGETS, []
    m, eng = r["metrics"], r["metrics"]["engine"]
    real = m.get("real")
    if r["in_sample"]:
        fails.append("realism not evaluable (no held-out uploaders): counted as failed")
    if real:
        for k in ("spec", "logmel", "modspec"):
            if not eng[k] <= T["dist_factor"] * real[k]:
                fails.append(f"{k} {eng[k]:.2f} > {T['dist_factor']}x real {real[k]:.2f}")
        if not eng["f0"] <= max(T["f0_factor"] * real["f0"], T["f0_floor"]):
            fails.append(f"f0 err {eng['f0']:.3f} oct > {max(T['f0_factor'] * real['f0'], T['f0_floor']):.3f}")
        if not eng["per"] <= T["dist_factor"] * real["per"] + T["per_slack"]:
            fails.append(f"periodicity diff {eng['per']:.2f} > {T['dist_factor'] * real['per'] + T['per_slack']:.2f}")
        if not eng["crest"] <= T["dist_factor"] * real["crest"] + T["crest_slack_db"]:
            fails.append(f"crest diff {eng['crest']:.1f} dB > {T['dist_factor'] * real['crest'] + T['crest_slack_db']:.1f}")
    fz = r.get("fused", {})
    if r["ref"] is not None:
        fe = fz.get("engine")
        if fe is None or not fe <= T["fused_max"]:
            fails.append(f"fused {fe} > {T['fused_max']}")
        for k, v in fz.items():
            if k not in ("engine", "real") and v is not None and fe is not None and not fe < v:
                fails.append(f"fused {fe:.2f} not below {k} {v:.2f}")
    cl = r.get("clap", {})
    if real and cl.get("real") is not None and not cl["engine"] >= cl["real"] - T["clap_slack"]:
        fails.append(f"CLAP top-1 {cl['engine']:.2f} < real {cl['real']:.2f} - {T['clap_slack']}")
    if r.get("ast_bad", {}).get("engine", 0.0) > T["ast_bad"]:
        fails.append(f"AST top-1 generic on {r['ast_bad']['engine']:.0%} ({', '.join(r.get('ast_engine_bad', []))})")
    c = r["controls"]
    lo, hi = T["rpm_slope"]
    if not (c["rpm_mono"] and lo <= c["rpm_slope"] <= hi):
        fails.append(f"rpm law slope {c['rpm_slope']:.3f} mono {c['rpm_mono']}")
    if not c["rev_peak"] >= T["rev_peak"]:
        fails.append(f"rev peak {c['rev_peak']:.2f}")
    if not c["stop_tail_db"] <= T["stop_tail_db"]:
        fails.append(f"stop tail {c['stop_tail_db']:.1f} dB")
    h = r["hygiene"]
    if not (h["finite"] and h["deterministic"] and h["peak"] <= 1.0 and h["dc"] <= T["dc_max"] and h["clicks"] <= T["clicks_max"]):
        fails.append(f"hygiene {h}")
    if not r["cost"] <= T["cost_rt"]:
        fails.append(f"cost {r['cost']:.2f}x real time")
    return fails


def _fmt(v, nd=2):
    return "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{nd}f}"


def table(results: list[dict]) -> str:
    cols = ("spec", "logmel", "modspec", "per", "f0", "crest")
    lines = []
    for r in results:
        lines.append(f"\n## {r['family']}  (fit {r['n_fit']}, held out {r['n_held']}{', IN-SAMPLE' if r['in_sample'] else ''}; ref {r['ref']})")
        lines.append(f"{'set':22s} " + " ".join(f"{c:>8s}" for c in cols) + f" {'fused':>7s} {'clap':>6s} {'ast_bad':>7s}  ast top-1")
        for k in r["metrics"]:
            mm = r["metrics"][k]
            lines.append(
                f"{k:22s} " + " ".join(f"{_fmt(mm[c], 3 if c == 'f0' else 2):>8s}" for c in cols)
                + f" {_fmt(r.get('fused', {}).get(k)):>7s} {_fmt(r.get('clap', {}).get(k)):>6s}"
                + f" {_fmt(r.get('ast_bad', {}).get(k)):>7s}  {r.get('ast_top', {}).get(k, '')}"
            )
        c = r["controls"]
        lines.append(f"controls: rpm f0 {c['rpm_f0']} slope {_fmt(c['rpm_slope'], 3)} mono {c['rpm_mono']}; "
                     f"rev peak {_fmt(c['rev_peak'])}; stop tail {_fmt(c['stop_tail_db'], 1)} dB")
        lines.append(f"hygiene: {r['hygiene']}; cost {_fmt(r['cost'], 3)}x real time (1 core)")
        beats = [k for k in r["metrics"] if k not in ("engine", "real") and r.get("fused", {}).get(k) is not None
                 and r["fused"].get("engine") is not None and r["fused"]["engine"] < r["fused"][k]]
        lines.append(f"engine beats (fused): {beats or 'none'}")
        lines.append("targets: " + ("met" if not r["fails"] else "; ".join(r["fails"])))
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("families", nargs="*")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default=os.path.expanduser("~/orb-work/rotary/eval.json"))
    ap.add_argument("--listen", default=None, help="write a listening set (wav + index.md) here")
    ap.add_argument("--no-embed", action="store_true")
    a = ap.parse_args()
    from orb.render.fits import rotary as fits

    fams = a.families or [f for f in COMPARE if f in fits.NAMES]
    missing = [f for f in fams if f not in fits.NAMES]
    if missing:
        sys.exit(f"no preset for {missing}")
    print("targets (fixed before results):", json.dumps(TARGETS), flush=True)
    ctx = get_context("fork")
    with ctx.Pool(a.jobs) as pool:
        outs = pool.map(family_job, fams, chunksize=1)
        costs = pool.map(cost_job, fams, chunksize=1)
    results = [o["res"] for o in outs]
    for r, c in zip(results, costs):
        r["cost"] = c
        r["ref"] = COMPARE[r["family"]][0]

    if not a.no_embed:
        from orb.eval.refdist import distance

        flat, where = [], []
        for o in outs:
            for k, xs in o["audio"].items():
                for i, x in enumerate(xs):
                    flat.append(x)
                    where.append((o["res"]["family"], k, i))
        print(f"embedding {len(flat)} clips", flush=True)
        A, C, top, clap_top = embed_all(flat)
        for r, o in zip(results, outs):
            fam = r["family"]
            r["fused"], r["clap"], r["ast_bad"], r["ast_top"] = {}, {}, {}, {}
            for k, xs in o["audio"].items():
                idx = [j for j, w in enumerate(where) if w[0] == fam and w[1] == k]
                key = "real" if k == "held" else k
                if k == "held" and r["in_sample"]:
                    continue
                r["clap"][key] = float(np.mean([clap_top[j] == fam for j in idx]))
                tops = [top[j] for j in idx]
                r["ast_bad"][key] = float(np.mean([t in BAD_AST for t in tops]))
                r["ast_top"][key] = max(set(tops), key=tops.count)
                if key == "engine":
                    r["ast_engine_bad"] = sorted({t for t in tops if t in BAD_AST})
                if r["ref"] is not None and k != "held":
                    d = distance(xs, r["ref"], SR, embeddings={"clap": C[idx], "ast": A[idx]})
                    r["fused"][key] = d.get("fused")
                    if "fused_real" in d:
                        r["fused"]["real"] = d["fused_real"]
    for r in results:
        r["fails"] = judge(r) if not a.no_embed else ["embeddings skipped"]
    print(table(results))
    with open(a.out, "w") as fh:
        json.dump(results, fh, indent=1, default=float)
    if a.listen:
        write_listen(a.listen, outs, results)
    nf = sum(bool(r["fails"]) for r in results)
    print(f"\nfamilies failing: {nf}/{len(results)}")
    print("targets: OK" if nf == 0 else f"targets: {nf} FAILED")


def write_listen(d: str, outs: list[dict], results: list[dict]) -> None:
    from scipy.io import wavfile

    os.makedirs(d, exist_ok=True)
    lines = ["# Rotary engine listening set (P9)", "", "Per family: engine (2 seeds), today's comparator(s), one held-out real clip.", ""]
    for o, r in zip(outs, results):
        fam = r["family"]
        lines.append(f"## {fam}  ({'targets met' if not r['fails'] else str(len(r['fails'])) + ' failed'})")
        for k, xs in o["audio"].items():
            for i, x in enumerate(xs[: 2 if k == "engine" else 1]):
                nm = f"{fam}__{k.replace(':', '-')}_{i}.wav"
                y = x / (np.abs(x).max() + 1e-9) * 0.5
                wavfile.write(os.path.join(d, nm), SR, y.astype(np.float32))
                ref = f" (real clip id {r['held_ids'][i]})" if k == "held" else ""
                lines.append(f"- `{nm}` {k}{ref}")
        lines.append("")
    with open(os.path.join(d, "index.md"), "w") as fh:
        fh.write("\n".join(lines))


if __name__ == "__main__":
    main()
