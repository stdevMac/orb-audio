#!/usr/bin/env python
"""Proof for the fitted three-part model: analysis -> resynthesis on held-out
real recordings, per family.

    python scripts/eval_fit.py --jobs 6 --out ~/orb-work/fitcore/eval_fit.json
    python scripts/eval_fit.py --families glass_clink,rain
    python scripts/eval_fit.py --listen ~/orb-work/listen/fitcore     # synthetic audio only

For every held-out clip (a quarter of the open reference set, never used for
a preset) each event is fitted and rendered three ways:

    (a) full   modes + residual + transient
    (b) modes  the fitted modes alone
    (c) role   the hand-written role of the same name, level-matched

and compared with the recording: log-mel distance (dB), band decay error
(octaves), rise error (ms), modulation-spectrum distance (dB) and the
feature distance used for the spreads. Sustained families are fitted on the
first half of a clip and compared with its second half; (b) is then plain
stationary band noise at the fitted levels (no modulation, no events, no
harmonics). `real` columns are real against real: another event of the same
clip (events), the two halves of one clip (textures).

Variation: draws from the shipped family preset against the held-out
recordings, next to the spread of the recordings among themselves.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402

from orb.fit import SR, library, metrics, microevents, segment, swell, texstats  # noqa: E402
from orb.fit import event as fit_event_mod  # noqa: E402
from orb.fit.texture import find_f0, fit_texture  # noqa: E402
from orb.render.engines import core  # noqa: E402

KEYS = ("logmel", "decay", "rise", "modspec", "feat")
TKEYS = ("spectrum", "modspec", "slow", "events", "harm", "crest", "feat")


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0


def role_audio(role: str, n: int, seed: int) -> np.ndarray:
    """The hand-written role, mono, `n` samples."""
    from orb.render.events import render_event
    from orb.render.texture import render_texture
    from orb.score import Event, Texture

    dur = max(n / SR, 0.25)
    if role.startswith("texture:"):
        y = render_texture(Texture(t=0.0, dur=dur, character=role.split(":", 1)[1], gain_db=0.0), SR, seed)
    else:
        y = render_event(Event(t=0.0, role=role, dur=dur, gain_db=0.0), SR, seed)
    y = np.asarray(y, dtype=float)
    y = y.mean(axis=1) if y.ndim == 2 else y
    return np.r_[y, np.zeros(max(0, n - len(y)))][:n]


def role_event(role: str, n: int, seed: int) -> np.ndarray:
    """One event of the hand-written role (its loudest, from its onset), `n` samples."""
    y = role_audio(role, max(n, int(1.5 * SR)), seed)
    ev = segment.events(y, SR)
    if ev:
        s, e = max(ev, key=lambda se: float(np.abs(y[se[0] : se[1]]).max()))
        y = y[s:e]
    return np.r_[y, np.zeros(max(0, n - len(y)))][:n]


def event_scores(ref: np.ndarray, y: np.ndarray, fref: np.ndarray | None = None, floor=None) -> dict:
    fref = metrics.features(ref, SR) if fref is None else fref
    return {"logmel": metrics.logmel_distance(ref, y, SR, floor=floor), "decay": metrics.decay_error(ref, y, SR),
            "rise": metrics.rise_error(ref, y, SR), "modspec": metrics.modspec_distance(ref, y, SR),
            "feat": metrics.feature_distance(fref, metrics.features(y, SR))}


def texture_ref(ref: np.ndarray) -> dict:
    """What every candidate is compared with, measured once on the held-out audio."""
    det = microevents.detect(ref, SR)
    f0, per = find_f0(ref, SR)
    return {"x": ref, "stats": texstats.measure(ref, SR), "det": det, "ev": microevents.summary(det), "f0": f0, "per": per,
            "feat": metrics.texture_features(ref, SR)}


def texture_scores(R: dict, y: np.ndarray) -> dict:
    """spectrum / modspec / feat: the ruler of the first report. slow: the
    modulation bands below 0.7 Hz (dB). events: rate, level distribution and
    inter-onset CV of the micro-events, through the detector with the
    reference's thresholds. harm: difference in periodicity, plus the f0
    error in octaves where the reference is periodic. crest: |dB|."""
    ref = R["x"]
    G = texstats.measure(y, SR)
    f0, per = find_f0(y, SR)
    harm = abs(per - R["per"])
    if R["per"] >= 0.35 and R["f0"] > 0:
        harm += min(abs(float(np.log2(max(f0, 1.0) / R["f0"]))), 1.0)
    ev = microevents.distance(R["ev"], microevents.summary(microevents.detect(y, SR, R["det"]["thr"])))
    return {"spectrum": metrics.spectrum_distance(ref, y, SR), "modspec": metrics.modspec_distance(ref, y, SR),
            "slow": texstats.distance(R["stats"], G)["slow"], "events": ev["total"], "top": float(ev.get("top", np.nan)),
            "harm": float(harm),
            "crest": float(abs(20 * np.log10(max(G["crest"], 1e-9) / max(R["stats"]["crest"], 1e-9)))),
            "feat": metrics.feature_distance(R["feat"], metrics.texture_features(y, SR))}


def tail_check(inst: dict, seed: int = 0) -> dict:
    """Does a fitted event end in silence? Rendered for 12 s at a peak of 1:
    `tail_db` is the peak level from 9.75 to 10 s (dBFS; must be under -90),
    `hiss` is True when the residual alone holds, for a second anywhere
    after the onset, a level above -85 dBFS that falls by less than 6 dB / s
    (a stationary floor taken over from the recording)."""
    c = fit_event_mod.tail_check(inst, SR, seed)
    return {"tail_db": c["tail_db"], "hiss": c["hiss"]}


def _event_clip(args):
    clip, role, cache = args
    try:
        evs = library.fit_clip(clip, "event", cache)
        if not evs:
            return None
        x = segment.load(clip["path"], SR)
        floor = metrics.noise_logmel(x, SR)  # the recording's background is not part of any event
        rows, feats, segs = [], [], []
        for k, e in enumerate(evs):
            seg = x[e["start"] : e["end"]]
            n, pk = len(seg), e["diag"]["peak"]
            fref = metrics.features(seg, SR)
            at = 0 if e["inst"].get("lead") else int(e["diag"].get("offset", 0))
            full = library.resynth(e["inst"], n, at=at) * pk
            modes = library.resynth(e["inst"], n, at=at, parts=("modes",)) * pk
            row = {"clip": clip["id"], "full": event_scores(seg, full, fref, floor),
                   "modes": event_scores(seg, modes, fref, floor), "check": tail_check(e["inst"]),
                   "snr": float(e["diag"].get("snr", 120.0))}
            if role:
                try:
                    c = role_event(role, n, 1000 + k)
                    c = c * (_rms(seg) / max(_rms(c), 1e-12))
                    row["role"] = event_scores(seg, c, fref, floor)
                except Exception:  # no such role on this branch
                    pass
            rows.append(row)
            feats.append(fref.tolist())
            segs.append(seg)
        # the same object hit again: what "the same sound" costs between two recordings
        for i in range(len(segs) - 1):
            a, b = segs[i], segs[i + 1]
            n = min(len(a), len(b))
            b = b[:n] * (np.abs(a[:n]).max() / max(np.abs(b[:n]).max(), 1e-12))
            rows[i]["real"] = event_scores(a[:n], b, None, floor)
        return {"rows": rows, "feats": feats, "len": [len(s) for s in segs]}
    except Exception as exc:
        return {"error": f"{clip['id']}: {exc!r}"}


def _texture_clip(args):
    clip, role, cache = args
    try:
        x = library.texture_span(segment.load(clip["path"], SR), SR)
        if x is None:
            return None
        x = x * (0.1 / _rms(x))
        h = len(x) // 2
        A, B = x[:h], x[h : 2 * h]
        preset, dg = fit_texture(A, SR)
        # the fit is normalised to an RMS of 0.1 and played at the preset's own `rms`
        g = (_rms(A) / 0.1) * (core.REF_RMS / preset.get("rms", core.REF_RMS))
        full = core.render_texture(preset, h, SR, np.random.default_rng(1), channels=1) * g
        # the baseline: the same band levels with nothing else (no modulation, events or harmonics)
        flat = {"kind": "texture", "v": 2, "lv": texstats.band_lv(A, SR).tolist()}
        plain = core.render_texture(flat, h, SR, np.random.default_rng(1), channels=1, layers=("noise",),
                                    depth=0.0) * (_rms(A) / 0.1)
        R = texture_ref(B)
        row = {"clip": clip["id"], "full": texture_scores(R, full), "modes": texture_scores(R, plain),
               "real": texture_scores(R, A), "layers": dg.get("layers", []), "picked": dg.get("picked", "")}
        # nothing added where the source has nothing: in every band 40 dB under its loudest (those
        # at a spectral cliff included) the render may not stand over the source (dB; over 3 is a
        # floor that was not there). The render's level is the mean power of three draws; a band
        # more than 90 dB under the loudest counts as 90 under (beyond a 16-bit source's range).
        # `floor_real`: the same number for the recording's other half (what two takes differ by)
        ta = texstats.band_lv(A, SR)
        draws = [full] + [core.render_texture(preset, h, SR, np.random.default_rng(s), channels=1) * g for s in (2, 3)]
        tg = 10.0 * np.log10(np.mean([10.0 ** (texstats.band_lv(d, SR) / 10.0) for d in draws], axis=0) + 1e-30)
        low = ta < ta.max() - 40.0
        ref = np.maximum(ta, ta.max() - 90.0)
        st = core.render_texture(preset, h, SR, np.random.default_rng(1))
        over = tg - ref
        over_b = texstats.band_lv(B * (_rms(A) / max(_rms(B), 1e-12)), SR) - ref
        row["check"] = {"floor": float(np.max(over[low])) if low.any() else 0.0,
                        "floor_real": float(np.max(over_b[low])) if low.any() else 0.0,
                        "low_bands": int(low.sum()),
                        "peak": float(np.abs(st).max()), "rms": float(preset.get("rms", core.REF_RMS)),
                        "crest_real": float(R["stats"]["crest"]),
                        "crest_fit": float(np.abs(full).max() / max(_rms(full), 1e-12)),
                        # the loudest events (99 % level, render minus held-out, dB) and the swell: the
                        # held-out half's period and repeat, and the render's repeat at that period
                        "top": row["full"]["top"]}
        sb = swell.measure(B, SR)
        if sb["p"] > 0 and sb["ac"] >= swell.MIN_AC and sb["sd"] >= swell.MIN_SD:
            row["check"].update({"sw_p": sb["p"], "sw_ac": sb["ac"], "sw_ac_fit": swell.measure(full, SR, at=sb["p"])["ac_at"],
                                 "sw_ac_real": swell.measure(A, SR, at=sb["p"])["ac_at"]})
        if role:
            try:
                c = role_audio(role, h, 1000)
                row["role"] = texture_scores(R, c * (_rms(B) / max(_rms(c), 1e-12)))
            except Exception:  # no such role on this branch
                pass
        return {"rows": [row], "feats": [R["feat"].tolist()], "len": [h]}
    except Exception as exc:
        return {"error": f"{clip['id']}: {exc!r}"}


def _agg(rows, col, keys):
    out = {}
    for k in keys:
        v = [r[col][k] for r in rows if col in r and np.isfinite(r[col][k])]
        out[k] = float(np.median(v)) if v else float("nan")
    return out


def _wins(rows, col, key):
    v = [(r["full"][key] < r[col][key]) for r in rows if col in r and np.isfinite(r[col][key])]
    return float(np.mean(v)) if v else float("nan")


def variation_check(name: str, kind: str, feats: list, lens: list, draws: int = 24) -> dict:
    """Draws from the shipped preset against the held-out recordings."""
    from orb.render.fits import PRESETS

    if name not in PRESETS or len(feats) < 3:
        return {}
    preset = PRESETS[name]
    n = int(np.median(lens)) if kind == "event" else min(int(np.median(lens)), 6 * SR)
    F = [np.asarray(f) for f in feats]
    S, clips = [], []
    for i in range(draws):
        rng, crng = np.random.default_rng(100 + i), np.random.default_rng(500 + i)
        y = core.render(preset, n, SR, rng, crng=crng, channels=1)
        clips.append(y)
        S.append(metrics.features(y, SR) if kind == "event" else metrics.texture_features(y, SR))
    rr = metrics.set_spread(F)
    near_r = [min(metrics.feature_distance(F[i], F[j]) for j in range(len(F)) if j != i) for i in range(len(F))]
    near_s = [min(metrics.feature_distance(s, f) for f in F) for s in S]
    out = {"real_real": rr, "synth_real": metrics.set_spread(S, F), "synth_synth": metrics.set_spread(S),
           "nearest_real_real": float(np.median(near_r)), "nearest_synth_real": float(np.median(near_s)),
           "inside": float(np.mean(np.asarray(near_s) <= np.percentile(near_r, 90)))}
    try:  # the project's reference distance, when that package is on this branch
        from orb.eval import refdist

        out["refdist"] = refdist.distance([np.stack([c, c], axis=1) for c in clips], name)
    except Exception as exc:  # absent, or the family is unknown to it
        out["refdist_error"] = repr(exc)[:120]
    return out


def run_family(name: str, a, pool) -> dict:
    fam = library.FAMILIES[name]
    kind = fam["kind"]
    cl = [c for c in library.clips(fam["classes"], a.refs) if library.held_out(c["id"])][: a.clips]
    fn = _event_clip if kind == "event" else _texture_clip
    res = pool.map(fn, [(c, fam.get("role"), a.cache) for c in cl], chunksize=1)
    errs = [r["error"] for r in res if r and "error" in r]
    res = [r for r in res if r and "rows" in r]
    rows = [row for r in res for row in r["rows"]]
    feats = [f for r in res for f in r["feats"]]
    lens = [n for r in res for n in r["len"]]
    keys = KEYS if kind == "event" else TKEYS
    main = keys[0]
    out = {"family": name, "kind": kind, "role_name": fam.get("role"), "clips": len(res), "events": len(rows),
           "errors": errs[:5]}
    for col in ("full", "modes", "role", "real"):
        out[col] = _agg(rows, col, keys)
    out["beats_modes"] = {k: _wins(rows, "modes", k) for k in keys}
    out["beats_role"] = {k: _wins(rows, "role", k) for k in keys}
    ch = [r["check"] for r in rows if "check" in r]
    if kind == "event" and ch:
        tails = np.array([c["tail_db"] for c in ch])
        out["check"] = {"tail_max_db": float(tails.max()), "tail_fail": float(np.mean(tails > -90.0)),
                        "hiss": float(np.mean([c["hiss"] for c in ch])),
                        "snr_p10": float(np.percentile([r["snr"] for r in rows], 10))}
    elif ch:
        out["check"] = {"floor_max_db": float(max(c["floor"] for c in ch)),
                        "floor_fail": float(np.mean([c["floor"] > 3.0 for c in ch])),
                        "floor_real_max_db": float(max(c.get("floor_real", 0.0) for c in ch)),
                        "floor_real_fail": float(np.mean([c.get("floor_real", 0.0) > 3.0 for c in ch])),
                        "low_clips": int(sum(1 for c in ch if c.get("low_bands", 0) > 0)),
                        "peak_max": float(max(c["peak"] for c in ch)),
                        "rms_med": float(np.median([c["rms"] for c in ch])),
                        "crest_real": float(np.median([c["crest_real"] for c in ch])),
                        "crest_fit": float(np.median([c["crest_fit"] for c in ch]))}
        tops = [c["top"] for c in ch if np.isfinite(c.get("top", np.nan))]
        out["check"]["top"] = float(np.median(tops)) if tops else float("nan")
        sw = [c for c in ch if "sw_p" in c]
        out["check"]["swell"] = {"clips": len(sw)}
        if sw:
            out["check"]["swell"].update({k: float(np.nanmedian([c[k] for c in sw])) for k in ("sw_p", "sw_ac", "sw_ac_real", "sw_ac_fit")})
        picks: dict = {}
        for r in rows:
            picks[r.get("picked") or "+".join(["noise"] + list(r.get("layers", [])))] = picks.get(
                r.get("picked") or "+".join(["noise"] + list(r.get("layers", []))), 0) + 1
        out["picked"] = picks
    out["variation"] = variation_check(name, kind, feats, lens)
    try:
        from orb.render.fits import PRESETS

        p = PRESETS.get(name) if hasattr(PRESETS, "get") else (PRESETS[name] if name in PRESETS else None)
        if p is not None and kind == "event":  # the shipped prototypes themselves must end in silence
            cs = [tail_check(q) for q in p.get("protos", [p])]
            out["shipped"] = {"tail_max_db": float(max(c["tail_db"] for c in cs)), "hiss": int(sum(c["hiss"] for c in cs))}
            # peaks of 200 draws nobody calibrated on (other seeds), both channels
            pk = [float(np.abs(core.render(p, int(2.5 * SR), SR, np.random.default_rng(31000 + i),
                                           crng=np.random.default_rng(32000 + i))).max()) for i in range(200)]
            out["shipped"].update({"peak_max": float(max(pk)), "peak_p50": float(np.median(pk)),
                                   "peak_over": float(np.mean(np.asarray(pk) > 1.0)),
                                   "gain": [float(q.get("gain", 1.0)) for q in p.get("protos", [p])]})
        elif p is not None:
            pk, ly = [], []
            for i, q in enumerate(p.get("protos", [p])):
                y = core.render(p, 8 * SR, SR, np.random.default_rng(i), vary=0.0, proto=i) if "protos" in p else \
                    core.render(p, 8 * SR, SR, np.random.default_rng(i))
                pk.append(float(np.abs(y).max()))
                ly.append("+".join(["noise"] + [k for k in ("ev", "har", "sw") if k in q]))
            out["shipped"] = {"peak_max": float(max(pk)), "layers": ly, "rms": [float(q.get("rms", 0.1)) for q in p.get("protos", [p])]}
    except Exception as exc:
        out["shipped_error"] = repr(exc)[:160]
    return out


def table(results: list[dict]) -> str:
    def f(v, d=2):
        return "-" if v is None or not np.isfinite(v) else f"{v:.{d}f}"

    L = []
    for kind, keys, title in (("event", KEYS, "Events: median over held-out events, vs the recording"),
                              ("texture", TKEYS, "Sustained: fitted on one half, vs the other half")):
        rs = [r for r in results if r["kind"] == kind]
        if not rs:
            continue
        L += ["", f"### {title}", ""]
        for k in keys:
            b = "modes only" if kind == "event" else "plain band noise"
            L += [f"**{k}**", "", f"| family | n | full | {b} | role | real-real | full<{b.split()[0]} % | full<role % |",
                  "|---|---|---|---|---|---|---|---|"]
            for r in rs:
                L.append(f"| {r['family']} | {r['events']} | {f(r['full'][k])} | {f(r['modes'][k])} | "
                         f"{f(r['role'][k])} ({r['role_name']}) | {f(r['real'][k])} | "
                         f"{f(100 * r['beats_modes'][k], 0)} | {f(100 * r['beats_role'][k], 0)} |")
            L.append("")
        if kind == "event":
            L += ["**tail and hiss** (each held-out fit rendered 12 s; shipped = the preset's prototypes)", "",
                  "| family | worst tail dBFS | tails over -90 % | with stationary hiss % | SNR p10 dB | shipped worst tail | "
                  "shipped hiss | shipped peak of 200 draws: worst / median / over full scale % |",
                  "|---|---|---|---|---|---|---|---|"]
            for r in rs:
                c, s = r.get("check") or {}, r.get("shipped") or {}
                L.append(f"| {r['family']} | {f(c.get('tail_max_db'), 0)} | {f(100 * c.get('tail_fail', np.nan), 0)} | "
                         f"{f(100 * c.get('hiss', np.nan), 0)} | {f(c.get('snr_p10'), 0)} | {f(s.get('tail_max_db'), 0)} | "
                         f"{s.get('hiss', '-')} | {f(s.get('peak_max'))} / {f(s.get('peak_p50'))} / "
                         f"{f(100 * s.get('peak_over', np.nan), 0)} |")
        else:
            L += ["**layers, floor and peaks**", "",
                  "| family | layers picked (held-out fits) | shipped layers | floor over source dB (worst) | fits with "
                  "a floor % | clips with quiet bands | the recording's other half: worst dB / over 3 dB % | crest real | "
                  "crest fit | rms | peak (worst) | shipped peak |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for r in rs:
                c, s = r.get("check") or {}, r.get("shipped") or {}
                L.append(f"| {r['family']} | {r.get('picked', {})} | {s.get('layers', '-')} | {f(c.get('floor_max_db'), 1)} | "
                         f"{f(100 * c.get('floor_fail', np.nan), 0)} | {c.get('low_clips', '-')} | "
                         f"{f(c.get('floor_real_max_db'), 1)} / {f(100 * c.get('floor_real_fail', np.nan), 0)} | "
                         f"{f(c.get('crest_real'), 1)} | {f(c.get('crest_fit'), 1)} | {f(c.get('rms_med'), 3)} | "
                         f"{f(c.get('peak_max'))} | {f(s.get('peak_max'))} |")
            L += ["", "**loudest events and swell** (top: 99 % event level, render minus held-out, dB; swell: held-out halves "
                  "whose level comes in cycles, their period and repeat, and the repeat at that period of the fitted half "
                  "and of the render)", "",
                  "| family | top dB | clips with a swell | period s | repeat held-out | repeat fitted half | repeat render |",
                  "|---|---|---|---|---|---|---|"]
            for r in rs:
                c = r.get("check") or {}
                w = c.get("swell") or {}
                L.append(f"| {r['family']} | {f(c.get('top'), 1)} | {w.get('clips', '-')} | {f(w.get('sw_p'), 1)} | "
                         f"{f(w.get('sw_ac'))} | {f(w.get('sw_ac_real'))} | {f(w.get('sw_ac_fit'))} |")
        L.append("")
    L += ["### Variation: draws from the shipped preset vs held-out recordings (feature distance)", "",
          "| family | real-real p10 / p50 / p90 | synth-real p10 / p50 / p90 | synth-synth p50 | nearest real-real | "
          "nearest synth-real | draws inside |", "|---|---|---|---|---|---|---|"]
    for r in results:
        v = r.get("variation") or {}
        if not v:
            L.append(f"| {r['family']} | - | - | - | - | - | - |")
            continue
        L.append(f"| {r['family']} | {' / '.join(f(x) for x in v['real_real'])} | "
                 f"{' / '.join(f(x) for x in v['synth_real'])} | {f(v['synth_synth'][1])} | "
                 f"{f(v['nearest_real_real'])} | {f(v['nearest_synth_real'])} | {f(100 * v['inside'], 0)} % |")
    return "\n".join(L)


def listen(out_dir: str) -> None:
    """Synthetic audio only: every shipped preset, its variation and controls."""
    import soundfile as sf

    from orb.render.fits import PRESETS

    os.makedirs(out_dir, exist_ok=True)
    lines = ["# fitcore listening set", "",
             "Everything here is synthesised from the fitted presets in `src/orb/render/fits/` (no recording is "
             "in this folder). `role_*` files are the existing hand-written roles, for comparison.", ""]

    def save(fn, y):
        y = np.asarray(y, dtype=float)
        pk = float(np.abs(y).max())
        sf.write(os.path.join(out_dir, fn), (y * (0.7 / pk) if pk > 0 else y).astype(np.float32), SR, subtype="PCM_16")

    def seq(parts, gap=0.25):
        g = np.zeros((int(gap * SR), 2))
        return np.concatenate([np.concatenate([p, g]) for p in parts])

    for name in PRESETS.keys():
        p = PRESETS[name]
        role = library.FAMILIES.get(name, {}).get("role")
        lines += [f"## {name}", ""]
        if p.get("kind") == "texture":
            n = 8 * SR
            save(f"{name}.wav", core.render(p, n, SR, np.random.default_rng(1)))
            save(f"{name}_loop_x2.wav", np.tile(core.render(p, 4 * SR, SR, np.random.default_rng(2), loop=True), (2, 1)))
            save(f"{name}_noise_only.wav", core.render(p, n, SR, np.random.default_rng(1), layers=("noise",), depth=0.0))
            save(f"{name}_slow_low.wav", core.render(p, n, SR, np.random.default_rng(1), rate=0.5, pitch=0.7, tilt=-2.0))
            save(f"{name}_fast_bright.wav", core.render(p, n, SR, np.random.default_rng(1), rate=2.0, pitch=1.3, tilt=2.0))
            lines += [f"- `{name}.wav` the fitted texture, 8 s", f"- `{name}_loop_x2.wav` a 4 s seamless loop played twice",
                      f"- `{name}_noise_only.wav` stationary band noise only (ablation)",
                      f"- `{name}_slow_low.wav` rate 0.5, pitch 0.7, tilt -2 dB/oct",
                      f"- `{name}_fast_bright.wav` rate 2, pitch 1.3, tilt +2 dB/oct"]
        else:
            n = int(1.5 * SR)

            def ev(seed, **kw):
                return core.render(p, n, SR, np.random.default_rng(seed), crng=np.random.default_rng(kw.pop("obj", 1)), **kw)

            k = len(p.get("protos", [p]))
            save(f"{name}_protos.wav", seq([ev(1, vary=0.0, proto=i) for i in range(k)]))
            save(f"{name}_modes_only.wav", seq([ev(1, vary=0.0, proto=i, parts=("modes",)) for i in range(k)]))
            save(f"{name}_same_object_8_hits.wav", seq([ev(10 + i, obj=3) for i in range(8)]))
            save(f"{name}_8_objects.wav", seq([ev(20 + i, obj=20 + i) for i in range(8)]))
            save(f"{name}_effort.wav", seq([ev(1, vary=0.0, proto=0, effort=e) for e in (0.15, 0.4, 1.0, 2.5)]))
            save(f"{name}_size.wav", seq([ev(1, vary=0.0, proto=0, size=s) for s in (0.5, 0.75, 1.0, 1.5, 2.0)]))
            save(f"{name}_hardness.wav", seq([ev(1, vary=0.0, proto=0, hardness=h) for h in (0.0, 0.25, 0.5, 0.75, 1.0)]))
            save(f"{name}_position.wav", seq([ev(1, vary=0.0, proto=0, position=x) for x in (0.1, 0.25, 0.4, 0.5)]))
            lines += [f"- `{name}_protos.wav` the {k} fitted prototypes, as fitted",
                      f"- `{name}_modes_only.wav` the same, modes alone (ablation)",
                      f"- `{name}_same_object_8_hits.wav` one object, 8 hits drawn from the variation model",
                      f"- `{name}_8_objects.wav` 8 objects drawn from the variation model",
                      f"- `{name}_effort.wav` effort 0.15, 0.4, 1, 2.5 (levels kept)",
                      f"- `{name}_size.wav` size 0.5, 0.75, 1, 1.5, 2", f"- `{name}_hardness.wav` hardness 0 .. 1",
                      f"- `{name}_position.wav` position 0.1, 0.25, 0.4, 0.5"]
        if role:
            try:
                save(f"role_{name}.wav", np.stack([role_audio(role, 4 * SR, 7)] * 2, axis=1))
                lines.append(f"- `role_{name}.wav` the hand-written role `{role}`")
            except Exception as exc:
                lines.append(f"- (role `{role}` not rendered: {exc!r})")
        lines.append("")
    names = [n for n in PRESETS.keys() if PRESETS[n].get("kind") != "texture"]
    if len(names) >= 2:
        a, b = PRESETS[names[0]], PRESETS[names[1]]
        pa, pb = a["protos"][0], b["protos"][0]
        save("morph.wav", seq([core.render_event(core.morph(pa, pb, x), SR, SR, np.random.default_rng(1), vary=0.0)
                               for x in (0.0, 0.25, 0.5, 0.75, 1.0)]))
        lines += ["## morph", "", f"- `morph.wav` {names[0]} to {names[1]} in five steps", ""]
    with open(os.path.join(out_dir, "index.md"), "w") as fh:
        fh.write("\n".join(lines))
    print(f"{out_dir}: {len(os.listdir(out_dir))} files")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--families", default=",".join(library.FAMILIES))
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--clips", type=int, default=16, help="held-out clips per family")
    ap.add_argument("--refs", default=library.REFS)
    ap.add_argument("--cache", default=library.CACHE)
    ap.add_argument("--out", default="")
    ap.add_argument("--listen", default="")
    a = ap.parse_args()
    if a.listen:
        listen(os.path.expanduser(a.listen))
        return
    import multiprocessing as mp

    results = []
    with mp.get_context("fork").Pool(a.jobs) as pool:
        for name in a.families.split(","):
            r = run_family(name, a, pool)
            results.append(r)
            print(json.dumps(r), flush=True)
            if a.out:
                with open(os.path.expanduser(a.out), "w") as fh:
                    json.dump(results, fh, indent=1)
    print(table(results))


if __name__ == "__main__":
    main()
