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

from orb.fit import SR, library, metrics, segment  # noqa: E402
from orb.fit.texture import fit_texture  # noqa: E402
from orb.render.engines import core  # noqa: E402

KEYS = ("logmel", "decay", "rise", "modspec", "feat")
TKEYS = ("spectrum", "modspec", "feat")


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


def texture_scores(ref: np.ndarray, y: np.ndarray) -> dict:
    return {"spectrum": metrics.spectrum_distance(ref, y, SR), "modspec": metrics.modspec_distance(ref, y, SR),
            "feat": metrics.feature_distance(metrics.texture_features(ref, SR), metrics.texture_features(y, SR))}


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
                   "modes": event_scores(seg, modes, fref, floor)}
            if role:
                c = role_event(role, n, 1000 + k)
                c = c * (_rms(seg) / max(_rms(c), 1e-12))
                row["role"] = event_scores(seg, c, fref, floor)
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
        preset, _ = fit_texture(A, SR)
        g = _rms(A) / 0.1  # the fit is normalised to an RMS of 0.1
        full = core.render_texture(preset, h, SR, np.random.default_rng(1), channels=1) * g
        # the baseline: the same band levels with nothing else (no modulation, events or harmonics)
        flat, _ = fit_texture(A, SR, events=False, harmonic=False)
        plain = core.render_texture(flat, h, SR, np.random.default_rng(1), channels=1, layers=("noise",),
                                    depth=0.0) * g
        row = {"clip": clip["id"], "full": texture_scores(B, full), "modes": texture_scores(B, plain),
               "real": texture_scores(B, A)}
        if role:
            c = role_audio(role, h, 1000)
            row["role"] = texture_scores(B, c * (_rms(B) / max(_rms(c), 1e-12)))
        return {"rows": [row], "feats": [metrics.texture_features(B, SR).tolist()], "len": [h]}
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
    out["full_beats_modes"] = _wins(rows, "modes", main)
    out["full_beats_role"] = _wins(rows, "role", main)
    out["full_beats_modes_feat"] = _wins(rows, "modes", "feat")
    out["full_beats_role_feat"] = _wins(rows, "role", "feat")
    out["variation"] = variation_check(name, kind, feats, lens)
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
                         f"{f(100 * r['full_beats_modes' + ('_feat' if k == 'feat' else '')], 0) if k in (keys[0], 'feat') else '-'} | "
                         f"{f(100 * r['full_beats_role' + ('_feat' if k == 'feat' else '')], 0) if k in (keys[0], 'feat') else '-'} |")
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
