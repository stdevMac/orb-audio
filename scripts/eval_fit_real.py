"""Every fitted preset against real recordings it was not fitted on, measure by measure.

For each family: every held-out recording of its classes (no subset) and as many
renders drawn from the shipped preset, measured with the same code:

- hiss        level of the quiet frames (textures: 25th percentile of the 5 ms frame power
              against the RMS, and the share of it above 5 kHz; events: the last quarter
              of the event against its loudest frame)
- wobble      SD of the level (dB) band-passed 2-20 Hz (textures)
- tone        harmonic against noise: refdist `tonal_ratio` and `pitch_strength`
- bed/event   loud frames (99th percentile) over quiet ones (25th), dB
- crest       peak over RMS, dB
- events      textures: detections per second and their median level (the fit's detector,
              thresholds made per clip in the same way); events: time to fall 20 dB
- spectrum    third-octave levels against the total, medians compared (mean and worst band,
              and every band: `bands_db`, render minus real, with the real level `real_db`)
- em_*        textures: what an event layer is for, on the waveform (`orb.fit.evstats`):
              onsets per second and their spread, crest per band, the upper tail of the
              level distribution (99th minus 50th percentile) per band, the modulation depth
              per octave from 2 to 50 Hz, the share of the energy in events, the bed's level
              and its steadiness
- refdist     combined and component scores, CLAP and AST distances, fused score, against
              the reference class (1.0 = real recordings of the class against each other)

A measure is flagged when the median of the renders lies outside the 10-90 % range of
the held-out recordings, in words a listener would use.

usage: eval_fit_real.py [--families a,b] [--jobs 4] [--no-embed] [--fits DIR] --out real.json > real.txt
       --fits DIR   the presets of DIR/<family>.py instead of the shipped ones
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
warnings.filterwarnings("ignore")

from orb.eval import refdist  # noqa: E402
from orb.fit import SR, evstats, library, microevents, segment  # noqa: E402
from orb.render import fits  # noqa: E402
from orb.render.engines import core  # noqa: E402

HOP = int(0.005 * SR)
TEX_S = 12
THIRDS = 1000.0 * 2.0 ** (np.arange(-13, 13) / 3.0)  # 50 Hz .. 16 kHz
TONE = [n for n in ("tonal_ratio", "pitch_strength") if n in refdist.DIMS]
FITS_DIR = None  # --fits
CURATED = False  # --curated
EM_BANDS = ("lo", "mid", "hi", "air")  # evstats.BANDS: < 500 Hz, 500-2000 Hz, 2-6 kHz, > 6 kHz


def frames(x):
    n = len(x) // HOP
    return (x[: n * HOP] ** 2).reshape(n, HOP).mean(axis=1) + 1e-14


def band(x, lo, hi):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1.0 / SR)
    X[(f < lo) | (f >= hi)] = 0.0
    return np.fft.irfft(X, len(x))


def moddepth(p):
    L = 10.0 * np.log10(p)
    S = np.fft.rfft(L - L.mean())
    f = np.fft.rfftfreq(len(L), HOP / SR)
    S[(f < 2.0) | (f > 20.0)] = 0.0
    return float(np.fft.irfft(S, len(L)).std())


def thirds(x):
    P = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1.0 / SR)
    e = np.array([P[(f >= c / 2 ** (1 / 6)) & (f < c * 2 ** (1 / 6))].sum() for c in THIRDS]) + 1e-20
    return 10.0 * np.log10(e / e.sum())


def event_measures(x):
    """`evstats.measure`, flattened to named scalars."""
    m = evstats.measure(x, SR)
    out = {"em_rate": m["rate"], "em_spread": m["spread"]}
    for i, b in enumerate(EM_BANDS):
        out[f"em_crest_{b}"] = m["crest"][i]
    for i, b in enumerate(EM_BANDS + ("all",)):
        out[f"em_tail_{b}"] = m["tail"][i]
    M = np.asarray(m["mod"])  # band x octave
    for j, (lo, hi) in enumerate(evstats.MOD_OCT):
        out[f"em_mod_{int(lo)}_{int(hi)}"] = float(M[:, j].mean())
    for i, b in enumerate(EM_BANDS):
        out[f"em_mod_{b}"] = float(M[i].mean())
    for i, b in enumerate(EM_BANDS + ("all",)):
        out[f"em_share_{b}"] = m["share"][i]
    out["em_bed"], out["em_bed_sd"] = m["bed"], m["bed_sd"]
    return out


def preset(name):
    """The preset evaluated: the shipped one, or DIR/<name>.py with --fits."""
    if not FITS_DIR:
        return fits.PRESETS[name]
    import importlib.util

    spec = importlib.util.spec_from_file_location(f"_fit_{name}", os.path.join(FITS_DIR, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PRESET


def measure(x, kind, ref_kind):
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    x = x / max(float(np.sqrt(np.mean(x**2))), 1e-12)
    p = frames(x)
    out = {"crest": 20.0 * np.log10(float(np.abs(x).max()))}
    if kind == "texture":
        ph = frames(band(x, 5000.0, SR / 2))
        quiet = p <= np.percentile(p, 25.0)
        out["hiss"] = 10 * np.log10(np.percentile(p, 25.0))
        out["hiss_hf"] = 10 * np.log10(ph[quiet].mean() / p[quiet].mean())
        out["bed_event"] = 10 * np.log10(np.percentile(p, 99.0) / np.percentile(p, 25.0))
        out["wobble"] = moddepth(p)
        try:
            sm = microevents.summary(microevents.detect(x, SR))
            out["ev_rate"], out["ev_level"] = sm["rate"], sm["aq"][1]
        except Exception:
            out["ev_rate"] = out["ev_level"] = np.nan
        out.update(event_measures(x))
    else:
        k = int(np.argmax(p))
        tail = p[len(p) - max(len(p) // 4, 1) :]
        out["hiss"] = 10 * np.log10(np.median(tail) / p[k])
        out["bed_event"] = 10 * np.log10(p[k] / np.percentile(p, 25.0))
        under = np.nonzero(p[k:] < p[k] * 0.01)[0]
        out["t20"] = 1000.0 * (under[0] if len(under) else len(p) - k) * HOP / SR
    if ref_kind and TONE:
        F = refdist.clip_features(x, SR, ref_kind)
        for n in TONE:
            out[n] = float(np.nanmedian(F[:, refdist.DIMS.index(n)])) if len(F) else np.nan
    return {k: float(v) for k, v in out.items()}, thirds(x)


def ref_class(name, store):
    for cand in (name,) + tuple(library.FAMILIES[name]["classes"]):
        try:
            r = refdist.resolve_family(cand, store)[0]
        except KeyError:
            continue
        if r:
            return r
    return None


def real_items(name, fn):
    fam = library.FAMILIES[name]
    cur = library.curated(name) if CURATED else None
    if cur is not None:  # the curated held-out part (`library.curated`): labels and the added clips
        cl = library.clips(fam["classes"], ids=cur["held"])
    else:
        cl = [c for c in library.clips(fam["classes"]) if library.held_out(c["id"])]
    items, used = [], 0
    for c in cl:
        try:
            x = segment.load(c["path"], SR)
        except Exception:
            continue
        if fam["kind"] == "texture":
            s = library.texture_span(x, SR)
            got = [s[: TEX_S * SR]] if s is not None and len(s) >= 4 * SR else []
        else:
            # (a walk is a run of steps: its events are taken too, as the family is fitted, see `clip_events`)
            got = [x[a:b] for a, b in library.clip_events(x, SR, dense=bool(fam.get("dense")))]
        used += bool(got)
        items += [fn(g) for g in got]  # measured at once: the audio is not kept
    return items, len(cl), used


def run_family(job):
    name, embed = job  # embed: the directory the renders for the embedding models go to, or None
    fam = library.FAMILIES[name]
    kind = fam["kind"]
    store = refdist.get_store()
    ref = ref_class(name, store)
    rk = store.info(ref)["kind"] if ref else None
    real, n_held, n_used = real_items(name, lambda x: (measure(x, kind, rk), len(x)))
    out = {"family": name, "kind": kind, "held_out": n_held, "held_out_used": n_used, "real_items": len(real), "ref": ref}
    if not real:
        return out, False
    p = preset(name)
    if kind == "texture":  # the layers it ships (any prototype)
        out["layers"] = sorted({k for q in p.get("protos", [p]) for k in ("ev", "har", "sw") if q.get(k)})
    n_r = int(np.clip(len(real), 8, 32))
    synth = []
    for i in range(n_r):
        n = TEX_S * SR if kind == "texture" else real[i % len(real)][1]
        y = core.render(p, n, SR, np.random.default_rng(1000 + i), crng=np.random.default_rng(2000 + i), channels=1)
        synth.append(np.asarray(y, dtype=float).reshape(len(y), -1)[:, 0])
    out["renders"] = n_r
    mr = [m for m, _ in real]
    ms = [measure(x, kind, rk) for x in synth]
    rows = {}
    for k in mr[0][0]:
        a = np.array([m[0][k] for m in mr])
        b = np.array([m[0][k] for m in ms])
        if not np.isfinite(a).any() or not np.isfinite(b).any():
            continue
        rows[k] = {"real": round(float(np.nanmedian(a)), 2), "lo": round(float(np.nanpercentile(a, 10)), 2),
                   "hi": round(float(np.nanpercentile(a, 90)), 2), "fit": round(float(np.nanmedian(b)), 2)}
    real_db = np.median([m[1] for m in mr], axis=0)
    d = np.median([m[1] for m in ms], axis=0) - real_db
    heard = real_db > -45.0  # bands that carry something in the recordings
    w = int(np.argmax(np.abs(d) * heard))
    out["measures"] = rows
    out["spectrum"] = {"mean_abs_db": round(float(np.abs(d[heard]).mean()), 2), "worst_db": round(float(d[w]), 2),
                       "worst_hz": int(round(THIRDS[w])), "hf_db": round(float(d[heard & (THIRDS >= 5000)].mean()), 2)
                       if (heard & (THIRDS >= 5000)).any() else None,
                       "bands_db": [round(float(v), 2) for v in d], "real_db": [round(float(v), 2) for v in real_db],
                       "heard": [bool(v) for v in heard]}
    if ref:
        X = [refdist.clip_features(x, SR, rk) for x in synth]
        out["_X"] = np.concatenate(X) if X else None
    if embed and ref:
        np.savez(os.path.join(embed, name + ".npz"), *[refdist.clip_for_embedding(x, SR) for x in synth])
    return out, bool(embed and ref)


def flags(r):
    m, out = r.get("measures", {}), []

    def off(k):
        v = m.get(k)
        if not v:
            return 0.0
        return v["fit"] - v["hi"] if v["fit"] > v["hi"] else v["fit"] - v["lo"] if v["fit"] < v["lo"] else 0.0

    tex = r["kind"] == "texture"
    d = off("hiss")
    if d > 1.0:
        out.append(f"noise bed {d:+.1f} dB over real range" if tex else f"tail hiss {d:+.1f} dB over real range")
    elif d < -1.0:
        out.append(f"quiet parts {d:.1f} dB under real range" if tex else f"tail {d:.1f} dB cleaner than real")
    d = off("hiss_hf")
    if d > 1.0:
        out.append(f"bed too bright ({d:+.1f} dB above 5 kHz)")
    d = off("wobble")
    if d > 0.15:
        out.append(f"wobble: 2-20 Hz depth {m['wobble']['fit']} vs {m['wobble']['real']} dB")
    elif d < -0.15:
        out.append(f"too steady: 2-20 Hz depth {m['wobble']['fit']} vs {m['wobble']['real']} dB")
    d = off("crest")
    if d > 1.0:
        out.append(f"peaks {d:+.1f} dB sharper than real")
    elif d < -1.0:
        out.append(f"peaks {d:.1f} dB softer than real")
    d = off("bed_event")
    if d < -1.5:
        out.append(f"events buried: bursts over bed {d:.1f} dB short")
    elif d > 1.5:
        out.append(f"events stick out: bursts over bed {d:+.1f} dB")
    for k, hi, lo in (("tonal_ratio", "more pitched / ringing than real", "less tone than real"),
                      ("pitch_strength", "pitch stronger than real", "pitch weaker than real")):
        d = off(k)
        if d:
            out.append(hi if d > 0 else lo)
    v = m.get("ev_rate")
    if v and v["real"] > 0.5 and v["fit"] < 0.5 * v["lo"]:
        out.append(f"too few events ({v['fit']}/s vs {v['real']}/s)")
    elif v and v["fit"] > 2.0 * max(v["hi"], 0.5):
        out.append(f"too many events / grainy ({v['fit']}/s vs {v['real']}/s)")
    v = m.get("t20")
    if v and off("t20"):
        out.append(f"decay {'longer' if off('t20') > 0 else 'shorter'} than real ({v['fit']:.0f} vs {v['real']:.0f} ms)")
    s = r.get("spectrum")
    if s and abs(s["worst_db"]) > 6.0:
        out.append(f"{'too much' if s['worst_db'] > 0 else 'too little'} at {s['worst_hz']} Hz ({s['worst_db']:+.1f} dB)")
    sc = r.get("refdist")
    if sc:
        if sc.get("fused") is not None and sc["fused"] >= 1.0:
            out.append("fused score at or past 'a different sound'")
        for cn, c in sc["components"].items():
            if c["rel"] is not None and c["rel"] >= 1.0:
                out.append(f"{cn} as far as a different sound")
    if r.get("real_items", 0) < 8:
        out.append(f"only {r.get('real_items', 0)} real items: ranges unreliable")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--no-embed", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fits", default="")
    ap.add_argument("--curated", action="store_true", help="held-out items from the curated lists "
                    "(library.curated) where a sound has one")
    a = ap.parse_args()
    global FITS_DIR, CURATED
    FITS_DIR = a.fits or None
    CURATED = a.curated
    names = [n for n in a.families.split(",") if n] or list(library.FAMILIES)
    tmp = None if a.no_embed else a.out + ".emb"
    if tmp:
        os.makedirs(tmp, exist_ok=True)
    with mp.get_context("fork").Pool(a.jobs) as pool:
        res = pool.map(run_family, [(n, tmp) for n in names], chunksize=1)
    store = refdist.get_store()
    E = {}
    if not a.no_embed:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the models are on the machine; nothing is fetched
        os.environ["OMP_NUM_THREADS"] = str(a.jobs)
        import eval_refdist

        for r, has in res:  # one family at a time: the renders of all of them do not fit in memory together
            f = os.path.join(tmp, r["family"] + ".npz")
            if has:
                with np.load(f) as z:
                    xs = [z[k] for k in z.files]
                E[r["family"]] = {"clap": eval_refdist.clap_embed(xs), "ast": eval_refdist.ast_embed(xs)[0]}
                os.remove(f)
        os.rmdir(tmp)
    rows = []
    for r, clips in res:
        X = r.pop("_X", None)
        if r.get("ref") and X is not None:
            emb = E.get(r["family"])
            sc = store.score(r["ref"], X, n_clips=r["renders"], E=emb)
            r["refdist"] = {k: sc.get(k) for k in ("combined", "components", "embedding", "fused", "fused_real", "reasons", "n_ref_clips")}
        r["flags"] = flags(r)
        rows.append(r)
    with open(a.out, "w") as fh:
        json.dump(rows, fh, indent=1)
    for r in rows:
        print(f"== {r['family']} ({r['kind']}) held-out {r['held_out']} used {r.get('held_out_used')} items {r['real_items']} "
              f"renders {r.get('renders')} ref {r['ref']}" + (f" layers {'+'.join(['noise'] + r['layers'])}" if "layers" in r else ""))
        for k, v in r.get("measures", {}).items():
            print(f"   {k:14s} real {v['real']:8.2f} [{v['lo']:8.2f} .. {v['hi']:8.2f}]  fit {v['fit']:8.2f}")
        if "spectrum" in r:
            s = r["spectrum"]
            print("   spectrum", json.dumps({k: s[k] for k in ("mean_abs_db", "worst_db", "worst_hz", "hf_db")}))
            print("   bands_db", " ".join(f"{int(round(c))}:{v:+.1f}" for c, v, h in zip(THIRDS, s["bands_db"], s["heard"]) if h))
        sc = r.get("refdist")
        if sc:
            emb = sc.get("embedding") or {}
            print("   refdist combined", sc["combined"]["score"], "ceil", sc["combined"]["ceiling"],
                  {k: v["score"] for k, v in sc["components"].items()},
                  "clap", (emb.get("clap") or {}).get("score"), "ast", (emb.get("ast") or {}).get("score"),
                  "fused", sc.get("fused"), "real", sc.get("fused_real"))
        print("   HEARD:", "; ".join(r["flags"]) or "nothing outside the real range")


if __name__ == "__main__":
    main()
