#!/usr/bin/env python3
"""Modal analysis of real impact recordings: fit damped sinusoids per hit.

Analysis only. It reads real recordings (ESC-50, FSD50K CC0/CC-BY clips) on the
compute box and writes *fitted parameters* (frequencies, T60s, gains, contact
numbers) as JSON. No audio ever leaves the box or enters the repo; the
renderer's material table (`src/orb/render/modal_table.json`) is built from
these numbers by the `aggregate` sub-command.

Per clip:

1. Onsets: a 2 ms RMS envelope in dB; an onset is a rise of >= 15 dB within
   10 ms to a peak within 30 dB of the clip's loudest hit and >= 25 dB over the
   clip's noise floor (10th percentile). Hits closer than 120 ms merge.
2. Per hit, the decaying part (from 1.5 ms after the peak to where the
   envelope meets the floor + 6 dB, at most 1.5 s) is fitted with ESPRIT
   (a shift-invariance subspace fit of complex damped exponentials, model
   order 2 x 40) on the first <= 8192 samples. Each pole gives a frequency and
   a T60 (= ln(1000) / damping); amplitudes come from a least-squares fit of
   the Vandermonde basis. Long modes (T60 > 0.25 s) get their T60 refined by
   a straight-line fit to their STFT bin's dB envelope over the whole hit,
   where a short window cannot see the slope.
3. Significant modes: energy (A^2 T60) within 40 dB of the strongest,
   50 Hz < f < 0.45 sr, 3 ms < T60 < 30 s.
4. Contact part: the modal model is extrapolated back to the onset and
   subtracted; the residual's first 30 ms is the contact (knuckle, stick,
   clapper). We keep its energy relative to the modal part (dB), its
   duration (time to fall 20 dB under its own peak) and its spectral
   centroid, plus the hit's 10-90 % rise time.

`aggregate` pools hits per material and fits:

* the decay law T60(f) = a * (f / 1 kHz)^-b (robust, energy weighted) and
  the spread of log T60 around it (damping spread);
* the gain law: mode level vs log2 f (dB / octave);
* mode density: significant modes per octave;
* ratio patterns: the median ratios f_i / f_1 of the first modes, and up to
  `--protos` prototype mode sets (normalised to f_1 = 1, T60 to the decay law,
  gains to the strongest) from CC0 / CC-BY clips only, with the Freesound id
  and uploader of each for attribution;
* contact: median duration, centroid, contact-to-modal ratio.

Usage (on the pod)::

    python scripts/fit_modes.py fit --esc /workspace/ESC-50-master --esc-class door_wood_knock \
        --material wood --out fits/esc_wood.json --jobs 12
    python scripts/fit_modes.py fit --fsd-audio .../FSD50K.eval_audio --fsd-gt .../eval.csv \
        --fsd-info .../eval_clips_info_FSD50K.json --labels Knock,Wood --tags wood,wooden \
        --material wood --out fits/fsd_wood.json --jobs 12
    python scripts/fit_modes.py aggregate fits/*.json --out modal_table.json
"""

from __future__ import annotations

import os

# One BLAS thread per worker: the pool is the parallelism (a 96-core box
# otherwise starts 96 threads per worker).
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json
import multiprocessing as mp
import os
import re
import sys
from pathlib import Path

import numpy as np

SR = 44100
LN1000 = np.log(1000.0)
OPEN_LICENSES = {
    "http://creativecommons.org/publicdomain/zero/1.0/": "CC0-1.0",
    "http://creativecommons.org/licenses/by/3.0/": "CC-BY-3.0",
    "http://creativecommons.org/licenses/by/4.0/": "CC-BY-4.0",
}


# -- io -------------------------------------------------------------------------


def load(path: str) -> np.ndarray:
    import soundfile as sf
    from scipy.signal import resample_poly

    x, sr = sf.read(path, dtype="float64", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        g = np.gcd(int(sr), SR)
        x = resample_poly(x, SR // g, int(sr) // g)
    return x - x.mean()


# -- onsets ---------------------------------------------------------------------


def envelope_db(x: np.ndarray, hop: int) -> np.ndarray:
    k = len(x) // hop
    e = np.sqrt(np.mean(x[: k * hop].reshape(k, hop) ** 2, axis=1) + 1e-20)
    return 20 * np.log10(e)


RISE_DB = 15.0  # an onset rises this much within 10 ms (--rise: lower for bells struck while ringing)
SNR_DB = 25.0  # and stands this far over the clip's 10th-percentile level (--snr)


def onsets(x: np.ndarray) -> tuple[list[int], float]:
    """Sample indices of the hit peaks, and the noise floor (dB)."""
    hop = int(0.002 * SR)
    env = envelope_db(x, hop)
    if env.size < 20:
        return [], -120.0
    floor = float(np.percentile(env, 10))
    top = float(env.max())
    out: list[int] = []
    look = 5  # 10 ms
    i = look
    while i < len(env) - 1:
        lo = env[i - look : i].min()
        if env[i] - lo >= RISE_DB and env[i] >= top - 30.0 and env[i] >= floor + SNR_DB:
            # walk up to the local peak
            j = i
            while j + 1 < len(env) and env[j + 1] >= env[j]:
                j += 1
            if not out or (j * hop - out[-1]) > 0.12 * SR:
                out.append(j * hop)
            i = j + int(0.12 * SR / hop)
        else:
            i += 1
    return out, floor


# -- ESPRIT ---------------------------------------------------------------------


def esprit(y: np.ndarray, order: int) -> np.ndarray:
    """Poles z_k of `order` complex damped exponentials fitting `y`."""
    n = len(y)
    L = min(n // 3, 768)
    from numpy.lib.stride_tricks import sliding_window_view

    H = np.ascontiguousarray(sliding_window_view(y, L + 1))  # (n-L, L+1); a copy so @ uses BLAS
    # the right singular vectors of H are the eigenvectors of H^T H
    # ((L+1) x (L+1)): much cheaper than the SVD of the tall Hankel matrix
    w, U = np.linalg.eigh(H.T @ H)
    V = U[:, np.argsort(w)[::-1][:order]]  # (L+1, order)
    V1, V2 = V[:-1], V[1:]
    Phi = np.linalg.lstsq(V1, V2, rcond=None)[0]
    return np.linalg.eigvals(Phi)


def fit_hit(seg: np.ndarray, floor_db: float, order: int = 80) -> dict | None:
    """Fit one hit. `seg` starts 2 ms before the onset peak."""
    from scipy.signal import stft

    pre = int(0.002 * SR)
    start = pre + int(0.0015 * SR)
    hop = int(0.002 * SR)
    env = envelope_db(seg, hop)
    peak_db = float(env.max())
    above = np.nonzero(env > floor_db + 6.0)[0]
    end = int((above.max() + 1) * hop) if above.size else len(seg)
    end = min(end, len(seg))
    if end - start < int(0.02 * SR):
        return None
    y = seg[start : min(end, start + 8192)]
    scale = float(np.abs(y).max()) or 1.0
    y = y / scale
    try:
        z = esprit(y, order)
    except np.linalg.LinAlgError:
        return None
    z = z[np.abs(z) < 1.0]
    f = np.angle(z) * SR / (2 * np.pi)
    alpha = -np.log(np.abs(z)) * SR
    t60 = LN1000 / np.maximum(alpha, 1e-9)
    # amplitudes over the fitted window (all poles, incl. conjugates)
    nn = np.arange(len(y))
    V = z[None, :] ** nn[:, None]
    amp = np.linalg.lstsq(V, y.astype(complex), rcond=None)[0]
    keep = (f > 50.0) & (f < 0.45 * SR) & (t60 > 0.003) & (t60 < 30.0)
    f, t60, amp = f[keep], t60[keep], amp[keep]
    if f.size == 0:
        return None
    A = 2.0 * np.abs(amp) * scale  # a conjugate pair -> real sinusoid amplitude
    E = A**2 * t60
    sig = E >= E.max() * 1e-4
    f, t60, A, ph, E = f[sig], t60[sig], A[sig], np.angle(amp[sig]), E[sig]
    o = np.argsort(f)
    f, t60, A, ph, E = f[o], t60[o], A[o], ph[o], E[o]

    # refine long decays on the STFT envelope of the whole hit
    nf = 4096
    if np.any(t60 > 0.25) and end - start >= 3 * nf:
        F, T, Z = stft(seg[start:end], fs=SR, nperseg=nf, noverlap=nf - 512, boundary=None, padded=False)
        if Z.shape[1] >= 6:
            M = 20 * np.log10(np.abs(Z) + 1e-12)
            for i in np.nonzero(t60 > 0.25)[0]:
                b = int(round(f[i] / (SR / nf)))
                if b < 1 or b >= M.shape[0] - 1:
                    continue
                track = M[b - 1 : b + 2].max(axis=0)
                k0 = int(np.argmax(track))
                stop = np.nonzero(track[k0:] < max(track[k0] - 50.0, track.min() + 8.0))[0]
                k1 = k0 + (int(stop[0]) if stop.size else len(track) - k0)
                if k1 - k0 >= 5:
                    slope = np.polyfit(T[k0:k1], track[k0:k1], 1)[0]
                    if slope < -1.0:
                        t60[i] = float(np.clip(-60.0 / slope, 0.003, 30.0))
            E = A**2 * t60

    # contact: residual after the modal model, extrapolated back to the onset
    n0 = int(pre * 0.5)  # onset ~ 1 ms before the peak
    m = min(end, start + int(0.06 * SR)) - n0
    tt = (np.arange(m) - (start - n0)) / SR
    model = np.zeros(m)
    for fi, ti, ai, pi in zip(f, t60, A, ph):
        model += ai * np.exp(-LN1000 * tt / ti) * np.cos(2 * np.pi * fi * tt + pi)
    model[: start - n0] *= np.linspace(0.0, 1.0, start - n0) ** 2  # modes build up during contact
    res = seg[n0 : n0 + m] - model
    c = res[: int(0.03 * SR)]
    e_contact = float(np.sum(c**2))
    # energy of A exp(-t/tau) cos(.) is A^2 tau / 4, tau = T60 / ln 1000
    e_modal = float(np.sum(A**2 * t60 / (4 * LN1000)) * SR)
    rh = int(0.0005 * SR)
    renv = envelope_db(res[: int(0.03 * SR)], rh)
    if renv.size:
        kpk = int(np.argmax(renv))
        below = np.nonzero(renv[kpk:] < renv[kpk] - 20.0)[0]
        contact_ms = 1000.0 * ((kpk + (below[0] if below.size else len(renv) - kpk)) * rh) / SR
    else:
        contact_ms = 0.0
    spec = np.abs(np.fft.rfft(c * np.hanning(len(c)))) ** 2
    fr = np.fft.rfftfreq(len(c), 1 / SR)
    centroid = float(np.sum(fr * spec) / max(np.sum(spec), 1e-20))
    # rise 10 -> 90 % of the hit envelope (0.25 ms hops)
    eh = int(0.00025 * SR)
    ee = 10 ** (envelope_db(seg[: pre + int(0.005 * SR)], eh) / 20)
    kp = int(np.argmax(ee))
    r10 = np.nonzero(ee[: kp + 1] >= 0.1 * ee[kp])[0]
    r90 = np.nonzero(ee[: kp + 1] >= 0.9 * ee[kp])[0]
    rise_ms = 1000.0 * (r90[0] - r10[0]) * eh / SR if r10.size and r90.size else 0.0
    # how much of the decaying part the modes explain
    yy = seg[start : min(end, start + 8192)]
    t2 = np.arange(len(yy)) / SR
    rec = np.zeros(len(yy))
    for fi, ti, ai, pi in zip(f, t60, A, ph):
        rec += ai * np.exp(-LN1000 * t2 / ti) * np.cos(2 * np.pi * fi * t2 + pi)
    explained = 1.0 - float(np.sum((yy - rec) ** 2) / max(np.sum(yy**2), 1e-20))
    return {
        "f": [round(float(v), 2) for v in f],
        "t60": [round(float(v), 5) for v in t60],
        "amp": [float(f"{v:.4g}") for v in A],
        "explained": round(explained, 4),
        "contact_db": round(10 * np.log10(max(e_contact, 1e-20) / max(e_modal, 1e-20)), 2),
        "contact_ms": round(contact_ms, 3),
        "contact_centroid": round(centroid, 1),
        "rise_ms": round(rise_ms, 3),
        "snr_db": round(peak_db - floor_db, 1),
        "len_s": round((end - start) / SR, 4),
    }


def fit_clip(job: tuple[str, dict]) -> list[dict]:
    path, meta = job
    try:
        x = load(path)
    except Exception as e:  # noqa: BLE001
        print(f"skip {path}: {e}", file=sys.stderr)
        return []
    peaks, floor = onsets(x)
    hits = []
    for i, pk in enumerate(peaks[:6]):
        a = max(0, pk - int(0.002 * SR))
        b = min(len(x), (peaks[i + 1] - int(0.005 * SR)) if i + 1 < len(peaks) else pk + int(1.5 * SR))
        b = min(b, pk + int(1.5 * SR))
        try:
            h = fit_hit(x[a:b], floor)
        except Exception as e:  # noqa: BLE001
            print(f"fit failed {path}@{pk}: {e}", file=sys.stderr)
            h = None
        if h is not None and h["explained"] > 0.5:
            h.update(meta)
            h["t"] = round(pk / SR, 4)
            hits.append(h)
    return hits


# -- sources ----------------------------------------------------------------------


def esc_jobs(root: str, cls: str) -> list[tuple[str, dict]]:
    jobs = []
    with open(os.path.join(root, "meta", "esc50.csv")) as fh:
        for r in csv.DictReader(fh):
            if r["category"] == cls:
                jobs.append((os.path.join(root, "audio", r["filename"]),
                             {"src": "ESC-50", "clip": r["filename"], "license": "CC-BY-NC-3.0", "class": cls}))
    return jobs


def fsd_jobs(audio: str, gt: str, info: str, labels: list[str], tags: list[str], exclude: list[str],
             limit: int) -> list[tuple[str, dict]]:
    meta = json.load(open(info))
    jobs = []
    with open(gt) as fh:
        for r in csv.DictReader(fh):
            labs = r["labels"].split(",")
            if not any(lb in labs for lb in labels):
                continue
            if any(ex in labs for ex in exclude):
                continue
            m = meta.get(r["fname"])
            if m is None or m["license"] not in OPEN_LICENSES:
                continue
            words = " ".join(m.get("tags", []) + [m.get("title", "")]).lower()
            if tags and not any(re.search(rf"\b{t}\b", words) for t in tags):
                continue
            jobs.append((os.path.join(audio, f"{r['fname']}.wav"), {
                "src": "FSD50K", "clip": f"freesound:{r['fname']}", "license": OPEN_LICENSES[m["license"]],
                "uploader": m.get("uploader", ""), "title": m.get("title", "")[:80], "labels": r["labels"]}))
    return jobs[:limit] if limit else jobs


def cmd_fit(a) -> None:
    if a.esc:
        jobs = esc_jobs(a.esc, a.esc_class)
    else:
        jobs = fsd_jobs(a.fsd_audio, a.fsd_gt, a.fsd_info, a.labels.split(","),
                        [t for t in a.tags.split(",") if t], [e for e in a.exclude.split(",") if e], a.limit)
    print(f"{len(jobs)} clips", file=sys.stderr)
    global RISE_DB
    RISE_DB = a.rise
    global SNR_DB
    SNR_DB = a.snr
    with mp.Pool(a.jobs) as pool:
        res = pool.map(fit_clip, jobs, chunksize=1)
    hits = [h for r in res for h in r]
    for h in hits:
        h["material"] = a.material
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"material": a.material, "n_clips": len(jobs), "hits": hits}, open(a.out, "w"))
    print(f"{a.material}: {len(hits)} hits from {len(jobs)} clips -> {a.out}", file=sys.stderr)


# -- aggregate ----------------------------------------------------------------------


def _wmedian(v: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return float(v[o][np.searchsorted(c, 0.5 * c[-1])])


def summarise(hits: list[dict], n_protos: int) -> dict:
    lf, lt, w, ga = [], [], [], []
    dens, ratios, f1s, fdom = [], [], [], []
    for h in hits:
        f = np.array(h["f"])
        t = np.array(h["t60"])
        A = np.array(h["amp"])
        E = A**2 * t
        s = E >= E.max() * 1e-2  # within 20 dB: the modes you hear
        if s.sum() == 0:
            continue
        lf.extend(np.log10(f[s] / 1000.0))
        lt.extend(np.log10(t[s]))
        w.extend(E[s] / E[s].sum())
        ga.append((np.log2(f[s]), 20 * np.log10(A[s] / A[s].max())))
        s40 = E >= E.max() * 1e-4
        fs = f[s40]
        if fs.size >= 2:
            dens.append(fs.size / max(np.log2(fs.max() / fs.min()), 0.5))
        f1s.append(float(f[s].min()))
        fdom.append(float(f[np.argmax(E)]))
        fr = np.sort(f[s])[:8]
        ratios.append(fr / fr[0])
    lf, lt, w = np.array(lf), np.array(lt), np.array(w)
    # robust weighted line fit: log10 T60 = log10 a - b log10(f/1k)
    X = np.c_[np.ones_like(lf), lf]
    ww = w.copy()
    for _ in range(5):
        beta = np.linalg.lstsq(X * ww[:, None] ** 0.5, lt * ww**0.5, rcond=None)[0]
        r = lt - X @ beta
        s = 1.4826 * np.median(np.abs(r)) + 1e-6
        ww = w / (1.0 + (r / (2 * s)) ** 2)
    spread = float(1.4826 * _wmedian(np.abs(r), w))
    # gain slope dB/oct relative to each hit's strongest mode
    gx = np.concatenate([g[0] - g[0].mean() for g in ga]) if ga else np.zeros(1)
    gy = np.concatenate([g[1] - g[1].mean() for g in ga]) if ga else np.zeros(1)
    gslope = float(np.polyfit(gx, gy, 1)[0]) if gx.size > 2 else 0.0
    rmed = []
    for k in range(1, 8):
        v = [r[k] for r in ratios if len(r) > k]
        if len(v) >= 5:
            rmed.append([round(float(np.percentile(v, q)), 3) for q in (25, 50, 75)])

    def med(key):
        v = np.array([h[key] for h in hits], dtype=float)
        return [round(float(np.percentile(v, q)), 3) for q in (25, 50, 75)]

    # prototypes: open-licence hits with the best fits and enough modes
    cands = [h for h in hits if h["license"] in ("CC0-1.0", "CC-BY-3.0", "CC-BY-4.0")
             and h["explained"] > 0.8 and len(h["f"]) >= 4]
    cands.sort(key=lambda h: -h["explained"])
    protos, seen = [], set()
    a1k = 10 ** beta[0]
    for h in cands:
        if h["clip"] in seen:
            continue
        f = np.array(h["f"])
        t = np.array(h["t60"])
        A = np.array(h["amp"])
        E = A**2 * t
        s = E >= E.max() * 1e-3
        f, t, A = f[s], t[s], A[s]
        if f.size < 4:  # a prototype is a mode *pattern*: 4 audible modes at least
            continue
        o = np.argsort(-(A**2 * t))[:16]
        o = o[np.argsort(f[o])]
        f, t, A = f[o], t[o], A[o]
        law = a1k * (f / 1000.0) ** beta[1]
        protos.append({
            "f1": round(float(f[0]), 1),
            "ratio": [round(float(v / f[0]), 4) for v in f],
            "t60_rel": [round(float(v), 3) for v in t / law],  # T60 / decay law at that f
            "gain": [round(float(v), 4) for v in A / A.max()],
            "contact_ms": h["contact_ms"], "contact_db": h["contact_db"],
            "clip": h["clip"], "license": h["license"], "uploader": h.get("uploader", ""),
        })
        seen.add(h["clip"])
        if len(protos) >= n_protos:
            break
    return {
        "n_hits": len(hits),
        "n_clips": len({h["clip"] for h in hits}),
        "sources": sorted({f"{h['src']} ({h['license']})" for h in hits}),
        "decay_law": {"t60_at_1k": round(float(a1k), 4), "exponent": round(float(-beta[1]), 3),
                      "log10_spread": round(spread, 3),
                      "doc": "T60(f) = t60_at_1k * (f/1000) ** -exponent; spread = robust std of log10 T60"},
        "gain_db_per_oct": round(gslope, 2),
        "modes_per_oct": [round(float(np.percentile(dens, q)), 2) for q in (25, 50, 75)] if dens else None,
        "f1_hz": [round(float(np.percentile(f1s, q)), 1) for q in (10, 50, 90)],
        "f_dominant_hz": [round(float(np.percentile(fdom, q)), 1) for q in (10, 50, 90)],
        "ratios_iqr": rmed,
        "contact_ms": med("contact_ms"),
        "contact_db": med("contact_db"),
        "contact_centroid": med("contact_centroid"),
        "rise_ms": med("rise_ms"),
        "explained": med("explained"),
        "protos": protos,
    }


def cmd_aggregate(a) -> None:
    rename = dict(kv.split("=") for kv in a.map.split(",") if kv)
    by: dict[str, list[dict]] = {}
    for p in a.fits:
        d = json.load(open(p))
        m = rename.get(d["material"], d["material"])
        by.setdefault(m, []).extend(d["hits"])
    out = {m: summarise(h, a.protos) for m, h in sorted(by.items()) if len(h) >= 5}
    json.dump(out, open(a.out, "w"), indent=1)
    if a.py:
        write_py(out, a.py, a.materials.split(",") if a.materials else None)
    for m, s in out.items():
        dl = s["decay_law"]
        print(f"{m:10s} hits={s['n_hits']:4d} clips={s['n_clips']:3d} T60@1k={dl['t60_at_1k']:.3f}s "
              f"b={dl['exponent']:.2f} spread={dl['log10_spread']:.2f} gain={s['gain_db_per_oct']:+.1f}dB/oct "
              f"modes/oct={s['modes_per_oct']} f1={s['f1_hz']} contact={s['contact_ms']}ms "
              f"{s['contact_db']}dB protos={len(s['protos'])}")


def write_py(table: dict, path: str, keep: list[str] | None) -> None:
    """Write the renderer's material table: numbers only, with provenance."""
    keys = ("n_hits", "n_clips", "sources", "decay_law", "gain_db_per_oct", "modes_per_oct", "f1_hz",
            "f_dominant_hz", "ratios_iqr", "contact_ms", "contact_db", "contact_centroid", "rise_ms")
    fits, prov = {}, []
    for m, s in table.items():
        if keep and m not in keep:
            continue
        d = {k: s[k] for k in keys}
        d["decay_law"] = {k: v for k, v in s["decay_law"].items() if k != "doc"}
        d["protos"] = [{k: p[k] for k in ("ratio", "t60_rel", "gain")} for p in s["protos"]]
        fits[m] = d
        prov += [f"{m}: {p['clip']} by {p['uploader']} ({p['license']})" for p in s["protos"]]
    body = json.dumps(fits, indent=1)
    with open(path, "w") as fh:
        fh.write('"""Fitted modal parameters per material. GENERATED by\n'
                 '`scripts/fit_modes.py aggregate --py`; do not edit by hand.\n\n'
                 'Numbers only (no audio): damped-sinusoid fits (ESPRIT) of isolated hits in\n'
                 'open recordings. Statistics (decay law, densities, contact) pool all the\n'
                 'hits listed in `sources`; ESC-50 clips (CC BY-NC) were analysed, their\n'
                 'audio is not redistributed. Prototype mode sets come only from CC0 /\n'
                 'CC-BY Freesound clips (via FSD50K), credited in PROVENANCE.\n"""\n\n')
        fh.write("# fmt: off\n")
        fh.write("FITS = " + body.replace("null", "None").replace("true", "True").replace("false", "False") + "\n\n")
        fh.write("PROVENANCE = (\n" + "".join(f"    {json.dumps(x)},\n" for x in prov) + ")\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--esc")
    f.add_argument("--esc-class")
    f.add_argument("--fsd-audio")
    f.add_argument("--fsd-gt")
    f.add_argument("--fsd-info")
    f.add_argument("--labels", default="")
    f.add_argument("--tags", default="")
    f.add_argument("--exclude", default="")
    f.add_argument("--limit", type=int, default=0)
    f.add_argument("--material", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--jobs", type=int, default=12)
    f.add_argument("--rise", type=float, default=15.0, help="onset rise in dB within 10 ms")
    f.add_argument("--snr", type=float, default=25.0, help="onset level over the clip floor, dB")
    g = sub.add_parser("aggregate")
    g.add_argument("fits", nargs="+")
    g.add_argument("--out", required=True)
    g.add_argument("--protos", type=int, default=12)
    g.add_argument("--py", default="", help="also write the renderer's Python table here")
    g.add_argument("--materials", default="", help="materials to keep in --py (default all)")
    g.add_argument("--map", default="", help="pool fit files under another material: a=b,c=d")
    a = ap.parse_args()
    {"fit": cmd_fit, "aggregate": cmd_aggregate}[a.cmd](a)


if __name__ == "__main__":
    main()
