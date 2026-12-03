#!/usr/bin/env python3
"""Load the game demo in real browser engines (Playwright) and check what it plays.

The demo (examples/game-demo/) is served over HTTP from this tree, with the pack
directory mapped to ``--pack``. examples/game-demo/browser-check/harness.js is
installed as an init script: it records the page's audio on the audio thread
(an AudioWorklet on everything that reaches the destination, on each bus, and on
each one-shot voice after its gain) and logs every play, ambience and bus call.

Two kinds of run per engine:

* ``demo`` (real time): load index.html, click Start (a real, trusted click: the
  user gesture), walk the level with the keyboard (all four surfaces, the door,
  the six coins, brook -> hearth -> brook), stand in the brook for ``--soak``
  seconds (at least 5 loops), move the ambience slider, and stop. Variants:
  ``ogg`` (the pack as exported) and ``wav`` (every .ogg answered with bytes no
  decoder accepts, so the runtime must fall back to the WAV).
* ``offline``: OrbAudio on an OfflineAudioContext in the same page (the same
  engine's decoder, resampler, loop and gain code, sample-exact and free of
  real-time jitter), at 44.1 and 48 kHz, ogg and wav: the beds over 5 loops and
  the zone crossfades, every take of every one-shot, and the bus volumes.

Checks (tolerances are the module constants below):

* every triggered one-shot sounds and matches its pack file: the recorded voice
  against the WAV resampled by the voice's playback rate and scaled by its gain
  (level within LEVEL_DB, octave-band shape within BAND_DB, normalised
  correlation >= CORR_MIN), and the take the audio matches best is the take the
  runtime says it played;
* no immediate repeat of a take;
* loop joins (every join, >= 5 per bed): dip, clicks and band as in
  scripts/eval_pack.py (same functions, same targets);
* the zone crossfade: the bus level against an equal-power sum of the two beds'
  own levels at the same moments (so the beds' own movement cancels): dip and
  bump within XF_DB;
* bus volumes: level ratio against the set volume within BUS_DB (offline) and
  BUS_RT_DB (real time, fitted gain of the bed);
* no clipping (sample peak < 0 dBFS), no NaN, no console errors, no page errors,
  no failed or >= 400 requests; and the time from navigation to first sound.

    PYTHONPATH=src python scripts/check_game_browser.py --pack PACK_DIR --out OUT_DIR \\
        [--browsers chromium,firefox,webkit] [--modes demo,offline] [--soak 84]

Needs ``pip install playwright`` and ``python -m playwright install chromium``
(and firefox / webkit). Exit status 0 when every check passes.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import math
import os
import sys
import threading
import time
import urllib.parse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "examples" / "game-demo" / "browser-check" / "harness.js"
DEMO_PATH = "/examples/game-demo/"
PACK_PREFIX = DEMO_PATH + "pack/"
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

LEVEL_DB = 0.5     # one-shot level against its file (after the voice's gain)
BAND_DB = 1.0      # one-shot octave-band shape (125 Hz - 8 kHz, mean removed)
CORR_MIN = 0.98    # one-shot normalised correlation with its file
XF_DB = 0.5        # crossfade dip / bump against an equal-power sum of the beds
BUS_DB = 0.05      # offline bus volume against the set value
BUS_RT_DB = 0.5    # real-time bus volume (bed gain fitted over 2.5 s windows)
IDEAL_LEVEL_DB = 1.0   # the same voice against an ideal (band-limited) resampler: level
IDEAL_BAND_DB = 1.5    # ... and octave-band shape (the engine's own resampler is what it is)
FILE_SR = 48000

# the level, as in examples/game-demo/test/demo.test.cjs: [x, y] or [x, y, push seconds]
ROUTE = [
    [12.5, 2.5], [13.5, 2.5],
    [12.5, 7.5], [9.5, 7.5],
    [7.5, 7.5], [5.5, 9.5],
    [3.5, 6.5], [3.5, 2.5],
    [3.5, 7.5], [12.5, 7.5],
    [17.5, 7.5],
    [18.5, 5.5], [20.5, 8.5],
    [21.5, 7.5], [23, 7.5, 1.5],
    [14.5, 7.5], [12.5, 9.5],
]


# -- server --------------------------------------------------------------------


class Server:
    """Serves the tree (runtime/, examples/) with the pack mapped in, and takes recordings on POST /__tap."""

    def __init__(self, pack_dir: Path, out_dir: Path):
        self.pack, self.out = Path(pack_dir).resolve(), Path(out_dir)
        self.log: list[tuple[str, str, int]] = []
        srv = self

        class H(http.server.SimpleHTTPRequestHandler):
            def __init__(s, *a, **k):
                super().__init__(*a, directory=str(ROOT), **k)

            def log_message(s, *a):
                pass

            def log_request(s, code="-", size="-"):
                srv.log.append((s.command, s.path, int(code) if str(code).isdigit() else 0))

            def end_headers(s):
                s.send_header("Cache-Control", "no-store")
                super().end_headers()

            def translate_path(s, path):
                p = urllib.parse.unquote(urllib.parse.urlsplit(path).path)
                if p.startswith(PACK_PREFIX):
                    return str(srv.pack / p[len(PACK_PREFIX):])
                if not (p.startswith("/runtime/") or p.startswith("/examples/")):
                    return str(ROOT / "__not_served__")
                return super().translate_path(path)

            def do_POST(s):
                u = urllib.parse.urlsplit(s.path)
                if u.path != "/__tap":
                    s.send_error(404)
                    return
                q = dict(urllib.parse.parse_qsl(u.query))
                body = s.rfile.read(int(s.headers["Content-Length"]))
                n = int(q["n"])
                a = np.frombuffer(body, dtype=np.float32).reshape(2, n).T.copy()
                d = srv.out / q["run"]
                d.mkdir(parents=True, exist_ok=True)
                np.save(d / f"{q['id']}.npy", a)
                meta = json.loads(q.get("meta") or "{}")
                meta.update(frame=int(q["frame"]), sr=int(float(q["sr"])), n=n)
                (d / f"{q['id']}.json").write_text(json.dumps(meta))
                s.send_response(200)
                s.end_headers()

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


# -- signal helpers --------------------------------------------------------------


def mono(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=1) if x.ndim > 1 else x


def resample(x: np.ndarray, n_out: int) -> np.ndarray:
    from scipy.signal import resample as _rs

    pad = int(0.05 * len(x)) + 256
    xp = np.concatenate([np.zeros((pad, x.shape[1])), x, np.zeros((pad, x.shape[1]))])
    m = int(round(len(xp) * n_out / len(x)))
    y = _rs(xp, m, axis=0)
    p2 = int(round(pad * n_out / len(x)))
    return y[p2 : p2 + n_out]


def resample_loop(x: np.ndarray, n_out: int) -> np.ndarray:
    """Circular resample (the loop is periodic, so the FFT method is exact)."""
    from scipy.signal import resample as _rs

    return x if n_out == len(x) else _rs(x, n_out, axis=0)


def xcorr_lag(c: np.ndarray, e: np.ndarray, maxlag: int) -> tuple[int, float]:
    """Lag of e inside c (c[lag + k] ~ e[k]), |lag| <= maxlag, and the normalised peak."""
    a, b = mono(c), mono(e)
    n = len(a) + len(b) + 2 * maxlag
    m = 1 << int(math.ceil(math.log2(n)))
    r = np.fft.irfft(np.fft.rfft(a, m) * np.conj(np.fft.rfft(b, m)), m)
    lags = np.concatenate([np.arange(0, maxlag + 1), np.arange(-maxlag, 0)])
    vals = np.concatenate([r[: maxlag + 1], r[-maxlag:]])
    k = int(np.argmax(np.abs(vals)))
    lag = int(lags[k])
    seg = a[max(0, lag) : max(0, lag) + len(b)]
    bb = b[max(0, -lag) : max(0, -lag) + len(seg)]
    seg = seg[: len(bb)]
    den = math.sqrt(float(np.sum(seg**2)) * float(np.sum(bb**2))) + 1e-30
    return lag, float(np.dot(seg, bb) / den)


OCT = (125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0)


def bands_db(x: np.ndarray, sr: int) -> np.ndarray:
    m = mono(x)
    P = np.abs(np.fft.rfft(m * np.hanning(len(m)))) ** 2
    f = np.fft.rfftfreq(len(m), 1.0 / sr)
    return np.array([10 * math.log10(float(P[(f >= c / math.sqrt(2)) & (f < c * math.sqrt(2))].sum()) + 1e-30) for c in OCT])


def resample_linear(x: np.ndarray, step: float) -> np.ndarray:
    """What Chromium's AudioBufferSourceNode does at playbackRate != 1: linear interpolation, `step` input
    samples per output sample."""
    n = int(math.floor((len(x) - 1) / step)) + 1
    pos = np.arange(n) * step
    i = pos.astype(np.int64)
    f = (pos - i)[:, None]
    return x[i] * (1 - f) + x[np.minimum(i + 1, len(x) - 1)] * f


def frac_delay(x: np.ndarray, d: float) -> np.ndarray:
    """x delayed by d samples (band-limited, d may be a fraction)."""
    n = len(x) + 64
    f = np.fft.rfftfreq(n)
    return np.fft.irfft(np.fft.rfft(x, n, axis=0) * np.exp(-2j * np.pi * f * d)[:, None], n, axis=0)[: len(x)]


def expected_voice(wav: np.ndarray, rate: float, gain: float, sr: int, model: str = "ideal", delay: float = 0.0) -> np.ndarray:
    """The pack file as the voice should sound: resampled by its playback rate (and file -> context rate) with an
    ideal (band-limited) resampler, or with linear interpolation, and scaled by the voice gain."""
    if model == "linear" and sr == FILE_SR:
        return resample_linear(wav, rate) * gain
    if model == "linear":
        # decodeAudioData resamples the file to the context rate first; its resampler has a fractional latency
        # (`delay`, context samples) that a bright click shows as lost correlation, not as level or band change
        return resample_linear(frac_delay(resample(wav, int(round(len(wav) * sr / FILE_SR))), delay), rate) * gain
    n_out = int(round(len(wav) * sr / (FILE_SR * rate)))
    return resample(wav, n_out) * gain


def match_best(c: np.ndarray, wav: np.ndarray, rate: float, gain: float, sr: int, maxlag: int) -> dict:
    """match_voice against both resampler models; the engine's own one is the better match (exact); the ideal
    one says how far the engine's resampling moves the sound from the file."""
    ideal = match_voice(c, expected_voice(wav, rate, gain, sr, "ideal"), sr, maxlag)
    if abs(rate - 1.0) < 1e-9 and sr == FILE_SR:
        ideal["model"] = "exact"
        ideal["vs_ideal"] = {k: ideal[k] for k in ("corr", "level_db", "band_db")}
        return ideal
    lin = match_voice(c, expected_voice(wav, rate, gain, sr, "linear"), sr, maxlag)
    best = lin if lin["corr"] >= ideal["corr"] else ideal
    best["model"] = "linear" if best is lin else "ideal"
    if not best["ok"] or best["corr"] < 0.999:
        # fit the resampler's fractional latency (a constant of the browser's resampler, not of the playback).
        # Chromium: linear playbackRate after a decoder with ~+0.3 sample delay. Firefox: a band-limited
        # (speex-like) resampler for decode and playbackRate, so its match is the ideal model plus a fractional
        # delay (probe11, ui_click take 3 at 44.1k: linear+delay level 0.59 dB / band 0.78 / corr 0.995 (the
        # one FAIL of run 2); ideal+delay level -0.12 dB / band 0.03 / corr 0.997). Both models are searched,
        # the best corr wins; the limits are unchanged.
        for model in ("linear", "ideal"):
            for d in np.arange(-0.75, 0.80, 0.05):
                e = expected_voice(wav, rate, gain, sr, "linear", float(d)) if model == "linear" \
                    else frac_delay(expected_voice(wav, rate, gain, sr, "ideal"), float(d))
                m = match_voice(c, e, sr, maxlag)
                if m["corr"] > best["corr"]:
                    best = m
                    best["model"] = f"{model}, resampler delay {d:+.2f}"
    best["vs_ideal"] = {k: ideal[k] for k in ("corr", "level_db", "band_db")}
    return best


def heard_take(c: np.ndarray, pf, files: list, rate: float, sr: int, maxlag: int, codec: str = "wav") -> int:
    """The take the recorded audio matches best (normalised correlation, engine resampler model)."""
    model = "ideal" if abs(rate - 1) < 1e-9 else "linear"
    return max(range(len(files)), key=lambda k: xcorr_lag(c, expected_voice(pf.ref(files[k]["wav"], codec), rate, 1.0, sr, model), maxlag)[1])


def match_voice(c: np.ndarray, e: np.ndarray, sr: int, maxlag: int) -> dict:
    lag, corr = xcorr_lag(c, e, maxlag)
    lo = max(0, lag)
    seg = c[lo : lo + len(e)]
    ee = e[max(0, -lag) : max(0, -lag) + len(seg)]
    seg = seg[: len(ee)]
    # level and shape where the file has its energy (the tail below -60 dB is dither)
    level = 10 * math.log10((float(np.sum(seg**2)) + 1e-30) / (float(np.sum(ee**2)) + 1e-30))
    bc, be = bands_db(seg, sr), bands_db(ee, sr)
    use = be > be.max() - 50.0
    d = (bc - be)[use]
    shape = float(np.max(np.abs(d - d.mean()))) if d.size else 0.0
    peak = float(np.max(np.abs(c))) if c.size else 0.0
    return {"lag": lag, "corr": corr, "level_db": level, "band_db": shape, "peak": peak,
            "ok": bool(corr >= CORR_MIN and abs(level) <= LEVEL_DB and shape <= BAND_DB)}


class PackFiles:
    def __init__(self, pack_dir: Path):
        from orb.io import read_wav

        self.dir = Path(pack_dir)
        self.man = json.loads((self.dir / "manifest.json").read_text())
        self._read = read_wav
        self._cache: dict[str, np.ndarray] = {}
        self._loops: dict[tuple[str, int], np.ndarray] = {}

    def wav(self, name: str) -> np.ndarray:
        if name not in self._cache:
            self._cache[name] = np.asarray(self._read(self.dir / name)[0], dtype=np.float64)
        return self._cache[name]

    def ref(self, name: str, codec: str = "wav") -> np.ndarray:
        """The file the browser was given: the wav, or the ogg next to it decoded by libsndfile (Vorbis is lossy:
        the ogg path is checked against the ogg, so codec loss is not counted as a playback error)."""
        if codec != "ogg":
            return self.wav(name)
        k = name + "#ogg"
        if k not in self._cache:
            import soundfile

            x, fsr = soundfile.read(str(self.dir / (name[: -len(".wav")] + ".ogg")), dtype="float64", always_2d=True)
            assert fsr == FILE_SR, fsr
            self._cache[k] = x
        return self._cache[k]

    def loop(self, sid: str, sr: int) -> np.ndarray:
        k = (sid, sr)
        if k not in self._loops:
            f = self.man["sounds"][sid]["files"][0]
            x = self.wav(f["wav"])[f["loop_start"] : f["loop_end"]]
            self._loops[k] = resample_loop(x, int(round(len(x) * sr / FILE_SR)))
        return self._loops[k]


def loop_phase(seg: np.ndarray, A: np.ndarray) -> tuple[int, float]:
    """Index into loop A of seg[0], by circular cross-correlation, and the normalised peak."""
    N = len(A)
    s = mono(seg)[:N]
    a = mono(A)
    r = np.fft.irfft(np.fft.rfft(a) * np.conj(np.fft.rfft(s, N)), N)
    k = int(np.argmax(r))
    tiled = np.take(a, np.arange(k, k + len(s)) % N)
    den = math.sqrt(float(np.sum(s**2)) * float(np.sum(tiled**2))) + 1e-30
    return k, float(np.dot(s, tiled) / den)


def tiled(A: np.ndarray, phase: int, n: int) -> np.ndarray:
    return np.take(A, (np.arange(n) + phase) % len(A), axis=0)


def win_power(x: np.ndarray, sr: int, centers: np.ndarray, w: float) -> np.ndarray:
    import eval_pack as ep

    ep.SR = sr
    b = ep._band_mono(x, 200.0, 10000.0)
    ep.SR = FILE_SR
    h = int(w * sr / 2)
    cs = np.concatenate([[0.0], np.cumsum(b**2)])
    out = []
    for c in centers:
        i = int(round(c * sr))
        lo, hi = max(0, i - h), min(len(b), i + h)
        out.append((cs[hi] - cs[lo]) / max(1, hi - lo) + 1e-30)
    return np.array(out)


def join_metrics(y: np.ndarray, sr: int, joins: list[int], interior: list[int]) -> dict:
    """eval_pack's dip / clicks / band at each join of a recorded loop, and the same at interior points."""
    import eval_pack as ep

    ep.SR = sr
    try:
        b = ep._band_mono(y, 200.0, 10000.0)
        js = [ep.point_metrics(y, b, j) for j in joins]
        ctl = [ep.point_metrics(y, b, j) for j in interior]
    finally:
        ep.SR = FILE_SR
    worst = {k: max((abs(r[k]) for r in js), default=0.0) for k in ("dip", "band")}
    worst["clicks"] = max((r["clicks"] for r in js), default=0)
    ok = all(abs(r["dip"]) < ep.DIP_MAX_DB and r["clicks"] <= ep.CLICKS_MAX and r["band"] < ep.BAND_MAX_DB for r in js)
    return {"joins": len(js), "dip": worst["dip"], "clicks": worst["clicks"], "band": worst["band"],
            "ctl_dip": float(np.percentile([abs(r["dip"]) for r in ctl], 90)) if ctl else None,
            "ctl_band": float(np.percentile([abs(r["band"]) for r in ctl], 90)) if ctl else None,
            "each": js, "ok": bool(ok and len(js) > 0)}


def xfade_metrics(y: np.ndarray, sr: int, t0: float, fade: float, parts: list[tuple[np.ndarray, int, float, float]]) -> dict:
    """Crossfade at t0 over `fade` s. parts: (loop at sr, phase at y[0], t_from, t_to) for the outgoing and the
    incoming bed. The gate compares the windowed band power with that of the exact equal-power render
    (cos out, sin in, sample by sample, the same two beds at the same phases), so the cross term of the two beds
    inside a 0.2 s window is in the reference; `powersum_*` is the same against the sum of the beds' own powers
    (what a listener hears on average; it carries about +-0.4 dB of window noise from that cross term)."""
    w, hop, q = 0.2, 0.025, math.pi / 2
    cs = np.arange(t0 - 1.0, t0 + fade + 1.0, hop)
    L = win_power(y, sr, cs, w)
    n = len(y)
    a, b = tiled(parts[0][0], parts[0][1], n), tiled(parts[1][0], parts[1][1], n)
    pa, pb = win_power(a, sr, cs, w), win_power(b, sr, cs, w)
    x = np.clip((cs - t0) / fade, 0.0, 1.0)
    xs = np.clip((np.arange(n) / sr - t0) / fade, 0.0, 1.0)[:, None]
    exact = win_power(np.cos(xs * q) * a + np.sin(xs * q) * b, sr, cs, w)
    alone = (cs < t0 - 0.15) | (cs > t0 + fade + 0.15)
    inside = (cs >= t0 - 0.1) & (cs <= t0 + fade + 0.1)

    def dev(ref):
        D = 10 * np.log10(L / ref)
        D = D - float(np.median(D[alone]))  # a constant gain offset (bus volume), where one bed plays alone
        return max(0.0, float(-D[inside].min())), max(0.0, float(D[inside].max()))

    dip, bump = dev(exact)
    ideal = (1 - x) * pa + x * pb
    pdip, pbump = dev(ideal)
    # the same with a linear (equal-gain) law, for reference
    lin = 10 * np.log10(((1 - x) ** 2 * pa + x**2 * pb) / ideal)
    return {"dip": dip, "bump": bump, "powersum_dip": pdip, "powersum_bump": pbump, "linear_law_dip": float(-lin.min()),
            "ok": bool(dip <= XF_DB and bump <= XF_DB)}


def turn_metrics(y: np.ndarray, sr: int, tZ: float, tQ: float, fade: float, A: np.ndarray, pa0: int, B: np.ndarray, pb0: int) -> dict:
    """Brook (A) -> hearth (B) at tZ, back to the brook at tQ, inside that fade. The ideal: the brook voice fades
    back in from the angle it is at (sin), the hearth fades out from its angle (cos), both sweeping to pi/2
    (the runtime's law); power = gA^2 PA + gB^2 PB."""
    w, hop, q = 0.2, 0.025, math.pi / 2
    cs = np.arange(tZ - 1.0, tQ + fade + 1.0, hop)
    n = len(y)
    L = win_power(y, sr, cs, w)
    pa, pb = win_power(tiled(A, pa0, n), sr, cs, w), win_power(tiled(B, pb0, n), sr, cs, w)
    xz, xq = np.clip((cs - tZ) / fade, 0, 1), np.clip((cs - tQ) / fade, 0, 1)
    a0, b0 = math.cos((tQ - tZ) / fade * q), math.sin((tQ - tZ) / fade * q)
    fa, fb = math.asin(a0), math.acos(b0)
    gA = np.where(cs < tQ, np.cos(xz * q), np.sin(fa + (q - fa) * xq))
    gB = np.where(cs < tQ, np.sin(xz * q), np.cos(fb + (q - fb) * xq))
    ideal = gA**2 * pa + gB**2 * pb
    D = 10 * np.log10(L / ideal)
    alone = (cs < tZ - 0.15) | (cs > tQ + fade + 0.15)
    D = D - float(np.median(D[alone]))
    inside = (cs >= tZ - 0.1) & (cs <= tQ + fade + 0.1)
    dip, bump = float(-D[inside].min()), float(D[inside].max())
    # a second brook voice from 0 while the first keeps fading (the old runtime), for reference
    g1 = np.cos(xz * q)
    old = (g1**2 + np.sin(xq * q) ** 2) * pa + gB**2 * pb
    return {"dip": max(0.0, dip), "bump": max(0.0, bump), "new_voice_dip": float(-(10 * np.log10(old / ideal))[inside].min()),
            "ok": bool(dip <= XF_DB and bump <= XF_DB)}


# -- runs --------------------------------------------------------------------------


def launch(pw, name: str, home: Path | None):
    kw = {}
    if name == "chromium":
        kw["args"] = ["--autoplay-policy=user-gesture-required"]
    env = dict(os.environ)
    return getattr(pw, name).launch(env=env, **kw)


def new_page(browser, srv: Server, variant: str, events: dict):
    ctx = browser.new_context(viewport={"width": 1280, "height": 760}, device_scale_factor=1.5)
    page = ctx.new_page()
    page.add_init_script(path=str(HARNESS))
    events.update(console=[], pageerror=[], failed=[], bad=[], requests=[])
    # every request the page makes (a routed .ogg never reaches the server log, so the codec check counts these)
    page.on("request", lambda r: events["requests"].append(r.url))
    page.on("console", lambda m: events["console"].append({"type": m.type, "text": m.text}))
    page.on("pageerror", lambda e: events["pageerror"].append(str(e)))
    page.on("requestfailed", lambda r: events["failed"].append({"url": r.url, "why": r.failure}))
    page.on("response", lambda r: r.status >= 400 and events["bad"].append({"url": r.url, "status": r.status}))
    if variant == "wav":
        # a browser that cannot decode Vorbis: every .ogg comes back as bytes no decoder accepts
        page.route("**/*.ogg", lambda route: route.fulfill(status=200, content_type="audio/ogg", body=b"OggS" + b"\x00" * 60))
    return ctx, page


def drive(page, route, tol=0.12, limit=30.0):
    held: set[str] = set()

    def keys(want):
        for k in held - want:
            page.keyboard.up(k)
        for k in want - held:
            page.keyboard.down(k)
        held.clear()
        held.update(want)

    for wp in route:
        x, y = wp[0], wp[1]
        push = wp[2] if len(wp) > 2 else None
        t0 = time.time()
        while True:
            sx, sy = page.evaluate("[__orbTap.game.state.x, __orbTap.game.state.y]")
            dx, dy = x - sx, y - sy
            el = time.time() - t0
            if push is None and abs(dx) < tol and abs(dy) < tol:
                break
            if push is not None and el > push:
                break
            if el > limit:
                keys(set())
                raise RuntimeError(f"stuck going to {x},{y} at {sx:.2f},{sy:.2f}")
            want = set()
            if dx > tol / 2:
                want.add("ArrowRight")
            elif dx < -tol / 2:
                want.add("ArrowLeft")
            if dy > tol / 2:
                want.add("ArrowDown")
            elif dy < -tol / 2:
                want.add("ArrowUp")
            keys(want)
            time.sleep(0.008)
    keys(set())


def run_demo(pw, name: str, srv: Server, variant: str, soak: float, out: Path) -> dict:
    run = f"{name}_demo_{variant}"
    events: dict = {}
    browser = launch(pw, name, None)
    res: dict = {"run": run, "browser": name, "version": browser.version, "variant": variant}
    try:
        ctx, page = new_page(browser, srv, variant, events)
        t_nav = time.time()
        page.goto(srv.url + DEMO_PATH + "index.html", wait_until="load")
        res["load_event_s"] = round(time.time() - t_nav, 3)
        page.click("#go")
        try:
            page.wait_for_selector("#start", state="detached", timeout=60000)
            page.wait_for_function("window.__orbTap.game !== null", timeout=10000)
            res["started"] = True
        except Exception as e:  # noqa: BLE001
            res["started"] = False
            res["start_error"] = str(e).splitlines()[0]
            res["button"] = page.evaluate("document.getElementById('go') && document.getElementById('go').textContent")
            res["err_text"] = page.evaluate("document.getElementById('err').textContent")
        st = page.evaluate("""() => { const T = window.__orbTap; return { ctxState: T.ctx ? T.ctx.state : null,
            ctxRate: T.ctxRate, ctxCreated: T.ctxCreated, loadStart: T.loadStart, loadEnd: T.loadEnd, errors: T.errors }; }""")
        res.update(st)
        if res["started"]:
            t_walk = time.time()
            drive(page, ROUTE)
            res["walk_s"] = round(time.time() - t_walk, 1)
            page.wait_for_timeout(int(soak * 1000))
            # the ambience slider: 0.7 -> 0.2 -> 0.7 (input events as a drag gives; change plays ui_click)
            for v in ("0.2", "0.7"):
                page.evaluate("""(v) => { const el = document.getElementById('v-ambience'); el.value = v;
                    el.dispatchEvent(new Event('input')); el.dispatchEvent(new Event('change')); }""", v)
                page.wait_for_timeout(4000)
            res["game"] = page.evaluate("""() => { const s = window.__orbTap.game.state; return { taken: s.taken,
                doorOpen: s.doorOpen, zone: s.zone, message: s.message }; }""")
        page.evaluate("window.__orbTap.flushAll()")
        page.wait_for_timeout(600)
        res["ctxStateEnd"] = page.evaluate("window.__orbTap.ctx ? window.__orbTap.ctx.state : null")
        res["firstSound"] = page.evaluate("window.__orbTap.firstSound")
        res["voices"] = page.evaluate("window.__orbTap.voices")
        res["calls"] = page.evaluate("window.__orbTap.calls")
        res["streams"] = page.evaluate("window.__orbTap.summary()")
        res["uploaded"] = page.evaluate("(r) => window.__orbTap.uploadAll(r)", run)
        res["errText"] = page.evaluate("document.getElementById('err').textContent")
        ctx.close()
    finally:
        browser.close()
    res["events"] = events
    return res


def run_offline(pw, name: str, srv: Server, out: Path, rates=(44100, 48000), codecs=("ogg", "wav")) -> dict:
    events: dict = {}
    browser = launch(pw, name, None)
    res: dict = {"browser": name, "version": browser.version, "renders": []}
    try:
        ctx, page = new_page(browser, srv, "ogg", events)
        page.goto(srv.url + DEMO_PATH + "index.html", wait_until="load")
        pack = srv.url + PACK_PREFIX + "manifest.json"
        for sr in rates:
            for codec in codecs:
                tag = f"{name}_off_{sr}_{codec}"
                a = page.evaluate("([r, u, sr, c]) => window.__orbTap.offlineAmbience(r, u, sr, c)", [tag, pack, sr, codec])
                t = page.evaluate("([r, u, sr, c]) => window.__orbTap.offlineTakes(r, u, sr, c)", [tag, pack, sr, codec])
                b = page.evaluate("([r, u, sr, c]) => window.__orbTap.offlineBus(r, u, sr, c)", [tag, pack, sr, codec])
                res["renders"].append({"run": tag, "sr": sr, "codec": codec, "ambience": a, "takes": t, "bus": b})
        ctx.close()
    finally:
        browser.close()
    res["events"] = events
    return res


# -- analysis --------------------------------------------------------------------


def load_rec(out: Path, run: str, sid: str):
    d = out / run
    p = d / f"{sid}.npy"
    if not p.exists():
        return None, None
    return np.load(p).astype(np.float64), json.loads((d / f"{sid}.json").read_text())


def analyse_offline(out: Path, pf: PackFiles, r: dict) -> dict:
    run, sr = r["run"], r["sr"]
    res: dict = {"run": run, "sr": sr, "codec": r["codec"]}
    # loops and crossfades
    y, meta = load_rec(out, run, "ambience")
    L, tX, tY, tZ, tQ, loops = meta["L"], meta["tX"], meta["tY"], meta["tZ"], meta["tQ"], meta["loops"]
    N = int(round(L * sr))
    A, B = pf.loop("amb_brook", sr), pf.loop("amb_hearth", sr)
    assert len(A) == N and len(B) == N, (len(A), len(B), N)
    nX = int(round(tX * sr))
    res["brook_loops"] = join_metrics(y, sr, [k * N for k in range(1, loops + 1)],
                                      [int(p) for p in np.linspace(1.3 * sr, N - 1.3 * sr, 12)])
    res["hearth_loops"] = join_metrics(y, sr, [nX + k * N for k in range(1, loops + 1)],
                                       [nX + int(p) for p in np.linspace(1.3 * sr, N - 1.3 * sr, 12)])
    pa, ca = loop_phase(y[int(0.5 * sr) : int(0.5 * sr) + N], A)
    res["brook_phase_corr"] = ca
    fade = meta["fade"]
    res["xfade_brook_to_hearth"] = xfade_metrics(y, sr, tX, fade, [(A, 0, 0, tX), (B, (-nX) % N, tX, 0)])
    nY = int(round(tY * sr))
    res["xfade_hearth_to_brook"] = xfade_metrics(y, sr, tY, fade, [(B, (-nX) % N, 0, 0), (A, (-nY) % N, 0, 0)])
    # the quick turn back: to the hearth at tZ, back to the brook 0.7 s into that fade (the brook voice comes back)
    nZ = int(round(tZ * sr))
    res["quick_turn"] = turn_metrics(y, sr, tZ, tQ, fade, A, (-nY) % N, B, (-nZ) % N)
    res["ambience_peak"] = float(np.max(np.abs(y)))
    # every take
    takes = []
    for tr in r["takes"]:
        sid = tr["sid"]
        rec, m = load_rec(out, run, "takes_" + sid)
        files = pf.man["sounds"][sid]["files"]
        for p in tr["plays"]:
            i0 = int(round(p["t"] * sr))
            w = pf.ref(p["file"], r["codec"])
            c = rec[max(0, i0 - 256) : i0 + int(len(w) * sr / FILE_SR / p["rate"]) + 256]
            mm = match_best(c, w, p["rate"], 10 ** (p["gainDb"] / 20), sr, 512)
            mm.update(sid=sid, take=p["take"], heard=heard_take(c, pf, files, p["rate"], sr, 512, r["codec"]), rate=p["rate"], gainDb=p["gainDb"])
            mm["ok"] = bool(mm["ok"] and mm["heard"] == p["take"])
            takes.append(mm)
    res["takes"] = takes
    # bus volumes: the gain of the same take against the bus-at-1 case (the decoded take is the reference, so
    # the ogg's own small level offset from the wav does not count)
    rec, m = load_rec(out, run, "bus_bump")
    f0 = pf.wav(pf.man["sounds"]["bump"]["files"][0]["wav"])
    e = expected_voice(f0, 1.0, 1.0, sr)
    bus = []
    g_ref = {}
    for c in r["bus"]:
        i0 = int(round(c["t"] * sr))
        seg = rec[i0 : i0 + len(e)]
        g = float(np.dot(mono(seg), mono(e)) / (np.dot(mono(e), mono(e)) + 1e-30))
        want = c["v"]
        if want == 1:
            g_ref[c["bus"]] = g
        g_rel = g / g_ref.get(c["bus"], g)
        err = 20 * math.log10(max(g_rel, 1e-9) / want) if want > 0 else None
        ok = abs(err) <= BUS_DB if want > 0 else float(np.max(np.abs(seg))) < 1e-5
        bus.append({"bus": c["bus"], "set": want, "gain": g, "err_db": err, "ok": bool(ok)})
    res["bus"] = bus
    return res


def analyse_demo(out: Path, pf: PackFiles, r: dict) -> dict:
    run = r["run"]
    res: dict = {"run": run, "browser": r["browser"], "variant": r["variant"]}
    ev = r["events"]
    res["console_errors"] = [c for c in ev["console"] if c["type"] in ("error", "warning")]
    res["page_errors"] = ev["pageerror"]
    tap_fail = [f for f in ev["failed"] if "/__tap" not in f["url"]]
    ogg_forced = r["variant"] == "wav"
    res["failed_requests"] = tap_fail
    res["bad_responses"] = ev["bad"]
    res["started"] = r.get("started")
    if not r.get("started"):
        res["why_not_started"] = {k: r.get(k) for k in ("start_error", "button", "err_text", "ctxState")}
        return res
    res["game"] = r.get("game")
    sounds = [v["sound"] for v in r["voices"]]
    res["n_voices"] = len(sounds)
    res["by_sound"] = {s: sounds.count(s) for s in sorted(set(sounds))}
    surf = sorted({v["sound"] for v in r["voices"] if v["sound"].startswith("step_")})
    res["surfaces"] = surf
    res["zones"] = [c["id"] for c in r["calls"] if c["call"] == "ambience"]
    # no immediate repeat
    last: dict = {}
    rep = 0
    for v in r["voices"]:
        rep += last.get(v["sound"]) == v["take"]
        last[v["sound"]] = v["take"]
    res["immediate_repeats"] = rep
    # the codec the page asked for (requests the page made; the wav variant answers .ogg in the browser)
    gets = [u.split("?")[0] for u in r["events"].get("requests", [])] or [p for (cmd, p, code) in srv_log_of(r) if cmd == "GET"]
    res["requests"] = {"ogg": sum(p.endswith(".ogg") for p in gets), "wav": sum(p.endswith(".wav") for p in gets)}
    first = r.get("firstSound")
    res["ctx_rate"] = r.get("ctxRate")
    res["ctx_state_end"] = r.get("ctxStateEnd")
    if r.get("loadEnd") is not None:
        res["load_ms"] = round(r["loadEnd"] - r["loadStart"], 1)
    if first and r.get("ctxCreated") is not None:
        # perf.now() of the first audible frame: context creation + its context time (the context starts at
        # 0 when created) is close; the message time bounds it from above
        res["first_sound_ms_from_nav"] = round(r["ctxCreated"] + first["time"] * 1000, 1)
        res["first_sound_msg_ms_from_nav"] = round(first["perfAtMessage"], 1)
    sr = int(r.get("ctxRate") or 48000)
    master, mm = load_rec(out, run, "master")
    if master is None:
        res["audio"] = "no recording (the context never ran)"
        return res
    res["master_peak_dbfs"] = 20 * math.log10(float(np.max(np.abs(master))) + 1e-12)
    res["master_nan"] = bool(np.isnan(master).any())
    res["master_s"] = len(master) / sr
    res["dest_connections"] = sorted(k for k in r["streams"] if k == "master" or k.startswith("dest"))
    # voices
    vres = []
    for v in r["voices"]:
        c, m = load_rec(out, run, f"v{v['i']}")
        if c is None:
            vres.append({"i": v["i"], "sound": v["sound"], "ok": False, "why": "no recording"})
            continue
        mt = match_best(c, pf.ref(v["file"], r["variant"]), v["rate"], v["gain"] * 10 ** (v["gainDb"] / 20), sr, int(0.08 * sr))
        files = pf.man["sounds"][v["sound"]]["files"]
        best = heard_take(c, pf, files, v["rate"], sr, int(0.08 * sr), r["variant"])
        mt.update(i=v["i"], sound=v["sound"], take=v["take"], heard=best, rate=v["rate"], gainDb=v["gainDb"],
                  gaps=m.get("gaps"), start_lag_ms=round(mt["lag"] / sr * 1000, 2))
        mt["ok"] = bool(mt["ok"] and best == v["take"] and not m.get("gaps"))
        vres.append(mt)
    res["voices"] = vres
    heard_rep = 0
    last = {}
    for v in vres:
        if "heard" in v:
            heard_rep += last.get(v["sound"]) == v["heard"]
            last[v["sound"]] = v["heard"]
    res["heard_immediate_repeats"] = heard_rep
    # the ambience bus: every loop join where one bed plays alone, the crossfades, the slider
    amb, am = load_rec(out, run, "bus_ambience")
    if amb is not None:
        res.update(analyse_ambience_rt(amb, am, sr, r, pf))
    return res


def srv_log_of(r: dict):
    return r.get("srv_log", [])


def analyse_ambience_rt(y: np.ndarray, meta: dict, sr: int, r: dict, pf: PackFiles) -> dict:
    """Real-time ambience bus: find each bed's phase from the audio, then measure joins, crossfades and the slider."""
    f0 = meta["frame"]
    t_rec0 = f0 / sr  # context time of y[0]
    calls = [c for c in r["calls"] if c["call"] == "ambience"]
    buscalls = [c for c in r["calls"] if c["call"] == "bus" and c["bus"] == "ambience"]
    N = len(pf.loop("amb_brook", sr))
    out: dict = {"amb_s": len(y) / sr}
    # segments: [call_i.t, call_{i+1}.t) is bed calls[i].id (after its fade-in)
    segs = []
    for i, c in enumerate(calls):
        t_end = calls[i + 1]["t"] if i + 1 < len(calls) else t_rec0 + len(y) / sr
        segs.append((c["id"], c["t"] - t_rec0, t_end - t_rec0, c.get("fade") or 0.0))
    joins_all, phases = [], []
    vol_t = [(c["t"] - t_rec0) for c in buscalls]
    for sid, a, b, fade in segs:
        A = pf.loop(sid, sr)
        s0 = a + fade + 0.3
        if b - s0 < 3.0:
            phases.append(None)
            continue
        i0 = int(s0 * sr)
        k, corr = loop_phase(y[i0 : i0 + min(N, int((b - s0) * sr))], A)
        ph = (k - i0) % N  # loop index at y[0]
        phases.append((sid, ph, corr))
        # joins: y index j where (j + ph) % N == 0, with 1.1 s clear of fades and volume changes
        j = (N - ph) % N
        while j < len(y):
            tj = j / sr
            if s0 + 1.1 <= tj <= b - 1.1 and all(abs(tj - tv) > 1.5 for tv in vol_t):
                joins_all.append((sid, j))
            j += N
    out["rt_phases"] = [p and {"sound": p[0], "corr": p[2]} for p in phases]
    jm = {}
    for sid in sorted({s for s, _ in joins_all}):
        js = [j for s, j in joins_all if s == sid]
        jm[sid] = join_metrics(y, sr, js, [])
        jm[sid].pop("each")
    out["rt_loops"] = jm
    # crossfades: consecutive segments with known phases
    xf = []
    for i in range(1, len(segs)):
        if phases[i - 1] is None or phases[i] is None:
            continue
        sa, pa, _ = phases[i - 1]
        sb, pb, _ = phases[i]
        t0, fade = segs[i][1], segs[i][3]
        if t0 + fade + 1.2 > len(y) / sr or t0 - 1.2 < 0:
            continue
        m = xfade_metrics(y, sr, t0, fade, [(pf.loop(sa, sr), pa, 0, 0), (pf.loop(sb, sr), pb, 0, 0)])
        m.update({"from": sa, "to": sb})
        xf.append(m)
    out["rt_xfades"] = xf
    # slider: fitted gain of the bed before and after each volume change
    sl = []
    last_ph = phases[-1]
    if last_ph is not None:
        A = pf.loop(last_ph[0], sr)
        vols = [(c["t"] - t_rec0, c["v"]) for c in buscalls]
        fade_end = segs[-1][1] + segs[-1][3]
        for k in range(1, len(vols)):
            (tp, vp), (tc, vc) = vols[k - 1], vols[k]
            # both fit windows must hold one bus level of the last bed only: after the last zone fade has ended
            # and the previous change's 0.05 s ramp, and before the next change. Checking tc alone (as before)
            # let the "before" window reach back into the last crossfade with a short soak: the pytest's 2 s
            # soak read 0.7 -> 0.2 as -9.5 dB (want -10.88) while the 90 s full run read it right.
            a0, a1 = max(tc - 2.7, fade_end + 0.1, tp + 0.1), tc - 0.2
            tn = vols[k + 1][0] if k + 1 < len(vols) else len(y) / sr
            b0, b1 = tc + 0.3, min(tc + 2.8, tn - 0.05, len(y) / sr - 0.05)
            if a1 - a0 < 1.0 or b1 - b0 < 1.0:
                continue

            def fit(t_a, t_b):
                # the bed's fitted phase walks a few samples over a long run (4 samples from 60 s to 126 s in the
                # first full run); refit it per window (+-24 samples): a sample off costs ~1 dB on a bright bed
                i, j = int(t_a * sr), int(t_b * sr)
                seg = mono(y[i:j])
                best = 0.0
                for dl in range(-24, 25):
                    a = mono(tiled(A, (last_ph[1] + i + dl) % N, j - i))
                    gk = float(np.sum(seg * a) / np.sum(a**2))
                    best = gk if abs(gk) > abs(best) else best
                return best

            g0, g1 = fit(a0, a1), fit(b0, b1)
            got = 20 * math.log10(g1 / g0)
            want = 20 * math.log10(vc / vp)
            sl.append({"from": vp, "to": vc, "got_db": got, "want_db": want, "err_db": got - want,
                       "ok": bool(abs(got - want) <= BUS_RT_DB)})
    out["rt_slider"] = sl
    return out


# -- report ------------------------------------------------------------------------


def ideal_ok(vs: list) -> bool:
    return all(abs(v["vs_ideal"]["level_db"]) <= IDEAL_LEVEL_DB and v["vs_ideal"]["band_db"] <= IDEAL_BAND_DB for v in vs)


def ideal_detail(vs: list) -> str:
    if not vs:
        return "none"
    worst = max(vs, key=lambda v: abs(v["vs_ideal"]["level_db"]))
    models = sorted({v.get("model") for v in vs})
    return (f"worst |level| {abs(worst['vs_ideal']['level_db']):.2f} dB ({worst.get('sid') or worst.get('sound')}), "
            f"band {max(v['vs_ideal']['band_db'] for v in vs):.2f} dB, min corr {min(v['vs_ideal']['corr'] for v in vs):.3f}; "
            f"engine model {models}")


def summarise(results: dict) -> tuple[list[str], list[str]]:
    lines, fails = [], []

    def chk(name, ok, detail):
        lines.append(f"  {'ok  ' if ok else 'FAIL'} {name}: {detail}")
        if not ok:
            fails.append(name)

    for d in results.get("demo", []):
        tag = d["run"]
        lines.append(f"{tag}")
        chk(f"{tag} no console errors", not d["console_errors"], f"{len(d['console_errors'])} {d['console_errors'][:3]}")
        chk(f"{tag} no page errors", not d["page_errors"], f"{d['page_errors'][:3]}")
        chk(f"{tag} no failed requests", not d["failed_requests"] and not d["bad_responses"],
            f"failed {d['failed_requests'][:3]} bad {d['bad_responses'][:3]}")
        chk(f"{tag} game starts", bool(d["started"]), str(d.get("why_not_started", "")))
        if not d["started"]:
            continue
        g = d.get("game") or {}
        chk(f"{tag} level walked", g.get("taken") == 6 and g.get("doorOpen") and d["surfaces"] == ["step_gravel", "step_metal", "step_snow", "step_wood"]
            and d["zones"][:3] == ["amb_brook", "amb_hearth", "amb_brook"],
            f"coins {g.get('taken')}, door {g.get('doorOpen')}, surfaces {d['surfaces']}, zones {d['zones']}, plays {d['by_sound']}")
        chk(f"{tag} no immediate repeat (runtime)", d["immediate_repeats"] == 0, str(d["immediate_repeats"]))
        if "audio" in d:
            lines.append(f"  n/a  audio: {d['audio']}")
            continue
        vs = d["voices"]
        bad = [v for v in vs if not v["ok"]]
        lv = [abs(v["level_db"]) for v in vs if "level_db" in v]
        bd = [v["band_db"] for v in vs if "band_db" in v]
        cr = [v["corr"] for v in vs if "corr" in v]
        chk(f"{tag} every one-shot sounds and matches its file", not bad and len(vs) == d["n_voices"],
            f"{len(vs) - len(bad)}/{len(vs)}; worst |level| {max(lv, default=0):.3f} dB, band {max(bd, default=0):.3f} dB, "
            f"min corr {min(cr, default=0):.4f}; bad {[(v['i'], v['sound'], v.get('why') or (round(v['level_db'], 2), round(v['band_db'], 2), round(v['corr'], 3), v['take'], v['heard'])) for v in bad[:4]]}")
        chk(f"{tag} engine resampling vs an ideal resampler", ideal_ok([v for v in vs if "vs_ideal" in v]),
            ideal_detail([v for v in vs if "vs_ideal" in v]))
        chk(f"{tag} no immediate repeat (heard)", d["heard_immediate_repeats"] == 0, str(d["heard_immediate_repeats"]))
        chk(f"{tag} no clipping", d["master_peak_dbfs"] < 0 and not d["master_nan"], f"master peak {d['master_peak_dbfs']:.2f} dBFS")
        chk(f"{tag} one path to the destination", d["dest_connections"] == ["master"], str(d["dest_connections"]))
        for sid, m in d.get("rt_loops", {}).items():
            chk(f"{tag} loop joins {sid}", m["ok"] and m["joins"] >= 1,
                f"{m['joins']} joins, worst dip {m['dip']:.2f} dB, clicks {m['clicks']}, band {m['band']:.2f} dB")
        nj = sum(m["joins"] for m in d.get("rt_loops", {}).values())
        chk(f"{tag} >= 5 loop joins measured", nj >= 5, str(nj))
        for m in d.get("rt_xfades", []):
            chk(f"{tag} crossfade {m['from']}->{m['to']}", m["ok"],
                f"dip {m['dip']:.2f} dB, bump {m['bump']:.2f} dB vs the exact equal-power render; vs the power sum {m['powersum_dip']:.2f}/{m['powersum_bump']:.2f} (an equal-gain law would dip {m['linear_law_dip']:.2f})")
        for m in d.get("rt_slider", []):
            chk(f"{tag} ambience slider {m['from']}->{m['to']}", m["ok"], f"{m['got_db']:.2f} dB, want {m['want_db']:.2f}")
        if "rt_slider" in d:
            # a step whose fit windows are not clear of fades and other steps is not measured; none at all is a FAIL
            chk(f"{tag} ambience slider steps measured", len(d["rt_slider"]) >= 1, str(len(d["rt_slider"])))
        chk(f"{tag} codec", (d["requests"]["ogg"] > 0 and (d["variant"] == "wav") == (d["requests"]["wav"] > 0)),
            f"requests {d['requests']}")
        lines.append(f"  info context {d['ctx_rate']} Hz, load {d.get('load_ms')} ms, first sound {d.get('first_sound_ms_from_nav')} ms "
                     f"after navigation (message {d.get('first_sound_msg_ms_from_nav')} ms)")
    for o in results.get("offline", []):
        tag = o["run"]
        lines.append(tag)
        for k in ("brook_loops", "hearth_loops"):
            m = o[k]
            chk(f"{tag} {k}", m["ok"], f"{m['joins']} joins, worst dip {m['dip']:.2f}, clicks {m['clicks']}, band {m['band']:.2f} "
                f"(ctl dip {m['ctl_dip']:.2f}, band {m['ctl_band']:.2f})")
        for k in ("xfade_brook_to_hearth", "xfade_hearth_to_brook"):
            m = o[k]
            chk(f"{tag} {k}", m["ok"], f"dip {m['dip']:.2f} dB, bump {m['bump']:.2f} dB vs the exact equal-power render; vs the power sum {m['powersum_dip']:.2f}/{m['powersum_bump']:.2f} (equal-gain law: dip {m['linear_law_dip']:.2f})")
        m = o["quick_turn"]
        chk(f"{tag} quick turn back", m["ok"], f"dip {m['dip']:.2f} dB, bump {m['bump']:.2f} dB (a second voice from 0 would dip {m['new_voice_dip']:.2f})")
        ts = o["takes"]
        bad = [t for t in ts if not t["ok"]]
        chk(f"{tag} every take matches its file", not bad,
            f"{len(ts) - len(bad)}/{len(ts)}; worst |level| {max(abs(t['level_db']) for t in ts):.3f} dB, band {max(t['band_db'] for t in ts):.3f} dB, "
            f"min corr {min(t['corr'] for t in ts):.4f}; bad {[(t['sid'], t['take'], t['heard'], round(t['level_db'], 2), round(t['band_db'], 2), round(t['corr'], 3)) for t in bad[:4]]}")
        chk(f"{tag} engine resampling vs an ideal resampler", ideal_ok(ts), ideal_detail(ts))
        bb = o["bus"]
        chk(f"{tag} bus volumes", all(b["ok"] for b in bb),
            "; ".join(f"{b['bus']} {b['set']}: {'silent' if b['err_db'] is None else format(b['err_db'], '+.3f') + ' dB'}" for b in bb))
        chk(f"{tag} no clipping", o["ambience_peak"] < 1.0 and max(t["peak"] for t in ts) < 1.0,
            f"ambience peak {20 * math.log10(o['ambience_peak']):.2f} dBFS, takes {20 * math.log10(max(t['peak'] for t in ts)):.2f} dBFS")
    return lines, fails


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True, help="exported demo pack (python -m orb.export examples/game-demo/pack.json DIR)")
    ap.add_argument("--out", required=True, help="where recordings and results.json go (outside the tree)")
    ap.add_argument("--browsers", default="chromium,firefox")
    ap.add_argument("--modes", default="demo,offline")
    ap.add_argument("--variants", default="ogg,wav")
    ap.add_argument("--soak", type=float, default=84.0, help="seconds standing in the brook after the walk (>= 5 loops)")
    ap.add_argument("--rates", default="44100,48000")
    ap.add_argument("--reanalyse", action="store_true", help="analyse the recordings already in --out (raw.json) again")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pf = PackFiles(Path(args.pack))
    raw_path = out / "raw.json"
    if args.reanalyse:
        raw = json.loads(raw_path.read_text())
    else:
        from playwright.sync_api import sync_playwright

        raw = {"offline": [], "demo": []}
        srv = Server(Path(args.pack), out)
        try:
            with sync_playwright() as pw:
                for name in args.browsers.split(","):
                    if "offline" in args.modes:
                        t = time.time()
                        try:
                            o = run_offline(pw, name, srv, out, rates=tuple(int(x) for x in args.rates.split(",")))
                        except Exception as e:  # noqa: BLE001
                            o = {"browser": name, "error": str(e).splitlines()[0], "renders": []}
                        print(f"{name} offline: {time.time() - t:.0f} s {o.get('error', '')}", flush=True)
                        raw["offline"].append(o)
                    if "demo" in args.modes:
                        for variant in args.variants.split(","):
                            t = time.time()
                            n0 = len(srv.log)
                            try:
                                d = run_demo(pw, name, srv, variant, args.soak, out)
                            except Exception as e:  # noqa: BLE001
                                d = {"run": f"{name}_demo_{variant}", "browser": name, "variant": variant, "started": False,
                                     "start_error": str(e).splitlines()[0], "events": {"console": [], "pageerror": [], "failed": [], "bad": []}}
                            d["srv_log"] = srv.log[n0:]
                            print(f"{name} demo {variant}: {time.time() - t:.0f} s", flush=True)
                            raw["demo"].append(d)
                    raw_path.write_text(json.dumps(raw, default=float))
        finally:
            srv.close()
    results: dict = {"demo": [], "offline": [], "errors": []}
    for o in raw["offline"]:
        if o.get("error"):
            results["errors"].append(f"{o['browser']} offline: {o['error']}")
        for rr in o["renders"]:
            results["offline"].append(analyse_offline(out, pf, rr))
    for d in raw["demo"]:
        results["demo"].append(analyse_demo(out, pf, d))
    lines, fails = summarise(results)
    for e in results["errors"]:
        lines.append(f"  FAIL {e}")
        fails.append(e)
    print("\n".join(lines))
    print()
    print("browser checks: OK" if not fails else f"browser checks: FAIL ({len(fails)}) " + "; ".join(fails))
    (out / "results.json").write_text(json.dumps(results, indent=1, default=float))
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
