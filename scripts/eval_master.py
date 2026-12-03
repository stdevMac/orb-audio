#!/usr/bin/env python3
"""Measure the mastering stage: meter, true-peak limiter, delivery presets.

Four parts, each with gated targets; the script prints ``targets: OK`` or the
list of failures and exits non-zero.

1. **Meter** against synthetic signals with known answers: the EBU Tech 3341
   integrated / momentary / short-term cases, the Tech 3342 loudness-range
   cases, true-peak sines between samples, and the worst under-read of the
   4x / 8x / 16x true-peak meter over random sines. With ``pyloudnorm``
   installed, integrated loudness of every suite cue is compared with it
   (target: within 0.1 LU).
2. **Limiter**: THD+N of 50 Hz / 1 kHz / 10 kHz sines driven 6 dB into the
   ceiling, the same on a tone that jumps 6 dB over every 250 ms (the gain is
   moving), transparency under the ceiling, alignment.
3. **Presets** over the noise suite and every role x 3 seeds: who is on
   target and by which rule (loudness, or the one-shot peak rule), what
   stopped the rest (``limited_by``, which must name a measured stop), true
   peak against the ceiling read by an independent meter (16x FFT
   interpolation, not the limiter's own filter), compressor and limiter
   reduction against their allowances, the mean of the file, and the damage
   to transients: crest factor, per-onset attack crest and rise time, clicks
   added (0), and the ``orb.eval.refdist`` signal score of every role with a
   real-world referent before and after (skipped without the reference
   cache).
4. **Noise under mastering**: the noise suite's own targets
   (``eval_noise.check_targets``) on the mastered cues, as float and as the
   16-bit file with the preset's dither, and the margin of the default bed
   before the first event under ``eval_noise``'s limit (at least 3 dB).

    .venv/bin/python scripts/eval_master.py            # everything
    .venv/bin/python scripts/eval_master.py --quick    # suite + 12 roles x 1 seed
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_noise  # noqa: E402
from orb import api  # noqa: E402
from orb.eval import quality, refdist  # noqa: E402
from orb.eval.audit import audit_waveform, passes  # noqa: E402
from orb.render import master as M  # noqa: E402

SR = 48000
PRESETS = M.preset_names(include_none=False)


# -- an independent true-peak meter -------------------------------------------


def tp_fft_dbtp(x: np.ndarray, os: int = 16) -> float:
    """True peak by exact band-limited interpolation (zero-padded FFT), ``os``x.

    Shares nothing with the limiter's polyphase filter. The signal is padded
    with silence so the FFT's wrap-around does not touch it.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    pad = 4096
    n = M._fast_len(len(x) + 2 * pad)  # a 5-smooth length: a large prime factor makes the FFT crawl
    xp = np.zeros((n, x.shape[1]))
    xp[pad : pad + len(x)] = x
    up = np.fft.irfft(np.fft.rfft(xp, axis=0), n * os, axis=0) * os
    peak = float(np.abs(up).max())
    return 20.0 * np.log10(peak) if peak > 0 else float("-inf")


# -- part 1: the meter ---------------------------------------------------------


def _tone(db: float, seconds: float, f: float = 1000.0, channels: int = 2, phase: float = 0.0) -> np.ndarray:
    t = np.arange(int(round(seconds * SR))) / SR
    s = 10.0 ** (db / 20.0) * np.sin(2 * np.pi * f * t + phase)
    return np.repeat(s[:, None], channels, axis=1)


def _seq(parts: list[tuple[float, float]]) -> np.ndarray:
    """Phase-continuous 1 kHz stereo tone through (dBFS, seconds) segments."""
    n = [int(round(s * SR)) for _, s in parts]
    t = np.arange(sum(n)) / SR
    amp = np.concatenate([np.full(k, 10.0 ** (db / 20.0)) for (db, _), k in zip(parts, n)])
    s = amp * np.sin(2 * np.pi * 1000.0 * t)
    return np.stack([s, s], axis=1)


def meter_cases() -> list[dict]:
    """(name, measured, expected, tolerance) for signals with known answers."""
    out = []

    def add(name, got, want, tol_lo, tol_hi=None):
        tol_hi = tol_lo if tol_hi is None else tol_hi
        out.append({"name": name, "got": float(got), "want": float(want), "ok": bool(want - tol_lo <= got <= want + tol_hi),
                    "tol": f"-{tol_lo:g}/+{tol_hi:g}"})

    # EBU Tech 3341, integrated loudness (tolerance +-0.1 LU).
    add("3341-1  1 kHz stereo -23 dBFS, 20 s", M.integrated_lufs(_tone(-23, 20)), -23.0, 0.1)
    add("3341-2  1 kHz stereo -33 dBFS, 20 s", M.integrated_lufs(_tone(-33, 20)), -33.0, 0.1)
    add("3341-3  -36 / -23 / -36 (rel gate)", M.integrated_lufs(_seq([(-36, 10), (-23, 60), (-36, 10)])), -23.0, 0.1)
    add("3341-4  -72 / -36 / -23 / -36 / -72 (both gates)",
        M.integrated_lufs(_seq([(-72, 10), (-36, 10), (-23, 60), (-36, 10), (-72, 10)])), -23.0, 0.1)
    add("3341-5  -26 / -20 / -26", M.integrated_lufs(_seq([(-26, 20), (-20, 20.1), (-26, 20)])), -23.0, 0.1)
    s51 = np.concatenate([_tone(-28, 20, channels=2), _tone(-24, 20, channels=1), _tone(-30, 20, channels=2)], axis=1)
    add("3341-6  5.0: L/R -28, C -24, Ls/Rs -30", M.integrated_lufs(s51), -23.0, 0.1)
    # Short-term and momentary maxima (3341 cases 9 and 12).
    st = _seq([(-20, 1.34), (-30, 1.66)] * 5)
    add("3341-9  short-term max, 1.34 s -20 / 1.66 s -30", M.measure(st)["short_term_max_lufs"], -23.0, 0.1)
    mo = _seq([(-20, 0.18), (-30, 0.22)] * 25)
    add("3341-12 momentary max, 0.18 s -20 / 0.22 s -30", M.measure(mo)["momentary_max_lufs"], -23.0, 0.1)
    # A clip shorter than the window is read as if followed by silence.
    short = _tone(-23, 0.1)
    add("100 ms of the -23 tone: momentary = -23 + 10 log10(0.1/0.4)", M.measure(short)["momentary_max_lufs"],
        -23.0 + 10 * np.log10(0.25), 0.1)
    # Silence around a sound does not change either reading.
    padded = np.concatenate((np.zeros((SR * 4, 2)), _tone(-20, 5), np.zeros((SR * 6, 2))))
    # Integrated: the blocks straddling the two ends pass the relative gate (BS.1770), so a
    # 5 s tone reads lower in a long silent file; 47 full blocks and 3 part blocks at each end.
    edge = 10 * np.log10((47 + 2 * (0.75 + 0.5 + 0.25)) / 53)
    add("5 s tone in 15 s of silence, integrated (edge blocks)", M.integrated_lufs(padded), M.integrated_lufs(_tone(-20, 5)) + edge, 0.05)
    add("5 s tone in 15 s of silence, max momentary", M.measure(padded)["momentary_max_lufs"],
        M.measure(_tone(-20, 5))["momentary_max_lufs"], 0.01)
    # EBU Tech 3342, loudness range (tolerance +-1 LU).
    add("3342-1  LRA of -20 / -30", M.measure(_seq([(-20, 20), (-30, 20)]))["lra_lu"], 10.0, 1.0)
    add("3342-2  LRA of -20 / -15", M.measure(_seq([(-20, 20), (-15, 20)]))["lra_lu"], 5.0, 1.0)
    add("3342-3  LRA of -40 / -20", M.measure(_seq([(-40, 20), (-20, 20)]))["lra_lu"], 20.0, 1.0)
    add("3342-4  LRA of -50 / -35 / -20 / -35 / -50",
        M.measure(_seq([(-50, 20), (-35, 20), (-20, 20), (-35, 20), (-50, 20)]))["lra_lu"], 15.0, 1.0)
    # True peak (3341 cases 15-19 use 0.5 FS sines between samples: -6.0 dBTP,
    # tolerance +0.2 / -0.4). The tone is faded in and out: a sine cut off
    # mid-cycle has real overshoot at the cut.
    n = 9600
    fade = np.ones(n)
    fade[:960] = np.hanning(1920)[:960]
    fade[-960:] = np.hanning(1920)[960:]
    for label, f, ph in (("fs/4, 0 deg", SR / 4, 0.0), ("fs/4, 45 deg", SR / 4, np.pi / 4), ("fs/6, 60 deg", SR / 6, np.pi / 3),
                         ("fs/8, 67.5 deg", SR / 8, 3 * np.pi / 8)):
        x = 0.5 * np.sin(2 * np.pi * f * np.arange(n) / SR + ph) * fade
        for os in (4, 8):
            add(f"3341-TP {label}, {os}x", M.true_peak_dbtp(x, os=os), -6.0206, 0.4, 0.2)
    x = 0.5 * np.sin(2 * np.pi * (SR / 4) * np.arange(n) / SR + np.pi / 4) * fade
    add("fs/4, 45 deg: true peak over sample peak (dB)", M.true_peak_dbtp(x, os=8) - M.measure(x)["sample_peak_dbfs"], 3.0103, 0.05)
    return out


def tp_underread(n_sines: int = 400) -> dict[str, dict[str, float]]:
    """Worst under-read (dB) of the true-peak meter over random sines, by band."""
    rng = np.random.default_rng(1)
    n = 4096
    fade = np.ones(n)
    fade[:512] = np.hanning(1024)[:512]
    fade[-512:] = np.hanning(1024)[512:]
    bands = {"<= 0.25 fs": (0.01, 0.25), "0.25-0.40 fs": (0.25, 0.40), "0.40-0.45 fs": (0.40, 0.45)}
    out: dict[str, dict[str, float]] = {}
    for name, (lo, hi) in bands.items():
        worst = {4: 0.0, 8: 0.0, 16: 0.0, "fft16": 0.0}
        for _ in range(n_sines):
            f, ph = rng.uniform(lo, hi), rng.uniform(0, 2 * np.pi)
            x = np.sin(2 * np.pi * f * np.arange(n) + ph) * fade
            for os in (4, 8, 16):
                worst[os] = min(worst[os], M.true_peak_dbtp(x, os=os))
            worst["fft16"] = min(worst["fft16"], tp_fft_dbtp(x, 16))
        out[name] = {str(k): round(v, 4) for k, v in worst.items()}
    return out


def pyloudnorm_check(clips: dict[str, np.ndarray]) -> dict | None:
    try:
        import pyloudnorm
    except ImportError:
        return None
    meter = pyloudnorm.Meter(SR)
    rows = {}
    for name, x in clips.items():
        a = M.integrated_lufs(x, SR)
        b = float(meter.integrated_loudness(np.asarray(x, dtype=np.float64)))
        rows[name] = (a, b)
    worst = max(rows, key=lambda k: abs(rows[k][0] - rows[k][1]))
    return {"n": len(rows), "worst_cue": worst, "worst_diff_lu": rows[worst][0] - rows[worst][1],
            "mean_abs_diff_lu": float(np.mean([abs(a - b) for a, b in rows.values()]))}


# -- part 2: the limiter -------------------------------------------------------


def _thdn_db(y: np.ndarray, f: float, start: int, n: int) -> float:
    """Everything that is not the fundamental, relative to it (dB), Hann window."""
    seg = y[start : start + n] * np.hanning(n)
    P = np.abs(np.fft.rfft(seg)) ** 2
    k = int(round(f * n / SR))
    fund = P[k - 4 : k + 5].sum()
    return float(10 * np.log10((P[1:].sum() - fund) / fund + 1e-30))


def limiter_cases(ceiling: float = -1.0) -> dict:
    out: dict = {"steady": {}, "stepped": {}}
    for f in (50.0, 1000.0, 10000.0):
        # A steady tone 6 dB over the ceiling: the gain must come to rest.
        x = _tone(ceiling + 6.0, 3.0, f)
        y, info = M.limit(x, SR, ceiling)
        gain = np.abs(y[SR : 2 * SR, 0]).max() / np.abs(x[SR : 2 * SR, 0]).max()
        out["steady"][f] = {
            "thdn_db": _thdn_db(y[:, 0], f, SR, SR),
            "gr_db": info["gain_reduction_db"],
            "tp_fft16": tp_fft_dbtp(y),
            "clicks": quality.dc_and_clicks(y, SR)["n_clicks"] - quality.dc_and_clicks(x, SR)["n_clicks"],
            "gain_db": float(20 * np.log10(gain)),
        }
        # The same tone 6 dB under the ceiling that jumps to 6 dB over it for
        # 50 ms four times a second: the gain moves, the worst case for a
        # limiter. THD+N over one second of it, against the unlimited signal's
        # own figure (the level steps are themselves broadband).
        t = np.arange(3 * SR) / SR
        amp = np.where((t % 0.25) < 0.05, 10 ** ((ceiling + 6) / 20), 10 ** ((ceiling - 6) / 20))
        s = amp * np.sin(2 * np.pi * f * t)
        x = np.stack([s, s], axis=1)
        y, info = M.limit(x, SR, ceiling)
        out["stepped"][f] = {
            "thdn_db": _thdn_db(y[:, 0], f, SR, SR),
            "thdn_in_db": _thdn_db(x[:, 0], f, SR, SR),
            "gr_db": info["gain_reduction_db"],
            "tp_fft16": tp_fft_dbtp(y),
            "clicks": quality.dc_and_clicks(y, SR)["n_clicks"] - quality.dc_and_clicks(x, SR)["n_clicks"],
        }
    # Transparent under the ceiling: the very same array comes back.
    rng = np.random.default_rng(0)
    quiet = (0.05 * rng.standard_normal((SR, 2))).astype(np.float32)
    y, info = M.limit(quiet, SR, ceiling)
    out["transparent_same_array"] = bool(y is quiet)
    # A loud hit in a quiet clip: samples far from the hit are untouched.
    x = 0.05 * rng.standard_normal((2 * SR, 2))
    x[SR : SR + 200] += 1.5 * np.hanning(200)[:, None]
    y, info = M.limit(x, SR, ceiling)
    far = np.r_[0 : SR - 2400, SR + SR // 2 + 4800 : 2 * SR]
    out["untouched_far_from_peak_max_abs_diff"] = float(np.abs(y[far] - x[far]).max())
    out["hit_gr_db"] = info["gain_reduction_db"]
    out["same_shape"] = bool(y.shape == x.shape)
    # Alignment: the hit's peak is at the same sample.
    out["peak_shift_samples"] = int(np.argmax(np.abs(y[:, 0])) - np.argmax(np.abs(x[:, 0])))
    return out


# -- part 3: the presets -------------------------------------------------------


def corpus(quick: bool) -> dict[str, tuple[np.ndarray, dict | None]]:
    """name -> (audio, spec or None). The noise suite, then every role x seeds."""
    clips: dict[str, tuple[np.ndarray, dict | None]] = {}
    suite = list(eval_noise.suite())
    by_name = dict(suite)
    # Small live rooms with every source far away: the renders that reach the
    # space mixer's 0.98 peak guard.
    for sp in ("bathroom", "closet"):
        base = by_name.get(f"space/{sp}")
        if base is not None:
            suite.append((f"space/{sp}_far", {**base, "events": [dict(e, distance=6.0) for e in base["events"]]}))
    for name, spec in suite:
        clips[f"suite/{name}"] = (api.render_spec(spec), spec)
    roles = sorted(quality.role_table())
    seeds = (0,) if quick else (0, 1, 2)
    if quick:
        roles = roles[::10]
    for role in roles:
        for seed in seeds:
            clips[f"role/{role}#{seed}"] = (quality.render_role(role, seed), None)
    return clips


def _kind(name: str, spec: dict | None) -> str:
    if spec is None:
        return "role"
    if spec.get("space", "none") != "none" or any("distance" in e for e in spec["events"]):
        return "space"  # rendered in a space: longer than the Spec, the tail rings out
    return "bed" if not spec["events"] else "mix"


def _jumps(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """The quantities ``quality.dc_and_clicks`` decides on: |jump|, its ratio to the local RMS, the peak."""
    mono = x.mean(axis=1) if x.ndim > 1 else np.asarray(x, dtype=np.float64)
    d = np.diff(mono)
    w, g = max(1, int(0.001 * SR)), 2
    win = np.ones(2 * w + 1)
    win[w - g : w + g + 1] = 0.0
    local = np.sqrt(np.convolve(d**2, win, mode="same") / np.maximum(np.convolve(np.ones_like(d), win, mode="same"), 1.0))
    return np.abs(d), np.abs(d) / np.maximum(local, 1e-30), float(np.max(np.abs(mono))) if mono.size else 0.0


def clicks_added(x: np.ndarray, y: np.ndarray) -> int:
    """Clicks in ``y`` (by ``dc_and_clicks``' rule) at places that are not already an outlier jump in ``x``.

    The raw count is not comparable across a limiter: the rule also asks for a
    jump above 1 % of the clip's peak, so when the limiter lowers the peak,
    jumps that were always there (a glitch cue is made of them) start to
    count. A click the mastering made is an outlier that the input does not
    have at that sample.
    """
    dy, ry, py = _jumps(y)
    _, rx, _ = _jumps(x)
    if dy.size < 3:
        return 0
    # 8, not 10: a jump that sits at the rule's edge in the input is not new
    # because the subsonic filter moved it across by a hair.
    return int(np.sum((ry > 10.0) & (dy > 0.01 * py) & ~(rx > 8.0)))


def crest_db(x: np.ndarray) -> float:
    """Sample peak over RMS of the whole clip, dB (a pure gain does not change it)."""
    x = np.asarray(x, dtype=np.float64)
    rms = float(np.sqrt(np.mean(x**2))) if x.size else 0.0
    peak = float(np.abs(x).max()) if x.size else 0.0
    return 20.0 * np.log10(peak / rms) if rms > 0 and peak > 0 else 0.0


ONSET_PRE_S, ONSET_POST_S, ONSET_BODY_S = 0.005, 0.05, 0.4
MAX_ONSETS = 12


def _mono(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x.mean(axis=1) if x.ndim > 1 else x


def onset_table(x: np.ndarray) -> list[int]:
    """Onsets of the *input* (``refdist.onsets``: +12 dB within 10 ms), at most the 12 strongest."""
    mono = _mono(x)
    on = [int(o) for o in refdist.onsets(mono.astype(np.float32))]
    post = int(ONSET_POST_S * SR)
    on.sort(key=lambda o: -float(np.abs(mono[o : o + post]).max()) if o < len(mono) else 0.0)
    return sorted(on[:MAX_ONSETS])


def attack_spans(x: np.ndarray, onsets: list[int]) -> list[tuple[int, int, int]]:
    """Per onset of the input: (start, sample after the attack's peak, onset).

    The attack is looked for from 5 ms before to 50 ms after the onset. The
    span is fixed on the input so that input and output are compared over the
    same samples: after limiting, the highest sample of the 50 ms is often a
    later one, and a rise time taken to *that* would measure where the peak
    moved to, not what happened to the attack.
    """
    mono = np.abs(_mono(x))
    out = []
    for o in onsets:
        a, b = max(0, o - int(ONSET_PRE_S * SR)), min(len(mono), o + int(ONSET_POST_S * SR))
        seg = mono[a:b]
        if seg.size >= 8 and float(seg.max()) > 0.0:
            out.append((a, a + int(np.argmax(seg)) + 1, o))
    return out


RISE_SLACK = 10.0 ** (-1.0 / 20.0)  # see onset_figures


def onset_figures(x: np.ndarray, spans: list[tuple[int, int, int]],
                  starts: list[tuple[int, int] | None] | None = None) -> list[tuple[float, float, tuple[int, int] | None]]:
    """Per attack span: (rise time in ms, attack crest in dB, samples of the span where the rise starts and ends).

    The rise time is that of a step: from 10 % to 90 % of the way from the
    level at the start of the span to the level at its end (the attack's
    peak in the input), on a 1 ms peak envelope, the 10 % point being the
    last one under it before the 90 % point. (Taken against zero and from
    the first crossing, the figure is that of whatever was already sounding
    when the hit came.) ``nan`` where the span has no step.

    ``starts`` are the starts found on another signal over the same spans
    (the input, when this is the mastered output): the rise is then timed
    from there, so that the figure is how long the output takes, from where
    the attack begins, to be within 10 % of the level it has at the input's
    peak. Left to find its own 10 % point, a limited attack is timed from
    earlier (its top is lower, so 10 % of it is crossed sooner in whatever
    leads up to the hit) and a filter that changes nothing audible moves the
    point by milliseconds on an envelope that hovers there; neither is a
    slower attack. For the same reason the output's 90 % point is the other
    signal's when the output is within 1 dB of its 90 % level there
    (``RISE_SLACK``): in a burst of crackles of nearly one height, a limiter
    whose gain is still coming back leaves an early one 0.9 dB lower against
    the last, and the first crossing jumps from one to the next, 11 ms on.

    The crest is the attack's peak over the RMS of the 400 ms that follow
    the onset, which is what a limiter takes from a hit and a slow gain
    change does not.
    """
    mono = np.abs(_mono(x))
    k = int(0.001 * SR)
    out = []
    for j, (a, e, o) in enumerate(spans):
        seg = mono[a:e]
        pk = float(seg.max())
        if pk <= 0.0:
            out.append((float("nan"), 0.0, None))
            continue
        lead = min(a, k)
        env = M._trailing_max(mono[a - lead : e], k)[lead:]
        top, base = float(env[-1]), float(env[0])
        rise, start = float("nan"), None
        if top > 1.05 * base:
            z = (env - base) / (top - base)
            t90 = int(np.argmax(z >= 0.9))
            if starts is None:
                below = np.flatnonzero(z[: t90 + 1] < 0.1)
                start = (int(below[-1]) if below.size else 0, t90)
            else:
                start = starts[j]
                if start is not None and t90 > start[1] and z[start[1]] >= 0.9 * RISE_SLACK:
                    t90 = start[1]
            if start is not None:
                rise = 1000.0 * max(0, t90 - start[0]) / SR
        body = mono[o : min(len(mono), o + int(ONSET_BODY_S * SR))]
        rms = float(np.sqrt(np.mean(body**2)))
        out.append((rise, 20.0 * np.log10(pk / rms) if rms > 0 else 0.0, start))
    return out


def transient_change(x: np.ndarray, y: np.ndarray, onsets: list[int]) -> dict:
    """What mastering did to the transients of ``x``: changes from ``x`` to ``y``.

    The crest figures are output against input. The rise time is split by
    cause: ``rise_change_*`` is the output against the input after the DC
    blocker alone, which is what the gain, the compressor and the limiter did
    to the attacks (gated), and ``rise_dc_*`` is the DC blocker against the
    input. The second is a linear 2.5 Hz filter; on some twenty of 417 clips it moves
    a crossing of the peak envelope by more than 1 ms, in both directions
    (-16.5 to +23.7 ms) and with the peak itself within 0.4 dB, which is the
    figure's sensitivity to a few degrees of phase under 20 Hz and not a
    slower attack. It is printed so that its size is on the table, not gated.
    """
    spans = attack_spans(x, onsets)
    ref = np.asarray(M.dc_block(np.asarray(x, dtype=np.float64), SR))
    fx, fr = onset_figures(x, spans), onset_figures(ref, spans)
    fy = onset_figures(y, spans, [f[2] for f in fr])
    fd = onset_figures(ref, spans, [f[2] for f in fx])
    out = {"crest_change_db": crest_db(y) - crest_db(x), "n_onsets": len(fx)}
    if fx and len(fx) == len(fy):
        att = np.array([b[1] - a[1] for a, b in zip(fx, fy)])
        out.update(attack_crest_change_db_med=float(np.median(att)), attack_crest_change_db_min=float(att.min()))
        for key, pairs in (("rise_change_ms", zip(fr, fy)), ("rise_dc_ms", zip(fx, fd))):
            rise = np.array([b[0] - a[0] for a, b in pairs])
            rise = rise[np.isfinite(rise)]
            if rise.size:
                out.update({f"{key}_med": float(np.median(rise)), f"{key}_min": float(rise.min()), f"{key}_max": float(rise.max())})
    return out


def run_presets(clips: dict[str, tuple[np.ndarray, dict | None]], keep: dict | None = None) -> dict:
    """One row per clip and preset. ``keep`` (name -> preset -> audio) collects the mastered roles."""
    rows: dict[str, dict] = {}
    for name, (x, spec) in clips.items():
        before = M.measure(x, SR)
        onsets = onset_table(x)
        row = {"kind": _kind(name, spec), "before": before, "tp_fft16_before": tp_fft_dbtp(x),
               "clicks_before": quality.dc_and_clicks(x, SR)["n_clicks"], "crest_before": crest_db(x),
               "background_before": M.background_dbfs(x, SR), "presets": {}}
        for preset in PRESETS:
            y, rep = M.master(x, preset, SR)
            row["presets"][preset] = {
                "mode": rep["mode"], "lufs": rep["lufs"], "momentary": rep["momentary_max_lufs"],
                "error_lu": rep["error_lu"], "on_target": rep["on_target"], "reached": rep.get("reached"),
                "limited_by": rep["limited_by"],
                "gain_db": rep["gain_db"], "gr_db": rep["gain_reduction_db"], "comp_db": rep.get("compression_db", 0.0),
                "trim_db": rep["trim_db"],
                "passes": rep["passes"], "tp": rep["true_peak_dbtp"], "tp_fft16": tp_fft_dbtp(y),
                "ceiling": rep["ceiling_dbtp"],
                "clicks": quality.dc_and_clicks(y, SR)["n_clicks"],
                "clicks_added": clicks_added(x, y),
                "dtype_ok": bool(y.dtype == x.dtype and y.shape == x.shape),
                "mean": float(np.asarray(y, dtype=np.float64).mean()) if y.size else 0.0,
                "background": rep.get("background_dbfs"),
                **transient_change(x, y, onsets),
            }
            if keep is not None and spec is None:
                keep.setdefault(name, {})[preset] = y
        rows[name] = row
    return rows


def _spread(v: list[float]) -> tuple[float, float, float]:
    a = np.array([u for u in v if u is not None and np.isfinite(u)])
    return float(a.min()), float(a.max()), float(a.std())


# Gates on what mastering may do to a transient (see transient_table).
RISE_MAX_MS = 1.0  # the attacks of a clip may not get slower by more than this (median 10-90 % rise time over its onsets)
ATTACK_CREST_MIN_DB = -6.0  # no attack of a one-shot may lose more against its own 400 ms than the limiter's allowance
# ... and none of a programme more than the chain can take off at all (compressor plus limiter: a gate on the
# chain doing no more than it says, not a statement that such a loss is harmless; the clips over 6 dB are listed).
PROGRAMME_ATTACK_CREST_MIN_DB = -(M.DEFAULT_COMPRESSOR.max_db + 6.0)
MEAN_MAX = 1e-3  # the audit's limit on the mean of a file
REFDIST_TOL = 0.10  # a role's refdist signal score may not get worse by more than this (1.0 = the real-vs-real floor)
BED_PRE_MARGIN_DB = 3.0  # the default bed before the first event stays this far under eval_noise's limit


def _live(rows: dict, preset: str, kind: str | None = None) -> list[tuple[str, dict]]:
    return [(n, r["presets"][preset]) for n, r in rows.items()
            if (kind is None or r["kind"] == kind) and r["presets"][preset]["mode"] in ("integrated", "momentary")]


def preset_tables(rows: dict) -> tuple[str, list[str]]:
    lines, problems = [], []
    kinds = ("bed", "mix", "space", "role")
    b_int = {k: [r["before"]["integrated_lufs"] for r in rows.values() if r["kind"] == k] for k in kinds}
    b_mom = {k: [r["before"]["momentary_max_lufs"] for r in rows.values() if r["kind"] == k] for k in kinds}
    over = sum(r["tp_fft16_before"] > -1.0 for r in rows.values())
    lines.append(f"before mastering: {len(rows)} clips, {over} above -1 dBTP (16x FFT meter), "
                 f"worst {max(r['tp_fft16_before'] for r in rows.values()):+.2f} dBTP")
    for k in kinds:
        if b_int[k]:
            lo, hi, sd = _spread(b_int[k])
            mlo, mhi, msd = _spread(b_mom[k])
            lines.append(f"  {k:<5} n={len(b_int[k]):<4} integrated {lo:6.1f} .. {hi:6.1f} LUFS (range {hi - lo:4.1f}, sd {sd:4.2f})"
                         f"   max momentary {mlo:6.1f} .. {mhi:6.1f} (range {mhi - mlo:4.1f}, sd {msd:4.2f})")
    lines.append("")
    lines.append("on target = loudness within 0.2 LU of the target ('loud'), or, for a one-shot, true peak at the ceiling with")
    lines.append("the limiting allowance used ('peak'); 'short' = neither, with limited_by naming the measured stop.")
    head = (f"{'preset':<10}{'kind':<6}{'n':>4} {'mode i/m':>9} {'on target':>10} {'loud':>5} {'peak':>5} {'short':>6} {'|err| med':>10} "
            f"{'err min':>8} {'comp max':>9} {'GR max':>7} {'TP max':>8} {'margin':>7} {'clicks+':>8}")
    lines += [head, "-" * len(head)]
    comp_cap = M.DEFAULT_COMPRESSOR.max_db
    for preset in PRESETS:
        pr = M.PRESETS[preset]
        for k in kinds:
            live = _live(rows, preset, k)
            if not live:
                continue
            ps = [p for _, p in live]
            n_int = sum(p["mode"] == "integrated" for p in ps)
            errs = np.array([p["error_lu"] for p in ps])
            loud = sum(p["reached"] == "loudness" for p in ps)
            peak = sum(p["reached"] == "peak" for p in ps)
            tp_max = max(p["tp_fft16"] for p in ps)
            lines.append(
                f"{preset:<10}{k:<6}{len(ps):>4} {f'{n_int}/{len(ps) - n_int}':>9} {f'{loud + peak}/{len(ps)}':>10} {loud:>5} {peak:>5} "
                f"{len(ps) - loud - peak:>6} {np.median(np.abs(errs)):>10.2f} {errs.min():>8.2f} "
                f"{max(p['comp_db'] for p in ps):>9.2f} {max(p['gr_db'] for p in ps):>7.2f} {tp_max:>8.2f} {pr.ceiling_dbtp - tp_max:>7.2f} "
                f"{sum(p['clicks_added'] for p in ps):>8}"
            )
            # -- gates
            for r_name, p in live:
                r = rows[r_name]
                tag = f"{preset} {r_name}"
                programme = p["mode"] == "integrated"
                if p["tp_fft16"] > p["ceiling"] + 1e-6:
                    problems.append(f"{tag}: true peak {p['tp_fft16']:+.3f} dBTP over the {p['ceiling']:g} ceiling (16x FFT meter)")
                if p["clicks_added"] > 0:
                    problems.append(f"{tag}: {p['clicks_added']} clicks added (raw count {r['clicks_before']} -> {p['clicks']})")
                if not p["dtype_ok"]:
                    problems.append(f"{tag}: shape or dtype changed")
                gr_cap = pr.programme_max_gr_db if programme else pr.max_gr_db
                if p["gr_db"] > gr_cap + 1e-6:
                    problems.append(f"{tag}: limiter reduction {p['gr_db']:.2f} dB over the {gr_cap:g} dB allowance ({p['mode']})")
                if p["comp_db"] > (comp_cap if programme else 0.0) + 1e-6:
                    problems.append(f"{tag}: compressor reduction {p['comp_db']:.2f} dB ({p['mode']})")
                if p["error_lu"] > 0.2:
                    problems.append(f"{tag}: {p['error_lu']:+.2f} LU over the target")
                if p["limited_by"] == "passes" or (p["limited_by"] is None and abs(p["error_lu"]) > 0.2):
                    problems.append(f"{tag}: {p['error_lu']:+.2f} LU from target with no cap in the way ({p['mode']})")
                if p["reached"] == "peak" and (programme or p["tp"] < p["ceiling"] - 0.3 or p["limited_by"] != "ceiling"):
                    problems.append(f"{tag}: peak rule claimed with true peak {p['tp']:+.2f} dBTP, stopped by {p['limited_by']} ({p['mode']})")
                if p["on_target"] != (p["reached"] is not None) or (p["reached"] == "loudness") != (abs(p["error_lu"]) <= 0.2):
                    problems.append(f"{tag}: report inconsistent (reached {p['reached']}, error {p['error_lu']:+.2f}, on_target {p['on_target']})")
                if k == "bed" and p["reached"] != "loudness":
                    problems.append(f"{tag}: bed-only cue {p['error_lu']:+.2f} LU from target")
                if abs(p["mean"]) > MEAN_MAX:
                    problems.append(f"{tag}: mean {p['mean']:+.1e} after mastering (limit {MEAN_MAX:g})")
                if p.get("rise_change_ms_med", 0.0) > RISE_MAX_MS:
                    problems.append(f"{tag}: attacks slower by {p['rise_change_ms_med']:+.2f} ms (median rise time; limit {RISE_MAX_MS:g})")
                lost_max = PROGRAMME_ATTACK_CREST_MIN_DB if programme else ATTACK_CREST_MIN_DB
                if p.get("attack_crest_change_db_min", 0.0) < lost_max:
                    problems.append(f"{tag}: an attack lost {-p['attack_crest_change_db_min']:.2f} dB against its 400 ms "
                                    f"(limit {-lost_max:g}, {p['mode']})")
    lines.append("")
    lines.append(f"programme clips with an attack that lost more than {-ATTACK_CREST_MIN_DB:g} dB against its 400 ms "
                 f"(compressor and limiter together; gated at {-PROGRAMME_ATTACK_CREST_MIN_DB:g}):")
    for preset in PRESETS:
        hit = sorted(((p["attack_crest_change_db_min"], n) for n, p in _live(rows, preset)
                      if p["mode"] == "integrated" and p.get("attack_crest_change_db_min", 0.0) < ATTACK_CREST_MIN_DB))
        lines.append(f"  {preset:<10}{len(hit):>3}" + ("  " + ", ".join(f"{n} {c:+.2f}" for c, n in hit[:8]) if hit else ""))
    return "\n".join(lines), problems


def stops_table(rows: dict) -> str:
    """Per preset: what stopped the clips that are under the loudness target, and by how much."""
    lines = ["clips under the loudness target, by what stopped them (limited_by; 'ceiling' one-shots at their peak rule count as on target):"]
    for preset in PRESETS:
        live = _live(rows, preset)
        by: dict[str, list[tuple[str, dict]]] = {}
        for n, p in live:
            if p["limited_by"] is not None:
                by.setdefault(p["limited_by"], []).append((n, p))
        if not by:
            lines.append(f"  {preset:<10} none")
        for name in sorted(by):
            e = np.array([p["error_lu"] for _, p in by[name]])
            worst = min(by[name], key=lambda t: t[1]["error_lu"])
            on = sum(p["on_target"] for _, p in by[name])
            lines.append(f"  {preset:<10} {name:<16}{len(by[name]):>4}/{len(live)} (on target by the peak rule: {on}): under by median {-np.median(e):.1f} LU, "
                         f"p90 {-np.percentile(e, 10):.1f}, worst {-e.min():.1f} ({worst[0]})")
    return "\n".join(lines)


def transient_table(rows: dict) -> str:
    """What mastering did to the transients: crest factor, per-onset attack crest, rise time, clicks."""
    lines = ["transients, output against input (crest: peak / RMS of the clip, dB; attack: an onset's peak over the RMS of its 400 ms;",
             "rise: change of the 10-90 % time of the onsets, timed from where the input's attack starts, median over the clips of",
             "each clip's median, and the slowest single onset, for the dynamics (against the input after the DC blocker; gated)",
             "and, 'DC', for the DC blocker alone (against the input; a phase turn under 20 Hz, not gated);",
             "negative crest = peaks taken down relative to the body):",
             f"  {'preset':<10}{'kind':<6}{'n':>4}{'crest med':>10}{'crest min':>10}{'attack med':>11}{'attack min':>11}"
             f"{'onsets':>7}{'rise med ms':>14}{'rise max ms':>14}{'DC med ms':>11}{'DC max ms':>11}{'clicks+':>8}"]
    for preset in PRESETS:
        for k in ("bed", "mix", "space", "role"):
            ps = [p for _, p in _live(rows, preset, k)]
            if not ps:
                continue
            crest = np.array([p["crest_change_db"] for p in ps])
            att = [p["attack_crest_change_db_med"] for p in ps if "attack_crest_change_db_med" in p]
            att_min = [p["attack_crest_change_db_min"] for p in ps if "attack_crest_change_db_min" in p]
            rise = [p["rise_change_ms_med"] for p in ps if "rise_change_ms_med" in p] or [float("nan")]
            hi = [p["rise_change_ms_max"] for p in ps if "rise_change_ms_max" in p] or [float("nan")]
            dc = [p["rise_dc_ms_med"] for p in ps if "rise_dc_ms_med" in p] or [float("nan")]
            dc_hi = [p["rise_dc_ms_max"] for p in ps if "rise_dc_ms_max" in p] or [float("nan")]
            lines.append(f"  {preset:<10}{k:<6}{len(ps):>4}{np.median(crest):>+10.2f}{crest.min():>+10.2f}"
                         + (f"{np.median(att):>+11.2f}{min(att_min):>+11.2f}{sum(p['n_onsets'] for p in ps):>7}"
                            f"{np.median(rise):>+14.3f}{max(hi):>+14.3f}{np.median(dc):>+11.3f}{max(dc_hi):>+11.3f}"
                            if att else f"{'-':>11}{'-':>11}{0:>7}{'-':>14}{'-':>14}{'-':>11}{'-':>11}")
                         + f"{sum(p['clicks_added'] for p in ps):>8}")
    return "\n".join(lines)


def refdist_table(clips: dict, kept: dict) -> tuple[str, list[str], dict]:
    """``orb.eval.refdist`` signal score of every role with a referent, before and after each preset.

    The score is a distance to real recordings in units of the real-vs-real
    floor (lower is closer); clips are brought to unit RMS before analysis, so
    a plain gain does not move it and only the dynamics do.
    """
    try:
        store = refdist.get_store()
    except (OSError, ValueError, KeyError, RuntimeError) as e:
        return f"  reference cache not available ({type(e).__name__}): skipped", [], {}
    by_role: dict[str, list[str]] = {}
    for n, (_, spec) in clips.items():
        if spec is None:
            by_role.setdefault(n[len("role/"):].split("#")[0], []).append(n)

    def score(role: str, audio: list[np.ndarray]) -> float | None:
        try:
            d = refdist.distance(audio, role, SR, store)
        except KeyError:
            return None
        s = d.get("combined", {}).get("score") if d.get("match") != "none" else None
        return None if s is None or not np.isfinite(s) else float(s)

    detail: dict = {}
    for role, names in by_role.items():
        base = score(role, [clips[n][0] for n in names])
        if base is None:
            continue
        detail[role] = {"before": base}
        for preset in PRESETS:
            if all(n in kept and preset in kept[n] for n in names):
                detail[role][preset] = score(role, [kept[n][preset] for n in names])
    lines = [f"  {len(detail)} of {len(by_role)} roles have a referent; score before: median "
             f"{np.median([d['before'] for d in detail.values()]):.3f}" if detail else "  no role has a referent in this cache",
             f"  {'preset':<10}{'median after':>13}{'mean change':>13}{'worse > 0.02':>14}{'better > 0.02':>15}{'worst change':>14}  role"]
    problems = []
    for preset in PRESETS:
        ch = [(d[preset] - d["before"], role) for role, d in detail.items() if d.get(preset) is not None]
        if not ch:
            continue
        v = np.array([c for c, _ in ch])
        worst = max(ch)
        lines.append(f"  {preset:<10}{np.median([detail[r][preset] for _, r in ch]):>13.3f}{v.mean():>+13.4f}{int((v > 0.02).sum()):>14}"
                     f"{int((v < -0.02).sum()):>15}{worst[0]:>+14.3f}  {worst[1]}")
        for c, role in ch:
            if c > REFDIST_TOL:
                problems.append(f"refdist under {preset}: {role} score {detail[role]['before']:.3f} -> {detail[role][preset]:.3f} "
                                f"(worse by {c:.3f}, tolerance {REFDIST_TOL:g})")
    return "\n".join(lines), problems, detail


def chain_table(rows: dict, clips: dict) -> str:
    """Programme cues of the suite: the limiter alone against the compressor ahead of it."""
    lines = ["suite cues matched on integrated loudness, mixes and cues in a space: limiter alone / with the compressor (the chain):"]
    for preset in PRESETS:
        names = [n for n, r in rows.items() if r["kind"] in ("mix", "space") and r["presets"][preset]["mode"] == "integrated"]
        ps = [rows[n]["presets"][preset] for n in names]
        if not ps:
            continue
        alone = [M.master(clips[n][0], preset, SR, compressor=None)[1] for n in names]
        lines.append(f"  {preset:<10} limiter alone: {sum(r['on_target'] for r in alone)}/{len(names)} on target, worst {min(r['error_lu'] for r in alone):+.2f} LU"
                     f" | chain: {sum(p['on_target'] for p in ps)}/{len(names)}, worst {min(p['error_lu'] for p in ps):+.2f} LU, "
                     f"compressor up to {max(p['comp_db'] for p in ps):.1f} dB, limiter up to {max(p['gr_db'] for p in ps):.1f} dB")
    return "\n".join(lines)


def space_table(rows: dict, clips: dict, preset: str = "streaming") -> str:
    """Cues in a space, one line each: the tail is part of what is mastered."""
    lines = [f"cues in a space under {preset} (length is the rendered cue, tail included; the Spec says 8.0 s):",
             f"  {'cue':<28}{'len s':>7}{'peak':>7}{'TP in':>8}{'mode':>11}{'gain':>7}{'comp':>6}{'GR':>6}{'LUFS':>8}{'max M':>8}{'err':>7}{'TP out':>8}"
             f"{'crest':>7}{'mean':>9}  stopped by"]
    for n, r in rows.items():
        if r["kind"] != "space":
            continue
        x, p = clips[n][0], r["presets"][preset]
        lines.append(f"  {n[len('suite/'):]:<28}{x.shape[0] / SR:>7.2f}{float(np.abs(x).max()):>7.3f}{r['tp_fft16_before']:>8.2f}"
                     f"{p['mode']:>11}{p['gain_db']:>+7.1f}{p['comp_db']:>6.2f}{p['gr_db']:>6.2f}{p['lufs']:>8.2f}{p['momentary']:>8.2f}"
                     f"{p['error_lu']:>+7.2f}{p['tp_fft16']:>8.2f}{p['crest_change_db']:>+7.2f}{p['mean']:>+9.0e}  {p['limited_by'] or '-'}")
    return "\n".join(lines)


def one_shot_rule_table() -> str:
    """What "on target" means for a 0.3 s one-shot, per preset (stated, then checked on two synthetic ones)."""
    n = int(0.3 * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(0)
    burst = (rng.standard_normal(n) * np.hanning(n) * 0.2)[:, None].repeat(2, axis=1)  # dense: reaches the loudness
    click = np.zeros((n, 2))
    click[480:960] = (0.5 * np.exp(-t[:480] / 0.002) * np.sin(2 * np.pi * 2500 * t[:480]))[:, None]  # sparse: stops at the peak
    lines = ["a 0.3 s one-shot is on target when its loudest 400 ms is at the target (read as if followed by silence), or, when its peak",
             "gets to the ceiling first, when its true peak is at the ceiling with the limiter's allowance used; never over either:",
             f"  {'preset':<10}{'max momentary':>14}{'or true peak':>13}{'limiter up to':>14}   {'noise burst':>24}   {'10 ms click':>24}"]
    for preset in PRESETS:
        pr = M.PRESETS[preset]
        cells = []
        for x in (burst, click):
            _, rep = M.master(x, preset, SR)
            cells.append(f"{rep['momentary_max_lufs']:6.1f} LUFS {rep['true_peak_dbtp']:+5.1f} dBTP {str(rep['reached']):<8}")
        lines.append(f"  {preset:<10}{pr.target_lufs:>9.0f} LUFS{pr.ceiling_dbtp:>8.0f} dBTP{pr.max_gr_db:>11.0f} dB   {cells[0]}   {cells[1]}")
    return "\n".join(lines)


# -- part 4: noise under mastering --------------------------------------------


def noise_under_mastering(clips: dict[str, tuple[np.ndarray, dict | None]]) -> tuple[str, list[str], dict]:
    """``eval_noise.check_targets`` on the mastered suite, float and 16-bit."""
    suite = {n[len("suite/"):]: (x, s) for n, (x, s) in clips.items() if s is not None}
    specs = {n: s for n, (_, s) in suite.items()}

    def measure(audio_of) -> dict:
        res = {}
        for name, (x, spec) in suite.items():
            y = audio_of(name, x)
            res[name] = {**eval_noise.metrics(y, y, spec, passes(audit_waveform(y, SR))), "texture_used": spec["texture"]}
        return res

    def default_bed_pre(res: dict) -> list[float]:
        # The cues eval_noise holds to its pre-roll limit: a bed at the default level under events.
        return [r["pre_db"] for n, r in res.items()
                if specs[n]["texture"] != "none" and specs[n]["events"] and specs[n].get("bed_db") is None and r["pre_db"] is not None]

    base = measure(lambda n, x: x)
    base_fail = set(eval_noise.check_targets(base, None, specs))
    # A cue in a space has to get under -90 dBFS somewhere. One that is still
    # sounding when the file ends does that only inside its closing fade: the
    # render without its last 100 ms fails the same check before any
    # mastering. Lifting such a cue lifts the fade with it, and what then
    # fails is the length of the render, not the mastering: listed, not gated.
    cut = int(0.1 * SR)
    fade_only = set()
    for name, (x, spec) in suite.items():
        r = base[name]
        if r.get("min_db") is not None and r["min_db"] <= -90 and len(x) > 4 * cut:
            short = eval_noise.metrics(x[:-cut], x[:-cut], spec, True)
            if short.get("min_db") is not None and short["min_db"] > -90:
                fade_only.add(name)

    def split(fails: set[str]) -> tuple[set[str], set[str]]:
        cutoff = {f for f in fails if "never quieter" in f and f.split(":")[0] in fade_only}
        return fails - cutoff, cutoff

    limit = eval_noise.DEFAULT_BED_PRE_MAX_DB
    lines = [f"default bed before the first event, unmastered: max {max(default_bed_pre(base)):.1f} dBFS (limit {limit:g}; "
             f"mastering must leave {BED_PRE_MARGIN_DB:g} dB of margin)",
             f"{'preset':<10}{'gain dB (min..max)':>20}{'bed pre max':>13}{'margin':>8}{'held by floor':>15}{'no-bed floor max':>18}{'float fails':>13}"
             f"{'16-bit':>8}{'16-bit fails':>14}{'dither floor':>14}"]
    problems: list[str] = []
    notes: list[str] = []
    detail: dict = {"unmastered": sorted(base_fail), "silent_only_in_the_closing_fade": sorted(fade_only)}
    for preset in PRESETS:
        mastered, gains, held = {}, [], 0
        for name, (x, _) in suite.items():
            y, rep = M.master(x, preset, SR)
            mastered[name] = y
            gains.append(rep["gain_db"])
            held += rep.get("limited_by") == "noise_floor"
        res = measure(lambda n, x: mastered[n])
        fails, cutoff = split(set(eval_noise.check_targets(res, None, specs)) - base_fail)
        dither = M.default_dither(preset)
        res16 = measure(lambda n, x: (M.quantize(mastered[n], 16, dither, seed=0) / 32767.0).astype(np.float32))
        fails16, cutoff16 = split(set(eval_noise.check_targets(res16, None, specs)) - base_fail)
        notes += [f"  {preset}: {f}" for f in sorted(cutoff)] + [f"  {preset}, 16-bit {dither}: {f}" for f in sorted(cutoff16 - cutoff)]
        bed_pre = default_bed_pre(res)
        nobed = [r["floor_db"] for n, r in res.items() if specs[n]["texture"] == "none"]
        nobed16 = [r["floor_db"] for n, r in res16.items() if specs[n]["texture"] == "none"]
        margin = limit - max(bed_pre)
        lines.append(f"{preset:<10}{f'{min(gains):+.1f} .. {max(gains):+.1f}':>20}{max(bed_pre):>13.1f}{margin:>8.1f}{held:>15}{max(nobed):>18.1f}"
                     f"{len(fails):>13}{dither:>8}{len(fails16):>14}{max(nobed16):>14.1f}")
        detail[preset] = {"float": sorted(fails), "pcm16": sorted(fails16), "bed_pre_max_db": max(bed_pre), "bed_pre_margin_db": margin}
        problems += [f"noise under {preset}: {f}" for f in sorted(fails)]
        problems += [f"noise under {preset}, 16-bit {dither}: {f}" for f in sorted(fails16 - fails)]
        if margin < BED_PRE_MARGIN_DB:
            problems.append(f"noise under {preset}: bed before the first event at {max(bed_pre):.1f} dBFS, {margin:.1f} dB under the limit "
                            f"(want {BED_PRE_MARGIN_DB:g})")
    lines.append(f"cues in a space that are under -90 dBFS only inside their closing fade (still sounding when the file ends): "
                 f"{', '.join(sorted(fade_only)) or 'none'}")
    if notes:
        lines.append("  lifted with their fade, not counted against the mastering:")
        lines += notes
    detail["not_gated"] = notes
    return "\n".join(lines), problems, detail


def dither_figures() -> dict:
    """Level of the dither on digital silence and on a -80 dBFS fade, 16-bit."""
    out = {}
    silence = np.zeros((SR, 2))
    t = np.arange(SR) / SR
    quiet = 10 ** (-80 / 20) * np.sin(2 * np.pi * 1000 * t)  # 3 LSB peak
    for name in ("none", "tpdf", "shaped"):
        q = M.quantize(silence, 16, name, seed=0) / 32767.0
        rms = float(np.sqrt(np.mean(q**2)))
        e = M.quantize(quiet, 16, name, seed=0) / 32767.0 - quiet
        P = np.abs(np.fft.rfft(e * np.hanning(SR))) ** 2
        # distortion: the error's energy at the tone's odd harmonics, against the error's total
        harm = sum(P[k - 2 : k + 3].sum() for k in (3000, 5000, 7000, 9000))
        out[name] = {
            "silence_rms_dbfs": 20 * np.log10(rms) if rms > 0 else float("-inf"),
            "error_rms_dbfs": float(20 * np.log10(np.sqrt(np.mean(e**2)))),
            "harmonics_share_db": float(10 * np.log10(harm / P.sum() + 1e-30)),
            "deterministic": bool(np.array_equal(M.quantize(quiet, 16, name, seed=3), M.quantize(quiet, 16, name, seed=3))),
        }
    return out


def pack_case() -> dict:
    """``master_set`` keeps the levels of a set relative to each other."""
    clips = [quality.render_role(r, 0) for r in ("ui_pop", "click", "impact", "bell", "whoosh")]
    scaled = [c * g for c, g in zip(clips, (1.0, 0.5, 1.0, 0.35, 0.7))]
    out, rep = M.master_set(scaled, "game", SR)
    before = [M.measure(c)["momentary_max_lufs"] for c in scaled]
    after = [M.measure(c)["momentary_max_lufs"] for c in out]
    rel_b = np.array(before) - max(before)
    rel_a = np.array(after) - max(after)
    # The same set under every preset: the anchor is on target or the report names the stop, never over.
    presets = {}
    for preset in PRESETS:
        o, r = M.master_set(scaled, preset, SR)
        presets[preset] = {"error_lu": r["error_lu"], "reached": r["reached"], "limited_by": r["limited_by"], "gain_db": r["gain_db"],
                           "trim_db": r["trim_db"], "passes": r["passes"], "drift_lu": r["level_drift_lu"],
                           "gr_max": max(c["gain_reduction_db"] for c in r["clips"]),
                           "tp_margin": M.PRESETS[preset].ceiling_dbtp - max(tp_fft_dbtp(c) for c in o)}
    return {"gain_db": rep["gain_db"], "limited_by": rep["limited_by"], "level_drift_lu": rep["level_drift_lu"],
            "trim_db": rep["trim_db"], "reached": rep["reached"], "presets": presets,
            "anchor_error_lu": rep["error_lu"], "relative_before": [round(float(v), 2) for v in rel_b],
            "relative_after": [round(float(v), 2) for v in rel_a],
            "max_relative_change_lu": float(np.abs(rel_a - rel_b).max()),
            "tp_max_fft16": max(tp_fft_dbtp(c) for c in out)}


# -- main ----------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="suite + 12 roles x 1 seed")
    ap.add_argument("--json", default=None, help="write the raw measurements here")
    args = ap.parse_args()
    problems: list[str] = []

    print("== meter: signals with known answers")
    cases = meter_cases()
    for c in cases:
        print(f"  {'ok ' if c['ok'] else 'BAD'} {c['name']:<58} {c['got']:9.3f}  want {c['want']:8.3f} ({c['tol']})")
        if not c["ok"]:
            problems.append(f"meter: {c['name']}: {c['got']:.3f}, want {c['want']:.3f} ({c['tol']})")
    under = tp_underread(60 if args.quick else 400)
    print("\n== true peak: worst under-read over random sines (dB; analytic peak is 0)")
    print(f"  {'band':<14}{'4x':>9}{'8x':>9}{'16x':>9}{'16x FFT':>9}")
    for band, w in under.items():
        print(f"  {band:<14}{w['4']:>9.3f}{w['8']:>9.3f}{w['16']:>9.3f}{w['fft16']:>9.3f}")
    if under["0.25-0.40 fs"]["8"] < -0.12 or under["<= 0.25 fs"]["4"] < -0.2:
        problems.append(f"true peak under-read larger than the stated bound: {under}")

    print("\n== limiter: sines 6 dB into a -1 dBTP ceiling")
    lim = limiter_cases()
    print(f"  {'':<10}{'steady THD+N':>13}{'GR':>7}{'TP 16x':>8}{'clicks+':>8}   {'stepped THD+N':>14}{'(input)':>9}{'GR':>7}{'TP 16x':>8}{'clicks+':>8}")
    for f in (50.0, 1000.0, 10000.0):
        s, d = lim["steady"][f], lim["stepped"][f]
        print(f"  {f:>7.0f} Hz{s['thdn_db']:>13.1f}{s['gr_db']:>7.2f}{s['tp_fft16']:>8.2f}{s['clicks']:>8}   "
              f"{d['thdn_db']:>14.1f}{d['thdn_in_db']:>9.1f}{d['gr_db']:>7.2f}{d['tp_fft16']:>8.2f}{d['clicks']:>8}")
        if s["thdn_db"] > -80.0:
            problems.append(f"limiter: steady {f:g} Hz THD+N {s['thdn_db']:.1f} dB (target <= -80)")
        for tag, r in (("steady", s), ("stepped", d)):
            if r["tp_fft16"] > -1.0 + 1e-6:
                problems.append(f"limiter: {tag} {f:g} Hz true peak {r['tp_fft16']:+.3f} dBTP over the ceiling")
            if r["clicks"] > 0:
                problems.append(f"limiter: {tag} {f:g} Hz added {r['clicks']} clicks")
    print(f"  transparent under the ceiling (same array back): {lim['transparent_same_array']}")
    print(f"  one hit ({lim['hit_gr_db']:.1f} dB reduction): samples away from it changed by at most "
          f"{lim['untouched_far_from_peak_max_abs_diff']:.1e}; peak moved {lim['peak_shift_samples']} samples; same shape {lim['same_shape']}")
    if not lim["transparent_same_array"] or lim["untouched_far_from_peak_max_abs_diff"] > 1e-9:
        problems.append("limiter: not transparent where no reduction is needed")
    if lim["peak_shift_samples"] != 0 or not lim["same_shape"]:
        problems.append("limiter: output not aligned with the input")

    print("\n== dither, 16-bit")
    dith = dither_figures()
    print(f"  {'':<8}{'on silence':>12}{'error on a -80 dBFS tone':>26}{'harmonics / error':>19}{'by seed':>9}")
    for name, d in dith.items():
        sil = "   exact 0" if not np.isfinite(d["silence_rms_dbfs"]) else f"{d['silence_rms_dbfs']:10.1f}"
        print(f"  {name:<8}{sil:>12}{d['error_rms_dbfs']:>26.1f}{d['harmonics_share_db']:>19.1f}{str(d['deterministic']):>9}")
    for name in ("tpdf", "shaped"):
        if dith[name]["silence_rms_dbfs"] > -90.0:
            problems.append(f"dither {name}: {dith[name]['silence_rms_dbfs']:.1f} dBFS on silence, above the -90 dBFS noise gate")
        if not dith[name]["deterministic"]:
            problems.append(f"dither {name}: not deterministic by seed")

    print("\n== rendering the corpus")
    clips = corpus(args.quick)
    print(f"  {len(clips)} clips")

    pl = pyloudnorm_check({n: x for n, (x, s) in clips.items() if s is not None})
    print("\n== meter against pyloudnorm (integrated, the suite)")
    if pl is None:
        print("  pyloudnorm not installed: skipped")
    else:
        print(f"  {pl['n']} cues: mean |diff| {pl['mean_abs_diff_lu']:.4f} LU, worst {pl['worst_diff_lu']:+.4f} LU ({pl['worst_cue']})")
        if abs(pl["worst_diff_lu"]) > 0.1:
            problems.append(f"meter differs from pyloudnorm by {pl['worst_diff_lu']:+.3f} LU on {pl['worst_cue']}")

    print("\n== presets")
    print(one_shot_rule_table())
    print()
    kept: dict = {}
    rows = run_presets(clips, kept)
    table, probs = preset_tables(rows)
    print(table)
    problems += probs
    print()
    print(stops_table(rows))
    print()
    print(chain_table(rows, clips))
    print()
    print(space_table(rows, clips))
    print()
    print(transient_table(rows))

    print("\n== distance to real recordings (orb.eval.refdist signal score, 3 seeds a role), before and after mastering")
    rtable, rprobs, rdetail = refdist_table(clips, kept)
    print(rtable)
    problems += rprobs
    del kept

    print("\n== pack mode (master_set, game preset, 5 one-shots at different levels)")
    pack = pack_case()
    print(f"  common gain {pack['gain_db']:+.2f} dB, anchor error {pack['anchor_error_lu']:+.2f} LU, stopped by {pack['limited_by']}")
    print(f"  levels relative to the loudest, before: {pack['relative_before']}")
    print(f"  levels relative to the loudest, after:  {pack['relative_after']}  (largest change {pack['max_relative_change_lu']:.2f} LU)")
    if pack["tp_max_fft16"] > -3.0 + 1e-6:
        problems.append(f"pack: true peak {pack['tp_max_fft16']:+.2f} dBTP over the game ceiling")
    if pack["max_relative_change_lu"] > 1.0:
        problems.append(f"pack: relative levels moved by {pack['max_relative_change_lu']:.2f} LU")
    print(f"  {'preset':<10}{'anchor err':>11}{'reached':>10}{'stopped by':>12}{'gain':>8}{'trim':>8}{'passes':>7}{'GR max':>8}{'drift':>7}{'TP margin':>10}")
    for preset, r in pack["presets"].items():
        print(f"  {preset:<10}{r['error_lu']:>+11.2f}{str(r['reached']):>10}{str(r['limited_by']):>12}{r['gain_db']:>+8.2f}{r['trim_db']:>+8.3f}"
              f"{r['passes']:>7}{r['gr_max']:>8.2f}{r['drift_lu']:>7.2f}{r['tp_margin']:>10.2f}")
        if r["error_lu"] > 0.2 or r["tp_margin"] < -1e-6 or r["gr_max"] > M.SET_MAX_GR_DB + 1e-6:
            problems.append(f"pack under {preset}: anchor {r['error_lu']:+.2f} LU, true peak margin {r['tp_margin']:.2f} dB, reduction {r['gr_max']:.2f} dB")
        if r["limited_by"] == "passes" or (r["limited_by"] is None) != (abs(r["error_lu"]) <= 0.2):
            problems.append(f"pack under {preset}: anchor {r['error_lu']:+.2f} LU from target, stopped by {r['limited_by']}")

    print("\n== noise targets (eval_noise.check_targets) on the mastered suite; failures the unmastered suite does not have")
    ntable, nprobs, ndetail = noise_under_mastering(clips)
    print(ntable)
    for preset in PRESETS:
        for f in ndetail[preset]["float"]:
            print(f"  {preset}: {f}")
        for f in sorted(set(ndetail[preset]["pcm16"]) - set(ndetail[preset]["float"])):
            print(f"  {preset} (16-bit): {f}")
    problems += nprobs

    if args.json:
        Path(args.json).write_text(json.dumps(
            {"meter": cases, "tp_underread": under, "limiter": {k: (v if not isinstance(v, dict) else {str(a): b for a, b in v.items()}) for k, v in lim.items()},
             "dither": dith, "pyloudnorm": pl, "pack": pack, "noise": ndetail, "refdist": rdetail,
             "rows": {n: {**r, "before": {k: (v if np.isfinite(v) else None) for k, v in r["before"].items()}} for n, r in rows.items()}},
            indent=1, default=lambda o: None if isinstance(o, float) and not np.isfinite(o) else float(o)))

    print()
    if problems:
        print(f"targets: {len(problems)} FAILED")
        for p in problems[:60]:
            print("  " + p)
        if len(problems) > 60:
            print(f"  ... and {len(problems) - 60} more")
        return 1
    print("targets: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
