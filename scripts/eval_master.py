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
3. **Presets** over the 38-cue noise suite and every role x 3 seeds: loudness
   error by mode, true peak against the ceiling read by an independent meter
   (16x FFT interpolation, not the limiter's own filter), gain reduction,
   clicks added, loudness spread before and after.
4. **Noise under mastering**: the noise suite's own targets
   (``eval_noise.check_targets``) on the mastered cues, as float and as the
   16-bit file with the preset's dither.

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
from orb.eval import quality  # noqa: E402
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


def run_presets(clips: dict[str, tuple[np.ndarray, dict | None]]) -> dict:
    rows: dict[str, dict] = {}
    for name, (x, spec) in clips.items():
        before = M.measure(x, SR)
        row = {"kind": _kind(name, spec), "before": before, "tp_fft16_before": tp_fft_dbtp(x),
               "clicks_before": quality.dc_and_clicks(x, SR)["n_clicks"], "presets": {}}
        for preset in PRESETS:
            y, rep = M.master(x, preset, SR)
            row["presets"][preset] = {
                "mode": rep["mode"], "lufs": rep["lufs"], "momentary": rep["momentary_max_lufs"],
                "error_lu": rep["error_lu"], "on_target": rep["on_target"], "limited_by": rep["limited_by"],
                "gain_db": rep["gain_db"], "gr_db": rep["gain_reduction_db"], "trim_db": rep["trim_db"],
                "passes": rep["passes"], "tp": rep["true_peak_dbtp"], "tp_fft16": tp_fft_dbtp(y),
                "ceiling": rep["ceiling_dbtp"],
                "clicks": quality.dc_and_clicks(y, SR)["n_clicks"],
                "clicks_added": clicks_added(x, y),
                "dtype_ok": bool(y.dtype == x.dtype and y.shape == x.shape),
            }
        rows[name] = row
    return rows


def _spread(v: list[float]) -> tuple[float, float, float]:
    a = np.array([u for u in v if u is not None and np.isfinite(u)])
    return float(a.min()), float(a.max()), float(a.std())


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
    head = (f"{'preset':<10}{'kind':<6}{'n':>4} {'mode i/m':>9} {'on target':>10} {'capped':>7} {'|err| med':>10} {'|err| max':>10} "
            f"{'err min':>8} {'GR max':>7} {'TP max':>8} {'margin':>7} {'spread':>14} {'clicks+':>8}")
    lines += [head, "-" * len(head)]
    for preset in PRESETS:
        for k in kinds:
            rs = [r for r in rows.values() if r["kind"] == k]
            if not rs:
                continue
            ps = [r["presets"][preset] for r in rs]
            live = [p for p in ps if p["mode"] in ("integrated", "momentary")]
            n_int = sum(p["mode"] == "integrated" for p in live)
            errs = np.array([p["error_lu"] for p in live])
            capped = sum(p["limited_by"] is not None for p in live)
            on = sum(p["on_target"] for p in live)
            tp_max = max(p["tp_fft16"] for p in live)
            ceiling = live[0]["ceiling"]
            prog = [(p["lufs"] if p["mode"] == "integrated" else p["momentary"]) for p in live]
            lo, hi, sd = _spread(prog)
            added = sum(p["clicks_added"] for p in ps)
            lines.append(
                f"{preset:<10}{k:<6}{len(rs):>4} {f'{n_int}/{len(live) - n_int}':>9} {f'{on}/{len(live)}':>10} {capped:>7} "
                f"{np.median(np.abs(errs)):>10.2f} {np.abs(errs).max():>10.2f} {errs.min():>8.2f} "
                f"{max(p['gr_db'] for p in live):>7.2f} {tp_max:>8.2f} {ceiling - tp_max:>7.2f} "
                f"{f'{hi - lo:.1f} sd {sd:.2f}':>14} {added:>8}"
            )
            # -- gates
            for r_name, r in ((n, r) for n, r in rows.items() if r["kind"] == k):
                p = r["presets"][preset]
                if p["mode"] not in ("integrated", "momentary"):
                    continue
                tag = f"{preset} {r_name}"
                if p["tp_fft16"] > p["ceiling"] + 1e-6:
                    problems.append(f"{tag}: true peak {p['tp_fft16']:+.3f} dBTP over the {p['ceiling']:g} ceiling (16x FFT meter)")
                if p["clicks_added"] > 0:
                    problems.append(f"{tag}: {p['clicks_added']} clicks added (raw count {r['clicks_before']} -> {p['clicks']})")
                if not p["dtype_ok"]:
                    problems.append(f"{tag}: shape or dtype changed")
                gr_cap = 6.0
                if p["gr_db"] > gr_cap + 1e-6:
                    problems.append(f"{tag}: gain reduction {p['gr_db']:.2f} dB over the {gr_cap:g} dB cap ({p['mode']})")
                if p["error_lu"] > 0.2:
                    problems.append(f"{tag}: {p['error_lu']:+.2f} LU over the target")
                if p["limited_by"] in (None, "passes") and abs(p["error_lu"]) > 0.2:
                    problems.append(f"{tag}: {p['error_lu']:+.2f} LU from target with no cap in the way ({p['mode']})")
                if k == "bed" and not p["on_target"]:
                    problems.append(f"{tag}: bed-only cue {p['error_lu']:+.2f} LU from target")
    return "\n".join(lines), problems


def long_mix_table(rows: dict, clips: dict) -> str:
    """Suite mixes matched on integrated loudness: who reaches the target, and what a higher cap costs."""
    lines = ["long suite mixes (matched on integrated loudness) against the gain-reduction cap:"]
    for preset in PRESETS:
        names = [n for n, r in rows.items() if r["kind"] == "mix" and r["presets"][preset]["mode"] == "integrated"]
        ps = [rows[n]["presets"][preset] for n in names]
        short = [n for n, p in zip(names, ps) if not p["on_target"]]
        lines.append(f"  {preset:<10} cap 6 dB: {len(names) - len(short)}/{len(names)} on target"
                     + (f", worst {min(p['error_lu'] for p in ps):+.2f} LU, gain up to {max(p['gain_db'] for p in ps):+.1f} dB" if ps else ""))
        for cap in (9.0, 12.0, 20.0):
            if not short:
                break
            reps = [M.master(clips[n][0], preset, SR, max_gr_db=cap)[1] for n in short]
            ok = sum(r["on_target"] for r in reps)
            lines.append(f"  {'':<10} cap {cap:g} dB on the {len(short)} short ones: {ok} on target, worst {min(r['error_lu'] for r in reps):+.2f} LU, "
                         f"gain up to {max(r['gain_db'] for r in reps):+.1f} dB, reduction up to {max(r['gain_reduction_db'] for r in reps):.1f} dB")
    return "\n".join(lines)


def space_table(rows: dict, clips: dict, preset: str = "streaming") -> str:
    """Cues in a space, one line each: the tail is part of what is mastered."""
    lines = [f"cues in a space under {preset} (length is the rendered cue, tail included; the Spec says 8.0 s):",
             f"  {'cue':<28}{'len s':>7}{'peak':>7}{'TP in':>8}{'mode':>11}{'gain':>7}{'GR':>6}{'LUFS':>8}{'max M':>8}{'err':>7}{'TP out':>8}  stopped by"]
    for n, r in rows.items():
        if r["kind"] != "space":
            continue
        x, p = clips[n][0], r["presets"][preset]
        lines.append(f"  {n[len('suite/'):]:<28}{x.shape[0] / SR:>7.2f}{float(np.abs(x).max()):>7.3f}{r['tp_fft16_before']:>8.2f}"
                     f"{p['mode']:>11}{p['gain_db']:>+7.1f}{p['gr_db']:>6.2f}{p['lufs']:>8.2f}{p['momentary']:>8.2f}"
                     f"{p['error_lu']:>+7.2f}{p['tp_fft16']:>8.2f}  {p['limited_by'] or '-'}")
    return "\n".join(lines)


def shortfall_table(rows: dict) -> str:
    """Where the one-shot policy leaves a sound under the target, per preset."""
    lines = ["one-shots stopped by the 6 dB gain-reduction cap (matched on max momentary):"]
    for preset in PRESETS:
        ps = [(n, r["presets"][preset]) for n, r in rows.items()]
        cap = [(n, p) for n, p in ps if p["limited_by"] is not None]
        if not cap:
            lines.append(f"  {preset:<10} none")
            continue
        e = np.array([p["error_lu"] for _, p in cap])
        worst = min(cap, key=lambda t: t[1]["error_lu"])
        lines.append(f"  {preset:<10} {len(cap):>3}/{len(ps)} capped: shortfall median {np.median(e):+.1f} LU, "
                     f"p10 {np.percentile(e, 10):+.1f}, worst {e.min():+.1f} ({worst[0]})")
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

    base = measure(lambda n, x: x)
    base_fail = set(eval_noise.check_targets(base, None, specs))
    lines = [f"{'preset':<10}{'gain dB (min..max)':>20}{'bed pre max':>13}{'no-bed floor max':>18}{'float fails':>13}"
             f"{'16-bit':>8}{'16-bit fails':>14}{'dither floor':>14}"]
    problems: list[str] = []
    detail: dict = {"unmastered": sorted(base_fail)}
    for preset in PRESETS:
        mastered, gains = {}, []
        for name, (x, _) in suite.items():
            y, rep = M.master(x, preset, SR)
            mastered[name] = y
            gains.append(rep["gain_db"])
        res = measure(lambda n, x: mastered[n])
        fails = set(eval_noise.check_targets(res, None, specs)) - base_fail
        dither = M.default_dither(preset)
        res16 = measure(lambda n, x: (M.quantize(mastered[n], 16, dither, seed=0) / 32767.0).astype(np.float32))
        fails16 = set(eval_noise.check_targets(res16, None, specs)) - base_fail
        bed_pre = [r["pre_db"] for n, r in res.items() if specs[n]["texture"] != "none" and r["pre_db"] is not None]
        nobed = [r["floor_db"] for n, r in res.items() if specs[n]["texture"] == "none"]
        nobed16 = [r["floor_db"] for n, r in res16.items() if specs[n]["texture"] == "none"]
        lines.append(f"{preset:<10}{f'{min(gains):+.1f} .. {max(gains):+.1f}':>20}{max(bed_pre):>13.1f}{max(nobed):>18.1f}"
                     f"{len(fails):>13}{dither:>8}{len(fails16):>14}{max(nobed16):>14.1f}")
        detail[preset] = {"float": sorted(fails), "pcm16": sorted(fails16)}
        problems += [f"noise under {preset}: {f}" for f in sorted(fails)]
        problems += [f"noise under {preset}, 16-bit {dither}: {f}" for f in sorted(fails16 - fails)]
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
    return {"gain_db": rep["gain_db"], "limited_by": rep["limited_by"], "level_drift_lu": rep["level_drift_lu"],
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
    rows = run_presets(clips)
    table, probs = preset_tables(rows)
    print(table)
    problems += probs
    print()
    print(shortfall_table(rows))
    print()
    print(long_mix_table(rows, clips))
    print()
    print(space_table(rows, clips))

    print("\n== pack mode (master_set, game preset, 5 one-shots at different levels)")
    pack = pack_case()
    print(f"  common gain {pack['gain_db']:+.2f} dB, anchor error {pack['anchor_error_lu']:+.2f} LU, stopped by {pack['limited_by']}")
    print(f"  levels relative to the loudest, before: {pack['relative_before']}")
    print(f"  levels relative to the loudest, after:  {pack['relative_after']}  (largest change {pack['max_relative_change_lu']:.2f} LU)")
    if pack["tp_max_fft16"] > -3.0 + 1e-6:
        problems.append(f"pack: true peak {pack['tp_max_fft16']:+.2f} dBTP over the game ceiling")
    if pack["max_relative_change_lu"] > 1.0:
        problems.append(f"pack: relative levels moved by {pack['max_relative_change_lu']:.2f} LU")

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
             "dither": dith, "pyloudnorm": pl, "pack": pack, "noise": ndetail,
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
