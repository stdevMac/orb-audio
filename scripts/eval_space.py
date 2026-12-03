"""Room-acoustic measurements of `orb.render.space`, against its design targets.

For every space the impulse response is rendered and measured the way a room
is measured (ISO 3382-1): reverberation time T20 and early decay time per
octave band from the Schroeder integral, clarity C50/C80, direct-to-reverberant
ratio at several distances, interaural coherence of the late field per band,
normalised echo density (Abel & Huang 2006), third-octave smoothness of the
tail, and the ordering of level, spectral centroid and DRR with distance.
Then whole cues: no clicks from the convolution, and the render time.

    PYTHONPATH=src python scripts/eval_space.py [--fast] [--json out.json]

Prints `targets: OK`, or the failures.

What the targets are, where they are not the plain textbook figure:

* T20 is compared with the design decay (Eyring with air absorption) as the
  octave analysis filter sees it, within 10 %, on decay curves averaged over
  several rooms of the same design (a single decay scatters more than that at
  low frequencies: ISO 3382-1). Decays under 0.1 s are held to 10 ms.
* DRR is compared with Barron's revised theory, whose diffuse field here
  starts with the first reflection, plus the specular floor bounce (which no
  statistical theory contains, and which is the reverberant energy close to a
  source in a large room). Barron's figure alone is printed next to it.
  Within 1 dB where a diffuse field can exist; within 2 dB in the rooms where
  it cannot (mean absorption over 0.3: closet, car; long enclosures:
  corridor, tunnel).
* The mixing time is max(20 V/S + 12 ms, sqrt(V) ms).

Mid-frequency (500 Hz - 1 kHz) reverberation times of real rooms of each kind,
the range the design value has to fall in (`PUBLISHED`):

  living room   0.3 - 0.6 s   Diaz & Pedrero, "The reverberation time of furnished rooms in
                              dwellings", Applied Acoustics 66 (2005): mean about 0.5 s.
  kitchen       0.4 - 0.9 s   same survey (harder, less furnished rooms).
  bathroom      0.6 - 1.3 s   same survey; tiled rooms of 10 - 15 m3.
  closet        0.05 - 0.3 s  a clothes-filled volume of 4 m3 (Everest & Pohlmann, ch. on small rooms).
  car           0.03 - 0.1 s  Granier et al., "Experimental auralization of car audio installations",
                              JAES 44 (1996): 50 - 80 ms.
  corridor      1.0 - 2.6 s   untreated institutional corridors (Egan, Architectural Acoustics).
  stairwell     1.5 - 4.0 s   concrete stair cores (Egan).
  hall          1.6 - 2.2 s   Beranek, Concert Halls and Opera Houses (2004), occupied halls.
  cathedral     4 - 9 s       Giron, Alvarez-Morales & Zamarreno, "Church acoustics: a state-of-the-art
                              review after several decades of research", J. Sound Vib. 411 (2017).
  tunnel        3 - 8 s       road tunnels, unlined concrete.
  cave          1 - 3 s       show caves and rock chambers of about 1500 m3.

(The figures are quoted from those sources from memory: the build may not
download anything. They bound the design; they are not measured data.)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time

import numpy as np

from orb.render import space as S

SR = S.SR
PUBLISHED = {
    "closet": (0.05, 0.3), "bathroom": (0.6, 1.3), "kitchen": (0.4, 0.9), "living_room": (0.3, 0.6),
    "corridor": (1.0, 2.6), "stairwell": (1.5, 4.0), "hall": (1.6, 2.2), "cathedral": (4.0, 9.0),
    "tunnel": (3.0, 8.0), "cave": (1.0, 3.0), "car": (0.03, 0.1),
}
BANDS = range(1, 8)  # 125 Hz .. 8 kHz are held to the targets; 63 Hz and 16 kHz are reported
RT_TOL = 0.10
# A decay of some tens of milliseconds is a handful of reflections, not a statistical decay, and a
# tenth of it is far below what can be heard (the difference limen of T in small rooms is about
# 0.04 s: Niaounakis & Davies, JASA 111, 2002). Such a room is held to 10 ms.
RT_TOL_S = 0.010
DRR_TOL = 1.0
# The DRR reference is a diffuse-field theory. Where the room cannot hold a diffuse field (mean
# absorption over 0.3, Kuttruff, Room Acoustics, ch. 5; or a length over six times the cross-section:
# long enclosures, Kang, JASA 99, 1996) the model, a specular shoebox, is closer to the truth
# than the reference, and the reference is only held to 2 dB.
DRR_TOL_LOOSE = 2.0
COLOR_TOL = 3.0


def band_gain(f: np.ndarray, fc: float, frac: float = 1.0) -> np.ndarray:
    """The analysis filter: flat inside the band, raised-cosine skirts a sixth of the band wide."""
    lo, hi = fc * 2 ** (-0.5 * frac), fc * 2 ** (0.5 * frac)
    edge = 2 ** (frac / 12.0)
    up = np.clip(np.log(np.maximum(f, 1e-9) / (lo / edge)) / np.log(edge**2), 0, 1)
    dn = np.clip(np.log((hi * edge) / np.maximum(f, 1e-9)) / np.log(edge**2), 0, 1)
    return np.sin(0.5 * np.pi * up) * np.sin(0.5 * np.pi * dn)


def octave(x: np.ndarray, fc: float, frac: float = 1.0) -> np.ndarray:
    """Zero-phase band-pass of a signal (n,) or (n, 2)."""
    n = len(x)
    nfft = 1 << (n + 4096 - 1).bit_length()
    h = band_gain(np.fft.rfftfreq(nfft, 1.0 / SR), fc, frac)
    return np.fft.irfft(np.fft.rfft(x, nfft, axis=0) * (h[:, None] if x.ndim > 1 else h), nfft, axis=0)[:n]


def schroeder(x: np.ndarray) -> np.ndarray:
    """Backward-integrated energy (not normalised: curves of several rooms average)."""
    return np.cumsum((x**2).reshape(len(x), -1).sum(axis=1)[::-1])[::-1]


def schroeder_db(x: np.ndarray) -> np.ndarray:
    e = schroeder(x)
    return 10.0 * np.log10(e / e[0] + 1e-30)


def decay_time(edc: np.ndarray, hi: float, lo: float, dt: float = 1.0 / SR) -> float:
    """T60 from the slope of the decay curve between `hi` and `lo` dB."""
    i0, i1 = int(np.argmax(edc <= hi)), int(np.argmax(edc <= lo))
    if i1 <= i0 + 8:
        return float("nan")
    t = np.arange(i0, i1) * dt
    slope = np.polyfit(t, edc[i0:i1], 1)[0]
    return float(-60.0 / slope)


def design_t20(t60: np.ndarray, fc: float) -> float:
    """The design decay as the analysis filter sees it.

    The room is designed in octave bands (Eyring + air at the band centres)
    with a crossfade between them, so an octave of analysis holds a mixture of
    decays wherever T changes fast with frequency (air absorption at 8 kHz, a
    gravel floor at 250 Hz). The target is the T20 of that mixture: the same
    Schroeder fit on the designed decay  sum_k h_k(f) exp(-6.9 t / T_k)."""
    nfft = 1 << 14
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    hm = band_gain(f, fc) ** 2
    sel = hm > 0
    hk = S._band_filters(nfft)[:, sel]
    dt = float(t60.min()) / 400.0
    t = np.arange(0.0, 1.6 * float(t60.max()), dt)
    e = np.zeros(len(t))
    for i0 in range(0, len(t), 512):  # in blocks: (frequencies, times) is large
        tt = t[i0 : i0 + 512]
        amp = np.einsum("kf,kt->ft", hk, np.exp(-0.5 * S._LN1E6 * tt[None, :] / t60[:, None]))
        e[i0 : i0 + 512] = hm[sel] @ amp**2
    edc = np.cumsum(e[::-1])[::-1]
    return decay_time(10.0 * np.log10(edc / edc[0] + 1e-30), -5.0, -25.0, dt)


def echo_density(x: np.ndarray, win: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    """Normalised echo density (Abel & Huang 2006): 1 for Gaussian noise."""
    n = int(win * SR)
    hop = n // 4
    w = np.hanning(n)
    w /= w.sum()
    t, ned = [], []
    for i in range(0, len(x) - n, hop):
        seg = x[i : i + n]
        sd = math.sqrt(float(np.sum(w * seg**2)))
        ned.append(float(np.sum(w * (np.abs(seg) > sd))) / 0.3173 if sd > 0 else 0.0)
        t.append((i + n / 2) / SR)
    return np.array(t), np.array(ned)


def third_octave_db(x: np.ndarray, f_lo: float, f_hi: float) -> tuple[np.ndarray, np.ndarray]:
    nfft = 1 << (len(x) - 1).bit_length()
    p = np.abs(np.fft.rfft(x, nfft, axis=0)) ** 2
    p = p.reshape(len(p), -1).sum(axis=1)
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    fc = 1000.0 * 2.0 ** (np.arange(-12, 13) / 3.0)
    fc = fc[(fc >= f_lo) & (fc <= f_hi)]
    lev = [10 * np.log10(p[(f >= c * 2 ** (-1 / 6)) & (f < c * 2 ** (1 / 6))].sum() + 1e-30) for c in fc]
    return fc, np.array(lev)


def centroid(x: np.ndarray) -> float:
    p = np.abs(np.fft.rfft(x, axis=0)) ** 2
    p = p.reshape(len(p), -1).sum(axis=1)
    f = np.fft.rfftfreq(len(x), 1.0 / SR)
    return float((f * p).sum() / p.sum())


def level_db(x: np.ndarray) -> float:
    return 10.0 * math.log10(float((x**2).sum()) / x.shape[1] + 1e-30)


def band_db(x: np.ndarray, fc: float, frac: float = 1.0) -> float:
    """Energy of a response in a band, dB, summed over the spectrum (Parseval): a short response
    (the direct sound) keeps the energy that a filter would ring out past its end."""
    nfft = 1 << (len(x) + 4096 - 1).bit_length()
    p = (np.abs(np.fft.rfft(x, nfft, axis=0)) ** 2).reshape(nfft // 2 + 1, -1).sum(axis=1)
    h = band_gain(np.fft.rfftfreq(nfft, 1.0 / SR), fc, frac) ** 2
    return 10.0 * math.log10(2.0 * float(p @ h) / nfft / x.shape[1] + 1e-30)


def split(name: str, d: float | None, receiver: str = "omni", az: float = 0.0, seed: int = 0):
    ir, direct, info = S.impulse_response(name, d, az, seed, None, receiver)
    rest = ir.copy()
    rest[: len(direct)] -= direct
    return ir, direct, rest, info


def clarity(ir: np.ndarray, ms: float) -> float:
    k = S.LAT + int(ms * 1e-3 * SR)
    return 10.0 * math.log10(float((ir[:k] ** 2).sum()) / float((ir[k:] ** 2).sum() + 1e-30))


def distances(name: str) -> list[float]:
    sp = S.SPACES[name]
    if sp["kind"] != "room":
        return [1.0, 4.0, 16.0, 64.0]
    reach = (1.0 - sp["listener"][1]) * sp["dims"][1] - 0.35
    out = [d for d in (1.0, 4.0, 16.0) if d <= reach]
    if len(out) < 3:  # a small room: what fits
        out = sorted(set(out + [round(0.25 * reach, 2), round(0.5 * reach, 2), round(reach, 2)]))
    return out


def measure_room(name: str, fails: list[str], fast: bool) -> dict:
    st = S.room_stats(name)
    row: dict = {"space": name, "V": st["V"], "d0": S.default_distance(name)}
    # Reverberation time from the ensemble-averaged decay curve: every seed is another room of the
    # same design (its own noise, one percent of geometry). A single decay of bandwidth B and time T
    # has a T20 that scatters by 0.88 sqrt(2.9 / (B T)) (ISO 3382-1, annex): 26 % for 0.37 s at
    # 125 Hz. Enough rooms are averaged to bring the 125 Hz band under 4 %.
    seeds = 2 if fast else int(np.clip(math.ceil(1400.0 / (88.0 * st["t60"][1])), 3, 48))
    row["seeds"] = seeds
    curves = [[] for _ in range(S.NB)]
    for s in range(seeds):
        ir = S.impulse_response(name, None, 0.0, s, None, "omni")[0]
        for b in range(S.NB):
            curves[b].append(schroeder(octave(ir, S.FC[b])))
    t20, edt = np.zeros(S.NB), np.zeros(S.NB)
    for b in range(S.NB):
        n = min(len(c) for c in curves[b])
        e = np.mean([c[:n] for c in curves[b]], axis=0)
        edc = 10.0 * np.log10(e / e[0] + 1e-30)
        t20[b], edt[b] = decay_time(edc, -5.0, -25.0), decay_time(edc, 0.0, -10.0)
    eyring = np.mean([S.room_stats(name, s)["t60"] for s in range(seeds)], axis=0)
    design = np.array([design_t20(eyring, fc) for fc in S.FC])
    row["t60_eyring"], row["t60_design"], row["t60"], row["edt"] = eyring, design, t20, edt
    err = row["t60"] / design - 1.0
    row["t60_err"] = err
    for b in BANDS:
        if not abs(row["t60"][b] - design[b]) <= max(RT_TOL * design[b], RT_TOL_S):
            fails.append(f"{name}: T20 at {S.FC[b]:.0f} Hz is {row['t60'][b]:.3f} s, design {design[b]:.3f} s ({100*err[b]:+.0f} %)")
    mid = float(eyring[3:5].mean())
    row["t_mid"] = mid
    lo, hi = PUBLISHED[name]
    if not lo <= mid <= hi:
        fails.append(f"{name}: design T_mid {mid:.2f} s is outside the published range {lo}-{hi} s")

    # Distance: DRR against Barron's revised theory, clarity, ordering.
    row["dist"] = []
    dims = st["dims"]
    row["diffuse"] = bool(st["abar"][2:7].mean() <= 0.3 and dims.max() <= 6.0 * dims.min())
    row["drr_tol"] = DRR_TOL if row["diffuse"] else DRR_TOL_LOOSE
    for d in distances(name):
        ir, direct, rest, info = split(name, d)
        dd = info["distance"]
        if any(abs(dd - x["d"]) < 1e-3 for x in row["dist"]):
            continue
        meas = np.array([band_db(direct, S.FC[b]) - band_db(rest, S.FC[b]) for b in range(S.NB)])
        # The reference: the diffuse field of Barron's revised theory, starting with the first
        # reflection, plus the one reflection statistics cannot know, the specular floor bounce.
        lis, src = info["lis"], info["src"]
        r_floor = math.sqrt((src[0] - lis[0]) ** 2 + (src[1] - lis[1]) ** 2 + (src[2] + lis[2]) ** 2)
        floor = (1.0 - st["alpha_img"][4]) * (1.0 - st["scatter"]) * (dd / r_floor) ** 2
        theo = S.drr_theory(name, dd, gap=info["gap"], floor=floor)
        barron = S.drr_theory(name, dd)
        dev = float(np.mean((meas - theo)[2:7]))  # 250 Hz - 4 kHz
        row["dist"].append(dict(d=dd, drr=float(meas[2:7].mean()), drr_theory=float(theo[2:7].mean()), dev=dev,
                                barron=float(barron[2:7].mean()),
                                c50=clarity(ir, 50), c80=clarity(ir, 80), level=level_db(ir),
                                centroid=centroid(ir), gap_ms=1e3 * info["gap"]))
        if abs(dev) > row["drr_tol"]:
            fails.append(f"{name}: DRR at {dd:.2f} m is {meas[2:7].mean():+.1f} dB, theory {theo[2:7].mean():+.1f} dB "
                         f"(tolerance {row['drr_tol']:g} dB)")
    ordered(name, row["dist"], fails, ("level", "centroid", "drr"))
    if len(row["dist"]) > 1 and not row["dist"][-1]["gap_ms"] < row["dist"][0]["gap_ms"]:
        fails.append(f"{name}: the first reflection does not close in on the direct sound with distance")

    # Interaural coherence of the late field (head receiver), and echo density.
    ir = S.impulse_response(name, None, 0.0, 0, None, "head")[0]
    k = S.LAT + int(st["t_mix"] * SR)
    late = ir[k:]
    ic = []
    for b in range(S.NB):
        y = octave(late, S.FC[b])
        ic.append(float(np.sum(y[:, 0] * y[:, 1]) / math.sqrt(float(np.sum(y[:, 0] ** 2) * np.sum(y[:, 1] ** 2)) + 1e-30)))
    row["ic"] = np.array(ic)
    # A room whose decay is over by the mixing time (a car) has no late field to be diffuse.
    row["has_late"] = st["t_mix"] < row["t_mid"] / 3.0
    if row["has_late"] and not (ic[1] > 0.5 and all(abs(c) < 0.3 for c in ic[5:])):
        fails.append(f"{name}: interaural coherence {np.round(ic, 2).tolist()} (want > 0.5 at 125 Hz, |.| < 0.3 from 2 kHz)")
    # Echo density and coloration are figures of the statistical field: under the crossover the
    # room is a few modes (`space.room_modes`), sinusoids with peaks that are the room's own.
    f_stat = st["fx"] * math.sqrt(2.0)
    stat = ir[:, 0]
    if f_stat > 0.0:
        nfft = 1 << (len(stat) + 4096 - 1).bit_length()
        keep = np.sqrt(S._stat_weight(np.fft.rfftfreq(nfft, 1.0 / SR), st["fx"]))  # the model's own crossover
        stat = np.fft.irfft(np.fft.rfft(stat, nfft) * keep, nfft)[: len(stat)]
    # The measure counts samples over the window's own standard deviation: it takes a stationary
    # window. In a room that decays 15 dB and more within the 20 ms the start of the window sets the
    # deviation and the count reads low whatever the density, so the design decay is taken out first.
    stat = stat * np.exp(0.5 * S._LN1E6 * np.arange(len(stat)) / SR / mid)
    t, ned = echo_density(stat)
    t = t - S.LAT / SR
    above = np.nonzero(ned >= 0.9)[0]
    row["t_gauss"] = float(t[above[0]]) if above.size else float("nan")
    row["t_mix"] = st["t_mix"]
    row["ned_mix"] = float(np.interp(st["t_mix"], t, ned))
    if not row["ned_mix"] >= 0.85:
        fails.append(f"{name}: echo density {row['ned_mix']:.2f} at the mixing time {1e3*st['t_mix']:.0f} ms (want >= 0.85)")

    # Coloration: third-octave levels of the tail against their own one-octave running mean,
    # in the bands with enough modes to have a level (B T > 40).
    fc, lev = third_octave_db(late, 100.0, 12500.0)
    smooth = np.convolve(np.pad(lev, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    ok = (0.23 * fc * np.interp(fc, S.FC, st["t60"]) > 40.0) & (fc * 2.0 ** (-1.0 / 6.0) >= f_stat)
    row["color"] = float(np.abs(lev - smooth)[ok].max()) if ok.any() else 0.0
    if row["color"] > COLOR_TOL:
        fails.append(f"{name}: tail coloration {row['color']:.1f} dB in a third octave")
    return row


def ordered(name: str, rows: list[dict], fails: list[str], keys) -> None:
    for key in keys:
        v = [r[key] for r in rows]
        if any(b > a + 1e-6 for a, b in zip(v, v[1:])):
            fails.append(f"{name}: {key} does not fall with distance: {np.round(v, 2).tolist()}")


def measure_outdoor(name: str, fails: list[str]) -> dict:
    row: dict = {"space": name, "d0": S.default_distance(name), "dist": []}
    for d in distances(name):
        ir, direct, rest, info = split(name, d)
        # Outdoors the ground bounce belongs to the direct sound: echoes are what comes 5 ms later.
        k = S.LAT + int(0.005 * SR) + int(info["gap"] * SR)
        early, echo = level_db(ir[:k]), level_db(ir[k:]) if len(ir) > k else -300.0
        row["dist"].append(dict(d=info["distance"], drr=early - echo, level=level_db(ir), centroid=centroid(ir),
                                direct=level_db(direct), gap_ms=1e3 * info["gap"]))
    keys = ("level", "centroid", "gap_ms") + (("drr",) if name in ("street", "forest") else ())
    ordered(name, row["dist"], fails, keys)
    ir = S.impulse_response(name, None, 0.0, 0, None, "omni")[0]
    if len(ir) > int(0.3 * SR):
        edc = schroeder_db(octave(ir[S.LAT + int(0.02 * SR):], 1000.0))
        row["t20_1k"] = decay_time(edc, -5.0, -25.0)
    t, ned = echo_density(ir[:, 0])
    row["ned_max"] = float(ned.max()) if ned.size else 0.0
    if name == "field":
        # The ground dip: the response against the two-ray formula it implements (third octaves to 2 kHz).
        sp = S.SPACES[name]
        d = row["d0"]
        ir, direct, rest, info = split(name, d)
        hs, hr = float(info["src"][2]), float(info["lis"][2])
        dd = info["distance"]
        r2 = math.sqrt(dd * dd + 4 * hs * hr)
        fc = 1000.0 * 2.0 ** (np.arange(-9, 4) / 3.0)
        worst = 0.0
        row["ground"] = []
        for c in fc:
            f = c * 2.0 ** np.linspace(-1 / 6, 1 / 6, 64)
            q = S.ground_reflection(f, sp["sigma"], r2, (hs + hr) / r2) * dd / r2 \
                * 10.0 ** (-S.air_db_per_m(f) * (r2 - dd) / 20.0)
            # Daigle (1979): the mean square of two paths that turbulence has partly decorrelated.
            coh = S._turbulence(f, dd, hs, hr)
            theo = 10 * np.log10(np.mean(1.0 + np.abs(q) ** 2
                                         + 2.0 * coh * np.real(q * np.exp(2j * np.pi * f * (r2 - dd) / S.C))))
            meas = band_db(ir, c, 1 / 3) - band_db(direct, c, 1 / 3)
            row["ground"].append((float(c), float(theo), float(meas)))
            worst = max(worst, abs(meas - theo))
        row["ground_err"] = worst
        if worst > 1.0:
            fails.append(f"field: ground effect is {worst:.1f} dB off the two-ray formula")
    return row


def measure_free(fails: list[str]) -> dict:
    """No space: 6 dB per doubling and nothing else but the air."""
    lev = []
    for d in (1.0, 2.0, 4.0, 8.0, 16.0, 32.0):
        ir = S.impulse_response("_free", d, 0.0, 0, None, "omni")[0]
        lev.append(band_db(ir, 500.0) + float(S.air_db_per_m(500.0)) * d)
    step = np.diff(lev)
    if np.abs(step + 6.0206).max() > 0.1:
        fails.append(f"free field: level steps per doubling {np.round(step, 2).tolist()} dB (want -6.02)")
    return {"step_db": step}


def measure_cues(fails: list[str], names) -> dict:
    """Whole cues: clicks, silence before the first event, the tail's end, and the time it takes."""
    from orb.api import render_spec
    from orb.eval.quality import dc_and_clicks
    from orb.tools import validate_spec

    out = {}
    base = validate_spec({"duration": 3.0, "texture": "none", "mood": "neutral",
                          "events": [{"role": "knock", "t": 0.5, "pan": -0.5}, {"role": "coin_drop", "t": 1.2, "pan": 0.4},
                                     {"role": "footsteps_wood", "t": 1.9}]})["spec"]
    t = time.perf_counter()
    dry = render_spec(base)
    t_dry = time.perf_counter() - t
    c_dry = dc_and_clicks(dry, SR)["n_clicks"]
    # A smooth probe: any click after the room is the room's.
    n = int(0.4 * SR)
    probe = np.sin(2 * np.pi * 220.0 * np.arange(n) / SR) * np.hanning(n)
    for name in names:
        S._IRS.clear()
        S._LATE.clear()
        spec = dict(base, space=name, events=[dict(e, distance=d) for e, d in zip(base["events"], (None, 4.0, 16.0))])
        t = time.perf_counter()
        a = render_spec(spec)
        cold = time.perf_counter() - t
        t = time.perf_counter()
        b = render_spec(spec)
        warm = time.perf_counter() - t
        pc = S.convolve(probe, S.impulse_response(name, 4.0, 0.3)[0])
        clicks = dc_and_clicks(pc.astype(np.float32), SR)["n_clicks"]
        pre = float(np.abs(a[: int(0.5 * SR) - 8]).max())
        end = float(np.abs(a[-16:]).max()) / float(np.abs(a).max())
        out[name] = dict(cold=cold, warm=warm, len=len(a) / SR, clicks=clicks, cue_clicks=dc_and_clicks(a, SR)["n_clicks"],
                         pre=pre, end_db=20 * math.log10(end + 1e-30), same=bool(np.array_equal(a, b)))
        if clicks:
            fails.append(f"{name}: {clicks} clicks on a smooth probe")
        if pre != 0.0:
            fails.append(f"{name}: {pre:.1e} before the first event (want digital silence)")
        if end > 10 ** (-70 / 20):
            fails.append(f"{name}: the cue ends {20*math.log10(end):.0f} dB under its peak (want < -70 dB)")
        if not out[name]["same"]:
            fails.append(f"{name}: two renders of one Spec differ")
    out["_dry"] = dict(time=t_dry, clicks=c_dry)
    return out


def measure_bed(name: str = "living_room") -> float:
    """What sending a bed to the room would do: the largest third-octave change of its spectrum, dB."""
    rng = np.random.default_rng(0)
    bed = rng.standard_normal(4 * SR)
    ir, direct, rest, _ = split(name, None)
    wet = S.convolve(bed, ir)[SR : 4 * SR]
    fc, a = third_octave_db(bed[SR:, None], 100.0, 8000.0)
    _, b = third_octave_db(wet, 100.0, 8000.0)
    diff = b - a
    return float(np.abs(diff - diff.mean()).max())


LF_EDGES = ((1.0, 10.0), (10.0, 20.0), (20.0, 31.5), (31.5, 45.0), (45.0, 90.0), (250.0, 1000.0))
LF_DC_TOL = 3.0  # dB: under 10 Hz a room adds next to nothing to the direct sound
LF_SUITE_TOL = 6.5  # dB: a pressure doubling and half a dB
AMB_RIPPLE_TOL = 1.0  # dB, third octaves, against the designed colour
AMB_IC_TOL = 0.15


def measure_low(name: str, fails: list[str]) -> dict:
    """The response under the audible range: its sum (the gain at 0 Hz), and the level the place
    adds to the direct sound in the bands of LF_EDGES (energy of the response over the energy of
    the direct sound, omni receiver, default distance)."""
    ir, direct, rest, info = split(name, None)
    nfft = 1 << (len(ir) + 4 * SR - 1).bit_length()
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    h = (np.abs(np.fft.rfft(ir, nfft, axis=0)) ** 2).sum(axis=1)
    d = (np.abs(np.fft.rfft(direct, nfft, axis=0)) ** 2).sum(axis=1)
    gain = [10.0 * math.log10(float(h[(f >= a) & (f < b)].sum()) / float(d[(f >= a) & (f < b)].sum())) for a, b in LF_EDGES]
    row = dict(sum=float(np.abs(ir.sum(axis=0)).max()), direct_sum=float(np.abs(direct.sum(axis=0)).max()), gain=gain,
               fx=float(S.room_stats(name)["fx"]) if S.SPACES[name]["kind"] == "room" else 0.0)
    if row["sum"] > 1e-9:
        fails.append(f"{name}: the impulse response sums to {row['sum']:.1e} (want 0: no gain at 0 Hz)")
    # Outdoors the ground doubles the pressure of a long wave (+6 dB): that is the open air, not a room.
    if S.SPACES[name]["kind"] == "room" and gain[0] > LF_DC_TOL:
        fails.append(f"{name}: {gain[0]:+.1f} dB over the direct sound under 10 Hz (want <= {LF_DC_TOL:g} dB)")
    return row


def _share(x: np.ndarray, f_hi: float) -> tuple[float, float]:
    """(energy under f_hi, all energy) of a clip, both summed over the channels."""
    p = (np.abs(np.fft.rfft(np.asarray(x, dtype=np.float64), axis=0)) ** 2).reshape(len(x) // 2 + 1, -1).sum(axis=1)
    f = np.fft.rfftfreq(len(x), 1.0 / SR)
    return float(p[f < f_hi].sum()), float(p.sum())


def space_suite() -> list[tuple[str, dict]]:
    """The cues in a space of the noise suite, and the two far-away ones of the mastering suite."""
    import eval_noise

    suite = [(n, s) for n, s in eval_noise.suite() if n.startswith("space/")]
    by_name = dict(suite)
    for sp in ("bathroom", "closet"):
        if f"space/{sp}" in by_name:
            base = by_name[f"space/{sp}"]
            suite.append((f"space/{sp}_far", {**base, "events": [dict(e, distance=6.0) for e in base["events"]]}))
    return suite


def measure_suite(fails: list[str] | None = None) -> dict:
    """Every cue in a space against the same cue without one: the energy under 20 Hz and under
    10 Hz, and whether the mixer's peak guard (0.98) had to act."""
    from orb.api import render_spec

    out = {}
    for name, spec in space_suite():
        wet = render_spec(spec)
        plain = {k: v for k, v in spec.items() if k != "space"}
        plain["events"] = [{k: v for k, v in e.items() if k != "distance"} for e in spec["events"]]
        dry = render_spec(plain)
        w20, wt = _share(wet, 20.0)
        w10, _ = _share(wet, 10.0)
        d20, dt = _share(dry, 20.0)
        peak = float(np.abs(wet).max())
        out[name] = dict(peak=peak, guard=bool(abs(peak - 0.98) < 2e-4), share10=w10 / wt, share20=w20 / wt,
                         dry_share20=d20 / dt, rel20_db=10.0 * math.log10((w20 + 1e-30) / (d20 + 1e-30)),
                         rel_db=10.0 * math.log10(wt / dt))
        # Under 20 Hz a place adds what it adds at every frequency and at most one pressure doubling
        # (6 dB: a wave much longer than the way to the ground or the walls meets its reflection in phase).
        r = out[name]
        if fails is not None and r["share20"] > 1e-3 and r["rel20_db"] > max(r["rel_db"], 0.0) + LF_SUITE_TOL:
            fails.append(f"{name}: {r['rel20_db']:+.1f} dB re the dry cue under 20 Hz, {r['rel_db']:+.1f} dB over all "
                         f"({100*r['share20']:.1f} % of the energy is under 20 Hz)")
    hits = sum(r["guard"] for r in out.values())
    if fails is not None and hits > len(out) // 4:
        fails.append(f"the peak guard acted in {hits} of {len(out)} cues in a space (a safety: want at most a quarter)")
    return out


def measure_ambience(name: str, fails: list[str]) -> dict:
    """A bed as the ambience of a room (`S.ambience`): its colour against the designed one (third
    octaves), and the coherence between the channels per octave against a diffuse field's, for a
    mono bed and for one with unrelated left and right."""
    rng = np.random.default_rng(1)
    n = 6 * SR
    a, b = rng.standard_normal(n), rng.standard_normal(n)
    row = {}
    nfft = 1 << 15
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    gain, g = S.ambience_response(name, f)
    for kind, bed in (("mono", np.stack([a, a], axis=1)), ("wide", np.stack([a, b], axis=1))):
        out = S.ambience(bed, name)
        fc, lev_in = third_octave_db(bed[SR:-SR], 100.0, 8000.0)
        _, lev_out = third_octave_db(out[SR:-SR], 100.0, 8000.0)
        want = np.array([10.0 * math.log10(float(np.mean(gain[(f >= c * 2 ** (-1 / 6)) & (f < c * 2 ** (1 / 6))] ** 2))) for c in fc])
        # A wide bed gives up its low-frequency side signal: the level is compared after the mean.
        dev = lev_out - lev_in - want
        ripple = float(np.abs(dev - dev.mean()).max())
        ic, ic_want = [], []
        for k in range(1, 8):
            y = octave(out[SR:-SR], S.FC[k])
            ic.append(float(np.sum(y[:, 0] * y[:, 1]) / math.sqrt(float(np.sum(y[:, 0] ** 2) * np.sum(y[:, 1] ** 2)) + 1e-30)))
            h = band_gain(f, S.FC[k]) ** 2 * gain**2
            ic_want.append(float((g * h).sum() / h.sum()))
        err = float(np.abs(np.array(ic) - np.array(ic_want)).max())
        row[kind] = dict(ripple=ripple, ic=ic, ic_want=ic_want, ic_err=err,
                         colour=[float(want[np.argmin(np.abs(fc - c))]) for c in (125.0, 500.0, 2000.0, 8000.0)])
        if ripple > AMB_RIPPLE_TOL:
            fails.append(f"{name}: a {kind} bed is {ripple:.1f} dB off the room's colour in a third octave")
        if err > AMB_IC_TOL:
            fails.append(f"{name}: a {kind} bed has coherence {np.round(ic, 2).tolist()}, a diffuse field {np.round(ic_want, 2).tolist()}")
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="one seed, four spaces")
    ap.add_argument("--only", help="comma-separated spaces")
    ap.add_argument("--json")
    args = ap.parse_args()
    np.set_printoptions(precision=2, suppress=True, linewidth=220)
    fails: list[str] = []
    names = ("closet", "living_room", "hall", "street") if args.fast else S.SPACE_NAMES
    if args.only:
        names = tuple(args.only.split(","))
    rows = {}
    print(f"bands (Hz): {S.FC.astype(int).tolist()}")
    for name in names:
        kind = S.SPACES[name]["kind"]
        if kind == "room":
            r = rows[name] = measure_room(name, fails, args.fast)
            print(f"\n== {name}: V = {r['V']:.0f} m3, default distance {r['d0']:g} m, T_mid design {r['t_mid']:.2f} s "
                  f"(published {PUBLISHED[name][0]:g}-{PUBLISHED[name][1]:g} s)")
            print(f"  T60 Eyring {r['t60_eyring']}")
            print(f"  T20 design {r['t60_design']}   (the same decay through the octave filter)")
            print(f"  T20 meas.  {r['t60']}   error % {np.round(100 * r['t60_err']).astype(int).tolist()}   ({r['seeds']} rooms)")
            print(f"  EDT        {r['edt']}")
            print(f"  IC (late)  {r['ic']}")
            print(f"  echo density: {r['ned_mix']:.2f} at the mixing time ({1e3*r['t_mix']:.0f} ms), 0.9 from {1e3*r['t_gauss']:.0f} ms;"
                  f"  tail coloration {r['color']:.1f} dB")
            print(f"  DRR tolerance {r['drr_tol']:g} dB" + ("" if r["diffuse"] else "  (no diffuse field: mean absorption over 0.3 or a long enclosure)"))
            for x in r["dist"]:
                print(f"  {x['d']:6.2f} m: DRR {x['drr']:+6.1f} dB (theory {x['drr_theory']:+6.1f}, {x['dev']:+.1f}; Barron alone {x['barron']:+6.1f})  C50 {x['c50']:+6.1f}  "
                      f"C80 {x['c80']:+6.1f}  level {x['level']:+6.1f} dB  centroid {x['centroid']:6.0f} Hz  gap {x['gap_ms']:5.1f} ms")
        elif kind == "outdoor":
            r = rows[name] = measure_outdoor(name, fails)
            print(f"\n== {name} (outdoor): default distance {r['d0']:g} m, echo density max {r['ned_max']:.2f}"
                  + (f", T20 of the echoes at 1 kHz {r['t20_1k']:.2f} s" if "t20_1k" in r else "")
                  + (f", ground effect within {r['ground_err']:.2f} dB of the two-ray formula" if "ground_err" in r else ""))
            for x in r["dist"]:
                print(f"  {x['d']:6.2f} m: direct+ground / echoes {x['drr']:+6.1f} dB  level {x['level']:+6.1f} dB  "
                      f"centroid {x['centroid']:6.0f} Hz  ground delay {x['gap_ms']:5.2f} ms")
            if "ground" in r:
                print("  ground effect, third octaves (Hz: two-ray formula / measured, dB): "
                      + "  ".join(f"{c:.0f}: {a:+.1f}/{b:+.1f}" for c, a, b in r["ground"]))
        else:
            ir = S.impulse_response(name)[0]
            ref = S.impulse_response(S.SPACES[name]["receiver"])[0]
            r = rows[name] = dict(level=level_db(ir), centroid=centroid(ir), ref_centroid=centroid(ref),
                                  t20_1k=decay_time(schroeder_db(octave(ir, 1000.0)), -5.0, -25.0))
            print(f"\n== {name} (through a partition): level {r['level']:+.1f} dB re the dry sound, centroid {r['centroid']:.0f} Hz "
                  f"(same room, no wall: {r['ref_centroid']:.0f} Hz), T20 at 1 kHz {r['t20_1k']:.2f} s")
            if not r["centroid"] < 0.5 * r["ref_centroid"]:
                fails.append(f"{name}: the wall does not darken the sound")
    free = measure_free(fails)
    print(f"\n== no space, distance only: level per doubling {free['step_db']} dB")
    cues = measure_cues(fails, names)
    print(f"\n== cues (3 events, 3 s; dry render {cues['_dry']['time']:.2f} s, {cues['_dry']['clicks']} clicks)")
    for name in names:
        c = cues[name]
        print(f"  {name:12s} {c['len']:5.2f} s  first render {c['cold']:.2f} s, cached {c['warm']:.2f} s  probe clicks {c['clicks']}  "
              f"cue clicks {c['cue_clicks']}  end {c['end_db']:.0f} dB")
    bed = measure_bed()
    print(f"\n== bed: a noise bed sent through the living room as a point source is coloured by up to {bed:.1f} dB in a third octave")
    amb = {name: measure_ambience(name, fails) for name in names if S.SPACES[name]["kind"] == "room"}
    print("   as the ambience of the room (S.ambience): off the designed colour by (dB, third octaves; mono bed / wide bed), "
          "coherence error per octave 125 Hz - 8 kHz, colour at 125 / 500 / 2k / 8k Hz re 1 kHz (dB)")
    for name, r in amb.items():
        print(f"  {name:12s} ripple {r['mono']['ripple']:.2f} / {r['wide']['ripple']:.2f} dB   coherence error "
              f"{r['mono']['ic_err']:.2f} / {r['wide']['ic_err']:.2f}   colour " + " ".join(f"{v:+.1f}" for v in r["mono"]["colour"]))
    if amb:
        r = next(iter(amb.values()))["mono"]
        print(f"  coherence per octave, first room, mono bed: {np.round(r['ic'], 2).tolist()}  diffuse field: {np.round(r['ic_want'], 2).tolist()}")

    low = {name: measure_low(name, fails) for name in names if S.SPACES[name]["kind"] != "coupled"}
    print("\n== under the audible range: sum of the response (its gain at 0 Hz), and what the place adds to the direct sound, dB, in "
          + "  ".join(f"{a:g}-{b:g}" for a, b in LF_EDGES) + " Hz")
    for name, r in low.items():
        print(f"  {name:12s} sum {r['sum']:.1e} (direct sound alone {r['direct_sum']:.2f})  modes under {r['fx']:3.0f} Hz  "
              + " ".join(f"{v:+6.1f}" for v in r["gain"]))
    suite = {}
    if not args.fast and not args.only:
        suite = measure_suite(fails)
        hits = sum(r["guard"] for r in suite.values())
        print(f"\n== cues in a space against the same cue dry ({len(suite)} cues; the peak guard acted in {hits})")
        print("  cue                      peak  guard  under 10 Hz  under 20 Hz  (dry cue)   under 20 Hz re dry   all re dry")
        for name, r in suite.items():
            print(f"  {name:24s} {r['peak']:.3f}  {'yes' if r['guard'] else 'no ':3s}   {100*r['share10']:8.3f} %   {100*r['share20']:8.3f} %  "
                  f"({100*r['dry_share20']:6.3f} %)   {r['rel20_db']:+8.1f} dB        {r['rel_db']:+6.1f} dB")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"rows": rows, "cues": cues, "ambience": amb, "low": low, "suite": suite, "fails": fails}, fh, indent=1,
                      default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print()
    if fails:
        print("targets: FAILED")
        for f in fails:
            print("  " + f)
        return 1
    print("targets: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
