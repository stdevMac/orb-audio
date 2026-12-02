"""Fitting the solids engine: objects, material laws and action statistics.

Three things are measured on the curated clip lists of `solids_cells`:

objects    one fitted family (prototypes + variation) per object cell, with
           the three-part event fit of `library` (modes + residual +
           transient). Written as `render/fits/solids/<cell>.py`.
materials  per material, over every fitted mode of its objects: the decay law
           T60(f) = t60_1k * 2^(slope * log2(f / 1 kHz)), the number of modes
           an event carries, the share of the ringing part and the contact
           time of the recordings.
hits       per object, what differs between the successive hits of one
           recording (level, tilt, decay, contact time jointly; band-by-band
           roughness), and the object's own decay law.
actions    per action cell, statistics of the contact schedule of whole
           recordings: bounce trains (interval ratio = restitution, level per
           bounce), spin-down (wobble rate against time), rattles and crushes
           (collision rate, timing irregularity, level spread, shake rate),
           fractures (fragment count, arrival time constant, levels),
           scrapes / rolls (band spectrum, envelope modulation, rotation rate)
           and creaks (stick-slip rate, its range and wander).

The same `stats_*` functions are what `scripts/eval_actions.py` runs on the
held-out recordings and on the engine's output. Offline only (scipy, files).
"""

from __future__ import annotations

import json
import os
import pprint
import re
import sys
import zlib

import numpy as np
from scipy.signal import butter, sosfiltfilt

from ..render.engines import core
from . import SR, library, pack, segment
from . import solids_cells as cells

CACHE = os.path.expanduser("~/orb-work/solids/cache")
OUT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "render", "fits", "solids")
# the prototypes of an object ring as much as its hits do: modal share inside the middle half of the class's
# (`library.build_event`); the default (at or above the median) made glass_pane and ice_cube over-tonal
SHARE_BAND = (25.0, 75.0)
THIN = 6  # a cell with fewer clips is fitted from all of them and has no held-out set

# which statistic an action is measured with
STAT = {"drop": "bounce", "spin": "spin", "rattle": "rattle", "crush": "rattle", "break": "break", "scrape": "cont",
        "roll": "cont", "creak": "creak", "squeak": "creak", "knock": "bounce"}


# -- contact schedules ------------------------------------------------------------


def contacts(x: np.ndarray, sr: int = SR, min_gap: float = 0.012, top_db: float = 42.0, rise_db: float = 7.0,
             over_floor: float = 12.0) -> tuple[np.ndarray, np.ndarray]:
    """(onset samples, peak amplitudes) of every contact of a recording.

    A contact is a run of frames (1 ms) in which the level stands `rise_db`
    over the lowest level of the 8 ms before, within `top_db` of the loudest
    frame and `over_floor` over the recording's floor. One run is one
    contact, however long its attack: its onset is the first sample over 30 %
    of the run's peak, its level the peak from there to 30 ms on (or to the
    next contact). Contacts closer than `min_gap` are one, the louder.

    `segment.onsets` is not used here: it drops a contact that follows any
    rise within `min_gap` (a ring's own unrest hides the next bounce), and it
    places an onset on a ring that has not died 16 ms early, where a 12 ms
    level window then misses the contact itself (measured on click trains of
    known ratio, third pass)."""
    # the rise is looked for in the differenced signal: a contact is broadband, what it lands on (the ring of
    # the one before, two modes beating) is not
    e, h = segment.envelope_db(np.diff(x, prepend=x[:1]), sr)
    if len(e) < 16:
        return np.zeros(0, dtype=int), np.zeros(0)
    lag = 8
    floor = float(np.percentile(e, 10))
    low = np.full(len(e), np.inf)
    for j in range(1, lag + 1):  # lowest level of the 8 frames before
        low[j:] = np.minimum(low[j:], e[:-j])
    cand = (e - low > rise_db) & (e > max(floor + over_floor, e.max() - top_db))
    idx = np.nonzero(cand)[0]
    if not len(idx):
        return np.zeros(0, dtype=int), np.zeros(0)
    cut = np.nonzero(np.diff(idx) > 2)[0]  # a run may miss a frame or two
    starts, ends = np.r_[idx[0], idx[cut + 1]], np.r_[idx[cut], idx[-1]]
    a = np.abs(x)
    ad = np.abs(np.diff(x, prepend=x[:1]))
    on = []
    for s, t in zip(starts, ends):
        # from 2 ms before the run only: further back is the ring of the contact before, not this one
        lo, hi = max(0, (s - 2) * h), min(len(x), (t + 4) * h)
        seg = ad[lo:hi]
        if not len(seg):
            continue
        on.append(lo + int(np.argmax(seg >= 0.3 * seg.max())))
    on = np.asarray(sorted(set(on)), dtype=int)
    k = int(0.03 * sr)
    nxt = np.r_[on[1:], len(x)]
    pk = np.array([a[s : max(s + 1, min(s + k, n_))].max() for s, n_ in zip(on, nxt)])
    keep = np.ones(len(on), dtype=bool)
    g = int(min_gap * sr)
    i = 0
    for j in range(1, len(on)):  # closer than min_gap: one contact, the louder
        if on[j] - on[i] < g:
            if pk[j] > pk[i]:
                keep[i] = False
                i = j
            else:
                keep[j] = False
        else:
            i = j
    return on[keep], pk[keep]


def schedule(x: np.ndarray, sr: int = SR, min_gap: float = 0.012, top_db: float = 42.0):
    """(onset times s, peak levels dB re the loudest) of every contact."""
    on, pk = contacts(x, sr, min_gap, top_db)
    if not len(on):
        return np.zeros(0), np.zeros(0)
    return on / sr, 20.0 * np.log10(np.maximum(pk, 1e-9) / max(float(np.abs(x).max()), 1e-9))


def _active(x: np.ndarray, sr: int, down: float = 30.0):
    """(start, end) samples of the part within `down` dB of the loudest 50 ms."""
    e, h = segment.envelope_db(x, sr, hop=0.005, win=0.05)
    if len(e) < 4:
        return 0, len(x)
    on = np.nonzero(e > e.max() - down)[0]
    return int(on[0] * h), int(min(len(x), (on[-1] + 1) * h + int(0.05 * sr)))


def stats_bounce(x: np.ndarray, sr: int = SR) -> dict:
    """A drop: the impact, the bounces, the chatter. Bounces are the contacts
    within 14 dB of the impact and at least 30 ms apart, up to the first long
    pause; `ratio` is the factor between successive intervals (least squares
    on log interval against bounce number: the restitution of an ideal
    bounce), `irr` what is left over, `db_per` the level step per bounce. The
    quieter contacts in between are the chatter: how many per bounce, how
    loud, how spread."""
    t, lv = schedule(x, sr)
    if len(t) < 3:
        return {"n": float(len(t))}
    i0 = int(np.argmax(lv[: max(2, len(lv) // 2)]))  # the impact: the loudest contact of the first half
    t, lv = t[i0:] - t[i0], lv[i0:] - lv[i0]
    gap = np.nonzero(np.diff(t) > 0.7)[0]  # the next drop of the same recording is not a bounce
    if len(gap):
        t, lv = t[: gap[0] + 1], lv[: gap[0] + 1]
    big = [0]
    for i in range(1, len(t)):
        if lv[i] > -14.0 and t[i] - t[big[-1]] >= 0.03:
            big.append(i)
    small = np.setdiff1d(np.arange(len(t)), big)
    out = {"n": float(len(big)), "span": float(t[-1]), "chat": float(len(small)) / len(big)}
    if len(small) >= 2:
        out.update(chat_lv=float(np.median(lv[small])), chat_sd=float(np.std(lv[small])))
    d = np.diff(t[big])
    if len(d) >= 1:
        out["d0"] = float(d[0])
        out["d_med"] = float(np.median(d))
        out["db_per"] = float(np.polyfit(np.arange(len(big)), lv[big], 1)[0])
    if len(d) >= 2:
        k = np.arange(len(d))
        co = np.polyfit(k, np.log(d), 1)
        out["ratio"] = float(np.exp(co[0]))
        out["irr"] = float(np.std(np.log(d) - np.polyval(co, k)))
    return out


def _env(x: np.ndarray, sr: int, rate: float = 1000.0) -> np.ndarray:
    """Amplitude envelope at `rate` Hz (RMS over 2 / rate s)."""
    h = int(sr / rate)
    c = np.concatenate([[0.0], np.cumsum(x * x)])
    idx = np.arange(0, max(len(x) - 2 * h, 1), h)
    return np.sqrt((c[idx + 2 * h] - c[idx]) / (2 * h) + 1e-16)


def _mod_peak(env: np.ndarray, rate: float, lo: float, hi: float):
    """(frequency, prominence dB) of the strongest envelope line in lo..hi Hz."""
    e = env / max(float(env.mean()), 1e-12) - 1.0
    n = len(e)
    if n < 16:
        return 0.0, 0.0
    S = np.abs(np.fft.rfft(e * np.hanning(n), 4 * n)) ** 2
    f = np.fft.rfftfreq(4 * n, 1.0 / rate)
    m = (f >= lo) & (f <= hi)
    if not m.any():
        return 0.0, 0.0
    k = int(np.argmax(S[m]))
    return float(f[m][k]), float(10.0 * np.log10(S[m][k] / max(float(np.median(S[m])), 1e-20)))


def wobble(env: np.ndarray, rate: float = 2000.0, w: int = 600, hop: int = 200, lo: float = 8.0):
    """(time s, wobble rate Hz) of the windows whose envelope is periodic:
    first peak of the autocorrelation after its first zero crossing."""
    tt, ff = [], []
    for i in range(0, len(env) - w, hop):
        e = np.log(env[i : i + w] + 1e-6)
        e = (e - np.polyval(np.polyfit(np.arange(w), e, 2), np.arange(w))) * np.hanning(w)
        r = np.fft.irfft(np.abs(np.fft.rfft(e, 4 * w)) ** 2)[:w]
        r = r / max(float(r[0]), 1e-12)
        l1 = int(rate / lo)
        neg = np.nonzero(r[:l1] < 0)[0]
        if not len(neg) or neg[0] >= l1 - 2:
            continue
        k = int(neg[0]) + int(np.argmax(r[neg[0] : l1]))
        if r[k] > 0.35:
            tt.append((i + w / 2) / rate)
            ff.append(rate / k)
    return np.asarray(tt), np.asarray(ff)


def stats_spin(x: np.ndarray, sr: int = SR) -> dict:
    """A coin or lid spinning down. Mostly it is a rolling contact (the
    statistics of `stats_cont`); where the envelope is periodic the wobble
    rate is read off it (`f0`, with the share of the windows that had one)."""
    out = stats_cont(x, sr)
    if not out:
        return {}
    s, e = _active(x, sr, 36.0)
    env = _env(x[s:e], sr, 2000.0)
    ed = 20.0 * np.log10(env + 1e-9)
    tt, ff = wobble(env)
    n = max(1, (len(env) - 600) // 200)
    out.update(dur=float(len(env) / 2000.0), tracked=float(len(ff)) / n,
               db_s=float(np.polyfit(np.arange(len(ed)) / 2000.0, ed, 1)[0]) if len(ed) > 400 else 0.0)
    if len(ff) >= 3:
        out["f0"] = float(np.median(ff))
    return out


def stats_rattle(x: np.ndarray, sr: int = SR) -> dict:
    """Many small collisions: rate (1/s), irregularity of the intervals (CV),
    level spread (dB), and the shake: rate and depth of the slow envelope;
    the band spectrum of the active part (`lv_band`, dB re total) and its crest (dB)."""
    s, e = _active(x, sr)
    y = x[s:e]
    t, lv = schedule(y, sr, min_gap=0.006, top_db=36.0)
    dur = len(y) / sr
    out = {"dur": float(dur), "n": float(len(t)), "lv_band": [round(float(v), 1) for v in band_db(y, sr)],
           "crest": float(20.0 * np.log10(np.abs(y).max() / max(float(np.sqrt(np.mean(y**2))), 1e-12))) if len(y) else 0.0}
    if len(t) >= 4:
        d = np.diff(t)
        out.update(rate=float(len(t) / max(dur, 0.05)), cv=float(np.std(d) / max(np.mean(d), 1e-6)), lv_sd=float(np.std(lv)),
                   db_s=float(np.polyfit(t, lv, 1)[0]) if np.ptp(t) > 0.1 else 0.0)
    env = _env(y, sr, 100.0)
    if len(env) > 60:
        f, pr = _mod_peak(env, 100.0, 1.5, 12.0)
        out.update(shake=f, shake_db=pr)
    return out


def _centroid(x: np.ndarray, sr: int) -> float:
    if len(x) < 64:
        return 0.0
    S = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1.0 / sr)
    return float(np.sum(f * S) / max(float(np.sum(S)), 1e-30))


def stats_break(x: np.ndarray, sr: int = SR) -> dict:
    """A fracture: the impact, then the fragments. `n` contacts after the
    impact, `tau` their mean arrival time (the constant of an exponentially
    thinning shower), levels re the impact (mean, spread, dB per second),
    the centroid of the shower over that of the impact, and how long it lasts;
    over the whole sound, its crest (dB) and the band spectrum from the impact
    on (`lv_band`, dB re total: the colour of the fracture, which is the
    material tearing as much as the pieces ringing)."""
    t, lv = schedule(x, sr, min_gap=0.008, top_db=45.0)
    if len(t) < 1:
        return {}
    i0 = int(np.argmax(lv))
    t0 = t[i0]
    tf, lf = t[i0 + 1 :] - t0, lv[i0 + 1 :]
    s0 = int(t0 * sr)
    e, h = segment.envelope_db(x[s0:], sr, hop=0.005, win=0.02)
    last = np.nonzero(e > e.max() - 40.0)[0]
    out = {"n": float(len(tf)), "dur": float((last[-1] + 1) * h / sr) if len(last) else 0.0,
           "c0": _centroid(x[s0 : s0 + int(0.04 * sr)], sr),
           "crest": float(20.0 * np.log10(np.abs(x).max() / max(float(np.sqrt(np.mean(x**2))), 1e-12))),
           "lv_band": [round(float(v), 1) for v in band_db(x[s0:], sr)]}
    if len(tf) >= 3:
        out.update(tau=float(np.mean(tf)), lv=float(np.mean(lf)), lv_sd=float(np.std(lf)),
                   db_s=float(np.polyfit(tf, lf, 1)[0]) if np.ptp(tf) > 0.1 else 0.0,
                   gap=float(np.median(np.diff(tf))) if len(tf) > 1 else 0.0)
        c1 = _centroid(x[s0 + int(0.15 * sr) : s0 + int(0.15 * sr) + int(0.5 * sr)], sr)
        if out["c0"] > 0 and c1 > 0:
            out["c_ratio"] = float(c1 / out["c0"])
    return out


def band_db(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """ERB band powers in dB re their sum."""
    p = core.band_power(x, sr)
    return 10.0 * np.log10(np.maximum(p, 1e-20) / max(float(p.sum()), 1e-20))


def floor_db(x: np.ndarray, sr: int = SR) -> float:
    """The bed of a whole sound as the full check reads it: 10th percentile of
    the 10 ms frame levels re the loudest, over the sound as given (callers
    pass `trim(x)`, as the check does: the digital silence a recording is
    padded with is no bed)."""
    P = 10.0 ** (metrics.logmel(x, sr)[: max(3, len(x) // 480 - 1)] / 10.0)
    lw = 10.0 * np.log10(P.sum(axis=1) + 1e-12)
    return max(float(np.percentile(lw, 10) - lw.max()), -100.0)


def contact_stats(x: np.ndarray, sr: int = SR) -> dict:
    """The contacts of a sustained sound over the whole of it (`contacts`):
    their rate (/ s), the coefficient of variation of their intervals, the
    spread of their peak levels (dB), and the band spectrum of what is left
    between them (`lv_bed`: 20 ms frames clear of every contact by 30 ms and
    within 40 dB of the loudest; dB re total, as `lv`)."""
    on, pk = contacts(x, sr)
    out = {"floor": floor_db(trim(x, sr), sr), "c_rate": float(len(on) / max(len(x) / sr, 1e-3))}
    if len(on) >= 4:
        d = np.diff(on) / sr
        out.update(c_cv=float(np.std(d) / max(float(np.mean(d)), 1e-6)),
                   c_sd=float(np.std(20.0 * np.log10(np.maximum(pk, 1e-9)))))
    h = int(0.02 * sr)
    m = len(x) // h
    if m >= 8:
        busy = np.zeros(m, dtype=bool)
        for o in on:
            busy[max(0, int(o) // h - 1) : int(o + 0.03 * sr) // h + 1] = True
        lvf = 10.0 * np.log10(np.mean(x[: m * h].reshape(m, h) ** 2, axis=1) + 1e-20)
        quiet = ~busy & (lvf > lvf.max() - 40.0)
        if quiet.sum() >= 5:
            out["lv_bed"] = [round(float(v), 1) for v in band_db(x[: m * h].reshape(m, h)[quiet].ravel(), sr)]
    return out


def stats_cont(x: np.ndarray, sr: int = SR) -> dict:
    """A scrape or a roll: band spectrum (dB re total, key `lv`), spectral
    centroid, depth of the envelope (sd of its level, dB, 20 ms frames), its
    corner (Hz, where the envelope spectrum is 6 dB down), the strongest
    periodic line of the envelope (rotation: 1.5 .. 60 Hz), and, over the
    whole sound, its bed and its contacts (`contact_stats`)."""
    s, e = _active(x, sr, 20.0)
    y = x[s:e][: int(8.0 * sr)]
    if len(y) < 0.25 * sr:
        return {}
    env = _env(y, sr, 200.0)
    ed = 20.0 * np.log10(env + 1e-9)
    f, pr = _mod_peak(env, 200.0, 1.5, 60.0)
    E = np.abs(np.fft.rfft((env / env.mean() - 1.0) * np.hanning(len(env)))) ** 2
    fe = np.fft.rfftfreq(len(env), 1.0 / 200.0)
    cum = np.cumsum(E[1:]) / max(float(np.sum(E[1:])), 1e-20)
    return {"lv": [round(float(v), 1) for v in band_db(y, sr)], "centroid": _centroid(y[: int(2.0 * sr)], sr),
            "depth": float(np.std(ed)), "corner": float(fe[1:][int(np.searchsorted(cum, 0.5))]), "rot": f, "rot_db": pr,
            "dur": float(len(y) / sr), "db_s": float(np.polyfit(np.arange(len(ed)) / 200.0, ed, 1)[0]) if len(ed) > 40 else 0.0,
            **contact_stats(trim(x, sr, long=8.0), sr)}


def f0_track(x: np.ndarray, sr: int = SR, lo: float = 40.0, hi: float = 4000.0, frame: float = 0.04, hop: float = 0.01):
    """(f0 Hz, periodicity 0..1) per frame by normalised autocorrelation: its
    highest peak after its first minimum. (Taken from the shortest lag on, as
    it was, anything low-passed reads as periodic at the highest rate allowed:
    the autocorrelation of a smooth signal is still near 1 there.)"""
    y = sosfiltfilt(butter(2, [lo, min(6000.0, 0.45 * sr)], btype="bandpass", fs=sr, output="sos"), x)
    w, h = int(frame * sr), int(hop * sr)
    l0, l1 = int(sr / hi), int(sr / lo)
    f0, per = [], []
    for i in range(0, len(y) - w - l1, h):
        a = y[i : i + w + l1]
        a = a - a.mean()
        S = np.fft.rfft(a, 2 * len(a))
        r = np.fft.irfft(np.abs(S) ** 2)[: l1 + 1]
        if r[0] <= 1e-12:
            f0.append(0.0)
            per.append(0.0)
            continue
        r = r / r[0] * (len(a) / (len(a) - np.arange(l1 + 1)))
        up = np.nonzero(np.diff(r) > 0)[0]
        if not len(up) or up[0] >= l1 - 1:  # it never comes back up: no period in range
            f0.append(0.0)
            per.append(0.0)
            continue
        k0 = max(l0, int(up[0]))
        k = k0 + int(np.argmax(r[k0:]))
        f0.append(sr / k)
        per.append(float(np.clip(r[k], 0.0, 1.0)))
    return np.asarray(f0), np.asarray(per)


def stats_creak(x: np.ndarray, sr: int = SR) -> dict:
    """A creak or squeak: the stick-slip rate (median f0 of the periodic
    frames), its range (octaves, 10th..90th percentile), its wander (cents
    between frames 10 ms apart), the periodic share, the band spectrum, and
    the friction curve as far as a recording shows it: `slope`, the level of
    the periodic frames against their rate (dB / octave)."""
    s, e = _active(x, sr, 24.0)
    y = x[s:e][: int(8.0 * sr)]
    if len(y) < 0.2 * sr:
        return {}
    f0, per = f0_track(y, sr)
    on = per > 0.55
    out = {"voiced": float(np.mean(on)) if len(on) else 0.0, "dur": float(len(y) / sr),
           "lv": [round(float(v), 1) for v in band_db(y, sr)], "centroid": _centroid(y[: int(2.0 * sr)], sr),
           "floor": floor_db(trim(x, sr), sr)}  # the bed between the runs, read as the full check reads it
    if on.sum() >= 5:
        lf = np.log2(f0[on])
        both = on[1:] & on[:-1]
        step = 1200.0 * np.abs(np.diff(np.log2(np.maximum(f0, 1.0))))[both]
        runs = np.diff(np.nonzero(np.diff(np.r_[0, on.astype(int), 0]))[0])[::2]
        out.update(f0=float(2.0 ** np.median(lf)), range=float(np.percentile(lf, 90) - np.percentile(lf, 10)),
                   wander=float(np.median(step)) if len(step) else 0.0, run=float(np.median(runs) * 0.01))
        if on.sum() >= 8 and np.ptp(lf) > 0.3:
            w, h = int(0.04 * sr), int(0.01 * sr)
            c = np.concatenate([[0.0], np.cumsum(y * y)])
            i = np.arange(len(f0)) * h
            lvl = 10.0 * np.log10((c[np.minimum(i + w, len(y))] - c[i]) / w + 1e-16)
            out["slope"] = float(np.polyfit(lf, lvl[on], 1)[0])
    return out


STATS = {"bounce": stats_bounce, "spin": stats_spin, "rattle": stats_rattle, "break": stats_break, "cont": stats_cont,
         "creak": stats_creak}


def clip_stats(args) -> tuple[str, dict]:
    clip, kind = args
    try:
        return str(clip["id"]), STATS[kind](segment.load(clip["path"], SR), SR)
    except Exception as exc:  # one bad file must not stop a run
        return str(clip["id"]), {"error": repr(exc)}


def pool_stats(rows: list[dict]) -> dict:
    """Median of every scalar over the clips that have it (+ `<key>_sd`, the
    robust spread between clips); band spectra are averaged in dB."""
    out: dict = {"clips": len(rows)}
    keys = sorted({k for r in rows for k in r if k != "error"})
    for k in keys:
        v = [r[k] for r in rows if k in r]
        if k in ("lv", "lv_bed", "lv_band") and np.ndim(v[0]) == 1:
            out[k] = [round(float(u), 1) for u in np.median(np.asarray(v, dtype=float), axis=0)]
            continue
        v = np.asarray([u for u in v if np.isfinite(u)], dtype=float)
        if len(v):
            out[k] = float(np.median(v))
            out[k + "_sd"] = float(np.median(np.abs(v - np.median(v))) * 1.4826)
    return out


# -- objects and materials -------------------------------------------------------------


def split(name: str, man: list[dict]) -> tuple[list[dict], list[dict], bool]:
    """(clips to fit from, held-out clips, thin?) of a cell."""
    cl = cells.cell_clips(name, man=man)
    if len(cl) < THIN:
        return cl, [], True
    return ([c for c in cl if not library.held_out(str(c["id"]))], [c for c in cl if library.held_out(str(c["id"]))],
            False)


MIN_SOURCES = 3  # a cell recorded by fewer sources is `thin`: what it needs is recordings, not tuning
MAX_FOLDS = 5  # leave-one-source-out up to here; with more sources, whole sources are grouped into this many folds


def source_of(clip: dict) -> str:
    """The source of a clip: its uploader (clips of one session never sit on both sides of a split)."""
    return str(clip.get("uploader") or f"clip {clip['id']}")


def by_source(clips: list[dict]) -> dict[str, list[dict]]:
    out: dict = {}
    for c in sorted(clips, key=lambda c: str(c["id"])):
        out.setdefault(source_of(c), []).append(c)
    return out


def spread(clips: list[dict], most: int) -> list[dict]:
    """At most `most` clips, taken in turn from every source."""
    groups = [v for _, v in sorted(by_source(clips).items())]
    out: list[dict] = []
    i = 0
    while len(out) < most and any(len(g) > i for g in groups):
        out += [g[i] for g in groups if len(g) > i]
        i += 1
    return out[:most]


def folds(clips: list[dict]) -> list[list[dict]]:
    """The left-out sets of the cross-validation: one source each; with more
    than MAX_FOLDS sources, whole sources dealt (largest first) to the fold
    that has the fewest clips. Empty for a cell with a single source."""
    g = sorted(by_source(clips).values(), key=lambda v: (-len(v), str(v[0]["id"])))
    if len(g) < 2:
        return []
    if len(g) <= MAX_FOLDS:
        return g
    out: list[list[dict]] = [[] for _ in range(MAX_FOLDS)]
    for v in g:
        min(out, key=len).extend(v)
    return out


def action_clips(name: str, man: list[dict] | None = None) -> list[dict]:
    return cells.cell_clips("wood_door" if name == "knock_door" else name, man=man if man is not None else library.manifest())


ROWS = os.path.join(CACHE, "action_rows.json")
_ROWS: dict = {}


def action_rows(name: str) -> dict:
    """clip id -> schedule statistics of that recording (written by `fit_actions`)."""
    if not _ROWS and os.path.exists(ROWS):
        with open(ROWS) as fh:
            _ROWS.update(json.load(fh))
    return _ROWS.get(name, {})


def pooled_actions(name: str, clips: list[dict], base: dict | None = None) -> dict:
    """The action statistics the engine reads, pooled over `clips` only (a fold of the cross-validation)."""
    rows = action_rows(name)
    st = pool_stats([rows[str(c["id"])] for c in clips if str(c["id"]) in rows and "error" not in rows[str(c["id"])]])
    st.update({k: v for k, v in (base or {}).items() if k in ("action", "thin", "stat", "sources")})
    return st


def t30(y: np.ndarray, sr: int = SR) -> float:
    """Seconds from the peak until the 5 ms envelope is 30 dB down for good."""
    w = int(0.005 * sr)
    if len(y) < 2 * w:
        return 0.0
    e = np.sqrt(np.convolve(y**2, np.ones(w) / w, mode="same"))
    k = int(np.argmax(e))
    on = np.nonzero(e[k:] > e[k] * 10 ** (-1.5))[0]
    return float(on[-1] / sr) if len(on) else 0.0


HIT_KEYS = ("level dB", "tilt dB/oct", "log10 decay", "log2 contact")


def hit_rows(x: np.ndarray, events: list, fitted: list = (), sr: int = SR) -> tuple[np.ndarray, list]:
    """What differs between the successive hits of one recording (one object,
    one microphone): per hit its level (dB), spectral tilt (dB / octave),
    decay (log10 of T30) and contact time (log2; of the hits the event fit
    was run on, NaN for the others), each as the deviation from the
    recording's median hit; and what is left of the band spectrum once level
    and tilt are taken out (dB, per band)."""
    fc = core.band_centers()
    ev = [(s, e) for s, e in events if e - s > 0.03 * sr]
    pk = np.array([float(np.abs(x[s:e]).max()) for s, e in ev])
    ev = [se for se, p in zip(ev, pk) if p > 0.1 * pk.max()][:8]
    if len(ev) < 3:
        return np.zeros((0, 4)), []
    seg = [x[s : min(e, s + int(0.25 * sr))] for s, e in ev]
    B = np.array([10.0 * np.log10(np.maximum(core.band_power(q, sr), 1e-20)) for q in seg])
    lev = 20.0 * np.log10(np.array([float(np.abs(q).max()) for q in seg]))
    dec = np.log10(np.maximum([t30(x[s:e], sr) for s, e in ev], 0.003))
    con = np.full(len(ev), np.nan)
    for i, (s, _) in enumerate(ev):
        near = [f for f in fitted if abs(int(f["start"]) - s) < 0.01 * sr]
        if near:
            con[i] = np.log2(max(float(near[0]["inst"].get("contact", 1e-3)), 2e-5))
    if np.isfinite(con).sum() >= 2:
        con = con - np.nanmedian(con)
    else:
        con[:] = np.nan
    med = np.median(B, axis=0)
    on = med > med.max() - 30.0
    A = np.stack([np.ones(on.sum()), np.log2(fc[on])], axis=1)
    rows, rough = [], []
    for i in range(len(ev)):
        co, *_ = np.linalg.lstsq(A, (B[i] - med)[on], rcond=None)
        rough.append(np.abs((B[i] - med)[on] - A @ co))
        rows.append([lev[i] - np.median(lev), co[1], dec[i] - np.median(dec), con[i]])
    return np.asarray(rows), rough


def hit_stats(rows, rough) -> dict | None:
    """Joint spread of `hit_rows` pooled over recordings: robust sd of each,
    their correlations, the band-by-band roughness (dB) and `beta`, the tilt
    a hit gains per dB of level (least squares through the origin)."""
    rows = np.asarray(rows, dtype=float).reshape(-1, 4)
    if len(rows) < 8:
        return None
    sd = np.nanmedian(np.abs(rows - np.nanmedian(rows, axis=0)), axis=0) * 1.4826
    sd = np.where(np.isfinite(sd) & (sd > 1e-4), sd, [3.0, 0.5, 0.08, 0.5])  # no measure: the engine's default
    z = np.clip(rows / sd, -3.0, 3.0)
    corr = np.eye(4)
    c3 = np.corrcoef(z[:, :3].T)
    corr[:3, :3] = np.where(np.isfinite(c3), c3, np.eye(3))
    full = z[np.isfinite(z[:, 3])]
    if len(full) >= 8:
        c4 = np.corrcoef(full.T)
        if np.isfinite(c4).all():
            corr[3, :3] = corr[:3, 3] = c4[3, :3]
    corr = 0.9 * corr + 0.1 * np.eye(4)  # keeps it positive definite
    if np.linalg.eigvalsh(corr).min() <= 0.01:
        corr[3, :3] = corr[:3, 3] = 0.0
    r = np.concatenate([np.ravel(q) for q in rough]) if len(rough) else np.zeros(1)
    lv, tl = z[:, 0] * sd[0], z[:, 1] * sd[1]
    return {"sd": [float(v) for v in sd], "corr": [[round(float(v), 3) for v in row] for row in corr],
            "rough": float(np.median(r) * 1.4826), "beta": float(np.clip(np.sum(lv * tl) / max(np.sum(lv * lv), 1e-9), 0.0, 0.3)),
            "n": int(len(rows))}


def decay_law(f, t60, a) -> tuple[float, float, int]:
    """(T60 at 1 kHz, slope in octaves of T60 per octave of f, octaves used):
    the median T60 per octave, then a line through the octaves."""
    f, t60, a = (np.asarray(v, dtype=float) for v in (f, t60, a))
    ok = (f > 80.0) & (f < 16000.0) & (t60 > 0.003) & (a > 0)
    f, t60 = f[ok], t60[ok]
    xs, ys = [], []
    for lo in 2.0 ** np.arange(np.log2(80.0), np.log2(16000.0), 1.0):
        m = (f >= lo) & (f < 2 * lo)
        if m.sum() >= 5:
            xs.append(np.log2(lo * 2**0.5 / 1000.0))
            ys.append(np.log2(np.median(t60[m])))
    if len(xs) >= 2:
        slope, icpt = np.polyfit(xs, ys, 1)
    else:
        slope, icpt = 0.0, (ys[0] if ys else np.log2(0.05))
    return float(2.0**icpt), float(slope), len(xs)


def clamp_decays(preset: dict, law: tuple[float, float, int], longest: float) -> int:
    """A mode cannot be measured to ring much longer than the event it was
    fitted on lasted: T60 above twice the object's longest event, or above 8 x
    the object's own decay law at that frequency, is the fit running away on
    a mode it barely saw. Such modes get the bound. Returns how many."""
    k = 0
    for inst in preset.get("protos", [preset]):
        md = inst.get("modes") or {}
        if not len(md.get("f", ())):
            continue
        f, t = np.asarray(md["f"], dtype=float), np.asarray(md["t60"], dtype=float)
        cap = np.full(len(f), 2.0 * max(longest, 0.05))
        if law[2] >= 2:
            cap = np.minimum(cap, 8.0 * law[0] * 2.0 ** (law[1] * np.log2(np.maximum(f, 20.0) / 1000.0)))
        k += int(np.sum(t > cap))
        md["t60"] = np.minimum(t, cap).tolist()
        if md.get("t60b") is not None:
            md["t60b"] = np.minimum(np.asarray(md["t60b"], dtype=float), cap).tolist()
    return k


def fit_objects(jobs: int = 6, out_dir: str = OUT, log=print) -> tuple[dict, dict, list[str]]:
    """Fit every object cell and write its family. Returns (object meta,
    {material: [(f, t60, a) of every fitted mode, modal_db, contact]}, credits)."""
    man = library.manifest()
    by_id = {str(c["id"]): c for c in man}
    os.makedirs(out_dir, exist_ok=True)
    meta: dict = {}
    mats: dict = {}
    credits: list[str] = []
    for name, (mat, obj, size, _, _) in cells.OBJECTS.items():
        train, held, thin = split(name, man)
        fits = library.fit_many(train, "event", jobs, CACHE) if train else {}
        try:
            preset, protos = library.build_event(fits, by_id, max_protos=3, share_band=SHARE_BAND)
        except ValueError:
            log(f"{name}: no fitted events in {len(train)} clips")
            continue
        evs = [e for v in fits.values() for e in v]
        # the object's own decay law; no mode rings much longer than the law, or than the event it was seen in
        law = decay_law(*(np.concatenate([np.asarray((e["inst"].get("modes") or {}).get(q, ()), dtype=float) for e in evs])
                          for q in ("f", "t60", "a")))
        long = {id(e["inst"]): (e["end"] - e["start"]) / SR for e in evs}
        clamped = sum(clamp_decays(inst, law, long.get(id(inst), 1.0)) for inst in preset["protos"])
        # what differs between the successive hits of one recording
        rows, rough = [], []
        paths = {str(c["id"]): c["path"] for c in train}
        for cid, fe in fits.items():
            x = segment.load(paths[cid], SR)
            r, g = hit_rows(x, segment.events(x, SR), fe)
            rows += r.tolist()
            rough += [float(v) for q in g for v in q]
        hs = hit_stats(rows, [rough])
        prov = [pack.credit(name, c) for c in protos]
        pack.write(name, preset, prov, out_dir,
                   note=f"Solids object {mat} / {obj}: {len(evs)} events of {len(fits)} clips (scripts/fit_solids.py).")
        credits += [pack.credit(name, by_id[i]) for i in fits if fits[i]]
        bag = mats.setdefault(mat, {"f": [], "t60": [], "a": [], "modal_db": [], "contact": [], "n": [], "rows": [],
                                    "rough": []})
        bag["rows"] += rows
        bag["rough"] += rough
        for e in evs:
            md = e["inst"].get("modes") or {}
            bag["f"] += list(md.get("f", ()))
            bag["t60"] += list(md.get("t60", ()))
            bag["a"] += list(md.get("a", ()))
            bag["n"].append(len(md.get("f", ())))
            bag["modal_db"].append(float(e["diag"].get("modal_db", -140.0)))
            bag["contact"].append(float(e["inst"].get("contact", 0.001)))
        dist = [e["diag"]["dist"] for e in evs]
        meta[name] = {"material": mat, "object": obj, "size": size, "clips": len(fits), "events": len(evs), "thin": thin,
                      "held": len(held), "protos": len(preset["protos"]), "dist": float(np.median(dist)),
                      "bytes": pack.size(preset), "t60_1k": law[0], "slope": law[1], "clamped": int(clamped)}
        if hs:
            meta[name]["hits"] = hs
        log(f"{name:15s} clips {len(fits):3d} events {len(evs):3d} protos {len(preset['protos'])} "
            f"fit {np.median(dist):.1f} dB  {pack.size(preset)} B{'  THIN' if thin else ''}")
    return meta, mats, credits


def material_law(bag: dict) -> dict:
    """Decay law of a material from every fitted mode of its objects: the
    median T60 per octave, then a line through the octaves (log T60 against
    log f). `slope` is in octaves of T60 per octave of frequency."""
    f, t60, a = (np.asarray(bag[k], dtype=float) for k in ("f", "t60", "a"))
    ok = (f > 80.0) & (f < 16000.0) & (t60 > 0.003) & (a > 0)
    f, t60 = f[ok], t60[ok]
    xs, ys = [], []
    for lo in 2.0 ** np.arange(np.log2(80.0), np.log2(16000.0), 1.0):
        m = (f >= lo) & (f < 2 * lo)
        if m.sum() >= 5:
            xs.append(np.log2(lo * 2**0.5 / 1000.0))
            ys.append(np.log2(np.median(t60[m])))
    if len(xs) >= 2:
        slope, icpt = np.polyfit(xs, ys, 1)
    else:
        slope, icpt = 0.0, (ys[0] if ys else np.log2(0.05))
    share = np.maximum(np.asarray(bag["modal_db"], dtype=float), -40.0)  # "no modes at all" is not a level
    hs = hit_stats(bag.get("rows", []), [bag.get("rough", [])])
    return {**({"hits": hs} if hs else {}), "t60_1k": float(2.0**icpt), "slope": float(slope), "modes": float(np.median(bag["n"])) if bag["n"] else 0.0,
            "modal_db": float(np.median(share)) if len(share) else -140.0,
            "contact": float(np.median(bag["contact"])) if bag["contact"] else 0.001, "events": len(bag["n"]),
            "t60_oct": {int(round(1000.0 * 2.0**x)): round(float(2.0**y), 4) for x, y in zip(xs, ys)}}


def fit_actions(jobs: int = 6, log=print) -> tuple[dict, list[str]]:
    """Pooled schedule statistics of every action cell, over all its clips;
    the per-clip rows are kept (`ROWS`) so that a fold of the cross-validation
    can pool the clips it is allowed to see."""
    import multiprocessing as mp

    man = library.manifest()
    out: dict = {}
    credits: list[str] = []
    keep: dict = {}
    todo = {k: v[0] for k, v in cells.ACTIONS.items()}
    todo["knock_door"] = "knock"
    with mp.get_context("fork").Pool(jobs) as pool:
        for name, action in todo.items():
            clips = action_clips(name, man)
            res = dict(pool.map(clip_stats, [(c, STAT[action]) for c in clips], chunksize=1))
            good = [c for c in clips if res.get(str(c["id"])) and "error" not in res[str(c["id"])]]
            st = pool_stats([res[str(c["id"])] for c in good])
            n_src = len(by_source(good))
            st.update(action=action, thin=n_src < MIN_SOURCES, sources=n_src, stat=STAT[action])
            out[name] = st
            keep[name] = {str(c["id"]): res[str(c["id"])] for c in good}
            credits += [pack.credit(name, c) for c in good]
            log(f"{name:14s} {st['clips']:3d} clips {n_src:2d} sources " + " ".join(
                f"{k}={v:.3g}" for k, v in st.items() if isinstance(v, float) and not k.endswith("_sd")))
    os.makedirs(CACHE, exist_ok=True)
    with open(ROWS, "w") as fh:
        json.dump(_round(keep, 6), fh)
    _ROWS.clear()
    return out, credits


def mark_sources(objects: dict) -> dict:
    """`sources` of every object cell, and `thin` when they are fewer than MIN_SOURCES."""
    man = library.manifest()
    for name, o in objects.items():
        o["sources"] = len(by_source(cells.cell_clips(name, man=man)))
        o["thin"] = o["sources"] < MIN_SOURCES
    return objects


def _round(o, sig: int = 4):
    if isinstance(o, dict):
        return {k: _round(v, sig) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_round(v, sig) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(f"{float(o):.{sig}g}")
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def write_meta(objects: dict, materials: dict, actions: dict, credits: list[str], out_dir: str = OUT) -> None:
    """`_meta.py` (numbers the engine reads) and `_credits.py` (every clip a
    number was measured on), next to the object families."""
    head = '"""GENERATED by `scripts/fit_solids.py`; do not edit by hand. Numbers only (no audio)."""\n\n# fmt: off\n'
    with open(os.path.join(out_dir, "_meta.py"), "w") as fh:
        fh.write(head)
        for k, v in (("OBJECTS", objects), ("MATERIALS", materials), ("ACTIONS", actions)):
            fh.write(f"{k} = {pprint.pformat(_round(v), width=118, compact=True, sort_dicts=False)}\n\n")
    with open(os.path.join(out_dir, "_credits.py"), "w") as fh:
        fh.write(head + "CREDITS = (\n" + "".join(f"    {c!r},\n" for c in sorted(set(credits))) + ")\n")
    pack.write_index(out_dir)


# -- analysis-by-synthesis: the engine's free parameters -------------------------------

from . import metrics  # noqa: E402

# the engine cell rendered against the recordings of an action cell (default: same name)
CAL_PRESET = {"break_ceramic": "break_plate", "break_wood": "crack_plank", "break_ice": "crack_ice",
              "squeak_rub": "squeak_plastic"}
CONT = ("scrape", "roll", "spin", "creak", "squeak", "rattle", "crush")


def trim(x: np.ndarray, sr: int = SR, long: float = 4.0, down: float = 30.0) -> np.ndarray:
    """A recording from just before its first sample within `down` dB of the peak, at most `long` s."""
    e = np.abs(x)
    pk = float(e.max()) if len(e) else 0.0
    if pk <= 0:
        return x[:0]
    i = np.nonzero(e > pk * 10.0 ** (-down / 20.0))[0]
    a = max(0, int(i[0]) - int(0.005 * sr))
    return x[a : min(len(x), int(i[-1]) + int(0.3 * sr), a + int(long * sr))]


def _rms(x) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0


def match(ref: np.ndarray, y: np.ndarray) -> np.ndarray:
    """`y` at the length and RMS of `ref`."""
    y = np.r_[y, np.zeros(max(0, len(ref) - len(y)))][: len(ref)]
    return y * (_rms(ref) / max(_rms(y), 1e-12))


def engine_audio(preset: str, n: int, seed: int, action: str = "", **kw) -> np.ndarray:
    """The engine's cell, mono, `n` samples; sustained actions fill the length."""
    from ..render.engines import solids as eng

    if action in CONT:
        kw.setdefault("duration", n / SR)
    return eng.render(preset, n, SR, np.random.default_rng(seed), crng=np.random.default_rng(1000 + seed), channels=1, **kw)


def whole_scores(ref: np.ndarray, y: np.ndarray) -> dict:
    """Unpaired distances between two whole recordings of an action."""
    y = match(ref, y)
    return {"spectrum": metrics.spectrum_distance(ref, y, SR), "modspec": metrics.modspec_distance(ref, y, SR),
            "feat": metrics.feature_distance(metrics.features(ref, SR), metrics.features(y, SR))}


def loudest(path: str, long: float = 1.2):
    """The loudest event of a recording (at most `long` s), or None."""
    x = segment.load(path, SR)
    ev = segment.events(x, SR)
    if not ev:
        return None
    s, e = max(ev, key=lambda se: float(np.abs(x[se[0] : se[1]]).max()))
    y = x[s : min(e, s + int(long * SR))]
    return y if len(y) > 0.03 * SR else None


def _pair(a: np.ndarray, b: np.ndarray) -> float:
    """Peak normalised cross-correlation of two onset-aligned hits (first 100 ms, lags within 1 ms)."""
    n = min(len(a), len(b), int(0.1 * SR))
    a, b = a[:n], b[:n]
    d = np.sqrt(np.sum(a**2) * np.sum(b**2)) + 1e-30
    return float(max(abs(np.sum(a[max(0, -k) : n - max(0, k)] * b[max(0, k) : n - max(0, -k)])) for k in range(-48, 49)) / d)


def successive(hits: list[np.ndarray]) -> tuple[list, list]:
    """(waveform correlations, feature distances) of each hit with the next."""
    f = [metrics.features(h, SR) for h in hits]
    return ([_pair(hits[i], hits[i + 1]) for i in range(len(hits) - 1)],
            [metrics.feature_distance(f[i], f[i + 1]) for i in range(len(hits) - 1)])


def clip_hits(x: np.ndarray, n: int, most: int = 6) -> list[np.ndarray]:
    """The first `most` hits of a recording that are within 20 dB of its loudest, `n` samples each."""
    ev = [x[s : min(e, s + n)] for s, e in segment.events(x, SR)]
    pk = max((float(np.abs(h).max()) for h in ev), default=0.0)
    return [h for h in ev if len(h) > 0.05 * SR and np.abs(h).max() > 0.1 * pk][:most]


def _bisect(fn, lo: float, hi: float, iters: int = 7) -> tuple[float, bool]:
    """Root of an increasing `fn` in lo..hi; (x, True) with x a bound when there is none inside."""
    if fn(lo) >= 0.0:
        return lo, True
    if fn(hi) <= 0.0:
        return hi, True
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if fn(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi), False


def _hit_job(cell: str) -> tuple[str, dict]:
    """What a single hit of an object cell needs beyond its fitted family, by
    rendering it against its training recordings:

    damp     the damping state of the recorded objects (resting on something,
             held): the factor on every decay that makes the median T30 of the
             engine's hits that of the recordings' loudest events; fitted
             first, and again once the hit-to-hit spread is in place
    vx       the factor on the drawn hit-to-hit spread that makes the feature
             distance between successive hits that of real successive hits
    ph_jit   (engine hits more alike than real ones) the modes' phase spread
    frozen   (less alike) the share of the residual that is the object's own
             and repeats from hit to hit

    The renders use other seeds and objects than `scripts/eval_actions.py`."""
    from ..render.engines import solids as eng
    from ..render.fits import solids as lib

    name = f"hit_{cell}"
    train, _, _ = split(cell, library.manifest())
    cal: dict = {}
    lib.CALIB[name] = cal
    out: dict = {}

    def r(n, seed, obj):
        return eng.render(name, n, SR, np.random.default_rng(seed), crng=np.random.default_rng(obj), channels=1)

    real = [t30(y) for y in (loudest(c["path"], 2.0) for c in train[:16]) if y is not None]

    def damping():
        if len(real) < 5:
            return
        want = float(np.median(real))

        def dec(ld):  # increasing in -log damping
            cal["damp"] = float(2.0**-ld)
            return float(np.log(max(np.median([t30(r(2 * SR, 300 + s, 400 + s)) for s in range(16)]), 1e-3) / want))

        ld, edge = _bisect(dec, -5.0, 3.0)
        cal["damp"] = float(2.0**-ld)
        out.update(t30_real=want, t30_engine=float(want * np.exp(dec(ld))), t30_clips=len(real), damp_edge=edge)

    damping()
    n = int(0.25 * SR)
    nb = core.N_BANDS
    blk = {"spec": slice(0, nb), "decay": slice(nb, nb + metrics.GROUPS), "rise": slice(nb + metrics.GROUPS, nb + metrics.GROUPS + 1),
           "mod": slice(nb + metrics.GROUPS + 1, None)}

    def stats(sets):  # medians over successive pairs: waveform correlation, feature distance and its blocks
        c_, d_ = [], {q: [] for q in ("feat", *blk)}
        for hits in sets:
            f = [metrics.features(h, SR) for h in hits]
            for a in range(len(hits) - 1):
                c_.append(_pair(hits[a], hits[a + 1]))
                df = f[a] - f[a + 1]
                d_["feat"].append(float(np.linalg.norm(df)))
                for q, sl in blk.items():
                    d_[q].append(float(np.sqrt(np.mean(df[sl] ** 2) * (sl.stop - sl.start if sl.stop else len(df) - sl.start))))
        return {"corr": float(np.median(c_)), **{q: float(np.median(v)) for q, v in d_.items()}}

    sets = [ev for ev in (clip_hits(segment.load(c["path"], SR), n) for c in train[:40]) if len(ev) >= 3]
    pairs = sum(len(ev) - 1 for ev in sets)
    if pairs >= 4:
        want = stats(sets)

        def var():
            return stats([[r(n, 600 + sd, 700 + ob) for sd in range(6)] for ob in range(6)])

        edges = {}

        def fit(key, block, lo, hi, log2=False):
            def fn(v):
                cal[key] = float(2.0**v) if log2 else float(v)
                return float(np.log(max(var()[block], 1e-6) / max(want[block], 1e-6)))

            v, edges[key] = _bisect(fn, lo, hi, 5)
            cal[key] = float(2.0**v) if log2 else float(v)

        def blocks():
            fit("vx", "spec", -3.0, 3.0, True)
            fit("dx", "decay", 0.0, 2.0)
            fit("rx", "rise", 0.0, 6.0)

        blocks()
        c0 = var()["corr"]
        if c0 > want["corr"] + 0.05:  # too alike: the phases of the modes differ from hit to hit

            def alike(p):
                cal["ph_jit"] = float(p)
                return want["corr"] - var()["corr"]

            cal["ph_jit"] = float(_bisect(alike, 0.0, 3.2, 5)[0])
        elif c0 < want["corr"] - 0.05:  # too different: part of the noise is the object's own

            def own(p):
                cal["frozen"] = float(p)
                return var()["corr"] - want["corr"]

            cal["frozen"] = float(_bisect(own, 0.0, 1.0, 5)[0])
        blocks()
        # the spread is centred per region, but a hit rings as long as its longest region: with the spread on,
        # the median ring is longer than without. The damping is what is left to set it, so it is fitted last.
        damping()
        got = var()
        out.update(pairs=pairs, edge=",".join(q for q, e in edges.items() if e) or "-",
                   **{f"{q}_real": v for q, v in want.items()}, **{f"{q}_engine": v for q, v in got.items()})
    return name, {**cal, **out}


def _write_calib(calib: dict, out_dir: str = OUT) -> None:
    with open(os.path.join(out_dir, "_calib.py"), "w") as fh:
        fh.write('"""GENERATED by `scripts/fit_solids.py hits | calibrate`; do not edit by hand. Numbers only."""\n\n# fmt: off\n')
        text = pprint.pformat(_round(calib), width=118, compact=True, sort_dicts=False)
        fh.write("CALIB = " + re.sub(r"\bnan\b", "None", text) + "\n")  # a score that could not be measured


def calibrate_hits(jobs: int = 6, out_dir: str = OUT, log=print) -> dict:
    """`_hit_job` for every fitted object cell, one process per cell. Objects
    with fewer than five recordings to measure a decay on rest as the median
    fitted object of their material does."""
    import multiprocessing as mp

    from ..render.fits import solids as lib

    calib = {k: v for k, v in lib.CALIB.items() if not k.startswith("hit_")}
    with mp.get_context("fork").Pool(jobs) as pool:
        res = dict(pool.imap_unordered(_hit_job, list(lib.OBJECTS), chunksize=1))
    for name in sorted(res):
        v = res[name]
        if "damp" not in v:
            mat = lib.OBJECTS[name[4:]]["material"]
            d = [w["damp"] for k, w in res.items() if "t30_real" in w and lib.OBJECTS[k[4:]]["material"] == mat]
            v["damp"] = float(np.median(d)) if d else 1.0
            v["damp_from"] = "material" if d else "none"
        calib[name] = v
        log(f"{name:20s} " + " ".join(f"{k}={x:.3g}" if isinstance(x, float) else f"{k}={x}" for k, x in v.items()))
    _write_calib(calib, out_dir)
    return calib


# the statistics of a rendered action that have to be those of its recordings (`scripts/eval_actions.py` tests these)
CAL_KEYS = {"bounce": ("d0", "ratio", "n"), "rattle": ("rate", "cv"), "break": ("n", "tau", "lv", "crest"), "cont": ("centroid", "depth"),
            "spin": ("centroid", "db_s", "floor"), "creak": ("f0", "voiced", "floor"),
            "roll": ("centroid", "depth", "floor", "c_rate"), "crush": ("rate", "cv", "crest")}  # an action of its own before its statistics kind
# engine parameters no statistic gives directly: name -> (low, high, start, "log" | "lin"). Ranges are where the
# search starts; one that ends at a bound is widened.
_SCHED = {"d0_x": (0.5, 2.0, 1.0, "log"), "ratio_x": (0.75, 1.3, 1.0, "log"), "n_x": (0.4, 3.0, 1.0, "log")}
_BODY = {"tilt": (-9.0, 9.0, 0.0, "lin"), "depth_x": (0.05, 3.0, 0.5, "log"), "modal_db": (-40.0, 6.0, -12.0, "lin")}
CAL_PARAMS = {
    "drop": _SCHED, "knock": _SCHED,
    "rattle": {"rate_x": (0.3, 6.0, 1.0, "log"), "cv_x": (0.2, 5.0, 1.0, "log")},
    "crush": {"rate_x": (0.3, 6.0, 1.0, "log"), "cv_x": (0.2, 5.0, 1.0, "log"), "cut": (1.0, 30.0, 6.0, "log"),
              "crack_db": (-6.0, 24.0, 9.0, "lin"), "grit_db": (-40.0, 30.0, -12.0, "lin"), "grit_ms": (0.5, 30.0, 4.0, "log")},
    "break": {"n_x": (0.2, 8.0, 1.0, "log"), "tau_x": (0.25, 4.0, 1.0, "log"), "cut": (1.0, 30.0, 4.0, "log"),
              "crack_db": (-6.0, 24.0, 6.0, "lin"), "wash_db": (-50.0, -10.0, -30.0, "lin"), "frag": (0.5, 2.0, 1.0, "log"),
              "lv_add": (-12.0, 24.0, 0.0, "lin"), "grit_db": (-40.0, 12.0, -12.0, "lin"), "grit_ms": (0.5, 30.0, 4.0, "log")},
    "scrape": _BODY, "roll": {**_BODY, "rate_x": (0.3, 4.0, 1.0, "log"), "bump_db": (-30.0, 30.0, 6.0, "lin")},
    "spin": {**_BODY, "modal_db": (-24.0, 12.0, -8.0, "lin"), "db_add": (-12.0, 12.0, 0.0, "lin"),
             "rim_db": (0.0, 40.0, 24.0, "lin"), "rim_eff": (0.05, 1.0, 0.2, "log")},
    "creak": {"f0_x": (0.25, 4.0, 1.0, "log"), "voiced_x": (0.05, 8.0, 1.0, "log"), "modal_db": (-40.0, 6.0, -12.0, "lin"),
              "tilt": (-9.0, 9.0, 0.0, "lin"), "bed_db": (-60.0, -20.0, -40.0, "lin"), "grit": (0.3, 4.0, 1.0, "log")},
}
CAL_PARAMS["squeak"] = CAL_PARAMS["creak"]


def nelder_mead(f, x0: np.ndarray, step: float, budget: int) -> tuple[np.ndarray, float, int]:
    """Minimum of f from x0 (simplex of side `step`), at most `budget` calls."""
    n = len(x0)
    S = [np.asarray(x0, dtype=float)]
    for i in range(n):
        v = S[0].copy()
        v[i] += step if v[i] + step <= 1.0 else -step
        S.append(v)
    F = [f(v) for v in S]
    k = n + 1
    while k < budget:
        o = np.argsort(F)
        S, F = [S[i] for i in o], [F[i] for i in o]
        if F[-1] - F[0] < 1e-3 and max(float(np.abs(v - S[0]).max()) for v in S[1:]) < 0.01:
            break
        c = np.mean(S[:-1], axis=0)
        xr = c + (c - S[-1])
        fr = f(xr)
        k += 1
        if fr < F[0]:
            xe = c + 2.0 * (c - S[-1])
            fe = f(xe)
            k += 1
            S[-1], F[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < F[-2]:
            S[-1], F[-1] = xr, fr
        else:
            xc = c + 0.5 * ((xr if fr < F[-1] else S[-1]) - c)
            fc = f(xc)
            k += 1
            if fc < min(fr, F[-1]):
                S[-1], F[-1] = xc, fc
            else:
                S = [S[0]] + [S[0] + 0.5 * (v - S[0]) for v in S[1:]]
                F = [F[0]] + [f(v) for v in S[1:]]
                k += n
    i = int(np.argmin(F))
    return S[i], float(F[i]), k


_BASE: dict = {}  # the shipped action statistics of a cell, as loaded (a fold replaces them while it runs)


def _act_job(args) -> tuple[tuple[str, int], dict]:
    """Closed loop for one action cell: the engine's parameters that make the
    rendered cell measure what its training recordings measure. The cost is
    the squared distance of the cell's schedule statistics (medians and, at a
    quarter of the weight, means over the renders against the recordings, in
    units of the recordings' own spread or 10 % of the median) plus four
    times the squared composite distance (spectrum, modulation spectrum,
    features, log-mel; each in units of recording against recording). Nelder-
    Mead in the box's own coordinates, restarted from the optimum and from a
    random point; a bound the optimum leans on is moved out and the search
    repeated (twice at most; `edge` lists what still leans).

    `fold` < 0 is the fit that ships: recordings taken in turn from every
    source. `fold` >= 0 is one fold of the cross-validation: the sources of
    `folds(...)[fold]` are not seen at all (neither by the search nor by the
    schedule statistics the engine reads, which are pooled again without
    them); the search is the shipped fit's own (same starts, rounds, budget
    and number of recordings), so that a held-out number is not lower for
    having been searched less. `folds` is deterministic, so the fold's index
    says what was left out."""
    name, max_clips, fold = args
    from ..render.fits import solids as lib

    action = "knock" if name == "knock_door" else cells.ACTIONS[name][0]
    clips = action_clips(name)
    base = _BASE.setdefault(name, dict(lib.ACTIONS.get(name, {})))
    left: list[dict] = []
    if fold >= 0:
        left = folds(clips)[fold]
        gone = {str(c["id"]) for c in left}
        clips = [c for c in clips if str(c["id"]) not in gone]
        lib.ACTIONS[name] = pooled_actions(name, clips, base)
    elif base:
        lib.ACTIONS[name] = dict(base)
    refs = [trim(segment.load(c["path"], SR)) for c in spread(clips, max_clips)]
    refs = [r for r in refs if len(r) > 0.15 * SR]
    spec = CAL_PARAMS.get(action)
    if not refs or not spec:
        return (name, fold), {}
    preset = CAL_PRESET.get(name, name)
    stat, keys = STATS[STAT[action]], CAL_KEYS.get(action, CAL_KEYS[STAT[action]])

    def stats(y):
        try:
            return stat(y, SR)
        except Exception:
            return {}

    def score(ref, y):
        y = match(ref, y)
        return {**whole_scores(ref, y), "logmel": metrics.logmel_distance(ref, y, SR)}

    real = [stats(r) for r in refs]
    tgt = {}
    for k in keys:
        a = np.array([s[k] for s in real if np.isfinite(s.get(k, np.nan))], dtype=float)
        if len(a):
            med = float(np.median(a))
            tgt[k] = (med, float(np.mean(a)), max(float(np.median(np.abs(a - med)) * 1.4826), 0.1 * abs(med), 1e-9))
    rr = [score(refs[i], refs[j]) for i in range(len(refs)) for j in [j for j in range(len(refs)) if j != i][:3]]
    unit = {k: max(float(np.median([r[k] for r in rr])), 1e-6) for k in rr[0]} if rr else None
    names = list(spec)
    box = {k: list(spec[k][:2]) for k in names}
    last: dict = {}

    def to_x(u):
        p = {}
        for k, v in zip(names, np.clip(u, 0.0, 1.0)):
            lo, hi = box[k]
            p[k] = float(lo * (hi / lo) ** v) if spec[k][3] == "log" else float(lo + (hi - lo) * v)
        return p

    def to_u(p):
        u = []
        for k in names:
            lo, hi = box[k]
            u.append(np.log(p[k] / lo) / np.log(hi / lo) if spec[k][3] == "log" else (p[k] - lo) / (hi - lo))
        return np.clip(np.asarray(u, dtype=float), 0.0, 1.0)

    def cost(u):
        u = np.asarray(u, dtype=float)
        out = float(100.0 * np.sum(np.square(u - np.clip(u, 0.0, 1.0))))
        lib.CALIB[name] = to_x(u)
        es, sc = [], []
        try:
            for i, ref in enumerate(refs):
                for sd in range(2):
                    y = engine_audio(preset, len(ref), 5000 + 10 * i + sd, action)
                    es.append(stats(y))
                    sc.append(score(ref, y))
        except (MemoryError, ValueError) as e:  # parameters whose render does not fit in the worker's memory limit are no optimum
            # numpy says "Maximum allowed dimension exceeded" (a ValueError) for an array too big to even ask for: the
            # same failure. A continuous contact's envelope unrest is in dB times `depth_x`, so a large `depth_x` can
            # ask for that (scrape_metal fold 2 did, three times over); any other ValueError is a bug and is raised
            if isinstance(e, ValueError) and "dimension" not in str(e) and "too big" not in str(e):
                raise
            print(f"{type(e).__name__} {name} fold {fold} {_round(lib.CALIB[name], 4)}", file=sys.stderr, flush=True)
            return out + 1e3
        z = {}
        for k, (med, mean, sd) in tgt.items():
            b = np.array([s[k] for s in es if np.isfinite(s.get(k, np.nan))], dtype=float)
            if len(b):
                z[k] = float(abs(np.median(b) - med) / sd)
                out += min(z[k], 6.0) ** 2 + 0.25 * min(abs(float(np.mean(b)) - mean) / sd, 6.0) ** 2
            else:
                z[k] = float("nan")
                out += 45.0
        comp = float(np.mean([np.median([s[k] for s in sc]) / unit[k] for k in unit])) if unit else float("nan")
        if unit:
            out += 4.0 * comp**2
        else:  # one recording: its own distances, in dB
            out += 0.05 * float(np.mean([s["spectrum"] + s["modspec"] for s in sc])) ** 2
        last[tuple(np.round(u, 6))] = (z, comp)
        return out

    rs = np.random.default_rng(zlib.crc32(name.encode()))
    budget = 40 + 25 * len(names)
    used, best_u, best_f, edge = 0, None, np.inf, []
    for _ in range(3):
        u0 = to_u({k: spec[k][2] for k in names}) if best_u is None else to_u(to_x(best_u))
        best_f = np.inf if best_u is None else cost(u0)
        best_u = u0
        plan = ((u0, 0.15, 0.5), (None, 0.08, 0.25), (rs.uniform(0.15, 0.85, len(names)), 0.15, 0.25))
        for start, step, share in plan:
            u, f, k = nelder_mead(cost, best_u if start is None else start, step, int(budget * share))
            used += k
            if f < best_f:
                best_u, best_f = np.clip(u, 0.0, 1.0), f
        edge = [k for k, v in zip(names, best_u) if v < 0.03 or v > 0.97]
        if not edge:
            break
        p = to_x(best_u)
        for k, v in zip(names, best_u):  # move the bound the optimum leans on out by the box's own width
            if k in edge:
                lo, hi = box[k]
                if spec[k][3] == "log":
                    box[k] = [lo * lo / hi, hi] if v < 0.5 else [lo, hi * hi / lo]
                else:
                    box[k] = [2 * lo - hi, hi] if v < 0.5 else [lo, 2 * hi - lo]
        best_u = to_u(p)
    f = cost(best_u)
    z, comp = last[tuple(np.round(np.asarray(best_u, dtype=float), 6))]
    if base:
        lib.ACTIONS[name] = dict(base)
    if fold >= 0:
        return (name, fold), {"fold": fold, "out": len(left), **to_x(best_u), "cost": f, "evals": used}
    return (name, fold), {**to_x(best_u), "cost": f, "z": z, "score": comp, "evals": used, "edge": edge, "clips": len(refs),
                          "sources": len(by_source(clips))}


MEM_LIMIT = 4 << 30  # address space of one calibration worker, bytes: a render that wants more fails alone


def _limit_memory() -> None:
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (MEM_LIMIT, MEM_LIMIT))


def _act_safe(args) -> tuple[tuple[str, int], dict]:
    """`_act_job`; a job that fails says so instead of taking the pool down."""
    try:
        return _act_job(args)
    except Exception as e:  # MemoryError included
        return (args[0], args[2]), {"error": f"{type(e).__name__}: {e}"}


def job_sig(name: str, max_clips: int, man: list[dict] | None = None) -> str:
    """What a cell's calibration was run on: its recordings, its pooled
    statistics, its search box. A checkpoint with another signature is not reused."""
    from ..render.fits import solids as lib

    action = "knock" if name == "knock_door" else cells.ACTIONS[name][0]
    ids = sorted(str(c["id"]) for c in action_clips(name, man))
    fitted = 0  # every fitted number the engine reads, the per-object hit calibration included
    for f in sorted(os.listdir(OUT)):
        if f.endswith(".py") and f != "_calib.py":
            with open(os.path.join(OUT, f), "rb") as fh:
                fitted = zlib.crc32(fh.read(), fitted)
    hits = _round({k: v for k, v in lib.CALIB.items() if k.startswith("hit_")}, 6)
    text = json.dumps([ids, fitted, hits, CAL_PARAMS.get(action), max_clips], sort_keys=True, default=str)
    return f"{zlib.crc32(text.encode()):08x}"


def _save_state(path: str, state: dict) -> None:
    with open(path + ".tmp", "w") as fh:
        json.dump(state, fh)
    os.replace(path + ".tmp", path)


def cal_tasks(max_clips: int = 6, only: tuple = (), cv: bool = True, man: list[dict] | None = None) -> list[tuple]:
    """Every fit `calibrate` runs: (cell, max_clips, fold), fold -1 the one that ships."""
    man = library.manifest() if man is None else man
    todo = [k for k in list(cells.ACTIONS) + ["knock_door"] if not only or k in only]
    tasks = [(k, max_clips, -1) for k in todo]
    if cv:
        tasks += [(k, max_clips, i) for k in todo for i in range(len(folds(action_clips(k, man))))]
    return tasks


def calibrate(jobs: int = 6, out_dir: str = OUT, max_clips: int = 6, only: tuple = (), cv: bool = True, log=print,
              state: str = "", keys: tuple = ()) -> dict:
    """`_act_job` for every action cell with recordings: the fit on all its
    sources (what ships) and, under `cv`, one fit per fold of the leave-one-
    source-out cross-validation (what `scripts/eval_actions.py` scores).
    One process per fit, each under `MEM_LIMIT`. Written as `_calib.py`.

    `state` is a checkpoint file: every finished fit is saved there as it
    arrives and not run again by a later call (as long as the cell's
    recordings, statistics and search box are the same). A fit that failed is
    logged, not saved, and its cell is left as it was in `_calib.py`.

    `keys` ("cell|fold", ...) runs only those fits (a shard of the work: the
    checkpoints of several shards are merged into one and a last call with
    no `keys` writes the whole `_calib.py` from it)."""
    import concurrent.futures as cf
    import multiprocessing as mp

    from ..render.fits import solids as lib

    calib = dict(lib.CALIB)
    todo = [k for k in list(cells.ACTIONS) + ["knock_door"] if not only or k in only]
    man = library.manifest()
    tasks = cal_tasks(max_clips, only, cv, man)
    if keys:
        unknown = set(keys) - {f"{t[0]}|{t[2]}" for t in tasks}
        if unknown:
            raise SystemExit(f"calibrate: no such fit: {' '.join(sorted(unknown))}")
        tasks = [t for t in tasks if f"{t[0]}|{t[2]}" in keys]
    want = {k: len([t for t in tasks if t[0] == k]) for k in todo}
    sig = {k: job_sig(k, max_clips, man) for k in list(cells.ACTIONS) + ["knock_door"]}
    done: dict = {}
    if state and os.path.exists(state):
        with open(state) as fh:
            done = {k: v for k, v in json.load(fh).items() if sig.get(k.split("|")[0]) == v["sig"]}
    full: dict = {}
    parts: dict = {}
    failed: list[str] = []

    def take(name, fold, v):
        if fold < 0:
            full[name] = v
        else:
            parts.setdefault(name, {})[fold] = v
        if name in full:
            calib[name] = {**full[name], **({"cv": [parts[name][i] for i in sorted(parts.get(name, {}))]} if cv else {})}

    for key, rec in done.items():
        name, fold = key.split("|")
        if name in want and (cv or int(fold) < 0):
            take(name, int(fold), rec["v"])
    tasks = [t for t in tasks if f"{t[0]}|{t[2]}" not in done]
    log(f"calibrate: {len(done)} fits from the checkpoint, {len(tasks)} to run", flush=True)
    if not keys:  # a shard does not write `_calib.py` (shards run side by side); the merged call does
        _write_calib(calib, out_dir)
    # not `mp.Pool`: it waits for ever on a task whose worker was killed; this pool raises and the call can be repeated
    with cf.ProcessPoolExecutor(jobs, mp_context=mp.get_context("fork"), initializer=_limit_memory) as pool:
        for fut in cf.as_completed([pool.submit(_act_safe, t) for t in tasks]):
            (name, fold), v = fut.result()
            if not v:
                v = {"empty": True}  # no recordings long enough, or no parameters to search
            if "error" in v:
                failed.append(f"{name}|{fold}")
                log(f"{name:14s} {'all' if fold < 0 else f'fold {fold}':7s} FAILED {v['error']}", flush=True)
                continue
            done[f"{name}|{fold}"] = {"sig": sig[name], "v": v}
            if state:
                _save_state(state, done)
            if "empty" in v:
                continue
            take(name, fold, v)
            log(f"{name:14s} {'all' if fold < 0 else f'fold {fold}':7s} {_round(v, 3)}", flush=True)
            if name in full and not keys:
                _write_calib(calib, out_dir)
    if failed:
        raise SystemExit(f"calibrate: {len(failed)} fits failed: {' '.join(failed)}")
    return calib
