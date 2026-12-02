"""Hygiene of a solids render at the level it ships at (the phase-3 rule).

An engine event never reaches a file at its raw level. On every path to audio
(v2: `resolve.render_resolved_event` -> `mix.render_stems` /
`spacemix.render_stems_space`, then `export` / `api` mastering) the event has
its mean removed, the foreground of the cue is set to a peak of 0.89, the mix
gets a 0.98 safety and the pack master a limiter (-3 dBTP by default). So a
raw peak above 1 cannot clip anything, and a fail on the raw peak alone
measures a convention, not the sound. The rule here:

    shipped = (y - mean(y)) * 0.89 / peak          the event as the mix places it alone

    nondeterministic   two renders of the same inputs differ by a byte
    nonfinite
    clicks             orb.eval.quality.dc_and_clicks on the render (scale-free)
    dc                 |mean| of the raw render re its peak, times 0.89, > 1e-3 (what resolve
                       removes; kept as a check on the engine)
    edge               first or last sample of `shipped` above 1e-3 (-60 dBFS re the shipped peak): the
                       mix does not fade an event's own start or end, only the cue's end
    guard              the engine's cap took more than GUARD_DB off a render: the level gain of the
                       preset is wrong (an engine defect, not a level convention)

Diagnostics, never a fail: the raw peak, the peak before the guard and the dB
the guard took. `clip` (raw peak > 1) is reported, not failed on.
"""
from __future__ import annotations

import numpy as np

from orb.eval.quality import dc_and_clicks

SHIP_PEAK = 0.89  # mix.render_stems: the foreground's peak
EDGE = 1e-3
DC = 1e-3
GUARD_DB = 1.0


def shipped(y: np.ndarray) -> np.ndarray:
    """The event as the mix places it on its own: mean removed, peak 0.89."""
    y = np.asarray(y, dtype=np.float64)
    y = y - y.mean(axis=0, keepdims=True)
    pk = float(np.abs(y).max()) if y.size else 0.0
    return y * (SHIP_PEAK / pk) if pk > 0 else y


def check(renders, again=None, uncapped=None) -> dict:
    """renders: the renders of one preset (n, 2) or (n,); again: the same inputs rendered a second time;
    uncapped: the same renders before the guard (to measure what it took). -> fails and diagnostics."""
    fails, diag = set(), {"peak": 0.0, "uncapped_peak": 0.0, "guard_db": 0.0, "clicks": 0, "dc": 0.0, "edge": 0.0,
                          "clip": False}
    for i, y in enumerate(renders):
        y = np.asarray(y, dtype=np.float64)
        if not np.all(np.isfinite(y)):
            fails.add("nonfinite")
            continue
        if again is not None and not np.array_equal(y, np.asarray(again[i])):
            fails.add("nondeterministic")
        pk = float(np.abs(y).max()) if y.size else 0.0
        diag["peak"] = max(diag["peak"], pk)
        if uncapped is not None:
            up = float(np.abs(np.asarray(uncapped[i])).max())
            diag["uncapped_peak"] = max(diag["uncapped_peak"], up)
            if pk > 0 and up > pk:
                diag["guard_db"] = max(diag["guard_db"], 20.0 * np.log10(up / pk))
        q = dc_and_clicks(y, 48000)
        diag["clicks"] += int(q["n_clicks"])
        if pk > 0:
            diag["dc"] = max(diag["dc"], abs(float(q["dc"])) * SHIP_PEAK / pk)
        s = shipped(y)
        if len(s):
            diag["edge"] = max(diag["edge"], float(np.abs(s[0]).max()), float(np.abs(s[-1]).max()))
    diag["clip"] = diag["peak"] > 1.0
    if diag["clicks"]:
        fails.add("clicks")
    if diag["dc"] > DC:
        fails.add("dc")
    if diag["edge"] > EDGE:
        fails.add("edge")
    if diag["guard_db"] > GUARD_DB:
        fails.add("guard")
    return {"fails": sorted(fails), **diag}


def click_stats(counts) -> dict:
    """Clicks per clip (the rule's n_clicks) -> share of clips flagged, clicks per flagged clip, most in one clip."""
    c = np.asarray(list(counts), dtype=float)
    k = c[c > 0]
    return {"share": float(len(k) / len(c)) if len(c) else 0.0, "per_flagged": float(k.mean()) if len(k) else 0.0,
            "max": int(c.max()) if len(c) else 0}


def clicks_vs_real(render_counts, real_counts) -> dict:
    """The second click reading (comparison only, never a pass on its own): the renders' click statistics against
    the action's own recordings under the same rule. Beyond the recordings when any of share, clicks per flagged
    clip or the most in one clip is above the recordings' value."""
    r, q = click_stats(render_counts), click_stats(real_counts)
    over = [k for k in ("share", "per_flagged", "max") if r[k] > q[k] + 1e-12]
    return {"render": r, "real": q, "beyond": over}
