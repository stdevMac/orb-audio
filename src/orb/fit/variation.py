"""Many fitted events of one class -> a family preset: prototypes + spreads.

A clip that holds several hits is (mostly) one object struck several times:
what differs between its events is the *hit* (where, how hard), and that
gives the per-hit spreads. What differs between clips is the *object*, and
that gives the per-object spreads. `core.instance` draws from both.

The spreads are robust standard deviations (1.4826 MAD). They may be pooled
over any recordings, also ones whose licence forbids redistribution: a
spread is a statistic of the class, not a copy of a recording. Prototypes
are only ever taken from the events passed as `open_events`.
"""

from __future__ import annotations

import numpy as np

CAPS = {"f_jit": 25.0, "a_jit": 6.0, "tilt": 3.0, "t60_jit": 0.15, "resid": 6.0, "trans": 6.0, "level": 6.0,
        "contact": 0.2, "f_obj": 1.0, "f_mode": 25.0, "t60_obj": 0.3}


def _sd(v) -> float:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 3:
        return 0.0
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def part_db(inst: dict) -> tuple[float, float, float]:
    """Energy (dB) of the modal, residual and transient parts of an instance."""
    md, tr, rs = inst.get("modes", {}), inst.get("trans", {}), inst.get("resid")

    def damped(d):
        a, t = np.asarray(d.get("a", []), dtype=float), np.asarray(d.get("t60", []), dtype=float)
        return float(np.sum(a**2 * t / (4 * 6.907755))) if len(a) else 0.0

    er = 0.0
    if rs:
        p0 = 10 ** (np.asarray(rs["lv"], dtype=float) / 10)
        c = 10 ** (-np.asarray(rs["xb"], dtype=float) / 10)
        er = float(np.sum(p0 * ((1 - c) * np.asarray(rs["t1"]) + c * np.asarray(rs["t2"])) / (2 * 6.907755)))
    return tuple(10 * np.log10(max(v, 1e-14)) for v in (damped(md), er, damped(tr)))


def match(fa, fb, tol_cents: float = 40.0) -> list[tuple[int, int]]:
    """Pairs (i, j) of modes of two events of the same object: nearest in
    frequency, within `tol_cents`, each used once."""
    fa, fb = np.asarray(fa, dtype=float), np.asarray(fb, dtype=float)
    out, used = [], set()
    for i in range(len(fa)):
        if not len(fb):
            break
        j = int(np.argmin(np.abs(np.log2(fb / fa[i]))))
        if j not in used and abs(1200 * np.log2(fb[j] / fa[i])) < tol_cents:
            used.add(j)
            out.append((i, j))
    return out


def centroid(inst: dict) -> float:
    """Energy-weighted log-frequency centre of the modes (Hz); 0 if none."""
    md = inst.get("modes", {})
    f, a, t = (np.asarray(md.get(k, []), dtype=float) for k in ("f", "a", "t60"))
    if not len(f):
        return 0.0
    w = a**2 * t
    return float(2 ** (np.sum(w * np.log2(f)) / max(np.sum(w), 1e-20)))


def spreads(groups: dict[str, list[tuple[dict, dict]]]) -> dict:
    """The `var` block from events grouped by clip: {clip: [(instance, diag), ...]}."""
    d_c, d_a, d_t, d_tilt, d_res, d_tr, d_lv, d_con = [], [], [], [], [], [], [], []
    cents, t_dev = [], []
    for evs in groups.values():
        if not evs:
            continue
        cents.append(np.log2(max(np.median([centroid(i) for i, _ in evs if centroid(i) > 0] or [0.0]), 1e-9)))
        if len(evs) < 2:
            continue
        e = [part_db(i) for i, _ in evs]
        ref = int(np.argmax([x[0] for x in e]))
        ri, rd = evs[ref]
        for k, (inst, dg) in enumerate(evs):
            if k == ref:
                continue
            d_res.append(((e[k][1] - e[k][0]) - (e[ref][1] - e[ref][0])) / np.sqrt(2))
            d_tr.append(((e[k][2] - e[k][0]) - (e[ref][2] - e[ref][0])) / np.sqrt(2))
            d_lv.append(20 * np.log10(dg["peak"] / rd["peak"]) / np.sqrt(2))
            d_con.append(np.log10(inst["contact"] / ri["contact"]) / np.sqrt(2))
            pairs = match(ri["modes"]["f"], inst["modes"]["f"])
            if len(pairs) < 3:
                continue
            ia, ib = np.array(pairs).T
            fa = np.asarray(ri["modes"]["f"])[ia]
            dc = 1200 * np.log2(np.asarray(inst["modes"]["f"])[ib] / fa)
            da = 20 * np.log10(np.asarray(inst["modes"]["a"])[ib] / np.asarray(ri["modes"]["a"])[ia])
            dt = np.log10(np.asarray(inst["modes"]["t60"])[ib] / np.asarray(ri["modes"]["t60"])[ia])
            oc = np.log2(fa / 1000.0)
            sl = np.polyfit(oc, da, 1) if np.ptp(oc) > 0.5 else np.array([0.0, np.mean(da)])
            d_tilt.append(sl[0] / np.sqrt(2))
            d_c.extend(dc / np.sqrt(2)), d_a.extend((da - np.polyval(sl, oc)) / np.sqrt(2)), d_t.extend(dt / np.sqrt(2))
    # across objects: how far each clip's decays sit from the class's T60(f) law
    F, T, G = [], [], []
    for gi, evs in enumerate(groups.values()):
        for inst, _ in evs:
            md = inst.get("modes", {})
            F.extend(md.get("f", [])), T.extend(md.get("t60", [])), G.extend([gi] * len(md.get("f", [])))
    if len(F) >= 8:
        F, T, G = np.log2(np.asarray(F)), np.log10(np.asarray(T)), np.asarray(G)
        res = T - np.polyval(np.polyfit(F, T, 1), F)
        t_dev = [float(np.mean(res[G == g])) for g in np.unique(G)]
    cents = [c for c in cents if c > 0]
    var = {"f_jit": _sd(d_c), "a_jit": _sd(d_a), "tilt": _sd(d_tilt), "t60_jit": _sd(d_t), "resid": _sd(d_res),
           "trans": _sd(d_tr), "level": _sd(d_lv), "contact": _sd(d_con), "f_obj": _sd(cents),
           "f_mode": _sd(d_c), "t60_obj": _sd(t_dev)}
    return {k: round(float(min(v, CAPS[k])), 3) for k, v in var.items()}


def family(open_events: dict[str, list[tuple[dict, dict]]], all_events: dict[str, list[tuple[dict, dict]]] | None = None,
           max_protos: int = 4) -> tuple[dict, list[str]]:
    """A family preset from fitted events. Prototypes: the best-fitting event
    (lowest `diag["dist"]`) of each of the `max_protos` best open clips.
    Spreads: from `all_events` (default: the open ones). Returns (preset,
    clip ids of the prototypes, in order)."""
    best = []
    for clip, evs in open_events.items():
        if evs:
            inst, dg = min(evs, key=lambda e: e[1].get("dist", 1e9))
            best.append((dg.get("dist", 1e9), clip, inst))
    best.sort(key=lambda b: b[0])
    chosen = best[:max_protos]
    preset = {"kind": "event", "protos": [b[2] for b in chosen], "var": spreads(all_events or open_events)}
    return preset, [b[1] for b in chosen]
