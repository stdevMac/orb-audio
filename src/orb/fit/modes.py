"""Modes: the damped sinusoids of one event, by sub-band ESPRIT.

The event is split into overlapping bands in the FFT domain, each brought to
a complex baseband at its own low rate. In each band ESPRIT (the signal
subspace of a Hankel matrix; poles from its shift invariance) gives the
frequencies and decays; the order comes from ESTER (the order at which the
shift invariance holds best) and a pole is only kept if a second analysis
window, started later, finds it again: noise does not come back at the same
place with the same decay. Amplitudes and phases are then least squares on
the full-band signal, under the contact ramp the synthesiser applies, so the
fit is exactly what `core.modal_bank` will render.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from ..render.engines import core
from ..render.engines.core import LN1000, TAU

# band edges (Hz): narrow where objects have their few strong low modes
EDGES = (30.0, 250.0, 500.0, 800.0, 1200.0, 1700.0, 2400.0, 3300.0, 4500.0, 6000.0, 8000.0, 10500.0, 14000.0, 21000.0)


def subband(x: np.ndarray, sr: int, lo: float, hi: float, edge: float | None = None, os: float = 2.0):
    """Band [lo, hi] Hz of `x` as a complex baseband: (z, rate, f_centre).
    Cosine transitions `edge` Hz wide outside the band."""
    n = len(x)
    N = core.fast_len(n + int(0.02 * sr))
    X = np.fft.rfft(x, N)
    f = np.fft.rfftfreq(N, 1.0 / sr)
    edge = 0.15 * (hi - lo) if edge is None else edge
    w = np.clip((f - (lo - edge)) / edge, 0.0, 1.0) * np.clip(((hi + edge) - f) / edge, 0.0, 1.0)
    w = np.sin(0.5 * np.pi * w) ** 2
    nz = np.nonzero(w > 0)[0]
    if len(nz) < 4:
        return np.zeros(0, dtype=complex), 1.0, 0.5 * (lo + hi)
    k0, k1 = int(nz[0]), int(nz[-1]) + 1
    kc = (k0 + k1) // 2
    M = min(core.fast_len(int(os * (k1 - k0))), N)
    Z = np.zeros(M, dtype=complex)
    Z[(np.arange(k0, k1) - kc) % M] = X[k0:k1] * w[k0:k1]
    z = np.fft.ifft(Z) * (2.0 * M / N)
    return z[: int(np.ceil(n * M / N))], M * sr / N, kc * sr / N


def esprit(z: np.ndarray, pmax: int, ester: bool = True):
    """Complex poles of `z` (a sum of damped complex exponentials + noise):
    array of w with z[t] ~ sum c_k w_k^t. Order <= pmax, chosen by ESTER."""
    n = len(z)
    L = int(min(n // 2, 320))
    pmax = int(min(pmax, L - 2, n - L - 1))
    if pmax < 1:
        return np.zeros(0, dtype=complex)
    H = np.lib.stride_tricks.sliding_window_view(z, L).T  # L x (n - L + 1)
    U, s, _ = np.linalg.svd(H, full_matrices=False)
    p = pmax
    if ester:
        J = np.zeros(pmax + 1)
        for q in range(1, pmax + 1):
            W = U[:, :q]
            Phi = np.linalg.lstsq(W[:-1], W[1:], rcond=None)[0]
            E = W[1:] - W[:-1] @ Phi
            J[q] = 1.0 / max(float(np.linalg.norm(E, 2)) ** 2, 1e-30)
        sig = np.nonzero(s[:pmax] > s[0] * 10 ** (-70 / 20))[0]
        cap = int(sig[-1]) + 1 if len(sig) else 1
        good = np.nonzero(J[1 : cap + 1] >= 0.02 * J[1 : cap + 1].max())[0]
        p = int(good[-1]) + 1 if len(good) else cap
    else:
        # over-modelled on purpose: every singular value within 50 dB of the first. The poles that
        # are not modes are thrown out afterwards (two windows must agree; `event.significant`).
        sig = np.nonzero(s[:pmax] > s[0] * 10 ** (-50 / 20))[0]
        p = max(min(pmax, 2), int(sig[-1]) + 1 if len(sig) else 1)
    W = U[:, :p]
    Phi = np.linalg.lstsq(W[:-1], W[1:], rcond=None)[0]
    return np.linalg.eigvals(Phi)


def _band_modes(z: np.ndarray, rate: float, fc: float, lo: float, hi: float, pmax: int):
    """Stable poles of one band: (f, t60, |amplitude at the window start|)."""
    n = len(z)
    if n < 24:
        return []
    # two time scales: the whole decay, and its first 50 ms, where the fast modes still are (a
    # mode that is gone after 40 ms is in neither of two windows 60 ms apart)
    spans = [(n, max(2, n // 5))]
    short = max(40, int(0.05 * rate))
    if short < 0.6 * n:
        spans.append((short, max(2, short // 6)))
    out = []
    for length, shift in spans:
        sets = []
        for o in (0, shift):
            w = esprit(z[o : o + length - shift], pmax, ester=False)
            f = np.angle(w) * rate / TAU + fc
            al = -np.log(np.maximum(np.abs(w), 1e-9)) * rate
            ok = (al > 0.05) & (f > lo) & (f < hi)
            sets.append((f[ok], al[ok]))
        (f1, a1), (f2, a2) = sets
        for i in range(len(f1)):
            if not len(f2):
                break
            tol = max(1.5, 0.004 * f1[i], 0.12 * a1[i] / TAU)
            j = int(np.argmin(np.abs(f2 - f1[i])))
            if abs(f2[j] - f1[i]) < tol and 0.5 < a2[j] / a1[i] < 2.0:
                fm, am = 0.5 * (f1[i] + f2[j]), np.sqrt(a1[i] * a2[j])
                # the same pole from both scales once; the same frequency with another decay is
                # the second stage of a two-stage decay and stays
                if all(abs(fm - g) > max(1.5, 0.003 * fm) or not 0.6 < am / b < 1.67 for g, b in out):
                    out.append((fm, am))
    if not out:
        return []
    f = np.array([o[0] for o in out])
    al = np.array([o[1] for o in out])
    t = np.arange(n) / rate
    V = np.exp((-al[None, :] + 1j * TAU * (f[None, :] - fc)) * t[:, None])
    c = np.linalg.lstsq(V, z, rcond=None)[0]
    return [(float(f[i]), float(LN1000 / al[i]), float(abs(c[i]))) for i in range(len(f))]


def find(x: np.ndarray, sr: int, pmax: int = 14, max_len: float = 1.2, floor_db: float = -60.0):
    """Candidate modes of an event that starts at sample 0 of `x`: arrays
    (f, t60), deduplicated across the band overlaps. Amplitudes come later
    (`amplitudes`)."""
    found = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        if hi > 0.47 * sr:
            hi = 0.47 * sr
            if hi <= lo:
                break
        z, rate, fc = subband(x, sr, lo, hi)
        if len(z) < 32:
            continue
        skip = int((2.5 / (hi - lo) + 0.001) * rate) + 1  # the band filter's own transient, and the contact
        env = np.abs(z)
        pk = float(env[skip:].max()) if len(env) > skip else 0.0
        if pk <= 0:
            continue
        sm = np.convolve(env, np.ones(5) / 5, mode="same")
        low = np.nonzero(sm[skip:] < pk * 10 ** (floor_db / 20))[0]
        end = skip + (int(low[0]) if len(low) else len(z) - skip)
        end = min(end, skip + int(max_len * rate), skip + 900)
        for f, t60, a in _band_modes(z[skip:end], rate, fc, lo, hi, pmax):
            found.append((f, t60, a * 10 ** (3.0 * (skip / rate) / t60) if t60 > 0 else a))
    if not found:
        return np.zeros(0), np.zeros(0)
    found.sort(key=lambda m: -m[2] ** 2 * m[1])
    keep: list[tuple[float, float, float]] = []
    for f, t60, a in found:  # the same pole seen in two overlapping bands
        if all(abs(f - g) > max(1.5, 0.003 * f) or not 0.6 < t60 / u < 1.67 for g, u, _ in keep):
            keep.append((f, t60, a))
    keep.sort()
    return np.array([k[0] for k in keep]), np.array([k[1] for k in keep])


def basis(f, t60, n: int, sr: int, ramp: int = 0) -> np.ndarray:
    """Columns cos / sin of each damped sinusoid, under the contact ramp."""
    t = np.arange(n) / sr
    f = np.asarray(f, dtype=float)
    env = np.exp(-LN1000 * t[:, None] / np.maximum(np.asarray(t60, dtype=float), 1e-4)[None, :])
    if ramp > 1:
        k = min(ramp, n)
        env[:k] *= core._ramp(ramp)[:k, None]
    ph = TAU * t[:, None] * f[None, :]
    return np.concatenate([env * np.cos(ph), -env * np.sin(ph)], axis=1)


def amplitudes(x: np.ndarray, sr: int, f, t60, ramp: int = 0, max_len: float = 0.4):
    """Least-squares amplitude and phase of each (f, t60) on the full-band
    signal: x ~ ramp * sum a exp(-t / tau) cos(2 pi f t + ph)."""
    n = int(min(len(x), max_len * sr))
    if not len(f):
        return np.zeros(0), np.zeros(0)
    B = basis(f, t60, n, sr, ramp)
    # ridge: two poles on top of each other must not cancel with huge amplitudes
    G = B.T @ B
    lam = 1e-4 * float(np.trace(G)) / len(G)
    c = np.linalg.solve(G + lam * np.eye(len(G)), B.T @ x[:n])
    k = len(f)
    return np.hypot(c[:k], c[k:]), np.arctan2(c[k:], c[:k])


def _narrow(x: np.ndarray, sr: int, f: float, bw: float):
    z, rate, fc = subband(x, sr, f - bw, f + bw, edge=bw, os=4.0)
    return z * np.exp(-1j * TAU * (f - fc) * np.arange(len(z)) / rate), rate


def refine(x: np.ndarray, sr: int, f, t60, a, floor_db: float = -55.0, top: int = 12):
    """Long modes looked at one by one in a narrow band around them: a better
    T60 from the slope of the envelope, a second decay stage if the envelope
    bends (two polarisations, or energy coming back from the rest of the
    object), and a pitch glide if the phase says so.

    Returns (t60, t60b, xb, gc, gt): t60b / xb are the late decay and how far
    (dB) under the start it takes over (xb = 120: single decay); gc / gt the
    glide in cents at the onset and its time constant."""
    f = np.asarray(f, dtype=float)
    t60 = np.array(t60, dtype=float)
    k = len(f)
    t60b, xb, gc, gt = t60.copy(), np.full(k, 120.0), np.zeros(k), np.full(k, 0.05)
    order = np.argsort(-np.asarray(a) ** 2 * t60)[:top]
    for i in order:
        if t60[i] < 0.12 or len(x) < 0.1 * sr:
            continue
        others = np.abs(f - f[i])
        others[i] = 1e9
        strong = np.asarray(a) > 0.1 * a[i]
        gap = float(others[strong].min()) if strong.sum() > 1 else 200.0
        bw = float(np.clip(0.4 * gap, 4.0, 60.0))
        z, rate = _narrow(x, sr, f[i], bw)
        skip = int(2.0 / bw * rate)
        env = 20.0 * np.log10(np.abs(z) + 1e-12)
        if len(env) < skip + 16:
            continue
        pk = float(env[skip : skip + max(4, int(0.02 * rate))].max())
        low = np.nonzero(env[skip:] < pk + floor_db)[0]
        end = skip + (int(low[0]) if len(low) else len(env) - skip)
        if end - skip < 12:
            continue
        tt = np.arange(skip, end) / rate
        e = env[skip:end]
        sl, ic = np.polyfit(tt, e, 1)
        if sl >= -1e-3:
            continue
        r1 = float(np.sqrt(np.mean((e - (sl * tt + ic)) ** 2)))
        t_one = float(np.clip(-60.0 / sl, 0.02, 60.0))
        if 0.33 < t_one / t60[i] < 3.0:
            t60[i] = t60b[i] = t_one

        def two(p):
            return 20.0 * np.log10(np.exp(-LN1000 * tt / p[1]) + 10 ** (-p[2] / 20.0) * np.exp(-LN1000 * tt / p[3]) + 1e-12) + p[0]

        if end - skip >= 40 and e[0] - e[-1] > 25.0:
            try:
                sol = least_squares(lambda p: two(p) - e, [ic, t_one * 0.5, 12.0, t_one * 1.5],
                                    bounds=([-200, 0.01, 2.0, 0.02], [50, 60, 60.0, 120]))
                r2 = float(np.sqrt(np.mean(sol.fun**2)))
                if r2 < 0.6 * r1 and r1 - r2 > 0.5 and sol.x[3] > 1.6 * sol.x[1]:
                    t60[i], xb[i], t60b[i] = float(sol.x[1]), float(sol.x[2]), float(sol.x[3])
            except ValueError:
                pass
        # glide: frequency offset in the first 150 ms, f (1 + g exp(-t / tg))
        g_end = min(end, skip + int(0.15 * rate))
        if g_end - skip >= 24:
            ph = np.unwrap(np.angle(z[skip:g_end]))
            tg_ = np.arange(skip, g_end) / rate
            late = np.polyfit(tg_[len(tg_) // 2 :], ph[len(tg_) // 2 :], 1)
            dev = ph - np.polyval(late, tg_)  # radians, relative to the settled frequency
            best = None
            for tc in (0.005, 0.01, 0.02, 0.04, 0.08):
                # the phase of a glide g exp(-t/tc): -2 pi f g tc exp(-t/tc) + const
                col = np.stack([np.exp(-tg_ / tc), np.ones(len(tg_))], axis=1)
                c, res = np.linalg.lstsq(col, dev, rcond=None)[:2]
                err = float(np.mean((col @ c - dev) ** 2))
                if best is None or err < best[0]:
                    best = (err, tc, -c[0] / (TAU * f[i] * tc))
            var = float(np.var(dev))
            if best and var > 0 and best[0] < 0.3 * var:
                cents = 1200.0 * np.log2(max(1.0 + best[2], 0.5))
                if 8.0 <= abs(cents) <= 400.0:
                    gc[i], gt[i] = float(cents), float(best[1])
    return t60, t60b, xb, gc, gt
