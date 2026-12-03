"""Rpm-law check by comb shift: log-frequency cross-correlation of the fine spectral structure (fixed body removed) between rpm 1.0 and each eval_rotary rpm. Usage: PYTHONPATH=src:scripts python scripts/rotary_shift_probe.py FAMILY..."""
import sys, numpy as np
from scipy.ndimage import uniform_filter1d
import eval_rotary as V
from orb.render.engines import rotary as E
SR = V.SR

def fine(y, f0):
    X = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2
    fr = np.fft.rfftfreq(len(y), 1 / SR)
    g = np.arange(np.log2(max(20.0, 0.4 * f0)), np.log2(min(6000.0, 0.45 * SR)), 1 / 1200)
    L = 10 * np.log10(np.interp(2 ** g, fr, X) + 1e-12 * X.max())
    return L - uniform_filter1d(L, 400, mode="nearest"), g  # minus a third-octave mean: the fixed body

def shift(a, b):
    n = len(a)
    c = np.fft.irfft(np.fft.rfft(a - a.mean(), 2 * n) * np.conj(np.fft.rfft(b - b.mean(), 2 * n)), 2 * n)
    lags = np.r_[np.arange(n), np.arange(-n, 0)]
    ok = np.abs(lags) <= 1440  # +-1.2 oct
    k = lags[ok][np.argmax(c[ok])]
    return k / 1200

for fam in sys.argv[1:]:
    f0 = float(E.PRESETS[fam]["f0"])
    ren = {r: V._fit(E.render(fam, 3 * SR, SR, np.random.default_rng(1 + int(100 * r)), rpm=r, ramp="steady", vary=0.0), 3 * SR)[SR:] for r in V.RPMS}
    ref, g = fine(ren[1.0], f0)
    sh = []
    for r in V.RPMS:
        a, _ = fine(ren[r], f0)
        m = min(len(a), len(ref))
        sh.append(shift(a[:m], ref[:m]))
    sl = np.polyfit(np.log2(V.RPMS), sh, 1)[0]
    print(fam, "f0", f0, "rpm f0", [round(f0 * 2 ** s, 1) for s in sh], "slope", round(sl, 3), "mono", bool(np.all(np.diff(sh) > 0)), flush=True)
