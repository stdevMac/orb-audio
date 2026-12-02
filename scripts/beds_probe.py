"""Quick health check of the v2 bed recipes (P12): time, level, peak, determinism, loop seam, sources.

    python scripts/beds_probe.py [bed ...] [--dur 12] [--levels]
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from orb.render import beds

SR = 48000


def seam_db(x: np.ndarray, sr: int) -> float:
    """Level jump across the loop point: 20 ms RMS at the end vs the start, dB."""
    k = int(0.02 * sr)
    a = float(np.sqrt(np.mean(x[-k:] ** 2)) + 1e-12)
    b = float(np.sqrt(np.mean(x[:k] ** 2)) + 1e-12)
    return 20 * np.log10(b / a)


def step_at_seam(x: np.ndarray) -> float:
    """|x[0] - x[-1]| relative to the typical sample step."""
    d = np.abs(np.diff(x, axis=0)).mean()
    return float(np.max(np.abs(x[0] - x[-1])) / max(d, 1e-12))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("beds", nargs="*")
    ap.add_argument("--dur", type=float, default=12.0)
    ap.add_argument("--levels", action="store_true")
    a = ap.parse_args()
    names = a.beds or list(beds.RECIPES)
    n = int(a.dur * SR)
    for name in names:
        t0 = time.time()
        b = beds.build(name, n, SR, seed=0)
        dt = time.time() - t0
        y = b.out
        lp = beds.render(name, n, SR, seed=0, loop=True)
        y2 = beds.render(name, n, SR, seed=0)
        extra = set(b.used) - beds.SOURCES[name]
        lv = ""
        if a.levels:
            for L in ("vlow", "low", "high", "vhigh"):
                bl = beds.build(name, n, SR, seed=0, level=L)
                lv += f" {L}:{len(bl.used)}ev/pk{np.max(np.abs(bl.out)):.2f}"
        print(f"{name:15s} {dt:5.1f}s rms {np.sqrt(np.mean(y**2)):.4f} pk {np.max(np.abs(y)):.3f} "
              f"det {np.array_equal(y, y2)} loop-seam {seam_db(lp, SR):+.2f} dB step {step_at_seam(lp):.1f} "
              f"layers {len(b.used)} extra {sorted(extra) or '-'}{lv}", flush=True)


if __name__ == "__main__":
    main()
