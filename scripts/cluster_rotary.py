"""Split an incoherent rotary family into sub-families by clustering its clips.

    PYTHONPATH=src:scripts python scripts/cluster_rotary.py <family> [--k 2 3 4] [--jobs 4]

(The motor_hum / motor_small split in `orb.fit.rotary.FAMILIES` came from a
run on the former "motor" family: classes ["motor"] minus titles matching
tooth|saw|drill|camera|...|printer.)

Features per clip (from the cached per-clip analysis of `orb.fit.rotary`):
log2 f0, spectral centroid and slope of the band spectrum, harmonic-to-noise
ratio, periodicity. k-means on the z-scored features of the *fit* clips only
(k chosen by silhouette); held-out clips are then assigned to the nearest
centre, so the held-out set never shapes a cluster. A clip far from every
centre (> 2.5 z units) is dropped as incoherent. Prints the clusters and the
`ids` lists to paste into `FAMILIES`.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from orb.fit import rotary as R
from orb.render.engines import core


def features(a: dict) -> np.ndarray | None:
    if not a or "band" not in a or not np.isfinite(a.get("f0_med", np.nan)):
        return None
    fc = np.log2(core.band_centers())
    p = 10.0 ** (np.asarray(a["band"]) / 10.0)
    cen = float(p @ fc / p.sum())
    slope = float(np.polyfit(fc, np.asarray(a["band"]), 1)[0])
    hnr = float(10 * np.log10(np.sum(10 ** (np.asarray(a["harm_band"]) / 10)) / np.sum(10 ** (np.asarray(a["noise_v"]) / 10)) + 1e-12))
    return np.array([np.log2(a["f0_med"]), cen, slope, hnr, float(a.get("per", 0.0))])


def kmeans(X: np.ndarray, k: int, seed: int = 0, iters: int = 100) -> tuple[np.ndarray, np.ndarray]:
    best = None
    for s in range(20):
        rng = np.random.default_rng(seed * 100 + s)
        C = X[rng.choice(len(X), k, replace=False)]
        for _ in range(iters):
            lab = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), axis=1)
            Cn = np.array([X[lab == j].mean(0) if np.any(lab == j) else C[j] for j in range(k)])
            if np.allclose(Cn, C):
                break
            C = Cn
        sse = float(((X - C[lab]) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, lab, C)
    return best[1], best[2]


def silhouette(X: np.ndarray, lab: np.ndarray) -> float:
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    s = []
    for i in range(len(X)):
        same = lab == lab[i]
        if same.sum() < 2:
            s.append(0.0)
            continue
        a = D[i, same].sum() / (same.sum() - 1)
        b = min(D[i, lab == j].mean() for j in set(lab) if j != lab[i])
        s.append((b - a) / max(a, b))
    return float(np.mean(s))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("family")
    ap.add_argument("--k", type=int, nargs="*", default=[2, 3, 4])
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    spec = R.FAMILIES[a.family]
    man = R.manifest()
    fit, held = R.split(a.family, man)
    st = R.analyse_many(fit + held, spec["lo"], spec["hi"], jobs=a.jobs)
    rows = []
    for c in fit + held:
        f = features(st.get(str(c["id"]), {}))
        if f is not None:
            rows.append((c, f, c in fit))
    X = np.array([f for _, f, _ in rows])
    isfit = np.array([w for _, _, w in rows])
    mu, sd = X[isfit].mean(0), X[isfit].std(0) + 1e-9
    Z = (X - mu) / sd
    res = {}
    for k in a.k:
        lab, C = kmeans(Z[isfit], k)
        res[k] = (silhouette(Z[isfit], lab), C)
        print(f"k={k}: silhouette {res[k][0]:.3f}, sizes {np.bincount(lab, minlength=k).tolist()}")
    k = max(res, key=lambda kk: res[kk][0])
    C = res[k][1]
    d = np.sqrt(((Z[:, None] - C[None]) ** 2).sum(-1))
    lab = np.argmin(d, axis=1)
    far = d[np.arange(len(Z)), lab] > 2.5
    print(f"\nchosen k={k}; features: log2 f0, centroid (log2 Hz), slope (dB/band), HNR (dB), periodicity")
    out = {}
    for j in range(k):
        m = (lab == j) & ~far
        cen = X[m].mean(0) if m.any() else C[j] * sd + mu
        print(f"\ncluster {j}: {int(m.sum())} clips ({int((m & isfit).sum())} fit), f0 {2 ** cen[0]:.0f} Hz, "
              f"centroid {2 ** cen[1]:.0f} Hz, slope {cen[2]:.2f}, HNR {cen[3]:.1f} dB, per {cen[4]:.2f}, "
              f"uploaders {len({rows[i][0]['uploader'] for i in np.nonzero(m)[0]})}")
        for i in np.nonzero(m)[0]:
            c = rows[i][0]
            print(f"   {c['id']:>7}  {'fit ' if isfit[i] else 'held'}  {c.get('title', '')[:60]}")
        out[j] = [str(rows[i][0]["id"]) for i in np.nonzero(m)[0]]
    print("\ndropped (far from every centre):", [str(rows[i][0]["id"]) + " " + rows[i][0].get("title", "")[:40] for i in np.nonzero(far)[0]])
    print(json.dumps(out))


if __name__ == "__main__":
    main()
