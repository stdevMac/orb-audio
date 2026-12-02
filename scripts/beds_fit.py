"""Fit the v2 beds' base layers to real recordings of each place (P12).

    python scripts/beds_fit.py --cache ~/orb-work/beds/refs/cache --out ~/orb-work/beds/fit

For every reference class a bed is measured against (`BED_FIT`), every clip
of the class is read and cut into 50 ms frames. Frames that hold an event
(broadband level more than 6 dB over the clip's running median) or a voice
(the clip's AST speech score is already >= 0.5 out by the purity check, and
here frames whose 300 Hz - 3 kHz share jumps over the clip median by 6 dB are
dropped too) are left out: what is left is the steady place. Per class:

* ``bg``     the 30th-percentile level per band (24 log bands, 31 Hz - 12 kHz),
             median over clips, dB re the loudest band: the base layer's spectrum.
* ``tilt``   the same for all frames (events included).
* ``events`` onsets per second (a frame more than 9 dB over the running median,
             at most one per 250 ms), median over clips.
* ``mod``    std of the 1 s broadband level of the steady frames, dB (slow movement).

Writes ``fit.json`` and a python literal ``fit_literal.py`` for `orb.render.beds`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 48000
FRAME = 2400  # 50 ms
EDGES = np.logspace(np.log10(31.0), np.log10(12000.0), 25)
CENTERS = np.sqrt(EDGES[:-1] * EDGES[1:])

# bed -> the class its base layer is fitted to (a place class where one exists, else the nearest)
BED_FIT = {
    "office_hvac": "hvac", "server_room": "hvac", "airplane_cabin": "airplane_cabin", "car_interior": "car_interior",
    "underwater": "underwater", "spaceship": "hvac", "desert_wind": "wind", "blizzard": "blizzard",
    "cafe": "room_tone", "kitchen": "kitchen_objects", "workshop": "workshop_tools", "subway": "subway",
    "train_interior": "train_interior", "harbor": "harbor", "storm": "thunderstorm", "cave": "cave",
    "city_night": "city_night", "campfire": "campfire",
    # extra classes measured for the event layers
    "_cafe_objects": "cafe_objects", "_fire": "fire", "_traffic": "traffic", "_waves": "waves", "_rain": "rain",
    "_train": "train", "_fan": "fan", "_room_tone": "room_tone", "_kitchen": "kitchen", "_workshop": "workshop",
    "_office_room": "office_room", "_fridge": "fridge", "_server_room": "server_room",
}


def _read(path: str) -> np.ndarray | None:
    try:
        x, sr = sf.read(path, always_2d=True, dtype="float64")
    except Exception:
        return None
    x = x.mean(axis=1)
    if sr != SR:
        t = np.arange(int(len(x) * SR / sr)) / SR
        x = np.interp(t, np.arange(len(x)) / sr, x)
    return x


def clip_stats(x: np.ndarray) -> dict | None:
    m = len(x) // FRAME
    if m < 20:
        return None
    fr = x[: m * FRAME].reshape(m, FRAME) * np.hanning(FRAME)
    P = np.abs(np.fft.rfft(fr, axis=1)) ** 2
    f = np.fft.rfftfreq(FRAME, 1.0 / SR)
    cols = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        sel = (f >= lo) & (f < hi)
        cols.append(P[:, sel].mean(axis=1) if sel.any() else P[:, int(np.argmin(np.abs(f - np.sqrt(lo * hi))))])
    B = np.stack(cols, axis=1) + 1e-20
    Bdb = 10 * np.log10(B)
    tot = 10 * np.log10(B.sum(axis=1))
    speech_band = 10 * np.log10(B[:, (CENTERS > 300) & (CENTERS < 3000)].sum(axis=1))
    k = 21
    pad = np.pad(tot, k // 2, mode="edge")
    run = np.array([np.median(pad[i : i + k]) for i in range(m)])
    sp_pad = np.pad(speech_band - tot, k // 2, mode="edge")
    sp_run = np.array([np.median(sp_pad[i : i + k]) for i in range(m)])
    steady = (tot < run + 6.0) & ((speech_band - tot) < sp_run + 6.0)
    if steady.sum() < 10:
        steady = np.ones(m, bool)
    bg = np.percentile(Bdb[steady], 30, axis=0)
    allf = 10 * np.log10(B.mean(axis=0))
    on, last = 0, -99
    for i in range(1, m):
        if tot[i] > run[i] + 9.0 and tot[i] - tot[i - 1] > 6.0 and i - last >= 5:
            on += 1
            last = i
    sec = 20
    lv = [np.mean(tot[steady][j : j + sec]) for j in range(0, int(steady.sum()) - sec + 1, sec)]
    return {"bg": bg, "all": allf, "events": on / (m * FRAME / SR), "mod": float(np.std(lv)) if len(lv) > 1 else 0.0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.expanduser("~/orb-work/beds/refs/cache"))
    ap.add_argument("--refs", default=os.path.expanduser("~/orb-work/refs"))
    ap.add_argument("--out", default=os.path.expanduser("~/orb-work/beds/fit"))
    a = ap.parse_args()
    cache = Path(a.cache)
    index = json.loads((cache / "index.json").read_text())["classes"]
    clips = json.loads((cache / "clips.json").read_text())["clips"]
    survey = json.loads((cache.parent / "survey.json").read_text())
    pos = {c["key"]: i for i, c in enumerate(clips)}
    out = {}
    for bed, cls in BED_FIT.items():
        if cls in index:
            members = index[cls]["clips"]
        elif cls in survey:  # a place class under MIN_CLIPS: its clips on disk, measured all the same
            members = [pos[f"fsd:{c}"] for c in survey[cls]["on_disk"] if f"fsd:{c}" in pos]
        else:
            print(f"{bed}: class {cls} has no clips", flush=True)
            continue
        st = []
        for c in members:
            p = clips[int(c)]["path"]
            p = p if os.path.isabs(p) else os.path.join(a.refs, p)
            x = _read(p)
            if x is not None:
                s = clip_stats(x)
                if s is not None:
                    st.append(s)
        if not st:
            continue
        bg = np.median(np.stack([s["bg"] - s["bg"].max() for s in st]), axis=0)
        al = np.median(np.stack([s["all"] - s["all"].max() for s in st]), axis=0)
        out[bed] = {
            "class": cls, "n": len(st), "bg": [round(float(v), 1) for v in bg - bg.max()],
            "tilt": [round(float(v), 1) for v in al - al.max()],
            "events": round(float(np.median([s["events"] for s in st])), 3),
            "mod": round(float(np.median([s["mod"] for s in st])), 2),
        }
        print(f"{bed:16s} {cls:16s} n={len(st):4d} ev/s={out[bed]['events']:.2f} mod={out[bed]['mod']:.1f} "
              f"bg={out[bed]['bg']}", flush=True)
    od = Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    (od / "fit.json").write_text(json.dumps({"centers": [round(float(c), 1) for c in CENTERS], "beds": out}, indent=1))
    lines = ["FIT_CENTERS = (" + ", ".join(f"{c:.0f}" for c in CENTERS) + ")", "FIT_BG = {"]
    for bed, r in out.items():
        if not bed.startswith("_"):
            lines.append(f"    {bed!r}: ({', '.join(f'{v:.1f}' for v in r['bg'])}),  # {r['class']}, n={r['n']}")
    lines.append("}")
    (od / "fit_literal.py").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
