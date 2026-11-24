#!/usr/bin/env python3
"""Listening set for `orb.render.space`: six dry roles in every space at three distances.

    PYTHONPATH=src python scripts/render_space_listen.py --out DIR [--jobs 6]

Writes DIR/<space>/<role>_<near|mid|far>.wav, DIR/dry/<role>.wav (no space) and
DIR/index.md.
"""

from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

ROLES = ("footsteps_wood", "knock", "glass_break", "ping_pong", "coin_drop", "metal_clang")
DISTANCES = (("near", 1.0), ("mid", 4.0), ("far", 16.0))


def spec_for(role: str, space: str | None, distance: float | None) -> dict:
    from orb.tools import validate_spec

    ev = {"role": role, "t": 0.3, "gain_db": -6.0, "pan": 0.0, "seed": 4}
    if distance is not None:
        ev["distance"] = distance
    spec = {"duration": 3.0, "texture": "none", "mood": "neutral", "events": [ev]}
    if space is not None:
        spec["space"] = space
    rep = validate_spec(spec)
    assert not rep["errors"], rep["errors"]
    return rep["spec"]


def job(args) -> tuple[str, float, float]:
    out, role, space, label, distance = args
    import numpy as np

    from orb.api import render_spec, save_wav

    audio = render_spec(spec_for(role, space, distance))
    path = Path(out) / (space or "dry") / (f"{role}_{label}.wav" if space else f"{role}.wav")
    path.parent.mkdir(parents=True, exist_ok=True)
    save_wav(audio, path)
    return str(path.relative_to(out)), len(audio) / 48000.0, 20.0 * float(np.log10(np.abs(audio).max() + 1e-12))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    from orb.render import space as S

    jobs = [(args.out, role, None, "", None) for role in ROLES]
    jobs += [(args.out, role, sp, label, d) for sp in S.SPACE_NAMES for label, d in DISTANCES for role in ROLES]
    with Pool(args.jobs) as pool:
        done = dict((p, (n, pk)) for p, n, pk in pool.imap_unordered(job, jobs, chunksize=3))

    lines = [
        "# ORB rooms and distance: listening set",
        "",
        f"{len(done)} files, 48 kHz stereo, one event each (seed 4, -6 dB, centre) in a 3 s cue with no bed; a cue in a "
        "space runs on until its tail is under -96 dBFS. `dry/<role>.wav` is the same event with no space "
        "(the v1 render, private reverb and all). `<space>/<role>_<near|mid|far>.wav` asks for 1, 4 and 16 m; a room "
        "shorter than that puts the source as far as it goes (the metres really used are in the table).",
        "",
        "Roles: " + ", ".join(ROLES) + ".",
        "",
        "Levels are not normalised per file: the event at the space's default distance has the level of the dry "
        "render, nearer is louder, farther is quieter, as in the world. Listen for: the level and the brightness "
        "falling with distance, the room taking over from the direct sound (far in the cathedral is nearly all "
        "room), the first reflection closing in, the flutter of the corridor and the tunnel, the slap of the street, "
        "the dull thump through the wall of `next_room`, and outdoors the absence of a tail.",
        "",
        "| space | kind | T mid (s) | default distance (m) | near / mid / far (m) | longest file (s) | quietest far peak (dBFS) |",
        "|---|---|---|---|---|---|---|",
    ]
    for sp in S.SPACE_NAMES:
        kind = S.SPACES[sp]["kind"]
        t_mid = f"{float(S.room_stats(sp)['t60'][3:5].mean()):.2f}" if kind == "room" else "-"
        used = " / ".join(f"{S.impulse_response(sp, d)[2]['distance']:.2g}" for _, d in DISTANCES)
        files = {p: v for p, v in done.items() if p.startswith(sp + "/")}
        longest = max(v[0] for v in files.values())
        far = min(v[1] for p, v in files.items() if p.endswith("_far.wav"))
        lines.append(f"| {sp} | {kind} | {t_mid} | {S.default_distance(sp):g} | {used} | {longest:.1f} | {far:.0f} |")
    lines += ["", "Made by `scripts/render_space_listen.py`; the measurements of the same spaces are printed by "
              "`scripts/eval_space.py`.", ""]
    Path(args.out, "index.md").write_text("\n".join(lines))
    print(f"{len(done)} files in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
