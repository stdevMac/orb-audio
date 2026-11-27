"""Game export: a pack description renders to WAV (and OGG) files plus a manifest.

A pack is JSON::

    {
      "name": "demo",
      "master": "game",                      # one master preset for the whole pack
      "sounds": {
        "step_wood": {"role": "footsteps_wood", "dur": 0.4, "variations": 6,
                      "bus": "sfx", "surface_group": "footsteps", "surface": "wood"},
        "door_open": {"spec": {...a Spec as a plain dict...}, "variations": 3},
        "amb_stream": {"bed": "stream", "duration": 16.0, "bus": "ambience"}
      }
    }

An entry is a one-shot (``role`` or ``spec`` with events) or a loop (``bed``, or
``spec`` with no events and ``"loop": true``). ``role``/``bed`` are shorthands that
expand to a Spec dict; every Spec goes through `orb.api.dict_to_spec`, so whatever
a Spec can say, a pack entry can say.

* Loops are rendered in loop mode (`orb.render.mix.render_loop_stems`): no edge
  fades, the tail runs into the head, events placed modulo the loop length. The
  loop point is then put where the bed is locally steady (`loop_start`); a
  circular shift of a seamless loop is still seamless.
* Variation sets (`variation_set`): the event seed is stepped, and for the roles
  with renderer parameters (impact, click, ui_pop, bell, sub_drop, church_bell)
  the parameters are drawn too ("which object": pitch and ring; "how hard": a
  level offset). A take is kept only if its correlation with every take already
  kept is below ``max_corr``; otherwise the next step is tried.
* Loudness: every sound's takes are mastered as one set by `master_set` with the
  pack's preset (one common gain per set, ``anchor="median"``), so every sound in
  the pack sits at the same target. A loop is mastered as three copies end to end
  and the middle one kept, so the DC blocker and the limiter see it as circular.
* OGG (Vorbis) is written with ffmpeg when it is on the PATH; otherwise WAV only,
  and the manifest and the log say so.

The manifest (`runtime/manifest.schema.json`) is engine-neutral JSON with a
version field. It records, per file, what made it (Spec, render seed, event
seeds, parameters) and its measured loudness and true peak.

    python -m orb.export pack.json out_dir/
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

SR = 48000
MANIFEST_FORMAT = "orb-pack"
MANIFEST_VERSION = 1
MAX_CORR = 0.9
BUSES = ("sfx", "ui", "ambience", "music")

# role -> {param: (low, high) multiplier on the default}: the "which object" axis.
# Ranges are kept inside what still reads as the same kind of object.
PARAM_AXES: dict[str, dict[str, tuple[float, float]]] = {
    "impact": {"f0": (0.7, 1.45), "t60": (0.6, 1.6)},
    "click": {"f0": (0.8, 1.25), "t60": (0.7, 1.4)},
    "ui_pop": {"f0": (0.85, 1.2), "t60": (0.75, 1.35)},
    "bell": {"f0": (0.85, 1.2), "t60": (0.75, 1.35)},
    "sub_drop": {"f0": (0.85, 1.2), "f_end": (0.85, 1.2)},
    "church_bell": {"ring": (0.8, 1.25)},
}
# Absolute draws for params with no multiplicative default.
PARAM_ABS: dict[str, dict[str, tuple[float, float]]] = {
    "church_bell": {"hardness": (0.35, 0.75)},
}
HARD_DB = (-4.0, 0.0)  # "how hard": a level offset, for the roles above


# -- loops -------------------------------------------------------------------


def _spec_obj(spec: dict[str, Any]):
    from .api import dict_to_spec

    return dict_to_spec(spec)


def render_loop_raw(spec: dict[str, Any], seed: int = 0) -> np.ndarray:
    """A bed-only Spec rendered in loop mode, float64 (n, 2), start as rendered."""
    from .grammar import score_from_spec
    from .render.mix import render

    score = score_from_spec(_spec_obj(spec), with_music=False)
    score.seed = int(seed)
    return np.asarray(render(score, loop=True), dtype=np.float64)


def _band(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    mono = x.mean(axis=1) if x.ndim > 1 else x
    X = np.fft.rfft(mono)
    f = np.fft.rfftfreq(len(mono), 1.0 / SR)
    X[(f < lo) | (f > hi)] = 0.0
    return np.fft.irfft(X, len(mono))


def loop_start(x: np.ndarray, step_s: float = 0.05) -> int:
    """Where to put the loop point of a seamless loop `x`: the sample, on a
    `step_s` grid, where the bed is most steady.

    "Steady" is read on the loop as a circle: the level of 200 ms around the
    point against 200 ms windows up to 0.9 s either side (200 Hz - 10 kHz), and
    the octave-band balance of the second before against the second after. A
    scene bed has events in it (a wave, a passing car, a bird), and a loop point
    in the middle of one is heard every time the loop comes round, seamless or
    not; a sound designer puts it between them, and so does this.
    """
    n = len(x)
    if n < int(4 * SR):
        return 0
    y = np.concatenate([x, x, x], axis=0)
    b = _band(y, 200.0, 10000.0)
    c2 = np.concatenate([[0.0], np.cumsum(b**2)])
    w = int(0.2 * SR)

    def pw(c):
        return (c2[c + w // 2] - c2[c - w // 2]) / w + 1e-30

    mono = y.mean(axis=1)
    s = SR
    win = np.hanning(s)
    f = np.fft.rfftfreq(s, 1.0 / SR)
    masks = [(f >= cc / math.sqrt(2)) & (f < cc * math.sqrt(2)) for cc in (125, 250, 500, 1000, 2000, 4000, 8000)]

    def bands(seg):
        P = np.abs(np.fft.rfft(seg * win)) ** 2
        return np.array([10 * math.log10(float(P[m].sum()) + 1e-30) for m in masks])

    def score(p):
        j = n + (p % n)
        ref = np.mean([pw(j + sg * int(o * SR)) for o in (0.3, 0.5, 0.7, 0.9) for sg in (-1, 1)])
        dip = abs(10 * math.log10(ref / pw(j)))
        d = bands(mono[j : j + s]) - bands(mono[j - s : j])
        band = float(np.max(np.abs(d - d.mean())))
        return max(dip / 0.5, band / 1.5)

    step = max(1, int(step_s * SR))
    coarse = sorted(range(0, n, step), key=score)[:5]
    # refine the five best on a 10 ms grid around each
    fine = int(0.01 * SR)
    cands = {(c + d) % n for c in coarse for d in range(-step, step + 1, fine)}
    best = min(sorted(cands), key=score)
    return best, float(score(best))


LOOP_SEED_TRIES = 8
LOOP_SCORE_OK = 0.85  # max(dip / 0.5 dB, band / 1.5 dB) at the loop point, with a margin


def render_loop(spec: dict[str, Any], seed: int = 0, rotate: bool = True,
                tries: int = LOOP_SEED_TRIES) -> tuple[np.ndarray, int, int]:
    """A bed as a seamless loop: (audio float64 (n, 2), loop point offset in samples,
    render seed used).

    The returned audio already starts at the loop point; the offset says how far
    into the rendered loop that is (recorded in the manifest). A scene that is busy
    everywhere (a forest where some bird is always singing) may have no steady
    point at all in one take: then the next render seeds are tried, as a sound
    designer would pick another take, and the steadiest is kept. Noise beds always
    find one in the first take.
    """
    if not rotate:
        return render_loop_raw(spec, seed), 0, int(seed)
    best = None
    for i in range(max(1, tries)):
        sd = int(seed) + 1000 * i
        x = render_loop_raw(spec, sd)
        r, sc = loop_start(x)
        if best is None or sc < best[3]:
            best = (x, r, sd, sc)
        if sc < LOOP_SCORE_OK:
            break
    x, r, sd, _ = best
    return (np.roll(x, -r, axis=0) if r else x), r, sd


# -- variation ---------------------------------------------------------------


def max_corr(a: np.ndarray, b: np.ndarray, lag_ms: float = 5.0) -> float:
    """Largest |normalised cross-correlation| of two takes (mono) over +-lag_ms."""
    a = a.mean(axis=1) if a.ndim > 1 else a
    b = b.mean(axis=1) if b.ndim > 1 else b
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    L = int(lag_ms * 1e-3 * SR)
    m = 1 << int(math.ceil(math.log2(max(len(a), len(b)) + L + 1)))
    r = np.fft.irfft(np.fft.rfft(a, m) * np.conj(np.fft.rfft(b, m)), m)
    r = np.concatenate([r[-L:], r[: L + 1]]) if L else r[:1]
    den = math.sqrt(float(np.sum(a**2)) * float(np.sum(b**2))) + 1e-30
    return float(np.max(np.abs(r)) / den)


def _draw_params(role: str, given: dict[str, float] | None, rng: np.random.Generator) -> tuple[dict[str, float], float]:
    from .grammar import EVENT_PARAMS
    from .render.events import ROLE_PARAMS

    axes = PARAM_AXES.get(role)
    if axes is None:
        return dict(given or {}), 0.0
    limits = EVENT_PARAMS.get(role, {})
    out = dict(given or {})
    for name, (lo, hi) in axes.items():
        base = (given or {}).get(name, ROLE_PARAMS.get(role, {}).get(name, 1.0 if name == "ring" else None))
        if base is None:
            continue
        v = float(base) * math.exp(rng.uniform(math.log(lo), math.log(hi)))
        if name in limits:
            v = min(max(v, limits[name][0]), limits[name][1])
        out[name] = round(v, 4)
    for name, (lo, hi) in PARAM_ABS.get(role, {}).items():
        out[name] = round(float(rng.uniform(lo, hi)), 4)
    return out, round(float(rng.uniform(*HARD_DB)), 2)


def take_spec(spec: dict[str, Any], k: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Step `k` of a Spec's variation: (the take's Spec dict, what changed per event).

    Step 0 is the Spec as written. Step k > 0 steps each event's seed the way
    `orb_variants` does, and draws the "which object / how hard" parameters for
    the roles that have them, from a generator seeded by (event seed, k, event).
    """
    take = json.loads(json.dumps(spec))
    changes = []
    for j, ev in enumerate(take["events"]):
        seed0 = int(ev.get("seed", 0))
        if k == 0:
            changes.append({"seed": seed0, "params": ev.get("params"), "gain_offset_db": 0.0})
            continue
        ev["seed"] = (seed0 + 37 * k + 11 * j) % 256
        params, off = _draw_params(ev["role"], ev.get("params"), np.random.default_rng([seed0, k, j]))
        if params:
            ev["params"] = params
        if off:
            ev["gain_db"] = round(float(ev.get("gain_db", -12.0)) + off, 2)
        changes.append({"seed": ev["seed"], "params": params or None, "gain_offset_db": off})
    return take, changes


def variation_set(
    spec: dict[str, Any], n: int, *, seed: int = 0, max_corr_: float = MAX_CORR, max_tries: int | None = None,
    render_fn: Callable[[dict[str, Any], int], np.ndarray] | None = None,
) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    """`n` takes of a one-shot Spec that differ: (takes float64 (m, 2), what made each).

    A candidate is kept only if its correlation (`max_corr`) with every kept take
    is below `max_corr_`; otherwise the next step is tried, up to `max_tries`
    (default 12 n). Raises if fewer than `n` takes are found.
    """
    if render_fn is None:
        from .api import render_spec

        def render_fn(s, sd):
            return np.asarray(render_spec(s, seed=sd), dtype=np.float64)

    max_tries = 12 * n if max_tries is None else max_tries
    takes: list[np.ndarray] = []
    meta: list[dict[str, Any]] = []
    for k in range(max_tries):
        s, changes = take_spec(spec, k)
        x = render_fn(s, seed)
        worst = max((max_corr(x, t) for t in takes), default=0.0)
        if worst < max_corr_:
            takes.append(x)
            meta.append({"step": k, "spec": s, "render_seed": seed, "events": changes,
                         "max_corr_to_kept": round(worst, 4)})
            if len(takes) == n:
                return takes, meta
    raise RuntimeError(f"variation_set: only {len(takes)} of {n} takes below correlation {max_corr_} in {max_tries} steps")


# -- pack --------------------------------------------------------------------


def expand_entry(sid: str, e: dict[str, Any]) -> dict[str, Any]:
    """A pack entry with its shorthand expanded: kind, spec, variations, routing."""
    if not isinstance(e, dict):
        raise ValueError(f"{sid}: entry must be an object")
    known = {"role", "dur", "gain_db", "params", "seed", "bed", "duration", "spec", "loop", "variations", "bus",
             "surface_group", "surface", "weights", "seed_render", "pitch_jitter", "gain_jitter_db", "layers"}
    extra = sorted(set(e) - known)
    if extra:
        raise ValueError(f"{sid}: unknown keys {extra}")
    if sum(k in e for k in ("role", "bed", "spec")) != 1:
        raise ValueError(f"{sid}: give exactly one of role, bed, spec")
    if "role" in e:
        dur = float(e.get("dur", 0.5))
        ev = {"role": e["role"], "t": 0.02, "dur": dur, "gain_db": float(e.get("gain_db", -6.0)), "pan": 0.0,
              "seed": int(e.get("seed", 1))}
        if e.get("params"):
            ev["params"] = e["params"]
        spec = {"duration": round(dur + 0.6, 3), "texture": "none", "mood": "neutral", "events": [ev]}
    elif "bed" in e:
        spec = {"duration": float(e.get("duration", 16.0)), "texture": e["bed"], "mood": "calm", "events": []}
    else:
        spec = e["spec"]
    loop = bool(e.get("loop", "bed" in e))
    if loop and spec.get("events"):
        raise ValueError(f"{sid}: a loop is a bed alone (no events)")
    if not loop and not spec.get("events"):
        raise ValueError(f"{sid}: a one-shot needs events (or set loop: true for a bed)")
    _spec_obj(spec)  # validates
    n = int(e.get("variations", 1 if loop else 4))
    if loop and n != 1:
        raise ValueError(f"{sid}: a loop has one take")
    if not 1 <= n <= 32:
        raise ValueError(f"{sid}: variations must be in [1, 32]")
    bus = e.get("bus", "ambience" if loop else "sfx")
    if bus not in BUSES:
        raise ValueError(f"{sid}: bus must be one of {BUSES}")
    if ("surface" in e) != ("surface_group" in e):
        raise ValueError(f"{sid}: surface and surface_group go together")
    return {"kind": "loop" if loop else "oneshot", "spec": spec, "variations": n, "bus": bus,
            "surface_group": e.get("surface_group"), "surface": e.get("surface"), "weights": e.get("weights"),
            "render_seed": int(e.get("seed_render", 0)), "pitch_jitter": e.get("pitch_jitter"),
            "gain_jitter_db": e.get("gain_jitter_db"), "layers": e.get("layers", [])}


def master_loop(x: np.ndarray, preset: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Master a loop as a circle: three copies through `master_set`, keep the middle."""
    from .render.master import master_set

    n = len(x)
    y, rep = master_set([np.concatenate([x, x, x], axis=0)], preset, SR)
    return np.asarray(y[0], dtype=np.float64)[n : 2 * n], rep


def _ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe is None:
        return None
    try:
        enc = subprocess.run([exe, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return exe if "libvorbis" in enc else None


def _write_ogg(exe: str, wav: Path, ogg: Path, loop: bool) -> None:
    cmd = [exe, "-v", "error", "-y", "-i", str(wav), "-c:a", "libvorbis", "-q:a", "6"]
    if loop:
        # Vorbis has no gap at the start (unlike MP3/AAC), so loop points stay exact.
        cmd += ["-metadata", "LOOPSTART=0"]
    subprocess.run(cmd + [str(ogg)], check=True)


def _file_record(y: np.ndarray, loop: bool) -> dict[str, Any]:
    from .render.master import measure, true_peak_dbtp

    m = measure(y, SR)
    tp = true_peak_dbtp(np.concatenate([y, y], axis=0), SR) if loop else m["true_peak_dbtp"]
    lufs = m["integrated_lufs"]
    rec = {
        "frames": int(len(y)),
        "duration_s": round(len(y) / SR, 4),
        "lufs": None if not math.isfinite(lufs) else round(float(lufs), 2),
        "momentary_max_lufs": None if not math.isfinite(m["momentary_max_lufs"]) else round(float(m["momentary_max_lufs"]), 2),
        "true_peak_dbtp": None if not math.isfinite(tp) else round(float(tp), 2),
    }
    if loop:
        rec["loop_start"] = 0
        rec["loop_end"] = int(len(y))
    return rec


def export_pack(pack: dict[str, Any], out_dir: str | Path, *, ogg: bool | None = None,
                log: Callable[[str], None] = print) -> dict[str, Any]:
    """Render `pack` into `out_dir` (WAV, OGG when possible, manifest.json). Returns the manifest."""
    try:
        from importlib.metadata import version as _pkg_version

        __version__ = _pkg_version("orb-audio")
    except Exception:  # not installed (PYTHONPATH=src)
        __version__ = "unknown"
    from .render.master import PRESETS, default_dither, master_set
    from .api import save_wav

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    preset = pack.get("master", "game")
    if preset not in PRESETS or preset == "none":
        raise ValueError(f"master: one of {[p for p in PRESETS if p != 'none']}")
    sounds = pack.get("sounds")
    if not isinstance(sounds, dict) or not sounds:
        raise ValueError("sounds: a non-empty object of id -> entry")
    entries = {sid: expand_entry(sid, e) for sid, e in sounds.items()}
    exe = _ffmpeg() if ogg in (None, True) else None
    if ogg is True and exe is None:
        raise RuntimeError("ogg requested but ffmpeg with libvorbis is not on the PATH")
    if exe is None:
        log("ffmpeg with libvorbis not found (or ogg off): writing WAV only")
    dither = default_dither(preset)

    manifest_sounds: dict[str, Any] = {}
    groups: dict[str, dict[str, Any]] = {}
    for sid, e in entries.items():
        if e["kind"] == "loop":
            x, offset, used = render_loop(e["spec"], e["render_seed"])
            y, rep = master_loop(x, preset)
            ys = [y]
            sources = [{"spec": e["spec"], "render_seed": used, "loop_offset_samples": int(offset)}]
            log(f"{sid}: loop {len(y) / SR:.1f} s, render seed {used}, loop point at {offset / SR:.2f} s of the render")
        else:
            takes, meta = variation_set(e["spec"], e["variations"], seed=e["render_seed"])
            ys, rep = master_set(takes, preset, SR, anchor="median")
            ys = [np.asarray(v, dtype=np.float64) for v in ys]
            sources = [{"spec": mm["spec"], "render_seed": mm["render_seed"], "step": mm["step"],
                        "events": mm["events"]} for mm in meta]
            worst = max((max_corr(a, b) for a, b in itertools.combinations(ys, 2)), default=0.0)
            log(f"{sid}: {len(ys)} takes, max pairwise correlation {worst:.3f}")
        files = []
        for i, (y, src) in enumerate(zip(ys, sources)):
            stem = f"{sid}" if e["kind"] == "loop" else f"{sid}_{i:02d}"
            wav = out / f"{stem}.wav"
            save_wav(y, wav, SR, bits=16, dither=dither, seed=i)
            rec = {"wav": wav.name, **_file_record(y, e["kind"] == "loop"), "source": src}
            crep = (rep.get("clips") or [{}])[0 if e["kind"] == "loop" else i]
            # How the master read this file's loudness: "integrated" for programme,
            # "momentary" (loudest 400 ms) for a short sound.
            rec["loudness_mode"] = crep.get("mode")
            rec["gain_reduction_db"] = crep.get("gain_reduction_db")
            if exe is not None:
                ogg_path = out / f"{stem}.ogg"
                _write_ogg(exe, wav, ogg_path, e["kind"] == "loop")
                rec["ogg"] = ogg_path.name
            files.append(rec)
        snd: dict[str, Any] = {"kind": e["kind"], "bus": e["bus"], "files": files,
                               "master": {"gain_db": rep.get("gain_db"), "reached": rep.get("reached"),
                                          "limited_by": rep.get("limited_by")}}
        if e["weights"] is not None:
            if len(e["weights"]) != len(files):
                raise ValueError(f"{sid}: weights must have one number per variation")
            snd["weights"] = [float(w) for w in e["weights"]]
        if e["kind"] == "oneshot":
            snd["pitch_jitter"] = 0.03 if e["pitch_jitter"] is None else float(e["pitch_jitter"])
            snd["gain_jitter_db"] = 1.5 if e["gain_jitter_db"] is None else float(e["gain_jitter_db"])
        else:
            snd["layers"] = list(e["layers"])
        if e["surface_group"]:
            snd["surface_group"], snd["surface"] = e["surface_group"], e["surface"]
            g = groups.setdefault(e["surface_group"], {"default": e["surface"], "surfaces": {}})
            if e["surface"] in g["surfaces"]:
                raise ValueError(f"{sid}: surface {e['surface']!r} already in group {e['surface_group']!r}")
            g["surfaces"][e["surface"]] = sid
        manifest_sounds[sid] = snd

    p = PRESETS[preset]
    manifest = {
        "format": MANIFEST_FORMAT,
        "version": MANIFEST_VERSION,
        "name": str(pack.get("name", out.name)),
        "generator": {"name": "orb", "version": __version__,
                      "pack_sha256": hashlib.sha256(json.dumps(pack, sort_keys=True).encode()).hexdigest()},
        "sample_rate": SR,
        "channels": 2,
        "bits": 16,
        "codecs": ["wav", "ogg"] if exe is not None else ["wav"],
        "loudness": {"preset": preset, "target_lufs": p.target_lufs, "ceiling_dbtp": p.ceiling_dbtp,
                     "anchor": "median"},
        "buses": list(BUSES),
        "surface_groups": groups,
        "sounds": manifest_sounds,
    }
    for g, d in pack.get("surface_defaults", {}).items():
        if g in groups and d in groups[g]["surfaces"]:
            groups[g]["default"] = d
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    log(f"wrote {sum(len(s['files']) for s in manifest_sounds.values())} files and manifest.json to {out}")
    return manifest


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m orb.export", description="Render a game pack (WAV/OGG + manifest.json).")
    ap.add_argument("pack", help="pack description (JSON)")
    ap.add_argument("out_dir", help="where to write the files and manifest.json")
    ap.add_argument("--no-ogg", action="store_true", help="write WAV only")
    args = ap.parse_args(argv)
    pack = json.loads(Path(args.pack).read_text())
    export_pack(pack, args.out_dir, ogg=False if args.no_ogg else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
