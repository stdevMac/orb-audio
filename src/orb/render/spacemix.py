"""The mixer for a cue that sounds in a space (`Score.space`, `Event.distance`).

Same stems and the same seeds as `mix.render_stems`; what changes:

* every event is rendered dry (the roles' private reverbs are bypassed) and
  centred, then placed by `space.place` at its distance and azimuth (its pan)
  in the one space of the cue;
* the loudness reference is the foreground with every event at the space's
  default distance, as it sounds in the space: that cue peaks where a dry
  cue does, and an event further away is really quieter, one nearer really
  louder, instead of being normalised back;
* the cue is as long as its tail: the output runs past `score.duration` until
  the reverberation is under -96 dBFS, the last bit of a 16-bit file (at most
  `MAX_TAIL` seconds);
* the bed is the ambience of the place, not a point in it. A bed (rain, wind,
  room tone) arrives from all around: `space.place` would put it at one
  point, and the early reflections of that point comb its stationary
  spectrum by several dB per third octave (4 dB in the living room:
  `scripts/eval_space.py`, "bed"). In a room it goes through
  `space.ambience` instead: the colour of the room's diffuse field (the
  reverberation time per band) and the interaural coherence of a diffuse
  field, with no early reflections. Outdoors it is left as it is. It keeps
  playing, fading, under the tail.
* music is a source in the space like the events: in front of the listener
  at the default distance, with its own stereo width, and its reverberation
  is part of the tail. (With distances but no space it is left dry.)
* the peak guard at the end (0.98) is a safety: the foreground is written to
  peak at 0.89 as it sounds in the space, so only a bed on top of a full-level
  peak can reach it.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..grammar import DEFAULT_BED_DB
from ..score import Score
from . import space
from .dsp import db_to_gain, dry_reverb, rms
from .events import FOLEY_ROLES, render_event
from .music import render_track
from .texture import render_texture

MAX_TAIL = 12.0  # s past the end of the cue
TAIL_FLOOR = 10.0 ** (-96.0 / 20.0)  # the cue ends when the tail is under this, full scale = 1
TAIL_FADE = 0.03  # s
# Roles whose source is on the floor.
_FLOOR_ROLES = ("footsteps", "coin_drop", "water_drop", "glass_break", "skateboard", "bouncing_ball", "bowling")


def _src_height(role: str) -> float | None:
    return 0.1 if role.startswith(_FLOOR_ROLES) else None


def render_stems_space(score: Score, normalize: bool = True) -> dict[str, np.ndarray]:
    from .mix import DSP_ONLY_ROLES, DSP_ONLY_TEXTURES, _active_ref, _add_at

    sr = score.sample_rate
    n = int(score.duration * sr)
    name = score.space if score.space != space.NO_SPACE else "_free"
    scale = sr / space.SR  # the responses are built at 48 kHz

    # Events first: their tail decides how long the cue is.
    placed: list[tuple[np.ndarray, float, bool]] = []
    refs: list[tuple[np.ndarray, float]] = []
    dry = np.zeros((n, 2))
    first: dict[tuple[str, int], int] = {}
    hits: dict[tuple[str, int], int] = {}
    for i, event in enumerate(score.events):
        if event.seed:
            seed, key = event.seed, (event.role, event.seed)
        else:
            seed = first.setdefault((event.role, -1), score.seed + 200 + i) if event.role in FOLEY_ROLES \
                else score.seed + 200 + i
            key = (event.role, -1)
        hit = hits.get(key, 0) if event.role in FOLEY_ROLES else 0
        hits[key] = hits.get(key, 0) + 1
        with dry_reverb():
            clip = render_event(replace(event, pan=0.0), sr, seed=seed, tail=True, hit=hit)
        _add_at(dry, clip, event.t, sr)
        if scale != 1.0:
            raise ValueError("a space needs a 48 kHz score")
        wet = space.place(clip, name, event.distance, event.pan, seed=score.seed, src_h=_src_height(event.role))
        # The same event at the space's default distance: the level reference.
        at_d0 = event.distance is None or space.quantize(event.distance, 0.0, name)[0] == space.quantize(None, 0.0, name)[0]
        ref = wet if at_d0 else space.place(clip, name, None, event.pan, seed=score.seed, src_h=_src_height(event.role))
        refs.append((ref, event.t))
        placed.append((wet, event.t, event.role in DSP_ONLY_ROLES))

    # Music is a source in the same place: in front of the listener, at the
    # default distance, its own stereo width kept (`space.place`). With a
    # distance but no space there is nothing to put it in.
    in_space = score.space != space.NO_SPACE
    played = np.zeros((n, 2))
    for i, track in enumerate(score.music):
        played += render_track(track, sr, n, seed=score.seed + i)
    if score.music and in_space:
        # What the room is given ends at the end of the cue: closed over 10 ms, not cut.
        b = min(n, int(0.01 * sr))
        if b > 1:
            played[n - b :] *= np.linspace(1.0, 0.0, b)[:, None]
        played = space.place(played, name, None, 0.0, seed=score.seed)

    total = max(n, len(played))
    for wet, t, _ in placed:
        total = max(total, int(round(t * sr)) + len(wet))
    total = min(total, n + int(MAX_TAIL * sr))
    events = np.zeros((total, 2))
    ev_dsp = np.zeros((total, 2))
    ref_ev = np.zeros((total, 2))
    music = np.zeros((total, 2))
    music[: min(total, len(played))] = played[:total]
    for wet, t, dsp_only in placed:
        _add_at(events, wet, t, sr)
        if dsp_only:
            _add_at(ev_dsp, wet, t, sr)
    for ref, t in refs:
        _add_at(ref_ev, ref, t, sr)
    # The level reference: the foreground with every event at the default
    # distance, or the foreground as it is if an event close by makes it louder.
    fg_peak = max(float(np.abs(music + ref_ev).max()), float(np.abs(music + events).max())) if total else 0.0
    # Cut where the tail has gone under the floor (at the level the cue is written at).
    g_out = 0.89 / fg_peak if normalize and fg_peak > 1e-6 else 1.0
    if fg_peak > 0 and total > n:
        loud = np.nonzero(np.abs(music[n:] + events[n:]).max(axis=1) * g_out > TAIL_FLOOR)[0]
        total = n + (int(loud[-1]) + 1 + int(0.05 * sr) if loud.size else 0)
        total = min(total, len(events))
        events, ev_dsp, ref_ev, music = events[:total], ev_dsp[:total], ref_ev[:total], music[:total]
    ext = total - n

    texture = np.zeros((total, 2))
    tex_dsp = np.zeros((total, 2))
    for i, tex in enumerate(score.textures):
        if ext and tex.t + tex.dur >= score.duration - 1e-6:
            tex = replace(tex, dur=tex.dur + ext / sr)  # the bed plays on under the tail
        clip = render_texture(tex, sr, seed=score.seed + 100 + i)
        _add_at(texture, clip, tex.t, sr)
        if tex.character in DSP_ONLY_TEXTURES:
            _add_at(tex_dsp, clip, tex.t, sr)
    if in_space and score.textures:
        texture = space.ambience(texture, name, score.seed)
        tex_dsp = space.ambience(tex_dsp, name, score.seed)

    f = min(total, int(TAIL_FADE * sr))
    if f > 1:
        ramp = (np.cos(0.5 * np.pi * np.arange(f) / f) ** 2)[:, None]
        events[total - f :] *= ramp
        ev_dsp[total - f :] *= ramp
        ref_ev[total - f :] *= ramp
        if total > n:
            music[total - f :] *= ramp
    if ext:
        # The bed leaves with the tail: a slow fade over the extension.
        ramp = (np.cos(0.5 * np.pi * np.arange(ext) / ext) ** 2)[:, None]
        texture[n:] *= ramp
        tex_dsp[n:] *= ramp

    if normalize:
        # As in `render_stems`, but the reference is the foreground with every
        # event at the space's default distance, as it sounds there: that cue
        # is written at full level (the room's own gain, 13 dB in a tiled
        # bathroom, is not left to the peak guard), and distance then changes
        # the level as it does in the world. An event nearer than that is
        # louder than the reference, and then it is the one at full level.
        fg = music + (ref_ev if float(np.abs(music + ref_ev).max()) >= float(np.abs(music + events).max()) else events)
        target = db_to_gain(score.target_lufs)
        fg_peak = float(np.abs(fg).max()) if fg.size else 0.0
        tex_rms = max(rms(texture[:n]), 1e-9)
        if fg_peak > 1e-6:
            g_fg = 0.89 / fg_peak
            fg_ref = _active_ref(fg, sr) * g_fg
            bed_db = score.textures[0].gain_db if score.textures else DEFAULT_BED_DB
            g_tex = min(fg_ref * db_to_gain(bed_db) / tex_rms, fg_ref / tex_rms)
        else:
            g_fg = 0.0
            g_tex = target / tex_rms
            tex_peak = float(np.abs(texture).max())
            if tex_peak > 1e-9:
                g_tex = min(g_tex, 0.89 / tex_peak)
        music *= g_fg
        events *= g_fg
        ev_dsp *= g_fg
        texture *= g_tex
        tex_dsp *= g_tex

    mix = music + texture + events
    peak = float(np.abs(mix).max()) if mix.size else 0.0
    if peak > 0.98:
        s = 0.98 / peak
        for x in (music, texture, events, mix, ev_dsp, tex_dsp):
            x *= s

    return {
        "music": music.astype(np.float32),
        "texture": texture.astype(np.float32),
        "events": events.astype(np.float32),
        "mix": mix.astype(np.float32),
        "dsp_only": (ev_dsp + tex_dsp).astype(np.float32),
    }
