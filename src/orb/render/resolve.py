"""Render-time resolver: what a v11 Spec word sounds like.

The v11 vocabulary (`orb.semantics`) lets the planner say things the legacy
renderers have no code for: an ``act`` event (action, object, material, the
surface it lands ``on``), 22 named roles, 18 beds, five level modifiers and a
motion. This module decides, per event and per bed, what renders it:

1. **engine**: the table row's ``candidate`` ("engine/preset"), when the row is
   ``active`` and that engine and preset are registered
   (`orb.render.engines.available`). No row is active yet: a row turns active
   after its listening check (the resolver-table package).
2. **stand_in**: the nearest legacy role or legacy bed (the row's
   ``stand_in``), rendered on the legacy path, so a v11 Spec plays today
   without the engines.
3. **silence**: an ``unknown`` event (ORB cannot make it: a voice, an animal,
   music), or an address with no row and no stand-in.

An act address is looked up from the most to the least specific key:
``act:a/o/m/on``, ``act:a/o/m``, ``act:a/-/m``, then the action's own row
``act:a``. The table is `resolve_table.tsv` beside this file.

The 120 legacy roles and 13 legacy beds never come here unless an event carries
a v11 field (then the legacy clip is rendered as before and the motion applied
on top). A Spec with no v11 word renders bit-identically to v10.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..score import LEGACY_EVENT_ROLES, LEGACY_TEXTURES, Event, Texture
from ..semantics import (
    ACT_ROLE,
    ACTIONS,
    MODIFIERS,
    NEW_ROLES,
    NEW_TEXTURES,
    SEMANTIC_FIELDS,
    UNKNOWN_ROLE,
    V11_ROLES,
)
from .dsp import db_to_gain

TABLE_FILE = Path(__file__).with_name("resolve_table.tsv")
ACTIVE, CANDIDATE = "active", "candidate"
STATUSES = ("", CANDIDATE, ACTIVE)
ENGINE, STAND_IN, SILENCE, LEGACY = "engine", "stand_in", "silence", "legacy"
_NO_SEMANTICS = {k: None for k in SEMANTIC_FIELDS}
_LEGACY_ROLE_SET = frozenset(LEGACY_EVENT_ROLES)
V11_ROLE_SET = frozenset(V11_ROLES)
NEW_TEXTURE_SET = frozenset(NEW_TEXTURES)


@dataclass(frozen=True)
class Row:
    key: str
    candidate: str = ""
    status: str = ""
    stand_in: str = ""
    note: str = ""


@dataclass(frozen=True)
class Resolution:
    """What renders one event or bed, and which of its words are not heard."""

    address: str  # "act:drop/coin/metal/wood", "role:fan", "bed:cafe", "unknown:voice", "role:knock"
    via: str  # engine | stand_in | silence | legacy
    sound: str = ""  # "solids/drop_coin", "coin_drop", "" for silence
    row: str = ""  # the table key used ("" when none)
    ignored: tuple[str, ...] = field(default_factory=tuple)  # v11 fields said but not rendered

    def to_dict(self) -> dict:
        return {"address": self.address, "via": self.via, "sound": self.sound, "row": self.row,
                "ignored": list(self.ignored)}


def _check_row(r: Row) -> list[str]:
    errs = []
    kind, _, name = r.key.partition(":")
    if kind == "act":
        parts = name.split("/")
        if parts[0] not in ACTIONS or len(parts) not in (1, 3, 4):
            errs.append(f"{r.key}: not act:<action>[/<obj>/<material>[/<on>]]")
    elif kind == "role":
        if name not in NEW_ROLES:
            errs.append(f"{r.key}: not a v11 named role")
    elif kind == "bed":
        if name not in NEW_TEXTURES:
            errs.append(f"{r.key}: not a v11 bed")
    else:
        errs.append(f"{r.key}: key must start with act:, role: or bed:")
    if r.status not in STATUSES:
        errs.append(f"{r.key}: status {r.status!r} is not one of {STATUSES}")
    if r.status == ACTIVE and not r.candidate:
        errs.append(f"{r.key}: an active row needs a candidate")
    if r.candidate and r.candidate.count("/") != 1:
        errs.append(f"{r.key}: candidate {r.candidate!r} is not engine/preset")
    if r.stand_in:
        legal = LEGACY_TEXTURES if kind == "bed" else LEGACY_EVENT_ROLES
        if r.stand_in not in legal:
            errs.append(f"{r.key}: stand_in {r.stand_in!r} is not a legacy {'bed' if kind == 'bed' else 'role'}")
    return errs


def load_table(path: str | Path = TABLE_FILE) -> dict[str, Row]:
    """The resolver table: key -> Row. Raises on a malformed row."""
    rows: dict[str, Row] = {}
    errs: list[str] = []
    lines = Path(path).read_text().splitlines()
    for line in lines[1:]:  # the first line is the header
        if not line.strip() or line.startswith("#"):
            continue
        cells = (line.split("\t") + [""] * 5)[:5]
        r = Row(*(c.strip() for c in cells))
        if r.key in rows:
            errs.append(f"{r.key}: duplicate row")
        errs += _check_row(r)
        rows[r.key] = r
    if errs:
        raise ValueError("resolver table: " + "; ".join(errs))
    return rows


@lru_cache(maxsize=1)
def table() -> dict[str, Row]:
    return load_table()


def act_address(action: str, obj: str | None, material: str | None, on: str | None) -> str:
    parts = [action, obj or "-", material or "-"] + ([on] if on else [])
    return "act:" + "/".join(parts)


def act_keys(action: str, obj: str | None, material: str | None, on: str | None) -> list[str]:
    """Table keys for an act event, most specific first."""
    o, m = obj or "-", material or "-"
    keys = []
    if on:
        keys.append(f"act:{action}/{o}/{m}/{on}")
    keys.append(f"act:{action}/{o}/{m}")
    if o != "-":
        keys.append(f"act:{action}/-/{m}")
    keys.append(f"act:{action}")
    return list(dict.fromkeys(keys))


def registered(ref: str) -> bool:
    """Whether "engine/preset" can render in this build."""
    from . import engines

    e, _, p = ref.partition("/")
    try:
        return e in engines.available() and p in engines.engine(e).PRESETS
    except Exception:  # an engine that fails to import is not registered
        return False


def _pick(keys: list[str], rows: dict[str, Row]) -> tuple[str, str, str]:
    """(via, sound, row key) from a key chain: an active registered candidate, else a stand-in."""
    for k in keys:
        r = rows.get(k)
        if r is not None and r.status == ACTIVE and r.candidate and registered(r.candidate):
            return ENGINE, r.candidate, k
    for k in keys:
        r = rows.get(k)
        if r is not None and r.stand_in:
            return STAND_IN, r.stand_in, k
    return SILENCE, "", ""


def _engine_controls(ref: str) -> tuple[str, ...]:
    """The level controls an engine says it takes (its optional ``CONTROLS``)."""
    from . import engines

    return tuple(getattr(engines.engine(ref.partition("/")[0]), "CONTROLS", ()))


def resolve_event(ev: Event, rows: dict[str, Row] | None = None) -> Resolution:
    rows = table() if rows is None else rows
    said = {k: v for k, v in ev.semantics().items() if v is not None}
    if ev.role == UNKNOWN_ROLE:
        return Resolution(f"unknown:{ev.kind}", SILENCE)
    if ev.role == ACT_ROLE:
        address = act_address(ev.action, ev.obj, ev.material, ev.on)
        via, sound, key = _pick(act_keys(ev.action, ev.obj, ev.material, ev.on), rows)
        used = {"action", "obj", "material"} | ({"on"} if key.count("/") == 3 else set())
    elif ev.role in V11_ROLE_SET:
        address = f"role:{ev.role}"
        via, sound, key = _pick([address], rows)
        used = set()
    else:  # a legacy role with v11 fields: the legacy clip, plus the motion
        return Resolution(f"role:{ev.role}", LEGACY, ev.role, "",
                          tuple(k for k in said if k != "motion"))
    if via == ENGINE:
        used |= set(_engine_controls(sound)) & (set(MODIFIERS) | {"on"})
    used.add("motion")  # applied on every rendered clip
    if via == SILENCE:
        used = set()
    ignored = tuple(k for k in said if k not in used and k != "action")
    return Resolution(address, via, sound, key, ignored)


def resolve_bed(character: str, level: str | None = None, rows: dict[str, Row] | None = None) -> Resolution:
    """A bed's resolution. A bed level is always applied (as the bed gain, `grammar.score_from_spec`)."""
    if character not in NEW_TEXTURE_SET:
        return Resolution(f"bed:{character}", LEGACY, character)
    rows = table() if rows is None else rows
    via, sound, key = _pick([f"bed:{character}"], rows)
    return Resolution(f"bed:{character}", via, sound, key)


def needs_resolver(ev: Event) -> bool:
    """True for a v11 role or any event carrying a v11 field; False keeps the legacy path."""
    return ev.role not in _LEGACY_ROLE_SET or any(getattr(ev, k) is not None for k in SEMANTIC_FIELDS)


# -- rendering ---------------------------------------------------------------


MOTION_DB = 24.0  # fade_in / fade_out depth
DISTANCE_DB = 12.0  # approach / recede depth
PASS_PAN = 0.9
PASS_DB = 6.0  # a pass-by is this much quieter at its ends than at its middle


def apply_motion(clip: np.ndarray, motion: str | None, n_event: int) -> np.ndarray:
    """A motion as a gain (and, for a pass-by, pan) curve over the event's length.

    The curve runs over the first `n_event` samples and holds its last value
    over a reverb tail. `clip` is (n, 2); returns a new array.
    """
    if motion is None or len(clip) == 0:
        return clip
    n = len(clip)
    k = max(1, min(n_event, n))
    x = np.ones(n)
    x[:k] = np.linspace(0.0, 1.0, k)
    out = clip.astype(np.float64, copy=True)
    if motion in ("fade_in", "fade_out", "approach", "recede"):
        depth = MOTION_DB if motion.startswith("fade") else DISTANCE_DB
        rising = motion in ("fade_in", "approach")
        db = -depth * ((1.0 - x) if rising else x)
        return out * (10.0 ** (db / 20.0))[:, None]
    if motion in ("pass_lr", "pass_rl"):
        sign = 1.0 if motion == "pass_lr" else -1.0
        p = sign * PASS_PAN * (2.0 * x - 1.0)
        g = 10.0 ** (-PASS_DB * (2.0 * x - 1.0) ** 2 / 20.0)
        mid = 0.5 * (out[:, 0] + out[:, 1])
        side = 0.5 * (out[:, 0] - out[:, 1])
        th = (p + 1.0) * np.pi / 4.0
        left = (mid * np.sqrt(2.0) * np.cos(th) + side) * g
        right = (mid * np.sqrt(2.0) * np.sin(th) - side) * g
        return np.stack([left, right], axis=1)
    raise ValueError(f"unknown motion {motion!r}")


def _rng(address: str, seed: int, t: float) -> np.random.Generator:
    return np.random.default_rng((seed * 1_000_003 + zlib.crc32(address.encode()) + int(t * 1000)) & 0xFFFFFFFF)


def _as_legacy(ev: Event, role: str) -> Event:
    """The event as a plain legacy event of `role` (no v11 fields, no params)."""
    keep_params = ev.params if role == ev.role else {}
    return replace(ev, role=role, character="", params=dict(keep_params), **_NO_SEMANTICS)


def _pan_gain(clip: np.ndarray, pan: float, gain_db: float) -> np.ndarray:
    out = clip.astype(np.float64, copy=True)
    if pan:
        th = (pan + 1.0) * np.pi / 4.0
        out[:, 0] *= np.sqrt(2.0) * np.cos(th)
        out[:, 1] *= np.sqrt(2.0) * np.sin(th)
    return out * db_to_gain(gain_db)


def render_resolved_event(ev: Event, sr: int, seed: int = 0, tail: bool = False, hit: int = 0) -> np.ndarray:
    """Render an event `needs_resolver` sent here, stereo (n, 2)."""
    from .events import render_event

    res = resolve_event(ev)
    n = max(1, int(ev.dur * sr))
    if res.via == SILENCE:
        return np.zeros((n, 2))
    if res.via == ENGINE:
        from . import engines

        # Only the fields the engine declares (`CONTROLS`, e.g. "size", "on").
        controls = {k: getattr(ev, k) for k in _engine_controls(res.sound)
                    if k in SEMANTIC_FIELDS and getattr(ev, k) is not None}
        clip = np.asarray(engines.render(res.sound, n, sr, _rng(res.address, seed, ev.t), **controls), dtype=np.float64)
        clip = clip - clip.mean(axis=0, keepdims=True)
        clip = _pan_gain(clip, ev.pan, ev.gain_db)
    else:  # stand_in, legacy
        clip = render_event(_as_legacy(ev, res.sound), sr, seed=seed, tail=tail, hit=hit)
    return apply_motion(clip, ev.motion, n)


def render_resolved_bed(tx: Texture, sr: int, seed: int = 0) -> np.ndarray:
    """Render a v11 bed, stereo (n, 2)."""
    from .texture import _edge_fades, render_texture

    res = resolve_bed(tx.character, tx.level)
    n = max(1, int(tx.dur * sr))
    if res.via == ENGINE:
        from . import engines

        out = np.asarray(engines.render(res.sound, n, sr, _rng(res.address, seed, 0.0)), dtype=np.float64)
        out = out - out.mean(axis=0, keepdims=True)
        r = float(np.sqrt(np.mean(out**2) + 1e-12))
        out *= 0.08 / max(r, 1e-9)  # the level every bed leaves render_texture at
        return _edge_fades(out, sr) * db_to_gain(tx.gain_db)
    if res.via == STAND_IN:
        return render_texture(replace(tx, character=res.sound), sr, seed=seed)
    return np.zeros((n, 2))


# -- the report --------------------------------------------------------------


def resolve_spec_report(spec) -> list[dict]:
    """Per-event (and bed) resolutions of a Spec, for every one that is not plain legacy.

    Each entry is `Resolution.to_dict()` plus ``"event"`` (its index, or
    ``"bed"``). A Spec with no v11 word gives an empty list.
    """
    from ..grammar import score_from_spec

    out = []
    score = score_from_spec(spec)
    for tex in score.textures:
        res = resolve_bed(tex.character, tex.level)
        if res.via != LEGACY:
            out.append({"event": "bed", **res.to_dict()})
    for i, ev in enumerate(score.events):
        if needs_resolver(ev):
            out.append({"event": i, **resolve_event(ev).to_dict()})
    return out
