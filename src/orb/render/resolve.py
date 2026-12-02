"""Render-time resolver: what a v11 Spec word sounds like.

The v11 vocabulary (`orb.semantics`) lets the planner say things the legacy
renderers have no code for: an ``act`` event (action, object, material, the
surface it lands ``on``), the named v11 roles, 18 beds, five level modifiers
and a motion. This module decides, per event and per bed, what renders it:

* **engine**: a table row's ``candidate`` ("engine/preset"), when the row is
  ``active`` and that engine and preset are registered
  (`orb.render.engines.available`). Rows turn active after their listening
  check (the roles agent / resolver-table package), not here.
* **legacy**: a legacy role that is the exact sound of an address
  (`semantics.LEGACY_EXACT`: drop/coin/metal is ``coin_drop``), or a legacy
  role carrying v11 fields, rendered on its own code path.
* **stand_in**: the nearest legacy role or bed (a row's ``stand_in``), so a v11
  Spec plays today without the engines.
* **silence**: an ``unknown`` event (ORB cannot make it: a voice, an animal,
  music), or an address with nothing to render it.

An act event's material is filled from its object first (`OBJECT_MATERIAL`:
a coin is metal); the filled value is not "said". The lookup chain, best first:

1. the exact address (``a/o/m/on``, then ``a/o/m``);
2. the same action and object, any material;
3. the same action and material, any object (``a/-/m`` first);
4. a related action (`RELATED_ACTIONS`) with the same object or material;
5. the action's own row (``act:a``): its engine when active, else its stand-in;
6. silence.

At every step an active engine row (or the legacy role of an address in
`LEGACY_EXACT`) is preferred over any stand-in of a later step: the chain is
walked once for engines, then once for the stand-ins of steps 1-3, then the
action's stand-in. `Resolution.quality` says how close the result is: exact
(step 1), family (steps 2-3), nearest (step 4 or any stand-in) or none.

Levels never reach an engine as strings: `LEVEL_CONTROLS` turns each into the
number of a control the preset accepts (`accepted`), per engine, with the
values the roles package calibrated against loudness and spectral targets.
Force and size are heard on every path: where they cannot be a control they
are gain trims (`FORCE_TRIM_DB`, `SIZE_TRIM_DB`).

The 120 legacy roles and 13 legacy beds never come here unless an event carries
a v11 field. A Spec with no v11 word renders bit-identically to v10. The
legacy -> engine migration (`MIGRATIONS`, off by default: `MIGRATE_LEGACY` or
ORB_MIGRATE_LEGACY=1) is the one exception, and only when switched on.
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
    ACTION_STYLE,
    ACTIONS,
    HIT,
    LEGACY_EXACT,
    LEVELS,
    MODIFIERS,
    NEW_ROLES,
    NEW_TEXTURES,
    OBJECT_MATERIAL,
    SEMANTIC_FIELDS,
    UNKNOWN_ROLE,
    V11_ROLES,
    role_kind,
)
from .dsp import db_to_gain

TABLE_FILE = Path(__file__).with_name("resolve_table.tsv")
ACTIVE, CANDIDATE = "active", "candidate"
STATUSES = ("", CANDIDATE, ACTIVE)
ENGINE, STAND_IN, SILENCE, LEGACY = "engine", "stand_in", "silence", "legacy"
EXACT, FAMILY, NEAREST, NONE = "exact", "family", "nearest", "none"
QUALITIES = (EXACT, FAMILY, NEAREST, NONE)
_NO_SEMANTICS = {k: None for k in SEMANTIC_FIELDS}
_LEGACY_ROLE_SET = frozenset(LEGACY_EVENT_ROLES)
V11_ROLE_SET = frozenset(V11_ROLES)
NEW_TEXTURE_SET = frozenset(NEW_TEXTURES)

# Related actions (step 4 of the chain), each group in order of closeness.
RELATED_ACTIONS: tuple[tuple[str, ...], ...] = (
    ("shake", "rattle"),
    ("wobble", "spin"),
    ("scratch", "rub", "scrape"),
    ("drag", "slide", "scrape"),
    ("tap", "knock", "hit"),
    ("place", "hit"),
    ("clink", "hit"),
    ("crack", "snap", "break"),
    ("crumple", "rustle"),
)
assert all(a in ACTIONS for g in RELATED_ACTIONS for a in g)

# The action stand-ins that were far from the action (a tear for a crush, a
# jingle for a spin). The roles package removed them: these actions render
# silence (quality none) until an engine row for the bare action is active
# (step 5). Kept as the record of what they were and why they went.
FAR_STAND_INS: dict[str, str] = {
    "crush": "paper_tear: a tear, not a crush",
    "scratch": "paper_rustle: a rustle, not a scratch",
    "rub": "paper_rustle: a rustle, not a rub",
    "spin": "coins_jingle: a jingle, not a spin",
    "wobble": "coins_jingle: a jingle, not a wobble",
    "stir": "cutlery_clink: separate clinks, not a stir",
}

# Level -> engine control, per engine and field: the keywords in order of
# preference, each with its value per level; the first keyword the preset
# accepts (`accepted`) is used. Calibrated by the roles package
# (docs/internal/roles-results.md, "Levels"): force so the level changes the
# loudness by FORCE_TRIM_DB (-14 / -8 / +4 / +8 dB), size so it moves the
# spectral centroid by +0.5 / +0.25 / -0.25 / -0.5 octave (bigger = darker),
# tone by -0.5 / -0.25 / +0.25 / +0.5 octave (harder = brighter), rate as the
# multiple 0.5 / 0.7 / 1.4 / 2.0. Each value is the median over the presets
# swept (a line through the default fitted to 9 swept values per preset).
# Where no keyword moved what it should (liquids size, rotary load, air
# pressure/speed as force, core pitch), the field has no control here: force
# and size then become gain trims, the rest is reported ignored.
_DB = {"vlow": 0.2, "low": 0.398, "high": 1.585, "vhigh": 2.512}  # a level multiple: exactly the FORCE_TRIM_DB gains
_RATE = {"vlow": 0.5, "low": 0.7, "high": 1.4, "vhigh": 2.0}
LEVEL_CONTROLS: dict[str, dict[str, tuple[tuple[str, dict[str, float]], ...]]] = {
    "solids": {
        "force": (("effort", {"vlow": 0.218, "low": 0.419, "high": 1.546, "vhigh": 2.389}),),
        "size": (("size", {"vlow": 0.635, "low": 0.797, "high": 1.255, "vhigh": 1.575}),),
        "tone": (("hardness", {"vlow": 0.35, "low": 0.425, "high": 0.575, "vhigh": 0.65}),),
        "rate": (("speed", _RATE),),
    },
    "core": {
        "force": (("effort", {"vlow": 0.356, "low": 0.554, "high": 1.343, "vhigh": 1.805}), ("level", _DB)),
        "size": (("size", {"vlow": 0.585, "low": 0.765, "high": 1.307, "vhigh": 1.708}),),
        # tilt is not calibrated (the centroid of the swept texture jumped, it did not move): +-3 / 6 dB kept
        "tone": (("hardness", {"vlow": 0.319, "low": 0.41, "high": 0.59, "vhigh": 0.681}),
                 ("tilt", {"vlow": -6.0, "low": -3.0, "high": 3.0, "vhigh": 6.0})),
        "rate": (("rate", _RATE),),
        # pitch moved nothing measurable on the swept texture: the provisional values are kept
        "pitch": (("pitch", {"vlow": 0.7, "low": 0.85, "high": 1.2, "vhigh": 1.4}),),
    },
    "granular": {
        "force": (("level", _DB),),
        "size": (("size", {"vlow": 0.563, "low": 0.75, "high": 1.333, "vhigh": 1.776}),),
        "rate": (("pace", _RATE), ("density", _RATE)),
    },
    "liquids": {
        "force": (("level", {"vlow": 0.186, "low": 0.383, "high": 1.616, "vhigh": 2.613}),),
        "rate": (("rate", _RATE), ("flow", _RATE)),
    },
    "rotary": {
        "force": (("level", {"vlow": 0.176, "low": 0.371, "high": 1.643, "vhigh": 2.698}),),
        "rate": (("rpm", _RATE),),
    },
    "air": {
        "force": (("level", _DB),),
        "size": (("size", {"vlow": 0.703, "low": 0.838, "high": 1.193, "vhigh": 1.423}),),
    },
}
FORCE_KEYWORDS = frozenset({"effort", "level"})
assert all(set(v) == set(LEVELS) for e in LEVEL_CONTROLS.values() for opts in e.values() for _, v in opts)

# Force where it cannot be an engine control (a legacy role, a stand-in): a gain trim.
FORCE_TRIM_DB: dict[str, float] = {"vlow": -14.0, "low": -8.0, "high": 4.0, "vhigh": 8.0}
# Size where it cannot be a control: a gain trim (a bigger thing is a little
# louder). The median loudness change the calibrated size values gave on the
# swept engine presets: -1.0 / -1.0 / +0.8 / +1.6 dB, made monotone.
SIZE_TRIM_DB: dict[str, float] = {"vlow": -1.5, "low": -1.0, "high": 1.0, "vhigh": 1.5}

# Legacy -> engine migration: a legacy role whose engine preset measured
# closer to real recordings (tier A or B, not worse on the judges; the roles
# package's evidence table). Off by default; with it off nothing changes (the
# legacy path never looks here). (role, the seed variant it covers) -> (preset,
# gain dB that matches the legacy variant's loudness). A legacy role draws its
# variant from the seed (engine: seed % 3, 0 = idling; frying_sizzle: seed % 4,
# 0 = a steady sizzle); only the variant the preset is migrates.
MIGRATE_ENV = "ORB_MIGRATE_LEGACY"
MIGRATE_LEGACY = False
MIGRATIONS: dict[str, tuple[int, int, str, float]] = {
    # role: (modulus, variant, preset, gain dB)
    "engine": (3, 0, "core/engine_idle", 0.0),
    "frying_sizzle": (4, 0, "granular/frying", 0.0),
}

# legacy role -> the address it is the exact sound of
LEGACY_IMAGE: dict[str, tuple[str, str | None, str]] = {r: k for k, r in LEGACY_EXACT.items()}


@dataclass(frozen=True)
class Row:
    key: str
    candidate: str = ""
    status: str = ""
    stand_in: str = ""
    note: str = ""


@dataclass(frozen=True)
class Resolution:
    """What renders one event or bed, how close it is, and which words are not heard."""

    address: str  # "act:drop/coin/metal/wood", "role:fan", "bed:cafe", "unknown:voice", "role:knock"
    via: str  # engine | legacy | stand_in | silence
    sound: str = ""  # "solids/drop_coin", "coin_drop", "" for silence
    row: str = ""  # the address that renders ("act:drop/coin/metal", "" when none)
    ignored: tuple[str, ...] = field(default_factory=tuple)  # v11 fields said but not rendered
    quality: str = NONE  # exact | family | nearest | none
    controls: tuple[tuple[str, object], ...] = ()  # engine keyword arguments
    trim_db: float = 0.0  # force as a gain, where it is not a control

    def to_dict(self) -> dict:
        return {"address": self.address, "via": self.via, "quality": self.quality, "sound": self.sound,
                "row": self.row, "ignored": list(self.ignored)}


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


def fill_material(obj: str | None, material: str | None) -> str | None:
    """The said material, else the object's default (C1); None when neither is known."""
    if material is not None:
        return material
    return OBJECT_MATERIAL.get(obj) if obj is not None else None


def related_actions(action: str) -> list[str]:
    """The actions related to `action`, closest first (step 4 of the chain)."""
    out: list[str] = []
    for group in RELATED_ACTIONS:
        if action in group:
            out += [a for a in group if a != action]
    return list(dict.fromkeys(out))


def registered(ref: str) -> bool:
    """Whether "engine/preset" can render in this build."""
    from . import engines

    e, _, p = ref.partition("/")
    try:
        return e in engines.available() and p in engines.engine(e).PRESETS
    except Exception:  # an engine that fails to import is not registered
        return False


_VARIABLE_CONTROLS = {
    # keyword controls an engine's render takes only when the preset lists them
    "liquids": frozenset({"rate", "flow", "heat", "fill", "fill_to", "vessel"}),
    "granular": frozenset({"wetness"}),
}


@lru_cache(maxsize=None)
def accepted(ref: str) -> frozenset[str]:
    """The keyword controls "engine/preset" takes (what its render does not reject).

    From the engine's render signature, narrowed by what the engine checks per
    preset: air's per-kind CONTROLS, core's event or texture path, the
    liquids and granular controls a preset must list, granular's footstep
    controls (pace, weight) for kind "steps" only.
    """
    import inspect

    from . import engines

    e, _, name = ref.partition("/")
    mod = engines.engine(e)
    p = mod.PRESETS[name]
    if e == "air":
        return frozenset(mod.controls(p))
    fn = mod.render
    if e == "core":
        fn = mod.render_texture if p.get("kind", "event") == "texture" else mod.render_event
    out = {k for k, v in inspect.signature(fn).parameters.items() if v.kind is inspect.Parameter.KEYWORD_ONLY}
    listed = set(p.get("controls", ()) or ())
    out -= _VARIABLE_CONTROLS.get(e, frozenset()) - listed
    if e == "granular" and p.get("kind", "bed") != "steps":
        out -= {"pace", "weight"}
    return frozenset(out)


def level_controls(engine: str, levels: dict[str, str], accepts: frozenset[str] | set[str] | None = None,
                   hit: bool = False) -> dict[str, float]:
    """Level fields -> the numeric keyword arguments for a preset of `engine`.

    Per field, the first keyword of `LEVEL_CONTROLS[engine][field]` that is in
    `accepts` (every keyword when None). A field with no accepted keyword is
    left out (the caller trims or reports it). On a hit-kind event (`hit`)
    rate is carried by the event times, so it is not also a control. An
    unknown engine or field raises TypeError.
    """
    if engine not in LEVEL_CONTROLS:
        raise TypeError(f"no level controls for engine {engine!r}")
    table_e = LEVEL_CONTROLS[engine]
    out: dict[str, float] = {}
    for f, lvl in levels.items():
        if f not in MODIFIERS:
            raise TypeError(f"unknown control {f!r}")
        if lvl is None or (hit and f == "rate"):
            continue
        for kw, vals in table_e.get(f, ()):
            if accepts is None or kw in accepts:
                out[kw] = vals[lvl]
                break
    return out


def migration_on() -> bool:
    """Whether the legacy -> engine migration is switched on (`MIGRATE_LEGACY` or ORB_MIGRATE_LEGACY=1)."""
    import os

    return MIGRATE_LEGACY or os.environ.get(MIGRATE_ENV, "") == "1"


def migration(role: str, seed: int) -> str | None:
    """The engine preset a legacy role's variant migrates to, or None (always None when off)."""
    m = MIGRATIONS.get(role)
    if m is None or not migration_on():
        return None
    mod, variant, preset, _ = m
    return preset if seed % mod == variant and registered(preset) else None


# -- the chain ---------------------------------------------------------------

# a candidate: ("row", key) or ("legacy", (action, obj, material))
_Cand = tuple[str, object]


def _act_rows(rows: dict[str, Row]) -> dict[str, list[tuple[str, list[str]]]]:
    by: dict[str, list[tuple[str, list[str]]]] = {}
    for k in rows:
        if k.startswith("act:"):
            p = k[4:].split("/")
            if len(p) >= 3:
                by.setdefault(p[0], []).append((k, p))
    return by


def _obj(o: str) -> str | None:
    return None if o == "-" else o


def _with_on(cands: list[tuple[str, list[str]]], on: str | None) -> list[str]:
    """Row keys: those with the said `on` first, then those with none; never another surface."""
    a = sorted(k for k, p in cands if len(p) == 4 and on is not None and p[3] == on)
    b = sorted(k for k, p in cands if len(p) == 3)
    return a + b


def _steps(a: str, o: str | None, m: str | None, on: str | None, rows: dict[str, Row]) -> list[list[_Cand]]:
    """Steps 1-3 for action `a`: each a list of candidates, best first."""
    by = _act_rows(rows).get(a, [])
    step1: list[_Cand] = []
    if on:
        step1.append(("row", act_address(a, o, m, on)))
    step1.append(("row", act_address(a, o, m, None)))
    step1 = [c for c in step1 if c[1] in rows]
    if (a, o, m) in LEGACY_EXACT:
        step1.append(("legacy", (a, o, m)))
    step2: list[_Cand] = []
    if o is not None:
        step2 = [("row", k) for k in _with_on([(k, p) for k, p in by if _obj(p[1]) == o and p[2] != (m or "-")], on)]
        step2 += [("legacy", t) for t in LEGACY_EXACT if t[0] == a and t[1] == o and t[2] != m]
    step3: list[_Cand] = []
    if m is not None:
        rest = [(k, p) for k, p in by if p[2] == m and _obj(p[1]) != o]
        step3 = [("row", k) for k in _with_on([(k, p) for k, p in rest if p[1] == "-"], on)]
        step3 += [("row", k) for k in _with_on([(k, p) for k, p in rest if p[1] != "-"], on)]
        step3 += [("legacy", t) for t in sorted(LEGACY_EXACT, key=lambda t: (t[1] is not None, t[1] or ""))
                  if t[0] == a and t[2] == m and t[1] != o]
    return [step1, step2, step3]


def _realised(a_parts: tuple[str | None, str | None, str | None], ev_obj, said_mat, ev_on) -> set[str]:
    """Which of obj / material / on an address (obj, material, on) realises."""
    o, m, on = a_parts
    out = set()
    if ev_obj is not None and o == ev_obj:
        out.add("obj")
    if said_mat is not None and m == said_mat:
        out.add("material")
    if ev_on is not None and on == ev_on:
        out.add("on")
    return out


def _row_parts(key: str) -> tuple[str | None, str | None, str | None]:
    p = key[4:].split("/")
    if len(p) < 3:
        return None, None, None
    return _obj(p[1]), _obj(p[2]), (p[3] if len(p) == 4 else None)


def _stand_in_parts(role: str) -> tuple[str | None, str | None, str | None]:
    """What a stand-in realises: the address it is the exact sound of, else nothing."""
    t = LEGACY_IMAGE.get(role)
    return (t[1], t[2], None) if t else (None, None, None)


@dataclass(frozen=True)
class _Pick:
    via: str
    sound: str
    row: str
    quality: str
    parts: tuple[str | None, str | None, str | None]


def chain(action: str, obj: str | None, material: str | None, on: str | None,
          rows: dict[str, Row] | None = None) -> _Pick:
    """Walk the lookup chain for an act address (material already filled)."""
    rows = table() if rows is None else rows
    own = _steps(action, obj, material, on, rows)
    related = [c for r in related_actions(action) for s in _steps(r, obj, material, on, rows) for c in s]
    steps = [(own[0], EXACT), (own[1], FAMILY), (own[2], FAMILY), (related, NEAREST)]
    def legacy(ref, q):
        a2, o2, m2 = ref
        return _Pick(LEGACY, LEGACY_EXACT[ref], act_address(a2, o2, m2, None), q, (o2, m2, None))

    for i, (cands, q) in enumerate(steps):  # engines first, at every step
        for kind, ref in cands:
            if kind == "row":
                r = rows[ref]
                if r.status == ACTIVE and r.candidate and registered(r.candidate):
                    return _Pick(ENGINE, r.candidate, ref, q, _row_parts(ref))
        if i == 0:  # the legacy role that is this exact address
            for kind, ref in cands:
                if kind == "legacy":
                    return legacy(ref, EXACT)
    bare = rows.get(f"act:{action}")  # step 5 as an engine: the action's own engine row
    if bare is not None and bare.status == ACTIVE and bare.candidate and registered(bare.candidate):
        return _Pick(ENGINE, bare.candidate, bare.key, NEAREST, (None, None, None))
    # then, step by step, the rows' stand-ins and the exact legacy roles of the
    # sibling addresses (family at steps 2-3; a related action's is nearest)
    # (a sibling's legacy role is that address's own measured sound, so within a
    # step it goes before the rows' stand-ins)
    for i, (cands, q) in enumerate(steps):
        if i > 0:
            for kind, ref in cands:
                if kind == "legacy":
                    return legacy(ref, q)
        for kind, ref in cands:
            if kind == "row" and rows[ref].stand_in:
                s = rows[ref].stand_in
                return _Pick(STAND_IN, s, ref, NEAREST, _stand_in_parts(s))
    r = rows.get(f"act:{action}")
    if r is not None and r.stand_in:  # step 5: the action's own stand-in
        return _Pick(STAND_IN, r.stand_in, r.key, NEAREST, (None, None, None))
    return _Pick(SILENCE, "", "", NONE, (None, None, None))


def _finish(address: str, pick: _Pick, said: dict, ev_kind: str | None, base_used: set[str]) -> Resolution:
    """Controls, force trim and the ignored fields of a pick."""
    if pick.via == SILENCE:
        return Resolution(address, SILENCE, "", "", tuple(k for k in said if k != "action"), NONE)
    used = {"action", "motion"} | base_used
    controls: dict[str, object] = {}
    trim = 0.0
    levels = {k: said[k] for k in MODIFIERS if k in said}
    by_control: set[str] = set()
    if pick.via == ENGINE:
        engine = pick.sound.partition("/")[0]
        accepts = accepted(pick.sound)
        got = level_controls(engine, levels, accepts, hit=ev_kind == HIT)
        controls.update(got)
        kw_field = {kw: f for f, opts in LEVEL_CONTROLS[engine].items() for kw, _ in opts}
        by_control = {kw_field[k] for k in got}
        used |= by_control
        if "on" in said and "on" in accepts:
            controls["on"] = said["on"]
            used.add("on")
    if "force" in said:  # always heard: as effort / level, else as a gain trim (C5)
        used.add("force")
        if "force" not in by_control:
            trim = FORCE_TRIM_DB[said["force"]]
    if "size" in said and "size" not in by_control:  # heard as a gain trim where it is not a control
        used.add("size")
        trim += SIZE_TRIM_DB[said["size"]]
    if "rate" in said and ev_kind == HIT:
        used.add("rate")  # carried by the event times of the run (C8)
    ignored = tuple(k for k in said if k not in used)
    return Resolution(address, pick.via, pick.sound, pick.row, ignored, pick.quality,
                      tuple(sorted(controls.items())), trim)


def resolve_event(ev: Event, rows: dict[str, Row] | None = None) -> Resolution:
    rows = table() if rows is None else rows
    said = {k: v for k, v in ev.semantics().items() if v is not None}
    if ev.role == UNKNOWN_ROLE:
        return Resolution(f"unknown:{ev.kind}", SILENCE)
    if ev.role == ACT_ROLE:
        m = fill_material(ev.obj, ev.material)
        address = act_address(ev.action, ev.obj, m, ev.on)
        pick = chain(ev.action, ev.obj, m, ev.on, rows)
        used = _realised(pick.parts, ev.obj, ev.material, ev.on)
        return _finish(address, pick, said, role_kind(ACT_ROLE, ev.action), used)
    if ev.role in V11_ROLE_SET:
        address = f"role:{ev.role}"
        r = rows.get(address)
        if r is not None and r.status == ACTIVE and r.candidate and registered(r.candidate):
            pick = _Pick(ENGINE, r.candidate, address, EXACT, (None, None, None))
        elif r is not None and r.stand_in:
            pick = _Pick(STAND_IN, r.stand_in, address, NEAREST, (None, None, None))
        else:
            pick = _Pick(SILENCE, "", "", NONE, (None, None, None))
        return _finish(address, pick, said, role_kind(ev.role), set())
    return _resolve_legacy_role(ev, said, rows)


def _resolve_legacy_role(ev: Event, said: dict, rows: dict[str, Row]) -> Resolution:
    """A legacy role with v11 fields: its own clip, unless (C7) it is the image of
    an address and the fields it carries find something that says them better."""
    image = LEGACY_IMAGE.get(ev.role)
    ev_kind = ACTION_STYLE[image[0]][0] if image else None
    own = _Pick(LEGACY, ev.role, "", EXACT, image[1:] + (None,) if image else (None, None, None))
    if image is not None:
        a, o0, m0 = image
        o = ev.obj if ev.obj is not None else o0
        m = ev.material if ev.material is not None else (OBJECT_MATERIAL.get(ev.obj) if ev.obj is not None else m0)
        differ = {k for k, v, base in (("obj", ev.obj, o0), ("material", ev.material, m0)) if v is not None and v != base}
        if ev.on is not None:
            differ.add("on")
        if differ:
            pick = chain(a, o, m, ev.on, rows)
            got = _realised(pick.parts, ev.obj, ev.material, ev.on)
            if (pick.via in (ENGINE, LEGACY) and pick.sound != ev.role and pick.quality in (EXACT, FAMILY)
                    and differ <= got):
                return _finish(act_address(a, o, m, ev.on), pick, said, ev_kind, got)
        used = _realised(own.parts, ev.obj, ev.material, None)
    else:
        used = set()
    res = _finish(f"role:{ev.role}", own, said, ev_kind, used)
    return replace(res, row="")


def _bed_recipe(candidate: str) -> bool:
    """True for a layered bed recipe of `orb.render.beds` (`beds/<name>`)."""
    from . import beds

    return beds.is_recipe(candidate)


def resolve_bed(character: str, level: str | None = None, rows: dict[str, Row] | None = None) -> Resolution:
    """A bed's resolution. A bed level is always applied (as the bed gain, `grammar.score_from_spec`)."""
    if character not in NEW_TEXTURE_SET:
        return Resolution(f"bed:{character}", LEGACY, character, quality=EXACT)
    rows = table() if rows is None else rows
    key = f"bed:{character}"
    r = rows.get(key)
    if r is not None and r.status == ACTIVE and r.candidate and (registered(r.candidate) or _bed_recipe(r.candidate)):
        return Resolution(key, ENGINE, r.candidate, key, quality=EXACT)
    if r is not None and r.stand_in:
        return Resolution(key, STAND_IN, r.stand_in, key, quality=NEAREST)
    return Resolution(key, SILENCE, quality=NONE)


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

        clip = np.asarray(engines.render(res.sound, n, sr, _rng(res.address, seed, ev.t), **dict(res.controls)),
                          dtype=np.float64)
        clip = clip - clip.mean(axis=0, keepdims=True)
        clip = _pan_gain(clip, ev.pan, ev.gain_db)
    else:  # legacy, stand_in
        clip = render_event(_as_legacy(ev, res.sound), sr, seed=seed, tail=tail, hit=hit)
    if res.trim_db:
        clip = clip * db_to_gain(res.trim_db)
    return apply_motion(clip, ev.motion, n)


MIGRATE_EDGE_S = 0.005  # the edge fades of a migrated event (the engine render starts and stops anywhere)


def render_migrated(ev: Event, preset: str, sr: int, seed: int = 0) -> np.ndarray:
    """A plain legacy event rendered by its migration preset (`migration`), stereo (n, 2).

    Loudness-matched to the legacy variant it replaces (`MIGRATIONS` gain),
    with 5 ms edge fades, then the event's own pan and gain.
    """
    from . import engines

    n = max(1, int(ev.dur * sr))
    gain = MIGRATIONS[ev.role][3]
    clip = np.asarray(engines.render(preset, n, sr, _rng(f"migrate:{ev.role}", seed, ev.t)), dtype=np.float64)
    clip = clip - clip.mean(axis=0, keepdims=True)
    k = min(n // 2, max(1, int(MIGRATE_EDGE_S * sr)))
    ramp = np.linspace(0.0, 1.0, k)
    clip[:k] *= ramp[:, None]
    clip[n - k:] *= ramp[::-1, None]
    return _pan_gain(clip, ev.pan, ev.gain_db + gain)


def render_resolved_bed(tx: Texture, sr: int, seed: int = 0, loop: bool = False) -> np.ndarray:
    """Render a v11 bed, stereo (n, 2).

    ``loop=True`` gives a loop file (`orb.render.texture.render_texture_loop`):
    no edge fades, the tail folded into the head. With it off the arithmetic is
    the one the v11 baseline was recorded with.
    """
    from .texture import _edge_fades, loop_crossfade, loop_xfade_len, render_texture

    res = resolve_bed(tx.character, tx.level)
    n = max(1, int(tx.dur * sr))
    if res.via == ENGINE and _bed_recipe(res.sound):
        # A layered place (P12): circular base layers, engines crossfaded at the seam, events kept off it.
        from . import beds

        out = beds.render(res.sound.partition("/")[2], n, sr, seed=seed, level=tx.level, loop=loop)
        mid = 0.5 * (out[:, 0] + out[:, 1])
        side = 0.5 * (out[:, 0] - out[:, 1]) * min(1.0, tx.width / 0.7)
        out = np.stack([mid + side, mid - side], axis=1)
        if loop:
            return out * db_to_gain(tx.gain_db)
        return _edge_fades(out, sr) * db_to_gain(tx.gain_db)
    if res.via == ENGINE:
        from . import engines

        k = loop_xfade_len(tx.character, n, sr) if loop else 0
        out = np.asarray(engines.render(res.sound, n + k, sr, _rng(res.address, seed, 0.0)), dtype=np.float64)
        if loop:
            out = loop_crossfade(out, n, k)
        out = out - out.mean(axis=0, keepdims=True)
        r = float(np.sqrt(np.mean(out**2) + 1e-12))
        out *= 0.08 / max(r, 1e-9)  # the level every bed leaves render_texture at
        if loop:
            return out * db_to_gain(tx.gain_db)
        return _edge_fades(out, sr) * db_to_gain(tx.gain_db)
    if res.via == STAND_IN:
        return render_texture(replace(tx, character=res.sound), sr, seed=seed, loop=loop)
    return np.zeros((n, 2))


# -- the report --------------------------------------------------------------


def resolve_spec_report(spec) -> list[dict]:
    """Per-event (and bed) resolutions of a Spec, for every one that is not plain legacy.

    Each entry is `Resolution.to_dict()` (address, via, quality, sound, row,
    ignored) plus ``"event"`` (its index, or ``"bed"``). A Spec with no v11
    word gives an empty list.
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
