"""The planner's semantic vocabulary (v11): actions, objects, materials, levels.

This module is the single source of every list the v11 planner vocabulary is
built from. `orb.score` appends the new roles and beds from here,
`orb.grammar.SpecEvent` validates its new fields against these lists, and
`orb.model.spec_tokenizer` builds its token families from them. Nothing else
spells the values out.

Every tuple here is **append-only**: a token's name is its identity (the
checkpoint remap matches rows by name) and a role's index in
`orb.score.EVENT_ROLES` seeds its noise. Never reorder, rename or remove a
value; add new ones at the end.

What the fields mean (all optional, all `None` = not said):

act event   ``SpecEvent(role="act", action=..., obj=..., material=..., on=...)``
            a physical action on an object: "drop a glass bottle on tile" is
            ``action="drop", obj="bottle", material="glass", on="ceramic"``.
            ``action`` is required, the rest are optional. ``obj=cup`` with
            ``material=glass`` is a drinking glass.
material    what the sounding thing is made of (any role but `unknown`).
on          the surface it acts on (a value of MATERIALS: "on the carpet").
levels      size / force / rate / pitch / tone: one of LEVELS; absent means
            normal. tone: low = dark or muffled, high = bright or crisp.
motion      a movement of the source (approach, pass, fade); carried to the
            renderer, which reports it as ignored for now.
unknown     ``SpecEvent(role="unknown", kind=...)``: something ORB cannot make
            (a voice, an animal, music). It renders silence but keeps its time,
            so the rest of the cue is laid out around it.
bed level   ``Spec.bed_level``: how loud the bed is (LEVELS), never with "none".
"""

from __future__ import annotations

# -- legacy constants (frozen) ------------------------------------------------
# The v10 samplers and the v10 text generator draw from exactly these, so the
# data they recorded (and every seeded test) keeps the same draws.
LEGACY_N_ROLES = 120  # len(EVENT_ROLES) in v10; role index 119 is "bouncing_ball"
LEGACY_N_TEXTURES = 13  # len(TEXTURES) in v10; index 12 is "traffic"
LEGACY_MAX_EVENTS = 8  # MAX_EVENTS in v10

# -- the act role ----------------------------------------------------------------

ACT_ROLE = "act"
UNKNOWN_ROLE = "unknown"

ACTIONS = (
    "hit", "tap", "knock", "drop", "bounce", "place", "clink",
    "break", "crack", "snap", "crush", "crumple", "tear",
    "scrape", "scratch", "drag", "slide", "rub", "squeak", "creak",
    "roll", "spin", "wobble", "rattle", "shake", "stir",
    "open", "close",
    "rustle", "lock",  # freeze additions (lock: lock, unlock, latch, bolt, a key turning)
)

# Also the values of `on` (the surface).
MATERIALS = (
    "wood", "metal", "glass", "ceramic", "stone", "plastic", "cardboard", "paper",
    "rubber", "ice", "concrete", "brick", "fabric", "leather", "carpet", "foil",
    "grass", "sand", "gravel", "dirt", "mud", "snow", "leaves", "water",
)

OBJECTS = (
    "bottle", "cup", "plate", "bowl", "jar", "vase", "pan", "pot", "lid", "tray",
    "can", "bucket", "barrel", "bin", "coin", "keys", "chain", "cutlery", "dice",
    "marble", "ball", "pebble", "rock", "block", "stick", "branch", "plank", "log",
    "box", "crate", "door", "gate", "drawer", "cabinet", "table", "chair", "tile",
    "pane", "sheet", "bar", "pipe", "wheel", "pills", "book", "pencil", "bag",
    "lightbulb", "cube",
    "card",  # freeze addition
)

# The material the resolver assumes when an act event names an object and no
# material ("drop a bottle" is a glass bottle). One entry per object.
OBJECT_MATERIAL: dict[str, str] = {
    "bottle": "glass", "cup": "ceramic", "plate": "ceramic", "bowl": "ceramic", "jar": "glass",
    "vase": "ceramic", "pan": "metal", "pot": "metal", "lid": "metal", "tray": "metal",
    "can": "metal", "bucket": "metal", "barrel": "wood", "bin": "metal", "coin": "metal",
    "keys": "metal", "chain": "metal", "cutlery": "metal", "dice": "plastic", "marble": "glass",
    "ball": "rubber", "pebble": "stone", "rock": "stone", "block": "wood", "stick": "wood",
    "branch": "wood", "plank": "wood", "log": "wood", "box": "cardboard", "crate": "wood",
    "door": "wood", "gate": "metal", "drawer": "wood", "cabinet": "wood", "table": "wood",
    "chair": "wood", "tile": "ceramic", "pane": "glass", "sheet": "metal", "bar": "metal",
    "pipe": "metal", "wheel": "plastic", "pills": "plastic", "book": "paper", "pencil": "wood",
    "bag": "plastic", "lightbulb": "glass", "cube": "ice", "card": "paper",
}

LEVELS = ("vlow", "low", "high", "vhigh")  # absent = normal
MODIFIERS = ("size", "force", "rate", "pitch", "tone")
MOTIONS = ("approach", "recede", "pass_lr", "pass_rl", "fade_in", "fade_out")
UNKNOWN_KINDS = ("voice", "animal", "music", "machine", "other")

# -- per-action timing and level (the text generator lays `act` events out from
# this; `orb.grammar` takes an act event's default style from it).
#
# action: (kind, default duration s, default gain dB, apex fraction)
#   kind "hit": one short event, counted ("three taps");
#   kind "continuous": runs for a while, has a rate rather than a count.
# Each row sits close to the legacy role it is the generalisation of (named in
# the comment), so an act event and its legacy neighbour mix at similar levels.
HIT, CONTINUOUS = "hit", "continuous"
ACTION_STYLE: dict[str, tuple[str, float, float, float]] = {
    "hit": (HIT, 0.80, -10.0, 0.00),  # metal_clang -10, knock -12, arrow_hit -9
    "tap": (HIT, 0.25, -16.0, 0.00),  # click -16, mouse_click -16
    "knock": (HIT, 0.70, -12.0, 0.00),  # knock
    "drop": (HIT, 1.50, -14.0, 0.00),  # coin_drop, shell_drop
    "bounce": (HIT, 2.00, -10.0, 0.00),  # basketball_bounce, bouncing_ball (-10)
    "place": (HIT, 1.00, -10.0, 0.00),  # cup_set_down
    "clink": (HIT, 0.80, -12.0, 0.00),  # cutlery_clink -12
    "break": (HIT, 1.60, -8.0, 0.00),  # glass_break
    "crack": (HIT, 1.00, -10.0, 0.00),  # branch_snap
    "snap": (HIT, 0.60, -10.0, 0.00),  # branch_snap, shorter
    "crush": (HIT, 1.20, -10.0, 0.00),  # can crush; between punch and paper_tear
    "crumple": (CONTINUOUS, 2.00, -14.0, 0.00),  # plastic_bag_rustle, paper_rustle
    "tear": (HIT, 1.50, -10.0, 0.00),  # paper_tear, velcro_rip
    "scrape": (HIT, 1.50, -12.0, 0.00),  # chair_scrape
    "scratch": (CONTINUOUS, 2.00, -16.0, 0.00),  # paper_rustle level
    "drag": (CONTINUOUS, 2.50, -12.0, 0.00),  # sliding_door, chair_scrape
    "slide": (HIT, 1.20, -12.0, 0.00),  # a drawer slid once; sliding_door -12
    "rub": (CONTINUOUS, 2.00, -16.0, 0.00),  # paper_rustle level
    "squeak": (HIT, 0.60, -14.0, 0.00),  # bed_creak, shorter
    "creak": (HIT, 2.00, -14.0, 0.50),  # wood_creak (counted, peak mid-way)
    "roll": (CONTINUOUS, 2.00, -14.0, 0.00),  # skateboard_roll -12, a small object quieter
    "spin": (CONTINUOUS, 2.50, -14.0, 0.00),  # a spinning coin settling
    "wobble": (CONTINUOUS, 1.50, -14.0, 0.00),
    "rattle": (CONTINUOUS, 1.50, -12.0, 0.00),  # coins_jingle
    "shake": (CONTINUOUS, 2.00, -12.0, 0.00),  # coins_jingle
    "stir": (CONTINUOUS, 3.00, -16.0, 0.00),  # a spoon in a cup, quiet
    "open": (HIT, 1.00, -12.0, 0.00),  # can_opening, chest_open
    "close": (HIT, 1.00, -10.0, 0.00),  # cabinet_close, book_close
    "rustle": (CONTINUOUS, 2.00, -16.0, 0.00),  # plastic_bag_rustle, paper_rustle
    "lock": (HIT, 0.60, -14.0, 0.00),  # a latch or a key turning
}
ACT_CHARACTER = "physical, everyday"  # the caption character of every act event

# Act addresses whose sound a legacy role already makes:
# (action, obj or None, material) -> legacy role. The legacy role is the only
# form labels and the data builder write; the resolver renders an act event at
# one of these addresses (after `OBJECT_MATERIAL` fills a missing material)
# exactly as the legacy role does.
LEGACY_EXACT: dict[tuple[str, str | None, str], str] = {
    ("knock", "door", "wood"): "knock",
    ("creak", None, "wood"): "wood_creak",
    ("creak", "door", "wood"): "door_open_creak",
    ("drop", "coin", "metal"): "coin_drop",
    ("break", "cup", "glass"): "glass_break",
    ("rattle", "coin", "metal"): "coins_jingle",
    ("snap", "branch", "wood"): "branch_snap",
    ("tear", None, "paper"): "paper_tear",
    ("rustle", "bag", "plastic"): "plastic_bag_rustle",
    ("rustle", None, "paper"): "paper_rustle",
}

# -- new named roles (appended to EVENT_ROLES after "act" and "unknown") ---------
# role: (character, apex fraction, default gain dB, default duration s, kind)
# Each one names an engine preset that no legacy role and no act triple can say.
# (`docs/internal/vocab-overlap.tsv` is the audit of all 131 presets.)
NEW_ROLE_STYLE: dict[str, tuple[str, float, float, float, str]] = {
    # liquids
    "bubbles": ("bubbling, liquid", 0.00, -14.0, 3.00, CONTINUOUS),
    "drain": ("gurgling, draining", 0.00, -14.0, 4.00, CONTINUOUS),
    "trickle": ("trickling, gentle", 0.00, -16.0, 4.00, CONTINUOUS),
    "bottle_fill": ("filling, rising", 0.00, -14.0, 3.00, CONTINUOUS),
    # rotary
    "blender": ("whirring, grinding", 0.00, -12.0, 4.00, CONTINUOUS),
    "circular_saw": ("screaming, whining", 0.00, -10.0, 3.00, CONTINUOUS),
    "fan": ("whirring, steady", 0.00, -18.0, 5.00, CONTINUOUS),
    "hair_dryer": ("blowing, whining", 0.00, -14.0, 4.00, CONTINUOUS),
    "motor_hum": ("humming, steady", 0.00, -18.0, 5.00, CONTINUOUS),
    "small_motor": ("buzzing, whirring", 0.00, -16.0, 2.00, CONTINUOUS),
    "electric_toothbrush": ("buzzing, high", 0.00, -16.0, 3.00, CONTINUOUS),
    "engine_rev": ("revving, roaring", 0.50, -8.0, 2.50, HIT),
    # granular
    "hail": ("pelting, icy", 0.00, -12.0, 5.00, CONTINUOUS),
    "sand_pour": ("pouring, grainy", 0.00, -16.0, 3.00, CONTINUOUS),
    "zipper": ("zipping, toothy", 0.00, -14.0, 1.00, HIT),
    "rain_on_roof": ("drumming, pattering", 0.00, -14.0, 5.00, CONTINUOUS),
    # air
    "hiss": ("hissing, steady", 0.00, -16.0, 3.00, CONTINUOUS),
    "steam": ("hissing, steaming", 0.00, -14.0, 3.00, CONTINUOUS),
    "spray": ("spraying, hissing", 0.00, -14.0, 1.20, HIT),
    "wind_howl": ("howling, cold", 0.40, -12.0, 5.00, CONTINUOUS),
    "wind_whistle": ("whistling, thin", 0.40, -16.0, 4.00, CONTINUOUS),
    "trees_rustle": ("rustling, leafy", 0.00, -16.0, 5.00, CONTINUOUS),
    # freeze additions: no engine preset yet, they render silence (resolver table)
    "hand_clap": ("sharp, dry", 0.00, -10.0, 0.30, HIT),
    "finger_snap": ("tight, crisp", 0.00, -14.0, 0.20, HIT),
    "kettle_whistle": ("rising, piercing", 0.60, -14.0, 4.00, CONTINUOUS),
    "electric_buzz": ("steady, harsh", 0.00, -18.0, 3.00, CONTINUOUS),
    "electric_spark": ("sharp, crackling", 0.00, -12.0, 0.50, HIT),
}
NEW_ROLES = tuple(NEW_ROLE_STYLE)
# Named so the planner can say them, but no engine preset and no honest
# stand-in exists yet: they render silence (resolve_table.tsv says so).
SILENT_ROLES = ("hand_clap", "finger_snap", "kettle_whistle", "electric_buzz", "electric_spark")
assert set(SILENT_ROLES) <= set(NEW_ROLES)

# The style rows `orb.grammar.EVENT_STYLE` gets for the two structural roles.
# `act` takes its real style from ACTION_STYLE; this row is the fallback.
# `unknown` renders silence but occupies time: a neutral short default.
ACT_STYLE = (ACT_CHARACTER, 0.00, -12.0, 1.00)
UNKNOWN_STYLE = ("unsupported, silent", 0.00, -12.0, 1.00)

# Every role v11 appends to orb.score.EVENT_ROLES, in order.
V11_ROLES = (ACT_ROLE, UNKNOWN_ROLE) + NEW_ROLES

# hit / continuous for every v11 role (the generator's COUNTABLE / CONTINUOUS
# split; `act` follows its action, see ACTION_STYLE).
V11_ROLE_KIND: dict[str, str] = {UNKNOWN_ROLE: HIT, **{r: s[4] for r, s in NEW_ROLE_STYLE.items()}}

# -- new beds (appended to orb.score.TEXTURES) -----------------------------------
NEW_TEXTURES = (
    "office_hvac", "server_room", "airplane_cabin", "car_interior", "underwater", "spaceship",
    "desert_wind", "blizzard", "cafe", "kitchen", "workshop", "subway", "train_interior",
    "harbor", "storm", "cave", "city_night", "campfire",
)

# -- the event fields, in token order -------------------------------------------
# (field, values, marker token). `orb.model.spec_tokenizer` emits them in this
# order between the role and T, each as "<MARKER> <family>:<value>".
EVENT_FIELDS: tuple[tuple[str, tuple[str, ...], str, str], ...] = (
    ("action", ACTIONS, "ACT", "act"),
    ("obj", OBJECTS, "OBJ", "obj"),
    ("material", MATERIALS, "MAT", "mat"),
    ("on", MATERIALS, "ON", "mat"),
    ("kind", UNKNOWN_KINDS, "KIND", "kind"),
    ("size", LEVELS, "SIZE", "lvl"),
    ("force", LEVELS, "FORCE", "lvl"),
    ("rate", LEVELS, "RATE", "lvl"),
    ("pitch", LEVELS, "PITCH", "lvl"),
    ("tone", LEVELS, "TONE", "lvl"),
)
# MOVE comes after the seed (and after DIST), like DIST: it describes placement.
MOTION_FIELD = ("motion", MOTIONS, "MOVE", "move")
BED_LEVEL_MARKER = "BEDLVL"
SEMANTIC_FIELDS = tuple(f[0] for f in EVENT_FIELDS) + ("motion",)
LEVEL_FIELDS = MODIFIERS  # the five fields whose values are LEVELS

# Token families (value-token prefixes) and their values, in vocabulary order.
FAMILIES: dict[str, tuple[str, ...]] = {
    "act": ACTIONS,
    "obj": OBJECTS,
    "mat": MATERIALS,
    "kind": UNKNOWN_KINDS,
    "lvl": LEVELS,
    "move": MOTIONS,
}
# Marker tokens in vocabulary order (BEDLVL, then the event fields, then MOVE).
MARKERS = (BED_LEVEL_MARKER,) + tuple(f[2] for f in EVENT_FIELDS) + (MOTION_FIELD[2],)


def event_semantic_errors(role: str, fields: dict[str, str | None]) -> list[str]:
    """What is wrong with an event's semantic fields (empty when valid).

    `fields` maps every name in SEMANTIC_FIELDS to a value or None.
    """
    errs: list[str] = []
    values = {f[0]: f[1] for f in EVENT_FIELDS}
    values["motion"] = MOTIONS
    for name, v in fields.items():
        if name not in values:
            errs.append(f"unknown event field {name!r}")
            continue
        if v is not None and v not in values[name]:
            errs.append(f"{name}={v!r} is not one of {', '.join(values[name])}")
    if errs:
        return errs
    if role == ACT_ROLE:
        if fields.get("action") is None:
            errs.append("an act event needs an action")
    else:
        for name in ("action", "obj"):
            if fields.get(name) is not None:
                errs.append(f"{name} is only allowed on an act event (role {role!r})")
    if role == UNKNOWN_ROLE:
        if fields.get("kind") is None:
            errs.append("an unknown event needs a kind")
        extra = [n for n, v in fields.items() if v is not None and n != "kind"]
        if extra:
            errs.append(f"an unknown event takes only a kind, not {', '.join(extra)}")
    elif fields.get("kind") is not None:
        errs.append(f"kind is only allowed on an unknown event (role {role!r})")
    return errs


def bed_level_errors(texture: str, level: str | None, no_bed: str = "none") -> list[str]:
    """What is wrong with a Spec's bed level (empty when valid)."""
    if level is None:
        return []
    if level not in LEVELS:
        return [f"bed_level={level!r} is not one of {', '.join(LEVELS)}"]
    if texture == no_bed:
        return ["bed_level needs a bed (texture is 'none')"]
    return []


# How far a bed level moves the bed from its default (dB). The mixer places the
# bed relative to the foreground, so this is a level against the events.
BED_LEVEL_DB = {"vlow": -12.0, "low": -6.0, "high": 6.0, "vhigh": 12.0}


def bed_level_db(level: str | None) -> float:
    """The bed offset of a Spec's bed_level (0.0 when not said)."""
    return 0.0 if level is None else BED_LEVEL_DB[level]


def act_style(action: str) -> tuple[str, float, float, float]:
    """(character, apex fraction, default gain dB, default duration s) of an act event."""
    kind, dur, gain, apex = ACTION_STYLE[action]
    return (ACT_CHARACTER, apex, gain, dur)


def role_kind(role: str, action: str | None = None) -> str | None:
    """"hit" or "continuous" for a v11 role (an act event by its action); None for a legacy role."""
    if role == ACT_ROLE:
        return ACTION_STYLE[action][0] if action is not None else None
    return V11_ROLE_KIND.get(role)


assert set(ACTION_STYLE) == set(ACTIONS), "ACTION_STYLE needs one row per action"
assert len(set(V11_ROLES)) == len(V11_ROLES)
assert set(OBJECT_MATERIAL) == set(OBJECTS), "OBJECT_MATERIAL needs one row per object"
assert set(OBJECT_MATERIAL.values()) <= set(MATERIALS)
assert all(a in ACTIONS and (o is None or o in OBJECTS) and m in MATERIALS for a, o, m in LEGACY_EXACT)
for _fam, _vals in FAMILIES.items():
    assert len(set(_vals)) == len(_vals), f"duplicate value in {_fam}"
