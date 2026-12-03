"""Natural-prompt tranche 2: intents with the v11 fields, for hand-written texts (Part 2).

Tranche 1 (`orb.natural_prompts`) covers the 120 legacy roles and 13 legacy beds.
Tranche 2 adds what v11 can say: `act` events (action, object, material, surface),
the 27 new roles, the 18 new beds, the level fields (size, force, rate, pitch,
tone), motion, unknown sounds and the bed level. The writer sees plain
descriptions only (never a vocabulary token); the label is the intent's, laid
out by `freetext.label(text, intent, freetext.V11)`.

Loudness (coordinator, 2026-11-27): distance and place never set a level. Size,
force and distance are separate fields; a level comes only from level words. So
tranche 2 has no "distant" / "close" levels at all, and every writer row bans
distance words.

Everything here is new: tranche 1 (`natural_prompts`) is untouched and stays
reproducible.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field, replace

import numpy as np

from . import freetext as ft
from . import lexicon_v11 as lx
from . import natural_prompts as nat
from .freetext import COUNTABLE, Intent, Item
from .grammar import NO_BED
from .phrase_stems import may_say, roles_named
from .score import LEGACY_TEXTURES
from .semantics import (ACT_ROLE, ACTIONS, LEVELS, NEW_ROLES, NEW_TEXTURES, OBJECT_MATERIAL, OBJECTS,
                        event_semantic_errors, role_kind)
from . import spacewords as sw
from .spacewords import V2_RULES
from .spacewords import read_space as _read_space


def read_space(text: str):
    """The place reader of the tranche-2 checks: the prompt path's rules (V2_RULES)."""
    return _read_space(text, rules=V2_RULES)
from .unknowns import find_unknowns, kind_of

V11 = ft.V11
MAX_EVENTS = V11.max_events  # 16

# -- what the writer is told -------------------------------------------------------

ROLE_GLOSS_NEW: dict[str, str] = {
    "bubbles": "bubbles rising and popping in a liquid",
    "drain": "water gurgling down a drain",
    "trickle": "a thin trickle of water",
    "bottle_fill": "a bottle being filled with water",
    "blender": "a kitchen blender running",
    "circular_saw": "a circular saw cutting",
    "fan": "an electric fan running",
    "hair_dryer": "a hair dryer blowing",
    "motor_hum": "the steady hum of an electric motor",
    "small_motor": "a small electric motor whirring",
    "electric_toothbrush": "an electric toothbrush buzzing",
    "engine_rev": "a car engine revving up and back down",
    "hail": "hailstones pelting down",
    "sand_pour": "sand being poured out",
    "zipper": "a zip being done up or undone",
    "rain_on_roof": "rain drumming on a roof",
    "hiss": "a steady hiss of escaping air or gas",
    "steam": "steam hissing out",
    "spray": "a spray can or spray bottle being sprayed",
    "wind_howl": "wind howling",
    "wind_whistle": "wind whistling through a gap",
    "trees_rustle": "the leaves of trees rustling in the wind",
    "hand_clap": "a single clap of the hands",
    "finger_snap": "a snap of the fingers",
    "kettle_whistle": "a kettle whistling as it comes to the boil",
    "electric_buzz": "an electrical buzz, like a transformer or a neon sign",
    "electric_spark": "an electric spark",
}
assert set(ROLE_GLOSS_NEW) == set(NEW_ROLES), sorted(set(NEW_ROLES) ^ set(ROLE_GLOSS_NEW))
ROLE_GLOSS: dict[str, str] = {**nat.ROLE_GLOSS, **ROLE_GLOSS_NEW}
# 17.66: a code role's training target is the role only when its own sound word is said, so each
# code role's gloss says it (tranche 1's "knuckles rapping on a door" and "a cupboard door bumping
# shut" do not: the second names obj door, 17.66's own example). Tranche 1's glosses stay as written.
ROLE_GLOSS.update({"knock": "someone knocking on a door", "cabinet_close": "a kitchen cabinet closing",
                   "door_slam": "a door slamming shut"})

BED_GLOSS_NEW: dict[str, str] = {
    "office_hvac": "the air-conditioning hum of an office",
    "server_room": "the constant fan roar of a server room",
    "airplane_cabin": "the cabin drone of an airplane in flight",
    "car_interior": "the road rumble inside a moving car",
    "underwater": "the muffled sound of being underwater",
    "spaceship": "the engine hum inside a spaceship",
    "desert_wind": "dry wind blowing across a desert",
    "blizzard": "a howling blizzard",
    "cafe": "the general hubbub of a busy cafe",
    "kitchen": "the background of a home kitchen",
    "workshop": "the background of a busy workshop",
    "subway": "the echoing background of a subway station",
    "train_interior": "the rumble inside a moving train carriage",
    "harbor": "a harbour with water lapping against boats",
    "storm": "a thunderstorm with heavy rain",
    "cave": "the hollow, dripping quiet of a cave",
    "city_night": "a city at night with light, quiet traffic",
    "campfire": "a campfire burning outdoors",
}
assert set(BED_GLOSS_NEW) == set(NEW_TEXTURES)
BED_GLOSS: dict[str, str] = {**nat.BED_GLOSS, **BED_GLOSS_NEW}
TEXTURES = tuple(LEGACY_TEXTURES) + tuple(NEW_TEXTURES)
_BED_SAME_ROLES = {"fire": {"fire_crackle"}, "campfire": {"fire_crackle"}, "storm": {"thunder"},
                   "blizzard": {"wind_howl"}, "desert_wind": set(), "harbor": set()}

# The sounds that go with each new bed (the legacy beds use `freetext._AFFINITY`).
NEW_BED_AFFINITY: dict[str, list[str]] = {
    "office_hvac": ["keyboard_typing", "mouse_click", "phone_ring", "phone_vibrate", "chair_scrape", "paper_rustle",
                    "cup_set_down", "footsteps", "fan", "light_switch"],
    "server_room": ["fan", "motor_hum", "electric_buzz", "keyboard_typing", "mouse_click", "footsteps", "sliding_door"],
    "airplane_cabin": ["zipper", "paper_rustle", "keyboard_typing", "plastic_bag_rustle", "can_opening", "click"],
    "car_interior": ["car_horn", "zipper", "plastic_bag_rustle", "phone_vibrate", "can_opening", "click"],
    "underwater": ["bubbles", "heartbeat", "splash"],
    "spaceship": ["electric_buzz", "electric_spark", "hiss", "steam", "sliding_door", "glitch", "ui_pop", "motor_hum"],
    "desert_wind": ["wind_whistle", "sand_pour", "footsteps", "hooves", "rock_fall"],
    "blizzard": ["wind_whistle", "footsteps_snow", "door_slam", "hail"],
    "cafe": ["cup_set_down", "cutlery_clink", "blender", "steam", "pouring_water", "paper_rustle", "coin_drop"],
    "kitchen": ["frying_sizzle", "chopping", "boiling_water", "kettle_whistle", "blender", "microwave_beep",
                "cutlery_clink", "tap_running", "cup_set_down"],
    "workshop": ["drill", "hammer_nail", "hand_saw", "circular_saw", "small_motor", "metal_clang", "hiss"],
    "subway": ["footsteps", "train", "sliding_door", "electric_buzz"],
    "train_interior": ["footsteps", "sliding_door", "zipper", "paper_rustle", "can_opening", "phone_ring"],
    "harbor": ["bell", "engine", "splash", "footsteps_wood", "wood_creak", "whistle_blow"],
    "storm": ["wind_gust", "door_slam", "rain_on_window", "hail", "wind_howl"],
    "cave": ["water_drop", "footsteps", "rock_fall", "trickle"],
    "city_night": ["car_pass", "siren", "car_horn", "footsteps", "engine_rev", "traffic_light_beep"],
    "campfire": ["crickets", "owl", "branch_snap", "zipper", "footsteps_leaves", "frog"],
}

# -- act: what can be done to what -------------------------------------------------

ACTION_OBJECTS: dict[str, list[str]] = {
    "hit": ["pan", "pot", "lid", "tray", "bucket", "barrel", "bin", "pipe", "bar", "sheet", "plank", "log", "table",
            "crate", "box", "gate", "rock", "branch", "tile", "chain"],
    "tap": ["bottle", "cup", "plate", "bowl", "jar", "vase", "pan", "lid", "tray", "can", "table", "pane", "pencil",
            "pipe", "bar", "tile", "bin", "box", "lightbulb"],
    "knock": ["table", "cabinet", "crate", "box", "barrel", "gate", "pane", "pipe", "bin", "drawer", "bucket", "door"],
    "drop": ["bottle", "cup", "plate", "bowl", "jar", "pan", "pot", "lid", "tray", "can", "bucket", "keys", "chain",
             "cutlery", "dice", "marble", "ball", "pebble", "rock", "block", "stick", "branch", "plank", "log", "box",
             "crate", "book", "pencil", "bag", "pills", "sheet", "wheel", "cube", "tile", "bar", "pipe", "card"],
    "bounce": ["marble", "pebble", "dice", "can", "block", "cube", "lid", "wheel"],
    "place": ["bottle", "plate", "bowl", "jar", "vase", "pan", "pot", "lid", "tray", "can", "bucket", "box", "crate",
              "book", "keys", "block", "rock"],
    "clink": ["bottle", "cup", "plate", "bowl", "jar", "lid", "can", "coin", "keys", "cube"],
    "break": ["bottle", "cup", "plate", "bowl", "jar", "vase", "pane", "tile", "lightbulb", "plank", "block", "stick",
              "pencil", "crate"],
    "crack": ["plate", "bowl", "pane", "tile", "jar", "vase", "plank", "log", "stick", "cube", "lightbulb"],
    "snap": ["stick", "pencil", "plank", "card"],
    "crush": ["can", "box", "bag", "cube", "card"],
    "crumple": ["bag", "card"],
    "tear": ["bag", "book", "card", "box"],
    "scrape": ["pan", "pot", "plate", "bowl", "tray", "crate", "table", "plank", "branch", "bar", "pipe", "lid", "bucket",
               "box", "gate", "sheet", "rock"],
    "scratch": ["table", "pane", "pan", "plank", "door", "card", "box", "tile", "sheet", "bar"],
    "drag": ["crate", "box", "table", "chain", "barrel", "bin", "branch", "plank", "log", "bucket", "sheet", "bag",
             "rock"],
    "slide": ["drawer", "box", "crate", "plate", "cup", "book", "card", "tray", "bottle", "coin", "block", "lid"],
    "rub": ["pane", "table", "plate", "pan", "bowl", "bottle"],
    "squeak": ["door", "gate", "drawer", "chair", "table", "wheel", "cabinet", "pane", "ball", "lid"],
    "creak": ["gate", "chair", "table", "drawer", "cabinet", "plank", "crate", "barrel", "box", "door"],
    "roll": ["marble", "ball", "dice", "pebble", "rock", "barrel", "can", "bottle", "wheel", "pencil", "log", "coin",
             "pipe"],
    "spin": ["coin", "wheel", "dice", "lid", "bottle", "plate", "bowl", "marble"],
    "wobble": ["coin", "plate", "bowl", "lid", "bottle", "table", "chair", "vase", "cup", "pan"],
    "rattle": ["keys", "chain", "dice", "pills", "can", "box", "jar", "lid", "cutlery", "pebble", "marble", "bucket",
               "gate", "pane", "cube"],
    "shake": ["dice", "pills", "can", "box", "jar", "bottle", "keys", "bag", "sheet", "bucket"],
    "stir": ["cup", "pot", "pan", "bowl", "jar", "bucket"],
    "open": ["drawer", "cabinet", "gate", "box", "crate", "jar", "bag", "barrel", "bin", "pane"],
    "close": ["door", "drawer", "gate", "box", "crate", "jar", "bin", "pane", "lid"],
    "rustle": ["bag", "book", "card"],
    "lock": ["door", "gate", "drawer", "cabinet", "box", "crate"],
}
assert set(ACTION_OBJECTS) == set(ACTIONS)
assert {o for os in ACTION_OBJECTS.values() for o in os} == set(OBJECTS)

# The legacy role an (action, object) is too close to, whatever the material: left to that role.
NEAR_LEGACY = {("bounce", "ball"), ("clink", "cutlery"), ("place", "cup"), ("close", "cabinet"),
               ("close", "book"), ("open", "door"), ("open", "bottle"), ("open", "can"), ("slide", "door"),
               ("scrape", "chair"), ("drag", "chair"), ("crack", "branch"), ("break", "branch"),
               ("shake", "coin")}
# Pairs whose default material is a legacy role but another material is not ("a metal door being knocked on").
ALT_ONLY = {("knock", "door"), ("creak", "door")}

ALT_MATERIALS: dict[str, tuple[str, ...]] = {
    "bottle": ("glass", "plastic", "metal"), "cup": ("ceramic", "glass", "plastic", "metal"),
    "plate": ("ceramic", "plastic", "metal", "glass"), "bowl": ("ceramic", "glass", "metal", "wood", "plastic"),
    "jar": ("glass", "plastic", "ceramic"), "vase": ("ceramic", "glass"), "pan": ("metal",), "pot": ("metal", "ceramic"),
    "lid": ("metal", "glass", "plastic"), "tray": ("metal", "plastic", "wood"), "can": ("metal",),
    "bucket": ("metal", "plastic", "wood"), "barrel": ("wood", "metal", "plastic"), "bin": ("metal", "plastic"),
    "coin": ("metal",), "keys": ("metal",), "chain": ("metal",), "cutlery": ("metal", "plastic", "wood"),
    "dice": ("plastic", "wood"), "marble": ("glass",), "ball": ("rubber", "plastic", "leather"), "pebble": ("stone",),
    "rock": ("stone",), "block": ("wood", "plastic", "stone"), "stick": ("wood", "plastic", "metal"),
    "branch": ("wood",), "plank": ("wood",), "log": ("wood",), "box": ("cardboard", "wood", "metal", "plastic"),
    "crate": ("wood", "plastic", "metal"), "door": ("wood", "metal", "glass"), "gate": ("metal", "wood"),
    "drawer": ("wood", "metal", "plastic"), "cabinet": ("wood", "metal"), "table": ("wood", "metal", "glass", "plastic", "stone"),
    "chair": ("wood", "metal", "plastic"), "tile": ("ceramic", "stone"), "pane": ("glass",), "sheet": ("metal",),
    "bar": ("metal", "wood"), "pipe": ("metal", "plastic"), "wheel": ("plastic", "rubber", "wood", "metal"),
    "pills": ("plastic",), "book": ("paper",), "pencil": ("wood",), "bag": ("plastic", "paper", "fabric", "leather"),
    "lightbulb": ("glass",), "cube": ("ice",), "card": ("paper", "plastic"),
}
assert set(ALT_MATERIALS) == set(OBJECTS) and all(OBJECT_MATERIAL[o] == ms[0] for o, ms in ALT_MATERIALS.items())

ACTION_MATERIALS: dict[str, set[str]] = {
    "break": {"glass", "ceramic", "wood", "plastic", "stone", "ice", "paper", "cardboard"},
    "crack": {"glass", "ceramic", "wood", "plastic", "stone", "ice"},
    "snap": {"wood", "plastic"},
    "tear": {"paper", "cardboard", "fabric", "plastic", "foil", "leather"},
    "crush": {"metal", "cardboard", "plastic", "paper", "ice"},
    "crumple": {"paper", "plastic", "foil", "cardboard"},
    "clink": {"glass", "ceramic", "metal", "ice"},
    "rustle": {"paper", "plastic", "fabric", "foil", "leather"},
    "creak": {"wood", "metal", "leather", "plastic"},
    "squeak": {"rubber", "metal", "wood", "plastic", "glass", "leather"},
}
# Things named by their material alone (act + MAT, no object).
MATERIAL_ONLY: dict[str, tuple[str, ...]] = {
    # 17.67: paper said as the thing names obj sheet (D10), so it has no material-only form
    "crumple": ("foil", "plastic"), "tear": ("fabric", "cardboard", "foil", "plastic"),
    "rustle": ("fabric", "foil"), "rub": ("fabric", "leather"),
}
# 17.67: "a sheet of X" names obj sheet, so a material-only thing is never said as a sheet
MATERIAL_THING = {"foil": "a piece of foil", "fabric": "a piece of cloth",
                  "cardboard": "a piece of cardboard", "plastic": "a plastic wrapper", "leather": "a leather strap"}
# Loose things: act + MAT from `lexicon_v11.LOOSE_NOUNS`, no object.
LOOSE_ACTIONS = {"drop": ("screw", "nail", "paperclip", "thumbtack", "brick", "ice chunk", "plastic toy"),
                 "rattle": ("screw", "nail", "paperclip", "thumbtack"),
                 "shake": ("screw", "nail", "paperclip", "thumbtack"), "bounce": ("plastic toy",)}
_LOOSE = {lx.forms(k)[0]: (k, m) for k, m in lx.LOOSE_NOUNS.items()}

# Objects whose default material is never said as an adjective ("a stone rock").
NO_ADJ = {"rock", "pebble", "coin", "keys", "chain", "pane", "lightbulb", "log", "branch", "plank", "book", "pills",
          "marble", "pan", "sheet", "can", "cube", "pencil"}
MAT_ADJ = {m: ("cloth" if m == "fabric" else ws[0]) for m, ws in lx.MATERIAL_WORDS.items()}


def _material_ok(action: str, mat: str) -> bool:
    allowed = ACTION_MATERIALS.get(action)
    return allowed is None or mat in allowed


def _triples() -> list[tuple[str, str | None, str]]:
    """Every (action, object or None, effective material) tranche 2 may ask for."""
    out = []
    for a, objs in ACTION_OBJECTS.items():
        for o in objs:
            if (a, o) in NEAR_LEGACY:
                continue
            for m in ALT_MATERIALS[o]:
                if (a, o) in ALT_ONLY and m == OBJECT_MATERIAL[o]:
                    continue
                if not _material_ok(a, m):
                    continue
                if lx.canonical(ACT_ROLE, a, o, m)[0] != ACT_ROLE:
                    continue
                out.append((a, o, m))
    for a, ms in MATERIAL_ONLY.items():
        for m in ms:
            if lx.canonical(ACT_ROLE, a, None, m)[0] == ACT_ROLE:
                out.append((a, None, m))
    for a, nouns in LOOSE_ACTIONS.items():
        for n in nouns:
            m = _LOOSE[n][1]
            if lx.canonical(ACT_ROLE, a, None, m)[0] == ACT_ROLE:
                out.append((a, None, m))
    return sorted(set(out), key=lambda t: (t[0], t[1] or "", t[2]))


TRIPLES = _triples()
PAIRS = sorted({(a, m) for a, _, m in TRIPLES})
assert {a for a, _, _ in TRIPLES} == set(ACTIONS)
assert {o for _, o, _ in TRIPLES if o} == set(OBJECTS)

# Surfaces: the phrases that read as no place.
SAFE_SURFACES: dict[str, list[str]] = {
    m: [p for p in ps if not read_space("something on " + p)[1]] for m, ps in lx.SURFACES.items()}
_HARD = ["wood", "metal", "glass", "ceramic", "stone", "plastic", "concrete", "ice"]
SURFACE_POOL: dict[str, list[str]] = {
    "drop": _HARD + ["brick", "carpet", "grass", "sand", "gravel", "dirt", "mud", "snow", "leaves", "water", "rubber"],
    "bounce": _HARD + ["brick", "carpet", "grass", "gravel", "rubber"],
    "place": _HARD + ["fabric", "leather", "paper", "carpet", "rubber"],
    "roll": _HARD + ["carpet", "gravel", "brick", "sand", "grass"],
    "spin": _HARD, "wobble": _HARD,
    "slide": ["wood", "metal", "glass", "ceramic", "stone", "concrete", "ice", "gravel", "brick", "carpet"],
    "drag": ["wood", "metal", "glass", "ceramic", "stone", "concrete", "ice", "gravel", "brick", "carpet"],
    "scrape": ["wood", "metal", "glass", "ceramic", "stone", "concrete", "ice", "gravel", "brick", "carpet"],
}
SURFACE_PREP = {"drop": "onto", "bounce": "on", "place": "on", "roll": "across", "spin": "on", "wobble": "on",
                "slide": "across", "drag": "across", "scrape": "along"}
FOOTSTEP_SURFACES = ["concrete", "carpet", "grass", "sand", "mud", "stone", "ceramic", "ice", "dirt", "brick"]
ROOF = {"metal": "a tin roof", "wood": "a wooden roof", "ceramic": "a tiled roof", "plastic": "a plastic roof",
        "fabric": "a tent"}
SURFACE_P = 0.45

ACT_GLOSS: dict[str, str] = {
    "hit": "someone striking {thing}", "tap": "{thing} being tapped", "knock": "knocking on {thing}",
    "drop": "{thing} dropped", "bounce": "{thing} bouncing", "place": "{thing} being set down",
    "clink": "{thing} clinking", "break": "{thing} breaking", "crack": "{thing} cracking",
    "snap": "{thing} snapping in two", "crush": "{thing} being crushed", "crumple": "{thing} being crumpled up",
    "tear": "{thing} being torn", "scrape": "{thing} being scraped", "scratch": "{thing} being scratched",
    "drag": "{thing} being dragged", "slide": "{thing} sliding", "rub": "{thing} being rubbed",
    "squeak": "{thing} squeaking", "creak": "{thing} creaking", "roll": "{thing} rolling",
    "spin": "{thing} spinning", "wobble": "{thing} wobbling", "rattle": "{thing} rattling",
    "shake": "{thing} being shaken", "stir": "{thing} being stirred", "open": "{thing} being opened",
    "close": "{thing} being closed", "rustle": "{thing} rustling", "lock": "{thing} being locked",
}
assert set(ACT_GLOSS) == set(ACTIONS)

# Named roles that take a material other than their own (the role stays, MAT is written).
NAMED_MATERIAL_GLOSS: dict[tuple[str, str], str] = {
    ("door_slam", "metal"): "a metal door slamming shut", ("door_slam", "glass"): "a glass door slamming shut",
    ("chair_scrape", "metal"): "a metal chair scraping on the floor",
    ("chair_scrape", "plastic"): "a plastic chair scraping on the floor",
    ("cabinet_close", "metal"): "a metal cabinet being shut",
    ("cup_set_down", "glass"): "a glass cup being set down", ("cup_set_down", "metal"): "a metal mug being set down",
    ("sliding_door", "glass"): "a glass sliding door", ("sliding_door", "metal"): "a metal sliding door",
}
NAMED_MATERIAL_P = 0.25

# -- the level fields, motion, bed level ------------------------------------------

MOD_KEYS = {"size": "size", "force": "how_hard", "rate": "speed", "pitch": "pitch", "tone": "tone"}
MOD_GLOSS = {
    "size": {"vlow": "tiny", "low": "small", "high": "big", "vhigh": "huge"},
    "force": {"vlow": "very gently", "low": "gently", "high": "hard", "vhigh": "violently"},
    "rate": {"vlow": "very slow", "low": "slow", "high": "fast", "vhigh": "very fast"},
    "pitch": {"vlow": "very deep", "low": "deep", "high": "high-pitched", "vhigh": "very high-pitched"},
    "tone": {"vlow": "very muffled", "low": "muffled", "high": "crisp", "vhigh": "very harsh"},
}
LEVEL_GLOSS = {k: v for k, v in nat.LEVEL_GLOSS.items() if k in ft.INTENSITY_LEVELS}
INTENSITY = ("very_soft", "soft", "loud", "very_loud")
MOTION_GLOSS = {"approach": "coming closer", "recede": "moving away", "pass_lr": "passing from left to right",
                "pass_rl": "passing from right to left", "fade_in": "fading in", "fade_out": "fading out"}
APPROACHERS = {"engine", "train", "helicopter", "airplane", "siren", "footsteps", "footsteps_gravel",
               "footsteps_leaves", "footsteps_metal", "footsteps_snow", "footsteps_water", "footsteps_wood", "hooves",
               "small_motor", "lawn_mower", "insects_buzz"}
BED_LEVEL_GLOSS = {"vlow": "barely audible", "low": "gentle, faint", "high": "strong, loud",
                   "vhigh": "very strong, overwhelming"}

# -- generator v3 (the next tranche only) ---------------------------------------------
# GEN 2 is the tranche-2 sampler and writer row exactly as dumped (same seed, same rows);
# GEN 3 carries the generator fixes found in the tranche-2 audit. A row is GEN 3 only when
# its words say {"gen": 3}; nothing below changes a GEN 2 row.
GEN_LEGACY = 2
GEN_NEXT = 3
# Glosses that misled writers (said twice, a force, tone or size the row does not give, another role).
ROLE_GLOSS_G3: dict[str, str] = {
    "hand_clap": "a clap of the hands",           # "a single clap" asked twice read as one
    "click": "a button click",                    # "crisp" is a tone the row did not give
    "ui_pop": "a bubbly pop from an app button",  # "little" is a size the row did not give
    "paper_tear": "paper being torn",             # "a sheet of" names obj sheet (17.67)
    "engine": "a car engine running",             # "revving" names engine_rev
}
BED_GLOSS_G3: dict[str, str] = {
    "sci_fi": "the electronic hum of science-fiction machinery",  # "spaceship" is its own bed
    "city_night": "a city at night",              # "light, quiet" clashed with a bed level
}
assert set(ROLE_GLOSS_G3) <= set(ROLE_GLOSS) and set(BED_GLOSS_G3) <= set(BED_GLOSS)
ROOF_G3 = {**ROOF, "fabric": "stretched canvas"}  # "a tent" read as a place
# bed levels said of the background only: no force word ("gentle"), no loudness word ("loud")
BED_LEVEL_GLOSS_G3 = {"vlow": "barely audible", "low": "faint", "high": "strong", "vhigh": "overwhelming"}
# a style that cannot hold many sounds is drawn only up to this many
STYLE_MAX_SOUNDS_G3 = {"terse": 3}
# size words a sound's own gloss may say although the row has no size field
_SIZE_WORDS = re.compile(r"\b(?:tiny|small|little|big|huge|large)\b")


def row_gen(intent: Intent) -> int:
    return int((intent.words or {}).get("gen", GEN_LEGACY))

# -- unknown sounds ------------------------------------------------------------------

_UNKNOWN_SKIP = {"a rooster", "a parrot", "a duck quacking", "a horse neighing", "a photocopier"}


def _unknown_pool() -> list[dict]:
    out = []
    for kind, texts in lx.UNKNOWN_SOUNDS.items():
        for x in texts:
            if x in _UNKNOWN_SKIP or roles_named(x):
                continue
            notes = find_unknowns(x)[1]
            if notes and any(n.closest for n in notes):
                continue
            out.append({"text": x, "label": notes[0].label if notes else x, "kind": kind})
    return out


UNKNOWN_POOL = _unknown_pool()

# -- classes, shares ---------------------------------------------------------------

CLASS_SHARES = {"act": 0.24, "new_role": 0.16, "new_bed": 0.10, "modifiers": 0.10, "motion": 0.07, "unknown": 0.07,
                "long": 0.08, "bed_level": 0.06, "count": 0.05, "mixed": 0.07}
assert abs(sum(CLASS_SHARES.values()) - 1.0) < 1e-9
V11_VAGUE_SAY = {2: ["a couple of", "a pair of"], 3: ["a few"], 4: ["several", "a series of"],
                 6: ["lots of", "many", "a burst of", "a flurry of", "a volley of"]}
VAGUE_V11 = {**ft.VAGUE_COUNTS, "a series of": 4, "a volley of": 6}
COUNT_FORMS = ("digits", "word", "times", "repeat_word", "x_n", "one_after_another")
BED_MODES = nat.BED_MODES
SPACE_P = 0.10
TIMING_P = 0.10
BED_LEVEL_P = 0.08
MIN_USES = {"role": 60, "bed": 60, "action": 60, "object": 60, "pair": 10}


def class_plan(n: int, rng: np.random.Generator) -> list[str]:
    out: list[str] = []
    for c, s in CLASS_SHARES.items():
        if c != "act":
            out += [c] * int(round(n * s))
    out += ["act"] * (n - len(out))
    rng.shuffle(out)
    return out


def _items(intent: Intent) -> list[Item]:
    return [it for st in intent.steps for it in st]


def eff_material(it: Item) -> str | None:
    return lx.object_material(it.obj, it.material)


@dataclass
class BalanceV11:
    """Running use of every role, said bed, action, object and (action, material) pair."""

    roles: Counter = field(default_factory=lambda: Counter({r: 0 for r in ROLE_GLOSS} | {ACT_ROLE: 0}))
    beds: Counter = field(default_factory=lambda: Counter({t: 0 for t in TEXTURES}))
    actions: Counter = field(default_factory=lambda: Counter({a: 0 for a in ACTIONS}))
    objects: Counter = field(default_factory=lambda: Counter({o: 0 for o in OBJECTS}))
    pairs: Counter = field(default_factory=lambda: Counter({p: 0 for p in PAIRS}))

    least = staticmethod(nat.Balance.least)

    def add(self, intent: Intent) -> None:
        for it in _items(intent):
            self.roles[it.role] += 1
            if it.role == ACT_ROLE:
                self.actions[it.action] += 1
                if it.obj:
                    self.objects[it.obj] += 1
                self.pairs[(it.action, eff_material(it))] += 1
        if intent.words.get("bed_mode") == "said":
            self.beds[intent.texture] += 1

    def short(self) -> dict[str, list]:
        """What is still under its minimum."""
        return {"role": [r for r in NEW_ROLES if self.roles[r] < MIN_USES["role"]],
                "bed": [t for t in NEW_TEXTURES if self.beds[t] < MIN_USES["bed"]],
                "action": [a for a in ACTIONS if self.actions[a] < MIN_USES["action"]],
                "object": [o for o in OBJECTS if self.objects[o] < MIN_USES["object"]],
                "pair": [p for p in PAIRS if self.pairs[p] < MIN_USES["pair"]]}


def _pick(rng, xs):
    xs = list(xs)
    return xs[int(rng.integers(len(xs)))]


def _need(bal: BalanceV11, t: tuple[str, str | None, str]) -> float:
    a, o, m = t
    v = [bal.pairs[(a, m)] / MIN_USES["pair"], bal.actions[a] / MIN_USES["action"]]
    if o:
        v.append(bal.objects[o] / MIN_USES["object"])
    return min(v)


def act_item(rng, bal: BalanceV11) -> Item:
    """One act item: the triple used least (most of the time), its material said or not."""
    if rng.random() < 0.7:
        m = min(_need(bal, t) for t in TRIPLES)
        cands = [t for t in TRIPLES if _need(bal, t) == m]
        a, o, mat = _pick(rng, cands)
    else:
        a, o, mat = _pick(rng, TRIPLES)
    it = Item(ACT_ROLE, action=a, obj=o)
    if o is None:
        it.material = mat
    elif mat != OBJECT_MATERIAL[o] or (o not in NO_ADJ and rng.random() < 0.5):
        it.material = mat
    # the material named in the thing's own noun ("a tin can", "an ice cube") is always said
    if o is not None and it.material is None and any(
            re.search(rf"\b{w}\b", lx.forms(_noun_form(o))[0]) for w in lx.MATERIAL_WORDS[mat]):
        it.material = mat
    if a in SURFACE_POOL and rng.random() < SURFACE_P:
        pool = [s for s in SURFACE_POOL[a] if SAFE_SURFACES.get(s)]
        it.on = str(_pick(rng, pool))
    return it


def _noun_form(o: str) -> str:
    """The one noun the gloss uses for an object (stable per object, so writers vary it themselves)."""
    for e in lx.OBJECT_NOUNS[o]:
        s = lx.forms(e)[0]
        if not s.startswith("pair of"):
            return e
    return lx.OBJECT_NOUNS[o][0]


def _article(np_: str) -> str:
    if np_ in ("dice",) or np_.endswith("s") and np_ in ("pills",):
        return "the " + np_
    return ("an " if np_[0] in "aeiou" else "a ") + np_


def thing_phrase(it: Item) -> str:
    if it.obj is None:
        loose = [n for n, (_, m) in _LOOSE.items() if m == it.material and it.action in LOOSE_ACTIONS
                 and n in LOOSE_ACTIONS[it.action]]
        if it.material in MATERIAL_THING and (it.action in MATERIAL_ONLY and it.material in MATERIAL_ONLY[it.action]):
            return MATERIAL_THING[it.material]
        return _article(loose[0]) if loose else MATERIAL_THING.get(it.material, "something")
    noun = lx.forms(_noun_form(it.obj))[0]
    has_mat = any(re.search(rf"\b{w}\b", noun) for ws in lx.MATERIAL_WORDS.values() for w in ws)
    if it.material and not has_mat:
        return _article(f"{MAT_ADJ[it.material]} {noun}")
    return _article(noun)


def act_gloss(it: Item) -> str:
    g = ACT_GLOSS[it.action].format(thing=thing_phrase(it))
    if it.on:
        g += f" {SURFACE_PREP[it.action]} {SAFE_SURFACES[it.on][0]}"
    return g


def gloss(it: Item, gen: int = GEN_LEGACY) -> str:
    if it.role == ACT_ROLE:
        return act_gloss(it)
    if it.material and (it.role, it.material) in NAMED_MATERIAL_GLOSS:
        return NAMED_MATERIAL_GLOSS[(it.role, it.material)]
    g3 = gen >= GEN_NEXT
    g = ROLE_GLOSS_G3.get(it.role, ROLE_GLOSS[it.role]) if g3 else ROLE_GLOSS[it.role]
    if it.on and it.role == "rain_on_roof":
        return f"rain drumming on {(ROOF_G3 if g3 else ROOF)[it.on]}"
    if it.on and g3 and it.role == "footsteps":
        # one surface only: the gloss's own "on a hard floor" goes
        return f"a person's footsteps on {SAFE_SURFACES[it.on][0]}"
    if it.on:
        return f"{g} on {SAFE_SURFACES[it.on][0]}"
    return g


def bed_gloss(texture: str, gen: int = GEN_LEGACY) -> str:
    return BED_GLOSS_G3.get(texture, BED_GLOSS[texture]) if gen >= GEN_NEXT else BED_GLOSS[texture]


# -- sampling ----------------------------------------------------------------------


def countable(it: Item) -> bool:
    """Has a count the writer is given (legacy COUNTABLE, or a v11 hit role)."""
    if it.role == ACT_ROLE or it.role in NEW_ROLES:
        return role_kind(it.role, it.action) == "hit"
    return it.role in COUNTABLE or it.role in ft.STAY_HIT  # 17.64


def is_cont(it: Item) -> bool:
    return ft._is_cont(it, V11)


def _named_item(rng, role: str) -> Item:
    it = Item(role)
    mats = [m for (r, m) in NAMED_MATERIAL_GLOSS if r == role]
    if mats and rng.random() < NAMED_MATERIAL_P:
        it.material = str(_pick(rng, mats))
    if role in ("footsteps",) and rng.random() < 0.4:
        it.on = str(_pick(rng, [s for s in FOOTSTEP_SURFACES if SAFE_SURFACES.get(s)]))
    if role == "rain_on_roof" and rng.random() < 0.75:
        it.on = str(_pick(rng, ROOF))
    return it


def _extra(rng, bal: BalanceV11, texture: str, said: bool, taken: set[str], same: set[str]) -> Item:
    r = rng.random()
    if r < 0.35:
        return act_item(rng, bal)
    if r < 0.65:
        pool = [x for x in NEW_ROLES if x not in taken and x not in same]
        role = bal.least(rng, pool, bal.roles) if rng.random() < 0.5 else _pick(rng, pool)
        return _named_item(rng, role)
    aff = (NEW_BED_AFFINITY.get(texture) or ft._AFFINITY.get(texture, [])) if said or texture == NO_BED else []
    src = aff if aff and rng.random() < 0.6 else list(nat.ROLE_GLOSS)
    cand = [x for x in src if x not in taken and x not in same] or [x for x in nat.ROLE_GLOSS if x not in taken
                                                                     and x not in same]
    return _named_item(rng, str(_pick(rng, cand)))


def _set_modifier(rng, it: Item) -> bool:
    """One level field the item can take; False when none fits."""
    opts = []
    if it.role == ACT_ROLE:
        opts.append("size")
    if not is_cont(it) and it.level is None and not (it.role == ACT_ROLE and it.action == "close" and it.obj == "door"):
        opts.append("force")
    if (is_cont(it) or (countable(it) and it.count > 1)) and it.length is None:
        opts.append("rate")
    opts += ["pitch", "tone"]
    f = str(_pick(rng, opts))
    setattr(it, f, str(_pick(rng, LEVELS)))
    return True


def _set_motion(rng, it: Item) -> bool:
    if it.role in lx.OWN_MOTION:
        it.motion = str(_pick(rng, ["pass_lr", "pass_rl"]))
    elif it.role in APPROACHERS:
        it.motion = str(_pick(rng, ["approach", "recede"]))
    elif is_cont(it):
        it.motion = str(_pick(rng, ["fade_in", "fade_out"]))
    else:
        return False
    it.side = None
    return True


def sample_v11(rng: np.random.Generator, cls: str, bal: BalanceV11, tries: int = 25,
               gen: int = GEN_LEGACY) -> Intent:
    """One valid tranche-2 intent of class `cls` (retried until it labels and its order holds).

    `gen` GEN_LEGACY (the default) is the tranche-2 sampler unchanged; GEN_NEXT draws the
    next tranche with the generator fixes, and also retries until no rule-4 reason holds."""
    last = None
    for _ in range(tries):
        intent = _sample(rng, cls, bal, gen)
        try:
            ft.label(" ", intent, V11)
            check_fields(intent)
        except ValueError as e:
            last = e
            continue
        if gen >= GEN_NEXT and rule4_reasons(intent):
            last = f"rule 4: {rule4_reasons(intent)}"
            continue
        if nat.when_conflict(writer_row("x", intent)) is None:
            return intent
        last = "when conflict"
    raise RuntimeError(f"no valid {cls} intent in {tries} tries: {last}")


def _sample(rng: np.random.Generator, cls: str, bal: BalanceV11, gen: int = GEN_LEGACY) -> Intent:
    words: dict = {"v11": True, "classes": [cls]}
    g3 = gen >= GEN_NEXT
    if g3:
        words["gen"] = gen
    # background
    if cls in ("long", "new_bed", "bed_level"):
        bed_mode = "said"
    else:
        r = rng.random()
        bed_mode = "said" if r < BED_MODES["said"] else (
            "unspecified" if r < BED_MODES["said"] + BED_MODES["unspecified"] else "none")
    if bed_mode == "said":
        texture = bal.least(rng, NEW_TEXTURES if cls == "new_bed" else TEXTURES, bal.beds)
    else:
        texture = NO_BED
    said = bed_mode == "said"
    same = _BED_SAME_ROLES.get(texture, set()) if said else set()

    # how many sounds
    if cls == "long":
        n = int(rng.integers(4, 9))
    elif cls == "mixed":
        n = int(rng.choice([2, 3, 4], p=[0.4, 0.4, 0.2]))
    else:
        n = int(rng.choice([1, 2, 3], p=[0.45, 0.35, 0.20]))

    # the first sound by class, the rest mixed
    if cls == "act":
        first = act_item(rng, bal)
    elif cls == "new_role":
        pool = [x for x in NEW_ROLES if x not in same]
        first = _named_item(rng, bal.least(rng, pool, bal.roles) if rng.random() < 0.6 else str(_pick(rng, pool)))
    elif cls == "motion":
        pool = sorted(APPROACHERS | set(lx.OWN_MOTION)) + [r for r in ROLE_GLOSS if r in ft.CONTINUOUS or
                                                           role_kind(r) == "continuous"]
        first = _named_item(rng, str(_pick(rng, [x for x in pool if x not in same])))
    elif cls == "count":
        first = act_item(rng, bal) if rng.random() < 0.5 else None
        if first is None or not countable(first):
            pool = [x for x in ROLE_GLOSS if x not in same and countable(Item(x))
                    and not (g3 and x == "hand_clap")]  # GEN 3: a clap is never counted (rule 4)
            first = _named_item(rng, str(_pick(rng, pool)))
    else:
        first = _extra(rng, bal, texture, said, set(), same)
    items = [first]
    while len(items) < n:
        taken = {it.role for it in items if it.role != ACT_ROLE}
        if cls == "act" and rng.random() < 0.6:
            items.append(act_item(rng, bal))
        else:
            items.append(_extra(rng, bal, texture, said, taken, same))

    # counts
    for it in items:
        if countable(it) and cls != "long" and rng.random() < 0.25 and not (g3 and it.role == "hand_clap"):
            it.count = int(rng.choice([2, 3, 4]))
    counted = None
    if cls == "count":
        counted = first
        if rng.random() < 0.5:
            first.count = int(rng.choice(list(V11_VAGUE_SAY)))
            words["vague"] = {"item": None, "say": str(_pick(rng, V11_VAGUE_SAY[first.count]))}
        else:
            first.count = int(rng.integers(5, MAX_EVENTS + 1))
            form = str(_pick(rng, [f for f in COUNT_FORMS if f != "repeat_word" or first.count <= 6]))
            words["count_form"] = {"item": None, "form": form}
    if cls == "long":
        target = int(rng.integers(9, MAX_EVENTS + 1))
        hits = [it for it in items if countable(it) and not (g3 and it.role == "hand_clap")]
        while ft.n_events(Intent([items], texture, "neutral"), V11) < target:
            if hits:
                h = hits[int(rng.integers(len(hits)))]
                if h.count < 6:
                    h.count += 1
                    continue
                hits.remove(h)
                continue
            if len(items) >= 12:
                break
            items.append(_extra(rng, bal, texture, said, {it.role for it in items if it.role != ACT_ROLE}, same))
            hits = [it for it in items if countable(it) and it.count < 6 and not (g3 and it.role == "hand_clap")]

    # unknown sounds (they take room in the label too)
    n_unknown = 0
    if cls == "unknown" or rng.random() < 0.03:
        n_unknown = 1 if rng.random() < 0.7 else 2
    while ft.n_events(Intent([items], texture, "neutral"), V11) + n_unknown > MAX_EVENTS:
        big = max(items, key=lambda x: x.count)
        if big is counted and len(items) > 1:
            items.remove(min((x for x in items if x is not counted), key=lambda x: x.count))
            continue
        if big.count <= 1:
            items.pop()
        else:
            big.count -= 1
    if counted is not None and "vague" in words and counted.count not in V11_VAGUE_SAY:
        counted.count = max(c for c in V11_VAGUE_SAY if c <= counted.count)
        words["vague"]["say"] = str(_pick(rng, V11_VAGUE_SAY[counted.count]))

    # order
    steps: list[list[Item]] = []
    for it in items:
        if steps and len(steps[-1]) < 3 and rng.random() < 0.35:
            steps[-1].append(it)
        else:
            steps.append([it])

    # loudness, the level fields, motion, length, side
    mod_p = 0.6 if cls == "modifiers" else 0.15
    for it in items:
        if rng.random() < (0.25 if cls == "modifiers" else 0.08):
            it.level = str(_pick(rng, INTENSITY))
        if rng.random() < mod_p:
            _set_modifier(rng, it)
    if cls == "modifiers" and not any(it.level or any(getattr(it, f) for f in MOD_KEYS) for it in items):
        _set_modifier(rng, items[0])
    if g3:  # a door slam is a slam: never a force, never said soft (17.66, rule 4)
        for it in items:
            if it.role == "door_slam":
                it.force = None
                if it.level in _SOFT_LEVEL:
                    it.level = None
    if cls == "motion":
        _set_motion(rng, first)
    for it in items:
        if it is not first and rng.random() < 0.04:
            _set_motion(rng, it)
    for it in items:
        if it.rate is None and rng.random() < 0.08:
            it.length = str(_pick(rng, ["quick", "long"]))
        if it.motion is None and rng.random() < 0.05:
            it.side = str(_pick(rng, ["left", "right"]))

    # timing words
    if cls == "mixed" or rng.random() < (0.4 if cls == "mixed" else TIMING_P):
        steps = _timing(rng, steps, words)

    intent = Intent(steps, texture, "neutral")
    all_items = _items(intent)
    if counted is not None:
        key = "vague" if "vague" in words else "count_form"
        words[key]["item"] = next(i for i, it in enumerate(all_items) if it is counted)

    # place: legacy spaces only, never with a new bed said
    space = None
    if g3 and bed_mode == "none":
        pass  # GEN 3: a place is a setting, and a row with no background has none
    elif cls != "long" and rng.random() < SPACE_P and not (said and texture in NEW_TEXTURES):
        space = str(_pick(rng, place_options(texture if said else None) if g3 else nat.SPACE_SAY))
        if said and ((space in ft.INDOOR_SPACES and texture in ft.OUTDOOR_BEDS)
                     or (space in ("street", "forest", "field") and texture in ("room_cold", "fire"))):
            bed_mode = "unspecified"
    words["space"] = space
    if bed_mode == "unspecified":
        intent.texture = ft._implied_texture(all_items)
    elif bed_mode == "none":
        intent.texture = NO_BED
    words["bed_mode"] = bed_mode

    # bed level
    if bed_mode == "said" and (cls == "bed_level" or rng.random() < BED_LEVEL_P) \
            and not (g3 and intent.texture == "city_night"):  # GEN 3: rule 4 city_night_level
        intent.bed_level = str(_pick(rng, LEVELS))

    # mood
    mood_said = rng.random() < nat.MOOD_SAID_P
    intent.mood = (str(_pick(rng, nat.moods_for({it.role for it in all_items}))) if mood_said
                   else ft._implied_mood(all_items, intent.texture))
    words["mood_said"] = bool(mood_said)

    # unknown sounds
    if n_unknown:
        picks = [UNKNOWN_POOL[i] for i in rng.permutation(len(UNKNOWN_POOL))[:n_unknown]]
        words["unsupported"] = [{**u, "negated": bool(rng.random() < 0.3)} for u in picks]

    # clip length, never shorter than the sounds need
    if rng.random() < nat.DURATION_P:
        natural = ft.label(" ", intent, V11).duration
        intent.duration = float(_pick(rng, [d for d in nat.DURATIONS if d >= natural] or [30]))

    styles = list(nat.STYLE_CARDS)
    if g3:
        styles = [s for s in styles if len(all_items) <= STYLE_MAX_SOUNDS_G3.get(s, len(all_items))]
    style = str(_pick(rng, styles))
    if rng.random() < nat.PURPOSE_P:
        words["purpose"] = str(_pick(rng, nat.purposes_for(style)))
    words["style"] = style
    intent.words = words
    _tag_classes(intent)
    return intent


def place_options(said_bed: str | None) -> list[str]:
    """GEN 3 places that agree with the background: a place that sets its own bed (section 10)
    only with that bed said, and no (place, bed) pair of PLACE_BED_CLASH."""
    out = []
    for s in nat.SPACE_SAY:
        own = place_sets_bed(s)
        if own and own != said_bed:
            continue
        if said_bed and (s, said_bed) in PLACE_BED_CLASH:
            continue
        out.append(s)
    return out


def _timing(rng, steps: list[list[Item]], words: dict) -> list[list[Item]]:
    """One timing word, put where the order the writer is told agrees with it."""
    all_items = [it for st in steps for it in st]
    opts = []
    if len(steps[0]) == 1 and len(all_items) > 1:
        opts.append("start")
    if len(steps[-1]) == 1 and len(steps) > 1:
        opts.append("end")
    inner = [st[0] for st in steps[1:-1] if len(st) == 1]
    if inner:
        opts.append("middle")
    if len(steps) > 1:
        opts += ["pause", "right_after"]
    hits = [it for it in all_items if not is_cont(it)]
    if words.get("gen", GEN_LEGACY) >= GEN_NEXT:
        # GEN 3: "with" only between two single hits that are not the same event (rule 4)
        ones = [it for it in hits if it.count == 1]
        pair = next(((x, y) for i, x in enumerate(ones) for y in ones[i + 1:] if not _same_event(x, y)), None)
        hits = list(pair) if pair else []
    if len(hits) >= 2:
        opts.append("with")
    if not opts:
        return steps
    t = str(_pick(rng, opts))
    if t == "start":
        steps[0][0].at = "start"
    elif t == "end":
        steps[-1][0].at = "end"
    elif t == "middle":
        inner[int(rng.integers(len(inner)))].at = "middle"
    elif t in ("pause", "right_after"):
        si = int(rng.integers(1, len(steps)))
        steps[si][0].after = t
    else:
        a, b = hits[0], hits[1]
        for st in steps:
            if b in st:
                st.remove(b)
        steps = [st for st in steps if st]
        for st in steps:
            if a in st:
                st.insert(st.index(a) + 1, b)
        b.after = "with"
    words["timing"] = t
    return steps


def _tag_classes(intent: Intent) -> None:
    w = intent.words
    cls = set(w["classes"])
    items = _items(intent)
    if any(it.role == ACT_ROLE for it in items):
        cls.add("act")
    if any(it.role in NEW_ROLES for it in items):
        cls.add("new_role")
    if w.get("bed_mode") == "said" and intent.texture in NEW_TEXTURES:
        cls.add("new_bed")
    if any(it.level or any(getattr(it, f) for f in MOD_KEYS) for it in items):
        cls.add("modifiers")
    if any(it.motion for it in items):
        cls.add("motion")
    if w.get("unsupported"):
        cls.add("unknown")
    if intent.bed_level:
        cls.add("bed_level")
    if w.get("vague") or w.get("count_form"):
        cls.add("count")
    if any(it.material for it in items):
        cls.add("material")
    if any(it.on for it in items):
        cls.add("surface")
    if any(it.at or it.after for it in items):
        cls.add("timing")
    if intent.duration is not None:
        cls.add("duration")
    if ft.n_events(intent, V11) >= 9 and w.get("bed_mode") == "said":
        cls.add("long")
    w["classes"] = sorted(cls)


def check_fields(intent: Intent) -> None:
    """Raise when an item's fields are not a valid v11 event (as the label writes it)."""
    for it in _items(intent):
        v = ft.v11_item(it)
        errs = event_semantic_errors(v.role, ft._fields(v))
        if errs:
            raise ValueError(f"{it.role}: {errs}")
        if it.level and it.force:
            raise ValueError("loudness and force on one item")
        if it.level in ("distant", "close"):
            raise ValueError("no distance levels in tranche 2")
    if intent.bed_level and intent.texture == NO_BED:
        raise ValueError("a bed level needs a bed")


# -- the intent on disk ------------------------------------------------------------

_V11_FIELDS = ("action", "obj", "material", "on", "kind", "size", "force", "rate", "pitch", "tone", "motion")
ITEM_DEFAULTS = {**nat._ITEM_DEFAULTS, **{k: None for k in _V11_FIELDS}}


def intent_to_dict(intent: Intent) -> dict:
    steps = [[{"role": it.role, **{k: getattr(it, k) for k, d in ITEM_DEFAULTS.items() if getattr(it, k) != d}}
              for it in st] for st in intent.steps]
    d = {"steps": steps, "texture": intent.texture, "mood": intent.mood, "duration": intent.duration,
         "words": intent.words}
    if intent.bed_level is not None:
        d["bed_level"] = intent.bed_level
    return d


def intent_from_dict(d: dict) -> Intent:
    steps = [[Item(s["role"], **{k: s.get(k, v) for k, v in ITEM_DEFAULTS.items()}) for s in st] for st in d["steps"]]
    return Intent(steps, d["texture"], d["mood"], d.get("duration"), dict(d.get("words") or {}), d.get("bed_level"))


def is_v11(d: dict) -> bool:
    """A key row's intent dict belongs to tranche 2."""
    return bool((d.get("words") or {}).get("v11"))


def key_row(rid: str, intent: Intent) -> dict:
    return {"id": rid, "classes": intent.words["classes"], "intent": intent_to_dict(intent)}


# -- what the writer sees ------------------------------------------------------------

BG_UNSPECIFIED = "any background, ambience or setting, and do not say there is none (no 'dry', 'isolated', 'no background')"


def writer_row(rid: str, intent: Intent) -> dict:
    w = intent.words
    gen = row_gen(intent)
    g3 = gen >= GEN_NEXT
    items = _items(intent)
    num = {id(it): i + 1 for i, it in enumerate(items)}
    sounds = []
    prev_last = None
    for si, st in enumerate(intent.steps):
        for j, it in enumerate(st):
            s: dict = {"n": num[id(it)], "sound": gloss(it, gen)}
            if countable(it):
                s["times"] = it.count
                hint = nat._count_say(intent, num[id(it)] - 1, it)
                if hint:
                    s["say_count"] = hint
            else:
                s["kind"] = "keeps going for a while" if is_cont(it) else "one event"
            for f, key in MOD_KEYS.items():
                if getattr(it, f):
                    s[key] = MOD_GLOSS[f][getattr(it, f)]
            if it.motion:
                s["movement"] = MOTION_GLOSS[it.motion]
            if it.level:
                s["loudness"] = LEVEL_GLOSS[it.level]
            if it.length:
                s["length"] = nat.LENGTH_GLOSS[it.length]
            if it.side:
                s["side"] = nat.SIDE_GLOSS[it.side]
            if it.at:
                s["when"] = nat.AT_GLOSS[it.at]
            elif it.after == "with" and j > 0:
                s["when"] = f"at the exact same moment as sound {num[id(st[j - 1])]}"
            elif j > 0:
                s["when"] = f"together with sound {num[id(st[0])]}"
            elif si == 0 or prev_last is None:
                s["when"] = "first"
            elif it.after == "pause":
                s["when"] = f"after a pause following sound {prev_last}"
            elif it.after == "right_after":
                s["when"] = f"immediately after sound {prev_last}, no gap"
            else:
                s["when"] = f"after sound {prev_last}"
            sounds.append(s)
        if st and st[-1].at != "middle":
            prev_last = num[id(st[-1])]
    mode = w.get("bed_mode")
    row: dict = {"id": rid, "style": w["style"], "style_card": nat.STYLE_CARDS[w["style"]], "sounds": sounds}
    if mode == "said":
        row["background"] = bed_gloss(intent.texture, gen)
        if intent.bed_level:
            row["background_level"] = (BED_LEVEL_GLOSS_G3 if g3 else BED_LEVEL_GLOSS)[intent.bed_level]
    elif mode == "none":
        row["background"] = "none: say there is no background (dry, isolated, nothing behind it)"
    if w.get("mood_said"):
        row["mood"] = nat.MOOD_GLOSS[intent.mood]
    if intent.duration is not None:
        row["clip_length"] = f"{int(intent.duration)} seconds"
    if w.get("space"):
        row["place"] = nat.SPACE_GLOSS[w["space"]]
        row["place_examples"] = nat.SPACE_SAY[w["space"]][:3]
    if w.get("purpose"):
        row["purpose"] = w["purpose"]
    if w.get("unsupported"):
        row["also_mention"] = [
            (f"say you do not want this in it: {u['text']}" if u["negated"]
             else f"also ask for {u['text']} (we know it cannot be made; ask anyway)") for u in w["unsupported"]]
    must_not = ["any sound not listed", "a number for a sound heard once",
                "how far away or how close anything is (no far, distant, nearby, close by, in the distance)",
                ("force words (hard, violent) the row does not give; the door slam is said as a slam (17.66)"
                 if any(it.role == "door_slam" for it in items) else
                 "force words (slamming, hard, violent) the row does not give"),
                "exclusivity phrases (only this, nothing else, on its own)",
                "a material the row does not name"]
    if mode == "unspecified":
        must_not.append(BG_UNSPECIFIED)
    if not w.get("space"):
        must_not.append("a room, building or outdoor place" + (" other than the background" if mode == "said" else ""))
    if intent.duration is None:
        must_not.append("how long the clip is")
    if not w.get("mood_said"):
        must_not.append("a mood or feeling")
    if not any(it.level or it.force for it in items):
        must_not.append("how loud or how hard anything is")
    if not any(it.motion for it in items):
        if g3 and any(it.role in lx.OWN_MOTION for it in items):
            # a car driving past or a whoosh moves by itself: its own movement is never banned
            must_not.append("a movement (coming closer, moving away, fading) other than the passing that a "
                            "sound's own description already says")
        else:
            must_not.append("a movement (coming closer, moving away, passing by, fading)")
    if not any(getattr(it, f) for it in items for f in ("size", "rate", "pitch", "tone")):
        own_size = g3 and any(_SIZE_WORDS.search(s["sound"]) for s in sounds)
        must_not.append("a size, speed, pitch or tone"
                        + (" (a size word in a sound's own description, like 'small', is fine)" if own_size else ""))
    if mode == "said" and not intent.bed_level:
        must_not.append("how loud or strong the background is")
    row["must_not"] = must_not
    return row


# -- checks on a written text --------------------------------------------------------

_BG_NONE_RX = re.compile(
    r"\b(?:no|without(?: any)?|zero|minus)\s+(?:\w+\s+)?(?:background|ambien\w*|room tone|bed|backdrop)\b|"
    r"\bnothing(?: else)?\s+(?:behind|in the background|underneath|under it|beneath)\b|"
    r"\bisolated\b|\bin isolation\b|\bon (?:its|their) own\b(?=\s*(?:,|\.|$|please|pls|with no|no ))|"
    r"\bdry\b(?=\s*(?:$|[.,;:!?)\-]|and\b|with\b|no\b|sound\b|recording\b|signal\b|mix\b|take\b|version\b|"
    r"please\b|pls\b))", re.I)


def check_bg_unspecified(text: str, bed_mode: str | None) -> str | None:
    """A bed the row leaves unsaid must not be said to be none (both tranches)."""
    if bed_mode != "unspecified":
        return None
    m = _BG_NONE_RX.search(text)
    return f"says there is no background ('{m.group(0).strip()}'), the row leaves it unsaid" if m else None


def also_mention_conflict(intent: Intent) -> str | None:
    """A row that both asks for and refuses an unsupported sound ("add dogs barking ... no,
    leave the dog out"; "no people talking but a crowd chatting") is dropped (both tranches):
    the label's one `unknown` event of that kind cannot say which the prompt means. A wanted
    and a refused mention of the same unknown kind count (singing is voice and music); a
    wanted voice beside a refused dog is a plain row."""
    from .unknowns import kind_of

    def kinds(u: dict) -> set[str]:
        return {"voice", "music"} if u.get("label") == "singing" else {kind_of(u.get("label", ""))}

    us = intent.words.get("unsupported") or []
    for n in (u for u in us if u.get("negated")):
        for w in (u for u in us if not u.get("negated")):
            if kinds(n) & kinds(w):
                return f"also_mention contradicts itself ('{w['text']}' wanted, '{n['text']}' refused)"
    return None


# Ruling B4 (labelling-rulings.md): a gerund or present of a repeat verb with no count on a
# hit-kind sound reads as a run of 2-4 ("creaking bedsprings", "the microwave beeps"), so
# such text with one event in the label teaches the opposite of the answer key.
B4_REPEAT_VERBS = ("beep", "knock", "rap", "tap", "drip", "click", "clink", "clap", "bang", "thud", "thump",
                   "pound", "hammer", "chop", "clatter", "hoot", "chirp", "tweet", "croak", "ring", "honk",
                   "squeak", "creak")
_B4_DOUBLE = {"tap", "rap", "drip", "clap", "chop", "thud"}


def _b4_forms(v: str) -> str:
    return f"{v}{v[-1]}ing|{v}s" if v in _B4_DOUBLE else f"{v}ing|{v}{'es' if v.endswith(('sh', 'ch')) else 's'}"


B4_RX = re.compile(r"\b(?:" + "|".join(_b4_forms(v) for v in B4_REPEAT_VERBS) + r")\b")
_B4_VERB_RX = {v: re.compile(r"\b(?:" + _b4_forms(v) + r")\b") for v in B4_REPEAT_VERBS}
_B4_COUNTED = re.compile(r"\b(?:once|single|one|twice|thrice|times|couple|pair|few|several|two|three|four|five|"
                         r"six|seven|eight|\d+x?|x\d+)\b")


def hit_kind(it: Item) -> bool:
    """A hit-kind sound in the rulings' sense (v11 kinds; a legacy role unless continuous)."""
    from .semantics import role_kind

    k = role_kind(it.role, it.action)
    return k == "hit" if k is not None else it.role not in ft.CONTINUOUS


def _b4_verbs(it: Item) -> set[str]:
    if it.role == ACT_ROLE:
        words = " ".join([it.action] + [v[0] for v in lx.VERBS.get(it.action, ())])
    else:
        words = " ".join([it.role.replace("_", " "), ROLE_GLOSS.get(it.role, "")]
                         + list(ft.ROLE_PHRASES.get(it.role, []))).lower()
    return {v for v in B4_REPEAT_VERBS if re.search(r"\b" + v, words)}


def b4_conflict(text: str, intent: Intent) -> str | None:
    """A one-event hit item whose own repeat verb the text says as a gerund or present with
    no count nearby (both tranches; the text cannot be changed, so the row is dropped)."""
    items = [it for st in intent.steps for it in st]
    t = text.lower()
    roles = Counter(it.role for it in items)
    for it in items:
        if it.count != 1 or roles[it.role] != 1 or not hit_kind(it):
            continue
        for v in sorted(_b4_verbs(it)):
            m = _B4_VERB_RX[v].search(t)
            if m and not _B4_COUNTED.search(t[max(0, m.start() - 30): m.end() + 20]):
                return f"B4: one {it.role} said as a run ('{m.group(0)}')"
    return None


# Rulings S1/E14, C5 and C10 checked on the label (both tranches and the template rows).
_S1_SIZE = re.compile(r"\b(tiny|miniature|very small|small|little|big|large|huge|giant|massive|enormous)\b")
_S1_NOT = re.compile(r"^\s*(?:room|hall|space|church|cave|tunnel|bathroom|kitchen|office|studio|garage|warehouse|"
                     r"cathedral|chamber|cabin|car|house|apartment|flat|town|village|cafe|bar|one\b|bit|while|"
                     r"more|less|louder|quieter|softer|longer|shorter|faster|slower|higher|lower|deeper)")
_C5_WIND_TREES = re.compile(r"\bwind\b[^,.;]{0,20}\b(?:in|through|among|rustling)\b[^,.;]{0,12}\b(?:trees|leaves|"
                            r"branches|pines|forest|woods)\b")
_C10_LEVEL = (r"(?:heavy|light|gentle|soft|loud|quiet|faint|pouring|torrential|strong|deafening|barely audible|"
              r"very faint)")
_C10_NOUN = {"rain": r"rain|rainfall|showers?", "wind": r"wind|winds|gusts", "traffic": r"traffic",
             "crowd": r"crowd|chatter", "ocean": r"surf|waves|ocean|sea", "fire": r"fire",
             "campfire": r"campfire|fire", "stream": r"stream|brook|creek", "storm": r"storm|thunderstorm",
             "forest": r"forest|woods", "cafe": r"cafe|restaurant|diner|coffee shop",
             "city_hum": r"city|street|streets", "kitchen": r"kitchen", "office_hvac": r"office", "room_cold": r"room"}


# E9: a fade said of one event sound is that event's motion; of the whole piece or a bed, nothing.
_E9_FADE = re.compile(r"\b(?:fad(?:e|es|ed|ing)(?:\s+(?:in|out|up|away|off))?|di(?:es|ing|ed) (?:away|down|off|out))\b")
_E9_WHOLE = re.compile(r"\b(?:whole|everything|it all|all of it|the (?:clip|piece|mix|track|scene|background)|"
                       r"behind|underneath|ambience)\b[^.;]{0,25}\bfad|\bfad\w*[^.;]{0,25}\b(?:whole|everything|"
                       r"the (?:clip|piece|mix|track|scene))\b")


def ruling_conflict(text: str, spec) -> str | None:
    """A row whose label disagrees with a final labelling ruling on its own text:
    S1/E14 a size word ("four big loud booms") read as loudness, with no SIZE in the label;
    C5 wind in the trees with no trees_rustle event; C10 a level word on the bed ("quiet
    rain") with no bed_level; E9 an event said to fade with no motion on any event (a
    whole-piece or background fade is let through). Heuristic text matches, so a row is
    dropped, never relabelled."""
    t = text.lower()
    evs = list(spec.events)
    if not any(e.size for e in evs) and any(e.force for e in evs):
        for m in _S1_SIZE.finditer(t):
            if _S1_NOT.search(t[m.end():]) or (m.group(1) == "small" and any(e.role == "small_motor" for e in evs)):
                continue
            return f"S1: size word read as loudness ('{m.group(1)}')"
    if _C5_WIND_TREES.search(t) and not any(e.role == "trees_rustle" for e in evs):
        return "C5: wind in the trees with no trees_rustle"
    m = _E9_FADE.search(t)
    if m and not _E9_WHOLE.search(t) and not any(getattr(e, "motion", None) for e in evs):
        return f"E9: an event fade with no motion ('{m.group(0)}')"
    bed = spec.texture
    if bed in _C10_NOUN and spec.bed_level is None:
        m = re.search(r"\b" + _C10_LEVEL + r"\s+(?:" + _C10_NOUN[bed] + r")\b", t)
        if m:
            return f"C10: a level word on the bed with no bed_level ('{m.group(0)}')"
    return section17_conflict(t, evs, bed)


# -- LABELLING section 17 (2026-11-28), read from the law's tables (`orb.lawtables`) -------

def _near(t: str, nouns, rx: re.Pattern, span: int = 40) -> bool:
    for n in nouns:
        for m in re.finditer(rf"\b{re.escape(n)}\b", t):
            if rx.search(t[max(0, m.start() - span):m.end() + span]):
                return True
    return False


def _nouns(obj: str) -> list[str]:
    return sorted({x for e in lx.OBJECT_NOUNS[obj] for x in lx.forms(e)}, key=len, reverse=True)


# 17.63: the surface the rain is heard on names the role and ON
_RAIN_TENT = re.compile(r"\brain\w*\b(?:\W+\w+){0,4}?\W+(?:on|onto|against|over)\s+(?:a|the|my|our)?\s*(tent|tarp)\b")
_ROOF_ON = re.compile(r"\b(tent|tarp|car roof|(\w+) roof)\b")
_TENT_ON = {"tent": "fabric", "tarp": "plastic", "car roof": "metal"}
# 17.43: these words leave the W list and name a material (the tables carry no word list)
_W43 = {"laminate": "plastic", "vinyl": "plastic", "lino": "plastic", "linoleum": "plastic", "tarmac": "concrete"}
_W43_ON = re.compile(r"\b(?:on|onto|across|along)\s+(?:a|the)?\s*(?:\w+\s+)?(laminate|vinyl|lino|linoleum|tarmac)\b"
                     r"(?!\s+(?:records?|hiss|surface|crackle|noise|static|player))")
# the template data's typo injection ("slasm", "slammiing", "slamed"): a slam all the same
_SLAM_TYPO = re.compile(r"\bsl(?:a|aa|m)\w*m\w*|\bslas?m\w*")


def _own_noun_conflict(t: str, role: str, mat: str, own_nouns) -> str | None:
    """17.65: the role's MAT said of something other than the role's own noun. Only an exact
    material word is checked (a typo'd one is let through), and the noun after it may be typo'd."""
    from difflib import SequenceMatcher

    words = re.findall(r"[a-z]+", t)
    nouns = {f for n in own_nouns for f in lx.forms(n)}
    mws = {w for w, m in lx.WORD_MATERIAL.items() if m == mat}
    hits = [i for i, w in enumerate(words) if w in mws]
    if not hits:
        return None
    for i in hits:
        for w in words[i + 1:i + 3]:
            if w in nouns or any(SequenceMatcher(None, w, n).ratio() >= 0.7 for n in nouns):
                return None
    return f"17.65: MAT {mat} on {role} not said of its own noun"


def section17_conflict(t: str, evs, texture: str | None = None) -> str | None:
    """A row whose label disagrees with a section 17 ruling on its own text (dropped, never
    relabelled): 17.63 rain on a tent read as rain_on_umbrella, or a roof's ON not the roof's
    material; 17.66 an act at a code address whose own sound word is said (the target is the role),
    or door_slam said with a plain shut verb (the target is the act, rule 15.1); 17.65 a named
    role's MAT not said of the role's own noun; 17.43 a floor word on the ground with no ON."""
    from . import lawtables as law

    roles = {e.role for e in evs}
    if "rain_on_umbrella" in roles and _RAIN_TENT.search(t):
        return f"17.63: rain on a {_RAIN_TENT.search(t).group(1)} read as rain_on_umbrella"
    for e in evs:
        if e.role == "rain_on_roof":
            for m in _ROOF_ON.finditer(t):
                want = _TENT_ON.get(m.group(1)) or lx.WORD_MATERIAL.get(m.group(2) or "")
                if want and e.on != want:
                    return f"17.63: rain on {m.group(1)} with ON {e.on}"
        if e.role == ACT_ROLE and (e.action, e.obj) in law.ACT_CODE:
            code = law.ACT_CODE[(e.action, e.obj)]
            own = law.ROLE_OWN_MATERIAL.get(code) or lx.ROLE_OWN_MATERIAL.get(code)
            if e.material in (None, own) and _near(t, _nouns(e.obj), law.SOUND_WORDS[code]):
                return f"17.66: act {e.action} {e.obj} said with {code}'s own sound word"
        if e.role == "door_slam" and not law.SOUND_WORDS["door_slam"].search(t) and not _SLAM_TYPO.search(t) \
                and re.search(r"\bdoors?\b(?:\W+\w+){0,3}?\W+(?:shut|shuts|closes|closed|closing)\b", t):
            return "17.66: door_slam said with a plain shut verb"
        if e.role in law.ROLE_OWN_NOUN and law.ROLE_OWN_NOUN[e.role] and e.material:
            why = _own_noun_conflict(t, e.role, e.material, law.ROLE_OWN_NOUN[e.role])
            if why:
                return why
    m = _W43_ON.search(t)
    if m and not any(getattr(e, "on", None) == _W43[m.group(1)] for e in evs):
        return f"17.43: '{m.group(1)}' underfoot with no ON {_W43[m.group(1)]}"
    if re.search(r"\btinny\b", t):  # 17.41: "a tinny clank" -> MAT metal (the tone table's "tinny" is overruled)
        if not any(e.material == "metal" for e in evs):
            return "17.41: 'tinny' with no MAT metal"
        if any(getattr(e, "tone", None) == "high" for e in evs) and not re.search(r"\b(?:bright|crisp|sharp)\b", t):
            return "17.41: 'tinny' read as TONE high"
    if texture is not None and _BEACH.search(t) and texture != "ocean":  # 17.34
        return "17.34: a beach or shore with no ocean bed"
    if re.search(r"\bka-?ching\b", t) and "coin_drop" in roles and not re.search(r"\bcoins?\b", t):  # 17.47
        return "17.47: ka-ching read as a coin drop"
    for e in evs:  # 17.67: a named sheet (or paper said as the thing, D10) is obj sheet
        if e.role == ACT_ROLE and e.obj is None and (_SHEET_NAMED.search(t) or e.material == "paper"):
            return "17.67: a sheet named with no obj"
    return None


_SHEET_NAMED = re.compile(r"\bsheets?\b(?!\s+(?:of\s+)?(?:rain|ice|water|sound|noise|static|lightning))")


_BEACH = re.compile(r"\b(?:beach|shore|seashore)\b(?!\s+(?:ball|towel|umbrella|hut|bar|chair))")


def _act_words(it: Item) -> list[str]:
    out = [f for v in lx.VERBS[it.action] for f in v]
    if it.obj:
        out += [x for e in lx.OBJECT_NOUNS[it.obj] for x in lx.forms(e)]
    if it.material:
        out += list(lx.MATERIAL_WORDS[it.material])
    if it.on:
        out += list(lx.SURFACES[it.on])
    out += [x for k in lx.LOOSE_NOUNS for x in lx.forms(k)]
    return sorted(set(out), key=len, reverse=True)


def _mask(text: str, words) -> str:
    for w in words:
        text = re.sub(rf"\b{re.escape(w)}\b", " ", text, flags=re.I)
    return text


def check_numbers_v11(text: str, intent: Intent) -> str | None:
    items = _items(intent)
    for it in items:
        if it.role == ACT_ROLE:
            text = _mask(text, [f for v in lx.VERBS[it.action] for f in v if re.search(r"\btwo\b", f)])
    for m in nat._TOTAL_RX.finditer(text):
        w = (m.group(1) or m.group(2)).lower()
        n = int(w) if w.isdigit() else nat._NUM_WORDS[w]
        if n not in (len(items), len({it.role for it in items})):
            return f"total of {n} sounds said, intent has {len(items)}"
    nb = nat.read_numbers(nat._TOTAL_RX.sub(" ", text))
    low = text.lower()
    nb.vague = [(w, n) for w, n in VAGUE_V11.items() if re.search(rf"\b{w}\b", low)]
    if intent.duration is None:
        if nb.times or nb.bare_unit:
            return "says a clip length the intent does not have"
    else:
        if nb.bare_unit or any(abs(t - intent.duration) > 1e-6 for t in nb.times):
            return f"clip length disagrees with {intent.duration:g} s"
        if not nb.times:
            return "clip length not said"
    counts = {it.count for it in items if countable(it) and it.count >= 2}
    allowed = counts | {1}
    bad = sorted({n for n in nb.counts if n not in allowed and n not in nat.ROLE_DIGITS and n != 0})
    if bad:
        return f"number {bad[0]} is not a count of the intent"
    for w, n in nb.vague:
        if n not in counts and not any(w2 != w and w in w2 for w2, _ in nb.vague):
            return f"'{w}' means {n}, no sound has that count"
    said = set(nb.counts) | {n for _, n in nb.vague} | set(nb.runs)
    for n in sorted(counts):
        if n not in said:
            return f"count {n} not said"
    v = intent.words.get("vague")
    if v and not re.search(rf"\b{re.escape(v['say'])}\b", low):
        return f"vague count not said as '{v['say']}'"
    return None


# Words that name a new role (the legacy roles are found by `phrase_stems.roles_named`).
NEW_STEMS: dict[str, str] = {
    "bubbles": r"\bbubbl\w*", "drain": r"\bdrains?\b|\bdraining\b|\bplughole\b|\bgurgl\w*",
    "trickle": r"\btrickl\w*", "bottle_fill": r"\bfill(?:s|ing|ed)?\s+(?:up\s+)?(?:a|the)\s+bottle\b|\bbottle\s+(?:being\s+)?fill\w*",
    "blender": r"\bblenders?\b", "circular_saw": r"\b(?:circular|table|power)\s+saws?\b",
    "fan": r"\b(?:electric|desk|ceiling|cooling)\s+fans?\b|\bfans?\s+(?:running|whirring|spinning|humming|blowing)\b",
    "hair_dryer": r"\bhair\s?-?dryers?\b|\bblow\s?-?dryers?\b", "motor_hum": r"\bmotor\s+hum\w*|\bhumming\s+motor\b",
    "small_motor": r"\bsmall\s+motors?\b|\bservos?\b", "electric_toothbrush": r"\belectric\s+toothbrush\w*",
    "engine_rev": r"\brev(?:s|ving|ved)?\b", "hail": r"\bhail\w*", "sand_pour": r"\bsand\s+(?:being\s+)?pour\w*|\bpour\w*\s+(?:out\s+)?sand\b",
    "zipper": r"\bzip(?:s|per|pers|ping|ped)?\b", "rain_on_roof": r"\brain\b[^.,;]{0,25}\broofs?\b",
    "hiss": r"\bhiss\w*", "steam": r"\bsteam\w*", "spray": r"\bspray\w*|\baerosol\b", "wind_howl": r"\bhowl\w*",
    "wind_whistle": r"\bwind\s+whistl\w*|\bwhistling\s+wind\b",
    "trees_rustle": r"\btrees?\s+rustl\w*|\brustling\s+(?:trees|leaves|branches)\b|\bleaves\s+rustl\w*",
    "hand_clap": r"\bclap\w*", "finger_snap": r"\bfinger\s?-?snap\w*|\bsnap\w*\s+(?:of\s+)?(?:\w+\s+)?fingers\b",
    "kettle_whistle": r"\bkettles?\b", "electric_buzz": r"\belectric(?:al)?\s+buzz\w*|\bneon\b|\btransformer\b",
    "electric_spark": r"\bsparks?\b|\bsparking\b",
}
assert set(NEW_STEMS) == set(NEW_ROLES)
_NEW_RX = {r: re.compile(p, re.I) for r, p in NEW_STEMS.items()}


def new_roles_named(text: str) -> dict[str, str]:
    out = {}
    for r, rx in _NEW_RX.items():
        m = rx.search(text)
        if m:
            out[r] = m.group(0)
    return out


def _row_glosses(intent: Intent) -> list[str]:
    gen = row_gen(intent)
    g = [gloss(it, gen) for it in _items(intent)]
    if intent.words.get("bed_mode") == "said":
        g.append(bed_gloss(intent.texture, gen))
        g += list(lx.BED_WORDS.get(intent.texture, ()))
    return g


# -- checker word collisions (tranche 2, v11 checks only) ----------------------------
# Each entry only loosens: it masks a word that the foreign-sound check read as
# another sound although the text means something else, or licenses a row's own
# sound word. Tranche 1 (`natural_prompts`) is untouched. Kept rejecting on
# purpose: "traffic light" next to traffic, a hammer on something that is not a
# nail, "many" / "lots of" read as 6.
_V11_FALSE_FRIENDS = [
    (re.compile(r"\b(?:the|a|same)\s+type\b(?!\s+(?:on|away|out|up|it|of)\b)", re.I), "kind"),
    (re.compile(r"\bsplash\s+screens?\b", re.I), "start screen"),
    # a question starting with "Can" (case kept: "Can" the noun stays a can)
    (re.compile(r"(^|[.!?\n]\s*)Can(?=\s[^.!?\n]*\?)"), r"\1Could"),
    (re.compile(r"\bchests?\s+of\s+drawers\b", re.I), "dresser"),
    (re.compile(r"\b(?:in|into|on|through|against|across)\s+(?:your|my|his|her|their|our|one's)\s+chests?\b", re.I),
     "in the body"),
    (re.compile(r"\bstirr\w*\s+(?:up\s+)?(?:the\s+)?(?:air|leaves|dust|curtains?|branches|grass|wind)\b", re.I),
     "moving the air"),
    # a sound that cuts out stops; scissors cut out shapes (an object follows)
    (re.compile(r"\b(?:cuts?|cutting)\s+out\b(?=\s*(?:[.,;:!?)]|$|and\b|then\b|as\b|abruptly\b|suddenly\b|"
                r"completely\b|again\b|after\b|at\b|before\b|when\b|while\b|with\b|mid\w*\b))", re.I), "stops"),
    (re.compile(r"\bslic(?:e|es|ing|ed)\s+through\s+the\s+air\b", re.I), "moving through the air"),
    (re.compile(r"\b(?:water|tap|faucet|liquid|stream|trickle)\s+(?:\w+\s+)?dribbl\w*|\bdribbl\w*\s+(?:of\s+)?water\b",
                re.I), "water trickling"),
]
# rain that drums on a surface is rain, not a drum kit (the unknowns' music pattern)
_RAIN_DRUM = re.compile(r"\b(rain\w*|raindrops?|hail\w*|drops|downpour)\b([^.;!?\n]{0,40}?)\bdrums?\b"
                        r"(?=\s+(?:down\s+)?(?:on|onto|against|upon|across|over)\b)", re.I)
_WHISTLE = re.compile(r"\bwhistl(?:e|es|ed|ing)\b", re.I)
_WHISTLE_BLOWN = re.compile(r"\b(?:referee|coach|police|sports|pea|tin|final)\s*'?s?\s+whistle|"
                            r"\bblow\w*\s+(?:a|the|his|her|their)\s+whistle", re.I)
_LEAK = re.compile(r"\bleak(?:s|ing|ed|y)?\b", re.I)
_DRIP = re.compile(r"\bdrip\w*|\btaps?\b|\bfaucets?\b", re.I)
_BUBBLE_POP = re.compile(r"\bbubbles?\s+pop(?:s|ping|ped)?\b|\bpop(?:s|ping|ped)?\s+(?:of\s+)?bubbles?\b", re.I)
_GURGLE = re.compile(r"\bgurgl\w*", re.I)
_DRAIN_WORD = re.compile(r"\bdrains?\b|\bplughole\b|\bsinks?\b", re.I)
_WATER_ROLES = {"bubbles", "trickle", "bottle_fill", "pouring_water", "boiling_water", "tap_running", "bath_filling"}
_WATER_BEDS = {"stream", "river", "creek", "underwater"}
_BOOK_WORDS = re.compile(r"\b(?:note|paper|text|story|picture|hard|exercise)?books?\b|\bhardcovers?\b|\bpages?\b", re.I)
_PLACED = re.compile(r"\bplac(?:e|es|ed|ing)\b(?:\s+down)?", re.I)
_STIR = re.compile(r"\bstirr?\w*", re.I)
_OWN_KITCHEN = re.compile(r"\bkitchen\s+(\w+)", re.I)


def mask_v11_collisions(text: str, intent: Intent) -> str:
    """The text with the tranche-2 word collisions masked (see `_V11_FALSE_FRIENDS`)."""
    for rx, rep in _V11_FALSE_FRIENDS:
        text = rx.sub(rep, text)
    text = _RAIN_DRUM.sub(r"\1\2patters", text)
    items = _items(intent)
    roles = {it.role for it in items}
    acts = {it.action for it in items if it.role == ACT_ROLE}
    objs = {it.obj for it in items if it.role == ACT_ROLE}
    if roles & {"kettle_whistle", "wind_whistle"} and not _WHISTLE_BLOWN.search(text):
        text = _WHISTLE.sub(" ", text)
    if roles & {"hiss", "steam"} and not _DRIP.search(text):
        text = _LEAK.sub(" ", text)
    if "bubbles" in roles:
        text = _BUBBLE_POP.sub(" bubbles ", text)
    if "drain" not in roles and (roles & _WATER_ROLES or intent.texture in _WATER_BEDS) and not _DRAIN_WORD.search(text):
        text = _GURGLE.sub(" ", text)
    if "book" in objs:
        text = _BOOK_WORDS.sub(" ", text)
    if "place" in acts:
        text = _PLACED.sub(" ", text)
    if "stir" in acts:
        text = _STIR.sub(" ", text)
    return mask_own_kitchen(text, intent)


def mask_own_kitchen(text: str, intent: Intent) -> str:
    """'kitchen' inside a row's own sound name ("a kitchen blender") is not a place."""
    for it in _items(intent):
        for m in _OWN_KITCHEN.finditer(gloss(it, row_gen(intent))):
            noun = re.escape(m.group(1).rstrip("s"))
            text = re.sub(rf"\bkitchen(?=\s+(?:\w+\s+)?{noun}s?\b)", " ", text, flags=re.I)
    return text


def check_unknowns_v11(text: str, intent: Intent) -> str | None:
    """As `natural_prompts.check_unknowns`, but an asked-for mention is matched by its label
    and kind (found by `find_unknowns`), not by its literal text (0007-001)."""
    roles = {it.role for it in _items(intent)}
    asked = intent.words.get("unsupported", [])
    allowed = {u["label"] for u in asked}
    for u in asked:
        allowed |= {n.label for n in find_unknowns(u["text"])[1]}
    # each asked-for mention may be said once under another label of its kind
    # ("crowd chatter" for "crowd chatting"), never as a second sound of that kind
    spare = Counter(u.get("kind") or kind_of(u["label"]) for u in asked)
    notes = find_unknowns(nat.mask_sign_off(_RAIN_DRUM.sub(r"\1\2patters", text)))[1]
    for n in notes:
        if not n.closest and n.label in allowed:
            spare[n.kind] -= 1
    for n in notes:
        if n.closest:
            if not set(roles_named(n.closest)) <= roles:
                return f"'{n.said}' would put in {n.closest}"
        elif n.label not in allowed:
            if spare[n.kind] <= 0 or n.kind == "other":
                return f"mentions {n.label} ('{n.said}'), intent has no such mention"
            spare[n.kind] -= 1
    return None


def check_foreign_v11(text: str, intent: Intent) -> str | None:
    masked = nat.mask_bed_own(nat.mask_false_friends(mask_v11_collisions(text, intent)), intent)
    _, hint = read_space(masked)
    if hint and hint.phrase:
        masked = masked.replace(hint.phrase, " ")
    for u in intent.words.get("unsupported", []):
        masked = re.sub(re.escape(u["text"].removeprefix("a ").removeprefix("an ")), " ", masked, flags=re.I)
    for n in find_unknowns(masked)[1]:
        if n.label in {u["label"] for u in intent.words.get("unsupported", [])} or \
                n.kind in {u.get("kind") for u in intent.words.get("unsupported", [])}:
            masked = masked.replace(n.said, " ")
    for it in _items(intent):
        if it.role == ACT_ROLE:
            masked = _mask(masked, _act_words(it))
        elif it.on:
            masked = _mask(masked, list(lx.SURFACES[it.on]) + ([ROOF[it.on]] if it.on in ROOF else []))
    roles = {it.role for it in _items(intent)}
    glosses = _row_glosses(intent)
    ok = may_say(roles - {ACT_ROLE}) | roles
    for g in glosses:
        ok |= set(roles_named(g)) | set(new_roles_named(g))
    for role, word in {**roles_named(masked), **new_roles_named(masked)}.items():
        if role not in ok:
            return f"names {role} ('{word}')"
    return None


def check_material_v11(text: str, intent: Intent) -> str | None:
    """A material word right before an act item's object noun is that item's said material."""
    low = text.lower()
    items = _items(intent)
    others = " ".join(gloss(x, row_gen(intent)).lower() for x in items if x.role != ACT_ROLE)
    for it in items:
        if it.role != ACT_ROLE or not it.obj:
            continue
        # any act item on the same object may own the word; its default material is never wrong
        ok = {x.material for x in items if x.role == ACT_ROLE and x.obj == it.obj} | {OBJECT_MATERIAL[it.obj]}
        nouns = sorted({x for e in lx.OBJECT_NOUNS[it.obj] for x in lx.forms(e)}, key=len, reverse=True)
        for n in nouns:
            for m in re.finditer(rf"\b([a-z]+)\s+{re.escape(n)}\b", low):
                said = lx.WORD_MATERIAL.get(m.group(1))
                if said and said not in ok and m.group(0) not in others:
                    return f"material '{m.group(1)}' on the {n}, intent has {it.material or 'none said'}"
    return None


def _ok_spaces() -> dict[str, set[str]]:
    out = {t: set(nat.OK_SPACES.get(t, set())) for t in TEXTURES}
    for t in TEXTURES:
        for p in list(lx.BED_WORDS.get(t, ())) + [BED_GLOSS[t]]:
            for frame in ("{p}", "in {p}", "at {p}"):
                h = read_space(frame.format(p=p))[1]
                if h and h.space:
                    out[t].add(h.space)
    return out


OK_SPACES = _ok_spaces()


def distance_word(text: str) -> str | None:
    """A distance word the place reader knows (it reads them only with a place, so look directly)."""
    for rx in (sw._VERY_FAR, sw._FAR, sw._NEAR, sw._METRES):
        m = rx.search(text)
        if m:
            return m.group(0)
    return None


def check_space_v11(text: str, intent: Intent) -> str | None:
    _, hint = read_space(mask_own_kitchen(text, intent))
    want = intent.words.get("space")
    dw = distance_word(text)
    if dw:
        return f"distance word ('{dw}'): tranche 2 says no distances"
    got = hint.space if hint else None
    if want:
        if got != want:
            return f"place read as {got}, intent has {want}"
    elif got:
        if not (intent.words.get("bed_mode") == "said" and got in OK_SPACES.get(intent.texture, set())):
            return f"place read as {got}, intent has none"
    return None


_FORCE_WORDS = re.compile(r"\b(?:slam\w*|hard|harder|violent\w*|forceful\w*|powerful\w*|smash\w*|bash\w*|"
                          r"heavy|heavily|gentl\w*|softly|lightly)\b", re.I)
_ONLY_RX = re.compile(r"\b(?:only this|just this|nothing else|on (?:its|their) own|by itself|alone)\b", re.I)


def flags_v11(text: str, intent: Intent) -> list[str]:
    """Not rejects, counted: a force word with no force or loudness in the row, an exclusivity phrase."""
    out = []
    # a force word that is the row's own gloss ("a door slamming shut") is the sound's name, not a force
    own = {w.lower()[:4] for g in _row_glosses(intent) for w in _FORCE_WORDS.findall(g)}
    said = [w for w in _FORCE_WORDS.findall(text) if w.lower()[:4] not in own]
    if not any(it.force or it.level for it in _items(intent)) and said:
        out.append("force word")
    if _ONLY_RX.search(text):
        out.append("exclusivity phrase")
    return out


def check_text_v11(text: str, intent: Intent, banned: set[str] | frozenset[str] = frozenset()) -> str | None:
    """None if `text` may be stored with the tranche-2 `intent`; otherwise the reason it may not."""
    if not isinstance(text, str) or not (nat.MIN_CHARS <= len(text.strip()) <= nat.MAX_CHARS):
        return f"length {len(text) if isinstance(text, str) else 'none'} outside {nat.MIN_CHARS}..{nat.MAX_CHARS}"
    if nat.norm(text) in banned:
        return "is an evaluation prompt"
    r = check_bg_unspecified(text, intent.words.get("bed_mode"))
    if r:
        return r
    for chk in (check_numbers_v11, check_unknowns_v11, check_material_v11, check_foreign_v11, nat.check_mood):
        r = chk(text, intent)
        if r:
            return r
    try:
        ft.label(text, intent, V11)
    except Exception as e:  # noqa: BLE001 - any failure to label rejects the row
        return f"label failed: {e}"
    return check_space_v11(text, intent)


def natural_label(text: str, intent: Intent):
    return ft.label(text, intent, V11)


# -- the read-back lists -------------------------------------------------------------

def readback_sound_codes() -> dict[str, str]:
    """The reader's sound codes: every named role, and `act` (described by action and object)."""
    return {**dict(sorted(ROLE_GLOSS.items())),
            ACT_ROLE: "an everyday object being handled (dropped, tapped, scraped ...): give its action and object"}


def readback_key(role: str, action: str | None = None, obj: str | None = None) -> str:
    """The code a read-back compares: an act event is `act:<action>:<object or ->`."""
    return f"act:{action}:{obj or '-'}" if role == ACT_ROLE else role


def act_readback_key(it: Item) -> str:
    v = ft.v11_item(it)
    return readback_key(v.role, v.action, v.obj)


# -- rule 4: intents a writer cannot say cleanly (read-back of tranche 2) ---------------
#
# A filter on the intent alone, so it gives the same answer for every text of the intent.
# Each reason is an intent the read-back showed readers cannot recover from a faithful text:
#
# * with_counted     an event linked by "with" to a counted run (either side count > 1);
# * with_identical   an event linked by "with" to the same event (role, action, object,
#                    material, kind): "a knock with a knock" reads as one knock or two;
# * place_bed        a place that sets a bed of its own (a "kitchen", a "cave": section 10)
#                    when that is not the bed the intent says, or a said bed that clashes
#                    with the place (PLACE_BED_CLASH: a forest with an ocean bed);
# * footsteps_on     a footsteps role with a surface;
# * clap_count       hand_clap counted above 1, under the "a single clap" gloss;
# * slam_soft        door_slam with a soft force or level: a gentle slam reads as a close;
# * city_night_level city_night with a bed level.

RULE4_REASONS = ("with_counted", "with_identical", "place_bed", "footsteps_on", "clap_count",
                 "slam_soft", "city_night_level")
# (place, said bed) pairs that cannot both hold: a bed of another landscape than the place,
# or a room tone in a car. A wider rule (any place outside the bed's own words) would also
# take a drone in a hall or a record in a living room, which read fine.
PLACE_BED_CLASH = {("forest", "ocean"), ("street", "ocean"), ("field", "ocean"), ("car", "room_cold")}
_SOFT_FORCE = {"vlow", "low"}
_SOFT_LEVEL = {"soft", "very_soft"}


def _same_event(a: Item, b: Item) -> bool:
    return all(getattr(a, k) == getattr(b, k) for k in ("role", "action", "obj", "material", "kind"))


def place_sets_bed(space: str | None) -> str | None:
    """The bed a place word sets by itself (section 10): a place that is also a bed's name."""
    return space if space in TEXTURES else None


def rule4_reasons(intent: Intent) -> list[str]:
    """The rule-4 reasons that hold for `intent`, in RULE4_REASONS order (empty: it passes)."""
    out: set[str] = set()
    for st in intent.steps:
        for i, it in enumerate(st):
            if it.after == "with" and i > 0:
                prev = st[i - 1]
                if it.count > 1 or prev.count > 1:
                    out.add("with_counted")
                if _same_event(it, prev):
                    out.add("with_identical")
            if it.role.startswith("footsteps") and it.on \
                    and not (row_gen(intent) >= GEN_NEXT and it.role == "footsteps"):  # GEN 3 gloss: one surface
                out.add("footsteps_on")
            if it.role == "hand_clap" and it.count > 1:
                out.add("clap_count")
            if it.role == "door_slam" and (it.force in _SOFT_FORCE or it.level in _SOFT_LEVEL):
                out.add("slam_soft")
    space = intent.words.get("space")
    if space:
        own = place_sets_bed(space)
        said = intent.words.get("bed_mode") == "said"
        if own and not (said and intent.texture == own):
            out.add("place_bed")
        elif said and (space, intent.texture) in PLACE_BED_CLASH:
            out.add("place_bed")
    if intent.texture == "city_night" and intent.bed_level:
        out.add("city_night_level")
    return [r for r in RULE4_REASONS if r in out]


_ = replace  # kept for callers that build items from the tables
