#!/usr/bin/env python
"""Evidence table of the resolver's act: and role: rows (roles package).

Every address of `orb.render.resolve` that is not a bed (act:<action>, act:<a>/<o>/<m>[/<on>],
role:<v11 role>) and every legacy role that could move to an engine preset
(`legacy:<role>`, the migration switch), measured against the real class of the
sound with every renderer that could serve it:

  cand     the table's candidate engine preset
  now      what renders today (resolve.chain on the shipped table: legacy, stand-in or silence)
  exact    the legacy role that is this exact address (LEGACY_EXACT), when it differs from `now`
  extra    other engine presets that are the action (far stand-ins, bare action rows, roles)

Phases (stage dir resumable):

  plan     the addresses, their reference class and renderers -> plan.json (seconds)
  audio    N_RENDER renders of every (renderer, duration), mono, + hygiene (pool)
  score    CLAP / AST embeddings, the fused refdist distance per set of SET renders against
           the class with every fitted clip removed, judges, hiss vs real-against-real,
           tiers, the choice per address -> evidence_roles.tsv / .json
  levels   per engine and preset kind, each level control swept: dB and spectral change
           against the default, fused distance and the judge -> levels.tsv / .json
  listen   wavs for the listening set (chosen rows, what played before, 3 real clips;
           level sets) -> --listen DIR

Columns are the BRIEF-exit ones (preset = the address) plus `renderer` (cand / now /
exact / extra:<n>) and `chosen` (yes = what the address should render after this
package; the rule is in `choose`). Tiers as the brief: A ratio <= 1.25 and both
judges within 10 points of real; B fused < 0.8 and not confused more than the real
clips; C otherwise; F hygiene fail.

    PYTHONPATH=src:scripts python scripts/evidence_roles.py plan --stage DIR
    PYTHONPATH=src:scripts python scripts/evidence_roles.py audio --stage DIR --jobs 3
    PYTHONPATH=src:scripts python scripts/evidence_roles.py score --stage DIR [--noise-log LOG]
    PYTHONPATH=src:scripts python scripts/evidence_roles.py levels --stage DIR --jobs 3
    PYTHONPATH=src:scripts python scripts/evidence_roles.py listen --stage DIR --listen DIR
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import sys
from collections import Counter
from multiprocessing import get_context

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from orb.fit import SR  # noqa: E402

N_RENDER = 16
SET = 8
N_REAL_AUDIO = 16  # real clips loaded as audio (hiss check, listening)
REAL_DUR = 6.0
TIER = {"a_ratio": 1.25, "judge_pts": 0.10, "b_fused": 0.8}
HISS_MIN_DB = 1.5
COLS = ("engine", "preset", "proto", "ref_class", "n_real", "n_render", "fused", "floor", "ratio", "judge_render",
        "judge_real", "confused_with", "level_db", "peak", "hygiene", "incumbent", "inc_fused", "inc_judge", "tier",
        "best", "note", "renderer", "chosen")
EMB_CACHE = os.path.expanduser("~/orb-work/roles/emb_cache")

# -- the reference class of each address --------------------------------------------------

BARE = {"hit": "thump", "tap": "tap", "knock": "knock", "clink": "glass_clink", "crack": "crack", "snap": "branch_snap",
        "crush": "crushing", "crumple": "crumple", "tear": "tear", "scrape": "scraping", "drag": "scraping",
        "squeak": "squeak", "creak": "creak", "roll": "rolling", "rattle": "rattle", "shake": "rattle",
        "spin": "coin_roll", "wobble": "coin_roll", "rub": "squeak_rub"}
BARE_NONE = {
    "drop": "no reference class for a drop of anything (the drop classes are per material)",
    "bounce": "no bounce class with enough open recordings (ball_bounce is not in the store)",
    "place": "no class for setting an object down",
    "break": "no class for a break of any material (the break classes are per material)",
    "scratch": "no scratch class (fine repeated scratching; the scrape classes are a different gesture)",
    "slide": "no class for a slide of any object (drawer / sliding door are objects)",
    "stir": "no stirring class",
    "open": "no class for opening anything (cupboard / drawer / door are objects)",
    "close": "no class for closing anything (cupboard / drawer / door are objects)",
    "lock": "no lock / latch class",
    "rustle": "no rustle class of no material",
}
SPECIAL = {
    "act:hit/box/cardboard": "cardboard", "act:hit/cube/ice": "ice", "act:hit/ball/rubber": "rubber",
    "act:drop/ball/rubber": "rubber", "act:drop/coin/metal": "coin_drop", "act:drop/coin/metal/wood": "coin_drop",
    "act:drop/lid/metal": "pot_lid", "act:drop/plank/wood": "plank_drop", "act:drop/pebble/stone": "stone_drop",
    "act:rattle/can/metal": "rattle_can", "act:rattle/coin/metal": "coins_jingle", "act:rattle/cutlery/metal": "cutlery",
    "act:rattle/keys/metal": "keys_jangle", "act:rattle/dice/plastic": "rattle", "act:rattle/pills/plastic": "rattle",
    "act:roll/can/metal": "metal_roll", "act:roll/coin/metal": "coin_roll", "act:roll/marble/glass": "marble_ball",
    "act:scrape/-/stone": "scraping", "act:slide/drawer/wood": "drawer", "act:snap/stick/wood": "branch_snap",
    "act:tap/-/glass": "glass_hit", "act:tap/table/wood": "tap", "act:crumple/-/paper": "paper_crumple",
    "act:tear/-/paper": "paper_tear", "act:rustle/bag/plastic": "plastic_rustle", "act:rustle/-/paper": "paper_handle",
    "act:creak/door/wood": "door_creak", "act:creak/-/wood": "creak", "act:knock/door/wood": "knock",
    "act:drag/box/cardboard": "scraping", "act:hit/-/wood": "wood_hit", "act:hit/door/wood": "wood_hit",
    "act:break/pane/glass": "glass_shatter", "act:break/cup/glass": "glass_shatter", "act:break/bottle/glass": "glass_shatter",
}
ROLE_CLASS = {"bubbles": "bubbles", "drain": "bubbles", "trickle": "trickle", "bottle_fill": "fill",
              "circular_saw": "power_tool", "fan": "fan", "motor_hum": "motor", "small_motor": "motor",
              "electric_toothbrush": "toothbrush", "engine_rev": "engine_rev", "sand_pour": "sand", "zipper": "zipper",
              "rain_on_roof": "rain_on_surface", "hiss": "hiss", "steam": "steam", "spray": "spray", "wind_howl": "wind",
              "wind_whistle": "wind", "trees_rustle": "wind", "hand_clap": "hand_clap"}
ROLE_NONE = {
    "blender": "no blender class with enough open recordings (FSD50K has no Blender label; ESC-50 none)",
    "hair_dryer": "no hair-dryer class (FSD50K has no Hair_dryer label; ESC-50 none)",
    "hail": "no hail class in the store (too few open hail recordings)",
    "finger_snap": "needs the FSD50K Finger_snapping slice (132 dev + 67 eval clips), not downloaded",
    "kettle_whistle": "needs a CC0 / CC-BY kettle-whistle set (Freesound); none in the corpus",
    "electric_buzz": "needs AudioSet 'Mains hum' or a Freesound electric hum / buzz set; none in the corpus",
    "electric_spark": "needs a CC0 / CC-BY electric-spark set (Freesound); none in the corpus",
}
EXTRA_ACT = {  # engine presets that are the action, for the action fallbacks (no candidate in the table)
    "hit": ["solids/hit_wood_table", "solids/hit_metal_small", "solids/hit_wood_plank", "core/wood_knock", "core/metal_hit"],
    "tap": ["solids/tap_table", "solids/tap_glass"],
    "knock": ["solids/knock_door", "core/wood_knock"],
    "clink": ["solids/hit_glass_cup", "core/glass_clink"],
    "crack": ["solids/crack_plank", "solids/crack_ice", "solids/crack_plastic"],
    "snap": ["solids/snap_stick"],
    "crush": ["solids/crush_can", "solids/crush_box", "solids/crush_bottle"],
    "crumple": ["granular/paper_crumple", "core/paper_crumple"],
    "tear": ["granular/paper_tear"],
    "scrape": ["solids/scrape_wood", "solids/scrape_metal", "solids/scrape_stone"],
    "scratch": ["solids/scrape_wood", "solids/scrape_plastic"],
    "drag": ["solids/drag_box", "solids/scrape_wood"],
    "slide": ["solids/slide_drawer"],
    "rub": ["solids/squeak_glass", "solids/squeak_plastic", "solids/scrape_wood"],
    "squeak": ["solids/squeak_glass", "solids/squeak_plastic"],
    "creak": ["solids/creak_wood"],
    "roll": ["solids/roll_ball", "solids/roll_wheel", "solids/roll_marble"],
    "spin": ["solids/spin_coin", "solids/spin_lid", "solids/roll_coin"],
    "wobble": ["solids/spin_coin", "solids/spin_lid"],
    "rattle": ["solids/rattle_dice", "solids/rattle_pills", "solids/rattle_keys", "solids/rattle_can"],
    "shake": ["solids/rattle_dice", "solids/rattle_pills", "solids/rattle_can"],
    "stir": ["solids/rattle_cutlery", "solids/scrape_glass"],
    "drop": ["solids/drop_coin", "solids/drop_pebble", "solids/drop_plank"],
    "bounce": ["solids/drop_ball"],
    "place": ["solids/hit_ceramic_cup"],
    "break": ["solids/break_glass", "solids/break_plate"],
    "open": ["solids/slide_drawer"],
    "close": ["solids/hit_wood_door"],
    "rustle": ["granular/paper_crumple"],
}
EXTRA_ROLE = {
    "trickle": ["liquids/stream"], "bubbles": ["core/bubbles"], "fan": ["core/fan"], "sand_pour": ["core/sand"],
    "hail": ["core/hail"], "steam": ["core/steam_hiss"], "hiss": ["core/steam_hiss"], "rain_on_roof": ["core/rain"],
    "small_motor": ["rotary/motor_hum"], "motor_hum": ["rotary/motor_small"], "hand_clap": ["core/hand_clap"],
    "trees_rustle": ["air/wind"], "wind_howl": ["air/wind", "core/wind"], "wind_whistle": ["air/wind"],
}
NO_INCUMBENT_RULE = {"role:drain", "role:trickle", "role:bubbles", "role:bottle_fill"}
FORBIDDEN = {"rotary/blender", "rotary/hair_dryer", "rotary/motor_small"}
# legacy role -> (engine presets that could take it over, duration of the comparison)
MIGRATE = {
    "fire_crackle": (["granular/fire", "core/fire_crackle"], 5.0), "vacuum_cleaner": (["rotary/vacuum", "core/vacuum"], 5.0),
    "drill": (["rotary/drill", "core/drill"], 4.0), "chainsaw": (["rotary/chainsaw"], 4.0),
    "helicopter": (["rotary/helicopter"], 5.0), "lawn_mower": (["rotary/lawn_mower"], 5.0),
    "engine": (["rotary/engine_idle", "core/engine_idle"], 5.0), "boiling_water": (["liquids/boiling", "granular/boiling"], 5.0),
    "frying_sizzle": (["granular/frying"], 5.0), "rain_on_window": (["granular/rain_on_window"], 5.0),
    "rain_on_umbrella": (["granular/rain_on_surface"], 5.0), "velcro_rip": (["granular/velcro"], 1.5),
    "keyboard_typing": (["granular/keyboard"], 4.0), "tap_running": (["liquids/tap_running"], 5.0),
    "toilet_flush": (["liquids/toilet_flush"], 5.0), "shower": (["liquids/shower"], 5.0),
    "bath_filling": (["liquids/bathtub"], 5.0), "pouring_water": (["liquids/pour", "core/pouring_water"], 4.0),
    "paper_tear": (["granular/paper_tear"], 1.5), "plastic_bag_rustle": (["granular/plastic_bag"], 2.0),
    "cutlery_clink": (["granular/cutlery", "solids/rattle_cutlery", "core/glass_clink"], 1.5),
    "footsteps_gravel": (["granular/footsteps_gravel", "core/gravel_step"], 4.0),
    "footsteps_snow": (["granular/footsteps_snow", "core/snow_step"], 4.0),
    "footsteps_leaves": (["granular/footsteps_leaves", "core/leaves_step"], 4.0),
    "water_drop": (["liquids/drip_water", "liquids/drip_surface", "core/water_drip"], 1.0),
    "dripping_tap": (["liquids/drip_water", "liquids/drip_surface"], 4.0),
    "splash": (["liquids/splash", "core/splash"], 1.5), "coin_drop": (["solids/drop_coin", "core/coin_drop"], 1.5),
    "knock": (["solids/knock_door", "core/wood_knock"], 0.7), "wind_gust": (["air/wind", "core/wind"], 4.0),
    "brushing_teeth": (["rotary/toothbrush"], 4.0), "paper_rustle": (["granular/paper_crumple", "core/paper_crumple"], 2.0),
    "metal_clang": (["solids/hit_metal_bar", "core/metal_hit"], 0.8), "glass_break": (["solids/break_glass"], 1.6),
    "wood_creak": (["solids/creak_wood"], 2.0), "door_open_creak": (["solids/creak_door"], 2.0),
    "branch_snap": (["solids/snap_stick"], 0.6), "coins_jingle": (["solids/rattle_coins"], 1.5),
    "cup_set_down": (["solids/hit_ceramic_cup", "core/ceramic_clink"], 1.0), "door_slam": (["solids/hit_wood_door", "core/door_slam"], 1.0),
    "washing_machine": (["rotary/washing_machine"], 5.0), "hand_saw": (["granular/sawing"], 3.0),
    "skateboard_roll": (["solids/roll_wheel"], 2.0), "sliding_door": (["solids/slide_drawer"], 1.2),
    "rock_fall": (["granular/rock_fall"], 2.0),
}
AST_OVERRIDE = {"hand_clap": {"Clapping", "Hands"}}
PROMPT_WORDS = {
    "thump": "a thump or thud", "tap": "tapping on a surface", "crushing": "something being crushed",
    "fill": "a bottle filling with liquid", "hiss": "a hiss", "rattle": "something rattling", "squeak_rub": "a squeaky rub",
    "power_tool": "a power tool", "motor": "a small electric motor", "fan": "a mechanical fan", "sand": "sand pouring",
    "spray": "an aerosol spray", "rain_on_surface": "rain on a roof", "hand_clap": "a single hand clap",
    "paper_handle": "handling paper", "plastic_rustle": "a plastic bag rustling", "fire": "a crackling fire",
    "engine": "an engine running", "engine_idle": "an idling engine", "bubbles": "bubbling liquid", "trickle": "water trickling",
    "wind": "wind blowing", "steam": "steam", "zipper": "a zipper", "toothbrush": "an electric toothbrush",
    "coin_roll": "a coin rolling and spinning", "rolling": "something rolling", "scraping": "scraping",
    "crumple": "crumpling", "tear": "tearing", "creak": "a creak", "squeak": "a squeak", "crack": "a crack",
    "knock": "knocking", "glass_clink": "glasses clinking", "drip": "water dripping", "pour": "pouring water",
    "boiling": "boiling water", "frying": "frying food sizzling", "keyboard": "typing on a keyboard", "velcro": "velcro ripping",
    "vacuum": "a vacuum cleaner", "drill": "an electric drill", "chainsaw": "a chainsaw", "helicopter": "a helicopter",
    "lawn_mower": "a lawn mower", "shower": "a shower running", "bathtub": "a bathtub filling", "tap_running": "a tap running",
    "toilet_flush": "a toilet flushing", "splash": "a splash", "metal_hit": "metal being hit", "glass_shatter": "glass shattering",
    "door_creak": "a door creaking", "branch_snap": "a branch snapping", "coins_jingle": "coins jingling",
    "cutlery": "cutlery clinking", "keys_jangle": "keys jangling", "rattle_can": "a can rattling",
    "metal_roll": "a metal can rolling", "marble_ball": "a marble rolling", "drawer": "a drawer sliding",
    "pot_lid": "a pot lid dropping", "plank_drop": "a wooden plank dropping", "stone_drop": "a stone dropping",
    "coin_drop": "a coin dropping", "cardboard": "a cardboard box being hit", "ice": "ice cubes", "rubber": "a rubber ball",
    "engine_rev": "an engine revving", "washing_machine": "a washing machine", "sawing": "sawing wood",
    "skateboard": "a skateboard rolling", "sliding_door": "a sliding door", "cupboard": "a cupboard door",
    "ceramic_hit": "a ceramic cup set down", "slam": "a door slamming", "rock_fall": "rocks falling",
    "paper_crumple": "paper crumpling", "paper_tear": "paper tearing", "rain_on_window": "rain on a window",
    "footsteps_gravel": "footsteps on gravel", "footsteps_snow": "footsteps in snow", "footsteps_leaves": "footsteps on leaves",
    "wood_hit": "wood being hit", "brushing_teeth": "brushing teeth",
}

# -- level sweeps: (preset, class, duration, [(field, keyword, values)]) --------------------
_F = [0.1, 0.2, 0.3, 0.4, 0.6, 1.6, 2.0, 2.5, 3.0]
_S = [0.4, 0.5, 0.6, 0.75, 1.4, 1.7, 2.0, 2.5]
_L = [0.1, 0.2, 0.3, 0.4, 0.6, 1.6, 2.5, 4.0]
LEVEL_SWEEPS = [
    ("solids/hit_wood_table", "wood_hit", 0.8, [("force", "effort", _F), ("size", "size", _S),
                                                 ("tone", "hardness", [0.05, 0.1, 0.2, 0.3, 0.7, 0.8, 0.9, 1.0])]),
    ("solids/drop_coin", "coin_drop", 1.5, [("force", "effort", _F), ("size", "size", _S)]),
    ("solids/scrape_wood", "wood_scrape", 1.5, [("force", "effort", _F), ("size", "size", _S),
                                                 ("rate", "speed", [0.4, 0.5, 0.7, 1.4, 2.0, 2.5])]),
    ("core/wood_knock", "knock", 0.7, [("force", "effort", _F), ("size", "size", _S),
                                       ("tone", "hardness", [0.05, 0.1, 0.3, 0.7, 0.9, 1.0])]),
    ("core/fire_crackle", "fire", 5.0, [("force", "level", _L), ("rate", "rate", [0.3, 0.5, 0.7, 1.4, 2.0, 3.0]),
                                        ("pitch", "pitch", [0.6, 0.7, 0.85, 1.2, 1.4, 1.7]),
                                        ("tone", "tilt", [-9.0, -6.0, -3.0, 3.0, 6.0, 9.0])]),
    ("granular/fire", "fire", 5.0, [("force", "level", _L), ("force", "intensity", [0.1, 0.2, 0.4, 0.7, 1.4, 1.7, 2.0]),
                                    ("rate", "density", [0.25, 0.5, 0.7, 1.4, 2.0, 3.0, 4.0]),
                                    ("size", "size", [0.25, 0.4, 0.6, 1.4, 1.7, 2.0])]),
    ("granular/footsteps_gravel", "footsteps_gravel", 4.0, [("force", "level", _L), ("force", "weight", [0.25, 0.4, 0.6, 1.4, 2.0]),
                                                            ("rate", "pace", [0.4, 0.5, 0.7, 1.4, 2.0, 3.0]),
                                                            ("size", "size", [0.25, 0.4, 0.6, 1.4, 2.0])]),
    ("granular/zipper", "zipper", 1.0, [("force", "level", _L), ("force", "intensity", [0.1, 0.2, 0.4, 0.7, 1.4, 2.0]),
                                        ("size", "size", [0.25, 0.4, 0.6, 1.4, 2.0])]),
    ("liquids/trickle", "trickle", 4.0, [("force", "level", _L), ("rate", "flow", [0.2, 0.3, 0.5, 0.7, 1.4, 2.0, 3.0]),
                                         ("size", "size", [0.3, 0.5, 0.7, 1.4, 2.0, 3.0])]),
    ("liquids/drip_water", "drip", 1.0, [("force", "level", _L), ("rate", "rate", [0.3, 0.5, 0.7, 1.4, 2.0, 3.0]),
                                         ("size", "size", [0.3, 0.5, 0.7, 1.4, 2.0, 3.0])]),
    ("liquids/fill", "fill", 3.0, [("force", "level", _L), ("rate", "flow", [0.3, 0.5, 0.7, 1.4, 2.0, 3.0]),
                                   ("size", "vessel", [0.3, 0.5, 0.7, 1.4, 2.0, 3.0])]),
    ("liquids/bubbles", "bubbles", 3.0, [("force", "level", _L), ("rate", "rate", [0.3, 0.5, 0.7, 1.4, 2.0, 3.0]),
                                         ("size", "size", [0.3, 0.5, 0.7, 1.4, 2.0, 3.0])]),
    ("rotary/fan", "fan", 5.0, [("force", "level", _L), ("force", "load", [0.4, 0.6, 1.4, 2.0]),
                                ("rate", "rpm", [0.5, 0.6, 0.75, 0.85, 1.2, 1.4, 1.6])]),
    ("rotary/engine_rev", "engine_rev", 2.5, [("force", "level", _L), ("force", "load", [0.4, 0.6, 1.4, 2.0]),
                                              ("rate", "rpm", [0.5, 0.6, 0.75, 0.85, 1.2, 1.4, 1.6])]),
    ("air/hiss", "hiss", 3.0, [("force", "pressure", [0.25, 0.35, 0.5, 0.7, 1.4, 2.0, 3.0, 4.0]), ("force", "level", _L),
                               ("size", "size", [0.3, 0.5, 0.7, 1.4, 2.0, 3.0])]),
    ("air/howl", "wind", 5.0, [("force", "speed", [0.3, 0.4, 0.5, 0.7, 1.4, 2.0, 3.0]), ("force", "level", _L)]),
    ("air/spray", "spray", 1.2, [("force", "pressure", [0.25, 0.35, 0.5, 0.7, 1.4, 2.0, 3.0]),
                                 ("size", "size", [0.3, 0.5, 0.7, 1.4, 2.0, 3.0])]),
    ("air/whoosh", None, 1.0, [("force", "speed", [0.3, 0.5, 0.7, 1.4, 2.0, 3.0]), ("size", "size", [0.3, 0.5, 0.7, 1.4, 2.0])]),
]
LEVEL_SEEDS = 8


# -- helpers ------------------------------------------------------------------------------


def _rms(x) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=float) ** 2))) if np.size(x) else 0.0


def _db(v: float) -> float:
    return float(20 * np.log10(max(v, 1e-12)))


def _f(v, nd=3) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    return f"{v:.{nd}f}"


def _key(spec: str, dur: float, extra: str = "") -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{spec}@{dur:g}{extra}")


def _mono(y: np.ndarray, n: int) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    y = y.mean(axis=1) if y.ndim == 2 else y
    return np.r_[y, np.zeros(max(0, n - len(y)))][:n]


def registered(ref: str) -> bool:
    from orb.render import resolve

    return resolve.registered(ref)


def render_spec(spec: str, n: int, seed: int, **kw) -> np.ndarray:
    """One render, stereo as the resolver makes it (before pan / gain / trim)."""
    kind, _, name = spec.partition(":")
    if kind == "engine":
        from orb.render import engines

        y = np.asarray(engines.render(name, n, SR, np.random.default_rng(seed), **kw), dtype=np.float64)
        y = y if y.ndim == 2 else np.stack([y, y], axis=1)
        return y - y.mean(axis=0, keepdims=True)
    if kind == "legacy":
        from orb.render.events import render_event
        from orb.score import Event

        y = np.asarray(render_event(Event(t=0.0, role=name, dur=max(n / SR, 0.25), gain_db=0.0), SR, seed), dtype=np.float64)
        y = y if y.ndim == 2 else np.stack([y, y], axis=1)
        return np.r_[y, np.zeros((max(0, n - len(y)), 2))][:n]
    return np.zeros((n, 2))


def fitted_ids() -> set[str]:
    """Every clip id any fitted preset credits (all engines' fits): kept out of the reference."""
    ids: set[str] = set()
    base = os.path.join(ROOT, "src", "orb", "render", "fits")
    for d, _, fs in os.walk(base):
        for f in fs:
            if f.endswith(".py"):
                with open(os.path.join(d, f), errors="replace") as fh:
                    ids |= set(re.findall(r"clip (\d{2,8})", fh.read()))
    return ids


# -- plan ---------------------------------------------------------------------------------


def ref_for(key: str, store) -> tuple[str | None, str]:
    """(reference class, why none)."""
    def have(c):
        return c if c and store.has(c) else None

    if key in SPECIAL:
        c = SPECIAL[key]
        return (c, "") if have(c) else (None, f"class {c} not in the store")
    if key.startswith("role:"):
        r = key[5:]
        if r in ROLE_NONE:
            return None, ROLE_NONE[r]
        c = ROLE_CLASS.get(r)
        return (c, "") if have(c) else (None, f"class {c} not in the store")
    if key.startswith("legacy:"):
        from orb.eval.refdist import resolve_family

        ref, _, why = resolve_family(key[7:], store)
        return ref, why
    p = key[4:].split("/")
    a = p[0]
    if len(p) == 1:
        if a in BARE_NONE:
            return None, BARE_NONE[a]
        c = BARE.get(a)
        return (c, "") if have(c) else (None, f"class {c} not in the store")
    o, m = p[1], p[2]
    if a in ("hit", "drop", "scrape", "break"):
        for c in (f"{m}_{a}", f"{m}_hit" if a == "drop" else None):
            if have(c):
                return c, ""
        if a == "break" and m == "glass":
            return "glass_shatter", ""
        return None, f"no {m}_{a} class in the store"
    by_action = {"roll": "rolling", "spin": "coin_roll", "squeak": "squeak", "crush": "crushing", "crack": "crack",
                 "rattle": "rattle", "creak": "creak", "tap": "tap", "knock": "knock", "drag": "scraping"}
    c = by_action.get(a)
    if have(c):
        return c, ""
    return None, f"no class for act {a} of {o} {m}"


def style_dur(key: str) -> float:
    from orb.semantics import ACTION_STYLE, NEW_ROLE_STYLE

    if key.startswith("role:"):
        return float(NEW_ROLE_STYLE[key[5:]][3])
    return float(ACTION_STYLE[key[4:].split("/")[0]][1])


def style_gain(key: str) -> float:
    from orb.semantics import ACTION_STYLE, NEW_ROLE_STYLE

    if key.startswith("role:"):
        return float(NEW_ROLE_STYLE[key[5:]][2])
    if key.startswith("legacy:"):
        return 0.0
    return float(ACTION_STYLE[key[4:].split("/")[0]][2])


def plan(stage: str) -> list[dict]:
    from orb.eval.refdist import get_store
    from orb.render import resolve
    from orb.semantics import LEGACY_EXACT

    store = get_store()
    rows = resolve.load_table()
    out = []

    def spec_of(pick) -> str:
        return "silence" if pick.via == resolve.SILENCE else (f"engine:{pick.sound}" if pick.via == resolve.ENGINE
                                                               else f"legacy:{pick.sound}")

    for key, r in rows.items():
        if not key.startswith(("act:", "role:")):
            continue
        rend = []
        if r.candidate:
            rend.append(("cand", f"engine:{r.candidate}"))
        if key.startswith("act:"):
            p = key[4:].split("/")
            a = p[0]
            o = None if len(p) < 2 or p[1] == "-" else p[1]
            m = p[2] if len(p) > 2 else None
            on = p[3] if len(p) > 3 else None
            pick = resolve.chain(a, o, resolve.fill_material(o, m), on, rows)
            now = spec_of(pick)
            now_q = pick.quality
            ex = LEGACY_EXACT.get((a, o, m)) if m else None
            extras = EXTRA_ACT.get(a, []) if len(p) == 1 else []
            if key == "act:hit/-/wood":
                extras = ["solids/hit_wood_table", "solids/hit_wood_plank", "core/wood_knock"]
            if key == "act:rustle/-/paper":
                extras = ["granular/paper_crumple"]
        else:
            role = key[5:]
            now = f"legacy:{r.stand_in}" if r.stand_in else "silence"
            now_q = "nearest" if r.stand_in else "none"
            ex = None
            extras = EXTRA_ROLE.get(role, [])
        rend.append(("now", now))
        if ex and f"legacy:{ex}" != now:
            rend.append(("exact", f"legacy:{ex}"))
        seen = {s for _, s in rend}
        for i, e in enumerate(extras):
            s = f"engine:{e}"
            if s not in seen and registered(e):
                rend.append((f"extra:{i}", s))
                seen.add(s)
        ref, why = ref_for(key, store)
        out.append({"key": key, "status": r.status, "candidate": r.candidate, "stand_in": r.stand_in,
                    "now_quality": now_q, "ref": ref, "why_none": why, "dur": style_dur(key), "gain_db": style_gain(key),
                    "renderers": [{"name": n, "spec": s, "registered": s == "silence" or s.startswith("legacy:")
                                   or registered(s.split(":", 1)[1]),
                                   # the solids package measured its own cells: evidence_solids.tsv decides them
                                   "external": "solids" if (n == "cand" and s.startswith("engine:solids/")
                                                            and len(key[4:].split("/")) >= 3) else ""}
                                  for n, s in rend]})
    for role, (engs, dur) in MIGRATE.items():
        key = f"legacy:{role}"
        rend = [("now", f"legacy:{role}")] + [(f"extra:{i}", f"engine:{e}") for i, e in enumerate(engs) if registered(e)]
        ref, why = ref_for(key, store)
        out.append({"key": key, "status": "migration", "candidate": "", "stand_in": "", "now_quality": "exact",
                    "ref": ref, "why_none": why, "dur": dur, "gain_db": 0.0,
                    "renderers": [{"name": n, "spec": s, "registered": True} for n, s in rend],
                    "missing": [e for e in engs if not registered(e)]})
    os.makedirs(stage, exist_ok=True)
    with open(os.path.join(stage, "plan.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    jobs = {(rr["spec"], a["dur"]) for a in out for rr in a["renderers"] if rr["registered"] and rr["spec"] != "silence"}
    print(f"plan: {len(out)} addresses, {len(jobs)} (renderer, duration) jobs; "
          f"no class: {sum(1 for a in out if not a['ref'])}", flush=True)
    for a in out:
        print(f"  {a['key']:34s} ref={a['ref'] or '-':18s} dur={a['dur']:g} "
              + " ".join(f"{r['name']}={r['spec']}{'' if r['registered'] else '(unregistered)'}" for r in a["renderers"])
              + (f"  [{a['why_none']}]" if not a["ref"] else "") + (f" missing={a['missing']}" if a.get("missing") else ""))
    return out


# -- audio --------------------------------------------------------------------------------


def engine_ranges(spec: str) -> dict:
    """The engine's declared control ranges ({} for engines that declare none: solids, core)."""
    if not spec.startswith("engine:"):
        return {}
    from orb.render import engines

    return dict(getattr(engines.engine(spec[7:].partition("/")[0]), "RANGES", {}) or {})


def vary_values(spec: str) -> tuple[float, float]:
    """The two ends the hygiene check renders at: the engine's declared vary range, else 0 and 2."""
    lo, hi = engine_ranges(spec).get("vary", (0.0, 2.0))
    return float(lo), float(hi)


def check_controls(stage: str) -> list[str]:
    """Every control value the audio and levels phases will pass, against each engine's RANGES."""
    bad = []
    pl = json.load(open(os.path.join(stage, "plan.json")))
    specs = sorted({r["spec"] for a in pl for r in a["renderers"] if r["registered"] and r["spec"].startswith("engine:")})
    for s in specs:
        rg = engine_ranges(s)
        for v in vary_values(s):
            if "vary" in rg and not rg["vary"][0] <= v <= rg["vary"][1]:
                bad.append(f"{s}: hygiene vary={v:g} outside {rg['vary']}")
    for preset, _, _, sweeps in LEVEL_SWEEPS:
        if not registered(preset):
            continue
        rg = engine_ranges(f"engine:{preset}")
        for _, kw, vals in sweeps:
            if kw in rg:
                lo, hi = rg[kw]
                bad += [f"{preset}: level sweep {kw}={v:g} outside [{lo:g}, {hi:g}]" for v in vals if not lo <= v <= hi]
    return bad


def hygiene(spec: str, n: int) -> dict:
    from orb.eval.quality import dc_and_clicks

    h = {"finite": True, "deterministic": True, "clicks": 0, "click_at": [], "dc": 0.0, "edge": 0.0,
         "peak_vary": {}, "guard": [], "vary": "n/a"}
    eng = None
    if spec.startswith("engine:"):
        from orb.render import engines

        eng = engines.engine(spec[7:].partition("/")[0])
    ceiling = getattr(eng, "CEILING", None)
    a = render_spec(spec, n, 7)
    b = render_spec(spec, n, 7)
    h["deterministic"] = bool(np.array_equal(a, b))
    if spec.startswith("engine:"):
        for v in vary_values(spec):
            pk = 0.0
            try:
                for s in range(4):
                    y = render_spec(spec, n, 2000 + s, vary=v)
                    h["finite"] &= bool(np.isfinite(y).all())
                    q = dc_and_clicks(y, SR)
                    if q["n_clicks"]:
                        h["clicks"] += int(q["n_clicks"])
                        h["click_at"].append(f"vary{v:g}/seed{2000 + s}")
                    p = float(np.abs(y).max())
                    pk = max(pk, p)
                    if ceiling and p >= ceiling * (1 - 1e-9):
                        h["guard"].append(f"vary{v:g}/seed{2000 + s}")
                h["peak_vary"][f"{v:g}"] = pk
                h["vary"] = "ok"
            except TypeError:
                h["vary"] = "not a control"
                break
            except ValueError as e:
                h["vary"] = f"rejected: {e}"
                h.setdefault("errors", []).append(f"vary {v:g}: {e}")
    h["ceiling"] = ceiling
    return h


def audio_job(job) -> str:
    spec, dur, stage = job
    k = _key(spec, dur)
    npz, mp = os.path.join(stage, "audio", k + ".npz"), os.path.join(stage, "audio", k + ".json")
    if os.path.exists(npz) and os.path.exists(mp):
        return k
    from orb.eval.quality import dc_and_clicks

    n = max(1, int(dur * SR))
    xs, levels, peaks, clicks, click_at, edges, finite = [], [], [], 0, [], [], True
    try:
        for s in range(N_RENDER):
            y = render_spec(spec, n, 1000 + s)
            finite &= bool(np.isfinite(y).all())
            q = dc_and_clicks(y, SR)
            if q["n_clicks"]:
                clicks += int(q["n_clicks"])
                click_at.append(1000 + s)
            levels.append(_db(_rms(y)))
            peaks.append(float(np.abs(y).max()))
            edges.append(float(max(np.abs(y[0]).max(), np.abs(y[-1]).max())))
            xs.append(_mono(y, n).astype(np.float32))
        hy = hygiene(spec, n) if spec.startswith("engine:") else None
    except Exception as e:  # a failed renderer is a failed row, not a failed run
        with open(mp, "w") as fh:
            json.dump({"spec": spec, "dur": dur, "error": f"{type(e).__name__}: {e}"}, fh)
        np.savez(npz, x=np.zeros((0, n), np.float32))
        print(f"audio {k} FAILED {type(e).__name__}: {e}", flush=True)
        return k
    meta = {"spec": spec, "dur": dur, "levels_db": levels, "peaks": peaks, "clicks": clicks, "click_at": click_at,
            "edges": edges, "finite": finite, "hygiene": hy}
    tmp = npz + ".tmp.npz"
    np.savez(tmp, x=np.stack(xs))
    os.replace(tmp, npz)
    with open(mp, "w") as fh:
        json.dump(meta, fh)
    print(f"audio {k}", flush=True)
    return k


def audio(stage: str, jobs: int) -> None:
    pl = json.load(open(os.path.join(stage, "plan.json")))
    todo = sorted({(r["spec"], a["dur"]) for a in pl for r in a["renderers"]
                   if r["registered"] and r["spec"] != "silence" and not r.get("external")})
    os.makedirs(os.path.join(stage, "audio"), exist_ok=True)
    bad = check_controls(stage)
    with open(os.path.join(stage, "control_check.txt"), "w") as fh:
        fh.write("\n".join(bad) + ("\n" if bad else "none out of range\n"))
    print(f"control check: {len(bad)} out of range" + "".join(f"\n  {b}" for b in bad), flush=True)
    with get_context("fork").Pool(jobs, maxtasksperchild=20) as pool:
        for _ in pool.imap_unordered(audio_job, [(s, d, stage) for s, d in todo]):
            pass
    print(f"audio: {len(todo)} jobs done", flush=True)


# -- embeddings ---------------------------------------------------------------------------


class Embedder:
    """CLAP audio + text and AST, models loaded once; per-clip cache by the audio bytes."""

    def __init__(self, ast: bool = True):
        self.ast_on = ast
        self._clap = self._ast = None
        os.makedirs(EMB_CACHE, exist_ok=True)

    def _load(self):
        import torch

        torch.set_num_threads(min(4, int(os.environ.get("TORCH_THREADS", "4"))))
        from eval_refdist import AST_ID, CLAP_ID
        from transformers import ASTForAudioClassification, AutoFeatureExtractor, ClapModel, ClapProcessor

        if self._clap is None:
            self._clap = (ClapModel.from_pretrained(CLAP_ID).eval(), ClapProcessor.from_pretrained(CLAP_ID))
        if self.ast_on and self._ast is None:
            m = ASTForAudioClassification.from_pretrained(AST_ID).eval()
            self._ast = (m, AutoFeatureExtractor.from_pretrained(AST_ID),
                         [m.config.id2label[i] for i in range(len(m.config.id2label))])

    def text(self, prompts: list[str]) -> np.ndarray:
        import torch

        self._load()
        model, proc = self._clap
        with torch.no_grad():
            t = model.get_text_features(**proc(text=prompts, return_tensors="pt", padding=True))
            t = getattr(t, "pooler_output", t)
            return (t / t.norm(dim=-1, keepdim=True)).numpy()

    def embed(self, clips: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, list[str]]:
        import torch
        from scipy.signal import resample_poly

        from orb.eval.refdist import clip_for_embedding

        keys = [hashlib.sha1(np.ascontiguousarray(x, dtype=np.float32).tobytes()).hexdigest() for x in clips]
        paths = [os.path.join(EMB_CACHE, k + ".npz") for k in keys]
        todo = [i for i, p in enumerate(paths) if not os.path.exists(p)]
        if not self.ast_on:
            todo = [i for i in range(len(paths)) if i in set(todo)]
        if todo:
            self._load()
            xs = [clip_for_embedding(clips[i], SR) for i in todo]
            model, proc = self._clap
            with torch.no_grad():
                C = []
                for i in range(0, len(xs), 8):
                    e = model.get_audio_features(**proc(audio=xs[i : i + 8], sampling_rate=SR, return_tensors="pt"))
                    e = getattr(e, "pooler_output", e)
                    C.append((e / e.norm(dim=-1, keepdim=True)).numpy())
                C = np.concatenate(C).astype(np.float32)
                if self.ast_on:
                    am, fe, labels = self._ast
                    A, T = [], []
                    for i in range(0, len(xs), 8):
                        batch = [resample_poly(x, 1, 3).astype("float32") for x in xs[i : i + 8]]
                        pooled = am.audio_spectrogram_transformer(**fe(batch, sampling_rate=16000, return_tensors="pt")).pooler_output
                        A.append(pooled.numpy())
                        T += [labels[j] for j in am.classifier(pooled).numpy().argmax(axis=1)]
                    A = np.concatenate(A).astype(np.float32)
                else:
                    A, T = np.zeros((len(xs), 768), np.float32), [""] * len(xs)
            for j, i in enumerate(todo):
                np.savez(paths[i], C=C[j], A=A[j], top=np.array(T[j]))
        C, A, T = [], [], []
        for p in paths:
            with np.load(p) as z:
                C.append(z["C"])
                A.append(z["A"])
                T.append(str(z["top"]))
        return np.stack(C), np.stack(A), T


# -- score --------------------------------------------------------------------------------


def excluding_store(exclude: set[str]):
    """The refdist store with every fitted clip removed from every class (floors and
    ceilings stay the full classes': calibration constants)."""
    from orb.eval.refdist import get_store

    base = get_store()
    st = copy.copy(base)
    st.index = copy.deepcopy(base.index)
    st._refs = {}
    st.n_excluded = {}
    for name, e in st.index["classes"].items():
        keep = [c for c in e["clips"] if not (base.clips[c]["key"].startswith("fsd:")
                                              and base.clips[c]["key"][4:] in exclude)]
        st.n_excluded[name] = len(e["clips"]) - len(keep)
        if len(keep) >= 6:
            e["clips"], e["n_clips"] = keep, len(keep)
        else:
            st.n_excluded[name] = -st.n_excluded[name]  # too few left: the full class is kept (said in the note)
    return st


def real_audio(store, ref: str, k: int) -> list[np.ndarray]:
    from orb.fit import segment

    e = store.info(ref)
    seen, pick = set(), []
    for c in e["clips"]:
        g = store.clips[c].get("group")
        if g not in seen:
            pick.append(c)
            seen.add(g)
    for c in e["clips"]:
        if len(pick) >= k:
            break
        if c not in pick:
            pick.append(c)
    out = []
    n = int(REAL_DUR * SR)
    for c in pick[:k]:
        try:
            x = segment.load(store.clips[c]["path"], SR)
        except Exception:
            continue
        if e["kind"] == "bed" and len(x) > n:
            s = (len(x) - n) // 2
            x = x[s : s + n]
        else:
            x = x[:n]
        out.append((0.1 * x / (_rms(x) + 1e-12)).astype(np.float32))
    return out


def hiss_db(x: np.ndarray) -> float:
    from orb.fit import liquids as fl

    return float(fl.floor_db(fl.groups(fl.stft_power(np.asarray(x, dtype=float)))))


def _share(labels, want) -> float:
    return float(np.mean([t in want for t in labels])) if len(labels) else float("nan")


class Scorer:
    def __init__(self, stage: str, refs: list[str]):
        from orb.eval.refdist import get_store
        from orb.eval.refmap import REF_CLASSES

        self.stage = stage
        self.excl = fitted_ids()
        self.store = excluding_store(self.excl)
        self.full = get_store()
        self.emb = Embedder(ast=True)
        self.refs = sorted(set(r for r in refs if r))
        self.ast_sets = {r: AST_OVERRIDE.get(r) or (set(REF_CLASSES[r].ast) if r in REF_CLASSES else set()) for r in self.refs}
        self.prompts = [f"the sound of {PROMPT_WORDS.get(r, r.replace('_', ' '))}" for r in self.refs]
        self.T = self.emb.text(self.prompts)
        E = self.full.embeddings()
        labels = json.load(open(os.path.join(self.full.cache, "ast_labels.json")))
        self.labels = labels if isinstance(labels, list) else labels.get("labels", labels)
        self.realE, self.real = E, {}
        self._scores: dict = {}

    def clap_top(self, C: np.ndarray) -> list[str]:
        return [self.refs[i] for i in (C @ self.T.T).argmax(axis=1)]

    def real_stats(self, ref: str) -> dict:
        if ref in self.real:
            return self.real[ref]
        e = self.store.info(ref)
        ii = e["clips"]
        C = self.realE["clap"][ii].astype(np.float32)
        top = self.clap_top(C)
        ast_top = []
        if "probs" in self.realE:
            P = self.realE["probs"][ii].astype(np.float32)
            ok = np.isfinite(P).all(axis=1)  # a clip with no AST row is left out, never read as label 0 ("Speech")
            ast_top = [self.labels[j] for j in P[ok].argmax(axis=1)]
        r = {"n": len(ii), "clap": _share(top, {ref}), "ast": _share(ast_top, self.ast_sets[ref]) if ast_top else None,
             "ast_n": len(ast_top), "ast_missing": len(ii) - len(ast_top),
             "clap_labels": Counter(top), "kind": e["kind"]}
        if e["kind"] == "bed":
            xs = real_audio(self.store, ref, N_REAL_AUDIO)
            h = [hiss_db(x) for x in xs]
            med = float(np.median(h)) if h else float("nan")
            r["hiss"] = {"median": med, "p90dev": float(np.percentile(np.abs(np.array(h) - med), 90)) if h else float("nan"),
                         "n": len(h)}
        self.real[ref] = r
        return r

    def load(self, spec: str, dur: float):
        k = _key(spec, dur)
        z = np.load(os.path.join(self.stage, "audio", k + ".npz"))["x"]
        meta = json.load(open(os.path.join(self.stage, "audio", k + ".json")))
        return list(z), meta

    def score(self, spec: str, dur: float, ref: str | None) -> dict:
        ck = (spec, dur, ref)
        if ck in self._scores:
            return self._scores[ck]
        from orb.eval.refdist import clip_features

        xs, meta = self.load(spec, dur)
        if meta.get("error"):
            out = {"spec": spec, "dur": dur, "ref": ref, "n": 0, "meta": meta, "error": meta["error"]}
            self._scores[ck] = out
            return out
        C, A, ast_top = self.emb.embed(xs)
        out = {"spec": spec, "dur": dur, "ref": ref, "n": len(xs), "meta": meta,
               "level_db": float(np.median(meta["levels_db"])), "peak": float(np.max(meta["peaks"]))}
        ctop = self.clap_top(C)
        out["clap_labels"] = dict(Counter(ctop))
        out["ast_top"] = Counter(ast_top).most_common(3)
        if ref:
            rs = self.real_stats(ref)
            kind = self.store.info(ref)["kind"]
            out["clap"] = _share(ctop, {ref})
            out["ast"] = _share(ast_top, self.ast_sets[ref])
            wrong = Counter(t for t in ctop if t != ref)
            conf = wrong.most_common(1)[0] if wrong else None
            out["confused"] = [conf[0], conf[1] / len(ctop)] if conf else None
            out["confused_real"] = (rs["clap_labels"].get(conf[0], 0) / max(rs["n"], 1)) if conf else None
            fs, floor = [], None
            for s in range(len(xs) // SET):
                jj = list(range(s * SET, (s + 1) * SET))
                X = np.concatenate([clip_features(np.asarray(xs[j], dtype=float), SR, kind) for j in jj])
                if not len(X):
                    continue
                r = self.store.score(ref, X, n_clips=SET, E={"clap": C[jj], "ast": A[jj]})
                if r.get("fused") is not None:
                    fs.append(float(r["fused"]))
                    floor = float(r["fused_real"])
            out["fused_sets"] = fs
            out["fused"] = float(np.median(fs)) if fs else None
            out["floor"] = floor
            out["ratio"] = out["fused"] / floor if out["fused"] is not None and floor else None
            if kind == "bed" and rs.get("hiss"):
                h = float(np.median([hiss_db(x) for x in xs]))
                lim = max(HISS_MIN_DB, rs["hiss"]["p90dev"])
                out["hiss"] = {"render": h, "real": rs["hiss"]["median"], "excess": h - rs["hiss"]["median"], "limit": lim,
                               "ok": bool(h - rs["hiss"]["median"] <= lim)}
        self._scores[ck] = out
        return out


def hygiene_verdict(o: dict, gain_db: float) -> str:
    m = o["meta"]
    why = []
    if not m["finite"]:
        why.append("non-finite")
    if m["clicks"]:
        why.append(f"clicks {m['clicks']} (seeds {m['click_at'][:3]})")
    if max(m["edges"]) > 1e-3:
        why.append(f"edge sample {max(m['edges']):.2g}")
    pk_out = o["peak"] * 10 ** (gain_db / 20)
    if pk_out > 1.0:
        why.append(f"peak {pk_out:.2f} at the style gain {gain_db:g} dB")
    h = m.get("hygiene")
    if h:
        if not h["finite"]:
            why.append("non-finite at vary 0 / 2")
        if not h["deterministic"]:
            why.append("not deterministic")
        if h["clicks"]:
            why.append(f"clicks {h['clicks']} at {', '.join(h['click_at'][:3])}")
        if h["guard"]:
            why.append(f"ceiling guard engaged ({', '.join(h['guard'][:3])})")
        if h.get("errors"):
            why.append("rejected control: " + "; ".join(h["errors"][:2]))
        cl = h.get("ceiling")
        if cl and any(p >= cl * (1 - 1e-9) for p in m["peaks"]):
            why.append("ceiling guard engaged on table renders")
        for v, p in h["peak_vary"].items():
            if p * 10 ** (gain_db / 20) > 1.0:
                why.append(f"peak {p:.2f} at vary {v}")
    if o.get("hiss") and not o["hiss"]["ok"]:
        why.append(f"hiss: floor {o['hiss']['excess']:+.1f} dB over real (limit {o['hiss']['limit']:.1f})")
    return "ok" if not why else "fail:" + "; ".join(why)


def tier_of(o: dict, rs: dict | None, hyg: str) -> tuple[str, dict]:
    if hyg != "ok":
        return "F", {}
    if not rs or o.get("fused") is None:
        return "C", {}
    judge_ok = o["clap"] >= rs["clap"] - TIER["judge_pts"]
    ast_ok = rs["ast"] is not None and o["ast"] >= rs["ast"] - TIER["judge_pts"]
    conf_ok = o["confused"] is None or (o["confused_real"] is not None and o["confused"][1] <= o["confused_real"])
    if o["ratio"] is not None and o["ratio"] <= TIER["a_ratio"] and judge_ok and ast_ok:
        return "A", {"judge_ok": judge_ok, "ast_ok": ast_ok, "conf_ok": conf_ok}
    if o["fused"] < TIER["b_fused"] and conf_ok:
        return "B", {"judge_ok": judge_ok, "ast_ok": ast_ok, "conf_ok": conf_ok}
    return "C", {"judge_ok": judge_ok, "ast_ok": ast_ok, "conf_ok": conf_ok}


def choose(addr: dict, res: list[dict]) -> tuple[str | None, str]:
    """The renderer the address should play, and why.

    An engine renderer is chosen when its hygiene is ok, it is tier A or B (tier C only
    under the no-incumbent rule), it is closer to real than what plays now (fused) and
    not worse on either judge; the closest of those wins. Otherwise what plays now stays.
    """
    now = next((r for r in res if r["name"] == "now"), None)
    if not addr["ref"]:
        return "now", "no reference class: " + addr["why_none"]
    ok, why = [], []
    for r in res:
        if not r["spec"].startswith("engine:") or r.get("fused") is None:
            continue
        p = r["spec"][7:]
        if p in FORBIDDEN:
            why.append(f"{p}: forbidden until fixed and proved")
            continue
        allowed = ("A", "B", "C") if addr["key"] in NO_INCUMBENT_RULE else ("A", "B")
        if r["tier"] not in allowed:
            why.append(f"{p}: tier {r['tier']}" + (f" ({r['hygiene']})" if r["tier"] == "F" else ""))
            continue
        # the no-incumbent rule lowers the tier bar only: the preset must still be
        # closer to real than the role's stand-in (BRIEF: "a weak right sound beats a wrong one")
        if now and now.get("fused") is not None:
            if not r["fused"] < now["fused"]:
                why.append(f"{p}: not closer than now ({r['fused']:.3f} vs {now['fused']:.3f})")
                continue
            if r["clap"] < now["clap"] or (r["ast"] is not None and now.get("ast") is not None and r["ast"] < now["ast"]):
                why.append(f"{p}: worse on a judge than now")
                continue
        ok.append(r)
    if ok:
        best = min(ok, key=lambda r: r["fused"])
        return best["name"], f"{best['spec'][7:]} tier {best['tier']}"
    return "now", "; ".join(why) if why else "no engine renderer measured"


def score(stage: str, out_path: str | None, noise_log: str | None) -> None:
    pl = json.load(open(os.path.join(stage, "plan.json")))
    noise_ok = ("targets: OK" in open(noise_log).read()) if noise_log else None
    sc = Scorer(stage, [a["ref"] for a in pl] + [s[1] for s in LEVEL_SWEEPS])
    results = []
    for a in pl:
        res = []
        rs = sc.real_stats(a["ref"]) if a["ref"] else None
        for rr in a["renderers"]:
            r = {"name": rr["name"], "spec": rr["spec"], "registered": rr["registered"]}
            if rr.get("external"):
                r.update({"fused": None, "tier": "ext", "hygiene": "-", "clap": None, "ast": None,
                          "external": rr["external"]})
                res.append(r)
                continue
            if rr["spec"] == "silence" or not rr["registered"]:
                r.update({"fused": None, "tier": "-", "hygiene": "-", "clap": None, "ast": None})
                res.append(r)
                continue
            o = sc.score(rr["spec"], a["dur"], a["ref"])
            if o.get("error"):
                r.update({"fused": None, "tier": "F", "hygiene": "fail:render error: " + o["error"], "clap": None, "ast": None})
                res.append(r)
                continue
            r.update({k: o.get(k) for k in ("fused", "floor", "ratio", "clap", "ast", "confused", "confused_real",
                                            "fused_sets", "level_db", "peak", "hiss", "clap_labels", "ast_top")})
            r["hygiene"] = hygiene_verdict(o, a["gain_db"])
            if noise_ok is False and r["hygiene"] == "ok":
                r["hygiene"] = "fail:eval_noise not OK"
            r["tier"], r["checks"] = tier_of(r, rs, r["hygiene"])
            res.append(r)
        chosen, why = choose(a, res)
        results.append({**a, "real": {k: v for k, v in (rs or {}).items() if k != "clap_labels"} if rs else None,
                        "results": res, "chosen": chosen, "why": why,
                        "n_ref": int(sc.store.info(a["ref"])["n_clips"]) if a["ref"] else None,
                        "n_excluded": sc.store.n_excluded.get(a["ref"]) if a["ref"] else None})
        c = next((r for r in res if r["name"] == chosen), None)
        print(f"{a['key']:34s} {a['ref'] or '-':16s} chosen {chosen} ({c['spec'] if c else '-'}) {why}", flush=True)
    out_path = out_path or os.path.join(stage, "evidence_roles.tsv")
    write_table(results, out_path)
    with open(os.path.splitext(out_path)[0] + ".json", "w") as fh:
        json.dump(results, fh, indent=1, default=lambda v: float(v) if isinstance(v, (np.floating,)) else str(v))
    print(f"score: {len(results)} addresses -> {out_path}", flush=True)


def write_table(results: list[dict], path: str) -> None:
    from orb.eval.refmap import REF_CLASSES

    lines = ["\t".join(COLS)]
    for a in results:
        now = next((r for r in a["results"] if r["name"] == "now"), None)
        rs = a["real"] or {}
        if a["ref"]:
            rc = REF_CLASSES.get(a["ref"])
            lab = "+".join(rc.fsd) if rc and rc.fsd else ("esc:" + "+".join(rc.esc) if rc and rc.esc else "curated ids")
            ex = a["n_excluded"]
            ref_cls = f"{a['ref']} ({lab}; fit clips excluded: {abs(ex) if ex is not None else 0}{' (too few left: full class)' if ex and ex < 0 else ''})"
        else:
            ref_cls = "none: " + a["why_none"]
        for r in a["results"]:
            spec = r["spec"]
            eng = spec[7:].split("/")[0] if spec.startswith("engine:") else ("legacy" if spec.startswith("legacy:") else "silence")
            conf = f"{r['confused'][0]} {r['confused'][1]:.2f}" if r.get("confused") else "-"
            note = []
            note.append(f"renders {spec}")
            if r.get("fused_sets"):
                note.append("fused per set " + "/".join(_f(v) for v in r["fused_sets"]))
            if r.get("ast") is not None:
                note.append(f"AST judge {_f(r['ast'], 2)} vs real {_f(rs.get('ast'), 2)}")
            if rs.get("ast_missing"):
                note.append(f"AST-UNCHECKED {rs['ast_missing']}/{rs['n']} real clips have no AST score "
                            f"(real AST share from {rs.get('ast_n', 0)} clips)" if rs.get("ast_n")
                            else f"AST-UNCHECKED: none of the {rs['n']} real clips has an AST score")
            if r.get("confused") and r.get("confused_real") is not None:
                note.append(f"real clips on '{r['confused'][0]}' {_f(r['confused_real'], 2)}")
            if r.get("hiss"):
                note.append(f"hiss floor {r['hiss']['render']:.1f} dB vs real {r['hiss']['real']:.1f} (limit +{r['hiss']['limit']:.1f})")
            if not r["registered"]:
                note.append("preset not registered in this build")
            if r.get("external"):
                note.append("not re-measured here: decided by the solids package's evidence_solids.tsv")
            if r["name"] == "now":
                note.append(f"quality now {a['now_quality']}")
            if r["name"] == a["chosen"]:
                note.append("choice: " + a["why"])
            if r["name"] == "cand" and a["chosen"] != "cand":
                note.append("stays candidate: " + a["why"])
            best = "yes" if r["name"] == a["chosen"] else "-"
            lines.append("\t".join([
                eng, a["key"], "all", ref_cls, str(a["n_ref"] or "-"), str(N_RENDER if spec != "silence" else 0),
                _f(r.get("fused")), _f(r.get("floor")), _f(r.get("ratio"), 2), _f(r.get("clap"), 2), _f(rs.get("clap"), 2),
                conf, _f(r.get("level_db"), 1), _f(r.get("peak")), r.get("hygiene", "-"),
                now["spec"] if now else "-", _f(now.get("fused")) if now else "-", _f(now.get("clap"), 2) if now else "-",
                r.get("tier", "-"), best, " | ".join(note).replace("\t", " "), r["name"], best]))
    lines.append("\t".join(["-", "act", "all", "none: act is the role every action address carries, not a sound", "-", "0",
                            "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-",
                            "measured through its act: addresses (the rows above)", "-", "-"]))
    lines.append("\t".join(["silence", "unknown", "all", "none: an unknown event renders silence by design", "-", "0",
                            "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-",
                            "unknown:<kind> resolves to silence at quality none (nothing to measure)", "now", "yes"]))
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


# -- levels -------------------------------------------------------------------------------


def level_job(job) -> str:
    preset, dur, kw, val, stage = job
    k = _key(f"engine:{preset}", dur, f"_{kw}={val:g}" if kw else "")
    p = os.path.join(stage, "levels", k + ".npz")
    if os.path.exists(p):
        return k
    from orb.eval.quality import dc_and_clicks

    n = max(1, int(dur * SR))
    xs, lv, pk, clicks, err = [], [], [], 0, ""
    try:
        for s in range(LEVEL_SEEDS):
            y = render_spec(f"engine:{preset}", n, 1000 + s, **({kw: val} if kw else {}))
            clicks += int(dc_and_clicks(y, SR)["n_clicks"])
            lv.append(_db(_rms(y)))
            pk.append(float(np.abs(y).max()))
            xs.append(_mono(y, n).astype(np.float32))
    except (TypeError, ValueError, KeyError) as e:
        err = f"{type(e).__name__}: {e}"
    np.savez(p, x=np.stack(xs) if xs and not err else np.zeros((0, n), np.float32), lv=np.array(lv), pk=np.array(pk),
             clicks=clicks, err=np.array(err))
    return k


def _centroid(xs) -> float:
    P = np.mean([np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2 for x in xs], axis=0)
    f = np.fft.rfftfreq(len(xs[0]), 1 / SR)
    return float(np.sum(f * P) / (np.sum(P) + 1e-20))


def levels(stage: str, jobs: int, out_path: str | None) -> None:
    os.makedirs(os.path.join(stage, "levels"), exist_ok=True)
    todo = []
    for preset, ref, dur, sweeps in LEVEL_SWEEPS:
        if not registered(preset):
            print(f"levels: {preset} not registered, skipped", flush=True)
            continue
        todo.append((preset, dur, None, 0.0, stage))
        for _, kw, vals in sweeps:
            todo += [(preset, dur, kw, float(v), stage) for v in vals]
    with get_context("fork").Pool(jobs, maxtasksperchild=40) as pool:
        for _ in pool.imap_unordered(level_job, todo):
            pass
    pl = json.load(open(os.path.join(stage, "plan.json")))
    sc = Scorer(stage, [a["ref"] for a in pl] + [s[1] for s in LEVEL_SWEEPS])
    from orb.eval.refdist import clip_features

    rows, out = [], []
    for preset, ref, dur, sweeps in LEVEL_SWEEPS:
        if not registered(preset):
            continue

        def get(kw, v):
            z = np.load(os.path.join(stage, "levels", _key(f"engine:{preset}", dur, f"_{kw}={v:g}" if kw else "") + ".npz"))
            return list(z["x"]), z["lv"], z["pk"], int(z["clicks"]), str(z["err"])

        def measure(xs):
            if not ref or not xs:
                return None, None
            C, A, _ = sc.emb.embed(xs)
            kind = sc.store.info(ref)["kind"]
            X = np.concatenate([clip_features(np.asarray(x, dtype=float), SR, kind) for x in xs])
            r = sc.store.score(ref, X, n_clips=len(xs), E={"clap": C, "ast": A})
            return r.get("fused"), _share(sc.clap_top(C), {ref})

        x0, lv0, pk0, _, _ = get(None, 0.0)
        c0 = _centroid(x0)
        f0, j0 = measure(x0)
        rs = sc.real_stats(ref) if ref else None
        rows.append([preset, ref or "-", "-", "default", "-", f"{np.median(lv0):.1f}", "0.0", "0.00", _f(f0), _f(j0, 2),
                     _f(rs["clap"], 2) if rs else "-", f"{np.max(pk0):.3f}", "0"])
        for field, kw, vals in sweeps:
            for v in vals:
                xs, lv, pk, cl, err = get(kw, float(v))
                if err:
                    rows.append([preset, ref or "-", field, kw, f"{v:g}", "-", "-", "-", "-", "-", "-", "-", err])
                    continue
                fu, jd = measure(xs)
                d = float(np.median(lv) - np.median(lv0))
                oc = float(np.log2(max(_centroid(xs), 1.0) / max(c0, 1.0)))
                o = {"preset": preset, "ref": ref, "field": field, "kw": kw, "value": v, "db": d, "oct": oc, "fused": fu,
                     "judge": jd, "fused_default": f0, "judge_default": j0, "peak": float(np.max(pk)), "clicks": cl}
                out.append(o)
                rows.append([preset, ref or "-", field, kw, f"{v:g}", f"{np.median(lv):.1f}", f"{d:+.1f}", f"{oc:+.2f}",
                             _f(fu), _f(jd, 2), _f(rs["clap"], 2) if rs else "-", f"{np.max(pk):.3f}", str(cl)])
        print(f"levels {preset} done", flush=True)
    out_path = out_path or os.path.join(stage, "levels.tsv")
    with open(out_path, "w") as fh:
        fh.write("\t".join(["preset", "ref_class", "field", "keyword", "value", "level_db", "db_vs_default", "centroid_oct",
                            "fused", "judge", "judge_real", "peak", "clicks_or_error"]) + "\n")
        for r in rows:
            fh.write("\t".join(r) + "\n")
    with open(os.path.splitext(out_path)[0] + ".json", "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(f"levels -> {out_path}", flush=True)


# -- listening set ------------------------------------------------------------------------


def _wav(path: str, x: np.ndarray) -> None:
    from scipy.io import wavfile

    y = np.asarray(x, dtype=np.float64)
    r = _rms(y)
    y = 0.05 * y / (r + 1e-12) if r > 0 else y
    pk = float(np.abs(y).max()) if y.size else 0.0
    if pk > 0.99:
        y *= 0.99 / pk
    wavfile.write(path, SR, y.astype(np.float32))


def listen(stage: str, listen_dir: str, picks: str | None) -> None:
    """For each address whose choice is an engine renderer (or the --picks file says so):
    the new render (3 seeds), what played before (3 seeds), 3 real clips; and the level
    sets of the first 10 level presets (vlow..vhigh as LEVEL_CONTROLS maps them)."""
    from orb.eval.refdist import get_store

    ev = json.load(open(os.path.join(stage, "evidence_roles.json")))
    want = json.load(open(picks)) if picks else {}
    st = get_store()
    os.makedirs(listen_dir, exist_ok=True)
    n_done = 0
    for a in ev:
        name = want.get(a["key"], a["chosen"])
        new = next((r for r in a["results"] if r["name"] == name), None)
        if not new or not new["spec"].startswith("engine:"):
            continue
        d = os.path.join(listen_dir, a["key"].replace(":", "_").replace("/", "_"))
        os.makedirs(d, exist_ok=True)
        n = max(1, int(a["dur"] * SR))
        now = next((r for r in a["results"] if r["name"] == "now"), None)
        for s in range(3):
            _wav(os.path.join(d, f"new_{new['spec'][7:].replace('/', '-')}_seed{1000 + s}.wav"), render_spec(new["spec"], n, 1000 + s))
            if now and now["spec"] != "silence":
                _wav(os.path.join(d, f"before_{now['spec'].replace(':', '-')}_seed{1000 + s}.wav"), render_spec(now["spec"], n, 1000 + s))
        if a["ref"]:
            for i, x in enumerate(real_audio(st, a["ref"], 3)):
                _wav(os.path.join(d, f"real_{a['ref']}_{i}.wav"), x)
        n_done += 1
    lev = os.path.join(listen_dir, "levels")
    os.makedirs(lev, exist_ok=True)
    picks_lv = json.load(open(os.path.join(stage, "level_map.json"))) if os.path.exists(os.path.join(stage, "level_map.json")) else {}
    for preset, ref, dur, sweeps in LEVEL_SWEEPS[:12]:
        if not registered(preset) or preset not in picks_lv:
            continue
        n = max(1, int(dur * SR))
        for field, (kw, m) in picks_lv[preset].items():
            for lvl in ("vlow", "low", "normal", "high", "vhigh"):
                kws = {} if lvl == "normal" else {kw: m[lvl]}
                y = render_spec(f"engine:{preset}", n, 1000, **kws)
                from scipy.io import wavfile  # level sets keep their level: one gain for the whole set

                wavfile.write(os.path.join(lev, f"{preset.replace('/', '-')}_{field}_{lvl}.wav"), SR,
                              (0.25 * _mono(y, n)).astype(np.float32))
    print(f"listen: {n_done} addresses -> {listen_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=("plan", "audio", "score", "levels", "listen"))
    ap.add_argument("--stage", required=True)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--out", default=None)
    ap.add_argument("--noise-log", default=None)
    ap.add_argument("--listen", default=None)
    ap.add_argument("--picks", default=None)
    a = ap.parse_args()
    if a.phase == "plan":
        plan(a.stage)
    elif a.phase == "audio":
        audio(a.stage, a.jobs)
    elif a.phase == "score":
        score(a.stage, a.out, a.noise_log)
    elif a.phase == "levels":
        levels(a.stage, a.jobs, a.out)
    else:
        listen(a.stage, a.listen, a.picks)


if __name__ == "__main__":
    main()
