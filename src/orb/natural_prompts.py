"""Natural prompts: intents for writers to put into real words (P14 1d).

The template generator (`orb.freetext`) says every intent with its own phrase
tables, so the planner only ever saw prompts it wrote itself. This module
samples the same `Intent`s, describes each one in plain glosses for a writer
(a person or a model) who writes the request the way a real user would, and
checks what comes back. The label is never written by hand: it is built at
build time from the stored (intent, text) pair with `freetext.label`, so it is
exactly the label the template path gives the same intent with the same words.

Files (one batch = 400 rows):

* ``batch_NNNN.jsonl``  what the writer sees: id, style card, sounds by gloss
  with counts, loudness, length, side and order, background, mood, length of
  the clip, place, purpose, things to mention that ORB cannot make, and what
  the text must not say;
* ``key_NNNN.jsonl``    the machine intent and its classes (never shown);
* ``out_NNNN.jsonl``    the writer's answer, ``{"id", "text"}`` per row.

`check_text` rejects a text that says something its intent does not hold: a
place the intent has not, a distance on the wrong sound, a sound it does not
have, a number that is not one of its counts or its length, an unknown sound
that would put a different sound in, a mood word against its mood.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import freetext as ft
from .freetext import COUNTABLE, CONTINUOUS, Intent, Item, compose, n_events
from .grammar import MAX_EVENTS, MOODS, NO_BED, TEXTURES, Spec
from .phrase_stems import may_say, roles_named
from .spacewords import FAR, NEAR, VERY_FAR, _role_words, read_space
from .unknowns import find_unknowns

# -- glosses: one plain line per thing, for the writer and the reader ----------

ROLE_GLOSS: dict[str, str] = {
    "whoosh": "air rushing past as something swoops by",
    "impact": "a dull thud of something solid hitting hard",
    "ui_pop": "a bubbly little pop from an app button",
    "riser": "a rising sound that builds up toward a hit",
    "swell": "a shimmering pad that fades in and blooms",
    "click": "a crisp button click",
    "bell": "a pleasant notification chime",
    "sub_drop": "a deep bass boom that drops away",
    "glitch": "a digital stutter like a broken signal",
    "noise_sweep": "filtered white noise sweeping up or down",
    "thunder": "a thunderclap rolling across the sky",
    "door_slam": "a door slammed shut hard",
    "knock": "knuckles rapping on a door",
    "footsteps": "a person's footsteps on a hard floor",
    "water_drop": "single drops of water plinking",
    "explosion": "an explosion with a rumbling blast",
    "bird_chirp": "small songbirds chirping",
    "crickets": "crickets chirping in the grass",
    "wave_crash": "a sea wave rolling in and breaking",
    "wind_gust": "one gust of wind that comes and goes",
    "splash": "something splashing into water",
    "frog": "a frog croaking",
    "owl": "an owl hooting",
    "glass_break": "a pane of glass shattering",
    "clock_tick": "a clock ticking steadily",
    "phone_ring": "a telephone ringing",
    "keyboard_typing": "fingers typing on a computer keyboard",
    "mouse_click": "the button of a computer mouse clicked",
    "camera_shutter": "a camera shutter snapping a photo",
    "paper_rustle": "sheets of paper rustling and crinkling",
    "cork_pop": "a cork popping out of a champagne bottle",
    "coin_drop": "coins dropping onto a table",
    "metal_clang": "a metal clang like a struck pipe",
    "wood_creak": "old wood creaking under weight",
    "heartbeat": "a heart thumping steadily",
    "applause": "an audience clapping",
    "pouring_water": "water being poured into a glass",
    "can_opening": "a drink can being cracked open",
    "clock_alarm": "an alarm clock going off",
    "punch": "a punch from a fist",
    "sword_clash": "steel blades clashing",
    "gunshot": "a pistol firing",
    "car_horn": "a car horn honking",
    "siren": "an emergency siren wailing",
    "engine": "a car engine running and revving",
    "church_bell": "a church bell tolling",
    "fireworks": "fireworks bursting in the sky",
    "toilet_flush": "a toilet being flushed",
    "vacuum_cleaner": "a vacuum cleaner running",
    "washing_machine": "a washing machine churning",
    "brushing_teeth": "a toothbrush scrubbing teeth at the sink",
    "hooves": "hooves of a galloping horse",
    "bow_shot": "an arrow loosed from a bowstring",
    "arrow_hit": "an arrow thunking into a target",
    "gun_reload": "a gun being reloaded and racked",
    "shell_drop": "spent brass shell casings clinking on the floor",
    "sword_draw": "a sword pulled from its sheath",
    "chest_open": "the lid of a wooden treasure chest lifting open",
    "lever_pull": "a mechanical lever pulled down",
    "body_fall": "a body falling to the ground",
    "landing": "feet landing after a jump",
    "doorbell": "a doorbell ringing",
    "scissors_cut": "scissors snipping",
    "tape_pull": "packing tape pulled off the roll",
    "plastic_bag_rustle": "a plastic bag crinkling",
    "phone_vibrate": "a mobile phone vibrating on a table",
    "light_switch": "a light switch flicked",
    "book_close": "a book shutting",
    "dripping_tap": "a leaky faucet dripping",
    "tap_running": "a faucet left running into the sink",
    "boiling_water": "a pot of water at a rolling boil",
    "rain_on_window": "rain pattering on a window",
    "rain_on_umbrella": "raindrops tapping on an umbrella",
    "bath_filling": "a bathtub filling up",
    "shower": "a shower spraying water",
    "footsteps_gravel": "footsteps crunching on gravel",
    "footsteps_snow": "boots crunching through snow",
    "footsteps_wood": "footsteps on wooden floorboards",
    "footsteps_leaves": "walking through dry leaves",
    "footsteps_metal": "footsteps clanging on a metal catwalk",
    "footsteps_water": "footsteps splashing through puddles",
    "branch_snap": "a twig snapping underfoot",
    "rock_fall": "rocks tumbling down a slope",
    "fire_crackle": "logs crackling and popping in a fire",
    "frying_sizzle": "food sizzling in a hot pan",
    "cutlery_clink": "forks and knives clinking on plates",
    "chopping": "a knife chopping on a cutting board",
    "microwave_beep": "a microwave beeping when it is done",
    "cup_set_down": "a mug set down on a table",
    "cabinet_close": "a cupboard door bumping shut",
    "bottle_open_fizz": "a fizzy bottle cap twisted off with a hiss",
    "car_door": "a car door shutting",
    "car_pass": "a car driving past",
    "bicycle_bell": "the bell on a bicycle",
    "drill": "an electric drill whirring",
    "hammer_nail": "a hammer driving in nails",
    "lawn_mower": "a lawn mower running",
    "traffic_light_beep": "a pedestrian crossing signal beeping",
    "velcro_rip": "a velcro strap ripped apart",
    "paper_tear": "a sheet of paper being torn",
    "match_strike": "a match struck into flame",
    "lighter_flick": "a lighter flicked to light",
    "coins_jingle": "loose coins jingling in a pocket",
    "basketball_bounce": "a basketball dribbled on a court",
    "tennis_hit": "a tennis ball struck by a racket",
    "ping_pong": "a ping pong ball rallying across a table",
    "bowling_strike": "a bowling ball crashing into the pins",
    "whistle_blow": "a referee blowing a whistle",
    "skateboard_roll": "a skateboard rolling along pavement",
    "bouncing_ball": "a rubber ball bouncing",
    "helicopter": "a helicopter flying overhead",
    "airplane": "a jet airplane flying over",
    "train": "a train rolling along the tracks",
    "chainsaw": "a chainsaw cutting",
    "hand_saw": "a hand saw cutting through wood",
    "insects_buzz": "a fly buzzing around",
    "door_open_creak": "a door creaking open on old hinges",
    "chair_scrape": "a chair scraping across the floor",
    "sliding_door": "a sliding door gliding open",
    "bed_creak": "bed springs creaking",
}

BED_GLOSS: dict[str, str] = {
    "room_cold": "the still air tone of an empty room",
    "wind": "a steady wind blowing",
    "city_hum": "the general hum of a busy city",
    "vinyl": "vinyl record surface noise, hiss and pops",
    "drone": "a low, steady droning tone",
    "rain": "steady rainfall",
    "fire": "a fire burning in a hearth",
    "sci_fi": "the electronic hum of a spaceship interior",
    "ocean": "the open sea washing steadily",
    "stream": "a babbling brook flowing",
    "forest": "the air of a forest, trees in a breeze",
    "night": "the stillness of an outdoor night",
    "traffic": "steady road traffic",
    NO_BED: "no background at all",
}

MOOD_GLOSS: dict[str, str] = {
    "calm": "relaxed and unhurried",
    "warm": "snug and welcoming",
    "playful": "lighthearted and silly",
    "hopeful": "uplifting, looking forward",
    "bright": "cheery and sunny",
    "tense": "on edge, full of suspense",
    "dark": "grim and foreboding",
    "eerie": "spooky and unsettling",
    "neutral": "matter-of-fact, no particular feeling",
    "intense": "high-energy, full-on action",
}

# A place is said with words the rule reader (`orb.spacewords`) reads as that
# space; these are examples for the writer, each checked by the tests.
SPACE_GLOSS: dict[str, str] = {
    "cathedral": "a cathedral", "hall": "a big empty hall", "corridor": "a long corridor",
    "stairwell": "a stairwell", "bathroom": "a tiled bathroom", "kitchen": "a kitchen", "closet": "a closet",
    "tunnel": "a tunnel", "cave": "a cave", "car": "inside a parked car", "living_room": "a living room",
    "next_room": "the next room, heard through the wall", "street": "a street", "forest": "a forest",
    "field": "an open field",
}
SPACE_SAY: dict[str, list[str]] = {s: list(ps) for s, ps in ft.SPACE_PLACES.items()}

LEVEL_GLOSS = {"very_soft": "very quiet, barely there", "soft": "quiet", "loud": "loud",
               "very_loud": "very loud, as loud as it gets", "distant": "far away", "close": "right up close"}
LENGTH_GLOSS = {"quick": "short", "long": "long, drawn out"}
SIDE_GLOSS = {"left": "on the left", "right": "on the right"}
AT_GLOSS = {"start": "at the very start of the clip, before everything else",
            "middle": "halfway through the clip", "end": "at the very end of the clip, after everything else"}

# The distance word a distant / close item counts as said: `freetext.label`
# turns it into a distance when the text names a place, a gain otherwise.
_SAID = {"distant": "far away", "close": "up close"}

# Why the sound is wanted: framing that asks for no sound, place or mood.
PURPOSES = [
    "for the pause menu of my game", "for a level-complete screen", "for a school presentation",
    "for my youtube channel intro", "for a bedtime story app", "for a tabletop game session",
    "for a meditation app", "for the trailer of an indie game", "for a puppet show",
    "for an escape room puzzle", "for an audiobook chapter break", "for a radio drama",
    "for a product demo", "as a notification in my app", "for the loading screen", "for a cooking video",
    "for a magic trick on stage", "for my theatre play", "for the reward moment in a phone game",
    "to go under the title card", "for a museum exhibit", "for a wedding video", "for a training video at work",
    "for a stop-motion film", "for a VR demo", "for a children's cartoon", "for the end credits",
    "for a sports highlight reel", "for a stream alert", "for a board game app", "for a language-learning app",
    "for a lecture recording", "for a student film", "for a documentary scene", "for a mobile puzzle game",
    "when the user saves a file", "when a new level starts", "when the boss appears", "for a visual novel",
    "for a dungeon crawler game", "for a tutorial video", "for a short video on social media",
    "for an art installation", "for a theme park ride", "for my portfolio reel", "for a client pitch",
    "as a placeholder until the final mix", "for a podcast segment break", "for an animation class assignment",
    "for a fan dub of a comic", "for a safety training module",
]

# How the text is written. Each row gets one card.
STYLE_CARDS: dict[str, str] = {
    "terse": "Terse keywords: comma-separated keywords, no full sentence, about 3 to 15 words.",
    "plain": "One plain sentence, the way most people type a request into a tool.",
    "descriptive": "Long and descriptive: two to four sentences that paint the moment, using only what the row holds.",
    "game_dev": "A game developer asking for an asset; may say it is for a game, a level or a character.",
    "video_editor": "A video editor who needs a cue for a cut; practical, mentions the edit or the scene.",
    "podcast": "A podcast maker asking for a sound for an episode; casual and friendly.",
    "child": "A child of about nine asking; very simple words, short sentences, a little excited.",
    "non_native": "A non-native English speaker; simple words, a few small grammar slips, still clear.",
    "lowercase_typos": "All lower case, little punctuation, one to three small typos in longer words.",
    "question": "A question, for example 'can you make ...?' or 'could I get ...?'.",
    "script": "A shot description from a script or shot list (no scene heading unless the row gives a place).",
    "dash_list": "A list: one line per sound starting with '- ', details on the same line, other details on their own lines.",
    "chat": "A quick chat message to a friend who makes sounds; informal, maybe 'pls' or 'thx'.",
    "ui_designer": "An app or UI designer describing the feedback a user should hear.",
}

# Things ORB cannot make that a request may still mention: kept only when the
# unknowns reader drops them without putting another sound in their place.
UNSUPPORTED_POOL: list[str] = [
    x for x in ft.UNSUPPORTED
    if (notes := find_unknowns(x)[1]) and all(n.closest == "" for n in notes) and not roles_named(x)
]

# -- classes and shares ---------------------------------------------------------

CLASS_SHARES = {"plain": 0.30, "vague": 0.08, "count_forms": 0.08, "long": 0.08, "framing": 0.08,
                "unsupported": 0.08, "soft_loud": 0.08, "duration": 0.08, "timing": 0.08, "repeats": 0.06}
DURATIONS = (2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30)
VAGUE_SAY = {2: ["a couple of", "a pair of"], 3: ["a few"], 4: ["several"], 6: ["lots of", "many", "a burst of", "a flurry of"]}
COUNT_FORMS = ("digits", "word", "times", "repeat_word", "x_n", "one_after_another", "strikes")
STRIKE_ROLES = ("church_bell", "bell")
BED_MODES = {"said": 0.55, "unspecified": 0.30, "none": 0.15}
MOOD_SAID_P = 0.40
SPACE_P = 0.12
PURPOSE_P = 0.08
UNSUPPORTED_P = 0.04
DURATION_P = 0.12


def class_plan(n: int, rng: np.random.Generator) -> list[str]:
    """The class of each of `n` rows: exact shares, shuffled."""
    out: list[str] = []
    for c, s in CLASS_SHARES.items():
        if c != "plain":
            out += [c] * int(round(n * s))
    out += ["plain"] * (n - len(out))
    rng.shuffle(out)
    return out


@dataclass
class Balance:
    """Running use of each role and each said bed, so every one is covered."""

    roles: Counter = field(default_factory=lambda: Counter({r: 0 for r in ROLE_GLOSS}))
    beds: Counter = field(default_factory=lambda: Counter({t: 0 for t in TEXTURES}))

    @staticmethod
    def least(rng, pool, counter) -> str:
        m = min(counter[x] for x in pool)
        low = sorted(x for x in pool if counter[x] == m)
        return str(low[int(rng.integers(len(low)))])

    def add(self, intent: Intent) -> None:
        for it in _items(intent):
            self.roles[it.role] += 1
        if intent.words.get("bed_mode") == "said":
            self.beds[intent.texture] += 1


def _items(intent: Intent) -> list[Item]:
    return [it for step in intent.steps for it in step]


def _pick(rng, xs):
    xs = list(xs)
    return xs[int(rng.integers(len(xs)))]


def _hit(role: str) -> bool:
    return role not in CONTINUOUS


def sample_natural(rng: np.random.Generator, cls: str, bal: Balance) -> Intent:
    """One intent of class `cls`, steered toward the roles and beds used least."""
    # background
    if cls == "long":
        bed_mode = "said"
    else:
        r = rng.random()
        bed_mode = "said" if r < BED_MODES["said"] else ("unspecified" if r < BED_MODES["said"] + BED_MODES["unspecified"] else "none")
    texture = bal.least(rng, TEXTURES, bal.beds) if bed_mode == "said" else NO_BED

    # how many sounds
    if cls == "long":
        n = int(rng.integers(5, MAX_EVENTS + 1))
    elif cls == "repeats":
        n = 2
    elif cls == "timing":
        n = int(rng.choice([2, 3], p=[0.6, 0.4]))
    else:
        n = int(rng.choice([1, 2, 3], p=[0.45, 0.35, 0.20]))

    # which sounds: the first by deficit half the time, the rest by affinity
    need_count = cls in ("vague", "count_forms")
    pool0 = sorted(COUNTABLE) if need_count else list(ROLE_GLOSS)
    first = bal.least(rng, pool0, bal.roles) if rng.random() < 0.5 else _pick(rng, pool0)
    roles = [first]
    aff = ft._AFFINITY.get(texture, []) if bed_mode == "said" or texture == NO_BED else []
    while len(roles) < n:
        src = aff if aff and rng.random() < 0.6 else list(ROLE_GLOSS)
        cand = [r for r in src if r not in roles]
        if not cand:
            cand = [r for r in ROLE_GLOSS if r not in roles]
        roles.append(_pick(rng, cand))
    items = [Item(r) for r in roles]

    # counts
    words: dict = {"classes": [cls], "bed_mode": bed_mode}
    for it in items:
        if it.role in COUNTABLE and cls not in ("long",) and rng.random() < 0.25:
            it.count = int(rng.choice([2, 3, 4]))
    if cls == "vague":
        it = items[0]
        it.count = int(rng.choice([2, 3, 4, 6], p=[0.3, 0.3, 0.2, 0.2]))
        words["vague"] = {"item": 0, "say": str(_pick(rng, VAGUE_SAY[it.count]))}
    if cls == "count_forms":
        it = items[0]
        form = str(_pick(rng, [f for f in COUNT_FORMS if f != "strikes" or it.role in STRIKE_ROLES]))
        if it.role in STRIKE_ROLES and rng.random() < 0.4:
            form = "strikes"
        it.count = int(rng.integers(2, 6))
        words["count_form"] = {"item": 0, "form": form}
    # keep within MAX_EVENTS: trim counts first, never the sounds
    while n_events(Intent([items], texture, "neutral")) > MAX_EVENTS:
        big = max(items, key=lambda x: x.count)
        if big.count <= 1:
            items.pop()
        else:
            big.count -= 1
    if cls == "vague" and items[0].count not in VAGUE_SAY:
        items[0].count = max(c for c in VAGUE_SAY if c <= items[0].count)
        words["vague"]["say"] = str(_pick(rng, VAGUE_SAY[items[0].count]))

    # order: one step per sound, or together with the step before
    steps: list[list[Item]] = []
    for i, it in enumerate(items):
        if steps and len(steps[-1]) < 3 and rng.random() < 0.35:
            steps[-1].append(it)
        else:
            steps.append([it])
    if cls == "repeats":
        a = items[0]
        steps = [[a], [items[1]], [Item(a.role, a.count)]]
        if n_events(Intent(steps, texture, "neutral")) > MAX_EVENTS:
            a.count = steps[2][0].count = 1

    # levels, lengths, sides
    # a distance word is read per clause by sound name: a sound said twice could not tell which one is far
    level_pool = ["soft", "loud"] if cls == "repeats" else ["soft", "loud", "distant", "close"]
    if cls == "soft_loud":
        k = 1 if len(items) == 1 or rng.random() < 0.7 else 2
        for it in [items[i] for i in rng.permutation(len(items))[:k]]:
            it.level = str(_pick(rng, ["very_soft", "soft", "loud", "very_loud", "distant", "close"]))
    else:
        for it in items:
            if rng.random() < 0.08:
                it.level = str(_pick(rng, level_pool))
    all_items = [it for st in steps for it in st]
    for it in all_items:
        if rng.random() < 0.10:
            it.length = str(_pick(rng, ["quick", "long"]))
        if rng.random() < 0.06:
            it.side = str(_pick(rng, ["left", "right"]))

    # timing words
    if cls == "timing":
        opts = ["start", "middle", "end"]
        if len(steps) > 1:
            opts += ["pause", "right_after"]
        hits = [it for it in all_items if _hit(it.role)]
        if len(hits) >= 2:
            opts.append("with")
        t = str(_pick(rng, opts))
        if t in ("start", "middle", "end"):
            it = all_items[int(rng.integers(len(all_items)))] if t != "start" else all_items[-1]
            it.at = t
        elif t in ("pause", "right_after"):
            si = int(rng.integers(1, len(steps)))
            steps[si][0].after = t
        else:  # two hits at the same moment: put them in one step, the second "with" the first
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

    intent = Intent(steps, texture, "neutral")
    all_items = _items(intent)

    # place
    space = None
    if cls != "long" and rng.random() < SPACE_P:
        space = str(_pick(rng, SPACE_SAY))
        for it in all_items:  # with a place a distance word becomes a distance: keep the intents simple
            if it.level in ("distant", "close"):
                it.level = str(_pick(rng, ["very_soft", "soft", "loud", "very_loud"])) if cls == "soft_loud" else None
        if bed_mode == "said" and ((space in ft.INDOOR_SPACES and texture in ft.OUTDOOR_BEDS)
                                   or (space in ("street", "forest", "field") and texture == "room_cold")):
            bed_mode = "unspecified"
    for it in all_items:
        it.said = _SAID.get(it.level)
    words["space"] = space
    if bed_mode == "unspecified":
        intent.texture = ft._implied_texture(all_items)
    elif bed_mode == "none":
        intent.texture = NO_BED
    words["bed_mode"] = bed_mode

    # mood
    mood_said = rng.random() < MOOD_SAID_P
    intent.mood = str(_pick(rng, MOODS)) if mood_said else ft._implied_mood(all_items, intent.texture)
    words["mood_said"] = bool(mood_said)

    # length of the clip, said: never shorter than the sounds need
    if cls == "duration" or rng.random() < DURATION_P:
        natural = compose(intent).duration
        intent.duration = float(_pick(rng, [d for d in DURATIONS if d >= natural] or [30]))
        if cls != "duration":
            words["classes"].append("duration")

    # framing and unsupported mentions
    if cls == "framing" or rng.random() < PURPOSE_P:
        words["purpose"] = str(_pick(rng, PURPOSES))
    if cls == "unsupported" or rng.random() < UNSUPPORTED_P:
        k = 1 if rng.random() < 0.8 else 2
        picks = [UNSUPPORTED_POOL[i] for i in rng.permutation(len(UNSUPPORTED_POOL))[:k]]
        words["unsupported"] = [{"text": x, "label": find_unknowns(x)[1][0].label, "negated": bool(rng.random() < 0.5)}
                                for x in picks]
    words["style"] = str(_pick(rng, STYLE_CARDS))
    intent.words = words
    _tag_classes(intent)
    return intent


def _tag_classes(intent: Intent) -> None:
    """Every class the intent shows, not only the one it was drawn for."""
    w = intent.words
    cls = set(w["classes"])
    items = _items(intent)
    if any(it.level for it in items):
        cls.add("soft_loud")
    if any(it.at or it.after for it in items):
        cls.add("timing")
    if intent.duration is not None:
        cls.add("duration")
    if w.get("purpose"):
        cls.add("framing")
    if w.get("unsupported"):
        cls.add("unsupported")
    if len({it.role for it in items}) < len(items):
        cls.add("repeats")
    if len(items) >= 5 and w.get("bed_mode") == "said":
        cls.add("long")
    if w.get("vague"):
        cls.add("vague")
    if w.get("count_form"):
        cls.add("count_forms")
    if len(cls) > 1:
        cls.discard("plain")
    w["classes"] = sorted(cls)


# -- the intent on disk ---------------------------------------------------------

_ITEM_DEFAULTS = {"count": 1, "level": None, "length": None, "side": None, "said": None, "dist_word": None,
                  "at": None, "after": None}


def intent_to_dict(intent: Intent) -> dict:
    steps = [[{"role": it.role, **{k: getattr(it, k) for k, d in _ITEM_DEFAULTS.items() if getattr(it, k) != d}}
              for it in st] for st in intent.steps]
    return {"steps": steps, "texture": intent.texture, "mood": intent.mood, "duration": intent.duration,
            "words": intent.words}


def intent_from_dict(d: dict) -> Intent:
    steps = [[Item(s["role"], **{k: s.get(k, v) for k, v in _ITEM_DEFAULTS.items()}) for s in st] for st in d["steps"]]
    return Intent(steps, d["texture"], d["mood"], d.get("duration"), dict(d.get("words") or {}))


def natural_label(text: str, intent: Intent) -> Spec:
    """The training label for a written text: the template path's own rule, in
    v11 mode (`ft.V11`): a sound said together with a counted run starts with
    its first hit, and soft / loud wait for the event's intensity field."""
    return ft.label(text, intent, ft.V11)


# -- what the writer sees -------------------------------------------------------


def _count_say(intent: Intent, idx: int, it: Item) -> str | None:
    w = intent.words
    if w.get("vague", {}).get("item") == idx:
        return f"say the number vaguely, as '{w['vague']['say']}'"
    cf = w.get("count_form", {})
    if cf.get("item") == idx:
        return {
            "digits": "write the number as a digit",
            "word": "write the number as a word",
            "times": "say how many times ('twice', 'three times' ...)",
            "repeat_word": "say it by repeating the sound word that many times (like 'knock knock knock')",
            "x_n": "write it like 'x3' after the sound",
            "one_after_another": "give the number and say they come one after another",
            "strikes": "say the bell strikes the number (like 'the bell strikes four')",
        }[cf["form"]]
    return None


def writer_row(rid: str, intent: Intent) -> dict:
    w = intent.words
    items = _items(intent)
    num = {id(it): i + 1 for i, it in enumerate(items)}
    sounds = []
    prev_last = None
    for si, st in enumerate(intent.steps):
        for j, it in enumerate(st):
            s: dict = {"n": num[id(it)], "sound": ROLE_GLOSS[it.role]}
            if it.role in COUNTABLE:
                s["times"] = it.count
                hint = _count_say(intent, num[id(it)] - 1, it)
                if hint:
                    s["say_count"] = hint
            else:
                s["kind"] = "keeps going for a while" if it.role in CONTINUOUS else "one event"
            if it.level:
                s["loudness"] = LEVEL_GLOSS[it.level]
            if it.length:
                s["length"] = LENGTH_GLOSS[it.length]
            if it.side:
                s["side"] = SIDE_GLOSS[it.side]
            if it.at:
                s["when"] = AT_GLOSS[it.at]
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
        prev_last = num[id(st[-1])] if st else prev_last
    mode = w.get("bed_mode")
    row: dict = {"id": rid, "style": w["style"], "style_card": STYLE_CARDS[w["style"]], "sounds": sounds}
    if mode == "said":
        row["background"] = BED_GLOSS[intent.texture]
    elif mode == "none":
        row["background"] = "none: say there is no background (dry, isolated, nothing behind it)"
    if w.get("mood_said"):
        row["mood"] = MOOD_GLOSS[intent.mood]
    if intent.duration is not None:
        row["clip_length"] = f"{int(intent.duration)} seconds"
    if w.get("space"):
        row["place"] = SPACE_GLOSS[w["space"]]
        row["place_examples"] = SPACE_SAY[w["space"]][:3]
    if w.get("purpose"):
        row["purpose"] = w["purpose"]
    if w.get("unsupported"):
        row["also_mention"] = [
            (f"say you do not want this in it: {u['text']}" if u["negated"]
             else f"also ask for {u['text']} (we know it cannot be made; ask anyway)") for u in w["unsupported"]]
    must_not = ["any sound not listed", "a number for a sound heard once"]
    if mode == "unspecified":
        must_not.append("any background, ambience or setting")
    if not w.get("space"):
        must_not.append("a room, building or outdoor place")
    if intent.duration is None:
        must_not.append("how long the clip is")
    if not w.get("mood_said"):
        must_not.append("a mood or feeling")
    if not any(it.level for it in items):
        must_not.append("how loud or how far away anything is")
    row["must_not"] = must_not
    return row


def key_row(rid: str, intent: Intent) -> dict:
    return {"id": rid, "classes": intent.words["classes"], "intent": intent_to_dict(intent)}


# -- checks on a written text ---------------------------------------------------

MIN_CHARS, MAX_CHARS = 4, 700

# Common words that look like a sound's defining word but are not one here.
# Masked before the foreign-sound check only; each has an example in the tests.
_FALSE_FRIENDS = [
    (r"\b(i|you|we|they|it|u|that|this|which|who)\s+can\b", r"\1 could"),
    (r"\bcan(?=\s+(?:you|u|i|we|someone|somebody|it|this|that|ya|anyone|they|he|she|be|have|get|hear|make|use)\b)", "could"),
    (r"\bcan'?t\b|\bcannot\b", "could not"),
    (r"\b(?:wide|close-up|closeup|medium|establishing|tracking|long|opening|final|closing|aerial|drone|insert|reverse|"
     r"pov|master|static|handheld|dolly|crane|next|first|last|this|each|every|two|single|one)\s+shots?\b", " frame"),
    (r"\bshots?\s*(?:#?\d+|:)", " frame "), (r"\bshot list\b", "frame list"),
    (r"\bcamera\s+(?:pans?|push\w*|mov\w*|track\w*|cuts?|follows?|zoom\w*|tilt\w*|holds?|lingers?|angle|work|slowly|"
     r"sweeps?|doll\w*|cranes?|stays|rests|reveals?|shows?|on)\b", "view"),
    (r"\b(?:on|off|to|toward|towards|at)\s+camera\b", "in view"),
    (r"\bpicture this\b|\bin the picture\b|\bmotion picture\b|\bbig picture\b", "imagine"),
    (r"\bphoto (?:slideshow|montage|album|gallery|reel)\b", "montage"),
    (r"\bslideshows?\b|\b(?:next|each|new|title|first|last|every|between)\s+slides?\b|\bslides? (?:transition|deck|change)\b",
     "page"),
    (r"\btypes? of\b|\b(?:any|this|that|some|what|which)\s+type\b", "kind"),
    (r"\bswitch(?:es|ing)? (?:to|over)\b", "go to"),
    (r"\bpouring rain\b|\brain pouring\b|\bpours? (?:with rain|down)\b|\bpouring down\b", "rain"),
    (r"\bsweeping (?:shot|view|vista|camera|pan)\b|\bcamera sweeps\b", "view"),
    (r"(?<!on )\bsilent\b(?! mode)|\bsilently\b", "quiet"),
    (r"\bgame engine\b|\b(?:unity|unreal|godot)(?: engine)?\b", "game tool"),
    (r"\bbird'?s[- ]eye\b", "overhead"),
    (r"\bheart(?:warming|breaking|felt|-warming|-breaking)\b|\bheart of\b", "middle of"),
    (r"\bnail-?biting\b", "gripping"),
    (r"\bplaced (?:at|right|just|halfway|before|after|between)\b", "set at"),
    (r"\bserves? as\b", "works as"),
    (r"\bmatch(?:es|ing)? (?:the|that|my|our|it|its|with)\b|\bto match\b|\bmatch cut\b", "fit"),
    (r"\b(?:on|to) tape\b|\btape (?:hiss|deck|recorder|saturation)\b", "recorded"),
    (r"\blanding (?:page|screen)\b", "home page"),
    (r"\bstick (?:to|with|around|figure)\b", "keep"),
    (r"\b(?:he|she|it|they|someone|everyone|who|then|and|as|before|after|when)\s+leaves\b|\bleaves (?:a|the|room|space|off)\b",
     "goes"),
    (r"\b(?:ambient|ambience|background|sound|noise|music|audio|tone|atmos|atmosphere|rain|wind|traffic|city|forest|"
     r"ocean|night|drone)\s+bed\b|\bbed of\b", "layer"),
    (r"\b(?:audio|sound|music|backing|video|multiple|separate|two|three)\s+tracks\b", "layers"),
    (r"\bcrackly\b", "worn"),
    (r"\bticket\w*", "pass"), (r"\bchimney\w*", "flue"), (r"\balarming\w*", "worrying"),
    (r"\bpunch(?:y|ier|iness)\b", "strong"), (r"\bkicks? (?:in|off)\b|\bkick-?off\b", "starts"),
    (r"\bsmack (?:in|dab)\b", "right in"), (r"\breload(?:s|ing)? (?:the|a) (?:level|page|game|scene|save|checkpoint)\b",
                                            "restart the level"),
    (r"\bflying saucer\b", "ufo"), (r"\bstirring(?! (?:a|the|tea|coffee|soup|pot|spoon|cup|mug))", "moving"),
    (r"\bmaking a racket\b|\bmake a racket\b|\bsuch a racket\b", "making noise"),
    (r"\b(?:bit|much|slightly|little|way|lot|sound|feel|make it|keep it|something|tone|version|mood)\s+lighter\b|"
     r"\blighter (?:than|tone|version|feel|mood|touch)\b", "softer feel"),
    (r"\bwind whistles\b", "wind blows"),
    (r"\bthunder\s*-?\s*claps?\b", "thunder"),
]
_FALSE_RX = [(re.compile(p, re.I), r) for p, r in _FALSE_FRIENDS]


def mask_false_friends(text: str) -> str:
    for rx, rep in _FALSE_RX:
        text = rx.sub(rep, text)
    return text


_NUM_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty".split())}
_NUM_WORDS.update({"thirty": 30, "forty": 40, "fifty": 50, "sixty": 60})
_NW = "|".join(sorted(_NUM_WORDS, key=len, reverse=True))
_TIME_RX = [
    (re.compile(r"\b(\d+(?:\.\d+)?)\s*-?\s*(seconds?|secs?|s|minutes?|mins?)\b", re.I), None),
    (re.compile(rf"\b({_NW})(?:\s+|-)(seconds?|secs?|minutes?|mins?)\b", re.I), None),
    (re.compile(r"\bhalf (?:a|an) minute\b|\ba half[- ]minute\b|\bthirty[- ]second\b", re.I), 30.0),
    (re.compile(r"\ba minute\b|\bone minute\b", re.I), 60.0),
]
_BARE_UNIT = re.compile(r"\b(?:seconds|secs|minutes|mins|minute)\b", re.I)
_TIMES_WORDS = {"once": 1, "twice": 2, "thrice": 3, "double": 2, "triple": 3, "pair": 2, "couple": 2}


def _digits_in(phrases) -> set[int]:
    return {int(m) for p in phrases for m in re.findall(r"\d+", p)}


ROLE_DIGITS = _digits_in([p for ps in ft.ROLE_PHRASES.values() for p in ps]
                         + [p for ps in ft.TEXTURE_PLACES.values() for p in ps]
                         + [p for ps in ft.TEXTURE_BARE.values() for p in ps] + PURPOSES)


@dataclass
class Numbers:
    times: list[float]
    counts: list[int]  # every count-like number said (digits, words, x3, twice ...)
    vague: list[tuple[str, int]]
    runs: list[int]  # lengths of repeated-word runs ("knock knock knock" -> 3)
    bare_unit: bool


def read_numbers(text: str) -> Numbers:
    low = text.lower()
    times: list[float] = []
    for rx, fixed in _TIME_RX:
        def take(m: re.Match) -> str:
            if fixed is not None:
                times.append(fixed)
            else:
                v = float(m.group(1)) if m.group(1)[0].isdigit() else float(_NUM_WORDS[m.group(1).lower()])
                times.append(v * 60.0 if m.group(2).lower().startswith("m") else v)
            return " "
        low = rx.sub(take, low)
    bare = bool(_BARE_UNIT.search(low))
    counts = [int(x) for x in re.findall(r"\b(\d+)\b", low)]
    counts += [int(x) for x in re.findall(r"\bx\s?(\d+)\b", low)] + [int(x) for x in re.findall(r"\b(\d+)x\b", low)]
    counts += [_NUM_WORDS[w] for w in re.findall(rf"\b({_NW})\b", low)]
    counts += [n for w, n in _TIMES_WORDS.items() if re.search(rf"\b{w}\b", low)]
    vague = [(w, n) for w, n in ft.VAGUE_COUNTS.items() if re.search(rf"\b{w}\b", low)]
    runs = [len(re.findall(r"[a-z]+", m.group(0))) for m in re.finditer(r"\b([a-z]{2,})\b(?:[\s,.!-]+\1\b)+", low)]
    return Numbers(times, counts, vague, runs, bare)


def check_numbers(text: str, intent: Intent) -> str | None:
    nb = read_numbers(text)
    items = _items(intent)
    if intent.duration is None:
        if nb.times or nb.bare_unit:
            return "says a clip length the intent does not have"
    else:
        if nb.bare_unit or any(abs(t - intent.duration) > 1e-6 for t in nb.times):
            return f"clip length disagrees with {intent.duration:g} s"
        if not nb.times:
            return "clip length not said"
    counts = {it.count for it in items if it.role in COUNTABLE and it.count >= 2}
    allowed = counts | {1}
    bad = sorted({n for n in nb.counts if n not in allowed and n not in ROLE_DIGITS and n != 0})
    if bad:
        return f"number {bad[0]} is not a count of the intent"
    for w, n in nb.vague:
        if n not in counts:
            return f"'{w}' means {n}, no sound has that count"
    said = set(nb.counts) | {n for _, n in nb.vague} | set(nb.runs)
    for n in sorted(counts):
        if n not in said:
            return f"count {n} not said"
    v = intent.words.get("vague")
    if v and not re.search(rf"\b{re.escape(v['say'])}\b", text.lower()):
        return f"vague count not said as '{v['say']}'"
    return None


def _ok_spaces() -> dict[str, set[str]]:
    out = {}
    for t in TEXTURES:
        out[t] = {read_space(p)[1].space for p in ft.TEXTURE_PLACES[t] + ft.TEXTURE_BARE[t] if read_space(p)[1]}
    return out


OK_SPACES = _ok_spaces()


def check_space(text: str, intent: Intent, spec: Spec | None = None) -> str | None:
    """The place read from the text is the intent's (or one its said bed names),
    and every distance word lands on the sound that has that level."""
    _, hint = read_space(text)
    want = intent.words.get("space")
    if want:
        if hint.space != want:
            return f"place read as {hint.space}, intent has {want}"
    elif hint:
        if not (intent.words.get("bed_mode") == "said" and hint.space in OK_SPACES.get(intent.texture, set())):
            return f"place read as {hint.space}, intent has none"
    if not hint:
        return None
    spec = spec if spec is not None else natural_label(text, intent)
    want_r = {(it.role, "near" if it.level == "close" else "far") for it in _items(intent)
              if it.level in ("distant", "close")}
    got = set()
    for clause, lab in hint.ranges:
        low = clause.lower()
        hit = {e.role for e in spec.events if any(re.search(rf"\b{re.escape(w.lower())}", low) for w in _role_words(e.role))}
        if not hit:
            return "a distance word on no sound (it would move every sound)"
        kind = "near" if lab == NEAR else ("far" if lab in (FAR, VERY_FAR) else "metres")
        got |= {(r, kind) for r in hit}
    if got != want_r:
        return f"distances read {sorted(got)}, intent has {sorted(want_r)}"
    return None


def check_unknowns(text: str, intent: Intent) -> str | None:
    roles = {it.role for it in _items(intent)}
    allowed = {u["label"] for u in intent.words.get("unsupported", [])}
    for n in find_unknowns(text)[1]:
        if n.closest:
            if not set(roles_named(n.closest)) <= roles:
                return f"'{n.said}' would put in {n.closest}"
        elif n.label not in allowed:
            return f"mentions {n.label} ('{n.said}'), intent has no such mention"
    return None


def check_foreign(text: str, intent: Intent) -> str | None:
    masked = mask_false_friends(text)
    _, hint = read_space(masked)
    if hint and hint.phrase:
        masked = masked.replace(hint.phrase, " ")
    for u in intent.words.get("unsupported", []):
        masked = re.sub(re.escape(u["text"].removeprefix("a ").removeprefix("an ")), " ", masked, flags=re.I)
    ok = may_say({it.role for it in _items(intent)})
    for role, word in roles_named(masked).items():
        if role not in ok:
            return f"names {role} ('{word}')"
    return None


_STRONG_MOOD = {w: m for m, ws in ft.MOOD_WORDS.items() if m != "neutral" for w in ws if w not in ("fun",)}


def check_mood(text: str, intent: Intent) -> str | None:
    low = text.lower()
    for w, m in _STRONG_MOOD.items():
        if m != intent.mood and re.search(rf"(?<![\w-]){re.escape(w)}(?![\w-])", low):
            return f"mood word '{w}' ({m}), intent mood is {intent.mood}"
    return None


def norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def check_text(text: str, intent: Intent, banned: set[str] | frozenset[str] = frozenset()) -> str | None:
    """None if `text` may be stored with `intent`; otherwise the reason it may not."""
    if not isinstance(text, str) or not (MIN_CHARS <= len(text.strip()) <= MAX_CHARS):
        return f"length {len(text) if isinstance(text, str) else 'none'} outside {MIN_CHARS}..{MAX_CHARS}"
    if norm(text) in banned:
        return "is an evaluation prompt"
    for chk in (check_numbers, check_unknowns, check_foreign, check_mood):
        r = chk(text, intent)
        if r:
            return r
    try:
        spec = natural_label(text, intent)
    except Exception as e:  # noqa: BLE001 - any failure to label rejects the row
        return f"label failed: {e}"
    return check_space(text, intent, spec)


# -- evaluation prompts, for the leak check -------------------------------------


def eval_paths(root: Path) -> list[Path]:
    """Every hand-written evaluation or blind set under ``root/data``."""
    data = root / "data"
    pats = ["freetext_eval*.jsonl", "freetext_blind*.jsonl", "feedback_eval*.jsonl", "heldout_*.jsonl", "*blind*"]
    out: set[Path] = set()
    for p in pats:
        out |= {q for q in data.glob(p) if q.is_file()}
    return sorted(out)


def load_banned_any(paths) -> set[str]:
    """Normalised prompt text of every row (keys prompt / caption / text), never shown."""
    banned: set[str] = set()
    for path in paths:
        path = Path(path)
        if not path.exists():
            continue
        with open(path) as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    row = json.loads(ln)
                except json.JSONDecodeError:
                    banned.add(norm(ln))
                    continue
                if isinstance(row, dict):
                    for k in ("prompt", "caption", "text"):
                        if isinstance(row.get(k), str):
                            banned.add(norm(row[k]))
                elif isinstance(row, str):
                    banned.add(norm(row))
    return banned
