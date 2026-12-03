"""The v11 template source: (text, Spec) pairs that say what real prompts say (P14 1b).

The v10 source (`orb.freetext.sample_pair`) stays exactly as it was. This one
adds named error classes, each a mechanism with its own share
(`CLASS_SHARES`), drawn from the natural-prompt intents
(`orb.natural_prompts.sample_natural`) and said by `say_natural` with the
grown phrase tables (`V11_LEX`, `orb.phrases_v11`):

* ``vague``        a couple of = 2, a few = 3, several = 4, many / lots of /
                   a burst of / a flurry of = 6 (`freetext.VAGUE_COUNTS`)
* ``count_forms``  digits, words, "twice", "knock knock knock", "x3",
                   "one after another", "the bell strikes four", "rings twice"
* ``repeats``      "a knock, footsteps, then another knock": two knock events
* ``long``         5 to MAX_EVENTS different sounds over a bed
* ``framing``      clauses that add no event (`FRAMING`, `FRAME_TEMPLATES`)
* ``unsupported``  a voice, an animal call, music, said or negated: never in
                   the label (`freetext.unsupported_events`)
* ``soft_loud``    loudness words per kind of sound (`LEVEL_WORDS`)
* ``duration``     "half a minute", "10s", "about 5 sec", "loop of 8 seconds"
* ``timing``       at the start / end / halfway, after a pause, right after,
                   at the same moment
* ``plain``        the v10 intents said with the v11 tables
* ``fields``       the tranche-2 intents (`orb.natural_v11.sample_v11`): act items (action,
                   object, material, surface), the 27 new roles, the 18 new beds, size /
                   force / speed / pitch / tone, motion, bed level, unknown sounds and
                   9-16-event scenes, said by `say_fields` and checked by
                   `natural_v11.check_text_v11`

Every label is `freetext.label(text, intent, V11)`. Every row of a class other
than ``plain`` passes `natural_prompts.check_text` (the 1a checks): a row that
fails is drawn again and the reason is counted (`Stats`).
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from . import freetext as ft
from . import lexicon_v11 as lx
from . import natural_prompts as nat
from .freetext import COUNTABLE, CONTINUOUS, MAX_EVENTS, V11, Intent, Item, Lexicon
from .grammar import Spec
from .phrases_v11 import BARE_EXTRA, PLACES_EXTRA, ROLE_EXTRA
from .unknowns import find_unknowns


def _grow(base: dict, extra: dict) -> dict:
    """base tables plus extra phrases; keys only in `extra` (new roles and beds) come last.
    A v10 phrase that names one of the 27 new roles ("engine revving" under engine, "howling
    wind" under the wind bed) is left out of the v11 tables, so v11 text never teaches the
    old label for a new sound (`phrase_check.names_new_role`; the v10 tables stay as they are)."""
    from .phrase_check import names_new_role

    out = {}
    for k in list(base) + [k for k in extra if k not in base]:
        seen = set()
        out[k] = []
        for p in [q for q in base.get(k, []) if names_new_role(k, q) is None] + list(extra.get(k, [])):
            if p not in seen:
                seen.add(p)
                out[k].append(p)
    return out


V11_LEX = Lexicon(_grow(ft.ROLE_PHRASES, ROLE_EXTRA), _grow(ft.TEXTURE_PLACES, PLACES_EXTRA),
                  _grow(ft.TEXTURE_BARE, BARE_EXTRA))

CLASS_SHARES = {"plain": 0.16, "vague": 0.07, "count_forms": 0.07, "repeats": 0.07, "long": 0.07,
                "framing": 0.08, "unsupported": 0.08, "soft_loud": 0.08, "duration": 0.07, "timing": 0.07,
                "fields": 0.18}
CLASSES = tuple(CLASS_SHARES)

# -- loudness words: one table, per kind of sound --------------------------------

TONE = {"bell", "church_bell", "doorbell", "bicycle_bell", "phone_ring", "car_horn", "siren", "clock_alarm",
        "microwave_beep", "traffic_light_beep", "whistle_blow", "ui_pop", "phone_vibrate"}
BOOM = {"explosion", "thunder", "sub_drop", "fireworks", "impact", "gunshot", "door_slam", "wave_crash", "rock_fall",
        "bowling_strike", "body_fall"}


def kind_of(role: str) -> str:
    if role in TONE:
        return "tone"
    if role in BOOM:
        return "boom"
    if role in CONTINUOUS:
        return "cont"
    return "hit"


# (word, level, kinds). The level gives the direction and the dB (`freetext.LEVEL_DB`):
# very_soft -14, soft -8, loud +4, very_loud +7. In v11 the label keeps the role's
# gain (`GenMode.intensity_gain` off) until the event carries an intensity field.
LEVEL_WORDS: list[tuple[str, str, frozenset]] = [
    (w, lv, frozenset(k.split())) for w, lv, k in [
        ("barely audible", "very_soft", "any"), ("very faint", "very_soft", "any"), ("very quiet", "very_soft", "any"),
        ("very soft", "very_soft", "any"), ("just audible", "very_soft", "any"), ("ever so faint", "very_soft", "any"),
        ("hardly audible", "very_soft", "any"), ("really quiet", "very_soft", "any"), ("super quiet", "very_soft", "any"),
        ("extremely faint", "very_soft", "any"),
        ("soft", "soft", "any"), ("quiet", "soft", "any"), ("gentle", "soft", "any"), ("faint", "soft", "any"),
        ("subtle", "soft", "any"), ("muffled", "soft", "hit boom"), ("low-volume", "soft", "any"),
        ("hushed", "soft", "any"), ("understated", "soft", "any"), ("delicate", "soft", "hit tone"),
        ("muted", "soft", "hit boom tone"), ("low-key", "soft", "any"), ("softened", "soft", "any"),
        ("tapped lightly", "soft", "hit"), ("not too loud", "soft", "any"), ("turned down", "soft", "cont tone"),
        ("low in the mix", "soft", "any"), ("restrained", "soft", "any"), ("mellow", "soft", "tone"),
        ("loud", "loud", "any"), ("powerful", "loud", "any"), ("strong", "loud", "any"), ("big", "loud", "boom hit"),
        ("huge", "loud", "boom"), ("massive", "loud", "boom"), ("booming", "loud", "boom"), ("heavy", "loud", "boom hit"),
        ("hard", "loud", "hit"), ("forceful", "loud", "hit boom"), ("solid", "loud", "hit"), ("blaring", "loud", "tone"),
        ("shrill", "loud", "tone"), ("piercing", "loud", "tone"), ("strident", "loud", "tone"),
        ("full-volume", "loud", "any"), ("cranked up", "loud", "cont tone"),
        ("noisy", "loud", "cont"), ("raucous", "loud", "cont"), ("upfront", "loud", "any"),
        ("very loud", "very_loud", "any"), ("deafening", "very_loud", "boom tone cont"),
        ("ear-splitting", "very_loud", "boom tone"), ("extremely loud", "very_loud", "any"),
        ("really loud", "very_loud", "any"), ("super loud", "very_loud", "any"),
        ("as loud as possible", "very_loud", "any"), ("at full blast", "very_loud", "tone cont"),
        ("earsplitting", "very_loud", "boom tone"), ("maxed out", "very_loud", "any"),
    ]
]


def level_words(level: str, role: str) -> list[str]:
    """The loudness words for `level` on `role`. In v11 a soft / loud word sets FORCE, so a
    word the lexicon reads as another field ("big" SIZE, "shrill" PITCH, "muffled" TONE) is
    not said for loudness (`orb.lexicon_v11.read_level`)."""
    k = kind_of(role)
    return [w for w, lv, kinds in LEVEL_WORDS if lv == level and ("any" in kinds or k in kinds)
            and (lx.read_level(w) is None or lx.read_level(w)[0] == "force")]


def length_words(it: Item) -> list[str]:
    """The words for `it.length` in v11 (LABELLING section 6): on a counted run a speed word
    (it becomes RATE), on one hit or a continuous sound a length word (duration only)."""
    run = it.role in COUNTABLE and it.count > 1 and it.role not in CONTINUOUS
    if run:
        return list(lx.SPEED_WORDS["high" if it.length == "quick" else "low"])
    return [w for w in ft.LENGTH_MODS[it.length][0] if w not in ("fast", "slow", "tiny")]


DIST_SAY = {"distant": list(ft.MODS["distant"][0]) + ["way off", "from afar"],
            "close": list(ft.MODS["close"][0]) + ["right by the mic", "very close"]}

# -- counts ----------------------------------------------------------------------

NUM_WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
# One word for one event, said again to count ("knock knock knock").
ONOMATO = {
    "knock": ["knock"], "door_slam": ["slam"], "bell": ["ding"], "church_bell": ["dong", "bong"],
    "car_horn": ["honk", "beep"], "bicycle_bell": ["ring", "ding"], "gunshot": ["bang", "pew"],
    "explosion": ["boom", "kaboom"], "water_drop": ["plip", "plink"], "ui_pop": ["pop", "blip"], "click": ["click"],
    "mouse_click": ["click"], "cork_pop": ["pop"], "metal_clang": ["clang"], "punch": ["thwack", "whack", "pow"],
    "sword_clash": ["clang", "clash"], "frog": ["ribbit", "croak"], "owl": ["hoot"], "whoosh": ["whoosh", "swoosh"],
    "impact": ["thud", "boom"], "glitch": ["bzzt"], "light_switch": ["click"], "arrow_hit": ["thunk", "thwack"],
    "bow_shot": ["twang"], "whistle_blow": ["tweet", "phweet"], "splash": ["splash", "sploosh"],
    "glass_break": ["smash", "crash"], "body_fall": ["thud", "thump"], "landing": ["thump", "thud"],
    "camera_shutter": ["snap", "click"], "coin_drop": ["clink", "ting"], "tennis_hit": ["pock", "thwock"],
    "branch_snap": ["snap", "crack"], "doorbell": ["ding"], "car_door": ["thunk"], "cabinet_close": ["thunk", "clunk"],
    "can_opening": ["psst", "pssht"], "scissors_cut": ["snip"], "paper_tear": ["rrip"], "velcro_rip": ["rrrip"],
}
# A sentence that takes "twice" / "three times" after it.
VERB_COUNT = {
    "knock": ["someone knocks", "somebody knocks on the door", "a fist knocks"], "doorbell": ["the doorbell rings"],
    "bell": ["the bell rings", "a bell chimes"], "church_bell": ["the church bell tolls", "the church bell rings"],
    "bicycle_bell": ["a bike bell rings", "the bicycle bell rings"], "car_horn": ["a car honks", "the car horn honks"],
    "gunshot": ["a gun fires", "the pistol goes off"], "door_slam": ["the door slams"], "frog": ["a frog croaks"],
    "owl": ["an owl hoots"], "whistle_blow": ["the referee blows the whistle"], "camera_shutter": ["the camera clicks"],
    "light_switch": ["the light switch flips", "someone flicks the light switch"], "explosion": ["something explodes"],
    "punch": ["someone punches", "a fist lands"], "mouse_click": ["the mouse clicks"], "click": ["it clicks"],
    "thunder": ["thunder cracks", "thunder rumbles"], "water_drop": ["a drop falls", "water drips"],
    "glass_break": ["a glass shatters"], "cork_pop": ["a cork pops"], "metal_clang": ["metal clangs"],
    "sword_clash": ["swords clash"], "basketball_bounce": ["the basketball bounces"],
    "tennis_hit": ["the racket hits the ball"], "car_door": ["a car door shuts"], "book_close": ["a book snaps shut"],
}
PLAIN_NUM = {2: ["two", "2", "a couple of", "a pair of"], 3: ["three", "3", "a few"], 4: ["four", "4", "several"],
             5: ["five", "5"]}
TIMES = {2: ["twice", "two times", "2 times", "x2"], 3: ["three times", "3 times", "x3", "thrice"],
         4: ["four times", "4 times", "x4"], 5: ["five times", "5 times", "x5"]}

# -- timing, joins, bed ----------------------------------------------------------

AT_SAY = {
    "start": ["{p} at the very start", "{p} right at the beginning", "open with {p}", "{p} to open the clip",
              "{p} before anything else", "start the clip with {p}", "{p} at the top of the clip"],
    "middle": ["{p} halfway through", "{p} in the middle of the clip", "{p} midway through", "{p} at the halfway mark",
               "halfway through, {p}"],
    "end": ["{p} at the very end", "finish with {p}", "{p} to close it out", "end on {p}", "{p} right at the end",
            "{p} as the last thing", "{p} last of all"],
}
PAUSE_JOIN = [", then after a pause, ", " then a pause, then ", ". a beat later, ", ", wait a moment, then ",
              " then, after a brief silence, ", ", a short gap, then ", " ... then ", ", pause, then "]
RIGHT_AFTER_JOIN = [" immediately followed by ", ", then right away ", ", and straight after, ", " then instantly ",
                    " and right after that ", ", with no gap, then ", " then immediately "]
WITH_JOIN = [" and at the same time ", " at the same moment as ", " together with ", " and simultaneously ",
             " in sync with ", " at the exact same time as ", " landing together with "]
SEQ_JOIN = list(ft.SEQ_JOIN) + [", next, ", ", afterwards ", " and later ", ". after that, ", " and then "]
PAR_JOIN = list(ft.PAR_JOIN)
NO_BED_SAY = ["no background", "no ambience", "dry, nothing behind it", "isolated, no background",
              "on its own, nothing under it","without any background", "nothing in the background", "dry and isolated",
              "no room tone", "with no ambient layer", "just that, no atmosphere", "on silence",
              "no backdrop please", "nothing else behind it", "solo, no ambience"]
NEG_FRAMES = ["no {x}", "without {x}", "but no {x}", "(no {x})", "minus {x}", "don't include {x}", "leave out {x}",
              "not {x}", "please no {x}", "and no {x}"]
POS_FRAMES = ["{x}", "and {x}", "plus {x}", "also {x}", "with {x} too", "add {x}"]

# Clauses that ask for no sound: purposes, manners, file notes, thanks. None may
# name a role, a place, a mood, a loudness, a length or a number (tested).
FRAMING: list[str] = list(nat.PURPOSES) + [
    "for my platformer", "for a mobile game", "for a horror game jam", "for my indie game", "for a game jam entry",
    "for an rpg inventory screen", "for the main menu", "for the title screen", "for the credits roll",
    "for a cutscene", "for the tutorial level", "for a boss intro", "for my visual novel", "for a puzzle app",
    "for my youtube short", "for a tiktok", "for an instagram reel", "for a twitch alert", "for a stream overlay",
    "for my vlog", "for a travel vlog", "for a product video", "for an explainer video", "for an ad",
    "for a commercial", "for a radio spot", "for an audio drama", "for a podcast intro", "for a podcast outro",
    "for my film project", "for a short movie", "for a thesis film", "for an indie movie", "for a web series",
    "for a slideshow transition", "for a presentation at work", "for a class project", "for a uni assignment",
    "for my students", "for a kids' app", "for a storytime video", "for a puppet video", "for a toy prototype",
    "for an escape room", "for a haunted attraction", "for an exhibition", "for a theatre production",
    "for a dance piece", "for a magic show", "for a hackathon demo", "for a prototype", "for a pitch deck video",
    "for a sizzle reel", "for a showreel", "for my portfolio site", "for a game trailer", "for a launch video",
    "for an animation", "for a cartoon short", "for a motion graphics piece", "for a logo reveal",
    "for an app onboarding", "for a notification", "for a confirmation screen", "for a settings menu",
    "please", "thanks", "thank you", "thanks a lot", "cheers", "thx", "pls", "many thanks in advance",
    "if you can", "if possible", "when you get a chance", "no rush", "whenever you can",
    "make it sound real", "make it believable", "like in the movies", "like a film", "movie style",
    "keep it tidy", "nothing fancy", "no frills", "as described", "exactly as described", "something like that",
    "you know the kind", "you know what i mean", "use your best judgement", "your call on the details",
    "surprise me on the details", "keep the mix balanced", "well balanced", "mixed nicely",
    "mono is fine", "stereo please", "wav please", "as a wav", "an mp3 is fine", "no reverb tail please",
    "dry is fine", "one take is fine", "a placeholder is fine", "as a temp track", "for the rough cut",
    "for the final mix", "for a mockup", "for a demo build", "for the next build", "for the beta",
    "it's for a client", "my client asked for this", "my boss wants this", "my teacher asked for it",
    "it's for a contest", "it's a school thing", "it's for my channel", "it's for a story i'm writing",
    "it's for a tabletop campaign", "it's for my dnd session", "for a tabletop rpg", "for a board game night",
    "nothing else", "only that", "that's all", "that's it", "just that", "nothing more",
    "it goes under the titles", "it plays when the menu opens", "it plays on a win", "it plays on a loss",
    "it's for the reward screen", "it's when the player levels up", "it's when you open the map",
    "for when the player respawns", "for when you buy an item", "for the shop screen", "for a quest complete",
]


def _says_nothing_else(clause: str) -> bool:
    from .phrase_check import SAID_WORDS  # a framing clause carries no level, length, side or mood word

    from .phrase_stems import roles_named
    from .spacewords import V2_RULES, read_space

    low = clause.replace("{b}", " ").lower()
    if any(re.search(rf"(?<![\w-]){re.escape(w.lower())}(?![\w-])", low) for _, w in SAID_WORDS):
        return False
    nb = nat.read_numbers(low)
    return not (roles_named(low) or read_space(low, rules=V2_RULES)[1] or find_unknowns(low)[1] or nb.counts or nb.times
                or nb.vague or nb.bare_unit)


FRAMING = [f for f in dict.fromkeys(FRAMING) if _says_nothing_else(f)]
# A request framed around what is heard: "{b}" is the sounds.
FRAME_TEMPLATES = list(ft.FRAMES) + [
    "i'm making a game and need {b}", "can you do {b}?", "could i get {b}", "looking for {b}", "need: {b}",
    "request: {b}", "asset needed: {b}", "cue: {b}", "sfx request - {b}", "hey, {b}", "hi! {b}",
    "what i want is {b}", "{b}, that's the idea", "basically {b}", "so: {b}", "{b} - can you make that?",
    "my scene needs {b}", "the shot needs {b}", "the moment needs {b}", "for this bit: {b}", "idea: {b}",
    "brief: {b}", "{b}. thanks!", "could you make {b}?", "i'd like {b}", "would love {b}",
    "could you do {b}?", "{b} - could you make that?", "the scene needs {b}", "{b}, if possible",
]
FRAME_TEMPLATES = [t for t in dict.fromkeys(FRAME_TEMPLATES) if _says_nothing_else(t)]
FILLERS = [f for f in ft.FILLERS if _says_nothing_else(f)]
SUFFIXES = [s for s in ft.SUFFIXES if s.strip() not in ("ambience",) and _says_nothing_else(s)]
DURATION_FORMS = ["{n} seconds", "{n}s", "{n} sec", "{n} secs", "about {n} sec", "for {n} seconds",
                  "a {n} second clip", "a {n}-second clip", "a short {n} second clip", "loop of {n} seconds",
                  "{n}-second", "{n} second loop", "around {n} seconds", "roughly {n}s", "{n} seconds long",
                  "make it {n} seconds", "length {n} s", "{w} seconds", "{w}-second", "about {w} seconds",
                  "for {w} seconds"]
DURATION_30 = ["half a minute", "a half-minute", "half a minute long", "thirty seconds", "a thirty-second clip"]


def _pick(rng, xs):
    xs = list(xs)
    return xs[int(rng.integers(len(xs)))]


def _strip_art(s: str) -> str:
    for a in ("a ", "an ", "the ", "some "):
        if s.startswith(a):
            return s[len(a):]
    return s


_DET = ("a ", "an ", "the ", "some ", "someone", "somebody", "my ", "his ", "her ", "their ", "your ")


def _sentence(s: str) -> bool:
    """A phrase that is a clause ("car explodes", "typing on a laptop"), not a noun."""
    toks = _strip_art(s).split()
    return bool(toks) and (toks[0].endswith("ing") or toks[0] in ("under", "on", "in", "at", "by", "from", "into") or toks[0].endswith("s") and not toks[0].endswith("ss")
                           or any(t.endswith("s") and not t.endswith(("ss", "'s")) for t in toks[1:2]))


def _art(s: str) -> str:
    if s.startswith(_DET) or _sentence(s):
        return s
    return ("an " if s[:1] in "aeiou" else "a ") + s


def _mod(rng, text: str, w: str) -> str:
    """`freetext._modify`, but a clause takes its word after it ("a car explodes, quick")."""
    if _sentence(text) or text.startswith(("someone", "somebody")):
        return f"{text}, {w}" if rng.random() < 0.6 else f"{text} {w}"
    return ft._modify(rng, text, w)


def _num(rng, n: int) -> str:
    return NUM_WORD[n] if rng.random() < 0.65 else str(n)


@dataclass
class Said:
    """How one item was put into words (so the row's tags say what it shows)."""

    form: str | None = None


def _count_text(rng, intent: Intent, idx: int, it: Item, sing: str, plural: str) -> str:
    """The item's words with its count, by the class's mechanism."""
    n = it.count
    w = intent.words
    if w.get("vague", {}).get("item") == idx:
        say = w["vague"]["say"]
        if not plural:
            if say in ("a burst of", "a flurry of", "lots of", "a pair of"):
                say = _pick(rng, [v for v, c in ft.VAGUE_COUNTS.items() if c == n and v in ("a couple of", "a few", "several", "many")])
                w["vague"]["say"] = say
            return f"{sing} {say} times"
        return f"{say} {plural}"
    cf = w.get("count_form", {})
    if cf.get("item") == idx:
        form = cf["form"]
        if form == "repeat_word" and it.role not in ONOMATO:
            form = "times"
        if form == "strikes" and it.role not in ft.STRIKES:
            form = "times"
        if form in ("digits", "word", "one_after_another") and not plural and rng.random() < 0.5:
            form = "times"
        cf["form"] = form
        if form == "digits":
            return f"{n} {plural}" if plural and rng.random() < 0.6 else f"{_strip_art(sing)} {n} times"
        if form == "word":
            o = rng.random()
            if plural and o < 0.4:
                return f"{NUM_WORD[n]} {plural}"
            if plural and o < 0.7:
                return f"{NUM_WORD[n]} {_pick(rng, ['separate', 'distinct', 'sharp', 'clear'])} {plural}"
            return f"{_strip_art(sing)} {NUM_WORD[n]} times"
        if form == "times":
            if it.role in VERB_COUNT and rng.random() < 0.5:
                return f"{_pick(rng, VERB_COUNT[it.role])} {_pick(rng, TIMES[n])}"
            return f"{_strip_art(sing)} {_pick(rng, TIMES[n])}"
        if form == "repeat_word":
            o = _pick(rng, ONOMATO[it.role])
            sep = _pick(rng, [" ", ", ", "... ", "! "])
            run = sep.join([o] * n)
            r = rng.random()
            if r < 0.35:
                return run
            if r < 0.7:
                return f"{_art(sing)}: {run}"
            return f"{run} ({_strip_art(sing)})"
        if form == "x_n":
            base = plural if plural and rng.random() < 0.3 else _strip_art(sing)
            return _pick(rng, [f"{base} x{n}", f"{base} x {n}", f"{n}x {base}", f"{base} (x{n})"])
        if form == "one_after_another":
            tail = _pick(rng, ["one after another", "one after the other", "in a row", "back to back",
                               "in quick succession", "one by one"])
            if plural:
                return f"{_num(rng, n)} {plural} {tail}" if rng.random() < 0.7 else f"{_num(rng, n)} {plural}, {tail}"
            return f"{_strip_art(sing)} {NUM_WORD[n]} times {tail}"
        if form == "strikes":
            return _pick(rng, ft.STRIKES[it.role]).format(n=_num(rng, n))
    # a plain count
    if plural and rng.random() < 0.65:
        return f"{_pick(rng, PLAIN_NUM[n])} {plural}"
    if it.role in VERB_COUNT and rng.random() < 0.3:
        return f"{_pick(rng, VERB_COUNT[it.role])} {_pick(rng, TIMES[n])}"
    return f"{_strip_art(sing)} {_pick(rng, TIMES[n])}"


def _repeat_text(rng, it: Item, sing: str, plural: str) -> str:
    s = _strip_art(sing)
    if it.role in COUNTABLE and it.count > 1:
        n = it.count
        return _pick(rng, [f"{_num(rng, n)} more {plural or s + ' sounds'}", f"{_pick(rng, PLAIN_NUM[n])} {plural} again" if plural else f"{s} {_pick(rng, TIMES[n])} again"])
    return _pick(rng, [f"another {s}", f"{_art(sing)} again", f"one more {s}", f"the {s} again", f"{_art(sing)} once more",
                       f"{s} again", f"a second {s}"])


# Ruling B4: a gerund or present of a repeat verb with no count on a hit sound reads as
# a run of 2-4 ("a tap dripping", "the microwave beeps"). One event is never said that way.
def _hit_kind(it: Item) -> bool:
    from . import natural_v11 as nv

    return nv.hit_kind(it)


def b4_risk(text: str) -> bool:
    """`text` says a repeat verb as a gerund or present (ruling B4: a run, not one event)."""
    from . import natural_v11 as nv

    return nv.B4_RX.search(text.lower()) is not None


def _role_raw(rng, it: Item, lex: Lexicon) -> str:
    """A role phrase; for one event of a hit sound, one that does not read as a run (B4)."""
    ps = list(lex.roles[it.role])
    if it.count == 1 and _hit_kind(it):
        ps = [p for p in ps if not b4_risk(p.partition("|")[0])] or ps
    return str(_pick(rng, ps))


def _b4_once(text: str, it: Item) -> str:
    """Last resort: a single hit said with a run verb gets "once" (a counted verb is one event)."""
    if it.count == 1 and _hit_kind(it) and b4_risk(text) and not re.search(r"\b(?:once|one|single)\b", text):
        return f"{text} once"
    return text


def _item_text(rng, intent: Intent, idx: int, it: Item, lex: Lexicon, repeat: bool) -> str:
    raw = _role_raw(rng, it, lex)
    sing, _, plural = raw.partition("|")
    if it.role == "bird_chirp" and not sing.startswith(("a ", "an ", "one ")):
        # not "a bird chirping" (B4: a run) nor "a little bird" (S1: a size word)
        sing = _pick(rng, ["a single bird", "one bird", "a single chirp", "one chirp from a bird"])
    if repeat:
        text = _repeat_text(rng, it, sing, plural)
    elif it.role in COUNTABLE and it.count > 1:
        text = _count_text(rng, intent, idx, it, sing, plural)
    else:
        text = _art(sing) if rng.random() < 0.4 else sing
    text = _b4_once(text, it)
    if it.level in ("distant", "close"):
        w = _pick(rng, DIST_SAY[it.level])
        it.said = w
        # never after a comma: the distance must sit in the clause that names the sound
        if " " in w or _sentence(text) or rng.random() < 0.5:
            text = f"{text} {w}"
        elif text.startswith(("a ", "an ")):
            text = ("an " if w[0] in "aeiou" else "a ") + f"{w} {text.split(' ', 1)[1]}"
        else:
            text = f"{w} {text}"
    elif it.level:
        ws = level_words(it.level, it.role)
        w = _pick(rng, ws)
        text = _mod(rng, text, w) if rng.random() < 0.7 else f"{text}, {w}"
    if it.length:
        text = _mod(rng, text, str(_pick(rng, length_words(it))))
    if it.side:
        text = f"{text} {_pick(rng, ft.PAN_MODS[it.side][0])}"
    if it.at:
        text = _pick(rng, AT_SAY[it.at]).format(p=text)
    return text


def _duration_text(rng, dur: float) -> str:
    n = int(dur) if float(dur).is_integer() else dur
    if n == 30 and rng.random() < 0.5:
        return _pick(rng, DURATION_30)
    forms = [f for f in DURATION_FORMS if "{w}" not in f or (isinstance(n, int) and n in nat._NUM_WORDS.values())]
    word = next((k for k, v in nat._NUM_WORDS.items() if v == n), str(n))
    return _pick(rng, forms).format(n=n, w=word)


def say_natural(rng: np.random.Generator, intent: Intent, lex: Lexicon = V11_LEX) -> str:
    """One way to ask for a `natural_prompts.sample_natural` intent, in template words."""
    w = intent.words
    items = [it for st in intent.steps for it in st]
    idx = {id(it): i for i, it in enumerate(items)}
    seen: set[str] = set()
    groups = []
    for st in intent.steps:
        g = ""
        for j, it in enumerate(st):
            p = _item_text(rng, intent, idx[id(it)], it, lex, repeat=it.role in seen)
            seen.add(it.role)
            if j == 0:
                g = p
            elif it.after == "with":
                g += _pick(rng, WITH_JOIN) + p
            else:
                g += (" and " if rng.random() < 0.5 else _pick(rng, PAR_JOIN)) + p
        groups.append((st, g))
    sounds = ""
    for si, (st, g) in enumerate(groups):
        if si == 0:
            sounds = g
            continue
        gap = next((it.after for it in st if it.after in ("pause", "right_after")), None)
        j = _pick(rng, PAUSE_JOIN if gap == "pause" else RIGHT_AFTER_JOIN if gap == "right_after" else SEQ_JOIN)
        sounds += j + g
    mode = w.get("bed_mode")
    body = sounds
    front = False  # something other than the sounds opens the text: no "can you make" before it
    if mode == "said":
        if rng.random() < 0.75:
            place = _pick(rng, lex.places[intent.texture])
            front = rng.random() >= 0.65
            body = f"{place}, {sounds}" if front else f"{sounds} {place}"
        else:
            bare = _pick(rng, lex.bare[intent.texture])
            body = f"{sounds} {_pick(rng, ['over', 'with', 'and', 'under', 'on top of'])} {bare}"
    elif mode == "none":
        nb = _pick(rng, NO_BED_SAY)
        body = f"{sounds}, {nb}" if rng.random() < 0.75 else f"{sounds} ({nb})"
    if w.get("mood_said"):
        body = ft._with_mood(rng, body, intent.mood)
    if w.get("space"):
        sp = _pick(rng, nat.SPACE_SAY[w["space"]])
        if rng.random() < 0.7:
            body = f"{body} {sp}"
        else:
            body, front = f"{sp}, {body}", True
    if intent.duration is not None:
        d = _duration_text(rng, intent.duration)
        r = rng.random()
        if r < 0.55 or front:
            body = f"{body}, {d}"
        else:
            body, front = (f"{d} of {body}" if r < 0.75 and not _sentence(sounds) else f"{d}: {body}"), True
    for u in w.get("unsupported") or []:
        x = u["text"]
        if u["negated"]:
            f = _pick(rng, NEG_FRAMES).format(x=_strip_art(x))
            if not front and rng.random() < 0.2:  # "no dogs, just ..."
                body, front = f"{f}, just {body}", True
                continue
        else:
            f = _pick(rng, POS_FRAMES).format(x=x)
        body = f"{body}, {f}"
    framed = False
    if w.get("purpose"):
        p = w["purpose"]
        if rng.random() < 0.3 and not front:
            body = _pick(rng, FRAME_TEMPLATES).format(b=body)
            framed = True
        r = rng.random()
        if r < 0.6 or framed:
            body = f"{body} {p}" if rng.random() < 0.6 else f"{body}. {p}"
        else:
            body, front = f"{p}: {body}", True
    filler = "" if framed else _pick(rng, [f for f in FILLERS if not front or f == "" or f.endswith(": ")])
    text = filler + body + _pick(rng, SUFFIXES)
    text = ft._typos(rng, text)
    c = rng.random()
    if c < 0.06:
        text = text.upper()
    elif c < 0.3:
        text = text[:1].upper() + text[1:]
    return " ".join(text.split())


# -- the source ------------------------------------------------------------------


@dataclass
class Stats:
    rows: Counter = field(default_factory=Counter)  # rows per class drawn for
    tags: Counter = field(default_factory=Counter)  # rows showing each class
    rejects: Counter = field(default_factory=Counter)  # check_text reasons (first words)
    bal11: object = None  # the `natural_v11.BalanceV11` of the fields class (made on first use)


# -- the fields class: tranche-2 intents in template words -------------------------

_NUM_OF = {v: k for k, v in nat._NUM_WORDS.items()}
# count words per count that also read with "times" (an act item has no plural)
_VAGUE_TIMES = {2: "a couple of", 3: "a few", 4: "several", 6: "many"}
# motion words that say only the movement (no distance word, no vehicle verb)
FIELD_MOTION = {"approach": ["approaching", "coming closer", "getting closer", "drawing near"],
                "recede": ["moving away", "going away", "receding"],
                "pass_lr": ["passing from left to right", "going past from left to right", "moving left to right"],
                "pass_rl": ["passing from right to left", "going past from right to left", "moving right to left"],
                "fade_in": ["fading in", "slowly fading in"], "fade_out": ["fading out", "slowly fading out"]}
_WET_BEDS = {"rain", "storm"}


def _field_words(fld: str, level: str) -> list[str]:
    from . import lexicon_v11 as lx
    return [w for w in lx.level_phrases(fld, level) if w not in lx.SHARED_LEVEL_WORDS]


def _bed_level_word(rng, texture: str, level: str) -> str:
    ws = [w for w in lx.BED_LEVEL_WORDS[level] if texture in _WET_BEDS or w not in ("pouring", "torrential")]
    if not ws:
        ws = ["very strong"] if level == "vhigh" else ["strong"]
    return str(_pick(rng, ws))


def _field_item(rng, intent: Intent, idx: int, it: Item, lex: Lexicon, repeat: bool) -> str:
    from . import natural_v11 as nv

    plural = ""
    if it.role == nv.ACT_ROLE:
        one = it.count == 1 and _hit_kind(it)
        if (rng.random() < 0.5 or it.on) and not (one and b4_risk(nv.act_gloss(it))):
            sing = nv.act_gloss(it)
        else:
            verbs = [v for v in lx.VERBS[it.action] if " " not in v[3]]
            v = _pick(rng, verbs) if verbs else lx.VERBS[it.action][0]
            ger = f"someone {v[2]} {nv.thing_phrase(it)}"
            # one hit: the past form, not "someone knocking" (B4 reads the gerund as a run)
            sing = f"{nv.thing_phrase(it)} {v[3]}" if rng.random() < 0.6 or (one and b4_risk(ger)) else ger
    elif it.material or it.on or it.role not in lex.roles or not lex.roles[it.role]:
        sing = nv.gloss(it)
        if it.on and it.role != "rain_on_roof" and not it.material:
            # the gloss may carry its own surface ("footsteps on a hard floor"): say only the asked one
            base = nv.ROLE_GLOSS[it.role].split(" on a ")[0]
            sing = f"{base} on {nv.SAFE_SURFACES[it.on][0]}"
        if it.count > 1:
            sing = sing.replace("a single ", "a ")
    else:
        raw = _role_raw(rng, it, lex)
        sing, _, plural = raw.partition("|")
    n = it.count
    if nv.countable(it) and n > 1:
        w = intent.words
        vg, cf = w.get("vague") or {}, w.get("count_form") or {}
        if vg.get("item") == idx:
            if plural and rng.random() < 0.7:
                text = f"{vg['say']} {plural}"
            else:
                vg["say"] = _VAGUE_TIMES.get(n, vg["say"])
                text = f"{sing} {vg['say']} times"
        elif cf.get("item") == idx:
            form = cf["form"]
            if form == "repeat_word" and (it.role not in ONOMATO or n > 6):
                form = "times"
            cf["form"] = form
            word = _NUM_OF.get(n, str(n))
            if form == "digits":
                text = f"{n} {plural}" if plural and rng.random() < 0.6 else f"{sing}, {n} times"
            elif form == "word":
                text = f"{word} {plural}" if plural and rng.random() < 0.6 else f"{sing} {word} times"
            elif form == "repeat_word":
                o = _pick(rng, ONOMATO[it.role])
                text = f"{_art(sing)}: {_pick(rng, [' ', ', ']).join([o] * n)}"
            elif form == "x_n":
                text = _pick(rng, [f"{_strip_art(sing)} x{n}", f"{_strip_art(sing)} (x{n})", f"{n}x {_strip_art(sing)}"])
            elif form == "one_after_another":
                tail = _pick(rng, ["one after another", "in a row", "back to back", "one after the other"])
                text = f"{n} {plural} {tail}" if plural else f"{sing} {n} times {tail}"
            else:
                text = f"{sing} {_pick(rng, TIMES[n]) if n in TIMES else f'{n} times'}"
        elif plural and rng.random() < 0.5:
            text = f"{_pick(rng, PLAIN_NUM[n]) if n in PLAIN_NUM else _num(rng, n) if n in NUM_WORD else str(n)} {plural}"
        else:
            text = f"{sing} {_pick(rng, TIMES[n]) if n in TIMES else f'{n} times'}"
    elif repeat:
        text = _pick(rng, [f"another {_strip_art(sing)}", f"{_art(sing)} again", f"{_strip_art(sing)} again"])
    else:
        text = _art(sing) if rng.random() < 0.4 else sing
    text = _b4_once(text, it)
    for f in ("size", "pitch", "tone", "force", "rate"):
        lv = getattr(it, f)
        if lv:
            ws = _field_words(f, lv)
            if ws:
                text = f"{text}, {_pick(rng, ws)}" if rng.random() < 0.6 else _mod(rng, text, str(_pick(rng, ws)))
    if it.level:
        ws = level_words(it.level, it.role) or _field_words("force", lx.INTENSITY_FORCE[it.level])
        text = f"{text}, {_pick(rng, ws)}"
    if it.length:
        if nv.countable(it) and n > 1:
            ws = list(lx.SPEED_WORDS["high" if it.length == "quick" else "low"])
        else:
            ws = [w for w in lx.LENGTH_WORDS[it.length] if w not in ("fast", "slow")]
        text = f"{text}, {_pick(rng, ws)}"
    if it.motion:
        text = f"{text} {_pick(rng, FIELD_MOTION[it.motion])}"
    if it.side:
        text = f"{text} {_pick(rng, ft.PAN_MODS[it.side][0])}"
    if it.at:
        text = _pick(rng, AT_SAY[it.at]).format(p=text)
    return text


def say_fields(rng: np.random.Generator, intent: Intent, lex: Lexicon = V11_LEX) -> str:
    """One way to ask for a `natural_v11.sample_v11` intent, in template words."""
    w = intent.words
    items = [it for st in intent.steps for it in st]
    idx = {id(it): i for i, it in enumerate(items)}
    seen: set = set()
    groups = []
    for st in intent.steps:
        g = ""
        for j, it in enumerate(st):
            key = (it.role, it.action, it.obj)
            p = _field_item(rng, intent, idx[id(it)], it, lex, repeat=key in seen)
            seen.add(key)
            if j == 0:
                g = p
            elif it.after == "with":
                g += _pick(rng, WITH_JOIN) + p
            else:
                g += (" and " if rng.random() < 0.5 else _pick(rng, PAR_JOIN)) + p
        groups.append((st, g))
    sounds = ""
    for si, (st, g) in enumerate(groups):
        if si == 0:
            sounds = g
            continue
        gap = next((it.after for it in st if it.after in ("pause", "right_after")), None)
        sounds += _pick(rng, PAUSE_JOIN if gap == "pause" else RIGHT_AFTER_JOIN if gap == "right_after" else SEQ_JOIN) + g
    mode = w.get("bed_mode")
    body, front = sounds, False
    if mode == "said":
        t = intent.texture
        lvl = _bed_level_word(rng, t, intent.bed_level) if intent.bed_level else None
        places, bare = lex.places.get(t) or [], lex.bare.get(t) or []
        if bare and (lvl or not places or rng.random() < 0.3):
            b = str(_pick(rng, bare))
            b = f"{lvl} {_strip_art(b)}" if lvl else b
            body = f"{sounds} {_pick(rng, ['over', 'with', 'under', 'on top of'])} {b}"
        elif places:
            place = str(_pick(rng, places))
            front = rng.random() >= 0.65
            body = f"{place}, {sounds}" if front else f"{sounds} {place}"
            if lvl:
                body += f", the background {lvl}"
        else:
            from . import natural_v11 as nv
            body = f"{sounds} over {(lvl + ' ') if lvl else ''}{_strip_art(nv.BED_GLOSS[t])}"
    elif mode == "none":
        nb = _pick(rng, NO_BED_SAY)
        body = f"{sounds}, {nb}" if rng.random() < 0.75 else f"{sounds} ({nb})"
    if w.get("mood_said"):
        body = ft._with_mood(rng, body, intent.mood)
    if w.get("space"):
        sp = _pick(rng, nat.SPACE_SAY[w["space"]])
        body, front = (f"{body} {sp}", front) if rng.random() < 0.7 else (f"{sp}, {body}", True)
    if intent.duration is not None:
        body = f"{body}, {_duration_text(rng, intent.duration)}"
    for u in w.get("unsupported") or []:
        x = u["text"]
        f = _pick(rng, NEG_FRAMES).format(x=_strip_art(x)) if u["negated"] else _pick(rng, POS_FRAMES).format(x=x)
        body = f"{body}, {f}"
    if w.get("purpose"):
        p = w["purpose"]
        body = f"{body} {p}" if rng.random() < 0.6 or front else f"{p}: {body}"
    text = _pick(rng, [f for f in FILLERS if not front or f == "" or f.endswith(": ")]) + body + _pick(rng, SUFFIXES)
    text = ft._typos(rng, text)
    c = rng.random()
    if c < 0.25:
        text = text[:1].upper() + text[1:]
    return " ".join(text.split())


def _fields(rng, stats: Stats, banned) -> tuple[str, Intent, Spec] | str:
    from . import natural_v11 as nv

    if stats.bal11 is None:
        stats.bal11 = nv.BalanceV11()
    bal = stats.bal11
    sub = list(nv.CLASS_SHARES)
    cls = str(rng.choice(sub, p=[nv.CLASS_SHARES[c] for c in sub]))
    intent = nv.sample_v11(rng, cls, bal)
    text = say_fields(rng, intent)
    why = nv.check_text_v11(text, intent, banned) or nv.also_mention_conflict(intent) or nv.b4_conflict(text, intent)
    if why:
        return why
    spec = nv.natural_label(text, intent)
    why = nv.ruling_conflict(text, spec)
    if why:
        return why
    for fl in nv.flags_v11(text, intent):  # counted, not rejected (as for the writer rows)
        stats.rejects["fields kept, flagged: " + fl] += 1
    bal.add(intent)
    nv._tag_classes(intent)
    return text, intent, spec


def _plain(rng) -> tuple[str, Intent, Spec]:
    intent = ft.sample_intent(rng)
    mentions: list = []
    text = ft.say(rng, intent, V11_LEX, mentions)
    unsup = []
    for m in mentions:
        notes = find_unknowns(m["text"])[1]
        unsup.append({"text": m["text"], "label": notes[0].label if notes else "unknown",
                      "negated": m["frame"].startswith(("no ", "without ", "(no ", "but no ", "minus "))})
    if unsup:
        intent.words["unsupported"] = unsup
    return text, intent, ft.label(text, intent, V11)


def _also_conflict(intent: Intent, text: str = "") -> str | None:
    """A row the rulings drop: a self-contradicting also_mention, or one hit said as a run (B4)."""
    from . import natural_v11 as nv
    return nv.also_mention_conflict(intent) or nv.b4_conflict(text, intent)


def _ruling(text: str, spec: Spec) -> str | None:
    from . import natural_v11 as nv
    return nv.ruling_conflict(text, spec)


def sample_v11(rng: np.random.Generator, cls: str, bal: nat.Balance, stats: Stats | None = None,
               banned: frozenset | set = frozenset(), tries: int = 40) -> tuple[str, Spec, list[str]]:
    """One row of class `cls`: (text, label, the classes it shows)."""
    stats = stats if stats is not None else Stats()
    stats.rows[cls] += 1
    if cls == "plain":
        for _ in range(tries):
            text, intent, spec = _plain(rng)
            if nat.norm(text) in banned:
                stats.rejects["is an evaluation prompt"] += 1
                continue
            why = _also_conflict(intent, text) or _ruling(text, spec)
            if why:
                stats.rejects[why.split(" (")[0].split("'")[0][:48]] += 1
                continue
            tags = ["plain"]
            stats.tags.update(tags)
            return text, spec, tags
        raise RuntimeError("plain: no row outside the evaluation prompts")
    if cls == "fields":
        for _ in range(tries):
            got = _fields(rng, stats, banned)
            if isinstance(got, str):
                stats.rejects["fields: " + re.sub(r"'.*", "", got).split(" (")[0][:40]] += 1
                continue
            text, intent, spec = got
            tags = ["fields"] + [c for c in intent.words["classes"] if c != "fields"]
            stats.tags.update(tags)
            return text, spec, tags
        raise RuntimeError(f"fields: no row passed check_text_v11 in {tries} tries")
    for _ in range(tries):
        intent = nat.sample_natural(rng, cls, bal)
        if intent.words.get("purpose"):
            intent.words["purpose"] = str(_pick(rng, FRAMING))
        text = say_natural(rng, intent)
        why = nat.check_text(text, intent, banned) or _also_conflict(intent, text)
        if why:
            stats.rejects[re.sub(r"'.*", "", why).split(" (")[0][:48]] += 1
            continue
        spec = ft.label(text, intent, V11)
        why = _ruling(text, spec)
        if why:
            stats.rejects[why.split(" (")[0].split("'")[0][:48]] += 1
            continue
        bal.add(intent)
        nat._tag_classes(intent)
        tags = list(intent.words["classes"])
        stats.tags.update(tags)
        return text, spec, tags
    raise RuntimeError(f"{cls}: no row passed check_text in {tries} tries")


def class_plan(n: int, rng: np.random.Generator, shares: dict | None = None) -> list[str]:
    """The class of each of `n` rows: exact shares, shuffled."""
    shares = shares or CLASS_SHARES
    out: list[str] = []
    for c, s in shares.items():
        if c != "plain":
            out += [c] * int(round(n * s))
    out += ["plain"] * (n - len(out))
    rng.shuffle(out)
    return out


def assert_cap() -> None:
    assert MAX_EVENTS >= 5, "the long class needs room for five sounds"
