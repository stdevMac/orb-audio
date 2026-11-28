"""The v11 lexicon: which words give which label (LABELLING.md, sections 4 to 10).

One table per kind of word, each word with exactly one label, so the data builder,
the natural-prompt checker and the scorer read a prompt the same way:

* `OBJECT_NOUNS`     noun -> object (`semantics.OBJECTS`), with the synonyms of section 4;
  the default material is `semantics.OBJECT_MATERIAL`;
* `LOOSE_NOUNS`      a thing that is not in OBJECTS but has one obvious material (a screw);
* `MATERIAL_WORDS`   material word (noun or adjective) -> material, with its synonyms;
* `SURFACES`         what a sound lands on, moves over or is struck against -> `on`;
* `VERBS`            verb -> action (section 5), every inflection listed;
* `LEVEL_WORDS`      adjective -> (modifier, level) (section 6), plus `read_level` with the
  intensifier rule (very / extremely / really -> the v-level, slightly / a bit -> the plain level);
* `SPEED_WORDS`, `LENGTH_WORDS`  a speed word on a run or a continuous sound sets RATE; a length
  word on a single hit changes its duration only (x0.6 / x1.6);
* `MOTION_WORDS`     motion phrase -> motion (section 7);
* `UNKNOWN_SOUNDS`   a sound ORB does not make -> its `unknown` kind (section 8);
* `BED_WORDS`, `BED_LEVEL_WORDS`, `BED_LEVEL_NOUNS`  place and bed words -> bed, and the bed
  level (section 10);
* `COUNT_WORDS`      count words -> (written count, accepted range) (section 9);
* `NEW_HOME`, `NEW_DRY`  the unsaid bed of the new roles (section 10).

Plurals are written ``"singular|plural"``. Everything here is data plus a few readers; the
frozen lists it draws its labels from are in `orb.semantics`.
"""

from __future__ import annotations

import re

from .semantics import (
    ACT_ROLE, ACTION_STYLE, ACTIONS, LEGACY_EXACT, LEVELS, MATERIALS, MODIFIERS, MOTIONS, NEW_ROLES,
    NEW_TEXTURES, OBJECT_MATERIAL, OBJECTS, UNKNOWN_KINDS, UNKNOWN_ROLE,
)

# -- objects and materials (section 4) ------------------------------------------

OBJECT_NOUNS: dict[str, tuple[str, ...]] = {
    "bottle": ("bottle|bottles",),
    "cup": ("cup|cups", "mug|mugs", "teacup|teacups"),
    "plate": ("plate|plates", "dinner plate|dinner plates"),
    "bowl": ("bowl|bowls",),
    "jar": ("jar|jars", "jam jar|jam jars"),
    "vase": ("vase|vases",),
    "pan": ("pan|pans", "frying pan|frying pans", "skillet|skillets"),
    "pot": ("pot|pots", "cooking pot|cooking pots"),
    "lid": ("lid|lids",),
    "tray": ("tray|trays", "baking tray|baking trays"),
    "can": ("tin can|tin cans", "soda can|soda cans"),
    "bucket": ("bucket|buckets", "pail|pails"),
    "barrel": ("barrel|barrels",),
    "bin": ("dustbin|dustbins", "trash bin|trash bins", "rubbish bin|rubbish bins"),
    "coin": ("coin|coins",),
    "keys": ("set of keys|sets of keys", "bunch of keys|bunches of keys", "key ring|key rings"),
    "chain": ("chain|chains",),
    "cutlery": ("fork|forks", "spoon|spoons", "knife|knives", "teaspoon|teaspoons"),
    "dice": ("dice", "pair of dice|pairs of dice"),
    "marble": ("marble|marbles",),
    "ball": ("ball|balls",),
    "pebble": ("pebble|pebbles",),
    "rock": ("rock|rocks",),
    "block": ("block|blocks", "toy block|toy blocks"),
    "stick": ("walking stick|walking sticks", "broom handle|broom handles"),
    "branch": ("tree branch|tree branches",),
    "plank": ("plank|planks", "board|boards"),
    "log": ("log|logs",),
    "box": ("box|boxes", "carton|cartons"),
    "crate": ("crate|crates",),
    "door": ("door|doors",),
    "gate": ("gate|gates",),
    "drawer": ("drawer|drawers",),
    "cabinet": ("cabinet|cabinets", "cupboard|cupboards"),
    "table": ("table|tables", "desk|desks"),
    "chair": ("chair|chairs", "stool|stools"),
    "tile": ("tile|tiles", "roof tile|roof tiles"),
    "pane": ("pane|panes", "window|windows", "window pane|window panes"),
    "sheet": ("sheet of metal|sheets of metal", "metal sheet|metal sheets"),
    "bar": ("bar|bars", "rod|rods"),
    "pipe": ("pipe|pipes",),
    "wheel": ("wheel|wheels",),
    "pills": ("pill|pills", "tablet|tablets"),
    "book": ("book|books", "hardback|hardbacks"),
    "pencil": ("pencil|pencils",),
    "bag": ("bag|bags", "carrier bag|carrier bags"),
    "lightbulb": ("light bulb|light bulbs", "lightbulb|lightbulbs"),
    "cube": ("ice cube|ice cubes",),
    "card": ("card|cards", "playing card|playing cards"),
}

# Not an object of ours, one obvious material: written as act + MAT, no obj (section 4).
LOOSE_NOUNS: dict[str, str] = {
    "screw|screws": "metal", "nail|nails": "metal", "paperclip|paperclips": "metal",
    "thumbtack|thumbtacks": "metal", "brick|bricks": "brick", "ice chunk|ice chunks": "ice",
    "plastic toy|plastic toys": "plastic",
}

MATERIAL_WORDS: dict[str, tuple[str, ...]] = {
    "wood": ("wooden", "wood", "timber"),
    "metal": ("metal", "metallic", "steel", "iron", "tin", "aluminium", "aluminum"),
    "glass": ("glass",),
    "ceramic": ("ceramic", "porcelain", "china"),
    "stone": ("stone", "granite", "slate"),
    "plastic": ("plastic",),
    "cardboard": ("cardboard",),
    "paper": ("paper",),
    "rubber": ("rubber",),
    "ice": ("ice", "icy"),
    "concrete": ("concrete", "cement", "asphalt"),
    "brick": ("brick",),
    "fabric": ("fabric", "cloth", "cotton"),
    "leather": ("leather",),
    "carpet": ("carpet", "carpeted"),
    "foil": ("foil", "tinfoil"),
    "grass": ("grass", "grassy"),
    "sand": ("sand", "sandy"),
    "gravel": ("gravel",),
    "dirt": ("dirt", "soil"),
    "mud": ("mud", "muddy"),
    "snow": ("snow", "snowy"),
    "leaves": ("leaves", "leafy"),
    "water": ("water",),
}

# `on`: the surface (section 4). Each phrase follows "on" / "onto" / "across" / "against".
SURFACES: dict[str, tuple[str, ...]] = {
    "wood": ("a wooden floor", "the floorboards", "a wooden deck"),
    "metal": ("a metal floor", "a steel surface", "a metal grate"),
    "glass": ("a glass surface", "a glass tabletop"),
    "ceramic": ("a tiled floor", "a porcelain sink", "a ceramic worktop"),
    "stone": ("a stone floor", "the flagstones", "a slate step"),
    "plastic": ("a plastic surface", "a plastic mat"),
    "cardboard": ("a cardboard sheet", "flattened cardboard"),
    "paper": ("paper", "a notepad"),
    "rubber": ("a rubber mat", "rubber flooring"),
    "ice": ("the ice", "a frozen pond"),
    "concrete": ("concrete", "the pavement", "asphalt", "a concrete floor"),
    "brick": ("brick paving", "a brick wall"),
    "fabric": ("a blanket", "a cloth"),
    "leather": ("a leather seat", "a leather sofa"),
    "carpet": ("the carpet", "a rug"),
    "foil": ("a sheet of foil", "crinkled foil"),
    "grass": ("the grass", "a lawn"),
    "sand": ("the sand", "a sandy beach"),
    "gravel": ("loose gravel", "a gravel drive"),
    "dirt": ("the dirt", "bare soil"),
    "mud": ("the mud", "wet mud"),
    "snow": ("the snow", "fresh snow"),
    "leaves": ("dry leaves", "fallen leaves"),
    "water": ("the water", "a pond"),
}

# -- verbs (section 5) -----------------------------------------------------------

# action -> (base, third person, -ing, past) per verb
VERBS: dict[str, tuple[tuple[str, str, str, str], ...]] = {
    "hit": (("hit", "hits", "hitting", "hit"), ("strike", "strikes", "striking", "struck"),
            ("bang", "bangs", "banging", "banged"), ("whack", "whacks", "whacking", "whacked"),
            ("thump", "thumps", "thumping", "thumped"), ("pound", "pounds", "pounding", "pounded")),
    "tap": (("tap", "taps", "tapping", "tapped"), ("pat", "pats", "patting", "patted"),
            ("flick", "flicks", "flicking", "flicked"),
            ("drum fingers on", "drums fingers on", "drumming fingers on", "drummed fingers on")),
    "knock": (("knock", "knocks", "knocking", "knocked"), ("rap", "raps", "rapping", "rapped")),
    "drop": (("drop", "drops", "dropping", "dropped"), ("fall", "falls", "falling", "fell"),
             ("tumble", "tumbles", "tumbling", "tumbled")),
    "bounce": (("bounce", "bounces", "bouncing", "bounced"),),
    "place": (("put down", "puts down", "putting down", "put down"),
              ("set down", "sets down", "setting down", "set down"), ("lay", "lays", "laying", "laid")),
    "clink": (("clink", "clinks", "clinking", "clinked"), ("chink", "chinks", "chinking", "chinked"),
              ("tinkle", "tinkles", "tinkling", "tinkled"), ("toast", "toasts", "toasting", "toasted")),
    "break": (("break", "breaks", "breaking", "broke"), ("shatter", "shatters", "shattering", "shattered"),
              ("smash", "smashes", "smashing", "smashed")),
    "crack": (("crack", "cracks", "cracking", "cracked"), ("fracture", "fractures", "fracturing", "fractured"),
              ("split", "splits", "splitting", "split")),
    "snap": (("snap in two", "snaps in two", "snapping in two", "snapped in two"),),
    "crush": (("crush", "crushes", "crushing", "crushed"), ("squash", "squashes", "squashing", "squashed"),
              ("flatten", "flattens", "flattening", "flattened"), ("stomp on", "stomps on", "stomping on", "stomped on")),
    "crumple": (("crumple", "crumples", "crumpling", "crumpled"), ("scrunch", "scrunches", "scrunching", "scrunched"),
                ("ball up", "balls up", "balling up", "balled up")),
    "tear": (("tear", "tears", "tearing", "tore"), ("rip", "rips", "ripping", "ripped")),
    "scrape": (("scrape", "scrapes", "scraping", "scraped"),),
    "scratch": (("scratch", "scratches", "scratching", "scratched"),
                ("scribble", "scribbles", "scribbling", "scribbled"), ("claw", "claws", "clawing", "clawed")),
    "drag": (("drag", "drags", "dragging", "dragged"), ("pull across", "pulls across", "pulling across", "pulled across"),
             ("haul", "hauls", "hauling", "hauled")),
    "slide": (("slide", "slides", "sliding", "slid"), ("push across", "pushes across", "pushing across", "pushed across"),
              ("glide", "glides", "gliding", "glided")),
    "rub": (("rub", "rubs", "rubbing", "rubbed"), ("wipe", "wipes", "wiping", "wiped"),
            ("polish", "polishes", "polishing", "polished"), ("brush", "brushes", "brushing", "brushed"),
            ("sweep", "sweeps", "sweeping", "swept")),
    "squeak": (("squeak", "squeaks", "squeaking", "squeaked"), ("squeal", "squeals", "squealing", "squealed")),
    "creak": (("creak", "creaks", "creaking", "creaked"), ("groan", "groans", "groaning", "groaned")),
    "roll": (("roll", "rolls", "rolling", "rolled"),),
    "spin": (("spin", "spins", "spinning", "spun"), ("twirl", "twirls", "twirling", "twirled")),
    "wobble": (("wobble", "wobbles", "wobbling", "wobbled"), ("teeter", "teeters", "teetering", "teetered"),
               ("settle to rest", "settles to rest", "settling to rest", "settled to rest")),
    "rattle": (("rattle", "rattles", "rattling", "rattled"), ("clatter", "clatters", "clattering", "clattered"),
               ("jingle", "jingles", "jingling", "jingled"), ("jangle", "jangles", "jangling", "jangled")),
    "shake": (("shake", "shakes", "shaking", "shook"),),
    "stir": (("stir", "stirs", "stirring", "stirred"),),
    "open": (("open", "opens", "opening", "opened"),),
    "close": (("close", "closes", "closing", "closed"), ("shut", "shuts", "shutting", "shut")),
    "rustle": (("rustle", "rustles", "rustling", "rustled"),),
    "lock": (("lock", "locks", "locking", "locked"), ("unlock", "unlocks", "unlocking", "unlocked"),
             ("latch", "latches", "latching", "latched"), ("bolt", "bolts", "bolting", "bolted"),
             ("turn the key in", "turns the key in", "turning the key in", "turned the key in")),
}

# -- the level fields (section 6) ------------------------------------------------

LEVEL_WORDS: dict[str, dict[str, tuple[str, ...]]] = {
    "force": {"vlow": ("very soft", "very quiet", "barely audible", "very gentle"),
              "low": ("soft", "quiet", "gentle", "faint", "subtle", "light", "delicate", "low-volume"),
              "high": ("loud", "hard", "strong", "powerful", "forceful", "booming", "heavy"),
              "vhigh": ("very loud", "violent", "deafening", "thunderous")},
    "size": {"vlow": ("tiny", "miniature", "very small"), "low": ("small", "little"),
             "high": ("big", "large"), "vhigh": ("huge", "giant", "massive", "enormous")},
    "rate": {"vlow": ("very slow",), "low": ("slow", "unhurried"),
             "high": ("fast", "quick", "rapid", "hurried"), "vhigh": ("very fast", "frantic", "rapid-fire")},
    "pitch": {"vlow": ("very deep",), "low": ("deep", "low", "low-pitched", "bassy"),
              "high": ("high", "high-pitched", "shrill"), "vhigh": ("very high", "piercing")},
    "tone": {"vlow": ("very muffled",), "low": ("dull", "muffled", "muted", "damped", "deadened"),
             "high": ("bright", "crisp", "sharp", "tinny"), "vhigh": ("very bright", "harsh")},
}
# Section 15 rule 3: strengtheners + a word -> the v-level ("as X as possible" too); weakeners and
# hedges + a word -> the plain level. A word in neither list gives the plain level (rule_gap).
INTENSIFIERS = ("very", "extremely", "really", "super", "so", "incredibly", "insanely", "ultra", "extra", "mega",
                "crazy", "way too")
SOFTENERS = ("slightly", "a bit", "a little", "kind of", "kinda", "sort of", "somewhat", "fairly", "pretty", "quite",
             "rather")
_UP = {"low": "vlow", "high": "vhigh", "vlow": "vlow", "vhigh": "vhigh"}
_DOWN = {"vlow": "low", "vhigh": "high", "low": "low", "high": "high"}
# Words that sit in two fields: decided by what they describe (section 6).
#   heavy / light: SIZE on a thing (not used: "heavy" and "light" are written for FORCE only on
#   an action or a sound); low: PITCH unless the prompt talks about volume.
SHARED_LEVEL_WORDS = {"heavy": ("force", "size"), "light": ("force", "size"), "low": ("pitch", "force")}

# Speed and length (section 6, RATE). A speed word on a counted run or a continuous sound sets
# RATE; on a single hit a length word changes the duration only.
SPEED_WORDS = {lv: LEVEL_WORDS["rate"][lv] for lv in LEVELS}
LENGTH_WORDS = {"quick": ("quick", "fast", "short", "brief", "snappy"),
                "long": ("slow", "long", "lingering", "drawn-out", "sustained")}
LENGTH_SCALE = {"quick": 0.6, "long": 1.6}
RATE_SPACING = {"vlow": 2.0, "low": 1.5, "high": 0.6, "vhigh": 0.4}

# The soft / loud levels of the intent (`freetext.Item.level`) as FORCE (v3 labels).
INTENSITY_FORCE = {"very_soft": "vlow", "soft": "low", "loud": "high", "very_loud": "vhigh"}

# -- motion (section 7) ----------------------------------------------------------

MOTION_WORDS: dict[str, tuple[str, ...]] = {
    "approach": ("approaching", "coming closer", "getting closer", "arriving", "drawing near"),
    "recede": ("moving away", "driving off", "leaving", "going away", "fading into the distance"),
    "pass_lr": ("passing from left to right", "going past from left to right", "passing by", "going by",
                "flying over"),
    "pass_rl": ("passing from right to left", "going past from right to left"),
    "fade_in": ("fading in", "slowly fading in"),
    "fade_out": ("fading out", "slowly fading out", "dying away"),
}
# Roles that carry their own motion: MOVE only when a direction is said (section 7).
OWN_MOTION = ("car_pass", "whoosh")

# -- unknown sounds (section 8) --------------------------------------------------

UNKNOWN_SOUNDS: dict[str, tuple[str, ...]] = {
    "voice": ("people talking", "someone laughing", "a baby crying", "a man shouting", "a woman screaming",
              "someone coughing", "a sneeze", "someone singing", "a crowd chatting", "someone whispering"),
    "animal": ("a dog barking", "a cat meowing", "a rooster", "cows mooing", "a horse neighing",
               "a lion roar", "a wolf", "a pig", "sheep", "a parrot", "a monkey", "a duck quacking"),
    "music": ("background music", "a piano melody", "a guitar strum", "a violin", "a drum beat", "a song"),
    "machine": ("a printer", "a dishwasher", "a sewing machine", "an elevator", "a photocopier",
                "an escalator"),
    "other": ("a laser blast", "a magic spell", "a force field", "a teleporter"),
}

# -- beds (section 10) -----------------------------------------------------------

# Place and bed words for the new beds and the place glosses of section 10 (`said` as "in/at ...").
BED_WORDS: dict[str, tuple[str, ...]] = {
    "city_hum": ("a shopping mall", "a train station", "a busy city"),
    "drone": ("a dungeon", "a crypt", "a haunted house", "the void"),
    "sci_fi": ("a lab", "a futuristic city", "an alien base", "in space"),
    "fire": ("by the fireplace", "next to the hearth"),
    "office_hvac": ("an office", "an open-plan office", "air conditioning humming"),
    "server_room": ("a server room", "a data centre"),
    "airplane_cabin": ("an airplane cabin", "on a plane in flight"),
    "car_interior": ("inside a moving car", "in the car on the motorway"),
    "underwater": ("underwater", "under the water"),
    "spaceship": ("a spaceship", "a space station"),
    "desert_wind": ("a desert", "out in the desert"),
    "blizzard": ("a blizzard", "a snowstorm"),
    "cafe": ("a cafe", "a restaurant", "a diner", "a coffee shop"),
    "kitchen": ("a kitchen",),
    "workshop": ("a workshop", "a garage", "a factory floor"),
    "subway": ("a subway station", "the metro"),
    "train_interior": ("a train carriage", "on a train"),
    "harbor": ("a harbour", "a port"),
    "storm": ("a thunderstorm", "a storm"),
    "cave": ("a cave",),
    "city_night": ("a city at night", "downtown at night"),
    "campfire": ("a campfire", "around the campfire"),
}
BED_LEVEL_WORDS: dict[str, tuple[str, ...]] = {
    "vlow": ("barely audible", "very faint"),
    "low": ("light", "gentle", "soft", "faint", "quiet"),
    "high": ("heavy", "loud", "strong", "pouring"),
    "vhigh": ("torrential", "deafening"),
}
# Nouns that carry a level (section 10): word -> (bed, level).
BED_LEVEL_NOUNS: dict[str, tuple[str, str]] = {
    "drizzle": ("rain", "low"), "downpour": ("rain", "high"), "breeze": ("wind", "low"), "gale": ("wind", "high"),
}

# -- counts (section 9) ----------------------------------------------------------

# word -> (written count, lowest accepted, highest accepted)
COUNT_WORDS: dict[str, tuple[int, int, int]] = {
    "a": (1, 1, 1), "an": (1, 1, 1), "one": (1, 1, 1),
    "a couple": (2, 2, 2), "a couple of": (2, 2, 2), "a pair": (2, 2, 2), "a pair of": (2, 2, 2),
    "twice": (2, 2, 2), "double": (2, 2, 2),
    "a few": (3, 2, 4), "some": (3, 2, 4),
    "several": (4, 3, 6), "a series of": (4, 3, 6),
    "many": (6, 4, 8), "lots of": (6, 4, 8), "a burst": (6, 4, 8), "a burst of": (6, 4, 8),
    "a flurry": (6, 4, 8), "a flurry of": (6, 4, 8), "a volley": (6, 4, 8), "a volley of": (6, 4, 8),
}
MAX_EXACT_COUNT = 16

# -- the unsaid bed of the new roles (section 10) --------------------------------

NEW_HOME: dict[str, str] = {
    **{r: "room_cold" for r in ("bubbles", "drain", "trickle", "bottle_fill", "blender", "circular_saw", "fan",
                                "hair_dryer", "motor_hum", "small_motor", "electric_toothbrush", "sand_pour",
                                "zipper", "steam", "spray", "hand_clap", "finger_snap", "kettle_whistle",
                                "electric_buzz", "electric_spark")},
    ACT_ROLE: "room_cold",
    "engine_rev": "traffic",
    "hail": "rain", "rain_on_roof": "rain",
    "wind_howl": "wind", "wind_whistle": "wind",
    "trees_rustle": "forest",
}
NEW_DRY = frozenset({"hiss"})
NO_HOME = frozenset({UNKNOWN_ROLE})  # contributes nothing to the unsaid bed

# -- layout of the new roles and act in a run ------------------------------------

# Gap from one hit to the next in a counted run (`freetext.SPACING` for the legacy roles).
NEW_SPACING = {"engine_rev": 2.5, "zipper": 1.3, "spray": 1.5, "hand_clap": 0.5, "finger_snap": 0.6,
               "electric_spark": 0.5}
ACT_SPACING = {"hit": 0.8, "tap": 0.3, "knock": 0.9, "drop": 1.2, "bounce": 0.7, "place": 0.9, "clink": 0.6,
               "break": 1.8, "crack": 1.0, "snap": 0.9, "crush": 1.2, "tear": 1.5, "scrape": 1.5, "slide": 1.3,
               "squeak": 0.7, "creak": 1.8, "open": 1.2, "close": 1.2, "lock": 0.7}


# -- readers ---------------------------------------------------------------------


def forms(entry: str) -> tuple[str, str]:
    """("singular", "plural") of a ``"sing|plural"`` entry (plural = singular when not given)."""
    sing, _, plural = entry.partition("|")
    return sing, plural or sing


def _index(table: dict[str, tuple[str, ...]], plural: bool = False) -> dict[str, str]:
    out: dict[str, str] = {}
    for label, words in table.items():
        for w in words:
            for f in (forms(w) if plural else (w,)):
                if f in out and out[f] != label:
                    raise ValueError(f"{f!r} reads as {out[f]} and as {label}")
                out[f] = label
    return out


NOUN_OBJECT = _index(OBJECT_NOUNS, plural=True)
WORD_MATERIAL = _index(MATERIAL_WORDS)
SURFACE_MATERIAL = _index(SURFACES)
MOTION_OF = _index(MOTION_WORDS)
UNKNOWN_KIND = _index(UNKNOWN_SOUNDS)
BED_OF = _index(BED_WORDS)
BED_LEVEL_OF = _index(BED_LEVEL_WORDS)
VERB_ACTION: dict[str, str] = {}
for _a, _vs in VERBS.items():
    for _v in _vs:
        for _f in _v:
            if VERB_ACTION.setdefault(_f, _a) != _a:
                raise ValueError(f"verb {_f!r} reads as {VERB_ACTION[_f]} and as {_a}")
LEVEL_OF: dict[str, tuple[str, str]] = {}
for _fld, _lv in LEVEL_WORDS.items():
    for _l, _ws in _lv.items():
        for _w in _ws:
            if _w in SHARED_LEVEL_WORDS and _fld != SHARED_LEVEL_WORDS[_w][0]:
                continue
            if LEVEL_OF.setdefault(_w, (_fld, _l)) != (_fld, _l):
                raise ValueError(f"level word {_w!r} reads as {LEVEL_OF[_w]} and as {(_fld, _l)}")


def read_level(phrase: str) -> tuple[str, str] | None:
    """(field, level) of a level phrase, with the intensifier rule: "very" / "extremely" /
    "really" + a word -> the v-level, "slightly" / "a bit" + a word -> the plain level.
    None when the phrase is not a level word."""
    p = re.sub(r"\s+", " ", phrase.strip().lower())
    if p in LEVEL_OF:
        return LEVEL_OF[p]
    m = re.fullmatch(r"as (.+) as possible", p)
    if m and (base := LEVEL_OF.get(m.group(1))):
        return base[0], _UP[base[1]]
    for pre in INTENSIFIERS:
        if p.startswith(pre + " ") and (base := LEVEL_OF.get(p[len(pre) + 1:])):
            return base[0], _UP[base[1]]
    for pre in SOFTENERS:
        if p.startswith(pre + " ") and (base := LEVEL_OF.get(p[len(pre) + 1:])):
            return base[0], _DOWN[base[1]]
    return None


# Section 15 rule 2: size words and heavy / light decide by position. Before a thing noun they
# are SIZE; before a sound or action noun, or as an adverb on the verb, they are FORCE.
# loud, quiet, soft, gentle and hard are FORCE wherever they sit (they are in FORCE only).
# Only the four words the ruling names (and their adverbs); other size words stay SIZE.
THING_OR_SOUND: dict[str, str] = {
    "big": "high", "small": "low", "heavy": "high", "light": "low", "heavily": "high", "lightly": "low",
}


def read_level_tagged(phrase: str) -> tuple[str, str, bool] | None:
    """`read_level` plus the rule_gap tag (section 15 rule 3): a modifier word in neither
    intensifier list before a level word gives the plain level and gap True
    ("moderately loud" -> force high, gap)."""
    got = read_level(phrase)
    if got is not None:
        return got[0], got[1], False
    p = re.sub(r"\s+", " ", phrase.strip().lower())
    head, _, rest = p.partition(" ")
    if rest and (base := LEVEL_OF.get(rest)):
        return base[0], _DOWN[base[1]], True
    return None


def positional_level(word: str, on_thing: bool) -> tuple[str, str] | None:
    """(field, level) of `word` by where it sits: `on_thing` True when it stands directly before a
    thing noun ("a heavy box dropped" -> SIZE high), False on a sound or action noun or as an
    adverb ("a heavy thud", "dropped heavily" -> FORCE high). Other words: `read_level`."""
    w = re.sub(r"\s+", " ", word.strip().lower())
    pre = ""
    for p in INTENSIFIERS + SOFTENERS:
        if w.startswith(p + " ") and w[len(p) + 1:] in THING_OR_SOUND:
            pre, w = p, w[len(p) + 1:]
            break
    if w not in THING_OR_SOUND:
        return read_level(word)
    lv = THING_OR_SOUND[w]
    if pre:
        lv = _UP[lv] if pre in INTENSIFIERS else _DOWN[lv]
    return ("size" if on_thing and not w.endswith("ly") else "force"), lv


# Section 15 rule 1: a role's own object. The noun in its name, or the object of its
# LEGACY_EXACT address; a role with neither is chosen by the sound's name only.
ROLE_OWN_OBJECT: dict[str, str] = {
    "door_slam": "door", "chair_scrape": "chair", "coin_drop": "coin", "cabinet_close": "cabinet",
    "book_close": "book", "cup_set_down": "cup", "door_open_creak": "door",
    "sliding_door": "door", "bottle_open_fizz": "bottle", "can_opening": "can",
    **{role: key[1] for key, role in LEGACY_EXACT.items() if key[1] is not None},
}


def door_object(prefix: str | None) -> str:
    """The object of "X door" (rule 1): X when it is an object noun ("a cabinet door" -> cabinet),
    else the door itself ("a fridge door", "an oven door" -> door)."""
    if prefix:
        p = prefix.strip().lower()
        if p in NOUN_OBJECT and NOUN_OBJECT[p] != "door":
            return NOUN_OBJECT[p]
    return "door"


# "slams", "bangs shut", "is slammed": on a door -> door_slam; on another object -> act close +
# FORCE high (rule 1). Plain close / shut verbs are VERBS["close"] with no force.
SLAM_VERBS = ("slam", "slams", "slamming", "slammed", "bang shut", "bangs shut", "banging shut", "banged shut",
              "is slammed", "was slammed", "slammed shut")


def close_event(prefix: str | None, slammed: bool) -> dict:
    """The label of "[X] door closes / slams" (rule 1), as event fields:
    "a cabinet door shuts" -> cabinet_close (17.66); "a gate slams" -> act close gate, FORCE high;
    "a fridge door slams" -> door_slam; "the door shuts" -> act close door."""
    obj = door_object(prefix)  # prefix: the X of "X door", or the closing object itself ("a gate")
    if obj == "door":
        return {"role": "door_slam"} if slammed else {"role": ACT_ROLE, "action": "close", "obj": "door"}
    from .lawtables import ACT_CODE
    code = ACT_CODE.get(("close", obj))
    if code:  # 17.66: "a cabinet closing" is cabinet_close's own phrase; 17.51: a slam adds no FORCE
        return {"role": code}
    ev ={"role": ACT_ROLE, "action": "close", "obj": obj}
    if slammed:
        ev["force"] = "high"
    return ev


def level_phrases(fld: str, level: str) -> list[str]:
    """Every phrase that says `level` of `fld`: the table's words plus the intensifier forms
    ("very small" for vlow SIZE, "a bit loud" for high FORCE)."""
    out = list(LEVEL_WORDS[fld][level])
    if level in ("vlow", "vhigh"):
        plain = "low" if level == "vlow" else "high"
        out += [f"{pre} {w}" for pre in ("extremely", "really") for w in LEVEL_WORDS[fld][plain]
                if f"very {w}" not in out and w not in SHARED_LEVEL_WORDS]
    else:
        out += [f"slightly {w}" for w in LEVEL_WORDS[fld][level] if w not in SHARED_LEVEL_WORDS]
    seen, uniq = set(), []
    for w in out:
        if w not in seen and read_level(w) == (fld, level):
            seen.add(w)
            uniq.append(w)
    return uniq


def object_material(obj: str | None, material: str | None) -> str | None:
    """The material an act event is about: the said one, else the object's default."""
    return material or (OBJECT_MATERIAL.get(obj) if obj else None)


def canonical(role: str, action: str | None, obj: str | None, material: str | None) -> tuple[str, str | None, str | None, str | None]:
    """(role, action, obj, material) as the data builder writes it (section 4).

    An act event at a `LEGACY_EXACT` address becomes the legacy role, with no action and no
    object and no material: the address material is the role's own, and a legacy-exact role
    with its own material equals the role with none ("a glass cup breaking" -> glass_break,
    "a wooden door creaking open" -> door_open_creak). A different material keeps the act
    address ("a metal door creaking" -> act creak, obj door, MAT metal). Everything else is
    returned unchanged."""
    if role != ACT_ROLE or action is None:
        return role, action, obj, material
    key = (action, obj, object_material(obj, material))
    legacy = LEGACY_EXACT.get(key)  # type: ignore[arg-type]
    if legacy is None:
        return role, action, obj, material
    return legacy, None, None, None


# The material a named role already says (section 4): MAT is not written when it is this one.
ROLE_OWN_MATERIAL: dict[str, str] = {
    "glass_break": "glass", "paper_tear": "paper", "metal_clang": "metal", "wood_creak": "wood",
    "footsteps_gravel": "gravel", "rain_on_window": "glass", "velcro_rip": "fabric",
    **{role: key[2] for key, role in LEGACY_EXACT.items()},
}


def named_material(role: str, material: str | None) -> str | None:
    """MAT on a named role: the said material, unless it is the role's own."""
    return None if material is None or ROLE_OWN_MATERIAL.get(role) == material else material


def act_kind(action: str) -> str:
    """"hit" or "continuous": how an act event with this action is laid out."""
    return ACTION_STYLE[action][0]


def check_tables() -> list[str]:
    """Every label in every table is in the frozen lists, and every frozen value is said."""
    errs = []
    for name, got, want in (("OBJECT_NOUNS", set(OBJECT_NOUNS), set(OBJECTS)),
                            ("MATERIAL_WORDS", set(MATERIAL_WORDS), set(MATERIALS)),
                            ("SURFACES", set(SURFACES), set(MATERIALS)),
                            ("VERBS", set(VERBS), set(ACTIONS)),
                            ("LEVEL_WORDS", set(LEVEL_WORDS), set(MODIFIERS)),
                            ("MOTION_WORDS", set(MOTION_WORDS), set(MOTIONS)),
                            ("UNKNOWN_SOUNDS", set(UNKNOWN_SOUNDS), set(UNKNOWN_KINDS)),
                            ("BED_LEVEL_WORDS", set(BED_LEVEL_WORDS), set(LEVELS))):
        if got != want:
            errs.append(f"{name}: missing {sorted(want - got)}, extra {sorted(got - want)}")
    for fld, lv in LEVEL_WORDS.items():
        if set(lv) != set(LEVELS):
            errs.append(f"LEVEL_WORDS[{fld}] levels {sorted(lv)}")
    if set(LOOSE_NOUNS.values()) - set(MATERIALS):
        errs.append("LOOSE_NOUNS material outside MATERIALS")
    if {forms(n)[0] for n in LOOSE_NOUNS} & set(NOUN_OBJECT):
        errs.append("a loose noun is also an object noun")
    want_home = set(NEW_ROLES) | {ACT_ROLE}
    got_home = set(NEW_HOME) | set(NEW_DRY)
    if got_home != want_home:
        errs.append(f"NEW_HOME / NEW_DRY: missing {sorted(want_home - got_home)}, extra {sorted(got_home - want_home)}")
    if set(NEW_HOME) & set(NEW_DRY):
        errs.append("a new role is both homed and dry")
    for b, lv in BED_LEVEL_NOUNS.values():
        if lv not in LEVELS:
            errs.append(f"BED_LEVEL_NOUNS level {lv}")
    for t in NEW_TEXTURES:
        if t not in BED_WORDS:
            errs.append(f"BED_WORDS has no words for the new bed {t}")
    hit_new = {r for r in NEW_ROLES if r in NEW_SPACING}
    from .semantics import NEW_ROLE_STYLE
    want_hits = {r for r, s in NEW_ROLE_STYLE.items() if s[4] == "hit"}
    if hit_new != want_hits:
        errs.append(f"NEW_SPACING roles {sorted(hit_new)} != hit-kind new roles {sorted(want_hits)}")
    want_act = {a for a in ACTIONS if act_kind(a) == "hit"}
    if set(ACT_SPACING) != want_act:
        errs.append(f"ACT_SPACING actions: missing {sorted(want_act - set(ACT_SPACING))}, "
                    f"extra {sorted(set(ACT_SPACING) - want_act)}")
    return errs


_ERRS = check_tables()
assert not _ERRS, _ERRS
