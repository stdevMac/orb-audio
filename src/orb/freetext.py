"""Free-text prompts for planner training (v0.4).

The planner first learned one exact caption grammar. People type something
else: "rain on a tin roof, then thunder", "glas braking in a kitchen", "a soft
notification ding". This module makes (free-text prompt, Spec) pairs. It
samples an *intent* (which sounds, how many, soft or loud, short or long, in
what order, where, what mood, how long), says it in one of many ways (synonyms,
word orders, filler, counts, typos, unsupported distractors such as a dog), and
lays it out with one deterministic composer, `compose`. The planner learns
"prompt -> intent" from the variety and "intent -> Spec" from the composer.

Only training data comes from here; nothing renders differently. The held-out
evaluation set (`data/freetext_eval.jsonl`) was written by hand, separately,
without these templates.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from . import lexicon_v11 as lx
from .grammar import EVENT_STYLE, LEGACY_MAX_EVENTS as MAX_EVENTS, NO_BED, Spec, SpecEvent, pan_value, quantize_gain, quantize_time
from .grammar import MAX_EVENTS as V11_MAX_EVENTS, event_style
from .semantics import ACT_ROLE, UNKNOWN_ROLE, event_semantic_errors, role_kind
from .spacewords import _FAR, _NEAR, _VERY_FAR, LEGACY_RULES, V2_RULES, apply_space, read_space

# -- the lexicon ---------------------------------------------------------------
# role -> phrases for one occurrence. "|" separates a plural form used for counts
# ("two knocks"); roles without one say counts as "... twice" / "x3".
ROLE_PHRASES: dict[str, list[str]] = {
    "whoosh": ["whoosh|whooshes", "swoosh|swooshes", "swish|swishes", "woosh|wooshes",
               "air whoosh", "swipe|swipes", "pass-by whoosh", "whooshing sound", "zip|zips", "swoosh transition"],
    "impact": ["impact|impacts", "hit|hits", "cinematic hit|cinematic hits", "boom|booms", "trailer hit|trailer hits",
               "braam", "thud|thuds", "low boom|low booms"],
    "ui_pop": ["pop|pops", "ui pop|ui pops", "bubble pop|bubble pops", "blip|blips", "bloop|bloops",
               "coin pickup|coin pickups", "item pickup", "like button pop", "plop|plops",
               "button pop", "collect sound", "power-up pickup"],
    "riser": ["riser|risers", "tension riser", "build-up", "rising tension", "uplifter", "suspense build",
              "tension build", "risers going up"],
    "swell": ["swell|swells", "shimmer swell", "shimmering swell", "magic swell", "sparkle swell", "reverse swell",
              "airy swell", "shimmer", "glowing swell"],
    "click": ["click|clicks", "ui click|ui clicks", "button click|button clicks",
              "toggle click", "menu click|menu clicks"],
    "bell": ["notification ding|notification dings", "ding|dings", "chime|chimes", "bell|bells", "ping|pings",
             "message chime", "success chime", "alert chime", "level up chime", "ding sound",
             "new message sound", "achievement chime"],
    "sub_drop": ["sub drop|sub drops", "bass drop|bass drops", "deep drop", "808 drop", "low end drop", "sub boom",
                 "bass hit", "rumbling drop", "deep bass drop"],
    "glitch": ["glitch|glitches", "digital glitch", "error glitch", "data glitch", "stutter", "error sound",
               "broken signal", "digital stutter", "bitcrush glitch", "malfunction sound"],
    "noise_sweep": ["noise sweep|noise sweeps", "white noise sweep", "filter sweep", "sweep|sweeps",
                    "transition sweep", "airy sweep"],
    "thunder": ["thunder", "thunderclap|thunderclaps", "rumble of thunder", "rolling thunder", "thunder crack",
                "lightning crack", "thunderstorm rumble", "thunder boom|thunder booms"],
    "door_slam": ["door slam|door slams", "slamming door", "door slamming shut", "door banging shut", "slammed door",
                  "door shutting hard", "door bang|door bangs"],
    "knock": ["knock|knocks", "knock on the door", "knocking", "door knock|door knocks", "rap on the door",
              "knuckles on wood", "someone knocking"],
    "footsteps": ["footsteps", "steps", "someone walking", "walking", "foot steps", "boots walking",
                  "running footsteps", "person walking by", "pacing", "someone approaching"],
    "water_drop": ["water drop|water drops", "drip|drips", "droplet|droplets", "dripping", "drop of water",
                   "cave drip|cave drips", "plink of water"],
    "explosion": ["explosion|explosions", "blast|blasts", "kaboom", "bomb going off",
                  "detonation|detonations", "grenade blast", "explosive blast"],
    "bird_chirp": ["birds chirping", "bird chirping", "birdsong", "chirping birds", "birds singing", "songbirds",
                   "a bird singing", "tweeting birds", "sparrows", "morning birds", "bird calls",
                   "a little bird", "warbling birds"],
    "crickets": ["crickets", "chirping crickets", "cicadas", "insects at night", "cricket chirps", "bugs chirping",
                 "night insects", "grasshoppers"],
    "wave_crash": ["waves|waves", "wave crashing", "crashing waves", "surf", "breaking waves", "waves on the shore",
                   "ocean waves", "sea waves", "waves rolling in", "the tide", "waves hitting rocks"],
    "wind_gust": ["gust of wind|gusts of wind", "wind gust|wind gusts", "a strong gust", "windy blast",
                  "rush of wind", "blast of wind"],
    "splash": ["splash|splashes", "water splash|water splashes", "something falling in water", "splashing",
               "jump into a pool", "plunge", "stone hitting water", "kerplunk"],
    "frog": ["frog|frogs", "frogs croaking", "croaking", "toad|toads", "bullfrog|bullfrogs", "ribbit",
             "frog croak|frog croaks", "pond frogs"],
    "owl": ["owl|owls", "owl hooting", "hooting owl", "hoot|hoots", "owl hoots", "an owl calling", "night owl",
            "barn owl"],
    "glass_break": ["glass breaking", "breaking glass", "glass shattering", "shattering glass", "window smash",
                    "smashed glass", "glass crash", "a cup breaking", "bottle smashing", "plate shattering",
                    "window breaking", "glass smash|glass smashes"],
    "clock_tick": ["clock ticking", "ticking clock", "tick tock", "tick-tock", "clock tick", "wall clock",
                   "stopwatch ticking", "ticking", "grandfather clock ticking", "timer ticking"],
    "phone_ring": ["phone ringing", "ringing phone", "telephone ring", "phone ring", "old phone ringing",
                   "cell phone ringtone", "landline ringing", "ringtone", "incoming call", "office phone ringing"],
    "keyboard_typing": ["typing", "keyboard typing", "typing on a keyboard", "keyboard clacking", "keystrokes",
                        "someone typing", "mechanical keyboard", "tapping keys", "typing on a laptop",
                        "clicky keyboard"],
    "mouse_click": ["mouse click|mouse clicks", "computer mouse click|computer mouse clicks", "clicking a mouse",
                    "mouse button click", "mouse clicking"],
    "camera_shutter": ["camera shutter", "camera click|camera clicks", "shutter click", "taking a photo",
                       "photo snap", "camera snap", "shutter sound", "dslr shutter", "picture being taken",
                       "snapshot"],
    "paper_rustle": ["paper rustling", "rustling paper", "paper crumpling", "crumpling paper", "page turn",
                     "turning pages", "flipping through papers", "shuffling papers", "crinkling paper",
                     "newspaper rustle"],
    "cork_pop": ["cork pop|cork pops", "champagne pop", "popping a cork", "champagne cork", "bottle uncorking",
                 "cork popping", "wine cork", "celebration cork pop"],
    "coin_drop": ["coins dropping", "coin drop|coin drops", "coins falling", "loose change falling",
                  "money clinking", "coins on a table", "dropping change", "coin clink"],
    "metal_clang": ["metal clang|metal clangs", "clang|clangs", "pipe hit", "metal hit", "pan clanging",
                    "metal clank", "anvil strike", "dropping a wrench", "clanging metal", "steel clang"],
    "wood_creak": ["wood creak|wood creaks", "creaking", "creaky floorboard", "floor creaking", "creaking wood",
                   "stairs creaking", "creak"],
    "heartbeat": ["heartbeat", "heart beating", "heart pounding", "pounding heart", "pulse", "beating heart",
                  "thumping heartbeat", "heart thumping"],
    "applause": ["applause", "clapping", "audience clapping", "crowd applause", "people clapping",
                 "round of applause", "hand claps", "audience applause", "ovation"],
    "pouring_water": ["pouring water", "water pouring", "pouring a drink", "filling a glass", "pouring tea",
                      "pouring coffee", "glass being filled", "water poured into a cup", "pouring juice"],
    "can_opening": ["can opening", "soda can opening", "opening a soda can", "can crack", "can of soda", "pop tab",
                    "fizzy can", "beer can opening", "opening a can"],
    "clock_alarm": ["alarm clock", "alarm going off", "alarm ringing", "wake up alarm", "beeping alarm",
                    "alarm beeping", "clock alarm", "timer beeping", "kitchen timer"],
    "punch": ["punch|punches", "hit to the face", "fist hit", "body blow|body blows", "punching", "smack|smacks",
              "fight punch|fight punches", "jab|jabs", "kick|kicks"],
    "sword_clash": ["sword clash|sword clashes", "swords clashing", "blades clashing", "clashing swords",
                    "sword hit|sword hits", "steel on steel", "metal blades", "sword strike|sword strikes"],
    "gunshot": ["gunshot|gunshots", "gun shot|gun shots", "pistol shot|pistol shots", "rifle shot|rifle shots",
                "shot|shots", "gunfire", "bang of a gun", "firing a gun", "handgun shot|handgun shots"],
    "car_horn": ["car horn|car horns", "honk|honks", "horn honking", "car honking", "beep of a car horn",
                 "taxi horn", "truck horn", "honking horn", "horn blast"],
    "siren": ["siren", "police siren", "ambulance siren", "fire truck siren", "sirens", "emergency siren",
              "wailing siren", "cop car siren"],
    "engine": ["engine", "car engine", "engine revving", "motor running", "engine idling", "truck engine",
               "motorcycle engine", "revving engine", "engine starting"],
    "church_bell": ["church bell|church bells", "church bells ringing", "bell tower", "tolling bell",
                    "cathedral bells", "chapel bell", "temple bell"],
    "fireworks": ["fireworks", "firework|fireworks", "fireworks exploding", "firecrackers", "fireworks show",
                  "new year fireworks", "rockets bursting"],
    "toilet_flush": ["toilet flush|toilet flushes", "flushing toilet", "toilet flushing", "a flush", "flushing the toilet",
                     "loo flushing", "toilet being flushed", "bathroom toilet flush"],
    "vacuum_cleaner": ["vacuum cleaner|vacuum cleaners", "vacuum", "hoover", "vacuuming", "hoovering",
                       "vacuum cleaner running", "someone vacuuming", "handheld vacuum", "dustbuster"],
    "washing_machine": ["washing machine|washing machines", "washer", "laundry machine", "washing machine spinning",
                        "spin cycle", "washing machine running", "front loader", "laundry tumbling"],
    "brushing_teeth": ["brushing teeth", "toothbrush|toothbrushes", "teeth brushing", "brushing my teeth",
                       "electric toothbrush", "someone brushing their teeth", "scrubbing teeth"],
    # the game kit (v2)
    "hooves": ["hooves", "horse galloping", "galloping horse", "hoofbeats", "horse hooves", "horse trotting",
               "horse cantering", "galloping", "clip clop of hooves", "horse running"],
    "bow_shot": ["bow shot|bow shots", "arrow shot|arrow shots", "shooting an arrow", "bow firing", "bowstring twang",
                 "crossbow shot|crossbow shots", "archer firing", "loosing an arrow"],
    "arrow_hit": ["arrow hit|arrow hits", "arrow impact|arrow impacts", "arrow thunk", "arrow hitting a target",
                  "arrow into wood", "arrow striking a shield", "arrow lands in a tree"],
    "gun_reload": ["gun reload|gun reloads", "reloading a gun", "reload", "pistol reload", "rifle reload",
                   "racking a shotgun", "chambering a round", "gun cocking", "bolt action reload"],
    "shell_drop": ["shell casings dropping", "bullet casings falling", "brass casings", "shells hitting the floor",
                   "spent shells", "casings tinkling", "shell drop|shell drops"],
    "sword_draw": ["sword draw", "drawing a sword", "unsheathing a sword", "sword unsheathed", "blade drawn",
                   "sword out of its sheath", "pulling a sword"],
    "chest_open": ["chest opening", "treasure chest opening", "opening a chest", "lifting a chest lid",
                   "loot chest", "old trunk opening", "chest lid"],
    "lever_pull": ["lever pull|lever pulls", "pulling a lever", "throwing a lever", "lever clunk",
                   "rusty lever", "ratchet lever"],
    "body_fall": ["body fall|body falls", "body falling", "someone collapsing", "body hits the floor",
                  "falling to the ground", "body drop|body drops", "knocked down"],
    "landing": ["landing|landings", "jump landing", "landing from a jump", "feet landing", "hitting the ground",
                "landing on the floor"],
    # the home kit (v2)
    "doorbell": ["doorbell|doorbells", "doorbell ringing", "door chime", "someone ringing the doorbell",
                 "front door bell", "doorbell chime"],
    "scissors_cut": ["scissors", "scissors cutting", "cutting with scissors", "snipping scissors", "scissors snip",
                     "cutting paper", "shears snipping"],
    "tape_pull": ["packing tape", "tape being pulled", "tape pull", "tape ripping", "duct tape", "tape gun",
                  "sticky tape", "pulling tape off the roll", "taping a box"],
    "plastic_bag_rustle": ["plastic bag|plastic bags", "plastic bag rustling", "rustling bag", "crinkling plastic",
                           "carrier bag", "shopping bag rustle", "crinkly wrapper", "bin bag"],
    "phone_vibrate": ["phone vibrating", "phone vibrate", "vibrating phone", "phone on vibrate", "phone buzzing",
                      "buzzing phone on a table", "silent mode phone", "vibration alert"],
    "light_switch": ["light switch|light switches", "flicking the light switch", "lights switched on",
                     "flipping a light switch", "wall switch", "lamp switch", "turning on the lights"],
    "book_close": ["book closing", "closing a book", "book snapped shut", "book shut", "shutting a book",
                   "hardback book closing", "book being closed"],
    "dripping_tap": ["dripping tap", "a leaky tap", "leaking faucet", "tap dripping into the sink",
                     "drip from a tap", "a faucet that won't stop dripping", "drips from a tap into a basin",
                     "drip drip of a leaky faucet"],
    "tap_running": ["running tap", "tap running", "faucet running", "water running from the tap",
                    "kitchen sink running", "turning on the tap", "running water in a sink", "the faucet on"],
    "boiling_water": ["boiling water", "a pot boiling", "water boiling in a pan", "simmering pot", "a rolling boil",
                      "bubbling pot on the stove", "pasta water boiling", "a saucepan bubbling"],
    "rain_on_window": ["rain on the window", "rain against the glass", "raindrops on a window pane",
                       "rain tapping the window", "rain on a skylight", "rain lashing the window",
                       "drops hitting the window", "rain on the windowpane"],
    "rain_on_umbrella": ["rain on an umbrella", "under an umbrella in the rain", "raindrops on an umbrella",
                         "rain pattering on an umbrella", "umbrella in a downpour", "rain drumming on an umbrella",
                         "standing under an umbrella", "drops on an umbrella"],
    "bath_filling": ["bath filling", "running a bath", "filling the bathtub", "bathtub filling up", "bath taps on",
                     "water filling a tub", "drawing a bath", "the tub filling"],
    "shower": ["shower running", "a running shower", "someone in the shower", "the shower turned on",
               "water from the shower head", "taking a shower", "shower spray", "a hot shower"],
    "footsteps_gravel": ["footsteps on gravel", "walking on gravel", "gravel footsteps", "crunching gravel steps",
                         "steps on a gravel path", "boots on gravel", "running on gravel", "walking on stones"],
    "footsteps_snow": ["footsteps in snow", "walking in snow", "snow crunching underfoot", "crunching snow steps",
                       "boots in the snow", "steps in fresh snow", "walking through deep snow", "snow footsteps"],
    "footsteps_wood": ["footsteps on wooden boards", "walking on floorboards", "steps on a wooden deck",
                       "hollow floorboard steps", "boots on a wooden porch", "footsteps on a wooden bridge",
                       "walking on a hollow wood floor", "wooden stairs footsteps"],
    "footsteps_leaves": ["footsteps on dry leaves", "walking through leaves", "crunching leaves underfoot",
                         "steps on the forest floor", "walking through autumn leaves", "leaves crunching steps",
                         "walking over crunchy leaves", "rustling leaf footsteps"],
    "footsteps_metal": ["footsteps on metal", "walking on a metal grate", "steps on a catwalk", "metal stairs footsteps",
                        "boots on a steel deck", "clanging footsteps", "walking on a metal walkway",
                        "footsteps on a steel bridge"],
    "footsteps_water": ["footsteps in puddles", "splashing through puddles", "walking through water", "wet footsteps",
                        "wading through shallow water", "steps splashing", "running through puddles",
                        "sloshing footsteps"],
    "branch_snap": ["branch snap|branch snaps", "twig snap|twig snaps", "a stick breaking", "branch snapping",
                    "twig cracking underfoot", "stepping on a twig", "a branch cracks", "snapping a stick"],
    "rock_fall": ["rock fall|rock falls", "falling rocks", "rocks tumbling", "a rockslide", "stones falling",
                  "falling debris", "rubble falling", "a boulder crashing down", "rocks clattering down"],
    "fire_crackle": ["a fire crackling", "crackling logs", "logs popping", "popping embers",
                     "fire pops and crackles", "wood crackling in the fireplace", "crackling campfire logs",
                     "embers crackling"],
    # kitchen (v0.2)
    "frying_sizzle": ["frying", "sizzling", "bacon sizzling", "sizzling pan", "eggs frying",
                      "deep fryer", "stir fry", "hot oil sizzling", "steak sizzling", "food frying",
                      "onions frying"],
    "cutlery_clink": ["cutlery clinking", "clinking cutlery", "silverware", "knife and fork", "fork on a plate",
                      "spoon stirring", "stirring a cup", "spoon in a mug", "utensils clinking",
                      "eating with a knife and fork"],
    "chopping": ["chopping", "chopping vegetables", "knife chopping", "cutting board", "dicing onions",
                 "slicing carrots", "mincing herbs", "cleaver chopping", "chopping onions", "chopping on a board"],
    "microwave_beep": ["microwave beep|microwave beeps", "microwave beeping", "microwave done", "microwave ding",
                       "microwave oven beeping", "microwave|microwaves"],
    "cup_set_down": ["mug set down", "cup set down", "putting a mug down", "setting down a cup",
                     "coffee mug on a table", "cup on a saucer", "mug placed on the table", "teacup on a saucer",
                     "mug on the table"],
    "cabinet_close": ["cabinet closing", "cupboard closing", "cupboard door", "kitchen cabinet",
                      "cabinet door shutting", "drawer closing", "closing a drawer", "shutting the cupboard",
                      "cupboard|cupboards"],
    "bottle_open_fizz": ["soda bottle opening", "opening a soda bottle", "bottle opening",
                         "beer bottle opening", "bottle cap coming off", "bottle of sparkling water opening",
                         "opening a bottle of soda", "bottle of pop opening"],
    # street (v0.2)
    "car_door": ["car door|car doors", "car door closing", "car door shutting", "closing a car door",
                 "car door opening", "opening a car door", "shutting the car door", "car door thud",
                 "van door closing", "car door shut"],
    "car_pass": ["car passing|cars passing", "car passing by", "passing car|passing cars", "car going past",
                 "car driving past", "car pass-by", "car driving by",
                 "car zooming past", "car passing on a wet road"],
    "bicycle_bell": ["bicycle bell|bicycle bells", "bike bell|bike bells", "bell on a bike", "ringing a bike bell",
                     "cyclist ringing a bell", "bicycle bell ringing", "bike bell ring"],
    "drill": ["drill|drills", "power drill", "cordless drill", "electric drill", "drilling", "drilling a hole",
              "drilling into wood", "drilling into the wall", "screwdriver drill", "hammer drill", "drill whirring"],
    "hammer_nail": ["hammering|hammering nails", "hammer and nail", "hammering a nail", "nailing a board",
                    "hammer blows", "someone hammering", "hammer hitting a nail", "carpenter hammering",
                    "hammer|hammers"],
    "lawn_mower": ["lawn mower|lawn mowers", "lawnmower|lawnmowers", "mowing the lawn", "mowing the grass",
                   "grass cutter", "mower running", "push mower", "someone mowing", "lawn mower starting"],
    "traffic_light_beep": ["crossing signal", "pedestrian crossing", "crosswalk beeping", "crossing beeps",
                           "traffic light beeping", "pedestrian signal", "crosswalk signal", "walk signal",
                           "pelican crossing", "crossing button beeping"],
    # pocket (v0.2)
    "velcro_rip": ["velcro|velcro strap", "velcro ripping", "ripping velcro", "velcro tearing", "velcro being opened",
                   "hook and loop", "velcro shoes", "velcro wallet", "opening a velcro strap"],
    "paper_tear": ["paper tearing", "tearing paper", "ripping paper", "paper ripping", "torn paper",
                   "tearing a page", "ripping out a page", "tearing cardboard", "paper being torn", "ripping up a letter"],
    "match_strike": ["match strike", "striking a match", "match being struck", "lighting a match", "matchstick",
                     "match lighting", "a match flaring", "struck match"],
    "lighter_flick": ["lighter|lighters", "flicking a lighter", "lighter flick", "cigarette lighter", "zippo",
                      "lighting a cigarette", "lighter clicking", "lighter flame", "flick of a lighter"],
    "coins_jingle": ["coins in a pocket", "change in a pocket", "jingling change", "change jingling",
                     "shaking coins", "coins rattling in a hand", "pocket change", "jingling coins in a pocket",
                     "coins jingling in a hand"],
    # sports (v0.2)
    "basketball_bounce": ["basketball|basketballs", "basketball bouncing", "dribbling a basketball", "dribbling", "bouncing a basketball", "basketball dribble", "basketball on a court", "shooting hoops"],
    "tennis_hit": ["tennis|tennis match", "tennis racket", "tennis ball being hit", "hitting a tennis ball", "tennis serve", "tennis rally", "tennis shot", "racket hitting a ball"],
    "ping_pong": ["ping pong|ping-pong", "table tennis", "ping pong ball", "ping pong rally", "ping pong paddle", "table tennis ball", "ping pong table"],
    "bowling_strike": ["bowling|bowling alley", "bowling strike", "bowling ball", "bowling pins", "ten pin bowling", "a strike at the bowling alley", "knocking down pins", "bowling ball rolling"],
    "whistle_blow": ["referee whistle", "referee's whistle", "whistle blow", "whistle blowing", "blowing a whistle", "sports whistle", "coach's whistle", "pea whistle", "police whistle", "final whistle", "a whistle blast"],
    "skateboard_roll": ["skateboard|skateboards", "skateboarding", "skateboard rolling", "skater rolling", "skateboard wheels", "skating on a skateboard", "a skater rolls past", "skateboard on concrete"],
    "bouncing_ball": ["bouncing ball", "ball bouncing", "rubber ball", "a ball bounces", "superball", "ball dropped on the floor", "ball bouncing on the floor", "dropping a ball"],
}

# Impulsive roles: a count means that many events in a row ("three gunshots").
COUNTABLE = {
    "whoosh", "impact", "ui_pop", "click", "bell", "sub_drop", "glitch", "thunder", "door_slam", "knock",
    "water_drop", "explosion", "splash", "glass_break", "mouse_click", "camera_shutter", "cork_pop", "coin_drop",
    "metal_clang", "punch", "sword_clash", "gunshot", "car_horn", "can_opening", "wave_crash", "wind_gust",
    "church_bell", "frog", "owl", "wood_creak", "noise_sweep", "swell",
    "bow_shot", "arrow_hit", "gun_reload", "sword_draw", "chest_open", "lever_pull", "body_fall", "landing",
    "doorbell", "scissors_cut", "tape_pull", "light_switch", "book_close",
    "branch_snap", "rock_fall",
    "cup_set_down", "cabinet_close",
    "car_door", "bicycle_bell",
    "match_strike", "lighter_flick", "velcro_rip", "paper_tear",
    "basketball_bounce", "tennis_hit", "whistle_blow", "bowling_strike",
}
# LABELLING 17.64: legacy roles the law counts as hits though COUNTABLE (the legacy generator's
# set, kept as it is for the legacy digest) leaves them out; counted in v11 (fields) mode only.
from .lawtables import stay_hit as _stay_hit  # noqa: E402
from .semantics import NEW_ROLES as _NEW_ROLES  # noqa: E402

STAY_HIT = _stay_hit(COUNTABLE, _NEW_ROLES)
# Gap from one event's start to the next of the same role in a counted run.
SPACING = {
    "whoosh": 0.6, "impact": 1.2, "ui_pop": 0.25, "click": 0.3, "bell": 0.8, "sub_drop": 1.5, "glitch": 0.35,
    "thunder": 4.5, "door_slam": 1.4, "knock": 0.9, "water_drop": 0.6, "explosion": 2.5, "splash": 1.2,
    "glass_break": 1.8, "mouse_click": 0.45, "camera_shutter": 0.7, "cork_pop": 1.0, "coin_drop": 1.2,
    "metal_clang": 1.2, "punch": 0.5, "sword_clash": 0.8, "gunshot": 0.7, "car_horn": 1.3, "can_opening": 1.2,
    "wave_crash": 3.5, "wind_gust": 3.0, "church_bell": 2.5, "frog": 2.0, "owl": 2.6, "wood_creak": 1.8,
    "noise_sweep": 1.6, "swell": 1.6,
    "bow_shot": 1.2, "arrow_hit": 0.9, "gun_reload": 1.8, "sword_draw": 1.6, "chest_open": 2.2, "lever_pull": 2.2,
    "body_fall": 1.4, "landing": 0.9,
    "doorbell": 3.0, "scissors_cut": 1.6, "tape_pull": 1.4, "light_switch": 0.5, "book_close": 0.8,
    "branch_snap": 0.9, "rock_fall": 2.5,
    "cup_set_down": 0.9, "cabinet_close": 1.2,
    "car_door": 1.5, "bicycle_bell": 1.0,
    "match_strike": 2.4, "lighter_flick": 2.4, "velcro_rip": 1.4, "paper_tear": 1.7,
    "basketball_bounce": 2.2, "tennis_hit": 1.6, "whistle_blow": 2.2,
    "bowling_strike": 4.5,
}
# How long after an event starts the next thing in a sequence may begin.
HOLD = {
    "thunder": 3.0, "explosion": 1.8, "wave_crash": 3.0, "wind_gust": 2.5, "church_bell": 3.0, "riser": None,
    "swell": None, "fireworks": 3.0, "glass_break": 1.0, "metal_clang": 1.0, "sub_drop": 0.8, "impact": 0.6,
    "door_slam": 0.7, "splash": 0.8, "car_horn": 1.0, "coin_drop": 1.0, "cork_pop": 0.6,
    "branch_snap": 0.5, "rock_fall": 2.0,
    "microwave_beep": 2.0, "bottle_open_fizz": 1.0, "cup_set_down": 0.3, "cabinet_close": 0.5,
    "car_door": 0.6, "car_pass": 2.5, "bicycle_bell": 0.6, "hammer_nail": 2.0, "drill": 2.0,
    "velcro_rip": 0.6, "paper_tear": 1.0, "match_strike": 1.2, "lighter_flick": 1.2,
    "coins_jingle": 1.2,
    "basketball_bounce": 1.0, "tennis_hit": 0.8, "ping_pong": 1.5,
    "bowling_strike": 3.0, "whistle_blow": 0.6, "bouncing_ball": 2.0,
}
# Long, continuous sources that layer under the rest instead of queueing.
CONTINUOUS = {
    "footsteps", "bird_chirp", "crickets", "keyboard_typing", "clock_tick", "phone_ring", "heartbeat", "applause",
    "pouring_water", "paper_rustle", "engine", "siren", "clock_alarm", "fireworks",
    "vacuum_cleaner", "washing_machine", "brushing_teeth",
    "plastic_bag_rustle", "phone_vibrate",
    "dripping_tap", "tap_running", "boiling_water", "rain_on_window", "rain_on_umbrella", "bath_filling", "shower",
    "footsteps_gravel", "footsteps_snow", "footsteps_wood", "footsteps_leaves", "footsteps_metal", "footsteps_water",
    "fire_crackle",
    "frying_sizzle", "cutlery_clink", "chopping",
    "lawn_mower", "traffic_light_beep",
}
# Things a planner should leave out: a voice, music, a vocal animal.
UNSUPPORTED = [
    "a dog barking", "dogs barking", "a cat meowing", "people talking", "someone laughing", "a baby crying",
    "a rooster", "a man shouting", "kids playing", "background music", "a piano melody", "someone singing",
    "a crow cawing", "cows mooing", "a woman screaming", "a crowd chatting", "a guitar strum", "a voice saying hello",
    "sheep", "a horse neighing", "a parrot", "chickens clucking", "a lion roar", "a sneeze", "someone coughing",
]
UNSUPPORTED_FRAMES = ["{x}", "no {x}", "without {x}", "(no {x})", "but no {x}", "minus {x}", "{x} in the distance"]

# -- places, moods, modifiers ----------------------------------------------------

TEXTURE_PLACES: dict[str, list[str]] = {
    "room_cold": ["in a room", "indoors", "in an empty room", "in a hallway", "in a quiet house", "inside",
                  "in a basement", "in a warehouse", "in a corridor", "in an apartment", "in a big hall"],
    "wind": ["on a windy hill", "in the wind", "on a mountain", "in a desert", "on a cliff", "in a blizzard",
             "on a windy day", "outside in strong wind", "on a rooftop in the wind"],
    "city_hum": ["in the city", "in a city", "downtown", "in a busy city", "in an urban area", "in the subway",
                 "in a mall", "in a cafe", "in a restaurant", "in a busy office"],
    "vinyl": ["on vinyl", "lo-fi", "with vinyl crackle", "like an old record", "retro", "on an old record player",
              "nostalgic lo-fi", "old film style"],
    "drone": ["in a void", "in a cave", "underground", "in a dungeon", "in a haunted house", "in a crypt",
              "in an abandoned building", "with a low drone", "in a horror scene", "in a graveyard"],
    "rain": ["in the rain", "during a rainstorm", "on a rainy day", "with rain falling", "in a downpour",
             "with heavy rain", "on a rainy night", "under the rain", "in a storm"],
    "fire": ["by a campfire", "by the fireplace", "near a fire", "by a bonfire", "next to a fire",
             "around a campfire", "by the hearth", "with a fire burning"],
    "sci_fi": ["on a spaceship", "in space", "in a sci-fi lab", "aboard a starship", "on a space station",
               "in a futuristic city", "in a cyberpunk alley", "in a reactor room", "in an alien base"],
    "ocean": ["at the beach", "on the beach", "by the sea", "at the seaside", "on the shore", "on a boat",
              "by the ocean", "at the coast", "on a pier", "at the harbor"],
    "stream": ["by a stream", "near a river", "by a brook", "next to a creek", "by a waterfall", "at the riverside",
               "near a babbling brook", "by running water"],
    "forest": ["in the forest", "in the woods", "in a park", "in a garden", "in the jungle", "in a meadow",
               "in the countryside", "in a forest clearing", "at dawn in the woods", "under the trees"],
    "night": ["at night", "on a summer night", "in a swamp", "by a pond at night", "at a campsite at night",
              "late at night outside", "on a still night", "out in the countryside at night"],
    "traffic": ["on a busy street", "in traffic", "at an intersection", "by the highway", "on a city street",
                "at a junction", "by a busy road", "in rush hour traffic", "on the road"],
}
TEXTURE_BARE = {  # the place said as a bed on its own
    "room_cold": ["room tone", "empty room tone"],
    "wind": ["wind", "howling wind", "whistling wind", "wind blowing", "the wind howling", "wind ambience"],
    "city_hum": ["city ambience", "city hum"], "vinyl": ["vinyl crackle", "record crackle"],
    "drone": ["low drone", "droning ambience"], "rain": ["rain", "rainfall", "rain ambience"],
    "fire": ["a fire burning", "fireplace ambience", "campfire"], "sci_fi": ["sci-fi ambience", "spaceship hum"],
    "ocean": ["ocean ambience", "the sea"], "stream": ["a babbling brook", "running stream"],
    "forest": ["forest ambience", "woodland ambience"], "night": ["night ambience", "night sounds"],
    "traffic": ["traffic", "street traffic", "traffic noise"],
}
MOOD_WORDS: dict[str, list[str]] = {
    "calm": ["calm", "relaxing", "peaceful", "soothing", "serene", "chill", "tranquil"],
    "warm": ["warm", "cozy", "cosy", "friendly", "homey", "comforting"],
    "playful": ["playful", "fun", "cartoony", "silly", "bouncy", "cute", "whimsical"],
    "hopeful": ["hopeful", "uplifting", "inspiring", "optimistic", "triumphant"],
    "bright": ["bright", "cheerful", "happy", "sunny", "sparkly", "upbeat"],
    "tense": ["tense", "suspenseful", "nervous", "anxious", "thriller", "urgent", "stressful"],
    "dark": ["dark", "ominous", "gloomy", "sad", "grim", "menacing", "brooding"],
    "eerie": ["eerie", "creepy", "spooky", "scary", "haunting", "unsettling", "mysterious", "ghostly"],
    "neutral": ["neutral", "plain", "simple", "realistic", "natural", "clean"],
    "intense": ["intense", "epic", "action-packed", "aggressive", "dramatic", "chaotic"],
}
MODS = {
    "soft": (["soft", "quiet", "gentle", "faint", "subtle", "muffled", "low-volume"], -8.0),
    "distant": (["distant", "far away", "faraway", "far off", "in the distance", "far-off"], -10.0),
    "loud": (["loud", "huge", "massive", "big", "powerful", "booming", "very loud", "heavy"], 4.0),
    "close": (["close", "up close", "close-up", "right next to you", "nearby"], 2.0),
}
LENGTH_MODS = {"quick": (["quick", "short", "brief", "fast", "snappy", "tiny"], 0.6),
               "long": (["long", "slow", "lingering", "extended", "drawn-out", "sustained"], 1.6)}
PAN_MODS = {"left": (["on the left", "from the left", "left side", "panned left"], -0.75),
            "right": (["on the right", "from the right", "right side", "panned right"], 0.75)}
NUMBER_WORDS = {2: ["two", "2", "a couple of", "a pair of", "a couple"], 3: ["three", "3", "a few"],
                4: ["four", "4", "several"], 5: ["five", "5"]}
NUM_NAMES = {2: "two", 3: "three", 4: "four", 5: "five"}
# Vague quantities: one canonical count per word (the only table that says it).
VAGUE_COUNTS = {"a couple of": 2, "a couple": 2, "a pair of": 2, "a few": 3, "several": 4,
                "many": 6, "lots of": 6, "a lot of": 6, "a burst of": 6, "a flurry of": 6}
# A bell or a clock "strikes four": the count said after the verb.
STRIKES = {"church_bell": ["the church bell strikes {n}", "the bell tower strikes {n}", "a church bell strikes {n}",
                           "the old clock tower strikes {n}", "{n} strokes of the church bell", "the church bell tolls {n} times"],
           "bell": ["the bell strikes {n}", "a bell rings {n} times", "{n} strokes of a bell", "the bell chimes {n} times"]}
# Words that ask for nothing: a clause that must not add an event, a bed or a mood.
ROLELESS = ["nothing else", "no music please", "make it sound real", "for the opening titles", "use your best judgement",
            "something like that", "thanks", "please", "if possible", "you know the kind", "like in the movies",
            "for a school project", "it is for a podcast", "keep the mix balanced", "for my portfolio",
            "one take is fine", "mono is fine", "for a client demo", "as a placeholder", "nothing fancy",
            "it plays when the level loads", "for the end of the video", "exactly as described"]
# A longer request framed as a scene: "{b}" is what is heard.
FRAMES = ["for my game intro: {b}", "scene for a trailer: {b}", "{b}. it is for a youtube video",
          "i am making a film and need {b}", "level ambience: {b}", "cutscene: {b}",
          "set the scene: {b}", "background for a story: {b}", "{b}, all in one cue", "picture this: {b}"]
# Places the rule reader (`orb.spacewords`) turns into a space, per space.
SPACE_PLACES: dict[str, list[str]] = {
    "cathedral": ["in a cathedral", "inside a stone church", "in an old chapel", "in a huge cathedral"],
    "hall": ["in a big hall", "in an empty warehouse", "in a school gym", "in a concert hall", "in a hotel lobby"],
    "corridor": ["down the hall", "in a long corridor", "along the corridor", "in a narrow hallway"],
    "stairwell": ["in a stairwell", "on the stairs", "in a concrete staircase"],
    "bathroom": ["in a tiled bathroom", "in the shower", "in a small bathroom"],
    "kitchen": ["in the kitchen", "in a small kitchen"],
    "closet": ["in a closet", "inside a wardrobe", "in a phone booth"],
    "tunnel": ["in a tunnel", "in a concrete underpass", "in the sewer", "in a railway tunnel"],
    "cave": ["in a cave", "in a deep cavern", "inside a dark cave"],
    "car": ["inside a parked car", "in my car", "from inside the car"],
    "living_room": ["in the living room", "in my bedroom", "in a small office", "in a quiet house"],
    "next_room": ["in the next room", "next door", "through the wall", "from upstairs", "behind a closed door"],
    "street": ["in a narrow alley", "on the street", "in a courtyard", "on a busy street"],
    "forest": ["in the woods", "in a pine forest", "in a dense forest"],
    "field": ["in an open field", "outside", "in the backyard", "in a big meadow"],
}
# Distance words said after one sound ("a knock far away").
DIST_WORDS = ["far away", "in the distance", "very far away", "far off", "nearby", "up close", "right next to me",
              "10 metres away", "3 m away", "20 meters away", "from afar", "across the room"]
OUTDOOR_BEDS = {"wind", "rain", "ocean", "stream", "forest", "night", "traffic", "city_hum"}
INDOOR_SPACES = {"cathedral", "hall", "corridor", "stairwell", "bathroom", "kitchen", "closet", "tunnel", "cave", "car",
                 "living_room", "next_room"}
TIMES_WORDS = {2: ["twice", "two times", "x2", "2 times"], 3: ["three times", "x3", "3 times", "thrice"],
               4: ["four times", "x4", "4 times"], 5: ["five times", "x5", "5 times"]}

# Where a sound lives when the prompt names no place, and its usual mood.
HOME = {
    "wave_crash": "ocean", "splash": "ocean", "bird_chirp": "forest", "crickets": "night", "frog": "night",
    "owl": "night", "thunder": "rain", "wind_gust": "wind", "car_horn": "traffic", "siren": "traffic",
    "engine": "traffic", "church_bell": "city_hum", "fireworks": "city_hum", "applause": "room_cold",
    "keyboard_typing": "room_cold", "phone_ring": "room_cold", "water_drop": "drone", "explosion": "drone",
    "sword_clash": "wind", "gunshot": "drone",
    "toilet_flush": "room_cold", "vacuum_cleaner": "room_cold", "washing_machine": "room_cold",
    "brushing_teeth": "room_cold",
    "doorbell": "room_cold", "scissors_cut": "room_cold", "tape_pull": "room_cold",
    "plastic_bag_rustle": "room_cold", "phone_vibrate": "room_cold", "light_switch": "room_cold",
    "book_close": "room_cold",
    "dripping_tap": "room_cold", "tap_running": "room_cold", "boiling_water": "room_cold", "rain_on_window": "rain",
    "rain_on_umbrella": "rain", "bath_filling": "room_cold", "shower": "room_cold",
    "footsteps_leaves": "forest", "footsteps_snow": "wind", "footsteps_water": "rain", "footsteps_gravel": "forest",
    "branch_snap": "forest", "rock_fall": "wind", "fire_crackle": "night",
    "frying_sizzle": "room_cold", "cutlery_clink": "room_cold", "chopping": "room_cold", "microwave_beep": "room_cold",
    "cup_set_down": "room_cold", "cabinet_close": "room_cold", "bottle_open_fizz": "room_cold",
    "car_door": "traffic", "car_pass": "traffic", "bicycle_bell": "city_hum", "drill": "room_cold",
    "hammer_nail": "room_cold", "lawn_mower": "forest", "traffic_light_beep": "traffic",
    "velcro_rip": "room_cold", "paper_tear": "room_cold",
    "match_strike": "room_cold", "lighter_flick": "room_cold", "coins_jingle": "room_cold",
    "basketball_bounce": "room_cold", "tennis_hit": "wind", "ping_pong": "room_cold",
    "bowling_strike": "room_cold", "whistle_blow": "wind", "skateboard_roll": "city_hum",
    "bouncing_ball": "room_cold",
}
DRY = {"whoosh", "impact", "ui_pop", "riser", "swell", "click", "bell", "sub_drop", "glitch", "noise_sweep",
       "camera_shutter", "mouse_click", "coin_drop"}
ROLE_MOOD = {
    "thunder": "dark", "explosion": "intense", "gunshot": "intense", "sword_clash": "intense", "punch": "intense",
    "siren": "tense", "heartbeat": "tense", "riser": "tense", "glitch": "tense", "clock_tick": "tense",
    "owl": "eerie", "wood_creak": "eerie", "bird_chirp": "calm", "crickets": "calm", "wave_crash": "calm",
    "frog": "calm", "fireworks": "bright", "applause": "hopeful", "cork_pop": "playful", "ui_pop": "playful",
    "bell": "bright", "swell": "hopeful", "coin_drop": "playful", "sub_drop": "dark", "impact": "intense",
    "church_bell": "calm", "door_slam": "tense", "knock": "tense",
    "bow_shot": "tense", "gun_reload": "tense", "sword_draw": "intense", "body_fall": "dark", "chest_open": "playful",
}
TEXTURE_MOOD = {"rain": "calm", "fire": "warm", "drone": "dark", "forest": "calm", "ocean": "calm", "night": "calm",
                "stream": "calm", "sci_fi": "tense", "vinyl": "warm"}

# Whole places said without listing sounds: a canonical scene.
SCENE_PHRASES: dict[str, tuple[list[str], str, str, list[tuple[str, int, str | None]]]] = {
    # name -> (phrases, texture, mood, [(role, count, modifier)])
    "beach": (["a day at the beach", "beach ambience", "a beach in summer", "seaside scene", "beach with birds"],
              "ocean", "calm", [("wave_crash", 1, None), ("bird_chirp", 1, None)]),
    "forest_morning": (["a forest morning", "morning in the woods", "dawn chorus", "sunrise in the forest",
                        "spring morning in the forest"], "forest", "calm", [("bird_chirp", 2, None), ("wind_gust", 1, "soft")]),
    "night_camp": (["camping at night", "a night campsite", "night by the lake", "summer night outdoors",
                    "night in the countryside"], "night", "calm", [("crickets", 1, None), ("owl", 1, "distant")]),
    "kitchen": (["a busy kitchen", "kitchen sounds", "someone cooking", "a cafe kitchen", "making breakfast"],
                "room_cold", "warm", [("pouring_water", 1, None), ("metal_clang", 1, "soft"), ("can_opening", 1, None)]),
    "office": (["an office", "office ambience", "a busy office", "working at a desk", "an open-plan office"],
               "room_cold", "neutral", [("keyboard_typing", 1, None), ("mouse_click", 2, None), ("phone_ring", 1, "distant")]),
    "city_street": (["a city street", "a busy street", "downtown traffic", "rush hour", "a street corner"],
                    "traffic", "neutral", [("engine", 1, None), ("car_horn", 1, "distant"), ("footsteps", 1, None)]),
    "sword_fight": (["a sword fight", "a sword duel", "knights fighting", "a medieval duel", "a samurai duel"],
                    "wind", "intense", [("sword_clash", 3, None), ("whoosh", 1, None), ("punch", 1, None)]),
    "haunted_house": (["a haunted house", "a crumbling old house", "a ghost story", "a horror hallway",
                       "an abandoned mansion"], "drone", "eerie", [("wood_creak", 1, None), ("door_slam", 1, "distant"), ("heartbeat", 1, None)]),
    "storm": (["a thunderstorm", "a storm", "a stormy night", "a rainstorm", "storm rolling in"],
              "rain", "dark", [("thunder", 2, None)]),
    "battle": (["a battle", "a war zone", "a battlefield", "a firefight", "an action scene"],
               "fire", "intense", [("explosion", 2, None), ("gunshot", 3, None)]),
    "celebration": (["a celebration", "a party", "new year's eve", "a birthday party", "a victory celebration"],
                    "city_hum", "bright", [("cork_pop", 1, None), ("applause", 1, None), ("fireworks", 1, None)]),
    "cave": (["a cave", "a dripping cave", "inside a cavern", "an underground cave", "a mine shaft"],
             "drone", "eerie", [("water_drop", 3, None)]),
    "game_win": (["a level up", "a game win", "victory jingle", "achievement unlocked", "level complete"],
                 NO_BED, "bright", [("riser", 1, "quick"), ("ui_pop", 2, None), ("bell", 1, None)]),
    "game_over": (["a game over", "losing a life", "game over sound", "you died", "mission failed"],
                  NO_BED, "dark", [("glitch", 1, None), ("impact", 1, None), ("sub_drop", 1, None)]),
    "trailer": (["a trailer hit", "a movie trailer intro", "a cinematic intro", "a trailer opener", "a film intro"],
                NO_BED, "intense", [("riser", 1, None), ("impact", 1, "loud"), ("sub_drop", 1, None)]),
    "transition": (["a transition", "a scene transition", "a slide transition", "a swipe transition",
                    "a video transition"], NO_BED, "neutral", [("whoosh", 1, None), ("noise_sweep", 1, "soft")]),
    "notification": (["a notification", "a notification sound", "a message alert", "an app alert",
                      "new message"], NO_BED, "bright", [("bell", 1, None)]),
    "western": (["a western shootout", "a saloon shootout", "a wild west duel", "a cowboy standoff",
                 "high noon in a western town"], "wind", "tense", [("gunshot", 2, None), ("door_slam", 1, None), ("footsteps", 1, None)]),
    "construction": (["a construction site", "building work", "workers hammering", "a building site"],
                     "city_hum", "neutral", [("metal_clang", 3, None), ("engine", 1, "distant")]),
    "library": (["a quiet library", "a study room", "a reading room", "studying in a library"],
                "room_cold", "calm", [("paper_rustle", 1, "soft"), ("footsteps", 1, "distant"), ("clock_tick", 1, "soft")]),
    "forge": (["a blacksmith forge", "a blacksmith at work", "forging a sword", "an anvil workshop"],
              "fire", "warm", [("metal_clang", 4, None)]),
    "heist": (["a bank heist", "a heist getaway", "a getaway scene", "a robbery"],
              "traffic", "tense", [("glass_break", 1, None), ("siren", 1, None), ("engine", 1, None)]),
    "stadium": (["a stadium crowd", "a sports arena", "a goal scored", "a touchdown", "the winning point"],
                "city_hum", "intense", [("applause", 1, "loud"), ("whoosh", 1, None)]),
    "cabin_storm": (["a cabin in a storm", "a log cabin during a storm", "a stormy night in a cabin"],
                    "rain", "warm", [("thunder", 1, "distant"), ("wood_creak", 1, None)]),
    "harbor": (["a harbor", "a fishing port", "the docks", "a marina"],
               "ocean", "calm", [("wave_crash", 1, "soft"), ("bird_chirp", 1, None), ("metal_clang", 1, "distant")]),
    "campfire": (["a campfire night", "sitting by the campfire", "roasting marshmallows", "a bonfire at night"],
                 "fire", "warm", [("crickets", 1, None), ("owl", 1, "distant")]),
    "morning": (["a morning routine", "waking up", "a monday morning", "the start of the day"],
                "room_cold", "warm", [("clock_alarm", 1, None), ("footsteps", 1, None), ("pouring_water", 1, None)]),
    "boxing": (["a boxing match", "a fist fight", "a bar fight", "a brawl", "a kung fu fight"],
               "room_cold", "intense", [("punch", 4, None), ("applause", 1, "distant")]),
    "logo": (["a logo reveal", "a logo sting", "an intro sting", "a brand sting", "a youtube intro"],
             NO_BED, "hopeful", [("whoosh", 1, None), ("impact", 1, None), ("swell", 1, None)]),
    "email": (["an email arrived", "you've got mail", "an inbox notification", "a new email"],
              NO_BED, "bright", [("bell", 1, "soft")]),
    "treasure": (["a treasure chest opening", "opening a chest in a game", "loot drop", "finding treasure"],
                 NO_BED, "playful", [("wood_creak", 1, "quick"), ("swell", 1, None), ("ui_pop", 3, None)]),
    "pause": (["a pause menu", "a game pause", "opening the menu", "menu open"],
              NO_BED, "neutral", [("click", 1, None), ("noise_sweep", 1, "quick")]),
    "purchase": (["a purchase", "a payment success", "a cash register", "ka-ching", "a sale", "checkout complete"],
                 NO_BED, "bright", [("coin_drop", 1, None), ("bell", 1, None)]),
    "onboarding": (["an onboarding finish", "a task done", "a success state", "a confirmation", "a toast message"],
                   NO_BED, "bright", [("ui_pop", 1, None), ("bell", 1, "soft")]),
    "jump": (["a jump in a platformer", "a cartoon jump", "a character jumping", "a bounce"],
             NO_BED, "playful", [("ui_pop", 1, None), ("whoosh", 1, "quick")]),
    "error": (["an error sound", "an error", "a failed action", "wrong answer", "access denied"],
              NO_BED, "tense", [("glitch", 1, None), ("click", 1, None)]),
}

FILLERS = ["", "", "", "", "imagine ", "here's what i need: ", "we need ", "our app needs ", "sound of ", "the sound of ", "sfx: ", "sound effect of ", "i need ", "give me ",
           "make ", "can you make ", "audio of ", "a clip of ", "generate ", "create ", "i want ", "foley: ",
           "need a sound: ", "please make ", "something like ", "just "]
SUFFIXES = ["", "", "", "", "", " sound", " sfx", " sound effect", " for my game", " for a video",
            " for an app", " for a podcast intro", " please", " for a short film", " for my youtube video",
            " for a trailer", " ambience", " audio", "!", ".", "..."]
SEQ_JOIN = [" then ", ", then ", " followed by ", ", and then ", ". then ", " and after that ", " -> ", ", after that ",
            " then later ", ", next "]
PAR_JOIN = [" and ", ", ", " with ", " plus ", " & ", " along with ", " over ", " + ", " while ", " as ", " when "]


# Sentence forms ("a door slams", "the phone rings"), so prompts written as a
# little story ("when the character walks in, a door slams") read the same.
_VERB_FORMS = {
    "whoosh": ["something whooshes past", "something swooshes by"],
    "impact": ["something hits hard", "an object thuds down", "the logo hits"],
    "ui_pop": ["a bubble pops", "an item gets picked up", "the player picks up a coin"],
    "riser": ["the tension builds", "it builds up", "the music-free build rises"],
    "swell": ["a shimmer swells up", "a magical sparkle swells"],
    "click": ["a button gets clicked", "a toggle clicks"],
    "bell": ["a bell rings", "a chime plays", "an email arrives", "a message comes in", "a task completes"],
    "sub_drop": ["the bass drops", "a deep boom hits"],
    "glitch": ["the screen glitches", "the signal breaks up", "a robot malfunctions", "a glitchy buzz"],
    "noise_sweep": ["a noise sweeps across", "a filter sweeps up"],
    "thunder": ["thunder rolls", "thunder rumbles overhead", "lightning strikes", "a storm rumbles overhead"],
    "door_slam": ["a door slams", "someone slams the door", "the door bangs shut", "a wooden door slams"],
    "knock": ["someone knocks", "someone knocks on the door", "a knock at the door", "the mailman knocks"],
    "footsteps": ["someone walks in", "a character walks", "someone runs down the hall", "footsteps approach",
                  "someone walks down the stairs"],
    "water_drop": ["water drips", "drops fall from the ceiling"],
    "explosion": ["something explodes", "a bomb goes off", "a cannon fires", "a cannon blast", "a car explodes"],
    "bird_chirp": ["birds sing", "a bird sings", "birds are chirping", "the birds wake up"],
    "crickets": ["crickets chirp", "the crickets are out"],
    "wave_crash": ["waves crash", "the waves roll in", "waves break on the rocks"],
    "wind_gust": ["a gust blows through", "a gust of wind hits"],
    "splash": ["something splashes", "a rock is thrown into the water", "someone dives in", "a fish jumps"],
    "frog": ["frogs croak", "a frog croaks"],
    "owl": ["an owl hoots", "an owl calls out"],
    "glass_break": ["glass shatters", "a window shatters", "a glass falls and breaks", "the vase shatters",
                    "a mug breaks on the floor"],
    "clock_tick": ["a clock ticks", "the clock is ticking", "time ticks away"],
    "phone_ring": ["the phone rings", "a phone starts ringing", "phones ringing", "the phone rings and rings"],
    "keyboard_typing": ["someone types", "a hacker types", "someone types an email", "the password is typed"],
    "mouse_click": ["someone clicks the mouse", "a mouse clicks", "the dev clicks"],
    "camera_shutter": ["a photo is taken", "someone snaps a picture", "a camera snaps"],
    "paper_rustle": ["pages turn", "someone flips a page", "papers rustle", "a letter is unfolded"],
    "cork_pop": ["a cork pops", "the champagne pops", "someone pops the champagne"],
    "coin_drop": ["coins drop", "a coin falls", "a cash register opens", "change spills on the counter"],
    "metal_clang": ["metal clangs", "a blacksmith strikes the anvil", "a pipe falls", "a pot drops"],
    "wood_creak": ["a floorboard creaks", "the stairs creak", "a rocking chair creaks"],
    "heartbeat": ["a heart pounds", "the heart races", "my heart beats"],
    "applause": ["the crowd claps", "everyone claps", "the audience applauds"],
    "pouring_water": ["water pours", "someone pours a drink", "a glass is filled", "coffee is poured into a mug"],
    "can_opening": ["a can cracks open", "someone opens a soda can", "a soda can pops open"],
    "clock_alarm": ["the alarm goes off", "an alarm clock rings", "the timer goes off"],
    "punch": ["someone gets punched", "a fist connects", "a punch lands", "a guy gets hit"],
    "sword_clash": ["swords clash", "blades meet", "a sword is drawn and clashes"],
    "gunshot": ["a gun fires", "someone fires a pistol", "a shot rings out", "shots ring out"],
    "car_horn": ["a car honks", "a driver honks", "a taxi honks"],
    "siren": ["a siren wails", "sirens wail", "the police arrive", "an ambulance siren wails"],
    "engine": ["an engine starts", "a car pulls away", "an engine roars", "a motor starts up"],
    "church_bell": ["a church bell rings", "the bells toll", "the bell tower chimes"],
    "fireworks": ["fireworks go off", "fireworks light up the sky", "rockets burst overhead"],
    "toilet_flush": ["someone flushes the toilet", "the toilet flushes", "a toilet is flushed"],
    "vacuum_cleaner": ["someone vacuums the carpet", "the vacuum cleaner starts", "someone hoovers the floor"],
    "washing_machine": ["the washing machine spins", "the laundry tumbles", "the washer runs"],
    "brushing_teeth": ["someone brushes their teeth", "he brushes his teeth", "she brushes her teeth"],
    "doorbell": ["someone rings the doorbell", "the doorbell rings", "a visitor rings at the door"],
    "scissors_cut": ["someone cuts paper with scissors", "she snips the ribbon", "he cuts out a coupon"],
    "tape_pull": ["someone tapes up a box", "he pulls a strip of tape", "she seals the parcel with tape"],
    "plastic_bag_rustle": ["someone rummages in a plastic bag", "he scrunches up a bag", "she unpacks the shopping"],
    "phone_vibrate": ["a phone vibrates on the table", "his phone buzzes", "her phone goes off on silent"],
    "light_switch": ["someone flicks the light switch", "she turns off the light", "he switches on the lamp"],
    "book_close": ["someone closes a book", "she snaps the book shut", "he shuts his book"],
    "frying_sizzle": ["bacon sizzles in the pan", "eggs fry in a pan", "something sizzles in the pan"],
    "cutlery_clink": ["someone eats with a knife and fork", "a spoon stirs a mug", "cutlery clinks"],
    "chopping": ["someone chops vegetables", "a knife chops on a board", "the chef chops onions"],
    "microwave_beep": ["the microwave beeps", "the microwave finishes", "the microwave beeps that the food is ready"],
    "cup_set_down": ["someone sets a mug down", "a cup is put down on the table", "a mug lands on the table"],
    "cabinet_close": ["a cupboard shuts", "someone closes the cabinet", "a drawer bumps shut"],
    "bottle_open_fizz": ["someone opens a soda bottle", "a bottle of soda is opened", "a fizzy bottle is opened"],
    "car_door": ["someone shuts the car door", "a car door closes", "she gets out of the car"],
    "car_pass": ["a car drives past", "a car goes by on the road", "cars pass on the street"],
    "bicycle_bell": ["a cyclist rings the bell", "a bike bell rings", "someone rings a bicycle bell"],
    "drill": ["someone drills a hole", "a drill whirs into the wall", "he drills into the wood"],
    "hammer_nail": ["someone hammers a nail", "a carpenter hammers", "he nails a board down"],
    "lawn_mower": ["someone mows the lawn", "a neighbour mows the grass", "a lawn mower starts up"],
    "traffic_light_beep": ["the crossing signal beeps", "the pedestrian light beeps", "the walk signal beeps"],
    "velcro_rip": ["someone rips open a velcro strap", "he undoes the velcro", "she rips the velcro open"],
    "paper_tear": ["someone tears a sheet of paper", "she rips up the letter", "he tears out a page"],
    "match_strike": ["someone strikes a match", "a match is struck", "she lights a match"],
    "lighter_flick": ["someone flicks a lighter", "he lights a cigarette", "she sparks a lighter"],
    "coins_jingle": ["coins jingle in his pocket", "someone jingles the change in a pocket",
                     "she shakes coins in her hand"],
    "basketball_bounce": ["someone dribbles a basketball", "he bounces the basketball", "the ball bounces on the court"],
    "tennis_hit": ["she hits the tennis ball", "a player serves", "he returns the ball with his racket"],
    "ping_pong": ["they play ping pong", "a ping pong ball bounces on the table", "he serves at table tennis"],
    "bowling_strike": ["someone bowls a strike", "the bowling ball knocks the pins down", "she rolls a bowling ball"],
    "whistle_blow": ["the referee blows the whistle", "a coach blows a whistle", "the whistle blows for full time"],
    "skateboard_roll": ["a skater rolls past", "someone rides a skateboard", "he skates down the street"],
    "bouncing_ball": ["a ball bounces across the floor", "someone drops a rubber ball", "the ball bounces away"],
}
for _r, _v in _VERB_FORMS.items():
    ROLE_PHRASES[_r] = ROLE_PHRASES[_r] + _v

# Places that say a bed in other words.
_MORE_PLACES = {
    "room_cold": ["in a library", "in a cabin", "in a classroom", "in a lobby", "in a bank", "in an elevator",
                  "in a garage", "in a studio", "at home"],
    "wind": ["in a canyon", "on a mountain top", "on the tundra", "in a western town", "on an open moor"],
    "city_hum": ["in a stadium", "at a construction site", "in a saloon", "at a market", "in a hotel lobby",
                 "at an arcade", "at a festival"],
    "fire": ["in a blacksmith forge", "by a wood stove", "in a cabin by the fire"],
    "drone": ["in a bunker", "in a disused corridor", "in a sewer", "in a tomb"],
    "night": ["at dusk", "at midnight outside", "on a country road at night"],
    "forest": ["at a picnic", "in a backyard", "on a hiking trail", "in a rainforest"],
    "ocean": ["on a ship deck", "at a lighthouse", "on a sailboat"],
    "rain": ["in a cabin during a storm", "on a tin roof in the rain", "at a bus stop in the rain"],
    "sci_fi": ["in a cockpit", "inside a robot", "in a hacker den"],
}
for _t, _v in _MORE_PLACES.items():
    TEXTURE_PLACES[_t] = TEXTURE_PLACES[_t] + _v

# Machines (v2 wave, render/kit_machines.py): names, sentence forms, where they
# live and their mood. Kept in one block so the other kits' blocks merge cleanly.
_MACHINE_PHRASES = {
    "helicopter": ["helicopter|helicopters", "chopper|choppers", "helicopter flying over", "helicopter hovering",
                   "police helicopter", "rescue helicopter", "helicopter rotor blades", "news chopper overhead",
                   "a helicopter flies over", "a chopper hovers above", "the helicopter lands"],
    "airplane": ["airplane|airplanes", "plane|planes", "jet|jets", "aircraft", "airliner", "plane flying overhead",
                 "jet flyover", "propeller plane", "small prop plane", "inside an airplane cabin",
                 "a plane flies over", "a jet roars overhead", "a plane takes off"],
    "train": ["train|trains", "passing train", "freight train", "train on the tracks", "railway",
              "train passing by", "subway train", "clattering train", "inside a train carriage",
              "a train goes by", "a train rumbles past", "the train clatters along the tracks"],
    "chainsaw": ["chainsaw|chainsaws", "chain saw", "chainsaw revving", "chainsaw cutting wood",
                 "lumberjack chainsaw", "chainsaw cutting a log", "a chainsaw starts up", "someone revs a chainsaw",
                 "a chainsaw cuts through a log"],
    "hand_saw": ["hand saw", "handsaw", "sawing wood", "wood sawing", "sawing a plank", "carpenter sawing",
                 "hacksaw", "someone saws a board", "a carpenter saws through wood"],
    "insects_buzz": ["buzzing fly", "fly buzzing", "flies buzzing", "bee buzzing", "bees buzzing", "bumblebee",
                     "wasp", "insect buzzing", "buzzing insects", "a fly buzzes around",
                     "a bee buzzes past", "a fly is trapped at the window"],
}
ROLE_PHRASES.update(_MACHINE_PHRASES)
CONTINUOUS |= {"helicopter", "airplane", "train", "chainsaw", "hand_saw", "insects_buzz"}
HOME.update({"helicopter": "city_hum", "airplane": "wind", "train": "city_hum", "chainsaw": "forest",
             "hand_saw": "room_cold", "insects_buzz": "forest"})
ROLE_MOOD.update({"helicopter": "tense", "airplane": "neutral", "chainsaw": "intense", "insects_buzz": "calm"})

# Furniture (v2 wave, render/kit_furniture.py): doors, chairs and beds.
# One block so the other kits' blocks merge cleanly.
_FURNITURE_PHRASES = {
    "door_open_creak": ["door creaking open", "creaky door opening", "squeaky door", "squeaky hinges",
                        "creaking hinges", "door hinge creak", "squeaking door hinge", "old door opening",
                        "haunted house door", "rusty hinges", "a door creaks slowly open",
                        "someone opens a creaky door", "the old door squeals on its hinges"],
    "chair_scrape": ["chair scraping", "chair scrape", "scraping chair", "chair dragged across the floor",
                     "dragging a chair", "chair legs scraping", "pushing a chair back", "chair squeak on the floor",
                     "someone pushes back a chair", "a chair scrapes on the floor", "he drags a chair over"],
    "sliding_door": ["sliding door|sliding doors", "patio door sliding", "sliding glass door", "barn door sliding",
                     "wardrobe sliding door", "closet sliding door", "door rolling on its track",
                     "someone slides the patio door open", "the sliding door rolls shut"],
    "bed_creak": ["bed creaking", "creaky bed", "squeaky bed", "bed springs", "squeaking bed springs",
                  "old mattress springs", "jumping on a bed", "rolling over in bed", "box spring squeak",
                  "someone sits on a creaky bed", "the bed springs squeak", "a kid jumps on the bed"],
}
ROLE_PHRASES.update(_FURNITURE_PHRASES)
HOLD.update({"door_open_creak": 1.8, "chair_scrape": 0.8, "sliding_door": 1.5, "bed_creak": 1.2})
HOME.update({r: "room_cold" for r in _FURNITURE_PHRASES})
ROLE_MOOD.update({"door_open_creak": "eerie", "bed_creak": "playful"})
# The unsaid bed of the v11 roles (LABELLING section 10): the new roles and `act` get their
# home bed, hiss is dry, and `unknown` contributes nothing (dry, so a prompt of unknown sounds
# only has no bed). Legacy intents never hold these roles, so the v10 data is unchanged.
HOME.update(lx.NEW_HOME)
DRY |= set(lx.NEW_DRY) | {UNKNOWN_ROLE}

# -- the intent and the composer -------------------------------------------------


@dataclass
class Item:
    role: str
    count: int = 1
    level: str | None = None  # soft / distant / loud / close
    length: str | None = None  # quick / long
    side: str | None = None  # left / right
    said: str | None = None  # the level word that was said (set by `_phrase`)
    dist_word: str | None = None  # "far away", "10 metres away" ... (said after the sound)
    at: str | None = None  # "start" / "middle" / "end": a place in the clip, outside the order of the steps
    after: str | None = None  # "pause" / "right_after": the gap before this item's step; "with": same time as the hit before
    # v11 fields (`GenMode.fields`; LABELLING sections 4 to 8). The legacy mode ignores them.
    action: str | None = None  # act: the action (`semantics.ACTIONS`)
    obj: str | None = None  # act: the object (`semantics.OBJECTS`)
    material: str | None = None  # a said material (`semantics.MATERIALS`)
    on: str | None = None  # the surface (`semantics.MATERIALS`)
    kind: str | None = None  # unknown: its kind (`semantics.UNKNOWN_KINDS`)
    size: str | None = None  # the level fields (`semantics.LEVELS`)
    force: str | None = None
    rate: str | None = None
    pitch: str | None = None
    tone: str | None = None
    motion: str | None = None  # `semantics.MOTIONS`


@dataclass
class Intent:
    steps: list[list[Item]]  # sequential steps; items inside a step overlap
    texture: str  # one of TEXTURES or NO_BED
    mood: str
    duration: float | None = None
    words: dict = field(default_factory=dict)  # bookkeeping for the phrasing
    bed_level: str | None = None  # v11: BEDLVL (`semantics.LEVELS`), only with a bed


# How loud each level sets a sound, in dB on its default gain. MODS holds the
# four the templates say; the natural source also asks for the two extremes.
LEVEL_DB = {**{k: v[1] for k, v in MODS.items()}, "very_soft": -14.0, "very_loud": 7.0}
AT_PLACES = ("start", "middle", "end")
GAPS = {"pause": 1.5, "right_after": None}  # seconds added before the step; None: no gap at all
# The levels that say how loud a sound is (not how far away it is).
INTENSITY_LEVELS = frozenset({"very_soft", "soft", "loud", "very_loud"})


@dataclass(frozen=True)
class GenMode:
    """Switches on how an intent becomes a label.

    `intensity_gain`: a soft / loud level moves the event's gain by LEVEL_DB
    (the v10 rule). Off in v11: intensity will be a field on the event (Part 2),
    so the label keeps the role's default gain until then. Distance levels
    ("distant", "close") keep their offset in every mode.
    `with_first_repeat`: in one step, a hit said together with a counted run
    ("four bounces together with a doorbell") starts with the run's first hit.
    Off (legacy) it queues after the run's last hit, as v10 data has it.
    `fields`: the v11 label (LABELLING.md): soft / loud set FORCE, the act, unknown
    and new roles take their kind and style from `orb.semantics`, legacy-exact act
    addresses are written as the legacy role, a counted run's RATE scales its spacing,
    a length word on one hit scales its duration, the event fields and the bed level
    are written, and an unsupported sound said in the prompt is an `unknown` event.
    `max_events`: the most events a label may hold; more is an error, never a cut.
    """

    name: str = "legacy"
    intensity_gain: bool = True
    with_first_repeat: bool = False
    fields: bool = False
    max_events: int = MAX_EVENTS


LEGACY = GenMode()  # exactly the v10 template rules: the v10 data reproduces bit for bit
V11 = GenMode("v11", intensity_gain=False, with_first_repeat=True, fields=True, max_events=V11_MAX_EVENTS)


def unsupported_events(mentions: list[dict], mode: GenMode = LEGACY, t: float = 0.5,
                       duration: float | None = None) -> list[SpecEvent]:
    """The events a mention of something ORB cannot make adds to the label.

    `mentions` are {"text", "label", "negated"} dicts (a dog barking, music, a
    voice). Legacy: none, the label leaves them out. With `mode.fields`, each
    distinct sound that is not negated is one `unknown` event carrying only its
    kind (LABELLING section 8), at `t`, one after the other. A negated mention
    ("no music") never adds anything.
    """
    if not mode.fields:
        return []
    from .unknowns import kind_of
    out: list[SpecEvent] = []
    seen: set[str] = set()
    _, _, gain, dur = event_style(UNKNOWN_ROLE)
    for m in mentions:
        if m.get("negated") or m.get("label") in seen:
            continue
        seen.add(m["label"])
        tt = t + 0.6 * len(out)
        if duration is not None:
            tt = min(tt, max(0.0, duration - 0.3))
        d = dur if duration is None else max(0.05, min(dur, duration - tt))
        out.append(SpecEvent(UNKNOWN_ROLE, quantize_time(tt), quantize_time(d), quantize_gain(gain), 0.0, 0,
                             kind=m.get("kind") or kind_of(m["label"])))
    return out


def _cont(role: str) -> bool:
    return role in CONTINUOUS


def _is_v11_role(it: Item) -> bool:
    return it.role in (ACT_ROLE, UNKNOWN_ROLE) or role_kind(it.role) is not None


def _is_cont(it: Item, mode: GenMode) -> bool:
    """Continuous or not: the legacy tables for legacy roles, `semantics.role_kind` for the rest."""
    if mode.fields and _is_v11_role(it):
        return role_kind(it.role, it.action) == "continuous"
    return it.role in CONTINUOUS


def _n(it: Item, mode: GenMode = LEGACY) -> int:
    """How many events an item lays out: its count when countable, else one."""
    if mode.fields and _is_v11_role(it):
        return it.count if it.role != UNKNOWN_ROLE and role_kind(it.role, it.action) == "hit" else 1
    if mode.fields and it.role in STAY_HIT:  # LABELLING 17.64: counted by B as written
        return it.count
    return it.count if it.role in COUNTABLE else 1


def v11_item(it: Item) -> Item:
    """An item as the v11 label writes it (LABELLING sections 4 and 6).

    act at a legacy-exact address -> the legacy role (no action, obj, material); a named
    role keeps a said material unless it is its own; soft / loud -> FORCE (an explicit
    FORCE wins); a speed or length word on a counted run -> RATE (quick high, long low)
    with no length change. RATE on a single hit is an error (a length word is said there)."""
    role, action, obj, material = lx.canonical(it.role, it.action, it.obj, it.material)
    if role not in (ACT_ROLE, UNKNOWN_ROLE):
        material = lx.named_material(role, material)
    out = replace(it, role=role, action=action, obj=obj, material=material,
                  force=it.force or lx.INTENSITY_FORCE.get(it.level or ""))
    run = _n(out, V11) > 1
    if run and out.length and not _is_cont(out, V11):
        out = replace(out, rate=out.rate or ("high" if out.length == "quick" else "low"), length=None)
    if out.rate and not run and not _is_cont(out, V11):
        raise ValueError(f"RATE on a single hit ({out.role}): say a length word instead")
    return out


def _fields(it: Item) -> dict:
    """The semantic fields of a v11 item's events."""
    if it.role == UNKNOWN_ROLE:
        return {"kind": it.kind}
    return {k: getattr(it, k) for k in ("action", "obj", "material", "on", "size", "force", "rate", "pitch",
                                         "tone", "motion")}


def _spacing(it: Item, mode: GenMode) -> float:
    if not mode.fields:
        return SPACING.get(it.role, 1.0) * (0.7 if it.length == "quick" else 1.0)
    if it.role == ACT_ROLE:
        base = lx.ACT_SPACING.get(it.action, 1.0)
    elif it.role in STAY_HIT:  # 17.64: one whole sound after another (a flush is 4 s long)
        base = max(1.0, round(EVENT_STYLE[it.role][3] * 1.1, 1))
    else:
        base = lx.NEW_SPACING.get(it.role, SPACING.get(it.role, 1.0))
    return base * (lx.RATE_SPACING[it.rate] if it.rate else 1.0)


def compose(intent: Intent, mode: GenMode = LEGACY) -> Spec:
    """Lay an intent out as a Spec, deterministically.

    Continuous sources (typing, birds, a siren) start together and run under
    everything else; impulsive ones (a knock, a gunshot) queue one after the
    other with a natural gap. A counted run spaces its hits by `SPACING`. A
    later step ("... then ...") starts when the step before has had its say.

    Timing words move items: `Item.at` "start" opens the clip, "end" closes it
    (at the very end of a stated duration), "middle" sits halfway through;
    `Item.after` "pause" leaves a gap before the item's step, "right_after"
    starts it the moment the step before ends. An intent with more events than
    MAX_EVENTS is an error, never cut: a label must hold every sound asked for.
    `mode` holds the switches that differ between v10 and v11 labels (`GenMode`).
    """
    if mode.fields:
        intent = replace(intent, steps=[[v11_item(it) for it in step] for step in intent.steps])
    if n_events(intent, mode) > mode.max_events:
        raise ValueError(f"intent has {n_events(intent, mode)} events, more than {mode.max_events} ({mode.name})")
    start0 = 0.5 if intent.texture != NO_BED else 0.1
    placed: list[tuple] = []  # role, t, dur, gain, pan, at, item
    items = [it for step in intent.steps for it in step]
    starts = [it for it in items if it.at == "start"]
    ends = [it for it in items if it.at == "end"]
    middles = [it for it in items if it.at == "middle"]
    flow = [[it for it in step if it.at is None] for step in intent.steps]
    steps = ([starts] if starts else []) + [s for s in flow if s] + ([ends] if ends else [])
    cursor = start0
    prev_hits = False
    for si, step in enumerate(steps):
        gap = next((it.after for it in step if it.after), None) if si > 0 else None
        if gap == "pause":
            cursor += GAPS["pause"]
        elif gap == "right_after":
            cursor = max(start0, cursor - 0.2 - (0.25 if prev_hits else 0.0))
        conts = [it for it in step if _is_cont(it, mode)]
        hits = [it for it in step if not _is_cont(it, mode)]
        step_end = cursor
        for j, it in enumerate(conts):
            dur = _dur(it, mode)
            t = cursor + 0.3 * j
            for k in range(_n(it, mode)):
                pan = _pan(it, k, _n(it, mode))
                placed.append((it.role, t, dur, _gain(it, k, mode), pan, it.at, it))
            step_end = max(step_end, t + min(dur, 2.5 if hits else dur))
        hit_t = cursor + (0.5 if conts else 0.0)
        last_start = None
        last_run = False  # the hit item before was a counted run (more than one event)
        for it in hits:
            if it.after == "with" and last_start is not None:  # "at the same time" as the hit before
                step_end = max(step_end, _lay_hits(it, last_start, placed, mode))
                continue
            if mode.with_first_repeat and last_run:  # together with a run: start with its first hit
                end = _lay_hits(it, last_start, placed, mode)
                hit_t = max(hit_t, end)
                step_end = max(step_end, hit_t)
                last_run = False
                continue
            last_start = hit_t
            last_run = _n(it, mode) > 1
            hit_t = _lay_hits(it, hit_t, placed, mode)
            step_end = max(step_end, hit_t)
        prev_hits = bool(hits)
        cursor = step_end + 0.2
    flow_end = max([p[1] + p[2] for p in placed], default=start0 + 2.0)
    if middles:
        mid = 0.5 * (float(intent.duration) if intent.duration is not None else flow_end)
        for it in middles:
            if _is_cont(it, mode):
                for k in range(_n(it, mode)):
                    placed.append((it.role, mid, _dur(it, mode), _gain(it, k, mode), _pan(it, k, 1), "middle", it))
            else:
                _lay_hits(it, mid, placed, mode)
    natural_end = max([p[1] + p[2] for p in placed], default=start0 + 2.0)
    if intent.duration is not None:
        duration = float(intent.duration)
    else:
        duration = min(30.0, max(2.0, np.ceil((natural_end + (0.6 if intent.texture != NO_BED else 0.3)) * 2) / 2))
    if ends and intent.duration is not None and natural_end <= duration - 0.2:
        # "at the end" of a stated length: the closing items finish just before it ends
        tail = [p for p in placed if p[5] == "end"]
        shift = (duration - 0.3) - max(p[1] + p[2] for p in tail)
        if shift > 0:
            placed = [(r, t + shift, d, g, p, a, i) if a == "end" else (r, t, d, g, p, a, i)
                      for r, t, d, g, p, a, i in placed]
        natural_end = max(p[1] + p[2] for p in placed)
    scale = 1.0
    if intent.duration is not None and natural_end > duration - 0.2:
        scale = max(0.05, (duration - 0.2) / max(natural_end, 1e-6))
    events: list[SpecEvent] = []
    for role, t, dur, gain, pan, _, it in placed:
        t = quantize_time(min(t * scale, duration - 0.1))
        d = dur * scale if scale < 1.0 else dur
        if intent.duration is not None and _is_cont(it, mode) and scale == 1.0:
            d = max(d, duration - t - 0.5)  # a stated length: continuous sources fill it
        d = quantize_time(float(np.clip(d, 0.05, min(9.99, duration - t))))
        if d < 0.05:
            if mode.fields:  # never cut silently
                raise ValueError(f"{role} at {t}s has no room in a {duration}s clip")
            continue
        if mode.fields:
            fields = _fields(it)
            errs = event_semantic_errors(role, fields)
            if errs:
                raise ValueError(f"{role}: {errs}")
            events.append(SpecEvent(role, t, d, quantize_gain(gain), pan, 0, **fields))
        else:
            events.append(SpecEvent(role, t, d, quantize_gain(gain), pan, 0))
    events.sort(key=lambda e: (e.t, e.role))
    texture = intent.texture
    if texture == NO_BED and not events:
        texture = "room_cold"
    if mode.fields and intent.bed_level is not None and texture != NO_BED:
        return Spec(float(duration), texture, intent.mood, events, bed_level=intent.bed_level)
    if mode.fields and intent.bed_level is not None:
        raise ValueError("a bed level needs a bed")
    return Spec(float(duration), texture, intent.mood, events)


def n_events(intent: Intent, mode: GenMode = LEGACY) -> int:
    """How many events `compose` lays out for `intent`: a counted run is one event per hit."""
    return sum(_n(it, mode) for step in intent.steps for it in step)


def _lay_hits(it: Item, hit_t: float, placed: list, mode: GenMode = LEGACY) -> float:
    """Place an impulsive item's run from `hit_t`; return when the next one may start."""
    dur = _dur(it, mode)
    n = _n(it, mode)
    for k in range(n):
        placed.append((it.role, hit_t, dur, _gain(it, k, mode), _pan(it, k, n), it.at, it))
        if k < n - 1:
            hit_t += _spacing(it, mode)
    hold = HOLD.get(it.role, min(dur, 0.6))
    hit_t += dur if hold is None else min(hold, dur)
    return hit_t + 0.25


def _dur(it: Item, mode: GenMode = LEGACY) -> float:
    if mode.fields:  # LABELLING section 6: a length word scales the duration only (x0.6 / x1.6)
        d = event_style(it.role, it.action)[3]
        return d * lx.LENGTH_SCALE[it.length] if it.length else d
    d = EVENT_STYLE[it.role][3]
    if it.length:
        d *= LENGTH_MODS[it.length][1]
    return d


def _gain(it: Item, k: int, mode: GenMode = LEGACY) -> float:
    lv = it.level if it.level and (mode.intensity_gain or it.level not in INTENSITY_LEVELS) else None
    g = (event_style(it.role, it.action) if mode.fields else EVENT_STYLE[it.role])[2] + (LEVEL_DB[lv] if lv else 0.0)
    if it.role == "bird_chirp" and k % 2 == 1:
        g -= 4.0
    return float(np.clip(g, -30.0, 0.0))


def _pan(it: Item, k: int, n: int) -> float:
    if it.side:
        return pan_value(1 if it.side == "left" else 7)
    if it.role == "bird_chirp" and n > 1:
        return pan_value(2 if k % 2 == 0 else 6)
    if n > 1 and it.role in ("sword_clash", "punch", "wave_crash", "frog", "owl"):
        return pan_value(3 if k % 2 == 0 else 5)
    return 0.0


# -- sampling an intent and saying it ---------------------------------------------

_ROLES = list(ROLE_PHRASES)
# Sounds that go together, so multi-sound prompts read like real requests.
_AFFINITY = {
    "ocean": ["wave_crash", "bird_chirp", "wind_gust", "splash", "footsteps"],
    "forest": ["bird_chirp", "wind_gust", "wood_creak", "footsteps", "owl", "water_drop"],
    "night": ["crickets", "owl", "frog", "wood_creak", "footsteps"],
    "stream": ["splash", "bird_chirp", "frog", "water_drop", "footsteps"],
    "traffic": ["car_horn", "siren", "engine", "footsteps", "church_bell", "door_slam"],
    "city_hum": ["footsteps", "church_bell", "car_horn", "siren", "applause", "coin_drop", "camera_shutter", "fireworks"],
    "room_cold": ["door_slam", "knock", "footsteps", "glass_break", "phone_ring", "keyboard_typing", "mouse_click",
                  "clock_tick", "paper_rustle", "pouring_water", "can_opening", "cork_pop", "metal_clang",
                  "clock_alarm", "heartbeat", "applause", "coin_drop", "camera_shutter", "punch",
                  "toilet_flush", "vacuum_cleaner", "washing_machine", "brushing_teeth",
                  "doorbell", "scissors_cut", "tape_pull", "plastic_bag_rustle", "phone_vibrate",
                  "light_switch", "book_close",
                  "frying_sizzle", "cutlery_clink", "chopping",
                  "microwave_beep", "cup_set_down", "cabinet_close", "bottle_open_fizz",
                  "velcro_rip", "paper_tear", "match_strike", "lighter_flick",
                  "coins_jingle"],
    "rain": ["thunder", "footsteps", "door_slam", "car_horn", "water_drop", "wind_gust"],
    "wind": ["wind_gust", "wood_creak", "door_slam", "footsteps", "sword_clash", "metal_clang"],
    "fire": ["wood_creak", "footsteps", "owl", "crickets", "explosion", "sword_clash"],
    "drone": ["heartbeat", "wood_creak", "door_slam", "water_drop", "footsteps", "riser", "sub_drop", "impact",
              "explosion", "gunshot", "clock_tick", "glitch"],
    "sci_fi": ["glitch", "whoosh", "riser", "sub_drop", "impact", "noise_sweep", "click", "bell", "explosion"],
    "vinyl": ["clock_tick", "paper_rustle", "pouring_water", "footsteps", "bell", "knock"],
    NO_BED: ["whoosh", "impact", "ui_pop", "riser", "swell", "click", "bell", "sub_drop", "glitch", "noise_sweep",
             "camera_shutter", "mouse_click", "coin_drop", "cork_pop", "punch", "gunshot", "glass_break"],
}
# The water kit: taps, baths, a pot on the boil, rain on things.
for _tex, _rs in {"room_cold": ["dripping_tap", "tap_running", "boiling_water", "bath_filling", "shower"],
                  "rain": ["rain_on_window", "rain_on_umbrella"],
                  "drone": ["dripping_tap"], "city_hum": ["rain_on_umbrella"]}.items():
    _AFFINITY[_tex] = _AFFINITY[_tex] + _rs
_AFFINITY["traffic"] = _AFFINITY["traffic"] + ["helicopter", "train"]
_AFFINITY["city_hum"] = _AFFINITY["city_hum"] + ["helicopter", "airplane", "train"]
_AFFINITY["forest"] = _AFFINITY["forest"] + ["chainsaw", "insects_buzz", "airplane"]
_AFFINITY["wind"] = _AFFINITY["wind"] + ["airplane", "helicopter"]
_AFFINITY["room_cold"] = _AFFINITY["room_cold"] + ["hand_saw", "insects_buzz"]
_AFFINITY["room_cold"] = _AFFINITY["room_cold"] + ["door_open_creak", "chair_scrape", "sliding_door", "bed_creak"]
_AFFINITY["drone"] = _AFFINITY["drone"] + ["door_open_creak"]
_AFFINITY["rain"] = _AFFINITY["rain"] + ["sliding_door"]
# The surfaces kit: footsteps on named ground, branches, rocks, a crackling fire.
for _tex, _rs in {"forest": ["footsteps_leaves", "footsteps_gravel", "branch_snap"],
                  "night": ["fire_crackle", "branch_snap", "footsteps_leaves"],
                  "wind": ["footsteps_snow", "rock_fall", "branch_snap"],
                  "rain": ["footsteps_water"], "stream": ["footsteps_water", "footsteps_gravel"],
                  "room_cold": ["footsteps_wood"], "drone": ["footsteps_metal", "rock_fall"],
                  "sci_fi": ["footsteps_metal"], "ocean": ["footsteps_water"]}.items():
    _AFFINITY[_tex] = _AFFINITY[_tex] + _rs
# The street kit: car doors, passing cars, bike bells, the crossing; DIY at home and outdoors.
for _tex, _rs in {"traffic": ["car_door", "car_pass", "bicycle_bell", "traffic_light_beep"],
                  "city_hum": ["car_door", "car_pass", "bicycle_bell", "traffic_light_beep", "drill",
                               "hammer_nail"],
                  "room_cold": ["drill", "hammer_nail"], "forest": ["lawn_mower"],
                  "wind": ["lawn_mower", "hammer_nail"], "rain": ["car_pass", "car_door"]}.items():
    _AFFINITY[_tex] = _AFFINITY[_tex] + _rs
# The sports kit: courts, pitches, the alley, a skate park, a ball at home.
for _tex, _rs in {"room_cold": ["basketball_bounce", "ping_pong", "bowling_strike", "bouncing_ball"],
                  "wind": ["tennis_hit", "whistle_blow"],
                  "city_hum": ["skateboard_roll", "basketball_bounce"],
                  "traffic": ["skateboard_roll"]}.items():
    _AFFINITY[_tex] = _AFFINITY[_tex] + _rs
TEXTURES_ALL = list(TEXTURE_PLACES)


def sample_intent(rng: np.random.Generator) -> Intent:
    r = rng.random()
    if r < 0.12:  # a whole scene, named
        name = str(rng.choice(list(SCENE_PHRASES)))
        phrases, tex, mood, parts = SCENE_PHRASES[name]
        steps = [[Item(role, c, level=lv if lv in MODS else None, length=lv if lv in LENGTH_MODS else None)
                  for role, c, lv in parts]]
        intent = Intent(steps, tex, mood)
        intent.words["scene"] = str(rng.choice(phrases))
        if rng.random() < 0.35:
            m = str(rng.choice(list(MOOD_WORDS)))
            intent.mood = m
            intent.words["mood"] = m
        _maybe_duration(rng, intent)
        _maybe_space(rng, intent, say_distance=False)
        return intent
    # Pick a place first (or none), then sounds that fit it, with some strays.
    place_mode = rng.random()
    if place_mode < 0.18:
        tex = NO_BED
    else:
        tex = str(rng.choice(TEXTURES_ALL))
    pool = _AFFINITY[tex]
    n_items = int(rng.choice([1, 1, 1, 2, 2, 2, 3, 3, 4]))
    if r < 0.17:
        n_items = 0  # just a bed: "rain on a window", "forest ambience"
        if tex == NO_BED:
            tex = str(rng.choice(TEXTURES_ALL))
    big = r < 0.27 and n_items > 0  # a longer request: three to five sounds over a named bed, framed as a scene
    if big:
        n_items = int(rng.choice([3, 3, 4, 4, 5]))
        if tex == NO_BED:
            tex = str(rng.choice(TEXTURES_ALL))
    roles: list[str] = []
    for _ in range(n_items):
        src = pool if rng.random() < 0.8 else _ROLES
        cand = [x for x in src if x not in roles]
        if cand:
            roles.append(str(rng.choice(cand)))
    items = []
    for role in roles:
        it = Item(role)
        if role in COUNTABLE and rng.random() < 0.28:
            it.count = int(rng.choice([2, 2, 2, 3, 3, 4, 5]))
        if role == "bird_chirp" and rng.random() < 0.5:
            it.count = 2  # "birds" read as two singers, L and R
        if rng.random() < 0.22:
            it.level = str(rng.choice(list(MODS)))
        if rng.random() < 0.15:
            it.length = str(rng.choice(list(LENGTH_MODS)))
        if rng.random() < 0.05:
            it.side = str(rng.choice(list(PAN_MODS)))
        items.append(it)
    # Keep within MAX_EVENTS.
    while sum(it.count for it in items) > MAX_EVENTS:
        most = max(items, key=lambda x: x.count)
        most.count -= 1
    # Steps: all at once, all in sequence, or a mix.
    steps: list[list[Item]] = []
    seq = rng.random()
    if len(items) <= 1 or seq < 0.45:
        steps = [items] if items else []
    elif seq < 0.8:
        steps = [[it] for it in items]
    else:
        cut = int(rng.integers(1, len(items)))
        steps = [items[:cut], items[cut:]]
    texture_said = tex != NO_BED and (big or rng.random() < 0.75)
    if not texture_said:
        tex = _implied_texture(items)
    if not items and tex == NO_BED:
        tex = "room_cold"
    mood_said = rng.random() < 0.4
    mood = str(rng.choice(list(MOOD_WORDS))) if mood_said else _implied_mood(items, tex)
    if not texture_said and mood_said and tex == "room_cold" and mood in ("tense", "dark", "eerie", "intense"):
        tex = "drone"
    intent = Intent(steps, tex, mood)
    intent.words["texture_said"] = texture_said
    intent.words["mood_said"] = mood_said
    if big:
        intent.words["frame"] = str(rng.choice(FRAMES))
    _maybe_duration(rng, intent)
    _maybe_space(rng, intent)
    if rng.random() < 0.15:
        intent.words["roleless"] = str(rng.choice(ROLELESS))
    return intent


SPACE_P = 0.2  # share of prompts that name a place the rules read as a space


def _maybe_space(rng, intent: Intent, say_distance: bool = True) -> None:
    """Sometimes say where it is ("in a cathedral") and how far one sound is."""
    if rng.random() >= SPACE_P:
        return
    space = str(rng.choice(list(SPACE_PLACES)))
    intent.words["space_phrase"] = str(rng.choice(SPACE_PLACES[space]))
    if space in INDOOR_SPACES and intent.words.get("texture_said") and intent.texture in OUTDOOR_BEDS:
        intent.words["texture_said"] = False  # not "at the beach in a closet"
        items = [it for step in intent.steps for it in step]
        intent.texture = _implied_texture(items) if items else "room_cold"
    items = [it for step in intent.steps for it in step]
    if say_distance and items and rng.random() < 0.5:
        it = items[int(rng.integers(len(items)))]
        it.dist_word = str(rng.choice(DIST_WORDS))
        if it.level in ("distant", "close"):
            it.level = None


def _maybe_duration(rng, intent: Intent) -> None:
    if rng.random() < 0.22:
        intent.duration = float(rng.choice([2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 2.5, 7, 9]))


def _implied_texture(items: list[Item]) -> str:
    for it in items:
        if it.role in HOME:
            return HOME[it.role]
    if items and all(it.role in DRY for it in items):
        return NO_BED
    return "room_cold"


def _implied_mood(items: list[Item], tex: str) -> str:
    for it in items:
        if it.role in ROLE_MOOD:
            return ROLE_MOOD[it.role]
    return TEXTURE_MOOD.get(tex, "neutral")


@dataclass(frozen=True)
class Lexicon:
    """The phrase tables `say` draws from: role phrases, bed places, beds said bare."""

    roles: dict
    places: dict
    bare: dict


LEGACY_LEX = Lexicon(ROLE_PHRASES, TEXTURE_PLACES, TEXTURE_BARE)  # the v10 tables (v11 grows them: orb.freetext_v11)


def _phrase(rng, it: Item, lex: Lexicon = LEGACY_LEX) -> str:
    raw = str(rng.choice(lex.roles[it.role]))
    sing, _, plural = raw.partition("|")
    count = it.count if it.role in COUNTABLE or it.role == "bird_chirp" else 1
    if it.role == "bird_chirp":
        # "birds" already reads as the pair; a single bird is said as one.
        sing = sing if count > 1 or "a " in sing or sing in ("chirps",) else str(rng.choice(["a bird chirping", "a little bird", "a single bird", "one bird singing"]))
        count = 1
    text = sing
    if count > 1 and it.role in STRIKES and rng.random() < 0.4:
        n = NUM_NAMES[count] if rng.random() < 0.7 else str(count)
        text = str(rng.choice(STRIKES[it.role])).format(n=n)
    elif count > 1 and rng.random() < 0.12:
        text = f"{sing} {count} times"  # "knock 3 times", digits and all
    elif count > 1:
        if plural and rng.random() < 0.7:
            text = f"{rng.choice(NUMBER_WORDS[count])} {plural}"
        else:
            text = f"{sing} {rng.choice(TIMES_WORDS[count])}"
    elif rng.random() < 0.35 and not text.startswith(("a ", "an ", "the ", "someone", "some ")):
        text = ("an " if text[0] in "aeiou" else "a ") + text
    if it.level:
        w = str(rng.choice(MODS[it.level][0]))
        it.said = w
        text = _modify(rng, text, w)
    if it.length:
        w = str(rng.choice(LENGTH_MODS[it.length][0]))
        text = _modify(rng, text, w)
    if it.side:
        text = f"{text} {rng.choice(PAN_MODS[it.side][0])}"
    if it.dist_word:
        text = f"{text} {it.dist_word}"
    return text


def _modify(rng, text: str, w: str) -> str:
    if w.startswith(("in the", "far", "up ", "right ", "on the")) or " " in w and rng.random() < 0.5:
        return f"{text} {w}"
    for art in ("a ", "an "):
        if text.startswith(art):
            rest = text[len(art):]
            return ("an " if w[0] in "aeiou" else "a ") + f"{w} {rest}"
    if rng.random() < 0.25:
        return f"{text}, {w}"
    return f"{w} {text}"


def say(rng: np.random.Generator, intent: Intent, lex: Lexicon = LEGACY_LEX, mentions: list | None = None) -> str:
    """One free-text way to ask for `intent` (a `sample_intent` intent).

    `mentions`, when given, receives each mention of something ORB cannot make
    that the text puts in, as {"text", "frame"} (the v11 source records them on
    the intent, for `unsupported_events`). It draws nothing from `rng`."""
    if "scene" in intent.words:
        body = intent.words["scene"]
        if intent.words.get("mood"):
            body = _with_mood(rng, body, intent.mood)
    else:
        steps = [[_phrase(rng, it, lex) for it in step] for step in intent.steps]
        groups = []
        for parts in steps:
            if len(parts) == 1:
                groups.append(parts[0])
            elif parts:
                j = str(rng.choice(PAR_JOIN))
                groups.append(j.join(parts[:-1]) + (" and " if rng.random() < 0.6 else j) + parts[-1])
        sounds = ""
        for i, g in enumerate(groups):
            sounds += g if i == 0 else str(rng.choice(SEQ_JOIN)) + g
        place = ""
        if intent.words.get("texture_said"):
            if sounds and rng.random() < 0.8:
                place = str(rng.choice(lex.places[intent.texture]))
            else:
                place = str(rng.choice(lex.bare[intent.texture] + lex.places[intent.texture]))
        if not sounds:
            body = place or str(rng.choice(lex.bare[intent.texture]))
        elif not place:
            body = sounds
        else:
            o = rng.random()
            if o < 0.55:
                body = f"{sounds} {place}"
            elif o < 0.75:
                body = f"{place}, {sounds}" if place.startswith(("in ", "on ", "at ", "by ", "near ", "next ", "under ", "around ", "aboard ", "during ", "with ", "late ", "outside ", "inside", "indoors")) else f"{place} with {sounds}"
            elif o < 0.9:
                bare = str(rng.choice(lex.bare[intent.texture]))
                body = f"{sounds} {rng.choice(['over', 'with', 'and', 'in', 'under'])} {bare}"
            else:
                body = f"{sounds}. {place}"
        if intent.words.get("mood_said"):
            body = _with_mood(rng, body, intent.mood)
    space_phrase = intent.words.get("space_phrase")
    if space_phrase:
        body = f"{body} {space_phrase}" if rng.random() < 0.7 else f"{space_phrase}, {body}"
    if intent.words.get("frame"):
        body = intent.words["frame"].format(b=body)
    if intent.duration is not None:
        body = _with_duration(rng, body, intent.duration)
    if rng.random() < 0.15:
        x = str(rng.choice(UNSUPPORTED))
        # With a place, "a dog in the distance" would put every sound far away.
        frame = str(rng.choice(UNSUPPORTED_FRAMES[:-1] if space_phrase else UNSUPPORTED_FRAMES))
        if frame.startswith(("no ", "without ", "(no ", "but no ", "minus ")):
            x = x.split(" ", 1)[1] if x.startswith(("a ", "an ")) else x
        if mentions is not None:
            mentions.append({"text": x, "frame": frame})
        frame = frame.format(x=x)
        body = f"{body}, {frame}" if rng.random() < 0.7 else f"{frame}, {body}"
    if intent.words.get("roleless"):
        body = f"{body}, {intent.words['roleless']}" if rng.random() < 0.6 else f"{body}. {intent.words['roleless']}"
    filler = str(rng.choice(FILLERS))
    text = ("" if intent.words.get("frame") else filler) + body + str(rng.choice(SUFFIXES))
    text = _typos(rng, text)
    c = rng.random()
    if c < 0.08:
        text = text.upper()
    elif c < 0.3:
        text = text[:1].upper() + text[1:]
    return " ".join(text.split())


def _with_mood(rng, body: str, mood: str) -> str:
    w = str(rng.choice(MOOD_WORDS[mood]))
    o = rng.random()
    if o < 0.4:
        return f"{body}, {w}"
    if o < 0.6:
        return f"{w} {body}"
    if o < 0.8:
        return f"{body}, {w} mood"
    return f"{body} ({w})"


def _with_duration(rng, body: str, dur: float) -> str:
    n = f"{dur:g}"
    form = str(rng.choice([f"{n} second", f"{n}-second", f"{n}s", f"{n} sec", f"{n} seconds of"]))
    if form.endswith("of"):
        return f"{form} {body}"
    if rng.random() < 0.6:
        return f"{form} {body}" if not form.endswith("s") or form.endswith("ss") else f"{body}, {form}"
    return f"{body}, {n} seconds" if rng.random() < 0.5 else f"{body} ({n}s)"


_KEYS = "qwertyuiop asdfghjkl zxcvbnm"


def _neighbor(c: str, rng) -> str:
    rows = _KEYS.split()
    for row in rows:
        i = row.find(c)
        if i >= 0:
            j = min(len(row) - 1, max(0, i + int(rng.choice([-1, 1]))))
            return row[j]
    return c


def _typos(rng, text: str) -> str:
    rate = float(rng.choice([0.0, 0.0, 0.0, 0.03, 0.06, 0.1]))
    if rate == 0.0:
        return text
    words = text.split(" ")
    for i, w in enumerate(words):
        if len(w) < 4 or not w.isalpha() or rng.random() > rate * 3:
            continue
        k = int(rng.integers(1, len(w) - 1))
        op = rng.random()
        if op < 0.3:
            w = w[:k] + w[k + 1:]  # drop
        elif op < 0.55:
            w = w[:k] + w[k + 1] + w[k] + w[k + 2:]  # swap
        elif op < 0.75:
            w = w[:k] + w[k] + w[k:]  # double
        else:
            w = w[:k] + _neighbor(w[k], rng) + w[k + 1:]  # fat finger
        words[i] = w
    return " ".join(words)


def label(text: str, intent: Intent, mode: GenMode = LEGACY) -> Spec:
    """The Spec for a prompt: `compose`, with the place and distances read by the
    same rules the prompt path uses (`orb.spacewords`), so the planner's space
    and distance tokens agree with them. With a place the rules take the distance
    words out of the planner's text, so a "distant" sound keeps its gain and gets
    a distance instead. Mentions of things ORB cannot make go through
    `unsupported_events` (none today)."""
    _, hint = read_space(text, rules=V2_RULES if mode.fields else LEGACY_RULES)
    if not hint:
        spec = compose(intent, mode)
    else:
        steps = [[replace(it, level=None if it.said and any(rx.search(it.said) for rx in (_FAR, _VERY_FAR, _NEAR))
                          else it.level) for it in step]
                 for step in intent.steps]
        plain = replace(intent, steps=steps)
        spec = apply_space(compose(plain, mode), hint)
    mentions = intent.words.get("unsupported") or []
    if mode.fields and mentions:
        t0 = max([e.t + 0.3 for e in spec.events], default=0.5)
        extra = unsupported_events(mentions, mode, t=min(t0, max(0.1, spec.duration - 1.0)), duration=spec.duration)
    else:
        extra = unsupported_events(mentions)
    if extra:
        if len(spec.events) + len(extra) > mode.max_events:
            raise ValueError(f"{len(spec.events)} events + {len(extra)} unknown > {mode.max_events}")
        # only unknown sounds and no bed said: bed none (LABELLING section 8), not compose's room tone
        texture = NO_BED if (not spec.events and intent.texture == NO_BED) else spec.texture
        spec = replace(spec, texture=texture, events=sorted(spec.events + extra, key=lambda e: (e.t, e.role)))
    return spec


def sample_pair(rng: np.random.Generator, mode: GenMode = LEGACY) -> tuple[str, Spec]:
    """One v10 template pair. `mode` changes only the label (`GenMode`); the
    v11 template source with the error classes is `orb.freetext_v11`."""
    intent = sample_intent(rng)
    text = say(rng, intent)
    return text, label(text, intent, mode)
