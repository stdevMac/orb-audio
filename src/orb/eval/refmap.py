"""Which real recordings a role, a texture or an engine family is measured against.

Three layers, all plain data (no numpy, no audio):

* :data:`REF_CLASSES` — a *reference class* is one set of real recordings: the
  ESC-50 categories and the FSD50K clips (by label and/or by Freesound tag)
  that are recordings of one thing, how they are analysed (``kind``) and which
  AudioSet labels the AST purity check expects.
* :data:`ROLE_REFS`, :data:`TEXTURE_REFS` — for each of the 120 roles and 13
  textures, the reference classes to try, best first, each with a ``match``
  quality: ``exact`` (recordings of that thing) or ``near`` (same family: a
  ``metal_clang`` against metal hits of any object). A role with an empty list
  has **no real-world referent** (UI sounds, risers, glitches, game cues) or is
  a vocal sound (bird, frog, owl: excluded by the project's no-vocal rule) and
  is excluded from distance scoring; :data:`NO_REFERENT` says which and why.
* :data:`FAMILY_REFS` — the engine families of the v2 plan (action x material
  solids, liquids, air, rotary, granular) that need references before a role
  exists for them.

A candidate only counts once the corpus really holds enough usable clips for
it; :func:`resolve` picks, per role, the first candidate with at least
:data:`MIN_CLIPS` clips. The counts live on the compute box next to the audio
(``refs/cache/index.json``); the resolved table with the counts is committed as
``refmap_resolved.json`` (aggregate numbers only, no audio).

Licences: ESC-50 is CC BY-NC (analysis only). FSD50K clips are selected only
when their Freesound licence is CC0 or CC-BY; CC-BY-NC and Sampling+ clips are
never downloaded.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

MIN_CLIPS = 12  # fewer usable clips than this and a reference class is not used
CAP_PER_CLASS = 150  # FSD50K clips selected per reference class, at most

OPEN_LICENSES = {
    "http://creativecommons.org/publicdomain/zero/1.0/": "CC0-1.0",
    "http://creativecommons.org/licenses/by/3.0/": "CC-BY-3.0",
    "http://creativecommons.org/licenses/by/4.0/": "CC-BY-4.0",
}

# FSD50K labels that make a clip vocal or musical: such a clip is never
# selected, whatever else it is labelled with.
VOCAL_LABELS = frozenset(
    """Human_voice Speech Male_speech_and_man_speaking Female_speech_and_woman_speaking
    Child_speech_and_kid_speaking Conversation Speech_synthesizer Singing Male_singing Female_singing
    Laughter Giggle Chuckle_and_chortle Crying_and_sobbing Screaming Shout Yell Whispering Sigh Gasp
    Breathing Cough Sneeze Respiratory_sounds Burping_and_eructation Fart Chewing_and_mastication
    Chatter Crowd Cheering Bark Dog Cat Meow Purr Growling Bird Bird_vocalization_and_bird_call_and_bird_song
    Chirp_and_tweet Crow Gull_and_seagull Chicken_and_rooster Fowl Frog Domestic_animals_and_pets
    Music Musical_instrument""".split()
)
# Animal labels that are not a call by themselves (hooves, insect wings,
# stridulation); a class must opt in with ``animal=True`` to take such clips.
ANIMAL_LABELS = frozenset(
    "Animal Wild_animals Insect Cricket Livestock_and_farm_animals_and_working_animals".split()
)
# Labels that only say "what kind of thing", so they do not count against a
# clip when single-label clips are preferred.
GENERIC_LABELS = frozenset(
    """Domestic_sounds_and_home_sounds Liquid Water Vehicle Motor_vehicle_(road) Mechanisms Tools
    Engine Hands Human_group_actions Alarm Bell Door Glass Wood Car Clock Telephone Thunderstorm
    Rail_transport Aircraft Power_tool Typing Explosion Fire Bicycle Animal Wild_animals Insect
    Livestock_and_farm_animals_and_working_animals""".split()
)


@dataclass(frozen=True)
class RefClass:
    """One set of real recordings.

    ``kind`` decides how a clip is cut before analysis:

    * ``impact`` — isolated short events; a clip is segmented into its hits;
    * ``event`` — one sound per clip (a slam, a splash, a pass-by); trimmed;
    * ``bed`` — a steady or repeating sound (rain, an engine, footsteps); the
      trimmed clip is analysed as a whole and its length does not count.

    FSD50K selection: a clip is taken when it has one of ``fsd`` labels (any
    label when ``fsd`` is empty) *and* every group in ``tags`` has a word in
    the clip's Freesound tags or title, and none of ``no_labels`` /
    ``no_tags`` applies. ``ast`` are AudioSet label names for the purity check.
    """

    kind: str
    esc: tuple[str, ...] = ()
    fsd: tuple[str, ...] = ()
    tags: tuple[tuple[str, ...], ...] = ()
    no_labels: tuple[str, ...] = ()
    no_tags: tuple[str, ...] = ()
    ast: tuple[str, ...] = ()
    animal: bool = False
    note: str = ""
    # ``loose``: a class with two tag groups (a thing and an action) may also
    # take a clip whose Freesound *description* names both within a few words
    # of each other ("dragged the plastic bin"). Used for the thin cells only.
    loose: bool = False


def _w(s: str) -> tuple[str, ...]:
    return tuple(s.split())


# Tag vocabularies for the action x material cells.
MATERIAL_WORDS = {
    "wood": _w("wood wooden plank planks timber log logs stick sticks branch table floorboard"),
    "metal": _w("metal metallic steel iron tin aluminium aluminum brass copper pipe anvil"),
    "glass": _w("glass bottle bottles jar wineglass"),
    "ceramic": _w("ceramic porcelain plate plates mug cup bowl dish tile tiles pottery china"),
    "stone": _w("stone stones rock rocks concrete brick bricks pebble pebbles boulder marble"),
    "plastic": _w("plastic pvc polystyrene tupperware"),
    "cardboard": _w("cardboard carton"),
    "paper": _w("paper newspaper page pages"),
}
ACTION_WORDS = {
    "hit": _w("hit hits hitting impact impacts bang banging strike striking knock knocking tap tapping "
              "clang clank thud thump whack"),
    "drop": _w("drop drops dropping dropped fall falls falling fell"),
    "scrape": _w("scrape scraping scratch scratching drag dragging grind grinding rub rubbing"),
    "roll": _w("roll rolls rolling rolled"),
    "break": _w("break breaking broken smash smashing shatter shattering crack cracking snap snapping "
                "crush crushing"),
}
ACTION_KIND = {"hit": "impact", "drop": "event", "scrape": "event", "roll": "bed", "break": "event"}
# AudioSet labels the AST judge may reasonably give a cell.
_ACTION_AST = {
    "hit": ("Thump, thud", "Knock", "Tap", "Clang", "Whack, thwack", "Bang", "Slam"),
    "drop": ("Thump, thud", "Clatter", "Clang", "Chink, clink", "Crack", "Bouncing"),
    "scrape": ("Scrape", "Scratch", "Squeak", "Rub", "Sliding door"),
    "roll": ("Roll", "Rumble", "Rattle", "Scrape"),
    "break": ("Shatter", "Breaking", "Crack", "Smash, crash", "Crushing", "Snap"),
}
_MATERIAL_AST = {
    "wood": ("Wood", "Chop", "Splinter"),
    "metal": ("Clang", "Chink, clink", "Jingle, tinkle"),
    "glass": ("Glass", "Chink, clink", "Shatter"),
    "ceramic": ("Dishes, pots, and pans", "Chink, clink"),
    "stone": ("Rumble", "Crunch", "Clatter"),
    "plastic": ("Plastic", "Crumpling, crinkling"),
    "cardboard": ("Cardboard", "Crumpling, crinkling"),
    "paper": ("Paper", "Crumpling, crinkling", "Tearing", "Rustle"),
}

REF_CLASSES: dict[str, RefClass] = {}


def _add(name: str, **kw) -> None:
    assert name not in REF_CLASSES, name
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in kw.items()}
    REF_CLASSES[name] = RefClass(**kw)


# -- solids: action x material cells (the solids engine, P6) ------------------
for _m, _mw in MATERIAL_WORDS.items():
    for _a, _aw in ACTION_WORDS.items():
        _add(
            f"{_m}_{_a}",
            kind=ACTION_KIND[_a],
            tags=(_mw, _aw),
            no_labels=("Walk_and_footsteps", "Run", "Rain", "Raindrop", "Fire", "Explosion", "Gunshot_and_gunfire"),
            no_tags=_w("synth synthesizer loop drum music beat footsteps walking"),
            ast=_ACTION_AST[_a] + _MATERIAL_AST[_m],
            # the cells every agent found thin: any rolling or scraping, and paper / cardboard
            loose=_a in ("roll", "scrape") or _m in ("cardboard", "paper"),
        )

# -- solids: named things -----------------------------------------------------
_add("knock", kind="impact", esc=["door_wood_knock"], fsd=["Knock"], ast=["Knock", "Door", "Tap"])
_add("thump", kind="impact", fsd=["Thump_and_thud"], ast=["Thump, thud", "Knock", "Whack, thwack", "Slam"])
_add("tap", kind="impact", fsd=["Tap"], ast=["Tap", "Knock", "Tick"])
_add("slam", kind="event", fsd=["Slam"], no_tags=_w("car vehicle"), ast=["Slam", "Door"])
_add("car_door", kind="event", fsd=["Slam", "Door", "Car"], tags=(_w("car vehicle truck van"), _w("door doors")),
     ast=["Slam", "Door", "Car"])
_add("cupboard", kind="event", fsd=["Cupboard_open_or_close"],
     ast=["Cupboard open or close", "Door", "Drawer open or close"])
_add("drawer", kind="event", fsd=["Drawer_open_or_close"], ast=["Drawer open or close", "Cupboard open or close"])
_add("sliding_door", kind="event", fsd=["Sliding_door"], ast=["Sliding door", "Door"])
_add("creak", kind="event", esc=["door_wood_creaks"], fsd=["Squeak", "Door"],
     tags=(_w("creak creaks creaking creaky"),), ast=["Creak", "Squeak", "Door"])
_add("squeak", kind="event", fsd=["Squeak"], no_tags=_w("toy rubber duck mouse"), ast=["Squeak", "Creak"])
_add("bed_creak", kind="event", fsd=["Squeak"], tags=(_w("bed bedspring bedsprings mattress spring springs"),),
     ast=["Squeak", "Creak"])
_add("chair_scrape", kind="event", tags=(_w("chair chairs stool"), ACTION_WORDS["scrape"] + _w("move moving slide sliding")),
     ast=["Scrape", "Squeak", "Chair"])
_add("glass_shatter", kind="event", esc=["glass_breaking"], fsd=["Shatter"], ast=["Shatter", "Glass", "Breaking"])
_add("glass_clink", kind="impact", fsd=["Glass", "Chink_and_clink"], no_labels=["Shatter"],
     ast=["Glass", "Chink, clink", "Clink"])
_add("coin_drop", kind="event", fsd=["Coin_(dropping)"], ast=["Coin (dropping)", "Chink, clink", "Jingle, tinkle"])
_add("keys_jangle", kind="bed", fsd=["Keys_jangling"], ast=["Keys jangling", "Jingle, tinkle", "Chink, clink"])
_add("coins_jingle", kind="bed", fsd=["Coin_(dropping)", "Keys_jangling", "Chink_and_clink"],
     tags=(_w("coin coins change"), _w("jingle jingling shake shaking rattle rattling pocket handful purse bag")),
     ast=["Coin (dropping)", "Jingle, tinkle", "Chink, clink"])
_add("cutlery", kind="bed", fsd=["Cutlery_and_silverware"], ast=["Cutlery, silverware", "Chink, clink", "Dishes, pots, and pans"])
_add("dishes", kind="event", fsd=["Dishes_and_pots_and_pans"], ast=["Dishes, pots, and pans", "Chink, clink"])
_add("rattle", kind="bed", fsd=["Rattle"], ast=["Rattle"])
_add("ratchet", kind="event", fsd=["Ratchet_and_pawl"], ast=["Ratchet, pawl", "Mechanisms"])
_add("bell", kind="impact", fsd=["Bell", "Chime"],
     no_labels=["Bicycle_bell", "Doorbell", "Cowbell", "Wind_chime", "Church_bell", "Alarm", "Telephone"],
     ast=["Bell", "Chime", "Ding", "Tubular bells", "Jingle bell"])
_add("church_bell", kind="bed", esc=["church_bells"], fsd=["Church_bell"], ast=["Church bell", "Bell"])
_add("bicycle_bell", kind="impact", fsd=["Bicycle_bell"], ast=["Bicycle bell", "Bell", "Ding"])
_add("doorbell", kind="event", fsd=["Doorbell"], ast=["Doorbell", "Ding-dong", "Bell"])
_add("hammer", kind="impact", fsd=["Hammer"], ast=["Hammer", "Tools", "Knock"])
_add("chopping", kind="impact", tags=(_w("chop chopping chopped cutting"), _w("knife board vegetable vegetables kitchen food onion carrot")),
     ast=["Chopping (food)", "Knock", "Tap"])
_add("punch", kind="impact", tags=(_w("punch punches punching slap slapping smack"),),
     no_tags=_w("hole paper card"), ast=["Slap, smack", "Whack, thwack", "Thump, thud"])
_add("body_fall", kind="event", fsd=["Thump_and_thud"], tags=(_w("body bodyfall fall falling falls person"),),
     ast=["Thump, thud"])
_add("sword_clash", kind="impact", tags=(_w("sword swords blade blades"), _w("clash clang hit hits fight fighting strike swordfight impact")),
     ast=["Clang", "Sword", "Chink, clink"])
_add("sword_draw", kind="event", tags=(_w("sword blade knife dagger"), _w("draw drawing drawn unsheath unsheathe sheath scabbard")),
     ast=["Scrape", "Sword", "Whoosh, swoosh, swish"])
_add("gun_reload", kind="event", tags=(_w("gun pistol rifle shotgun firearm weapon"), _w("reload reloading cock cocking bolt load loading magazine clip slide")),
     no_labels=["Gunshot_and_gunfire"], ast=["Mechanisms", "Clicking", "Ratchet, pawl", "Gunshot, gunfire"])
_add("shell_drop", kind="event", tags=(_w("shell shells casing casings bullet bullets cartridge"), ACTION_WORDS["drop"]),
     ast=["Chink, clink", "Jingle, tinkle", "Clatter", "Coin (dropping)"])
_add("bow_arrow", kind="event", tags=(_w("bow arrow archery crossbow"),), no_tags=_w("violin cello string strings ship"),
     ast=["Arrow", "Whoosh, swoosh, swish"])
_add("book", kind="event", tags=(_w("book books"), _w("close closing shut slam drop thud")), ast=["Thump, thud", "Book"])
_add("light_switch", kind="impact", tags=(_w("switch lightswitch"),), no_tags=_w("synth glitch"),
     ast=["Clicking", "Click", "Tick"])
_add("camera", kind="event", fsd=["Camera"], ast=["Camera", "Single-lens reflex camera", "Clicking"])
_add("mouse_click", kind="impact", esc=["mouse_click"], tags=(_w("mouse"), _w("click clicks clicking")),
     ast=["Clicking", "Click", "Computer keyboard"])
_add("keyboard", kind="bed", esc=["keyboard_typing"], fsd=["Computer_keyboard"],
     ast=["Typing", "Computer keyboard", "Typewriter"])
_add("clock_tick", kind="bed", esc=["clock_tick"], fsd=["Tick-tock", "Tick"], ast=["Tick-tock", "Tick", "Clock"])
_add("scissors", kind="event", fsd=["Scissors"], ast=["Scissors"])
_add("packing_tape", kind="event", fsd=["Packing_tape_and_duct_tape"], ast=["Tearing", "Packing tape, duct tape"])
_add("zipper", kind="event", fsd=["Zipper_(clothing)"], ast=["Zipper (clothing)"])
_add("velcro", kind="event", tags=(_w("velcro"),), ast=["Tearing", "Velcro, hook and loop fastener", "Zipper (clothing)"])
_add("match_strike", kind="event", tags=(_w("match matches matchstick"), _w("strike striking light lighting lit ignite fire")),
     ast=["Fire", "Hiss", "Tearing", "Match"])
_add("lighter", kind="event", tags=(_w("lighter zippo"),), ast=["Clicking", "Fire", "Hiss"])
_add("cork_pop", kind="event", tags=(_w("cork champagne uncork uncorking"),), ast=["Burst, pop", "Pop"])
_add("skateboard", kind="bed", fsd=["Skateboard"], ast=["Skateboard", "Roll"])
_add("ball_bounce", kind="event", tags=(_w("ball basketball football"), _w("bounce bounces bouncing dribble dribbling")),
     ast=["Bouncing", "Basketball bounce", "Thump, thud"])
_add("ping_pong", kind="bed", tags=(_w("pingpong tabletennis"),), ast=["Bouncing", "Tap", "Ping"],
     note="also matches 'ping pong' / 'table tennis' as two words")
_add("tennis", kind="impact", tags=(_w("tennis racket racquet"),), no_tags=_w("table pingpong"),
     ast=["Whack, thwack", "Tennis"])
_add("bowling", kind="event", tags=(_w("bowling"),), ast=["Bowling", "Rumble", "Clatter"])
_add("whistle_sport", kind="event", tags=(_w("whistle"), _w("referee sport sports coach police pea blow blowing football")),
     ast=["Whistle"])
_add("footsteps", kind="bed", esc=["footsteps"], fsd=["Walk_and_footsteps"], ast=["Walk, footsteps", "Run"])
for _s, _sw in {
    "gravel": "gravel pebbles stones",
    "snow": "snow snowy",
    "wood": "wood wooden floorboard floorboards parquet stairs",
    "leaves": "leaves leaf forest grass twigs",
    "metal": "metal metallic grate grating ladder",
    "water": "water puddle puddles mud muddy wet splash",
}.items():
    _add(f"footsteps_{_s}", kind="bed", fsd=["Walk_and_footsteps", "Run"], tags=(_w(_sw),),
         ast=["Walk, footsteps", "Run", "Crunch", "Splash, splatter"])
_add("hooves", kind="bed", tags=(_w("horse horses hooves hoof gallop galloping trot trotting"),),
     no_tags=_w("neigh whinny snort"), animal=True, ast=["Clip-clop", "Horse"])
_add("applause", kind="bed", esc=["clapping"], fsd=["Applause", "Clapping"], ast=["Applause", "Clapping"],
     note="hands, not voices: clips also labelled Cheering/Crowd are excluded by the vocal rule")
_add("branch_snap", kind="event", fsd=["Crack"], tags=(_w("branch branches twig twigs stick sticks wood wooden tree snap"),),
     ast=["Crack", "Snap", "Wood"])
_add("crack", kind="event", fsd=["Crack"], ast=["Crack", "Snap"])
_add("rock_fall", kind="event", tags=(_w("rock rocks stone stones boulder rubble debris"), _w("fall falling slide rockfall tumble tumbling avalanche drop dropping")),
     ast=["Rumble", "Thump, thud", "Clatter"])
_add("crushing", kind="event", fsd=["Crushing"], ast=["Crushing", "Crumpling, crinkling", "Crunch"])

# -- liquids (P7) -------------------------------------------------------------
_add("drip", kind="bed", esc=["water_drops"], fsd=["Drip"], ast=["Drip", "Water"],
     note="most clips are a run of drops; analysed as a repeating sound")
_add("pour", kind="event", esc=["pouring_water"], fsd=["Pour"], ast=["Pour", "Liquid", "Water"])
_add("splash", kind="event", fsd=["Splash_and_splatter"], ast=["Splash, splatter", "Water"])
_add("bubbles", kind="bed", fsd=["Gurgling", "Boiling"], ast=["Gurgling", "Boiling", "Bubble", "Liquid"])
_add("boiling", kind="bed", fsd=["Boiling"], ast=["Boiling"])
_add("stream", kind="bed", fsd=["Stream"], ast=["Stream", "Water", "Waterfall"])
_add("trickle", kind="bed", fsd=["Trickle_and_dribble"], ast=["Trickle, dribble", "Water"])
_add("fill", kind="event", fsd=["Fill_(with_liquid)"], ast=["Fill (with liquid)", "Pour", "Liquid"])
_add("tap_running", kind="bed", fsd=["Water_tap_and_faucet", "Sink_(filling_or_washing)"],
     ast=["Water tap, faucet", "Sink (filling or washing)", "Water"])
_add("bathtub", kind="bed", fsd=["Bathtub_(filling_or_washing)"], ast=["Bathtub (filling or washing)", "Water tap, faucet"])
_add("shower", kind="bed", tags=(_w("shower showering"),), fsd=["Water", "Water_tap_and_faucet", "Bathtub_(filling_or_washing)", "Liquid"],
     ast=["Water", "Spray", "Bathtub (filling or washing)", "Water tap, faucet"])
_add("toilet_flush", kind="event", esc=["toilet_flush"], fsd=["Toilet_flush"], ast=["Toilet flush", "Water"])
_add("waves", kind="bed", esc=["sea_waves"], fsd=["Waves_and_surf", "Ocean"], ast=["Waves, surf", "Ocean"])
_add("can_opening", kind="event", esc=["can_opening"], tags=(_w("can soda beer coke"), _w("open opening opened crack")),
     ast=["Hiss", "Pour", "Burst, pop"])
_add("fizz", kind="event", tags=(_w("fizz fizzing fizzy soda carbonated sparkling effervescent"),),
     ast=["Hiss", "Liquid", "Fizz"])
_add("frying", kind="bed", fsd=["Frying_(food)"], ast=["Frying (food)", "Sizzle"])

# -- air (P8) -----------------------------------------------------------------
_add("wind", kind="bed", esc=["wind"], fsd=["Wind"], ast=["Wind", "Wind noise (microphone)", "Howl"])
_add("whoosh", kind="event", fsd=["Whoosh_and_swoosh_and_swish"], ast=["Whoosh, swoosh, swish"])
_add("hiss", kind="bed", fsd=["Hiss"], ast=["Hiss", "Steam"])
_add("steam", kind="bed", tags=(_w("steam steaming steamer kettle"),), no_labels=["Train", "Rail_transport"],
     ast=["Steam", "Hiss"])
_add("spray", kind="event", tags=(_w("spray spraying aerosol"),), ast=["Spray", "Hiss"])

# -- rotary machines (P9) -----------------------------------------------------
_add("engine", kind="bed", esc=["engine"], fsd=["Engine", "Idling"], no_labels=["Engine_starting"],
     ast=["Engine", "Idling", "Vehicle"])
_add("engine_idle", kind="bed", fsd=["Idling"], ast=["Idling", "Engine"])
_add("engine_rev", kind="event", fsd=["Accelerating_and_revving_and_vroom"], ast=["Accelerating, revving, vroom", "Engine"])
_add("fan", kind="bed", fsd=["Mechanical_fan"], ast=["Mechanical fan", "Air conditioning"])
_add("drill", kind="event", fsd=["Drill"], ast=["Drill", "Power tool"])
_add("power_tool", kind="event", fsd=["Power_tool"], ast=["Power tool", "Drill"])
_add("vacuum", kind="bed", esc=["vacuum_cleaner"], tags=(_w("vacuum hoover vacuuming"),), ast=["Vacuum cleaner"])
_add("motor", kind="bed", tags=(_w("motor servo"), _w("electric small toy dc servo hum humming whir whirring")),
     no_labels=["Motorcycle", "Car", "Engine"], ast=["Mechanisms", "Hum", "Engine"])
_add("washing_machine", kind="bed", esc=["washing_machine"], tags=(_w("washing washer washingmachine"), _w("machine spin cycle laundry")),
     ast=["Mechanisms", "Hum", "Washing machine"])
_add("lawn_mower", kind="bed", tags=(_w("lawnmower mower lawn"),), ast=["Lawn mower", "Engine"])
_add("chainsaw", kind="bed", esc=["chainsaw"], tags=(_w("chainsaw"),), ast=["Chainsaw"])
_add("helicopter", kind="bed", esc=["helicopter"], tags=(_w("helicopter chopper"),), ast=["Helicopter"])
_add("airplane", kind="bed", esc=["airplane"], fsd=["Fixed-wing_aircraft_and_airplane"],
     ast=["Fixed-wing aircraft, airplane", "Aircraft", "Jet engine"])
_add("train", kind="bed", esc=["train"], fsd=["Train"], ast=["Train", "Rail transport", "Railroad car, train wagon"])
_add("car_pass", kind="event", fsd=["Car_passing_by"], ast=["Car passing by", "Vehicle", "Car"])
_add("traffic", kind="bed", fsd=["Traffic_noise_and_roadway_noise"], ast=["Traffic noise, roadway noise", "Vehicle"])
_add("sawing", kind="bed", esc=["hand_saw"], fsd=["Sawing"], ast=["Sawing"])
_add("toothbrush", kind="bed", esc=["brushing_teeth"], tags=(_w("toothbrush brushing teeth"),),
     ast=["Toothbrush", "Electric toothbrush"])
_add("phone_vibrate", kind="bed", tags=(_w("phone cell cellphone mobile smartphone iphone"), _w("vibrate vibration vibrating vibrates buzz buzzing")),
     ast=["Vibration", "Buzz", "Telephone"])
_add("printer", kind="bed", fsd=["Printer"], ast=["Printer"])

# -- granular (P10) -----------------------------------------------------------
_add("rain", kind="bed", esc=["rain"], fsd=["Rain"], ast=["Rain", "Raindrop", "Rain on surface"])
_add("rain_on_window", kind="bed", fsd=["Rain", "Raindrop"], tags=(_w("window windows glass pane windshield"),),
     ast=["Rain", "Raindrop", "Rain on surface"])
_add("rain_on_surface", kind="bed", fsd=["Rain", "Raindrop"], tags=(_w("umbrella tent roof tin canopy tarp awning plastic"),),
     ast=["Rain", "Raindrop", "Rain on surface"])
_add("fire", kind="bed", esc=["crackling_fire"], fsd=["Fire", "Crackle"], tags=(_w("fire fireplace campfire bonfire flame flames burning"),),
     ast=["Fire", "Crackle"])
_add("crackle", kind="bed", fsd=["Crackle"], ast=["Crackle"])
_add("gravel", kind="bed", tags=(_w("gravel"),), ast=["Crunch", "Walk, footsteps", "Rustle"])
_add("crumple", kind="event", fsd=["Crumpling_and_crinkling"], ast=["Crumpling, crinkling", "Rustle"])
_add("paper_crumple", kind="event", fsd=["Crumpling_and_crinkling"], tags=(_w("paper newspaper page pages"),),
     ast=["Crumpling, crinkling", "Rustle", "Paper"])
_add("plastic_rustle", kind="event", fsd=["Crumpling_and_crinkling"], tags=(_w("plastic bag bags wrapper cellophane"),),
     ast=["Crumpling, crinkling", "Rustle", "Plastic"])
_add("tear", kind="event", fsd=["Tearing"], ast=["Tearing"])
_add("paper_tear", kind="event", fsd=["Tearing"], tags=(_w("paper newspaper page pages"),), ast=["Tearing", "Paper"])
_add("sand", kind="bed", tags=(_w("sand sandy"),), no_tags=_w("sandpaper sander"), ast=["Rustle", "Crunch"])
_add("hail", kind="bed", tags=(_w("hail hailstorm hailstones"),), ast=["Rain", "Rain on surface"])
_add("thunder", kind="event", esc=["thunderstorm"], fsd=["Thunder"], ast=["Thunder", "Thunderstorm"])
_add("explosion", kind="event", fsd=["Explosion"], no_labels=["Gunshot_and_gunfire", "Fireworks"],
     ast=["Explosion", "Boom", "Burst, pop"])
_add("gunshot", kind="event", fsd=["Gunshot_and_gunfire"], ast=["Gunshot, gunfire", "Machine gun", "Cap gun"])
_add("fireworks", kind="bed", esc=["fireworks"], fsd=["Fireworks"], ast=["Fireworks", "Firecracker"])

# -- signals and other everyday things ----------------------------------------
_add("crickets", kind="bed", esc=["crickets"], fsd=["Cricket"], animal=True, ast=["Cricket", "Insect"])
_add("insects", kind="bed", esc=["insects"], fsd=["Insect"], no_labels=["Cricket"], animal=True,
     tags=(_w("fly flies bee bees wasp mosquito buzz buzzing bumblebee housefly"),),
     ast=["Insect", "Fly, housefly", "Bee, wasp, etc.", "Buzz", "Mosquito"])
_add("car_horn", kind="event", esc=["car_horn"], fsd=["Vehicle_horn_and_car_horn_and_honking"],
     ast=["Vehicle horn, car horn, honking", "Toot"])
_add("siren", kind="bed", esc=["siren"], fsd=["Siren"],
     ast=["Siren", "Police car (siren)", "Ambulance (siren)", "Fire engine, fire truck (siren)", "Emergency vehicle"])
_add("alarm_clock", kind="bed", esc=["clock_alarm"], fsd=["Alarm"], tags=(_w("alarm"), _w("clock alarmclock")),
     ast=["Alarm clock", "Alarm", "Beep, bleep"])
_add("phone_ring", kind="bed", fsd=["Telephone"], tags=(_w("ring rings ringing bell"),), no_labels=["Ringtone"],
     ast=["Telephone bell ringing", "Telephone", "Ringtone"])
_add("microwave", kind="event", fsd=["Microwave_oven"], ast=["Microwave oven", "Beep, bleep"])
_add("microwave_beep", kind="event", fsd=["Microwave_oven"], tags=(_w("beep beeps beeping ding bell"),),
     ast=["Microwave oven", "Beep, bleep"])
_add("crossing_beep", kind="bed", tags=(_w("crossing pedestrian crosswalk"), _w("beep beeps beeping signal")),
     ast=["Beep, bleep"])

# -- places: the v2 background beds (P12) -------------------------------------
# Recordings of a place, cut by place words in the Freesound tags / title. A
# clip whose words say people, voices, animals or music is never taken (the
# vocal labels are excluded as everywhere); the AST purity check then drops
# clips it hears as speech. These clips are for measurement only.
PLACE_NO = _w("""voice voices vocal talk talking talks speak speaking speech spoken people person man woman men women
    conversation chatter chat crowd crowds walla babble murmur laugh laughing laughter kid kids child children baby
    music musical song songs singing sing radio tv television announcement announcements announcer pa
    bird birds birdsong gull gulls seagull seagulls dog dogs cat cricket crickets insect insects frog frogs""")
# words that say a recording is of the place as a whole, not one object in it
AMBIENCE_WORDS = _w("""ambience ambiance ambient ambiences atmosphere atmos atmo roomtone background soundscape
    fieldrecording environment interior hum""")
_add("hvac", kind="bed",
     tags=(_w("hvac ventilation ventilator vent vents aircon airconditioner airconditioning conditioning conditioner duct ductwork"),),
     no_tags=PLACE_NO + _w("car vehicle tape"), ast=["Air conditioning", "Mechanical fan", "Hum"])
_add("room_tone", kind="bed", tags=(_w("roomtone room rooms"), _w("tone roomtone ambience ambient atmosphere atmos quiet")),
     no_tags=PLACE_NO, ast=["Inside, small room", "Hum", "Air conditioning", "Silence"])
_add("office_room", kind="bed", tags=(_w("office offices cubicle workplace"), AMBIENCE_WORDS), no_tags=PLACE_NO,
     ast=["Inside, small room", "Air conditioning", "Mechanical fan", "Hum", "Computer keyboard", "Typing"])
_add("fridge", kind="bed", tags=(_w("fridge refrigerator freezer"), _w("hum humming buzz drone compressor motor")),
     no_tags=PLACE_NO, ast=["Hum", "Mechanisms", "Buzz"])
_add("server_room", kind="bed", tags=(_w("server servers datacenter datacentre serverroom mainframe"),), no_tags=PLACE_NO,
     ast=["Mechanical fan", "Air conditioning", "Hum", "Computer"])
_add("airplane_cabin", kind="bed", fsd=["Fixed-wing_aircraft_and_airplane", "Aircraft", "Aircraft_engine", "Jet_engine"],
     tags=(_w("cabin inside interior onboard aboard inflight seat passenger cockpit"),), no_tags=PLACE_NO,
     ast=["Fixed-wing aircraft, airplane", "Aircraft", "Jet engine", "Aircraft engine", "Inside, public space"])
_add("car_interior", kind="bed", fsd=["Car"], tags=(_w("interior inside incar onboard cabin driving dashboard"),),
     no_tags=PLACE_NO + _w("horn door doors train tram siren start starting starts"),
     ast=["Car", "Vehicle", "Engine", "Motor vehicle (road)", "Idling"])
_add("underwater", kind="bed", tags=(_w("underwater hydrophone hydrophones submerged subaquatic"),), no_tags=PLACE_NO,
     ast=["Water", "Bubble", "Liquid", "Gurgling", "Ocean"])
_add("spacecraft", kind="bed", tags=(_w("spaceship spacecraft starship spacestation"),), no_tags=PLACE_NO,
     ast=["Hum", "Mechanisms", "Air conditioning", "Engine"])
_add("desert_wind", kind="bed", fsd=["Wind"], tags=(_w("desert dune dunes sand sandstorm"),), no_tags=PLACE_NO,
     ast=["Wind", "Wind noise (microphone)", "Howl"])
_add("blizzard", kind="bed", fsd=["Wind"], tags=(_w("blizzard snowstorm snow winter howling gale storm"),), no_tags=PLACE_NO,
     ast=["Wind", "Howl", "Wind noise (microphone)"])
_CAFE = _w("cafe café coffee coffeeshop restaurant diner bar pub canteen cafeteria bistro")
_add("cafe", kind="bed", tags=(_CAFE, AMBIENCE_WORDS),
     no_tags=PLACE_NO, ast=["Dishes, pots, and pans", "Cutlery, silverware", "Chink, clink", "Inside, public space"])
_add("cafe_objects", kind="bed", fsd=["Cutlery_and_silverware", "Dishes_and_pots_and_pans", "Chink_and_clink", "Glass"],
     tags=(_CAFE + _w("cup cups mug saucer teacup espresso"),),
     no_tags=PLACE_NO, ast=["Dishes, pots, and pans", "Cutlery, silverware", "Chink, clink"])
_KITCHEN_AST = ["Dishes, pots, and pans", "Cutlery, silverware", "Frying (food)", "Microwave oven", "Chopping (food)",
                "Water tap, faucet", "Chink, clink"]
_add("kitchen", kind="bed", tags=(_w("kitchen"), AMBIENCE_WORDS), no_tags=PLACE_NO, ast=_KITCHEN_AST)
_add("kitchen_objects", kind="bed", tags=(_w("kitchen"),), no_tags=PLACE_NO, ast=_KITCHEN_AST)
_SHOP = _w("workshop garage factory workbench carpentry woodshop woodworking machineshop")
_SHOP_AST = ["Power tool", "Drill", "Hammer", "Sawing", "Tools", "Mechanisms"]
_add("workshop", kind="bed", tags=(_SHOP, AMBIENCE_WORDS), no_tags=PLACE_NO, ast=_SHOP_AST)
_add("workshop_tools", kind="bed", fsd=["Power_tool", "Drill", "Sawing", "Hammer", "Tools", "Mechanisms"], tags=(_SHOP,),
     no_tags=PLACE_NO, ast=_SHOP_AST)
_add("subway", kind="bed", fsd=["Subway_and_metro_and_underground"], no_tags=PLACE_NO,
     ast=["Subway, metro, underground", "Train", "Rail transport", "Railroad car, train wagon"])
_add("train_interior", kind="bed", fsd=["Train", "Rail_transport", "Railroad_car_and_train_wagon"],
     tags=(_w("inside interior onboard aboard carriage cabin compartment passenger wagon coach seat"),), no_tags=PLACE_NO,
     ast=["Train", "Rail transport", "Railroad car, train wagon", "Clickety-clack"])
_add("harbor", kind="bed", tags=(_w("harbor harbour port dock docks marina pier quay moored mooring jetty"),),
     no_tags=PLACE_NO, ast=["Boat, Water vehicle", "Waves, surf", "Water", "Ocean", "Ship", "Creak"])
_add("thunderstorm", kind="bed", esc=["thunderstorm"], fsd=["Thunderstorm"], no_tags=PLACE_NO,
     ast=["Thunderstorm", "Thunder", "Rain", "Rain on surface"])
_add("cave", kind="bed", tags=(_w("cave caves cavern caverns grotto"),), no_tags=PLACE_NO,
     ast=["Drip", "Water", "Echo", "Reverberation", "Wind"])
_add("city_night", kind="bed", tags=(_w("night nighttime midnight"), _w("city street urban town traffic road")),
     no_tags=PLACE_NO, ast=["Traffic noise, roadway noise", "Vehicle", "Outside, urban or manmade", "Car"])
_add("campfire", kind="bed", fsd=["Fire", "Crackle"], tags=(_w("campfire bonfire camp camping firepit"),),
     no_tags=PLACE_NO, ast=["Fire", "Crackle"])
PLACE_CLASSES = ("hvac", "room_tone", "office_room", "fridge", "server_room", "airplane_cabin", "car_interior", "underwater",
                 "spacecraft", "desert_wind", "blizzard", "cafe", "cafe_objects", "kitchen", "kitchen_objects", "workshop",
                 "workshop_tools", "subway", "train_interior", "harbor", "thunderstorm", "cave", "city_night", "campfire")

# -- thin object cells the solids engine asked for ----------------------------
# Small classes cut by object (and action) words. Most of them stay below
# MIN_CLIPS and are then no reference class; they are listed so that the
# recordings are in the corpus for whoever fits those objects.
_SOLID_NO = _w("synth synthesizer loop drum drums music beat footsteps walking walk")
_HIT_LABELS = ["Tap", "Thump_and_thud", "Knock", "Rattle", "Chink_and_clink", "Crack", "Hammer"]
_add("dice", kind="event", tags=(_w("dice yahtzee"),), no_tags=_SOLID_NO, ast=["Rattle", "Tap", "Thump, thud"])
_HANDLE = ACTION_WORDS["hit"] + ACTION_WORDS["drop"] + ACTION_WORDS["scrape"] + ACTION_WORDS["roll"]
_add("pebbles", kind="event", tags=(_w("pebble pebbles stones rocks shingle"), _HANDLE + _w("shake shaking rattle rattling throw thrown pour handful")),
     no_tags=_SOLID_NO + _w("water splash river sea beach waves"), ast=["Rattle", "Thump, thud", "Tap", "Crunch"], loose=True)
_add("leather_cloth", kind="event",
     tags=(_w("leather cloth cushion pillow sofa fabric"), _HANDLE + _w("punch slap pat creak creaking stretch flap flapping whip")),
     no_tags=_SOLID_NO + _w("coin coins zipper zip car"), ast=["Thump, thud", "Squeak", "Rub", "Rustle"], loose=True)
_add("metal_can", kind="event", tags=(_w("can cans tin soda"), _w("hit hits tap taps tapping kick kicking drop dropped fall "
     "falling crush crushing rattle shake")), no_tags=_SOLID_NO + _w("spray open opening trash vending garbage"),
     ast=["Clang", "Tap", "Chink, clink", "Crushing"], loose=True)
_add("tile_hit", kind="impact", tags=(_w("tile tiles"), ACTION_WORDS["hit"] + ACTION_WORDS["drop"] + ACTION_WORDS["break"]),
     no_tags=_SOLID_NO + _w("water shower"), ast=["Tap", "Knock", "Chink, clink"], loose=True)
_add("glass_pane", kind="impact", tags=(_w("window pane"), _w("knock knocks knocking tap taps tapping")),
     no_tags=_SOLID_NO + _w("rain car"), ast=["Knock", "Tap", "Glass"], loose=True)
_add("ice", kind="event", tags=(_w("ice icicle"), _w("cube cubes clink crack cracking break breaking drop glass")),
     no_tags=_SOLID_NO + _w("cream skating hockey"), ast=["Chink, clink", "Glass", "Crack"])
_add("marble_ball", kind="event", tags=(_w("marble marbles"),), no_tags=_SOLID_NO + _w("floor hall stairs"),
     ast=["Rattle", "Tap", "Roll"])
_add("plate", kind="impact", fsd=["Dishes_and_pots_and_pans", "Chink_and_clink"], tags=(_w("plate plates dish saucer"),),
     no_tags=_SOLID_NO, ast=["Dishes, pots, and pans", "Chink, clink"])
_add("plastic_hollow", kind="impact",
     tags=(_w("bucket container tupperware jerrycan tub barrel bin"), ACTION_WORDS["hit"] + ACTION_WORDS["drop"] + _w("drum drumming")),
     no_tags=_w("synth synthesizer loop music beat footsteps walking walk glass metal water rain trash garbage"),
     ast=["Tap", "Thump, thud", "Knock", "Plastic"], loose=True)
_add("bottle_roll", kind="bed", tags=(_w("bottle bottles jar"), ACTION_WORDS["roll"]), no_tags=_SOLID_NO,
     ast=["Roll", "Rattle", "Glass"], loose=True)
_add("bottle_drop", kind="event", tags=(_w("bottle bottles"), ACTION_WORDS["drop"] + _w("bounce bounces")),
     no_tags=_SOLID_NO + _w("water splash"), no_labels=["Shatter"], ast=["Thump, thud", "Glass", "Clatter"], loose=True)
_add("bottle_crush", kind="event", tags=(_w("bottle bottles"), _w("crush crushing crunch squeeze crumple")),
     no_tags=_SOLID_NO, ast=["Crushing", "Crumpling, crinkling", "Plastic"], loose=True)
_add("wheel_roll", kind="bed", tags=(_w("caster casters trolley cart suitcase wheelbarrow luggage"),),
     no_tags=_SOLID_NO + _w("car train engine horse golf"), ast=["Roll", "Rattle", "Rumble"])
_add("rattle_can", kind="bed", tags=(_w("can tin box jar matchbox pills"), _w("shake shaking shaken rattle rattling")),
     no_tags=_SOLID_NO, ast=["Rattle"], loose=True)
_add("squeak_rub", kind="event", fsd=["Squeak"], tags=(_w("glass balloon styrofoam finger window plastic polystyrene rub rubbing"),),
     no_tags=_SOLID_NO + _w("toy door shoe shoes"), ast=["Squeak", "Rub"])
_add("coin_roll", kind="event", tags=(_w("coin coins"), _w("roll rolls rolling spin spins spinning wobble settle")),
     no_tags=_SOLID_NO + _w("slot casino machine"), ast=["Coin (dropping)", "Roll", "Jingle, tinkle"], loose=True)
_add("metal_pipe", kind="impact", fsd=_HIT_LABELS, tags=(_w("pipe tube scaffold rod"),),
     no_tags=_SOLID_NO + _w("water organ smoke exhaust"), ast=["Clang", "Tap", "Thump, thud"])
_add("pot_lid", kind="event", tags=(_w("lid lids"),), no_tags=_SOLID_NO + _w("sizzle frying fried boiling piano toilet"),
     ast=["Dishes, pots, and pans", "Clang", "Chink, clink"])
_add("brick", kind="event", tags=(_w("brick bricks concrete cinder paving"),
     ACTION_WORDS["hit"] + ACTION_WORDS["drop"] + ACTION_WORDS["scrape"] + ACTION_WORDS["break"]),
     no_tags=_SOLID_NO + _w("glass coin coins water"), ast=["Thump, thud", "Rumble", "Scrape", "Crunch"], loose=True)
_add("rolling", kind="bed", tags=(ACTION_WORDS["roll"],),
     no_tags=_SOLID_NO + _w("snare thunder piano film camera window dice rock cigarette tape"), ast=["Roll", "Rattle", "Rumble"])
_add("scraping", kind="event", tags=(_w("scrape scrapes scraping scraped drag dragging dragged grind grinding"),),
     no_tags=_SOLID_NO + _w("guitar violin vinyl dj coffee"), ast=["Scrape", "Scratch", "Rub", "Squeak"])

# -- more cells from the solids engine's wanted list (the 12 GB extension) ------
_add("cardboard", kind="event", tags=(_w("cardboard carton"),), no_tags=_SOLID_NO, no_labels=["Writing"],
     ast=["Cardboard", "Thump, thud", "Tap", "Crumpling, crinkling"], loose=True)
_add("paper_handle", kind="event",
     tags=(_w("paper page pages newspaper"), _w("tap tapping flick flicking slide sliding flip flipping "
                                                           "shuffle shuffling rustle rustling handling")),
     no_tags=_SOLID_NO + _w("printer toilet towel sandpaper"), no_labels=["Writing"], ast=["Paper", "Rustle", "Tap"], loose=True)
_add("rubber_ball", kind="impact",
     tags=(_w("ball basketball tennisball football soccer"), _w("bounce bounces bouncing bounced dribble dribbling")),
     no_tags=_SOLID_NO + _w("pong table game crowd match gym pinball"), ast=["Basketball bounce", "Bouncing", "Thump, thud"], loose=True)
_add("rubber", kind="event", tags=(_w("rubber balloon latex"), _HANDLE + _w("stretch stretching snap snapping squeak bounce")),
     no_tags=_SOLID_NO + _w("duck toy boots"), ast=["Squeak", "Rub", "Thump, thud"], loose=True)
_add("door_creak", kind="event", fsd=["Squeak", "Door"],
     tags=(_w("door doors hinge hinges gate"), _w("creak creaks creaking creaky squeak squeaks squeaking squeaky")),
     ast=["Creak", "Squeak", "Door"], loose=True)
_add("plank_drop", kind="event", tags=(_w("plank planks board boards timber lumber log logs"), ACTION_WORDS["drop"]),
     no_tags=_SOLID_NO + _w("skateboard keyboard tree chainsaw chalk blackboard"), no_labels=["Writing"], ast=["Wood", "Thump, thud"], loose=True)
_add("pills", kind="bed", tags=(_w("pill pills tablets vitamins"),), no_tags=_SOLID_NO, ast=["Rattle"], loose=True)
_add("furniture_drag", kind="event",
     tags=(_w("chair chairs table desk furniture stool bench crate"),
           ACTION_WORDS["scrape"] + _w("dragged scraped slide sliding push pushing pushed move moving")),
     no_tags=_SOLID_NO + _w("turntable"), no_labels=["Cutlery_and_silverware", "Dishes_and_pots_and_pans"], ast=["Scrape", "Rub", "Squeak"], loose=True)
_add("twig_snap", kind="event",
     tags=(_w("twig twigs stick sticks branch branches"), _w("snap snaps snapping snapped break breaking broken crack cracking")),
     no_tags=_SOLID_NO + _w("fire campfire fireplace"), ast=["Crack", "Snap", "Wood"], loose=True)

# A first look at what these rules bring in showed the same strays in most of
# them (liquids, vehicles, tools, weapons, zippers): none of these cells takes
# a clip that FSD50K labels as one of those.
THIN_CELLS = _w(
    "dice pebbles leather_cloth metal_can tile_hit glass_pane ice marble_ball plate plastic_hollow bottle_roll "
    "bottle_drop bottle_crush wheel_roll rattle_can squeak_rub coin_roll metal_pipe pot_lid brick rolling scraping "
    "cardboard paper_handle rubber_ball rubber door_creak plank_drop pills furniture_drag twig_snap"
)
_NOT_SOLID = [
    "Liquid", "Water", "Pour", "Splash_and_splatter", "Engine", "Vehicle", "Motor_vehicle_(road)", "Car", "Truck",
    "Motorcycle", "Rail_transport", "Subway_and_metro_and_underground", "Explosion", "Boom", "Gunshot_and_gunfire",
    "Fireworks", "Fire", "Telephone", "Ringtone", "Alarm", "Rain", "Raindrop", "Waves_and_surf", "Ocean", "Wind",
    "Tools", "Power_tool", "Drill", "Zipper_(clothing)", "Keys_jangling", "Drawer_open_or_close", "Crackle",
    "Thunder", "Thunderstorm", "Train", "Toilet_flush", "Sink_(filling_or_washing)", "Frying_(food)", "Screech",
]
_THIN_NO = {
    "dice": _w("slicing slice chopping knife vegetable cards card shuffle shuffled"),
    "bottle_drop": _w("coin coins machine"),
    "bottle_crush": _w("smash shatter"),
    "leather_cloth": _w("glass shatter"),
    "metal_can": _w("coin coins water faucet filling sink bathroom"),
    "ice": _w("pour pouring poured lake"),
    "plastic_hollow": _w("pour pouring liquid slosh"),
    "wheel_roll": _w("zipper zip zipping zippers"),
    "rattle_can": _w("door drawer keys liquid"),
    "pot_lid": _w("phone"),
    "brick": _w("shells shell casings rain"),
    "rolling": _w("bread waves machine car phone casino jackpot grenade"),
    "scraping": _w("blender grinder subway bike"),
}
# Cells and thin role classes that also read the description: with two tag groups both
# words must be near each other there, with one group the word must be there.
_LOOSE_TOO = _w(
    "dice marble_ball wheel_roll ice squeak_rub mouse_click sword_draw gun_reload chair_scrape crossing_beep hail"
)
for _n in _LOOSE_TOO:
    REF_CLASSES[_n] = replace(REF_CLASSES[_n], loose=True)
for _n in THIN_CELLS:
    _rc = REF_CLASSES[_n]
    REF_CLASSES[_n] = replace(
        _rc,
        no_labels=tuple(dict.fromkeys(tuple(_rc.no_labels) + tuple(_NOT_SOLID))),
        no_tags=tuple(dict.fromkeys(tuple(_rc.no_tags) + tuple(_THIN_NO.get(_n, ())))),
    )

# FSD50K clips selected per class when the default is more than anyone uses.
# The corpus has a fixed size budget (12 GB on disk with ESC-50 and the caches).
CLASS_CAP: dict[str, int] = {
    # mapped to no role and no engine family
    **{n: 50 for n in _w("printer crackle power_tool zipper")},
}


# Cells an engine is fitted from take every clip FSD50K has (in practice a few
# hundred at most): cross-validation there wants as many distinct sources as there are.
CAP_WIDE = 400
WIDE_CELLS = frozenset(
    THIN_CELLS
    + tuple(f"{m}_{a}" for m in MATERIAL_WORDS for a in ACTION_WORDS)
    + _w("knock thump tap squeak creak rattle drawer crack coin_drop coins_jingle glass_clink chair_scrape bed_creak "
         "branch_snap body_fall")
)


def cap_of(name: str, default: int = CAP_PER_CLASS) -> int:
    if name in WIDE_CELLS and default >= CAP_PER_CLASS:
        return CAP_WIDE
    return min(default, CLASS_CAP.get(name, default))


# ESC-50 categories that are never used: voices and calling animals.
ESC_VOCAL = frozenset(
    """dog rooster pig cow frog cat hen chirping_birds sheep crow crying_baby sneezing coughing
    laughing breathing snoring drinking_sipping""".split()
)

# -- roles --------------------------------------------------------------------
# role -> candidates, best first: (reference class, match quality).
E, N = "exact", "near"
ROLE_REFS: dict[str, list[tuple[str, str]]] = {
    "whoosh": [("whoosh", N)],
    "impact": [("thump", N)],
    "ui_pop": [], "riser": [], "swell": [], "click": [], "sub_drop": [], "glitch": [], "noise_sweep": [],
    "bell": [("bell", N)],
    "thunder": [("thunder", E)],
    "door_slam": [("slam", E)],
    "knock": [("knock", E)],
    "footsteps": [("footsteps", E)],
    "water_drop": [("drip", E)],
    "explosion": [("explosion", E)],
    "bird_chirp": [], "frog": [], "owl": [],
    "crickets": [("crickets", E)],
    "wave_crash": [("waves", E)],
    "wind_gust": [("wind", E)],
    "splash": [("splash", E)],
    "glass_break": [("glass_shatter", E)],
    "clock_tick": [("clock_tick", E)],
    "phone_ring": [("phone_ring", E)],
    "keyboard_typing": [("keyboard", E)],
    "mouse_click": [("mouse_click", E)],
    "camera_shutter": [("camera", E)],
    "paper_rustle": [("paper_crumple", N), ("crumple", N)],
    "cork_pop": [("cork_pop", E)],
    "coin_drop": [("coin_drop", E)],
    "metal_clang": [("metal_hit", N)],
    "wood_creak": [("creak", E)],
    "heartbeat": [],
    "applause": [("applause", E)],
    "pouring_water": [("pour", E)],
    "can_opening": [("can_opening", E)],
    "clock_alarm": [("alarm_clock", E)],
    "punch": [("punch", E), ("thump", N)],
    "sword_clash": [("sword_clash", E), ("metal_hit", N)],
    "gunshot": [("gunshot", E)],
    "car_horn": [("car_horn", E)],
    "siren": [("siren", E)],
    "engine": [("engine", E)],
    "church_bell": [("church_bell", E)],
    "fireworks": [("fireworks", E)],
    "toilet_flush": [("toilet_flush", E)],
    "vacuum_cleaner": [("vacuum", E)],
    "washing_machine": [("washing_machine", E)],
    "brushing_teeth": [("toothbrush", E)],
    "hooves": [("hooves", E)],
    "bow_shot": [("bow_arrow", N)],
    "arrow_hit": [("bow_arrow", N), ("wood_hit", N)],
    "gun_reload": [("gun_reload", E), ("ratchet", N)],
    "shell_drop": [("shell_drop", E), ("metal_drop", N), ("coin_drop", N)],
    "sword_draw": [("sword_draw", E), ("metal_scrape", N)],
    "chest_open": [("creak", N)],
    "lever_pull": [("ratchet", N)],
    "body_fall": [("body_fall", E), ("thump", N)],
    "landing": [("thump", N)],
    "doorbell": [("doorbell", E)],
    "scissors_cut": [("scissors", E)],
    "tape_pull": [("packing_tape", E)],
    "plastic_bag_rustle": [("plastic_rustle", E), ("crumple", N)],
    "phone_vibrate": [("phone_vibrate", E)],
    "light_switch": [("light_switch", E), ("tap", N)],
    "book_close": [("book", E), ("thump", N)],
    "dripping_tap": [("drip", E)],
    "tap_running": [("tap_running", E)],
    "boiling_water": [("boiling", E), ("bubbles", N)],
    "rain_on_window": [("rain_on_window", E), ("rain", N)],
    "rain_on_umbrella": [("rain_on_surface", E), ("rain", N)],
    "bath_filling": [("bathtub", E)],
    "shower": [("shower", E), ("tap_running", N)],
    "helicopter": [("helicopter", E)],
    "airplane": [("airplane", E)],
    "train": [("train", E)],
    "chainsaw": [("chainsaw", E)],
    "hand_saw": [("sawing", E)],
    "insects_buzz": [("insects", E)],
    "footsteps_gravel": [("footsteps_gravel", E), ("footsteps", N)],
    "footsteps_snow": [("footsteps_snow", E), ("footsteps", N)],
    "footsteps_wood": [("footsteps_wood", E), ("footsteps", N)],
    "footsteps_leaves": [("footsteps_leaves", E), ("footsteps", N)],
    "footsteps_metal": [("footsteps_metal", E), ("footsteps", N)],
    "footsteps_water": [("footsteps_water", E), ("footsteps", N)],
    "branch_snap": [("branch_snap", E), ("crack", N)],
    "rock_fall": [("rock_fall", E), ("stone_drop", N)],
    "fire_crackle": [("fire", E)],
    "frying_sizzle": [("frying", E)],
    "cutlery_clink": [("cutlery", E)],
    "chopping": [("chopping", E), ("knock", N)],
    "microwave_beep": [("microwave_beep", E), ("microwave", N)],
    "cup_set_down": [("ceramic_hit", N), ("dishes", N)],
    "cabinet_close": [("cupboard", E)],
    "bottle_open_fizz": [("fizz", E), ("can_opening", N)],
    "car_door": [("car_door", E), ("slam", N)],
    "car_pass": [("car_pass", E)],
    "bicycle_bell": [("bicycle_bell", E)],
    "drill": [("drill", E)],
    "hammer_nail": [("hammer", E)],
    "lawn_mower": [("lawn_mower", E), ("engine", N)],
    "traffic_light_beep": [("crossing_beep", E)],
    "velcro_rip": [("velcro", E), ("tear", N)],
    "paper_tear": [("paper_tear", E), ("tear", N)],
    "match_strike": [("match_strike", E)],
    "lighter_flick": [("lighter", E)],
    "coins_jingle": [("coins_jingle", E), ("keys_jangle", N), ("coin_drop", N)],
    "door_open_creak": [("creak", E)],
    "chair_scrape": [("chair_scrape", E), ("wood_scrape", N)],
    "sliding_door": [("sliding_door", E)],
    "bed_creak": [("bed_creak", E), ("squeak", N)],
    "basketball_bounce": [("ball_bounce", N)],
    "tennis_hit": [("tennis", E)],
    "ping_pong": [("ping_pong", E)],
    "bowling_strike": [("bowling", E)],
    "whistle_blow": [("whistle_sport", E)],
    "skateboard_roll": [("skateboard", E)],
    "bouncing_ball": [("ball_bounce", E)],
}

NO_REFERENT: dict[str, str] = {
    "ui_pop": "designed UI sound",
    "riser": "designed transition",
    "swell": "designed transition",
    "click": "designed UI sound",
    "sub_drop": "designed transition",
    "glitch": "designed digital artefact",
    "noise_sweep": "designed transition",
    "bird_chirp": "animal call: no vocal classes in the corpus",
    "frog": "animal call: no vocal classes in the corpus",
    "owl": "animal call: no vocal classes in the corpus",
    "heartbeat": "body sound with no open recordings in FSD50K (7 clips) or ESC-50",
}


def _not_measured() -> dict[str, str]:
    from ..semantics import ACT_ROLE, NEW_ROLES, UNKNOWN_ROLE

    out = {
        ACT_ROLE: "not applicable: an address, measured per engine family, not as a role",
        UNKNOWN_ROLE: "not applicable: a sound ORB does not make, rendered as silence",
    }
    out.update({r: "not measured: no reference class yet" for r in NEW_ROLES})
    return out


# Roles listed here have no ROLE_REFS entry on purpose: the v11 roles, which no
# reference class has been chosen for yet (the roles agent fills real mappings
# later). Every role in EVENT_ROLES is in exactly one of ROLE_REFS / this table.
ROLES_NOT_MEASURED: dict[str, str] = _not_measured()


def _textures_not_measured() -> dict[str, str]:
    from ..semantics import NEW_TEXTURES

    # every v11 bed has a reference class now (P12 beds); the set is kept so a new bed lands here first
    return {t: "not measured: no reference class yet" for t in NEW_TEXTURES if t not in TEXTURE_REFS}


TEXTURE_REFS: dict[str, list[tuple[str, str]]] = {
    "room_cold": [],
    "wind": [("wind", E)],
    "city_hum": [("traffic", N)],
    "vinyl": [],
    "drone": [],
    "rain": [("rain", E)],
    "fire": [("fire", E)],
    "sci_fi": [],
    "ocean": [("waves", E)],
    "stream": [("stream", E)],
    "forest": [],
    "night": [("crickets", N)],
    "traffic": [("traffic", E)],
    # the v11 beds (P12): the place class where the private beds cache holds one (>= MIN_CLIPS), else
    # the nearest class the shared cache holds
    "office_hvac": [("hvac", E), ("fan", N)],
    "server_room": [("hvac", N), ("fan", N)],
    "airplane_cabin": [("airplane_cabin", E), ("airplane", N)],
    "car_interior": [("car_interior", E), ("engine_idle", N)],
    "underwater": [("underwater", E), ("bubbles", N)],
    "spaceship": [],
    "desert_wind": [("wind", N)],
    "blizzard": [("blizzard", E), ("wind", N)],
    "cafe": [("cafe_objects", N), ("cutlery", N)],
    "kitchen": [("kitchen_objects", N), ("frying", N)],
    "workshop": [("workshop_tools", N), ("sawing", N)],
    "subway": [("train_interior", N), ("train", N)],
    "train_interior": [("train_interior", E), ("train", N)],
    "harbor": [("waves", N)],
    "storm": [("thunderstorm", E), ("rain", N)],
    "cave": [("cave", E), ("drip", N)],
    "city_night": [("traffic", N)],
    "campfire": [("fire", N), ("crackle", N)],
}
NO_REFERENT_TEXTURE: dict[str, str] = {
    "room_cold": "room tone: no labelled open recordings",
    "vinyl": "designed medium noise",
    "drone": "designed tone",
    "sci_fi": "designed",
    "forest": "birdsong-dominated: vocal classes are excluded",
    "spaceship": "designed: no real recordings of the place",
}


# The same for the v11 beds: every texture is in TEXTURE_REFS or here.
TEXTURES_NOT_MEASURED: dict[str, str] = _textures_not_measured()

# -- engine families ----------------------------------------------------------
# family -> reference class. The solids cells are every action x material pair;
# a cell with too few recordings resolves to "none" and is reported as such.
FAMILY_REFS: dict[str, str] = {f"{m}_{a}": f"{m}_{a}" for m in MATERIAL_WORDS for a in ACTION_WORDS}
FAMILY_REFS.update(
    {
        # liquids
        "liquid_drip": "drip", "liquid_pour": "pour", "liquid_splash": "splash", "liquid_bubbles": "bubbles",
        "liquid_stream": "stream", "liquid_fill": "fill", "liquid_trickle": "trickle",
        # air
        "air_wind": "wind", "air_whoosh": "whoosh", "air_steam": "steam", "air_hiss": "hiss", "air_spray": "spray",
        # rotary
        "rotary_engine_idle": "engine_idle", "rotary_engine_rev": "engine_rev", "rotary_fan": "fan",
        "rotary_drill": "drill", "rotary_vacuum": "vacuum", "rotary_motor": "motor",
        # granular
        "granular_rain": "rain", "granular_fire_crackle": "fire", "granular_gravel": "gravel",
        "granular_crumple": "crumple", "granular_tear": "tear", "granular_sand": "sand", "granular_hail": "hail",
        # extra solids that are not one material
        "solid_knock": "knock", "solid_thump": "thump", "solid_tap": "tap", "solid_slam": "slam",
        "solid_rattle": "rattle", "solid_squeak": "squeak", "solid_glass_shatter": "glass_shatter",
        "solid_glass_clink": "glass_clink", "solid_crack": "crack", "solid_crushing": "crushing",
    }
)


# -- FSD50K selection ---------------------------------------------------------


def _words(meta: dict) -> str:
    tags = meta.get("tags", [])
    if isinstance(tags, str):
        tags = re.findall(r"[\w-]+", tags)
    text = " ".join(list(tags) + [meta.get("title", "")]).lower()
    text = re.sub(r"[-_.]+", " ", text)
    # two-word things written as two words
    return text.replace("ping pong", "pingpong").replace("table tennis", "tabletennis").replace(
        "washing machine", "washingmachine washing machine").replace("alarm clock", "alarmclock alarm clock").replace(
        "light switch", "lightswitch light switch").replace("lawn mower", "lawnmower").replace("body fall", "bodyfall body fall")


_PAT: dict[tuple, re.Pattern] = {}
_TEXT: dict[int, tuple] = {}  # id(meta) -> (meta, words, description); holding meta keeps the id unique


def _has(words: str, vocab: tuple[str, ...]) -> bool:
    pat = _PAT.get(vocab)
    if pat is None:
        pat = _PAT[vocab] = re.compile(r"\b(?:" + "|".join(map(re.escape, vocab)) + r")\b")
    return pat.search(words) is not None


def _text(meta: dict) -> tuple[str, str]:
    """(title and tags, description) of a clip, lower case, computed once per clip."""
    hit = _TEXT.get(id(meta))
    if hit is None or hit[0] is not meta:
        desc = re.sub(r"[-_.]+", " ", (meta.get("description") or "").lower())
        hit = _TEXT[id(meta)] = (meta, _words(meta), desc)
    return hit[1], hit[2]


def fsd_match(rc: RefClass, labels: list[str], meta: dict) -> bool:
    """Does one FSD50K clip (labels + Freesound metadata) belong to ``rc``?"""
    if OPEN_LICENSES.get(meta.get("license", "")) is None:
        return False
    if not rc.fsd and not rc.tags:
        return False
    ls = set(labels)
    if ls & VOCAL_LABELS:
        return False
    if not rc.animal and ls & ANIMAL_LABELS:
        return False
    if rc.fsd and not ls & set(rc.fsd):
        return False
    if ls & set(rc.no_labels):
        return False
    if rc.tags or rc.no_tags:
        words, desc = _text(meta)
        if rc.no_tags and _has(words, rc.no_tags):
            return False
        if any(not _has(words, g) for g in rc.tags):
            if not (rc.loose and len(rc.tags) in (1, 2)):
                return False
            if rc.no_tags and _has(desc, rc.no_tags):
                return False
            if len(rc.tags) == 1:
                return _has(desc, rc.tags[0])
            if not (_has(desc, rc.tags[0]) and _has(desc, rc.tags[1])):
                return False
            return _near(desc, rc.tags[0], rc.tags[1])
    return True


def _near(text: str, a: tuple[str, ...], b: tuple[str, ...], span: int = 5) -> bool:
    """Is a word of ``a`` within ``span`` words of a word of ``b``?"""
    toks = re.findall(r"[a-z0-9]+", text)
    sa, sb = set(a), set(b)
    ia = [i for i, t in enumerate(toks) if t in sa]
    ib = [i for i, t in enumerate(toks) if t in sb]
    return any(abs(i - j) <= span for i in ia for j in ib)


def fsd_rank(rc: RefClass, clip_id: str, labels: list[str], pp: bool) -> tuple:
    """Sort key: single-label, present-and-predominant clips first; ties by a hash."""
    extra = [lb for lb in labels if lb not in rc.fsd and lb not in GENERIC_LABELS]
    h = hashlib.sha1(clip_id.encode()).hexdigest()
    return (len(extra) if rc.fsd else 0, 0 if pp else 1, h)


# -- resolution ---------------------------------------------------------------


def resolve(counts: dict[str, int], min_clips: int = MIN_CLIPS) -> dict:
    """Pick the reference class of every role, texture and family.

    ``counts`` maps reference class -> usable clips in the corpus. Returns
    ``{"roles": {role: {"ref", "match", "n", "why"}}, "textures": ..., "families": ...}``
    where ``match`` is ``exact`` / ``near`` / ``none``.
    """

    def pick(cands: list[tuple[str, str]], why_none: str) -> dict:
        tried = []
        for ref, match in cands:
            n = int(counts.get(ref, 0))
            if n >= min_clips:
                return {"ref": ref, "match": match, "n": n, "why": ""}
            tried.append(f"{ref}: {n} clips")
        why = why_none or ("too few open recordings (" + "; ".join(tried) + ")" if tried else "no referent")
        return {"ref": None, "match": "none", "n": 0, "why": why}

    from ..score import EVENT_ROLES, TEXTURES

    out: dict = {"min_clips": min_clips, "roles": {}, "textures": {}, "families": {}}
    for r in EVENT_ROLES:
        if r in ROLES_NOT_MEASURED:
            continue  # listed under "not_measured" below, never counted as a role
        out["roles"][r] = pick(ROLE_REFS[r], NO_REFERENT.get(r, ""))
    out["not_measured"] = dict(ROLES_NOT_MEASURED)
    for t in TEXTURES:
        if t in TEXTURES_NOT_MEASURED:
            continue  # listed under "textures_not_measured"
        out["textures"][t] = pick(TEXTURE_REFS[t], NO_REFERENT_TEXTURE.get(t, ""))
    out["textures_not_measured"] = dict(TEXTURES_NOT_MEASURED)
    for f, ref in FAMILY_REFS.items():
        out["families"][f] = pick([(ref, "exact")], "")
    out["counts"] = {k: int(counts.get(k, 0)) for k in REF_CLASSES}
    return out


_RESOLVED = Path(__file__).with_name("refmap_resolved.json")


def load_resolved() -> dict:
    """The committed resolution (built on the compute box from the real corpus)."""
    return json.loads(_RESOLVED.read_text())


def ref_of(name: str) -> tuple[str | None, str]:
    """(reference class, match) for a role, a texture, a family or a bare class name."""
    if name in ROLES_NOT_MEASURED or name in TEXTURES_NOT_MEASURED:
        return None, "none"
    res = load_resolved()
    for group in ("roles", "textures", "families"):
        if name in res[group]:
            e = res[group][name]
            return e["ref"], e["match"]
    if name in REF_CLASSES:
        return name, "exact"
    raise KeyError(f"unknown role / texture / family / reference class: {name!r}")
