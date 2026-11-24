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
from dataclasses import dataclass, field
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
}
NO_REFERENT_TEXTURE: dict[str, str] = {
    "room_cold": "room tone: no labelled open recordings",
    "vinyl": "designed medium noise",
    "drone": "designed tone",
    "sci_fi": "designed",
    "forest": "birdsong-dominated: vocal classes are excluded",
}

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


def _has(words: str, vocab: tuple[str, ...]) -> bool:
    return re.search(r"\b(?:" + "|".join(map(re.escape, vocab)) + r")\b", words) is not None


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
        words = _words(meta)
        if any(not _has(words, g) for g in rc.tags):
            return False
        if rc.no_tags and _has(words, rc.no_tags):
            return False
    return True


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
        out["roles"][r] = pick(ROLE_REFS[r], NO_REFERENT.get(r, ""))
    for t in TEXTURES:
        out["textures"][t] = pick(TEXTURE_REFS[t], NO_REFERENT_TEXTURE.get(t, ""))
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
    res = load_resolved()
    for group in ("roles", "textures", "families"):
        if name in res[group]:
            e = res[group][name]
            return e["ref"], e["match"]
    if name in REF_CLASSES:
        return name, "exact"
    raise KeyError(f"unknown role / texture / family / reference class: {name!r}")
