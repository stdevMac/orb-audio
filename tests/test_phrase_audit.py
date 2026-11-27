"""Phrase audit of the free-text tables (P14 1a).

Every text -> label table in `orb.freetext` must say each thing under exactly
one label, and a sound's phrases must not name a different sound. Two checks
the brief asks for, plus three that keep the other tables honest:

1. one normalized phrase sits under one label of each kind (roles, beds, moods,
   level words, length words, sides, counts, scenes, places);
2. a role's phrase holds no other role's *defining word* (the hand-built list
   below), unless the role is a kind of that other role (ALLOWED);
3. role phrases carry no level, length, side or mood word (those are said by
   the sampler, so a phrase that has one says it without the label having it);
4. countable role phrases say no count ("knock knock", "two", "twice");
5. bed and scene phrases name no sound and no mood.
"""

from __future__ import annotations

import re

from orb import freetext as ft
from orb.grammar import EVENT_ROLES

# role -> the words that only this role (and roles that are a kind of it) may say.
# Matched as r"\b(?:stem)" case-insensitively against every phrase of every
# other role. Ambiguous words (hit, drop, blast, pop, boom, run, ring) are not
# defining for anyone.
DEFINING: dict[str, str] = {
    "whoosh": r"whoosh|swoosh|swish|woosh|swipe|zips?\b",
    "impact": r"impacts?\b|braam|thud|cinematic hit|trailer hit",
    "ui_pop": r"(?:ui|bubble|button) pops?\b|blips?\b|bloops?\b|plops?\b|pick ?ups?\b|picks? up|collect sound",
    "riser": r"risers?\b|build-?up|builds? up|uplifter|rising|tension build|suspense build",
    "swell": r"swell|shimmer",
    "click": r"click|toggle",
    "bell": r"dings?\b|chim|bells?\b|ping(?!\s*-?\s*pong)|pings\b|new message sound|message comes in|email arrives"
            r"|task completes",
    "sub_drop": r"sub\b|bass\b|808|low end|deep (?:drop|boom)|rumbling drop",
    "glitch": r"glitch|stutter|error sound|broken signal|malfunction|signal breaks",
    "noise_sweep": r"sweep",
    "thunder": r"thunder|lightning|storm rumbl",
    "door_slam": r"slam|door bang|bangs shut|door shutting hard",
    "knock": r"knock(?!(?:ed|ing|s)? (?:down|over)\b)(?!s the pins)|rap on|knuckles",
    "footsteps": r"footsteps?\b|foot steps|steps\b|walk(?:s|ing)?\b(?! signal)|pacing|someone approaching|runs down",
    "water_drop": r"water drops?\b|droplets?\b|drip|drop of water|plink",
    "explosion": r"explo|kaboom|bomb|detonat|grenade|cannon",
    "bird_chirp": r"birds?\b|birdsong|songbird|sparrow|warbl|tweet",
    "crickets": r"cricket|cicada|grasshopper|insects at night|night insects|bugs chirping",
    "wave_crash": r"waves?\b|surf\b|the tide",
    "wind_gust": r"gusts?\b|rush of wind|blast of wind|windy blast",
    "splash": r"splash|plunge|kerplunk|falling in water|into a pool|hitting water|dives in|fish jumps"
              r"|thrown into the water",
    "frog": r"frog|toad|croak|ribbit",
    "owl": r"owls?\b|hoot",
    "glass_break": r"shatter|smash|(?:glass|window|cup|mug)\w* break|breaking glass|glass crash",
    "clock_tick": r"tick|wall clock|grandfather clock|stopwatch",
    "phone_ring": r"(?:phones?|telephone|landline) ring|ringing phone|ringtone|incoming call|landline|telephone",
    "keyboard_typing": r"typ(?:e|es|ing|ed)\b|keyboard|keystroke|tapping keys",
    "mouse_click": r"mouse\b",
    "camera_shutter": r"camera|shutter|photo|snapshot|picture|dslr",
    "paper_rustle": r"paper rustl|rustling paper|crumpl|page turn|pages turn|turning pages|flips? (?:a|through)"
                    r"|shuffling papers|crinkling paper|newspaper|papers rustle|unfolded",
    "cork_pop": r"cork|champagne",
    "coin_drop": r"coins? (?:drop|fall|on a|clink)|loose change|dropping change|money clinking|cash register"
                 r"|change spills",
    "metal_clang": r"clang|clank|anvil|metal hit|pipe hit|wrench|pipe falls|pot drops",
    "wood_creak": r"creak",
    "heartbeat": r"heart(?!h)|pulse",
    "applause": r"applau|clap|ovation",
    "pouring_water": r"pour|filling a glass|glass (?:being|is) filled",
    "can_opening": r"cans?\b|pop tab",
    "clock_alarm": r"alarm|kitchen timer|timer (?:beeping|goes off)",
    "punch": r"punch|fist|body blow|jab|smack|kick|hit to the face|gets hit",
    "sword_clash": r"clash|steel on steel|metal blades|blades meet|sword (?:hit|strike)",
    "gunshot": r"(?<!tape )gun(?!\s*(?:reload|cocking))|pistol|rifle|(?<!bow )(?<!arrow )(?<!tennis )shots?\b|gunfire",
    "car_horn": r"horn|honk",
    "siren": r"siren|police arrive",
    "engine": r"engine|motor(?!cycle)|a car pulls away",
    "church_bell": r"church|cathedral|chapel|temple bell|bell tower|toll",
    "fireworks": r"firework|firecracker|rockets? burst",
    "toilet_flush": r"toilet|flush|loo\b",
    "vacuum_cleaner": r"vacuum|hoover|dustbuster",
    "washing_machine": r"washing machine|washer|laundry|spin cycle|front loader",
    "brushing_teeth": r"teeth|toothbrush",
    "hooves": r"hoof|hooves|horse|gallop|trott|canter|clip clop",
    "bow_shot": r"bows?\b|arrow shot|shooting an arrow|bowstring|crossbow|archer|loosing",
    "arrow_hit": r"arrows? (?:hits?|impacts?|thunk|hitting|into|striking|lands)",
    "gun_reload": r"reload|racking|chambering|cocking",
    "shell_drop": r"shell|casing|brass",
    "sword_draw": r"sword draw|drawing a sword|unsheath|sheath|blade drawn|pulling a sword",
    "chest_open": r"chest|trunk",
    "lever_pull": r"lever",
    "body_fall": r"body (?:falls?|falling|drops?|hits)|collaps|falling to the ground|knocked down",
    "landing": r"landing",
    "doorbell": r"doorbell|door chime|front door bell|rings at the door",
    "scissors_cut": r"scissor|snip|shears|cutting paper|cuts paper|cuts out",
    "tape_pull": r"tape|taping",
    "plastic_bag_rustle": r"plastic|carrier bag|shopping bag|wrapper|bin bag|rustling bag|bag rustl|a bag\b|rummages"
                          r"|unpacks the shopping",
    "phone_vibrate": r"vibrat|silent|phone buzz|buzzing phone",
    "light_switch": r"switch|lamp|turn(?:s|ing)? (?:on|off) the lights?",
    "book_close": r"book",
    "dripping_tap": r"leak|dripping (?:tap|faucet)|(?:tap|faucet) dripping|faucet drip|drips? from a tap|won't stop dripping|drip drip",
    "tap_running": r"running tap|tap running|faucet running|from the tap|sink running|turning on the tap|in a sink"
                   r"|faucet on",
    "boiling_water": r"boil|simmer|bubbling pot|saucepan",
    "rain_on_window": r"(?:rain|raindrops|drops)\b[^,.]{0,20}\b(?:window|skylight|glass)",
    "rain_on_umbrella": r"umbrella",
    "bath_filling": r"bath(?!room)|tub\b",
    "shower": r"shower",
    "footsteps_gravel": r"gravel|walking on stones",
    "footsteps_snow": r"snow",
    "footsteps_wood": r"wooden (?:boards|deck|porch|bridge|stairs)|floorboards\b|hollow",
    "footsteps_leaves": r"leaves\b|leaf\b|forest floor",
    "footsteps_metal": r"catwalk|grate\b|metal (?:stairs|walkway)|steel (?:deck|bridge)|footsteps on metal"
                       r"|clanging footsteps",
    "footsteps_water": r"puddle|wading|wet footsteps|sloshing|walking through water|steps splashing",
    "branch_snap": r"branch|twig|stick\b",
    "rock_fall": r"rock ?falls?|falling rocks|rocks (?:tumbling|clattering)|rockslide|stones falling|debris|rubble"
                 r"|boulder",
    "fire_crackle": r"(?<!vinyl )(?<!record )crackl|ember|logs? popping|fire pops",
    "frying_sizzle": r"fr(?:y|ies|ying)\b|fryer|sizzl",
    "cutlery_clink": r"cutlery|silverware|fork|spoon|utensil|stirr",
    "chopping": r"chop(?!per)|cutting board|dicing|slicing|mincing|cleaver",
    "microwave_beep": r"microwave",
    "cup_set_down": r"set(?:s|ting)? (?:\w+ ){0,2}down|put(?:ting)? (?:\w+ ){0,2}down|is put down|placed|saucer"
                    r"|mug (?:on|lands)",
    "cabinet_close": r"cabinet|cupboard|drawer",
    "bottle_open_fizz": r"bottle (?:opening|cap|of)|soda bottle|opening a (?:soda )?bottle|bottle is opened"
                        r"|fizzy bottle",
    "car_door": r"car doors?\b|van door|out of the car",
    "car_pass": r"cars? (?:pass|going past|driving (?:past|by)|zooming past|drives past|goes by)|passing cars?",
    "bicycle_bell": r"bicycle|bike|cyclist",
    "drill": r"drill",
    "hammer_nail": r"hammer(?! drill)|nail",
    "lawn_mower": r"mow|lawn|grass cutter",
    "traffic_light_beep": r"crossing|crosswalk|pedestrian|walk signal|traffic light",
    "velcro_rip": r"velcro|hook and loop",
    "paper_tear": r"(?:tear|rip|torn)\w*[\w ]{0,12}(?:paper|page|letter|cardboard)|(?:paper|page)\w* (?:tear|rip)"
                  r"|torn paper|being torn",
    "match_strike": r"(?<!tennis )match\b|matchstick",
    "lighter_flick": r"lighter|zippo|cigarette",
    "coins_jingle": r"jingl|pocket|shak\w* coins|coins rattling",
    "basketball_bounce": r"basketball|dribbl|hoops",
    "tennis_hit": r"tennis|racket|serves?\b",
    "ping_pong": r"ping[ -]?pong|table tennis",
    "bowling_strike": r"bowl|pins\b",
    "whistle_blow": r"whistles?\b",
    "skateboard_roll": r"skat",
    "bouncing_ball": r"bounc\w* (?:a )?ball|ball\w* bounc|rubber ball|superball|ball dropped|dropping a ball",
    "helicopter": r"helicopter|chopper|rotor",
    "airplane": r"(?:air)?planes?\b|jets?\b|aircraft|airliner",
    "train": r"trains?\b|railway|carriage|tracks\b",
    "chainsaw": r"chain ?saw",
    "hand_saw": r"hand ?saw|hacksaw|sawing|saws\b",
    "insects_buzz": r"(?:fly|flies|bees?|wasps?|insects?) (?:buzz|is trapped)|buzzing (?:fly|flies|insects|bee)"
                    r"|bumblebee|wasp",
    "door_open_creak": r"door\w* (?:creak|squeal)|(?:creak\w*|squeak\w*|old) door|hinge|haunted house door|door creaks",
    "chair_scrape": r"scrap|drag\w* (?:a )?chair|chair (?:dragged|legs|squeak)|push\w* (?:back )?a chair",
    "sliding_door": r"slid",
    "bed_creak": r"bed\b|mattress|box spring",
}

# role -> roles it is a kind of: its phrases may say their defining words.
ALLOWED: dict[str, set[str]] = {
    "footsteps_gravel": {"footsteps"}, "footsteps_snow": {"footsteps"}, "footsteps_wood": {"footsteps"},
    "footsteps_leaves": {"footsteps"}, "footsteps_metal": {"footsteps", "metal_clang"},
    "footsteps_water": {"footsteps", "splash"},
    "car_door": {"door_slam", "door_open_creak", "impact"},
    "door_open_creak": {"wood_creak"}, "bed_creak": {"wood_creak"},
    "dripping_tap": {"water_drop"}, "coins_jingle": {"coin_drop"},
    "mouse_click": {"click"}, "camera_shutter": {"click"}, "lighter_flick": {"click"}, "keyboard_typing": {"click"},
    "doorbell": {"bell"}, "bicycle_bell": {"bell"}, "church_bell": {"bell"}, "microwave_beep": {"bell"},
    "arrow_hit": {"impact"}, "gun_reload": {"gunshot"}, "fireworks": {"explosion"}, "drill": {"hammer_nail"},
    "ping_pong": {"tennis_hit", "bouncing_ball"}, "basketball_bounce": {"bouncing_ball"},
    "cork_pop": {"bottle_open_fizz"},
}

_ART = re.compile(r"^(?:a|an|the|some)\s+")


def _norm(s: str) -> str:
    return _ART.sub("", " ".join(re.findall(r"[a-z0-9]+", s.lower())))


def _forms(phrase: str) -> list[str]:
    return [p for p in phrase.split("|") if p]


def _whole(word: str, text: str) -> bool:
    return re.search(r"(?<![\w-])" + re.escape(word) + r"(?![\w-])", text) is not None


def _dups(table: dict[str, list[str]]) -> list[str]:
    seen: dict[str, str] = {}
    bad = []
    for lab, phrases in table.items():
        for p in phrases:
            for f in _forms(p):
                k = _norm(f)
                if k in seen and seen[k] != lab:
                    bad.append(f"{f!r}: {seen[k]} and {lab}")
                seen.setdefault(k, lab)
    return bad


def _beds() -> dict[str, list[str]]:
    return {t: ft.TEXTURE_PLACES[t] + ft.TEXTURE_BARE[t] for t in ft.TEXTURE_PLACES}


def _scenes() -> dict[str, list[str]]:
    return {k: v[0] for k, v in ft.SCENE_PHRASES.items()}


def _counts() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for n, ws in ft.NUMBER_WORDS.items():
        out.setdefault(str(n), []).extend(ws)
    for n, ws in ft.TIMES_WORDS.items():
        out.setdefault(str(n), []).extend(ws)
    return out


_RX = {r: re.compile(r"\b(?:" + s + ")", re.I) for r, s in DEFINING.items()}


def test_every_role_has_a_defining_list():
    assert set(DEFINING) == set(ft.ROLE_PHRASES) == set(EVENT_ROLES)
    for r, s in ALLOWED.items():
        assert r in DEFINING and s <= set(DEFINING), r


def test_no_phrase_under_two_labels_of_one_kind():
    kinds = {
        "role": ft.ROLE_PHRASES, "bed": _beds(), "mood": ft.MOOD_WORDS,
        "level": {k: v[0] for k, v in ft.MODS.items()}, "length": {k: v[0] for k, v in ft.LENGTH_MODS.items()},
        "side": {k: v[0] for k, v in ft.PAN_MODS.items()}, "count": _counts(), "scene": _scenes(),
        "space": ft.SPACE_PLACES,
    }
    bad = [f"{kind}: {b}" for kind, table in kinds.items() for b in _dups(table)]
    assert not bad, "\n".join(bad)


def test_no_role_phrase_names_another_role():
    bad = []
    for role, phrases in ft.ROLE_PHRASES.items():
        ok = ALLOWED.get(role, set()) | {role}
        for p in phrases:
            for f in _forms(p):
                for other, rx in _RX.items():
                    if other not in ok and rx.search(f):
                        bad.append(f"{role}: {f!r} says {other} ({rx.search(f).group(0)!r})")
    assert not bad, "\n".join(bad)


def _said_words() -> list[tuple[str, str]]:
    out = []
    for k, (ws, _) in ft.MODS.items():
        out += [(f"level {k}", w) for w in ws]
    for k, (ws, _) in ft.LENGTH_MODS.items():
        out += [(f"length {k}", w) for w in ws]
    for k, (ws, _) in ft.PAN_MODS.items():
        out += [(f"side {k}", w) for w in ws]
    for k, ws in ft.MOOD_WORDS.items():
        out += [(f"mood {k}", w) for w in ws]
    return out


def test_role_phrases_say_no_level_length_side_or_mood():
    words = _said_words()
    bad = []
    for role, phrases in ft.ROLE_PHRASES.items():
        for p in phrases:
            for f in _forms(p):
                low = f.lower()
                bad += [f"{role}: {f!r} has {kind} word {w!r}" for kind, w in words if _whole(w, low)]
    assert not bad, "\n".join(bad)


def test_countable_phrases_say_no_count():
    counts = [w for ws in _counts().values() for w in ws] + ["one", "single", "double", "triple", "once"]
    bad = []
    for role in ft.COUNTABLE:
        for p in ft.ROLE_PHRASES[role]:
            for f in _forms(p):
                low = f.lower()
                toks = low.replace("-", " ").split()
                if any(a == b for a, b in zip(toks, toks[1:])):
                    bad.append(f"{role}: {f!r} repeats a word")
                bad += [f"{role}: {f!r} says {w!r}" for w in counts if _whole(w, low)]
    assert not bad, "\n".join(bad)


def test_bed_and_scene_phrases_name_no_sound_and_no_mood():
    moods = [(k, w) for k, ws in ft.MOOD_WORDS.items() for w in ws]
    bad = []
    for kind, table in (("bed", _beds()), ("scene", _scenes())):
        for lab, phrases in table.items():
            for p in phrases:
                low = p.lower()
                if kind == "bed":
                    bad += [f"bed {lab}: {p!r} says {r}" for r, rx in _RX.items() if rx.search(low)]
                bad += [f"{kind} {lab}: {p!r} has mood word {w!r} ({m})" for m, w in moods if _whole(w, low)]
    assert not bad, "\n".join(bad)


def test_the_stems_catch_the_phrases_the_audit_moved():
    # phrases the 1a audit took out, with the role whose word they say
    moved = {"car door slam": "door_slam", "a car zooming past": "car_pass", "tick": "clock_tick",
             "dripping faucet": "dripping_tap", "creaking door": "door_open_creak", "jingling coins": "coins_jingle",
             "seagulls": None, "ding-dong": None, "switch click": "light_switch", "slam hit": "door_slam",
             "an arrow flying by": None, "rising sweep": "riser", "noise riser": "riser"}
    for phrase, role in moved.items():
        if role:
            assert _RX[role].search(phrase), (phrase, role)
    assert _whole("big", "big hit") and not _whole("big", "bigger")
    assert _whole("in the distance", "a bell in the distance")
    assert not _RX["heartbeat"].search("by the hearth") and not _RX["gunshot"].search("tape gun")


# A horse's voice names the animal whose hooves ORB has; `orb.unknowns` reads
# "neighing" as "horse voice" with no closest sound, so it still adds nothing.
UNSUPPORTED_OK = {("a horse neighing", "hooves")}


def test_unsupported_mentions_name_no_sound():
    bad = [f"{x!r} says {r}" for x in ft.UNSUPPORTED for r, rx in _RX.items()
           if rx.search(x) and (x, r) not in UNSUPPORTED_OK]
    assert not bad, "\n".join(bad)
