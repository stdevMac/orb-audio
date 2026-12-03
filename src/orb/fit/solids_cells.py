"""Curated clip lists of the solids engine: which open recordings stand for
which object and which action.

The class labels of the reference slice are noisy ("metal_hit" holds taps,
thuds and wood), so nothing here is selected by class alone. A cell is a rule
over a clip's own words (title and uploader tags): every pattern of `all`
must match, no pattern of `none` may ("L:" / "!L:" test an FSD50K label). The rules were written by
reading the matching titles, pack by pack; `scripts/fit_solids.py curate`
resolves them against the manifest and freezes the result (clip ids only) in
`solids_clips.json`, which is what the fits and the proof read.

Offline only (the renderer never imports this).
"""

from __future__ import annotations

import json
import os
import re

from . import library, pack

FROZEN = os.path.join(os.path.dirname(__file__), "solids_clips.json")

# -- objects: single contacts on one object ----------------------------------------
# name -> (material, object, nominal size in m, all, none)
OBJECTS: dict[str, tuple] = {
    "wood_door": ("wood", "door", 0.9, [r"knock", r"door"],
                  r"metal|iron|glass|car\b|garage|window|creak|open|bell|ring|muffled|wood_knocks"),
    "wood_table": ("wood", "table", 0.6,
                   [r"desk thud|tapping on desk|wood pat|tapping wood|hit on wood|thud-dry|pencil tap on table"
                    r"|body_impact_wood|hit - wooden \d"], r"muffled|spoon"),
    "wood_plank": ("wood", "plank", 0.3, [r"clatter wood|wood on wood|falling logs|wooden spoon - dropped|wood_knocks"],
                   r"plastic|rhythm|muffled|chop"),
    "wood_box": ("wood", "box", 0.4, [r"drawer|cupboard|cabinet", r"close|shut|slam"],
                 r"metal|fridge|squeak|creak|open|cutlery|glass|rattl|roll|file|office"),
    "metal_sheet": ("metal", "sheet", 0.4,
                    [r"bs_hit|steel_sheet|metal_plate_falling|bump against metal plate|sheet metal|metal sheet"], r"scrap"),
    "metal_bar": ("metal", "bar", 0.5,
                  [r"anvil|metal pipe|radiator|crowbar|steel_on_steel|iron bar|metal bar|metal rod|wrench.*drop"],
                  r"drill|forging hot|wrenching|grind|scrap"),
    "metal_small": ("metal", "small", 0.05,
                    [r"cutlery-\d|knife\d\.wav|littlespoon|small metal object|metalfoley|knife_drop|fork\d\.wav|spoon\d\.wav"],
                    r"scrap|sharpen"),
    "metal_can": ("metal", "can", 0.12, [r"cokecan|aluminumcan|aluminum can \d|tin can|empty can", r"!L:crushing"],
                  r"open|fizz|smash"),
    "metal_pan": ("metal", "pan", 0.25, [r"pan hit|\bpot\d|pan_\d|knife hitting pan|\blid\d|deckel|pots and pans clatter"],
                  r"water|boil|whistle"),
    "glass_bottle": ("glass", "bottle", 0.25, [r"bottle", r"clink|ting|ding|hit|bump|chink|tinkl|clank"],
                     r"water|pour|plastic|open|break|smash|shatter|roll|liquid|fizz|cork|crush|pill|blow|caps|hand clap|bag"),
    "glass_cup": ("glass", "cup", 0.08, [r"glass", r"clink|toast|ting|ping|tap|cheers|hit|resonate|ding|bell"],
                  r"bottle|break|smash|shatter|water|pour|window|pane|scrap|coin|ice|marble|pen\b|step|thud|speech|party"
                  r"|ornament|hammer|plastic|metal-glasses|bell\d|cowbell|sliding|dishes"),
    "glass_pane": ("glass", "pane", 0.8, [r"window|pane\b|glass door|glass table", r"knock|tap|hit|bang"],
                   r"break|smash|shatter|car\b|rain|nails|lcd|pen\b|bird"),
    "ceramic_cup": ("ceramic", "cup", 0.08, [r"cup|mug|teacup", r"ceramic|porcelain|china|clink|clank|hit|cling"],
                    r"plastic|pour|drink|sip|machine|stir|drag|water|paper|break|smash|glass|wood|shoot"),
    "ceramic_plate": ("ceramic", "plate", 0.25,
                      [r"plate|dish|bowl|crockery|platos", r"ceramic|porcelain|china|clink|clatter|clank|impact"],
                      r"plastic|metal|wash|water|break|coin|glass|paper|smash|sink|wagon|tupperware|wood|cup|tiles"),
    "ceramic_tile": ("ceramic", "tile", 0.2, [r"bathroom_tiles|ceramic tile"],
                     r"step|walk|shoe|chair|water"),
    "stone": ("stone", "block", 0.2,
              [r"stone|rock\b|rocks\b|concrete|brick|pebble|cobble",
               r"hit|impact|drop|clack|knock|fall|throw|thump|smash|slam|hammer"],
              r"water|splash|music|guitar|step|walk|steel|nut_gun|drill|metallic|coin|glass|explos|firework|lego|skate"
              r"|bottle|wave|jack|demolition|picking|collision"),
    "plastic_hard": ("plastic", "block", 0.08,
                     [r"lego 0[1245]|heavy_impact_plastic|tapping plastic|soft-plastic-pings|plastic reverb claps"
                      r"|plastic.*(hit|knock|tap|click|drop)"],
                     r"bag|wrap|crumpl|crinkl|sack|bottle|cup|steel|squeak|water|crush|keyboard|metal|tape|ratchet|wood"),
    "plastic_hollow": ("plastic", "container", 0.2,
                       [r"plastic|tupperware", r"bottle|cup|container|bucket|tub\b|box|jug|bin\b|lid",
                        r"hit|drop|tap|knock|fall|place|put|close|thud|bounce|kick"],
                       r"water|pour|crush|crumpl|crunch|scrunch|squeak|creak|pill|liquid|crinkl|tape|zip|scrap|glass|cutlery"),
    "cardboard_box": ("cardboard", "box", 0.4, [r"cardboardboxes|shower box|dropping a box|cardboard.*(hit|thump|thud|drop)"],
                      r"tear|rip|tape|cut"),
    "rubber_ball": ("rubber", "ball", 0.07, [r"ball\b|basketball|ping.?pong|tennis ball|rubber", r"bounc|drop|dribbl"],
                    r"foot|soccer|crowd|pen\b|balloon|band|pinball|shoe|step"),
    "coin": ("metal", "coin", 0.024, [r"coin|quarter|dime|penny"],
             r"slot|machine|jar|purse|roll|spin|cloth|bag|pocket|count|jingl|shak|bowl|caps|coins_(few|several|many)|pour"
             r"|pot\b|can\b|glass|water|vending|sack|handl|rattl"),
    "keys": ("metal", "keys", 0.06, [r"keys? 0\d|keys_\d-single|keys_catched|pick up key|found keys|keys.*(drop|hit|fall)"],
             r"keyboard|piano|typing|lock|door|car\b|money|moving|jangling"),
    "marble": ("glass", "marble", 0.016, [r"\bmd\d\d\.aif|marble.*drop"], r"knife|step|foot"),
    "ice_cube": ("ice", "cube", 0.03, [r"\bice\b", r"cube|dropped in glass|in glass|drop glass"],
                 r"cream|skat|step|blend|pour|water|soda|shak|tray|crack|break|sink|bottle"),
}

# -- actions: recordings of a whole contact schedule ---------------------------------
# name -> (action, material, object, all, none)
ACTIONS: dict[str, tuple] = {
    "drop_coin": ("drop", "metal", "coin", [r"coin|quarter|dime", r"drop|fall|bounc|hits ground|on table|on desk"],
                  r"slot|machine|jar|purse|roll|spin|cloth|bag|pocket|count|jingl|shak|bowl|caps|coins_|pour|pot\b|can\b"
                  r"|glass|water|vending|coins\b|dimes"),
    "drop_cutlery": ("drop", "metal", "small",
                     [r"dropping a metal spoon|small metal object fall|knife_drop|spoon.*(drop|fall)|fork.*(drop|fall)"
                      r"|cutlery.*(drop|fall)|knife.*(drop|fall)"], r"plastic|water|wooden|wood-bowl"),
    "drop_plank": ("drop", "wood", "plank", [r"clatter wood|falling logs"], r"saw|tree|couch|coin|glass|door|chop"),
    "drop_bottle": ("drop", "glass", "bottle", [r"bottle", r"fall|drop|floor|hitting a table"],
                    r"plastic|water|break|smash|shatter|roll|cap|lid|pill|clinking"),
    "drop_marble": ("drop", "glass", "marble", [r"\bmd\d\d\.aif|marble.*drop"], r"knife|step"),
    "spin_coin": ("spin", "metal", "coin", [r"coin|quarter|dime", r"spin|wobbl|rolling|roll\b"], r"slot|machine|coins\b"),
    "roll_bottle": ("roll", "glass", "bottle", [r"bottle", r"roll"], r"plug|water|tape|clink"),
    "roll_wheel": ("roll", "plastic", "wheel", [r"skateboard|longboard", r"roll|rolling|pass|ride|riding"],
                   r"trick|ollie|flip|grind|crowd|park|slide|land|jump|creak|hit"),
    "scrape_wood": ("scrape", "wood", "plank", [r"wood_scrap|chair.*(slide|scrape|drag)|wood.*(scrap|drag)|chaise_glisse"],
                    r"saw|sand|glass|metal"),
    "scrape_metal": ("scrape", "metal", "sheet",
                     [r"metallic_scraping|metal.*scrap|scrap.*metal|steel_disk_scraping|fork scraping|rock on a metal"],
                     r"sharpen|plastic_cup|plastic cup|file can|grinder|tin tap"),
    "scrape_glass": ("scrape", "glass", "pane", [r"glass", r"scrap|scratch"], r"drawer|break|smash|shatter|plug|door|sword|squeak"),
    "scrape_stone": ("scrape", "stone", "block", [r"rockscrape|stone.*(scrap|drag|grind)|rock.*(scrap|drag)|brick.*(scrap|drag)"
                                                  r"|concrete.*(scrap|drag)"], r"metal|steel|water"),
    "rattle_keys": ("rattle", "metal", "keys", [r"\bkeys\b|keychain|keyring", r"jingl|jangl|shak|rattl|rustl"],
                    r"keyboard|piano|typing|lock|door|car\b|pick|drop"),
    "rattle_coins": ("rattle", "metal", "coin", [r"coins|change\b", r"jingl|shak|rattl|pocket|handl|in hand|clink"],
                     r"slot|machine|drop|pour|caps|fall"),
    "rattle_pills": ("rattle", "plastic", "container",
                     [r"pill|mints|jelly beans|prescription|tic.?tac|sweetarts|lego 0[9]|candy", r"shak|rattl|shook"],
                     r"water|pour"),
    "rattle_can": ("rattle", "metal", "can", [r"spray.?can|spraycan|aerosol", r"rattl|shak"], r"spraying|hiss"),
    "break_glass": ("break", "glass", "cup", [r"glass", r"break|smash|shatter"],
                    r"window|windshield|car\b|bottle|ice|step|walk|sweep|debris|crunch|speech|music|loop|door|scream|egg|fork|gun"
                    r"|cup|plate|ceramic|lightbulb"),
    "break_bottle": ("break", "glass", "bottle", [r"bottle", r"break|smash|shatter"], r"plastic|water|ice|step|sweep"),
    "break_ceramic": ("break", "ceramic", "plate", [r"plate|cup|mug|dish|ceramic|porcelain|china|pottery|vase",
                                                    r"break|smash|shatter"], r"water|plastic|step|stir|eat"),
    "break_wood": ("break", "wood", "plank", [r"stick snap|twig|branch|wood.*(snap|break|crack)|snap.*wood|wood crack"],
                   r"fire|step|walk|tree fall|chop|saw|ice|glass|bone|knuckle|whip|tearing|creak|rotten"),
    "break_ice": ("break", "ice", "cube", [r"\bice\b", r"crack|break|snap"], r"blend|step|cream|skat|glass|water|bone"),
    "crush_can": ("crush", "metal", "can", [r"\bcan\b|cans\b|cokecan|cansmash", r"crush|crunch|smash|crumpl"],
                  r"trash|garbage|water|plastic|step|bottle"),
    "crush_bottle": ("crush", "plastic", "container", [r"plastic", r"bottle|cup", r"crush|crunch|scrunch|squash"],
                     r"water|bag|glass"),
    "creak_wood": ("creak", "wood", "plank", [r"creak|squeak", r"wood|floor|chair|stair|board|ship|bed"],
                   r"door|toy|shoe|mouse|bird|skate|metal|spring|balloon|plastic|rubber|step|walk|hinge|gate|tearing|scrap"
                   r"|glisse"),
    "squeak_rub": ("squeak", "plastic", "block", [r"squeak", r"plastic|balloon|rubber|rub\b|styrofoam|glass|finger"],
                   r"toy|shoe|mouse|bird|door|duck|wheel|tap\b|faucet|footstep|cork|crack|slam|window"),
}

DROP_IDS: tuple[str, ...] = ()  # clips read and rejected by hand, any cell
# rejected by hand in one cell only (a plain drop filed under "spin", a spin under "rattle", ...)
REJECT: dict[str, tuple[str, ...]] = {
    "spin_coin": ("174080", "17501", "257346", "257347", "63522", "63523", "63524"),
    "rattle_coins": ("141708",),
    "glass_bottle": ("160674", "161680"),
    "scrape_glass": ("416285",),
}


def words(clip: dict, info: dict) -> str:
    t = info.get(str(clip["id"]), {})
    return (clip.get("title", "") + " | " + " ".join(t.get("tags", ()))).lower()


def _hit(p: str, text: str, labels: str) -> bool:
    """One `all` pattern: plain = the words; "L:" = an FSD50K label; "!L:" = no such label."""
    if p.startswith("!L:"):
        return not re.search(p[3:], labels)
    if p.startswith("L:"):
        return bool(re.search(p[2:], labels))
    return bool(re.search(p, text))


def _info(refs: str) -> dict:
    out: dict = {}
    for f in ("dev_clips_info_FSD50K.json", "eval_clips_info_FSD50K.json"):
        p = os.path.join(refs, "FSD50K.metadata", f)
        if os.path.exists(p):
            with open(p) as fh:
                out.update(json.load(fh))
    return out


def resolve(refs: str = library.REFS) -> dict[str, list[str]]:
    """{cell: clip ids} from the rules, open licences and downloaded clips only."""
    man = [c for c in library.manifest(refs) if c["license"] in pack.OPEN_LICENCES
           and os.path.exists(os.path.join(refs, "clips", f"{c['id']}.wav")) and str(c["id"]) not in DROP_IDS]
    info = _info(refs)
    text = {str(c["id"]): words(c, info) for c in man}
    labs = {str(c["id"]): " ".join(c.get("labels", ())).lower() for c in man}
    out: dict[str, list[str]] = {}
    for table, k in ((OBJECTS, 3), (ACTIONS, 3)):
        for name, row in table.items():
            inc, exc = row[k], row[k + 1]
            out[name] = sorted(i for i, t in text.items() if all(_hit(p, t, labs[i]) for p in inc) and not re.search(exc, t)
                           and i not in REJECT.get(name, ()))
    return out


def freeze(refs: str = library.REFS) -> dict[str, list[str]]:
    cells = resolve(refs)
    with open(FROZEN, "w") as fh:
        fh.write("{\n" + ",\n".join(f' "{k}": {json.dumps(v)}' for k, v in cells.items()) + "\n}\n")
    return cells


def frozen() -> dict[str, list[str]]:
    with open(FROZEN) as fh:
        return json.load(fh)


def cell_clips(name: str, refs: str = library.REFS, man: list[dict] | None = None, split: str = "all") -> list[dict]:
    """The clips of a cell. split: "train" (never held out), "held" or "all"."""
    ids = set(frozen().get(name, ()))
    out = []
    for c in man if man is not None else library.manifest(refs):
        i = str(c["id"])
        if i not in ids:
            continue
        h = library.held_out(i)
        if split == "all" or (split == "held") == h:
            out.append({**c, "path": os.path.join(refs, "clips", f"{i}.wav")})
    return sorted(out, key=lambda c: str(c["id"]))
