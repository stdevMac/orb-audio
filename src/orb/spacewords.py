"""Where a prompt says the sound is: "in a cathedral", "down the hall", "far away".

The planner's vocabulary has no token for a space or a distance yet, so the
prompt path reads them with rules: `read_space` takes the place and the
distance words out of a free-text prompt before planning, and `apply_space`
writes them into the planned Spec (`Spec.space`, `SpecEvent.distance`).

Only a *place* turns the room on. A bare "distant thunder" with no place is
left to the planner, which learned it as -10 dB, exactly as before. With a
place, the distance words are taken out of the text (so the planner does not
turn the event down as well) and become metres.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

from .grammar import NO_SPACE, SPACES, Spec
from .semantics import OBJECTS

_ADJ = r"(?:(?:big|large|huge|vast|small|tiny|little|empty|old|long|narrow|dark|quiet|stone|tiled?|concrete|wooden|damp|busy|open|dense|deep|underground|parked|moving|public|school|office|hotel|concert|sports|city|town|back|side|road|railway|train|subway|pine|rain) ){0,2}"
# The article is optional ("in old house"), except before a noun that is also a
# common other word ("carved in wood", "in mine", "in plain sight"): see _NEEDS_DET.
_DET = r"(?:a|an|the|my|our|some|this|that|his|her|their)\s+"
_IN_P = r"\b(?:in|inside|into|within|across|through|from inside|from)\s+(?:of\s+)?"
_AT_P = r"\b(?:in|inside|on|into|within|across|through|along|down)\s+"
_NEAR_P = r"\b(?:in|inside|on|at|by|near|beside|next\s+to|along|across|down|through|out\s+in|from)\s+"
# LABELLING 16 C7: a place noun that modifies a thing noun is not a place ("the kitchen
# table", "a garage door"), and a toy is a thing ("a toy kitchen"). A floor, tiles or a
# court name the room ("on the bathroom floor"), so they are not in this list.
_THINGS = sorted({o for o in OBJECTS if o not in ("tile", "can", "block", "bar")} | {
    "counter", "countertop", "sink", "faucet", "tap", "timer", "clock", "light", "lamp", "bell", "horn", "alarm",
    "window", "shelf", "bench", "fan", "radio", "tv", "phone", "toilet", "mirror", "oven", "fridge", "stove",
    "kettle", "microwave", "dishwasher", "appliance", "knife", "utensil", "toy", "scale", "mat", "rug", "curtain",
    "sign", "drain", "printer", "coat", "music", "song", "theme", "game", "level", "soundtrack"})
_GUARD = r"(?!\s+(?:" + "|".join(_THINGS) + r")(?:es|s)?\b)"
_NOTOY = r"(?<!\btoy )"
_NEEDS_DET = ("wood", "mine", "plain", "bath", "booth", "square", "park", "bar", "home", "flat", "studio", "field",
              "lab", "den", "station", "road", "town", "city", "hall", "room", "house", "office", "trail", "deck")
OUTDOOR_SPACES = ("street", "forest", "field")


def _nouns(alts: str) -> str:
    return _NOTOY + r"(?:" + alts + r")\b" + _GUARD


def _place(prep: str, alts: str) -> str:
    """prep + optional article + up to two table adjectives + a place noun (C7 guard); the
    nouns in _NEEDS_DET only after an article."""
    words = alts.split("|")
    bare = "|".join(w for w in words if w not in _NEEDS_DET)
    det = "|".join(w for w in words if w in _NEEDS_DET)
    out = []
    if bare:
        out.append(prep + r"(?:" + _DET + r")?" + _ADJ + _nouns(bare))
    if det:
        out.append(prep + _DET + _ADJ + _nouns(det))
    return "|".join(out)


def _loose(prep: str, alts: str) -> str:
    """prep + an article + any one or two words + a place noun: "in a reactor room"."""
    return prep + _DET + r"(?:[a-z'-]+\s+){1,2}?" + _nouns(alts)


# Place nouns per space, from an inventory written without any evaluation row:
# the examples of LABELLING 15.6, the bed glosses of LABELLING section 10 and the
# generator's phrase tables (`freetext.TEXTURE_PLACES`, `freetext.SPACE_PLACES`).
# docs/internal/read-space-results.md has the inventory and the measurement.
_N = {
    "corridor": r"hallway|corridor|passage|passageway",
    "stairwell": r"stairwell|staircase|stairway|stair\s+well",
    "cathedral": r"cathedral|church|chapel|basilica|abbey|temple|mosque",
    "hall": r"hall|auditorium|gym|gymnasium|warehouse|hangar|ballroom|theatre|theater|arena|atrium|lobby",
    "bathroom": r"bathroom|shower|restroom|washroom|bath",
    "kitchen": r"kitchen",
    "closet": r"closet|wardrobe|cupboard|pantry|phone\s+booth|booth",
    "tunnel": r"tunnel|underpass|subway|sewer|culvert",
    "cave": r"cave|cavern|grotto|mine",
    "living_room": r"living\s+room|bedroom|room|office|apartment|flat|house|home|studio|classroom|library",
    "street": r"street|alley|alleyway|avenue|courtyard|square|plaza",
    "forest": r"forest|woods|wood|jungle|rainforest|grove",
    "field": r"field|meadow|desert|plain|prairie|pasture|park|garden|yard|backyard|beach|hilltop|valley",
}
# New nouns from the inventory (each kept in the planner's text: most carry a bed).
_NEW = {
    "hall": r"garage|workshop|factory|mall|train\s+station|railway\s+station|bus\s+station",  # 15.6; glosses
    "living_room": r"lab|laboratory|cafe|café|restaurant|diner|bar|den|(?<!plane )cabin",  # glosses lab, cafe; TEXTURE_PLACES
    "car": r"(?:air)?plane\s+cabin|cockpit|train\s+carriage",  # the airplane cabin and train carriage glosses
    "cave": r"dungeon|crypt|tomb",  # the drone gloss
    "street": r"city|town|intersection|junction|road|highway|bus\s+stop",  # city_hum, traffic, rain places
    "forest": r"swamp|trail|clearing",  # night and forest places
    "field": r"hill|mountain|cliff|rooftop|countryside|campsite|picnic|graveyard|pond|river|riverside|brook|creek"
             r"|waterfall|shore|coast|seaside|pier|harbou?r|lighthouse|ship\s+deck",  # wind, ocean, stream, night places
}
# A bare place noun with no preposition ("empty warehouse, a door slams"): indoor nouns only,
# with the C7 guard. Not "room", "home", "house", "library" or "shower" (room tone, a sound
# library, house music, a shower running).
_BARE = {
    "corridor": r"hallway|corridor", "stairwell": r"stairwell|staircase",
    "cathedral": r"cathedral", "hall": r"auditorium|gymnasium|gym|warehouse|hangar|ballroom|lobby|garage"
    r"|workshop|factory|mall", "bathroom": r"bathroom|restroom", "kitchen": r"kitchen", "closet": r"closet|pantry",
    "tunnel": r"tunnel|sewer|underpass", "cave": r"cave|cavern",
    "living_room": r"living\s+room|bedroom|office|classroom|cafe|café|restaurant|diner|laboratory",
}
_ROOMS = {s: "|".join(x for x in (_N.get(s), _NEW.get(s)) if x) for s in (*_N, *_NEW) if s not in OUTDOOR_SPACES}

# (space, pattern, keep the words for the planner, distance in metres or None).
# The first match wins. Places with a bed or scene of their own (a forest, a
# street) stay in the text: the planner knows what else is heard there.
#
# Two rule sets. LEGACY is the table the template generator's labels were made with
# (`freetext.label`, the v10 digest in tests/test_freetext_modes.py), the phrase checks
# and the natural-prompt checks: it is frozen, byte for byte. V2 is the prompt path's
# (`api`): LEGACY plus the inventory nouns, the optional article, the C7 guard, the floor,
# the relative places and the bare indoor nouns. The planner has no space token, so the
# two can differ without the planner seeing it.
_IN_LEGACY = r"\b(?:in|inside|into|within|across|through|from inside|from)\s+(?:of\s+)?(?:a|an|the|my|our|some)\s+" + _ADJ
_AT_LEGACY = r"\b(?:in|inside|on|into|within|across|through|along|down)\s+(?:a|an|the|my|our|some)\s+" + _ADJ
_PLACES_LEGACY: list[tuple[str, str, bool, float | None]] = [
    ("next_room", r"\b(?:in|from|coming from)\s+(?:the|a|an)\s+(?:next|other|adjacent|adjoining|neighbou?ring)\s+(?:room|apartment|flat)\b"
                  r"|\bnext\s+door\b|\bthrough\s+(?:the|a)\s+(?:thin\s+)?walls?\b|\bbehind\s+(?:a|the)\s+(?:closed\s+)?(?:door|wall)\b"
                  r"|\b(?:from\s+)?(?:upstairs|downstairs)\b", False, None),
    ("corridor", r"\b(?:from\s+)?(?:down|up|along)\s+(?:the|a)\s+(?:long\s+)?(?:hall|hallway|corridor)\b", False, 9.0),
    ("corridor", _IN_LEGACY + r"(?:hallway|corridor|passage(?:way)?)\b", False, None),
    ("stairwell", _IN_LEGACY + r"(?:stairwell|staircase|stairway|stair\s+well)\b|\bon\s+the\s+stairs\b", False, None),
    ("cathedral", _IN_LEGACY + r"(?:cathedral|church|chapel|basilica|abbey|temple|mosque)\b(?!\s+bell)", False, None),
    ("hall", _IN_LEGACY + r"(?:hall|auditorium|gym|gymnasium|warehouse|hangar|ballroom|theatre|theater|arena|atrium|lobby)\b", False, None),
    ("bathroom", _IN_LEGACY + r"(?:bathroom|shower|restroom|washroom|bath)\b", False, None),
    ("kitchen", _IN_LEGACY + r"kitchen\b", True, None),
    ("closet", _IN_LEGACY + r"(?:closet|wardrobe|cupboard|pantry|phone\s+booth|booth)\b", False, None),
    ("tunnel", _IN_LEGACY + r"(?:tunnel|underpass|subway|sewer|culvert)\b", False, None),
    ("cave", _IN_LEGACY + r"(?:cave|cavern|grotto|mine)\b", True, None),
    ("car", r"\b(?:in|inside|from inside)\s+(?:of\s+)?(?:a|an|the|my|our)\s+" + _ADJ
            + r"(?:car|truck|van|taxi|cab|vehicle)\b(?!\s+(?:park|horn|wash|crash|door|engine|alarm))", False, None),
    ("living_room", _IN_LEGACY + r"(?:living\s+room|bedroom|room|office|apartment|flat|house|home|studio|classroom|library)\b"
                    r"|\bindoors\b", False, None),
    ("street", _AT_LEGACY + r"(?:street|alley|alleyway|avenue|courtyard|square|plaza)\b|\bdowntown\b", True, None),
    ("forest", _AT_LEGACY + r"(?:forest|woods|wood|jungle|rainforest|grove)\b", True, None),
    ("field", _AT_LEGACY + r"(?:field|meadow|desert|plain|prairie|pasture|park|garden|yard|backyard|beach|hilltop|valley)\b"
              r"|\b(?:outside|outdoors|out\s+in\s+the\s+open|in\s+the\s+open(?:\s+air)?)\b", True, None),
]
_PLACES_V2: list[tuple[str, str, bool, float | None]] = [
    ("next_room", r"\b(?:in|from|coming from)\s+(?:the|a|an)\s+(?:next|other|adjacent|adjoining|neighbou?ring)\s+(?:room|apartment|flat)\b"
                  r"|\bnext\s+door\b|\bthrough\s+(?:the|a)\s+(?:thin\s+)?walls?\b|\bbehind\s+(?:a|the)\s+(?:closed\s+)?(?:door|wall)\b"
                  r"|\b(?:from\s+)?(?:upstairs|downstairs)\b"
                  # 16 C13: relative places
                  r"|\b(?:a\s+few|two|three|four|several|\d+)\s+rooms?\s+away\b|\b(?:in|from)\s+another\s+room\b"
                  r"|\bthrough\s+(?:a|the)\s+(?:closed\s+|shut\s+)?window\b|\b(?:in|behind)\s+the\s+walls\b|\b(?:inside|within)\s+the\s+walls?\b",
     False, None),
    ("corridor", r"\b(?:from\s+)?(?:down|up|along)\s+(?:the|a)\s+(?:long\s+)?(?:hall|hallway|corridor)\b", False, 9.0),
    ("corridor", _place(_IN_P, _N["corridor"]), False, None),
    ("stairwell", _place(_IN_P, _N["stairwell"]) + r"|\bon\s+(?:the\s+)?stairs\b", False, None),
    ("cathedral", _place(_IN_P, _N["cathedral"]), False, None),
    ("hall", _place(_IN_P, _N["hall"]), False, None),
    ("bathroom", _place(_IN_P, _N["bathroom"]), False, None),
    ("kitchen", _place(_IN_P, _N["kitchen"]), True, None),
    ("closet", _place(_IN_P, _N["closet"]), False, None),
    ("tunnel", _place(_IN_P, _N["tunnel"]), False, None),
    ("cave", _place(_IN_P, _N["cave"]), True, None),
    ("car", r"\b(?:in|inside|from inside)\s+(?:of\s+)?(?:a|an|the|my|our)\s+" + _ADJ
            + r"(?:car|truck|van|taxi|cab|vehicle)\b(?!\s+(?:park|horn|wash|crash|door|engine|alarm))", False, None),
    ("living_room", _place(_IN_P, _N["living_room"]) + r"|\bindoors\b", False, None),
    ("street", _place(_AT_P, _N["street"]) + r"|\bdowntown\b", True, None),
    ("forest", _place(_AT_P, _N["forest"]), True, None),
    ("field", _place(_AT_P, _N["field"])
              + r"|\b(?:outside|outdoors|out\s+in\s+the\s+open|in\s+the\s+open(?:\s+air)?)\b", True, None),
    # new nouns of the inventory
    *[(s, _place(_NEAR_P if s in OUTDOOR_SPACES else _IN_P, a), True, None) for s, a in _NEW.items()],
    # "on the bathroom floor", "on a gym floor": the floor names the room
    *[(s, r"\bon\s+(?:" + _DET + r")?(?:[a-z'-]+\s+){0,2}?" + _NOTOY + r"(?:" + a + r")\s+(?:floor|floorboards|tiles?|court)\b",
       True, None) for s, a in _ROOMS.items()],
    # an article and any one or two words before the noun: "in a reactor room", "in an old stone church"
    *[(s, _loose(_NEAR_P if s in OUTDOOR_SPACES else _IN_P, "|".join(x for x in (_N.get(s), _NEW.get(s)) if x)), True, None)
      for s in (*_N, *[k for k in _NEW if k not in _N])],
    # a bare place noun
    *[(s, r"(?<![\w-])(?<!like a )(?<!like an )(?<!like the )" + _nouns(a), True, None) for s, a in _BARE.items()],
]
LEGACY_RULES, V2_RULES = "legacy", "v2"
_COMPILED = {LEGACY_RULES: [(s, re.compile(p, re.I), keep, d) for s, p, keep, d in _PLACES_LEGACY],
             V2_RULES: [(s, re.compile(p, re.I), keep, d) for s, p, keep, d in _PLACES_V2]}
_PLACES = _PLACES_LEGACY  # the name other modules and tests know

# Distance words -> a multiple of the space's default distance (indoors) or
# metres (outdoors). "close" and "near" alone are not here: "door close".
_VERY_FAR = re.compile(r"\b(?:very|really|so|way)\s+(?:far(?:\s+(?:away|off))?|distant)\b|\b(?:far\s+)?in\s+the\s+(?:far\s+)?distance\b"
                       r"|\bfrom\s+afar\b|\bfar\s+far\s+away\b|\bmiles?\s+away\b|\bon\s+the\s+horizon\b", re.I)
_FAR = re.compile(r"\b(?:far\s+away|far\s+off|far-off|faraway|far|distant|distantly|from\s+a\s+distance|at\s+a\s+distance"
                  r"|a\s+long\s+way\s+(?:off|away)|remote|across\s+the\s+(?:room|hall|street|field|way))\b", re.I)
_NEAR = re.compile(r"\b(?:nearby|near\s+by|close\s+by|close\s+up|close-up|up\s+close|very\s+close|right\s+(?:here|beside\s+me|next\s+to\s+me)"
                   r"|next\s+to\s+me|beside\s+me|at\s+arm'?s\s+length)\b", re.I)
_METRES = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:m|metres?|meters?)\s+(?:away|off)\b", re.I)
_CLAUSE = re.compile(r",|;|\.|\bthen\b|\band\b|\bwhile\b|\bfollowed\s+by\b|\bafter\s+that\b", re.I)
OUTDOOR = ("street", "forest", "field")
FAR, VERY_FAR, NEAR = "far", "very far", "near"


@dataclass
class SpaceHint:
    """What the prompt said about the place: read by `apply_space`."""

    space: str = NO_SPACE
    phrase: str = ""  # the words that named the place
    distance: float | None = None  # metres for every event (the place implies it: "down the hall")
    # (clause text, "far" | "very far" | "near" | metres)
    ranges: list[tuple[str, str | float]] = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.space != NO_SPACE

    def to_dict(self) -> dict:
        return {"space": self.space, "phrase": self.phrase,
                "ranges": [r if isinstance(r, str) else float(r) for _, r in self.ranges]}


def _tidy(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,;.])", r"\1", text)
    text = re.sub(r"([,;])(?:\s*[,;])+", r"\1", text)
    return text.strip(" ,;")


def read_space(text: str, rules: str = LEGACY_RULES) -> tuple[str, SpaceHint]:
    """Prompt -> (the prompt for the planner, what it said about place and distance).

    With no place in the prompt the text comes back untouched and the hint is
    empty (falsy). `rules`: LEGACY_RULES (the generator's, frozen) or V2_RULES (the
    prompt path's; docs/internal/read-space-results.md)."""
    for name, rx, keep, dist in _COMPILED[rules]:
        m = rx.search(text)
        if m is None:
            continue
        hint = SpaceHint(space=name, phrase=m.group(0).strip(), distance=dist)
        out = text if keep else text[: m.start()] + " " + text[m.end():]
        # Distance words, clause by clause, on the text without the place.
        pieces = []
        for clause in _CLAUSE.split(out):
            for rx_d, label in ((_METRES, None), (_VERY_FAR, VERY_FAR), (_FAR, FAR), (_NEAR, NEAR)):
                md = rx_d.search(clause)
                if md is not None:
                    hint.ranges.append((rx_d.sub(" ", clause), float(md.group(1)) if label is None else label))
                    break
            pieces.append(clause)
        for rx_d in (_METRES, _VERY_FAR, _FAR, _NEAR):
            out = rx_d.sub(" ", out)
        out = _tidy(out)
        # A prompt that was only a place ("in a cathedral") keeps its words.
        return (out or text), hint
    return text, SpaceHint()


def metres(space: str, label: str | float) -> float:
    """A distance word in a space -> metres."""
    from .render.space import default_distance  # numpy only

    if not isinstance(label, str):
        return float(label)
    d0 = default_distance(space)
    if space in OUTDOOR:
        return {FAR: 32.0, VERY_FAR: 64.0, NEAR: 2.0}[label]
    return {FAR: 4.0 * d0, VERY_FAR: 8.0 * d0, NEAR: max(0.5 * d0, 0.5)}[label]


def _role_words(role: str) -> list[str]:
    words = [role.replace("_", " ")] + role.split("_")
    try:
        from .freetext import ROLE_PHRASES  # the planner's own lexicon

        for p in ROLE_PHRASES.get(role, ()):
            words += p.split("|")
    except Exception:  # pragma: no cover - the lexicon is optional here
        pass
    return [w for w in words if len(w) > 2]


def apply_space(spec: Spec, hint: SpaceHint) -> Spec:
    """Write the place and the distances into a planned Spec."""
    if not hint:
        return spec
    dist: list[float | None] = [hint.distance] * len(spec.events)
    for clause, label in hint.ranges:
        low = clause.lower()
        hit = [i for i, e in enumerate(spec.events)
               if any(re.search(rf"\b{re.escape(w.lower())}", low) for w in _role_words(e.role))]
        for i in hit or range(len(spec.events)):
            dist[i] = metres(hint.space, label)
    lo, hi = 0.25, 300.0
    events = [replace(e, distance=None if d is None else min(max(float(d), lo), hi)) for e, d in zip(spec.events, dist)]
    return replace(spec, events=events, space=hint.space)


# -- grammar captions ---------------------------------------------------------

_SPACE_CLAUSE = re.compile(rf", in the (?:{'|'.join(s.replace('_', ' ') for s in SPACES)})(?=,|$)")
_EVENT_DIST = re.compile(r"(#[0-9a-f]{2}) \d+(?:\.\d+)?m(?=,|$)")


def strip_caption(caption: str) -> str:
    """A grammar caption without its space clause and distances: what the planner was trained on."""
    return _EVENT_DIST.sub(r"\1", _SPACE_CLAUSE.sub("", caption.strip()))


def carry(planned: Spec, direct: Spec) -> Spec:
    """Give a planned Spec the space and distances its grammar caption stated."""
    events = list(planned.events)
    if len(events) == len(direct.events) and all(a.role == b.role for a, b in zip(events, direct.events)):
        events = [replace(a, distance=b.distance) for a, b in zip(events, direct.events)]
    else:  # the planner changed the events: match by role, in order
        left = [e for e in direct.events]
        for i, a in enumerate(events):
            for b in left:
                if b.role == a.role:
                    events[i] = replace(a, distance=b.distance)
                    left.remove(b)
                    break
    return replace(planned, events=events, space=direct.space)
