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

_ADJ = r"(?:(?:big|large|huge|vast|small|tiny|little|empty|old|long|narrow|dark|quiet|stone|tiled?|concrete|wooden|damp|busy|open|dense|deep|underground|parked|moving|public|school|office|hotel|concert|sports|city|town|back|side|road|railway|train|subway|pine|rain) ){0,2}"
_IN = r"\b(?:in|inside|into|within|across|through|from inside|from)\s+(?:of\s+)?(?:a|an|the|my|our|some)\s+" + _ADJ
_AT = r"\b(?:in|inside|on|into|within|across|through|along|down)\s+(?:a|an|the|my|our|some)\s+" + _ADJ

# (space, pattern, keep the words for the planner, distance in metres or None).
# The first match wins. Places with a bed or scene of their own (a forest, a
# street) stay in the text: the planner knows what else is heard there.
_PLACES: list[tuple[str, str, bool, float | None]] = [
    ("next_room", r"\b(?:in|from|coming from)\s+(?:the|a|an)\s+(?:next|other|adjacent|adjoining|neighbou?ring)\s+(?:room|apartment|flat)\b"
                  r"|\bnext\s+door\b|\bthrough\s+(?:the|a)\s+(?:thin\s+)?walls?\b|\bbehind\s+(?:a|the)\s+(?:closed\s+)?(?:door|wall)\b"
                  r"|\b(?:from\s+)?(?:upstairs|downstairs)\b", False, None),
    ("corridor", r"\b(?:from\s+)?(?:down|up|along)\s+(?:the|a)\s+(?:long\s+)?(?:hall|hallway|corridor)\b", False, 9.0),
    ("corridor", _IN + r"(?:hallway|corridor|passage(?:way)?)\b", False, None),
    ("stairwell", _IN + r"(?:stairwell|staircase|stairway|stair\s+well)\b|\bon\s+the\s+stairs\b", False, None),
    ("cathedral", _IN + r"(?:cathedral|church|chapel|basilica|abbey|temple|mosque)\b(?!\s+bell)", False, None),
    ("hall", _IN + r"(?:hall|auditorium|gym|gymnasium|warehouse|hangar|ballroom|theatre|theater|arena|atrium|lobby)\b", False, None),
    ("bathroom", _IN + r"(?:bathroom|shower|restroom|washroom|bath)\b", False, None),
    ("kitchen", _IN + r"kitchen\b", True, None),
    ("closet", _IN + r"(?:closet|wardrobe|cupboard|pantry|phone\s+booth|booth)\b", False, None),
    ("tunnel", _IN + r"(?:tunnel|underpass|subway|sewer|culvert)\b", False, None),
    ("cave", _IN + r"(?:cave|cavern|grotto|mine)\b", True, None),
    ("car", r"\b(?:in|inside|from inside)\s+(?:of\s+)?(?:a|an|the|my|our)\s+" + _ADJ
            + r"(?:car|truck|van|taxi|cab|vehicle)\b(?!\s+(?:park|horn|wash|crash|door|engine|alarm))", False, None),
    ("living_room", _IN + r"(?:living\s+room|bedroom|room|office|apartment|flat|house|home|studio|classroom|library)\b"
                    r"|\bindoors\b", False, None),
    ("street", _AT + r"(?:street|alley|alleyway|avenue|courtyard|square|plaza)\b|\bdowntown\b", True, None),
    ("forest", _AT + r"(?:forest|woods|wood|jungle|rainforest|grove)\b", True, None),
    ("field", _AT + r"(?:field|meadow|desert|plain|prairie|pasture|park|garden|yard|backyard|beach|hilltop|valley)\b"
              r"|\b(?:outside|outdoors|out\s+in\s+the\s+open|in\s+the\s+open(?:\s+air)?)\b", True, None),
]
_COMPILED = [(s, re.compile(p, re.I), keep, d) for s, p, keep, d in _PLACES]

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


def read_space(text: str) -> tuple[str, SpaceHint]:
    """Prompt -> (the prompt for the planner, what it said about place and distance).

    With no place in the prompt the text comes back untouched and the hint is
    empty (falsy)."""
    for name, rx, keep, dist in _COMPILED:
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
