"""Honest unknowns: sounds ORB cannot make, said out loud.

The planner maps every prompt onto the roles it knows, so "a horse running on
grass" came out as an engine in traffic. Before planning, this module finds
the things ORB has no sound for (animals with voices, people, music, a few
machines), takes them out of the prompt, and puts the closest sound ORB does
have in their place when there is one ("a horse running" -> "galloping
hooves"). Each one comes back as a note the caller can show:
"ORB has no horse sound yet; closest: galloping hooves".

Pure text rules, no model. The patterns are whole words only, so "howling
wind", "car horn" or "applause from a crowd" are untouched.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Who is making a voice sound ("a man shouting", "someone coughing").
_WHO = r"(?:(?:someone|somebody|people|crowd|kids?|children|child|man|men|woman|women|person|guy|girl|boy|baby)\s+)?"

# (label, noun pattern, closest phrase the planner reads, or "" to drop it)
# A noun pattern may swallow one trailing -ing verb ("dog barking") and the
# words listed in its own group ("piano music").
_UNKNOWN: list[tuple[str, str, str]] = [
    # animals: ORB has birds, frogs, owls and crickets, nothing with fur or a voice
    # a horse's voice is not ORB's; its hooves are (the game kit, v2)
    ("horse voice", r"(?:horses?\s+|stallions?\s+|ponies\s+|pony\s+)?(?:neigh(?:s|ing)?|whinn(?:y|ies|ying)|nicker(?:s|ing)?)", ""),
    ("horse", r"horses?|(?:a\s+)?gallop(?:ing)?\s+horses?|stallions?|ponies|pony", "galloping hooves"),
    ("dog", r"dogs?|pupp(?:y|ies)|doggos?|hounds?|barking|bark(?:s)?", ""),
    ("cat", r"cats?|kittens?|kitty|meow(?:s|ing)?|purr(?:s|ing)?", ""),
    ("cow", r"cows?|cattle|moo(?:s|ing)?", ""),
    ("sheep or goat", r"sheep|lambs?|goats?|bleat(?:s|ing)?", ""),
    ("rooster or chicken", r"roosters?|chickens?|hens?|cluck(?:s|ing)?|crowing", "bird calls"),
    ("pig", r"pigs?|oink(?:s|ing)?", ""),
    ("big cat", r"lions?|tigers?|leopards?|jaguars?", ""),
    ("wolf", r"wol(?:f|ves)", ""),
    ("monkey", r"monkeys?|apes?|chimps?|gorillas?", ""),
    ("elephant", r"elephants?", ""),
    ("crow", r"crows?|ravens?|caw(?:s|ing)?", "bird calls"),
    ("duck or goose", r"ducks?|geese|goose|quack(?:s|ing)?|honk(?:s|ing)?\s+geese", "bird calls"),
    ("parrot", r"parrots?", "bird calls"),
    ("hummingbird", r"hummingbirds?(?:\s+wings?)?", "soft fluttering whooshes"),
    # flies, bees and wasps buzz (insects_buzz); a mosquito's thin whine is not modelled
    ("mosquito", r"mosquito(?:e?s)?", ""),
    ("whale or dolphin", r"whales?|dolphins?", ""),
    ("snake", r"snakes?|hiss(?:es|ing)?\s+snakes?|rattlesnakes?", ""),
    # people: ORB makes no voices
    ("voice", _WHO + r"(?:voices?(?:\s+saying\s+\w+)?|speech|talking|talk|speaking|chatter(?:ing)?|conversations?|dialogue|narrat(?:or|ion)|"
              r"whisper(?:s|ing)?|saying\s+\w+)", ""),
    ("laughter", _WHO + r"(?:laugh(?:s|ing|ter)?|giggl(?:es?|ing))", ""),
    ("crying", _WHO + r"(?:cry(?:ing)?|sobbing|weeping)|bab(?:y|ies)", ""),
    ("scream or shout", _WHO + r"(?:scream(?:s|ing)?|shout(?:s|ing)?|yell(?:s|ing)?|cheer(?:s|ing)?)", ""),
    ("cough or sneeze", _WHO + r"(?:cough(?:s|ing)?|sneez(?:es?|ing))", ""),
    ("singing", r"(?<!bird )(?<!birds )" + _WHO + r"(?:sing(?:s|ing|er|ers)?|choir|vocals?)", ""),
    ("crowd voices", r"crowd\s+(?:chatting|talking|murmur(?:ing)?|chanting)|kids\s+playing|children\s+playing|"
                     r"people\s+(?:talking|chatting)", ""),
    # music: ORB makes sound effects, not music
    ("music", r"(?:background\s+|piano\s+|guitar\s+)?music(?:al)?|songs?|melod(?:y|ies)|tunes?|"
              r"pianos?|guitars?|violins?|cellos?|trumpets?|saxophones?|flutes?|drums?(?:\s+beat)?|drum\s*kit|"
              r"strum(?:s|ming)?|orchestras?|soundtrack|jingle\s+tune", ""),
    # machines ORB has no model for
    # (helicopter, airplane, train, chainsaw: kit_machines makes them since v2;
    # drill, lawn mower: kit_street)
    ("power tool", r"power\s+tools?|leaf\s+blowers?", "engine"),
]

# Words a noun may carry in front ("a big dog", "two dogs", "distant cows").
_LEAD = r"(?:(?:a|an|the|some|my|our|your|two|three|four|several|many|\d+)\s+)?" \
        r"(?:(?:little|small|big|huge|tiny|distant|far(?:away)?|angry|happy|wild|old|young|loud|quiet|soft)\s+)?"
# One trailing -ing verb ("dog barking", "horse running"), not a sound ORB has.
_TAIL = r"(?:\s+(?!thunder|morning|evening|nothing|something|knocking|dripping|clicking|ticking|splashing|crashing)\w+ing\b)?"

_VOICE_LABELS = ("voice", "laughter", "crying", "scream or shout", "cough or sneeze", "singing", "crowd voices")
_MACHINE_LABELS = ("power tool",)
_MUSIC_LABELS = ("music",)


# Each label's `unknown` event kind (semantics.UNKNOWN_KINDS): the voice, music
# and machine labels by name, every other entry of the table is an animal.
LABEL_KIND: dict[str, str] = {
    label: ("voice" if label in _VOICE_LABELS else "music" if label in _MUSIC_LABELS
            else "machine" if label in _MACHINE_LABELS else "animal")
    for label, _, _ in _UNKNOWN}


def kind_of(label: str) -> str:
    """A label's kind; "other" for a label that is not in the table."""
    return LABEL_KIND.get(label, "other")

_COMPILED = [(label, re.compile(rf"\b{_LEAD}(?:{pat})\b{_TAIL}", re.IGNORECASE), closest)
             for label, pat, closest in _UNKNOWN]

# Joiners left dangling when a phrase is taken out ("while the mailman knocks").
_JOINERS = r"(?:and|with|while|as|plus|over|then|followed\s+by|along\s+with|but|or|&|\+|,|-+>|\.)"
# Negations: "rain, no dog" or "without music" asks for the absence, which is fine.
_NEGATED = re.compile(r"\b(?:no|without|minus|not)\s+(?:\w+\s+)?$", re.IGNORECASE)


@dataclass(frozen=True)
class Unknown:
    label: str        # what ORB cannot make ("horse")
    said: str         # the words in the prompt ("a horse running")
    closest: str      # what was put in its place, "" if nothing
    kind: str = ""    # semantics.UNKNOWN_KINDS; "" -> taken from the label

    def __post_init__(self) -> None:
        if not self.kind:
            object.__setattr__(self, "kind", kind_of(self.label))

    @property
    def message(self) -> str:
        if self.closest:
            return f"ORB has no {self.label} sound yet; closest: {self.closest}"
        return f"ORB has no {self.label} sound yet; left it out"

    def to_dict(self) -> dict[str, str]:
        return {"label": self.label, "kind": self.kind, "said": self.said, "closest": self.closest,
                "message": self.message}


def _tidy(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.])", r"\1", text)
    text = re.sub(r"([,.])(?=\w)", r"\1 ", text)
    # joiners repeated back to back ("rain and while thunder" -> "rain while thunder")
    text = re.sub(rf"\b{_JOINERS}(?:\s+{_JOINERS})+", lambda m: f" {m.group(0).split()[-1]} ", text, flags=re.IGNORECASE)
    for _ in range(3):
        text = re.sub(rf"^(?:{_JOINERS}\s*)+", "", text, flags=re.IGNORECASE).strip()
        text = re.sub(rf"(?:\s*{_JOINERS})+$", "", text, flags=re.IGNORECASE).strip()
        text = re.sub(r"^(?:in|on|at|of|near|from|to)\s+(?:the\s+)?(?:distance|background)$", "", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip(" ,.")


def find_unknowns(text: str) -> tuple[str, list[Unknown]]:
    """Prompt -> (prompt with the unknown sounds swapped or removed, notes).

    A negated mention ("no dog", "without music") is not a request and is left
    as it is: the planner already learned to leave those out.
    """
    notes: list[Unknown] = []
    out = text
    for label, rx, closest in _COMPILED:
        def swap(m: re.Match) -> str:
            if _NEGATED.search(out[: m.start()]):
                return m.group(0)
            if not any(n.label == label for n in notes):
                notes.append(Unknown(label, m.group(0).strip(), closest))
            return f" {closest} " if closest else " "
        new = rx.sub(swap, out)
        # a closest phrase only once per prompt ("two horses, a horse" -> one "galloping hooves")
        if closest and new.count(closest) > 1:
            first = new.find(closest) + len(closest)
            new = new[:first] + new[first:].replace(closest, " ")
        out = new
    return (_tidy(out) if notes else text), notes


def merge_unknowns(notes: list[Unknown], resolved: list[dict]) -> list[Unknown]:
    """The text check's notes plus the planner's `unknown` events, each thing once.

    ``resolved`` is `orb.render.resolve.resolve_spec_report` output; an event
    whose address is ``unknown:<kind>`` is added as a note unless that kind is
    already there (found by the text check, or by an earlier event).
    """
    out = list(notes)
    kinds = {n.kind for n in out}
    for r in resolved:
        if r["address"].startswith("unknown:"):
            kind = r["address"].split(":", 1)[1]
            if kind not in kinds:
                kinds.add(kind)
                out.append(Unknown("matching" if kind == "other" else kind, f"event {r['event']}", "", kind))
    return out


class UnsupportedPrompt(ValueError):
    """Everything the prompt asked for is something ORB cannot make."""

    def __init__(self, notes: list[Unknown]) -> None:
        self.notes = notes
        super().__init__("; ".join(n.message for n in notes))
