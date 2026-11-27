"""Compact spec tokenizer for the planner.

The planner predicts a `Spec` (duration, texture, mood, and timed events), not
a full Score. The deterministic compiler (`grammar.score_from_spec`) turns the
Spec into a Score.

Numbers the caption states are encoded as decimal digits, not bins. A bin makes
the model learn decimal-to-bin arithmetic; digits make it a copy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from ..grammar import (
    DIST_BUCKETS,
    GAIN_LEVELS,
    MAX_EVENTS,
    MOODS,
    NO_BED,
    NO_SPACE,
    PAN_LABELS,
    SPACES,
    Spec,
    SpecEvent,
    gain_index,
    gain_value,
    pan_index,
    pan_value,
    quantize_time,
)
from ..score import EVENT_ROLES, TEXTURES
from ..semantics import (
    ACT_ROLE,
    BED_LEVEL_MARKER,
    EVENT_FIELDS,
    FAMILIES,
    LEVELS,
    MARKERS,
    MOTION_FIELD,
    UNKNOWN_ROLE,
)

# Byte tokens occupy 0..255.
PAD = 256
BOS = 257
EOS = 258
SEP = 259

SPEC = 260
END_SPEC = 261
DUR = 262
TEX = 263
MOOD = 264
EVENTS = 265
END_EVENTS = 266
EVENT = 267
T = 268
D = 269
G = 270
P = 271
S = 272

DIGIT = 273  # 10
GAIN = 283  # 16
PAN = 299  # 9
HEX = 308  # 16
TEXVAL = 324  # 8: the original textures
MOODVAL = 332  # 10
ROLEVAL = 342  # one per EVENT_ROLES entry (47 since v0.3)
TEX_BASE_SLOTS = 8
# Textures after the first 8 (ocean, stream, forest, night, traffic since
# v0.3) take ids after the roles, so every v0.1/v0.2 token keeps its id.
TEXEXT = ROLEVAL + len(EVENT_ROLES)
# "No bed" (texture "none") gets one token after the extended textures, so a
# free-text prompt like "a notification ding" can plan a dry cue (v0.4). A
# planner trained before v0.4 has no such row; `SpecGrammar(no_bed=False)`
# keeps it out of the mask.
NOBED = TEXEXT + max(0, len(TEXTURES) - TEX_BASE_SLOTS)  # 467 in v9
# The acoustic space and the per-event distance (v10). Both are optional in
# the stream, so a Spec without them encodes exactly as before:
#   ... MOOD moodval [SPACE spaceval] EVENTS ...
#   ... EVENT role T dddd D dddd G gain P pan S hh [DIST distval] ...
# A distance is one of grammar.DIST_BUCKETS (log-spaced metres); encoding snaps any
# other value to the nearest bucket in log distance. Planners trained before
# v10 have no such rows: `SpecGrammar(space=False)` keeps them out of the mask.
SPACE_MARK = NOBED + 1
DIST_MARK = NOBED + 2
SPACEVAL = NOBED + 3  # one per grammar.SPACES entry
DISTVAL = SPACEVAL + len(SPACES)
V10_END = DISTVAL + len(DIST_BUCKETS)  # 498 with v10's 120 roles and 13 beds
# The v11 semantic fields (`orb.semantics`): one marker token per field, then
# the value families, each contiguous, all after DIST. Optional in the stream,
# so a Spec that sets none of them encodes exactly as in v10:
#   ... TEX tex [BEDLVL lvl] MOOD ...
#   ... EVENT role [ACT a] [OBJ o] [MAT m] [ON m] [KIND k] [SIZE l] [FORCE l]
#       [RATE l] [PITCH l] [TONE l] T ... S hh [DIST d] [MOVE mv] ...
MARK = {m: V10_END + i for i, m in enumerate(MARKERS)}
FAMVAL: dict[str, int] = {}
_next = V10_END + len(MARKERS)
for _fam, _vals in FAMILIES.items():
    FAMVAL[_fam] = _next
    _next += len(_vals)
VOCAB_SIZE = _next  # 675 in v11; 498 in v10, 468 in v9, 395 in v0.4
del _next
BEDLVL_MARK = MARK[BED_LEVEL_MARKER]
MOVE_MARK = MARK[MOTION_FIELD[2]]
FIELD_MARKS = tuple(MARK[f[2]] for f in EVENT_FIELDS)  # in token order
LVLVALS = tuple(range(FAMVAL["lvl"], FAMVAL["lvl"] + len(LEVELS)))
MOVEVALS = tuple(range(FAMVAL["move"], FAMVAL["move"] + len(MOTION_FIELD[1])))


def family_tokens(family: str) -> tuple[int, ...]:
    return tuple(range(FAMVAL[family], FAMVAL[family] + len(FAMILIES[family])))


# Which EVENT_FIELDS (by index) an event may carry: an act event every field
# but kind; a named role material, on and the five modifiers; unknown only kind
# (see `orb.semantics.event_semantic_errors`).
_FIELD_NAMES = tuple(f[0] for f in EVENT_FIELDS)
_ACT_FIELDS = tuple(i for i, n in enumerate(_FIELD_NAMES) if n != "kind")
_NAMED_FIELDS = tuple(i for i, n in enumerate(_FIELD_NAMES) if n not in ("action", "obj", "kind"))

# Frozen older layouts, by size: their token names, one per line.
FROZEN_LAYOUTS = {468: "vocab_v9.txt", 498: "vocab_v10.txt"}


def frozen_names(size: int) -> list[str]:
    """The token names of the frozen layout with `size` rows (v9: 468, v10: 498)."""
    path = Path(__file__).with_name(FROZEN_LAYOUTS[size])
    return [ln for ln in path.read_text().splitlines() if ln]

DIGITS = tuple(range(DIGIT, DIGIT + 10))
GAINS = tuple(range(GAIN, GAIN + GAIN_LEVELS))
PANS = tuple(range(PAN, PAN + len(PAN_LABELS)))
HEXS = tuple(range(HEX, HEX + 16))


def tex_token(i: int) -> int:
    return TEXVAL + i if i < TEX_BASE_SLOTS else TEXEXT + i - TEX_BASE_SLOTS


def tex_from_token(tok: int) -> int | None:
    if TEXVAL <= tok < TEXVAL + min(TEX_BASE_SLOTS, len(TEXTURES)):
        return tok - TEXVAL
    if TEXEXT <= tok < TEXEXT + len(TEXTURES) - TEX_BASE_SLOTS:
        return tok - TEXEXT + TEX_BASE_SLOTS
    return None


TEXVALS = tuple(tex_token(i) for i in range(len(TEXTURES)))
MOODVALS = tuple(range(MOODVAL, MOODVAL + len(MOODS)))
ROLEVALS = tuple(range(ROLEVAL, ROLEVAL + len(EVENT_ROLES)))
SPACEVALS = tuple(range(SPACEVAL, SPACEVAL + len(SPACES)))
DISTVALS = tuple(range(DISTVAL, DISTVAL + len(DIST_BUCKETS)))

TEX_TO_ID = {t: i for i, t in enumerate(TEXTURES)}
MOOD_TO_ID = {m: i for i, m in enumerate(MOODS)}
ROLE_TO_ID = {r: i for i, r in enumerate(EVENT_ROLES)}
SPACE_TO_ID = {s: i for i, s in enumerate(SPACES)}


def distance_bucket(metres: float) -> int:
    """Index of the DIST_BUCKETS value nearest `metres` in log distance."""
    x = math.log(max(float(metres), 1e-6))
    return min(range(len(DIST_BUCKETS)), key=lambda i: abs(math.log(DIST_BUCKETS[i]) - x))


def quantize_distance(metres: float | None) -> float | None:
    return None if metres is None else DIST_BUCKETS[distance_bucket(metres)]


_STRUCT_NAMES = ("spec", "end_spec", "dur", "tex", "mood", "events", "end_events", "event", "t", "d", "g", "p", "s")


def token_names() -> list[str]:
    """Every token id's name, in id order: ``byte:65``, ``role:footsteps_wood``,
    ``tex:rain``, ``nobed``, ...

    Ids move when roles or textures are added (the textures after the first 8
    and the no-bed token sit after the roles); names do not. A checkpoint's
    rows are carried to a new vocabulary by name (`scripts/remap_planner_vocab.py`).
    """
    names = [f"byte:{i}" for i in range(256)] + ["pad", "bos", "eos", "sep"]
    names += list(_STRUCT_NAMES)
    names += [f"digit:{i}" for i in range(10)]
    names += [f"gain:{i}" for i in range(GAIN_LEVELS)]
    names += [f"pan:{i}" for i in range(len(PAN_LABELS))]
    names += [f"hex:{i:x}" for i in range(16)]
    names += [f"tex:{t}" for t in TEXTURES[:TEX_BASE_SLOTS]]
    names += [f"mood:{m}" for m in MOODS]
    names += [f"role:{r}" for r in EVENT_ROLES]
    names += [f"tex:{t}" for t in TEXTURES[TEX_BASE_SLOTS:]]
    names += ["nobed"]
    names += ["space", "dist"]
    names += [f"space:{s}" for s in SPACES]
    names += [f"dist:{d:g}" for d in DIST_BUCKETS]
    names += [m.lower() for m in MARKERS]
    for fam, vals in FAMILIES.items():
        names += [f"{fam}:{v}" for v in vals]
    assert len(names) == VOCAB_SIZE, (len(names), VOCAB_SIZE)
    return names


def token_group(name: str) -> str:
    """The family a token name belongs to: ``role``, ``tex``, ``byte``, ...;
    ``struct`` for the structural markers."""
    if ":" in name:
        return name.split(":", 1)[0]
    return name if name in ("pad", "bos", "eos", "sep", "nobed") else "struct"


def _digits(n: int, width: int) -> list[int]:
    s = f"{int(n):0{width}d}"
    if len(s) != width:
        raise ValueError(f"{n} does not fit in {width} digits")
    return [DIGIT + int(c) for c in s]


def _hex(n: int) -> list[int]:
    s = f"{int(n):02x}"
    return [HEX + int(c, 16) for c in s]


@dataclass
class EncodedSpecPair:
    input_ids: list[int]
    labels: list[int]
    weights: list[float]


class SpecTokenizer:
    vocab_size = VOCAB_SIZE
    pad_id = PAD
    bos_id = BOS
    eos_id = EOS
    sep_id = SEP

    @staticmethod
    def token_names() -> list[str]:
        return token_names()

    def encode_caption(self, text: str, add_special: bool = True) -> list[int]:
        body = list(text.encode("utf-8"))
        return ([BOS] + body + [EOS]) if add_special else body

    def prompt(self, text: str) -> list[int]:
        return [BOS] + list(text.encode("utf-8")) + [SEP]

    def encode_spec(self, spec: Spec, add_special: bool = True) -> list[int]:
        out: list[int] = []
        if add_special:
            out.append(BOS)
        if spec.texture not in TEX_TO_ID and spec.texture != NO_BED:
            raise ValueError(f"texture {spec.texture!r} cannot be tokenized")
        if spec.bed_db is not None:
            raise ValueError("bed_db cannot be tokenized: the planner always emits the default bed level")
        if any(ev.params for ev in spec.events):
            raise ValueError("event params cannot be tokenized: the planner always emits the role defaults")
        out += [SPEC, DUR] + _digits(round(spec.duration * 100), 5)
        tex = NOBED if spec.texture == NO_BED else tex_token(TEX_TO_ID[spec.texture])
        out += [TEX, tex]
        if spec.bed_level is not None:
            out += [BEDLVL_MARK, FAMVAL["lvl"] + LEVELS.index(spec.bed_level)]
        out += [MOOD, MOODVAL + MOOD_TO_ID[spec.mood]]
        if spec.space != NO_SPACE:
            out += [SPACE_MARK, SPACEVAL + SPACE_TO_ID[spec.space]]
        out += [EVENTS]
        for ev in spec.events:
            out += [EVENT, ROLEVAL + ROLE_TO_ID[ev.role]]
            for name, values, marker, fam in EVENT_FIELDS:
                v = getattr(ev, name)
                if v is not None:
                    out += [MARK[marker], FAMVAL[fam] + values.index(v)]
            out += [T] + _digits(round(ev.t * 100), 4)
            out += [D] + _digits(round(ev.dur * 100), 4)
            out += [G, GAIN + gain_index(ev.gain_db), P, PAN + pan_index(ev.pan), S] + _hex(ev.seed)
            if ev.distance is not None:
                out += [DIST_MARK, DISTVAL + distance_bucket(ev.distance)]
            if ev.motion is not None:
                out += [MOVE_MARK, FAMVAL["move"] + MOTION_FIELD[1].index(ev.motion)]
        out += [END_EVENTS, END_SPEC]
        if add_special:
            out.append(EOS)
        return out

    def decode_spec(self, ids: list[int]) -> Spec:
        toks = [int(i) for i in ids if int(i) not in (PAD, BOS, EOS)]
        p = 0

        def take(expected: int | None = None) -> int:
            nonlocal p
            if p >= len(toks):
                raise ValueError("unexpected end of spec tokens")
            tok = toks[p]
            p += 1
            if expected is not None and tok != expected:
                raise ValueError(f"expected {expected}, got {tok} at {p - 1}")
            return tok

        def digits(width: int) -> int:
            nonlocal p
            value = 0
            for _ in range(width):
                tok = take()
                if not (DIGIT <= tok < DIGIT + 10):
                    raise ValueError(f"expected digit, got {tok}")
                value = value * 10 + (tok - DIGIT)
            return value

        def one_of(lo: int, hi: int, what: str) -> int:
            tok = take()
            if not (lo <= tok < hi):
                raise ValueError(f"expected {what}, got {tok}")
            return tok - lo

        take(SPEC)
        take(DUR)
        duration = digits(5) / 100.0
        take(TEX)
        tex_tok = take()
        tex_i = tex_from_token(tex_tok)
        if tex_i is None and tex_tok != NOBED:
            raise ValueError(f"expected texture, got {tex_tok}")
        texture = NO_BED if tex_tok == NOBED else TEXTURES[tex_i]
        bed_level = None
        if p < len(toks) and toks[p] == BEDLVL_MARK:
            take(BEDLVL_MARK)
            bed_level = LEVELS[one_of(FAMVAL["lvl"], FAMVAL["lvl"] + len(LEVELS), "level")]
        take(MOOD)
        mood = MOODS[one_of(MOODVAL, MOODVAL + len(MOODS), "mood")]
        space = NO_SPACE
        if p < len(toks) and toks[p] == SPACE_MARK:
            take(SPACE_MARK)
            space = SPACES[one_of(SPACEVAL, SPACEVAL + len(SPACES), "space")]
        take(EVENTS)

        events: list[SpecEvent] = []
        while p < len(toks) and toks[p] != END_EVENTS:
            take(EVENT)
            role = EVENT_ROLES[one_of(ROLEVAL, ROLEVAL + len(EVENT_ROLES), "role")]
            fields: dict[str, str] = {}
            for name, values, marker, fam in EVENT_FIELDS:
                if p < len(toks) and toks[p] == MARK[marker]:
                    take(MARK[marker])
                    fields[name] = values[one_of(FAMVAL[fam], FAMVAL[fam] + len(values), name)]
            take(T)
            t = digits(4) / 100.0
            take(D)
            dur = digits(4) / 100.0
            take(G)
            gain = gain_value(one_of(GAIN, GAIN + GAIN_LEVELS, "gain"))
            take(P)
            pan = pan_value(one_of(PAN, PAN + len(PAN_LABELS), "pan"))
            take(S)
            seed = 0
            for _ in range(2):
                tok = take()
                if not (HEX <= tok < HEX + 16):
                    raise ValueError(f"expected hex digit, got {tok}")
                seed = seed * 16 + (tok - HEX)
            distance = None
            if p < len(toks) and toks[p] == DIST_MARK:
                take(DIST_MARK)
                distance = DIST_BUCKETS[one_of(DISTVAL, DISTVAL + len(DIST_BUCKETS), "distance")]
            if p < len(toks) and toks[p] == MOVE_MARK:
                take(MOVE_MARK)
                motions = MOTION_FIELD[1]
                fields["motion"] = motions[one_of(FAMVAL["move"], FAMVAL["move"] + len(motions), "motion")]
            if len(events) >= MAX_EVENTS:
                raise ValueError(f"more than {MAX_EVENTS} events")
            events.append(SpecEvent(role, t, dur, gain, pan, seed, distance=distance, **fields))

        take(END_EVENTS)
        take(END_SPEC)
        spec = Spec(quantize_time(duration), texture, mood, events, space=space, bed_level=bed_level)
        for ev in spec.events:
            if ev.t + ev.dur > spec.duration + 1e-6:
                raise ValueError(f"event {ev.role} at {ev.t} exceeds duration {spec.duration}")
        return spec

    def encode_pair(self, caption: str, spec: Spec, max_len: int | None = None) -> EncodedSpecPair:
        """One training row: ``BOS caption SEP body EOS``, loss on the body.

        Raises (never cuts) on a caption over `MAX_CAPTION_BYTES` or a row
        longer than `max_len`: a cut row would teach the planner a Spec with
        no end.
        """
        check_caption(caption)
        cap = list(caption.encode("utf-8"))
        body = self.encode_spec(spec, add_special=False)
        input_ids = [BOS] + cap + [SEP] + body + [EOS]
        labels = [-100] * (1 + len(cap) + 1) + body + [EOS]
        weights = [0.0] * (1 + len(cap) + 1) + [1.0] * len(body) + [1.0]
        if max_len is not None and len(input_ids) > max_len:
            raise ValueError(f"row is {len(input_ids)} tokens ({len(cap)} caption bytes, {len(body)} Spec "
                             f"tokens), over max_len {max_len}")
        return EncodedSpecPair(input_ids, labels, weights)


class SpecGrammar:
    """Constrained-decoding mask for the Spec body.

    Structural tokens, categorical ranges, and `t + dur <= duration` are all
    enforced during generation, so a decoded Spec is always valid.
    """

    def __init__(self, no_bed: bool = True, space: bool = False, semantics: bool = False,
                 known: set[int] | frozenset[int] | None = None) -> None:
        self.no_bed = no_bed  # False for planners trained before the NOBED token
        self.space = space  # True for planners with the space/distance tokens (v10)
        # True for planners with the v11 semantic markers and values. Without
        # them the roles "act" and "unknown" (which need those fields) are
        # never offered.
        self.semantics = semantics
        # Current token ids the planner had rows for before a load-time remap
        # (`for_names`); None = every id. Nothing else is ever offered.
        self.known = None if known is None else frozenset(known)
        self._roles = frozenset(ROLEVALS) if semantics else frozenset(
            ROLEVAL + i for i, r in enumerate(EVENT_ROLES) if r not in (ACT_ROLE, UNKNOWN_ROLE))
        self._spaced = False
        self._can_dist = False
        self._can_move = False
        self._bedless = False
        self._leveled = False
        self._role = ""
        self._field = -1
        self.state = "START"
        self._left = 0
        self._events = 0
        self._value = 0
        self._duration_cs = 0
        self._t_cs = 0

    @classmethod
    def for_names(cls, names: list[str]) -> SpecGrammar:
        """The mask for a planner whose rows are `names` (its checkpoint's token
        names), once remapped to the current layout: only tokens it has rows for."""
        have = set(names)
        current = token_names()
        known = frozenset(i for i, n in enumerate(current) if n in have)
        return cls(
            no_bed="nobed" in have,
            space="space" in have and "dist" in have,
            semantics=all(m.lower() in have for m in MARKERS),
            known=None if len(known) == len(current) else known,
        )

    @classmethod
    def for_vocab(cls, vocab: int) -> SpecGrammar:
        """The mask for a planner with `vocab` embedding rows, decided from the
        token names of that layout (`for_names`): the current one, or a frozen
        older one (v9: 468, v10: 498) remapped to it. Any other size has no
        known names and raises ValueError (a checkpoint that carries its
        `token_names` goes through `for_names` directly)."""
        if vocab == VOCAB_SIZE:
            return cls.for_names(token_names())
        if vocab in FROZEN_LAYOUTS:
            return cls.for_names(frozen_names(vocab))
        raise ValueError(f"no token names for a {vocab}-row layout (known: {VOCAB_SIZE}, "
                         f"{', '.join(str(n) for n in FROZEN_LAYOUTS)}): pass the checkpoint's names to for_names")

    def _digits_below(self, limit: int) -> set[int]:
        """Digits that keep the final value <= limit, given the prefix so far."""
        remaining = self._left - 1
        scale = 10**remaining
        return {DIGIT + d for d in range(10) if (self._value * 10 + d) * scale <= limit}

    def allowed(self) -> set[int]:
        out = self._allowed()
        return out if self.known is None else out & self.known

    def _field_marks(self) -> set[int]:
        """The field markers that may come next in this event (after the role,
        before T), in `EVENT_FIELDS` order."""
        if self._role == ACT_ROLE and self._field < 0:
            return {FIELD_MARKS[0]}  # an act event starts with its action
        if self._role == UNKNOWN_ROLE:
            return {MARK["KIND"]} if self._field < 0 else set()
        ok = _ACT_FIELDS if self._role == ACT_ROLE else _NAMED_FIELDS
        return {FIELD_MARKS[i] for i in ok if i > self._field}

    def _fields_done(self) -> bool:
        """Whether the event has its required field (act: action, unknown: kind)."""
        return self._field >= 0 or self._role not in (ACT_ROLE, UNKNOWN_ROLE)

    def _allowed(self) -> set[int]:
        s = self.state
        if s == "START":
            return {SPEC}
        if s == "DUR":
            return {DUR}
        if s == "DUR_DIGITS":
            return self._digits_below(99999)
        if s == "TEX":
            return {TEX}
        if s == "TEX_VAL":
            return set(TEXVALS) | ({NOBED} if self.no_bed else set())
        if s == "MOOD":
            if self.semantics and not self._bedless and not self._leveled:
                return {MOOD, BEDLVL_MARK}
            return {MOOD}
        if s == "BEDLVL_VAL":
            return set(LVLVALS)
        if s == "MOOD_VAL":
            return set(MOODVALS)
        if s == "EVENTS":
            return {EVENTS, SPACE_MARK} if self.space and not self._spaced else {EVENTS}
        if s == "SPACE_VAL":
            return set(SPACEVALS)
        if s == "EVENT_OR_END":
            dist = {DIST_MARK} if self.space and self._can_dist else set()
            if self.semantics and self._can_move:
                dist.add(MOVE_MARK)
            if self._bedless and self._events == 0:
                return {EVENT}  # a cue with no bed needs at least one event
            return ({EVENT, END_EVENTS} if self._events < MAX_EVENTS else {END_EVENTS}) | dist
        if s == "DIST_VAL":
            return set(DISTVALS)
        if s == "MOVE_VAL":
            return set(MOVEVALS)
        if s == "ROLE":
            return set(self._roles)
        if s == "FIELDS":
            return self._field_marks() | ({T} if self._fields_done() else set())
        if s == "FIELD_VAL":
            return set(family_tokens(EVENT_FIELDS[self._field][3]))
        if s == "T":
            return {T}
        if s == "T_DIGITS":
            return self._digits_below(max(0, self._duration_cs - 2))
        if s == "D":
            return {D}
        if s == "D_DIGITS":
            return self._digits_below(max(0, self._duration_cs - self._t_cs))
        if s == "G":
            return {G}
        if s == "GAIN_VAL":
            return set(GAINS)
        if s == "P":
            return {P}
        if s == "PAN_VAL":
            return set(PANS)
        if s == "S":
            return {S}
        if s == "HEX_DIGITS":
            return set(HEXS)
        if s == "END_SPEC":
            return {END_SPEC}
        if s == "DONE":
            return {EOS}
        raise AssertionError(f"bad grammar state {s!r}")

    def advance(self, token: int) -> None:
        if token not in self.allowed():
            raise ValueError(f"token {token} not allowed in state {self.state}")
        s = self.state
        if s == "START":
            self.state = "DUR"
        elif s == "DUR":
            self.state, self._left, self._value = "DUR_DIGITS", 5, 0
        elif s == "DUR_DIGITS":
            self._value = self._value * 10 + (token - DIGIT)
            self._left -= 1
            if self._left == 0:
                self._duration_cs = self._value
                self._value = 0
                self.state = "TEX"
        elif s == "TEX":
            self.state = "TEX_VAL"
        elif s == "TEX_VAL":
            self._bedless = token == NOBED
            self.state = "MOOD"
        elif s == "MOOD":
            if token == BEDLVL_MARK:
                self._leveled = True
                self.state = "BEDLVL_VAL"
            else:
                self.state = "MOOD_VAL"
        elif s == "BEDLVL_VAL":
            self.state = "MOOD"
        elif s == "MOOD_VAL":
            self.state = "EVENTS"
        elif s == "EVENTS":
            if token == SPACE_MARK:
                self._spaced = True
                self.state = "SPACE_VAL"
            else:
                self.state = "EVENT_OR_END"
        elif s == "SPACE_VAL":
            self.state = "EVENTS"
        elif s == "EVENT_OR_END":
            # [DIST d] then [MOVE mv], each at most once, right after the seed.
            self._can_dist = False
            if token == EVENT:
                self._can_move = False
                self._events += 1
                self.state = "ROLE"
            elif token == DIST_MARK:
                self.state = "DIST_VAL"
            elif token == MOVE_MARK:
                self._can_move = False
                self.state = "MOVE_VAL"
            else:
                self._can_move = False
                self.state = "END_SPEC"
        elif s in ("DIST_VAL", "MOVE_VAL"):
            self.state = "EVENT_OR_END"
        elif s == "ROLE":
            self._role = EVENT_ROLES[token - ROLEVAL]
            self._field = -1
            self.state = "FIELDS" if self.semantics else "T"
        elif s == "FIELDS":
            if token == T:
                self.state, self._left, self._value = "T_DIGITS", 4, 0
            else:
                self._field = FIELD_MARKS.index(token)
                self.state = "FIELD_VAL"
        elif s == "FIELD_VAL":
            self.state = "FIELDS"
        elif s == "T":
            self.state, self._left, self._value = "T_DIGITS", 4, 0
        elif s == "T_DIGITS":
            self._value = self._value * 10 + (token - DIGIT)
            self._left -= 1
            if self._left == 0:
                self._t_cs = self._value
                self._value = 0
                self.state = "D"
        elif s == "D":
            self.state, self._left, self._value = "D_DIGITS", 4, 0
        elif s == "D_DIGITS":
            self._value = self._value * 10 + (token - DIGIT)
            self._left -= 1
            if self._left == 0:
                self._value = 0
                self.state = "G"
        elif s == "G":
            self.state = "GAIN_VAL"
        elif s == "GAIN_VAL":
            self.state = "P"
        elif s == "P":
            self.state = "PAN_VAL"
        elif s == "PAN_VAL":
            self.state = "S"
        elif s == "S":
            self.state, self._left = "HEX_DIGITS", 2
        elif s == "HEX_DIGITS":
            self._left -= 1
            if self._left == 0:
                # Always pass through EVENT_OR_END so END_EVENTS is emitted,
                # even at MAX_EVENTS; allowed() blocks further EVENT tokens.
                self.state = "EVENT_OR_END"
                self._can_dist = True  # the event's distance may follow its seed
                self._can_move = self._role != UNKNOWN_ROLE  # and its motion (never on unknown)
        elif s == "END_SPEC":
            self.state = "DONE"


# -- sequence length ---------------------------------------------------------

# The planner's context (v11): prompt + Spec + the three specials must fit.
CTX = 1536
PAIR_SPECIALS = 3  # BOS, SEP, EOS around caption and body (`SpecTokenizer.encode_pair`)


def worst_case_spec_tokens(grammar: SpecGrammar | None = None) -> int:
    """The longest Spec body (``SPEC`` .. ``END_SPEC``) `grammar` accepts.

    Walks the grammar and, at every step, takes the choice that adds tokens: a
    bed level, a space, every event field in order, a distance and a motion on
    every event, the role with the most fields (``act``), and events up to
    `MAX_EVENTS`. Every other choice (a digit, a value) has a fixed length, so
    the smallest allowed id is taken. The default is the current full grammar.
    """
    g = grammar if grammar is not None else SpecGrammar(no_bed=True, space=True, semantics=True)
    act = ROLEVAL + ROLE_TO_ID[ACT_ROLE]
    opening = (BEDLVL_MARK, SPACE_MARK, DIST_MARK, MOVE_MARK, EVENT, *FIELD_MARKS)
    n = 0
    while g.state != "DONE":
        allowed = g.allowed()
        pick = next((t for t in opening if t in allowed), None)
        if pick is None:
            pick = act if act in allowed else min(allowed)
        g.advance(pick)
        n += 1
    return n


WORST_CASE_SPEC_TOKENS = worst_case_spec_tokens()  # 674 in v11 (16 events, every field)
# The largest round number of caption bytes that keeps the longest Spec within CTX.
MAX_CAPTION_BYTES = 850
assert MAX_CAPTION_BYTES + WORST_CASE_SPEC_TOKENS + PAIR_SPECIALS <= CTX


def check_caption(caption: str) -> None:
    """Raise ValueError on a caption the planner cannot read in full."""
    n = len(caption.encode("utf-8"))
    if n > MAX_CAPTION_BYTES:
        raise ValueError(f"prompt is {n} bytes; the planner reads at most {MAX_CAPTION_BYTES} "
                         f"(ctx {CTX} = prompt + the longest Spec, {WORST_CASE_SPEC_TOKENS} tokens, + 3)")
