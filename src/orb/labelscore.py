"""Scoring a Spec against a hand-written label, and checking label files.

Two label schemas exist.

* **old** (rows without ``"schema": 3``): ``roles {role: [lo, hi]}`` plus
  ``optional``, ``accept``, ``alt``, ``any_of``, ``texture``, ``mood``,
  ``intensity``, ``duration``. These rows go through `score_old`, which is the
  scorer of ``scripts/eval_freetext.py`` as it was before schema v3, verbatim,
  with one addition: an ``unknown`` event is neutral (it is taken out of the
  Spec first). Planner v9 cannot emit one, so its numbers do not move
  (``tests/test_labelscore.py`` and ``docs/internal/LABEL-SCHEMA.md`` say how
  that was proved).
* **v3** (``"schema": 3``): a label is a list of wanted sounds. The full
  description, with examples, is ``docs/internal/LABEL-SCHEMA.md``; the law
  for which label is right is ``LABELLING.md``.

Every table this module reads from elsewhere is listed in `READS` (the data
builder must read the same ones, so the two cannot drift).
"""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from typing import Any

from .grammar import (
    BED_CHOICES,
    EVENT_STYLE,
    MAX_EVENTS,
    MOODS,
    NO_BED,
    NO_SPACE,
    SPACES,
    event_style,
)
from .score import EVENT_ROLES, TEXTURES
from .semantics import (
    ACT_ROLE,
    ACTIONS,
    LEGACY_EXACT,
    LEVELS,
    MATERIALS,
    MOTIONS,
    OBJECT_MATERIAL,
    OBJECTS,
    UNKNOWN_KINDS,
    UNKNOWN_ROLE,
)

# The tables the scorer reads from other modules: the data builder reads the
# same ones, so the target and the training data cannot drift apart.
READS = (
    "orb.score.EVENT_ROLES",
    "orb.score.TEXTURES",
    "orb.grammar.EVENT_STYLE / event_style (default gain per role; act per action)",
    "orb.grammar.MOODS, SPACES, MAX_EVENTS, BED_CHOICES",
    "orb.semantics.ACTIONS, OBJECTS, MATERIALS, LEVELS, MOTIONS, UNKNOWN_KINDS",
    "orb.semantics.OBJECT_MATERIAL (missing material on an act event)",
    "orb.semantics.LEGACY_EXACT (act address <-> legacy role)",
    "orb.semantics.ACTION_STYLE (via grammar.event_style: act default gain)",
    "orb.freetext.HOME, DRY (home beds, for an unsaid bed; read first)",
    "orb.labelscore.NEW_ROLE_HOME (LABELLING.md section 10: fallback only for roles in neither HOME nor DRY)",
    "orb.spacewords.metres and orb.render.space.default_distance (distance with a place)",
    "orb.render.resolve.resolve_spec_report (resolver report, never in 'all')",
)

# ---------------------------------------------------------------------------
# the old schema: the pre-v3 scorer of scripts/eval_freetext.py, verbatim
# ---------------------------------------------------------------------------

OLD_CHECKS = ("roles", "extras", "texture", "mood", "intensity", "duration")
OLD_DETAIL_CHECKS = ("present", "counts", "extras", "texture", "mood", "intensity", "duration")
OLD_NO_SPEC = {"all": False, "roles": False, "extras": False, "texture": False, "present": False}


def is_v3(row: dict) -> bool:
    return row.get("schema") == 3


def _old_score_one(row: dict, spec) -> dict[str, bool]:
    counts: dict[str, int] = defaultdict(int)
    events = [e for e in spec.events if e.role != UNKNOWN_ROLE]  # v3 addition: an unknown event is neutral
    for e in events:
        counts[e.role] += 1
    req = row["roles"]
    accept = {r: list(a) for r, a in (row.get("accept") or {}).items() if r in req}

    def got(r: str) -> int:
        return counts.get(r, 0) + sum(counts.get(a, 0) for a in accept.get(r, ()))

    any_ok = True
    if row.get("any_of"):
        any_ok = any(counts.get(r, 0) > 0 for r in row["any_of"])
    ok = {"roles": all(lo <= got(r) <= hi for r, (lo, hi) in req.items()) and any_ok}
    accepted = {a for alts in accept.values() for a in alts}
    allowed = set(req) | set(row.get("optional") or []) | accepted
    ok["extras"] = all(r in allowed for r in counts)
    ok["texture"] = spec.texture in row["texture"]
    if row.get("mood"):
        ok["mood"] = spec.mood in row["mood"]
    if row.get("intensity"):
        evs = [e for e in events if e.role in req or e.role in accepted] or list(events)
        if not evs:
            ok["intensity"] = False
        else:
            rel = sum(e.gain_db - EVENT_STYLE[e.role][2] for e in evs) / len(evs)
            ok["intensity"] = rel <= -3.0 if row["intensity"] == "soft" else rel >= 2.0
    if row.get("duration"):
        d = float(row["duration"])
        ok["duration"] = abs(spec.duration - d) <= max(0.5, 0.1 * d)
    ok["all"] = all(ok.values())
    ok["present"] = all(got(r) >= 1 for r, (lo, _) in req.items() if lo >= 1) and any_ok
    if ok["present"]:
        ok["counts"] = ok["roles"]
    return ok


def score_old(row: dict, spec) -> dict[str, bool]:
    """Old-schema row: with ``alt`` labelings, the one the Spec fits best."""
    best = _old_score_one(row, spec)
    for alt in row.get("alt") or ():
        if best["all"]:
            break
        ok = _old_score_one({**row, **alt, "alt": None}, spec)
        if ok["all"] or sum(ok.values()) / len(ok) > sum(best.values()) / len(best):
            best = ok
    return best


# ---------------------------------------------------------------------------
# schema v3
# ---------------------------------------------------------------------------

# Checks of a v3 row, in report order. ALWAYS ones count in "all" on every v3
# row; STATED ones count only where the label states them (LABELLING.md
# section 11); `space` is reported on every row but counts only when stated.
V3_ALWAYS = ("roles", "extras", "texture", "bed_level", "fields", "unknown")
# No "intensity": a soft or loud word on a v3 row is a FORCE value and is checked
# once, by "fields" (LABELLING.md 15.5); gain is read only by "distance".
V3_STATED = ("mood", "duration", "space", "distance", "order", "pan")
V3_CHECKS = V3_ALWAYS + V3_STATED
V3_DETAIL_CHECKS = ("present", "counts") + V3_CHECKS[1:]  # roles split into present / counts, as before
V3_NO_SPEC = {"all": False, "roles": False, "extras": False, "texture": False, "present": False,
              "fields": False, "unknown": False, "bed_level": False}
RESOLVE_KEYS = ("exact", "family", "nearest", "none", "missing")

FIELDS = ("on", "size", "force", "rate", "pitch", "tone", "motion")  # checked per matched event
LEVEL_FIELDS = ("size", "force", "rate", "pitch", "tone")
SOUND_KEYS = {"role", "action", "obj", "material", "kind", "count", *FIELDS, "distance", "pan", "note"}
ROW_KEYS = {"schema", "prompt", "tags", "sounds", "optional", "bed", "bed_level", "mood", "duration",
            "space", "order", "alt", "note", "source", "v3_note", "id"}
ALT_KEYS = {"sounds", "optional", "bed", "bed_level", "mood", "duration", "space", "order"}
UNSAID = "unsaid"
DIST_WORDS = ("far", "very_far", "near")
PAN_WORDS = ("left", "right", "center")
INF = 10 ** 6

# Home beds of the 27 new roles (LABELLING.md section 10). `home_bed` reads
# orb.freetext.HOME / DRY first and this table only for a role missing there,
# so once the data package adds the new roles to HOME there is one definition
# (a test fails if both define a role and disagree). hiss is dry.
NEW_ROLE_HOME: dict[str, str | None] = {
    **{r: "room_cold" for r in (
        "bubbles", "drain", "trickle", "bottle_fill", "blender", "circular_saw", "fan", "hair_dryer",
        "motor_hum", "small_motor", "electric_toothbrush", "sand_pour", "zipper", "steam", "spray",
        "hand_clap", "finger_snap", "kettle_whistle", "electric_buzz", "electric_spark", ACT_ROLE)},
    "engine_rev": "traffic", "hail": "rain", "rain_on_roof": "rain", "wind_howl": "wind",
    "wind_whistle": "wind", "trees_rustle": "forest", "hiss": None, UNKNOWN_ROLE: None,
}

# Count words (LABELLING.md section 9): word -> (written count, accepted [lo, hi]).
COUNT_WORDS: dict[str, tuple[int, tuple[int, int]]] = {
    **dict.fromkeys(("a", "an", "one"), (1, (1, 1))),
    **dict.fromkeys(("a couple", "a pair", "twice", "double"), (2, (2, 2))),
    **dict.fromkeys(("a few", "some", "plural"), (3, (2, 4))),
    **dict.fromkeys(("several", "a series of"), (4, (3, 6))),
    **dict.fromkeys(("many", "lots of", "a burst", "a flurry", "a volley"), (6, (4, 8))),
}


# Closed word lists of the law (LABELLING.md sections 6, 15 and 16), printed for the
# labelers by ``scripts/check_labels.py --tables``. Only ROLE_OWN_MATERIAL is read
# by the scorer (in `canon`); the others are the labelers' lists.

# D5: a role named after its own object, with that object's one material. A label
# writes the material; the scorer treats it as equal to the bare role.
# From OBJECT_MATERIAL of the OBJECTS noun in the role's name, except car_door (a
# car's door is metal) and sliding_door (glass or wood: no one material); plus
# roles whose object has one obvious material but is not in OBJECTS.
ROLE_OWN_MATERIAL: dict[str, str] = {
    "door_slam": "wood", "cabinet_close": "wood", "chair_scrape": "wood", "can_opening": "metal",
    "cutlery_clink": "metal", "book_close": "paper", "rock_fall": "stone", "cup_set_down": "ceramic",
    "bottle_open_fizz": "glass", "bottle_fill": "glass", "bouncing_ball": "rubber",
    "branch_snap": "wood", "coin_drop": "metal", "door_open_creak": "wood", "plastic_bag_rustle": "plastic",
    "car_door": "metal",
    **dict.fromkeys(("sword_draw", "sword_clash", "hammer_nail", "shell_drop", "bell", "church_bell",
                     "bicycle_bell", "metal_clang"), "metal"),
}
ROLE_OWN_MATERIAL_NONE = ("sliding_door",)  # an object noun in the name but no one material

# B4: a gerund or present verb with no count, on a hit-kind sound.
ONE_SHOT_VERBS = ("break", "shatter", "smash", "crash", "slam", "pop", "burst", "explode", "snap", "crack",
                  "split", "open", "close", "shut", "drop", "fall", "land", "splash", "flush", "tear", "rip",
                  "strike", "flick", "zip", "unzip", "fire", "set down", "place")  # -> [1, 1]
REPEAT_VERBS = ("beep", "knock", "rap", "tap", "drip", "click", "clink", "clap", "bang", "thud", "thump",
                "pound", "hammer", "chop", "clatter", "hoot", "chirp", "tweet", "croak", "ring", "honk",
                "squeak", "creak")  # -> [2, 4]

# Section 6 with 15.2, 15.3 and 16 (E2, E12, S1): level -> words.
SIZE_WORDS: dict[str, tuple[str, ...]] = {
    "vlow": ("tiny", "miniature", "very small"), "low": ("small", "little", "thin"),
    "high": ("big", "large", "thick"), "vhigh": ("huge", "giant", "massive", "enormous"),
}
FORCE_WORDS: dict[str, tuple[str, ...]] = {
    "vlow": ("very soft", "very quiet", "barely audible", "very gentle", "almost silent"),
    "low": ("soft", "quiet", "gentle", "faint", "subtle", "light", "delicate", "low-volume"),
    "high": ("loud", "hard", "strong", "powerful", "forceful", "booming", "heavy", "firm", "firmly", "solid"),
    "vhigh": ("very loud", "violent", "deafening", "thunderous"),
}
STRENGTHENERS = ("very", "extremely", "really", "super", "so", "incredibly", "insanely", "ultra", "extra",
                 "mega", "crazy", "way too", "as ... as possible")  # -> the v-level
HEDGES = ("slightly", "a bit", "a little", "kind of", "kinda", "sort of", "somewhat", "fairly", "pretty",
          "quite", "rather", "medium", "moderately")  # -> the plain level

# C12: the event role a bed's distance moves to (in an alt, at distance far).
BED_EVENT: dict[str, str] = {"storm": "thunder", "ocean": "wave_crash", "harbor": "wave_crash",
                             "fire": "fire_crackle", "campfire": "fire_crackle", "wind": "wind_gust",
                             "traffic": "car_pass", "rain": "rain_on_roof"}


def count_range(word: str | int) -> list[int]:
    """The accepted [lo, hi] of a count word ("plural" = a bare plural of a countable hit), or of an exact number."""
    if isinstance(word, int) and not isinstance(word, bool):
        if not 1 <= word <= MAX_EVENTS:
            raise ValueError(f"an exact count is 1..{MAX_EVENTS}")
        return [word, word]
    return list(COUNT_WORDS[word][1])


def fit_counts(counts: list[int]) -> list[int]:
    """Written counts over `MAX_EVENTS` in total: reduce the largest first, never below 1 (section 9)."""
    out = list(counts)
    if len(out) > MAX_EVENTS:
        raise ValueError(f"more than {MAX_EVENTS} distinct sounds")
    while sum(out) > MAX_EVENTS:
        i = max(range(len(out)), key=lambda k: (out[k], -k))
        out[i] -= 1
    return out


# role -> (action, obj, material) for the legacy roles that are an act address
_LEGACY_IMAGE: dict[str, tuple[str, str | None, str]] = {r: k for k, r in LEGACY_EXACT.items()}


def canon(role: str, action: str | None, obj: str | None, material: str | None) -> tuple:
    """The canonical address of a sound (LABELLING.md section 4, "Scorer canonicalisation").

    * an act event with an object and no material takes `OBJECT_MATERIAL[obj]`;
    * an act address in `LEGACY_EXACT` is that legacy role;
    * a legacy-exact role with its own material is the role with no material;
    * a legacy-exact role with another material is the act address with it;
    * a role named after its own object, with that object's material
      (`ROLE_OWN_MATERIAL`, LABELLING 16 D5), is the role with no material.
    """
    if role == ACT_ROLE:
        if material is None and obj is not None:
            material = OBJECT_MATERIAL[obj]
        key = (action, obj, material)
        if material is not None and key in LEGACY_EXACT:
            return (LEGACY_EXACT[key], None, None, None)
        return (ACT_ROLE, action, obj, material)
    if role in _LEGACY_IMAGE and material is not None:
        a, o, m = _LEGACY_IMAGE[role]
        if material == m:
            return (role, None, None, None)
        return canon(ACT_ROLE, a, o, material)
    if material is not None and ROLE_OWN_MATERIAL.get(role) == material:
        return (role, None, None, None)  # D5
    return (role, None, None, material)


def _as_list(v: Any, default: list) -> list:
    if v is None:
        return list(default)
    return list(v) if isinstance(v, (list, tuple)) else [v]


class Sound:
    """One wanted (or optional) sound of a v3 label."""

    def __init__(self, d: dict | str, optional: bool = False):
        if isinstance(d, str):
            d = {"role": [d]}
        self.d = d
        self.optional = optional
        self.roles = _as_list(d.get("role"), [])
        self.is_unknown = self.roles == [UNKNOWN_ROLE]
        lo, hi = (0, INF) if optional else tuple(d.get("count", (1, 1)))
        self.lo, self.hi = int(lo), int(hi)
        self.kind = _as_list(d.get("kind"), [])
        self.fields = {f: _as_list(d.get(f, [None]), [None]) for f in FIELDS}
        self.distance = d.get("distance")
        self.pan = d.get("pan")
        actions = _as_list(d.get("action"), [None])
        objs = _as_list(d.get("obj"), [None])
        mats = _as_list(d.get("material"), [None])
        addr = set()
        for r in self.roles:
            if r == UNKNOWN_ROLE:
                continue
            for m in mats:
                if r == ACT_ROLE:
                    for a in actions:
                        for o in objs:
                            if a is not None:
                                addr.add(canon(r, a, o, m))
                else:
                    addr.add(canon(r, None, None, m))
        self.addresses = addr

    def eligible(self, e) -> bool:
        if self.is_unknown:
            return e.role == UNKNOWN_ROLE and e.kind in self.kind
        if e.role == UNKNOWN_ROLE:
            return False
        return canon(e.role, e.action, e.obj, e.material) in self.addresses

    def fields_ok(self, e) -> bool:
        if self.is_unknown:
            return True
        return all(getattr(e, f) in self.fields[f] for f in FIELDS)


def _default_gain(e) -> float:
    return event_style(e.role, e.action)[2]


def _effective_db(e) -> float:
    """Level against the role default, with a free-field distance folded in (LABELLING.md section 11)."""
    rel = e.gain_db - _default_gain(e)
    if e.distance is not None:
        rel -= 20.0 * math.log10(e.distance / 1.0)
    return rel


def _distance_ok(e, want, space: str) -> bool:
    if space != NO_SPACE:
        from .render.space import default_distance
        from .spacewords import metres

        target = float(want) if not isinstance(want, str) else metres(space, want.replace("_", " "))
        d = e.distance if e.distance is not None else default_distance(space)
        return abs(math.log2(d / target)) <= 0.6
    rel = _effective_db(e)
    if want in ("far", "very_far"):
        return rel <= -6.0
    return 1.0 <= rel <= 8.0  # near


def _pan_ok(e, want: str) -> bool:
    if want == "left":
        return e.pan <= -0.25
    if want == "right":
        return e.pan >= 0.25
    return abs(e.pan) < 0.25


def _assign(sounds: list[Sound], events: list) -> list[int | None]:
    """Each event -> the index of the sound it counts for (None: no sound takes it).

    An event that some sound accepts always counts for one of them; with a
    choice, the assignment that satisfies the most sounds wins (then the most
    counts in range, then the most events with accepted fields)."""
    elig = [[i for i, s in enumerate(sounds) if s.eligible(e)] for e in events]
    fok = [[sounds[i].fields_ok(e) if i in el else False for i in range(len(sounds))]
           for e, el in zip(events, elig)]
    multi = [k for k, el in enumerate(elig) if len(el) > 1]
    base = [el[0] if len(el) == 1 else None for el in elig]

    def value(assign):
        n = [0] * len(sounds)
        bad = [False] * len(sounds)
        good_events = 0
        for k, i in enumerate(assign):
            if i is None:
                continue
            n[i] += 1
            if fok[k][i]:
                good_events += 1
            else:
                bad[i] = True
        in_range = [s.lo <= n[i] <= s.hi for i, s in enumerate(sounds)]
        full = sum(r and not b for r, b in zip(in_range, bad))
        return (full, sum(in_range), good_events)

    total = 1
    for k in multi:
        total *= len(elig[k])
    if total <= 20000:
        best, best_v = None, None
        for combo in itertools.product(*[elig[k] for k in multi]):
            a = list(base)
            for k, i in zip(multi, combo):
                a[k] = i
            v = value(a)
            if best_v is None or v > best_v:
                best, best_v = a, v
        return best
    # too many choices: greedy, each event to the sound furthest below its range
    a = list(base)
    n = defaultdict(int)
    for k, i in enumerate(a):
        if i is not None:
            n[i] += 1
    for k in multi:
        i = max(elig[k], key=lambda j: (fok[k][j], sounds[j].lo - n[j], -n[j]))
        a[k] = i
        n[i] += 1
    return a


def home_bed(role: str) -> str | None:
    """A role's home bed: `orb.freetext.HOME` / `DRY` first (the one definition
    once the new roles are there), `NEW_ROLE_HOME` only for roles missing in both.
    None = dry (no home bed beyond none / room_cold)."""
    from .freetext import DRY, HOME

    if role in HOME:
        return HOME[role]
    if role in DRY:
        return None
    if role in NEW_ROLE_HOME:
        return NEW_ROLE_HOME[role]
    return "room_cold"


def _home_beds(sounds: list[Sound]) -> set[str]:
    beds = {NO_BED, "room_cold"}
    for s in sounds:
        for r in s.roles:
            b = home_bed(r)
            if b:
                beds.add(b)
    return beds


def duration_ok(got: float, want) -> bool:
    """A said duration: a number passes within max(0.5 s, 10%); a bound [lo, hi] (hi may be
    None) passes lo <= got <= hi with no tolerance (LABELLING.md 16, N3)."""
    if isinstance(want, list):
        lo, hi = want
        return lo <= got and (hi is None or got <= hi)
    d = float(want)
    return abs(got - d) <= max(0.5, 0.1 * d)


def _score_v3_one(row: dict, spec) -> dict:
    wanted = [Sound(d) for d in row.get("sounds") or []]
    optional = [Sound(d, optional=True) for d in row.get("optional") or []]
    sounds = wanted + optional
    events = list(spec.events)
    assign = _assign(sounds, events)
    by_sound: dict[int, list] = defaultdict(list)
    for e, i in zip(events, assign):
        if i is not None:
            by_sound[i].append(e)
    named = [i for i, s in enumerate(wanted) if not s.is_unknown]
    unk = [i for i, s in enumerate(wanted) if s.is_unknown]

    ok: dict[str, Any] = {}
    in_range = {i: sounds[i].lo <= len(by_sound[i]) <= sounds[i].hi for i in range(len(sounds))}
    ok["roles"] = all(in_range[i] for i in named)
    ok["extras"] = all(i is not None for e, i in zip(events, assign) if e.role != UNKNOWN_ROLE)
    bed = row.get("bed")
    accepted_beds = _home_beds(wanted) if bed == UNSAID else set(bed or ())
    ok["texture"] = spec.texture in accepted_beds
    ok["bed_level"] = spec.bed_level in _as_list(row.get("bed_level", [None]), [None])
    ok["fields"] = all(sounds[i].fields_ok(e) for e, i in zip(events, assign) if i is not None)
    ok["unknown"] = (all(in_range[i] for i in unk)
                     and all(i is not None for e, i in zip(events, assign) if e.role == UNKNOWN_ROLE))
    stated: dict[str, bool] = {}
    if row.get("mood"):
        stated["mood"] = spec.mood in row["mood"]
    if row.get("duration"):
        stated["duration"] = duration_ok(spec.duration, row["duration"])
    space_said = "space" in row
    spaces = _as_list(row.get("space"), [NO_SPACE])  # one or more accepted spaces (LABELLING.md 15.6)
    ok_space = spec.space in spaces
    # distance targets are read in the Spec's space when it is an accepted one, else in the label's first
    label_space = spec.space if ok_space else spaces[0]
    dist = [i for i in named if wanted[i].distance is not None]
    if dist:
        stated["distance"] = all(by_sound[i] and all(_distance_ok(e, wanted[i].distance, label_space)
                                                     for e in by_sound[i]) for i in dist)
    if row.get("order"):
        def first(i):
            return min((e.t for e in by_sound[i]), default=None)
        stated["order"] = all(first(a) is not None and first(b) is not None and first(a) < first(b)
                              for a, b in row["order"])
    pans = [i for i in named if wanted[i].pan is not None]
    if pans:
        stated["pan"] = all(by_sound[i] and all(_pan_ok(e, wanted[i].pan) for e in by_sound[i]) for i in pans)
    if space_said:
        stated["space"] = ok_space
    ok.update(stated)
    ok["all"] = all(ok[c] for c in V3_ALWAYS) and all(stated.values())
    if not space_said:
        ok["space"] = ok_space  # reported against "none", not in "all"
    ok["present"] = all(len(by_sound[i]) >= 1 for i in named if wanted[i].lo >= 1)
    if ok["present"]:
        ok["counts"] = ok["roles"]
    ok["_assign"] = assign
    ok["_sounds"] = row.get("sounds") or []
    return ok


def score_v3(row: dict, spec, resolve: bool = True) -> dict:
    """v3 row: with ``alt`` labelings, the one the Spec fits best.

    ``resolve`` adds "resolve" (see `resolve_report`), which never counts in "all"."""
    def frac(ok):
        vals = [v for v in ok.values() if isinstance(v, bool)]
        return sum(vals) / len(vals)

    best = _score_v3_one(row, spec)
    for alt in row.get("alt") or ():
        if best["all"]:
            break
        ok = _score_v3_one({**row, **alt, "alt": None}, spec)
        if ok["all"] or frac(ok) > frac(best):
            best = ok
    assign, sounds = best.pop("_assign"), best.pop("_sounds")
    if resolve:
        best["resolve"] = resolve_report(sounds, assign, spec)
    return best


def resolve_report(sounds: list, assign: list, spec) -> dict | None:
    """Per wanted sound: how its first matched event resolves (exact / family /
    nearest / none), or "missing". Never part of "all"."""
    try:
        from .render.resolve import resolve_spec_report

        rep = resolve_spec_report(spec)
    except Exception:  # the resolver is optional for scoring
        return None
    # resolve_spec_report indexes score_from_spec's events, which drop events too short to play
    playable = [k for k, e in enumerate(spec.events) if min(e.dur, spec.duration - e.t) > 0.02]
    quality = {k: "exact" for k in playable}  # a plain legacy event renders as itself
    for r in rep:
        if r.get("event") != "bed":
            quality[playable[r["event"]]] = r["quality"]
    out = dict.fromkeys(RESOLVE_KEYS, 0)
    wanted = [Sound(d) for d in sounds]
    for i, s in enumerate(wanted):
        if s.is_unknown:
            continue
        ks = [k for k, a in enumerate(assign) if a == i]
        out[quality.get(ks[0], "none") if ks else "missing"] += 1
    return out


def score(row: dict, spec) -> dict:
    """Score a Spec against a label row of either schema."""
    return score_v3(row, spec) if is_v3(row) else score_old(row, spec)


def no_spec(row: dict) -> dict:
    return dict(V3_NO_SPEC if is_v3(row) else OLD_NO_SPEC)


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------

ROLES = set(EVENT_ROLES)
BEDS = set(BED_CHOICES)
OLD_ROW_KEYS = {"prompt", "roles", "optional", "accept", "alt", "any_of", "texture", "mood", "intensity",
                "duration", "tags", "unknown", "note", "source", "v2_note"}


def _check_list(where: str, v: Any, allowed, errs: list, allow_none: bool = True) -> None:
    if not isinstance(v, list) or not v:
        errs.append(f"{where}: must be a non-empty list")
        return
    for x in v:
        if x is None and allow_none:
            continue
        if x not in allowed:
            errs.append(f"{where}: {x!r} is not a known value")
    if len(set(map(str, v))) != len(v):
        errs.append(f"{where}: duplicate value")


def _check_sound(where: str, d: Any, errs: list, optional: bool, has_space: bool) -> None:
    if isinstance(d, str):
        if not optional:
            errs.append(f"{where}: a wanted sound must be an object")
        elif d not in ROLES or d in (ACT_ROLE, UNKNOWN_ROLE):
            errs.append(f"{where}: {d!r} is not a named role")
        return
    if not isinstance(d, dict):
        errs.append(f"{where}: must be an object")
        return
    for k in d:
        if k not in SOUND_KEYS:
            errs.append(f"{where}: unknown key {k!r}")
    roles = d.get("role")
    _check_list(f"{where}.role", roles, ROLES, errs, allow_none=False)
    roles = roles if isinstance(roles, list) else []
    if UNKNOWN_ROLE in roles:
        if roles != [UNKNOWN_ROLE]:
            errs.append(f"{where}: an unknown sound has role ['unknown'] only")
        _check_list(f"{where}.kind", d.get("kind"), UNKNOWN_KINDS, errs, allow_none=False)
        extra = [k for k in d if k not in ("role", "kind", "count", "note")]
        if extra:
            errs.append(f"{where}: an unknown sound takes only kind and count, not {', '.join(extra)}")
        if optional:
            errs.append(f"{where}: an unknown sound cannot be optional")
    elif "kind" in d:
        errs.append(f"{where}: kind is only for an unknown sound")
    if ACT_ROLE in roles:
        _check_list(f"{where}.action", d.get("action"), ACTIONS, errs, allow_none=False)
        if "obj" in d:
            _check_list(f"{where}.obj", d["obj"], OBJECTS, errs)
    else:
        for k in ("action", "obj"):
            if k in d:
                errs.append(f"{where}: {k} needs role 'act' among the roles")
    if "material" in d:
        _check_list(f"{where}.material", d["material"], MATERIALS, errs)
    if "on" in d:
        _check_list(f"{where}.on", d["on"], MATERIALS, errs)
    for f in LEVEL_FIELDS:
        if f in d:
            _check_list(f"{where}.{f}", d[f], LEVELS, errs)
    if "motion" in d:
        _check_list(f"{where}.motion", d["motion"], MOTIONS, errs)
    if "count" in d:
        if optional:
            errs.append(f"{where}: an optional sound has no count")
        c = d["count"]
        if (not isinstance(c, list) or len(c) != 2 or not all(isinstance(x, int) and not isinstance(x, bool) for x in c)
                or not 0 <= c[0] <= c[1] <= MAX_EVENTS):
            errs.append(f"{where}.count: must be [lo, hi] with 0 <= lo <= hi <= {MAX_EVENTS}")
    elif not optional:
        errs.append(f"{where}: a wanted sound needs a count")
    if "distance" in d:
        v = d["distance"]
        if isinstance(v, str):
            if v not in DIST_WORDS:
                errs.append(f"{where}.distance: {v!r} is not one of {', '.join(DIST_WORDS)} or metres")
        elif isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.25 <= v <= 300:
            errs.append(f"{where}.distance: must be a word or metres in [0.25, 300]")
        elif not has_space:
            errs.append(f"{where}.distance: metres with no place are not labelled (LABELLING.md section 11)")
    if "pan" in d and d["pan"] not in PAN_WORDS:
        errs.append(f"{where}.pan: {d['pan']!r} is not one of {', '.join(PAN_WORDS)}")
    if optional:
        for k in ("distance", "pan"):
            if k in d:
                errs.append(f"{where}: an optional sound has no {k}")


def _check_v3_body(where: str, row: dict, errs: list, full: bool) -> None:
    has_space = isinstance(row.get("space"), list) and any(s != NO_SPACE for s in row["space"])
    if full or "sounds" in row:
        sounds = row.get("sounds")
        if not isinstance(sounds, list):
            errs.append(f"{where}.sounds: must be a list")
            sounds = []
        for i, d in enumerate(sounds):
            _check_sound(f"{where}.sounds[{i}]", d, errs, False, has_space)
        n_min = sum(d.get("count", [0])[0] for d in sounds if isinstance(d, dict) and isinstance(d.get("count"), list))
        if n_min > MAX_EVENTS:
            errs.append(f"{where}.sounds: the counts need at least {n_min} events, over {MAX_EVENTS}")
        if "order" in row:
            o = row["order"]
            if not isinstance(o, list) or not all(isinstance(p, list) and len(p) == 2 and all(
                    isinstance(x, int) and 0 <= x < len(sounds) for x in p) and p[0] != p[1] for p in o):
                errs.append(f"{where}.order: must be a list of [i, j] sound indices")
    if "optional" in row:
        if not isinstance(row["optional"], list):
            errs.append(f"{where}.optional: must be a list")
        else:
            for i, d in enumerate(row["optional"]):
                _check_sound(f"{where}.optional[{i}]", d, errs, True, has_space)
    if full or "bed" in row:
        bed = row.get("bed")
        if bed != UNSAID:
            _check_list(f"{where}.bed", bed, BEDS, errs, allow_none=False)
    if "bed_level" in row:
        _check_list(f"{where}.bed_level", row["bed_level"], LEVELS, errs)
        if row.get("bed") == [NO_BED] and any(v is not None for v in row["bed_level"]):
            errs.append(f"{where}.bed_level: a bed level needs a bed")
    if row.get("mood") is not None:
        _check_list(f"{where}.mood", row["mood"], MOODS, errs, allow_none=False)
    if row.get("duration") is not None:
        d = row["duration"]

        def num(x):
            return isinstance(x, (int, float)) and not isinstance(x, bool)
        if isinstance(d, list):
            if (len(d) != 2 or not num(d[0]) or d[0] < 0 or not (d[1] is None or num(d[1]))
                    or (d[1] is None and d[0] <= 0) or (d[1] is not None and d[1] <= d[0])):
                errs.append(f"{where}.duration: a bound is [lo, hi] with 0 <= lo < hi, or [lo, null] with lo > 0")
        elif not num(d) or d <= 0:
            errs.append(f"{where}.duration: must be a positive number of seconds or a bound [lo, hi]")
    if "space" in row:
        _check_list(f"{where}.space", row["space"], set(SPACES) | {NO_SPACE}, errs, allow_none=False)


def check_row(row: Any) -> list[str]:
    """Every defect of one label row (empty when valid), for either schema."""
    errs: list[str] = []
    if not isinstance(row, dict):
        return ["row: must be an object"]
    if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
        errs.append("prompt: missing")
    if not isinstance(row.get("tags"), list) or not all(isinstance(t, str) for t in row.get("tags") or []):
        errs.append("tags: must be a list of strings")
    if not is_v3(row):
        return errs + _check_old(row)
    for k in row:
        if k not in ROW_KEYS:
            errs.append(f"unknown key {k!r}")
    _check_v3_body("row", row, errs, full=True)
    alts = row.get("alt")
    if alts is not None:
        if not isinstance(alts, list):
            errs.append("alt: must be a list")
        else:
            for j, a in enumerate(alts):
                if not isinstance(a, dict) or not a:
                    errs.append(f"alt[{j}]: must be a non-empty object")
                    continue
                for k in a:
                    if k not in ALT_KEYS:
                        errs.append(f"alt[{j}]: key {k!r} cannot be replaced")
                if "sounds" in a and "order" not in a and row.get("order"):
                    # A2: alt keys replace whole, so the base pairs would index the alt's own sounds
                    errs.append(f"alt[{j}]: replaces sounds but not order; restate order ([] for no sequence)")
                _check_v3_body(f"alt[{j}]", {**row, **a}, errs, full=False)
    return errs


def _check_old(row: dict) -> list[str]:
    errs = []
    for k in row:
        if k not in OLD_ROW_KEYS:
            errs.append(f"unknown key {k!r} (old schema)")
    roles = row.get("roles")
    if not isinstance(roles, dict):
        errs.append("roles: must be an object")
        roles = {}
    for r, c in roles.items():
        if r not in ROLES:
            errs.append(f"roles: {r!r} is not a role")
        if not (isinstance(c, list) and len(c) == 2 and 0 <= c[0] <= c[1]):
            errs.append(f"roles.{r}: must be [lo, hi]")
    for r in row.get("optional") or []:
        if r not in ROLES:
            errs.append(f"optional: {r!r} is not a role")
    for r in row.get("any_of") or []:
        if r not in ROLES:
            errs.append(f"any_of: {r!r} is not a role")
    for r, alts in (row.get("accept") or {}).items():
        for a in alts:
            if a not in ROLES:
                errs.append(f"accept.{r}: {a!r} is not a role")
    for t in row.get("texture") or []:
        if t not in BEDS:
            errs.append(f"texture: {t!r} is not a bed")
    if not row.get("texture"):
        errs.append("texture: must be a non-empty list")
    for m in row.get("mood") or []:
        if m not in MOODS:
            errs.append(f"mood: {m!r} is not a mood")
    if row.get("intensity") not in (None, "soft", "loud"):
        errs.append("intensity: must be soft, loud or null")
    return errs


assert set(NEW_ROLE_HOME) <= set(EVENT_ROLES)
assert all(b is None or b in TEXTURES for b in NEW_ROLE_HOME.values())
