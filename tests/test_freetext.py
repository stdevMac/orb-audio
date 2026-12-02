"""The free-text generator, the hand-written evaluation sets and their scorer.

The generator (src/orb/freetext.py) writes the planner's training rows, so a
broken table there must fail a test, not a training run. The evaluation sets
are the ruler the planner is measured with: the old files stay frozen, none of
their prompts may reach training, and the scorer's numbers are checked here.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import eval_freetext  # noqa: E402
import gen_freetext  # noqa: E402

import orb.freetext as freetext  # noqa: E402
from orb.api import dict_to_spec  # noqa: E402
from orb.grammar import EVENT_STYLE, MAX_EVENTS, MOODS, NO_BED, TEXTURES  # noqa: E402
from orb.score import EVENT_ROLES  # noqa: E402
from orb.tools import validate_spec  # noqa: E402

DATA = ROOT / "data"
# The generator's own cap (the one `freetext.compose` raises at); the Spec's is `orb.grammar.MAX_EVENTS`.
GEN_MAX = freetext.MAX_EVENTS
SEED = 20261124
N_ROWS = 500

# The old evaluation files never change; relabelling goes into *_v2labels.jsonl.
FROZEN = {
    "freetext_eval.jsonl": "7950a21c4316dbb0370535a93192558fd247e8e34b3c887c9396b6d5f48151b8",
    "freetext_blind.jsonl": "3cd69f39050b083469b7b833a8c0ac2ddea187c6019938f8952cafc463b04c83",
    "feedback_eval.jsonl": "63c87e2c02faaf140f186fd06fc43ecb69665c5ff3f8b96d90b12537346b35c9",
}
V2LABELS = {
    "freetext_eval.jsonl": "freetext_eval_v2labels.jsonl",
    "freetext_blind.jsonl": "freetext_blind_v2labels.jsonl",
    "feedback_eval.jsonl": "feedback_eval_v2labels.jsonl",
}
BLIND_V2 = "freetext_blind_v2.jsonl"
BEDS = set(TEXTURES) | {NO_BED}
# Animal calls: the blind set has no vocal sounds, so these three are never asked for.
NOT_ASKED = {"bird_chirp", "frog", "owl"}
VAGUE = ("a couple of", "a few", "several", "twice")


def load(name: str) -> list[dict]:
    with open(DATA / name) as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def labelings(row: dict) -> list[dict]:
    return [row] + [{**row, **alt} for alt in row.get("alt") or []]


def spec_of(roles, texture="none", mood="neutral", duration=4.0, gain=None):
    """The part of a Spec the scorer reads."""
    events = [SimpleNamespace(role=r, gain_db=EVENT_STYLE[r][2] if gain is None else EVENT_STYLE[r][2] + gain)
              for r in roles]
    return SimpleNamespace(events=events, texture=texture, mood=mood, duration=duration)


# ---------------------------------------------------------------- generator


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    return list(gen_freetext.generate(N_ROWS, SEED))


def test_generator_writes_valid_specs(rows):
    assert len(rows) == N_ROWS
    for row in rows:
        assert isinstance(row["caption"], str) and row["caption"].strip()
        out = validate_spec(row["spec"])
        assert out["valid"], (row["caption"], out["errors"])
        spec = dict_to_spec(row["spec"])
        assert len(spec.events) <= GEN_MAX
        assert spec.texture in BEDS and spec.mood in MOODS
        for ev in spec.events:
            assert ev.role in EVENT_ROLES, (row["caption"], ev.role)


def test_generator_is_deterministic(rows):
    again = list(gen_freetext.generate(20, SEED))
    assert again == rows[:20]


def test_generator_covers_many_roles(rows):
    seen = {e["role"] for row in rows for e in row["spec"]["events"]}
    assert len(seen) >= 60, len(seen)


@pytest.mark.parametrize("table", ["ROLE_PHRASES", "COUNTABLE", "SPACING", "HOLD", "CONTINUOUS", "HOME", "DRY",
                                   "ROLE_MOOD"])
def test_phrase_table_roles_are_real(table):
    obj = getattr(freetext, table)
    unknown = set(obj) - set(EVENT_ROLES)
    assert not unknown, f"{table}: not in EVENT_ROLES: {sorted(unknown)}"


def test_affinity_table_is_beds_to_roles():
    for bed, roles in freetext._AFFINITY.items():
        assert bed in BEDS, bed
        unknown = set(roles) - set(EVENT_ROLES)
        assert not unknown, (bed, sorted(unknown))


def test_role_phrases_are_text():
    for role, phrases in freetext.ROLE_PHRASES.items():
        assert phrases, role
        for p in phrases:
            text = p if isinstance(p, str) else p[0]
            assert isinstance(text, str) and text.strip(), (role, p)


def test_scene_phrase_roles_are_real():
    for name, (phrases, texture, mood, events) in freetext.SCENE_PHRASES.items():
        assert phrases and all(isinstance(p, str) and p.strip() for p in phrases), name
        assert texture in BEDS and mood in MOODS, name
        for role, count, _mod in events:
            assert role in EVENT_ROLES, (name, role)
            assert 1 <= count <= GEN_MAX, (name, role)


# ---------------------------------------------------------------- training never sees an evaluation prompt


def test_default_exclude_is_every_hand_written_set():
    names = {Path(p).name for p in gen_freetext.DEFAULT_EXCLUDE}
    assert names == set(FROZEN) | {BLIND_V2}
    for p in gen_freetext.DEFAULT_EXCLUDE:
        assert Path(p).exists(), p


def test_banned_prompts_cover_every_evaluation_row():
    banned = gen_freetext.load_banned(gen_freetext.DEFAULT_EXCLUDE)
    for name in [*FROZEN, BLIND_V2]:
        for row in load(name):
            assert gen_freetext.norm(row["prompt"]) in banned, (name, row["prompt"])
    assert gen_freetext.norm("  Three KNOCKS, on a door!! ") == "three knocks on a door"


def test_generator_skips_banned_prompts(rows):
    banned = {gen_freetext.norm(r["caption"]) for r in rows[:25]}
    out = list(gen_freetext.generate(N_ROWS, SEED, banned))
    kept = [r for r in out if r is not None]
    assert len(kept) == N_ROWS
    assert out.count(None) >= 25
    assert not {gen_freetext.norm(r["caption"]) for r in kept} & banned
    # punctuation and case do not get a banned prompt through
    loud = {gen_freetext.norm(r["caption"].upper() + " !!") for r in rows[:25]}
    assert loud == banned


def test_default_run_writes_no_evaluation_prompt(rows):
    banned = gen_freetext.load_banned(gen_freetext.DEFAULT_EXCLUDE)
    out = [r for r in gen_freetext.generate(N_ROWS, SEED, banned) if r is not None]
    assert not {gen_freetext.norm(r["caption"]) for r in out} & banned


# ---------------------------------------------------------------- the frozen sets and their v2 labels


@pytest.mark.parametrize("name", sorted(FROZEN))
def test_old_sets_are_frozen(name):
    assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == FROZEN[name]


@pytest.mark.parametrize("name", sorted(V2LABELS))
def test_v2_labels_only_loosen(name):
    old, new = load(name), load(V2LABELS[name])
    assert [r["prompt"] for r in old] == [r["prompt"] for r in new]
    changed = 0
    for a, b in zip(old, new):
        for key in ("roles", "texture", "mood", "intensity", "duration", "tags", "any_of"):
            assert a.get(key) == b.get(key), (a["prompt"], key)
        assert set(a.get("optional") or []) <= set(b.get("optional") or []), a["prompt"]
        extra = {k: v for k, v in b.items() if k not in a}
        assert set(extra) <= {"accept", "alt", "v2_note"}, (a["prompt"], sorted(extra))
        if b != a:
            changed += 1
            assert b.get("v2_note"), a["prompt"]
    assert changed >= 1


@pytest.mark.parametrize("name", [*sorted(V2LABELS.values()), BLIND_V2])
def test_label_rows_are_well_formed(name):
    roles = set(EVENT_ROLES)
    for row in load(name):
        for lab in labelings(row):
            accept = lab.get("accept") or {}
            named = set(lab["roles"]) | set(lab.get("any_of") or []) | {a for alts in accept.values() for a in alts}
            if name == BLIND_V2:  # the frozen feedback file lists a bed among its optional roles
                named |= set(lab.get("optional") or [])
            assert named <= roles, (row["prompt"], sorted(named - roles))
            assert set(accept) <= set(lab["roles"]), row["prompt"]
            for r, (lo, hi) in lab["roles"].items():
                assert 0 <= lo <= hi <= MAX_EVENTS, (row["prompt"], r)
            if name == BLIND_V2:
                assert set(lab["texture"]) <= BEDS, row["prompt"]
                assert sum(lo for lo, _ in lab["roles"].values()) <= MAX_EVENTS, row["prompt"]
            assert lab["texture"], row["prompt"]
            if lab.get("mood"):
                assert set(lab["mood"]) <= set(MOODS), row["prompt"]
            assert lab.get("intensity") in (None, "soft", "loud"), row["prompt"]


# ---------------------------------------------------------------- blind set v2


def test_blind_v2_shape():
    rows = load(BLIND_V2)
    assert len(rows) == 200
    prompts = [gen_freetext.norm(r["prompt"]) for r in rows]
    assert len(set(prompts)) == 200
    others = {gen_freetext.norm(r["prompt"]) for name in FROZEN for r in load(name)}
    assert not set(prompts) & others
    tags = {"plain", "synonyms", "typos", "word_order", "modifiers", "counts", "sequence", "duration", "scene",
            "ui_game", "unsupported_mention", "mixed_long", "blind"}
    for r in rows:
        assert "blind" in r["tags"] and set(r["tags"]) <= tags, r["prompt"]
        assert r["roles"] or r.get("any_of") or r["texture"] != ["none"], r["prompt"]
        if r["duration"]:
            assert 2 <= r["duration"] <= 30 and "duration" in r["tags"], r["prompt"]
    n = {t: sum(t in r["tags"] for r in rows) for t in tags}
    assert n["counts"] >= 40 and n["mixed_long"] >= 40, n
    assert all(n[t] >= 4 for t in tags), n
    vague = [r for r in rows if "counts" in r["tags"] and any(v in r["prompt"].lower() for v in VAGUE)]
    assert len(vague) >= 15, len(vague)
    long_mixed = [r for r in rows if "mixed_long" in r["tags"]]
    assert all(len(r["roles"]) >= 3 for r in long_mixed)


def test_blind_v2_asks_for_every_role_it_can():
    asked = {r for row in load(BLIND_V2) for r in row["roles"]}
    # The v11 roles came after the blind set was written; it is not re-asked for them.
    from orb.semantics import V11_ROLES

    assert set(EVENT_ROLES) - asked - set(V11_ROLES) == NOT_ASKED


def test_blind_v2_is_not_template_text(rows):
    """No blind prompt is something the generator writes (same seed as the other tests, 500 rows)."""
    blind = {gen_freetext.norm(r["prompt"]) for r in load(BLIND_V2)}
    assert not blind & {gen_freetext.norm(r["caption"]) for r in rows}


# ---------------------------------------------------------------- scorer


def test_wilson_interval():
    lo, hi = eval_freetext.wilson(138, 209)
    assert lo == pytest.approx(0.5937, abs=5e-4) and hi == pytest.approx(0.7211, abs=5e-4)
    lo, hi = eval_freetext.wilson(35, 40)
    assert lo == pytest.approx(0.7389, abs=5e-4) and hi == pytest.approx(0.9454, abs=5e-4)
    assert eval_freetext.wilson(0, 10)[0] == pytest.approx(0.0, abs=1e-9)
    assert eval_freetext.wilson(10, 10)[1] == pytest.approx(1.0, abs=1e-9)
    assert eval_freetext.wilson(0, 0) == (0.0, 1.0)
    assert eval_freetext.rate([True, False, True, True]) == {"k": 3, "n": 4, "rate": 0.75,
                                                             "ci95": [0.3006, 0.9544]}


def test_score_without_new_fields_is_the_old_score():
    row = {"prompt": "x", "roles": {"knock": [3, 3]}, "optional": ["footsteps"], "texture": ["room_cold", "none"],
           "mood": None, "intensity": None, "duration": 4, "tags": []}
    ok = eval_freetext.score(row, spec_of(["knock"] * 3 + ["footsteps"], "room_cold"))
    assert ok["all"] and ok["roles"] and ok["extras"] and ok["texture"] and ok["duration"]
    ok = eval_freetext.score(row, spec_of(["knock"] * 2, "room_cold"))
    assert not ok["all"] and not ok["roles"] and ok["present"] and ok["counts"] is False
    ok = eval_freetext.score(row, spec_of(["door_slam"], "wind", duration=9.0))
    assert not ok["roles"] and not ok["extras"] and not ok["texture"] and not ok["duration"]
    assert not ok["present"] and "counts" not in ok


def test_accept_counts_towards_the_required_role():
    row = {"prompt": "x", "roles": {"car_pass": [2, 2]}, "accept": {"car_pass": ["engine"]}, "optional": [],
           "texture": ["traffic"], "mood": None, "intensity": "soft", "duration": None, "tags": []}
    assert eval_freetext.score(row, spec_of(["car_pass", "engine"], "traffic", gain=-6))["all"]
    assert eval_freetext.score(row, spec_of(["engine", "engine"], "traffic", gain=-6))["all"]
    three = eval_freetext.score(row, spec_of(["car_pass", "engine", "engine"], "traffic", gain=-6))
    assert not three["roles"] and three["present"] and three["extras"]
    assert not eval_freetext.score(row, spec_of(["engine", "engine"], "traffic"))["intensity"]
    plain = {**row, "accept": None}
    assert not eval_freetext.score(plain, spec_of(["engine", "engine"], "traffic", gain=-6))["all"]


def test_alt_labeling_passes_the_row():
    row = {"prompt": "a campfire crackling", "roles": {}, "optional": [], "texture": ["fire"], "mood": None,
           "intensity": None, "duration": None, "tags": [],
           "alt": [{"roles": {"fire_crackle": [1, 2]}, "texture": ["night", "none"]}]}
    assert eval_freetext.score(row, spec_of([], "fire"))["all"]
    assert eval_freetext.score(row, spec_of(["fire_crackle"], "night"))["all"]
    bad = eval_freetext.score(row, spec_of(["fire_crackle"], "ocean"))
    assert not bad["all"] and not bad["texture"] and bad["roles"]
    assert not eval_freetext.score(row, spec_of(["knock"], "fire"))["all"]


def test_detail_has_counts_and_intervals():
    res = [{"ok": {"all": True, "roles": True, "present": True, "counts": True, "extras": True, "texture": True}},
           {"ok": {"all": False, "roles": False, "present": False, "extras": True, "texture": True}}]
    d = eval_freetext.detail(res)
    assert d["pass"]["k"] == 1 and d["pass"]["n"] == 2
    assert d["present"]["k"] == 1 and d["counts"] == {"k": 1, "n": 1, "rate": 1.0, "ci95": d["counts"]["ci95"]}
    assert "mood" not in d


# ---------------------------------------------------------------- v10 additions (P14)


def test_space_places_read_back_as_their_space():
    from orb.spacewords import read_space

    for space, phrases in freetext.SPACE_PLACES.items():
        for p in phrases:
            for text in (f"a knock {p}", f"{p}, a door slam then footsteps"):
                assert read_space(text)[1].space == space, (text, read_space(text)[1].space)


def test_space_labels_agree_with_the_rules():
    from orb.grammar import SPACES
    from orb.spacewords import LEGACY_RULES, read_space

    seen, dists = set(), 0
    for row in gen_freetext.generate(3000, 7):
        _, hint = read_space(row["caption"], rules=LEGACY_RULES)  # the v10 generator labels with the legacy reading
        spec = dict_to_spec(row["spec"])
        assert spec.space == hint.space, row["caption"]
        if not hint:
            assert all(e.distance is None for e in spec.events), row["caption"]
        seen.add(spec.space)
        dists += any(e.distance is not None for e in spec.events)
    assert set(SPACES) <= seen
    assert dists > 60, dists


def test_a_distant_sound_in_a_place_keeps_its_gain_and_gets_a_distance():
    from orb.spacewords import FAR, metres

    intent = freetext.Intent([[freetext.Item("knock", level="distant", said="far away")]], "room_cold", "neutral")
    spec = freetext.label("a knock far away in a cathedral", intent)
    assert spec.space == "cathedral"
    (ev,) = spec.events
    assert ev.gain_db == freetext.compose(freetext.Intent([[freetext.Item("knock")]], "room_cold", "neutral")).events[0].gain_db
    assert ev.distance == metres("cathedral", FAR)
    # Without a place the rules leave it to the planner: -10 dB, as before.
    assert freetext.label("a knock far away", intent) == freetext.compose(intent)


def test_strikes_and_n_times_say_the_count():
    rng = np.random.default_rng(0)
    said = set()
    for _ in range(400):
        it = freetext.Item("church_bell", count=4)
        text = freetext._phrase(rng, it)
        said.add("strikes four" in text or "strikes 4" in text or "4 times" in text or "four" in text or "4" in text or "several" in text)
        if "strikes" in text:
            assert text.endswith(("four", "4")), text
    assert said == {True}
    texts = [freetext._phrase(rng, freetext.Item("knock", count=3)) for _ in range(300)]
    assert any(t.endswith("3 times") for t in texts)
    assert any(t.startswith("a few ") for t in texts) and not any(t.startswith("several ") for t in texts)
    four = [freetext._phrase(rng, freetext.Item("knock", count=4)) for _ in range(300)]
    assert any(t.startswith("several ") for t in four)
    two = [freetext._phrase(rng, freetext.Item("knock", count=2)) for _ in range(300)]
    assert any(t.startswith("a pair of ") for t in two) and any(t.startswith("a couple ") for t in two)


def test_roleless_clauses_ask_for_nothing():
    from orb.spacewords import read_space

    import re

    phrases = {f for ps in freetext.ROLE_PHRASES.values() for p in ps for f in p.split("|") if len(f) > 3}
    asks = {w for ws in freetext.MOOD_WORDS.values() for w in ws} | {w for ws, _ in freetext.MODS.values() for w in ws}
    asks |= {w for ws, _ in freetext.LENGTH_MODS.values() for w in ws}
    for clause in freetext.ROLELESS + [f.replace("{b}", "") for f in freetext.FRAMES]:
        assert not read_space(clause)[1], clause
        toks = set(clause.replace(":", " ").replace(".", " ").replace(",", " ").split())
        assert not toks & asks, (clause, toks & asks)
        hits = [p for p in phrases if re.search(rf"\b{re.escape(p)}\b", clause)]
        assert not hits, (clause, hits)


def test_long_framed_requests_have_three_to_five_sounds_over_a_bed():
    rng = np.random.default_rng(3)
    framed = 0
    for _ in range(3000):
        intent = freetext.sample_intent(rng)
        if "frame" not in intent.words:
            continue
        framed += 1
        roles = [it.role for step in intent.steps for it in step]
        assert 3 <= len(roles) <= 5 and len(set(roles)) == len(roles)
        assert intent.texture != NO_BED or "space_phrase" in intent.words  # an indoor place can drop an outdoor bed
        text = freetext.say(rng, intent)
        assert text
    assert 150 < framed < 500, framed


# -- compose: timing words, the event cap, the level extremes ---------------------


def _times(spec, role):
    return [e.t for e in spec.events if e.role == role]


def test_compose_raises_instead_of_cutting_past_max_events():
    I, N = freetext.Item, freetext.Intent
    ok = N([[I("knock", count=GEN_MAX)]], "room_cold", "neutral")
    assert len(freetext.compose(ok).events) == GEN_MAX
    over = N([[I("knock", count=GEN_MAX)], [I("door_slam")]], "room_cold", "neutral")
    assert freetext.n_events(over) == GEN_MAX + 1
    with pytest.raises(ValueError):
        freetext.compose(over)


def test_compose_without_timing_words_is_unchanged_by_the_new_fields():
    rng = np.random.default_rng(21)
    for _ in range(400):
        intent = freetext.sample_intent(rng)
        assert freetext.n_events(intent) <= GEN_MAX
        assert len(freetext.compose(intent).events) == freetext.n_events(intent)


def test_compose_start_and_end_move_items_out_of_step_order():
    I, N = freetext.Item, freetext.Intent
    spec = freetext.compose(N([[I("knock")], [I("door_slam")], [I("thunder", at="start")]], "rain", "dark"))
    assert _times(spec, "thunder")[0] < _times(spec, "knock")[0] < _times(spec, "door_slam")[0]
    spec = freetext.compose(N([[I("bell", at="end")], [I("knock")], [I("door_slam")]], "room_cold", "neutral",
                              duration=10.0))
    assert _times(spec, "knock")[0] < _times(spec, "door_slam")[0] < _times(spec, "bell")[0]
    bell = next(e for e in spec.events if e.role == "bell")
    assert bell.t + bell.dur == pytest.approx(10.0 - 0.3, abs=0.02)  # it closes the stated length


def test_compose_middle_sits_halfway():
    I, N = freetext.Item, freetext.Intent
    spec = freetext.compose(N([[I("knock")], [I("glass_break", at="middle")]], "room_cold", "tense", duration=12.0))
    assert _times(spec, "glass_break") == [pytest.approx(6.0, abs=0.01)]


def test_compose_pause_and_right_after_set_the_gap():
    I, N = freetext.Item, freetext.Intent
    plain = freetext.compose(N([[I("knock")], [I("door_slam")]], "room_cold", "neutral"))
    pause = freetext.compose(N([[I("knock")], [I("door_slam", after="pause")]], "room_cold", "neutral"))
    tight = freetext.compose(N([[I("knock")], [I("door_slam", after="right_after")]], "room_cold", "neutral"))
    gap = lambda s: _times(s, "door_slam")[0] - _times(s, "knock")[0]  # noqa: E731
    assert gap(pause) == pytest.approx(gap(plain) + freetext.GAPS["pause"], abs=0.02)
    assert gap(tight) < gap(plain)
    with_ = freetext.compose(N([[I("thunder"), I("glass_break", after="with")]], "rain", "tense"))
    assert _times(with_, "thunder") == _times(with_, "glass_break")


def test_label_keeps_timing_words_when_a_place_is_read():
    I, N = freetext.Item, freetext.Intent
    intent = N([[I("knock")], [I("thunder", at="start")]], "room_cold", "neutral")
    spec = freetext.label("thunder at the start, then a knock, in a cathedral", intent)
    assert spec.space != "none" and _times(spec, "thunder")[0] < _times(spec, "knock")[0]


def test_level_extremes_go_past_soft_and_loud():
    I, N = freetext.Item, freetext.Intent
    g = {lv: freetext.compose(N([[I("knock", level=lv)]], "room_cold", "neutral")).events[0].gain_db
         for lv in (None, "very_soft", "soft", "loud", "very_loud")}
    assert g["very_soft"] < g["soft"] < g[None] and g[None] <= g["loud"] <= g["very_loud"]
