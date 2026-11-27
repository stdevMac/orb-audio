"""Spec grammar, tokenizer and caption determinism."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")  # these tests need the torch install (pip install -e ".[train]")

import numpy as np

from orb.grammar import Spec, SpecEvent, caption, sample_spec, score_from_spec, spec_from_score
from orb.model.spec_tokenizer import (
    DIGIT,
    DUR,
    EVENT,
    EVENTS,
    MOOD,
    MOODVAL,
    ROLEVAL,
    SPEC,
    T,
    TEX,
    TEXVAL,
    SpecGrammar,
    SpecTokenizer,
)


def test_spec_score_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(20):
        spec = sample_spec(rng)
        score = score_from_spec(spec, with_music=False)
        score.validate()
        back = spec_from_score(score)
        assert back.duration == spec.duration
        assert back.texture == spec.texture
        assert back.mood == spec.mood
        assert len(back.events) == len(spec.events)
        for a, b in zip(back.events, spec.events):
            assert a.role == b.role
            assert abs(a.t - b.t) < 1e-6
            assert abs(a.dur - b.dur) < 1e-6
            assert abs(a.gain_db - b.gain_db) < 1e-6
            assert abs(a.pan - b.pan) < 1e-6
            assert a.seed == b.seed


def test_spec_tokenizer_roundtrip():
    rng = np.random.default_rng(1)
    tok = SpecTokenizer()
    for _ in range(20):
        spec = sample_spec(rng)
        ids = tok.encode_spec(spec)
        assert tok.decode_spec(ids) == spec


def test_grammar_accepts_encoded_spec():
    rng = np.random.default_rng(2)
    tok = SpecTokenizer()
    grammar = SpecGrammar()
    body = tok.encode_spec(sample_spec(rng), add_special=False)
    for token in body:
        assert token in grammar.allowed()
        grammar.advance(token)
    assert grammar.state == "DONE"


def test_grammar_masks_event_times_past_duration():
    grammar = SpecGrammar()
    prefix = (
        [SPEC, DUR]
        + [DIGIT + d for d in (0, 1, 2, 0, 0)]  # 1200 cs = 12.00 s
        + [TEX, TEXVAL, MOOD, MOODVAL, EVENTS, EVENT, ROLEVAL, T]
    )
    for token in prefix:
        assert token in grammar.allowed()
        grammar.advance(token)
    assert grammar.state == "T_DIGITS"
    allowed = grammar.allowed()
    assert DIGIT + 1 in allowed  # 1xxx can still fit under 1198 cs
    assert DIGIT + 9 not in allowed  # 9xxx cannot


def test_grammar_emits_end_events_at_max_events():
    """Eight events must still close with END_EVENTS, then END_SPEC."""
    from orb.grammar import MAX_EVENTS
    from orb.model.spec_tokenizer import END_EVENTS

    spec = Spec(
        12.0,
        "wind",
        "calm",
        [SpecEvent("click", 0.1 * i, 0.05, -10.0, 0.0, i) for i in range(MAX_EVENTS)],
    )
    tok = SpecTokenizer()
    grammar = SpecGrammar()
    body = tok.encode_spec(spec, add_special=False)
    for token in body:
        assert token in grammar.allowed()
        grammar.advance(token)
    assert grammar.state == "DONE"
    # At the event limit, only END_EVENTS is offered.
    grammar = SpecGrammar()
    for token in body[: body.index(END_EVENTS)]:
        grammar.advance(token)
    assert grammar.state == "EVENT_OR_END"
    assert grammar.allowed() == {END_EVENTS}


def test_caption_contains_every_event_field():
    rng = np.random.default_rng(3)
    spec = sample_spec(rng)
    score = score_from_spec(spec, with_music=False)
    text = caption(score)
    assert f"{spec.duration:.2f}-second" in text
    assert spec.texture.replace("_", " ") in text
    assert spec.mood in text
    for ev in score.events:
        assert f"@{ev.t:.2f}" in text
        assert f"{ev.dur:.2f}s" in text
        assert f"{ev.gain_db:+.0f}dB" in text
        assert f"#{ev.seed:02x}" in text


# ---------------------------------------------------------------- space and distance tokens (v10)


def _walk(grammar, body):
    for token in body:
        assert token in grammar.allowed(), (token, grammar.state)
        grammar.advance(token)
    assert grammar.state == "DONE"


def test_space_and_distance_round_trip():
    from orb.grammar import DIST_BUCKETS, NO_SPACE, SPACES
    from orb.model.spec_tokenizer import DIST_MARK, SPACE_MARK

    rng = np.random.default_rng(7)
    tok = SpecTokenizer()
    seen_space, seen_dist, n_free = set(), set(), 0
    for _ in range(300):
        spec = sample_spec(rng, space_p=1.0)
        ids = tok.encode_spec(spec)
        assert tok.decode_spec(ids) == spec
        _walk(SpecGrammar(space=True), tok.encode_spec(spec, add_special=False))
        assert (SPACE_MARK in ids) == (spec.space != NO_SPACE)
        assert ids.count(DIST_MARK) == sum(e.distance is not None for e in spec.events)
        seen_space.add(spec.space)
        seen_dist |= {e.distance for e in spec.events if e.distance is not None}
        n_free += spec.space == NO_SPACE
    assert seen_space == set(SPACES) | {NO_SPACE}
    assert seen_dist == set(DIST_BUCKETS)
    assert 20 < n_free < 120


def test_specs_without_space_encode_as_before():
    """space_p=0 draws the very same Specs, and they carry no new token."""
    from orb.model.spec_tokenizer import NOBED

    a, b = np.random.default_rng(3), np.random.default_rng(3)
    tok = SpecTokenizer()
    for _ in range(50):
        spec = sample_spec(a)
        assert spec == sample_spec(b, space_p=0.0)
        assert max(tok.encode_spec(spec)) <= NOBED


def test_caption_states_space_and_distance_and_parses_back():
    from orb.grammar import parse_caption

    rng = np.random.default_rng(11)
    for _ in range(100):
        spec = sample_spec(rng, space_p=1.0)
        score = score_from_spec(spec, with_music=False)
        back = parse_caption(caption(score))
        assert back.space == spec.space
        assert [e.distance for e in back.events] == [e.distance for e in spec.events]


def test_distance_snaps_to_the_nearest_bucket_in_log_distance():
    from orb.grammar import DIST_BUCKETS
    from orb.model.spec_tokenizer import quantize_distance

    assert quantize_distance(None) is None
    for d in DIST_BUCKETS:
        assert quantize_distance(d) == d
    assert quantize_distance(0.25) == 0.5 and quantize_distance(300.0) == 64.0
    assert quantize_distance(9.0) == 8.0 and quantize_distance(10.0) == 12.0  # sqrt(8*12) = 9.8
    tok = SpecTokenizer()
    spec = Spec(4.0, "wind", "calm", [SpecEvent("knock", 0.5, 0.2, -10.0, 0.0, 3, distance=10.0)], space="hall")
    assert tok.decode_spec(tok.encode_spec(spec)).events[0].distance == 12.0


def test_grammar_space_tokens_only_where_allowed():
    from orb.model.spec_tokenizer import (
        DIST_MARK,
        DISTVALS,
        END_EVENTS,
        NOBED,
        SPACE_MARK,
        SPACEVALS,
        VOCAB_SIZE,
    )

    tok = SpecTokenizer()
    spec = Spec(4.0, "wind", "calm", [SpecEvent("knock", 0.5, 0.2, -10.0, 0.0, 3, distance=4.0),
                                      SpecEvent("knock", 1.5, 0.2, -10.0, 0.0, 4)], space="cathedral")
    body = tok.encode_spec(spec, add_special=False)
    # An old planner's mask never offers a token it has no row for.
    old = SpecGrammar.for_vocab(468)
    assert not old.space and old.no_bed
    new = SpecGrammar.for_vocab(VOCAB_SIZE)
    assert new.space and new.no_bed
    seen = set()
    for token in body:
        allowed = new.allowed()
        seen |= allowed
        assert token in allowed
        if new.state in ("SPACE_VAL",):
            assert allowed == set(SPACEVALS)
        if new.state == "DIST_VAL":
            assert allowed == set(DISTVALS)
        new.advance(token)
    assert {SPACE_MARK, DIST_MARK} <= seen
    # One space per cue, one distance per event, none before the first event.
    g = SpecGrammar(space=True)
    for token in body[: body.index(SPACE_MARK) + 2]:
        g.advance(token)
    assert g.allowed() == {spec_tokenizer_events()}
    g = SpecGrammar(space=True)
    first_event = body.index(SPACE_MARK) + 3
    for token in body[:first_event]:
        g.advance(token)
    assert DIST_MARK not in g.allowed()
    i = body.index(DIST_MARK)
    g = SpecGrammar(space=True)
    for token in body[: i + 2]:
        g.advance(token)
    assert DIST_MARK not in g.allowed() and END_EVENTS in g.allowed()
    # The old grammar walks a space-free body exactly as before.
    plain = tok.encode_spec(Spec(4.0, "wind", "calm", [SpecEvent("knock", 0.5, 0.2, -10.0, 0.0, 3)]), add_special=False)
    _walk(SpecGrammar.for_vocab(468), plain)
    assert max(plain) <= NOBED


def spec_tokenizer_events():
    from orb.model.spec_tokenizer import EVENTS as ev

    return ev
