"""Honest unknowns: sounds ORB cannot make are named, not faked (roadmap 0.4)."""

import pytest

from orb.unknowns import UnsupportedPrompt, find_unknowns


@pytest.mark.parametrize("prompt, rewritten, label, closest", [
    ("a horse running on grass", "galloping hooves on grass", "horse", "galloping hooves"),
    ("a horse neighing then thunder", "thunder", "horse voice", ""),
    ("hummingbird wings as it flies near your ear", "soft fluttering whooshes as it flies near your ear",
     "hummingbird", "soft fluttering whooshes"),
    ("a dog barking while the mailman knocks", "the mailman knocks", "dog", ""),
    ("piano music playing as rain falls outside", "rain falls outside", "music", ""),
    ("a man shouting then a door slams", "a door slams", "scream or shout", ""),
    ("stadium crowd chanting, then fireworks", "stadium then fireworks", "crowd voices", ""),
    ("a voice saying hello then a chime", "a chime", "voice", ""),
    ("a leaf blower in the yard", "engine in the yard", "power tool", "engine"),
])
def test_unknown_is_named_and_swapped(prompt, rewritten, label, closest):
    text, notes = find_unknowns(prompt)
    assert text == rewritten
    assert [n.label for n in notes] == [label]
    assert notes[0].closest == closest
    assert label in notes[0].message


@pytest.mark.parametrize("prompt", [
    "rain on a tin roof, no dog", "rain without music", "birds singing in the morning", "applause from a crowd",
    "people clapping", "howling wind and a car horn honking", "orchestral trailer hit", "a bird flies by",
    "heels clicking on a wood floor", "thunder rumbling in the evening", "footsteps then a knock",
    "a knock on the door, a coin drops, glass shatters", "ui click, chime, pop",
    "hooves on cobblestones", "hoofbeats in the distance",
    "helicopter passing overhead", "a plane flies over", "a train goes by", "a chainsaw cutting a log",
    "a fly buzzing around the room", "bees buzzing in the garden",
    "a lawn mower in the yard", "a drill drilling into wood", "a car door slams", "a bicycle bell rings",
])
def test_supported_prompts_are_untouched(prompt):
    assert find_unknowns(prompt) == (prompt, [])


def test_closest_phrase_only_once():
    text, notes = find_unknowns("two horses and a pony galloping")
    assert text.count("galloping hooves") == 1 and len(notes) == 1


def test_every_label_has_a_kind():
    from orb.semantics import UNKNOWN_KINDS
    from orb.unknowns import _UNKNOWN, LABEL_KIND, kind_of

    assert set(LABEL_KIND) == {label for label, _, _ in _UNKNOWN}
    assert set(LABEL_KIND.values()) <= set(UNKNOWN_KINDS)
    voices = {"voice", "laughter", "crying", "scream or shout", "cough or sneeze", "singing", "crowd voices"}
    for label, kind in LABEL_KIND.items():
        want = ("voice" if label in voices else "music" if label == "music"
                else "machine" if label == "power tool" else "animal")
        assert kind == want, label
    assert kind_of("not a label") == "other"


@pytest.mark.parametrize("prompt, kind", [
    ("a horse running on grass", "animal"), ("a dog barking while the mailman knocks", "animal"),
    ("a man shouting then a door slams", "voice"), ("piano music playing as rain falls outside", "music"),
    ("a leaf blower in the yard", "machine"),
])
def test_the_kind_is_in_the_note(prompt, kind):
    _, notes = find_unknowns(prompt)
    assert notes[0].kind == kind and notes[0].to_dict()["kind"] == kind


def test_planner_unknown_and_text_check_are_reported_once():
    from orb.unknowns import merge_unknowns

    _, notes = find_unknowns("a dog barking while the mailman knocks")
    resolved = [{"event": 0, "address": "unknown:animal"}, {"event": 1, "address": "act:knock/door/wood"},
                {"event": 2, "address": "unknown:voice"}, {"event": 3, "address": "unknown:voice"},
                {"event": 4, "address": "unknown:other"}]
    out = merge_unknowns(notes, resolved)
    assert [(n.label, n.kind) for n in out] == [("dog", "animal"), ("voice", "voice"), ("matching", "other")]
    assert out[1].said == "event 2"
    assert merge_unknowns([], []) == []


def test_nothing_left_raises_before_planning():
    from orb.api import generate

    with pytest.raises(UnsupportedPrompt, match="no dog"):
        generate("a dog barking", planner=object())  # never reaches the planner
