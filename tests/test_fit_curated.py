"""The curated reference lists (phase 5): well formed, and no clip both fitted
and held out."""
import json

from orb.fit import library

SOUNDS = ("hail", "sand", "leaves_step", "snow_step", "ceramic_clink", "paper_crumple", "gravel_step")


def test_lists_cover_the_sounds_and_are_families():
    with open(library.CURATED_FILE) as fh:
        data = json.load(fh)
    assert set(data) == set(SOUNDS)
    assert all(n in library.FAMILIES for n in data)


def test_fit_and_held_are_apart():
    for name in SOUNDS:
        cur = library.curated(name)
        fit, held = set(cur["fit"]), set(cur["held"])
        assert fit and len(held) >= 3, name
        assert not fit & held, name
        assert set(cur["added"]) <= held, name  # never-fitted clips only go to the held-out side
        assert set(cur["moved_to_held"]) <= held, name
        # the family's own clips keep the md5 split, except those moved over
        for i in held - set(cur["added"]) - set(cur["moved_to_held"]):
            assert library.held_out(i), (name, i)
        for i in fit:
            assert not library.held_out(i), (name, i)


def test_no_list_is_none():
    assert library.curated("metal_hit") is None
