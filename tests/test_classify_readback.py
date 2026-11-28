"""scripts/classify_readback.py: the classes of rows the read-back kept out (rows invented)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("classify_readback", ROOT / "scripts" / "classify_readback.py")
cl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cl)


def _row(text, item, *answers, texture="none", bed_mode="none", diffs=None):
    intent = {"steps": [[item]], "texture": texture, "mood": "neutral", "duration": None,
              "words": {"v11": True, "bed_mode": bed_mode, "classes": ["act"], "style": "plain", "space": None}}
    ans = [None if s is None else {"id": "t-1", "sounds": [{"count": 1, "loudness": "normal", **s}],
                                   "background": "none", "duration": None} for s in answers]
    if diffs is None:
        diffs = [["no answer"] if a is None else [] for a in ans]
    return {"id": "t-1", "text": text, "intent": intent, "answer": ans, "differs_by_reader": diffs}


def test_role_own_object_is_b_and_counts_as_equal():
    r = _row("a mug set down on a table", {"role": "cup_set_down"},
             {"code": "act", "action": "place", "object": "cup"}, {"code": "act", "action": "place", "object": "cup"},
             {"code": "cup_set_down"}, diffs=[["sounds"], ["sounds"], []])
    out = cl.classify_row(r)
    assert out["class"] == "b" and out["rule4"] == []
    assert out["readers"][0]["parts"] == [["b", "equal:role_own_object", "cup_set_down", "cup_set_down",
                                           "act:place:cup"]]
    assert out["agrees_if_equal_counts"]
    assert cl.entry17(r, out) == (True, "enters")  # 17.66: "set down" said, the code role is the law


def test_entry17_keeps_out_what_the_law_does_not_settle():
    r = _row("a mug placed on a table", {"role": "cup_set_down"},
             {"code": "act", "action": "place", "object": "cup"}, {"code": "act", "action": "place", "object": "cup"},
             {"code": "cup_set_down"}, diffs=[["sounds"], ["sounds"], []])
    assert cl.entry17(r, cl.classify_row(r)) == (False, "unsettled:equal:role_own_object")  # no sound word
    r2 = _row("a door shuts", {"role": "door_slam"}, {"code": "act", "action": "close", "object": "door"},
              {"code": "door_slam"}, {"code": "door_slam"}, diffs=[["sounds"], [], []])
    assert cl.entry17(r2, cl.classify_row(r2)) == (False, "intent_not_law:17.66")
    r3 = _row("a door slamming", {"role": "door_slam"}, {"code": "knock"}, {"code": "door_slam"},
              {"code": "door_slam"}, diffs=[["sounds"], [], []])
    assert cl.entry17(r3, cl.classify_row(r3)) == (False, "unsettled:other_swap")


def test_sheet_gloss_is_the_generator():
    r = _row("a sheet of foil crumpling", {"role": "act", "action": "crumple", "material": "foil"},
             {"code": "act", "action": "crumple", "object": "sheet"},
             {"code": "act", "action": "crumple", "object": "sheet"}, None,
             diffs=[["sounds"], ["sounds"], ["no answer"]])
    out = cl.classify_row(r)
    assert out["class"] == "c" and out["readers"][0]["parts"][0][1] == "material_thing_sheet"
    assert not out["agrees_if_equal_counts"]


def test_slam_without_the_word_is_the_brief_and_other_swaps_are_the_text():
    r = _row("a door shuts", {"role": "door_slam"}, {"code": "act", "action": "close", "object": "door"},
             {"code": "door_slam"}, {"code": "act", "action": "close", "object": "door"},
             diffs=[["sounds"], [], ["sounds"]])
    assert cl.classify_row(r)["class"] == "c"
    r2 = _row("a dog barking", {"role": "dog_bark"}, {"code": "knock"}, {"code": "dog_bark"}, {"code": "knock"},
              diffs=[["sounds"], [], ["sounds"]])
    out = cl.classify_row(r2)
    assert out["class"] == "a" and out["readers"][0]["parts"] == [["a", "other_swap", None, "dog_bark", "knock"]]


def test_rule4_rows_are_the_generator():
    r = _row("a door slammed gently", {"role": "door_slam", "force": "low"}, {"code": "door_slam"},
             {"code": "act", "action": "close", "object": "door"}, {"code": "act", "action": "close", "object": "door"},
             diffs=[[], ["sounds"], ["sounds"]])
    out = cl.classify_row(r)
    assert out["class"] == "c" and out["rule4"] == ["slam_soft"]
