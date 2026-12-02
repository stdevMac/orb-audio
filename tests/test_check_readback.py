"""scripts/check_readback.py: expected background and two readers (rows invented)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_readback", ROOT / "scripts" / "check_readback.py")
cr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cr)


def _row(texture="none", bed_mode="unspecified", rid="t-1"):
    # "two knocks" (a dry role, nothing said about a background)
    return {"id": rid, "classes": ["plain"], "text": "two knocks",
            "intent": {"steps": [[{"role": "knock", "count": 2}]], "texture": texture, "mood": "neutral",
                       "duration": None, "words": {"bed_mode": bed_mode}}}


def _ans(bg, rid="t-1", count=2):
    return {"id": rid, "sounds": [{"code": "knock", "count": count, "loudness": "normal"}], "background": bg,
            "duration": None}


def test_unsaid_dry_bed_accepts_not_said_and_none():
    assert cr.expected_bed(_row()["intent"]) == {"not_said", "none"}
    for bg in ("not_said", "none"):
        assert cr.judge(_row(), [{"t-1": _ans(bg)}]) == ([[]], [])
    assert cr.judge(_row(), [{"t-1": _ans("rain")}])[0] == [["background"]]


def test_unsaid_bed_with_a_home_is_not_said_only():
    row = _row(texture="room_cold")
    assert cr.expected_bed(row["intent"]) == {"not_said"}
    assert cr.judge(row, [{"t-1": _ans("none")}])[0] == [["background"]]


def test_said_and_none_modes():
    assert cr.expected_bed(_row(texture="rain", bed_mode="said")["intent"]) == {"rain"}
    assert cr.expected_bed(_row(bed_mode="none")["intent"]) == {"none"}


def _v11_row(level=None):
    # "a glass bottle tapped three times, then a hair dryer" (tranche 2, invented)
    tap = {"role": "act", "action": "tap", "obj": "bottle", "material": "glass", "count": 3}
    if level:
        tap["level"] = level
    return {"id": "v-1", "classes": ["act"], "text": "x",
            "intent": {"steps": [[tap], [{"role": "hair_dryer"}]], "texture": "none", "mood": "neutral",
                       "duration": None, "words": {"v11": True, "bed_mode": "none"}}}


def _v11_ans(count=3, loud="normal", obj="bottle"):
    return {"id": "v-1", "sounds": [{"code": "act", "action": "tap", "object": obj, "count": count, "loudness": loud},
                                    {"code": "hair_dryer", "count": 1, "loudness": "normal"}],
            "background": "none", "duration": None}


def test_v11_act_codes_and_counts():
    e = cr.expected(_v11_row()["intent"])
    assert e["sounds"] == {"act:tap:bottle": 1, "hair_dryer": 1} and e["count"] == {"act:tap:bottle": 3}
    assert cr.judge(_v11_row(), [{"v-1": _v11_ans()}]) == ([[]], [])
    assert cr.judge(_v11_row(), [{"v-1": _v11_ans(count=2)}])[0] == [["count"]]
    assert cr.judge(_v11_row(), [{"v-1": _v11_ans(obj="jar")}])[0] == [["sounds"]]


def test_v11_loudness_from_level_words_only():
    assert cr.judge(_v11_row("soft"), [{"v-1": _v11_ans(loud="soft")}])[0] == [[]]
    # a distance level is not a loudness in tranche 2
    assert cr.expected(_v11_row("distant")["intent"])["loud"]["act:tap:bottle"] == "normal"
    assert "distant" not in cr._SOFT_V11 and "close" not in cr._LOUD_V11


def test_v11_unknown_sound_is_not_expected():
    row = _v11_row()
    row["intent"]["steps"].append([{"role": "unknown", "count": 1}])
    assert "unknown" not in cr.expected(row["intent"])["sounds"]
    assert cr.judge(row, [{"v-1": _v11_ans()}]) == ([[]], [])


def test_two_readers(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    rows = [_row(rid="t-1"), _row(rid="t-2")]
    (tmp_path / "ok_0001.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (a / "answers_0001.jsonl").write_text(json.dumps(_ans("not_said", "t-1")) + "\n" + json.dumps(_ans("none", "t-2")) + "\n")
    (b / "answers_0001.jsonl").write_text(json.dumps(_ans("none", "t-1")) + "\n"
                                          + json.dumps(_ans("none", "t-2", count=3)) + "\n")
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_readback.py"), "--dir", str(tmp_path),
                          "--answers", str(a), "--answers", str(b), "1"],
                         capture_output=True, text=True, env={"PYTHONPATH": str(ROOT / "src")}, check=True).stdout
    assert "total: 1 of 2 agree" in out and "readers differ from each other on 2 rows" in out
    bad = [json.loads(x) for x in (tmp_path / "disagreed_0001.jsonl").read_text().splitlines()]
    assert [r["id"] for r in bad] == ["t-2"] and bad[0]["differs_by_reader"] == [[], ["count"]]
    assert bad[0]["readers_differ"] == ["count"]
