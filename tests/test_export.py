"""orb.export: loop folding, variation rejection, pack entry checks, a tiny pack."""

import json

import numpy as np
import pytest

from orb import export
from orb.render.texture import loop_crossfade


def test_loop_crossfade_is_circular():
    rng = np.random.default_rng(0)
    n, k = 4800, 480
    x = rng.standard_normal((n + k, 2))
    y = loop_crossfade(x, n, k)
    assert y.shape == (n, 2)
    # the loop's first sample is the sample that followed its last one in the render
    assert np.array_equal(y[0], x[n])
    assert np.array_equal(y[k:], x[k:n])
    assert np.array_equal(loop_crossfade(x, n, 0), x[:n])


def test_take_zero_is_the_spec_as_written():
    spec = export.expand_entry("b", {"role": "impact", "dur": 0.5, "seed": 3})["spec"]
    take, changes = export.take_spec(spec, 0)
    assert take == spec and changes[0]["seed"] == 3
    t1, c1 = export.take_spec(spec, 1)
    assert t1["events"][0]["seed"] != 3 and t1["events"][0].get("params")
    assert spec["events"][0]["seed"] == 3  # the input is not mutated


def test_variation_set_rejects_correlated_takes():
    base = np.random.default_rng(1).standard_normal((4800, 2))

    def render(s, seed):
        k = s["events"][0]["seed"]
        # steps whose seed is odd come back as a near copy of the first take
        if k % 2:
            return base + 1e-3 * np.random.default_rng(k).standard_normal(base.shape)
        return np.random.default_rng(k).standard_normal(base.shape)

    spec = {"duration": 0.2, "texture": "none", "mood": "neutral",
            "events": [{"role": "click", "t": 0.0, "dur": 0.1, "gain_db": -6.0, "pan": 0.0, "seed": 1}]}
    takes, meta = export.variation_set(spec, 3, render_fn=render)
    assert len(takes) == 3
    assert all(m["max_corr_to_kept"] < 0.9 for m in meta)
    assert len({m["step"] for m in meta}) == 3
    with pytest.raises(RuntimeError):
        export.variation_set(spec, 3, render_fn=lambda s, sd: base, max_tries=6)


@pytest.mark.parametrize("entry, msg", [
    ({"role": "impact", "bed": "wind"}, "exactly one"),
    ({"bed": "wind", "variations": 3}, "one take"),
    ({"role": "impact", "variations": 0}, r"\[1, 32\]"),
    ({"role": "impact", "bus": "voice"}, "bus"),
    ({"role": "impact", "surface": "wood"}, "go together"),
    ({"role": "impact", "colour": 1}, "unknown keys"),
    ({"spec": {"duration": 2.0, "texture": "wind", "mood": "calm", "events": []}}, "needs events"),
])
def test_expand_entry_rejects(entry, msg):
    with pytest.raises(ValueError, match=msg):
        export.expand_entry("x", entry)


def test_expand_entry_defaults():
    one = export.expand_entry("c", {"role": "click", "dur": 0.1})
    assert one["kind"] == "oneshot" and one["variations"] == 4 and one["bus"] == "sfx"
    bed = export.expand_entry("w", {"bed": "wind", "duration": 6})
    assert bed["kind"] == "loop" and bed["variations"] == 1 and bed["bus"] == "ambience"


def test_tiny_pack(tmp_path):
    pack = {"name": "tiny", "master": "game", "sounds": {
        "tick": {"role": "click", "dur": 0.08, "variations": 3, "bus": "ui"},
        "hum": {"bed": "room_cold", "duration": 4.0},
    }}
    m = export.export_pack(pack, tmp_path, ogg=False, log=lambda *a: None)
    on_disk = json.loads((tmp_path / "manifest.json").read_text())
    assert on_disk == json.loads(json.dumps(m))
    assert on_disk["format"] == "orb-pack" and on_disk["version"] == 1 and on_disk["codecs"] == ["wav"]
    tick, hum = on_disk["sounds"]["tick"], on_disk["sounds"]["hum"]
    assert len(tick["files"]) == 3 and tick["bus"] == "ui"
    assert hum["kind"] == "loop" and hum["files"][0]["loop_end"] == hum["files"][0]["frames"] == 4 * 48000
    for s in (tick, hum):
        for f in s["files"]:
            assert (tmp_path / f["wav"]).exists() and "ogg" not in f
            assert f["true_peak_dbtp"] <= on_disk["loudness"]["ceiling_dbtp"] + 0.1
    assert abs(hum["files"][0]["lufs"] - on_disk["loudness"]["target_lufs"]) < 0.5
