"""Rooms and distance (`orb.render.space`): the fast subset of `scripts/eval_space.py`."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from orb import grammar
from orb.api import dict_to_spec, render_spec, spec_to_dict
from orb.grammar import caption, parse_caption, score_from_spec
from orb.render import dsp
from orb.render import space as S
from orb.spacewords import apply_space, metres, read_space
from orb.tools import validate_spec

SR = S.SR
EVENTS = [
    {"role": "knock", "t": 0.4, "dur": 0.7, "gain_db": -8.0, "pan": 0.25, "seed": 3},
    {"role": "door_slam", "t": 1.2, "dur": 0.9, "gain_db": -6.0, "pan": -0.5, "seed": 1},
]


def _spec(**kw) -> dict:
    return {"duration": 3.0, "texture": "none", "mood": "neutral", "events": [dict(e) for e in EVENTS], **kw}


def _db(x: np.ndarray) -> float:
    return 10.0 * math.log10(float(np.mean(np.asarray(x, dtype=np.float64) ** 2)) + 1e-30)


def _octave(x: np.ndarray, fc: float) -> np.ndarray:
    nfft = 1 << (len(x) + 8192).bit_length()
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    h = ((f >= fc / math.sqrt(2.0)) & (f < fc * math.sqrt(2.0))).astype(float)
    return np.fft.irfft(np.fft.rfft(x, nfft, axis=0) * h[:, None], nfft, axis=0)[: len(x)]


def _band_energy(x: np.ndarray, fc: float) -> float:
    nfft = 1 << (len(x) + 8192).bit_length()
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    p = (np.abs(np.fft.rfft(x, nfft, axis=0)) ** 2).sum(axis=1)
    return float(p[(f >= fc / math.sqrt(2.0)) & (f < fc * math.sqrt(2.0))].sum()) / nfft


def _t20(x: np.ndarray) -> float:
    e = np.cumsum((x**2).sum(axis=1)[::-1])[::-1]
    edc = 10.0 * np.log10(e / e[0] + 1e-30)
    a, b = int(np.argmax(edc <= -5.0)), int(np.argmax(edc <= -25.0))
    slope = np.polyfit(np.arange(a, b) / SR, edc[a:b], 1)[0]
    return -60.0 / slope


def test_names_agree():
    assert S.SPACE_NAMES == grammar.SPACES
    assert len(S.SPACE_NAMES) >= 8
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import eval_noise

    assert eval_noise.SPACE_NAMES == grammar.SPACES


def test_no_space_is_the_old_path():
    plain = render_spec(_spec())
    assert np.array_equal(plain, render_spec(_spec(space="none")))
    assert len(plain) == 3 * SR
    assert "space" not in spec_to_dict(dict_to_spec(_spec()))
    assert all("distance" not in e for e in spec_to_dict(dict_to_spec(_spec()))["events"])


def test_validator_and_caption_round_trip():
    spec = _spec(space="cathedral")
    spec["events"][0]["distance"] = 16.0
    rep = validate_spec(spec)
    assert not rep["errors"], rep["errors"]
    assert "in the cathedral" in rep["caption"] and "16m" in rep["caption"]
    back = parse_caption(rep["caption"])
    assert back.space == "cathedral"
    assert [e.distance for e in back.events] == [16.0, None]
    assert caption(score_from_spec(back)) == rep["caption"]
    assert validate_spec(_spec(space="spaceship"))["errors"]
    bad = _spec(space="hall")
    bad["events"][0]["distance"] = 5000.0
    assert validate_spec(bad)["errors"]


def test_private_reverb_is_bypassed():
    x = np.random.default_rng(0).standard_normal(2400)
    assert not np.array_equal(dsp.reverb(x, SR, wet=0.3), x)
    with dsp.dry_reverb():
        assert dsp.reverb(x, SR, wet=0.3) is x
    assert not np.array_equal(dsp.reverb(x, SR, wet=0.3), x)


def test_cue_in_a_room_rings_out():
    dry = render_spec(_spec(duration=2.2))
    wet = render_spec(_spec(duration=2.2, space="bathroom"))
    assert np.array_equal(wet, render_spec(_spec(duration=2.2, space="bathroom")))  # deterministic
    assert len(wet) > len(dry)  # the tail outlasts the cue
    assert np.abs(wet).max() <= 0.99
    assert np.abs(wet[: int(0.39 * SR)]).max() < 1e-5  # nothing before the first event
    assert _db(wet[-int(0.05 * SR):]) < -96.0  # ... and silence at the end, not a cut
    assert _db(wet[len(dry) : len(dry) + int(0.1 * SR)]) > -85.0  # the room is still sounding where the dry cue ends


def test_reverberation_time_and_direct_to_reverberant_ratio():
    st = S.room_stats("living_room")
    ir, direct, info = S.impulse_response("living_room", 2.0, 0.0, 0, None, "omni")
    t20 = _t20(_octave(ir, 1000.0))
    assert abs(t20 / st["t60"][4] - 1.0) < 0.15, (t20, st["t60"][4])  # eval_space: 10 % over many rooms
    rest = ir.copy()
    rest[: len(direct)] -= direct
    drr = 10.0 * math.log10(_band_energy(direct, 1000.0) / _band_energy(rest, 1000.0))
    theory = S.drr_theory("living_room", info["distance"], gap=info["gap"])[4]
    assert abs(drr - theory) < 1.5, (drr, theory)


@pytest.mark.parametrize("name", ["living_room", "street"])
def test_far_is_quieter_and_duller(name):
    level, centroid = [], []
    for d in (1.0, 4.0):
        ir = S.impulse_response(name, d, 0.0, 0, None, "omni")[0]
        p = (np.abs(np.fft.rfft(ir, axis=0)) ** 2).sum(axis=1)
        f = np.fft.rfftfreq(len(ir), 1.0 / SR)
        level.append(10.0 * math.log10(p.sum()))
        centroid.append(float((f * p).sum() / p.sum()))
    assert level[1] < level[0] - 2.0
    assert centroid[1] < centroid[0]


def test_free_field_is_six_db_per_doubling():
    lev = [10.0 * math.log10(_band_energy(S.impulse_response("_free", d, 0.0, 0, None, "omni")[0], 500.0)) for d in (2.0, 4.0, 8.0)]
    assert np.allclose(np.diff(lev), -6.02, atol=0.15)


def test_azimuth_moves_the_source():
    ir = S.impulse_response("living_room", 2.0, math.radians(60.0), 0, None, "head")[1]
    assert (ir[:, 1] ** 2).sum() > 1.5 * (ir[:, 0] ** 2).sum()  # the right ear is the near ear


def test_prompt_reader():
    cases = {
        "a door slam in a cathedral": ("a door slam", "cathedral", []),
        "footsteps down the hall": ("footsteps", "corridor", []),
        "glass breaking in the next room, then a distant knock": ("glass breaking, then a knock", "next_room", ["far"]),
        "a dog barks outside far away": ("a dog barks outside", "field", ["far"]),
        "a knock 20 m away in a tunnel": ("a knock", "tunnel", [20.0]),
        "coin drop in the bathroom": ("coin drop", "bathroom", []),
    }
    for prompt, (text, space, ranges) in cases.items():
        got, hint = read_space(prompt)
        assert (got, hint.space, [r[1] for r in hint.ranges]) == (text, space, ranges), prompt
    # No place named: the prompt and the old "distant" (-10 dB) reading are left alone.
    for prompt in ("distant thunder", "church bell", "ui pop"):
        got, hint = read_space(prompt)
        assert got == prompt and not hint
    assert metres("hall", "far") > metres("hall", "near")
    assert metres("hall", 20.0) == 20.0
    spec = apply_space(dict_to_spec(_spec()), read_space("a knock 20 m away in a tunnel")[1])
    assert spec.space == "tunnel" and spec.events[0].distance == 20.0
