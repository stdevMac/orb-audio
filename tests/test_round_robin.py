"""Round robin (roadmap 1.3): a physical role repeated in a cue is one object
hit again, with small variation; the first hit renders exactly as before."""

import numpy as np
import pytest

from orb.grammar import EVENT_STYLE
from orb.render.events import FOLEY_ROLES, render_event
from orb.render.foley import FIXED_PITCH
from orb.render.mix import render
from orb.score import Event, Score

SR = 48000
HUMAN = ["knock", "footsteps", "punch", "door_slam", "keyboard_typing", "mouse_click", "coin_drop", "glass_break",
         "cork_pop", "sword_clash", "metal_clang", "wood_creak", "water_drop", "splash", "gunshot", "camera_shutter"]
HUMAN += ["dripping_tap", "tap_running", "boiling_water", "rain_on_window", "rain_on_umbrella", "bath_filling",
          "shower"]
HUMAN += ["helicopter", "airplane", "train", "chainsaw", "hand_saw", "insects_buzz"]
HUMAN += ["footsteps_gravel", "footsteps_snow", "footsteps_wood", "footsteps_leaves", "footsteps_metal",
          "footsteps_water", "branch_snap", "rock_fall", "fire_crackle"]
HUMAN += ["car_door", "car_pass", "drill", "hammer_nail", "lawn_mower"]
HUMAN += ["velcro_rip", "paper_tear", "match_strike", "lighter_flick", "coins_jingle"]
HUMAN += ["door_open_creak", "chair_scrape", "sliding_door", "bed_creak"]
HUMAN += ["basketball_bounce", "tennis_hit", "ping_pong", "bowling_strike", "skateboard_roll",
          "bouncing_ball"]


def _ev(role, t=0.5):
    return Event(t=t, role=role, dur=EVENT_STYLE[role][3], gain_db=0.0, pan=0.0)


def _corr(a, b):
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    c = np.fft.irfft(np.fft.rfft(a, n) * np.conj(np.fft.rfft(b, n)), n)
    return float(np.abs(c).max() / np.sqrt((a @ a) * (b @ b) + 1e-30))


def _onset(x, rel_db=-60.0):
    m = np.abs(x).max(axis=1)
    return int(np.nonzero(m > m.max() * 10 ** (rel_db / 20))[0][0])


@pytest.mark.parametrize("role", HUMAN)
def test_repeats_are_not_copies(role):
    worst = 0.0
    for seed in (200, 201, 202):
        hits = [render_event(_ev(role, t), SR, seed=seed, hit=k).mean(axis=1) for k, t in enumerate((0.5, 1.7, 2.9))]
        worst = max(worst, max(_corr(hits[i], hits[j]) for i in range(3) for j in range(i + 1, 3)))
    assert worst < 0.95, f"{role}: repeated hits correlate {worst:.3f}"


@pytest.mark.parametrize("role", sorted(FOLEY_ROLES))
def test_repeat_keeps_onset_and_length(role):
    a = render_event(_ev(role), SR, seed=7, hit=0)
    b = render_event(_ev(role), SR, seed=7, hit=2)
    assert a.shape == b.shape
    assert abs(_onset(a) - _onset(b)) <= SR // 1000
    assert not np.array_equal(a, b)


def test_fixed_pitch_objects_keep_their_note():
    for role in ("phone_ring", "church_bell"):
        assert role in FIXED_PITCH
        a = render_event(_ev(role), SR, seed=3, hit=0).mean(axis=1)
        b = render_event(_ev(role), SR, seed=3, hit=1).mean(axis=1)
        fa, fb = (np.argmax(np.abs(np.fft.rfft(x))) for x in (a, b))
        assert fa == fb


def test_mixer_hits_one_object():
    """Three knocks in a cue: the first is the knock it always was, the other
    two are the same door (seed of the first) hit again."""
    evs = [_ev("knock", t) for t in (0.2, 1.2, 2.2)]
    score = Score(duration=3.0, sample_rate=SR, events=evs, seed=4)
    out = render(score, normalize=False)
    want = np.zeros_like(out)
    for k, ev in enumerate(evs):
        clip = render_event(ev, SR, seed=4 + 200, tail=True, hit=k)
        a = int(round(ev.t * SR))
        m = min(len(clip), len(want) - a)
        want[a : a + m] += clip[:m]
    # the mixer's end fade touches only the last few ms
    cut = len(out) - SR // 10
    np.testing.assert_allclose(out[:cut], want[:cut], atol=1e-6)


def test_ui_roles_ignore_hit():
    for role in ("click", "ui_pop", "whoosh", "bell"):
        assert role not in FOLEY_ROLES
        np.testing.assert_array_equal(render_event(_ev(role), SR, seed=1, hit=0),
                                      render_event(_ev(role), SR, seed=1, hit=3))
