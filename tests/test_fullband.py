"""Full band (roadmap 1.1): roles with air in real life reach above 12 kHz at
the ESC-50 class level (only where judged better); everything else keeps the 12 kHz cap; the air band
never fills silence (no hiss floor) and never goes past 20 kHz."""

import numpy as np
import pytest

from orb.grammar import EVENT_STYLE
from orb.render.events import render_event
from orb.render.foley import AIR, AIR_DB, AIR_STOP
from orb.score import Event

SR = 48000


def _ev(role):
    return Event(t=0.0, role=role, dur=EVENT_STYLE[role][3], gain_db=0.0, pan=0.0)


def _frac(x, lo, hi=None):
    s = np.abs(np.fft.rfft(x.mean(axis=1))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    sel = (f > lo) & (f < (hi or SR))
    return float(s[sel].sum() / (s.sum() + 1e-30))


def test_air_only_where_it_helped():
    # transient roles were tried and judged worse (see foley.AIR)
    assert set(AIR_DB) == {"footsteps", "wave_crash", "applause"}


@pytest.mark.parametrize("role", sorted(AIR_DB))
def test_air_level_and_ceiling(role):
    x = render_event(_ev(role), SR, seed=3)
    db = 10 * np.log10(_frac(x, 12000.0) + 1e-12)
    # air is there, and never brighter than the real class (ESC-50 median)
    assert -60.0 < db < AIR[role][1] + 3.0, f"{role}: {db:.1f} dB above 12 kHz, ESC-50 median {AIR[role][1]:.1f}"
    assert _frac(x, AIR_STOP + 50.0) < 1e-6  # -60 dB: only the fade edges leak


@pytest.mark.parametrize("role", sorted(AIR_DB))
def test_air_rolls_off_like_a_recording(role):
    """No rising shelf: each 4 kHz band above 8 kHz is quieter than the one below."""
    for seed in (0, 3):
        x = render_event(_ev(role), SR, seed=seed)
        b812, b1216, b1620 = (_frac(x, lo, lo + 4000.0) for lo in (8000.0, 12000.0, 16000.0))
        assert b1216 < b812 * 10 ** (-2.0 / 10), (role, seed)
        assert b1620 < b1216, (role, seed)


@pytest.mark.parametrize("role", sorted(AIR_DB))
def test_air_follows_the_sound(role):
    """Where the clip is quiet (< -60 dB of its peak in 10 ms frames), the air
    band is quiet too: it rides the sound, it is not a noise floor."""
    x = render_event(_ev(role), SR, seed=5).mean(axis=1)
    from orb.render.foley import _cos_band
    air = _cos_band(x, SR, 12500.0, 18500.0, edge=500.0)
    w = int(0.01 * SR)
    n = len(x) // w
    e = (x[: n * w].reshape(n, w) ** 2).mean(1)
    ea = (air[: n * w].reshape(n, w) ** 2).mean(1)
    quiet = e < e.max() * 1e-6
    if quiet.any():
        assert ea[quiet].max() < e.max() * 1e-6


def test_capped_roles_stay_capped():
    for role in ("bell", "church_bell", "sub_drop", "phone_ring", "mouse_click", "glass_break", "knock"):
        if role in AIR_DB:
            continue
        x = render_event(_ev(role), SR, seed=1)
        assert _frac(x, 12500.0) < 1e-6, role
