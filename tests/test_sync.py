"""Sample-accurate onsets (work package 0.2).

Every role's first audible sample must land at the event time ``t``, so a
video frame placed at ``t`` hears the sound at ``t``. We render a minimal
single-event Spec (texture "none", so no bed) through the public path and find
the first sample whose |x| exceeds ``-60 dB`` relative to that render's peak.

The threshold is ``-60 dB re peak`` for every role. Swell/riser-type roles that
by nature fade in from silence may instead be measured at ``-40 dB re peak``;
that list is kept here and must stay as small as possible. As of v0.2 the four
continuous roles (whoosh, riser, swell, noise_sweep) open with a short, quiet
broad-band "bloom" (a deliberate attack, see ``render.events._bloom``) so their
first audible sample is already at ``t``, which means the exception list is
empty.
"""

from __future__ import annotations

import numpy as np
import pytest

from orb.api import render_spec
from orb.grammar import EVENT_STYLE
from orb.score import EVENT_ROLES

SR = 48000
TOLERANCE_MS = 1.0
SEEDS = tuple(range(8))
TIMES = (1.0, 1.0 / 60.0)  # a whole second and the tightest frame boundary

# role -> (threshold dB re peak, one-line reason). Empty: every role is held to
# -60 dB re peak, so a sound must begin within 1 ms of its asked time.
EXCEPTIONS: dict[str, tuple[float, str]] = {}


def _first_above(x: np.ndarray, thr: float, at: int) -> int:
    mono = np.abs(x.astype(np.float64)).max(axis=1)
    idx = np.flatnonzero(mono[at:] > thr)
    return int(at + idx[0]) if idx.size else -1


def _spec(role: str, t: float, seed: int) -> dict:
    dur = EVENT_STYLE[role][3]
    return {
        "duration": float(np.ceil(t + dur + 2.0)),
        "texture": "none",
        "mood": "neutral",
        "events": [{"role": role, "t": t, "dur": dur, "gain_db": -6.0, "pan": 0.0, "seed": seed}],
    }


def _offset_ms(role: str, t: float, seed: int) -> float:
    x = render_spec(_spec(role, t, seed))
    peak = float(np.abs(x).max())
    assert peak > 1e-6, role
    thr_db = EXCEPTIONS.get(role, (-60.0, ""))[0]
    thr = peak * (10.0 ** (thr_db / 20.0))
    at = int(round(t * SR))
    first = _first_above(x, thr, at)
    assert first >= 0, f"{role} @{t:g} seed {seed} never exceeds {thr_db} dB re peak"
    return 1000.0 * (first - at) / SR


@pytest.mark.parametrize("role", EVENT_ROLES, ids=EVENT_ROLES)
@pytest.mark.parametrize("t", TIMES, ids=lambda t: f"t={t:g}")
def test_first_audible_sample_at_t(role, t):
    for seed in SEEDS:
        off = _offset_ms(role, t, seed)
        assert off <= TOLERANCE_MS + 1e-6, f"{role} @{t:g} seed {seed}: first sample {off:.3f} ms late"


def test_exception_list_is_explicit_and_minimal():
    # Every entry must name a real role and carry a one-line reason.
    for role, (thr_db, reason) in EXCEPTIONS.items():
        assert role in EVENT_ROLES
        assert thr_db > -60.0
        assert reason.strip()
