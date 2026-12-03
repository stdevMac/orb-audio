"""Sample-accurate onsets and apex-synced continuous roles (work package 0.2).

Every transient role's first audible sample must land at the event time ``t``,
so a video frame placed at ``t`` hears the sound at ``t``. We render a minimal
single-event Spec (texture "none", so no bed) through the public path and find
the first sample whose |x| exceeds ``-60 dB`` relative to that render's peak.

The four continuous roles (whoosh, riser, swell, noise_sweep) fade in by
design, so their onset is not a promise; their sync promise is the apex (the
score's peak time). They are listed in ``EXCEPTIONS`` and skip the onset test;
``test_continuous_apex`` instead holds the 20 ms-envelope peak of the final
stereo event to within ``APEX_TOL_MS`` of the apex for every seed and time.
"""

from __future__ import annotations

import numpy as np
import pytest

from orb.api import render_spec
from orb.grammar import EVENT_STYLE
from orb.score import EVENT_ROLES
from orb.semantics import SILENT_ROLES

SR = 48000
TOLERANCE_MS = 1.0
APEX_TOL_MS = 5.0
SEEDS = tuple(range(8))
TIMES = (1.0, 1.0 / 60.0)  # a whole second and the tightest frame boundary

# role -> one-line reason. These roles fade in by design, so their onset is
# not a promise; they skip the onset test and are held to their apex instead.
EXCEPTIONS: dict[str, str] = {
    "whoosh": "fades in by design; synced on its apex",
    "riser": "fades in by design; synced on its apex",
    "swell": "fades in by design; synced on its apex",
    "noise_sweep": "fades in by design; synced on its apex",
}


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
    thr = peak * (10.0 ** (-60.0 / 20.0))
    at = int(round(t * SR))
    first = _first_above(x, thr, at)
    assert first >= 0, f"{role} @{t:g} seed {seed} never exceeds -60 dB re peak"
    return 1000.0 * (first - at) / SR


def _apex_err_ms(role: str, t: float, seed: int) -> float:
    """20 ms-envelope peak of the final stereo event vs the score's apex."""
    _, apex_frac, _, dur = EVENT_STYLE[role]
    x = render_spec(_spec(role, t, seed))
    mag = np.abs(x.astype(np.float64)).mean(axis=1)
    k = max(1, int(0.02 * SR))
    env = np.convolve(mag, np.ones(k) / k, mode="same")
    peak = int(np.argmax(env))
    return 1000.0 * (peak / SR - (t + apex_frac * dur))


# "act" needs an action, "unknown" and the silent v11 roles (no preset yet) render
# silence: none has an onset of its own.
ONSET_ROLES = tuple(r for r in EVENT_ROLES if r not in ("act", "unknown") and r not in SILENT_ROLES)


@pytest.mark.parametrize("role", ONSET_ROLES, ids=ONSET_ROLES)
@pytest.mark.parametrize("t", TIMES, ids=lambda t: f"t={t:g}")
def test_first_audible_sample_at_t(role, t):
    if role in EXCEPTIONS:
        pytest.skip(EXCEPTIONS[role])
    for seed in SEEDS:
        off = _offset_ms(role, t, seed)
        assert off <= TOLERANCE_MS + 1e-6, f"{role} @{t:g} seed {seed}: first sample {off:.3f} ms late"


@pytest.mark.parametrize("role", EXCEPTIONS, ids=EXCEPTIONS)
@pytest.mark.parametrize("t", TIMES, ids=lambda t: f"t={t:g}")
def test_continuous_apex(role, t):
    for seed in SEEDS:
        err = _apex_err_ms(role, t, seed)
        assert abs(err) <= APEX_TOL_MS + 1e-6, f"{role} @{t:g} seed {seed}: apex {err:+.3f} ms off"


def test_exception_list_is_explicit_and_minimal():
    # Every entry must name a real role and carry a one-line reason.
    for role, reason in EXCEPTIONS.items():
        assert role in EVENT_ROLES
        assert reason.strip()
