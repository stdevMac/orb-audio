"""The surfaces kit (v2): footsteps per ground, branch snap, rock fall and fire
crackle, appended after the home kit."""

from __future__ import annotations

import numpy as np
import pytest
from test_foley import _hf_metrics  # same HF metrics as the first six roles

from orb.api import render_spec
from orb.grammar import EVENT_STYLE
from orb.render import foley, kit_game, kit_home, kit_machines, kit_water, natural
from orb.render.kit_surfaces import ROLES, TONAL, VARIANTS
from orb.score import EVENT_ROLES

SR = 48000
HF_SEEDS = (0, 1, 2, 5)
ONE_SHOT: set[str] = set()  # every surfaces role lasts as long as asked


def _spec(role, pan=0.0, seed=3, gain=-8.0, t=0.5):
    dur = EVENT_STYLE[role][3]
    return {"duration": float(np.ceil(t + dur + 3.0)), "texture": "none", "mood": "neutral",
            "events": [{"role": role, "t": t, "dur": dur, "gain_db": gain, "pan": pan, "seed": seed}]}


def test_roles_are_appended_after_the_home_kit():
    n0 = 10 + len(foley.ROLES) + len(natural.ROLES) + len(kit_game.ROLES) + len(kit_home.ROLES)
    n0 += len(kit_water.ROLES) + len(kit_machines.ROLES)
    assert EVENT_ROLES[n0 : n0 + len(ROLES)] == ROLES
    assert set(VARIANTS) == set(ROLES) and set(TONAL) <= set(ROLES)
    assert set(EVENT_STYLE) == set(EVENT_ROLES)


@pytest.mark.parametrize("role", ROLES)
def test_deterministic_and_seed_dependent(role):
    a, b = render_spec(_spec(role, seed=5)), render_spec(_spec(role, seed=5))
    c = render_spec(_spec(role, seed=6))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


@pytest.mark.parametrize("role", ROLES)
def test_silent_before_the_event_and_ends_at_zero(role):
    t = 0.5
    x = render_spec(_spec(role, t=t))
    assert np.all(np.isfinite(x))
    assert np.max(np.abs(x[: int(t * SR) - 1])) == 0.0
    assert np.max(np.abs(x[-int(0.05 * SR):])) < 1e-6
    assert 0.05 < np.max(np.abs(x)) <= 1.0


@pytest.mark.parametrize("role", ROLES)
def test_pan_moves_energy(role):
    left = render_spec(_spec(role, pan=-0.9))
    right = render_spec(_spec(role, pan=0.9))
    e = lambda x, c: float(np.sum(x[:, c].astype(np.float64) ** 2))  # noqa: E731
    assert e(left, 0) > 2.0 * e(left, 1)
    assert e(right, 1) > 2.0 * e(right, 0)


@pytest.mark.parametrize("role", ROLES)
def test_gain_and_duration_are_honoured(role):
    from orb.render.events import render_event
    from orb.score import Event

    def clip(g, dur=EVENT_STYLE[role][3]):
        return render_event(Event(0.0, role, dur, apex=0.0, gain_db=g, pan=0.0, seed=3), SR, seed=3)

    assert float(np.abs(clip(-18.0)).max()) == pytest.approx(float(np.abs(clip(-6.0)).max()) * 10 ** (-12 / 20), rel=1e-4)
    short, long = clip(-6.0, 0.5), clip(-6.0, 2.5)
    assert short.shape[0] == int(0.5 * SR) and long.shape[0] == int(2.5 * SR)
    assert np.abs(short).max() > 0 and np.abs(long).max() > 0
    assert np.all(short[-1] == 0.0) and np.all(long[-1] == 0.0)
    if role in ONE_SHOT:
        return
    on = lambda x: np.nonzero(np.abs(x).max(axis=1) > 1e-4 * np.abs(x).max())[0][-1] / SR  # noqa: E731
    assert on(short) < on(long)


@pytest.mark.parametrize("role", ROLES)
def test_every_seed_variant_is_audibly_different(role):
    # seed % 4 picks the variant: four renders, four different sounds
    x = [render_spec(_spec(role, seed=s)).mean(axis=1) for s in range(4)]
    spec = [np.abs(np.fft.rfft(v[: 2 * SR])) for v in x]
    for i in range(4):
        for j in range(i + 1, 4):
            c = float(np.dot(spec[i], spec[j]) / (np.linalg.norm(spec[i]) * np.linalg.norm(spec[j])))
            assert c < 0.99, (role, i, j, c)


# -- no fizz, no buzz, no whistle above 6 kHz (thresholds as in test_foley) --


@pytest.fixture(scope="module")
def hf_table():
    return {(r, s): _hf_metrics(render_spec(_spec(r, seed=s, gain=-6.0))) for r in ROLES for s in HF_SEEDS}


@pytest.mark.parametrize("role", ROLES)
def test_no_energy_near_nyquist(role, hf_table):
    for s in HF_SEEDS:
        assert hf_table[role, s][0] < 1e-3, (role, s)


@pytest.mark.parametrize("role", [r for r in ROLES if r not in TONAL])
def test_noise_roles_do_not_buzz_or_whistle(role, hf_table):
    for s in HF_SEEDS:
        _, hf6, buzz, tonal = hf_table[role, s]
        if hf6 > 1e-4:
            assert buzz <= 0.5, (role, s, buzz)
        assert tonal < 15.0, (role, s, tonal)
