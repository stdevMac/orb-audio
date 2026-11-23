"""The machines kit (v2 wave): helicopter, airplane, train, chainsaw, hand saw,
buzzing insect. Same contract as the natural roles."""

from __future__ import annotations

import numpy as np
import pytest
from test_foley import _hf_metrics

from orb.api import render_spec
from orb.grammar import EVENT_STYLE
from orb.render.events import FOLEY_ROLES, ROLE_PARAMS
from orb.render.kit_machines import ROLES, TONAL, VARIANTS
from orb.score import EVENT_ROLES

SR = 48000
HF_SEEDS = (0, 1, 2, 5)


def _spec(role, pan=0.0, seed=3, gain=-8.0, t=0.5):
    dur = EVENT_STYLE[role][3]
    return {"duration": float(np.ceil(t + dur + 3.0)), "texture": "none", "mood": "neutral",
            "events": [{"role": role, "t": t, "dur": dur, "gain_db": gain, "pan": pan, "seed": seed}]}


def test_roles_are_registered_and_appended():
    i = EVENT_ROLES.index(ROLES[0])
    assert EVENT_ROLES[i : i + len(ROLES)] == ROLES
    assert i >= 47  # after every v0.3 role: their token ids do not move
    for r in ROLES:
        assert r in FOLEY_ROLES and r in ROLE_PARAMS and r in EVENT_STYLE
        assert len(VARIANTS[r]) >= 4
    assert set(TONAL) <= set(ROLES)


@pytest.mark.parametrize("role", ROLES)
def test_deterministic_and_seed_dependent(role):
    a, b = render_spec(_spec(role, seed=5)), render_spec(_spec(role, seed=5))
    c = render_spec(_spec(role, seed=6))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


@pytest.mark.parametrize("role", ROLES)
def test_variants_differ(role):
    # seeds 0-3 are the four variants: their long-term spectra are not alike
    specs = []
    for s in range(4):
        x = render_spec(_spec(role, seed=s)).mean(axis=1)
        P = np.abs(np.fft.rfft(x, 1 << 19)) ** 2
        b = np.add.reduceat(P, np.unique(np.geomspace(40, len(P) - 1, 40).astype(int)))
        specs.append(10 * np.log10(b / b.sum() + 1e-12))
    d = [np.mean(np.abs(specs[i] - specs[j])) for i in range(4) for j in range(i + 1, 4)]
    assert min(d) > 0.5, (role, d)


@pytest.mark.parametrize("role", ROLES)
def test_silent_outside_the_event_and_ends_at_zero(role):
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
