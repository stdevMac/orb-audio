"""The roles package: active rows, candidate controls and the legacy -> engine migration."""

from __future__ import annotations

import numpy as np
import pytest

from orb.eval.quality import dc_and_clicks
from orb.render import engines
from orb.render import resolve as rs
from orb.render.events import render_event
from orb.score import Event
from orb.semantics import MODIFIERS

SR = 48000
GAIN_DB = -10.0  # the loudest style gain an event gets


def _act_event(key: str, dur: float) -> Event:
    parts = key[4:].split("/") + [None, None, None]
    a, o, m, on = parts[:4]
    kw = {"action": a}
    if o and o != "-":
        kw["obj"] = o
    if m and m != "-":
        kw["material"] = m
    if on:
        kw["on"] = on
    return Event(0.25, "act", dur, apex=0.5, gain_db=GAIN_DB, **kw)


def _active_events():
    out = []
    for key, r in rs.table().items():
        if r.status != rs.ACTIVE or not rs.registered(r.candidate):
            continue
        if key.startswith("act:"):
            out.append((key, _act_event(key, 1.0)))
        elif key.startswith("role:"):
            out.append((key, Event(0.25, key[5:], 2.0, apex=0.5, gain_db=GAIN_DB)))
    return out


def _clean(x: np.ndarray, where: str) -> None:
    assert x.ndim == 2 and x.shape[1] == 2, where
    assert np.isfinite(x).all(), where
    assert float(np.abs(x).max()) < 1.0, (where, float(np.abs(x).max()))
    assert dc_and_clicks(x, SR)["n_clicks"] == 0, where


def test_every_active_row_is_deterministic_clean_and_its_own_sound():
    evs = _active_events()
    if not evs:
        pytest.skip("no active row has a registered engine preset in this build")
    for key, ev in evs:
        res = rs.resolve_event(ev)
        assert res.via == rs.ENGINE and res.row == key, (key, res)
        a = rs.render_resolved_event(ev, SR, seed=3)
        b = rs.render_resolved_event(ev, SR, seed=3)
        assert np.array_equal(a, b), key
        _clean(a, key)
        for s in (0, 1, 2):
            _clean(rs.render_resolved_event(ev, SR, seed=s), f"{key} seed {s}")


def test_every_candidate_preset_takes_its_accepted_level_controls():
    rng = np.random.default_rng(0)
    seen = 0
    for key, r in rs.table().items():
        if key.startswith("bed:") or not r.candidate or not rs.registered(r.candidate):
            continue
        engine = r.candidate.partition("/")[0]
        acc = rs.accepted(r.candidate)
        for lvl in ("vlow", "vhigh"):
            kws = rs.level_controls(engine, {f: lvl for f in MODIFIERS}, acc)
            assert set(kws) <= acc, (key, kws, acc)
            x = engines.render(r.candidate, SR // 2, SR, rng, **kws)
            assert np.isfinite(x).all(), (key, lvl)
        seen += 1
    assert seen > 0


def test_the_table_points_at_no_forbidden_preset_as_active():
    for key, r in rs.table().items():
        if r.candidate in ("rotary/blender", "rotary/hair_dryer", "rotary/motor_small"):
            assert r.status != rs.ACTIVE, key


# ---------------------------------------------------------------- migration


def _legacy(role: str, dur: float = 2.0) -> Event:
    return Event(0.25, role, dur, apex=0.5, gain_db=-14.0)


def test_migration_is_off_by_default(monkeypatch):
    monkeypatch.delenv(rs.MIGRATE_ENV, raising=False)
    assert rs.MIGRATE_LEGACY is False and not rs.migration_on()
    for role, (mod, variant, _, _) in rs.MIGRATIONS.items():
        for seed in range(mod * 2):
            assert rs.migration(role, seed) is None


def test_migration_on_renders_the_engine_for_its_variant_only(monkeypatch):
    monkeypatch.delenv(rs.MIGRATE_ENV, raising=False)
    off = {(role, s): render_event(_legacy(role), SR, seed=s) for role, m in rs.MIGRATIONS.items()
           for s in range(m[0])}
    monkeypatch.setenv(rs.MIGRATE_ENV, "1")
    for role, (mod, variant, preset, _) in rs.MIGRATIONS.items():
        if not rs.registered(preset):
            continue
        for s in range(mod):
            on = render_event(_legacy(role), SR, seed=s)
            if s % mod == variant:
                assert rs.migration(role, s) == preset
                assert on.shape == (int(2.0 * SR), 2)
                assert not np.array_equal(on, off[(role, s)])
                assert np.array_equal(on, render_event(_legacy(role), SR, seed=s))  # deterministic
                _clean(on, f"{role} seed {s}")
                edge = max(float(np.abs(on[0]).max()), float(np.abs(on[-1]).max()))
                assert edge < 1e-3, (role, edge)
            else:  # the other variants stay the legacy sound
                assert rs.migration(role, s) is None
                assert np.array_equal(on, off[(role, s)])


def test_migration_switch_by_flag(monkeypatch):
    monkeypatch.delenv(rs.MIGRATE_ENV, raising=False)
    monkeypatch.setattr(rs, "MIGRATE_LEGACY", True)
    role, (mod, variant, preset, _) = next(iter(rs.MIGRATIONS.items()))
    assert rs.migration(role, variant) == (preset if rs.registered(preset) else None)
