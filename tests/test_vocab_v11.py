"""v11 vocabulary: semantic fields, the act / unknown roles, the new beds, the
load-time remap of v10 planners, and the render-time resolver."""

from __future__ import annotations

import numpy as np
import pytest

from orb.api import dict_to_spec, render_spec, spec_to_dict
from orb.grammar import Spec, SpecEvent, sample_spec
from orb.model import spec_tokenizer as st
from orb.model.spec_tokenizer import SpecGrammar, SpecTokenizer
from orb.render import resolve as rs
from orb.score import EVENT_ROLES, LEGACY_EVENT_ROLES, LEGACY_TEXTURES, TEXTURES
from orb.semantics import ACT_ROLE, NEW_ROLES, NEW_TEXTURES, UNKNOWN_ROLE, V11_ROLES
from orb.tools import validate_spec

SR = 48000


def _v11_spec() -> Spec:
    return Spec(
        6.0,
        "cafe",
        "neutral",
        [
            SpecEvent("act", 0.5, 0.3, -6.0, 0.0, 1, action="drop", obj="coin", on="wood", force="high"),
            SpecEvent("act", 1.2, 0.2, -8.0, -0.3, 2, action="hit", material="wood", size="vlow"),
            SpecEvent("unknown", 2.0, 0.5, -10.0, 0.0, 3, kind="other"),
            SpecEvent(NEW_ROLES[0], 2.5, 1.0, -10.0, 0.2, 4, rate="low", motion="pass_lr"),
            SpecEvent("click", 4.0, 0.05, -12.0, 0.0, 5, pitch="vhigh"),
        ],
        bed_level="low",
    )


# ---------------------------------------------------------------- lists

def test_lists_are_append_only():
    assert EVENT_ROLES[: len(LEGACY_EVENT_ROLES)] == LEGACY_EVENT_ROLES
    assert TEXTURES[: len(LEGACY_TEXTURES)] == LEGACY_TEXTURES
    assert EVENT_ROLES[len(LEGACY_EVENT_ROLES):] == V11_ROLES
    assert TEXTURES[len(LEGACY_TEXTURES):] == NEW_TEXTURES
    assert len(LEGACY_EVENT_ROLES) == 120 and len(LEGACY_TEXTURES) == 13


def test_v10_names_are_a_prefix_of_the_v11_layout():
    names = st.token_names()
    v10 = st.frozen_names(498)
    assert len(names) == st.VOCAB_SIZE == 667 == len(set(names))
    # every v10 name is still there; the ones before the new roles/beds keep their id
    assert set(v10) <= set(names)
    assert names[: st.ROLEVAL + len(LEGACY_EVENT_ROLES)] == v10[: st.ROLEVAL + len(LEGACY_EVENT_ROLES)]


# ---------------------------------------------------------------- tokenizer

def test_v11_spec_roundtrips():
    tok = SpecTokenizer()
    spec = _v11_spec()
    back = tok.decode_spec(tok.encode_spec(spec))
    assert back.bed_level == "low" and back.texture == "cafe"
    for a, b in zip(back.events, spec.events):
        assert (a.role, a.action, a.obj, a.material, a.on, a.kind) == (b.role, b.action, b.obj, b.material, b.on, b.kind)
        assert (a.size, a.force, a.rate, a.pitch, a.tone, a.motion) == (b.size, b.force, b.rate, b.pitch, b.tone, b.motion)


def test_legacy_specs_encode_without_v11_tokens():
    tok = SpecTokenizer()
    rng = np.random.default_rng(11)
    for _ in range(50):
        assert max(tok.encode_spec(sample_spec(rng))) < st.V10_END


def test_grammar_accepts_the_v11_spec():
    tok = SpecTokenizer()
    g = SpecGrammar.for_vocab(st.VOCAB_SIZE)
    for token in tok.encode_spec(_v11_spec(), add_special=False):
        assert token in g.allowed(), (g.state, st.token_names()[token])
        g.advance(token)
    assert g.state == "DONE"


def test_act_starts_with_its_action_and_unknown_with_its_kind():
    tok = SpecTokenizer()
    names = st.token_names()
    for ev, first in ((SpecEvent("act", 0.5, 0.3, -6.0, 0.0, 1, action="drop"), "ACT"),
                      (SpecEvent("unknown", 0.5, 0.3, -6.0, 0.0, 1, kind="other"), "KIND")):
        body = tok.encode_spec(Spec(2.0, "none", "neutral", [ev]), add_special=False)
        g = SpecGrammar.for_vocab(st.VOCAB_SIZE)
        role_at = body.index(st.ROLEVAL + EVENT_ROLES.index(ev.role))
        for token in body[: role_at + 1]:
            g.advance(token)
        assert {names[i] for i in g.allowed()} == {first.lower()}


@pytest.mark.parametrize("size", [468, 498])
def test_old_planners_never_see_new_tokens(size):
    g = SpecGrammar.for_vocab(size)
    assert not g.semantics
    names = st.token_names()
    old = set(st.frozen_names(size))
    assert g.known == frozenset(i for i, n in enumerate(names) if n in old)
    new_ids = {i for i, n in enumerate(names) if n not in old}
    tok = SpecTokenizer()
    rng = np.random.default_rng(3)
    spec = sample_spec(rng)
    for token in tok.encode_spec(spec, add_special=False):
        assert not g.allowed() & new_ids
        if token not in g.allowed():
            break  # a v10 sample may use the space tokens v9 lacks
        g.advance(token)


# ---------------------------------------------------------------- remap

def test_adapt_state_dict_keeps_v10_rows():
    torch = pytest.importorskip("torch")
    from orb.model.planner import Planner
    from orb.model.vocab_remap import adapt_state_dict, v10_names

    small = dict(d=32, layers=2, heads=2, ctx=96, dropout=0.0)
    old = v10_names()
    torch.manual_seed(0)
    state = {k: v.clone() for k, v in Planner(len(old), **small).state_dict().items()}
    new, src = adapt_state_dict(state)
    assert src == old
    names = st.token_names()
    emb_old, emb_new = state["tok_emb.weight"], new["tok_emb.weight"]
    assert emb_new.shape[0] == st.VOCAB_SIZE
    for i, n in enumerate(old):
        assert torch.equal(emb_new[names.index(n)], emb_old[i])
    again, _ = adapt_state_dict(state)
    assert torch.equal(again["tok_emb.weight"], emb_new)  # deterministic
    same, _ = adapt_state_dict(new, names)
    assert same is new
    Planner(st.VOCAB_SIZE, **small).load_state_dict(new)


# ---------------------------------------------------------------- api / tools

def test_spec_dict_roundtrip_and_validation():
    d = spec_to_dict(_v11_spec())
    assert d["bed_level"] == "low" and d["events"][0]["action"] == "drop"
    assert spec_to_dict(dict_to_spec(d)) == d
    v = validate_spec(d)
    assert v["valid"], v["errors"]
    assert v["spec"]["events"][0]["obj"] == "coin"
    bad = dict(d, events=[{"role": "act", "t": 0.5}])
    assert not validate_spec(bad)["valid"]
    assert not validate_spec(dict(d, texture="none"))["valid"]  # bed_level needs a bed


# ---------------------------------------------------------------- resolver

def test_resolver_table_is_legal_and_complete():
    rows = rs.load_table()
    for r in NEW_ROLES:
        assert f"role:{r}" in rows
    for t in NEW_TEXTURES:
        assert f"bed:{t}" in rows
    for r in rows.values():
        if r.stand_in:
            assert r.stand_in in (LEGACY_TEXTURES if r.key.startswith("bed:") else LEGACY_EVENT_ROLES)


def test_resolution_order():
    from orb.score import Event

    ev = Event(0.5, "act", 0.3, apex=0.5, action="hit", material="wood")
    res = rs.resolve_event(ev)
    assert res.via in ("engine", "stand_in") and res.row == "act:hit/-/wood"
    assert rs.resolve_event(Event(0.5, "unknown", 0.3, apex=0.5, kind="other")).via == "silence"
    assert rs.resolve_event(Event(0.5, "click", 0.05, apex=0.5, pitch="high")).via == "legacy"
    assert not rs.needs_resolver(Event(0.5, "click", 0.05, apex=0.5))


def _one(ev: dict, texture: str = "none") -> np.ndarray:
    v = validate_spec({"duration": 3.0, "texture": texture, "mood": "neutral", "events": [ev]})
    assert v["valid"], v["errors"]
    return render_spec(v["spec"])


@pytest.mark.parametrize("role", NEW_ROLES)
def test_every_new_role_renders(role):
    x = _one({"role": role, "t": 0.5})
    assert np.isfinite(x).all() and np.abs(x).max() > 1e-4


@pytest.mark.parametrize("bed", NEW_TEXTURES)
def test_every_new_bed_renders(bed):
    v = validate_spec({"duration": 3.0, "texture": bed, "mood": "neutral", "events": []})
    x = render_spec(v["spec"])
    assert np.isfinite(x).all() and np.abs(x).max() > 1e-4


def test_unknown_is_silent_and_reported():
    x = _one({"role": "unknown", "t": 0.5, "kind": "other"})
    assert not np.any(x)
    rep = {r["event"]: r for r in rs.resolve_spec_report(_v11_spec())}
    assert rep["bed"]["address"] == "bed:cafe"
    assert rep[2]["via"] == "silence" and rep[2]["address"] == "unknown:other"
    assert rep[4]["via"] == "legacy" and rep[4]["ignored"] == ["pitch"]


def test_legacy_event_without_fields_is_unchanged():
    a = _one({"role": "click", "t": 0.5, "seed": 3})
    b = _one({"role": "click", "t": 0.5, "seed": 3})
    assert np.array_equal(a, b)


def test_motion_shapes_the_event():
    n = SR
    clip = np.ones((n, 2))
    fi = rs.apply_motion(clip, "fade_in", n)
    assert fi[0, 0] < fi[-1, 0]
    fo = rs.apply_motion(clip, "fade_out", n)
    assert fo[0, 0] > fo[-1, 0]
    lr = rs.apply_motion(clip, "pass_lr", n)
    assert lr[0, 0] > lr[0, 1] and lr[-1, 1] > lr[-1, 0]
    assert lr[n // 2].sum() > lr[0].sum()
    assert rs.apply_motion(clip, None, n) is clip
