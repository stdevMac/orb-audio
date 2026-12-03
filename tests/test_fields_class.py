"""The v11 template `fields` class (tranche-2 intents in template words) and the
phrase-check changes for the 27 new roles."""

from __future__ import annotations

import numpy as np

from orb import freetext as ft
from orb import freetext_v11 as fv
from orb import natural_prompts as nat
from orb import natural_v11 as nv
from orb.freetext import Intent, Item
from orb.phrase_check import countable, role_problem


def _rows(n=150, seed=7):
    rng = np.random.default_rng(seed)
    st, bal = fv.Stats(), nat.Balance()
    return [fv.sample_v11(rng, "fields", bal, st, frozenset()) for _ in range(n)], st


def test_fields_rows_pass_the_v11_check_and_show_new_fields():
    rows, st = _rows()
    tags = {t for _, _, ts in rows for t in ts}
    assert {"fields", "act", "new_role", "new_bed", "modifiers"} <= tags
    for text, spec, ts in rows:
        assert ts[0] == "fields" and text == " ".join(text.split()) and spec.events
    assert st.bal11 is not None and sum(st.bal11.roles.values()) > 0


def test_fields_is_deterministic():
    a, _ = _rows(40, 3)
    b, _ = _rows(40, 3)
    assert [r[0] for r in a] == [r[0] for r in b]


def test_class_shares_include_fields():
    assert abs(sum(fv.CLASS_SHARES.values()) - 1.0) < 1e-9 and fv.CLASS_SHARES["fields"] > 0


def test_say_fields_count_and_surface():
    rng = np.random.default_rng(0)
    it = Item("hand_clap", count=3)
    intent = Intent([[it]], "none", "neutral", words={"bed_mode": "unspecified", "count_form": {"item": 0, "form": "word"}})
    text = fv.say_fields(rng, intent)
    assert "single" not in text and nv.check_text_v11(text, intent, frozenset()) is None
    fs = Item("footsteps", on="sand")
    text = fv.say_fields(np.random.default_rng(1), Intent([[fs]], "none", "neutral", words={"bed_mode": "unspecified"}))
    assert "hard floor" not in text


def test_phrase_check_new_roles():
    assert countable("hand_clap") and countable("engine_rev") and not countable("fan")
    assert role_problem("zipper", "zip being pulled") is None
    assert role_problem("hair_dryer", "hair dryer|hair dryers") is not None  # continuous: no plural
    assert role_problem("kettle_whistle", "kettle whistling") is None  # own stem covers "whistl"
    # a legacy phrase that now names a new role is dropped
    assert role_problem("door_knock", "knock then a zipper") is not None
    assert role_problem("door_slam", "fan blowing") is not None
    assert ft.ROLE_PHRASES  # the v10 tables are untouched


def _intent(*items, unsupported=None):
    w = {"bed_mode": "unspecified"}
    if unsupported:
        w["unsupported"] = unsupported
    return Intent([list(items)], "none", "neutral", words=w)


def test_also_mention_conflict_same_kind_only():
    dog, no_dog = {"text": "a dog barking", "label": "dog"}, {"text": "no dogs", "label": "dog", "negated": True}
    voice = {"text": "people talking", "label": "speech"}
    assert nv.also_mention_conflict(_intent(Item("knock"), unsupported=[dog, no_dog])) is not None
    assert nv.also_mention_conflict(_intent(Item("knock"), unsupported=[voice, no_dog])) is None


def test_b4_one_hit_said_as_a_run_is_dropped():
    one = _intent(Item("knock", count=1))
    assert nv.b4_conflict("someone knocking on the door", one) is not None
    assert nv.b4_conflict("someone knocks once on the door", one) is None
    assert nv.b4_conflict("a single knock on the door", one) is None
    assert nv.b4_conflict("someone knocking on the door", _intent(Item("knock", count=3))) is None
    assert nv.b4_conflict("a fan humming", _intent(Item("fan"))) is None  # continuous: B1, not B4


def test_template_rows_never_say_one_hit_as_a_run():
    rng = np.random.default_rng(3)
    st, bal = fv.Stats(), nat.Balance()
    for c in ("plain", "fields", "soft_loud", "repeats"):
        for _ in range(60):
            fv.sample_v11(rng, c, bal, st, frozenset())  # a B4 row is resampled, never kept
    for it in (Item("knock", count=1), Item("microwave_beep", count=1)):
        for s in range(20):
            text = fv._item_text(np.random.default_rng(s), _intent(it), 0, it, fv.V11_LEX, False)
            assert nv.b4_conflict(text, _intent(it)) is None, text
    it = Item(nv.ACT_ROLE, action="knock", obj=sorted(nv.OBJECTS)[0], count=1)
    for s in range(30):
        text = fv.say_fields(np.random.default_rng(s), _intent(it))
        assert nv.b4_conflict(text, _intent(it)) is None, text


def test_ruling_conflict_size_wind_and_bed_level():
    from types import SimpleNamespace as NS

    ev = lambda **k: NS(**{"role": "impact", "size": None, "force": None, **k})  # noqa: E731
    spec = lambda evs, texture="none", bed_level=None: NS(events=evs, texture=texture, bed_level=bed_level)  # noqa: E731
    assert nv.ruling_conflict("four big loud booms", spec([ev(force="high")])) is not None  # S1
    assert nv.ruling_conflict("four big loud booms", spec([ev(force="high", size="high")])) is None
    assert nv.ruling_conflict("a loud boom in a big room", spec([ev(force="high")])) is None
    assert nv.ruling_conflict("wind in the trees", spec([ev(role="knock")], "wind")) is not None  # C5
    assert nv.ruling_conflict("wind in the trees", spec([ev(role="trees_rustle")], "wind")) is None
    assert nv.ruling_conflict("a knock, quiet rain behind", spec([ev(role="knock")], "rain")) is not None  # C10
    assert nv.ruling_conflict("a knock, quiet rain behind", spec([ev(role="knock")], "rain", "low")) is None
    assert nv.ruling_conflict("a siren that fades out", spec([ev(role="siren")])) is not None  # E9
    assert nv.ruling_conflict("a siren that fades out", spec([ev(role="siren", motion="fade_out")])) is None
    assert nv.ruling_conflict("a siren, then the whole thing fades out", spec([ev(role="siren")])) is None
