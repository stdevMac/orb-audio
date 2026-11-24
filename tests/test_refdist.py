"""Reference distance: runs without the corpus, on four synthetic "real" classes."""

import numpy as np
import pytest

from orb.eval import refdist, refmap

SR = 44100  # like the corpus: the store resamples


def _knocks(rng, n=3):
    x = np.zeros(int(1.6 * SR))
    f0 = rng.uniform(250, 500)
    for i in range(n):
        t0 = int((0.1 + 0.45 * i + rng.uniform(0, 0.03)) * SR)
        t = np.arange(int(0.3 * SR)) / SR
        hit = sum(np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 6)) * np.exp(-t / (0.035 / k)) for k in (1, 2.3, 3.7))
        hit = hit + 0.3 * rng.standard_normal(len(t)) * np.exp(-t / 0.008)
        x[t0 : t0 + len(t)] += hit * rng.uniform(0.6, 1.0)
    return x + 1e-4 * rng.standard_normal(len(x))


def _bell(rng):
    t = np.arange(int(1.5 * SR)) / SR
    f0 = rng.uniform(600, 1400)
    x = sum(a * np.sin(2 * np.pi * f0 * r * t) * np.exp(-t / d) for r, a, d in ((1, 1, 0.5), (2.76, 0.6, 0.3), (5.4, 0.4, 0.15)))
    return np.concatenate([np.zeros(2000), x]) + 1e-4 * rng.standard_normal(len(t) + 2000)


def _rain(rng):
    n = int(2.5 * SR)
    x = rng.standard_normal(n) * 0.2
    for p in rng.integers(0, n - 200, 200):
        x[p : p + 100] += rng.standard_normal(100) * rng.uniform(0.3, 1.2) * np.exp(-np.arange(100) / 20)
    return x


def _hum(rng):
    t = np.arange(int(2.5 * SR)) / SR
    f0 = rng.uniform(80, 130)
    x = sum(np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 6)) / k for k in range(1, 9))
    return x * (1 + 0.2 * np.sin(2 * np.pi * rng.uniform(3, 6) * t)) + 0.02 * rng.standard_normal(len(t))


MAKERS = {"syn_knocks": ("impact", _knocks), "syn_bell": ("event", _bell), "syn_rain": ("bed", _rain), "syn_hum": ("bed", _hum)}
N = 12


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    from scipy.io import wavfile

    root = tmp_path_factory.mktemp("refs")
    rng = np.random.default_rng(0)
    clips, classes = [], {}
    for name, (kind, make) in MAKERS.items():
        ids = []
        for i in range(N):
            x = make(rng)
            x = x / np.max(np.abs(x)) * rng.uniform(0.1, 0.9)  # the level must not matter
            p = root / f"{name}_{i}.wav"
            wavfile.write(p, SR, (x * 32767).astype(np.int16))
            ids.append(len(clips))
            clips.append({"key": f"{name}:{i}", "path": str(p), "group": f"{name}:{i}"})
        classes[name] = {"kind": kind, "clips": ids}
    cache = root / "cache"
    refdist.build_features(cache, clips, jobs=1)
    refdist.build_index(cache, classes, min_clips=8, log=lambda *_: None)
    return refdist.RefStore(cache)


def _fresh(name, n=6, seed=123):
    rng = np.random.default_rng(seed)
    return [MAKERS[name][1](rng).astype(np.float32) for _ in range(n)]


def test_layout_and_level_invariance():
    assert refdist.D == len(refdist.DIMS) == len(set(refdist.DIMS))
    x = _knocks(np.random.default_rng(1))
    a = refdist.clip_features(x, SR, "impact")
    b = refdist.clip_features(0.05 * x, SR, "impact")
    assert a.shape == b.shape and a.shape[0] == 3 and a.shape[1] == refdist.D
    np.testing.assert_allclose(np.nan_to_num(a), np.nan_to_num(b), atol=2e-2)
    assert np.isfinite(a[:, : refdist.N_ERB + 6]).all()


def test_real_scores_near_floor_and_others_near_ceiling(store):
    for name in MAKERS:
        own = refdist.distance(_fresh(name), name, sr=SR, store=store)
        assert own["match"] == "exact" and own["n_clips"] == 6
        assert 0.4 < own["combined"]["score"] < 2.0, (name, own["combined"])
        for other in MAKERS:
            if other != name:
                far = refdist.distance(_fresh(other), name, sr=SR, store=store)
                assert far["combined"]["score"] > 1.5 * own["combined"]["score"], (name, other)
                assert far["typicality"] > own["typicality"]


def test_degrading_moves_the_score_up(store):
    from scipy.signal import butter, sosfiltfilt

    clips = _fresh("syn_knocks")
    scores = [refdist.distance(clips, "syn_knocks", sr=SR, store=store)["combined"]["score"]]
    for fc in (3000, 1200, 500):
        sos = butter(6, fc, fs=SR, output="sos")
        scores.append(refdist.distance([sosfiltfilt(sos, c) for c in clips], "syn_knocks", sr=SR, store=store)["combined"]["score"])
    assert all(b > a for a, b in zip(scores, scores[1:])), scores
    dark = refdist.distance([sosfiltfilt(sos, c) for c in clips], "syn_knocks", sr=SR, store=store)
    assert any(r["says"] in ("too dark", "lacks highs") for r in dark["reasons"]), dark["reasons"]
    assert dark["components"]["spectrum"]["score"] > 2.0


def test_reasons_name_a_decay_that_is_too_long(store):
    rng = np.random.default_rng(5)
    slow = []
    for _ in range(6):
        t = np.arange(int(4.0 * SR)) / SR
        f0 = rng.uniform(600, 1400)
        slow.append(sum(a * np.sin(2 * np.pi * f0 * r * t) * np.exp(-t / 3.0) for r, a in ((1, 1), (2.76, 0.6), (5.4, 0.4))))
    out = refdist.distance(slow, "syn_bell", sr=SR, store=store)
    assert out["components"]["envelope"]["score"] > 2.0
    assert any(r["says"] in ("rings too long", "too long") for r in out["reasons"]), out["reasons"]


def test_unknown_and_unreferenced_families(store):
    out = refdist.distance(_fresh("syn_bell", 2), "riser", sr=SR, store=store)
    assert out["match"] == "none" and out["why"]
    with pytest.raises(KeyError):
        refdist.distance([], "no_such_thing", store=store)


def test_refmap_covers_every_role_texture_and_family():
    from orb.score import EVENT_ROLES, TEXTURES

    assert set(refmap.ROLE_REFS) == set(EVENT_ROLES)
    assert set(refmap.TEXTURE_REFS) == set(TEXTURES)
    for table in (refmap.ROLE_REFS, refmap.TEXTURE_REFS):
        for name, cands in table.items():
            for ref, match in cands:
                assert ref in refmap.REF_CLASSES, (name, ref)
                assert match in ("exact", "near")
    assert set(refmap.FAMILY_REFS.values()) <= set(refmap.REF_CLASSES)
    for role in ("ui_pop", "riser", "glitch", "bird_chirp"):
        assert refmap.ROLE_REFS[role] == [] and refmap.NO_REFERENT[role]
    for name, rc in refmap.REF_CLASSES.items():
        assert rc.kind in refdist.KINDS, name
        assert not set(rc.esc) & refmap.ESC_VOCAL, name
        assert not set(rc.fsd) & refmap.VOCAL_LABELS, name


def test_refmap_selection_rules():
    rc = refmap.REF_CLASSES["glass_shatter"]
    cc0 = {"license": "http://creativecommons.org/publicdomain/zero/1.0/", "tags": "['glass', 'smash']", "title": "x"}
    assert refmap.fsd_match(rc, ["Shatter", "Glass"], cc0)
    assert not refmap.fsd_match(rc, ["Shatter", "Speech"], cc0)  # no voices
    nc = dict(cc0, license="http://creativecommons.org/licenses/by-nc/3.0/")
    assert not refmap.fsd_match(rc, ["Shatter"], nc)  # no non-commercial clips
    cell = refmap.REF_CLASSES["metal_drop"]
    assert refmap.fsd_match(cell, ["Thump_and_thud"], dict(cc0, tags="['metal', 'pipe', 'dropping']"))
    assert not refmap.fsd_match(cell, ["Thump_and_thud"], dict(cc0, tags="['wood', 'drop']"))
    res = refmap.resolve({"glass_shatter": 100, "thump": 50})
    assert res["roles"]["glass_break"] == {"ref": "glass_shatter", "match": "exact", "n": 100, "why": ""}
    assert res["roles"]["punch"]["match"] == "near" and res["roles"]["punch"]["ref"] == "thump"
    assert res["roles"]["riser"]["match"] == "none" and res["roles"]["knock"]["match"] == "none"
