"""Mastering: the meter, the true-peak limiter, the presets and the dither."""

from __future__ import annotations

import wave

import numpy as np
import pytest

from orb import api
from orb.render import master as M

SR = 48000


def _tone(db: float, seconds: float, f: float = 1000.0, channels: int = 2) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    s = 10.0 ** (db / 20.0) * np.sin(2 * np.pi * f * t)
    return np.repeat(s[:, None], channels, axis=1)


def _fft_true_peak(x: np.ndarray, os: int = 16) -> float:
    """An independent true-peak meter: exact band-limited interpolation."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    xp = np.zeros((M._fast_len(len(x) + 4096), x.shape[1]))
    xp[2048 : 2048 + len(x)] = x
    up = np.fft.irfft(np.fft.rfft(xp, axis=0), len(xp) * os, axis=0) * os
    return float(20 * np.log10(np.abs(up).max()))


def _bed(seconds: float = 6.0, seed: int = 0) -> np.ndarray:
    """A steady noise bed with a little low-pass colour, stereo float32."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((int(seconds * SR), 2))
    k = np.hanning(33)
    x = np.stack([np.convolve(x[:, c], k, mode="same") for c in range(2)], axis=1)
    return (0.25 * x / np.abs(x).max()).astype(np.float32)


def _hit(seconds: float = 1.0) -> np.ndarray:
    """A short decaying burst: a one-shot."""
    rng = np.random.default_rng(1)
    n = int(0.1 * SR)
    burst = rng.standard_normal(n) * np.exp(-np.arange(n) / (0.02 * SR))
    x = np.zeros((max(int(seconds * SR), n + 2400), 2))
    x[2400 : 2400 + n] = (0.8 * burst / np.abs(burst).max())[:, None]
    return x.astype(np.float32)


# -- meter ---------------------------------------------------------------------


def test_ebu_3341_reference_tone_reads_minus_23():
    assert M.integrated_lufs(_tone(-23.0, 5.0)) == pytest.approx(-23.0, abs=0.1)
    assert M.integrated_lufs(_tone(-33.0, 5.0)) == pytest.approx(-33.0, abs=0.1)


def test_relative_gate_drops_the_quiet_parts():
    # EBU Tech 3341 case 3, shortened; the few blocks that straddle a level
    # change pass the gate, which is why the full case uses 60 s.
    parts = np.concatenate((_tone(-36.0, 3.0), _tone(-23.0, 40.0), _tone(-36.0, 3.0)))
    assert M.integrated_lufs(parts) == pytest.approx(-23.0, abs=0.1)
    assert M.integrated_lufs(parts) > M.integrated_lufs(_tone(-23.0, 40.0)) - 0.05


def test_silence_around_a_sound_does_not_change_its_loudness():
    x = _tone(-20.0, 4.0)
    padded = np.concatenate((np.zeros((SR * 2, 2)), x, np.zeros((SR * 3, 2))))
    a, b = M.measure(x), M.measure(padded)
    assert b["momentary_max_lufs"] == pytest.approx(a["momentary_max_lufs"], abs=0.01)
    # BS.1770: the blocks that straddle the ends are part silence and pass the gate.
    assert a["integrated_lufs"] - 0.4 < b["integrated_lufs"] <= a["integrated_lufs"] + 1e-9
    assert b["active_s"] == pytest.approx(a["active_s"], abs=0.61)


def test_momentary_of_a_clip_shorter_than_the_window():
    m = M.measure(_tone(-23.0, 0.1))
    assert m["momentary_max_lufs"] == pytest.approx(-23.0 + 10 * np.log10(0.1 / 0.4), abs=0.1)
    assert M.measure(np.zeros((1000, 2)))["momentary_max_lufs"] == float("-inf")


def test_loudness_range():
    x = np.concatenate((_tone(-20.0, 12.0), _tone(-30.0, 12.0)))
    assert M.measure(x)["lra_lu"] == pytest.approx(10.0, abs=1.0)
    assert M.measure(_tone(-20.0, 8.0))["lra_lu"] == pytest.approx(0.0, abs=0.1)


def test_true_peak_between_samples():
    n = np.arange(9600)
    fade = np.minimum(1.0, np.minimum(n, n[::-1]) / 960.0)
    x = 0.5 * np.sin(2 * np.pi * n / 4 + np.pi / 4) * fade  # every sample is 0.354, the crest is 0.5
    assert 20 * np.log10(np.abs(x).max()) == pytest.approx(-9.03, abs=0.01)
    for os in (4, 8, 16):
        assert M.true_peak_dbtp(x, os=os) == pytest.approx(-6.02, abs=0.05)
    # never below the sample peak
    rng = np.random.default_rng(0)
    y = rng.standard_normal(4000)
    assert M.true_peak_dbtp(y) >= 20 * np.log10(np.abs(y).max())


def test_quality_module_uses_this_meter():
    from orb.eval import quality

    x = _bed(2.0)
    got = quality.loudness(x, SR)
    assert got["lufs"] == pytest.approx(M.integrated_lufs(x), abs=1e-9)
    assert got["true_peak_dbtp"] == pytest.approx(M.true_peak_dbtp(x, os=4), abs=1e-6)


# -- limiter -------------------------------------------------------------------


def test_limiter_returns_the_input_when_under_the_ceiling():
    x = _bed(1.0)
    y, info = M.limit(x, SR, -1.0)
    assert y is x
    assert info["gain_reduction_db"] == 0.0


def test_limiter_holds_the_true_peak_ceiling():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((SR, 2)) * 0.5  # full-band noise, peaks far over
    for ceiling in (-1.0, -3.0):
        y, info = M.limit(x, SR, ceiling)
        assert y.shape == x.shape
        assert info["gain_reduction_db"] > 3.0
        assert M.true_peak_dbtp(y, os=8) <= ceiling + 1e-9
        assert _fft_true_peak(y) <= ceiling + 1e-6  # white noise to Nyquist: the worst case for any meter
        assert info["trim_db"] > -0.2


def test_limiter_leaves_the_rest_of_the_clip_alone_and_stays_aligned():
    x = _bed(2.0).astype(np.float64)
    x[SR : SR + 200] += 1.5 * np.hanning(200)[:, None]
    y, info = M.limit(x, SR, -1.0)
    assert info["gain_reduction_db"] > 2.0
    far = np.r_[0 : SR - 2400, SR + SR // 2 + 4800 : 2 * SR]
    assert np.array_equal(y[far], x[far])
    assert np.argmax(np.abs(y[:, 0])) == np.argmax(np.abs(x[:, 0]))
    # both channels get the same gain
    g = y[SR - 100 : SR + 300] / x[SR - 100 : SR + 300]
    assert np.allclose(g[:, 0], g[:, 1], atol=1e-9)


@pytest.mark.parametrize("f", [50.0, 1000.0, 10000.0])
def test_limiter_does_not_distort_a_steady_tone(f):
    x = _tone(5.0, 2.0, f)  # 6 dB over a -1 dBTP ceiling
    y, _ = M.limit(x, SR, -1.0)
    seg = y[SR // 2 : SR // 2 + SR, 0] * np.hanning(SR)
    P = np.abs(np.fft.rfft(seg)) ** 2
    k = int(f)
    fund = P[k - 4 : k + 5].sum()
    assert 10 * np.log10((P[1:].sum() - fund) / fund) < -80.0
    assert _fft_true_peak(y) <= -1.0


# -- presets -------------------------------------------------------------------


def test_presets():
    assert M.preset_names() == ("none", "streaming", "mobile", "ebu", "atsc", "game")
    assert (M.PRESETS["streaming"].target_lufs, M.PRESETS["streaming"].ceiling_dbtp) == (-14.0, -1.0)
    assert (M.PRESETS["mobile"].target_lufs, M.PRESETS["mobile"].ceiling_dbtp) == (-16.0, -1.0)
    assert (M.PRESETS["ebu"].target_lufs, M.PRESETS["ebu"].ceiling_dbtp) == (-23.0, -1.0)
    assert (M.PRESETS["atsc"].target_lufs, M.PRESETS["atsc"].ceiling_dbtp) == (-24.0, -2.0)
    assert (M.PRESETS["game"].target_lufs, M.PRESETS["game"].ceiling_dbtp) == (-18.0, -3.0)
    with pytest.raises(ValueError):
        M.master(_bed(1.0), "loud")


def test_none_returns_the_same_array():
    x = _bed(1.0)
    for preset in (None, "none"):
        y, rep = M.master(x, preset)
        assert y is x
        assert rep["mode"] == "none"


@pytest.mark.parametrize("preset", ["streaming", "mobile", "ebu", "atsc", "game"])
def test_a_bed_lands_on_the_integrated_target(preset):
    x = _bed(6.0)
    y, rep = M.master(x, preset)
    p = M.PRESETS[preset]
    assert rep["mode"] == "integrated"
    assert rep["on_target"] and abs(rep["error_lu"]) <= 0.2
    assert M.integrated_lufs(y) == pytest.approx(p.target_lufs, abs=0.2)
    assert _fft_true_peak(y) <= p.ceiling_dbtp
    assert y.dtype == x.dtype and y.shape == x.shape


def test_a_one_shot_is_matched_on_its_loudest_400_ms_and_reported():
    x = _hit()
    y, rep = M.master(x, "ebu")
    assert rep["mode"] == "momentary"
    assert rep["momentary_max_lufs"] == pytest.approx(-23.0, abs=0.2)
    assert rep["on_target"]
    for key in ("lufs", "momentary_max_lufs", "true_peak_dbtp", "gain_db", "gain_reduction_db", "error_lu", "limited_by"):
        assert key in rep
    assert rep["input"]["duration_s"] == pytest.approx(1.0)


def test_a_click_is_not_crushed_to_reach_the_target():
    x = np.zeros((SR // 2, 2), dtype=np.float32)
    x[2400:2448] = 0.9 * np.hanning(48)[:, None]  # 1 ms
    y, rep = M.master(x, "streaming")
    # Stopped by its peak, and the report says so: under the loudness target,
    # at the ceiling, which is the one-shot's other way of being on target.
    assert rep["limited_by"] == "ceiling" and rep["reached"] == "peak" and rep["on_target"]
    assert rep["gain_reduction_db"] <= 6.0 + 1e-6 and rep["compression_db"] == 0.0
    assert rep["error_lu"] < -0.2
    assert -1.0 - M.PEAK_RULE_DB <= _fft_true_peak(y) <= -1.0


@pytest.mark.parametrize("preset", ["streaming", "mobile", "ebu", "atsc", "game"])
def test_a_one_shot_is_on_target_by_loudness_or_by_peak_and_never_over(preset):
    p = M.PRESETS[preset]
    n = int(0.3 * SR)
    rng = np.random.default_rng(0)
    dense = np.repeat((0.2 * rng.standard_normal(n) * np.hanning(n))[:, None], 2, axis=1)
    sparse = np.zeros((n, 2))
    t = np.arange(480) / SR
    sparse[480:960] = (0.5 * np.exp(-t / 0.002) * np.sin(2 * np.pi * 2500 * t))[:, None]
    for x in (dense, sparse):
        y, rep = M.master(x, preset)
        assert rep["mode"] == "momentary" and rep["on_target"]
        assert rep["momentary_max_lufs"] <= p.target_lufs + 0.2
        assert _fft_true_peak(y) <= p.ceiling_dbtp + 1e-6
        assert rep["gain_reduction_db"] <= p.max_gr_db + 1e-6
        if rep["reached"] == "loudness":
            assert rep["limited_by"] is None and abs(rep["error_lu"]) <= 0.2
        else:
            assert rep["reached"] == "peak" and rep["limited_by"] == "ceiling"
            assert rep["true_peak_dbtp"] >= p.ceiling_dbtp - M.PEAK_RULE_DB


def _sparse_mix(seconds: float = 8.0, every: float = 0.5, tail: float = 0.0) -> np.ndarray:
    """Hits over silence (or over their own long tails): programme whose loudness sits far under its peaks."""
    rng = np.random.default_rng(4)
    x = np.zeros((int(seconds * SR), 2))
    n = int(0.03 * SR)
    hit = rng.standard_normal(n) * np.exp(-np.arange(n) / (0.004 * SR))
    for k in range(int(seconds / every) - 1):
        a = int((0.2 + k * every) * SR)
        x[a : a + n] += (0.8 * hit / np.abs(hit).max())[:, None]
    if tail:
        m = int(tail * SR)
        ir = rng.standard_normal(m) * np.exp(-np.arange(m) / (0.25 * tail * SR)) * 0.05
        size = M._fast_len(len(x) + m)
        ring = np.fft.irfft(np.fft.rfft(x, size, axis=0) * np.fft.rfft(ir, size)[:, None], size, axis=0)[: len(x)]
        x = 0.8 * (x + ring) / np.abs(x + ring).max()
    return x.astype(np.float32)


def test_limited_by_names_a_stop_that_was_measured():
    # Dry hits over silence cannot be at -14 LUFS under -1 dBTP inside the
    # dynamics budget. The report says so, and it is true: the gain is at the
    # cap, and a pass at that gain is what was measured. (The reduction
    # allowances on their own here; the reshaping allowance is the next test.)
    x = _sparse_mix()
    free = {"shape_max_db": None}
    y, rep = M.master(x, "streaming", **free)
    p = M.PRESETS["streaming"]
    assert rep["mode"] == "integrated"
    assert rep["limited_by"] == "dynamics_budget" and rep["reached"] is None and not rep["on_target"]
    assert rep["error_lu"] < -0.2
    cap = M._gain_cap(rep["input"]["true_peak_dbtp"], p, p.programme_max_gr_db, 24.0, M.DEFAULT_LIMITER, M.DEFAULT_COMPRESSOR)
    assert rep["gain_db"] == pytest.approx(cap, abs=1e-3)
    assert rep["gain_reduction_db"] <= p.programme_max_gr_db + 1e-6
    assert rep["compression_db"] <= M.DEFAULT_COMPRESSOR.max_db + 1e-6
    assert _fft_true_peak(y) <= -1.0 + 1e-6
    # More room for the limiter buys these hits nothing: each is over inside
    # the limiter's hold, so it is turned down whole and comes out the same.
    _, more = M.master(x, "streaming", max_gr_db=p.programme_max_gr_db + 6.0, **free)
    assert more["limited_by"] == "dynamics_budget" and more["error_lu"] == pytest.approx(rep["error_lu"], abs=0.1)
    # With something between the hits it does, so the stop that was named is the real one.
    ring = _sparse_mix(every=1.0, tail=0.3)
    _, a = M.master(ring, "streaming", compressor=None, max_gr_db=3.0, floor_guard=False, **free)
    _, b = M.master(ring, "streaming", compressor=None, max_gr_db=9.0, floor_guard=False, **free)
    assert a["limited_by"] == "dynamics_budget" and b["error_lu"] > a["error_lu"] + 0.5
    # a quiet target is reached, and then nothing is named
    _, quiet = M.master(x, "ebu")
    if quiet["on_target"]:
        assert quiet["limited_by"] is None and abs(quiet["error_lu"]) <= 0.2
    for r in (rep, more, quiet):
        assert r["limited_by"] != "passes"
        assert (r["limited_by"] is None) == (abs(r["error_lu"]) <= 0.2)


def test_the_dynamics_do_not_reshape_a_sound_past_the_shape_allowance():
    # Hits over their own short tails under a loud preset: the reduction
    # allowances would take the hits down against the tails by more than 2 dB
    # RMS. The gain stops where the reshaping reaches its allowance, and the
    # report names the dynamics as the stop.
    x = _sparse_mix(every=1.0, tail=0.3)
    y, rep = M.master(x, "streaming")
    _, free = M.master(x, "streaming", shape_max_db=None)
    # Hits over tails move in level: the smaller allowance.
    assert M._level_spread_db(x, M.SAMPLE_RATE) > M.STEADY_MAX_DB
    assert free["shape_db"] > M.SHAPE_MAX_DB + 1.0
    assert rep["shape_db"] <= M.SHAPE_MAX_DB + 1e-3
    assert rep["gain_db"] < free["gain_db"] and rep["error_lu"] < free["error_lu"]
    assert rep["limited_by"] == "dynamics_budget" and not rep["on_target"]
    assert _fft_true_peak(y) <= -1.0 + 1e-6
    # A tighter allowance stops earlier.
    _, tight = M.master(x, "streaming", shape_max_db=0.1)
    assert tight["shape_db"] <= 0.1 + 1e-3 and tight["error_lu"] < rep["error_lu"]
    # With long tails the limiter alone gets there inside the allowance (the
    # compressor starts reshaping 6 dB under the ceiling, the limiter at it).
    _, long = M.master(_sparse_mix(tail=1.2), "streaming", shape_max_db=0.4)
    assert long["on_target"] and long["compression_db"] == 0.0 and long["shape_db"] <= 0.4 + 1e-3
    # A dense bed is steady, is not reshaped and lands.
    assert M._level_spread_db(_bed(6.0), M.SAMPLE_RATE) <= M.STEADY_MAX_DB
    _, bed = M.master(_bed(6.0), "streaming")
    assert bed["on_target"] and bed["shape_db"] <= M.STEADY_SHAPE_MAX_DB + 1e-3
    # A one-shot keeps its peak rule: the gain still brings its peak to the
    # ceiling before any reshaping is counted.
    _, hit = M.master(_hit(), "streaming")
    assert hit["on_target"] and hit["shape_db"] <= M.SHAPE_MAX_DB + 1e-3


def test_the_compressor_works_on_programme_only_and_buys_loudness_from_the_tails():
    # The compressor's mechanics, with the reduction allowances only.
    x = _sparse_mix(tail=1.2)
    with_c, rep_c = M.master(x, "streaming", shape_max_db=None)
    without, rep_l = M.master(x, "streaming", compressor=None, shape_max_db=None)
    assert rep_c["mode"] == "integrated" and rep_c["compression_db"] > 0.5
    assert rep_l["compression_db"] == 0.0
    assert rep_c["error_lu"] >= rep_l["error_lu"] - 0.05
    assert rep_c["error_lu"] > rep_l["error_lu"] + 0.5 or rep_l["on_target"]
    for y in (with_c, without):
        assert _fft_true_peak(y) <= -1.0 + 1e-6
    # under the threshold the compressor is not there at all
    bed = _bed(6.0)
    a, ra = M.master(bed, "ebu")
    b, rb = M.master(bed, "ebu", compressor=None)
    assert ra["compression_db"] == 0.0 and np.array_equal(a, b)


def test_the_floor_guard_does_not_lift_a_quiet_background_into_hearing():
    rng = np.random.default_rng(9)
    n = 10 * SR
    t = np.arange(n) / SR
    gate = ((t % 1.0) < 0.2) * np.clip(np.minimum(t % 1.0, 0.2 - t % 1.0) / 0.01, 0.0, 1.0)  # quiet tone bursts ...
    x = np.repeat((0.05 * gate * np.sin(2 * np.pi * 1000.0 * t))[:, None], 2, axis=1)
    x = (x + 10.0 ** (-62.0 / 20.0) * rng.standard_normal((n, 1))).astype(np.float32)  # ... over hiss at -62 dBFS
    assert M.background_dbfs(x) == pytest.approx(-62.0, abs=0.7)
    # a tail is not a floor: it does not stay at any level
    decay = np.repeat((0.5 * np.exp(-t / 0.4) * np.sin(2 * np.pi * 300.0 * t))[:, None], 2, axis=1)
    assert M.background_dbfs(decay) is None
    y, rep = M.master(x, "streaming")
    assert rep["mode"] == "integrated"
    assert rep["limited_by"] == "noise_floor" and not rep["on_target"]
    assert rep["background_dbfs"] <= M.FLOOR_MAX_DBFS + 0.3
    assert rep["gain_db"] == pytest.approx(M.FLOOR_MAX_DBFS + 62.0, abs=0.7)
    _, free = M.master(x, "streaming", floor_guard=False)
    assert free["gain_db"] > rep["gain_db"] + 3.0 and free["background_dbfs"] > M.FLOOR_MAX_DBFS + 3.0
    # a bed that is the programme is not a background
    bed = _bed(6.0) * 0.2
    _, rb = M.master(bed, "streaming")
    assert rb["on_target"] and rb["limited_by"] is None


def test_silence_is_left_alone():
    x = np.zeros((SR, 2), dtype=np.float32)
    y, rep = M.master(x, "streaming")
    assert y is x and rep["mode"] == "silent"


def test_mastering_is_deterministic_and_keeps_mono_mono():
    x = _hit()[:, 0]
    a, _ = M.master(x, "mobile")
    b, _ = M.master(x, "mobile")
    assert a.shape == x.shape and np.array_equal(a, b)


def test_master_set_keeps_relative_levels():
    loud, quiet = _hit(), _hit() * 0.25
    out, rep = M.master_set([loud, quiet], "game")
    assert len(out) == 2 and len(rep["clips"]) == 2
    before = M.measure(loud)["momentary_max_lufs"] - M.measure(quiet)["momentary_max_lufs"]
    after = M.measure(out[0])["momentary_max_lufs"] - M.measure(out[1])["momentary_max_lufs"]
    # one gain for both; the limiter may take at most 2 dB off the loud one
    assert after == pytest.approx(before, abs=2.0)
    assert rep["level_drift_lu"] <= 2.0
    assert max(c["gain_reduction_db"] for c in rep["clips"]) <= 2.0 + 1e-6
    assert rep["clips"][0]["gain_db"] == rep["clips"][1]["gain_db"] == rep["gain_db"]
    assert max(_fft_true_peak(o) for o in out) <= -3.0
    # the loudest clip is the one at the target
    assert rep["clips"][0]["momentary_max_lufs"] >= rep["clips"][1]["momentary_max_lufs"]


# -- dither and files ----------------------------------------------------------


def test_quantize_default_is_plain_rounding_and_silence_stays_zero():
    x = np.array([[0.0, 0.5], [-0.25, 1.5]])
    assert np.array_equal(M.quantize(x), np.rint(np.clip(x, -1, 1) * 32767.0).astype(np.int32))
    assert not M.quantize(np.zeros((100, 2))).any()


@pytest.mark.parametrize("name,level", [("tpdf", -96.3), ("shaped", -93.3)])
def test_dither_level_and_seed(name, level):
    n = 20000
    q = M.quantize(np.zeros((n, 2)), 16, name, seed=5)
    rms = np.sqrt(np.mean((q / 32767.0) ** 2))
    assert 20 * np.log10(rms) == pytest.approx(level, abs=0.5)
    assert 20 * np.log10(rms) < -90.0  # under the noise gate of scripts/eval_noise.py
    assert np.array_equal(q, M.quantize(np.zeros((n, 2)), 16, name, seed=5))
    assert not np.array_equal(q, M.quantize(np.zeros((n, 2)), 16, name, seed=6))


def test_default_dither_only_with_a_delivery_preset():
    assert M.default_dither(None) == "none"
    assert M.default_dither("none") == "none"
    assert M.default_dither("game") == "none"
    for preset in ("streaming", "mobile", "ebu", "atsc"):
        assert M.default_dither(preset) == "tpdf"


def _read(path):
    with wave.open(str(path), "rb") as w:
        return w.getsampwidth(), w.getnchannels(), w.readframes(w.getnframes())


def test_save_wav_bit_depths(tmp_path):
    x = _hit(0.2)
    api.save_wav(x, tmp_path / "a.wav")
    width, ch, raw = _read(tmp_path / "a.wav")
    assert (width, ch) == (2, 2)
    assert np.array_equal(np.frombuffer(raw, "<i2").reshape(-1, 2), np.rint(x.astype(np.float64) * 32767.0).astype("<i2"))

    api.save_wav(x, tmp_path / "d.wav", dither="tpdf", seed=1)
    api.save_wav(x, tmp_path / "d2.wav", dither="tpdf", seed=1)
    assert _read(tmp_path / "d.wav") == _read(tmp_path / "d2.wav")
    assert _read(tmp_path / "d.wav")[2] != raw

    api.save_wav(x, tmp_path / "b.wav", bits=24, dither="tpdf")  # dither is ignored at 24 bits
    width, ch, raw24 = _read(tmp_path / "b.wav")
    assert (width, ch) == (3, 2)
    b = np.frombuffer(raw24, np.uint8).reshape(-1, 3).astype(np.int32)
    v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
    v = np.where(v >= 1 << 23, v - (1 << 24), v).reshape(-1, 2)
    assert np.array_equal(v, np.rint(x.astype(np.float64) * 8388607.0).astype(np.int32))

    api.save_wav(x, tmp_path / "f.wav", bits=32)
    data = (tmp_path / "f.wav").read_bytes()
    assert data[:4] == b"RIFF" and data[8:12] == b"WAVE"
    assert np.array_equal(np.frombuffer(data[-x.size * 4 :], "<f4").reshape(-1, 2), x)


# -- the render option ---------------------------------------------------------

SPEC = {
    "duration": 2.0,
    "texture": "none",
    "mood": "neutral",
    "events": [{"role": "ui_pop", "t": 0.4, "dur": 0.16, "gain_db": -8.0, "pan": 0.0, "seed": 3}],
}


def test_render_spec_default_is_untouched_and_master_is_an_option():
    plain = api.render_spec(SPEC)
    assert np.array_equal(plain, api.render_spec(SPEC, master=None))
    assert np.array_equal(plain, api.render_spec(SPEC, master="none"))
    out = api.render_spec(SPEC, master="game")
    assert out.dtype == np.float32 and out.shape == plain.shape
    assert not np.array_equal(out, plain)
    ref, rep = api.master_audio(plain, "game")
    assert np.array_equal(out, ref)
    assert _fft_true_peak(out) <= -3.0
    assert rep["preset"] == "game"


def test_master_covers_the_tail_of_a_cue_in_a_space():
    # A cue in a space runs past its Spec's duration; the whole of it, tail
    # included, is what gets mastered. A small live room with a far source is
    # the render that reaches the space mixer's peak guard.
    for space, distance in (("cathedral", None), ("bathroom", 6.0)):
        # late in the cue, so that even the short room is still ringing at its end
        events = [dict(e, t=1.7, **({"distance": distance} if distance else {})) for e in SPEC["events"]]
        spec = {**SPEC, "space": space, "events": events}
        plain = api.render_spec(spec)
        assert plain.shape[0] > int(SPEC["duration"] * SR)
        out = api.render_spec(spec, master="streaming")
        assert out.shape == plain.shape and out.dtype == np.float32
        ref, rep = api.master_audio(plain, "streaming")
        assert np.array_equal(out, ref)
        assert _fft_true_peak(out) <= -1.0 + 1e-6
        assert rep["on_target"] or rep["limited_by"] is not None
        assert rep["error_lu"] <= 0.2
        assert abs(float(out.mean())) < 1e-3  # the audit's limit on the mean


def test_subsonic_filter_takes_the_swell_and_nothing_else():
    n = 2 * SR
    t = np.arange(n) / SR
    tone = np.zeros(n)
    tone[SR:] = 0.5 * np.sin(2 * np.pi * 1000.0 * t[: n - SR])
    swell = np.zeros(n)
    swell[SR:] = 0.4 * np.exp(-t[: n - SR] / 0.2)  # one-sided, like a small room's
    y = M.subsonic(tone + swell, SR)
    assert y.shape == tone.shape
    assert np.abs(y[: SR - 1]).max() < 1e-4  # causal: nothing before the sound
    assert abs(float(y.mean())) < 1e-4 < abs(float((tone + swell).mean()))
    # the swell (sample 0 of it is a step, which is kept) is gone, the tone is not
    assert np.abs(y[SR + SR // 2 :] - tone[SR + SR // 2 :]).max() < 0.01 < swell[SR + SR // 2]
    quiet = M.subsonic(tone, SR)
    assert np.abs(quiet - tone)[SR + 4800 :].max() < 0.01  # 0.8 degrees of phase at 1 kHz, no level change
    assert M.subsonic_share(tone + swell, SR) > 0.01 > M.subsonic_share(tone, SR)


def test_the_dc_blocker_is_always_there_and_takes_dc_only():
    n = 2 * SR
    t = np.arange(n) / SR
    for f, tol in ((20.0, 0.13), (80.0, 0.035), (1000.0, 0.003)):  # 7 / 1.8 / 0.14 degrees of phase
        tone = np.zeros(n)
        tone[SR // 2 :] = 0.5 * np.sin(2 * np.pi * f * t[: n - SR // 2])
        y = M.dc_block(tone, SR)
        assert np.abs(y[: SR // 2 - 1]).max() < 1e-6  # causal: nothing before the sound
        assert np.abs(y - tone)[SR:].max() < tol * 0.5
        assert abs(np.abs(y[SR:]).max() / 0.5 - 1.0) < 0.01  # under 0.1 dB of level at 20 Hz
        assert np.abs(M.dc_block(tone + 0.2, SR)[SR:] - y[SR:]).max() < 1e-3  # an offset is gone ...
    # ... and a dry low thump's peak is not raised (a 10 Hz second-order filter raises this one by 0.3 dB)
    thump = np.zeros((SR, 2))
    k = np.arange(SR - 4800) / SR
    thump[4800:] = (0.9 * np.exp(-k / 0.08) * np.sin(2 * np.pi * 55.0 * k))[:, None]
    assert -0.5 < 20 * np.log10(np.abs(M.dc_block(thump, SR)).max() / np.abs(thump).max()) < 0.05
    # no switch: the chain's output moves smoothly with what is under 10 Hz
    hit = _hit().astype(np.float64)
    swell = np.zeros_like(hit)
    swell[2400:] = np.exp(-np.arange(len(hit) - 2400) / (0.2 * SR))[:, None]
    levels = [M.master(hit + a * swell, "ebu")[1]["momentary_max_lufs"] for a in (0.0, 0.005, 0.01, 0.02)]
    assert max(levels) - min(levels) < 0.3


def test_limiting_one_sided_peaks_leaves_no_offset():
    # Spikes that all point the same way: taking them down moves the mean,
    # and the chain takes that out again without going over the ceiling.
    rng = np.random.default_rng(5)
    x = 0.02 * rng.standard_normal((2 * SR, 2))  # a one-shot: under 3 s
    for at in range(2400, 2 * SR - 480, 2400):
        x[at : at + 48] += (0.8 * np.sin(np.pi * np.arange(48) / 48))[:, None]
    # no offset in the input, and no step at its ends for the DC blocker to answer
    x -= x.mean(axis=0)
    ramp = np.minimum(1.0, np.minimum(np.arange(len(x)), np.arange(len(x))[::-1]) / (0.25 * SR))
    x *= (0.5 - 0.5 * np.cos(np.pi * ramp))[:, None]
    d = M.dc_block(x, SR)
    env = M._peak_envelopes_exact(d, M.LIMITER_OS)
    y, rep = M.master(x, "streaming")
    outs, rep_set = M.master_set([x, 0.5 * x], "streaming")
    assert rep["mode"] == "momentary"
    for o, r in ((y, rep), (outs[0], rep_set["clips"][0])):
        assert r["gain_reduction_db"] >= 1.5
        g = 10 ** (r["gain_db"] / 20)
        plain = M._limit_from_env(d, *env, g, -1.0, SR, M.LimiterSettings())[0]
        alone = abs(float(plain.mean()))  # what the limiter alone leaves
        assert alone > 3e-5 and abs(float(np.asarray(o, dtype=np.float64).mean())) < 0.35 * alone
        assert _fft_true_peak(o) <= -1.0 + 1e-6


def test_master_set_is_turned_down_exactly_and_names_its_stop():
    # The same last pass as master(): over, then one plain gain for the set.
    beds =[0.2 * _bed(4.0, seed=s) * g for s, g in ((0, 1.0), (1, 0.5), (2, 0.25))]
    out, rep = M.master_set(beds, "mobile")
    assert rep["reached"] == "loudness" and rep["on_target"] and rep["limited_by"] is None
    assert abs(rep["error_lu"]) <= 0.2
    assert max(c["error_lu"] for c in rep["clips"]) <= 0.2
    hits = [_hit(), _hit() * 0.25]
    out, rep = M.master_set(hits, "streaming")
    assert rep["error_lu"] <= 0.2 and rep["limited_by"] != "passes"
    assert (rep["limited_by"] is None) == (abs(rep["error_lu"]) <= 0.2)
    if rep["limited_by"] == "ceiling":
        assert rep["reached"] == "peak" and rep["on_target"]
        assert max(_fft_true_peak(o) for o in out) >= -1.0 - M.PEAK_RULE_DB
    assert max(c["gain_reduction_db"] for c in rep["clips"]) <= M.SET_MAX_GR_DB + 1e-6
    assert max(_fft_true_peak(o) for o in out) <= -1.0 + 1e-6


def test_master_is_not_part_of_the_spec():
    from orb.tools import SPEC_SCHEMA, validate_spec

    assert "master" not in SPEC_SCHEMA["properties"]
    assert "master" not in api.spec_to_dict(api.dict_to_spec(SPEC))
    assert validate_spec({**SPEC, "master": "game"})["valid"] is False


def test_tools_take_master_as_a_render_option(tmp_path, monkeypatch):
    from orb import tools

    monkeypatch.setenv("ORB_OUTPUT_DIR", str(tmp_path))
    plain = tools.dispatch("orb_render_spec", {"spec": SPEC})
    assert "master" not in plain
    out = tools.dispatch("orb_render_spec", {"spec": SPEC, "master": "ebu"})
    assert out["path"].endswith("_ebu.wav") and out["path"] != plain["path"]
    assert out["master"]["preset"] == "ebu" and out["master"]["true_peak_dbtp"] <= -1.0
    assert out["spec"] == plain["spec"]
    import json

    json.dumps(out, allow_nan=False)
    with pytest.raises(tools.OrbToolError):
        tools.dispatch("orb_render_spec", {"spec": SPEC, "master": "loud"})

    pack = tools.dispatch("orb_variants", {"spec": SPEC, "n": 3, "master": "game"})
    gains = {v["master"]["gain_db"] for v in pack["variants"]}
    assert len(gains) == 1 and pack["master"]["gain_db"] in gains
    json.dumps(pack, allow_nan=False)
