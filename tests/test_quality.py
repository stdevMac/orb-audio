"""Unit tests for the model-free quality metrics in ``orb.eval.quality``.

Every test runs on synthetic signals, so the suite needs only numpy/scipy and
never touches torch or the learned judges.
"""

import numpy as np
import pytest

from orb.eval.quality import (
    EVENT_ROLES,
    bandwidth,
    clank,
    dc_and_clicks,
    loudness,
    onset_ms,
    render_role,
    role_table,
)

SR = 48000


def _sine(freq: float, n: int, sr: int = SR, phase: float = 0.0) -> np.ndarray:
    t = np.arange(n) / sr
    return np.sin(2 * np.pi * freq * t + phase)


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """1/f pink noise via a 1/sqrt(f) spectral tilt on white noise."""
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n)
    freqs[0] = 1.0
    spec /= np.sqrt(freqs)
    return np.fft.irfft(spec, n)


# -- clank --------------------------------------------------------------------


def test_clank_sine_rings():
    x = _sine(1000.0, SR)  # 1 s, exactly on a 46 ms STFT bin
    r = clank(x, SR)
    assert r["n_lines"] >= 1
    assert r["ringing_frac"] > 0.5


def test_clank_noise_does_not_ring():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(SR)
    r = clank(x, SR)
    assert r["ringing_frac"] < 0.05
    assert r["n_lines"] == 0


def test_clank_tonal_flag():
    r = clank(_sine(1000.0, SR), SR, tonal=True)
    assert r["tonal"] is True


# -- dc and clicks ------------------------------------------------------------


def test_click_detected():
    x = _sine(1000.0, SR)
    x[SR // 2] += 1.0  # a full-scale discontinuity
    r = dc_and_clicks(x, SR)
    assert r["n_clicks"] >= 1


def test_clean_sine_has_no_clicks():
    r = dc_and_clicks(_sine(1000.0, SR), SR)
    assert r["n_clicks"] == 0
    assert abs(r["dc"]) < 1e-6


# -- loudness -----------------------------------------------------------------


def test_loudness_pink_noise_calibrated():
    rng = np.random.default_rng(1)
    x = _pink_noise(2 * SR, rng)
    x = x / np.max(np.abs(x))
    l0 = loudness(x, SR)["lufs"]
    x = x * 10 ** ((-23.0 - l0) / 20.0)
    l1 = loudness(x, SR)["lufs"]
    assert abs(l1 - (-23.0)) < 0.5


def test_loudness_fullscale_sine_reference():
    # A full-scale 1 kHz sine is ~-3 LUFS (K-weighting is ~0 dB at 1 kHz).
    l = loudness(_sine(1000.0, SR), SR)["lufs"]
    assert -3.5 < l < -2.5


def test_true_peak_exceeds_sample_peak():
    # A 0 dBFS sine at fs/4, phase-shifted so samples miss the peak: the
    # inter-sample (true) peak is ~0 dB while the sample peak is ~-3 dB.
    x = _sine(SR / 4, SR, phase=np.pi / 4)
    sample_peak_db = 20.0 * np.log10(np.max(np.abs(x)))
    tp = loudness(x, SR)["true_peak_dbtp"]
    assert tp > sample_peak_db


def test_loudness_matches_pyloudnorm():
    pyln = pytest.importorskip("pyloudnorm")
    rng = np.random.default_rng(2)
    x = _pink_noise(2 * SR, rng)
    x = x / np.max(np.abs(x))
    meter = pyln.Meter(SR)
    ref = meter.integrated_loudness(x)
    got = loudness(x, SR)["lufs"]
    assert abs(got - ref) < 0.5


# -- onset --------------------------------------------------------------------


def test_onset_at_one_second():
    n = 2 * SR
    x = np.zeros(n)
    start = SR
    x[start:] = _sine(1000.0, n - start)
    assert abs(onset_ms(x, SR, 1.0)) < 0.1


# -- role table and render ----------------------------------------------------


def test_role_table_covers_all_roles():
    table = role_table()
    assert set(table) == set(EVENT_ROLES)
    assert len(table) == 47
    for role, (dur, esc, labels, text) in table.items():
        assert dur > 0
        assert esc is None or isinstance(esc, str)
        assert labels and all(isinstance(l, str) for l in labels)
        assert isinstance(text, str) and text


def test_render_role_shape():
    x = render_role("bell", 0)
    assert x.ndim == 1
    assert x.dtype == np.float32
    assert x.size == int((role_table()["bell"][0] + 0.6) * SR)


def test_bandwidth_sine():
    r = bandwidth(_sine(1000.0, SR), SR)
    assert r["above_6k"] < 1e-6
    assert r["rolloff_95"] == pytest.approx(1000.0, rel=0.05)
