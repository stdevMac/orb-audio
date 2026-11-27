"""Unit tests for the model-free quality metrics in ``orb.eval.quality``.

Every test runs on synthetic signals, so the suite needs only numpy/scipy and
never touches torch or the learned judges.
"""

import time

import numpy as np
import pytest

from orb.eval.quality import (
    EVENT_ROLES,
    bandwidth,
    clank,
    dc_and_clicks,
    loudness,
    onset_ms,
    regressions,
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


@pytest.mark.parametrize("freq", [100.0, 200.0, 1000.0, 8000.0])
def test_clank_sine_rings_at_all_frequencies(freq):
    # Low tones used to miss: their +/-1/3-octave neighbourhood is a couple of
    # bins and held the peak's own Hann main lobe, so the median was inflated.
    x = _sine(freq, SR)
    r = clank(x, SR)
    assert r["n_lines"] >= 1
    assert r["ringing_frac"] > 0.8
    assert r["max_prominence_db"] <= 120.0


def test_clank_pure_sine_main_lobe_energy():
    # ringing_frac must sum the Hann main lobe (bins +/-2), not just the peak
    # bin, so a pure sine reads near 1.0.
    r = clank(_sine(1000.0, SR), SR)
    assert r["ringing_frac"] > 0.9


def test_clank_noise_does_not_ring():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(SR)
    r = clank(x, SR)
    assert r["ringing_frac"] < 0.05
    assert r["n_lines"] == 0


def test_clank_noise_speed():
    # The per-peak median query is vectorised; 6 s of white noise must scan in
    # well under 1.5 s.
    rng = np.random.default_rng(0)
    x = rng.standard_normal(6 * SR)
    t0 = time.perf_counter()
    clank(x, SR)
    assert time.perf_counter() - t0 < 1.5


def test_clank_tonal_flag():
    r = clank(_sine(1000.0, SR), SR, tonal=True)
    assert r["tonal"] is True


# -- dc and clicks ------------------------------------------------------------


def test_click_detected():
    x = _sine(1000.0, SR)
    x[SR // 2] += 1.0  # a full-scale discontinuity
    r = dc_and_clicks(x, SR)
    assert r["n_clicks"] >= 1


def test_click_step_glitch_detected():
    # A 0.5-amplitude step is a clear click. A 200 Hz tone keeps the local
    # derivative small, so the step clears the 10x local-RMS gate comfortably.
    x = _sine(200.0, SR)
    x[SR // 2] += 0.5
    assert dc_and_clicks(x, SR)["n_clicks"] >= 1


def test_event_onset_from_silence_is_not_a_click():
    # A decaying noise burst that starts after 0.5 s of digital silence has a
    # big first derivative, but it must not count as a click.
    rng = np.random.default_rng(5)
    n = SR
    x = np.zeros(n)
    start = SR // 2
    env = np.exp(-np.arange(n - start) / (0.02 * SR))
    x[start:] = rng.standard_normal(n - start) * env
    assert dc_and_clicks(x, SR)["n_clicks"] == 0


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


def test_loudness_stereo_sums_channels():
    # BS.1770 sums per-channel mean squares (G=1.0 for L and R); identical L/R
    # at -23 LUFS each read -20 LUFS (+3 dB over mono), not downmixed mono.
    rng = np.random.default_rng(3)
    x = _pink_noise(2 * SR, rng)
    x = x / np.max(np.abs(x))
    l0 = loudness(x, SR)["lufs"]
    ch = x * 10 ** ((-23.0 - l0) / 20.0)
    stereo = np.stack([ch, ch])
    l = loudness(stereo, SR)["lufs"]
    assert abs(l - (-20.0)) < 0.5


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


def test_loudness_stereo_matches_pyloudnorm():
    pyln = pytest.importorskip("pyloudnorm")
    rng = np.random.default_rng(4)
    x = _pink_noise(2 * SR, rng)
    x = x / np.max(np.abs(x))
    ch = x * 10 ** ((-23.0 - loudness(x, SR)["lufs"]) / 20.0)
    stereo = np.stack([ch, ch])
    meter = pyln.Meter(SR)
    ref = meter.integrated_loudness(stereo.T)  # pyloudnorm wants (samples, channels)
    got = loudness(stereo, SR)["lufs"]
    assert abs(got - ref) < 0.5


# -- regressions --------------------------------------------------------------


def _role_entry(**mean):
    return {"mean": mean}


def test_regressions_ringing_frac_needs_both_gates():
    # 0 -> 0.001 is up >50% relative but not >0.02 absolute: not a regression.
    assert regressions(_role_entry(ringing_frac=0.0), _role_entry(ringing_frac=0.001)) == []
    # 0.10 -> 0.20 clears both gates: a regression.
    assert regressions(_role_entry(ringing_frac=0.10), _role_entry(ringing_frac=0.20)) != []
    # 0.10 -> 0.12 is <50% relative: not a regression.
    assert regressions(_role_entry(ringing_frac=0.10), _role_entry(ringing_frac=0.12)) == []


def test_regressions_clicks_need_plus_one():
    # A fractional rise below 1.0 is not flagged.
    assert regressions(_role_entry(n_clicks=2.0), _role_entry(n_clicks=2.5)) == []
    # A rise of 1.0 or more is flagged.
    assert regressions(_role_entry(n_clicks=2.0), _role_entry(n_clicks=3.0)) != []
    # New clicks from silence (0 -> 1) are flagged.
    assert regressions(_role_entry(n_clicks=0.0), _role_entry(n_clicks=1.0)) != []


def test_regressions_no_change():
    before = _role_entry(ast=0.8, clap_rank=1.0, esc_sim=0.6, ringing_frac=0.1, n_clicks=0.0, onset_ms=5.0)
    after = _role_entry(ast=0.8, clap_rank=1.0, esc_sim=0.6, ringing_frac=0.1, n_clicks=0.0, onset_ms=5.0)
    assert regressions(before, after) == []


# -- onset --------------------------------------------------------------------


def test_onset_at_one_second():
    n = 2 * SR
    x = np.zeros(n)
    start = SR
    x[start:] = _sine(1000.0, n - start)
    assert abs(onset_ms(x, SR, 1.0)) < 0.1


# -- role table and render ----------------------------------------------------


def test_role_table_covers_all_roles():
    from orb.eval.refmap import ROLES_NOT_MEASURED

    table = role_table()
    # every role is measured here or explicitly listed as not measured, never both
    assert set(table) | set(ROLES_NOT_MEASURED) == set(EVENT_ROLES)
    assert not set(table) & set(ROLES_NOT_MEASURED)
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


def test_loudness_accepts_samples_by_channels():
    """ORB renders are (samples, channels): identical L/R reads +3 dB over mono."""
    from orb.eval.quality import loudness

    sr = 48000
    x = 0.1 * np.random.default_rng(1).standard_normal(2 * sr)
    mono = loudness(x, sr)["lufs"]
    stereo = loudness(np.c_[x, x], sr)["lufs"]
    assert abs(stereo - mono - 3.01) < 0.05
