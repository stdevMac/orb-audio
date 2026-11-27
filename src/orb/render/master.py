"""Mastering: loudness meter, true-peak limiter, delivery presets, dither.

Numpy only (the renderer runs in Pyodide). Nothing here runs unless a preset
is asked for: the default render path does not import this module's output
and stays bit-identical.

The parts
---------

* **Meter** (:func:`measure`): ITU-R BS.1770-4 integrated loudness
  (K-weighting, 400 ms blocks with 75 % overlap, absolute gate -70 LUFS,
  relative gate -10 LU), maximum momentary (400 ms) and short-term (3 s)
  loudness, loudness range (EBU Tech 3342) and true peak.
* **True peak** (:func:`true_peak_dbtp`): polyphase Kaiser-windowed sinc
  interpolation, 64 taps per phase, 4x / 8x / 16x. The filter is flat to
  0.0012 dB up to 0.45 fs (21.6 kHz at 48 kHz). The remaining under-read is
  the distance from the true crest to the nearest oversampled point, at most
  ``-20 log10 cos(pi f / (os fs))``: at 4x, 0.17 dB at fs/4 and 0.69 dB at
  fs/2; at 8x, 0.04 dB and 0.17 dB; at 16x, 0.01 dB and 0.04 dB. Phase 0 of
  the interpolator is the input itself, so the true peak is never below the
  sample peak. Above 0.45 fs the filter itself rolls off (1.3 dB at 0.48 fs),
  as every finite interpolator does.
* **Limiter** (:func:`limit`): stereo-linked, 5 ms look-ahead, gain computed
  from the 8x oversampled peak envelope, zero latency (offline, the output is
  aligned with the input and has the same length). Its detector and the
  check on its output use ideal (FFT) interpolation, not the meter's filter,
  and the true peaks in a mastering report are that 16x reading. See its
  docstring.
* **DC blocker** (:func:`dc_block`): a first-order high-pass at 2.5 Hz,
  causal, always the head of a preset's chain. It is there for every clip
  alike, so nothing switches: a cue with a little more or a little less
  under 10 Hz is mastered by the same chain. At that corner it does nothing
  that can be heard or measured on a dry sound (-0.07 dB and 7 degrees at
  20 Hz; it does not raise the peak of a low thump the way a 10 Hz
  second-order filter does) and it takes an offset or a drift out before
  the dynamics see it. Limiting peaks that lean to one side puts an offset
  back in; the chain takes it out of what the dynamics took off, with the
  same filter on a one-shot and, on programme, by subtracting the smoothed
  size of that difference (:func:`_unbias`; a preset's output mean
  is under 1e-3 of full scale for every clip, gated in
  ``scripts/eval_master.py``). It is not a rumble filter: a swell at 5 to 10 Hz
  passes, and has to be dealt with where it is made (:func:`subsonic`, a
  10 Hz second-order high-pass, is kept as a tool and is not in the chain).
* **Compressor** (:class:`CompressorSettings`): wideband, stereo-linked,
  soft-knee, ahead of the limiter, for programme material only. See "The
  chain" below.
* **Presets** (:data:`PRESETS`) and the targeting loop (:func:`master`,
  :func:`master_set`).
* **Dither** (:func:`quantize`): TPDF or first-order noise-shaped, by seed.

The policy for short sounds
---------------------------

Integrated loudness is a statement about programme material. A 300 ms click
fills no more than a few gating blocks, and a cue shorter than 400 ms fills
none, so "this click is at -14 LUFS integrated" is not a measurement anybody
else can repeat. The rule here:

* A cue with at least :data:`SHORT_ACTIVE_S` (3 s, the EBU short-term window)
  of programme above the relative gate is matched on **integrated** loudness.
* Any other cue is matched on its **maximum momentary** loudness: the loudest
  400 ms window, taken at every sample offset (a cue shorter than 400 ms is
  read as if followed by silence), set to ``target + short_offset_lu``. The
  offset is 0: a steady sound has the same momentary and integrated loudness,
  so the two rules agree where they meet for steady material, and a short
  burst with the energy of a steady sound is not heard as quieter than it.
  This stays inside EBU R128 s1, which allows short-form content a maximum
  momentary loudness of target + 8 LU.
* Silence around a sound is gated out of both measures. Maximum momentary
  loudness does not move at all when a cue is padded. Integrated loudness
  moves a little, as the standard has it: the gating blocks that straddle
  the two ends of the sound are part silence and still pass the relative
  gate (0.25 LU lower for a 5 s steady sound in a long silent file, less
  for longer sounds).

The chain, and what "on target" means
-------------------------------------

**A one-shot** (the maximum momentary rule): DC blocker, gain, limiter. No
compressor: there is no programme around a single hit for it to ride, and a
slow gain change on one event is a change of that event's shape.

A one-shot is delivered the way one-shots are: as loud as the target *or* at
the peak ceiling, whichever comes first. It is **on target** when

* its loudest 400 ms is within 0.2 LU of the preset's loudness
  (``reached = "loudness"``), or
* its true peak is at the preset's ceiling (within 0.3 dB) with the
  limiter's allowance (``max_gr_db``, 6 dB, or the reshaping it may do,
  below) used and the loudness still under
  the target (``reached = "peak"``, ``limited_by = "ceiling"``). ``error_lu``
  still says how far under the loudness it is.

It is never over either. For a 0.3 s one-shot that reads, per preset:

=========  =====================  =================
preset     loudest 400 ms         or true peak
=========  =====================  =================
streaming  -14 LUFS               -1 dBTP
mobile     -16 LUFS               -1 dBTP
ebu        -23 LUFS               -1 dBTP
atsc       -24 LUFS               -2 dBTP
game       -18 LUFS               -3 dBTP
=========  =====================  =================

A dense one-shot (a noise burst, a whoosh, a chord) gets to the loudness; a
sparse one (a click, a tick, a drip) gets to the peak first, and is then as
loud as that sound can be without being reshaped, which is what a sound
library or a game audio bank ships. A set that must keep its balance is
mastered with :func:`master_set` instead.

**Programme** (the integrated rule): DC blocker, gain, compressor, limiter.

* The compressor is wideband and stereo-linked, with its threshold 3 dB
  under the ceiling, a 6 dB soft knee and a ratio of 3:1, and it takes at
  most ``max_db`` off. Its level detector is the same true-peak envelope the
  limiter uses, with a 20 ms look-ahead (its attack is over before the hit
  arrives, so the attack goes through at one gain and keeps its shape), a
  40 ms hold, and a release that depends on the programme: 80 dB/s after an
  isolated hit, and a slow path (400 ms window, 6 dB/s) that holds the gain
  steady through sustained level, where a fast release would pump or turn
  low notes into distortion. What it does to a sparse cue is turn the
  attacks down and leave the body, the tails and the room between the hits
  up: the upward half of the job, done by the make-up gain. The cost is
  measured, not assumed: an onset's peak comes down against its own 400 ms
  (``scripts/eval_master.py``, the transients table).
* The limiter then has ``programme_max_gr_db`` (6 dB) for what is left.
* The gain is capped where both are used up; a cue that is still under the
  target there is left short with ``limited_by = "dynamics_budget"`` and is
  *not* on target. That is where dry, sparse hits end up under a loud
  preset: their loudness is the loudness of the hits themselves, and with
  the peak fixed it only rises if the hits are reshaped.

The dynamics have a second budget, for both kinds: how much they may
**reshape** the sound (``shape_max_db``: :data:`SHAPE_MAX_DB`, 0.4 dB, and
:data:`STEADY_SHAPE_MAX_DB`, 0.6 dB, for programme whose level is steady
while it sounds, :func:`_level_spread_db` at most :data:`STEADY_MAX_DB`). A
reduction that is the same wherever the sound is, is a change of level; one
that takes the hits down and leaves the rest up is a change of shape, and
:func:`_shape_db` measures it: the spread (dB RMS) of the chain's reduction
over the clip's energy. The gain stops where that spread reaches the
allowance, even with reduction allowance left, and the report names the stop as the
dynamics' (``"dynamics_budget"``, or ``"ceiling"`` for a one-shot, which is
then on target by its peak). The compressor starts reshaping 6 dB under
the ceiling, the limiter only at it, so on programme that the reshaping
stops, the limiter alone is run as well and the louder of the two is kept.
This is what keeps mastering from moving a
sound away from real recordings of it: under -14 LUFS the full allowances
(9 dB of compression, 6 dB of limiting) made paper rustle, a skateboard
roll, fireworks, an engine, applause and snow footsteps measurably less like
the real thing (their ``orb.eval.refdist`` score worse by up to 0.43 of the
real-vs-real floor, where ``scripts/eval_master.py`` allows 0.10), and a
sparse texture turns less real with as little as 3 dB of limiting. Measured
over every role with a referent and thirteen settings of the two
allowances (1326 results), none whose spread stayed under the allowance was
worse by more than 0.07 (one-shots under 0.4 dB: 0.04, programme under
0.6 dB: 0.07); one-shots at 0.5 dB went to 0.09, programme at 0.7 dB to
0.09, and over 1 dB the results were worse by up to 0.43. A steady bed
gets the larger allowance because it must still land (the sci-fi bed needs
0.6 dB under -14 LUFS) and a level that does not move has little shape to
lose; programme that moves does not: a skateboard roll (its 100 ms levels
spread by 2.5 to 3.1 dB, texture beds by 0.9 to 1.4) at 0.6 dB was worse
by 0.11. A dense bed is barely reshaped by any
reduction and keeps the full allowances; a sparse cue under a loud preset
is delivered short, which is what it is.

Two more stops, for both kinds:

* The gain is capped where it would lift the floor the clip rests on (a bed
  before the first event and between the hits, at least 20 dB under the
  sound; :func:`background_dbfs`) above :data:`FLOOR_MAX_DBFS` (-53 dBFS):
  ``limited_by = "noise_floor"``, not on target. A loudness target is not a
  reason to make a quiet floor audible. A tail is not a floor, and a bed
  that is the programme is not one either and is brought to the target.
* The make-up gain is capped at ``max_gain_db`` (24 dB), so that a nearly
  silent input is not turned into noise: ``limited_by = "max_gain"``.

Where one of these two stops a programme cue the compressor has no gain to
make room for, and the cue is delivered without it if that is louder.

``limited_by`` is a measurement: it is set only when the last pass ran at
that cap's gain and came out under the target. A result over the target is
turned down by a plain gain, exactly.

The report returned by :func:`master` always carries what was reached:
integrated and maximum momentary loudness, true peak, gain, compression and
gain reduction.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Sequence

import numpy as np

__all__ = [
    "PRESETS",
    "Preset",
    "CompressorSettings",
    "dc_block",
    "background_dbfs",
    "k_weighting",
    "integrated_lufs",
    "true_peak_dbtp",
    "measure",
    "limit",
    "master",
    "master_set",
    "quantize",
    "default_dither",
    "preset_names",
]

SAMPLE_RATE = 48000

ABS_GATE_LUFS = -70.0
REL_GATE_LU = -10.0
LRA_REL_GATE_LU = -20.0
BLOCK_S = 0.4  # momentary window, and the BS.1770 gating block
HOP_S = 0.1  # 75 % overlap
SHORT_TERM_S = 3.0

# Below this much gated programme a cue is matched on maximum momentary
# loudness instead of integrated loudness (see the module docstring).
SHORT_ACTIVE_S = 3.0

# Interpolator: zero crossings of the sinc kept on each side, Kaiser beta.
_OS_HALF = 32
_OS_BETA = 8.0
# Oversampling of the limiter's detector, and of the check on its output.
LIMITER_OS = 8
CHECK_OS = 16


# -- presets -----------------------------------------------------------------


@dataclass(frozen=True)
class Preset:
    """A delivery target.

    ``target_lufs`` is ``None`` for ``none`` (no mastering at all).
    """

    name: str
    target_lufs: float | None
    ceiling_dbtp: float
    max_gr_db: float = 6.0
    note: str = ""
    # The same cap for programme material (matched on integrated loudness).
    programme_max_gr_db: float = 6.0


PRESETS: dict[str, Preset] = {
    "none": Preset("none", None, 0.0, 0.0, "no mastering: the mix as rendered (the default)"),
    "streaming": Preset(
        "streaming", -14.0, -1.0, 6.0,
        "music and video streaming services: -14 LUFS integrated, -1 dBTP",
    ),
    "mobile": Preset(
        "mobile", -16.0, -1.0, 6.0,
        "apps, podcasts and phone speakers (AES TD1004 / Apple): -16 LUFS, -1 dBTP",
    ),
    "ebu": Preset("ebu", -23.0, -1.0, 6.0, "EBU R128 broadcast: -23 LUFS, -1 dBTP"),
    "atsc": Preset("atsc", -24.0, -2.0, 6.0, "ATSC A/85 broadcast: -24 LKFS, -2 dBTP"),
    # Game assets are summed by the engine, many at once, and usually stored
    # with a lossy codec. -18 LUFS is the ASWG-R001 figure for handheld titles
    # and sits 6 LU above its console figure (-24), so an asset only ever has
    # to be turned down in the engine. -3 dBTP leaves room for two coincident
    # full-level voices (+3 dB if uncorrelated) and for codec overshoot.
    "game": Preset(
        "game", -18.0, -3.0, 6.0,
        "game assets: -18 LUFS (ASWG-R001 handheld), -3 dBTP of headroom for summing",
    ),
}


def preset_names(include_none: bool = True) -> tuple[str, ...]:
    return tuple(n for n in PRESETS if include_none or n != "none")


def _preset(preset: str | Preset | None) -> Preset:
    if preset is None:
        return PRESETS["none"]
    if isinstance(preset, Preset):
        return preset
    try:
        return PRESETS[str(preset)]
    except KeyError:
        raise ValueError(f"unknown master preset {preset!r} (one of: {', '.join(PRESETS)})") from None


# -- helpers -----------------------------------------------------------------


def _as_2d(audio: np.ndarray) -> np.ndarray:
    """(n,) or (n, channels) -> float64 (n, channels)."""
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2:
        raise ValueError("audio must be (samples,) or (samples, channels)")
    return x


def _fast_len(n: int) -> int:
    """Smallest 5-smooth number >= n (a fast FFT size)."""
    best = 1 << max(1, int(np.ceil(np.log2(max(n, 2)))))
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            q = -(-n // p35)  # ceil
            m = p35 * (1 << max(0, int(np.ceil(np.log2(max(q, 1))))))
            if n <= m < best:
                best = m
            p35 *= 3
        p5 *= 5
    return best


def _db(x: float) -> float:
    return float(20.0 * np.log10(x)) if x > 0.0 else float("-inf")


def _lufs(energy: float) -> float:
    return float(-0.691 + 10.0 * np.log10(energy)) if energy > 0.0 else float("-inf")


def _energy(lufs: float) -> float:
    return float(10.0 ** ((lufs + 0.691) / 10.0))


# -- K-weighting -------------------------------------------------------------


def _k_coefficients(sr: float) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """The two BS.1770-4 biquads, (b0, b1, b2, a1, a2) each, for ``sr``.

    At 48 kHz these are the coefficients printed in the recommendation; other
    rates use the same analogue prototypes.
    """
    f0, G, Q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    K = np.tan(np.pi * f0 / sr)
    Vh = 10.0 ** (G / 20.0)
    Vb = Vh**0.4996667741545416
    a0 = 1.0 + K / Q + K * K
    shelf = (
        (Vh + Vb * K / Q + K * K) / a0,
        2.0 * (K * K - Vh) / a0,
        (Vh - Vb * K / Q + K * K) / a0,
        2.0 * (K * K - 1.0) / a0,
        (1.0 - K / Q + K * K) / a0,
    )
    f0, Q = 38.13547087602444, 0.5003270373238773
    K = np.tan(np.pi * f0 / sr)
    a0 = 1.0 + K / Q + K * K
    hp = (1.0 / a0, -2.0 / a0, 1.0 / a0, 2.0 * (K * K - 1.0) / a0, (1.0 - K / Q + K * K) / a0)
    return shelf, hp


def k_weighting(x: np.ndarray, sr: float) -> np.ndarray:
    """BS.1770-4 K-weighting along the last axis.

    The two biquads are applied as their exact frequency response on a
    zero-padded FFT. The padding (0.5 s) is far longer than the filters'
    impulse responses (the 38 Hz high-pass has decayed by more than 400 dB),
    so the result equals the recursive filter to rounding error.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[-1]
    if n == 0:
        return x.copy()
    m = _fast_len(n + int(0.5 * sr))
    z = np.exp(-2j * np.pi * np.fft.rfftfreq(m))
    H = np.ones_like(z)
    for b0, b1, b2, a1, a2 in _k_coefficients(sr):
        H *= (b0 + b1 * z + b2 * z * z) / (1.0 + a1 * z + a2 * z * z)
    return np.fft.irfft(np.fft.rfft(x, m, axis=-1) * H, m, axis=-1)[..., :n]


_CHANNEL_GAINS = np.array([1.0, 1.0, 1.0, 1.41, 1.41])


def _power_cumsum(x: np.ndarray, sr: float) -> np.ndarray:
    """Running sum of the channel-weighted K-weighted power; x is (n, ch)."""
    if x.shape[1] > len(_CHANNEL_GAINS):
        raise ValueError("at most 5 channels (L, R, C, Ls, Rs)")
    kw = k_weighting(x.T, sr)
    p = (_CHANNEL_GAINS[: x.shape[1], None] * kw * kw).sum(axis=0)
    return np.concatenate(([0.0], np.cumsum(p)))


def _blocks(cs: np.ndarray, block: int, hop: int) -> np.ndarray:
    """Mean power of every ``block``-sample window on a ``hop`` grid."""
    n = len(cs) - 1
    if n < block:
        return np.empty(0)
    starts = np.arange(0, n - block + 1, hop)
    return (cs[starts + block] - cs[starts]) / block


def _sliding_max_power(cs: np.ndarray, block: int) -> float:
    """Largest mean power of any ``block``-sample window (every offset).

    A signal shorter than the window is read as if followed by silence.
    """
    n = len(cs) - 1
    if n <= 0:
        return 0.0
    if n <= block:
        return float(cs[-1]) / block
    return float(np.max(cs[block:] - cs[:-block])) / block


def _gate(energies: np.ndarray, rel_lu: float = REL_GATE_LU) -> np.ndarray:
    """Blocks that pass the absolute gate and then the relative gate."""
    gated = energies[energies > _energy(ABS_GATE_LUFS)]
    if gated.size == 0:
        return gated
    rel = float(np.mean(gated)) * 10.0 ** (rel_lu / 10.0)
    out = energies[(energies > rel) & (energies > _energy(ABS_GATE_LUFS))]
    return out if out.size else gated


def _integrated(cs: np.ndarray, sr: float, short: str = "pad") -> tuple[float, float]:
    """(integrated LUFS, seconds of gated programme) from a power cumsum."""
    block, hop = int(BLOCK_S * sr), int(HOP_S * sr)
    n = len(cs) - 1
    if n <= 0:
        return float("-inf"), 0.0
    if n < block:
        # No full gating block. "pad": the 400 ms window that holds the whole
        # signal. "mean": the mean over the signal's own length (what
        # ``orb.eval.quality`` has always reported for such a clip).
        e = float(cs[-1]) / (block if short == "pad" else n)
        if e <= _energy(ABS_GATE_LUFS):
            return float("-inf"), 0.0
        return _lufs(e), n / sr
    gated = _gate(_blocks(cs, block, hop))
    if gated.size == 0:
        return float("-inf"), 0.0
    return _lufs(float(np.mean(gated))), BLOCK_S + HOP_S * (gated.size - 1)


def integrated_lufs(audio: np.ndarray, sr: float = SAMPLE_RATE, short: str = "pad") -> float:
    """BS.1770-4 integrated loudness of (n,) or (n, channels) audio, in LUFS."""
    return _integrated(_power_cumsum(_as_2d(audio), sr), sr, short)[0]


def _loudness_range(cs: np.ndarray, sr: float) -> float:
    """EBU Tech 3342 loudness range, in LU."""
    block, hop = int(SHORT_TERM_S * sr), int(HOP_S * sr)
    e = _gate(_blocks(cs, block, hop), LRA_REL_GATE_LU)
    if e.size < 2:
        return 0.0
    e = np.sort(e)
    lo = e[int((e.size - 1) * 0.10 + 0.5)]
    hi = e[int((e.size - 1) * 0.95 + 0.5)]
    return float(10.0 * np.log10(hi / lo))


# -- true peak ---------------------------------------------------------------


@lru_cache(maxsize=8)
def _interp_phases(os: int) -> tuple[np.ndarray, ...]:
    """Polyphase taps for ``os``x interpolation, phases 1 .. os-1.

    Kaiser-windowed sinc with the cut-off at the input Nyquist frequency.
    Each phase is normalised to unity gain at DC. Phase 0 is the identity and
    is not returned.
    """
    if os < 2 or os > 32:
        raise ValueError("oversampling must be in [2, 32]")
    k = np.arange(-_OS_HALF * os, _OS_HALF * os + 1)
    h = np.sinc(k / os) * np.kaiser(len(k), _OS_BETA)
    phases = []
    for j in range(1, os):
        c = h[j::os][: 2 * _OS_HALF]
        phases.append(c / c.sum())
    return tuple(phases)


def _peak_envelopes(x: np.ndarray, os: int) -> tuple[np.ndarray, np.ndarray]:
    """Per input sample: (|x|, largest |interpolated value| in (n, n+1)).

    Both are the maximum over channels; ``x`` is (n, channels) float64.
    """
    n = x.shape[0]
    on = np.abs(x).max(axis=1) if n else np.zeros(0)
    between = np.zeros(n)
    for c in _interp_phases(os):
        for ch in range(x.shape[1]):
            y = np.convolve(x[:, ch], c)[_OS_HALF : _OS_HALF + n]
            np.maximum(between, np.abs(y), out=between)
    return on, between


def _true_peak_lin(x: np.ndarray, os: int) -> float:
    if x.shape[0] == 0:
        return 0.0
    on, between = _peak_envelopes(x, os)
    return float(max(on.max(), between.max()))


# Band-limited ("ideal") interpolation by zero-padding the spectrum, in blocks.
_FFT_BLOCK = 1 << 16
_FFT_GUARD = 1 << 11


def _peak_envelopes_exact(x: np.ndarray, os: int) -> tuple[np.ndarray, np.ndarray]:
    """As :func:`_peak_envelopes`, by ideal band-limited interpolation.

    The polyphase interpolator rolls off above 0.45 fs, so it under-reads
    peaks made of the top few percent of the band (0.15 to 0.3 dB on
    full-band noise). The limiter cannot afford that, so its detector and its
    final check interpolate in the frequency domain instead: flat to Nyquist.
    The signal is taken as silent outside its ends. It is processed in blocks
    of 65536 samples of which 2048 at each side are overlap and discarded;
    the wrap-around left at a block's kept edge is under 0.002 dB.
    """
    n, chans = x.shape
    on = np.abs(x).max(axis=1) if n else np.zeros(0)
    between = np.zeros(n)
    if n == 0:
        return on, between
    g = _FFT_GUARD
    length = min(_FFT_BLOCK, _fast_len(n + 2 * g))
    if length % 2:
        length += 1
    keep = length - 2 * g
    half = length // 2
    spec = np.zeros(length * os // 2 + 1, dtype=np.complex128)
    seg = np.zeros(length)
    for start in range(0, n, keep):
        lo, hi = start - g, start - g + length
        a, b = max(lo, 0), min(hi, n)
        m = min(keep, n - start)
        for ch in range(chans):
            seg[:] = 0.0
            seg[a - lo : b - lo] = x[a:b, ch]
            spec[: half + 1] = np.fft.rfft(seg)
            spec[half] *= 0.5
            y = np.fft.irfft(spec, length * os)[g * os : (g + m) * os].reshape(m, os)
            np.maximum(between[start : start + m], os * np.abs(y[:, 1:]).max(axis=1), out=between[start : start + m])
    return on, between


def _true_peak_exact(x: np.ndarray, os: int = 16) -> float:
    if x.shape[0] == 0:
        return 0.0
    on, between = _peak_envelopes_exact(x, os)
    return float(max(on.max(), between.max()))


def true_peak_dbtp(audio: np.ndarray, sr: float = SAMPLE_RATE, os: int = 8, method: str = "polyphase") -> float:
    """True peak of (n,) or (n, channels) audio in dBTP, ``os``x oversampled.

    ``method`` ``"polyphase"`` is the meter (windowed sinc, as BS.1770 Annex 2
    describes); ``"fft"`` is ideal band-limited interpolation, which is what
    the limiter is held to. ``sr`` does not enter the result (the interpolator
    works in samples); it is there so the meter functions share one signature.
    """
    if method not in ("polyphase", "fft"):
        raise ValueError("method must be 'polyphase' or 'fft'")
    x = _as_2d(audio)
    return _db(_true_peak_lin(x, os) if method == "polyphase" else _true_peak_exact(x, os))


# -- the meter ---------------------------------------------------------------


def _loudness_only(x: np.ndarray, sr: float) -> dict[str, float]:
    cs = _power_cumsum(x, sr)
    integrated, active = _integrated(cs, sr)
    return {
        "integrated_lufs": integrated,
        "momentary_max_lufs": _lufs(_sliding_max_power(cs, int(BLOCK_S * sr))),
        "short_term_max_lufs": _lufs(_sliding_max_power(cs, int(SHORT_TERM_S * sr))),
        "lra_lu": _loudness_range(cs, sr),
        "active_s": float(active),
    }


def measure(audio: np.ndarray, sr: float = SAMPLE_RATE, os: int = 8) -> dict[str, float]:
    """Everything the meter reads, for (n,) or (n, channels) audio.

    ``integrated_lufs`` (BS.1770-4), ``momentary_max_lufs`` (loudest 400 ms
    window at any offset), ``short_term_max_lufs`` (loudest 3 s window),
    ``lra_lu`` (EBU Tech 3342), ``true_peak_dbtp`` (``os``x), ``sample_peak_dbfs``,
    ``active_s`` (seconds of programme above the gates) and ``duration_s``.
    Windows longer than the signal read it as if followed by silence. Silence
    reads ``-inf``.
    """
    x = _as_2d(audio)
    out = _loudness_only(x, sr)
    out["true_peak_dbtp"] = _db(_true_peak_lin(x, os))
    out["sample_peak_dbfs"] = _db(float(np.abs(x).max()) if x.size else 0.0)
    out["duration_s"] = x.shape[0] / float(sr)
    return out


# -- limiter -----------------------------------------------------------------


def _trailing_max(x: np.ndarray, w: int) -> np.ndarray:
    """y[n] = max(x[n-w+1 .. n]) (van Herk / Gil-Werman, O(n))."""
    n = len(x)
    if w <= 1 or n == 0:
        return x.copy()
    pad = (-n) % w
    xp = np.concatenate((x, np.full(pad, -np.inf))) if pad else x
    b = xp.reshape(-1, w)
    pre = np.maximum.accumulate(b, axis=1).ravel()
    suf = np.maximum.accumulate(b[:, ::-1], axis=1)[:, ::-1].ravel()
    y = pre.copy()
    y[w - 1 :] = np.maximum(suf[: len(pre) - w + 1], pre[w - 1 :])
    return y[:n]


def _leading_max(x: np.ndarray, w: int) -> np.ndarray:
    """y[n] = max(x[n .. n+w-1])."""
    return _trailing_max(x[::-1], w)[::-1]


def _release(d: np.ndarray, db_per_sample: float) -> np.ndarray:
    """Follow ``d`` up at once and fall at a fixed number of dB per sample."""
    ramp = db_per_sample * np.arange(len(d))
    return np.maximum.accumulate(d + ramp) - ramp


def _trailing_mean(x: np.ndarray, w: int) -> np.ndarray:
    """y[n] = mean(x[n-w+1 .. n]), with zeros before the start."""
    cs = np.concatenate((np.zeros(w), np.cumsum(x)))
    return (cs[w:] - cs[:-w]) / w


@dataclass(frozen=True)
class LimiterSettings:
    lookahead_ms: float = 5.0
    hold_ms: float = 30.0
    release_db_s: float = 80.0
    slow_window_ms: float = 200.0
    slow_ratio: float = 1.5
    slow_release_db_s: float = 12.0
    margin_db: float = 0.1


DEFAULT_LIMITER = LimiterSettings()


def _reduction_db(need_db: np.ndarray, sr: float, s: LimiterSettings) -> np.ndarray:
    """The limiter's gain reduction (dB >= 0) from the reduction each sample needs.

    The result is never below ``need_db`` at any sample: every stage either
    takes a maximum that includes the sample itself or averages values that
    are each at least as large.
    """
    look = max(1, int(round(s.lookahead_ms * 1e-3 * sr)))
    hold = max(1, int(round(s.hold_ms * 1e-3 * sr)))
    slow_w = max(1, int(round(s.slow_window_ms * 1e-3 * sr)))
    # Hold: every crest of a waveform down to 1 / (2 * hold) Hz re-triggers
    # before the hold runs out, so a low note gets a constant gain instead of
    # a gain that follows its half-cycles (which is distortion).
    held = _trailing_max(need_db, hold)
    fast = _release(held, s.release_db_s / sr)
    # Programme-dependent part: where reduction is needed again and again (a
    # bed pushed into the ceiling) its running mean is high and a slow release
    # takes over, so the gain stops moving; after one isolated transient the
    # mean is small and the fast release decides.
    slow = np.minimum(s.slow_ratio * _trailing_mean(held, slow_w), _trailing_max(held, slow_w))
    slow = _release(slow, s.slow_release_db_s / sr)
    env = np.maximum(fast, slow)
    # Look-ahead: the reduction needed anywhere in the next `look` samples,
    # then a Hann-weighted mean of the last `look` + 1 values of that. The
    # gain glides down over the look-ahead and arrives at the peak in full.
    ahead = _leading_max(env, look + 1)
    w = np.hanning(look + 3)[1:-1]
    w /= w.sum()
    padded = np.concatenate((np.full(look, ahead[0]), ahead))
    out = np.convolve(padded, w, mode="valid")
    out = np.maximum(out, need_db)  # rounding in the mean, never more than 1e-12 dB
    out[out < 1e-7] = 0.0
    return out


def _need_db(on: np.ndarray, between: np.ndarray, ceiling_lin: float) -> np.ndarray:
    """Reduction (dB >= 0) each sample needs to keep its neighbourhood under the ceiling.

    A sample's gain scales the interpolated waveform on both sides of it, so
    its neighbourhood is the open interval (n-1, n+1).
    """
    p = np.maximum(on, between)
    p[1:] = np.maximum(p[1:], between[:-1])
    return 20.0 * np.log10(np.maximum(p, ceiling_lin) / ceiling_lin)


def _limit_from_env(
    x: np.ndarray,
    on: np.ndarray,
    between: np.ndarray,
    gain: float,
    ceiling_dbtp: float,
    sr: float,
    settings: LimiterSettings,
) -> tuple[np.ndarray, float]:
    """``x * gain`` limited to the ceiling; (output, max gain reduction in dB).

    ``on`` / ``between`` are the peak envelopes of ``x`` itself (they scale
    with ``gain``, so they are computed once for all passes of the loop).
    """
    tp = gain * float(max(on.max(), between.max())) if len(on) else 0.0
    if tp <= 10.0 ** (ceiling_dbtp / 20.0):
        return (x if gain == 1.0 else x * gain), 0.0
    target = 10.0 ** ((ceiling_dbtp - settings.margin_db) / 20.0)
    red = _reduction_db(_need_db(on * gain, between * gain, target), sr, settings)
    return x * (gain * 10.0 ** (-red / 20.0))[:, None], float(red.max())


def _enforce_ceiling(y: np.ndarray, ceiling_dbtp: float, os: int = CHECK_OS) -> tuple[np.ndarray, float, float]:
    """Check the true peak of the result and trim if it is over.

    Returns (audio, true peak in dBTP after the trim, trim in dB <= 0). The
    limiter's gain is computed from the unlimited signal's 8x envelope; the
    interpolated peaks of the *limited* signal can differ slightly where the
    gain is moving, and a 16x grid finds crests an 8x grid steps over. The
    0.1 dB margin covers that in practice; this check (16x, ideal
    interpolation) makes it a guarantee.
    """
    tp = _true_peak_exact(y, os)
    ceiling = 10.0 ** (ceiling_dbtp / 20.0)
    if tp <= ceiling:
        return y, _db(tp), 0.0
    # 0.005 dB under: more than the block interpolation's own error (0.002 dB)
    # and than float32 rounding of the result.
    k = ceiling / tp * 10.0 ** (-0.005 / 20.0)
    return y * k, _db(tp * k), _db(k)


def limit(
    audio: np.ndarray,
    sr: float = SAMPLE_RATE,
    ceiling_dbtp: float = -1.0,
    settings: LimiterSettings = DEFAULT_LIMITER,
) -> tuple[np.ndarray, dict[str, float]]:
    """True-peak limiter. Returns ``(audio, info)``.

    * **Detector.** The signal is interpolated 8x (ideal band-limited
      interpolation, flat to Nyquist); each sample's level is the
      largest magnitude in the open interval between its two neighbours, over
      all channels (stereo-linked: both channels get the same gain, so the
      image does not move).
    * **Look-ahead, 5 ms.** The gain glides down along a Hann curve over the
      5 ms before a peak and is fully down when the peak arrives. 5 ms keeps
      the glide's sidebands within about +-400 Hz of each component, under the
      transient that caused it, and is still inside backward masking; a
      shorter look-ahead distorts low notes, a longer one is heard as a dip
      before the hit.
    * **Release.** 30 ms hold, then 80 dB/s. A second, slow path (12 dB/s)
      follows the 200 ms mean of the reduction: on dense material it takes
      over and the gain stays nearly still (no pumping on beds, no modulation
      of low notes); after a lone transient it stays out of the way.
    * **Transparent.** If the true peak is already at or under the ceiling the
      input array itself is returned. Where no reduction is needed the gain is
      exactly 1.0.
    * **Guarantee.** The output's true peak, re-measured after limiting at
      16x with ideal interpolation, is at or under the ceiling: the limiter
      aims 0.1 dB under it and the result is checked and trimmed if it is
      over (``trim_db``). A 16x grid can sit under the continuous-time crest
      by at most 0.01 dB at fs/4 and 0.04 dB at fs/2; that 0.04 dB is the
      whole of what is not covered.
    * **Latency.** None: the output is aligned with the input, same length.

    ``info``: ``gain_reduction_db`` (largest reduction, >= 0),
    ``true_peak_dbtp`` (of the output), ``trim_db``.
    """
    x = _as_2d(audio)
    if x.shape[0] == 0:
        return audio, {"gain_reduction_db": 0.0, "true_peak_dbtp": float("-inf"), "trim_db": 0.0}
    on, between = _peak_envelopes_exact(x, LIMITER_OS)
    y, gr = _limit_from_env(x, on, between, 1.0, ceiling_dbtp, sr, settings)
    y2, tp, trim = _enforce_ceiling(y, ceiling_dbtp)
    if y2 is x:
        return audio, {"gain_reduction_db": 0.0, "true_peak_dbtp": tp, "trim_db": 0.0}
    y = y2
    y = y.reshape(np.shape(audio)).astype(np.asarray(audio).dtype if np.asarray(audio).dtype.kind == "f" else np.float64)
    return y, {"gain_reduction_db": gr, "true_peak_dbtp": tp, "trim_db": trim}


# -- compressor (programme material only) ---------------------------------------


@dataclass(frozen=True)
class CompressorSettings:
    """The wideband compressor ahead of the limiter, for programme material.

    ``threshold_db`` is relative to the preset's true-peak ceiling. The
    detector is the limiter's (8x true-peak envelope, stereo-linked) and so is
    the gain computer (:func:`_reduction_db`), with slower times: the gain is
    fully down when a hit arrives (look-ahead), stays there for the attack
    (hold), and comes back at ``release_db_s``; where reduction is needed
    again and again the slow path takes over and the gain rests.

    The defaults are the measured compromise (``scripts/eval_master.py``):
    9 dB and an 80 dB/s release. 12 dB brings a few more sparse cues to a
    loud preset and costs up to 4.6 dB of an onset's crest against its own
    400 ms; a 30 dB/s release keeps more of that crest and leaves the same
    cues about 0.5 LU further under.
    """

    threshold_db: float = -3.0
    ratio: float = 3.0
    knee_db: float = 6.0
    max_db: float = 9.0  # most reduction it may apply
    lookahead_ms: float = 20.0
    hold_ms: float = 40.0
    release_db_s: float = 80.0
    slow_window_ms: float = 400.0
    slow_ratio: float = 1.5
    slow_release_db_s: float = 6.0

    def envelope(self) -> LimiterSettings:
        return LimiterSettings(self.lookahead_ms, self.hold_ms, self.release_db_s, self.slow_window_ms,
                               self.slow_ratio, self.slow_release_db_s, 0.0)


DEFAULT_COMPRESSOR = CompressorSettings()


def _comp_curve(over_db: np.ndarray | float, c: CompressorSettings) -> np.ndarray:
    """Static curve: reduction (dB >= 0) for a level ``over_db`` above the threshold (soft knee)."""
    o = np.asarray(over_db, dtype=np.float64)
    slope = 1.0 - 1.0 / c.ratio
    k = max(c.knee_db, 1e-9)
    red = np.where(o >= 0.5 * k, slope * o, slope * np.maximum(o + 0.5 * k, 0.0) ** 2 / (2.0 * k))
    return np.minimum(red, c.max_db)


def _compress_db(on: np.ndarray, between: np.ndarray, gain: float, ceiling_dbtp: float, sr: float,
                 c: CompressorSettings) -> np.ndarray | None:
    """The compressor's reduction (dB >= 0) per sample for ``x * gain``; ``None`` when it has nothing to do."""
    p = np.maximum(on, between)
    p[1:] = np.maximum(p[1:], between[:-1])
    level = 20.0 * np.log10(np.maximum(p * gain, 1e-12))
    need = _comp_curve(level - (ceiling_dbtp + c.threshold_db), c)
    if not need.size or float(need.max()) <= 0.0:
        return None
    return _reduction_db(need, sr, c.envelope())


def _chain(
    x: np.ndarray,
    on: np.ndarray,
    between: np.ndarray,
    gain: float,
    ceiling_dbtp: float,
    sr: float,
    settings: LimiterSettings,
    comp: CompressorSettings | None,
) -> tuple[np.ndarray, float, float]:
    """Gain, compressor (if any), limiter. Returns (audio, limiter reduction, compressor reduction), dB."""
    red = _compress_db(on, between, gain, ceiling_dbtp, sr, comp) if comp is not None else None
    if red is None:
        y, gr = _limit_from_env(x, on, between, gain, ceiling_dbtp, sr, settings)
        return y, gr, 0.0
    g = gain * 10.0 ** (-red / 20.0)
    # The compressor's gain moves over tens of milliseconds, so the peak
    # envelope of the compressed signal is the envelope times that gain.
    on_c, between_c = on * g, between * g
    tp = float(max(on_c.max(), between_c.max()))
    if tp <= 10.0 ** (ceiling_dbtp / 20.0):
        return x * g[:, None], 0.0, float(red.max())
    target = 10.0 ** ((ceiling_dbtp - settings.margin_db) / 20.0)
    lim = _reduction_db(_need_db(on_c, between_c, target), sr, settings)
    return x * (g * 10.0 ** (-lim / 20.0))[:, None], float(lim.max()), float(red.max())


def _reduction_curve(
    on: np.ndarray,
    between: np.ndarray,
    gain: float,
    ceiling_dbtp: float,
    sr: float,
    settings: LimiterSettings,
    comp: CompressorSettings | None,
) -> np.ndarray:
    """What :func:`_chain` takes off at ``gain``, per sample: compressor plus limiter, dB >= 0."""
    red = _compress_db(on, between, gain, ceiling_dbtp, sr, comp) if comp is not None else None
    if red is None:
        red = np.zeros(len(on))
    g = gain * 10.0 ** (-red / 20.0)
    on_c, between_c = on * g, between * g
    if not len(on) or float(max(on_c.max(), between_c.max())) <= 10.0 ** (ceiling_dbtp / 20.0):
        return red
    target = 10.0 ** ((ceiling_dbtp - settings.margin_db) / 20.0)
    return red + _reduction_db(_need_db(on_c, between_c, target), sr, settings)


def _shape_db(red_db: np.ndarray, w: np.ndarray) -> float:
    """How much a gain reduction reshapes a clip: its spread (dB RMS) over the clip's energy.

    ``w`` is the clip's energy per sample, summing to 1. A reduction that is
    the same wherever the sound is, is a change of level and reshapes
    nothing (0 dB); one that takes the hits down and leaves the rest is a
    change of shape, and this is how much.
    """
    mu = float(np.dot(w, red_db))
    return float(np.sqrt(max(float(np.dot(w, (red_db - mu) ** 2)), 0.0)))


def _level_spread_db(x: np.ndarray, sr: float) -> float:
    """How much a clip's level moves while it sounds: the spread (dB) of its 100 ms levels.

    Over the blocks within :data:`STEADY_RANGE_DB` of its loud end (the 95th
    percentile), so the silence around a sound does not count. A texture bed
    sits within about 1 dB; a roll, a walk or a run of hits moves by 2.5 dB
    and more.
    """
    x = _as_2d(x)
    k = max(1, int(round(0.1 * sr)))
    n = x.shape[0] // k
    if n < 3:
        return float("inf")
    e = (x[: n * k] ** 2).mean(axis=1).reshape(n, k).mean(axis=1)
    db = 10.0 * np.log10(e + 1e-20)
    live = db[db > np.percentile(db, 95) - STEADY_RANGE_DB]
    return float(live.std()) if len(live) >= 3 else float("inf")


# -- loudness targeting ------------------------------------------------------

# Most gain reduction the limiter may apply to any clip of a set (master_set).
SET_MAX_GR_DB = 2.0
# Extra gain on the last pass of the targeting loop; taken back by a plain trim.
_LAST_PASS_OVER_DB = 1.5
# "On target": the matched loudness within this of the preset's target.
ON_TARGET_LU = 0.2
# A one-shot is at its peak rule when its true peak is within this of the ceiling.
PEAK_RULE_DB = 0.3
# The programme chain does not lift a clip's background above this (dBFS RMS) ...
FLOOR_MAX_DBFS = -53.0
# ... where "background" is a level at least this far under the programme's loudness ...
FLOOR_BELOW_LU = 20.0
# ... at which the clip rests: this many 100 ms blocks in a row within this many dB of each other.
FLOOR_MIN_BLOCKS = 6
FLOOR_WINDOW_DB = 3.0
# Most the dynamics may reshape a clip (:func:`_shape_db`, dB RMS of their
# reduction over the clip's energy), and the bisection steps that find the
# gain where they reach it; programme whose level is steady while it sounds
# (:func:`_level_spread_db` at most STEADY_MAX_DB, over the 100 ms blocks
# within STEADY_RANGE_DB of its loud end) gets the larger allowance.
SHAPE_MAX_DB = 0.4
STEADY_SHAPE_MAX_DB = 0.6
STEADY_MAX_DB = 1.5
STEADY_RANGE_DB = 20.0
SHAPE_STEPS = 12
# Corner of the DC blocker at the head of the mastering chain (first order).
DC_BLOCK_HZ = 2.5
# Smoothing of the offset correction on a programme (:func:`_unbias`), ms.
UNBIAS_SMOOTH_MS = 50.0
# Corner of :func:`subsonic` (a tool, not part of the chain).
SUBSONIC_HZ = 10.0


def dc_block(audio: np.ndarray, sr: float = SAMPLE_RATE, fc: float = DC_BLOCK_HZ) -> np.ndarray:
    """First-order high-pass at ``fc`` Hz, always the head of a preset's chain; same shape, float64.

    The analogue response ``s / (s + 1)``, applied in the frequency domain on
    a zero-padded copy: causal (nothing is added before a sound starts), no
    warping. At 2.5 Hz it is a DC blocker and nothing else: -0.07 dB and 7
    degrees at 20 Hz, -0.004 dB and 1.8 degrees at 80 Hz.
    """
    x = np.asarray(audio, dtype=np.float64)
    n = x.shape[0]
    if n == 0 or fc <= 0.0:
        return x
    size = _fast_len(n + int(sr))
    s = 1j * np.fft.rfftfreq(size, 1.0 / sr) / fc
    h = s / (s + 1.0)
    spec = np.fft.rfft(x, size, axis=0)
    return np.fft.irfft(spec * (h if x.ndim == 1 else h[:, None]), size, axis=0)[:n]


def _unbias(y: np.ndarray, dry: np.ndarray, sr: float, programme: bool = False) -> np.ndarray:
    """Take out the DC the dynamics put in. ``dry`` is the signal with its gain, ahead of the dynamics.

    Turning down a waveform whose peaks lean to one side shifts its mean (a
    glitch cue limited by 6 dB: 3e-3 of full scale; a heartbeat through the
    compressor and the limiter: up to 1.9e-3). ``dry`` has been through the
    DC blocker already and is left as it is; only the difference ``y - dry``,
    what the dynamics took off, is corrected.

    On a one-shot (limiter only) the difference goes through the DC blocker,
    2.5 Hz: it is a few milliseconds around each peak, and what comes back
    is a slow correction that moves no peak (the two glitch cues: mean 1e-3
    and 3e-3 before, under 1e-8 after, no trim at the ceiling).

    On programme a filter is the wrong tool. The dynamics work on dense
    material, the difference is the whole signal times a slow gain, and
    filtering it at 2.5 Hz moves the peaks (a cue in a tiled room with a
    swell under 1 Hz: 5.5 dB over the ceiling, which the trim then takes off
    the loudness; 1.9 dB still at 0.5 Hz); at 0.1 Hz the peaks stay but the
    filter rings for seconds, and its tail sits in the gaps and after the end
    of a cue at -75 to -86 dBFS, where the cue was silent. So the offset is
    taken out where it was put in: from each channel the smoothed size of
    the difference (``UNBIAS_SMOOTH_MS``, twice) is subtracted, scaled so
    that the difference sums to zero. Where the dynamics did nothing, nothing
    is changed; elsewhere the correction is the difference's own mean, a
    part in a hundred or less of what was taken off.
    """
    d = y - dry
    if not programme:
        return dry + dc_block(d, sr)
    k = max(1, int(round(UNBIAS_SMOOTH_MS * 1e-3 * sr)))
    s = np.abs(d).mean(axis=1) if d.ndim > 1 else np.abs(d)
    for _ in range(2):
        # Trailing window: nothing is put ahead of where the dynamics start.
        c = np.concatenate(([0.0], np.cumsum(np.pad(s, (k - 1, 0)))))
        s = np.maximum((c[k:] - c[:-k]) / k, 0.0)
    total = float(s.sum())
    if total <= 0.0:
        return y
    a = d.sum(axis=0) / total
    return y - (s[:, None] * a if d.ndim > 1 else s * a)


def subsonic(audio: np.ndarray, sr: float = SAMPLE_RATE, fc: float = SUBSONIC_HZ) -> np.ndarray:
    """Second-order Butterworth high-pass at ``fc`` Hz; same shape, float64.

    The analogue response, applied in the frequency domain on a zero-padded
    copy: it is causal (nothing is added before a sound starts) and the corner
    is so far under the Nyquist frequency that no warping is involved. The
    mean of the result is zero when the sound has ended before the file does.
    """
    x = np.asarray(audio, dtype=np.float64)
    n = x.shape[0]
    if n == 0 or fc <= 0.0:
        return x
    size = _fast_len(n + int(sr))  # a second of room for the filter to ring out instead of wrapping
    s = 1j * np.fft.rfftfreq(size, 1.0 / sr) / fc
    h = s * s / (s * s + np.sqrt(2.0) * s + 1.0)
    spec = np.fft.rfft(x, size, axis=0)
    return np.fft.irfft(spec * (h if x.ndim == 1 else h[:, None]), size, axis=0)[:n]


def subsonic_share(audio: np.ndarray, sr: float = SAMPLE_RATE, fc: float = SUBSONIC_HZ) -> float:
    """Fraction of the energy of ``audio`` that lies under ``fc`` Hz."""
    x = _as_2d(np.asarray(audio, dtype=np.float64))
    if x.shape[0] < 2:
        return 0.0
    power = (np.abs(np.fft.rfft(x, axis=0)) ** 2).sum(axis=1)
    total = float(power.sum())
    if total <= 0.0:
        return 0.0
    return float(power[np.fft.rfftfreq(x.shape[0], 1.0 / sr) < fc].sum()) / total


def _measure_with(x: np.ndarray, sr: float, tp_lin: float) -> dict[str, float]:
    """:func:`measure` with a true peak that is already known."""
    out = _loudness_only(x, sr)
    out["true_peak_dbtp"] = _db(tp_lin)
    out["sample_peak_dbfs"] = _db(float(np.abs(x).max()) if x.size else 0.0)
    out["duration_s"] = x.shape[0] / float(sr)
    return out


def _mode(m: dict[str, float]) -> str:
    if not np.isfinite(m["momentary_max_lufs"]):
        return "silent"
    return "integrated" if m["active_s"] >= SHORT_ACTIVE_S and np.isfinite(m["integrated_lufs"]) else "momentary"


def _programme(m: dict[str, float], mode: str) -> float:
    return m["integrated_lufs"] if mode == "integrated" else m["momentary_max_lufs"]


def _round(d: dict[str, Any]) -> dict[str, Any]:
    return {k: (round(float(v), 3) if isinstance(v, (float, np.floating)) and np.isfinite(v) else v) for k, v in d.items()}


def _bypass_report(p: Preset, m: dict[str, float], mode: str) -> dict[str, Any]:
    return {
        "preset": p.name,
        "target_lufs": p.target_lufs,
        "ceiling_dbtp": p.ceiling_dbtp if p.target_lufs is not None else None,
        "mode": mode,
        "input": _round(m),
        "output": _round(m),
        "lufs": m["integrated_lufs"],
        "momentary_max_lufs": m["momentary_max_lufs"],
        "true_peak_dbtp": m["true_peak_dbtp"],
        "gain_db": 0.0,
        "compression_db": 0.0,
        "gain_reduction_db": 0.0,
        "trim_db": 0.0,
        "error_lu": None,
        "reached": None,
        "on_target": None,
        "limited_by": None,
        "passes": 0,
        "background_dbfs": None,
    }


def _next_step(err: float, gr: float, gain_db: float, prev: tuple[float, float] | None) -> float:
    """Change of gain (dB) for the next pass of the targeting loop.

    Under the limiter a dB of gain buys less than a dB of loudness. With one
    pass behind us the slope is a guess (1 with the limiter idle, 0.5 with it
    working, which usually steps past the target so that the last pass
    interpolates); with two it is measured (secant), kept within sane bounds.
    """
    slope = 1.0 if gr <= 0.0 else 0.5
    if prev is not None and abs(gain_db - prev[0]) > 1e-6:
        slope = min(1.0, max(0.15, (err - prev[1]) / (gain_db - prev[0])))
    return -err / slope


def _gain_cap(tp_in_db: float, p: Preset, max_gr_db: float, max_gain_db: float, s: LimiterSettings,
              comp: CompressorSettings | None = None) -> float:
    """Largest gain (dB) that keeps the limiter's reduction within ``max_gr_db``.

    With a compressor ahead of the limiter the peak that reaches the limiter
    is ``P - curve(P - threshold)``, which grows with ``P``: the largest ``P``
    that leaves the limiter ``max_gr_db`` to do is found by bisection. Past
    the compressor's own ``max_db`` every further dB goes to the limiter.
    """
    room = p.ceiling_dbtp - s.margin_db + max_gr_db  # where a peak may stand ahead of the limiter
    if comp is None:
        return min(max_gain_db, room - tp_in_db)
    thr = p.ceiling_dbtp + comp.threshold_db
    lo, hi = room, room + comp.max_db
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if mid - float(_comp_curve(mid - thr, comp)) > room:
            hi = mid
        else:
            lo = mid
    return min(max_gain_db, lo - tp_in_db)


def _shape_cap(
    on: np.ndarray,
    between: np.ndarray,
    w: np.ndarray,
    tp_in_db: float,
    hi_db: float,
    p: Preset,
    sr: float,
    s: LimiterSettings,
    comp: CompressorSettings | None,
    limit_db: float,
) -> float | None:
    """Largest gain (dB, at most ``hi_db``) at which the dynamics reshape the clip by at most ``limit_db``.

    :func:`_shape_db` of the chain's reduction at that gain; ``None`` when
    ``hi_db`` itself is within it. Found by bisection from the gain at which
    the dynamics do nothing at all.
    """
    start = p.ceiling_dbtp if comp is None else min(p.ceiling_dbtp, p.ceiling_dbtp + comp.threshold_db - 0.5 * comp.knee_db)
    lo = start - tp_in_db

    def shape(g_db: float) -> float:
        return _shape_db(_reduction_curve(on, between, 10.0 ** (g_db / 20.0), p.ceiling_dbtp, sr, s, comp), w)

    if hi_db <= lo or shape(hi_db) <= limit_db:
        return None
    hi = hi_db
    for _ in range(SHAPE_STEPS):
        mid = 0.5 * (lo + hi)
        if shape(mid) <= limit_db:
            lo = mid
        else:
            hi = mid
    return lo


def background_dbfs(audio: np.ndarray, sr: float = SAMPLE_RATE, programme_lufs: float | None = None) -> float | None:
    """Level (dBFS RMS, channels averaged) of the floor a clip rests on, or ``None``.

    A floor is a level the clip *stays* at: a bed before the first event and
    between two hits. A tail is not one, however quiet: it passes through
    every level on its way down and stays at none. So the 100 ms block levels
    are searched for stretches of :data:`FLOOR_MIN_BLOCKS` blocks in a row
    that lie within :data:`FLOOR_WINDOW_DB` of each other, above -100 dBFS
    and at least :data:`FLOOR_BELOW_LU` under ``programme_lufs`` (by default
    the clip's integrated loudness); the floor is the loudest block of the
    loudest such stretch. ``None`` when there is none: a dry cue, a cue in a
    room (unless its tail falls by less than 5 dB a second), a bed that is
    itself the programme.
    """
    x = _as_2d(np.asarray(audio, dtype=np.float64))
    w, k = int(0.1 * sr), FLOOR_MIN_BLOCKS
    n = x.shape[0] // w
    if n < k:
        return None
    if programme_lufs is None:
        programme_lufs = integrated_lufs(x, sr)
    if not np.isfinite(programme_lufs):
        return None
    mono = x[: n * w].mean(axis=1).reshape(n, w)
    level = 10.0 * np.log10(np.maximum((mono**2).mean(axis=1), 1e-30))
    runs = np.lib.stride_tricks.sliding_window_view(level, k)
    hi, lo = runs.max(axis=1), runs.min(axis=1)
    ok = (hi - lo <= FLOOR_WINDOW_DB) & (lo > -100.0) & (hi <= programme_lufs - FLOOR_BELOW_LU)
    return float(hi[ok].max()) if ok.any() else None


def _floor_cap(x: np.ndarray, m_in: dict[str, float], sr: float) -> float | None:
    """Largest gain (dB) that leaves the floor at or under :data:`FLOOR_MAX_DBFS`, or ``None``.

    Only for a clip that has a floor (:func:`background_dbfs`). Never
    negative: mastering does not turn a cue down for its floor, it only
    declines to lift it further.
    """
    bg = background_dbfs(x, sr, _programme(m_in, _mode(m_in)))
    return None if bg is None else max(0.0, FLOOR_MAX_DBFS - bg)


def master(
    audio: np.ndarray,
    preset: str | Preset | None,
    sr: float = SAMPLE_RATE,
    *,
    max_gr_db: float | None = None,
    max_gain_db: float = 24.0,
    short_offset_lu: float = 0.0,
    tolerance_lu: float = 0.1,
    max_passes: int = 3,
    settings: LimiterSettings = DEFAULT_LIMITER,
    compressor: CompressorSettings | None = DEFAULT_COMPRESSOR,
    floor_guard: bool = True,
    shape_max_db: float | None | str = "default",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Bring ``audio`` to a delivery preset. Returns ``(audio, report)``.

    The chain and what "on target" means for a one-shot and for programme
    material are in the module docstring; ``report["mode"]`` says which rule
    was used. Gain, dynamics, measure again and correct, at most
    ``max_passes`` times; when that ends under the target with gain still in
    hand, one more pass is run at the cap itself, so that ``limited_by`` is a
    measurement and never a guess. A result over the target is turned down by
    a plain gain, exactly.

    ``preset`` ``None`` / ``"none"`` returns the input array itself.
    ``max_gr_db`` overrides the limiter's allowance; ``compressor=None``
    takes the compressor out of the programme chain; ``floor_guard=False``
    lets the gain lift the background past :data:`FLOOR_MAX_DBFS`;
    ``shape_max_db`` is the reshaping the dynamics are allowed (``"default"``:
    :data:`SHAPE_MAX_DB`, or :data:`STEADY_SHAPE_MAX_DB` for programme whose
    level is steady; a number: that, for both; ``None``: only their reduction
    allowances count).

    The report: ``preset``, ``target_lufs``, ``ceiling_dbtp``, ``mode``
    (``integrated`` | ``momentary`` | ``silent`` | ``none``), ``lufs`` /
    ``momentary_max_lufs`` / ``true_peak_dbtp`` of the result, ``gain_db``
    (static gain ahead of the dynamics), ``compression_db`` and
    ``gain_reduction_db`` (largest reduction of the compressor and of the
    limiter), ``trim_db``, ``error_lu`` (reached minus target, in the matched
    measure: always the loudness, also when the peak rule was met),
    ``reached`` (``"loudness"``: within 0.2 LU of the target; ``"peak"``: a
    one-shot under the target with its true peak at the ceiling and the
    limiting allowance used; ``None``), ``on_target`` (``reached`` is not
    ``None``), ``limited_by`` (what stopped a clip short of the loudness
    target: ``None``, ``"ceiling"`` for a one-shot, ``"dynamics_budget"`` or
    ``"noise_floor"`` for programme, ``"max_gain"``; ``"passes"`` only if the
    final ceiling trim itself took a result off the target), ``passes``,
    ``shape_db`` (how much the dynamics reshaped the clip, :func:`_shape_db`),
    ``background_dbfs`` (of the result; ``None`` if the clip has none), and
    the full meter readings as ``input`` and ``output``.
    """
    p = _preset(preset)
    if p.target_lufs is None:
        return audio, {"preset": "none", "mode": "none"}
    arr = np.asarray(audio)
    x = dc_block(_as_2d(arr), sr)
    on, between = _peak_envelopes_exact(x, LIMITER_OS)
    m_in = _measure_with(x, sr, float(max(on.max(), between.max())) if x.shape[0] else 0.0)
    mode = _mode(m_in)
    if mode == "silent":
        return audio, _bypass_report(p, m_in, mode)
    programme = mode == "integrated"
    comp = compressor if programme else None
    if max_gr_db is not None:
        cap_gr = float(max_gr_db)
    else:
        cap_gr = p.programme_max_gr_db if programme else p.max_gr_db
    target = p.target_lufs + (0.0 if programme else short_offset_lu)
    dyn_name = "dynamics_budget" if programme else "ceiling"
    if shape_max_db == "default":
        steady = programme and _level_spread_db(x, sr) <= STEADY_MAX_DB
        shape_max_db = STEADY_SHAPE_MAX_DB if steady else SHAPE_MAX_DB
    caps = {"max_gain": float(max_gain_db)}
    if floor_guard:
        fc = _floor_cap(x, m_in, sr)
        if fc is not None:
            caps["noise_floor"] = fc
    energy = (x**2).sum(axis=1)
    w = energy / max(float(energy.sum()), 1e-300)

    shaped: list[bool] = []

    def dynamics_cap(c: CompressorSettings | None, hi_db: float) -> float:
        # The dynamics' budget: their reduction allowances, and the
        # reshaping they may do (the smaller of the two).
        g = _gain_cap(m_in["true_peak_dbtp"], p, cap_gr, max_gain_db, settings, c)
        if shape_max_db is not None:
            sc = _shape_cap(on, between, w, m_in["true_peak_dbtp"], min(g, hi_db), p, sr, settings, c, shape_max_db)
            if sc is not None:
                g = sc
            shaped.append(sc is not None)
        return g

    caps[dyn_name] = dynamics_cap(comp, min(caps.values()))
    # The compressor reshapes from 6 dB under the ceiling, the limiter only
    # at it: when the reshaping is what stops the chain, the limiter alone
    # may get further, and is tried (below).
    shape_bound = bool(shaped) and shaped[0] and caps[dyn_name] <= min(caps.values())
    cap_name = min(caps, key=lambda k: caps[k])
    cap = caps[cap_name]

    def run(g_db: float, c: CompressorSettings | None = comp) -> tuple[np.ndarray, float, float, float]:
        y, gr, cr = _chain(x, on, between, 10.0 ** (g_db / 20.0), p.ceiling_dbtp, sr, settings, c)
        if gr > 0.0 or cr > 0.0:
            y = _unbias(y, x * 10.0 ** (g_db / 20.0), sr, programme)
        if programme and (gr > 0.0 or cr > 0.0):
            # The correction can put a peak a little over the ceiling. The
            # trim for it is taken here, so that the loop steers on the
            # loudness the clip will really have.
            y, _, inner[(g_db, c is None)] = _enforce_ceiling(y, p.ceiling_dbtp)
        return y, gr, cr, _programme(_loudness_only(y, sr), mode) - target

    inner: dict[tuple[float, bool], float] = {}
    alone_used = comp is None

    gain_db = target - _programme(m_in, mode)
    prev: tuple[float, float] | None = None
    y, gr, cr, err, passes, at_cap = x, 0.0, 0.0, 0.0, 0, False
    for passes in range(1, max_passes + 1):
        at_cap = gain_db >= cap
        gain_db = min(gain_db, cap)
        y, gr, cr, err = run(gain_db)
        # Over the target is as good as on it: the trim below takes the
        # excess off exactly, where another pass through the dynamics may not
        # (their loudness is not monotonic in the gain when they work hard).
        if err >= -tolerance_lu or at_cap or passes == max_passes:
            break
        step = _next_step(err, gr + cr, gain_db, prev)
        prev = (gain_db, err)
        gain_db += step
        if passes == max_passes - 1 and gr + cr > 0.0:
            # The last pass cannot be corrected upwards, but it can be turned
            # down exactly, so it aims over; deep in the dynamics a dB of gain
            # buys a fraction of an LU, so the margin grows with the step.
            gain_db += max(_LAST_PASS_OVER_DB, abs(step))
    if err < -tolerance_lu and not at_cap:
        # Out of passes, under the target, gain still in hand: run the cap
        # itself. Either it gets there (and is trimmed down) or the cap is,
        # measurably, what stops this clip.
        kept = (y, gr, cr, err, gain_db)
        gain_db, at_cap, passes = cap, True, passes + 1
        y, gr, cr, err = run(gain_db)
        if err < kept[3]:
            y, gr, cr, err, gain_db = kept  # the earlier pass was the louder one
    if comp is not None and at_cap and err < -tolerance_lu and (cap_name != "dynamics_budget" or shape_bound):
        # Stopped by the floor or by the make-up cap, not by the dynamics: the
        # compressor has no gain to make room for and only takes the hits
        # down. Without it the same gain (or what the limiter alone allows)
        # is louder, unless the limiter then runs out first. Stopped by the
        # reshaping: the limiter alone reshapes nothing until the peaks reach
        # the ceiling, so it may be louder at the same spread.
        others = {k: v for k, v in caps.items() if k != dyn_name}
        if shape_bound:
            alone = dynamics_cap(None, min(others.values()))
            g2 = min(alone, *others.values())
        else:
            alone = dynamics_cap(None, cap)
            g2 = min(cap, alone)
        y2, gr2, cr2, err2 = run(g2, None)
        passes += 1
        if err2 > err:
            y, gr, cr, err, gain_db = y2, gr2, cr2, err2, g2
            alone_used = True
            if shape_bound:
                cap_name = dyn_name if alone <= min(others.values()) else min(others, key=lambda k: others[k])
            elif alone < cap:
                cap_name = "dynamics_budget"
    down = 0.0
    if err > 1e-3:
        # Over the target: a plain gain change, exact, and it only moves the
        # peaks further under the ceiling.
        down = -err
        y = y * 10.0 ** (down / 20.0)
    y, tp, trim = _enforce_ceiling(y, p.ceiling_dbtp)
    trim += down + inner.get((gain_db, alone_used), 0.0)
    out = y.reshape(arr.shape).astype(arr.dtype if arr.dtype.kind == "f" else np.float64)
    m_out = _measure_with(_as_2d(out), sr, 10.0 ** (tp / 20.0))
    err = _programme(m_out, mode) - target
    reached = limited_by = None
    if abs(err) <= ON_TARGET_LU:
        reached = "loudness"
    else:
        limited_by = cap_name if (at_cap and err < 0.0) else "passes"
        if limited_by == "ceiling" and tp >= p.ceiling_dbtp - PEAK_RULE_DB:
            reached = "peak"
    return out, {
        "preset": p.name,
        "target_lufs": p.target_lufs,
        "ceiling_dbtp": p.ceiling_dbtp,
        "mode": mode,
        "lufs": round(m_out["integrated_lufs"], 3) if np.isfinite(m_out["integrated_lufs"]) else m_out["integrated_lufs"],
        "momentary_max_lufs": round(m_out["momentary_max_lufs"], 3),
        "true_peak_dbtp": round(m_out["true_peak_dbtp"], 3),
        "gain_db": round(gain_db, 3),
        "compression_db": round(cr, 3),
        "gain_reduction_db": round(gr, 3),
        "trim_db": round(trim, 4),
        "error_lu": round(err, 3),
        "reached": reached,
        "on_target": reached is not None,
        "limited_by": limited_by,
        "passes": passes,
        "shape_db": round(_shape_db(_reduction_curve(on, between, 10.0 ** (gain_db / 20.0), p.ceiling_dbtp, sr, settings,
                                                     None if alone_used else comp), w), 3),
        "background_dbfs": (lambda b: None if b is None else round(b, 2))(background_dbfs(out, sr, _programme(m_out, mode))),
        "input": _round(m_in),
        "output": _round(m_out),
    }


def master_set(
    clips: Sequence[np.ndarray],
    preset: str | Preset | None,
    sr: float = SAMPLE_RATE,
    *,
    anchor: str = "loudest",
    max_gr_db: float | None = None,
    max_gain_db: float = 24.0,
    short_offset_lu: float = 0.0,
    tolerance_lu: float = 0.1,
    max_passes: int = 3,
    settings: LimiterSettings = DEFAULT_LIMITER,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Master a set of clips with **one common gain**.

    For a variation pack or a game sound set: the levels of the clips relative
    to each other are part of the design and must survive. Every clip gets the
    same static gain and the same limiter (no compressor: it would move each
    clip by a different amount); the gain is chosen so that the ``anchor``
    reaches the preset's target:

    * ``"loudest"`` (default): the loudest clip is at the target and no clip
      is above it. Right for a sound set with quiet and loud members.
    * ``"median"``: the median clip is at the target. Right for a pack of
      takes that are meant to be equally loud.

    Each clip's loudness is read by the same policy as :func:`master`
    (integrated, or maximum momentary for a short sound). The gain is capped
    so that the limiter takes no more than ``max_gr_db`` off the highest peak
    in the set. For a set that cap is :data:`SET_MAX_GR_DB` (2 dB) unless
    given: what the limiter takes off one clip and not off another is a
    change in their balance, so a set is limited far less than a single cue
    and stops at the ceiling sooner instead. As in :func:`master`, the last
    pass aims over and the whole set is then turned down by one exact gain,
    and a loop that ends under the target is re-run at the cap, so the anchor
    is on the target or ``limited_by`` names what stopped it.

    Returns ``(clips, report)``. ``report["gain_db"]`` is the common gain
    ahead of the limiter and ``report["trim_db"]`` the common gain after it,
    ``report["reached"]`` / ``["on_target"]`` / ``["limited_by"]`` are those
    of :func:`master` for the anchor (``"peak"``: the set's highest peak is at
    the ceiling with the set's limiting allowance used), ``report["clips"]``
    holds one report per clip, and ``report["level_drift_lu"]`` is the largest
    change in any clip's loudness relative to the common gain: what the
    limiter did to the balance.
    """
    p = _preset(preset)
    if anchor not in ("loudest", "median"):
        raise ValueError("anchor must be 'loudest' or 'median'")
    clips = list(clips)
    if p.target_lufs is None:
        return clips, {"preset": "none", "mode": "none", "clips": [{"preset": "none", "mode": "none"} for _ in clips]}
    arrs = [np.asarray(c) for c in clips]
    xs = [dc_block(_as_2d(a), sr) for a in arrs]
    all_envs = [_peak_envelopes_exact(x, LIMITER_OS) for x in xs]
    m_in = [
        _measure_with(x, sr, float(max(e[0].max(), e[1].max())) if x.shape[0] else 0.0)
        for x, e in zip(xs, all_envs)
    ]
    modes = [_mode(m) for m in m_in]
    live = [i for i, md in enumerate(modes) if md != "silent"]
    if not live:
        return clips, {
            "preset": p.name, "target_lufs": p.target_lufs, "ceiling_dbtp": p.ceiling_dbtp, "anchor": anchor,
            "gain_db": 0.0, "trim_db": 0.0, "error_lu": None, "reached": None, "on_target": None,
            "limited_by": None, "level_drift_lu": 0.0, "passes": 0,
            "clips": [_bypass_report(p, m, md) for m, md in zip(m_in, modes)],
        }
    envs = {i: all_envs[i] for i in live}
    cap_gr = min(p.max_gr_db, SET_MAX_GR_DB) if max_gr_db is None else float(max_gr_db)
    caps = {
        "max_gain": float(max_gain_db),
        "ceiling": _gain_cap(max(m_in[i]["true_peak_dbtp"] for i in live), p, cap_gr, max_gain_db, settings),
    }
    cap_name = min(caps, key=lambda k: caps[k])
    cap = caps[cap_name]
    offs = {i: (short_offset_lu if modes[i] == "momentary" else 0.0) for i in live}
    pick = np.max if anchor == "loudest" else np.median

    def level(ms: dict[int, dict[str, float]]) -> float:
        # Each clip's distance above the target it would have alone.
        return float(pick([_programme(ms[i], modes[i]) - offs[i] for i in live]))

    def run(g_db: float) -> tuple[dict[int, np.ndarray], dict[int, float], float]:
        g = 10.0 ** (g_db / 20.0)
        ys, grs = {}, {}
        for i in live:
            ys[i], grs[i] = _limit_from_env(xs[i], *envs[i], g, p.ceiling_dbtp, sr, settings)
            if grs[i] > 0.0:
                ys[i] = _unbias(ys[i], xs[i] * g, sr, modes[i] != "momentary")
        return ys, grs, level({i: _loudness_only(ys[i], sr) for i in live}) - p.target_lufs

    gain_db = p.target_lufs - level({i: m_in[i] for i in live})
    prev: tuple[float, float] | None = None
    ys: dict[int, np.ndarray] = {}
    grs: dict[int, float] = {}
    err, passes, at_cap = 0.0, 0, False
    for passes in range(1, max_passes + 1):
        at_cap = gain_db >= cap
        gain_db = min(gain_db, cap)
        ys, grs, err = run(gain_db)
        if err >= -tolerance_lu or at_cap or passes == max_passes:
            break
        worst = max(grs.values())
        step = _next_step(err, worst, gain_db, prev)
        prev = (gain_db, err)
        gain_db += step
        if passes == max_passes - 1 and worst > 0.0:
            gain_db += max(_LAST_PASS_OVER_DB, abs(step))
    if err < -tolerance_lu and not at_cap:
        kept = (ys, grs, err, gain_db)
        gain_db, at_cap, passes = cap, True, passes + 1
        ys, grs, err = run(gain_db)
        if err < kept[2]:
            ys, grs, err, gain_db = kept
    # Over the target: the same plain gain on every clip, which moves the
    # anchor by exactly that much and leaves the balance alone.
    down = -err if err > 1e-3 else 0.0
    k_down = 10.0 ** (down / 20.0)

    out: list[np.ndarray] = []
    reports: list[dict[str, Any]] = []
    drift = 0.0
    tp_max = float("-inf")
    for i, arr in enumerate(arrs):
        if i not in ys:
            out.append(clips[i])
            reports.append(_bypass_report(p, m_in[i], modes[i]))
            continue
        y, tp, trim = _enforce_ceiling(ys[i] * k_down if down else ys[i], p.ceiling_dbtp)
        tp_max = max(tp_max, tp)
        o = y.reshape(arr.shape).astype(arr.dtype if arr.dtype.kind == "f" else np.float64)
        m_out = _measure_with(_as_2d(o), sr, 10.0 ** (tp / 20.0))
        target = p.target_lufs + offs[i]
        moved = _programme(m_out, modes[i]) - _programme(m_in[i], modes[i]) - gain_db - down
        drift = max(drift, abs(moved))
        err_i = _programme(m_out, modes[i]) - target
        out.append(o)
        reports.append({
            "preset": p.name,
            "target_lufs": p.target_lufs,
            "ceiling_dbtp": p.ceiling_dbtp,
            "mode": modes[i],
            "lufs": round(m_out["integrated_lufs"], 3) if np.isfinite(m_out["integrated_lufs"]) else m_out["integrated_lufs"],
            "momentary_max_lufs": round(m_out["momentary_max_lufs"], 3),
            "true_peak_dbtp": round(m_out["true_peak_dbtp"], 3),
            "gain_db": round(gain_db, 3),
            "gain_reduction_db": round(grs[i], 3),
            "trim_db": round(trim + down, 4),
            "error_lu": round(err_i, 3),
            "level_drift_lu": round(moved, 3),
            "input": _round(m_in[i]),
            "output": _round(m_out),
        })
    anchor_err = level({i: {"integrated_lufs": reports[i]["output"]["integrated_lufs"],
                            "momentary_max_lufs": reports[i]["output"]["momentary_max_lufs"]} for i in live}) - p.target_lufs
    reached = limited_by = None
    if abs(anchor_err) <= ON_TARGET_LU:
        reached = "loudness"
    else:
        limited_by = cap_name if (at_cap and anchor_err < 0.0) else "passes"
        if limited_by == "ceiling" and tp_max >= p.ceiling_dbtp - PEAK_RULE_DB:
            reached = "peak"
    return out, {
        "preset": p.name,
        "target_lufs": p.target_lufs,
        "ceiling_dbtp": p.ceiling_dbtp,
        "anchor": anchor,
        "gain_db": round(gain_db, 3),
        "trim_db": round(down, 4),
        "error_lu": round(anchor_err, 3),
        "reached": reached,
        "on_target": reached is not None,
        "limited_by": limited_by,
        "level_drift_lu": round(drift, 3),
        "passes": passes,
        "clips": reports,
    }


# -- dither ------------------------------------------------------------------

DITHERS = ("none", "tpdf", "shaped")


def _dither_name(dither: str | bool | None) -> str:
    if dither is None or dither is False:
        return "none"
    if dither is True:
        return "tpdf"
    if dither not in DITHERS:
        raise ValueError(f"dither must be one of {', '.join(DITHERS)}")
    return str(dither)


def default_dither(preset: str | Preset | None) -> str:
    """The dither a 16-bit file gets when written with this preset.

    * No preset: none. The render as it is, exact silence stays exact, the
      file is bit-identical to what ORB has always written.
    * ``game``: none. Game assets are mixed again by the engine and often
      re-encoded; dither belongs on the final output, not on every source.
    * The delivery presets (``streaming``, ``mobile``, ``ebu``, ``atsc``):
      TPDF. The file is the final product.
    """
    name = _preset(preset).name
    return "none" if name in ("none", "game") else "tpdf"


def quantize(audio: np.ndarray, bits: int = 16, dither: str | bool | None = None, seed: int = 0) -> np.ndarray:
    """Float audio -> integer PCM codes (int32 array, same shape), rounded to nearest.

    ``dither``:

    * ``"none"`` (default): plain rounding. Exact digital silence stays zero.
    * ``"tpdf"``: triangular dither of +-1 LSB (two uniform +-0.5 LSB values
      added) before rounding. The rounding error stops depending on the
      signal: no distortion on fades through the last bits, at the price of a
      constant noise of 0.5 LSB RMS (-96.3 dBFS at 16 bits).
    * ``"shaped"``: the same TPDF dither with first-order error feedback
      (1 - z^-1). Total noise is 3 dB higher (-93.3 dBFS at 16 bits) but it is
      moved up: about 8 dB less at 3 kHz, where the ear is most sensitive, and
      up to 6 dB more above 8 kHz. Slower (a per-sample loop).

    Deterministic for a given ``seed``. Full scale is ``2**(bits-1) - 1``.
    Dither is for 16-bit delivery; at 24 bits the rounding error is already
    at -144 dBFS and nothing needs it.
    """
    if bits not in (16, 24):
        raise ValueError("bits must be 16 or 24")
    name = _dither_name(dither)
    scale = float(2 ** (bits - 1) - 1)
    v = np.clip(np.asarray(audio, dtype=np.float64), -1.0, 1.0) * scale
    if name == "none":
        return np.rint(v).astype(np.int32)
    rng = np.random.default_rng(int(seed))
    d = rng.random(v.shape) - rng.random(v.shape)
    if name == "tpdf":
        return np.clip(np.rint(v + d), -scale, scale).astype(np.int32)
    # First-order error feedback, one channel at a time.
    flat = v.reshape(len(v), -1)
    dd = d.reshape(len(v), -1)
    out = np.empty(flat.shape, dtype=np.int32)
    for ch in range(flat.shape[1]):
        xs, ds = flat[:, ch].tolist(), dd[:, ch].tolist()
        q = [0] * len(xs)
        e = 0.0
        for i in range(len(xs)):
            w = xs[i] - e
            y = round(w + ds[i])
            if y > scale:
                y = scale
            elif y < -scale:
                y = -scale
            q[i] = y
            e = y - w
        out[:, ch] = q
    return out.reshape(v.shape)
