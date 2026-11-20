"""Model-free quality metrics for the role harness.

Every metric here is pure NumPy/SciPy: no torch, no transformers, no learned
weights. They are the numbers every future renderer change is measured against,
so they must be deterministic, cheap, and independent of the judges (AST /
CLAP / ESC-50) that live in ``scripts/eval_quality.py``.

The metrics:

* :func:`clank` — the "clanky" detector: how much of the energy sits in
  narrow, persistent spectral lines (a bell that rings, a whistle that does
  not stop). Tonal roles are expected to ring; a noisy role that rings is a
  bug.
* :func:`bandwidth` — where the energy lives: fraction above 6 kHz and 12 kHz,
  and the 95% roll-off frequency.
* :func:`loudness` — BS.1770-4 integrated LUFS (K-weighting + gating) and true
  peak in dBTP (4x oversampled).
* :func:`onset_ms` — how far the first audible sample is from the scheduled
  event time.
* :func:`dc_and_clicks` — DC offset and a count of sample-to-sample
  discontinuities (clicks / dropouts).
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter, resample_poly, stft

from ..score import EVENT_ROLES

# The event is always placed at this time (seconds) in :func:`render_role`,
# matching the throwaway research script this module replaces.
EVENT_T = 0.2

# Roles whose character *is* a stable pitched tone. Their ``clank`` numbers
# are reported but flagged ``tonal``: a bell is supposed to ring.
TONAL_ROLES = frozenset(
    {
        "bell",
        "ui_pop",
        "bird_chirp",
        "crickets",
        "owl",
        "phone_ring",
        "clock_alarm",
        "car_horn",
        "siren",
        "church_bell",
        "metal_clang",
        "sword_clash",
        "glass_break",
        "coin_drop",
        "frog",
    }
)


# -- role table ---------------------------------------------------------------


# role -> (event dur s, ESC-50 class or None, AudioSet labels, CLAP text).
# The 37 natural/foley roles carry the labels and texts from the research
# script; the 10 designed roles (whoosh .. noise_sweep) are filled in here.
_ROLE_TABLE: dict[str, tuple[float, str | None, list[str], str]] = {
    # -- designed roles (v0.1) ------------------------------------------------
    "whoosh": (0.80, None, ["Whoosh, swoosh, swish"], "a whoosh"),
    "impact": (0.70, None, ["Thump, thud"], "a heavy impact"),
    "ui_pop": (0.16, None, ["Pop", "Click"], "a soft pop"),
    "riser": (2.00, None, ["Rumble", "Synthesizer"], "a riser building up"),
    "swell": (1.50, None, ["Synthesizer", "Whoosh, swoosh, swish"], "a swelling sound"),
    "click": (0.10, None, ["Click", "Clickety-clack"], "a click"),
    "bell": (1.40, None, ["Bell", "Chime"], "a bell ringing"),
    "sub_drop": (1.00, None, ["Rumble", "Thump, thud"], "a deep sub bass drop"),
    "glitch": (0.20, None, ["Glitch", "Static"], "a digital glitch"),
    "noise_sweep": (1.50, None, ["White noise", "Whoosh, swoosh, swish"], "a noise sweep"),
    # -- foley roles (v0.2) ---------------------------------------------------
    "thunder": (6.0, "thunderstorm", ["Thunder", "Thunderstorm"], "thunder"),
    "door_slam": (1.0, None, ["Slam", "Door"], "a door slamming shut"),
    "knock": (1.2, "door_wood_knock", ["Knock"], "knocking on a door"),
    "footsteps": (4.0, "footsteps", ["Walk, footsteps"], "footsteps"),
    "water_drop": (0.8, "water_drops", ["Drip"], "water dripping"),
    "explosion": (3.0, None, ["Explosion"], "an explosion"),
    # -- everyday, nature and action roles (v0.3) -----------------------------
    "bird_chirp": (4.0, "chirping_birds", ["Bird vocalization, bird call, bird song", "Chirp, tweet"], "birds chirping"),
    "crickets": (4.0, "crickets", ["Cricket"], "crickets chirping"),
    "wave_crash": (4.0, "sea_waves", ["Waves, surf", "Ocean"], "ocean waves crashing"),
    "wind_gust": (4.0, "wind", ["Wind", "Howl"], "a gust of wind"),
    "splash": (1.5, "water_drops", ["Splash, splatter"], "a splash into water"),
    "frog": (3.0, "frog", ["Frog", "Croak"], "a frog croaking"),
    "owl": (3.0, None, ["Owl", "Hoot"], "an owl hooting"),
    "glass_break": (2.0, "glass_breaking", ["Shatter", "Glass"], "glass breaking"),
    "clock_tick": (4.0, "clock_tick", ["Tick-tock", "Tick"], "a clock ticking"),
    "phone_ring": (4.0, None, ["Telephone bell ringing", "Ringtone", "Telephone"], "a telephone ringing"),
    "keyboard_typing": (4.0, "keyboard_typing", ["Typing", "Computer keyboard", "Typewriter"], "typing on a keyboard"),
    "mouse_click": (0.6, "mouse_click", ["Clicking", "Click"], "a computer mouse click"),
    "camera_shutter": (1.0, None, ["Camera", "Single-lens reflex camera"], "a camera shutter"),
    "paper_rustle": (3.0, None, ["Crumpling, crinkling", "Rustle"], "paper rustling"),
    "cork_pop": (1.5, None, ["Burst, pop"], "a cork popping"),
    "coin_drop": (2.0, None, ["Coin (dropping)"], "coins dropping"),
    "metal_clang": (2.0, None, ["Clang"], "a metal clang"),
    "wood_creak": (2.0, "door_wood_creaks", ["Creak"], "a creaking wooden door"),
    "heartbeat": (4.0, None, ["Heart sounds, heartbeat"], "a heartbeat"),
    "applause": (4.0, "clapping", ["Applause", "Clapping"], "applause"),
    "pouring_water": (4.0, "pouring_water", ["Pour", "Liquid"], "water pouring"),
    "can_opening": (1.5, "can_opening", ["Hiss", "Pour"], "a soda can opening"),
    "clock_alarm": (4.0, "clock_alarm", ["Alarm clock"], "an alarm clock ringing"),
    "punch": (0.8, None, ["Slap, smack", "Whack, thwack"], "a punch"),
    "sword_clash": (1.2, None, ["Clang"], "swords clashing"),
    "gunshot": (1.5, None, ["Gunshot, gunfire"], "a gunshot"),
    "car_horn": (2.0, "car_horn", ["Vehicle horn, car horn, honking"], "a car horn honking"),
    "siren": (4.0, "siren", ["Siren", "Police car (siren)", "Ambulance (siren)"], "a siren"),
    "engine": (4.0, "engine", ["Engine", "Idling", "Accelerating, revving, vroom"], "a car engine"),
    "church_bell": (4.0, "church_bells", ["Church bell"], "church bells"),
    "fireworks": (4.0, "firework", ["Fireworks", "Firecracker"], "fireworks"),
}


def role_table() -> dict[str, tuple[float, str | None, list[str], str]]:
    """The role -> (event dur, ESC-50 class, AudioSet labels, CLAP text) table.

    Covers every role in :data:`orb.score.EVENT_ROLES` (47). The ESC-50 class
    is ``None`` where no ESC-50 category matches (all ten designed roles, and
    a few foley roles with no close category).
    """
    missing = [r for r in EVENT_ROLES if r not in _ROLE_TABLE]
    if missing:
        raise KeyError(f"role_table is missing roles: {missing}")
    return dict(_ROLE_TABLE)


def render_role(role: str, seed: int, sr: int = 48000) -> np.ndarray:
    """Render one event alone (no texture, no bed), mono float32 at ``sr``.

    The event is placed at :data:`EVENT_T` with the role's table duration and
    a 0.6 s tail, exactly like the research script this replaces.
    """
    from ..api import render_spec

    dur = _ROLE_TABLE[role][0]
    x = render_spec(
        {
            "duration": dur + 0.6,
            "texture": "none",
            "mood": "calm",
            "events": [{"role": role, "t": EVENT_T, "dur": dur, "gain_db": -3, "pan": 0, "seed": seed}],
        }
    ).mean(1)
    return x.astype("float32")


# -- clank --------------------------------------------------------------------


def _neighbourhood_bounds(n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Inclusive-exclusive bin bounds of each bin's +/-1/3-octave neighbourhood."""
    k = np.arange(n_bins)
    lo = np.floor(k * 2.0 ** (-1.0 / 6.0)).astype(int)
    hi = np.ceil(k * 2.0 ** (1.0 / 6.0)).astype(int) + 1
    return lo, np.minimum(hi, n_bins)


def clank(x: np.ndarray, sr: int, tonal: bool = False) -> dict[str, float | int | bool]:
    """The "clanky" detector: energy stuck in narrow, persistent spectral lines.

    STFT with a 46 ms Hann window and 75% overlap. For each frame after the
    first 50 ms, a spectral peak is a local maximum more than 25 dB above the
    median of its +/-1/3-octave neighbourhood. Peaks that persist (same bin
    +/-1) for more than 300 ms are "lines".

    Returns ``ringing_frac`` (energy in persistent lines / total energy),
    ``n_lines``, ``max_prominence_db``, and ``tonal`` (the flag passed in).
    """
    mono = x.mean(axis=1) if x.ndim > 1 else np.asarray(x, dtype=np.float64)
    if mono.size == 0:
        return {"ringing_frac": 0.0, "n_lines": 0, "max_prominence_db": 0.0, "tonal": bool(tonal)}

    nperseg = max(8, int(0.046 * sr))
    noverlap = int(0.75 * nperseg)
    f, t, Z = stft(mono, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap, boundary=None, padded=False)
    S = np.abs(Z)  # (n_bins, n_frames)
    n_bins, n_frames = S.shape
    hop_s = float(t[1] - t[0]) if n_frames > 1 else float(nperseg - noverlap) / sr

    lo, hi = _neighbourhood_bounds(n_bins)
    total_energy = float(np.sum(S**2))

    # Per-frame peak detection (skip the first 50 ms).
    start = int(np.searchsorted(t, 0.05))
    peaks_per_frame: list[list[int]] = []
    max_prom = 0.0
    for j in range(start, n_frames):
        col = S[:, j]
        # local maxima (strictly above both neighbours, above a tiny floor)
        is_max = np.zeros(n_bins, dtype=bool)
        is_max[1:-1] = (col[1:-1] > col[:-2]) & (col[1:-1] > col[2:])
        is_max &= col > 1e-12
        frame_peaks: list[int] = []
        for k in np.nonzero(is_max)[0]:
            med = float(np.median(col[lo[k] : hi[k]]))
            if med <= 0.0:
                continue
            prom = 20.0 * np.log10(float(col[k]) / med)
            if prom > 25.0:
                frame_peaks.append(int(k))
                max_prom = max(max_prom, prom)
        peaks_per_frame.append(frame_peaks)

    # Track peaks across frames: a line is a peak that persists (bin +/-1) for
    # more than 300 ms. Tracks are (start_frame, end_frame, bins, energy).
    min_frames = max(1, int(np.ceil(0.3 / hop_s)))
    active: list[dict] = []  # {"last_frame", "last_bin", "bins", "energy"}
    lines: list[dict] = []
    for j, frame_peaks in enumerate(peaks_per_frame):
        fj = j + start
        matched = [False] * len(frame_peaks)
        for tr in active:
            # nearest peak within +/-1 bin of the track's last bin
            best = None
            for i, k in enumerate(frame_peaks):
                if matched[i]:
                    continue
                if abs(k - tr["last_bin"]) <= 1:
                    if best is None or abs(k - tr["last_bin"]) < abs(frame_peaks[best] - tr["last_bin"]):
                        best = i
            if best is not None:
                matched[best] = True
                k = frame_peaks[best]
                tr["last_bin"] = k
                tr["last_frame"] = fj
                tr["bins"].append(k)
                tr["energy"] += float(S[k, fj] ** 2)
        # close tracks that did not extend this frame
        still = []
        for tr in active:
            if tr["last_frame"] == fj:
                still.append(tr)
            else:
                lines.append(tr)
        active = still
        # start new tracks for unmatched peaks
        for i, k in enumerate(frame_peaks):
            if not matched[i]:
                active.append({"last_frame": fj, "last_bin": k, "bins": [k], "energy": float(S[k, fj] ** 2)})
    lines.extend(active)

    # a track's duration in frames is len(bins); require it to exceed 300 ms
    persistent = [tr for tr in lines if len(tr["bins"]) >= min_frames]

    ringing_energy = float(sum(tr["energy"] for tr in persistent))
    ringing_frac = ringing_energy / total_energy if total_energy > 0.0 else 0.0

    return {
        "ringing_frac": float(ringing_frac),
        "n_lines": int(len(persistent)),
        "max_prominence_db": float(max_prom),
        "tonal": bool(tonal),
    }


# -- bandwidth ----------------------------------------------------------------


def bandwidth(x: np.ndarray, sr: int) -> dict[str, float]:
    """Where the energy lives: fraction above 6 kHz, above 12 kHz, 95% roll-off."""
    mono = x.mean(axis=1) if x.ndim > 1 else np.asarray(x, dtype=np.float64)
    if mono.size == 0:
        return {"above_6k": 0.0, "above_12k": 0.0, "rolloff_95": 0.0}
    spec = np.abs(np.fft.rfft(mono)) ** 2
    freqs = np.fft.rfftfreq(mono.size, 1.0 / sr)
    total = float(spec.sum())
    if total <= 0.0:
        return {"above_6k": 0.0, "above_12k": 0.0, "rolloff_95": 0.0}
    above_6k = float(spec[freqs > 6000.0].sum()) / total
    above_12k = float(spec[freqs > 12000.0].sum()) / total
    idx = int(np.searchsorted(np.cumsum(spec), 0.95 * total))
    rolloff = float(freqs[min(idx, len(freqs) - 1)])
    return {"above_6k": above_6k, "above_12k": above_12k, "rolloff_95": rolloff}


# -- loudness -----------------------------------------------------------------


def _k_weighting(x: np.ndarray, sr: int) -> np.ndarray:
    """BS.1770-4 K-weighting: a +4 dB high shelf at 1681.97 Hz, then an RLB
    high-pass at 38.14 Hz. Coefficients from the ITU-R BS.1770-4 spec."""
    # pre-filter: high shelf, +4 dB
    f0, G, Q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    K = np.tan(np.pi * f0 / sr)
    Vh = 10.0 ** (G / 20.0)
    Vb = Vh**0.4996667741545416
    a0 = 1.0 + K / Q + K * K
    b0 = (Vh + Vb * K / Q + K * K) / a0
    b1 = 2.0 * (K * K - Vh) / a0
    b2 = (Vh - Vb * K / Q + K * K) / a0
    a1 = 2.0 * (K * K - 1.0) / a0
    a2 = (1.0 - K / Q + K * K) / a0
    y = lfilter([b0, b1, b2], [1.0, a1, a2], x)
    # high-pass (RLB)
    f0, Q = 38.13547087602444, 0.5003270373238773
    K = np.tan(np.pi * f0 / sr)
    a0 = 1.0 + K / Q + K * K
    b0 = 1.0 / a0
    b1 = -2.0 / a0
    b2 = 1.0 / a0
    a1 = 2.0 * (K * K - 1.0) / a0
    a2 = (1.0 - K / Q + K * K) / a0
    return lfilter([b0, b1, b2], [1.0, a1, a2], y)


def _integrated_lufs(x: np.ndarray, sr: int) -> float:
    """BS.1770-4 integrated loudness of a mono signal, in LUFS."""
    kw = _k_weighting(x, sr)
    block = int(0.4 * sr)
    hop = int(0.1 * sr)
    n = kw.size
    if n < block:
        energies = np.array([float(np.mean(kw**2))])
    else:
        energies = np.array([float(np.mean(kw[i : i + block] ** 2)) for i in range(0, n - block + 1, hop)])

    # absolute gate: -70 LUFS
    abs_gate = 10.0 ** ((-70.0 + 0.691) / 10.0)
    gated = energies[energies > abs_gate]
    if gated.size == 0:
        return float("-inf")
    lufs = -0.691 + 10.0 * np.log10(float(np.mean(gated)))
    # relative gate: 10 LU below the gated loudness
    rel_gate = 10.0 ** ((lufs - 10.0 + 0.691) / 10.0)
    gated2 = energies[energies > rel_gate]
    if gated2.size == 0:
        gated2 = gated
    return float(-0.691 + 10.0 * np.log10(float(np.mean(gated2))))


def _true_peak_dbtp(x: np.ndarray, sr: int) -> float:
    """True peak in dBTP: 4x oversampled, then the max absolute sample."""
    up = resample_poly(x, 4, 1)
    peak = float(np.max(np.abs(up))) if up.size else 0.0
    return float(20.0 * np.log10(peak + 1e-12))


def loudness(x: np.ndarray, sr: int) -> dict[str, float]:
    """BS.1770-4 integrated LUFS and true peak (dBTP) of a mono or stereo signal."""
    mono = x.mean(axis=1) if x.ndim > 1 else np.asarray(x, dtype=np.float64)
    return {"lufs": _integrated_lufs(mono, sr), "true_peak_dbtp": _true_peak_dbtp(mono, sr)}


# -- onset --------------------------------------------------------------------


def onset_ms(x: np.ndarray, sr: int, t: float) -> float:
    """First sample above -60 dB re peak, minus ``t``, in milliseconds.

    Returns ``nan`` if the signal never rises above the threshold.
    """
    mono = x.mean(axis=1) if x.ndim > 1 else np.asarray(x, dtype=np.float64)
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    if peak < 1e-12:
        return float("nan")
    thresh = peak * 10.0 ** (-60.0 / 20.0)
    above = np.nonzero(np.abs(mono) > thresh)[0]
    if above.size == 0:
        return float("nan")
    return (float(above[0]) / sr - t) * 1000.0


# -- DC and clicks ------------------------------------------------------------


def dc_and_clicks(x: np.ndarray, sr: int) -> dict[str, float | int]:
    """DC offset and a count of discontinuities (clicks / dropouts).

    A discontinuity is a sample-to-sample jump more than 10x the local RMS of
    the derivative. The local RMS is taken over a 1 ms window with a small
    guard band around the sample, so a click's own edges do not inflate it.
    """
    mono = x.mean(axis=1) if x.ndim > 1 else np.asarray(x, dtype=np.float64)
    dc = float(np.mean(mono)) if mono.size else 0.0
    d = np.diff(mono)
    if d.size < 3:
        return {"dc": dc, "n_clicks": 0}
    w = max(1, int(0.001 * sr))
    g = 2  # guard band: exclude [n-g, n+g] so a click's edges do not count
    win = np.ones(2 * w + 1)
    win[w - g : w + g + 1] = 0.0
    sumsq = np.convolve(d**2, win, mode="same")
    cnt = np.convolve(np.ones_like(d), win, mode="same")
    local_var = sumsq / np.maximum(cnt, 1.0)
    local_rms = np.sqrt(local_var)
    n_clicks = int(np.sum(np.abs(d) > 10.0 * local_rms))
    return {"dc": dc, "n_clicks": n_clicks}


# -- one-shot metric bundle ---------------------------------------------------


def measure(x: np.ndarray, sr: int, role: str, t: float = EVENT_T) -> dict[str, float | int | bool]:
    """All model-free metrics for one rendered clip, in one dict."""
    out: dict[str, float | int | bool] = {}
    out.update(clank(x, sr, tonal=role in TONAL_ROLES))
    out.update(bandwidth(x, sr))
    out.update(loudness(x, sr))
    out["onset_ms"] = onset_ms(x, sr, t)
    out.update(dc_and_clicks(x, sr))
    return out
