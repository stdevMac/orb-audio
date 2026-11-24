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
        "vacuum_cleaner",
        "washing_machine",
        "shell_drop",
        "sword_draw",
        "doorbell",
        "phone_vibrate",
        "microwave_beep",
        "cutlery_clink",
        "cup_set_down",
        "cabinet_close",
        "bicycle_bell",
        "drill",
        "hammer_nail",
        "lawn_mower",
        "traffic_light_beep",
        "coins_jingle",
        "door_open_creak",
        "chair_scrape",
        "bed_creak",
        "whistle_blow",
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
    "fireworks": (4.0, "fireworks", ["Fireworks", "Firecracker"], "fireworks"),
    "toilet_flush": (4.0, "toilet_flush", ["Toilet flush", "Water"], "a toilet flushing"),
    "vacuum_cleaner": (4.0, "vacuum_cleaner", ["Vacuum cleaner", "Mechanical fan"], "a vacuum cleaner running"),
    "washing_machine": (4.0, "washing_machine", ["Mechanisms", "Hum"], "a washing machine running"),
    "brushing_teeth": (4.0, "brushing_teeth", ["Toothbrush", "Electric toothbrush"], "someone brushing their teeth"),
    # the game kit (v2): ESC-50 only where a class is close
    "hooves": (3.0, None, ["Clip-clop", "Horse"], "horse galloping"),
    "bow_shot": (1.0, None, ["Arrow", "Whip"], "a bow shooting an arrow"),
    "arrow_hit": (0.8, None, ["Arrow", "Thunk", "Wood"], "an arrow hitting a wooden target"),
    "gun_reload": (1.6, None, ["Mechanisms", "Clicking", "Ratchet, pawl"], "a firearm being reloaded, metal clicks and clacks"),
    "shell_drop": (1.5, None, ["Chink, clink", "Jingle, tinkle", "Clatter"], "brass bullet casings dropping on the floor"),
    "sword_draw": (1.5, None, ["Scrape", "Clang"], "a sword being drawn from its sheath"),
    "chest_open": (2.0, "door_wood_creaks", ["Creak", "Cupboard open or close"], "a wooden treasure chest creaking open"),
    "lever_pull": (2.0, None, ["Mechanisms", "Ratchet, pawl", "Clang"], "a heavy metal lever being pulled"),
    "body_fall": (1.2, None, ["Thump, thud"], "a body falling to the ground"),
    "landing": (0.8, "footsteps", ["Thump, thud", "Walk, footsteps"], "a jump landing thud"),
    "doorbell": (3.0, None, ["Doorbell", "Ding-dong"], "a doorbell ringing"),
    "scissors_cut": (1.5, None, ["Scissors"], "scissors cutting paper"),
    "tape_pull": (1.2, None, ["Tearing"], "packing tape being pulled off the roll"),
    "plastic_bag_rustle": (2.5, None, ["Crumpling, crinkling", "Rustle"], "a plastic bag rustling"),
    "phone_vibrate": (3.0, None, ["Vibration", "Buzz"], "a phone vibrating on a table"),
    "light_switch": (0.4, None, ["Clicking"], "a light switch flicked"),
    "book_close": (0.6, None, ["Thump, thud"], "a book being closed"),
    "dripping_tap": (4.0, "water_drops", ["Drip"], "a dripping tap"),
    "tap_running": (4.0, None, ["Water tap, faucet", "Sink (filling or washing)"], "a tap running into a sink"),
    "boiling_water": (5.0, None, ["Boiling"], "water boiling in a pot"),
    "rain_on_window": (5.0, "rain", ["Rain", "Raindrop", "Rain on surface"], "rain on a window"),
    "rain_on_umbrella": (5.0, "rain", ["Rain", "Raindrop", "Rain on surface"], "rain on an umbrella"),
    "bath_filling": (5.0, None, ["Bathtub (filling or washing)", "Water tap, faucet"], "a bath filling with water"),
    "shower": (5.0, None, ["Water tap, faucet", "Bathtub (filling or washing)", "Spray"], "a shower running"),
    "helicopter": (5.0, "helicopter", ["Helicopter"], "a helicopter"),
    "airplane": (5.0, "airplane", ["Fixed-wing aircraft, airplane", "Aircraft", "Jet engine", "Propeller, airscrew"],
                 "an airplane flying"),
    "train": (5.0, "train", ["Train", "Rail transport", "Railroad car, train wagon", "Train wheels squealing"],
              "a train passing"),
    "chainsaw": (4.0, "chainsaw", ["Chainsaw"], "a chainsaw"),
    "hand_saw": (4.0, "hand_saw", ["Sawing"], "a hand saw cutting wood"),
    "insects_buzz": (4.0, "insects", ["Insect", "Fly, housefly", "Bee, wasp, etc.", "Buzz"], "a buzzing fly"),
    "footsteps_gravel": (3.0, "footsteps", ["Walk, footsteps", "Crunch"], "footsteps on gravel"),
    "footsteps_snow": (3.0, "footsteps", ["Walk, footsteps", "Crunch"], "footsteps crunching in snow"),
    "footsteps_wood": (3.0, "footsteps", ["Walk, footsteps", "Wood"], "footsteps on a wooden floor"),
    "footsteps_leaves": (3.0, "footsteps", ["Walk, footsteps", "Rustle", "Crackle"], "footsteps on dry leaves"),
    "footsteps_metal": (3.0, "footsteps", ["Walk, footsteps", "Clang"], "footsteps on a metal grate"),
    "footsteps_water": (3.0, "footsteps", ["Walk, footsteps", "Splash, splatter"], "footsteps splashing through puddles"),
    "branch_snap": (1.0, None, ["Crack", "Wood", "Snap"], "a branch snapping"),
    "rock_fall": (3.0, None, ["Rumble", "Thump, thud", "Clatter"], "rocks falling"),
    "fire_crackle": (5.0, "crackling_fire", ["Crackle", "Fire"], "a crackling fire"),
    "frying_sizzle": (4.0, None, ["Frying (food)", "Sizzle"], "food sizzling in a frying pan"),
    "cutlery_clink": (3.0, None, ["Cutlery, silverware", "Chink, clink"], "cutlery clinking on a plate"),
    "chopping": (3.0, None, ["Chopping (food)"], "chopping vegetables on a cutting board"),
    "microwave_beep": (3.0, None, ["Microwave oven", "Beep, bleep"], "a microwave oven beeping"),
    "cup_set_down": (1.0, None, ["Dishes, pots, and pans", "Knock"], "a mug set down on a table"),
    "cabinet_close": (1.5, None, ["Cupboard open or close", "Door"], "a kitchen cupboard door closing"),
    "bottle_open_fizz": (3.0, None, ["Hiss", "Liquid"], "a fizzy drink bottle being opened"),
    "car_door": (1.2, None, ["Car", "Door", "Slam"], "a car door closing"),
    "car_pass": (4.0, "engine", ["Car passing by", "Vehicle"], "a car driving past"),
    "bicycle_bell": (1.2, None, ["Bicycle bell", "Bell"], "a bicycle bell ringing"),
    "drill": (2.5, None, ["Drill", "Power tool"], "a cordless power drill"),
    "hammer_nail": (2.5, None, ["Hammer", "Tools"], "hammering a nail into wood"),
    "lawn_mower": (4.0, "engine", ["Lawn mower", "Engine"], "a lawn mower running"),
    "traffic_light_beep": (3.0, None, ["Beep, bleep"], "a pedestrian crossing signal beeping"),
    "velcro_rip": (1.2, None, ["Tearing", "Zipper (clothing)"], "velcro being ripped open"),
    "paper_tear": (1.5, None, ["Tearing"], "a sheet of paper being torn"),
    "match_strike": (2.0, None, ["Fire", "Crackle", "Tearing"], "a match being struck and lit"),
    "lighter_flick": (2.0, None, ["Clicking", "Fire", "Hiss"], "a cigarette lighter being flicked and lit"),
    "coins_jingle": (2.0, None, ["Coin (dropping)", "Chink, clink", "Jingle, tinkle"], "coins jingling in a hand"),
    "door_open_creak": (3.0, "door_wood_creaks", ["Creak", "Door", "Squeak"], "a creaky door opening"),
    "chair_scrape": (1.5, None, ["Scrape", "Squeak"], "a chair scraping on the floor"),
    "sliding_door": (2.5, None, ["Sliding door", "Door"], "a sliding door rolling open"),
    "bed_creak": (2.0, None, ["Squeak", "Creak"], "squeaky bed springs"),
    "basketball_bounce": (2.0, None, ["Basketball bounce", "Bouncing"], "a basketball bouncing on a court"),
    "tennis_hit": (1.5, None, ["Whack, thwack", "Tennis"], "a tennis racket hitting a ball"),
    "ping_pong": (2.0, None, ["Bouncing", "Tap", "Ping"], "a ping pong ball bouncing on a table"),
    "bowling_strike": (4.0, None, ["Bowling", "Rumble", "Clatter"], "a bowling ball rolling and knocking down pins"),
    "whistle_blow": (2.0, None, ["Whistle"], "a referee blowing a whistle"),
    "skateboard_roll": (4.0, None, ["Skateboard"], "a skateboard rolling on concrete"),
    "bouncing_ball": (3.0, None, ["Bouncing", "Boing"], "a rubber ball bouncing on the floor"),
}


def role_table() -> dict[str, tuple[float, str | None, list[str], str]]:
    """The role -> (event dur, ESC-50 class, AudioSet labels, CLAP text) table.

    Covers every role in :data:`orb.score.EVENT_ROLES` (77). The ESC-50 class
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


def _neighbourhood_masks(n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Bin-index matrix for every bin's prominence neighbourhood.

    The neighbourhood is the union of the +/-1/3-octave window and the +/-8-bin
    window around ``k``, excluding the +/-2 bins around ``k`` (the peak's own
    Hann main lobe). Returns ``(idx, valid)``: ``idx[k]`` holds the member bin
    indices padded to a fixed width (0 where unused) and ``valid[k]`` marks the
    real members, so ``col[idx]`` together with ``valid`` yields each bin's
    neighbourhood values.
    """
    k = np.arange(n_bins)
    lo = np.floor(k * 2.0 ** (-1.0 / 6.0)).astype(int)
    hi = np.ceil(k * 2.0 ** (1.0 / 6.0)).astype(int) + 1
    L = np.minimum(lo, k - 8)
    U = np.maximum(hi, k + 9)
    L.clip(0, n_bins, out=L)
    U.clip(0, n_bins, out=U)
    left_len = np.maximum(0, (k - 2) - L)  # [L, k-2)
    right_len = np.maximum(0, U - (k + 3))  # [k+3, U)
    M = int((left_len + right_len).max(initial=0))
    idx = np.zeros((n_bins, M), dtype=np.intp)
    valid = np.zeros((n_bins, M), dtype=bool)
    for kk in range(n_bins):
        ll = left_len[kk]
        if ll > 0:
            idx[kk, :ll] = np.arange(L[kk], kk - 2)
            valid[kk, :ll] = True
        rr = right_len[kk]
        if rr > 0:
            s = slice(ll, ll + rr)
            idx[kk, s] = np.arange(kk + 3, U[kk])
            valid[kk, s] = True
    return idx, valid


def _masked_median(vals: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Column-wise median of ``vals``, ignoring entries where ``valid`` is False."""
    v = np.where(valid, vals, np.inf)
    v.sort(axis=1)
    counts = valid.sum(axis=1)
    rows = np.arange(v.shape[0])
    lo = (counts - 1) // 2
    hi = counts // 2
    return (v[rows, lo] + v[rows, hi]) * 0.5


def clank(x: np.ndarray, sr: int, tonal: bool = False) -> dict[str, float | int | bool]:
    """The "clanky" detector: energy stuck in narrow, persistent spectral lines.

    STFT with a 46 ms Hann window and 75% overlap. For each frame after the
    first 50 ms, a spectral peak is a local maximum more than 25 dB above the
    median of its neighbourhood (the +/-1/3-octave window ∪ +/-8 bins, with the
    peak's own +/-2 bins excluded). Peaks that persist (same bin +/-1) for more
    than 300 ms are "lines".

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

    idx, valid = _neighbourhood_masks(n_bins)
    total_energy = float(np.sum(S**2))

    # Per-frame peak detection (skip the first 50 ms), vectorised: the median
    # of every candidate peak's neighbourhood is taken in one masked sort.
    start = int(np.searchsorted(t, 0.05))
    peaks_per_frame: list[np.ndarray] = []
    max_prom = 0.0
    for j in range(start, n_frames):
        col = S[:, j]
        frame_max = float(col.max()) if col.size else 0.0
        if frame_max <= 0.0:
            peaks_per_frame.append(np.empty(0, dtype=int))
            continue
        is_max = np.zeros(n_bins, dtype=bool)
        is_max[1:-1] = (col[1:-1] > col[:-2]) & (col[1:-1] > col[2:])
        # ignore bins below -100 dB re the frame max
        is_max &= col > frame_max * 1e-5
        cand = np.nonzero(is_max)[0]
        if cand.size == 0:
            peaks_per_frame.append(np.empty(0, dtype=int))
            continue
        smed = _masked_median(col[idx[cand]], valid[cand])
        peak = col[cand]
        # floor the median at peak*1e-6 so prominence is capped at 120 dB and a
        # near-zero neighbourhood cannot read as a 300 dB line
        smed = np.maximum(smed, peak * 1e-6)
        prom = 20.0 * np.log10(peak / smed)
        keep = cand[prom > 25.0]
        peaks_per_frame.append(keep)
        if keep.size:
            pmax = float(prom[prom > 25.0].max())
            if pmax > max_prom:
                max_prom = pmax

    # Track peaks across frames: a line is a peak that persists (bin +/-1) for
    # more than 300 ms. Tracks store the (frame, bin) pair of every step.
    min_frames = max(1, int(np.ceil(0.3 / hop_s)))
    active: list[dict] = []  # {"last_frame", "last_bin", "frames", "bins"}
    lines: list[dict] = []
    for j, frame_peaks in enumerate(peaks_per_frame):
        fj = j + start
        matched = [False] * frame_peaks.size
        for tr in active:
            # nearest peak within +/-1 bin of the track's last bin
            best = None
            last = tr["last_bin"]
            for i in range(frame_peaks.size):
                if matched[i]:
                    continue
                k = frame_peaks[i]
                if abs(k - last) <= 1:
                    if best is None or abs(k - last) < abs(frame_peaks[best] - last):
                        best = i
            if best is not None:
                matched[best] = True
                k = int(frame_peaks[best])
                tr["last_bin"] = k
                tr["last_frame"] = fj
                tr["frames"].append(fj)
                tr["bins"].append(k)
        # close tracks that did not extend this frame
        still: list[dict] = []
        for tr in active:
            if tr["last_frame"] == fj:
                still.append(tr)
            else:
                lines.append(tr)
        active = still
        # start new tracks for unmatched peaks
        for i in range(frame_peaks.size):
            if not matched[i]:
                k = int(frame_peaks[i])
                active.append({"last_frame": fj, "last_bin": k, "frames": [fj], "bins": [k]})
    lines.extend(active)

    # a track's duration in frames is len(bins); require it to exceed 300 ms
    persistent = [tr for tr in lines if len(tr["bins"]) >= min_frames]

    # Ringing energy: the +/-2 bins (the Hann main lobe) around every persistent
    # line's bin, per frame; a union mask so overlapping lines count once.
    mask = np.zeros_like(S, dtype=bool)
    for tr in persistent:
        for fj, k in zip(tr["frames"], tr["bins"]):
            mask[max(0, k - 2) : min(n_bins, k + 3), fj] = True

    ringing_energy = float(np.sum(S[mask] ** 2))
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
    """BS.1770-4 integrated loudness, in LUFS.

    ``x`` is mono (1D) or (channels, samples). Per-channel K-weighted mean
    squares are summed with the spec's channel weights (G=1.0 for L/R/C, 1.41
    for the surrounds), so identical L/R reads +3 dB over mono — never
    downmixed. The absolute/relative gates are applied to those multichannel
    block loudnesses.
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))  # (channels, samples)
    n_ch = x.shape[0]
    gains = np.array([1.0, 1.0, 1.0, 1.41, 1.41])[:n_ch]
    kw = np.stack([_k_weighting(x[c], sr) for c in range(n_ch)])
    block = int(0.4 * sr)
    hop = int(0.1 * sr)
    n = kw.shape[1]
    if n < block:
        energies = np.array([float(np.sum(gains * np.mean(kw**2, axis=1)))])
    else:
        n_blocks = (n - block) // hop + 1
        energies = np.empty(n_blocks)
        for i in range(n_blocks):
            seg = kw[:, i * hop : i * hop + block]
            energies[i] = float(np.sum(gains * np.mean(seg**2, axis=1)))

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
    up = resample_poly(x, 4, 1, axis=-1)
    peak = float(np.max(np.abs(up))) if up.size else 0.0
    return float(20.0 * np.log10(peak + 1e-12))


def loudness(x: np.ndarray, sr: int) -> dict[str, float]:
    """BS.1770-4 integrated LUFS and true peak (dBTP).

    Stereo is measured per the spec: the per-channel mean squares are summed
    (G=1.0 for L and R), it is not downmixed to mono.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2 and x.shape[0] > x.shape[1]:
        x = x.T  # ORB renders are (samples, channels); the helpers want (channels, samples)
    return {"lufs": _integrated_lufs(x, sr), "true_peak_dbtp": _true_peak_dbtp(x, sr)}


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

    A click is a sample-to-sample jump that is both an outlier against the
    local derivative (more than 10x the local RMS, over a 1 ms window with a
    guard band around the sample) and large in absolute terms (more than 1% of
    the clip peak), so a normal onset out of digital silence is never counted.
    """
    mono = x.mean(axis=1) if x.ndim > 1 else np.asarray(x, dtype=np.float64)
    dc = float(np.mean(mono)) if mono.size else 0.0
    d = np.diff(mono)
    if d.size < 3:
        return {"dc": dc, "n_clicks": 0}
    peak_x = float(np.max(np.abs(mono))) if mono.size else 0.0
    w = max(1, int(0.001 * sr))
    g = 2  # guard band: exclude [n-g, n+g] so a click's edges do not count
    win = np.ones(2 * w + 1)
    win[w - g : w + g + 1] = 0.0
    sumsq = np.convolve(d**2, win, mode="same")
    cnt = np.convolve(np.ones_like(d), win, mode="same")
    local_rms = np.sqrt(sumsq / np.maximum(cnt, 1.0))
    is_click = (np.abs(d) > 10.0 * local_rms) & (np.abs(d) > 0.01 * peak_x)
    n_clicks = int(np.sum(is_click))
    return {"dc": dc, "n_clicks": n_clicks}


# -- regression gating --------------------------------------------------------


def regressions(before: dict, after: dict) -> list[str]:
    """Human-readable regressions for one role.

    ``before``/``after`` are the scorecard entries for a role (each carrying a
    ``mean`` metric table). A role regresses when: AST down > 20% relative,
    CLAP rank worse by > 1, ESC similarity down > 0.03, ``ringing_frac`` up
    > 50% relative *and* > 0.02 absolute, mean clicks rise by >= 1, or onset
    worse by > 1 ms.
    """
    regs: list[str] = []
    b, a = before.get("mean", {}), after.get("mean", {})

    def has(k: str) -> bool:
        return b.get(k) is not None and a.get(k) is not None

    if has("ast") and a["ast"] < b["ast"] * 0.8:
        regs.append(f"AST {b['ast']:.3f} -> {a['ast']:.3f} (down >20%)")
    if has("clap_rank") and a["clap_rank"] > b["clap_rank"] + 1:
        regs.append(f"CLAP rank {b['clap_rank']:.1f} -> {a['clap_rank']:.1f} (worse by >1)")
    if has("esc_sim") and a["esc_sim"] < b["esc_sim"] - 0.03:
        regs.append(f"ESC sim {b['esc_sim']:.3f} -> {a['esc_sim']:.3f} (down >0.03)")
    if has("ringing_frac") and a["ringing_frac"] > b["ringing_frac"] * 1.5 and a["ringing_frac"] > b["ringing_frac"] + 0.02:
        regs.append(f"ringing_frac {b['ringing_frac']:.3f} -> {a['ringing_frac']:.3f} (up >50% and >0.02)")
    if has("n_clicks") and a["n_clicks"] >= b["n_clicks"] + 1:
        regs.append(f"clicks {b['n_clicks']:.1f} -> {a['n_clicks']:.1f} (up by >=1)")
    if has("onset_ms") and abs(a["onset_ms"]) > abs(b["onset_ms"]) + 1.0:
        regs.append(f"onset {b['onset_ms']:.2f} -> {a['onset_ms']:.2f} ms (worse by >1 ms)")
    return regs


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
