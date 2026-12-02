"""The v2 background beds (P12): eighteen places as layered, loopable recipes.

A place is layers, not one sound: a steady base (air handling, rumble, road or
rail noise, the wash of water) whose spectrum is fitted to real recordings of
the place, slow movement on it, machines and weather from the engines
(`orb.render.engines`), and sparse events of the place (a cup set down, a drip
and its echo, a rail joint) from the legacy roles. No voices, no crowd, no
animals, no music: every source a recipe may use is listed in `SOURCES`, and
`ALLOWED_ROLES` / `ALLOWED_ENGINES` are the only roles and presets any recipe
can reach (a test holds them to it).

Base spectra. `FIT_BG` is the 30th-percentile level per band of every clip of
each bed's reference class, frames with an event or a voice-band jump left out
(`scripts/beds_fit.py`): the steady place under its events. It is in dB per Hz
at `FIT_CENTERS`, relative to the loudest band.

Loops. The base noise is synthesised in the frequency domain at the loop
length, so it is circular: its end runs into its start. Its slow movement and
its hums are periodic over the loop too. Engine layers are rendered `k`
samples longer and their tail crossfaded into their head
(`texture.loop_crossfade`). Events are kept off the seam (none starts in the
last or ends in the first 0.25 s of the loop), and the echo of a reverberant
place is a circular convolution, so a drip's tail at the end of the loop
rings on at its start.

Levels. `BEDLVL` is applied as the bed gain by the grammar; on top of that a
level changes what is in the place (`LEVEL_X`: vlow -2 .. vhigh +2): a storm at
vhigh has denser rain and more, closer thunder; a café at vlow is a quiet room
with a cup now and then. The whole bed is levelled to the RMS every bed leaves
`render_texture` at (0.08, as the old scene beds are), then given its gain.
"""

from __future__ import annotations

import zlib

import numpy as np

from ..score import Event
from .texture import _shape_curve, loop_crossfade

BED_RMS = 0.08  # the level every bed leaves render_texture at
LOOP_XFADE = 2.0  # s, engine layers in loop mode
SEAM_GUARD = 0.25  # s, no event within this of the loop point
CEIL = 0.99  # a safety net under full scale on the bed before its gain; hygiene requires it never engages
KNEE = 0.9  # at the default level (BRIEF-exit: no limiter or guard engaging), so the recipes keep peaks below

LEVEL_X = {None: 0.0, "vlow": -2.0, "low": -1.0, "high": 1.0, "vhigh": 2.0}

FIT_CENTERS = (35, 45, 58, 74, 95, 121, 156, 200, 256, 328, 420, 539, 691, 885, 1135, 1454, 1864, 2390, 3063, 3926,
               5033, 6451, 8269, 10599)
# scripts/beds_fit.py on the reference classes (n = clips measured)
FIT_BG = {
    "hvac": (-3.0, -3.0, 0.0, -0.9, -1.1, -2.4, -3.3, -4.1, -7.4, -7.5, -8.6, -9.9, -12.0, -15.4, -17.5, -20.2, -20.3,
             -24.3, -25.4, -26.3, -30.6, -38.7, -43.0, -46.6),  # n=68
    "server_room": (-46.0, -46.0, -40.7, -32.0, -27.4, -22.4, -16.1, -9.1, -5.7, -0.1, 0.0, -6.5, -9.6, -10.2, -15.7,
                    -16.1, -23.1, -25.9, -29.1, -34.6, -36.0, -39.1, -43.5, -45.5),  # n=1
    "airplane_cabin": (-7.4, -7.4, -5.2, -3.4, -3.4, -1.9, -2.1, 0.0, -2.1, -4.7, -10.6, -14.0, -19.4, -23.3, -25.6,
                       -32.2, -34.5, -38.1, -40.4, -44.9, -47.8, -52.1, -57.8, -60.8),  # n=14
    "car_interior": (-0.4, -0.4, 0.0, -0.6, -2.4, -3.4, -3.8, -4.6, -5.9, -7.3, -8.8, -11.3, -11.9, -11.0, -13.8, -16.3,
                     -19.0, -22.9, -27.3, -30.5, -34.3, -38.9, -43.4, -45.8),  # n=58
    "underwater": (-4.0, -4.0, 0.0, -1.4, -0.4, -1.1, -2.3, -2.1, -3.6, -3.3, -3.5, -5.1, -9.6, -10.5, -7.5, -5.6, -8.6,
                   -14.1, -19.7, -27.2, -31.5, -37.2, -38.2, -44.3),  # n=18
    "wind": (0.0, 0.0, -1.7, -4.7, -6.2, -7.3, -6.9, -7.8, -9.2, -10.5, -12.7, -14.7, -16.6, -20.9, -22.4, -25.2, -28.1,
             -31.4, -35.8, -39.6, -42.5, -47.8, -49.3, -51.7),  # n=187
    "blizzard": (-0.1, -0.1, 0.0, -2.1, -4.7, -7.0, -6.1, -7.4, -8.9, -10.7, -13.5, -15.9, -19.2, -22.8, -23.5, -26.4,
                 -30.4, -34.4, -40.1, -43.5, -49.0, -51.8, -55.0, -56.5),  # n=71
    "room_tone": (-0.2, -0.2, 0.0, -2.3, -1.2, -2.4, -2.3, -1.4, -4.4, -8.3, -10.9, -10.6, -10.5, -13.2, -17.3, -20.1,
                  -22.8, -20.9, -22.8, -29.0, -31.1, -32.2, -33.3, -36.7),  # n=14
    "kitchen": (-0.3, -0.3, 0.0, -5.0, -2.1, -2.0, -5.3, -8.5, -11.2, -12.5, -13.0, -15.4, -17.6, -17.1, -20.8, -22.3,
                -22.2, -23.1, -26.8, -29.4, -30.9, -32.2, -34.2, -38.8),  # n=12
    "workshop": (-2.2, -2.2, -0.8, -1.0, 0.0, -6.1, -7.9, -10.3, -11.5, -12.1, -12.1, -14.3, -15.8, -16.6, -18.9, -21.0,
                 -22.8, -24.2, -25.8, -26.8, -28.4, -34.7, -45.8, -51.2),  # n=6
    "subway": (0.0, 0.0, -1.3, -4.2, -5.5, -6.2, -6.1, -3.5, -3.1, -4.1, -2.7, -6.6, -12.1, -13.8, -15.2, -16.9, -18.6,
               -22.3, -26.8, -30.9, -35.0, -40.0, -45.4, -48.2),  # n=10
    "train_interior": (-3.7, -3.7, -2.3, -2.2, -4.0, -4.8, -1.9, 0.0, -3.7, -5.0, -4.6, -7.7, -7.9, -8.1, -9.7, -10.7,
                       -13.7, -15.5, -19.9, -24.0, -27.5, -32.6, -40.9, -46.2),  # n=29
    "harbor": (-7.4, -7.4, -4.8, 0.0, -1.4, -6.9, -6.6, -6.1, -5.9, -7.9, -6.1, -11.8, -13.5, -18.9, -17.8, -22.8, -25.1,
               -26.9, -29.0, -31.8, -36.0, -40.8, -46.2, -47.6),  # n=9
    "thunderstorm": (-0.3, -0.3, 0.0, -0.7, -0.8, -1.6, -1.3, -2.9, -5.4, -7.8, -10.8, -13.0, -16.3, -18.3, -21.7, -25.5,
                     -29.4, -33.4, -37.5, -40.5, -43.2, -45.3, -47.1, -50.9),  # n=206
    "rain": (0.0, 0.0, -1.0, -1.6, -2.2, -3.1, -2.1, -1.6, -2.2, -2.2, -2.5, -2.9, -3.4, -3.7, -4.6, -6.0, -7.2, -9.2,
             -10.4, -11.8, -14.4, -16.2, -19.1, -22.8),  # n=254
    "cave": (0.0, 0.0, -2.5, -5.1, -4.7, -7.1, -2.7, -1.7, -7.5, -9.1, -11.1, -12.9, -9.7, -9.2, -12.7, -14.2, -8.2,
             -11.3, -14.8, -12.1, -12.0, -22.6, -26.3, -27.7),  # n=15
    "city_night": (-1.5, -1.5, 0.0, -0.6, -0.8, -1.3, -1.2, -0.9, -1.0, -2.5, -4.6, -6.0, -4.9, -8.4, -9.5, -15.8, -14.2,
                   -18.8, -23.7, -29.2, -34.0, -38.2, -41.1, -45.1),  # n=9
    "campfire": (-4.5, -4.5, -2.6, 0.0, -0.4, -3.0, -3.0, -6.0, -9.7, -13.5, -15.0, -19.6, -21.0, -22.7, -22.8, -27.0,
                 -29.0, -30.1, -30.2, -30.5, -32.9, -33.0, -34.0, -35.1),  # n=11
    "waves": (-3.4, -3.4, -2.3, -2.2, -2.5, -2.5, -0.7, 0.0, -0.5, -0.3, -0.4, -0.6, -1.3, -2.5, -4.2, -6.8, -8.7, -10.8,
              -13.1, -15.8, -19.7, -22.3, -24.6, -27.3),  # n=196
    "fridge": (-9.2, -9.2, -6.5, -2.7, 0.0, -0.1, -4.7, -5.4, -8.4, -8.8, -11.4, -13.7, -15.2, -16.7, -25.3, -26.5, -29.2,
               -29.7, -32.0, -33.8, -34.0, -36.1, -38.4, -44.3),  # n=6
}

# Every legacy role a bed may place. None is a voice, a crowd, an animal or music.
ALLOWED_ROLES = frozenset({
    "cup_set_down", "cutlery_clink", "chair_scrape", "door_slam", "sliding_door", "cabinet_close", "chopping",
    "keyboard_typing", "mouse_click", "paper_rustle", "light_switch", "hammer_nail", "hand_saw", "metal_clang",
    "wood_creak", "water_drop", "wave_crash", "splash", "thunder", "wind_gust", "fire_crackle", "branch_snap",
    "car_pass", "siren", "clock_tick", "pouring_water", "rock_fall", "footsteps_wood", "bed_creak",
})
# Every engine preset a bed may use.
ALLOWED_ENGINES = frozenset({
    "rotary/fan", "rotary/motor_hum", "rotary/engine_idle", "rotary/drill", "rotary/circular_saw",
    "air/wind", "air/howl", "air/hiss", "air/steam", "air/trees",
    "granular/rain", "granular/rain_on_surface", "granular/fire", "granular/sand", "granular/cutlery",
    "granular/keyboard", "granular/frying", "granular/hail", "granular/boiling",
    "liquids/bubbles", "liquids/drip_water", "liquids/tap_running", "liquids/stream", "liquids/trickle",
})
FORBIDDEN_ROLES = frozenset({"bird_chirp", "frog", "owl", "crickets", "insects_buzz", "applause", "heartbeat",
                             "bell", "church_bell", "doorbell", "phone_ring", "clock_alarm", "hooves"})


def sr_half(sr: int) -> int:
    return sr // 2


def _seed(*parts) -> int:
    return zlib.crc32(":".join(str(p) for p in parts).encode()) & 0xFFFFFFFF


class Bed:
    """A bed being built: layers add into `cont` (steady) and `ev` / `wet` (events)."""

    def __init__(self, name: str, n: int, sr: int, seed: int, level: str | None, loop: bool):
        self.name, self.n, self.sr, self.loop = name, n, sr, loop
        self.x = LEVEL_X[level]
        self.dur = n / sr
        self.rng = np.random.default_rng(_seed("bed", name, seed))
        self.crng = np.random.default_rng(_seed("bed-time", name, seed))
        self.k = max(0, min(int(LOOP_XFADE * sr), n // 3)) if loop else 0
        self.cont = np.zeros((n, 2))
        self.ev = np.zeros((n, 2))
        self.wet = np.zeros((n, 2))
        self.used: list[str] = []
        self._f = np.fft.rfftfreq(n, 1.0 / sr)
        self._lay = 0

    # -- helpers --------------------------------------------------------------

    def child(self) -> np.random.Generator:
        self._lay += 1
        return np.random.default_rng(_seed("layer", self.name, int(self.rng.integers(0, 1 << 31)), self._lay))

    def lv(self, a: float, b: float) -> float:
        """`a` at the normal level, changing by `b` per level step (vlow = -2 .. vhigh = +2)."""
        return a + b * self.x

    def mod(self, rate: float, lo: float = 0.0, hi: float = 1.0, rng=None) -> np.ndarray:
        """A smooth random curve in [lo, hi], about `rate` turns per second, periodic over the bed."""
        rng = self.child() if rng is None else rng
        K = max(3, int(round(self.dur * rate)))
        pts = rng.uniform(0.0, 1.0, K)
        x = np.arange(self.n) / self.n * K
        i = np.floor(x).astype(int)
        w = 0.5 - 0.5 * np.cos(np.pi * (x - i))
        c = pts[i % K] * (1.0 - w) + pts[(i + 1) % K] * w
        return lo + (hi - lo) * c

    def _curve(self, spec) -> np.ndarray:
        if isinstance(spec, str):
            pts = np.stack([np.asarray(FIT_CENTERS, float), np.asarray(FIT_BG[spec], float)], axis=1)
        else:
            pts = np.asarray(spec, dtype=float)
        lf = np.log10(np.maximum(self._f, 20.0))
        return 10.0 ** (_shape_curve(np.interp(lf, np.log10(pts[:, 0]), pts[:, 1]), self._f) / 20.0)

    def _coloured(self, H: np.ndarray, rng) -> np.ndarray:
        y = np.fft.irfft(np.fft.rfft(rng.standard_normal(self.n)) * H, self.n)
        return y / max(float(np.sqrt(np.mean(y**2))), 1e-12)

    def noise(self, spec, gain: float = 1.0, width: float = 0.6, env: np.ndarray | None = None,
              tilt_db_oct: float = 0.0) -> None:
        """Circular shaped noise: `spec` is a FIT_BG class name or (Hz, dB) points (dB per Hz)."""
        self.used.append("noise")
        H = self._curve(spec)
        if tilt_db_oct:
            H = H * 10.0 ** (tilt_db_oct * np.log2(np.maximum(self._f, 20.0) / 500.0) / 20.0)
        rng = self.child()
        a, b = self._coloured(H, rng), self._coloured(H, rng)
        L, R = a + width * b, a - width * b
        y = np.stack([L, R], axis=1) / np.sqrt(1.0 + width**2)
        if env is not None:
            y = y * env[:, None]
        self.cont += gain * y

    def hum(self, f0: float, harmonics, gain: float, wobble: float = 0.002) -> None:
        """A mains / motor hum: harmonics of `f0` (amplitudes in dB), each a whole number of cycles over the bed."""
        self.used.append("hum")
        rng = self.child()
        t = np.arange(self.n) / self.sr
        y = np.zeros(self.n)
        for h, db in enumerate(harmonics, start=1):
            f = max(1, round(f0 * h * self.dur)) / self.dur
            # a slow periodic phase wander (the motor's speed breathing), so the loop stays whole
            y += 10.0 ** (db / 20.0) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)
                                              + wobble * 250.0 * self.mod(0.2, -1, 1, rng=rng))
        y /= max(float(np.sqrt(np.mean(y**2))), 1e-12)
        self.cont += gain * np.stack([y, y], axis=1)

    def engine(self, ref: str, gain: float, env: np.ndarray | None = None, **ctl) -> None:
        """A steady engine layer at unit RMS times `gain`."""
        assert ref in ALLOWED_ENGINES, ref
        from . import engines

        self.used.append(f"engine:{ref}")
        if ref.startswith("rotary/"):
            ctl.setdefault("ramp", "steady")
        y = np.asarray(engines.render(ref, self.n + self.k, self.sr, self.child(), **ctl), dtype=np.float64)
        y = loop_crossfade(y, self.n, self.k) if self.loop else y[: self.n]
        y = y - y.mean(axis=0, keepdims=True)
        y /= max(float(np.sqrt(np.mean(y**2))), 1e-12)
        if env is not None:
            y = y * env[:, None]
        self.cont += gain * y

    def times(self, rate: float, gap: float = 0.0, start: float = 0.0, at_least: int = 0) -> list[float]:
        """Poisson onsets at `rate` per second, at least `gap` s apart; `at_least` of them in any bed
        (a 12 s storm has its thunder: the place's defining event is never left to chance)."""
        out, t = [], start
        if rate > 0:
            while True:
                t += max(gap, float(self.crng.exponential(1.0 / rate)))
                if t >= self.dur:
                    break
                out.append(t)
        while len(out) < at_least:
            out.append(float(self.crng.uniform(0.1, 0.7)) * self.dur)
        return sorted(out)

    def _place(self, clip: np.ndarray, t: float, bus: str) -> None:
        n, L = self.n, len(clip)
        at = int(t * self.sr)
        buf = self.wet if bus == "wet" else self.ev
        if self.loop:
            g = int(SEAM_GUARD * self.sr)
            if L > n - 2 * g:
                return
            if at < g or at + L > n - g:
                if L < sr_half(self.sr):  # a short event off the seam is dropped (a clamp would bunch them)
                    return
                at = min(max(at, g), n - g - L)  # a long one (thunder, a passing car) is moved inside the loop
            buf[at : at + L] += clip
        else:
            if at >= n:
                return
            buf[at : at + min(L, n - at)] += clip[: n - at]

    @staticmethod
    def _pan(clip: np.ndarray, pan: float) -> np.ndarray:
        th = (float(np.clip(pan, -1, 1)) + 1.0) * np.pi / 4.0
        mid = 0.5 * (clip[:, 0] + clip[:, 1])
        return np.stack([mid * np.sqrt(2) * np.cos(th), mid * np.sqrt(2) * np.sin(th)], axis=1)

    def _shape(self, clip: np.ndarray, amp: float, pan: float, lp: float | None) -> np.ndarray:
        clip = np.asarray(clip, dtype=np.float64)
        clip = clip - clip.mean(axis=0, keepdims=True)
        if lp:
            L = len(clip)
            f = np.fft.rfftfreq(L, 1.0 / self.sr)
            H = 1.0 / np.sqrt(1.0 + (f / lp) ** 4)
            clip = np.fft.irfft(np.fft.rfft(clip, axis=0) * H[:, None], L, axis=0)
        a = min(len(clip) // 4, int(0.004 * self.sr))
        b = min(len(clip) // 3, int(0.05 * self.sr))
        if a > 1:
            clip[:a] *= (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, a)))[:, None]
        if b > 1:
            clip[-b:] *= (0.5 + 0.5 * np.cos(np.linspace(0, np.pi, b)))[:, None]
        pk = float(np.max(np.abs(clip)))
        return self._pan(clip, pan) * (amp / pk if pk > 1e-9 else 0.0)

    def role(self, role: str, t: float, dur: float, amp: float, pan: float = 0.0, lp: float | None = None,
             bus: str = "dry") -> None:
        """A legacy role at peak `amp` (re the base layer's unit RMS)."""
        assert role in ALLOWED_ROLES and role not in FORBIDDEN_ROLES, role
        from .events import render_event

        self.used.append(f"role:{role}")
        seed = int(self.crng.integers(1, 1 << 16))
        clip = render_event(Event(0.0, role, dur, gain_db=0.0, pan=0.0, seed=seed), self.sr, seed=seed)
        self._place(self._shape(clip, amp, pan, lp), t, bus)

    def burst(self, ref: str, t: float, dur: float, amp: float, pan: float = 0.0, lp: float | None = None,
              bus: str = "dry", **ctl) -> None:
        """A short engine render as an event, at peak `amp`."""
        assert ref in ALLOWED_ENGINES, ref
        from . import engines

        self.used.append(f"engine:{ref}")
        if ref.startswith("rotary/"):
            ctl.setdefault("ramp", "start_stop")
        L = max(16, int(dur * self.sr))
        clip = engines.render(ref, L, self.sr, np.random.default_rng(int(self.crng.integers(1, 1 << 31))), **ctl)
        self._place(self._shape(clip, amp, pan, lp), t, bus)

    def tick(self, t: float, f: float, amp: float, decay: float = 0.03, pan: float = 0.0, bus: str = "dry",
             noise: float = 0.5) -> None:
        """A small resonant knock (a rail joint, a relay, a stone): a damped partial plus a noise burst."""
        self.used.append("tick")
        L = int(min(0.4, 6 * decay) * self.sr)
        tt = np.arange(L) / self.sr
        r = self.child()
        y = np.sin(2 * np.pi * f * tt) * np.exp(-tt / decay)
        y += 0.5 * np.sin(2 * np.pi * f * 2.76 * tt) * np.exp(-tt / (0.6 * decay))
        nb = r.standard_normal(L) * np.exp(-tt / (0.3 * decay))
        spec = np.fft.rfft(nb)
        ff = np.fft.rfftfreq(L, 1 / self.sr)
        spec *= np.exp(-0.5 * (np.log(np.maximum(ff, 1) / (2 * f)) / 0.7) ** 2)
        y += noise * np.fft.irfft(spec, L) / max(1e-9, float(np.max(np.abs(np.fft.irfft(spec, L)))))
        self._place(self._shape(np.stack([y, y], axis=1), amp, pan, None), t, bus)

    def finish(self, rt: float = 0.0, wet_lp: float = 4000.0, wet_gain: float = 0.5, room: float = 0.0,
               ev_gain: float = 1.0) -> np.ndarray:
        """Sum the layers. `rt`: the place's echo (s, -60 dB) on the wet bus; `room`: how much of it the dry bus gets;
        `ev_gain`: the event buses re the continuous layers (set per place by scripts/beds_sweep.py against real)."""
        if ev_gain != 1.0:
            self.ev = self.ev * ev_gain
            self.wet = self.wet * ev_gain
        ev = self.ev + self.wet
        if rt > 0 and (np.any(self.wet) or (room > 0 and np.any(self.ev))):
            src = self.wet + room * self.ev
            L = min(int(rt * self.sr), self.n if self.loop else int(rt * self.sr))
            r = self.child()
            tt = np.arange(L) / self.sr
            ir = r.standard_normal((L, 2)) * np.exp(-6.9 * tt / rt)[:, None]
            ir[: int(0.012 * self.sr)] = 0.0  # a pre-delay: the first reflection comes from the walls
            m = self.n if self.loop else self.n + L
            f = np.fft.rfftfreq(m, 1.0 / self.sr)
            H = (1.0 / np.sqrt(1.0 + (f / wet_lp) ** 4))[:, None]
            y = np.fft.irfft(np.fft.rfft(src, m, axis=0) * np.fft.rfft(ir, m, axis=0) * H, m, axis=0)[: self.n]
            pk_src = float(np.sqrt(np.mean(src**2)) + 1e-12)
            y *= wet_gain * pk_src / max(float(np.sqrt(np.mean(y**2))), 1e-12)
            ev = ev + y
        out = self.cont + ev
        out = out - out.mean(axis=0, keepdims=True)
        out *= BED_RMS / max(float(np.sqrt(np.mean(out**2))), 1e-12)  # as render_texture levels the old scene beds
        a = np.abs(out)
        over = a > KNEE
        out[over] = np.sign(out[over]) * (KNEE + (CEIL - KNEE) * np.tanh((a[over] - KNEE) / (CEIL - KNEE)))
        return out


# -- the places -----------------------------------------------------------------
# Amplitudes are peaks re the base layer's unit RMS; rates are per second.


def _office_hvac(b: Bed) -> None:
    """An office: the air handling (fitted to 68 HVAC recordings), a faint fluorescent hum, a ceiling fan
    turning, and the office around it: a keyboard, a mouse, paper, a chair, a door down the corridor."""
    b.noise("hvac", 1.0, 0.5, env=b.mod(0.05, 0.85, 1.0))
    b.engine("rotary/fan", b.lv(0.25, 0.05))
    b.hum(100.0, (-6, -14, -20), 0.05)
    busy = max(0.0, 1.0 + 0.45 * b.x)
    for t in b.times(0.1 * busy, gap=3.0, at_least=1 if b.x >= -1 else 0):
        b.burst("granular/keyboard", t, float(b.crng.uniform(1.2, 3.5)), b.lv(0.8, 0.15), b.crng.uniform(-0.6, 0.6), lp=6000)
    for t in b.times(0.05 * busy, gap=3.0):
        b.role("mouse_click", t, 0.1, 0.6, b.crng.uniform(-0.5, 0.5), lp=7000)
    for t in b.times(0.03 * busy, gap=8.0):
        b.role(str(b.crng.choice(["paper_rustle", "chair_scrape", "cabinet_close"])), t, 0.9, 0.7,
               b.crng.uniform(-0.8, 0.8), lp=5000, bus="wet")
    for t in b.times(0.012 * busy, gap=20.0):
        b.role("door_slam", t, 0.9, 0.35, b.crng.uniform(-0.9, 0.9), lp=1500, bus="wet")


def _server_room(b: Bed) -> None:
    """A server room: a wall of fans (the one open server-room recording peaks at 300 Hz - 1 kHz, fitted
    with the HVAC class below it), several fan whines at different speeds, a mains hum, relays and drives."""
    b.noise("server_room", 1.0, 0.7, env=b.mod(0.03, 0.95, 1.0))
    b.noise("hvac", b.lv(0.6, 0.1), 0.7)
    for i in range(3 + max(0, int(b.x))):
        b.engine("rotary/fan", b.lv(0.22, 0.04), rpm=float(b.crng.uniform(1.0, 1.4)))
    b.hum(50.0, (-10, -4, -14, -12, -20), 0.06)
    for t in b.times(b.lv(0.15, 0.05), gap=1.0):
        b.tick(t, float(b.crng.uniform(1800, 3200)), 0.25, decay=0.004, pan=b.crng.uniform(-0.7, 0.7), noise=1.0)


def _airplane_cabin(b: Bed) -> None:
    """In a jet's cabin: the broadband roar of the air past the fuselage (fitted to 14 cabin recordings,
    a peak at 150-250 Hz and a steep slope above 500 Hz), the engines' low drone, the air vents,
    turbulence moving it; a bin latch or a seat creak now and then."""
    b.noise("airplane_cabin", 1.0, 0.4, env=b.mod(b.lv(0.08, 0.04), 0.9 - 0.04 * b.x, 1.0))
    b.engine("rotary/motor_hum", b.lv(0.18, 0.05), rpm=0.6 + 0.05 * b.x)
    b.noise([(200, -40), (1000, -18), (3000, -16), (8000, -30)], b.lv(0.12, 0.03), 0.8)  # vent hiss
    for t in b.times(0.04 * (1.5 ** b.x), gap=6.0):
        b.role(str(b.crng.choice(["cabinet_close", "bed_creak"])), t, 0.8, 0.5, b.crng.uniform(-0.8, 0.8), lp=3000)


def _car_interior(b: Bed) -> None:
    """Inside a moving car: road and tyre noise (fitted to 58 in-car recordings, falling ~3 dB per
    octave to 1 kHz), the engine under it, wind on the body, the rumble of joints in the road."""
    speed = 1.0 + 0.25 * b.x
    b.noise("car_interior", 1.0, 0.35, env=b.mod(0.15, 0.8, 1.0), tilt_db_oct=0.8 * b.x)
    b.engine("rotary/engine_idle", b.lv(0.3, 0.03), rpm=speed * 1.3)
    b.noise([(100, -40), (600, -26), (2000, -24), (6000, -36)], 0.12 * speed, 0.7, env=b.mod(0.2, 0.6, 1.0))
    for t in b.times(0.25 * speed, gap=1.5):
        b.tick(t, float(b.crng.uniform(60, 110)), 0.6, decay=0.05, noise=0.6)
        b.tick(t + 2.6 / (20 * speed), float(b.crng.uniform(60, 110)), 0.45, decay=0.05, noise=0.6)


def _underwater(b: Bed) -> None:
    """Under water: a low, muffled body of sound (fitted to 18 hydrophone recordings: flat to 500 Hz,
    a second bump at 1.5 kHz from the water's own noise, nothing much above 3 kHz), slow surges,
    bubbles rising now and then."""
    b.noise("underwater", 1.0, 0.5, env=b.mod(b.lv(0.1, 0.02), 0.55 - 0.1 * b.x, 1.0))
    b.noise([(30, -10), (60, 0), (150, -8), (400, -30)], b.lv(0.5, 0.12), 0.3, env=b.mod(0.07, 0.3, 1.0))
    for t in b.times(b.lv(0.12, 0.05), gap=3.0):
        b.burst("liquids/bubbles", t, float(b.crng.uniform(1.0, 3.0)), b.lv(1.0, 0.15), b.crng.uniform(-0.7, 0.7), lp=3000)


def _spaceship(b: Bed) -> None:
    """A spaceship (no real recording: designed, from what a ship would hold): life-support air through
    ducts (the HVAC spectrum), a reactor's low hum with a slow beat, machinery, servo whirs, hull creaks."""
    b.noise("hvac", 1.0, 0.6, env=b.mod(0.04, 0.85, 1.0))
    b.hum(41.0, (-2, -8, -6, -16, -14, -22), 0.35)
    b.hum(41.3, (-6, -12), 0.15)
    b.engine("rotary/motor_hum", b.lv(0.3, 0.06))
    for t in b.times(b.lv(0.05, 0.02), gap=6.0):
        b.burst("rotary/motor_hum", t, float(b.crng.uniform(0.8, 1.6)), 0.6, b.crng.uniform(-0.8, 0.8), rpm=1.6)
    for t in b.times(0.03, gap=10.0):
        b.role("metal_clang", t, 1.2, 0.35, b.crng.uniform(-0.8, 0.8), lp=1200, bus="wet")
    for t in b.times(b.lv(0.04, 0.02), gap=8.0):
        b.role("wood_creak", t, 1.0, 0.3, b.crng.uniform(-0.8, 0.8), lp=900, bus="wet")


def _desert_wind(b: Bed) -> None:
    """Wind over open sand (fitted to 187 wind recordings): gusts with long lulls, sand blown across
    the ground, nothing for the wind to whistle in."""
    gust = b.mod(b.lv(0.1, 0.02), 0.25 - 0.05 * b.x, 1.0) ** 1.5
    b.noise("wind", 1.0, 0.7, env=0.5 + 0.8 * gust)
    b.engine("air/wind", b.lv(0.5, 0.1), env=gust)
    b.engine("granular/sand", b.lv(0.15, 0.06), env=gust ** 2)


def _blizzard(b: Bed) -> None:
    """A blizzard (fitted to 71 snowstorm recordings): strong low wind that never lets up, a howl on the
    gusts, snow and ice grains driven against things."""
    gust = b.mod(b.lv(0.15, 0.03), 0.5 + 0.05 * b.x, 1.0)
    b.noise("blizzard", 1.0, 0.7, env=gust)
    b.engine("air/howl", b.lv(0.35, 0.08), env=gust ** 2)
    b.engine("air/wind", 0.4, env=gust)
    b.engine("granular/hail", b.lv(0.08, 0.04), env=gust ** 3)


def _cafe(b: Bed) -> None:
    """A café with no one talking: the room (fitted to the room-tone class; the café recordings all hold
    voices), the coffee machine's steam and grinder, cups set down, spoons, chairs, the door."""
    busy = max(0.15, 1.0 + 0.45 * b.x)
    b.noise("room_tone", 1.0, 0.6, env=b.mod(0.05, 0.85, 1.0))
    b.hum(50.0, (-12, -6, -16), 0.04)
    b.engine("granular/cutlery", 0.12 * busy, env=b.mod(0.1, 0.0, 1.0) ** 2)
    for t in b.times(0.6 * busy, gap=0.5):  # the café-objects class: 0.75 onsets/s
        r = b.crng.random()
        role = "cup_set_down" if r < 0.45 else "cutlery_clink" if r < 0.85 else "chair_scrape"
        b.role(role, t, 0.6 if role != "chair_scrape" else 1.0, float(b.crng.uniform(0.5, 1.6)),
               b.crng.uniform(-0.9, 0.9), lp=float(b.crng.uniform(3000, 8000)), bus="wet")
    for t in b.times(0.02 * busy, gap=20.0):
        b.burst("air/steam", t, float(b.crng.uniform(2.0, 4.0)), 0.9, b.crng.uniform(-0.6, 0.6), lp=6000, bus="wet")
    for t in b.times(0.012 * busy, gap=25.0):
        b.burst("rotary/motor_hum", t, float(b.crng.uniform(2.0, 4.0)), 0.6, b.crng.uniform(-0.6, 0.6), rpm=2.0,
                bus="wet")
    for t in b.times(0.01 * busy, gap=30.0):
        b.role("door_slam", t, 0.9, 0.4, b.crng.uniform(-0.9, 0.9), lp=2000, bus="wet")


def _kitchen(b: Bed) -> None:
    """A home kitchen (fitted to the kitchen ambience class): the fridge compressor's hum (fitted to the
    fridge recordings), a pan sizzling at the higher levels, a tap, chopping, cupboards, cutlery."""
    busy = max(0.15, 1.0 + 0.45 * b.x)
    b.noise("kitchen", 1.0, 0.5, env=b.mod(0.05, 0.85, 1.0))
    b.noise("fridge", 0.5, 0.3)
    b.hum(50.0, (-14, -4, -12, -16), 0.08)
    if b.x >= 0:
        b.engine("granular/frying", 0.15 + 0.12 * b.x, env=b.mod(0.05, 0.6, 1.0))
    for t in b.times(0.025 * busy, gap=12.0):
        b.burst("liquids/tap_running", t, float(b.crng.uniform(2.0, 5.0)), 0.9, b.crng.uniform(-0.5, 0.5), bus="wet")
    for t in b.times(0.05 * busy, gap=6.0, at_least=1 if b.x >= 0 else 0):
        b.role("chopping", t, float(b.crng.uniform(1.5, 3.0)), 1.0, b.crng.uniform(-0.4, 0.4), bus="wet")
    for t in b.times(0.2 * busy, gap=1.5):  # the kitchen class: 0.16-0.35 onsets/s
        role = str(b.crng.choice(["cabinet_close", "cutlery_clink", "cup_set_down"]))
        b.role(role, t, 0.6, float(b.crng.uniform(0.5, 1.4)), b.crng.uniform(-0.8, 0.8), lp=7000, bus="wet")


def _workshop(b: Bed) -> None:
    """A workshop (fitted to the power-tool / workshop class with the tools left out): the room and its
    extraction fan, then work at the bench: hammering, sawing by hand, a drill, metal set down."""
    busy = max(0.15, 1.0 + 0.45 * b.x)
    b.noise("workshop", 1.0, 0.6, env=b.mod(0.05, 0.85, 1.0))
    b.engine("rotary/fan", 0.3, rpm=0.8)
    for t in b.times(0.1 * busy, gap=4.0, at_least=1):
        b.role("hammer_nail", t, float(b.crng.uniform(1.0, 2.5)), float(b.crng.uniform(0.8, 1.6)),
               b.crng.uniform(-0.6, 0.6), bus="wet")
    for t in b.times(0.05 * busy, gap=8.0):
        b.role("hand_saw", t, float(b.crng.uniform(2.0, 4.0)), 0.9, b.crng.uniform(-0.6, 0.6), bus="wet")
    for t in b.times(0.03 * busy, gap=10.0, at_least=1 if b.x >= 1 else 0):
        b.burst("rotary/drill", t, float(b.crng.uniform(1.0, 2.5)), 0.9, b.crng.uniform(-0.6, 0.6), bus="wet")
    for t in b.times(0.12 * busy, gap=2.0):
        b.role(str(b.crng.choice(["metal_clang", "wood_creak", "cabinet_close"])), t, 0.8, 0.6,
               b.crng.uniform(-0.8, 0.8), lp=6000, bus="wet")


def _rail(b: Bed, speed: float, amp: float, f=(70, 140)) -> None:
    """Wheels over rail joints: a pair of knocks per bogie, at a period set by the speed."""
    period = 1.7 / speed  # one rail length (~25 m) at ~15 m/s, scaled
    gap = 0.12 / speed
    t = float(b.crng.uniform(0.0, period))
    while t < b.dur:
        fq = float(b.crng.uniform(*f))
        a = amp * float(b.crng.uniform(0.7, 1.1))
        b.tick(t, fq, a, decay=0.035, noise=0.8)
        b.tick(t + gap, fq * 1.05, 0.8 * a, decay=0.035, noise=0.8)
        t += period * float(b.crng.uniform(0.95, 1.05))


def _subway(b: Bed) -> None:
    """In a metro car (fitted to 10 metro recordings): the deep roar of the tunnel, the traction motors'
    whine, rail joints, the squeal of a curve, the doors; no announcement, no passengers talking."""
    speed = 1.0 + 0.2 * b.x
    b.noise("subway", 1.0, 0.5, env=b.mod(0.08, 0.75, 1.0))
    b.engine("rotary/motor_hum", b.lv(0.25, 0.05), rpm=1.4 * speed, env=b.mod(0.05, 0.5, 1.0))
    _rail(b, 1.15 * speed, 0.9)
    for t in b.times(b.lv(0.02, 0.01), gap=15.0):  # brakes on a curve: a short, band-limited squeal of steel
        b.tick(t, float(b.crng.uniform(2200, 3400)), 0.12, decay=0.08, pan=b.crng.uniform(-0.5, 0.5), noise=0.2)
    for t in b.times(0.012, gap=30.0):
        b.role("sliding_door", t, 1.5, 0.6, b.crng.uniform(-0.6, 0.6), lp=5000, bus="wet")


def _train_interior(b: Bed) -> None:
    """In a passenger train (fitted to 29 recordings in the carriage): the rolling rumble, the clack of
    the joints in pairs, the carriage creaking as it sways."""
    speed = 1.0 + 0.2 * b.x
    b.noise("train_interior", 1.0, 0.5, env=b.mod(0.06, 0.8, 1.0))
    b.noise([(30, -6), (60, 0), (120, -6), (300, -24)], 0.35, 0.3, env=b.mod(0.3, 0.6, 1.0))
    _rail(b, speed, 1.1, f=(55, 110))
    for t in b.times(0.05, gap=6.0):
        b.role(str(b.crng.choice(["wood_creak", "bed_creak"])), t, 1.0, 0.4, b.crng.uniform(-0.8, 0.8), lp=2500)


def _harbor(b: Bed) -> None:
    """A harbour (fitted to 9 harbour recordings, no gulls): water slapping on hulls and the quay wall,
    a moored boat's hull and lines creaking, metal on metal far off, an engine idling across the water."""
    rough = 1.0 + 0.3 * b.x
    b.noise("harbor", 1.0, 0.6, env=b.mod(0.2, 0.6, 1.0))
    b.noise("waves", 0.4 * rough, 0.7, env=b.mod(0.25, 0.2, 1.0) ** 2)
    b.engine("rotary/engine_idle", 0.12, rpm=0.8)
    for t in b.times(0.35 * rough, gap=1.0):
        b.role("splash", t, float(b.crng.uniform(0.4, 0.9)), float(b.crng.uniform(0.3, 0.9)),
               b.crng.uniform(-0.8, 0.8), lp=float(b.crng.uniform(1500, 4000)))
    for t in b.times(0.06, gap=5.0):
        b.role("wood_creak", t, float(b.crng.uniform(1.0, 2.0)), 0.6, b.crng.uniform(-0.8, 0.8), lp=3000)
    for t in b.times(0.015, gap=20.0):
        b.role("metal_clang", t, 1.2, 0.3, b.crng.uniform(-0.9, 0.9), lp=1500, bus="wet")


def _storm(b: Bed) -> None:
    """A thunderstorm (fitted to 206 thunderstorm recordings): heavy rain, wind in gusts, thunder at
    several distances. vhigh: denser rain, more thunder, closer."""
    b.noise("thunderstorm", 1.0, 0.7, env=b.mod(0.08, 0.7, 1.0))
    b.engine("granular/rain", b.lv(0.35, 0.06), density=float(np.clip(1.0 + 0.25 * b.x, 0.4, 1.6)))
    b.engine("air/wind", b.lv(0.3, 0.06), env=b.mod(0.1, 0.2, 1.0) ** 2)
    rate = 0.1 * (1.6 ** b.x)  # the fitted onset rate of the class is 0.18/s, rain drops included
    for t in b.times(rate, gap=5.0, at_least=1 if b.x <= 0 else int(b.x) + 1):
        near = float(b.crng.random()) < 0.15 + 0.1 * b.x
        b.role("thunder", t, float(b.crng.uniform(5.0, 8.0)), float(b.crng.uniform(2.0, 3.0) if near else
               b.crng.uniform(0.8, 1.6)), b.crng.uniform(-0.6, 0.6), lp=None if near else 900)


def _cave(b: Bed) -> None:
    """A cave (fitted to 15 cave recordings): air moving through it, low and still, water dripping into
    pools at a few places, each drip ringing in the rock. vhigh: wetter, more drips."""
    b.noise("cave", 1.0, 0.6, env=b.mod(0.03, 0.85, 1.0))
    b.noise([(30, 0), (60, -4), (200, -20), (600, -40)], 0.4, 0.4, env=b.mod(0.05, 0.6, 1.0))
    spots = [(float(b.crng.uniform(-0.8, 0.8)), float(b.crng.uniform(0.6, 2.5))) for _ in range(3)]
    for pan, period in spots:
        rate = (1.0 / period) * (1.4 ** b.x)
        for t in b.times(rate, gap=0.4):
            b.role("water_drop", t, 0.35, float(b.crng.uniform(0.6, 1.4)), pan, lp=6000, bus="wet")
    for t in b.times(0.02, gap=20.0):
        b.role("rock_fall", t, 1.0, 0.3, b.crng.uniform(-0.8, 0.8), lp=2500, bus="wet")


def _city_night(b: Bed) -> None:
    """A city at night (fitted to 9 night-street recordings, no voices, no dogs): the far, low traffic
    roar, a car passing now and then, a siren far off, a door, a shutter."""
    busy = max(0.2, 1.0 + 0.4 * b.x)
    b.noise("city_night", 1.0, 0.7, env=b.mod(0.05, 0.75, 1.0), tilt_db_oct=0.6 * b.x)  # busier: brighter roar
    b.hum(50.0, (-16, -8, -18), 0.03)
    for t in b.times(0.1 * busy, gap=4.0, at_least=1):  # the class: 0.14 onsets/s
        b.role("car_pass", t, float(b.crng.uniform(3.0, 5.0)), float(b.crng.uniform(0.6, 1.4)),
               b.crng.uniform(-0.7, 0.7), lp=float(b.crng.uniform(1500, 4000)))
    for t in b.times(0.008 * busy, gap=40.0):
        b.role("siren", t, float(b.crng.uniform(4.0, 6.0)), 0.3, b.crng.uniform(-0.9, 0.9), lp=1500)
    for t in b.times(0.01 * busy, gap=30.0):
        b.role("door_slam", t, 0.9, 0.3, b.crng.uniform(-0.9, 0.9), lp=1200, bus="wet")


def _campfire(b: Bed) -> None:
    """A campfire outdoors (fitted to 11 campfire recordings): the low breathing roar of the flames,
    crackles and pops, a log settling, a light wind in the open; no insects. vhigh: a bigger fire."""
    size = 1.0 + 0.3 * b.x
    b.noise("campfire", 1.0, 0.6, env=b.mod(0.4, 0.7, 1.0))
    # the fire engine's pops have a 33 dB crest: a thin layer of it, the crackle carried by the roles
    b.engine("granular/fire", b.lv(0.12, 0.02), density=float(np.clip(size, 0.4, 1.6)))
    b.noise("wind", 0.12, 0.8, env=b.mod(0.08, 0.0, 1.0) ** 2)
    for t in b.times(0.6 * size, gap=0.2):
        b.role("fire_crackle", t, 0.3, float(b.crng.uniform(0.5, 1.5)), b.crng.uniform(-0.4, 0.4))
    for t in b.times(0.02 * size, gap=15.0):
        b.role("branch_snap", t, 0.4, 0.8, b.crng.uniform(-0.3, 0.3), lp=4000)


# ev_gain=4: the event-balance sweep (scripts/beds_sweep.py, x0.5/1/2/4, 12 renders each) found these
# places closer to their real recordings with the events four times louder against the continuous layers
# (fused cafe 1.386 -> 1.165, kitchen 1.296 -> 1.242, workshop 1.215 -> 1.145, subway 0.800 -> 0.711,
# train_interior 0.833 -> 0.802, harbor 0.500 -> 0.466, city_night 0.796 -> 0.698, cave 0.808 -> 0.659
# with CLAP 0.42 -> 1.00, campfire 0.764 -> 0.722 with CLAP 0.33 -> 0.92, car_interior 0.810 -> 0.798).
# office_hvac got no closer (0.442 -> 0.455) and storm's peak sits near the knee: both stay at 1.
RECIPES = {
    "office_hvac": (_office_hvac, dict(rt=0.5, wet_gain=0.35)),
    "server_room": (_server_room, dict()),
    "airplane_cabin": (_airplane_cabin, dict()),
    "car_interior": (_car_interior, dict(ev_gain=4.0)),
    "underwater": (_underwater, dict()),
    "spaceship": (_spaceship, dict(rt=1.2, wet_gain=0.6, wet_lp=2000)),
    "desert_wind": (_desert_wind, dict()),
    "blizzard": (_blizzard, dict()),
    "cafe": (_cafe, dict(rt=0.7, wet_gain=0.45, ev_gain=4.0)),
    "kitchen": (_kitchen, dict(rt=0.45, wet_gain=0.35, ev_gain=4.0)),
    "workshop": (_workshop, dict(rt=0.8, wet_gain=0.45, ev_gain=4.0)),
    "subway": (_subway, dict(rt=0.6, wet_gain=0.4, ev_gain=4.0)),
    "train_interior": (_train_interior, dict(ev_gain=4.0)),
    "harbor": (_harbor, dict(rt=1.5, wet_gain=0.5, wet_lp=2500, ev_gain=4.0)),
    "storm": (_storm, dict()),
    "cave": (_cave, dict(rt=3.0, wet_gain=0.9, wet_lp=3500, ev_gain=4.0)),
    "city_night": (_city_night, dict(rt=1.2, wet_gain=0.4, wet_lp=2500, ev_gain=4.0)),
    "campfire": (_campfire, dict(ev_gain=4.0)),
}

# What each recipe may use (the test holds every render to it).
SOURCES = {
    "office_hvac": {"noise", "hum", "engine:rotary/fan", "engine:granular/keyboard", "role:mouse_click",
                    "role:paper_rustle", "role:chair_scrape", "role:cabinet_close", "role:door_slam"},
    "server_room": {"noise", "hum", "tick", "engine:rotary/fan"},
    "airplane_cabin": {"noise", "engine:rotary/motor_hum", "role:cabinet_close", "role:bed_creak"},
    "car_interior": {"noise", "tick", "engine:rotary/engine_idle"},
    "underwater": {"noise", "engine:liquids/bubbles"},
    "spaceship": {"noise", "hum", "engine:rotary/motor_hum", "role:metal_clang", "role:wood_creak"},
    "desert_wind": {"noise", "engine:air/wind", "engine:granular/sand"},
    "blizzard": {"noise", "engine:air/howl", "engine:air/wind", "engine:granular/hail"},
    "cafe": {"noise", "hum", "engine:granular/cutlery", "role:cup_set_down", "role:cutlery_clink",
             "role:chair_scrape", "engine:air/steam", "engine:rotary/motor_hum", "role:door_slam"},
    "kitchen": {"noise", "hum", "engine:granular/frying", "engine:liquids/tap_running", "role:chopping",
                "role:cabinet_close", "role:cutlery_clink", "role:cup_set_down"},
    "workshop": {"noise", "engine:rotary/fan", "role:hammer_nail", "role:hand_saw", "engine:rotary/drill",
                 "role:metal_clang", "role:wood_creak", "role:cabinet_close"},
    "subway": {"noise", "tick", "engine:rotary/motor_hum", "role:sliding_door"},
    "train_interior": {"noise", "tick", "role:wood_creak", "role:bed_creak"},
    "harbor": {"noise", "engine:rotary/engine_idle", "role:splash", "role:wood_creak", "role:metal_clang"},
    "storm": {"noise", "engine:granular/rain", "engine:air/wind", "role:thunder"},
    "cave": {"noise", "role:water_drop", "role:rock_fall"},
    "city_night": {"noise", "hum", "role:car_pass", "role:siren", "role:door_slam"},
    "campfire": {"noise", "engine:granular/fire", "role:fire_crackle", "role:branch_snap"},
}


def recipe_ref(name: str) -> str:
    """The resolver-table candidate of a bed recipe."""
    return f"beds/{name}"


def is_recipe(ref: str) -> bool:
    e, _, p = ref.partition("/")
    return e == "beds" and p in RECIPES


def build(name: str, n: int, sr: int, seed: int = 0, level: str | None = None, loop: bool = False) -> Bed:
    fn, fin = RECIPES[name]
    b = Bed(name, n, sr, seed, level, loop)
    fn(b)
    b.out = b.finish(**fin)
    return b


def render(name: str, n: int, sr: int, seed: int = 0, level: str | None = None, loop: bool = False) -> np.ndarray:
    """Bed `name`, (n, 2), base layer at `BED_RMS`, soft-capped at `CEIL`; no edge fades, no gain."""
    return build(name, n, sr, seed, level, loop).out
