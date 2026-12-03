"""Rooms and distance: one shared acoustic space per cue.

Every event of a cue is a point source at a distance and an azimuth from one
listener, in one space. The impulse response from source to the two ears is
built from the physical description of the space, in nine octave bands
(63 Hz - 16 kHz):

* **Rooms** (shoebox): the specular field by the image-source method (Allen &
  Berkley 1979) with per-surface octave-band absorption, a scattering
  coefficient that moves energy out of the specular images at every bounce,
  ISO 9613-1 air absorption and fractional-delay taps; the scattered field as
  Gaussian noise whose energy envelope is the diffuse-field decay
  ``4 pi c / V * exp(-13.8 t / T)`` (the image-source energy density of the
  same room) times the fraction ``1 - (1 - s)^(c t S / 4V)`` that scattering
  has taken from the images by time ``t``. Specular and diffuse parts
  therefore sum to the statistical decay at every instant: the echo density
  builds up as the images thin out, and there is no crossover point to hear.
  ``T`` per band is Eyring's formula with air absorption on the same surfaces.
* **Outdoors**: no shoebox. The ground reflection uses the spherical-wave
  reflection coefficient over an impedance plane (Delany & Bazley 1970
  impedance; Chien & Soroka 1975 / Attenborough ground-wave term), with the
  coherence loss of atmospheric turbulence (Daigle 1979). A street adds the
  images of two facades and a far cross-street wall (open sky, open end) and
  the energy the facades scatter; a forest adds one echo per trunk
  (geometrical reflection off a convex cylinder, Rayleigh roll-off below
  ``ka = 1``), the ISO 9613-2 foliage attenuation and a foliage-scattered
  field; an open field has the ground and nothing else.
* **The listener** is a rigid-sphere head (Brown & Duda 1998: Woodworth ITD
  and a one-pole/one-zero head shadow), diffuse-field equalised. The diffuse
  field reaches the ears with the interaural coherence of that sphere under
  waves from all directions (`coherence`): coherent at low frequencies,
  independent above about 1 kHz.
* **Distance** is geometry, not a curve: the direct sound falls as 1/r and
  loses highs to the air, the reverberant level stays (so the
  direct-to-reverberant ratio falls as the room dictates: critical distance
  ``sqrt(A / 16 pi)``), the first reflection closes in on the direct sound,
  and the source's own width shrinks with the angle it subtends.

Absorption coefficients are the published octave-band values (125 Hz - 4 kHz)
tabulated in Everest & Pohlmann, *Master Handbook of Acoustics* (appendix),
Egan, *Architectural Acoustics*, and Kuttruff, *Room Acoustics*; 63 Hz takes
the 125 Hz value and 8/16 kHz the 4 kHz value (air absorption dominates
there). Ground flow resistivities are from Embleton, Piercy & Daigle (1983).

numpy only: this module runs in Pyodide.
"""

from __future__ import annotations

import math
import zlib
from collections import OrderedDict

import numpy as np

SR = 48000
C = 343.2  # speed of sound at 20 C, m/s
NB = 9
FC = 62.5 * 2.0 ** np.arange(NB)  # octave-band centres, 63 Hz .. 16 kHz
LAT = 16  # samples before the direct sound's peak (room for the interpolation kernel)
HEAD_A = 0.0875  # head radius, m
REF_WIDTH = 0.5  # physical width of a source, m (for the side signal)
MIN_DISTANCE, MAX_DISTANCE = 0.25, 300.0
NO_SPACE = "none"
_LN1E6 = 6.0 * math.log(10.0)  # 13.8155: energy decay exponent of T60

# -- published absorption coefficients, 125 250 500 1k 2k 4k Hz ---------------
_MATERIALS = {
    "concrete": (0.01, 0.01, 0.02, 0.02, 0.02, 0.03),  # smooth, unpainted
    "concrete_rough": (0.02, 0.03, 0.03, 0.03, 0.04, 0.07),
    "brick": (0.03, 0.03, 0.03, 0.04, 0.05, 0.07),  # unglazed
    "plaster": (0.013, 0.015, 0.02, 0.03, 0.04, 0.05),  # on masonry
    "plasterboard": (0.29, 0.10, 0.05, 0.04, 0.07, 0.09),  # 13 mm on studs
    "tile": (0.01, 0.01, 0.01, 0.01, 0.02, 0.02),  # glazed tile, marble
    "stone": (0.02, 0.02, 0.03, 0.04, 0.05, 0.05),  # rough masonry
    "glass_window": (0.35, 0.25, 0.18, 0.12, 0.07, 0.04),
    "glass_plate": (0.18, 0.06, 0.04, 0.03, 0.02, 0.02),
    "wood_floor": (0.15, 0.11, 0.10, 0.07, 0.06, 0.07),
    "wood_panel": (0.28, 0.22, 0.17, 0.09, 0.10, 0.11),  # 10 mm plywood on battens
    "door": (0.14, 0.10, 0.06, 0.08, 0.10, 0.10),  # solid timber
    "vinyl": (0.02, 0.03, 0.03, 0.03, 0.03, 0.02),  # on concrete
    "carpet": (0.02, 0.06, 0.14, 0.37, 0.60, 0.65),  # heavy, on concrete
    "carpet_pad": (0.08, 0.24, 0.57, 0.69, 0.71, 0.73),  # on underlay
    "curtain": (0.14, 0.35, 0.55, 0.72, 0.70, 0.65),  # heavy velour, draped
    "upholstery": (0.19, 0.37, 0.56, 0.67, 0.61, 0.59),  # upholstered seats, empty
    "headliner": (0.10, 0.25, 0.50, 0.70, 0.80, 0.80),  # fabric on foam
    "rock": (0.02, 0.03, 0.04, 0.05, 0.05, 0.06),
    "gravel": (0.25, 0.60, 0.65, 0.70, 0.75, 0.80),  # loose, moist, 100 mm
    "water": (0.008, 0.008, 0.013, 0.015, 0.020, 0.025),
    "asphalt": (0.02, 0.03, 0.03, 0.03, 0.04, 0.07),
    "open": (1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
}


def _alpha(mix) -> np.ndarray:
    """Area-weighted absorption of a surface, in the nine bands."""
    if isinstance(mix, str):
        mix = ((mix, 1.0),)
    six = sum(f * np.asarray(_MATERIALS[m]) for m, f in mix) / sum(f for _, f in mix)
    return np.concatenate([six[:1], six, six[-1:], six[-1:]])


# Surfaces in the order x0, x1 (side walls), y0 (behind the listener), y1
# (ahead), floor, ceiling. `objects` are (material, m2) of furnishing that
# absorbs without being a wall. `scatter` is the scattering coefficient at
# 707 Hz (the convention of the ODEON guidelines); it rises with frequency as
# sqrt(f). `listener` is (x/W, y/L, ear height m); `src_h` the source height.
_PLASTER_ROOM = (("plasterboard", 0.75), ("glass_window", 0.10), ("door", 0.15))
SPACES: dict[str, dict] = {
    "closet": dict(
        kind="room", dims=(1.1, 1.7, 2.3), scatter=0.5, listener=(0.45, 0.25, 1.6), src_h=1.1,
        walls=((("plasterboard", 0.3), ("curtain", 0.7)),) * 2 + ("door", (("plasterboard", 0.4), ("curtain", 0.6)),
                                                                 "carpet_pad", "plasterboard"),
        objects=()),
    "bathroom": dict(
        kind="room", dims=(2.0, 2.7, 2.4), scatter=0.2, listener=(0.42, 0.25, 1.6), src_h=1.0,
        walls=((("tile", 0.9), ("glass_plate", 0.1)), "tile", (("tile", 0.55), ("door", 0.45)), "tile",
               "tile", "plasterboard"),
        objects=(("curtain", 1.6), ("upholstery", 0.6))),  # towels and bath mat; one person
    "kitchen": dict(
        kind="room", dims=(3.2, 4.2, 2.5), scatter=0.3, listener=(0.42, 0.22, 1.6), src_h=1.0,
        walls=((("plaster", 0.55), ("wood_panel", 0.45)), (("plaster", 0.6), ("glass_window", 0.4)),
               (("plaster", 0.7), ("door", 0.3)), (("plaster", 0.4), ("wood_panel", 0.6)), "vinyl", "plasterboard"),
        objects=(("upholstery", 5.0), ("wood_panel", 8.0))),  # chairs, two people, open shelves
    "living_room": dict(
        kind="room", dims=(4.6, 6.2, 2.6), scatter=0.35, listener=(0.42, 0.22, 1.2), src_h=1.0,
        walls=(_PLASTER_ROOM, (("plasterboard", 0.6), ("glass_window", 0.2), ("curtain", 0.2)), _PLASTER_ROOM,
               (("plasterboard", 0.7), ("wood_panel", 0.3)), (("wood_floor", 0.5), ("carpet_pad", 0.5)), "plasterboard"),
        objects=(("upholstery", 7.0),)),
    "corridor": dict(
        kind="room", dims=(1.8, 16.0, 2.6), scatter=0.12, listener=(0.45, 0.12, 1.6), src_h=1.0,
        walls=((("plaster", 0.85), ("door", 0.15)),) * 2 + ("door", "plaster", "vinyl", "plasterboard"),
        objects=()),
    "stairwell": dict(
        kind="room", dims=(2.8, 5.6, 13.0), scatter=0.5, listener=(0.42, 0.2, 1.6), src_h=1.0,
        walls=((("plaster", 0.88), ("plasterboard", 0.12)),) * 2 + ((("plaster", 0.9), ("door", 0.1)), (("plaster", 0.85), ("glass_plate", 0.15)),
               "concrete", "plaster"),
        objects=(("wood_panel", 30.0),)),  # stair flights, handrails, doors on the landings
    "hall": dict(
        kind="room", dims=(18.0, 30.0, 10.0), scatter=0.35, listener=(0.45, 0.2, 1.6), src_h=1.2,
        walls=((("plaster", 0.5), ("wood_panel", 0.5)),) * 4 + ("wood_floor", "plaster"),
        objects=(("upholstery", 420.0),)),  # the seating
    "cathedral": dict(
        kind="room", dims=(30.0, 84.0, 27.0), scatter=0.4, listener=(0.46, 0.18, 1.6), src_h=1.2,
        walls=((("stone", 0.88), ("glass_plate", 0.12)),) * 2 + ((("stone", 0.9), ("door", 0.1)), "stone",
                                                                "tile", "wood_panel"),  # a timber roof
        objects=(("wood_panel", 500.0), ("upholstery", 1400.0))),  # pews, hangings, a congregation
    "tunnel": dict(
        kind="room", dims=(9.0, 160.0, 6.0), scatter=0.2, listener=(0.4, 0.2, 1.6), src_h=1.0,
        walls=("concrete_rough", "concrete_rough", "open", "open", "asphalt", "concrete_rough"),
        objects=()),
    "cave": dict(
        kind="room", dims=(12.0, 22.0, 5.5), scatter=0.7, listener=(0.44, 0.2, 1.6), src_h=1.0,
        walls=("rock",) * 4 + ((("gravel", 0.55), ("water", 0.2), ("rock", 0.25)), "rock"),
        objects=()),
    "car": dict(
        kind="room", dims=(1.45, 2.6, 1.2), scatter=0.5, listener=(0.3, 0.42, 0.95), src_h=0.6,
        walls=((("glass_plate", 0.4), ("upholstery", 0.6)),) * 2 + ((("glass_plate", 0.5), ("upholstery", 0.5)),
                                                                   (("glass_plate", 0.6), ("vinyl", 0.4)),
                                                                   "carpet_pad", "headliner"),
        objects=(("upholstery", 4.5),)),  # the seats
    # A sound in the next room: the reverberant field of `source` reaches the
    # listener's room through a stud partition (mass law, see `_coupled_ir`).
    "next_room": dict(kind="coupled", source="living_room", receiver="living_room",
                      # (kg/m2, m2, TL ceiling dB): a double-plasterboard stud wall and a hollow door with its gaps
                      partition=((22.0, 9.4, 45.0), (7.0, 1.8, 28.0)), level_db=-12.0),
    # Outdoors. `sigma` is the ground's flow resistivity in kPa s/m2.
    "street": dict(
        kind="outdoor", sigma=20000.0, listener=(0.3, 0.17, 1.6), src_h=1.0, d0=5.0,
        canyon=dict(dims=(16.0, 72.0), scatter=0.4, far_wall=0.5,
                    walls=(("brick", 0.65), ("glass_window", 0.35)))),
    "forest": dict(
        kind="outdoor", sigma=50.0, listener=(0.0, 0.0, 1.6), src_h=1.0, d0=6.0,
        trees=dict(density=0.06, radius=150.0, trunk=(0.08, 0.25), bark=0.25, leaf=0.03)),
    "field": dict(kind="outdoor", sigma=200.0, listener=(0.0, 0.0, 1.6), src_h=1.0, d0=6.0),
    # No space, only a distance: free field (direct sound alone).
    "_free": dict(kind="outdoor", sigma=None, listener=(0.0, 0.0, 1.6), src_h=1.6, d0=1.0),
}
SPACE_NAMES = tuple(n for n in SPACES if not n.startswith("_"))
# ISO 9613-2 table A.1: attenuation through dense foliage, dB/m (63 Hz - 8 kHz;
# 16 kHz continues the trend). Applies to at most 200 m of path.
_FOLIAGE_DB_M = np.array([0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.09, 0.12, 0.15])
_N_IMAGES = 20000  # image sources per impulse response (sets the specular horizon)
MODAL_MAX = 300.0  # Hz: the modal model's upper limit (the mode count grows as f^3)
# A closed, rigid box holds the pressure of whatever volume is pushed into it:
# under its first mode the response to a source rises 12 dB per octave towards
# DC. No real room and no recording does that (light partitions move with the
# air, doors leak, microphones and recorders are high-passed at about 20 Hz),
# so the reflected field is taken through that high-pass. The direct sound is
# not: it is the dry sound, delayed and scaled.
RECEIVER_HP = 20.0


# -- air, head, bands ---------------------------------------------------------

def air_db_per_m(f, temp_c: float = 20.0, rh: float = 50.0, pa: float = 101.325):
    """Pure-tone atmospheric absorption, dB/m (ISO 9613-1:1993, eqs. 3-5)."""
    f = np.asarray(f, dtype=np.float64)
    t, t0, t01, pr = temp_c + 273.15, 293.15, 273.16, 101.325
    psat = pr * 10.0 ** (-6.8346 * (t01 / t) ** 1.261 + 4.6151)
    h = rh * psat / pa
    fro = pa / pr * (24.0 + 4.04e4 * h * (0.02 + h) / (0.391 + h))
    frn = pa / pr * (t / t0) ** -0.5 * (9.0 + 280.0 * h * math.exp(-4.170 * ((t / t0) ** (-1.0 / 3.0) - 1.0)))
    return 8.686 * f**2 * (
        1.84e-11 * (pr / pa) * (t / t0) ** 0.5
        + (t / t0) ** -2.5 * (0.01275 * math.exp(-2239.1 / t) / (fro + f**2 / fro)
                              + 0.1068 * math.exp(-3352.0 / t) / (frn + f**2 / frn))
    )


_AIR_B = air_db_per_m(FC)


def _head_mag2(f, cos_t):
    """|H|^2 of the Brown & Duda (1998) head-shadow filter; angle from the ear's axis."""
    theta = np.arccos(np.clip(cos_t, -1.0, 1.0))
    alpha = 1.05 + 0.95 * np.cos(theta * 1.2)  # alpha_min 0.1 at 150 degrees
    x = (np.pi * HEAD_A / C) * np.asarray(f)  # w / (2 w0), w0 = c / a
    return (1.0 + (alpha * x) ** 2) / (1.0 + x**2)


def _head_itd(cos_t):
    """Woodworth: arrival time at the ear relative to the head centre, s."""
    theta = np.arccos(np.clip(cos_t, -1.0, 1.0))
    return np.where(theta < np.pi / 2, -(HEAD_A / C) * np.cos(theta), (HEAD_A / C) * (theta - np.pi / 2))


def _diffuse_norm(f):
    """Mean of |H|^2 over all directions: the head's gain in a diffuse field."""
    th = (np.arange(90) + 0.5) * np.pi / 90
    w = np.sin(th) / np.sin(th).sum()
    return (_head_mag2(np.asarray(f)[..., None], np.cos(th)) * w).sum(axis=-1)


_HEAD_NORM_B = _diffuse_norm(FC)
_EARS = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])  # the listener faces +y


_COHERENCE: list = []


def coherence(f):
    """Interaural coherence of a diffuse field: of the pressures at the two ends
    of a diameter of a rigid sphere of the head's radius a, under plane waves
    from all directions.

    The pressure on the sphere at the angle theta from the wave's direction is
    p = x^-2 sum i^(m+1) (2m + 1) P_m(cos theta) / h_m'(x), x = ka (Morse &
    Ingard, Theoretical Acoustics, sec. 8.2). Averaged over all directions the
    products of two points an angle Theta apart keep, by the addition theorem
    of the Legendre polynomials, sum (2m + 1) P_m(cos Theta) / |h_m'|^2; for
    the two ears P_m(-1) = (-1)^m, so the coherence is
    sum (2m + 1) (-1)^m / |h_m'|^2 over sum (2m + 1) / |h_m'|^2. At low
    frequencies it is sin(kd) / (kd) with d = 3a (the sphere's low-frequency
    interaural delay is 3a / c); the first zero is at 598 Hz. Tabulated every
    25 Hz."""
    if not _COHERENCE:
        fg = 25.0 * np.arange(1, 961)
        x = 2.0 * np.pi * fg * HEAD_A / C
        h_prev = -1j * np.exp(1j * x) / x  # h_0
        h = -np.exp(1j * x) * (x + 1j) / x**2  # h_1
        num = den = 1.0 / np.abs(h) ** 2  # m = 0: h_0' = -h_1
        for m in range(1, int(x.max()) + 25):
            w = (2 * m + 1) * (1.0 / np.abs(h_prev - (m + 1.0) / x * h)) ** 2
            num, den = num + (-1.0) ** m * w, den + w
            h_prev, h = h, (2 * m + 1.0) / x * h - h_prev
        _COHERENCE.append((np.concatenate([[0.0], fg]), np.concatenate([[1.0], num / den])))
    return np.interp(np.abs(np.asarray(f, dtype=np.float64)), *_COHERENCE[0])


def _band_filters(nfft: int) -> np.ndarray:
    """Nine zero-phase octave bands that sum to one at every frequency."""
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    x = np.log2(np.maximum(f, 1e-3) / FC[0])
    h = np.cos(0.5 * np.pi * np.clip(x[None, :] - np.arange(NB)[:, None], -1.0, 1.0)) ** 2
    h[0, x < 0] = 1.0
    h[-1, x > NB - 1] = 1.0
    return h


def _pow2(n: int) -> int:
    return 1 << max(4, int(n - 1).bit_length())


def _fft_len(n: int, step: int) -> int:
    """The shortest transform of at least n samples that is `step` times a
    product of 2, 3 and 5 (as fast as a power of two, and up to half as long)."""
    m = -(-n // step)
    while True:
        k = m
        for p in (2, 3, 5):
            while k % p == 0:
                k //= p
        if k == 1:
            return m * step
        m += 1


def _interp_bands(f, values):
    """Band values -> a smooth curve over frequency (the same crossfade as the bands)."""
    x = np.clip(np.log2(np.maximum(f, 1e-3) / FC[0]), 0.0, NB - 1.0)
    i = np.minimum(x.astype(int), NB - 2)
    w = np.sin(0.5 * np.pi * (x - i)) ** 2
    return values[i] * (1.0 - w) + values[i + 1] * w


# -- room statistics ----------------------------------------------------------

def _seeded(name: str, seed: int, *extra: int) -> np.random.Generator:
    return np.random.default_rng([zlib.crc32(name.encode()), int(seed) & 0xFFFFFFFF, *extra])


def _room_dims(name: str, seed: int) -> np.ndarray:
    """The room, with one percent of geometry jitter from the seed."""
    return np.asarray(SPACES[name]["dims"]) * (1.0 + 0.01 * _seeded(name, seed, 1).uniform(-1, 1, 3))


def room_stats(name: str, seed: int = 0) -> dict:
    """Design figures of a room: volume, surface, T60 per band (Eyring + air)."""
    sp = SPACES[name]
    w, l, h = dims = _room_dims(name, seed)
    areas = np.array([l * h, l * h, w * h, w * h, w * l, w * l])
    alpha = np.stack([_alpha(m) for m in sp["walls"]])
    v, s = float(w * l * h), float(areas.sum())
    a_surf = areas @ alpha + sum(a * _alpha(m) for m, a in sp["objects"])
    abar = np.clip(a_surf / s, 1e-4, 0.98)
    # Furnishing stands in front of the surfaces: the images lose its share at every bounce.
    alpha_img = np.clip(alpha + (a_surf - areas @ alpha)[None, :] / s, 0.0, 0.995)
    m_air = _AIR_B * math.log(10.0) / 10.0  # energy attenuation, 1/m
    a_eyr = -s * np.log(1.0 - abar) + 4.0 * m_air * v
    t60 = 4.0 * _LN1E6 / C * v / a_eyr
    sc = np.clip(sp["scatter"] * np.sqrt(FC / 707.0), 0.02, 0.95)
    rc = np.sqrt(a_eyr / (16.0 * np.pi))
    # Specular horizon: the radius that holds _N_IMAGES images, at most 1 s.
    t_ism = min(1.0, (3.0 * v * _N_IMAGES / (4.0 * np.pi)) ** (1.0 / 3.0) / C)
    # Below the Schroeder frequency 2000 sqrt(T / V) the field is a handful of modes, not a
    # diffuse one: the tail there is the modal sum (`_low_field`). Not for an enclosure
    # with an open side (its modes are not those of a closed box), and at most MODAL_MAX Hz.
    fx = min(2000.0 * math.sqrt(float(t60[0]) / v), MODAL_MAX)
    if float(alpha[:, 0].max()) > 0.6 or fx < 25.0:
        fx = 0.0
    return dict(dims=dims, areas=areas, alpha=alpha, alpha_img=alpha_img, V=v, S=s, A=a_eyr, abar=abar, t60=t60,
                t60_sabine=4.0 * _LN1E6 / C * v / (a_surf + 4.0 * m_air * v), scatter=sc, rc=rc, fx=fx,
                mfp=4.0 * v / s, t_ism=t_ism,
                # Mixing time: the later of the two published estimates, 20 V/S + 12 ms (Lindau,
                # Kosanke & Weinzierl 2012) and sqrt(V) ms (Polack 1993).
                t_mix=max(0.020 * v / s + 0.012, 1e-3 * math.sqrt(v)))


def default_distance(name: str) -> float:
    """Where a source sits when the Spec gives no distance: twice the critical
    distance at 1 kHz indoors (direct sound 6 dB under the room) and at least
    a metre, as far as the room allows. The direct sound has unit gain there."""
    sp = SPACES[name]
    if sp["kind"] == "coupled":
        return 3.0
    if sp["kind"] == "outdoor":
        return float(sp["d0"])
    st = room_stats(name, 0)
    fy = sp["listener"][1]
    reach = (1.0 - fy) * sp["dims"][1] - 0.3
    return float(f"{min(max(2.0 * st['rc'][4], 1.0), 0.6 * reach):.2g}")


def _specular_taper(t, t_ism):
    """Energy weight of the images near the specular horizon (1 -> 0)."""
    return np.cos(0.5 * np.pi * np.clip((t / t_ism - 0.7) / 0.3, 0.0, 1.0)) ** 2


def diffuse_envelope(st: dict, t) -> np.ndarray:
    """Energy per second of the scattered field at time t after emission, per band.

    Unit: pressure squared of a source whose direct sound is 1/r.
    """
    t = np.asarray(t, dtype=np.float64)[None, :]
    total = 4.0 * np.pi * C / st["V"] * np.exp(-_LN1E6 * t / st["t60"][:, None])
    spec = (1.0 - st["scatter"][:, None]) ** (C * t / st["mfp"]) * _specular_taper(t, st["t_ism"])
    return total * (1.0 - spec)


def drr_theory(name: str, distance: float, seed: int = 0, gap: float = 0.0, floor=0.0) -> np.ndarray:
    """Direct-to-reverberant ratio per band, dB: Barron & Lee's (1988) revised
    theory. The reflected energy is the diffuse decay integrated from the
    arrival of the direct sound (plus `gap`, the wait for the first reflection).

    `floor` adds one reflection the statistics cannot know: the specular floor
    bounce, as its energy over the direct sound's. Close to a source in a large
    room it is the reverberant energy (a source 1 m away in a cathedral: the
    diffuse field is 16 dB down, the floor bounce 10)."""
    st = room_stats(name, seed)
    t0 = distance / C + gap
    refl = 16.0 * np.pi / st["A"] * np.exp(-_LN1E6 * t0 / st["t60"])
    direct = 10.0 ** (-_AIR_B * distance / 10.0) / distance**2
    return 10.0 * np.log10(direct / (refl + direct * floor))


# -- the diffuse field --------------------------------------------------------

def _stat_weight(f, fx: float) -> np.ndarray:
    """Energy share of the statistical field at frequency f: 0 under fx / sqrt(2),
    1 over fx sqrt(2). The modal sum takes the rest."""
    if fx <= 0.0:
        return np.ones_like(np.asarray(f, dtype=np.float64))
    x = np.clip(np.log2(np.maximum(np.asarray(f, dtype=np.float64), 1e-3) / fx) + 0.5, 0.0, 1.0)
    return np.sin(0.5 * np.pi * x) ** 2


def _band_noise(name: str, seed: int, n: int, fx: float = 0.0) -> np.ndarray:
    """One Gaussian noise per ear, split into the nine bands: (2, NB, n).

    The two ears share the noise as far as `coherence` says, and all bands of
    an ear are cut from the same noise, so their sum is spectrally flat."""
    nfft = _pow2(n)
    rng = _seeded(name, seed, 2)
    n1 = np.fft.rfft(rng.standard_normal(nfft))
    n2 = np.fft.rfft(rng.standard_normal(nfft))
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    g = coherence(f)
    hp = f**2 / (f**2 + 30.0**2)  # nothing radiates at DC
    bands = _band_filters(nfft) * hp * np.sqrt(_stat_weight(f, fx))
    # Symmetric mix: both ears get the same spectrum and the coherence g.
    a, b = np.sqrt(0.5 * (1.0 + g)), np.sqrt(0.5 * (1.0 - g))
    out = np.empty((2, NB, n), dtype=np.float32)
    for e, w in enumerate((a * n1 + b * n2, a * n1 - b * n2)):
        for k in range(NB):
            out[e, k] = np.fft.irfft(w * bands[k], nfft)[:n]
    return out


_LATE: OrderedDict = OrderedDict()
_IRS: OrderedDict = OrderedDict()


def _cached(cache: OrderedDict, key, build, size: int):
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    val = cache[key] = build()
    while len(cache) > size:
        cache.popitem(last=False)
    return val


def _late_field(name: str, seed: int) -> np.ndarray:
    """The room's scattered field on the room's clock (t = 0 at emission), (n, 2)."""

    def build():
        st = room_stats(name, seed)
        # Ring down 75 dB in the mid bands; the slow low bands decide the length.
        n = int(min(12.0, 1.25 * float(st["t60"][:6].max()) + 0.05) * SR)
        env = np.sqrt(diffuse_envelope(st, np.arange(n) / SR) / SR)
        k = int(0.08 * n)
        env[:, n - k:] *= np.cos(0.5 * np.pi * np.arange(k) / k) ** 2
        noise = _band_noise(name, seed, n, st["fx"])
        return np.stack([(env * noise[e]).sum(axis=0) for e in range(2)], axis=1)

    return _cached(_LATE, (name, seed), build, 3)


# -- below the Schroeder frequency: the modes of the room -------------------------

def room_modes(st: dict, fmax: float):
    """Modes of the rigid shoebox under `fmax`: indices (m, 3), frequencies (Hz)
    and damping constants delta (1/s; the amplitude decays as exp(-delta t)).

    f = c/2 sqrt((nx/Lx)^2 + (ny/Ly)^2 + (nz/Lz)^2). A mode loses energy to a
    wall in proportion to its mean square pressure on it: twice the volume
    mean on the walls it bounces between, once on the walls it runs along
    (index 0 on that axis). With the absorption exponent a = -ln(1 - alpha)
    of each wall the loss of a mode is proportional to sum(eps_i S_i a_i),
    eps = 2 or 1: an axial mode between two hard walls rings longer than an
    oblique one (Morse & Bolt 1944; Kuttruff, Room Acoustics, sec. 3.2 - 3.3).

    The coefficients of the walls are random-incidence figures, measured as
    the decay of a band, so they fix the decay of a band and not of one mode:
    the modes within half an octave of a mode share the design decay
    (delta = 6.91 / T) out between them in those proportions, so that their
    mean decay time is the design's. A room with one kind of mode in a band
    (the first axial mode of a closet) decays there as designed."""
    dims = np.asarray(st["dims"], dtype=np.float64)
    top = [int(2.0 * fmax * d / C) + 1 for d in dims]
    idx = np.stack(np.meshgrid(*[np.arange(t + 1) for t in top], indexing="ij"), axis=-1).reshape(-1, 3)
    f = 0.5 * C * np.sqrt(((idx / dims) ** 2).sum(axis=1))
    keep = (f > 0.0) & (f < fmax)
    idx, f = idx[keep], f[keep]
    order = np.argsort(f, kind="stable")
    idx, f = idx[order], f[order]
    a = np.stack([_interp_bands(f, -np.log(1.0 - st["alpha_img"][i])) for i in range(6)], axis=1)  # (m, 6)
    eps = np.repeat(np.where(idx > 0, 2.0, 1.0), 2, axis=1)  # walls x0 x1 y0 y1 z0 z1
    loss = (eps * a * st["areas"][None, :]).sum(axis=1) / np.maximum(2.0 * (a * st["areas"][None, :]).sum(axis=1), 1e-12)
    # Mean decay time (1 / loss) of the neighbours, half an octave either way.
    cum = np.concatenate([[0.0], np.cumsum(1.0 / loss)])
    lo, hi = np.searchsorted(f, f / math.sqrt(2.0), "left"), np.searchsorted(f, f * math.sqrt(2.0), "right")
    share = loss * (cum[hi] - cum[lo]) / (hi - lo)
    delta = 0.5 * _LN1E6 * _interp_bands(f, 1.0 / st["t60"]) * share
    return idx, f, delta


def _decay_trim(st: dict, f: np.ndarray, delta: np.ndarray, power: np.ndarray, rest: dict, aim: np.ndarray):
    """Per mode, the factor on its damping that puts the reverberation time of
    each octave band (T20: the slope of the backward-integrated decay from -5
    to -25 dB, as it is measured) on `aim` (s per band); and, per band,
    whether the modes decide its decay at all (`held`) and whether they are
    at the end of their range (`full`).

    A few modes of different damping do not decay as one exponential: the
    slow ones are what is left at -25 dB, and a band measured that way rings
    longer than the mean of its modes; and the modes are not alone in the
    band: the images under them add in phase at these wavelengths and carry
    more than their statistical share. So the band is the response itself:
    `rest` is everything but the modes (images and statistical field of this
    source and listener behind the direct sound from the default distance:
    `energy` per sample and band in blocks at the room times `t`, with `gain`
    the squared weight of the modal sum there); a band with `aim` 0 is left
    alone; `power` is the
    squared amplitude of each mode at this source and these ears. The modes
    of the band being fitted go in as sixteen groups of like damping."""
    inside = [(f >= FC[b] / math.sqrt(2.0)) & (f < FC[b] * math.sqrt(2.0)) & (power > 0.0) for b in range(NB)]
    # A band centred over the crossover is the statistical field's: its few modes keep their damping.
    have = [b for b in range(NB) if inside[b].any() and FC[b] < st["fx"] * math.sqrt(2.0) and aim[b] > 0.0]
    km = np.ones_like(delta)
    held, full = np.zeros(NB, dtype=bool), np.zeros(NB, dtype=bool)
    t_all = rest["t"]
    pre = {}
    for b in have:
        g = _octave_gain(f, FC[b]) ** 2 * power
        m = int(np.searchsorted(t_all - t_all[0], 2.0 * float(st["t60"][b]))) + 1
        t = t_all[:m]
        spec = (1.0 - float(st["scatter"][b])) ** (C * t / st["mfp"]) * _specular_taper(t, st["t_ism"])
        ins = np.flatnonzero(inside[b] & (g > 0.0))
        ins = ins[np.argsort(delta[ins], kind="stable")]
        groups = np.array_split(ins, min(16, len(ins)))
        gi = np.array([g[p].sum() for p in groups])
        di = np.array([(g[p] * delta[p]).sum() for p in groups]) / gi
        # A mode of amplitude w per sample carries w^2 / 2 per sample.
        pre[b] = dict(g=g, out=np.flatnonzero(~inside[b] & (g > 0.0)), t=t, gi=gi, dt=-2.0 * di[:, None] * t[None, :],
                      w=0.5 * (1.0 - spec) * rest["gain"][: len(t)], base=rest["energy"][b, : len(t)])

    def t20(b, k):
        p = pre[b]
        return _blocks_t20(p["fixed"] + (p["gi"] @ np.exp(k * p["dt"])) * p["w"], rest["hop"], b)

    # Twice over the bands, low to high: the skirts of a band reach its neighbours.
    for _ in range(2):
        for b in have:
            p = pre[b]
            o = p["out"]
            p["fixed"] = p["base"] + (p["g"][o] @ np.exp(-2.0 * (km[o] * delta[o])[:, None] * p["t"][None, :])) * p["w"]
            lo, hi = TRIM_RANGE
            # Where the modes do not decide the decay of the band (one mode
            # under the images of a closet at 63 Hz) they keep their damping.
            t_hi, t_lo = t20(b, hi), t20(b, lo)
            if not 0.0 < t_hi < t_lo / 1.15:
                km[inside[b]], held[b], full[b] = 1.0, False, False
                continue
            held[b], full[b] = True, not t_hi < aim[b] < t_lo
            if full[b]:  # as far as the modes can take it
                km[inside[b]] = hi if aim[b] <= t_hi else lo
                continue
            lo, hi = math.log(lo), math.log(hi)
            for _ in range(8):  # the decay time falls as the damping rises
                if t20(b, math.exp(0.5 * (lo + hi))) > aim[b]:
                    lo = 0.5 * (lo + hi)
                else:
                    hi = 0.5 * (lo + hi)
            km[inside[b]] = math.exp(0.5 * (lo + hi))
    return km, held, full


TRIM_RANGE = (0.4, 4.0)  # factor on the damping of a mode
TRIM_TRIALS = 4  # the decay under the crossover is measured four times and corrected up to three
OCTAVE_RING = 16.7  # T20 of the measuring octave's own response, times its centre frequency
BAND_TRIM = (-0.3, 1.5)  # extra decay of what is not modal in a band, in units of its design decay
LOW_DEC = 32  # the response under the crossover is worked on at SR / 32: the modes end by 424 Hz


def _design_t20(t60: np.ndarray, b: int) -> float:
    """The designed decay of octave band b as a measurement sees it: the room is
    designed at the band centres with a crossfade between them (`_band_filters`),
    so an octave holds a mixture of its neighbours' decays wherever the
    reverberation time changes with frequency. The T20 of that mixture."""
    f = FC[b] * 2.0 ** np.linspace(-0.6, 0.6, 97)
    x = np.log2(f / FC[0])
    hk = np.cos(0.5 * np.pi * np.clip(x[None, :] - np.arange(NB)[:, None], -1.0, 1.0)) ** 2
    hk[0, x < 0] = 1.0
    hk[-1, x > NB - 1] = 1.0
    used = hk.max(axis=1) > 0.0
    t = np.linspace(0.0, 1.6 * float(t60[used].max()), 1500)
    amp = np.einsum("kf,kt->ft", hk[used], np.exp(-0.5 * _LN1E6 * t[None, :] / t60[used, None]))
    e = (_octave_gain(f, FC[b]) ** 2 * f) @ amp**2  # f: the grid is logarithmic
    edc = np.cumsum(e[::-1])[::-1]
    db = 10.0 * np.log10(edc / edc[0] + 1e-30)
    i0, i1 = int(np.argmax(db <= -5.0)), int(np.argmax(db <= -25.0))
    return float(-60.0 / np.polyfit(t[i0:i1], db[i0:i1], 1)[0])


def _blocks_t20(energy: np.ndarray, hop: int, b: int) -> float:
    """T20 of a band from its energy per sample in blocks of `hop` samples
    (the direct sound in the first of them); 0 if the decay is too short to
    tell."""
    edc = np.cumsum(energy[::-1])[::-1]
    db = 10.0 * np.log10(edc / edc[0] + 1e-30)
    i0, i1 = int(np.argmax(db <= -5.0)), int(np.argmax(db <= -25.0))
    if i1 <= i0 + 4:
        return 0.0
    x = np.arange(i0, i1) - 0.5 * (i0 + i1 - 1)
    y = db[i0:i1]
    slope = float((x * (y - y.mean())).sum() / (x * x).sum()) * SR / hop  # dB per second
    return -60.0 / slope if slope < 0.0 else 0.0


def _octave_gain(f, fc: float) -> np.ndarray:
    """An octave band for measuring: flat inside, raised-cosine skirts a sixth of
    an octave wide (a sharper edge rings longer than a small room does)."""
    f = np.maximum(np.asarray(f, dtype=np.float64), 1e-9)
    edge = 2.0 ** (1.0 / 12.0)
    up = np.clip(np.log(f * edge * math.sqrt(2.0) / fc) / np.log(edge * edge), 0.0, 1.0)
    dn = np.clip(np.log(fc * math.sqrt(2.0) * edge / f) / np.log(edge * edge), 0.0, 1.0)
    return np.sin(0.5 * np.pi * up) * np.sin(0.5 * np.pi * dn)


def _modes_at(st: dict, src: np.ndarray, ears: np.ndarray, t: np.ndarray, env: np.ndarray) -> dict:
    """The modes under the crossover for one source and two ears, ready to be
    summed at the times `t` (s after emission) under the envelope `env`:
    frequencies `f`, dampings `delta`, mean squared amplitudes `power`, and
    their undamped sum per ear on a `ladder` of dampings (`rungs`).

    For a source whose direct sound is d0 / r the Green's function of the
    closed room is 4 pi d0 c^2 / V * sum psi_n(s) psi_n(r) / Lambda_n *
    exp(-delta_n t) sin(w_n t) / w_n, psi = product of cos(n pi x / L),
    Lambda = the mean of psi^2 (Morse & Ingard, Theoretical Acoustics,
    sec. 9.4). The uniform mode n = 0 (the pressure a sealed, rigid box would
    hold) is left out: see `RECEIVER_HP`. The sum is weighted in time like the
    scattered field (it takes over as the images are tapered out) and in
    frequency against the statistical field. A mode with a node at the source
    or the ears, 40 dB under the mean of its neighbours, is left out."""
    idx, f, delta = room_modes(st, st["fx"] * math.sqrt(2.0))
    dims = np.asarray(st["dims"], dtype=np.float64)
    lam = np.prod(np.where(idx > 0, 0.5, 1.0), axis=1)
    psi_s = np.prod(np.cos(np.pi * idx * (src / dims)[None, :]), axis=1)
    wgt = 4.0 * np.pi * C * C / (st["V"] * SR) * psi_s / lam * np.sqrt(1.0 - _stat_weight(f, st["fx"])) / (2.0 * np.pi * f)
    amp = wgt[None, :] * np.stack([np.prod(np.cos(np.pi * idx * (ears[e] / dims)[None, :]), axis=1) for e in range(2)])
    power = (amp * amp).mean(axis=0)
    cum = np.concatenate([[0.0], np.cumsum(power)])
    lo, hi = np.searchsorted(f, f / math.sqrt(2.0), "left"), np.searchsorted(f, f * math.sqrt(2.0), "right")
    keep = power > MODE_FLOOR * (cum[hi] - cum[lo]) / np.maximum(hi - lo, 1)
    f, delta, amp, power = f[keep], delta[keep], amp[:, keep], power[keep]
    # By octave, and in it by damping: the modes of an octave are summed, undamped, onto a ladder
    # of dampings (each mode shared between the two rungs around its own, a straight line in
    # between: within 5e-4 of its amplitude), and the ladder is damped when the sum is asked for.
    octave = np.floor(np.log2(f / FC[0]) + 0.5).astype(int)
    order = np.lexsort((delta, octave))
    f, delta, amp, power, octave = f[order], delta[order], amp[:, order], power[order], octave[order]
    rung = np.zeros(len(f), dtype=int)  # the rung under each mode
    part = np.zeros(len(f))  # how much of the mode goes to the rung over it
    rungs, lead = [], []  # damping of each rung; a mode of its octave
    for g in np.unique(octave):
        sel = np.flatnonzero(octave == g)
        lo = float(delta[sel[0]])
        hi = max(float(delta[sel[-1]]), lo * DAMP_STEP)
        k = int(math.ceil(math.log(hi / lo) / math.log(DAMP_STEP) - 1e-9))
        lv = lo * (hi / lo) ** (np.arange(k + 1) / k)
        i = np.clip(np.searchsorted(lv, delta[sel], "right") - 1, 0, k - 1)
        rung[sel] = len(rungs) + i
        part[sel] = np.clip((delta[sel] - lv[i]) / (lv[i + 1] - lv[i]), 0.0, 1.0)
        rungs += lv.tolist()
        lead += [int(sel[0])] * (k + 1)
    sc = np.log(1.0 - np.clip(_interp_bands(f, st["scatter"]), 0.0, 0.95)) * C / st["mfp"]
    # The weight in time depends on the mode through its scattering only: on 33 values of it, and
    # between them a straight line (within 1e-4 of the weight itself).
    lv = np.linspace(float(sc.min()), float(sc.max()) + 1e-9, 33) if len(sc) else np.zeros(33)
    wl = (np.sqrt(1.0 - np.exp(lv[:, None] * t[None, :]) * _specular_taper(t, st["t_ism"])[None, :]) * env[None, :]).astype(np.float32)
    pos = (sc - lv[0]) / (lv[1] - lv[0])
    i0 = np.clip(pos.astype(int), 0, 31)
    w1 = (pos - i0).astype(np.float32)[:, None]
    a32 = amp.astype(np.float32)
    up = part.astype(np.float32)
    ladder = np.zeros((len(rungs), 2, len(t)), dtype=np.float32)
    for r in np.unique(rung):
        sel = np.flatnonzero(rung == r)
        for i in range(0, len(sel), 128):
            j = sel[i : i + 128]
            ph = np.outer(f[j], t)  # in double: the phase runs to thousands of cycles
            ph -= np.rint(ph)
            s = ph.astype(np.float32)
            s *= np.float32(2.0 * np.pi)
            np.sin(s, out=s)
            s *= wl[i0[j]] * (1.0 - w1[j]) + wl[i0[j] + 1] * w1[j]
            both = np.concatenate([a32[:, j] * (1.0 - up[j]), a32[:, j] * up[j]]) @ s
            ladder[r] += both[:2]
            ladder[r + 1] += both[2:]
    return dict(f=f, delta=delta, power=power, t=t.astype(np.float32), ladder=ladder,
                rungs=np.array(rungs), lead=np.array(lead, dtype=int))


MODE_FLOOR = 1e-4  # power of a mode re the mean of the modes within half an octave: under it, left out


DAMP_STEP = 1.08  # from one damping to the next on the ladder the modes of an octave are summed on


def _modal_sum(md: dict, km: np.ndarray) -> np.ndarray:
    """The modes of `_modes_at` summed, (len(t), 2), their dampings times `km`
    (per mode, one value through an octave)."""
    if not len(md["rungs"]):
        return np.zeros((len(md["t"]), 2))
    d = (md["rungs"] * km[md["lead"]]).astype(np.float32)
    return np.einsum("rt,ret->te", np.exp(-d[:, None] * md["t"][None, :]), md["ladder"]).astype(np.float64)


def _low_field(st: dict, base: np.ndarray, nl: int, n: int, off: int, d0: float, ramp: np.ndarray,
               src: np.ndarray, ears: np.ndarray) -> np.ndarray:
    """What is added to the response under the crossover, at SR / LOW_DEC, (nl, 2):
    the modal sum, and a correction to the decay of the lowest bands.

    `base` is the spectrum of the reflected field without the modes at that
    rate. The decay of each low octave is measured as a reverberation time is
    (T20 behind the direct sound) and brought to the design in `TRIM_TRIALS`
    rounds: where the modes decide it, by their damping (`_decay_trim`: its
    model takes the modes of a band for incoherent, which the few of a small
    room are not, so its aim is corrected); where they do not, or not far
    enough (a closet at 63 Hz: reflections between hard walls that outlast
    the design before any mode is heard; a hall, whose 63 Hz octave is all
    images and statistical field), by an exponential on everything else in
    that band, exp(-gamma t) from the direct sound on, gamma within
    `BAND_TRIM`. A step of gamma that leaves the band further from the
    design than it was is taken back, and of the rounds the one that
    measures nearest the design is kept (no round is trusted unmeasured)."""
    ml = (n + LOW_DEC - 1) // LOW_DEC
    low = [b for b in range(NB) if FC[b] < st["fx"] * math.sqrt(2.0)]
    trim = sorted({0} | {b for b in low if b < 3})
    cal = sorted(set(low) | set(trim))
    want = {b: _design_t20(st["t60"], b) for b in cal}
    hop_l = max(1, ml // 500)
    nb, hop = ml // hop_l, hop_l * LOW_DEC
    fr = np.fft.rfftfreq(nl, LOW_DEC / SR)
    filt = {b: _octave_gain(fr, FC[b])[:, None] for b in cal}

    # ... behind the direct sound from the default distance (unit gain), which rings in the octave too.
    front = np.exp(-2j * np.pi * fr * LAT / SR)[:, None] / LOW_DEC
    # The reflected field as it leaves: the receiver's high-pass turns it by 80 to 40 degrees
    # across the 63 Hz octave against the direct sound, and their sum is what is measured.
    hp = receiver_hp(fr)[:, None]

    def energy(spec):
        out = np.zeros((NB, nb))
        for b in cal:
            y = np.fft.irfft((spec * hp + front) * filt[b], nl, axis=0)[: nb * hop_l]
            out[b] = (y * y).mean(axis=1).reshape(nb, hop_l).mean(axis=1)
        return out

    # The design bands of the reflected field (`_band_filters`), each on its own.
    x = np.log2(np.maximum(fr, 1e-3) / FC[0])
    piece = {}
    for b in trim:
        h = np.cos(0.5 * np.pi * np.clip(x - b, -1.0, 1.0)) ** 2
        if b == 0:
            h[x < 0] = 1.0
        piece[b] = np.fft.irfft(base * h[:, None], nl, axis=0)[:ml]
    ramp_l = np.zeros(ml)
    ramp_l[: len(ramp[::LOW_DEC])] = ramp[::LOW_DEC]
    tau = np.maximum(np.arange(ml) * LOW_DEC - LAT, 0) / SR  # since the direct sound
    md, rest = None, {}
    if st["fx"] > 0.0:
        k = max(2, int(0.08 * ml))
        env = d0 * ramp_l
        env[ml - k:] *= np.cos(0.5 * np.pi * np.arange(k) / k) ** 2
        md = _modes_at(st, src, ears, (off + np.arange(ml) * LOW_DEC) / SR, env)
        rest = dict(hop=hop, t=(off + (np.arange(nb) + 0.5) * hop) / SR,
                    gain=d0 * d0 * (ramp_l[: nb * hop_l] ** 2).reshape(nb, hop_l).mean(axis=1))
    gam = {b: 0.0 for b in trim}
    last = {}  # band -> (gamma, error, 1 / T20) before its latest step
    aim = np.array(st["t60"], dtype=np.float64)
    for b in cal:
        aim[b] = want[b]
    # An octave whose own ringing outlasts the room's decay (63 Hz in a closet or a car: the filter
    # alone reads T20 = `OCTAVE_RING` / fc) measures itself: there the modes keep the damping of
    # their walls and the band is left as designed.
    blind = {b for b in cal if want[b] < 1.25 * OCTAVE_RING / FC[b]}
    for b in blind:
        aim[b] = 0.0
    done = set(blind)
    held = full = np.zeros(NB, dtype=bool)
    best = None
    for trial in range(TRIM_TRIALS):
        add = np.zeros((nl, 2))
        for b, g in gam.items():
            if g != 0.0:
                add[:ml] += piece[b] * np.expm1(-g * tau)[:, None]
        if md is not None:
            rest["energy"] = energy(base + np.fft.rfft(add, axis=0))
            km, held, full = _decay_trim(st, md["f"], md["delta"], md["power"], rest, aim)
            add[:ml] += _modal_sum(md, km)
        got = energy(base + np.fft.rfft(add, axis=0))
        read = {b: _blocks_t20(got[b], hop, b) for b in cal if b not in blind}
        read = {b: v for b, v in read.items() if v > 0.0}
        off_by = sum(math.log(v / want[b]) ** 2 for b, v in read.items())
        if best is None or off_by < best[0]:  # the round nearest the design is the one that is kept
            best = (off_by, add)
        if trial == TRIM_TRIALS - 1:
            break
        if all(abs(math.log(v / want[b])) < 0.02 for b, v in read.items()):
            break  # as designed, within two percent
        read = {b: v for b, v in read.items() if b not in done}
        for b, t20 in read.items():
            err = abs(math.log(t20 / want[b]))
            if held[b] and not full[b] and b not in last:
                aim[b] *= float(np.clip(want[b] / t20, 0.7, 1.4))
            elif b in gam:
                if b in last and err > last[b][1]:
                    gam[b] = last[b][0]
                    done.add(b)
                    continue
                aim[b] = want[b]
                # The decay rate of the band follows gamma one for one if the band is all of
                # that kind; after a step, at the rate it was seen to follow (at least a quarter).
                rate = 1.0
                if b in last and (gam[b] - last[b][0]) * (1.0 / t20 - last[b][2]) > 0.0:
                    rate = float(np.clip(0.5 * _LN1E6 * (1.0 / t20 - last[b][2]) / (gam[b] - last[b][0]), 0.25, 1.0))
                last[b] = (gam[b], err, 1.0 / t20)
                unit = 0.5 * _LN1E6 / want[b]
                gam[b] = float(np.clip(gam[b] + 0.5 * _LN1E6 * (1.0 / want[b] - 1.0 / t20) / rate,
                                       BAND_TRIM[0] * unit, BAND_TRIM[1] * unit))
    add = best[1]
    if _TRACE is not None:
        got = energy(base + np.fft.rfft(add, axis=0))
        _TRACE.append(dict(gam=dict(gam), held=held.copy(), full=full.copy(), aim=aim.copy(), want=dict(want),
                           t20={b: _blocks_t20(got[b], hop, b) for b in cal}))
    return add


_TRACE = None  # a list, to see what `_low_field` settled on


def receiver_hp(f) -> np.ndarray:
    """What of the room reaches the recording: nothing at DC. A fourth-order
    high-pass at RECEIVER_HP (two Butterworth sections, causal)."""
    s = 1j * np.asarray(f, dtype=np.float64) / RECEIVER_HP
    h = s * s / (s * s + math.sqrt(2.0) * s + 1.0)
    return h * h


# -- image sources ------------------------------------------------------------

def _axis(length: float, s: float, r: float, rmax: float):
    n = np.arange(-int(np.ceil(rmax / (2.0 * length))) - 1, int(np.ceil(rmax / (2.0 * length))) + 2)
    c = np.concatenate([2.0 * n * length + s, 2.0 * n * length - s]) - r
    k0 = np.concatenate([np.abs(n), np.abs(n - 1)])  # bounces off the wall at 0
    k1 = np.concatenate([np.abs(n), np.abs(n)])  # ... and off the wall at `length`
    keep = np.abs(c) <= rmax
    return c[keep], k0[keep], k1[keep]


def _images(dims, src, lis, rmax: float):
    """Image sources of a shoebox within `rmax` of the listener.

    Returns the vectors listener -> image (n, 3) and how many times each
    image's path bounces off each of the six surfaces (n, 6)."""
    ax = [_axis(dims[i], src[i], lis[i], rmax) for i in range(3)]
    d2 = ax[0][0][:, None, None] ** 2 + ax[1][0][None, :, None] ** 2 + ax[2][0][None, None, :] ** 2
    ix, iy, iz = np.nonzero(d2 <= rmax * rmax)
    vec = np.stack([ax[0][0][ix], ax[1][0][iy], ax[2][0][iz]], axis=1)
    cnt = np.stack([ax[0][1][ix], ax[0][2][ix], ax[1][1][iy], ax[1][2][iy], ax[2][1][iz], ax[2][2][iz]], axis=1)
    return vec, cnt


def _ear_terms(vec: np.ndarray, dist: np.ndarray, receiver: str):
    """Per ear: band gains (2, n, NB) and arrival delay re the head centre (2, n), s."""
    cos_t = (vec @ _EARS.T).T / np.maximum(dist, 1e-9)
    if receiver == "omni":  # two spaced omnis: used to measure the room itself
        return np.ones((2, len(dist), NB)), -(HEAD_A / C) * cos_t
    gain = np.sqrt(_head_mag2(FC[None, None, :], cos_t[:, :, None]) / _HEAD_NORM_B)
    return gain, _head_itd(cos_t)


_SINC_K = 16


def _deposit(n: int, delay: np.ndarray, amp: np.ndarray) -> np.ndarray:
    """Impulse trains per band, (NB, n): each tap a Hann-windowed sinc at a fractional delay (samples)."""
    i0 = np.floor(delay).astype(np.int64) - (_SINC_K // 2 - 1)
    x = np.arange(_SINC_K)[None, :] + (i0 - delay)[:, None]
    taps = np.sinc(x) * (0.5 + 0.5 * np.cos(np.pi * np.clip(x / (_SINC_K // 2), -1.0, 1.0)))
    idx = i0[:, None] + np.arange(_SINC_K)[None, :]
    ok = ((idx >= 0) & (idx < n)).ravel()
    idx = idx.ravel()[ok]
    out = np.empty((NB, n))
    for b in range(NB):
        out[b] = np.bincount(idx, weights=(taps * amp[:, b : b + 1]).ravel()[ok], minlength=n)
    return out


def _bands_to_signal(trains: np.ndarray) -> np.ndarray:
    """Sum of band impulse trains, each through its band filter."""
    n = trains.shape[1]
    nfft = _pow2(n + 2048)
    spec = (np.fft.rfft(trains, nfft, axis=1) * _band_filters(nfft)).sum(axis=0)
    return np.fft.irfft(spec, nfft)[:n]


def _kernel(mag: np.ndarray, delay: float, nfft: int, keep: int) -> np.ndarray:
    """A short filter from a spectrum (real: zero phase; complex: as given) at a delay in samples."""
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    k = np.fft.irfft(mag * np.exp(-2j * np.pi * f * delay / SR), nfft)[:keep]
    k[keep - keep // 8 :] *= np.cos(0.5 * np.pi * np.arange(keep // 8) / (keep // 8)) ** 2
    return k


def _direct(dist: float, vec: np.ndarray, gain: float, receiver: str, extra_db_m=None,
            nfft: int = 1024, keep: int = 160):
    """The direct sound at the two ears: (keep, 2), the leading ear's peak at LAT."""
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    air = air_db_per_m(f) * dist
    if extra_db_m is not None:
        air = air + _interp_bands(f, extra_db_m) * min(dist, 200.0)
    mag = gain * 10.0 ** (-air / 20.0)
    cos_t = (_EARS @ vec) / max(dist, 1e-9)
    if receiver == "omni":
        itd, head = -(HEAD_A / C) * cos_t, np.ones((2, len(f)))
    else:
        itd = _head_itd(cos_t)
        head = np.sqrt(_head_mag2(f[None, :], cos_t[:, None]) / _diffuse_norm(f))
    lead = float(itd.min())
    out = np.stack([_kernel(mag * head[e], LAT + (itd[e] - lead) * SR, nfft, keep) for e in range(2)], axis=1)
    return out, lead


# -- geometry -----------------------------------------------------------------

def _place(name: str, dims, distance: float, azimuth: float, src_h: float | None, seed: int):
    """Listener and source positions. The distance is kept and the source
    slides along the walls when the azimuth would put it outside; only a
    distance longer than the room is shortened."""
    sp = SPACES[name]
    fx, fy, hl = sp["listener"]
    hs = sp["src_h"] if src_h is None else float(src_h)
    w, l = float(dims[0]), float(dims[1])
    jit = _seeded(name, seed, 3).uniform(-0.03, 0.03, 2)
    lis = np.array([(fx + jit[0]) * w, (fy + jit[1]) * l, hl])
    if len(dims) > 2:
        hs = min(hs, float(dims[2]) - 0.1)
    dz = hs - hl
    d = float(np.clip(distance, max(MIN_DISTANCE, abs(dz) + 0.05), MAX_DISTANCE))
    dh = math.sqrt(d * d - dz * dz)
    m = min(0.3, 0.15 * w)
    x = float(np.clip(dh * math.sin(azimuth), m - lis[0], w - m - lis[0])) if sp["kind"] != "outdoor" or "canyon" in sp \
        else dh * math.sin(azimuth)
    y = math.sqrt(max(dh * dh - x * x, 0.0)) * (1.0 if abs(azimuth) <= np.pi / 2 else -1.0)
    if sp["kind"] != "outdoor" or "canyon" in sp:
        y = float(np.clip(y, m - lis[1], l - m - lis[1]))
    src = lis + np.array([x, y, dz])
    return lis, src, float(np.linalg.norm(src - lis))


# -- rooms --------------------------------------------------------------------

def _specular(st_alpha, scatter, vec, cnt, gain, receiver, extra_db_m=None):
    """Band amplitudes (2, n, NB) and delays (2, n) of image sources."""
    dist = np.linalg.norm(vec, axis=1)
    order = cnt.sum(axis=1)
    refl = np.log(np.maximum(1.0 - st_alpha, 1e-12))  # (6, NB), energy
    amp = np.exp(0.5 * (cnt @ refl + order[:, None] * np.log(1.0 - scatter)[None, :]))
    loss = _AIR_B if extra_db_m is None else _AIR_B + extra_db_m
    amp *= (gain / dist)[:, None] * 10.0 ** (-loss[None, :] * dist[:, None] / 20.0)
    eg, itd = _ear_terms(vec, dist, receiver)
    return amp[None] * eg, dist[None, :] / C + itd, dist, order


def _room_ir(name: str, distance: float, azimuth: float, seed: int, src_h, receiver: str):
    st = room_stats(name, seed)
    lis, src, d = _place(name, st["dims"], distance, azimuth, src_h, seed)
    d0 = default_distance(name)
    vec, cnt = _images(st["dims"], src, lis, C * st["t_ism"])
    order = cnt.sum(axis=1)
    dvec = vec[order == 0][0]
    direct, lead = _direct(d, dvec, d0 / d, receiver)
    refl = order > 0
    amp, delay, dist, order = _specular(st["alpha_img"], st["scatter"], vec[refl], cnt[refl], d0, receiver)
    amp = amp * np.sqrt(_specular_taper(dist / C, st["t_ism"]))[None, :, None]
    keep = amp.max(axis=(0, 2)) > 1e-7 * d0
    late = _late_field(name, seed)
    off = int(round(d / C * SR)) - LAT  # room clock -> impulse-response index
    n = len(late) - max(off, 0)
    ir = np.zeros((n, 2))
    t0 = d / C + lead
    n_early = min(n, int((st["t_ism"] - d / C) * SR) + LAT + 64)
    nfft = _pow2(n_early + 2048)
    bands = _band_filters(nfft)
    for e in range(2):
        idx = (delay[e, keep] - t0) * SR + LAT
        spec = np.fft.rfft(_deposit(n_early, idx, amp[e, keep]), nfft, axis=1) * bands
        ir[:n_early, e] = np.fft.irfft(spec.sum(axis=0), nfft)[:n_early]
    # The scattered field starts with the first reflection, not before it.
    first = int((float(dist.min()) - d) / C * SR) + LAT
    ramp = np.ones(n)
    k = int(0.004 * SR)
    ramp[:first] = 0.0
    ramp[first : first + k] = np.sin(0.5 * np.pi * np.arange(min(k, n - first)) / k) ** 2
    ir += late[max(off, 0) : max(off, 0) + n] * (d0 * ramp)[:, None]
    # Under the crossover: the modes of the room, and the decay of the low octaves.
    nf = _fft_len(n + SR // 2, 2 * LOW_DEC)
    nl = nf // LOW_DEC
    spec = np.fft.rfft(ir, nf, axis=0)
    base = spec[: nl // 2 + 1] / LOW_DEC
    base[-1] = 0.0
    add = _low_field(st, base, nl, n, max(off, 0), d0, ramp, src, lis[None, :] + HEAD_A * _EARS)
    spec[: nl // 2] += LOW_DEC * np.fft.rfft(add, axis=0)[: nl // 2]
    # The reflected field through the receiver's high-pass: it has no mean.
    ir = np.fft.irfft(spec * receiver_hp(np.fft.rfftfreq(nf, 1.0 / SR))[:, None], nf, axis=0)[:n]
    k = min(n, int(0.02 * SR))
    ir[n - k:] *= (np.cos(0.5 * np.pi * np.arange(k) / k) ** 2)[:, None]
    ir[: len(direct)] += direct
    info = dict(space=name, distance=d, d0=d0, gap=(float(dist.min()) - d) / C, lis=lis, src=src)
    return ir, direct, info


# -- outdoors -----------------------------------------------------------------

def _faddeeva(z: np.ndarray, n: int = 32) -> np.ndarray:
    """w(z) = exp(-z^2) erfc(-iz) for Im z >= 0 (Weideman 1994, rational expansion)."""
    m = 2 * n
    k = np.arange(-m + 1, m)
    ll = math.sqrt(n / math.sqrt(2.0))
    t = ll * np.tan(k * np.pi / (2 * m))
    f = np.concatenate([[0.0], np.exp(-t * t) * (ll * ll + t * t)])
    a = np.real(np.fft.fft(np.fft.fftshift(f))) / (2 * m)
    a = a[1 : n + 1][::-1]
    zz = (ll + 1j * z) / (ll - 1j * z)
    return 2.0 * np.polyval(a, zz) / (ll - 1j * z) ** 2 + (1.0 / math.sqrt(np.pi)) / (ll - 1j * z)


def ground_admittance(f, sigma: float) -> np.ndarray:
    """Normalised admittance rho c / Z of a ground of flow resistivity `sigma`
    (kPa s/m2 = cgs rayl/cm): Delany & Bazley (1970),
    Z / rho c = 1 + 9.08 (f / sigma)^-0.75 + 11.9 i (f / sigma)^-0.73 (exp(-iwt))."""
    x = np.maximum(np.asarray(f, dtype=np.float64), 1.0) / sigma
    return 1.0 / (1.0 + 9.08 * x**-0.75 + 11.9j * x**-0.73)


def ground_reflection(f, sigma: float, r2: float, cos_t: float) -> np.ndarray:
    """Spherical-wave reflection coefficient Q of an impedance ground (exp(-iwt)).

    Q = Rp + (1 - Rp) F(w) with the plane-wave coefficient Rp of the
    `ground_admittance` and the boundary-loss factor F of the numerical
    distance w (Chien & Soroka 1975; Embleton, Piercy & Daigle 1983).
    `r2` is the reflected path length and `cos_t` the cosine of incidence."""
    f = np.maximum(np.asarray(f, dtype=np.float64), 1.0)
    beta = ground_admittance(f, sigma)
    rp = (cos_t - beta) / (cos_t + beta)
    w = np.sqrt(0.5 * (2.0 * np.pi * f / C) * r2) * np.exp(0.25j * np.pi) * (beta + cos_t)
    return rp + (1.0 - rp) * (1.0 + 1j * math.sqrt(np.pi) * w * _faddeeva(w))


def _turbulence(f, r: float, hs: float, hr: float) -> np.ndarray:
    """Coherence left between the direct and the ground-reflected path (Daigle 1979):
    Gaussian turbulence, <mu^2> = 2e-6, outer scale 1.1 m."""
    mu2, l0 = 2.0e-6, 1.1
    h = max(2.0 * hs * hr / (hs + hr), 1e-3)
    rho = 0.5 * math.sqrt(np.pi) * (l0 / h) * math.erf(h / l0)
    k = 2.0 * np.pi * np.asarray(f) / C
    return np.exp(-0.5 * math.sqrt(np.pi) * mu2 * k * k * r * l0 * (1.0 - rho))


def _smooth(x: np.ndarray, sigma_s: float) -> np.ndarray:
    """Gaussian smoothing along the last axis that keeps the sum."""
    k = int(4 * sigma_s * SR)
    g = np.exp(-0.5 * (np.arange(-k, k + 1) / (sigma_s * SR)) ** 2)
    g /= g.sum()
    return np.stack([np.convolve(r, g)[k : k + x.shape[-1]] for r in x.reshape(-1, x.shape[-1])]).reshape(x.shape)


def _outdoor_ir(name: str, distance: float, azimuth: float, seed: int, src_h, receiver: str):
    sp = SPACES[name]
    d0 = float(sp["d0"])
    canyon, trees = sp.get("canyon"), sp.get("trees")
    dims = np.array([*canyon["dims"], 1.0e4]) * np.array([*(1.0 + 0.01 * _seeded(name, seed, 1).uniform(-1, 1, 2)), 1]) \
        if canyon else np.array([1.0, 1.0, 1.0e4])
    lis, src, d = _place(name, dims, distance, azimuth, src_h, seed)
    hs, hr = float(src[2]), float(lis[2])
    extra = _FOLIAGE_DB_M if trees else None
    direct, lead = _direct(d, src - lis, d0 / d, receiver, extra)
    t0 = d / C + lead
    parts = [(direct, 0)]
    echoes = []  # (amp (2, n, NB), delay (2, n), amplitude without scattering (n, NB))

    if sp["sigma"] is not None:
        # Ground: the image below the surface, through Q, partly decorrelated by turbulence.
        gvec = np.array([src[0] - lis[0], src[1] - lis[1], -hs - hr])
        r2 = float(np.linalg.norm(gvec))
        nfft, keep = 8192, 4096
        f = np.fft.rfftfreq(nfft, 1.0 / SR)
        q = np.conj(ground_reflection(f, sp["sigma"], r2, (hs + hr) / r2))
        q[0] = q[1]
        coh = _turbulence(f, d, hs, hr)
        loss = air_db_per_m(f) * r2 + (_interp_bands(f, extra) * min(r2, 200.0) if trees else 0.0)
        mag = (d0 / r2) * 10.0 ** (-loss / 20.0) * q
        cos_t = (_EARS @ gvec) / r2
        itd = -(HEAD_A / C) * cos_t if receiver == "omni" else _head_itd(cos_t)
        head = np.ones((2, len(f))) if receiver == "omni" else np.sqrt(_head_mag2(f[None, :], cos_t[:, None]) / _diffuse_norm(f))
        rng = _seeded(name, seed, 4)
        g = np.zeros((keep, 2))
        for e in range(2):
            delay = LAT + (r2 / C + itd[e] - t0) * SR
            g[:, e] = _kernel(mag * head[e] * coh, delay, nfft, keep)
            # The incoherent share: same magnitude, scrambled by a 3 ms noise burst.
            burst = rng.standard_normal(int(0.003 * SR)) * np.exp(-np.arange(int(0.003 * SR)) / (0.001 * SR))
            burst /= np.sqrt(np.sum(burst**2))
            inc = _kernel(mag * head[e] * np.sqrt(1.0 - coh**2), delay, nfft, keep)
            g[:, e] += np.convolve(inc, burst)[:keep]
        parts.append((g, 0))

    if canyon:
        w_alpha = _alpha(canyon["walls"])
        far = 1.0 - canyon["far_wall"] * (1.0 - w_alpha)  # the cross street: partly open
        alpha = np.stack([w_alpha, w_alpha, _alpha("open"), far, _alpha("asphalt"), _alpha("open")])
        sc = np.clip(canyon["scatter"] * np.sqrt(FC / 707.0), 0.02, 0.95)
        vec, cnt = _images(dims, src, lis, 700.0)
        order = cnt.sum(axis=1)
        # The direct sound and the plain ground bounce are already there.
        sel = (order > 0) & ~((order == 1) & (cnt[:, 4] == 1)) & (cnt[:, 2] == 0) & (cnt[:, 5] == 0)
        amp, delay, dist, _ = _specular(alpha, sc, vec[sel], cnt[sel], d0, receiver)
        full = np.exp(0.5 * (cnt[sel] @ np.log(np.maximum(1.0 - alpha, 1e-12)))) * (d0 / dist)[:, None] \
            * 10.0 ** (-_AIR_B[None, :] * dist[:, None] / 20.0)
        echoes.append((amp, delay, np.sqrt(np.maximum(full**2 - amp.mean(axis=0) ** 2, 0.0))))

    if trees:
        rng = _seeded(name, seed, 5)
        nt = int(trees["density"] * np.pi * trees["radius"] ** 2)
        rad = trees["radius"] * np.sqrt(rng.uniform(0.0, 1.0, nt))
        ang = rng.uniform(0.0, 2.0 * np.pi, nt)
        pos = np.stack([lis[0] + rad * np.cos(ang), lis[1] + rad * np.sin(ang)], axis=1)
        a = rng.uniform(*trees["trunk"], nt)
        v1, v2 = pos - src[None, :2], pos - lis[None, :2]
        r1, r2 = np.linalg.norm(v1, axis=1), np.linalg.norm(v2, axis=1)
        ok = (r1 > 1.0) & (r2 > 1.0)
        v1, v2, r1, r2, a = v1[ok], v2[ok], r1[ok], r2[ok], a[ok]
        # Reflection off a convex cylinder: the plane-mirror level 1/(r1+r2) times
        # the divergence the curvature adds; incidence angle = half the turn.
        cos_i = np.sqrt(np.clip(0.5 * (1.0 + np.sum(v1 * v2, axis=1) / (r1 * r2)), 0.0, 1.0))
        diverge = np.sqrt(a * cos_i / (a * cos_i + 2.0 * r1 * r2 / (r1 + r2)))
        path = r1 + r2
        ka = 2.0 * np.pi * FC[None, :] * a[:, None] / C
        full = (d0 * diverge / path)[:, None] * np.minimum(1.0, ka**1.5) * math.sqrt(1.0 - trees["bark"]) \
            * 10.0 ** (-(_AIR_B + _FOLIAGE_DB_M)[None, :] * np.minimum(path, 200.0)[:, None] / 20.0)
        vec = np.concatenate([v2, np.full((len(v2), 1), 0.5)], axis=1)  # arrives near ear height
        eg, itd = _ear_terms(vec, np.linalg.norm(vec, axis=1), receiver)
        # Leaves and twigs scatter what is short enough to see them: (k a_leaf)^3, at most as much as the trunks.
        leaf = np.minimum(1.0, (2.0 * np.pi * FC * trees["leaf"] / C) ** 3)
        echoes.append((full[None] * eg, path[None, :] / C + itd, full * np.sqrt(leaf)[None, :]))

    n = LAT + 4096 + 64
    for amp, delay, _ in echoes:
        if delay.size:
            n = max(n, int((float(delay.max()) - t0 + 0.06) * SR) + LAT)
    ir = np.zeros((n, 2))
    for k, _ in parts:
        ir[: len(k)] += k[: n]
    if echoes:
        noise = _band_noise(name, seed, n)
        for amp, delay, lost in echoes:
            if not delay.size:
                continue
            for e in range(2):
                ir[:, e] += _bands_to_signal(_deposit(n, (delay[e] - t0) * SR + LAT, amp[e]))
            # Scattered energy: arrives with the echo it was taken from, spread over 10 ms, as noise.
            idx = np.clip(((delay.mean(axis=0) - t0) * SR + LAT).astype(np.int64), 0, n - 1)
            rate = np.stack([np.bincount(idx, weights=lost[:, b] ** 2, minlength=n) for b in range(NB)])
            env = np.sqrt(_smooth(rate, 0.010))
            ir += np.stack([(env * noise[e]).sum(axis=0) for e in range(2)], axis=1)
        k = int(0.05 * SR)
        ir[n - k :] *= (np.cos(0.5 * np.pi * np.arange(k) / k) ** 2)[:, None]
    info = dict(space=name, distance=d, d0=d0, gap=(math.sqrt(d * d + 4 * hs * hr) - d) / C, lis=lis, src=src)
    return ir, direct, info


# -- the next room ------------------------------------------------------------

def mass_law_db(m: float, f) -> np.ndarray:
    """Field-incidence transmission loss of a limp wall of `m` kg/m2, dB.

    Normal incidence: 10 log10(1 + (pi f m / rho c)^2), which for a wall worth
    the name is 20 log10(f m) - 42.4 dB (rho c = 413 Pa s/m at 20 C); the
    field-incidence figure is 5 dB less (Beranek, Noise and Vibration Control,
    ch. 11): 20 log10(f m) - 47 dB."""
    return 20.0 * np.log10(m * np.asarray(f, dtype=np.float64)) - 47.0


def _coupled_ir(name: str, distance: float, azimuth: float, seed: int, src_h, receiver: str):
    """A source in the next room. Its direct sound never arrives: the partition
    is driven by that room's reverberant field and radiates into the
    listener's room. With p2 = 1/r2 for a unit source, the wall of area S_w
    and transmission tau is a source of strength tau S_w / A_1 (diffuse
    incidence, W = I S_w / 4); tau is the field-incidence mass law
    TL = 20 log10(m f) - 47 dB, held to 55 dB (flanking paths)."""
    sp = SPACES[name]
    st1 = room_stats(sp["source"], seed)
    # Area-weighted transmission of the partition's parts, each a field-incidence mass law with a ceiling.
    tau_s = sum(sw * 10.0 ** (-np.minimum(mass_law_db(m, FC), cap) / 10.0) for m, sw, cap in sp["partition"])
    # The source room's whole reflected field (specular share included) as one diffuse decay.
    n1 = int(min(4.0, 1.2 * float(st1["t60"][:6].max()) + 0.05) * SR)
    t = np.arange(n1) / SR
    e1 = 4.0 * np.pi * C / st1["V"] * np.exp(-_LN1E6 * t[None, :] / st1["t60"][:, None])
    e1 *= 1.0 - (1.0 - st1["scatter"][:, None]) ** (C * t[None, :] / st1["mfp"])  # builds as the room fills
    # Incident intensity p^2 / 4 rho c on the wall, radiated into a half space: p^2 r^2 = tau S_w p1^2 / 8 pi.
    amp = np.sqrt(e1 / SR * (tau_s / (8.0 * np.pi))[:, None])
    drive = (amp * _band_noise(name, seed, n1)[0]).sum(axis=0)
    # The wall is ahead of the listener (y1); the event's azimuth picks the spot on it.
    rx = sp["receiver"]
    reach = (1.0 - SPACES[rx]["listener"][1]) * SPACES[rx]["dims"][1]
    ir2, direct, info = _room_ir(rx, max(distance, 0.5 * reach), azimuth, seed, 1.2, receiver)
    ir2 = ir2 * (info["distance"] / info["d0"])  # undo the unit-gain reference: the wall's strength is absolute
    nf = _pow2(len(drive) + len(ir2))
    out = np.fft.irfft(np.fft.rfft(drive, nf)[:, None] * np.fft.rfft(ir2, nf, axis=0), nf, axis=0)[: len(drive) + len(ir2) - 1]
    # The level is physical up to here (40 dB and more under the same source in the room). A cue
    # that quiet is of no use, so the monitor gain is turned up: `level_db` re the dry sound, for a
    # white source. Spectrum, decay and stereo image are the model's.
    out *= 10.0 ** (sp["level_db"] / 20.0) / math.sqrt(float(np.sum(out**2)) / 2.0 + 1e-30)
    info = dict(info, space=name, d0=default_distance(name))
    return out, np.zeros((LAT + 1, 2)), info


# -- public -------------------------------------------------------------------

def quantize(distance: float | None, azimuth: float, name: str) -> tuple[float, float]:
    """Snap a position to the cache grid: 1/8-octave distance, 5 degree azimuth."""
    d = default_distance(name) if distance is None else float(np.clip(distance, MIN_DISTANCE, MAX_DISTANCE))
    d = 2.0 ** (round(math.log2(d) * 8.0) / 8.0)
    return d, math.radians(round(math.degrees(azimuth) / 5.0) * 5.0)


def impulse_response(name: str, distance: float | None = None, azimuth: float = 0.0, seed: int = 0,
                     src_h: float | None = None, receiver: str = "head"):
    """(ir (n, 2), direct (m, 2), info) for a source in `name`.

    `azimuth` in radians, positive to the right. The direct sound's leading
    ear peaks at sample LAT; nothing precedes sample 0. `info["distance"]` is
    the distance actually used (a room cannot hold more than its length)."""
    if name not in SPACES:
        raise ValueError(f"unknown space {name!r} (one of {', '.join(SPACE_NAMES)})")
    d, az = quantize(distance, azimuth, name)
    key = (name, d, az, int(seed), src_h, receiver)
    kind = SPACES[name]["kind"]
    build = {"room": _room_ir, "outdoor": _outdoor_ir, "coupled": _coupled_ir}[kind]

    def make():
        ir, direct, info = build(name, d, az, int(seed), src_h, receiver)
        # No space at all (`_free`) is the dry sound, delayed and scaled, and stays that.
        return (ir if name == "_free" else _no_dc(ir)), direct, info

    return _cached(_IRS, key, make, 12)


DC_WINDOW = 0.25  # s


def _no_dc(ir: np.ndarray) -> np.ndarray:
    """The response with a mean of exactly zero: no place hands on a steady
    pressure. Each ear's sum is taken back out over a raised cosine DC_WINDOW
    long (the response is made that long if it is shorter): a notch at 0 Hz,
    4 Hz wide, within 0.3 dB of nothing from 10 Hz up."""
    k = int(DC_WINDOW * SR)
    if len(ir) < k:
        ir = np.concatenate([ir, np.zeros((k - len(ir), ir.shape[1]))])
    else:
        ir = ir.copy()
    w = 1.0 - np.cos(2.0 * np.pi * (np.arange(k) + 0.5) / k)
    ir[:k] -= (w / w.sum())[:, None] * ir.sum(axis=0)[None, :]
    return ir


def side_gain(distance: float, d0: float) -> float:
    """How much of a source's own stereo width is left: the angle it subtends."""
    return min(1.5, math.atan(REF_WIDTH / (2.0 * distance)) / math.atan(REF_WIDTH / (2.0 * d0)))


def convolve(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """FFT convolution of a mono signal with a (m, 2) response: (len(x) + m - 1, 2)."""
    n = len(x) + len(h) - 1
    nf = _pow2(n)
    return np.fft.irfft(np.fft.rfft(x, nf)[:, None] * np.fft.rfft(h, nf, axis=0), nf, axis=0)[:n]


AMBIENCE_EQ_DB = 9.0  # the most the room may colour a bed, either way


def ambience_response(name: str, f, seed: int = 0):
    """What a room does to a sound that fills it (a bed), at frequencies `f`:
    ``(gain, coherence)``, or ``None`` where there is no enclosure.

    A source spread over the room excites its diffuse field, whose steady
    energy is W T / (13.8 V) per band: the bed takes the colour of the
    reverberation time, relative to 1 kHz. And a diffuse field reaches the two
    ears with the coherence of `coherence`. No early reflections: a field of
    sources has no one path to comb."""
    sp = SPACES.get(name)
    if sp is None or sp["kind"] != "room":
        return None
    t60 = room_stats(name, seed)["t60"]
    lim = 10.0 ** (AMBIENCE_EQ_DB / 10.0)
    gain = np.sqrt(np.clip(_interp_bands(np.asarray(f, dtype=np.float64), t60 / t60[4]), 1.0 / lim, lim))
    return gain, coherence(f)


def ambience(bed: np.ndarray, name: str, seed: int = 0) -> np.ndarray:
    """A stereo bed (n, 2) as the ambience of the space: `ambience_response`.

    The colour is a zero-phase equaliser. The coherence is set whatever the
    bed's own width: L, R = a M +- b X with M the bed's mid signal, X a signal
    of the same power unrelated to it, a^2 = (1 + g) / 2, b^2 = (1 - g) / 2,
    which has coherence g. X is the bed's own side signal as far as it goes
    (scaled down if the bed is wider than a diffuse field can be) and, for
    what is missing, the mid through an all-pass of random group delay
    (0 - 20 ms, a new draw every 60 Hz). So a mono bed is opened to the width
    of the room, a wide one keeps its own left and right above 1 kHz, and
    under 300 Hz, where the two ears hear one pressure, every bed is nearly
    mono. Outdoors and through a wall the bed is returned as it is."""
    n = len(bed)
    if n == 0 or ambience_response(name, [1000.0], seed) is None:
        return bed
    x = np.asarray(bed, dtype=np.float64)
    m, s = 0.5 * (x[:, 0] + x[:, 1]), 0.5 * (x[:, 0] - x[:, 1])
    pm, ps = float(np.mean(m * m)), float(np.mean(s * s))
    if pm <= 1e-9 * (pm + ps) or pm <= 0.0:
        return bed  # no mid signal to speak of: nothing to build on
    pad = int(0.1 * SR)
    nf = _pow2(n + pad)
    f = np.fft.rfftfreq(nf, 1.0 / SR)
    gain, g = ambience_response(name, f, seed)
    mid, side = np.fft.rfft(m, nf), np.fft.rfft(s, nf)
    if ps >= pm:
        other = side * math.sqrt(pm / ps)
    else:
        step = 60.0
        knots = _seeded(name, seed, 6).uniform(0.0, 0.020, int(f[-1] / step) + 2)
        tau = np.interp(f, np.arange(len(knots)) * step, knots)
        phase = -2.0 * np.pi * np.cumsum(tau) * (f[1] - f[0])
        other = side + math.sqrt(1.0 - ps / pm) * mid * np.exp(1j * phase)
    a, b = np.sqrt(0.5 * (1.0 + g)), np.sqrt(0.5 * (1.0 - g))
    left = np.fft.irfft(gain * (a * mid + b * other), nf)[:n]
    right = np.fft.irfft(gain * (a * mid - b * other), nf)[:n]
    return np.stack([left, right], axis=1)


def place(clip: np.ndarray, name: str, distance: float | None, pan: float, seed: int = 0,
          src_h: float | None = None) -> np.ndarray:
    """A dry, centred stereo clip -> the same sound at its place in the space.

    The mid signal is the point source; the side signal (the source's own
    width) stays with the direct sound and narrows with distance. The result
    is LAT samples late and longer than the clip by the response."""
    mid, side = 0.5 * (clip[:, 0] + clip[:, 1]), 0.5 * (clip[:, 0] - clip[:, 1])
    ir, direct, info = impulse_response(name, distance, float(np.clip(pan, -1.0, 1.0)) * np.pi / 2, seed, src_h)
    out = convolve(mid, ir)
    if np.any(side) and np.any(direct):
        s = convolve(side, direct) * side_gain(info["distance"], info["d0"])
        out[: len(s), 0] += s[:, 0]
        out[: len(s), 1] -= s[:, 1]
    return out
