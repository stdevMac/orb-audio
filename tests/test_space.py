"""Rooms and distance (`orb.render.space`): the fast subset of `scripts/eval_space.py`."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from orb import grammar
from orb.api import dict_to_spec, render_spec, spec_to_dict
from orb.grammar import caption, parse_caption, score_from_spec
from orb.render import dsp
from orb.render import space as S
from orb.spacewords import V2_RULES, apply_space, metres, read_space
from orb.tools import validate_spec

SR = S.SR
EVENTS = [
    {"role": "knock", "t": 0.4, "dur": 0.7, "gain_db": -8.0, "pan": 0.25, "seed": 3},
    {"role": "door_slam", "t": 1.2, "dur": 0.9, "gain_db": -6.0, "pan": -0.5, "seed": 1},
]


def _spec(**kw) -> dict:
    return {"duration": 3.0, "texture": "none", "mood": "neutral", "events": [dict(e) for e in EVENTS], **kw}


def _db(x: np.ndarray) -> float:
    return 10.0 * math.log10(float(np.mean(np.asarray(x, dtype=np.float64) ** 2)) + 1e-30)


def _octave(x: np.ndarray, fc: float) -> np.ndarray:
    nfft = 1 << (len(x) + 8192).bit_length()
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    h = ((f >= fc / math.sqrt(2.0)) & (f < fc * math.sqrt(2.0))).astype(float)
    return np.fft.irfft(np.fft.rfft(x, nfft, axis=0) * h[:, None], nfft, axis=0)[: len(x)]


def _band_energy(x: np.ndarray, fc: float) -> float:
    nfft = 1 << (len(x) + 8192).bit_length()
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    p = (np.abs(np.fft.rfft(x, nfft, axis=0)) ** 2).sum(axis=1)
    return float(p[(f >= fc / math.sqrt(2.0)) & (f < fc * math.sqrt(2.0))].sum()) / nfft


def _t20(x: np.ndarray) -> float:
    e = np.cumsum((x**2).sum(axis=1)[::-1])[::-1]
    edc = 10.0 * np.log10(e / e[0] + 1e-30)
    a, b = int(np.argmax(edc <= -5.0)), int(np.argmax(edc <= -25.0))
    slope = np.polyfit(np.arange(a, b) / SR, edc[a:b], 1)[0]
    return -60.0 / slope


def test_names_agree():
    assert S.SPACE_NAMES == grammar.SPACES
    assert len(S.SPACE_NAMES) >= 8
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import eval_noise

    assert eval_noise.SPACE_NAMES == grammar.SPACES


def test_no_space_is_the_old_path():
    plain = render_spec(_spec())
    assert np.array_equal(plain, render_spec(_spec(space="none")))
    assert len(plain) == 3 * SR
    assert "space" not in spec_to_dict(dict_to_spec(_spec()))
    assert all("distance" not in e for e in spec_to_dict(dict_to_spec(_spec()))["events"])


def test_validator_and_caption_round_trip():
    spec = _spec(space="cathedral")
    spec["events"][0]["distance"] = 16.0
    rep = validate_spec(spec)
    assert not rep["errors"], rep["errors"]
    assert "in the cathedral" in rep["caption"] and "16m" in rep["caption"]
    back = parse_caption(rep["caption"])
    assert back.space == "cathedral"
    assert [e.distance for e in back.events] == [16.0, None]
    assert caption(score_from_spec(back)) == rep["caption"]
    assert validate_spec(_spec(space="spaceship"))["errors"]
    bad = _spec(space="hall")
    bad["events"][0]["distance"] = 5000.0
    assert validate_spec(bad)["errors"]


def test_private_reverb_is_bypassed():
    x = np.random.default_rng(0).standard_normal(2400)
    assert not np.array_equal(dsp.reverb(x, SR, wet=0.3), x)
    with dsp.dry_reverb():
        assert dsp.reverb(x, SR, wet=0.3) is x
    assert not np.array_equal(dsp.reverb(x, SR, wet=0.3), x)


def test_cue_in_a_room_rings_out():
    dry = render_spec(_spec(duration=2.2))
    wet = render_spec(_spec(duration=2.2, space="bathroom"))
    assert np.array_equal(wet, render_spec(_spec(duration=2.2, space="bathroom")))  # deterministic
    assert len(wet) > len(dry)  # the tail outlasts the cue
    assert np.abs(wet).max() <= 0.99
    assert np.abs(wet[: int(0.39 * SR)]).max() < 1e-5  # nothing before the first event
    assert _db(wet[-int(0.05 * SR):]) < -96.0  # ... and silence at the end, not a cut
    assert _db(wet[len(dry) : len(dry) + int(0.1 * SR)]) > -85.0  # the room is still sounding where the dry cue ends


def test_reverberation_time_and_direct_to_reverberant_ratio():
    st = S.room_stats("living_room")
    ir, direct, info = S.impulse_response("living_room", 2.0, 0.0, 0, None, "omni")
    t20 = _t20(_octave(ir, 1000.0))
    assert abs(t20 / st["t60"][4] - 1.0) < 0.15, (t20, st["t60"][4])  # eval_space: 10 % over many rooms
    rest = ir.copy()
    rest[: len(direct)] -= direct
    drr = 10.0 * math.log10(_band_energy(direct, 1000.0) / _band_energy(rest, 1000.0))
    theory = S.drr_theory("living_room", info["distance"], gap=info["gap"])[4]
    assert abs(drr - theory) < 1.5, (drr, theory)


@pytest.mark.parametrize("name", ["living_room", "street"])
def test_far_is_quieter_and_duller(name):
    level, centroid = [], []
    for d in (1.0, 4.0):
        ir = S.impulse_response(name, d, 0.0, 0, None, "omni")[0]
        p = (np.abs(np.fft.rfft(ir, axis=0)) ** 2).sum(axis=1)
        f = np.fft.rfftfreq(len(ir), 1.0 / SR)
        level.append(10.0 * math.log10(p.sum()))
        centroid.append(float((f * p).sum() / p.sum()))
    assert level[1] < level[0] - 2.0
    assert centroid[1] < centroid[0]


def test_free_field_is_six_db_per_doubling():
    lev = [10.0 * math.log10(_band_energy(S.impulse_response("_free", d, 0.0, 0, None, "omni")[0], 500.0)) for d in (2.0, 4.0, 8.0)]
    assert np.allclose(np.diff(lev), -6.02, atol=0.15)


def test_azimuth_moves_the_source():
    ir = S.impulse_response("living_room", 2.0, math.radians(60.0), 0, None, "head")[1]
    assert (ir[:, 1] ** 2).sum() > 1.5 * (ir[:, 0] ** 2).sum()  # the right ear is the near ear


def test_prompt_reader():
    cases = {
        "a door slam in a cathedral": ("a door slam", "cathedral", []),
        "footsteps down the hall": ("footsteps", "corridor", []),
        "glass breaking in the next room, then a distant knock": ("glass breaking, then a knock", "next_room", ["far"]),
        "a dog barks outside far away": ("a dog barks outside", "field", ["far"]),
        "a knock 20 m away in a tunnel": ("a knock", "tunnel", [20.0]),
        "coin drop in the bathroom": ("coin drop", "bathroom", []),
    }
    for prompt, (text, space, ranges) in cases.items():
        got, hint = read_space(prompt)
        assert (got, hint.space, [r[1] for r in hint.ranges]) == (text, space, ranges), prompt
    # No place named: the prompt and the old "distant" (-10 dB) reading are left alone.
    for prompt in ("distant thunder", "church bell", "ui pop"):
        got, hint = read_space(prompt)
        assert got == prompt and not hint
    assert metres("hall", "far") > metres("hall", "near")
    assert metres("hall", 20.0) == 20.0
    spec = apply_space(dict_to_spec(_spec()), read_space("a knock 20 m away in a tunnel")[1])
    assert spec.space == "tunnel" and spec.events[0].distance == 20.0


def test_prompt_reader_inventory_places():
    """The place inventory of docs/internal/read-space-results.md (invented prompts only)."""
    spaces = {
        # the article may be left out before an unambiguous noun
        "a knock in old warehouse": "hall", "two claps inside empty cathedral": "cathedral",
        # new nouns, each mapped to its nearest space (LABELLING 15.6)
        "a wrench drops in a garage": "hall", "a drill whirs in the workshop": "hall",
        "a cup set down in a busy cafe": "living_room", "a beaker clinks in the lab": "living_room",
        "chains rattle in a dungeon": "cave", "a stone lid slides in the crypt": "cave",
        "a seatbelt clicks in an airplane cabin": "car", "a switch flicks in the cockpit": "car",
        "a horn honks at a busy intersection": "street", "a bus pulls in at the bus stop": "street",
        "a frog croaks in the swamp": "forest", "gulls cry by the harbor": "field",
        "a flag flaps on the rooftop": "field", "pebbles splash by the river": "field",
        # an article and any word before a table noun
        "a hum in a reactor room": "living_room", "a door shuts in an old stone church": "cathedral",
        # the floor names the room
        "a ball bounces on the gym floor": "hall", "a towel drops on the bathroom tiles": "bathroom",
        # relative places
        "a phone rings two rooms away": "next_room", "music from another room": "next_room",
        "rain heard through a closed window": "next_room", "scratching inside the walls": "next_room",
        # a bare indoor noun
        "empty warehouse, a door slams": "hall", "hospital corridor, footsteps": "corridor",
    }
    for prompt, space in spaces.items():
        assert read_space(prompt, V2_RULES)[1].space == space, prompt
        # the legacy rules (the generator's labels) never read the new places
        old = read_space(prompt)[1].space
        assert old in (space, "none"), prompt
    # LABELLING 16 C7: a place noun on a thing is not a place; a toy is a thing.
    for prompt in ("a kitchen timer rings", "the garage door rolls up", "a church bell", "a toy kitchen clatters",
                   "an office chair creaks", "a cafe sign swings", "carved in wood", "room tone", "house music",
                   "a shower running", "sounds like a cave"):
        assert not read_space(prompt, V2_RULES)[1], prompt
    # The new nouns stay in the planner's text (most carry a bed of their own).
    assert read_space("a wrench drops in a garage", V2_RULES)[0] == "a wrench drops in a garage"
    # Every place the legacy rules read, the v2 rules read the same (the table only grows),
    # except where the C7 guard now refuses a place noun on a thing.
    for prompt in ("a door slam in a cathedral", "footsteps down the hall", "coin drop in the bathroom",
                   "a knock 20 m away in a tunnel", "glass breaking in the next room, then a distant knock"):
        assert read_space(prompt, V2_RULES) == read_space(prompt), prompt
    assert read_space("a knock in the kitchen sink")[1] and not read_space("a knock in the kitchen sink", V2_RULES)[1]


# -- the formulas, against published values ------------------------------------

def test_air_absorption_is_iso_9613():
    # ISO 9613-2:1996, table 2 (computed from ISO 9613-1): dB/km at the octave midbands.
    table = {
        (10.0, 70.0): (0.1, 0.4, 1.0, 1.9, 3.7, 9.7, 32.8, 117.0),
        (20.0, 70.0): (0.1, 0.3, 1.1, 2.8, 5.0, 9.0, 22.9, 76.6),
        (30.0, 70.0): (0.1, 0.3, 1.0, 3.1, 7.4, 12.7, 23.1, 59.3),
        (15.0, 20.0): (0.3, 0.6, 1.2, 2.7, 8.2, 28.2, 88.8, 202.0),
        (15.0, 50.0): (0.1, 0.5, 1.2, 2.2, 4.2, 10.8, 36.2, 129.0),
        (15.0, 80.0): (0.1, 0.3, 1.1, 2.4, 4.1, 8.3, 23.7, 82.8),
    }
    f = 1000.0 * 10.0 ** (0.3 * np.arange(-4, 4))  # the exact midbands, 63 Hz - 8 kHz
    for (temp, rh), want in table.items():
        got = 1000.0 * S.air_db_per_m(f, temp, rh)
        assert np.all(np.abs(got - np.array(want)) <= 0.06 + 0.02 * np.array(want)), (temp, rh, np.round(got, 2))


def test_reverberation_formulas():
    st = S.room_stats("living_room")
    # Sabine's constant 24 ln(10) / c = 0.161 s/m; Eyring's absorption area; Kuttruff's critical distance 0.057 sqrt(V / T).
    assert abs(24.0 * math.log(10.0) / S.C - 0.161) < 5e-4
    assert np.allclose(st["t60"], 0.161 * st["V"] / st["A"], rtol=2e-3)
    assert np.allclose(st["rc"], 0.057 * np.sqrt(st["V"] / st["t60"]), rtol=1e-2)
    assert np.all(st["t60"] <= st["t60_sabine"])
    # A room with little absorption: Eyring and Sabine agree (-ln(1 - a) = a + a^2 / 2 ...).
    hard = S.room_stats("cathedral")
    assert np.all(hard["t60_sabine"] / hard["t60"] - 1.0 < 0.6 * hard["abar"] + 1e-3)
    # Schroeder frequency 2000 sqrt(T / V), where the model is asked for modes.
    bath = S.room_stats("bathroom")
    assert bath["fx"] == min(2000.0 * math.sqrt(bath["t60"][0] / bath["V"]), S.MODAL_MAX)
    assert S.room_stats("tunnel")["fx"] == 0.0  # open ends: not a closed box


def test_room_modes():
    st = S.room_stats("living_room")
    fm = 200.0
    idx, f, delta = S.room_modes(st, fm)
    lx, ly, lz = st["dims"]
    assert abs(f.min() - S.C / (2.0 * max(lx, ly, lz))) < 1e-9  # the first axial mode
    # The number of modes under f (Kuttruff, Room Acoustics, sec. 3.2).
    edges = 4.0 * (lx + ly + lz)
    want = 4.0 * np.pi * st["V"] * fm**3 / (3.0 * S.C**3) + np.pi * st["S"] * fm**2 / (4.0 * S.C**2) + edges * fm / (8.0 * S.C)
    assert abs(len(f) / want - 1.0) < 0.1, (len(f), want)
    # The same walls all round and one decay time: the modes share it out, the axial ones ringing longest.
    same = dict(st, alpha_img=np.full((6, S.NB), 0.1), t60=np.full(S.NB, 0.5))
    idx, f, delta = S.room_modes(same, fm)
    design = 3.0 * math.log(10.0) / 0.5
    kinds = (idx > 0).sum(axis=1)
    assert delta[kinds == 1].max() < delta[kinds == 3].min()
    assert 0.5 * design < delta.min() and delta.max() < 1.6 * design
    assert abs(np.mean(1.0 / delta[f > 100.0]) * design - 1.0) < 0.1  # the mean decay time is the design's
    lone = S.room_modes(same, 1.2 * f.min())[2]
    assert len(lone) == 1 and abs(lone[0] - design) < 1e-9  # one mode alone decays as designed


def _sphere(ka: float, cos_s: float) -> float:
    """|p| on a rigid sphere in a plane wave, re the free field; `cos_s` is the cosine of the
    angle between the point and the source (Morse & Ingard, Theoretical Acoustics, sec. 8.2):
    p = (1 / x^2) sum i^(m+1) (2m + 1) P_m(-cos_s) / h_m'(x), x = ka."""
    x = ka
    h_prev = -1j * np.exp(1j * x) / x  # h_0
    h = -np.exp(1j * x) * (x + 1j) / x**2  # h_1
    p_prev, p = 1.0, -cos_s  # Legendre P_0, P_1
    total = 1j / (-h)  # m = 0: h_0' = -h_1
    for m in range(1, int(x) + 25):
        dh = h_prev - (m + 1.0) / x * h
        total += 1j ** (m + 1) * (2 * m + 1) * p / dh
        h_prev, h = h, (2 * m + 1.0) / x * h - h_prev
        p_prev, p = p, ((2 * m + 1) * (-cos_s) * p - m * p_prev) / (m + 1)
    return abs(total) / x**2


# dB, by the angle from the ear's axis: how far the one-pole, one-zero model is from the sphere up
# to ka = 8 (5 kHz). It is within 1.1 dB facing the source; at grazing incidence the sphere's
# surface pressure is 2.5 dB over the free field (the Fock penumbra) where the model has -2.4 dB.
SPHERE_TOL = {0.0: 1.2, 30.0: 1.2, 60.0: 2.5, 90.0: 4.8}


def test_head_against_the_rigid_sphere():
    # Woodworth: the far ear is a (1 + pi / 2) / c behind the near one, 0.66 ms.
    itd = S._head_itd(np.array([-1.0])) - S._head_itd(np.array([1.0]))
    assert abs(float(itd[0]) - S.HEAD_A / S.C * (1.0 + np.pi / 2)) < 1e-9
    assert 0.64e-3 < float(itd[0]) < 0.67e-3
    # Brown & Duda's shadow filter: +6 dB facing the source at high frequencies, -20 dB at 150 degrees, 0 dB at low.
    assert abs(10 * math.log10(float(S._head_mag2(1e6, 1.0))) - 6.02) < 0.01
    assert abs(10 * math.log10(float(S._head_mag2(1e6, math.cos(math.radians(150.0))))) + 20.0) < 0.01
    assert abs(10 * math.log10(float(S._head_mag2(20.0, 0.3)))) < 0.01
    # ... and the exact sphere it stands for, on the side of the source.
    assert abs(_sphere(0.01, 0.5) - 1.0) < 1e-3 and abs(_sphere(60.0, 1.0) - 2.0) < 0.05
    for deg, tol in SPHERE_TOL.items():
        c = math.cos(math.radians(deg))
        for ka in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
            f = ka * S.C / (2.0 * np.pi * S.HEAD_A)
            model = 10.0 * math.log10(float(S._head_mag2(f, c)))
            exact = 20.0 * math.log10(_sphere(ka, c))
            assert abs(model - exact) < tol, (deg, ka, model, exact)


def test_ground_impedance_and_reflection():
    # Faddeeva function: Abramowitz & Stegun, table 7.9, and w(iy) = exp(y^2) erfc(y).
    for z, want in ((0.0, 1.0), (1j, 0.4275835762), (1.0, 0.3678794412 + 0.6071577058j), (2.0, 0.0183156389 + 0.3400262170j),
                    (1.0 + 1.0j, 0.3047442052 + 0.2082189382j)):
        assert abs(complex(S._faddeeva(np.array([z], dtype=complex))[0]) - want) < 1e-8, z
    # Delany & Bazley (1970): Z = 1 + 9.08 X^-0.75 + 11.9i X^-0.73, X = f / sigma.
    z = 1.0 / complex(S.ground_admittance(1000.0, 200.0))
    assert abs(z - (3.7156 + 3.6754j)) < 1e-3, z
    # Far from the ground wave Q is the plane-wave coefficient; a hard ground reflects everything.
    cos_t = 0.5
    rp = (cos_t - 1.0 / z) / (cos_t + 1.0 / z)
    assert abs(complex(S.ground_reflection(1000.0, 200.0, 1.0e6, cos_t)) - rp) < 1e-3
    assert abs(complex(S.ground_reflection(1000.0, 1.0e9, 20.0, 0.2)) - 1.0) < 1e-3


def test_mass_law():
    # 10 kg/m2 at 500 Hz: 27 dB, and 6 dB more for twice the mass or an octave up.
    assert abs(float(S.mass_law_db(10.0, 500.0)) - 27.0) < 0.05
    assert abs(float(S.mass_law_db(20.0, 500.0) - S.mass_law_db(10.0, 500.0)) - 6.02) < 0.01
    normal = 10.0 * math.log10(1.0 + (np.pi * 500.0 * 10.0 / (1.204 * S.C)) ** 2)
    assert abs(float(S.mass_law_db(10.0, 500.0)) - (normal - 5.0)) < 0.5


def test_coherence_of_a_diffuse_field():
    # The two ends of a diameter of the rigid sphere under plane waves from all directions: the
    # average of p_left p_right* over the directions, with the series for the surface pressure.
    def pressure(ka, cos_s):
        h_prev = -1j * np.exp(1j * ka) / ka
        h = -np.exp(1j * ka) * (ka + 1j) / ka**2
        p_prev, p = np.ones_like(cos_s), -cos_s
        total = 1j / (-h) * p_prev
        for m in range(1, int(ka) + 25):
            total = total + 1j ** (m + 1) * (2 * m + 1) * p / (h_prev - (m + 1.0) / ka * h)
            h_prev, h = h, (2 * m + 1.0) / ka * h - h_prev
            p_prev, p = p, ((2 * m + 1) * (-cos_s) * p - m * p_prev) / (m + 1)
        return total / ka**2

    u = (np.arange(2000) + 0.5) / 1000.0 - 1.0  # the cosine to the left ear, uniform over the sphere
    for f in (100.0, 300.0, 600.0, 800.0, 1500.0, 4000.0, 9000.0):
        ka = 2.0 * np.pi * f * S.HEAD_A / S.C
        left, right = pressure(ka, u), pressure(ka, -u)
        want = float(np.real((left * np.conj(right)).mean()) / (np.abs(left) ** 2).mean())
        assert abs(float(S.coherence(f)) - want) < 2e-3, (f, float(S.coherence(f)), want)
    assert abs(float(S.coherence(0.0)) - 1.0) < 1e-12
    # Low frequencies: sin(kd) / (kd) with d = 3a, the sphere's low-frequency interaural path.
    for f in (25.0, 50.0, 100.0):
        assert abs(float(S.coherence(f)) - float(np.sinc(2.0 * f * 3.0 * S.HEAD_A / S.C))) < 2e-3
    assert 590.0 < float(np.interp(0.0, -S.coherence(np.arange(500.0, 700.0)), np.arange(500.0, 700.0))) < 606.0  # first zero
    assert np.all(np.abs(S.coherence(np.linspace(2500.0, 20000.0, 50))) < 0.1)


def test_modal_sum_is_the_sum_of_its_modes():
    # The modes at SR / LOW_DEC in single precision, the weak ones left out, raised to SR by
    # zero-padding the spectrum, against every mode summed in double precision at SR.
    st = S.room_stats("living_room")
    lis, src, d = S._place("living_room", st["dims"], 1.4, 0.3, None, 0)
    ears = lis[None, :] + S.HEAD_A * S._EARS
    ml, dec = 1500, S.LOW_DEC
    n = ml * dec
    window = lambda m: np.sin(np.pi * (np.arange(m) + 0.5) / m) ** 2
    md = S._modes_at(st, src, ears, np.arange(ml) * dec / S.SR + 0.004, window(ml))
    # ... each octave of them with a trim of its own on the damping
    octave = np.floor(np.log2(md["f"] / S.FC[0]) + 0.5).astype(int)
    km = (0.4 + 3.6 * np.random.default_rng(1).random(16))[octave - octave.min()]
    assert len(np.unique(km)) >= 3
    low = S._modal_sum(md, km)
    fast = np.fft.irfft(np.fft.rfft(low, axis=0)[: ml // 2], n, axis=0) * dec
    # ... every mode, the trim of the kept ones carried over by frequency
    idx, f, delta = S.room_modes(st, st["fx"] * math.sqrt(2.0))
    kall = np.ones(len(f))
    kall[np.searchsorted(f, md["f"])] = km
    assert len(md["f"]) < len(f) and np.all(f[np.searchsorted(f, md["f"])] == md["f"])
    t = np.arange(n) / S.SR + 0.004
    lam = np.prod(np.where(idx > 0, 0.5, 1.0), axis=1)
    psi = lambda p: np.prod(np.cos(np.pi * idx * (p / st["dims"])[None, :]), axis=1)
    wgt = 4.0 * np.pi * S.C**2 / (st["V"] * S.SR) * psi(src) / lam * np.sqrt(1.0 - S._stat_weight(f, st["fx"])) / (2.0 * np.pi * f)
    sc = np.clip(S._interp_bands(f, st["scatter"]), 0.0, 0.95)
    env = np.interp(np.arange(n) / dec, np.arange(ml), window(ml))
    exact = np.zeros((n, 2))
    for i in range(len(f)):
        spec = (1.0 - sc[i]) ** (S.C * t / st["mfp"]) * S._specular_taper(t, st["t_ism"])
        course = np.exp(-kall[i] * delta[i] * t) * np.sin(2.0 * np.pi * f[i] * t) * np.sqrt(1.0 - spec) * env
        for e in range(2):
            exact[:, e] += wgt[i] * psi(ears[e])[i] * course
    fr = np.fft.rfftfreq(n, 1.0 / S.SR)
    a, b = np.abs(np.fft.rfft(fast, axis=0)) ** 2, np.abs(np.fft.rfft(exact, axis=0)) ** 2
    worst = 0.0
    for fc in 31.5 * 2.0 ** (np.arange(0, 10) / 3.0):  # third octaves 31.5 - 250 Hz, under the crossover
        if fc * 2.0 ** (1.0 / 6.0) > st["fx"] * math.sqrt(2.0):
            break
        sel = (fr >= fc * 2.0 ** (-1.0 / 6.0)) & (fr < fc * 2.0 ** (1.0 / 6.0))
        for e in range(2):
            worst = max(worst, abs(10.0 * math.log10(a[sel, e].sum() / b[sel, e].sum())))
    assert worst < 0.1, worst
    assert np.abs(fast - exact).max() < 0.02 * np.abs(exact).max()


# -- low frequencies, levels, beds ----------------------------------------------

@pytest.mark.parametrize("name", ["bathroom", "closet", "living_room", "street", "field", "next_room"])
def test_responses_have_no_gain_at_dc(name):
    ir, direct, info = S.impulse_response(name)
    assert np.abs(ir.sum(axis=0)).max() < 1e-9
    if S.SPACES[name]["kind"] == "room":
        # Under 10 Hz the room adds next to nothing to the direct sound (it was +43 dB in the bathroom).
        nfft = 1 << 19
        f = np.fft.rfftfreq(nfft, 1.0 / SR)
        sel = (f >= 1.0) & (f < 10.0)
        h = (np.abs(np.fft.rfft(ir, nfft, axis=0)) ** 2).sum(axis=1)[sel].sum()
        d = (np.abs(np.fft.rfft(direct, nfft, axis=0)) ** 2).sum(axis=1)[sel].sum()
        assert 10.0 * math.log10(h / d) < 3.0


def test_no_space_keeps_its_direct_sound():
    near, far = (float(S.impulse_response("_free", d)[0][:, 0].sum()) for d in (2.0, 4.0))
    assert near > 0.1 and abs(near / far - 2.0) < 0.02  # 1 / r, down to 0 Hz


def test_a_cue_in_a_room_is_written_at_full_level():
    for name in ("bathroom", "living_room", "cathedral"):
        wet = render_spec(_spec(space=name))
        assert abs(float(np.abs(wet).max()) - 0.89) < 0.005, name  # as a dry cue; the guard (0.98) is not needed
    # Further away is quieter, not normalised back.
    far = _spec(space="hall")
    for e in far["events"]:
        e["distance"] = 16.0
    assert float(np.abs(render_spec(far)).max()) < 0.8
    # Nearer than the default distance is louder than the reference: then it is the one at full level.
    near = _spec(space="hall")
    for e in near["events"]:
        e["distance"] = 0.5
    assert abs(float(np.abs(render_spec(near)).max()) - 0.89) < 0.005


def test_a_bed_is_the_ambience_of_the_room():
    rng = np.random.default_rng(0)
    a = rng.standard_normal(3 * SR)
    mono = np.stack([a, a], axis=1)
    assert S.ambience(mono, "field") is mono and S.ambience(mono, "next_room") is mono  # no enclosure around the bed
    out = S.ambience(mono, "bathroom")
    assert out.shape == mono.shape

    def ic(x, fc):
        y = _octave(x, fc)
        return float(np.sum(y[:, 0] * y[:, 1]) / math.sqrt(float(np.sum(y[:, 0] ** 2) * np.sum(y[:, 1] ** 2))))

    assert ic(out, 125.0) > 0.85 and abs(ic(out, 4000.0)) < 0.15  # one pressure at the two ears; two fields
    wide = np.stack([a, rng.standard_normal(3 * SR)], axis=1)
    out = S.ambience(wide, "bathroom")
    assert ic(out, 125.0) > 0.85 and abs(ic(out, 4000.0)) < 0.15
    # The colour is the reverberation time's, re 1 kHz.
    st = S.room_stats("bathroom")
    gain, _ = S.ambience_response("bathroom", np.array([125.0, 1000.0, 4000.0]))
    assert np.allclose(gain**2, st["t60"][[1, 4, 6]] / st["t60"][4])
    # In a cue nothing clicks.
    from orb.eval.quality import dc_and_clicks

    cue = render_spec(_spec(space="living_room", texture="room_cold"))
    assert dc_and_clicks(cue, SR)["n_clicks"] == 0


def test_music_plays_in_the_space():
    from orb.render.mix import render_stems

    spec = dict_to_spec(_spec(duration=4.0, events=[dict(EVENTS[0])]))
    dry = render_stems(score_from_spec(spec, with_music=True))
    spec = dict_to_spec(_spec(duration=4.0, events=[dict(EVENTS[0])], space="cathedral"))
    wet = render_stems(score_from_spec(spec, with_music=True))
    n = len(dry["mix"])
    assert np.abs(dry["music"]).max() > 0.01
    assert len(wet["mix"]) > n and _db(wet["music"][n + SR // 2 : n + SR]) > -70.0  # the music rings on in the nave
    assert np.abs(wet["mix"]).max() <= 0.98 + 1e-6
    assert np.allclose(wet["music"] + wet["texture"] + wet["events"], wet["mix"], atol=1e-6)
