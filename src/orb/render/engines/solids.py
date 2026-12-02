"""Solids: action x material x object, on the fitted three-part event model.

A sound here is an *action* (a physical excitation) applied to an *object*
(a fitted family of `core` events: modes + residual + transient, measured on
open recordings of that object being struck). Nothing is one function per
noun: `drop` on `metal / coin` and `drop` on `glass / bottle` are the same
code driving different fitted objects with different fitted schedules.

    render_cell("drop", "metal", "coin", surface="wood_table", effort=1.2)
    render("break_glass", n, sr, rng, count=30)

Actions and where their models come from

hit tap knock      one contact (or a few). The contact is a Hertz pulse whose
                   duration tau = 2.87 (m^2 / (R E*^2 v))^(1/5) follows from the
                   striker (mass, tip radius, modulus) and the struck material
                   (Hertz 1882; Johnson, Contact Mechanics, 1985, eq. 11.24).
                   The pulse low-passes modes, residual and transient alike.
drop               impact + bounces: intervals shrink by the fitted interval
                   ratio (the restitution of an ideal bounce), levels by the
                   fitted step, every bounce lands somewhere else on the object
                   (other mode weights). Gaver 1993 ("What in the world do we
                   hear?"); van den Doel & Pai, FoleyAutomatic (SIGGRAPH 2001).
spin               a disk settling (Euler's disk): the wobble rate climbs as
                   (t0 - t)^-p until it stops dead (Moffatt, Nature 404, 2000:
                   p = 1/6 for the ideal disk; the fitted p is used).
scrape slide drag  a rough surface read at the sliding speed: fractal roughness
                   noise, time-warped by the speed profile so that its spectrum
                   moves with speed, driving the object's modes continuously
                   (van den Doel, Kry & Pai 2001). At low speed and high load the
                   contact sticks and slips (Avanzini, Serafin & Rocchesso,
                   IEEE TSAP 13(5), 2005) and the excitation turns into pulses.
roll               the same surface seen through the rolling body's contact
                   patch (a low-pass that opens with speed), a periodic part at
                   the rotation rate and micro-impacts on rough ground (Rath &
                   Rocchesso, IEEE MultiMedia 12(2), 2005; Farnell, Designing
                   Sound, 2010, ch. 30).
rattle shake       many small collisions inside a shaken container: a Poisson
                   stream whose rate follows the shake (Cook, PhISEM, Computer
                   Music Journal 21(3), 1997).
break shatter      a fracture impact, then a shower of fragments whose sizes
crack snap         follow a power law (Gilvarry 1961; Astrom, Linna & Timonen,
                   PRE 70, 2004): each fragment is the object scaled down,
                   dropped, and bouncing.
crush              a thin shell buckling: a thinning stream of impacts on ever
                   smaller facets of the object (can, plastic bottle). Paper and
                   foil crumpling stay with the granular engine.
creak squeak       a stick-slip relaxation oscillator with a wandering rate
                   (Avanzini et al. 2005; Farnell 2010, ch. 32), filtered by
                   the object.

Every schedule number (restitution, bounce count, wobble rates, collision
rates, fragment counts and arrival constants, stick-slip rates, scrape
spectra) is a statistic fitted on recordings of that action and stored in
`fits/solids/_meta.py`; cells whose corpus was too thin borrow the nearest
fitted cell and say so in `source()`. The only hand-set numbers are textbook
material constants (`MATTER`, `STRIKERS`) and the few model constants marked
"hand" below.

What the statistics do not determine is fitted in closed loop against the
same recordings (`scripts/fit_solids.py hits | calibrate`, stored in
`fits/solids/_calib.py`). Per object (`hit_<cell>`): `damp`, the damping
state of the recorded objects (resting on something, held), which is the
default and which `damping` multiplies; and the spread between successive
hits of one object by part of the sound, `vx` (spectrum), `dx` (octaves of
decay per region of the spectrum), `rx` (octaves of onset time), `ph_jit`
(mode phases), `frozen` (share of the residual that is the object's own).
Per action cell: factors on the measured schedule (`d0_x ratio_x n_x rate_x
cv_x tau_x f0_x voiced_x`) that make the rendered statistic, measured as on
the recordings, equal the fitted one, and the balance of the parts (`tilt
depth_x modal_db db_add cut crack_db wash_db frag bump_rate`).

Every excitation is energy-normalised: effort, hardness, striker, position
and the hit-to-hit draws change the colour of an event while its energy stays
effort^2 times the recorded one, so no level cap exists anywhere.

`PRESETS[name]["source"]` says where a cell comes from and
`PRESETS[name]["fitted"]` is False for the physics-extrapolated ones (no
recordings of their own).

Controls (all physical, all monotonic)

effort    how hard: level, a shorter contact (brighter), more residual
size      linear size of the object: frequencies 1 / size, rings x size
hardness  0 soft .. 1 hard striker around the recorded (or named) one
striker   "finger" "nail" "knuckle" "mallet" "stick" "hammer" "metal": Hertz contact
position  0..1 where it is struck (None: as recorded / wherever it lands)
surface   a second object that takes the same force and radiates too
damping   > 1 a hand on it
count     how many contacts / bounces / fragments / items
duration  seconds, for the sustained actions
speed     sliding / rolling speed, 1 = as recorded
load      how hard it is pressed while sliding (stick-slip above ~1.5 at low speed)
vary      scale of the fitted variation (0 = the prototype itself)
crng      the object's identity (which prototype, its size, its detuning)

numpy only.
"""

from __future__ import annotations

import numpy as np

from ..fits import solids as lib
from . import core

ALL = ("modes", "resid", "trans")
RING = ("modes", "trans")
G = 9.81

# Young's modulus (Pa), density (kg/m^3), Poisson ratio. Handbook values (CRC
# Handbook of Chemistry and Physics; Kaye & Laby): oak along the grain, steel,
# soda-lime glass, porcelain, concrete, ABS, corrugated board (order of
# magnitude), natural rubber, ice Ih.
MATTER = {"wood": (1.1e10, 650.0, 0.35), "metal": (2.0e11, 7850.0, 0.29), "glass": (7.0e10, 2500.0, 0.22),
          "ceramic": (7.0e10, 2400.0, 0.20), "stone": (3.0e10, 2400.0, 0.20), "plastic": (2.3e9, 1050.0, 0.35),
          "cardboard": (1.0e9, 700.0, 0.30), "rubber": (5.0e6, 1100.0, 0.49), "ice": (9.3e9, 917.0, 0.33)}
# striker: effective mass (kg), tip radius (m), modulus (Pa), Poisson ratio. The
# finger pad and the knuckle are soft tissue over bone: effective moduli of the
# order measured for fingertip pulp (~0.1-1 MPa) and for skin over bone (order
# of magnitude).
# The nail is keratin (a few GPa: 2.6e9 here, the middle of the published 2-4 GPa range).
STRIKERS = {"finger": (0.02, 0.008, 5.0e6, 0.45), "knuckle": (0.05, 0.010, 1.5e7, 0.45), "nail": (0.01, 0.005, 2.6e9, 0.40),
            "mallet": (0.20, 0.030, 5.0e6, 0.49), "stick": (0.05, 0.008, 1.1e10, 0.35),
            "hammer": (0.30, 0.020, 2.0e11, 0.29), "metal": (0.01, 0.004, 2.0e11, 0.29)}

# (material, object) -> object cell, where the two are not simply joined
ALIAS = {("metal", "coin"): "coin", ("metal", "keys"): "keys", ("glass", "marble"): "marble", ("ice", "cube"): "ice_cube",
         ("stone", "block"): "stone", ("plastic", "block"): "plastic_hard", ("plastic", "container"): "plastic_hollow",
         ("rubber", "ball"): "rubber_ball", ("metal", "cutlery"): "metal_small"}
DEFAULT_OBJ = {"wood": "table", "metal": "bar", "glass": "cup", "ceramic": "cup", "stone": "block", "plastic": "block",
               "cardboard": "box", "rubber": "ball", "ice": "cube"}
# objects with no recordings of their own: (fitted cell they are scaled from, size factor). Physics
# extrapolation: the same family, frequencies 1 / size, rings x size.
DERIVED = {("plastic", "dice"): ("plastic_hard", 0.8), ("stone", "pebble"): ("stone", 0.3),
           ("metal", "lid"): ("metal_pan", 0.8), ("wood", "stick"): ("wood_plank", 0.6),
           ("glass", "jar"): ("glass_bottle", 0.8), ("metal", "pipe"): ("metal_bar", 1.0),
           ("plastic", "wheel"): ("plastic_hard", 1.0), ("stone", "floor"): ("stone", 1.6),
           ("wood", "floor"): ("wood_table", 1.5), ("metal", "ball"): ("metal_small", 0.5)}
# a cell that could not be fitted (no clips): (shape donor cell, material whose decay law it takes)
DONOR = {"plastic_hollow": "wood_box", "ceramic_tile": "ceramic_plate", "glass_pane": "glass_cup", "metal_can": "metal_pan",
         "rubber_ball": "plastic_hard", "cardboard_box": "wood_box", "ice_cube": "marble", "marble": "glass_cup",
         "plastic_hard": "wood_plank"}


# -- objects ---------------------------------------------------------------------


def cell_of(material: str, obj: str | None = None) -> tuple[str, float]:
    """(object cell, size factor) of a material / object pair."""
    if material in lib.OBJECTS or material in DONOR:  # a cell name given directly
        return material, 1.0
    if material not in MATTER:
        raise KeyError(f"unknown material {material!r}; known: {', '.join(MATTER)}")
    obj = obj or DEFAULT_OBJ[material]
    if (material, obj) in DERIVED:
        return DERIVED[(material, obj)]
    name = ALIAS.get((material, obj), f"{material}_{obj}")
    if name not in lib.OBJECTS and name not in DONOR:
        raise KeyError(f"no object {obj!r} of {material}; known cells: {', '.join(sorted(lib.OBJECTS))}")
    return name, 1.0


def _material(cell: str) -> str:
    if cell in lib.OBJECTS:
        return lib.OBJECTS[cell]["material"]
    return cell.split("_")[0] if cell.split("_")[0] in MATTER else "wood"


def _law(material: str, f):
    """Fitted decay law of a material: T60 (s) at frequency f."""
    m = lib.MATERIALS.get(material)
    if not m:
        return np.full(np.shape(f), 0.1)
    return m["t60_1k"] * 2.0 ** (m["slope"] * np.log2(np.maximum(np.asarray(f, dtype=float), 20.0) / 1000.0))


def _transfer(fam: dict, src: str, dst: str) -> dict:
    """A family re-made in another material: frequencies by the ratio of the
    bar velocities sqrt(E / rho), each mode's decay by the ratio of the two
    fitted decay laws (its own deviation from the law is kept)."""
    import copy

    out = copy.deepcopy(fam)
    k = np.sqrt(MATTER[dst][0] / MATTER[dst][1]) / np.sqrt(MATTER[src][0] / MATTER[src][1])
    k = float(np.clip(k, 0.4, 2.5))
    for inst in out.get("protos", [out]):
        for part in ("modes", "trans"):
            md = inst.get(part) or {}
            if len(md.get("f", ())):
                f = np.asarray(md["f"], dtype=float)
                md["t60"] = (np.asarray(md["t60"], dtype=float) * _law(dst, f * k) / np.maximum(_law(src, f), 1e-4)).tolist()
                md["f"] = (f * k).tolist()
    return out


_FAM: dict = {}


def family(cell: str) -> tuple[dict, str]:
    """(family preset, source) of an object cell. source: "fitted", "thin"
    (fewer than 6 clips) or "extrapolated" (no clips: a donor's shape with
    this material's decay law)."""
    if cell not in _FAM:
        if cell in lib.FAMILIES:
            _FAM[cell] = (lib.FAMILIES[cell], "thin" if lib.OBJECTS.get(cell, {}).get("thin") else "fitted")
        elif cell in DONOR:
            d = cell
            while d not in lib.FAMILIES:  # a donor may itself be missing
                if d not in DONOR:
                    raise KeyError(f"object cell {cell!r} has no fit and no fitted donor")
                d = DONOR[d]
            _FAM[cell] = (_transfer(lib.FAMILIES[d], _material(d), _material(cell)), "extrapolated")
        else:
            raise KeyError(f"unknown object cell {cell!r}")
    return _FAM[cell]


def hertz(striker: str, material: str, speed: float = 1.0) -> float:
    """Hertz contact time (s) of `striker` on a half-space of `material` at
    `speed` m/s: tau = 2.87 (m^2 / (R E*^2 v))^(1/5)."""
    m, r, e1, n1 = STRIKERS[striker]
    e2, _, n2 = MATTER[material]
    es = 1.0 / ((1.0 - n1 * n1) / e1 + (1.0 - n2 * n2) / e2)
    return float(2.87 * (m * m / (r * es * es * max(speed, 1e-3))) ** 0.2)


_HITS0 = {"sd": [3.0, 0.5, 0.08, 0.5], "corr": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0],
                                                [0.0, 0.0, 0.0, 1.0]], "rough": 2.5, "beta": 0.05}
BETA_MIN = 0.03  # hand: dB / octave of tilt per dB of level, where the recordings show none (Hertz alone moves little)


def _energy(md: dict | None, a=None, t60=None) -> float:
    """Energy of a set of damped sinusoids (common factor dropped)."""
    if not md or not len(md.get("f", ())):
        return 0.0
    a = np.asarray(md["a"], dtype=float) if a is None else a
    t60 = np.asarray(md["t60"], dtype=float) if t60 is None else t60
    return float(np.sum(a * a * t60) / 4.0)


def _resid_energy(rs: dict | None, lv=None) -> float:
    if not rs:
        return 0.0
    lv = np.asarray(rs["lv"], dtype=float) if lv is None else lv
    c = 10.0 ** (-np.asarray(rs["xb"], dtype=float) / 10.0)
    return float(np.sum(10.0 ** (lv / 10.0) * ((1.0 - c) * np.asarray(rs["t1"], dtype=float)
                                                 + c * np.asarray(rs["t2"], dtype=float))) / 2.0)


class _Obj:
    """One object: a prototype of its family drawn once (`crng`), then hit as
    often as wanted. Each hit is its own draw of what differs between
    successive real hits of one object (level, tilt, decay and rise jointly,
    a band-by-band colour, the modes' own jitter), and of the controls.

    The excitation is energy-normalised: a harder or softer contact, another
    striker or another place on the object change the colour of the event,
    its energy stays effort^2 times the recorded one. So nothing has to be
    capped afterwards."""

    def __init__(self, cell: str, k: float, crng, vary: float, size: float = 1.0, damping: float = 1.0):
        fam, self.source = family(cell)
        self.cell, self.material = cell, _material(cell)
        self.var = fam.get("var", {})
        self.inst = core.instance(fam, crng, None, vary)
        self.vary = float(vary)
        cal = lib.CALIB.get("hit_" + cell)
        if cal is None:  # an extrapolated cell rests as the fitted objects of its material do
            d = [v.get("damp", 1.0) for c, v in lib.CALIB.items() if c.startswith("hit_")
                 and lib.OBJECTS.get(c[4:], {}).get("material") == self.material]
            cal = {"damp": float(np.median(d)) if d else 1.0}
        # what the recordings' successive hits ask for beyond the fitted spreads (`scripts/fit_solids.py hits`):
        # vx scales the drawn spread, ph_jit (rad) is the modes' phase spread from hit to hit, frozen the share
        # of the residual that is the object's own (the same noise at every hit) and not the contact's
        self.vx, self.phj, self.frozen = float(cal.get("vx", 1.0)), float(cal.get("ph_jit", 0.0)), float(cal.get("frozen", 0.0))
        # dx: octaves by which the decay of a region of the spectrum differs from hit to hit (how the object
        # happens to rest or be held at that moment); rx: octaves of spread of the onset (the contact slipping)
        self.dx, self.rx = float(cal.get("dx", 0.0)), float(cal.get("rx", 0.0))
        self.seed = int(crng.integers(1 << 31)) if crng is not None else 20240
        # the measured damping state of the recorded objects (resting on something, held) is the default
        self.size, self.damping = float(size) * float(k), float(damping) * float(cal.get("damp", 1.0))
        hs = (lib.OBJECTS.get(cell, {}).get("hits") or lib.MATERIALS.get(self.material, {}).get("hits") or _HITS0)
        self.sd = np.asarray(hs["sd"], dtype=float)
        self.chol = np.linalg.cholesky(np.asarray(hs["corr"], dtype=float) + 1e-6 * np.eye(4))
        self.rough = float(hs.get("rough", 2.5))
        self.beta = max(float(hs.get("beta", 0.0)), BETA_MIN)
        lo, hi = hertz("metal", self.material, 3.0), hertz("knuckle", self.material, 1.0)
        self.c_fit = float(self.inst.get("contact", 1e-3))
        self.c_ref = float(np.clip(self.c_fit, lo, hi))  # a contact time that a real striker can have
        self.c_mat = float(np.clip(lib.MATERIALS.get(self.material, {}).get("contact", 1e-3), lo, hi))
        md, rs = self.inst.get("modes") or {}, self.inst.get("resid")
        w, lf = np.zeros(0), np.zeros(0)
        if len(md.get("f", ())):
            w = np.asarray(md["a"], dtype=float) ** 2 * np.asarray(md["t60"], dtype=float) / 4.0
            lf = np.log2(np.maximum(np.asarray(md["f"], dtype=float), 20.0))
        if rs:
            c = 10.0 ** (-np.asarray(rs["xb"], dtype=float) / 10.0)
            w = np.r_[w, 10.0 ** (np.asarray(rs["lv"], dtype=float) / 10.0)
                      * ((1.0 - c) * np.asarray(rs["t1"], dtype=float) + c * np.asarray(rs["t2"], dtype=float)) / 2.0]
            lf = np.r_[lf, np.log2(core.band_centers(len(rs["lv"])))]
        # the event's own centre: tilts turn about it, so that they change colour and not level
        self.pivot = float(2.0 ** (np.sum(w * lf) / np.sum(w))) if len(w) and np.sum(w) > 0 else 1000.0
        # an object is not made so small that its loud modes leave the band (they would vanish and the smaller
        # object would sound duller): its size stops where the highest loud mode reaches F_TOP
        self.s_min = 0.0
        if len(md.get("f", ())):
            f, a = np.asarray(md["f"], dtype=float), np.asarray(md["a"], dtype=float)
            self.s_min = float(f[a >= 0.25 * a.max()].max()) / F_TOP
            # fragments (a hit's own `size`) are not held
            self.size = max(self.size, self.s_min / float(self.inst.get("size", 1.0)))

    def _sz(self, size: float) -> float:
        return float(size)

    def ring(self, size: float = 1.0, damping: float = 1.0) -> float:
        """Seconds until this object is silent (-60 dB of its loudest part)."""
        size = self._sz(size)
        s = self.size * size * float(self.inst.get("size", 1.0))
        d = self.damping * damping
        t = 0.03
        md = self.inst.get("modes") or {}
        if len(md.get("f", ())):
            a, t60 = np.asarray(md["a"], dtype=float), np.asarray(md["t60"], dtype=float)
            on = a >= 0.02 * a.max()
            # a mode at level a dB under the loudest needs that much less time to reach the floor
            t = max(t, float(np.max(t60[on] * (1.0 + np.log10(a[on] / a.max()) / 3.0))) * s / d)
        rs = self.inst.get("resid")
        if rs:
            lv = np.asarray(rs["lv"], dtype=float)
            on = lv > lv.max() - 30.0
            t = max(t, float(np.max(np.asarray(rs["t1"], dtype=float)[on])) * s / np.sqrt(d))
        return float(np.clip(t + 0.02, 0.05, 4.0))

    def draw(self, r) -> dict:
        """One hit's deviations from the prototype (always the same number of draws)."""
        v = self.vary
        vx = v * self.vx
        z = np.clip(self.chol @ r.standard_normal(4), -2.5, 2.5) * self.sd * vx
        nb = core.N_BANDS
        w = r.standard_normal(nb)
        cur = np.empty(nb)
        acc = w[0]
        for i in range(nb):  # neighbouring bands move together (hand: 0.7)
            acc = w[i] if i == 0 else 0.7 * acc + 0.714 * w[i]
            cur[i] = acc
        k = len((self.inst.get("modes") or {}).get("f", ()))
        g = self.var.get
        w2 = r.standard_normal(nb + 1)
        dc = np.empty(nb)
        for i in range(nb):  # regions of about an octave decay together
            acc = w2[i] if i == 0 else 0.85 * acc + 0.527 * w2[i]
            dc[i] = acc
        return {"dcurve": np.clip(dc, -2.5, 2.5) * self.dx * v, "rise": abs(float(np.clip(w2[nb], -2.5, 2.5))) * self.rx * v,
                "level": float(z[0]), "tilt": float(z[1]), "dec": float(np.clip(z[2], -0.5, 0.5)),
                "con": float(np.clip(z[3] * 0.30103, -0.4, 0.4)), "curve": cur * self.rough * vx,
                "tph": self.phj * min(v, 1.0) * r.standard_normal(len((self.inst.get("trans") or {}).get("f", ()))),
                "a": float(g("a_jit", 0.0)) * vx * r.standard_normal(k), "f": float(g("f_jit", 0.0)) * v * r.standard_normal(k),
                "t": float(g("t60_jit", 0.0)) * v * r.standard_normal(k), "ph": self.phj * min(v, 1.0) * r.standard_normal(k),
                "resid": float(g("resid", 0.0)) * vx * float(np.clip(r.standard_normal(), -2, 2)),
                "trans": float(g("trans", 0.0)) * vx * float(np.clip(r.standard_normal(), -2, 2))}

    def _contact(self, size: float, hardness: float, striker, con: float = 1.0) -> tuple[float, float]:
        """(total size, contact-time factor of striker and hardness)."""
        S = self.size * float(size) * float(self.inst.get("size", 1.0))
        k = 2.5 ** (1.0 - 2.0 * float(np.clip(hardness, 0.0, 1.0))) * con
        if striker is not None:
            # the named striker's Hertz time against the material's median fitted contact time, which stands
            # for whatever struck the recordings
            k *= float(np.clip(hertz(striker, self.material) / self.c_mat, 0.1, 10.0))
        return S, k

    def soften(self, f, q: float, size=1.0, hardness=0.5, striker=None) -> np.ndarray:
        """Colour (amplitude against output frequency f) of the same contact at
        `q` times the effort: the Hertz pulse q^-1/5 longer and the fitted tilt."""
        S, k = self._contact(self._sz(size), hardness, striker)
        c = self.c_ref * S * k
        f = np.maximum(np.asarray(f, dtype=float), 1.0)
        tl = self.beta * 20.0 * np.log10(max(q, 1e-6)) * np.log2(np.maximum(f * S, 20.0) / self.pivot)
        return core.contact_gain(f, c * q**-0.2) / core.contact_gain(f, c) * 10.0 ** (np.clip(tl, -60.0, 60.0) / 20.0)

    def hit(self, n: int, sr: int, rng, hit_rng, *, effort=1.0, size=1.0, hardness=0.5, position=None, damping=1.0,
            striker=None, parts=ALL, channels=2, at=0, gains=None, level_var=True, contact=1.0) -> np.ndarray:
        """`contact`: the contact time re the usual one (what lands on a surface is larger or smaller)."""
        inst = self.inst
        size = self._sz(size)
        d = self.draw(hit_rng) if (self.vary > 0.0 and hit_rng is not None) else None
        eff = max(float(effort), 1e-3)
        S, k = self._contact(size, hardness, striker, (10.0 ** d["con"] if d else 1.0) * float(contact))
        hard = 2.5 ** (1.0 - 2.0 * float(np.clip(hardness, 0.0, 1.0)))
        raw = self.c_fit * k * eff**-0.2 * S
        if raw < C_MIN:  # no contact is shorter than this: below it the pulse is a step between two samples
            k *= C_MIN / raw
        c_core = float(np.clip(self.c_fit * k * eff**-0.2 * S, 5e-5, 0.03))  # what the core will make of it
        c_phys = self.c_ref * k * eff**-0.2 * S
        tilt = (d["tilt"] if d else 0.0) + self.beta * 20.0 * np.log10(eff)

        def colour(f, c_fit=None):
            """(true gain, gain to hand to the core) at recorded frequency f. `c_fit`: the fitted contact of
            the part the core excites, when it is not the main contact's (a fitted pre-contact has its own)."""
            f = np.maximum(np.asarray(f, dtype=float), 1.0)
            x = np.clip(core.contact_gain(f / S, c_phys) / core.contact_gain(f, self.c_ref), 0.0, 16.0)
            x = x * 10.0 ** (np.clip(tilt * np.log2(np.maximum(f, 20.0) / self.pivot), -40.0, 40.0) / 20.0)
            # the core scales such a part by the hit's size alone (it has no `size` of its own): its contact
            # and the frequencies it excites follow S2, not S
            cf, sc = (self.c_fit, S) if c_fit is None else (max(float(c_fit), 1e-5), S / float(inst.get("size", 1.0)))
            cc = c_core if c_fit is None else float(np.clip(cf * k * eff**-0.2 * sc, 5e-5, 0.03))
            cx = np.clip(core.contact_gain(f / sc, cc) / core.contact_gain(f, cf), 1e-9, 16.0)
            return x, x / cx

        fc = core.band_centers()
        lfc = np.log2(fc)
        h = {q: v for q, v in inst.items() if q not in ("modes", "trans", "resid", "var")}
        e0 = e1 = 0.0
        md = inst.get("modes") or {}
        if "modes" in parts and len(md.get("f", ())):
            f, a, t60 = (np.asarray(md[q], dtype=float) for q in ("f", "a", "t60"))
            x, xc = colour(f)
            ph = np.asarray(md["ph"], dtype=float) if md.get("ph") is not None else np.zeros(len(f))
            if position is not None:
                rank = np.argsort(np.argsort(f)) + 1.0
                wgt = np.abs(np.sin(np.pi * rank * float(position))) / np.maximum(
                    np.abs(np.sin(np.pi * rank * float(inst.get("x_ref", 0.31)))), 0.2)
                x, xc = x * np.clip(wgt, 0.05, 4.0), xc * np.clip(wgt, 0.05, 4.0)
            t2 = t60
            if d:
                g = 10.0 ** ((np.interp(np.log2(np.maximum(f, 20.0)), lfc, d["curve"]) + d["a"]) / 20.0)
                x, xc = x * g, xc * g
                t2 = t60 * 10.0 ** d["t"]
                f = f * 2.0 ** (d["f"] / 1200.0)
                ph = ph + d["ph"]
            e0 += _energy(md)
            e1 += _energy(md, a * x, t2)
            h["modes"] = {**md, "f": f, "a": a * xc, "t60": t2, "ph": ph}
            if d and self.dx > 0.0:  # the decay of a region changes, its energy (the colour of the hit) does not
                dk = 2.0 ** np.interp(np.log2(np.maximum(np.asarray(md["f"], dtype=float), 20.0)), lfc, d["dcurve"])
                h["modes"]["t60"] = t2 * dk
                h["modes"]["a"] = h["modes"]["a"] / np.sqrt(dk)
                if md.get("t60b") is not None:
                    h["modes"]["t60b"] = np.asarray(md["t60b"], dtype=float) * dk
        tr = inst.get("trans") or {}
        if "trans" in parts and len(tr.get("f", ())):
            f, a = np.asarray(tr["f"], dtype=float), np.asarray(tr["a"], dtype=float)
            x, xc = colour(f)
            g = 10.0 ** ((d["trans"] if d else 0.0) / 20.0)
            e0 += _energy(tr)
            e1 += _energy(tr, a * x * g)
            h["trans"] = {**tr, "a": a * xc * g}
            if d and self.phj > 0.0:
                h["trans"]["ph"] = (np.asarray(tr["ph"], dtype=float) if tr.get("ph") is not None else np.zeros(len(f))) + d["tph"]
        rs = inst.get("resid")
        if "resid" in parts and rs:
            lv = np.asarray(rs["lv"], dtype=float)
            x, xc = colour(core.band_centers(len(lv)))
            add = (d["resid"] + d["curve"][: len(lv)]) if d else 0.0
            e0 += _resid_energy(rs)
            e1 += _resid_energy(rs, lv + 20.0 * np.log10(np.maximum(x, 1e-9)) + add)
            h["resid"] = {**rs, "lv": lv + 20.0 * np.log10(np.maximum(xc, 1e-9)) + add}
            if d and self.dx > 0.0:
                dk = 2.0 ** d["dcurve"][: len(lv)]
                h["resid"]["lv"] = h["resid"]["lv"] - 10.0 * np.log10(dk)
                h["resid"]["t1"] = np.asarray(rs["t1"], dtype=float) * dk
                h["resid"]["t2"] = np.asarray(rs["t2"], dtype=float) * dk
            h["resid_exp"] = 0.0
        # a fitted pre-contact (`hits`: [dt, instance], the first touch `lead` s ahead of the main one) is part of
        # the same recorded hit: it gets the same colour and the same energy normalisation. Handed over as fitted,
        # the core rendered it as a bare event (its own Hertz brightening, resid_exp 0.3, no _level_db): at the
        # schedules' efforts (1e3 .. 3e4) it came out 30 .. 50 dB over the main contact, and it is a burst of a
        # few ms (pk 8 .. 12 dB): the heavy tail of the peak / cap and the clicks of the wood breaks (phase 3)
        subs = []
        for dt, sub in inst.get("hits") or ():
            if not isinstance(sub, dict):  # a level in dB: the main contact again, softer (already coloured)
                subs.append((dt, sub))
                continue
            s2 = {q: v for q, v in sub.items() if q not in ("modes", "trans", "resid", "var")}
            cs = sub.get("contact", self.c_fit)
            for key in ("modes", "trans"):
                sp = sub.get(key) or {}
                if key in parts and len(sp.get("f", ())):
                    a = np.asarray(sp["a"], dtype=float)
                    x, xc = colour(np.asarray(sp["f"], dtype=float), cs)
                    e0 += _energy(sp)
                    e1 += _energy(sp, a * x)
                    s2[key] = {**sp, "a": a * xc}
            srs = sub.get("resid")
            if "resid" in parts and srs:
                lv = np.asarray(srs["lv"], dtype=float)
                x, xc = colour(core.band_centers(len(lv)), cs)
                add = (d["resid"] + d["curve"][: len(lv)]) if d else 0.0
                e0 += _resid_energy(srs)
                e1 += _resid_energy(srs, lv + 20.0 * np.log10(np.maximum(x, 1e-9)) + add)
                s2["resid"] = {**srs, "lv": lv + 20.0 * np.log10(np.maximum(xc, 1e-9)) + add}
            s2["resid_exp"] = 0.0
            subs.append((dt, s2))
        if subs:
            h["hits"] = subs
        lvl = 10.0 * np.log10(e0 / e1) if e0 > 0.0 and e1 > 0.0 else 0.0
        if d and level_var:  # the fitted level spread without its far tails: effort 1 stays near peak 1 (hand)
            lvl += float(np.clip(d["level"], -12.0, 3.0))
        h["_level_db"] = float(lvl)
        h["_contact"] = k / hard
        for _, s2 in subs:
            if isinstance(s2, dict):
                s2["_level_db"], s2["_contact"] = float(lvl), k / hard
        dmp = self.damping * float(damping) * (10.0 ** -d["dec"] if d else 1.0)
        kws = dict(effort=eff, size=self.size * float(size), hardness=hardness, position=None, damping=dmp, vary=0.0,
                   channels=channels, at=at, gains=gains)
        if self.frozen <= 0.0 or "resid" not in h:
            y = core.render_event(h, n, sr, rng, parts=parts, **kws)
        else:
            y = core.render_event(h, n, sr, rng, parts=tuple(q for q in parts if q != "resid"), **kws)
            own = core.render_event(h, n, sr, np.random.default_rng(self.seed), parts=("resid",), **kws)
            y = y + np.sqrt(self.frozen) * own + np.sqrt(1.0 - self.frozen) * core.render_event(h, n, sr, rng, parts=("resid",), **kws)
        if d and d["rise"] > 0.0:  # a contact that slips or lands twice: the onset spread over a longer time
            m = int(min(max(2.0 ** d["rise"] - 1.0, 0.0) * 0.0004 * sr, 0.03 * sr, n - at))
            if m > 1:
                rmp = np.sin(0.5 * np.pi * (np.arange(m) + 0.5) / m) ** 2
                y[at : at + m] *= rmp if y.ndim == 1 else rmp[:, None]
        return y


C_MIN = 1.25e-4  # s: the shortest contact rendered (six samples at 48 kHz; a fingernail on glass is about this)
PRE = 1024  # samples of a softened contact kept ahead of it (its zero-phase smear; faded in)
PEAK = 10.0 ** (3.0 / 20.0)  # a render's peak re its effort at most (contacts that pile up are turned down together)
# a lone hit is energy-normalised: a harder striker makes it peakier, not louder, so it may peak above PEAK, but
# by this much at most (6 dB). Unbounded, 12 % of the lone hits at unit effort peaked more than 3 dB over PEAK and
# the peakiest +14 dBTP (ceramic_tile); this bounds the outliers by a pure gain and leaves the rest alone
LONE = 10.0 ** (6.0 / 20.0)
LEVEL_DB = lib.LEVEL_DB  # preset -> fitted level gain, dB (see `render`)
F_TOP = 18000.0  # Hz: where an object's highest loud mode may go when it is made smaller (hand)


def _conv(train: np.ndarray, kern: np.ndarray, n: int) -> np.ndarray:
    """`train` (n,) convolved with `kern` (k, 2), first n samples."""
    N = core.fast_len(n + len(kern))
    T = np.fft.rfft(train, N)
    return np.stack([np.fft.irfft(T * np.fft.rfft(kern[:, c], N), N)[:n] for c in range(kern.shape[1])], axis=1)


def _impacts(obj: _Obj, times, amps, n: int, sr: int, rng, hrng, *, sizes=None, K: int = 3, parts=ALL, pan: float = 0.0,
             **kw) -> np.ndarray:
    """Many contacts on one object, summed in the frequency domain. Each
    (size class, variant) is one rendered kernel at the class's loudest
    effort; a softer contact is the same kernel through the colour of a
    softer contact (`_Obj.soften`: a longer Hertz pulse, the fitted tilt),
    mixed in by its own effort. One FFT pair per kernel and per impulse
    train, two inverse FFTs for everything."""
    # `hold`: every kernel's peak held to hold x its effort. A raised rough part (a crack's pieces) makes the
    # kernel's peak re its effort move with the prototype and the size, by up to 20 dB from render to render;
    # held, the pieces keep their mean level re the crack and lose that spread (fitted per preset, p3)
    hold = kw.pop("hold", None)
    times, amps = np.asarray(times, dtype=float), np.asarray(amps, dtype=float)
    ok = (times >= 0) & (times * sr < n - 2) & (amps > 0)
    if not ok.any():
        return np.zeros((n, 2))
    sizes = np.ones(len(times)) if sizes is None else np.asarray(sizes, dtype=float)
    times, amps, sizes = times[ok], amps[ok], sizes[ok]
    dmp = kw.get("damping", 1.0)
    N = core.fast_len(n + int(max(obj.ring(float(s), dmp) for s in np.unique(sizes)) * sr) + 8)
    f = None
    YL = YR = None
    y = np.zeros((n, 2))
    vel = float(obj.inst.get("vel_exp", 1.0))
    q = 0.1  # the soft end of the mix: a tenth of the class's loudest effort
    for s in np.unique(sizes):
        idx = np.nonzero(sizes == s)[0]
        hi = float(amps[idx].max())
        nk = min(n, int(obj.ring(float(s), dmp) * sr))
        var = hrng.integers(0, K, len(idx))
        soft = None
        for j in range(min(K, len(idx))):
            sel = idx[var == j] if len(idx) >= K else idx[j : j + 1]
            seed, g = int(hrng.integers(1 << 31)), 1.0 + pan * float(hrng.uniform(-1.0, 1.0))
            if not len(sel):
                continue
            kern = obj.hit(nk, sr, rng, np.random.default_rng(seed), effort=hi, size=s, parts=parts, level_var=False, **kw)
            if hold:
                kern = kern * (float(hold) * hi / max(float(np.abs(kern).max()), 1e-12))
            r = np.maximum(amps[sel] / hi, 1e-9)
            w = np.clip(1.0 - np.log(r) / np.log(q), 0.0, 1.0)  # 1 at the loudest, 0 at q and below
            pos = np.clip(np.round(times[sel] * sr).astype(int), 0, n - 1)
            lev = r**vel
            if len(sel) * nk < 2 * N:  # few contacts of a short kernel: cheaper laid down one by one
                # the softening is zero-phase: its response starts before the contact. Cut at the contact (a
                # circular filter's [:nk]) it starts on a step of up to 3 % of its peak, a click on every
                # soft contact over a quiet bed; kept G samples ahead and faded in, as the long path keeps it
                G = PRE
                Nk = core.fast_len(nk + 2 * G)
                KK = np.fft.rfft(kern, Nk, axis=0)
                fk = np.fft.rfftfreq(Nk, 1.0 / sr)
                sk = obj.soften(fk, q, s, kw.get("hardness", 0.5), kw.get("striker"))
                p2 = np.abs(KK[:, 0]) ** 2
                sk = sk * float(np.sqrt(np.sum(p2) / max(float(np.sum(p2 * sk * sk)), 1e-30)))  # same energy, duller
                dull = np.fft.irfft(KK * (sk * np.exp(-2j * np.pi * fk * G / sr))[:, None], Nk, axis=0)[: nk + G]
                dull[:G] *= np.sin(0.5 * np.pi * np.arange(G) / G)[:, None] ** 2
                gg = np.asarray([g, 2.0 - g])
                for p_, w_, l_ in zip(pos, w, lev):
                    m = min(nk, n - int(p_))
                    y[p_ : p_ + m] += l_ * w_ * kern[:m] * gg
                    a = int(p_) - G
                    lo = max(0, -a)
                    hi = min(nk + G, n - a)
                    y[a + lo : a + hi] += l_ * (1.0 - w_) * dull[lo:hi] * gg
                continue
            if f is None:
                f = np.fft.rfftfreq(N, 1.0 / sr)
                YL, YR = np.zeros(N // 2 + 1, dtype=complex), np.zeros(N // 2 + 1, dtype=complex)
            if soft is None:
                soft = obj.soften(f, q, s, kw.get("hardness", 0.5), kw.get("striker"))
            KL, KR = np.fft.rfft(kern[:, 0], N), np.fft.rfft(kern[:, 1], N)
            p2 = np.abs(KL) ** 2
            sn = soft * float(np.sqrt(np.sum(p2) / max(float(np.sum(p2 * soft * soft)), 1e-30)))  # same energy, duller
            T = np.fft.rfft(np.bincount(pos, weights=w * lev, minlength=N)[:N]) + sn * np.fft.rfft(
                np.bincount(pos, weights=(1.0 - w) * lev, minlength=N)[:N])
            YL += KL * T * g
            YR += KR * T * (2.0 - g)
    if YL is not None:
        y += np.stack([np.fft.irfft(YL, N)[:n], np.fft.irfft(YR, N)[:n]], axis=1)
    return y


# -- schedules --------------------------------------------------------------------


def _stat(cell: str | None, action: str, material: str) -> tuple[dict, str]:
    """(fitted statistics, the cell they come from) for an action: the named
    cell if it was fitted from enough clips, else the same action on the
    nearest material that was."""
    A = lib.ACTIONS
    if cell in A and A[cell].get("clips", 0) >= 3:
        return A[cell], cell
    same = [k for k, v in A.items() if v.get("action") == action and v.get("clips", 0) >= 3]
    for k in same:
        if k.endswith("_" + material) or A[k].get("material") == material:
            return A[k], k
    if same:
        k = max(same, key=lambda q: A[q]["clips"])
        return A[k], k
    return {}, ""


def _g(st: dict, key: str, default: float, lo: float = -np.inf, hi: float = np.inf) -> float:
    v = st.get(key, default)
    return float(np.clip(v if np.isfinite(v) else default, lo, hi))


MIN_BOUNCE = 0.03  # s: below this the fit sees no bounce any more (contacts that close are its chatter)


def bounce_times(st: dict, hrng, effort: float = 1.0, count: int | None = None, vary: float = 1.0, cal: dict | None = None,
                 grow: float = 0.5):
    """(times s, efforts) of a drop, as the fit measures one: `n` contacts in
    all, intervals d0 * ratio^k (each off the line by the fitted
    irregularity), efforts falling by the fitted step per bounce, until the
    intervals are too short to be bounces. The first interval goes with the
    impact speed (d = 2 v e / g). Between them the chatter (edges, a second
    corner landing): fitted count, level and spread, all under -14 dB re the
    impact, which is how the fit tells it from a bounce."""
    cal = cal or {}
    e = float(np.clip(_g(st, "ratio", 0.6, 0.2, 0.97) * float(cal.get("ratio_x", 1.0)), 0.15, 0.99))
    d0 = _g(st, "d0", 0.15, 0.03, 0.8) * float(cal.get("d0_x", 1.0)) * effort**grow  # v ~ sqrt(height)
    step = _g(st, "db_per", -4.0, -14.0, -0.5)
    irr = _g(st, "irr", 0.2, 0.0, 0.6) * vary
    nmax = int(count) if count is not None else max(1, int(round(_g(st, "n", 4, 1, 40) * float(cal.get("n_x", 1.0)))))
    k = np.arange(max(nmax - 1, 0))
    z1, z2 = np.clip(hrng.standard_normal(len(k)), -2, 2), hrng.standard_normal(len(k))
    d = d0 * e**k * np.exp(irr * z1)
    lv = step * (k + 1) + vary * 1.5 * z2
    stop = np.nonzero((d < MIN_BOUNCE) | (lv < -48.0))[0]
    m = int(stop[0]) if len(stop) else len(k)
    ts = np.r_[0.0, np.cumsum(d[:m])]
    as_ = effort * np.r_[1.0, np.minimum(10.0 ** (lv[:m] / 20.0), 1.0)]
    nch = int(hrng.poisson(_g(st, "chat", 0.0, 0.0, 6.0) * len(ts))) if count is None else 0
    if nch:
        end = max(float(ts[-1]) + 0.05, min(_g(st, "span", 0.5, 0.05, 3.0), float(ts[-1]) + 0.6))
        tc = np.sort(hrng.uniform(0.015, end, nch))
        lc = _g(st, "chat_lv", -24.0, -45.0, -15.0) + _g(st, "chat_sd", 6.0, 1.0, 12.0) * vary * hrng.standard_normal(nch)
        ac = effort * 10.0 ** (np.minimum(lc, -15.0) / 20.0)
        o = np.argsort(np.r_[ts, tc], kind="stable")
        ts, as_ = np.r_[ts, tc][o], np.r_[as_, ac][o]
    return ts, as_


def shower_times(rng, hrng, dur: float, rate: float, cv: float, lv_sd: float, db_s: float = 0.0, shake: float = 0.0,
                 depth: float = 0.0):
    """Collision stream: `rate` per second, interval CV `cv`, efforts
    lognormal (`lv_sd` dB), thinned by a shake of `depth` at `shake` Hz."""
    t = core.event_times(hrng, dur, rate * (1.0 + depth), float(np.clip(cv, 0.2, 6.0)))
    if depth > 0 and shake > 0 and len(t):
        lam = np.maximum(1.0 + depth * np.cos(2.0 * np.pi * shake * t + hrng.uniform(0, 2 * np.pi)), 0.0) / (1.0 + depth)
        keep = hrng.uniform(0, 1, len(t)) < lam
        t, lam = t[keep], lam[keep]
    else:
        lam = np.ones(len(t))
    a = 10.0 ** ((lv_sd * hrng.standard_normal(len(t)) + db_s * t) / 20.0) * np.sqrt(np.maximum(lam, 0.05))
    return t, a / max(float(a.max()), 1e-12) if len(a) else a  # levels are re the loudest contact


# -- continuous contacts ---------------------------------------------------------------


def _smooth_law(lv: np.ndarray, fc: np.ndarray):
    """The smooth trend of a fitted band spectrum: a + slope * log2 f and a
    corner. Returns (trend dB per band, corner Hz)."""
    w = np.gradient(fc)
    d = np.asarray(lv, dtype=float) - 10.0 * np.log10(w)  # density
    best = None
    for c in np.geomspace(300.0, 20000.0, 14):
        A = np.stack([np.ones(len(fc)), np.log2(fc), -10.0 * np.log10(1.0 + (fc / c) ** 4)], axis=1)[:, :2]
        base = -10.0 * np.log10(1.0 + (fc / c) ** 4)
        co, *_ = np.linalg.lstsq(A, d - base, rcond=None)
        err = float(np.sum((A @ co + base - d) ** 2))
        if best is None or err < best[0]:
            best = (err, A @ co + base + 10.0 * np.log10(w), c)
    return best[1], best[2]


def _shape(x: np.ndarray, sr: int, fc: np.ndarray, gain_db: np.ndarray) -> np.ndarray:
    """Zero-phase filter with `gain_db` at the band centres `fc` (interpolated
    over log f); nothing below 25 Hz."""
    N = core.fast_len(len(x))
    X = np.fft.rfft(x, N)
    f = np.fft.rfftfreq(N, 1.0 / sr)
    g = 10.0 ** (np.interp(np.log2(np.maximum(f, 1.0)), np.log2(fc), gain_db) / 20.0)
    g *= np.clip((f - 20.0) / 10.0, 0.0, 1.0)
    return np.fft.irfft(X * g, N)[: len(x)]


def _ou(rng, n: int, sr: int, corner: float, rate: float = 200.0) -> np.ndarray:
    """Unit-variance noise low-passed at `corner` Hz, length n."""
    m = int(n * rate / sr) + 4
    a = float(np.exp(-2.0 * np.pi * corner / rate))
    w = rng.standard_normal(m)
    z = np.zeros(m)
    acc = w[0]
    for i in range(m):
        acc = a * acc + np.sqrt(1.0 - a * a) * w[i]
        z[i] = acc
    return np.interp(np.arange(n) * (rate / sr), np.arange(m), z)


def _profile(n: int, sr: int, dur: float, strokes: int, kind: str, duty: float = 1.0) -> np.ndarray:
    """Speed against time, 0..1: `strokes` raised-cosine strokes (scrape), or
    a body slowing down under rolling resistance (roll). `duty`: the share of
    each stroke period in motion, the moving part centred in it and the hand
    still for the rest (1: strokes back to back)."""
    t = np.arange(n) / sr
    if kind == "roll":
        return np.clip(1.0 - 0.55 * t / max(dur, 1e-3), 0.0, 1.0) * np.clip(t / 0.03, 0, 1) * np.clip((dur - t) / 0.08, 0, 1)
    ph = np.clip(t / max(dur, 1e-3), 0.0, 1.0) * strokes
    if duty >= 1.0:
        return np.sin(np.pi * (ph % 1.0)) ** 0.7 * (t < dur)
    d = max(float(duty), 0.05)
    u = (ph % 1.0 - 0.5 * (1.0 - d)) / d
    return np.where((u > 0.0) & (u < 1.0), np.sin(np.pi * np.clip(u, 0.0, 1.0)) ** 0.7, 0.0) * (t < dur)


def _rough(rng, n: int, sr: int, v: np.ndarray, trend_db: np.ndarray, fc: np.ndarray) -> np.ndarray:
    """Surface roughness read at speed `v` (relative, 1 = as recorded): noise
    with the fitted smooth spectrum at v = 1, time-warped by the distance
    travelled so that every frequency moves in proportion to the speed. Its
    amplitude goes with the speed (van den Doel et al. 2001)."""
    x = np.cumsum(v)  # distance in samples of the v = 1 signal
    m = int(x[-1]) + 8
    w = rng.standard_normal(m + 2)
    e0 = _shape(w, sr, fc, trend_db - 10.0 * np.log10(np.gradient(fc)))
    e0 /= max(float(np.sqrt(np.mean(e0**2))), 1e-12)
    return np.interp(x, np.arange(len(e0)), e0) * v


def _grit(times, amps, n: int, sr: int, rng, hrng, lv, ms: float, K: int = 3, pan: float = 0.3) -> np.ndarray:
    """Fracture noise: what a material tearing, or a fresh edge landing,
    sounds like besides the ringing of the pieces. A burst of noise with the
    band spectrum of the recordings themselves (`lv`, dB re total, the fitted
    `lv_band`), falling off exponentially (`ms`, the fitted time constant),
    one per contact at the contact's amplitude (peak). K bursts, each one
    convolved with the impulse train of the contacts that use it."""
    times, amps = np.asarray(times, dtype=float), np.asarray(amps, dtype=float)
    ok = (times >= 0) & (times * sr < n - 2) & (amps > 0)
    y = np.zeros((n, 2))
    if not ok.any():
        return y
    times, amps = times[ok], amps[ok]
    fc = core.band_centers(len(lv))
    tc = max(float(ms), 0.05) * sr / 1000.0
    nk = min(n, int(7.0 * tc) + 8)
    env = np.exp(-np.arange(nk) / tc)
    gain = np.asarray(lv, dtype=float) - 10.0 * np.log10(np.gradient(fc))
    pick = hrng.integers(0, K, len(times))
    at = np.minimum((times * sr).astype(int), n - 1)
    for j in range(K):
        idx = np.nonzero(pick == j)[0]
        if not len(idx):
            continue
        w = _shape(rng.standard_normal(nk + 512), sr, fc, gain)[256 : 256 + nk] * env
        w /= max(float(np.abs(w).max()), 1e-12)
        g = 1.0 + pan * float(hrng.uniform(-1.0, 1.0))
        train = np.bincount(at[idx], weights=amps[idx], minlength=n)[:n]
        y += _conv(train, np.stack([w * g, w * (2.0 - g)], axis=1), n)
    return y


def _pulses(n: int, sr: int, f: np.ndarray, hrng, jit: float = 0.0, gate: np.ndarray | None = None,
            law: float = 1.0) -> np.ndarray:
    """Stick-slip: one slip (an impulse, placed between samples) each time the
    phase of rate `f` wraps. A longer stick stores more, so the slip is
    larger: amplitude ~ period^law (1: the force grows linearly while it
    sticks; the recordings' own level against rate gives the fitted law)."""
    ph = np.cumsum(f) / sr
    k = np.nonzero(np.diff(np.floor(ph)) > 0)[0]
    out = np.zeros(n)
    if not len(k):
        return out
    frac = (np.ceil(ph[k]) - ph[k]) / np.maximum(ph[k + 1] - ph[k], 1e-9)
    a = (np.median(f) / np.maximum(f[k], 1.0)) ** law * (1.0 + jit * hrng.standard_normal(len(k)))
    if gate is not None:
        a = a * gate[k]
    np.add.at(out, k, a * (1.0 - frac))
    np.add.at(out, np.minimum(k + 1, n - 1), a * frac)
    return out


def _slips(p: np.ndarray, sr: int, f: np.ndarray, hrng, duty: float = 0.25, grit: float = 1.0) -> np.ndarray:
    """A slip is not instantaneous: the contact lets go over a fraction (the
    duty) of the period, a smooth bump of velocity. What it has above the
    bump's own band is the micro-slip noise of the two surfaces rubbing,
    loudest at the slip and swelling with it across the cycle (hand: noise of
    the same energy as the bumps, grit 1). A train of bare impulses carries
    the fitted colour too, but as one phase-aligned spike per slip; and a
    noise burst only as long as the slip is one isolated tick wherever the
    slips thin out: either way every slip is a click. Each slip lasts the
    duty of its own period (the rate wanders over octaves; a long stick lets
    go over longer), in sixth-octave width classes."""
    k = np.nonzero(p)[0]
    if not len(k):
        return np.zeros(len(p))
    per = sr / np.maximum(f[k], 1.0)

    def smear(L: np.ndarray, unit_area: bool) -> np.ndarray:
        cls = np.round(6.0 * np.log2(L)).astype(int)
        N = core.fast_len(len(p) + int(L.max()) + 2)
        S = np.zeros(N // 2 + 1, dtype=complex)
        for c in np.unique(cls):
            sel = k[cls == c]
            m = int(round(2.0 ** (c / 6.0)))
            w = np.hanning(m + 2)[1:-1]
            q = np.zeros(len(p))
            q[sel] = p[sel]
            S += np.fft.rfft(q, N) * np.fft.rfft(w / (w.sum() if unit_area else w.max()), N)
        return np.fft.irfft(S, N)[: len(p)]

    s = smear(np.clip(duty * per, 0.0002 * sr, 0.02 * sr), True)
    burst = smear(np.clip(per, 0.0002 * sr, 0.04 * sr), False) * hrng.standard_normal(len(p))
    burst *= grit * float(np.sqrt(np.sum(s**2)) / max(float(np.sqrt(np.sum(burst**2))), 1e-12))
    return s + burst


def _hp(y: np.ndarray, sr: int) -> np.ndarray:
    """Nothing below 20 Hz (stick-slip pulses all push one way)."""
    if len(y) < 16:
        return y
    # zero-padded by HP_PAD: unpadded, the filter is circular and the response to the render's end (its 8 ms time
    # constant) wraps round onto sample 0, where a sustained action started on a step of up to 2 % of its peak
    N = core.fast_len(len(y) + int(HP_PAD * sr))
    f = np.fft.rfftfreq(N, 1.0 / sr)
    g = 1j * f / (20.0 + 1j * f)  # first order: its own ringing is gone in tens of ms
    return np.fft.irfft(np.fft.rfft(y, N, axis=0) * g[:, None], N, axis=0)[: len(y)]


HP_PAD = 0.25  # s: 31 time constants of the 20 Hz high-pass (its response is under -260 dB by then)
FADE_IN = 0.002  # s: a sustained action is already sliding at sample 0; it starts on a 2 ms sin^2 rise, not a step


def _tilt(fc: np.ndarray, effort: float, speed: float = 1.0) -> np.ndarray:
    """Pressed harder (or, for stick-slip, moved faster) a sliding contact is
    brighter as well as louder (Gaver 1993). Hand: 1.5 dB / octave per doubling."""
    return float(np.clip(1.5 * np.log2(max(effort * speed, 1e-3)), -6.0, 6.0)) * np.log2(fc / 1000.0)


def _fade(y: np.ndarray, sr: int, ms: float = 8.0) -> np.ndarray:
    e = min(len(y), max(2, int(ms * 0.001 * sr)))
    y[-e:] *= (np.sin(0.5 * np.pi * np.arange(e) / e) ** 2)[::-1, None]
    b = min(len(y), max(2, int(FADE_IN * sr)))
    y[:b] *= (np.sin(0.5 * np.pi * np.arange(b) / b) ** 2)[:, None]
    return y


# -- the engine -------------------------------------------------------------------

ACTIONS = ("hit", "tap", "knock", "drop", "spin", "scrape", "slide", "drag", "roll", "rattle", "shake", "break", "shatter",
           "crack", "snap", "crush", "creak", "squeak")
_SAME = {"tap": "hit", "knock": "hit", "slide": "scrape", "drag": "scrape", "shake": "rattle", "shatter": "break",
         "crack": "break", "snap": "break", "squeak": "creak"}
# natural length (s) when none is asked for
_LEN = {"hit": 1.5, "drop": 2.5, "spin": 6.0, "scrape": 1.6, "roll": 3.0, "rattle": 2.0, "break": 3.0, "crush": 2.0, "creak": 1.8}


def _cell(name: str, action: str, material: str, obj: str | None = None, fit: str | None = None, **defaults) -> dict:
    return {"action": action, "material": material, "obj": obj, "fit": fit or name, **defaults}


def _presets() -> dict:
    P: dict = {}
    for cell, m in lib.OBJECTS.items():  # one single-contact cell per fitted object
        P[f"hit_{cell}"] = _cell("", "hit", cell, None, fit="")
    P.update({
        "knock_door": _cell("knock_door", "knock", "wood", "door"),
        "tap_glass": _cell("", "tap", "glass", "cup", fit=""),
        "tap_table": _cell("", "tap", "wood", "table", fit=""),
        "drop_coin": _cell("drop_coin", "drop", "metal", "coin"),
        "drop_coin_wood": _cell("drop_coin", "drop", "metal", "coin", surface="wood_table"),
        "drop_keys": _cell("drop_cutlery", "drop", "metal", "keys"),
        "drop_cutlery": _cell("drop_cutlery", "drop", "metal", "cutlery"),
        "drop_plank": _cell("drop_plank", "drop", "wood", "plank"),
        "drop_bottle": _cell("drop_bottle", "drop", "glass", "bottle"),
        "drop_marble": _cell("drop_marble", "drop", "glass", "marble"),
        "drop_dice": _cell("drop_marble", "drop", "plastic", "dice", surface="wood_table"),
        "drop_pebble": _cell("drop_marble", "drop", "stone", "pebble"),
        "drop_ball": _cell("drop_marble", "drop", "rubber", "ball", surface="wood_floor"),
        "drop_can": _cell("drop_cutlery", "drop", "metal", "can"),
        "drop_lid": _cell("drop_cutlery", "drop", "metal", "lid", spin=True),
        "spin_coin": _cell("spin_coin", "spin", "metal", "coin"),
        "spin_lid": _cell("spin_coin", "spin", "metal", "lid", size=1.0),
        "scrape_wood": _cell("scrape_wood", "scrape", "wood", "plank"),
        "scrape_metal": _cell("scrape_metal", "scrape", "metal", "sheet"),
        "scrape_glass": _cell("scrape_glass", "scrape", "glass", "pane"),
        "scrape_stone": _cell("scrape_stone", "scrape", "stone", "block"),
        "scrape_plastic": _cell("scrape_wood", "scrape", "plastic", "block"),
        "drag_box": _cell("scrape_wood", "drag", "cardboard", "box", load=1.5, speed=0.6),
        "slide_drawer": _cell("scrape_wood", "slide", "wood", "box"),
        "roll_bottle": _cell("roll_bottle", "roll", "glass", "bottle", surface="wood_floor"),
        "roll_wheel": _cell("roll_wheel", "roll", "plastic", "wheel", surface="stone_floor"),
        "roll_marble": _cell("roll_bottle", "roll", "glass", "marble", surface="wood_floor"),
        "roll_can": _cell("roll_bottle", "roll", "metal", "can", surface="stone_floor"),
        "roll_ball": _cell("roll_wheel", "roll", "rubber", "ball", surface="wood_floor"),
        "roll_coin": _cell("roll_bottle", "roll", "metal", "coin", surface="wood_table"),
        "rattle_keys": _cell("rattle_keys", "rattle", "metal", "keys"),
        "rattle_coins": _cell("rattle_coins", "rattle", "metal", "coin"),
        "rattle_pills": _cell("rattle_pills", "rattle", "plastic", "block", surface="plastic_hollow", size=0.4),
        "rattle_can": _cell("rattle_can", "rattle", "metal", "ball", surface="metal_can"),
        "rattle_dice": _cell("rattle_pills", "rattle", "plastic", "dice", surface="plastic_hollow"),
        "rattle_cutlery": _cell("rattle_keys", "rattle", "metal", "cutlery", surface="wood_box"),
        "break_glass": _cell("break_glass", "break", "glass", "cup"),
        "break_bottle": _cell("break_bottle", "break", "glass", "bottle"),
        "break_pane": _cell("break_glass", "shatter", "glass", "pane"),
        "break_plate": _cell("break_ceramic", "break", "ceramic", "plate"),
        "break_cup": _cell("break_ceramic", "break", "ceramic", "cup"),
        "break_tile": _cell("break_ceramic", "crack", "ceramic", "tile"),
        "snap_stick": _cell("break_wood", "snap", "wood", "stick"),
        "crack_plank": _cell("break_wood", "crack", "wood", "plank"),
        "crack_ice": _cell("break_ice", "crack", "ice", "cube", size=2.0),
        "crack_plastic": _cell("break_wood", "crack", "plastic", "block"),
        "crush_can": _cell("crush_can", "crush", "metal", "can"),
        "crush_bottle": _cell("crush_bottle", "crush", "plastic", "container"),
        "crush_box": _cell("crush_bottle", "crush", "cardboard", "box"),
        "creak_wood": _cell("creak_wood", "creak", "wood", "plank"),
        "creak_door": _cell("creak_wood", "creak", "wood", "door"),
        "squeak_plastic": _cell("squeak_rub", "squeak", "plastic", "block"),
        "squeak_glass": _cell("squeak_rub", "squeak", "glass", "pane"),
    })
    return P


PRESETS: dict[str, dict] = _presets()


def source(name_or_params) -> dict:
    """Where a cell's numbers come from: the object ("fitted" / "thin" /
    "extrapolated", and its cell) and the action statistics (the fitted cell
    used, and whether it is the cell's own)."""
    p = PRESETS[name_or_params] if isinstance(name_or_params, str) else name_or_params
    cell, k = cell_of(p["material"], p.get("obj"))
    _, src = family(cell)
    if k != 1.0 or cell not in lib.OBJECTS:
        src = "extrapolated" if src == "fitted" and (p["material"], p.get("obj")) in DERIVED and k != 1.0 else src
    base = _SAME.get(p["action"], p["action"])
    out = {"object": cell, "object_source": src, "size_factor": k}
    if base != "hit" or p["action"] == "knock":
        st, used = _stat(p.get("fit") or None, "knock" if p["action"] == "knock" else base, _material(cell))
        out.update(action_fit=used, action_source="fitted" if used and used == p.get("fit") and not st.get("thin") else
                   ("thin" if used == p.get("fit") else "borrowed"))
    return out


def render(name_or_params, n: int, sr: int, rng: np.random.Generator, *, channels: int = 2, **controls) -> np.ndarray:
    """A named cell (or a params dict: action, material, obj, fit, defaults)
    as (n, 2) float64 (or (n,) with channels=1).

    Controls: effort, size, hardness, striker, position, surface, damping,
    count, duration, speed, load, vary, crng, spin (see `raw`).

    Level: the raw render times the preset's fitted level gain (`LEVEL_DB`,
    0 dB unless the preset needs one), then the guard. The gain is one number
    per preset, set so that at the default controls nine renders in ten peak
    within the guard's cap (`scripts/fit_solids_level.py`): contacts that pile
    up are turned down by the preset, not by the render, so the level still
    varies from render to render and with effort as it should, and the guard
    is a safety for the outliers instead of what sets the level."""
    out, cap = raw(name_or_params, n, sr, rng, **controls)
    out = out * level_gain(name_or_params)
    pk = float(np.abs(out).max()) if out.size else 0.0
    if pk > cap:
        out *= cap / pk
    return out.mean(axis=1) if channels == 1 else out


def level_gain(name_or_params) -> float:
    """The preset's fitted level gain (linear; 1 for a params dict or a preset without one)."""
    name = name_or_params if isinstance(name_or_params, str) else None
    return float(10.0 ** (LEVEL_DB.get(name, 0.0) / 20.0)) if name else 1.0


def raw(name_or_params, n: int, sr: int, rng: np.random.Generator, *, effort: float = 1.0, size: float = 1.0,
        hardness: float = 0.5, striker: str | None = None, position: float | None = None, surface=None,
        damping: float = 1.0, count: int | None = None, duration: float | None = None, speed: float = 1.0,
        load: float = 1.0, vary: float = 1.0, crng: np.random.Generator | None = None,
        spin: bool | None = None) -> tuple[np.ndarray, float]:
    """(the render (n, 2) before its level gain and the guard, the guard's cap)."""
    if isinstance(name_or_params, str):
        if name_or_params not in PRESETS:
            raise KeyError(f"unknown solids preset {name_or_params!r}")
        p = PRESETS[name_or_params]
    else:
        p = dict(name_or_params)
    action = p["action"]
    if action not in ACTIONS:
        raise KeyError(f"unknown action {action!r}; known: {', '.join(ACTIONS)}")
    base = _SAME.get(action, action)
    # a cell's own defaults multiply / stand in for the controls
    usize = float(size)  # what lands on a surface stays in contact that much longer (Hertz: (m^2 / R)^(1/5) ~ size)
    size = float(size) * float(p.get("size", 1.0))
    speed = float(speed) * float(p.get("speed", 1.0))
    load = float(load) * float(p.get("load", 1.0))
    surface = p.get("surface") if surface is None else surface
    spin = bool(p.get("spin", False)) if spin is None else bool(spin)
    effort = max(float(effort), 1e-3)
    n = int(n)
    if n <= 0:
        return np.zeros((0, 2)), 1.0

    hrng = np.random.default_rng(int(rng.integers(1 << 31)))  # contacts: when, where, how hard
    cell, k = cell_of(p["material"], p.get("obj"))
    obj = _Obj(cell, k, crng, vary, size, damping)
    surf = None
    if surface:
        sc, sk = cell_of(*surface) if isinstance(surface, (tuple, list)) else _surface(surface)
        surf = _Obj(sc, sk, crng, vary)
    st, _ = _stat(p.get("fit") or None, "knock" if action == "knock" else base, obj.material)
    cal = lib.CALIB.get(p.get("fit") or "", {})
    if isinstance(name_or_params, str) and name_or_params in lib.PRESET_CAL:
        # a preset that borrows a cell's fit: what of it its own recordings' activity and floor set apart
        cal = {**cal, **lib.PRESET_CAL[name_or_params]}
        # `damp_x`: how much harder the preset's object is held than the cell's recorded one (its modes ring
        # damp_x times shorter: a lid dropped rings out where the cutlery the fit stands on does not)
        obj.damping *= float(cal.get("damp_x", 1.0))
    dur = n / sr
    kw = dict(hardness=hardness, striker=striker)
    out = np.zeros((n, 2))
    lone = False  # one contact on its own: nothing lands on anything, so nothing is turned down

    def both(times, amps, direct: int = 4, sizes=None, parts=ALL, target=obj, couple: float = 1.0, lvar=False, **more):
        """Contacts on `target`: the first `direct` rendered one by one (each its own draw), the rest by kernel."""
        y = np.zeros((n, 2))
        times, amps = np.asarray(times, dtype=float), np.asarray(amps, dtype=float) * couple
        # the quiet ones are not worth a draw of their own (hand: 14 dB under the loudest)
        dm = np.zeros(len(times), dtype=bool)
        if sizes is None and len(times):
            dm = (np.arange(len(times)) < direct) & (amps >= 0.2 * amps.max())
        for i in np.nonzero(dm)[0]:
            at = int(round(times[i] * sr))
            if at >= n - 8:
                continue
            nk = min(n - at, int(target.ring() * sr))
            u = float(hrng.uniform(0.08, 0.92))  # every later contact lands somewhere else (its colour, not its level)
            pos = position if (i == 0 or vary <= 0.0) else u
            y[at : at + nk] += target.hit(nk, sr, rng, hrng, effort=float(amps[i]), position=pos, parts=parts,
                                          level_var=lvar, **{**kw, **more})
        if not dm.all():
            y += _impacts(target, times[~dm], amps[~dm], n, sr, rng, hrng, sizes=None if sizes is None else sizes[~dm],
                          parts=parts, **{**kw, **more})
        return y

    if base == "hit":
        if action == "tap":
            kw["striker"] = striker or "nail"
            effort *= 0.5
        if action == "knock":
            kw["striker"] = striker or "knuckle"
            # a knock is a schedule like a drop's: fitted first interval, interval ratio (about 1), level step,
            # count, and the door's own chatter
            ts, am = bounce_times(st, hrng, effort, count, vary, cal, grow=0.0)
            ts, c = ts + 0.004, len(ts)
        else:
            c = int(count) if count is not None else 1
            ts = 0.004 + 0.22 * np.arange(c) * (1.0 + 0.05 * vary * hrng.standard_normal(c))
            am = np.full(c, effort) * 10.0 ** (vary * 1.0 * hrng.standard_normal(c) * (c > 1) / 20.0)
        one = action == "hit" and c == 1  # a lone hit carries the fitted level spread itself
        lone = one and surf is None
        out += both(ts, am, direct=12, lvar=one)
        if surf is not None:
            out += both(ts, am, direct=12, target=surf, couple=0.5)

    elif base in ("drop", "spin"):
        if base == "drop":
            ts, am = bounce_times(st, hrng, effort, count, vary, cal)
        else:  # set spinning: it lands once or twice first
            ts, am = bounce_times(_stat("drop_coin", "drop", obj.material)[0], hrng, 0.5 * effort, 2, vary)
        ts = ts + 0.004
        if base == "spin" or spin:
            sst = st if base == "spin" else _stat("spin_coin", "spin", obj.material)[0]
            t0 = 0.0 if base == "spin" else float(ts[-1]) + 0.05
            # set spinning after a drop, it settles in what the preset's recordings leave it (`spin_s`, where fitted)
            sd = duration if (duration or base == "spin") else cal.get("spin_s")
            out += _contact(obj, surf, sst, lib.CALIB.get("spin_coin", {}), "spin", n, sr, rng, hrng, effort, sd, speed,
                            load, None, vary, kw, t0=t0,
                            gain=1.0 if base == "spin" else 0.3 * 10.0 ** (float(cal.get("spin_db", 0.0)) / 20.0))
        out += both(ts, am)
        if surf is not None:
            out += both(ts, am, direct=2, target=surf, couple=0.5, contact=usize)

    elif base in ("rattle", "crush"):
        T = min(float(duration) if duration else _g(st, "dur", 1.5, 0.3, 6.0), dur)
        # contacts overlap and hide one another: `rate_x` (analysis-by-synthesis) makes the rendered
        # sound measure the fitted collision rate
        rate = _g(st, "rate", 12.0, 2.0, 60.0) * float(cal.get("rate_x", 1.0)) * float(cal.get("rate_k", 1.0))
        cv = _g(st, "cv", 1.0) * float(cal.get("cv_x", 1.0))
        if base == "rattle":
            rate *= (count / 8.0) if count else 1.0  # hand: the recordings hold about eight items
            depth = float(np.clip((_g(st, "shake_db", 0.0) - 6.0) / 20.0, 0.0, 0.9))
            depth = float(np.clip(cal.get("shake_depth", depth), 0.0, 0.98))
            ts, am = shower_times(rng, hrng, T, rate, cv, _g(st, "lv_sd", 5.0, 1.0, 12.0), 0.0,
                                  _g(st, "shake", 4.0, 1.5, 12.0), depth)
            sizes = None
        else:
            ts, am = shower_times(rng, hrng, T, rate, cv, _g(st, "lv_sd", 5.0, 1.0, 12.0),
                                  _g(st, "db_s", 0.0, -30.0, 6.0))
            if count:
                ts, am = ts[: int(count)], am[: int(count)]
            # every buckle is a smaller facet of the shell giving way (hand: three facet sizes)
            sizes = np.asarray([1.0, 0.8, 0.62])[hrng.integers(0, 3, len(ts))]
        am = am * effort * 0.6
        ts = ts + 0.004
        more = {}
        if base == "crush":
            # a shell giving way is not struck: every buckle is a snap of the sheet (its rough part, raised by the
            # fitted `crack_db`) on a body the hand and its own folds hold (ringing `cut` times shorter)
            more = dict(damping=float(cal.get("cut", 6.0)), gains={"resid": float(cal.get("crack_db", 9.0))})
        out += _impacts(obj, ts, am, n, sr, rng, hrng, sizes=sizes, K=4 if sizes is None else 2, pan=0.2, **more, **kw)
        if surf is not None:
            out += _impacts(surf, ts, am * 0.5, n, sr, rng, hrng, K=3, contact=usize, **kw)
        if base == "crush" and st.get("lv_band") is not None:
            # the sheet tearing at every buckle, as in a fracture (`_break`): noise in the recordings' own
            # colour at `grit_db` re the buckle, falling off in `grit_ms` (both fitted)
            out += _grit(ts, am * 10.0 ** (float(cal.get("grit_db", -12.0)) / 20.0), n, sr, rng, hrng, st["lv_band"],
                         float(cal.get("grit_ms", 4.0)), K=3, pan=0.2)

    elif base == "break":
        out += _break(obj, surf, st, cal, action, n, sr, rng, hrng, effort, count, vary, kw)

    elif base in ("scrape", "roll"):
        out += _contact(obj, surf, st, cal, base, n, sr, rng, hrng, effort, duration, speed, load, count, vary, kw)

    elif base == "creak":
        out += _creak(obj, st, cal, n, sr, rng, hrng, effort, duration, speed, load, vary, kw)

    out = _fade(_hp(out, sr), sr)
    # contacts that land on one another add up: the whole render is turned down (never a part of it) so that
    # its peak stays within 3 dB of what one contact at this effort (speed, load) makes. A lone hit is that one
    # contact: energy-normalised, a harder striker makes it peakier (a shorter pulse), not louder, and is left so
    # up to LONE above that
    return out, PEAK * effort * max(speed, 1.0) * max(load, 1.0) ** 0.5 * (LONE if lone else 1.0)


for _p in PRESETS.values():  # every cell says where its numbers come from; only "fitted" ones are fitted claims
    _p["source"] = source(_p)
    _s = (_p["source"]["object_source"], _p["source"].get("action_source", "fitted"))
    # True: object and action both fitted from three sources or more; "thin": fitted, but from fewer; False: not this cell's own
    _p["fitted"] = True if _s == ("fitted", "fitted") else ("thin" if set(_s) <= {"fitted", "thin"} else False)


def _surface(name: str) -> tuple[str, float]:
    """A surface given by name: an object cell ("wood_table") or material_object ("stone_floor")."""
    if name in lib.OBJECTS or name in DONOR:
        return name, 1.0
    mat, _, ob = name.partition("_")
    return cell_of(mat, ob or None)


FRAG = np.geomspace(0.1, 0.6, 7)  # fragment sizes re the object (hand: the range; their shares follow n(s) ~ s^-2)


def _break(obj, surf, st, cal, action, n, sr, rng, hrng, effort, count, vary, kw) -> np.ndarray:
    """Fracture as the recordings show it: the crack (the impact on the whole
    object, which stops being one resonator while it breaks: its ring is cut
    short and its rough part is the fracture itself), then what the fit
    counts after it: `n` contacts whose arrivals thin out exponentially (mean
    `tau`), at the fitted level re the crack (mean, spread, trend in dB / s).

    For `break` and `shatter` the contacts are fragments: sizes by the power
    law n(s) ~ s^-2 (each one the object scaled down, so pitch goes as
    1 / size), every fragment landing and bouncing with a restitution of its
    own, over the wash of the debris too small to count. `crack` and `snap`
    let go of nothing: the contacts are fibres, or the crack front, giving
    way one after another, short and damped by what they are still part of."""
    out = np.zeros((n, 2))
    at = int(0.004 * sr)
    nk = min(n - at, int(obj.ring() * sr))
    cut = float(cal.get("cut", 4.0))  # how much shorter the object and its pieces ring than the whole one did
    first = obj.hit(nk, sr, rng, hrng, effort=effort, damping=cut, gains={"resid": float(cal.get("crack_db", 6.0))},
                    level_var=False, **kw)
    # the fracture is the event's loudest contact: peak = effort (the fitted levels of the rest are re this)
    out[at : at + nk] += first * (effort / max(float(np.abs(first).max()), 1e-9))
    # the material tearing, besides the pieces ringing: noise in the recordings' own colour (`lv_band`) at
    # `grit_db` re every contact (the crack, the pieces, the debris), falling off in `grit_ms` (both fitted; the
    # crack tears three times longer, hand)
    gl = st.get("lv_band")

    def tear(times, amps, ms_x=1.0, K=3, pan=0.3):
        if gl is None:
            return 0.0
        g = 10.0 ** (float(cal.get("grit_db", -12.0)) / 20.0)
        return _grit(times, np.asarray(amps) * g, n, sr, rng, hrng, gl, ms_x * float(cal.get("grit_ms", 4.0)), K=K, pan=pan)

    fall = action in ("break", "shatter")
    nfit = _g(st, "n", 12.0, 0.0, 80.0) * float(cal.get("n_x", 1.0)) * (1.6 if action == "shatter" else 1.0)  # hand: 1.6
    nc = int(count) if count is not None else int(round(nfit * effort**0.5))
    if nc <= 0:
        return out + tear([at / sr], [effort], 3.0, K=1, pan=0.1)
    tau = _g(st, "tau", 0.4, 0.03, 2.0) * float(cal.get("tau_x", 1.0))
    lv, lv_sd, slope = _g(st, "lv", -14.0, -40.0, -3.0), _g(st, "lv_sd", 6.0, 1.0, 12.0) * max(vary, 0.3), _g(st, "db_s", 0.0, -40.0, 0.0)
    # no two breaks leave the same pieces: the classes themselves move a little (hand: 8 %)
    cls = FRAG * float(cal.get("frag", 1.0)) * np.exp(0.08 * vary * hrng.standard_normal(len(FRAG)))
    pr = 1.0 / cls  # n(s) ds ~ s^-2 ds on classes spaced evenly in log s (Astrom, Linna & Timonen 2004)
    pr = pr / pr.sum()

    def level(t, s, m):
        # a bigger piece is heavier: its contact carries more (level ~ s^1.5: mass ~ s^2 of a plate, speed alike)
        # `lv_add`: what the fitted level re the crack has to be raised by for the render to measure it (contacts
        # overlap and the rendered peak of a damped piece is not its amplitude; analysis-by-synthesis)
        db = np.clip(lv + float(cal.get("lv_add", 0.0)) + slope * (t - tau) + lv_sd * hrng.standard_normal(m), -60.0, 0.0)
        return effort * 10.0 ** (db / 20.0) * (s / np.exp(np.mean(np.log(s)))) ** 1.5

    if fall:
        nf = int(count) if count is not None else max(1, int(round(nc / 2.0)))  # hand: a piece makes about two contacts
        s = cls[hrng.choice(len(cls), nf, p=pr)]
        t0 = 0.012 + hrng.exponential(tau, nf)
        bst, _ = _stat(None, "drop", obj.material)
        e = np.clip(_g(bst, "ratio", 0.5, 0.2, 0.9) * hrng.uniform(0.6, 1.1, nf), 0.15, 0.95)  # hand: the spread
        step = _g(bst, "db_per", -6.0, -14.0, -1.0)
        B = 4  # contacts of one piece at most
        k = np.arange(B)
        # a piece falls a height of its own: first interval ~ sqrt(size), 70 ms for the middle class (hand)
        d = (0.07 * np.sqrt(s / 0.27) * hrng.uniform(0.5, 1.5, nf))[:, None] * e[:, None] ** k * np.exp(
            0.3 * hrng.standard_normal((nf, B)))
        tt = t0[:, None] + np.concatenate([np.zeros((nf, 1)), np.cumsum(d[:, :-1], axis=1)], axis=1)
        aa = level(t0, s, nf)[:, None] * 10.0 ** ((step * k + 2.0 * hrng.standard_normal((nf, B)) * (k > 0)) / 20.0)
        ok = np.ones((nf, B), dtype=bool)
        for j in range(1, B):
            ok[:, j] = ok[:, j - 1] & (d[:, j - 1] >= 0.006) & (aa[:, j] > 0.004 * effort)
        ts, am, ss = tt[ok], np.minimum(aa[ok], effort), np.repeat(s[:, None], B, axis=1)[ok]
    else:
        ss = cls[hrng.choice(len(cls), nc, p=pr)]
        ts = 0.012 + hrng.exponential(tau, nc)
        am = np.minimum(level(ts, ss, nc), effort)
    # a piece lands on its fresh edges: the rough part of its contacts is raised like the crack's
    hold = cal.get("piece_hold")  # the pieces' kernel peak re their effort, held (per preset; see _impacts)
    out += _impacts(obj, ts, am, n, sr, rng, hrng, sizes=ss, K=2, pan=0.3, damping=cut,
                    gains={"resid": float(cal.get("crack_db", 6.0))}, **({"hold": float(hold)} if hold else {}), **kw)
    if fall:
        # the debris: an order of magnitude more pieces, too small to ring in the audible band or to be
        # counted, falling over the same time (hand: 12 per counted contact, sizes; fitted: their level)
        nw = 12 * len(ts)
        tw = 0.006 + hrng.exponential(tau, nw)
        aw = effort * 10.0 ** ((float(cal.get("wash_db", -30.0)) + 4.0 * hrng.standard_normal(nw)) / 20.0)
        sw = (cls[0] * np.asarray([0.5, 0.7]))[hrng.integers(0, 2, nw)]
        out += _impacts(obj, tw, np.minimum(aw, effort), n, sr, rng, hrng, sizes=sw, K=2, pan=0.4, parts=("resid", "trans"),
                        damping=cut, **kw)
    if surf is not None:
        out += _impacts(surf, ts, am * 0.5, n, sr, rng, hrng, K=2, **kw)
    # drawn last, so that the schedule is the one without it
    out += tear([at / sr], [effort], 3.0, K=1, pan=0.1) + tear(ts, am)
    if fall:
        out += tear(tw, np.minimum(aw, effort), pan=0.4)
    return out


def _kernel(obj, sr, rng, hrng, parts, kw, effort=1.0, seconds=1.5) -> np.ndarray:
    nk = int(min(obj.ring(), seconds) * sr)
    return obj.hit(nk, sr, rng, hrng, effort=effort, parts=parts, level_var=False, **kw)


def _contact(obj, surf, st, cal, base, n, sr, rng, hrng, effort, duration, speed, load, count, vary, kw,
             t0: float = 0.0, gain: float = 1.0) -> np.ndarray:
    """Scraping and rolling: fitted roughness noise read at the contact speed,
    radiating directly (with the recording's own colour) and through the
    object's (and the surface's) modes."""
    fc = core.band_centers()
    # a roll or a spin is contacts over a bed: the bed takes the colour of what the recordings hold between
    # their contacts (`lv_bed`), not of the whole sound, which the contacts' ring dominates
    own = st.get("lv_bed") if base in ("roll", "spin") else None
    lv = np.asarray(own or st.get("lv") or (-10.0 - 3.0 * np.log2(fc / 1000.0) ** 2 / 4.0), dtype=float)
    trend, _corner = _smooth_law(lv, fc)
    colour = np.clip(lv - trend, -30.0, 30.0)  # what the recorded object does to the smooth source: fixed, speed or not
    T = max(0.05, min(float(duration) if duration else min(_g(st, "dur", 1.5, 0.3, 6.0), _LEN[base]), n / sr - t0))
    strokes = int(count) if count else 1
    t = np.arange(n) / sr - t0
    if base == "spin":
        # Euler's disk: the wobble rate goes as (time left)^-1/6 (Moffatt 2000) from the fitted rate, the
        # contact point runs round the rim at that rate (so the roughness is read faster and faster), and
        # it all stops dead. 20 ms: where the real disk leaves the ideal law (hand).
        left = np.clip(T - t, 0.0, T)
        f_w = _g(st, "f0", 14.0, 6.0, 60.0) / max(obj.size, 0.05) * ((left + 0.02) / (T + 0.02)) ** (-1.0 / 6.0)
        v = (f_w / f_w[0]) * (t >= 0) * (t < T) * np.clip(t / 0.02, 0, 1) * max(float(speed), 1e-3)
    else:
        v = np.roll(_profile(n, sr, T, strokes, base, float(cal.get("stroke_duty", 1.0))), int(t0 * sr)) * (t >= 0) * max(
            float(speed), 1e-3)
        if base == "roll" and "db_s" in st:
            # a body left to roll slows down as the recordings do: the fitted level trend, half of it as speed
            # (the roughness is read slower) and half as the weaker contact (hand: level ~ speed^2)
            sl = float(np.clip(_g(st, "db_s", 0.0), -40.0 / T, 6.0 / T))
            v = 10.0 ** (sl * np.clip(t, 0.0, T) / 40.0) * np.clip(t / 0.03, 0, 1) * np.clip((T - t) / 0.08, 0, 1) * (t >= 0)
            v = v / max(float(v.max()), 1e-9) * max(float(speed), 1e-3)
    # the envelope's own unrest. The fitted depth holds the stroke's rise and fall too, which the profile already
    # makes: `depth_x` (analysis-by-synthesis) is the share left for the unrest
    depth = float(cal.get("depth_x", 0.5)) * _g(st, "depth", 3.0, 0.5, 16.0) * max(vary, 0.0)
    corner = _g(st, "corner", 6.0, 1.0, 40.0)
    v = v * 10.0 ** (depth * _ou(hrng, n, sr, corner) / 20.0)
    rot_hz = 0.0
    if base == "roll":
        # rotation: the fitted envelope line when the recordings show one, else geometry (v / 2 pi R at 0.5 m/s)
        size_m = lib.OBJECTS.get(obj.cell, {}).get("size", 0.1) * obj.size
        rot_hz = _g(st, "rot", 0.0) if _g(st, "rot_db", 0.0) > 10.0 else 0.5 / (np.pi * max(size_m, 0.01))
        rot_hz = float(np.clip(rot_hz, 1.0, 40.0)) / max(obj.size, 0.05)
        m = float(np.clip((_g(st, "rot_db", 8.0) - 6.0) / 20.0, 0.08, 0.7))
        ph = 2.0 * np.pi * np.cumsum(rot_hz * v / max(float(speed), 1e-3) * float(speed)) / sr
        v = v * (1.0 + m * (np.cos(ph) + 0.4 * np.cos(2.0 * ph + 1.0)) / 1.4)
    if base == "spin":
        ph = 2.0 * np.pi * np.cumsum(f_w) / sr
        v = v * (1.0 + 0.6 * np.cos(ph))  # the rim's high point passing (hand: depth)
    v = np.maximum(v, 0.0)
    on = np.clip(t / 0.003, 0.0, 1.0) * np.clip((T + 0.01 - t) / 0.01, 0.0, 1.0)  # nothing slides outside the stroke
    colour = colour + _tilt(fc, effort) + float(cal.get("tilt", 0.0)) * np.log2(fc / 1000.0)
    e = _rough(rng, n, sr, np.maximum(v, 1e-4), trend, fc) * load * on
    if base == "roll" and "db_s" in st:
        e = e * (v / max(float(v.max()), 1e-9))
    drive = e
    if base == "spin":  # the level follows the fitted trend (dB / s) instead of the speed
        db = float(np.clip(_g(st, "db_s", 0.0, -12.0, 6.0) + float(cal.get("db_add", 0.0)), -20.0, 20.0))
        lev = 10.0 ** (np.clip(db * (t - 0.5 * T), -40.0, 40.0) / 20.0) * (t >= 0) * (t < T + 0.01)
        e = e * lev
        # the rim: once a turn of the contact point the disk's low side meets the table, and the disk rings.
        # It is this, faster and faster and from less and less height (so each one weaker), that a spinning
        # coin sounds of; `rim_db` (analysis-by-synthesis) is its share against the rolling noise.
        pul = _pulses(n, sr, f_w, hrng, 0.25 * max(vary, 0.0), gate=lev * (t < T) * load)
        a_e, a_p = float(np.sqrt(np.mean(e**2))), float(np.sqrt(np.mean(pul**2)))
        drive = e + pul * (10.0 ** (float(cal.get("rim_db", 10.0)) / 20.0) * a_e / max(a_p, 1e-12))
    # stick-slip: slow and pressed hard, the contact sticks and lets go (Avanzini et al. 2005). The slip rate
    # goes with speed / load; its scale is the fitted creak rate of the material at the recorded speed.
    stick = float(np.clip((load - 1.0) / 1.5, 0.0, 1.0) * np.clip(1.0 - speed / 0.8, 0.0, 1.0)) if base == "scrape" else 0.0
    if stick > 0.0:
        cst, _ = _stat("creak_wood", "creak", obj.material)
        f = _g(cst, "f0", 200.0, 30.0, 1500.0) * np.maximum(v, 0.02) / max(load, 0.2)
        e = (1.0 - stick) * e + stick * 6.0 * _pulses(n, sr, f, hrng, 0.15) * np.clip(v / max(float(v.max()), 1e-9), 0, 1) * load
    direct = _shape(e, sr, fc, colour) * on
    kern = _kernel(obj, sr, rng, hrng, RING, kw, effort=float(cal.get("rim_eff", 0.2)) if base == "spin" else 1.0)
    g_m = 10.0 ** (float(cal.get("modal_db", 6.0 if base == "spin" else -12.0)) / 20.0)
    ring = _conv(drive, kern, n)
    ring *= g_m * float(np.sqrt(np.mean(direct**2)) / max(float(np.sqrt(np.mean(ring**2))), 1e-12))
    d2 = _shape(_rough(rng, n, sr, np.maximum(v, 1e-4), trend, fc) * load * on, sr, fc, colour) * on  # the other ear's share
    y = np.stack([direct, 0.6 * direct + 0.8 * d2], axis=1) + ring
    if surf is not None:
        ks = _kernel(surf, sr, rng, hrng, ALL, kw)
        rs = _conv(drive, ks, n)
        y += rs * (0.5 * float(np.sqrt(np.mean(direct**2)) / max(float(np.sqrt(np.mean(rs**2))), 1e-12)))
    if base == "roll":
        # contacts: where the body meets a grain of the ground or its own flat, both ring (the body most: a
        # bottle clinks). At the recordings' own contact rate (`c_rate`, read on them as on a render; `rate_x`
        # makes the render measure it), as irregular as theirs (`c_cv`: over 1 they come in bursts) and as
        # uneven in level (`c_sd`); more of them, and harder, the faster it goes
        if "c_rate" in st:
            rate = _g(st, "c_rate", 8.0, 0.5, 80.0) * float(cal.get("rate_x", 1.0)) * max(float(speed), 0.05)
        else:
            rate = float(cal.get("bump_rate", 12.0)) * max(float(speed), 0.05)
        ts = t0 + core.event_times(hrng, T, rate, _g(st, "c_cv", 1.0, 0.3, 3.0))
        if len(ts):
            am = 0.15 * 10.0 ** (float(cal.get("bump_db", -10.0)) / 20.0) * np.interp(ts, np.arange(n) / sr, v) * 10.0 ** (
                _g(st, "c_sd", 4.0, 1.0, 12.0) * hrng.standard_normal(len(ts)) / 20.0)
            am /= max(float(speed), 0.05) ** 1.5  # their share of the sound stays what it is at the recorded speed
            am *= 10.0 ** (-float(cal.get("roll_bed_db", 0.0)) / 20.0)  # the bed re the bumps, where a preset sets its own
            g_b = float(np.sqrt(np.mean(direct**2)) / 0.05)
            y += _impacts(obj, ts, am, n, sr, rng, hrng, K=3, **kw) * g_b
            if surf is not None:
                y += _impacts(surf, ts, 0.5 * am, n, sr, rng, hrng, K=3, **kw) * g_b
    # level: RMS 0.1 over the active part at effort 1, speed 1, load 1 (amplitude goes with speed and load)
    act = v > 0.05 * max(float(v.max()), 1e-9)
    ref = float(np.sqrt(np.mean(y[act] ** 2))) if act.any() else 1.0
    return y * (0.1 * gain * effort * max(float(speed), 1e-3) ** 1.0 * load**0.5 / max(ref, 1e-12))


def _creak(obj, st, cal, n, sr, rng, hrng, effort, duration, speed, load, vary, kw) -> np.ndarray:
    """Stick-slip: slips at a wandering rate (fitted median, range and
    wander), in runs (the fitted periodic share), coloured to the fitted band
    spectrum, with the object's own modes ringing underneath."""
    fc = core.band_centers()
    T = min(float(duration) if duration else min(_g(st, "dur", 1.5, 0.3, 6.0), _LEN["creak"]), n / sr)
    t = np.arange(n) / sr
    f0 = (_g(st, "f0", 250.0, 30.0, 4000.0) * float(cal.get("f0_x", 1.0)) * max(float(speed), 0.05) / max(load, 0.2) ** 0.5
          / max(obj.size, 0.05))
    rng_oct = _g(st, "range", 1.0, 0.05, 3.0) / 2.56 * max(vary, 0.05)
    run = _g(st, "run", 0.08, 0.02, 1.0)
    lf = np.log2(f0) + rng_oct * _ou(hrng, n, sr, 0.35 / run) + _g(st, "wander", 20.0, 0.0, 200.0) / 1200.0 * _ou(hrng, n, sr, 30.0)
    f = np.clip(2.0**lf, 15.0, 8000.0)
    voiced = float(np.clip(_g(st, "voiced", 0.5, 0.0, 0.98) * float(cal.get("voiced_x", 1.0)), 0.0, 0.98))
    z = _ou(hrng, n, sr, 0.5 / run)
    thr = float(np.quantile(z, 1.0 - voiced))
    gate = np.clip((z - thr) / 0.25 + 0.5, 0.0, 1.0)
    env = np.clip(t / 0.02, 0, 1) * np.clip((T - t) / 0.06, 0, 1)
    # the friction curve as the recordings show it: the level of a run against its rate (dB / octave; a train
    # of slips of amplitude a at rate f has level ~ a sqrt(f)) gives how a slip's size goes with the time stuck
    law = float(np.clip(0.5 - _g(st, "slope", -3.01, -12.0, 9.0) / 6.02, -1.0, 2.5))
    e = _slips(_pulses(n, sr, f, hrng, 0.12 * max(vary, 0.0), gate, law=law), sr, f, hrng,
               float(cal.get("duty", 0.25)), float(cal.get("grit", 1.0))) * env
    # between the runs the contact slides: plain friction noise, well under the slips. Held against the slips'
    # own level (a fixed 0.03 sat 13 dB under a 1 kHz squeak's runs where the recordings' floor is 38 dB under)
    on_e = e[gate > 0.5]
    a_run = float(np.sqrt(np.mean(on_e**2))) if on_e.size else float(np.sqrt(np.mean(e**2)))
    lv = np.asarray(st.get("lv") or (-10.0 - 3.0 * np.log2(fc / 1500.0) ** 2 / 4.0), dtype=float)
    w = rng.standard_normal(n)
    bt = float(cal.get("bed_tilt", 0.0))
    if bt:
        # the sliding between the runs has a colour of its own, not the runs' harmonics: its slope re them
        # (dB / octave about 1 kHz), set where a preset's recordings' quiet frames show it
        w = _shape(w, sr, fc, bt * np.log2(fc / 1000.0))
        w /= max(float(np.sqrt(np.mean(w**2))), 1e-12)
    e += a_run * 10.0 ** ((float(cal.get("bed_db", -40.0)) + float(cal.get("bed_add", 0.0))) / 20.0) * (1.0 - gate) * env * w
    dens = lv - 10.0 * np.log10(np.gradient(fc))
    on = np.clip((T + 0.01 - t) / 0.01, 0.0, 1.0)
    direct = _shape(e, sr, fc, dens - dens.max() + _tilt(fc, effort, float(speed))
                    + float(cal.get("tilt", 0.0)) * np.log2(fc / 1000.0)) * on
    kern = _kernel(obj, sr, rng, hrng, RING, kw)
    ring = _conv(e, kern, n)
    g_m = 10.0 ** (float(cal.get("modal_db", -10.0)) / 20.0)
    ring *= g_m * float(np.sqrt(np.mean(direct**2)) / max(float(np.sqrt(np.mean(ring**2))), 1e-12))
    y = np.stack([direct, direct], axis=1) + ring
    act = env > 0.05
    ref = float(np.sqrt(np.mean(y[act] ** 2))) if act.any() else 1.0
    return y * (0.1 * effort * load**0.5 / max(ref, 1e-12))


def render_cell(action: str, material: str, obj: str | None = None, n: int | None = None, sr: int = 48000,
                rng: np.random.Generator | None = None, fit: str | None = None, **controls) -> np.ndarray:
    """Any cell of the grid, named or not: `action` on `material` / `obj`.
    `fit` names the action statistics to use (default: the cell's own, else
    the nearest fitted one). `n` defaults to the action's natural length."""
    base = _SAME.get(action, action)
    if fit is None:
        cell, _ = cell_of(material, obj)
        for name, p in PRESETS.items():  # the named cell with the same action and object, if there is one
            if _SAME.get(p["action"], p["action"]) == base and cell_of(p["material"], p.get("obj"))[0] == cell and p["fit"]:
                fit = p["fit"]
                break
    n = int(_LEN.get(base, 2.0) * sr) if n is None else n
    rng = np.random.default_rng(0) if rng is None else rng
    return render({"action": action, "material": material, "obj": obj, "fit": fit or ""}, n, sr, rng, **controls)
