"""Which fit each shipped preset comes from, chosen per sound on the full held-out check.

Phase 4 was not taken wholesale (docs/internal/fitcore-results.md, "Per-sound choice"):

- every event takes its phase 4 fit, because only phase 4 event presets are peak-calibrated
  for the phase 4 core;
- a texture takes phase 4 only when its fused distance to held-out recordings is better by
  more than 0.02, or when phase 4 fixes a user complaint (fan).

The mixed set was scored as a whole on orb2 (final/realmix.json). Each sound scored exactly
what its chosen phase scored alone. Phase 3 texture presets render bit-identically on the
phase 4 core (60 of 60 renders).

Sources:
- phase 3 = the fits of commit 2131c53 (box: fitcore/fits_out);
- phase 4 = the run7 refit, commit 7bd9d52 (box: fitcore/fits_out7).

CHOICE maps name -> (phase, md5 of src/orb/render/fits/<name>.py). Its test,
tests/test_fit_choice.py, fails when a fit file and this table disagree. A refit of any sound
must update its row.

Phase 5 (stored residual envelopes for the hits and steps, dense step events, curated
reference lists, the fire bed and burst levels) is chosen per sound by the same rule, on the
same held-out items for every phase:

- a sound takes phase 5 only when its fused distance is better than its current choice by
  more than 0.02 and it passes the noise check; a sound phase 5 makes worse stays where it is;
- only a phase 5 fit may carry `renv` (its test checks this);
- HELD maps name -> {phase: fused distance on the full held-out check}, as measured. When a
  row is there, the chosen phase must be the best one, within 0.02, or be named in KEPT with
  its reason.

Phase 5 sources: the fits made by the code of commit fda6927 (box: fitcore/p5/fits5). The
scores in HELD are one run each of phases 3, 4 and 5 on the same tree and the same held-out
items (box: fitcore/p5/real3all.json, real4all.json, real5.json; table in
docs/internal/fitcore-results.md). Phase 3 is not measured for events (not eligible), and a
texture that phase 5 did not refit (its phase 5 file is its phase 4 file) has no phase 5 entry.
hail has no row: the reference store holds no hail class, so it has no fused distance and keeps
its phase.
"""

PHASE_COMMIT: dict[int, str | None] = {3: "2131c53", 4: "7bd9d52", 5: "fda6927"}

MARGIN = 0.02  # fused distance a later phase must win by

HELD: dict[str, dict[int, float]] = {  # fused distance, same held-out items for every phase (orb2 fitcore/p5)
    "bubbles": {3: 0.493, 4: 0.549},
    "ceramic_clink": {4: 0.887, 5: 1.01},
    "coin_drop": {4: 0.809, 5: 0.829},
    "door_slam": {4: 0.754, 5: 0.728},
    "drill": {3: 0.748, 4: 0.881},
    "engine_idle": {3: 0.474, 4: 0.518},
    "fan": {3: 0.361, 4: 0.386},
    "fire_crackle": {3: 0.612, 4: 0.617, 5: 0.589},
    "glass_clink": {4: 0.754, 5: 0.695},
    "gravel_step": {4: 0.865, 5: 0.812},
    "leaves_step": {4: 0.939, 5: 1.034},
    "metal_hit": {4: 0.776, 5: 0.763},
    "paper_crumple": {3: 0.548, 4: 0.607, 5: 0.403},
    "pouring_water": {3: 0.625, 4: 0.513},
    "rain": {3: 0.459, 4: 0.512},
    "sand": {3: 0.808, 4: 0.705},
    "snow_step": {4: 0.855, 5: 0.778},
    "splash": {4: 1.012, 5: 0.78},
    "steam_hiss": {3: 0.702, 4: 0.735},
    "stream": {3: 0.246, 4: 0.216},
    "vacuum": {3: 0.581, 4: 0.531},
    "water_drip": {4: 0.96, 5: 0.835},
    "waves": {3: 0.189, 4: 0.205},
    "wind": {3: 0.537, 4: 0.652},
    "wood_knock": {4: 0.612, 5: 0.569},
}

KEPT: dict[str, str] = {  # name -> why its phase is not the best-scoring one
    "fan": "phase 4 fixes a user complaint",
}

CHOICE: dict[str, tuple[int, str]] = {
    "bubbles": (3, "5276fb49ceb3553c58e781b09c3914b8"),
    "ceramic_clink": (4, "d9a79999b2b49459ed0bc4197a5a98e8"),
    "coin_drop": (4, "6cb42bb65ee2a395b18a207dec9be6f5"),
    "door_slam": (5, "e3345cf4a8ff2058912a264a64f91c9b"),
    "drill": (3, "278ac8889c545a9f8a9dba1e4b77775c"),
    "engine_idle": (3, "8a9415621e59e285ed1b79eb038fae36"),
    "fan": (4, "f5caff58645b83e1b7f277a4093bb1c0"),
    "fire_crackle": (5, "a87bd0fe0452af41516653d3827d287a"),
    "glass_clink": (5, "dc54fed247626a78383b3e1c58c29a26"),
    "gravel_step": (5, "233363835d1a26627443a4a81323a643"),
    "hail": (3, "b19f2cf4bad99c85eb87d86be74a90aa"),
    "leaves_step": (4, "e09c7c76f725e7866aab53a2808cc0f9"),
    "metal_hit": (4, "655a4c18b12377b191ac11226412d775"),
    "paper_crumple": (5, "e7ae432c0ac57acc6cfd0dea1210004a"),
    "pouring_water": (4, "10b18f80ce5284c3a59d981e78c1e09f"),
    "rain": (3, "dbd4688c8e22029a2755ab0b85751a1e"),
    "sand": (4, "279362ffd231b9359dd0756a233de0a7"),
    "snow_step": (5, "f9d4def66ac2ecb295fd736450cb09b3"),
    "splash": (5, "b53a00e05c772204cac06076897d547e"),
    "steam_hiss": (3, "5000194a0dde489efcdfa2df94e57836"),
    "stream": (4, "81ab47fcae71a427438cc771514c4a64"),
    "vacuum": (4, "7e77cf4c147b4f6617c76091928af4a8"),
    "water_drip": (5, "5a2526938c638b0f8215ed865113f288"),
    "waves": (3, "f64e9dc25d97f4c10d5d795ad18df376"),
    "wind": (3, "a3db262c12bff1cc5264d92e7dd09624"),
    "wood_knock": (5, "ca968e8680fd69a36806a9a6459d2f11"),
}
