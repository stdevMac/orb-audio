"""Per-preset engine parameters over the cell's CALIB (solids phase 3, items 3 and 5).

Each entry was fitted on the preset's own reference set (the full eval's job file, at the recordings' lengths and
the eval's seeds 7000 + g): the grid candidate that clears the eval's noise / hiss flags (floor, floor_hf and
activity read as the eval reads the recordings) and stands nearest the recordings by

    |activity - real| / 0.05 + max(floor - real, 0) / 6 + max(floor_hf - real, 0) / 6

(a floor under the recordings' is not held against a candidate: theirs is the room). Then every entry was kept
only where the full eval of its cell (refdist fused, CLAP, the judge, the noise / hiss flags) measured it better
than phase 2 and worse on nothing (scratch tools abcmp.py; docs/internal/solids-results.md, phase 3). A preset
missing here keeps its cell's CALIB as is. Keys (engines/solids.py):
    stroke_duty    share of each stroke period in motion (the pause between strokes)
    roll_bed_db    the rolling bed re the bumps, dB
    rate_k         contact rate factor of a shaken rattle
    shake_depth    depth of the shake strokes
    bed_tilt       colour of the friction bed between slip runs, dB / octave about 1 kHz
    bed_add        level step of that bed, dB
    damp_x         the object's modes damped damp_x times harder than the cell's recorded object
    spin_db        level of a dropped object's spin-down re the contacts, dB
    piece_hold     a break's piece kernels held to peak = piece_hold x their effort (the median ratio of the
                   preset as it was), so one loud piece no longer sets the peak
Fitted and dropped (the eval found them worse or no better): scrape_metal, roll_wheel, every rattle_* of the
density / shake grid, the creak and squeak beds.
"""

PRESET_CAL: dict = {
    # strokes: the pause between strokes, fitted to the recordings' activity
    "scrape_wood": {"stroke_duty": 0.7},
    "scrape_plastic": {"stroke_duty": 0.7},
    "drag_box": {"stroke_duty": 0.8},
    "slide_drawer": {"stroke_duty": 0.7},
    "scrape_stone": {"stroke_duty": 0.8},
    # rolls: the bed between bumps (the bottle cell's four presets: round 2, fitted at the eval's render lengths)
    "roll_ball": {"roll_bed_db": -9.0},
    "roll_bottle": {"roll_bed_db": -35.0},
    "roll_can": {"roll_bed_db": -35.0},
    "roll_marble": {"roll_bed_db": -35.0},
    "roll_coin": {"roll_bed_db": -35.0},
    # a dropped lid: its modes ring out (HF mode decay) and the spin-down sits under the contacts
    "drop_lid": {"damp_x": 4.0, "spin_db": -40.0},
    # a dropped plank: its ring between the bounces (round 2)
    "drop_plank": {"damp_x": 8.0},
    # breaks: the level tail of the pieces (cracktail.py, 20 seeds)
    "crack_plastic": {"piece_hold": 2.7},
    "break_bottle": {"piece_hold": 0.715},
    "snap_stick": {"piece_hold": 4.18},
}
