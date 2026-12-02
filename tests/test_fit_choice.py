"""The shipped fits match the per-sound phase choice in orb.render.fits._choice."""

import hashlib
from pathlib import Path

from orb.render import fits
from orb.render.fits import _choice
from orb.render.fits._index import NAMES

FITS_DIR = Path(fits.__file__).parent


def test_every_shipped_fit_has_a_choice_row_and_back():
    assert set(_choice.CHOICE) == set(NAMES)


def test_every_fit_file_matches_its_choice_row():
    bad = []
    for name, (phase, md5) in sorted(_choice.CHOICE.items()):
        got = hashlib.md5((FITS_DIR / f"{name}.py").read_bytes()).hexdigest()
        if got != md5:
            bad.append(f"{name}: table phase {phase} md5 {md5}, file md5 {got}")
    assert not bad, "fit files and _choice.CHOICE disagree (update the row after a refit):\n" + "\n".join(bad)


def test_events_take_phase_4_or_5():
    # only the phase 4 and 5 event presets are peak-calibrated for the phase 4 core
    for name, (phase, _) in _choice.CHOICE.items():
        if fits.PRESETS[name].get("kind") != "texture":
            assert phase in (4, 5), name
    assert set(p for p, _ in _choice.CHOICE.values()) <= set(_choice.PHASE_COMMIT)


def test_a_phase_is_chosen_only_once_committed():
    for name, (phase, _) in _choice.CHOICE.items():
        assert _choice.PHASE_COMMIT[phase], f"{name}: phase {phase} has no commit yet"


def _has_renv(obj) -> bool:
    if isinstance(obj, dict):
        return "renv" in obj or any(_has_renv(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_has_renv(v) for v in obj)
    return False


def test_only_phase_5_fits_carry_stored_envelopes():
    for name, (phase, _) in _choice.CHOICE.items():
        if phase < 5:
            assert not _has_renv(fits.PRESETS[name]), name


def test_the_chosen_phase_scores_best_or_is_kept_for_a_reason():
    assert set(_choice.HELD) <= set(_choice.CHOICE)
    assert set(_choice.KEPT) <= set(_choice.CHOICE)
    for name, scores in _choice.HELD.items():
        phase = _choice.CHOICE[name][0]
        assert phase in scores, f"{name}: chosen phase {phase} not measured"
        if name in _choice.KEPT:
            continue
        best = min(scores.values())
        assert scores[phase] <= best + _choice.MARGIN, f"{name}: phase {phase} {scores[phase]:.3f}, best {best:.3f}"
        # a later phase is taken over an earlier one only when it wins by the margin
        for p, v in scores.items():
            if p < phase:
                assert scores[phase] < v - _choice.MARGIN, f"{name}: phase {phase} over {p} without the margin"
