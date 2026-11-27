"""The v11 sounds must not drift either (second baseline file).

``tests/data/render_baseline_v11.json`` holds every new role, bed, act table
row, unknown, motion and bed level as rendered through the resolver. Bit-
identical on the platform that recorded it, 50 ms RMS fingerprint to 1e-6
elsewhere. Re-record (``python scripts/record_render_baseline_v11.py``) when
a resolver row goes active; ``tests/data/render_baseline.json`` stays as is.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from record_render_baseline import fingerprint, render_spec_case  # noqa: E402

DATA = json.loads((ROOT / "tests" / "data" / "render_baseline_v11.json").read_text())
SAME_PLATFORM = (
    DATA["platform"]["system"] == platform.system() and DATA["platform"]["machine"] == platform.machine()
)


@pytest.mark.parametrize("case", DATA["cases"], ids=[c["name"] for c in DATA["cases"]])
def test_v11_render_is_unchanged(case):
    x = render_spec_case(case["spec"])
    if SAME_PLATFORM:
        assert hashlib.sha256(x.tobytes()).hexdigest() == case["sha256"], f"{case['name']} changed"
    else:
        np.testing.assert_allclose(np.array(fingerprint(x)), np.array(case["fp"]), rtol=1e-6, atol=1e-9)


def test_v11_baseline_covers_every_new_word():
    from orb.semantics import NEW_ROLES, NEW_TEXTURES

    names = {c["name"] for c in DATA["cases"]}
    assert {f"role/{r}" for r in NEW_ROLES} <= names
    assert {f"bed/{t}" for t in NEW_TEXTURES} <= names
    assert "unknown" in names
