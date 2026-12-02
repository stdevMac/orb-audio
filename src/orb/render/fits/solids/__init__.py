"""Fitted numbers of the solids engine: generated, numbers only.

Written by `scripts/fit_solids.py` from curated open recordings (CC0 / CC-BY
only). One module per object cell

    PRESET = {...}          a family of the three-part event model
    PROVENANCE = (...)      "cell: clip <id> by <uploader> (<licence>)"

plus `_meta.py`

    OBJECTS     cell -> material, object, nominal size (m), how many clips, thin?
    MATERIALS   material -> decay law T60(f), mode count, ringing share, contact time
    ACTIONS     cell -> contact-schedule statistics of whole recordings
    CALIB       cell -> engine parameters set by analysis-by-synthesis

and `_credits.py`, every clip a number here was measured on. Nothing in this
package is audio.
"""

from __future__ import annotations

import importlib

NAMES: tuple[str, ...] = ()
OBJECTS: dict = {}
MATERIALS: dict = {}
ACTIONS: dict = {}
CALIB: dict = {}

try:  # generated; absent until the first fit is written
    from ._index import NAMES  # noqa: F811
    from ._meta import ACTIONS, MATERIALS, OBJECTS  # noqa: F811
except ImportError:  # pragma: no cover
    pass
try:
    from ._calib import CALIB  # noqa: F811
except ImportError:  # pragma: no cover
    pass
LEVEL_DB: dict = {}  # preset -> level gain (dB, <= 0), written by scripts/fit_solids_level.py
try:
    from ._level import LEVEL_DB  # noqa: F811
except ImportError:  # pragma: no cover
    pass
PRESET_CAL: dict = {}  # preset -> engine parameters over its cell's CALIB, set on that preset's own recordings
try:
    from ._preset_cal import PRESET_CAL  # noqa: F811
except ImportError:  # pragma: no cover
    pass


class _Families(dict):
    """cell -> family preset, each module imported the first time it is asked for."""

    def __missing__(self, name):
        if name not in NAMES:
            raise KeyError(name)
        mod = importlib.import_module(f"{__name__}.{name}")
        self[name] = mod.PRESET
        return mod.PRESET

    def __contains__(self, name):
        return name in NAMES

    def __iter__(self):
        return iter(NAMES)

    def __len__(self):
        return len(NAMES)

    def keys(self):
        return list(NAMES)


FAMILIES = _Families()


def provenance() -> tuple[str, ...]:
    """Every credit line: the prototypes' clips first, then every clip measured."""
    out: list[str] = []
    for name in NAMES:
        out.extend(importlib.import_module(f"{__name__}.{name}").PROVENANCE)
    try:
        out.extend(importlib.import_module(f"{__name__}._credits").CREDITS)
    except ImportError:  # pragma: no cover
        pass
    return tuple(dict.fromkeys(out))
