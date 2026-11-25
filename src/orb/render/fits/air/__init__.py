"""Fitted presets of the air engine: numbers only, generated.

One module per family, written by `scripts/fit_air.py` from open recordings
(FSD50K clips under CC0 / CC-BY only; ESC-50 is never used for a fit). Each
module holds `PRESET` (bed prototypes with their band levels, gust coupling
and modulation variances and whistles; or the analysed whoosh / burst rows;
calibration) and `PROVENANCE`, the credit line of every clip the numbers
come from. Format: `orb.render.engines.air`.
"""

from __future__ import annotations

import importlib

NAMES: tuple[str, ...] = ()

try:  # the generated index, absent until the first fit is written
    from ._index import NAMES  # noqa: F811
except ImportError:  # pragma: no cover
    pass


class _Presets(dict):
    """name -> preset, each module imported the first time it is asked for."""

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

    def items(self):
        return [(k, self[k]) for k in NAMES]

    def values(self):
        return [self[k] for k in NAMES]

    def get(self, name, default=None):
        return self[name] if name in NAMES else default


PRESETS = _Presets()


def provenance(name: str | None = None) -> tuple[str, ...]:
    """The credit lines of one preset, or of all of them."""
    out: list[str] = []
    for nm in NAMES if name is None else (name,):
        out.extend(importlib.import_module(f"{__name__}.{nm}").PROVENANCE)
    return tuple(out)
