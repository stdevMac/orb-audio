"""Fitted numbers of the rotary engine: generated, numbers only.

Written by `scripts/fit_rotary.py` (`orb.fit.rotary`) from open recordings
(FSD50K clips under CC0 / CC-BY only; ESC-50 is never used for a number here).
One module per machine family

    PRESET = {...}          speed range, body envelope, order profile, noise by band,
                            cycle statistics, whine, start / stop / rev / load laws
    PROVENANCE = (...)      "family: clip <id> by <uploader> (<licence>)"

Nothing in this package is audio.
"""

from __future__ import annotations

import importlib

NAMES: tuple[str, ...] = ()

try:  # generated; absent until the first fit is written
    from ._index import NAMES  # noqa: F811
except ImportError:  # pragma: no cover
    pass


class _Presets(dict):
    """family -> preset, each module imported the first time it is asked for."""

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


def provenance() -> tuple[str, ...]:
    """Every credit line of every family."""
    out: list[str] = []
    for name in NAMES:
        out.extend(importlib.import_module(f"{__name__}.{name}").PROVENANCE)
    return tuple(dict.fromkeys(out))
