"""Synthesis engines: the fitted three-part model and what is built on it.

Every engine is a module of this package that exposes

    PRESETS: dict[str, dict]                      name -> parameters (numbers only)
    render(name_or_params, n, sr, rng, **controls) -> np.ndarray   (n, 2) float64

`core` is the shared model (modes + residual + transient, and the texture
statistics path). The five physical engines (`solids`, `liquids`, `air`,
`rotary`, `granular`) build on it and register themselves here by name; they
are imported on first use, so importing this package costs nothing. The
contract, the preset format and how to fit a new preset are in
`docs/internal/ENGINES.md`.
"""

from __future__ import annotations

import importlib

ENGINES = ("core", "solids", "liquids", "air", "rotary", "granular")

_loaded: dict = {}


def engine(name: str):
    """The engine module `name` (imported on first use)."""
    if name not in ENGINES:
        raise KeyError(f"unknown engine {name!r}; known: {', '.join(ENGINES)}")
    if name not in _loaded:
        _loaded[name] = importlib.import_module(f"{__name__}.{name}")
    return _loaded[name]


def available() -> tuple[str, ...]:
    """The engines that exist in this build."""
    out = []
    for name in ENGINES:
        try:
            engine(name)
        except ImportError:
            continue
        out.append(name)
    return tuple(out)


def presets() -> dict[str, tuple[str, dict]]:
    """Every preset of every available engine: "engine/name" -> (engine, params)."""
    out = {}
    for e in available():
        for k, v in engine(e).PRESETS.items():
            out[f"{e}/{k}"] = (e, v)
    return out


def render(ref, n: int, sr: int, rng, **controls):
    """Render "engine/preset" (or "preset" alone, looked up in `core`; or a
    params dict, rendered by `core`)."""
    if isinstance(ref, str) and "/" in ref:
        e, name = ref.split("/", 1)
        return engine(e).render(name, n, sr, rng, **controls)
    return engine("core").render(ref, n, sr, rng, **controls)
