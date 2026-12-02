"""Public API for ORB.

Two entry points, one for each path through the engine.

Model-free DSP (needs only numpy)::

    from orb.api import render_spec
    audio = render_spec({
        "duration": 6.0, "texture": "wind", "mood": "bright",   # or "none"
        "events": [{"role": "whoosh", "t": 1.0, "dur": 0.9,
                    "gain_db": -6.0, "pan": -0.5, "seed": 42}],
    })

Full pipeline (needs torch and the planner weights)::

    from orb.api import generate
    out = generate("6.00-second bright cue, wind bed, with whoosh @1.00 0.90s -6dB L2 #2a")
    out["audio"]   # (n, 2) float32, 48 kHz
    out["spec"]    # the planned Spec as a dict

Every function is deterministic for a given input and seed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .eval.audit import audit_waveform, passes
from .grammar import NO_BED, NO_SPACE, Spec, SpecEvent, parse_caption, score_from_spec
from .render.mix import render as _render_score
from .semantics import SEMANTIC_FIELDS
from .spacewords import V2_RULES, SpaceHint, apply_space, carry, read_space, strip_caption
from .render.resolve import resolve_spec_report
from .unknowns import Unknown, UnsupportedPrompt, find_unknowns, merge_unknowns  # noqa: F401 (Unknown: re-export)

SAMPLE_RATE = 48000
# ``None`` means "find the weights": see :func:`resolve_planner_path`.
DEFAULT_PLANNER: str | None = None
DEFAULT_DETAIL: str | None = None
PLANNER_HUB_REPO = "marcosmaceo/orb-planner"


# -- spec <-> dict ---------------------------------------------------------


def spec_to_dict(spec: Spec) -> dict[str, Any]:
    """A JSON-serialisable view of a Spec.

    ``bed_db`` and an event's ``params`` are included only when they are set,
    so a planner Spec (which never sets either) serialises exactly as before.
    """
    out = {
        "duration": float(spec.duration),
        "texture": spec.texture,
        "mood": spec.mood,
        "events": [
            {
                "role": e.role,
                "t": float(e.t),
                "dur": float(e.dur),
                "gain_db": float(e.gain_db),
                "pan": float(e.pan),
                "seed": int(e.seed),
                **({"params": dict(e.params)} if e.params else {}),
                **({"distance": float(e.distance)} if e.distance is not None else {}),
                **{k: v for k, v in e.semantics().items() if v is not None},
            }
            for e in spec.events
        ],
    }
    if spec.bed_db is not None:
        out["bed_db"] = float(spec.bed_db)
    if spec.space != NO_SPACE:
        out["space"] = spec.space
    if spec.bed_level is not None:
        out["bed_level"] = spec.bed_level
    return out


def _semantic_kwargs(e: dict[str, Any]) -> dict[str, str]:
    """An event dict's v11 semantic fields (`orb.semantics.SEMANTIC_FIELDS`), when set."""
    out = {}
    for k in SEMANTIC_FIELDS:
        v = e.get(k)
        if v is not None:
            if not isinstance(v, str):
                raise ValueError(f"{k} must be a string")
            out[k] = v
    return out


def dict_to_spec(data: dict[str, Any]) -> Spec:
    """Inverse of :func:`spec_to_dict`.

    Besides the planner's fields, a hand-written Spec may set ``texture`` to
    ``"none"`` (no bed: digital silence between events) and ``bed_db``, the
    bed level relative to the foreground in [-60, -6] dB (default -40). An
    event may carry ``params``, renderer parameters for that one event (see
    ``orb.grammar.EVENT_PARAMS``): ``{"f0": 440.0}`` puts a bell on a note.
    """
    bed_db = data.get("bed_db")
    if bed_db is not None and (isinstance(bed_db, bool) or not isinstance(bed_db, (int, float))):
        raise ValueError("bed_db must be a number")
    events = [
        SpecEvent(
            role=e["role"],
            t=float(e["t"]),
            dur=float(e["dur"]),
            gain_db=float(e.get("gain_db", -12.0)),
            pan=float(e.get("pan", 0.0)),
            seed=int(e.get("seed", 0)),
            params=e.get("params"),
            distance=e.get("distance"),
            **_semantic_kwargs(e),
        )
        for e in data.get("events", [])
    ]
    bed_level = data.get("bed_level")
    if bed_level is not None and not isinstance(bed_level, str):
        raise ValueError("bed_level must be a string")
    return Spec(
        duration=float(data["duration"]),
        texture=str(data["texture"]),
        mood=str(data["mood"]),
        events=events,
        bed_db=None if bed_db is None else float(bed_db),
        space=str(data.get("space", NO_SPACE)),
        bed_level=bed_level,
    )


# -- models ----------------------------------------------------------------

# The repository root when running from a checkout (src/orb/api.py -> ../..).
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _weight_dirs() -> list[Path]:
    """Local folders searched for weights: ./weights, then the checkout's weights/."""
    dirs = [Path.cwd() / "weights", _REPO_ROOT / "weights"]
    out: list[Path] = []
    for d in dirs:
        if d.resolve() not in [o.resolve() for o in out]:
            out.append(d)
    return out


def _in_dir(d: Path, name: str) -> Path | None:
    """``<name>.pt``, else ``<name>.safetensors`` with its ``config.json``, in ``d``."""
    pt = d / f"{name}.pt"
    if pt.is_file():
        return pt
    st = d / f"{name}.safetensors"
    if st.is_file() and (d / "config.json").is_file():
        return st
    return None


def _explicit(path: str | Path, name: str, source: str) -> Path:
    p = Path(path).expanduser()
    if p.is_dir():
        found = _in_dir(p, name)
        if found is None:
            raise FileNotFoundError(
                f"{source} is a folder without {name}.pt or {name}.safetensors + config.json: {p}"
            )
        return found
    if not p.is_file():
        raise FileNotFoundError(f"{source} points at a file that does not exist: {p}")
    return p


def _hub_snapshot(repo_id: str, name: str) -> Path:
    """Download ``<name>.safetensors`` + ``config.json`` from the Hub (cached)."""
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(repo_id=repo_id, allow_patterns=[f"{name}.safetensors", "config.json"])
    )


def resolve_planner_path(path: str | Path | None = None) -> Path:
    """Find the planner weights.

    Order: ``path`` -> ``$ORB_PLANNER`` -> ``./weights/planner.pt`` -> the
    checkout's ``weights/planner.pt`` -> ``planner.safetensors`` + ``config.json``
    in those folders -> a Hugging Face Hub download of ``marcosmaceo/orb-planner``
    (only if ``huggingface_hub`` is installed). An explicit path or env var that
    does not exist is an error, never silently skipped.
    """
    import os

    if path is not None:
        return _explicit(path, "planner", "planner path")
    env = os.environ.get("ORB_PLANNER")
    if env:
        return _explicit(env, "planner", "$ORB_PLANNER")
    dirs = _weight_dirs()
    for d in dirs:
        if (d / "planner.pt").is_file():
            return d / "planner.pt"
    for d in dirs:
        found = _in_dir(d, "planner")
        if found is not None:
            return found
    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        hub_error = "huggingface_hub is not installed"
    else:
        try:
            found = _in_dir(_hub_snapshot(PLANNER_HUB_REPO, "planner"), "planner")
            if found is not None:
                return found
            hub_error = f"{PLANNER_HUB_REPO} has no planner.safetensors + config.json"
        except Exception as e:  # network, auth, offline mode
            hub_error = f"download from {PLANNER_HUB_REPO} failed: {e}"
    raise FileNotFoundError(
        "ORB planner weights not found (searched $ORB_PLANNER, "
        + ", ".join(str(d) for d in dirs)
        + f"; {hub_error}). Fix: pip install 'orb-audio[hub]' to download them from "
        f"https://huggingface.co/{PLANNER_HUB_REPO}, or pass planner_path=/ set ORB_PLANNER "
        "to a planner.pt / planner.safetensors. Rendering a Spec dict with render_spec() "
        "needs no weights."
    )


def resolve_detail_path(path: str | Path | None = None) -> Path:
    """Find the optional detail weights (CC BY-NC-4.0, never auto-downloaded).

    Order: ``path`` -> ``$ORB_DETAIL`` -> ``./weights/detail.pt`` -> the
    checkout's ``weights/detail.pt`` -> ``detail.safetensors`` + ``config.json``
    in those folders.
    """
    import os

    if path is not None:
        return _explicit(path, "detail", "detail path")
    env = os.environ.get("ORB_DETAIL")
    if env:
        return _explicit(env, "detail", "$ORB_DETAIL")
    dirs = _weight_dirs()
    for d in dirs:
        if (d / "detail.pt").is_file():
            return d / "detail.pt"
    for d in dirs:
        found = _in_dir(d, "detail")
        if found is not None:
            return found
    raise FileNotFoundError(
        "ORB detail weights not found (searched $ORB_DETAIL, "
        + ", ".join(str(d) for d in dirs)
        + "). They are optional, CC BY-NC-4.0 (non-commercial) and not downloaded "
        "automatically: get them from https://huggingface.co/marcosmaceo/orb-detail and "
        "pass detail_path= or set ORB_DETAIL. Everything works without them."
    )


def load_planner(path: str | Path | None = DEFAULT_PLANNER, device: str = "cpu"):
    """Load the planner from a ``.pt`` checkpoint or a ``.safetensors`` file.

    ``path=None`` finds the weights with :func:`resolve_planner_path`.
    Returns ``(tokenizer, model)``.
    """
    import torch

    from .model.planner import Planner
    import sys

    from .model.spec_tokenizer import FROZEN_LAYOUTS, SpecTokenizer, token_names
    from .model.vocab_remap import adapt_state_dict, remap_line

    path = resolve_planner_path(path)
    tokenizer = SpecTokenizer()
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        cfg = json.loads((path.parent / "config.json").read_text())
        state, names, model_cfg = load_file(str(path), device="cpu"), cfg.get("token_names"), cfg["model"]
    else:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        state, names, model_cfg = ckpt["model"], ckpt.get("token_names"), ckpt["config"]["model"]
    rows = int(state["tok_emb.weight"].shape[0])
    source_names = None
    if names is not None or rows in FROZEN_LAYOUTS:
        # Token ids move when the vocabulary grows (v11 appended roles before
        # the beds); names do not. Carry an older planner's rows to the
        # current layout by name, in memory. `plan` then offers it only the
        # tokens it was trained on (`SpecGrammar.for_names`).
        state, source_names = adapt_state_dict(state, names)
        new_rows = int(state["tok_emb.weight"].shape[0])
        if new_rows != rows or source_names != token_names():
            print(remap_line(rows, new_rows, path), file=sys.stderr)
        rows = new_rows
    # Otherwise (an unnamed, unknown layout) the checkpoint keeps its own size,
    # as before.
    model = Planner(rows, **model_cfg)
    model.load_state_dict(state)
    model.orb_source_names = source_names
    model.to(device).eval()
    return tokenizer, model


def load_detail(path: str | Path | None = DEFAULT_DETAIL, device: str = "cpu"):
    """Load the optional detail model from ``.pt`` or ``.safetensors``.

    The detail weights are CC BY-NC-4.0 and are not part of the open-source
    release; see ``weights/README.md``. ``path=None`` searches locally with
    :func:`resolve_detail_path`; they are never downloaded automatically.
    """
    import torch

    from .model.detail import DetailUNet

    path = resolve_detail_path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        cfg = json.loads((path.parent / "config.json").read_text())
        model = DetailUNet(**cfg["model"])
        model.load_state_dict(load_file(str(path), device="cpu"))
    else:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = DetailUNet(**ckpt["config"]["model"])
        model.load_state_dict(ckpt["generator"])
    model.to(device).eval()
    return model


# -- generation ------------------------------------------------------------


def plan(caption: str, tokenizer, planner, device: str = "cpu") -> Spec:
    """Caption -> Spec with constrained decoding, so the result is always valid.

    Raises ValueError on a prompt over `spec_tokenizer.MAX_CAPTION_BYTES`
    (prompt + the longest Spec must fit the planner's context).
    """
    import torch

    from .model.spec_tokenizer import SpecGrammar, check_caption

    check_caption(caption)
    prompt = tokenizer.prompt(caption)
    # A planner loaded by `load_planner` knows which token names it was
    # trained on; only those are offered.
    names = getattr(planner, "orb_source_names", None)
    grammar = (SpecGrammar.for_names(names) if names is not None
               else SpecGrammar.for_vocab(planner.tok_emb.num_embeddings))
    out = planner.generate(
        torch.tensor([prompt], device=device),
        max_new_tokens=1024,
        temperature=1e-6,
        top_p=1.0,
        eos_id=tokenizer.eos_id,
        grammar=grammar,
    )
    return tokenizer.decode_spec(out[0, len(prompt) :].tolist())


def render_spec(
    spec: Spec | dict[str, Any],
    detail=None,
    strength: float = 1.0,
    seed: int = 0,
    master: str | None = None,
) -> np.ndarray:
    """Spec -> stereo float32 audio at 48 kHz.

    ``detail`` is an optional model from :func:`load_detail`. Without it this
    is pure numpy and needs no torch.

    ``master`` is a delivery preset (see :func:`master_audio`), applied to the
    finished mix. It is a render option, not part of the Spec. ``None`` (the
    default) returns the mix as rendered.
    """
    if master not in (None, "none"):
        return master_audio(render_spec(spec, detail=detail, strength=strength, seed=seed), master)[0]
    if isinstance(spec, dict):
        spec = dict_to_spec(spec)
    score = score_from_spec(spec, with_music=False)
    score.seed = int(seed)
    score.validate()
    if detail is None:
        return np.asarray(_render_score(score), dtype=np.float32)
    # The physical-model roles and scene beds bypass the detail stage (see
    # `render.mix.apply_detail_routed`); everything else gets it as before.
    from .render.mix import apply_detail_routed, render_stems

    audio = apply_detail_routed(render_stems(score), detail, seed=int(seed), strength=float(strength))
    return np.asarray(audio, dtype=np.float32)


def master_audio(audio: np.ndarray, preset: str | None, sample_rate: int = SAMPLE_RATE) -> tuple[np.ndarray, dict[str, Any]]:
    """Master rendered audio to a delivery preset. Returns ``(audio, report)``.

    Presets: ``streaming`` (-14 LUFS, -1 dBTP), ``mobile`` (-16, -1), ``game``
    (-18, -3), ``ebu`` (R128: -23, -1), ``atsc`` (A/85: -24, -2), ``none``.
    The report says what was reached: integrated LUFS, maximum momentary
    loudness, true peak, gain and limiter gain reduction, and whether the
    target was met. Short sounds are matched on their loudest 400 ms rather
    than on integrated loudness; see :mod:`orb.render.master`.
    """
    from .render.master import master as _master

    out, report = _master(audio, preset, sample_rate)
    return np.asarray(out, dtype=np.float32), report


def master_set(clips: list[np.ndarray], preset: str | None, sample_rate: int = SAMPLE_RATE, anchor: str = "loudest") -> tuple[list[np.ndarray], dict[str, Any]]:
    """Master several clips with one common gain, keeping their relative levels.

    For variation packs and game sound sets. See
    :func:`orb.render.master.master_set`.
    """
    from .render.master import master_set as _master_set

    out, report = _master_set(clips, preset, sample_rate, anchor=anchor)
    return [np.asarray(o, dtype=np.float32) for o in out], report


def generate(
    caption: str,
    planner_path: str | Path | None = DEFAULT_PLANNER,
    detail_path: str | Path | None = None,
    device: str = "cpu",
    strength: float = 1.0,
    seed: int = 0,
    planner=None,
    detail=None,
    master: str | None = None,
) -> dict[str, Any]:
    """Caption -> audio, spec, and audit metrics in one call.

    Pass ``planner``/``detail`` to reuse already-loaded models, or leave them
    out and the weights are loaded: ``planner_path=None`` finds the planner
    (see :func:`resolve_planner_path`, which may download it from the Hub).
    The detail stage runs only when ``detail_path`` or ``detail`` is given; a
    ``detail_path`` that does not exist raises instead of being skipped.

    A grammar caption with no bed (``"..., no bed, with ui pop @0.60 ..."``)
    is rendered from :func:`orb.grammar.parse_caption` without the planner,
    which never saw bed-less captions and would add a noise bed to them.
    ``out["planned"]`` says which path ran.

    Sounds ORB cannot make (a horse, a dog, a voice, music) are taken out of a
    free-text prompt before planning, swapped for the closest sound when there
    is one, and listed in ``out["unknown"]`` with a message to show; the text
    the planner read is ``out["caption"]``. A prompt made only of those raises
    :class:`orb.unknowns.UnsupportedPrompt`.

    A place in a free-text prompt ("in a cathedral", "down the hall", "in the
    next room", "outside") sets the Spec's ``space``, and with a place the
    distance words ("far away", "nearby", "20 m away") set the events'
    ``distance`` (:mod:`orb.spacewords`); ``out["space"]`` says what was read.
    A cue in a space is longer than its Spec's ``duration``: the tail rings out.

    ``master`` is a delivery preset (:func:`master_audio`); with one,
    ``out["master"]`` is the mastering report and the audit is of the mastered
    audio. It is applied to the whole cue, the tail of a space included.

    A prompt over `spec_tokenizer.MAX_CAPTION_BYTES` raises ValueError.
    """
    from .model.spec_tokenizer import check_caption

    check_caption(caption)
    try:
        direct = parse_caption(caption)
    except ValueError:  # grammar-shaped but not a valid Spec: let the planner read it
        direct = None
    planned = direct is None or direct.texture != NO_BED
    unknown: list = []
    hint = SpaceHint()
    if planned and direct is None:
        # Say what ORB cannot make instead of mapping it onto the nearest role
        # (a horse came out as an engine). Raises when nothing is left.
        caption, unknown = find_unknowns(caption)
        if not caption:
            raise UnsupportedPrompt(unknown)
        # The place and the distances are read by rule (`orb.spacewords`): the
        # planner has no words for them yet.
        caption, hint = read_space(caption, V2_RULES)  # the inventory rules (read-space-results.md)
    if detail is None and detail_path is not None:
        detail = load_detail(detail_path, device)
    if planned:
        if planner is None:
            tokenizer, model = load_planner(planner_path, device)
        else:
            tokenizer, model = planner
        if direct is not None and (direct.space != NO_SPACE or any(e.distance is not None for e in direct.events)):
            # A grammar caption with a space: the planner reads the caption it
            # was trained on, and the space is put back on its Spec.
            spec = carry(plan(strip_caption(caption), tokenizer, model, device), direct)
        else:
            spec = apply_space(plan(caption, tokenizer, model, device), hint)
    else:
        spec = direct
    audio = render_spec(spec, detail=detail, strength=strength, seed=seed)
    report = None
    if master not in (None, "none"):
        audio, report = master_audio(audio, master)
    audit = audit_waveform(audio, SAMPLE_RATE)
    audit["passes"] = passes(audit)
    # v11 words: what rendered each one (engine, legacy stand-in, silence).
    # An `unknown` event the planner wrote is reported like a rule-found one,
    # once: a kind the text check already found (or an earlier event of the
    # same kind) is not reported again.
    resolved = resolve_spec_report(spec)
    unknown = merge_unknowns(unknown, resolved)
    out = {
        "audio": audio,
        "sample_rate": SAMPLE_RATE,
        "spec": spec_to_dict(spec),
        "audit": audit,
        "planned": planned,
        "caption": caption,
        "unknown": [u.to_dict() for u in unknown],
        "space": hint.to_dict() if hint else None,
        "resolved": resolved,
    }
    if report is not None:
        out["master"] = report
    return out


def save_wav(
    audio: np.ndarray,
    path: str | Path,
    sample_rate: int = SAMPLE_RATE,
    bits: int = 16,
    dither: str | bool | None = None,
    seed: int = 0,
) -> None:
    """Write a float array to a WAV: 16-bit PCM (default), 24-bit PCM or 32-bit float.

    Samples are rounded to the nearest step, not truncated toward zero
    (truncation adds a signal-correlated error on tails that decay through the
    last bits). By default no dither is added: exact digital silence stays
    exactly zero.

    ``dither`` (16-bit only): ``"tpdf"`` (or ``True``) adds +-1 LSB triangular
    dither before rounding, ``"shaped"`` adds first-order noise shaping on
    top; both are deterministic for a ``seed``. Dither is a delivery step: it
    replaces the last-bit distortion of a mastered file with a constant noise
    at -96 dBFS, and it also puts that noise where there was silence. Use it
    on a mastered file, not on assets that will be mixed again. It is ignored
    at 24 bits and for float, which do not need it.
    """
    import wave

    audio = np.asarray(audio, dtype=np.float64)
    if audio.ndim == 1:
        audio = audio[:, None]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if bits == 32:
        _write_float_wav(audio, path, int(sample_rate))
        return
    if bits not in (16, 24):
        raise ValueError("bits must be 16, 24 or 32 (float)")
    if bits == 16 and dither not in (None, False, "none"):
        from .render.master import quantize

        codes = quantize(audio, 16, dither, seed)
    else:
        codes = np.rint(np.clip(audio, -1.0, 1.0) * float(2 ** (bits - 1) - 1)).astype(np.int32)
    if bits == 16:
        frames = codes.astype("<i2").tobytes()
    else:
        frames = codes.astype("<i4").reshape(-1, 1).view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(audio.shape[1])
        w.setsampwidth(bits // 8)
        w.setframerate(int(sample_rate))
        w.writeframes(frames)


def _write_float_wav(audio: np.ndarray, path: Path, sample_rate: int) -> None:
    """32-bit IEEE float WAV (format tag 3), which the `wave` module cannot write."""
    import struct

    data = np.ascontiguousarray(audio, dtype="<f4").tobytes()
    ch = audio.shape[1]
    fmt = struct.pack("<HHIIHH", 3, ch, sample_rate, sample_rate * ch * 4, ch * 4, 32)
    fact = struct.pack("<I", audio.shape[0])
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"fact" + struct.pack("<I", 4) + fact
    body += b"data" + struct.pack("<I", len(data)) + data
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
