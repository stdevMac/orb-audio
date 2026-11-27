"""Carry a planner's embedding rows to a new token layout, by token name.

Token ids move whenever a role or texture is added (the textures after the
first 8 and the no-bed token sit after the roles) or a token family is
appended (space, distance). Token *names* (`spec_tokenizer.token_names`) do
not move, so a checkpoint's rows are copied name to name:

* a name in both layouts keeps its exact row;
* a new name starts at the mean of the old rows of its family (a new role at
  the mean of the role rows, a new texture at the mean of the texture rows)
  plus a little noise, so new tokens are told apart from the first step;
* a family the old layout did not have at all starts from a related family
  (`RELATED`): spaces from the textures (both say where the cue is), distances
  from the gain levels (both say how loud/near), new markers from the
  structural markers;
* a value family that is wholly new and has no related family (the v11
  semantic values ``act:*``, ``obj:*``, ``mat:*``, ``kind:*``, ``lvl:*``,
  ``move:*``) starts from the mean of every old value-token row (every
  ``family:value`` name but the bytes).

The v9 (468 tokens) and v10 (498) layouts are frozen in `vocab_v9.txt` and
`vocab_v10.txt`; checkpoints written by the trainer since carry their own
``token_names``. `adapt_state_dict` does the same remap in memory at load time,
so an older planner runs with the current tokenizer.
"""

from __future__ import annotations

from pathlib import Path

import torch

from .spec_tokenizer import FROZEN_LAYOUTS, frozen_names, token_group, token_names

V9_NAMES_FILE = Path(__file__).with_name("vocab_v9.txt")
# A family the old layout lacks -> the family its first rows come from:
# spaces from the textures (both say where the cue is), distances and levels
# from the gain levels (how loud / how much), the v11 address values (action,
# object, material, unknown kind) from the roles (each names what sounds), the
# motions from the pans (both move the sound in the stereo field). A new name
# in a family the old layout already has (a new role, a new bed, a new marker)
# starts from its own family.
RELATED = {"space": "tex", "dist": "gain",
           "act": "role", "obj": "role", "mat": "role", "kind": "role",
           "lvl": "gain", "move": "pan"}
VALUE = "value"  # the pseudo-family of every non-byte value token


def v9_names() -> list[str]:
    return frozen_names(468)


def v10_names() -> list[str]:
    return frozen_names(498)


def names_of(ckpt: dict) -> list[str]:
    """The token names of a checkpoint's rows: its own list, else a frozen layout of the same size."""
    names = ckpt.get("token_names")
    rows = int(ckpt["model"]["tok_emb.weight"].shape[0])
    if names is None:
        if rows not in FROZEN_LAYOUTS:
            raise ValueError(f"checkpoint has {rows} rows and no token_names; only the frozen layouts "
                             f"({', '.join(str(n) for n in FROZEN_LAYOUTS)} rows) are known: pass --src-names")
        names = frozen_names(rows)
    if len(names) != rows:
        raise ValueError(f"{len(names)} token names for {rows} rows")
    return list(names)


def remap_rows(old: torch.Tensor, old_names: list[str], new_names: list[str], noise: float = 0.02,
               generator: torch.Generator | None = None) -> tuple[torch.Tensor, dict]:
    """Rows of `old` (one per old name) -> rows for `new_names`."""
    if len(set(old_names)) != len(old_names) or len(set(new_names)) != len(new_names):
        raise ValueError("token names must be unique")
    old_id = {n: i for i, n in enumerate(old_names)}
    groups: dict[str, list[int]] = {}
    for i, n in enumerate(old_names):
        groups.setdefault(token_group(n), []).append(i)
        if ":" in n and token_group(n) != "byte":
            groups.setdefault(VALUE, []).append(i)
    all_std = old.float().std(0)
    new = torch.empty((len(new_names),) + tuple(old.shape[1:]), dtype=old.dtype)
    report = {"kept": 0, "fresh": {}, "dropped": sorted(set(old_names) - set(new_names))}
    for j, n in enumerate(new_names):
        if n in old_id:
            new[j] = old[old_id[n]]
            report["kept"] += 1
            continue
        g = token_group(n)
        src = g if g in groups else RELATED.get(g, VALUE if ":" in n else g)
        rows = groups.get(src)
        if rows is None:
            src, rows = "*", list(range(len(old_names)))
        block = old[rows].float()
        mean = block.mean(0)
        std = block.std(0) if len(rows) > 1 else all_std
        new[j] = (mean + noise * std * torch.randn(mean.shape, generator=generator)).to(old.dtype)
        report["fresh"].setdefault(f"{g}<-{src}", []).append(n)
    return new, report


POS_INIT_STD = 0.02  # `Planner._init`: every embedding starts N(0, 0.02)


def extend_positions(ckpt: dict, ctx: int, generator: torch.Generator | None = None) -> int:
    """Grow a checkpoint's position table to `ctx` rows, in place.

    The old rows are kept exactly; each new row gets the model's normal init
    (N(0, 0.02), as `Planner._init`). The checkpoint's model config says the
    new ctx. Returns the old row count. A smaller `ctx` raises.
    """
    model = ckpt["model"]
    pos = model["pos_emb.weight"]
    old = int(pos.shape[0])
    if ctx < old:
        raise ValueError(f"ctx {ctx} is smaller than the checkpoint's {old} positions")
    if ctx > old:
        fresh = torch.randn((ctx - old,) + tuple(pos.shape[1:]), generator=generator) * POS_INIT_STD
        model["pos_emb.weight"] = torch.cat([pos, fresh.to(pos.dtype)], dim=0)
    cfg = ckpt.setdefault("config", {}).setdefault("model", {})
    cfg["ctx"] = int(ctx)
    return old


def remap_checkpoint(ckpt: dict, new_names: list[str], old_names: list[str] | None = None,
                     noise: float = 0.02, seed: int = 0, ctx: int | None = None) -> dict:
    """Rewrite a checkpoint's tied embedding/head rows in place for `new_names`,
    and, with `ctx`, grow its position table to that context (`extend_positions`)."""
    old_names = old_names or names_of(ckpt)
    g = torch.Generator().manual_seed(seed)
    model = ckpt["model"]
    emb, report = remap_rows(model["tok_emb.weight"], old_names, new_names, noise, g)
    model["tok_emb.weight"] = emb
    if "head.weight" in model:  # tied to the embedding: the very same rows
        model["head.weight"] = emb.clone()
    ckpt["vocab"] = len(new_names)
    ckpt["token_names"] = list(new_names)
    ckpt.pop("optimizer", None)
    if ctx is not None:
        report["ctx"] = (extend_positions(ckpt, ctx, g), int(ctx))
    return report


def adapt_state_dict(state: dict, names: list[str] | None = None) -> tuple[dict, list[str]]:
    """A planner state dict whose rows are `names` -> (state dict in the current
    layout, the source names).

    Used at load time, in memory: every old row is kept exactly; tokens the
    planner never learned get their family mean (no noise, so loading is
    deterministic). Decode with ``SpecGrammar.for_names(source_names)`` so those
    tokens are never offered. A checkpoint already in the current layout comes
    back unchanged. `names` None = a frozen layout of the same size.
    """
    current = token_names()
    src = list(names) if names is not None else names_of({"model": state})
    if src == current:
        return state, src
    if len(src) != int(state["tok_emb.weight"].shape[0]):
        raise ValueError(f"{len(src)} token names for {int(state['tok_emb.weight'].shape[0])} rows")
    out = dict(state)
    emb, _ = remap_rows(state["tok_emb.weight"], src, current, noise=0.0)
    out["tok_emb.weight"] = emb
    if "head.weight" in out:
        out["head.weight"] = emb.clone()
    return out, src


def init_sources(report: dict) -> list[str]:
    """`remap_rows` report -> one printable line per new token family:
    ``"role <- role: 29 (role:act, role:unknown, ...)"``."""
    lines = []
    for key in sorted(report["fresh"]):
        names = report["fresh"][key]
        fam, src = key.split("<-", 1)
        shown = ", ".join(names[:4]) + (", ..." if len(names) > 4 else "")
        lines.append(f"{fam} <- {src}: {len(names)} ({shown})")
    return lines


def remap_line(src_rows: int, rows: int, where: object = "") -> str:
    """The one line printed when a planner is remapped at load."""
    at = f" ({where})" if where else ""
    return f"planner vocab remap at load: {src_rows} -> {rows} token rows, by name{at}"


def id_map(old_names: list[str], new_names: list[str]) -> dict[int, int]:
    """Old id -> new id for every name both layouts have."""
    new_id = {n: j for j, n in enumerate(new_names)}
    return {i: new_id[n] for i, n in enumerate(old_names) if n in new_id}
