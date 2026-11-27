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
  structural markers.

The v9 layout (468 tokens) is frozen in `vocab_v9.txt`; checkpoints written
by the trainer since carry their own ``token_names``.
"""

from __future__ import annotations

from pathlib import Path

import torch

from .spec_tokenizer import token_group

V9_NAMES_FILE = Path(__file__).with_name("vocab_v9.txt")
RELATED = {"space": "tex", "dist": "gain"}


def v9_names() -> list[str]:
    return [ln for ln in V9_NAMES_FILE.read_text().splitlines() if ln]


def names_of(ckpt: dict) -> list[str]:
    """The token names of a checkpoint's rows: its own list, else a frozen layout of the same size."""
    names = ckpt.get("token_names")
    rows = int(ckpt["model"]["tok_emb.weight"].shape[0])
    if names is None:
        v9 = v9_names()
        if rows != len(v9):
            raise ValueError(f"checkpoint has {rows} rows and no token_names; only the v9 layout "
                             f"({len(v9)} rows) is known: pass --src-names")
        names = v9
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
    all_std = old.float().std(0)
    new = torch.empty((len(new_names),) + tuple(old.shape[1:]), dtype=old.dtype)
    report = {"kept": 0, "fresh": {}, "dropped": sorted(set(old_names) - set(new_names))}
    for j, n in enumerate(new_names):
        if n in old_id:
            new[j] = old[old_id[n]]
            report["kept"] += 1
            continue
        g = token_group(n)
        src = g if g in groups else RELATED.get(g, g)
        rows = groups.get(src)
        if rows is None:
            src, rows = "*", list(range(len(old_names)))
        block = old[rows].float()
        mean = block.mean(0)
        std = block.std(0) if len(rows) > 1 else all_std
        new[j] = (mean + noise * std * torch.randn(mean.shape, generator=generator)).to(old.dtype)
        report["fresh"].setdefault(f"{g}<-{src}", []).append(n)
    return new, report


def remap_checkpoint(ckpt: dict, new_names: list[str], old_names: list[str] | None = None,
                     noise: float = 0.02, seed: int = 0) -> dict:
    """Rewrite a checkpoint's tied embedding/head rows in place for `new_names`."""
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
    return report


def id_map(old_names: list[str], new_names: list[str]) -> dict[int, int]:
    """Old id -> new id for every name both layouts have."""
    new_id = {n: j for j, n in enumerate(new_names)}
    return {i: new_id[n] for i, n in enumerate(old_names) if n in new_id}
