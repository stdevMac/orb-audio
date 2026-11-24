"""Warm-start a planner across a grown role list.

New roles are appended to EVENT_ROLES, and their token ids sit between the
old role ids and the extended-texture / no-bed ids (see
`orb.model.spec_tokenizer`). So the old checkpoint's last rows (extended
textures, no bed) would land on the wrong tokens if simply copied as a
prefix. This script moves every old row to its token's new id, starts each
new role row at the mean of the old role rows (plus a little noise, so the
new roles are told apart from the start), and writes a checkpoint the
trainer's `init_from` loads with matching shapes.

    python scripts/remap_planner_vocab.py --src weights/planner.pt --out runs/planner_v9_init.pt
"""

from __future__ import annotations

import argparse

import torch

from orb.model import spec_tokenizer as st
from orb.score import EVENT_ROLES, TEXTURES


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--noise", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ckpt = torch.load(args.src, map_location="cpu", weights_only=False)
    old_vocab = int(ckpt.get("vocab") or ckpt["model"]["tok_emb.weight"].shape[0])
    n_ext_tex = max(0, len(TEXTURES) - st.TEX_BASE_SLOTS)
    old_roles = old_vocab - 1 - n_ext_tex - st.ROLEVAL
    new_roles = len(EVENT_ROLES)
    assert 0 < old_roles <= new_roles, (old_roles, new_roles)
    new_vocab = st.VOCAB_SIZE
    assert new_vocab == old_vocab + (new_roles - old_roles)

    # old id -> new id
    mapping = list(range(st.ROLEVAL + old_roles))  # bytes, specials, old roles: unchanged
    old_texext = st.ROLEVAL + old_roles
    for i in range(n_ext_tex + 1):  # extended textures, then no-bed
        mapping.append(st.TEXEXT + i)
    assert len(mapping) == old_vocab and mapping[-1] == st.NOBED

    g = torch.Generator().manual_seed(args.seed)
    model = ckpt["model"]
    for key in ("tok_emb.weight", "head.weight"):
        if key not in model:
            continue
        old = model[key]
        new = torch.empty((new_vocab,) + tuple(old.shape[1:]), dtype=old.dtype)
        new[torch.tensor(mapping)] = old
        role_rows = old[st.ROLEVAL : st.ROLEVAL + old_roles]
        mean, std = role_rows.mean(0), role_rows.std(0)
        fresh = range(st.ROLEVAL + old_roles, st.ROLEVAL + new_roles)
        for r in fresh:
            new[r] = mean + args.noise * std * torch.randn(mean.shape, generator=g)
        model[key] = new
        print(f"{key}: {tuple(old.shape)} -> {tuple(new.shape)}")
    ckpt["vocab"] = new_vocab
    ckpt.pop("optimizer", None)
    torch.save(ckpt, args.out)
    print(f"roles {old_roles} -> {new_roles}; ext textures {old_texext}->{st.TEXEXT}; "
          f"no-bed {old_vocab - 1}->{st.NOBED}; wrote {args.out}")


if __name__ == "__main__":
    main()
