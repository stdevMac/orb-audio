"""Warm-start a planner across a changed token layout, by token name.

Roles and textures are appended to their lists and new token families
(space, distance) are appended to the vocabulary, so token ids move. This
script copies every old row to the id its token *name* has now, starts each
new token at the mean of its family's old rows plus a little noise (new roles
from the role rows, new textures from the texture rows, spaces from the
textures, distances from the gain levels; see `orb.model.vocab_remap`), and
writes a checkpoint the trainer's `init_from` loads with matching shapes. The
checkpoint carries its ``token_names``, so it can be remapped again later.

    python scripts/remap_planner_vocab.py --src weights/planner.pt --out runs/planner_v10_init.pt
    python scripts/remap_planner_vocab.py --src weights/planner.pt --out runs/planner_v11_init.pt --ctx 1536

``--ctx`` also grows the position table (`extend_positions`), because the trainer's
strict ``init_from`` extends nothing itself.

A checkpoint without ``token_names`` must have the frozen v9 layout (468
rows, `src/orb/model/vocab_v9.txt`), or name its layout with --src-names.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from orb.model.spec_tokenizer import token_names  # noqa: E402
from orb.model.vocab_remap import names_of, remap_checkpoint  # noqa: E402


def extend_positions(ckpt: dict, ctx: int, noise: float = 0.02, seed: int = 0) -> str:
    """Grow ``pos_emb.weight`` to `ctx` rows in place: the old rows are kept, each new row
    starts at the mean of the last 64 old rows plus a little noise (positions past the old
    context are rare, long prompts; the trainer learns them). The checkpoint's config
    records the new context, so a strict `init_from` loads it with matching shapes."""
    pos = ckpt["model"]["pos_emb.weight"]
    old = pos.shape[0]
    if ctx < old:
        raise SystemExit(f"--ctx {ctx} is shorter than the checkpoint's {old} positions")
    if ctx == old:
        return f"pos_emb: already {old} rows"
    g = torch.Generator().manual_seed(seed + 1)
    base = pos[-64:].mean(0, keepdim=True)
    new = base + noise * pos.std() * torch.randn(ctx - old, pos.shape[1], generator=g, dtype=pos.dtype)
    ckpt["model"]["pos_emb.weight"] = torch.cat([pos, new.to(pos.dtype)], 0)
    cfg = ckpt.get("config")
    if isinstance(cfg, dict) and isinstance(cfg.get("model"), dict):
        cfg["model"]["ctx"] = ctx
    ckpt["ctx"] = ctx
    return f"pos_emb: {old} -> {ctx} rows (new rows: mean of the last 64 + noise)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--noise", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--src-names", default=None, help="text file, one token name per line, for the source rows")
    ap.add_argument("--ctx", type=int, default=None,
                    help="extend the position table to this context (the trainer extends nothing itself)")
    args = ap.parse_args()

    ckpt = torch.load(args.src, map_location="cpu", weights_only=False)
    old_names = None
    if args.src_names:
        old_names = [ln for ln in Path(args.src_names).read_text().splitlines() if ln]
    old_names = old_names or names_of(ckpt)
    new_names = token_names()
    old_rows = tuple(ckpt["model"]["tok_emb.weight"].shape)
    report = remap_checkpoint(ckpt, new_names, old_names, noise=args.noise, seed=args.seed)
    if args.ctx:
        print(extend_positions(ckpt, args.ctx, args.noise, args.seed))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, args.out)
    print(f"tok_emb/head: {old_rows} -> {tuple(ckpt['model']['tok_emb.weight'].shape)}")
    print(f"kept {report['kept']} rows by name; dropped {len(report['dropped'])} {report['dropped'][:8]}")
    for k, v in report["fresh"].items():
        print(f"new {k}: {len(v)} {v[:6]}{' ...' if len(v) > 6 else ''}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
