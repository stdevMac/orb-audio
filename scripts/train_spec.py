#!/usr/bin/env python3
"""Train the compact Spec planner.

    python scripts/train_spec.py --config configs/planner_v10.json [--resume auto]

``--resume auto`` carries on from ``<out>/last.pt`` when there is one (else starts
fresh, warm from ``init_from``), so the same command restarts a killed run. The
other flags override the config for one run (device, steps, batch, output, data).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orb.data.spec_dataset import SpecDataset  # noqa: E402
from orb.model.spec_tokenizer import SpecTokenizer  # noqa: E402
from orb.train.planner import train_planner  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", default=None, help="a checkpoint, or 'auto' for <out>/last.pt if present")
    ap.add_argument("--device", help="cuda / mps / cpu (default: the config's, else auto)")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--grad-accum", type=int)
    ap.add_argument("--amp")
    ap.add_argument("--compile", action="store_true", default=None)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out")
    ap.add_argument("--data")
    ap.add_argument("--val-data")
    ap.add_argument("--dev-data")
    ap.add_argument("--ema-decay", type=float)
    ap.add_argument("--init-from")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    for key in ("device", "max_steps", "batch_size", "grad_accum", "amp", "compile",
                "workers", "out", "data", "val_data", "dev_data", "ema_decay", "init_from"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    for key in ("data", "val_data", "dev_data", "init_from", "out"):
        if isinstance(cfg.get(key), str):
            cfg[key] = str(Path(cfg[key]).expanduser())
    print(json.dumps({k: v for k, v in cfg.items() if k != "model"}))
    train_planner(cfg, args.resume, tokenizer=SpecTokenizer(), dataset_cls=SpecDataset)


if __name__ == "__main__":
    main()
