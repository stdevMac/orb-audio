"""Planner SFT.

Runs on whatever is there: cuda (bf16 autocast), mps or cpu (fp32); ``device``
in the config overrides. A run is resumable to the batch: the shuffle order is a
function of (seed, epoch), so ``--resume`` skips the batches already seen and
carries on with the same order, the same lr schedule, the best val so far and
an appended log. Checkpoints are written atomically: ``step{N}.pt`` every
``save_every`` steps (the newest ``keep_last`` are kept), ``last.pt`` beside it
(what ``--resume auto`` picks up) and ``best.pt`` on the best val CE. Ctrl-C or
SIGTERM or Ctrl-C finishes the step, saves ``last.pt`` and stops (a second one stops at
once, still saving); so does a kill that takes the DataLoader workers with it.
"""

from __future__ import annotations

import functools
import resource
import signal
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler

from ..data.score_dataset import ScoreDataset, collate_scores
from ..model.planner import Planner
from ..model.tokenizer import ScoreTokenizer
from .common import CSVLogger, cosine_lr, get_device, save_checkpoint, set_seed


@torch.no_grad()
def evaluate(model: Planner, loader: DataLoader, device: torch.device, max_batches: int = 50,
             amp_dtype: torch.dtype | None = None) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0.0
    batches = 0
    for batch in loader:
        ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
            logits, _ = model(ids)
        # Same causal shift as Planner.forward: logits at t predict token t + 1.
        shift_logits = logits[:, :-1].float()
        shift_labels = labels[:, 1:]
        token_loss = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            ignore_index=-100,
            reduction="none",
        )
        mask = shift_labels.reshape(-1) != -100
        total_loss += float(token_loss[mask].sum())
        total_tokens += float(mask.sum())
        batches += 1
        if max_batches and batches >= max_batches:
            break
    model.train()
    return total_loss / max(total_tokens, 1.0)


class EpochSampler(Sampler[int]):
    """A shuffle that depends only on (seed, epoch), started `skip` items in."""

    def __init__(self, n: int, seed: int = 0):
        self.n, self.seed = n, seed
        self.epoch, self.skip = 0, 0

    def set_epoch(self, epoch: int, skip: int = 0) -> None:
        self.epoch, self.skip = epoch, skip

    def order(self, epoch: int) -> np.ndarray:
        return np.random.default_rng([self.seed, epoch]).permutation(self.n)

    def __iter__(self):
        return iter(self.order(self.epoch)[self.skip:].tolist())

    def __len__(self) -> int:
        return self.n - self.skip


def _rss_gb() -> float:
    """Peak resident memory of this process (Linux KiB, macOS bytes)."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024 ** 3 if r > 1 << 32 else 1024 ** 2)


_ROW_KEYS = ("tok_emb.weight", "head.weight")


def _init_from(model: Planner, path: str, tok, allow: list[str] | tuple[str, ...] = ()) -> dict[str, str]:
    """Strict warm start. Every key is printed as ``loaded`` (same shape), ``extended``
    (a token table with fewer rows, its rows copied and the new rows left at their fresh
    init: allowed only when the key is in `allow`) or ``skipped``. Any key of the model or
    the checkpoint that is not loaded raises, unless it is in `allow` (the config's
    ``init_allow``). The position table is never extended here: a checkpoint for a longer
    context comes from ``scripts/remap_planner_vocab.py --ctx N``.

    A checkpoint that names its tokens must name the same ones (in order) or a prefix of
    them: `scripts/remap_planner_vocab.py` makes it so."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    src = ckpt["model"]
    names = ckpt.get("token_names")
    own_names = tok.token_names() if hasattr(tok, "token_names") else None
    if names is not None and own_names is not None and list(own_names[: len(names)]) != list(names):
        raise ValueError(f"{path}: its token names do not match this tokenizer; "
                         "run scripts/remap_planner_vocab.py --src it --out <new> first")
    allow = set(allow)
    own = model.state_dict()
    status: dict[str, str] = {}
    for k in sorted(set(own) | set(src)):
        v = src.get(k)
        if k not in own:
            status[k] = "skipped (not in the model)"
        elif v is None:
            status[k] = "skipped (not in the checkpoint: fresh init)"
        elif own[k].shape == v.shape:
            own[k] = v
            status[k] = "loaded"
        elif (k in _ROW_KEYS and k in allow and own[k].shape[1:] == v.shape[1:]
              and v.shape[0] < own[k].shape[0]):
            own[k][: v.shape[0]] = v
            status[k] = f"extended ({v.shape[0]} -> {own[k].shape[0]} rows)"
        else:
            status[k] = f"skipped (shape {tuple(v.shape)} vs the model's {tuple(own[k].shape)})"
        print(f"  init {status[k].split(' ')[0]:8s} {k}  {status[k]}")
    bad = [k for k, s in status.items() if s != "loaded" and k not in allow]
    if bad:
        raise ValueError(f"{path}: {len(bad)} keys not loaded and not in init_allow: "
                         + "; ".join(f"{k} {status[k]}" for k in bad[:8]))
    model.load_state_dict(own)
    n_loaded = sum(s == "loaded" for s in status.values())
    print(f"init from {path} (step {ckpt.get('step')}, {src['tok_emb.weight'].shape[0]} rows): "
          f"{n_loaded} loaded, {len(status) - n_loaded} allowed otherwise")
    return status


def _resolve_resume(resume: str | None, out: Path) -> str | None:
    if resume != "auto":
        return resume
    last = out / "last.pt"
    return str(last) if last.exists() else None


def train_planner(
    cfg: dict,
    resume: str | None = None,
    tokenizer=None,
    dataset_cls=ScoreDataset,
) -> Planner:
    seed = cfg.get("seed", 0)
    set_seed(seed)
    device = get_device(cfg.get("device"))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True  # the fp32 parts (optimizer, norms) on Ampere and later
        torch.backends.cudnn.allow_tf32 = True
    amp_mode = str(cfg.get("amp", "auto")).lower()
    amp_dtype: torch.dtype | None = None
    if device.type == "cuda" and amp_mode not in ("off", "none", "false", "0", "fp32"):
        if amp_mode == "bf16":
            amp_dtype = torch.bfloat16
        elif amp_mode == "fp16":
            amp_dtype = torch.float16
        else:  # "auto": bf16 on Ampere+/L4/A100, fp16 + GradScaler on Turing/T4
            amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    grad_accum = max(int(cfg.get("grad_accum", 1)), 1)
    tok = tokenizer or ScoreTokenizer()
    out = Path(cfg.get("out", "runs/planner"))
    out.mkdir(parents=True, exist_ok=True)
    resume = _resolve_resume(resume, out)

    batch_size = cfg.get("batch_size", 8)
    workers = cfg.get("workers", 0)
    collate = functools.partial(collate_scores, pad_id=tok.pad_id)  # picklable: spawn workers (macOS) work
    loader_kw = dict(num_workers=workers, collate_fn=collate, pin_memory=device.type == "cuda",
                     persistent_workers=workers > 0, **({"prefetch_factor": 4} if workers > 0 else {}))
    dataset = dataset_cls(cfg["data"], tok, cfg.get("max_len", 1024))
    sampler = EpochSampler(len(dataset), seed)
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, drop_last=True, **loader_kw)
    val_loader = None
    if cfg.get("val_data"):
        val_dataset = dataset_cls(cfg["val_data"], tok, cfg.get("max_len", 1024))
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                                **{**loader_kw, "persistent_workers": False})
    dev_loader = None
    if cfg.get("dev_data"):
        dev_dataset = dataset_cls(cfg["dev_data"], tok, cfg.get("max_len", 1024))
        dev_loader = DataLoader(dev_dataset, batch_size=batch_size, shuffle=False,
                                **{**loader_kw, "persistent_workers": False})

    raw_model = Planner(tok.vocab_size, **cfg.get("model", {})).to(device)
    if cfg.get("init_from") and not resume:
        _init_from(raw_model, cfg["init_from"], tok, cfg.get("init_allow", ()))
    optimizer = torch.optim.AdamW(
        raw_model.parameters(),
        lr=cfg.get("lr", 3e-4),
        weight_decay=cfg.get("weight_decay", 0.1),
        betas=(0.9, 0.95),
    )
    eff_batch = batch_size * grad_accum
    steps_per_epoch = max(len(dataset) // eff_batch, 1)
    total = cfg.get("epochs", 1) * steps_per_epoch
    if cfg.get("max_steps"):
        total = min(total, cfg["max_steps"])

    step = 0
    best_val = float("inf")
    best_dev = float("inf")
    ema_decay = float(cfg.get("ema_decay", 0.999))
    ema_start = int(cfg.get("ema_start", 1000))
    ema_state: dict[str, torch.Tensor] | None = None
    if resume:
        ckpt = torch.load(resume, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        if ckpt.get("optimizer") is not None:
            optimizer.load_state_dict(ckpt["optimizer"])
        if use_scaler and ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])
        step = int(ckpt.get("step", 0))
        best_val = float(ckpt.get("best_val", best_val))
        best_dev = float(ckpt.get("best_dev", best_dev))
        print(f"resumed from {resume} at step {step} (best val {best_val:.4f}, best dev {best_dev:.4f})")
    if ema_decay > 0.0:
        ema_path = out / "ema.pt"
        if resume and ema_path.exists():
            ema_ckpt = torch.load(ema_path, map_location=device, weights_only=False)
            ema_state = {k: v.float().clone() for k, v in ema_ckpt["model"].items()}
        else:
            ema_state = {k: v.detach().float().clone() for k, v in raw_model.state_dict().items()}
    model = raw_model
    if cfg.get("compile") and device.type == "cuda":
        try:
            model = torch.compile(raw_model, dynamic=True)
            print("torch.compile(dynamic=True) enabled", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"torch.compile skipped ({e})", flush=True)
    print(f"device={device} amp={amp_dtype} grad_accum={grad_accum} eff_batch={eff_batch} "
          f"steps_per_epoch={steps_per_epoch} total_steps={total}", flush=True)
    logger = CSVLogger(out / "log.csv", append=bool(resume))
    names = tok.token_names() if hasattr(tok, "token_names") else None

    def extra() -> dict:
        d = {"best_val": best_val, "best_dev": best_dev, "vocab": tok.vocab_size,
             **({"token_names": names} if names else {})}
        if use_scaler:
            d["scaler"] = scaler.state_dict()
        return d

    def save(path: Path) -> None:
        save_checkpoint(path, raw_model, optimizer, step, cfg, extra())

    def save_ema() -> None:
        if ema_state is None:
            return
        tmp = (out / "ema.pt").with_name("ema.pt.tmp")
        cpu_ema = {k: v.cpu() for k, v in ema_state.items()}
        torch.save({"model": cpu_ema, "optimizer": None, "step": step, "config": cfg,
                    "best_val": best_val, "best_dev": best_dev, "vocab": tok.vocab_size,
                    **({"token_names": names} if names else {})}, tmp)
        tmp.replace(out / "ema.pt")

    keep_last = cfg.get("keep_last", 0)

    def prune() -> None:
        if keep_last:
            olds = sorted(out.glob("step*.pt"), key=lambda p: int(p.stem[4:]))
            for p in olds[:-keep_last]:
                p.unlink()

    stop = []

    def on_signal(signum, frame):  # first SIGTERM / Ctrl-C: finish this step, save, stop; second: stop now
        if stop:
            raise KeyboardInterrupt
        stop.append(signum)
        print(f"signal {signum}: stopping after this step", flush=True)

    old_handlers = {}
    try:
        old_handlers = {sig: signal.signal(sig, on_signal) for sig in (signal.SIGTERM, signal.SIGINT)}
    except ValueError:  # not the main thread: no handlers, Ctrl-C still saves via KeyboardInterrupt
        pass
    model.train()
    t_log, tokens = time.time(), 0
    try:
        while step < total and not stop:
            epoch, pos = divmod(step, steps_per_epoch)
            sampler.set_epoch(epoch, pos * eff_batch)
            optimizer.zero_grad(set_to_none=True)
            micro = 0
            acc_loss = 0.0
            for batch in loader:
                ids = batch["input_ids"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)
                weights = batch["weights"].to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
                    _, loss = model(ids, labels, weights)
                scaled = loss / grad_accum
                if use_scaler:
                    scaler.scale(scaled).backward()
                else:
                    scaled.backward()
                acc_loss += float(loss.detach()) / grad_accum
                tokens += int((labels != -100).sum())
                micro += 1
                if micro < grad_accum:
                    continue

                lr = cosine_lr(step, total, cfg.get("lr", 3e-4), cfg.get("warmup", 100))
                for group in optimizer.param_groups:
                    group["lr"] = lr
                if use_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                value = acc_loss
                micro = 0
                acc_loss = 0.0
                step += 1  # at once: a checkpoint written after this point has this batch in it
                s = step - 1
                if ema_state is not None:
                    with torch.no_grad():
                        if step <= ema_start:
                            for k, v in raw_model.state_dict().items():
                                ema_state[k].copy_(v.detach().float())
                        else:
                            for k, v in raw_model.state_dict().items():
                                ema_state[k].mul_(ema_decay).add_(v.detach().float(), alpha=1.0 - ema_decay)

                val_loss = ""
                dev_loss = ""
                if val_loader is not None and s % cfg.get("eval_every", 500) == 0:
                    val_loss = evaluate(model, val_loader, device, cfg.get("eval_batches", 50), amp_dtype)
                    if val_loss < best_val:
                        best_val = val_loss
                        save(out / "best.pt")
                    if dev_loader is not None:
                        dev_loss = evaluate(model, dev_loader, device, 0, amp_dtype)
                        if dev_loss < best_dev:
                            best_dev = dev_loss
                            save(out / "best_dev.pt")

                if s % cfg.get("log_every", 10) == 0:
                    dt = max(time.time() - t_log, 1e-9)
                    mem = (torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else _rss_gb())
                    logger.log(step=s, epoch=epoch, loss=value, val_loss=val_loss, dev_loss=dev_loss, lr=lr,
                               tok_s=round(tokens / dt), mem_gb=round(mem, 2))
                    suffix = f"  val {val_loss:.4f}" if val_loss != "" else ""
                    if dev_loss != "":
                        suffix += f"  dev {dev_loss:.4f}"
                    print(f"step {s:6d}  loss {value:.4f}{suffix}  lr {lr:.2e}  "
                          f"{tokens / dt:,.0f} tok/s  mem {mem:.2f} GB", flush=True)
                    t_log, tokens = time.time(), 0
                if step % cfg.get("save_every", 500) == 0:
                    save(out / f"step{step}.pt")
                    save(out / "last.pt")
                    save_ema()
                    prune()
                if step >= total or stop:
                    break
        save(out / "last.pt")
        save_ema()
        if stop:
            print(f"stopped at step {step}; saved {out / 'last.pt'} (resume with --resume auto)", flush=True)
    except (KeyboardInterrupt, RuntimeError) as e:
        # A kill sent to the whole process group also takes the DataLoader workers, which
        # surfaces as a RuntimeError: save what is done either way, then stop.
        if isinstance(e, RuntimeError) and "DataLoader worker" not in str(e):
            raise
        save(out / "last.pt")
        print(f"stopped at step {step}; saved {out / 'last.pt'} (resume with --resume auto)", flush=True)
        raise
    finally:
        for sig, h in old_handlers.items():
            signal.signal(sig, h)
        logger.close()
    return raw_model
