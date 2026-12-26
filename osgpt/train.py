"""Train the GPT from scratch on prepared data.

    python -m osgpt.train --data data --out out --preset tiny --steps 2000

Uses a GPU automatically when one is available. Re-run with --resume to continue.
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .model import GPT, PRESETS, GPTConfig
from .tokenizer import Tokenizer


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_batch(data, block_size, batch_size, device):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,)).tolist()
    x = torch.from_numpy(np.stack([data[i : i + block_size] for i in ix]).astype(np.int64))
    y = torch.from_numpy(np.stack([data[i + 1 : i + 1 + block_size] for i in ix]).astype(np.int64))
    return x.to(device), y.to(device)


def lr_at(step, base_lr, warmup, total):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return base_lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
def evaluate(model, data, block_size, batch_size, device, ctx, batches):
    model.eval()
    losses = []
    for _ in range(batches):
        x, y = get_batch(data, block_size, batch_size, device)
        with ctx:
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data", help="directory written by osgpt.prepare")
    ap.add_argument("--out", default="out", help="checkpoint directory")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="tiny")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    device = pick_device()
    data_dir, out_dir = Path(args.data), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "ckpt.pt"

    tok = Tokenizer.load(data_dir / "tokenizer.json")
    train = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")

    step, best_val = 0, float("inf")
    if args.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        cfg = GPTConfig(**ckpt["config"])
        step, best_val = ckpt["step"], ckpt["val_loss"]
    else:
        ckpt = None
        cfg = GPTConfig(vocab_size=tok.vocab_size, dropout=args.dropout, **PRESETS[args.preset])

    for name, split in (("train", train), ("val", val)):
        if len(split) <= cfg.block_size + 1:
            ap.error(f"{name}.bin has {len(split)} tokens; need more than {cfg.block_size + 1}. "
                     "Add more text or use a smaller preset.")

    model = GPT(cfg).to(device)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95),
    )
    if ckpt:
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])

    use_amp = device == "cuda"
    # float16 + gradient scaling works on every CUDA GPU, including the free Colab/Kaggle T4
    ctx = torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    print(f"device {device} | {model.num_params() / 1e6:.2f}M parameters | "
          f"{len(train)} train tokens | starting at step {step}")

    def save(val_loss):
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "config": asdict(cfg),
                    "merges": tok.merges, "step": step, "val_loss": val_loss}, ckpt_path)

    t0 = time.time()
    while step < args.steps:
        for group in opt.param_groups:
            group["lr"] = lr_at(step, args.lr, args.warmup, args.steps)
        x, y = get_batch(train, cfg.block_size, args.batch_size, device)
        with ctx:
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1

        if step % args.eval_every == 0 or step == args.steps:
            val_loss = evaluate(model, val, cfg.block_size, args.batch_size, device, ctx, args.eval_batches)
            print(f"step {step:6d} | train loss {loss.item():.3f} | val loss {val_loss:.3f} | "
                  f"{time.time() - t0:.0f}s")
            if val_loss < best_val:
                best_val = val_loss
                save(val_loss)
    if not ckpt_path.exists():
        save(best_val)
    print(f"done. best val loss {best_val:.3f}, checkpoint at {ckpt_path}")


if __name__ == "__main__":
    main()
