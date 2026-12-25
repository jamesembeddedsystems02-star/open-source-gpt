"""Train a GPT from scratch on a plain-text file.

    python -m osgpt.train --data data/input.txt --preset tiny --steps 500

Trains the tokenizer on first run, tokenizes the text, then trains the model.
Everything lands in --out: tokenizer.json, train.bin, val.bin, ckpt.pt.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from .model import GPT, PRESETS, GPTConfig
from .tokenizer import BPETokenizer


def prepare(data_path: Path, out: Path, vocab_size: int, val_frac: float = 0.1):
    """Train (or reuse) the tokenizer and write train.bin / val.bin."""
    tok_path = out / "tokenizer.json"
    text = data_path.read_text(encoding="utf-8")
    if tok_path.exists():
        tok = BPETokenizer.load(tok_path)
    else:
        print(f"training tokenizer (vocab {vocab_size}) on {len(text):,} characters...")
        tok = BPETokenizer.train(text, vocab_size)
        tok.save(tok_path)
    if not (out / "train.bin").exists():
        ids = np.array(tok.encode(text), dtype=np.uint16 if tok.vocab_size <= 65536 else np.uint32)
        split = int(len(ids) * (1 - val_frac))
        ids[:split].tofile(out / "train.bin")
        ids[split:].tofile(out / "val.bin")
        print(f"tokenized: {split:,} train tokens, {len(ids) - split:,} val tokens")
    return tok


def get_batch(data, block_size, batch_size, device):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + block_size].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, data, block_size, batch_size, device, iters=20):
    model.eval()
    losses = [model(*get_batch(data, block_size, batch_size, device))[1].item() for _ in range(iters)]
    model.train()
    return sum(losses) / len(losses)


def lr_at(step, max_lr, warmup, total):
    if step < warmup:
        return max_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return max_lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="UTF-8 text file to train on")
    p.add_argument("--out", default="out", help="output directory")
    p.add_argument("--preset", default="small", choices=list(PRESETS))
    p.add_argument("--vocab-size", type=int, default=4096)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = prepare(Path(args.data), out, args.vocab_size)
    dtype = np.uint16 if tok.vocab_size <= 65536 else np.uint32
    train_data = np.memmap(out / "train.bin", dtype=dtype, mode="r")
    val_data = np.memmap(out / "val.bin", dtype=dtype, mode="r")

    cfg = GPTConfig(vocab_size=tok.vocab_size, dropout=args.dropout, **PRESETS[args.preset])
    if min(len(train_data), len(val_data)) <= cfg.block_size + 1:
        raise SystemExit(
            f"not enough text: need more than {cfg.block_size + 1} tokens in each split; "
            "use a larger file or a smaller preset"
        )
    model = GPT(cfg).to(args.device)
    print(f"model: {args.preset}, {model.num_params() / 1e6:.2f}M parameters, device {args.device}")

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
    )
    use_amp = args.device.startswith("cuda")
    best_val, t0 = float("inf"), time.time()

    for step in range(args.steps + 1):
        if step % args.eval_every == 0 or step == args.steps:
            val = estimate_loss(model, val_data, cfg.block_size, args.batch_size, args.device)
            print(f"step {step:6d} | val loss {val:.4f} | {time.time() - t0:.0f}s")
            if val < best_val:
                best_val = val
                model.save(out / "ckpt.pt", step=step, val_loss=val)
        if step == args.steps:
            break
        for group in opt.param_groups:
            group["lr"] = lr_at(step, args.lr, args.warmup, args.steps)
        x, y = get_batch(train_data, cfg.block_size, args.batch_size, args.device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    print(f"done. best val loss {best_val:.4f}; checkpoint at {out / 'ckpt.pt'}")
    return best_val


if __name__ == "__main__":
    main()
