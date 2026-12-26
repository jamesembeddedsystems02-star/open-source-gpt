"""Measure a checkpoint on held-out data: loss and perplexity.

    python -m osgpt.evaluate --ckpt out/ckpt.pt --data data

Reads every token of val.bin once, in non-overlapping windows. Lower is better;
perplexity equal to the vocabulary size means the model is guessing at random.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .sample import load


@torch.no_grad()
def evaluate_file(model, path, device) -> tuple[float, int]:
    data = np.memmap(path, dtype=np.uint16, mode="r")
    block = model.cfg.block_size
    total, count = 0.0, 0
    for s in range(0, len(data) - 1, block):
        chunk = torch.from_numpy(np.asarray(data[s : s + block + 1]).astype(np.int64)).to(device)
        logits, _ = model(chunk[None, :-1])
        total += F.cross_entropy(logits[0], chunk[1:], reduction="sum").item()
        count += len(chunk) - 1
    return total / max(count, 1), count


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="out/ckpt.pt")
    ap.add_argument("--data", default="data", help="directory containing val.bin")
    args = ap.parse_args(argv)

    model, tok, device = load(args.ckpt)
    loss, count = evaluate_file(model, Path(args.data) / "val.bin", device)
    print(f"tokens {count} | loss {loss:.4f} | perplexity {math.exp(loss):.1f} "
          f"(random guessing would be {tok.vocab_size})")


if __name__ == "__main__":
    main()
