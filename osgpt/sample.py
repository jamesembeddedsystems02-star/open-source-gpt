"""Generate text from a trained checkpoint.

    python -m osgpt.sample --out out --prompt "Once upon a time"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .model import GPT
from .tokenizer import BPETokenizer


def generate(out_dir, prompt, max_new_tokens=200, temperature=0.8, top_k=50, device="cpu"):
    out_dir = Path(out_dir)
    tok = BPETokenizer.load(out_dir / "tokenizer.json")
    model, _ = GPT.load(out_dir / "ckpt.pt", device)
    model.eval()
    ids = tok.encode(prompt) or [tok.eot_id]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    result = model.generate(idx, max_new_tokens, temperature, top_k, stop_id=tok.eot_id)
    return tok.decode(result[0].tolist())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="out", help="directory with ckpt.pt and tokenizer.json")
    p.add_argument("--prompt", default="")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    if args.seed is not None:
        torch.manual_seed(args.seed)
    print(generate(args.out, args.prompt, args.max_new_tokens, args.temperature, args.top_k, args.device))


if __name__ == "__main__":
    main()
