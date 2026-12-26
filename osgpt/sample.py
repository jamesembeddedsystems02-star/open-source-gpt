"""Generate text from a trained checkpoint.

    python -m osgpt.sample --ckpt out/ckpt.pt --prompt "Once upon a time"
"""

from __future__ import annotations

import argparse

import torch

from .model import GPT, GPTConfig
from .tokenizer import Tokenizer
from .train import pick_device


def load(ckpt_path, device=None):
    device = device or pick_device()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = GPT(GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, Tokenizer(ckpt["merges"]), device


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="out/ckpt.pt")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=None, help="nucleus sampling, e.g. 0.9")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args(argv)

    if args.seed is not None:
        torch.manual_seed(args.seed)
    model, tok, device = load(args.ckpt)
    ids = tok.encode(args.prompt) or [tok.eot_id]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(idx, args.max_new_tokens, args.temperature, args.top_k, args.top_p,
                         stop_id=tok.eot_id)
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
