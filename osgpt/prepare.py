"""Turn raw text files into training data.

Trains the tokenizer on your text, then writes train.bin / val.bin (uint16 token
ids) and tokenizer.json into the output directory.

    python -m osgpt.prepare --input data/*.txt --out data --vocab-size 4096

Each file is one document. If a file holds many documents, pass the marker that
separates them, e.g. --separator "<|endoftext|>".
"""

from __future__ import annotations

import argparse
from array import array
from pathlib import Path

import numpy as np

from .tokenizer import Tokenizer


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", nargs="+", required=True, help="text files")
    ap.add_argument("--out", default="data", help="output directory")
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--separator", default=None, help="marker between documents inside a file")
    ap.add_argument("--tokenizer-sample-mb", type=float, default=20.0,
                    help="train the tokenizer on at most this much text")
    args = ap.parse_args(argv)

    if not 258 <= args.vocab_size <= 65536:
        ap.error("--vocab-size must be between 258 and 65536 (ids are stored as uint16)")

    docs: list[str] = []
    for p in args.input:
        text = Path(p).read_text(encoding="utf-8", errors="replace")
        parts = text.split(args.separator) if args.separator else [text]
        docs.extend(d.strip("\n") for d in parts if d.strip())
    total = sum(len(d) for d in docs)
    if total == 0:
        ap.error("input files are empty")
    print(f"read {len(docs)} document(s), {total / 1e6:.2f}M characters")

    limit, sample, size = int(args.tokenizer_sample_mb * 1e6), [], 0
    for d in docs:
        sample.append(d[: limit - size])
        size += len(sample[-1])
        if size >= limit:
            break
    tok = Tokenizer.train("\n".join(sample), args.vocab_size)
    print(f"tokenizer trained: vocab size {tok.vocab_size}")

    ids = array("H")
    for doc in docs:
        ids.extend(tok.encode(doc))
        ids.append(tok.eot_id)
    data = np.frombuffer(ids, dtype=np.uint16)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    split = int(len(data) * (1 - args.val_fraction))
    data[:split].tofile(out / "train.bin")
    data[split:].tofile(out / "val.bin")
    tok.save(out / "tokenizer.json")
    print(f"wrote {split} train and {len(data) - split} validation tokens to {out}/ "
          f"({total / len(data):.2f} characters per token)")


if __name__ == "__main__":
    main()
