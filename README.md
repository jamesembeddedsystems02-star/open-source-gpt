# open-source-gpt

A GPT language model built and trained **from scratch**: its own tokenizer, its own
transformer, its own training loop. No pretrained weights, no external model APIs.

## What this is, and is not

This is a complete, working, small-scale GPT that you can read end to end and train
yourself. It is **not** comparable to frontier models such as GPT-6.3 Astra. Those take
tens of thousands of GPUs and web-scale data; the architecture here is the same family,
but capability comes from scale, and this repo starts at the small end. The roadmap
below shows what each step up costs.

## What's inside

| File | What it does |
|---|---|
| `osgpt/tokenizer.py` | Byte-level BPE tokenizer trained on your text. Pure Python. |
| `osgpt/model.py` | Decoder-only transformer: RMSNorm, rotary position embeddings, causal attention, weight tying. |
| `osgpt/train.py` | Tokenizes the data and trains: AdamW, warmup + cosine learning rate, gradient clipping, mixed precision on GPU. |
| `osgpt/sample.py` | Generates text from a checkpoint. |
| `tests/` | Tokenizer round-trip, causality, overfit and end-to-end training tests. |

## Quick start

```bash
pip install -e ".[dev]"
pytest                      # 9 tests, a few seconds on CPU

# Train on any UTF-8 text file
python -m osgpt.train --data data/input.txt --preset tiny --vocab-size 1024 --steps 2000 --lr 3e-3
python -m osgpt.sample --out out --prompt "Once upon a time"
```

Outputs go to `out/`: `tokenizer.json`, `train.bin`, `val.bin`, `ckpt.pt` (the best
checkpoint by validation loss). Delete `out/` when you change the data or vocabulary
size, because the tokenizer and token files are reused if they exist.

## Model sizes

| Preset | Layers / heads / width | Context | Parameters (4096 vocab) | Runs on |
|---|---|---|---|---|
| `tiny` | 2 / 2 / 64 | 64 | ~0.4M | CPU, seconds to minutes |
| `small` | 6 / 6 / 384 | 256 | ~12M | Laptop GPU or free Colab |
| `base` | 12 / 12 / 768 | 1024 | ~88M | One good GPU, hours to days |

Only `tiny` has been trained and tested so far (on CPU). `small` and `base` use the
same code path but have not been run on a GPU yet.

## Roadmap

1. **Now:** character-to-story scale. Train `small` on a few MB to a few hundred MB of text.
2. **Faster tokenizer training.** The pure-Python BPE is fine up to tens of MB; larger
   corpora need a faster implementation.
3. **Chat format.** The tokenizer already reserves `<|user|>`, `<|assistant|>` and
   `<|endoftext|>`; add a chat dataset and a chat command.
4. **Scale up.** Multi-GPU training, gradient accumulation, resumable checkpoints,
   larger presets, streaming datasets.
5. **Evaluation.** Held-out perplexity and task benchmarks, tracked per checkpoint.

## License

MIT. See `LICENSE`.
