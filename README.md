# open-source-gpt

A GPT language model built and trained from scratch, fully open source (MIT).
Everything is in this repo: the tokenizer, the model, the training loop and the sampler.
No pretrained weights are used.

## What this is, and what it is not

This is a real, working GPT you can train yourself, from a 1M-parameter model on a
laptop CPU up to roughly 80M parameters on a single GPU.

It is not a frontier model. Models such as GPT-6.3 Astra or the large open-weight
models (Kimi, DeepSeek, Qwen) are thousands of times larger and are trained on
GPU clusters with web-scale data. The gap is compute and data, not code: the
architecture here uses the same building blocks those open models use.

## Architecture

Decoder-only transformer, following the design common to current open-weight LLMs
(Llama, Qwen, Gemma):

| Component | Choice |
|---|---|
| Normalisation | RMSNorm, pre-norm |
| Position | Rotary embeddings (RoPE) |
| Attention | Causal, with grouped-query attention (GQA) |
| Feed-forward | SwiGLU |
| Other | No biases, tied input/output embeddings |
| Tokenizer | Byte-level BPE, trained on your own text |

Generation uses a key/value cache, so each new token costs one small step instead
of a full pass over the context (about 10x faster for the `small` preset on CPU).

Not implemented yet: mixture-of-experts layers, QK-norm.

## Quick start

```bash
pip install -e ".[dev]"
pytest                      # 15 tests

# 1. Put plain-text files in data/, then build the tokenizer and token files
python -m osgpt.prepare --input data/*.txt --out data --vocab-size 4096

# 2. Train
python -m osgpt.train --data data --out out --preset tiny --steps 2000

# 3. Generate
python -m osgpt.sample --ckpt out/ckpt.pt --prompt "Once upon a time" --top-p 0.9

# 4. Measure loss and perplexity on held-out text
python -m osgpt.evaluate --ckpt out/ckpt.pt --data data
```

Training uses a GPU automatically if one is present. Add `--resume` to continue a run.

To train the `small` model on a free GPU, open
[`notebooks/train_tinystories.ipynb`](notebooks/train_tinystories.ipynb) in Colab or Kaggle.

## Model sizes

| Preset | Parameters (4k vocab) | Context | Where to train |
|---|---|---|---|
| `tiny` | ~1M | 128 tokens | Laptop CPU, minutes |
| `small` | ~25M | 512 tokens | One free Colab or Kaggle GPU |
| `base` | ~80M | 1024 tokens | One strong GPU, many hours |

## Training data

The model learns only from the text you give it, so data decides quality.
Open datasets on Hugging Face and Kaggle are the practical source. A good first
one is TinyStories (`roneneldan/TinyStories` on Hugging Face): simple English
that small models can learn to write coherently. Export any dataset to `.txt`
files and run `osgpt.prepare` on them.

## Status

Tested on CPU only: unit tests pass, and a 600-step `tiny` run on 0.5 MB of text
brought perplexity from 2048 (random) to about 63. The `small` and `base` presets
have not been trained, and neither GPU training (including the half-precision
path) nor the notebook has been run yet.

## Roadmap

1. Train `small` on TinyStories on a Colab/Kaggle GPU and publish the checkpoint.
2. Chat format and instruction fine-tuning.
3. Larger data, larger presets, mixture-of-experts layers.
4. Benchmarks beyond perplexity.

Done: KV cache, top-p sampling, perplexity evaluation, training notebook.

## Licence

MIT. See [LICENSE](LICENSE).
