"""Decoder-only transformer (GPT), written from scratch in PyTorch.

Design follows the building blocks common in current open-weight LLMs:
pre-norm blocks with RMSNorm, rotary position embeddings (RoPE), causal
self-attention with optional grouped-query attention, a SwiGLU MLP, no biases,
and tied input/output embeddings. Generation uses a key/value cache.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 4096
    block_size: int = 256  # maximum context length in tokens
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.0
    n_kv_head: int = 0  # grouped-query attention: key/value heads; 0 means same as n_head


# Size presets. Parameter counts are approximate, for a 4k vocabulary.
PRESETS = {
    "tiny": dict(n_layer=4, n_head=4, n_embd=128, block_size=128),  # ~1M, runs on CPU
    "small": dict(n_layer=8, n_head=8, n_kv_head=4, n_embd=512, block_size=512),  # ~25M, one Colab GPU
    "base": dict(n_layer=12, n_head=12, n_kv_head=4, n_embd=768, block_size=1024),  # ~80M, near GPT-2 small
}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        h = x.float()  # normalise in float32 so half-precision training cannot overflow here
        return self.weight * (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x)


def apply_rope(x, cos, sin):
    """Rotate pairs of channels by a position-dependent angle. x: (B, H, T, D)."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.n_kv = cfg.n_kv_head or cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.max_ctx = cfg.block_size
        self.dropout = cfg.dropout
        self.q = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.kv = nn.Linear(cfg.n_embd, 2 * self.n_kv * self.head_dim, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        q = self.q(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k, v = self.kv(x).view(B, T, 2, self.n_kv, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if cache is not None:  # reuse keys/values of earlier tokens, keep the newest max_ctx
            if "k" in cache:
                k, v = torch.cat((cache["k"], k), dim=2), torch.cat((cache["v"], v), dim=2)
            k, v = k[:, :, -self.max_ctx :], v[:, :, -self.max_ctx :]
            cache["k"], cache["v"] = k, v

        if self.n_kv != self.n_head:  # each key/value head is shared by a group of query heads
            rep = self.n_head // self.n_kv
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)

        S = k.size(2)
        drop = self.dropout if self.training else 0.0
        if S == T:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=drop)
        else:  # query i sits at key position S - T + i and may look at everything up to it
            mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(S - T)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=drop)
        return self.proj(y.transpose(1, 2).reshape(B, T, C))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.n_embd)
        self.attn = Attention(cfg)
        self.norm2 = RMSNorm(cfg.n_embd)
        hidden = 8 * cfg.n_embd // 3  # SwiGLU uses 3 matrices, so 8/3 keeps the 4x-MLP parameter count
        self.gate = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.up = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.proj = nn.Linear(hidden, cfg.n_embd, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, cache=None):
        x = x + self.drop(self.attn(self.norm1(x), cos, sin, cache))
        h = self.norm2(x)
        return x + self.drop(self.proj(F.silu(self.gate(h)) * self.up(h)))  # SwiGLU


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        if cfg.n_embd % cfg.n_head or (cfg.n_embd // cfg.n_head) % 2:
            raise ValueError("n_embd / n_head must be an even integer")
        if cfg.n_kv_head and cfg.n_head % cfg.n_kv_head:
            raise ValueError("n_head must be a multiple of n_kv_head")
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.norm = RMSNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.head.weight = self.embed.weight  # weight tying

        head_dim = cfg.n_embd // cfg.n_head
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self.apply(self._init)
        for block in self.blocks:  # scale residual outputs so depth doesn't blow up activations
            for layer in (block.attn.proj, block.proj):
                nn.init.normal_(layer.weight, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _rope(self, start: int, length: int):
        pos = torch.arange(start, start + length, device=self.inv_freq.device).float()
        angles = torch.outer(pos, self.inv_freq)  # (T, head_dim/2)
        return angles.cos(), angles.sin()

    def forward(self, idx, targets=None, cache=None, pos=0):
        """cache: list of per-layer dicts (see generate); pos: position of idx[:, 0]."""
        T = idx.shape[1]
        if T > self.cfg.block_size:
            raise ValueError(f"sequence length {T} exceeds block_size {self.cfg.block_size}")
        x = self.drop(self.embed(idx))
        cos, sin = self._rope(pos, T)
        for i, block in enumerate(self.blocks):
            x = block(x, cos, sin, None if cache is None else cache[i])
        logits = self.head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @staticmethod
    def _sample(logits, temperature, top_k, top_p):
        if temperature <= 0:
            return logits.argmax(-1, keepdim=True)
        logits = logits / temperature
        if top_k:
            kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        probs = F.softmax(logits, dim=-1)
        if top_p and top_p < 1.0:  # keep the smallest set of tokens whose probability reaches top_p
            sorted_p, order = probs.sort(dim=-1, descending=True)
            sorted_p[sorted_p.cumsum(-1) - sorted_p > top_p] = 0.0
            probs = torch.zeros_like(probs).scatter(-1, order, sorted_p)
            probs = probs / probs.sum(-1, keepdim=True)
        return torch.multinomial(probs, 1)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=50, top_p=None,
                 stop_id=None, use_cache=True):
        """Append up to max_new_tokens tokens to idx.

        With the cache, each step runs the network on one new token instead of the
        whole context. Past block_size the cache drops its oldest entries.
        """
        cache = [{} for _ in self.blocks] if use_cache else None
        pos, nxt = 0, None
        for _ in range(max_new_tokens):
            if cache is None:
                logits, _ = self(idx[:, -self.cfg.block_size :])
            elif nxt is None:
                prompt = idx[:, -self.cfg.block_size :]
                logits, _ = self(prompt, cache=cache, pos=0)
                pos = prompt.size(1)
            else:
                logits, _ = self(nxt, cache=cache, pos=pos)
                pos += 1
            nxt = self._sample(logits[:, -1, :], temperature, top_k, top_p)
            idx = torch.cat((idx, nxt), dim=1)
            if stop_id is not None and (nxt == stop_id).all():
                break
        return idx
