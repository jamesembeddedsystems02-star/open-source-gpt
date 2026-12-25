"""Byte-level BPE tokenizer, trained from scratch. Pure Python, no dependencies.

Token ids: 0..255 are raw bytes, then one id per learned merge, then the
special tokens. Any UTF-8 text round-trips exactly.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

EOT = "<|endoftext|>"
USER = "<|user|>"
ASSISTANT = "<|assistant|>"
DEFAULT_SPECIALS = [EOT, USER, ASSISTANT]

_CHUNK = re.compile(r"\s*\S+|\s+")


def _merge(word: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
    out, i, n = [], 0, len(word)
    while i < n:
        if i + 1 < n and word[i] == pair[0] and word[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


class BPETokenizer:
    def __init__(self, merges: list[tuple[int, int]], specials: list[str] | None = None):
        self.merges = [tuple(m) for m in merges]
        self.specials = list(DEFAULT_SPECIALS if specials is None else specials)
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.vocab: list[bytes] = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self.special_ids = {s: len(self.vocab) + i for i, s in enumerate(self.specials)}
        self._id_to_special = {i: s for s, i in self.special_ids.items()}
        self._special_re = (
            re.compile("(" + "|".join(re.escape(s) for s in self.specials) + ")")
            if self.specials
            else None
        )
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.specials)

    @property
    def eot_id(self) -> int:
        return self.special_ids[EOT]

    # ------------------------------------------------------------- training
    @classmethod
    def train(cls, text: str, vocab_size: int, specials: list[str] | None = None) -> "BPETokenizer":
        specials = list(DEFAULT_SPECIALS if specials is None else specials)
        n_merges = vocab_size - 256 - len(specials)
        if n_merges < 0:
            raise ValueError(f"vocab_size must be at least {256 + len(specials)}")
        if specials:
            text = re.sub("|".join(re.escape(s) for s in specials), " ", text)

        # Count each distinct chunk once; merges then run over unique chunks.
        words = Counter(tuple(c.encode("utf-8")) for c in _CHUNK.findall(text))
        merges: list[tuple[int, int]] = []
        for step in range(n_merges):
            pairs: Counter = Counter()
            for word, freq in words.items():
                for pair in zip(word, word[1:]):
                    pairs[pair] += freq
            if not pairs:
                break
            best = max(pairs, key=lambda p: (pairs[p], -p[0], -p[1]))
            if pairs[best] < 2:
                break
            new_id = 256 + step
            merges.append(best)
            merged: Counter = Counter()
            for word, freq in words.items():
                merged[_merge(word, best, new_id)] += freq
            words = merged
        return cls(merges, specials)

    # ------------------------------------------------------------- encoding
    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        word = tuple(chunk.encode("utf-8"))
        while len(word) > 1:
            pair = min(zip(word, word[1:]), key=lambda p: self.ranks.get(p, float("inf")))
            rank = self.ranks.get(pair)
            if rank is None:
                break
            word = _merge(word, pair, 256 + rank)
        ids = list(word)
        if len(self._cache) < 200_000:
            self._cache[chunk] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        parts = self._special_re.split(text) if self._special_re else [text]
        ids: list[int] = []
        for part in parts:
            if part in self.special_ids:
                ids.append(self.special_ids[part])
            else:
                for chunk in _CHUNK.findall(part):
                    ids.extend(self._encode_chunk(chunk))
        return ids

    def decode(self, ids) -> str:
        out: list[bytes] = []
        for i in ids:
            i = int(i)
            if i in self._id_to_special:
                out.append(self._id_to_special[i].encode("utf-8"))
            else:
                out.append(self.vocab[i])
        return b"".join(out).decode("utf-8", errors="replace")

    # ------------------------------------------------------------ save/load
    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps({"merges": self.merges, "specials": self.specials}), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([tuple(m) for m in data["merges"]], data["specials"])
