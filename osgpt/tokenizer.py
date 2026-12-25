"""Byte-level BPE tokenizer, trained from scratch. Pure Python, no dependencies.

Ids 0..255 are raw bytes, so any text can be encoded and decoding is lossless.
Ids 256.. are learned merges. The last id is the end-of-text marker.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

# Split text into "word" chunks; merges never cross a chunk boundary.
# Every character lands in exactly one chunk, so encode/decode round-trips.
CHUNK = re.compile(r"\s?\S+|\s")


def _merge(ids: list[int], pair: tuple[int, int], new: int) -> list[int]:
    out, i, n = [], 0, len(ids)
    while i < n:
        if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class Tokenizer:
    def __init__(self, merges: list[tuple[int, int]]):
        self.merges = [tuple(m) for m in merges]
        self.ranks = {pair: 256 + i for i, pair in enumerate(self.merges)}
        self.vocab = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self.eot_id = len(self.vocab)
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + 1  # +1 for end-of-text

    @classmethod
    def train(cls, text: str, vocab_size: int) -> "Tokenizer":
        if vocab_size < 258:
            raise ValueError("vocab_size must be at least 258 (256 bytes + 1 merge + end-of-text)")
        words = Counter(CHUNK.findall(text))
        seqs = [(list(w.encode("utf-8")), n) for w, n in words.items()]

        pairs: Counter = Counter()
        where: dict[tuple[int, int], set[int]] = defaultdict(set)
        for i, (ids, n) in enumerate(seqs):
            for p in zip(ids, ids[1:]):
                pairs[p] += n
                where[p].add(i)

        merges: list[tuple[int, int]] = []
        for _ in range(vocab_size - 257):
            if not pairs:
                break
            best = max(pairs, key=pairs.get)
            new = 256 + len(merges)
            merges.append(best)
            for i in where.pop(best, ()):
                ids, n = seqs[i]
                for p in zip(ids, ids[1:]):
                    pairs[p] -= n
                    if pairs[p] <= 0:
                        del pairs[p]
                ids = _merge(ids, best, new)
                seqs[i] = (ids, n)
                for p in zip(ids, ids[1:]):
                    pairs[p] += n
                    where[p].add(i)
        return cls(merges)

    def _encode_chunk(self, word: str) -> list[int]:
        ids = self._cache.get(word)
        if ids is None:
            ids = list(word.encode("utf-8"))
            while len(ids) > 1:
                best = min(zip(ids, ids[1:]), key=lambda p: self.ranks.get(p, float("inf")))
                if best not in self.ranks:
                    break
                ids = _merge(ids, best, self.ranks[best])
            self._cache[word] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for word in CHUNK.findall(text):
            out.extend(self._encode_chunk(word))
        return out

    def decode(self, ids) -> str:
        data = b"".join(self.vocab[i] for i in ids if 0 <= i < len(self.vocab))
        return data.decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"merges": self.merges}), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Tokenizer":
        return cls(json.loads(Path(path).read_text(encoding="utf-8"))["merges"])
