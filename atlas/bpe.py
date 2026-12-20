"""A small, self-contained byte-level BPE.

No external tokenizer dependency: the same algorithm runs in Python for
training/encoding and in JavaScript for the browser, and the exported merge
table is the whole description of the vocabulary.

Vocabulary layout (fixed, which keeps the browser code simple):

    [0 .. n_special-1]        special tokens
    [n_special .. +255]       the 256 raw bytes
    [.. ]                     merges, in rank order
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Sequence

# Equivalent to the GPT-2 pre-tokenisation split. `[^\W\d_]` is "a unicode
# letter" in Python's `re`, matching `\p{L}` in the JS engine.
PATTERN = r"'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+"
_SPLIT = re.compile(PATTERN)


def pretokenize(text: str) -> list[bytes]:
    return [m.group(0).encode("utf-8") for m in _SPLIT.finditer(text)]


class BPETrainer:
    """Greedy BPE with incremental pair counts."""

    def __init__(self, specials: Sequence[str]):
        self.specials = list(specials)
        self.n_special = len(self.specials)
        self.byte_offset = self.n_special
        self.merges: list[tuple[int, int, int]] = []
        self.ranks: dict[tuple[int, int], tuple[int, int]] = {}

    def _word_ids(self, word: bytes) -> tuple[int, ...]:
        return tuple(self.byte_offset + b for b in word)

    def train(self, texts: Iterable[str], vocab_size: int, min_frequency: int = 2) -> "BPETrainer":
        freq: Counter[bytes] = Counter()
        for text in texts:
            for piece in pretokenize(text):
                freq[piece] += 1
        words: list[list[int]] = []
        counts: list[int] = []
        for piece, c in freq.items():
            if len(piece) == 0:
                continue
            words.append(list(self._word_ids(piece)))
            counts.append(c)

        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_where: dict[tuple[int, int], set[int]] = defaultdict(set)
        for wi, (w, c) in enumerate(zip(words, counts)):
            for a, b in zip(w, w[1:]):
                pair_counts[(a, b)] += c
                pair_where[(a, b)].add(wi)

        n_merges = max(0, vocab_size - self.n_special - 256)
        for _ in range(n_merges):
            if not pair_counts:
                break
            best, best_count = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))
            if best_count < min_frequency:
                break
            new_id = self.n_special + 256 + len(self.merges)
            self.merges.append((best[0], best[1], new_id))
            self.ranks[best] = (len(self.merges) - 1, new_id)

            for wi in list(pair_where.pop(best, ())):
                w, c = words[wi], counts[wi]
                for a, b in zip(w, w[1:]):
                    pair_counts[(a, b)] -= c
                    if pair_counts[(a, b)] <= 0:
                        pair_counts.pop((a, b), None)
                    pair_where[(a, b)].discard(wi)
                merged: list[int] = []
                i = 0
                while i < len(w):
                    if i + 1 < len(w) and w[i] == best[0] and w[i + 1] == best[1]:
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(w[i])
                        i += 1
                words[wi] = merged
                for a, b in zip(merged, merged[1:]):
                    pair_counts[(a, b)] += c
                    pair_where[(a, b)].add(wi)
        return self

    # -- encoding ---------------------------------------------------------
    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for piece in pretokenize(text):
            out.extend(self._encode_piece(piece))
        return out

    def _encode_piece(self, piece: bytes) -> list[int]:
        w = list(self._word_ids(piece))
        if len(w) < 2:
            return w
        while True:
            best_rank, best_i, best_id = None, -1, -1
            for i in range(len(w) - 1):
                r = self.ranks.get((w[i], w[i + 1]))
                if r is not None and (best_rank is None or r[0] < best_rank):
                    best_rank, best_i, best_id = r[0], i, r[1]
            if best_rank is None:
                return w
            w = w[:best_i] + [best_id] + w[best_i + 2:]

    # -- export -----------------------------------------------------------
    def export(self, path: str | Path) -> dict:
        payload = {
            "specials": {s: i for i, s in enumerate(self.specials)},
            "n_special": self.n_special,
            "merges": [list(m) for m in self.merges],
            "vocab_size": self.n_special + 256 + len(self.merges),
            "pattern": None,
        }
        Path(path).write_text(json.dumps(payload, separators=(",", ":")))
        return {"merges": len(self.merges), "vocab": payload["vocab_size"]}

    @staticmethod
    def load(path: str | Path) -> "BPETrainer":
        raw = json.loads(Path(path).read_text())
        t = BPETrainer(list(raw["specials"].keys()))
        for a, b, nid in raw["merges"]:
            t.merges.append((a, b, nid))
            t.ranks[(a, b)] = (len(t.merges) - 1, nid)
        return t


def train_bpe(texts: Iterable[str], vocab_size: int, specials: Sequence[str],
              min_frequency: int = 2) -> BPETrainer:
    return BPETrainer(specials).train(texts, vocab_size, min_frequency)
