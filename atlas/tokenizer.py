"""Tokenizer facade used by the training code and the export pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

from .bpe import BPETrainer, pretokenize, train_bpe

SPECIALS = ["<pad>", "<bos>", "<eos>", "<user>", "<assistant>", "<end>",
            "<quick>", "<light>", "<moderate>", "<high>", "<max>",
            " thinking", "</think>"]

#: reasoning modes, ordered from cheapest to most deliberate
MODES = ["<quick>", "<light>", "<moderate>", "<high>", "<max>"]


class AtlasTokenizer:
    def __init__(self, bpe: BPETrainer, path: str | Path | None = None):
        self.bpe = bpe
        self.path = Path(path) if path else None
        self.vocab_size = bpe.n_special + 256 + len(bpe.merges)
        sp = {s: i for i, s in enumerate(bpe.specials)}
        self.pad_id = sp["<pad>"]
        self.bos_id = sp["<bos>"]
        self.eos_id = sp["<eos>"]
        self.user_id = sp["<user>"]
        self.assistant_id = sp["<assistant>"]
        self.end_id = sp["<end>"]
        self.mode_ids = {m: sp[m] for m in MODES}
        self.think_open_id = sp[" thinking"]
        self.think_close_id = sp["</think>"]
        self._cache: dict[bytes, list[int]] = {}
        self._bytes = self._build_bytes()

    def _build_bytes(self) -> list[bytes]:
        out = [b""] * self.vocab_size
        for i, s in enumerate(self.bpe.specials):
            out[i] = s.encode()
        for b in range(256):
            out[self.bpe.n_special + b] = bytes([b])
        for a, b, nid in self.bpe.merges:
            out[nid] = out[a] + out[b]
        return out

    # -- encoding ---------------------------------------------------------
    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for piece in pretokenize(text):
            ids = self._cache.get(piece)
            if ids is None:
                ids = self.bpe._encode_piece(piece)
                self._cache[piece] = ids
            out.extend(ids)
        return out

    def encode_batch(self, texts: Sequence[str]) -> list[list[int]]:
        return [self.encode(t) for t in texts]

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        buf = bytearray()
        for i in ids:
            i = int(i)
            if i < 0 or i >= self.vocab_size:
                continue
            if i < self.bpe.n_special:
                if skip_special:
                    continue
                buf.extend(self._bytes[i])
            else:
                buf.extend(self._bytes[i])
        return buf.decode("utf-8", errors="replace")

    def chat_ids(self, turns: Sequence[tuple[str, str]]) -> list[int]:
        ids: list[int] = [self.bos_id]
        for role, content in turns:
            ids.append(self.user_id if role == "user" else self.assistant_id)
            ids.extend(self.encode(content))
            ids.append(self.end_id)
        if turns and turns[-1][0] == "user":
            ids.append(self.assistant_id)
        return ids

    # -- persistence ------------------------------------------------------
    def save(self, path: str | Path) -> None:
        self.bpe.export(path)
        self.path = Path(path)

    def export_js(self, path: str | Path) -> dict:
        return self.bpe.export(path)

    @classmethod
    def load(cls, path: str | Path) -> "AtlasTokenizer":
        return cls(BPETrainer.load(path), path)


def train_tokenizer(texts: Iterable[str], vocab_size: int, out_path: str | Path,
                    min_frequency: int = 2) -> AtlasTokenizer:
    bpe = train_bpe(texts, vocab_size, SPECIALS, min_frequency=min_frequency)
    bpe.export(out_path)
    return AtlasTokenizer(bpe, out_path)
