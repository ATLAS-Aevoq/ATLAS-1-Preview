"""Dataset construction for ATLAS-1.

Two streams are produced:

* ``pretrain``  -- a wide mixture of public-domain prose, factual sentences,
                  arithmetic, logic puzzles and short narratives. Used for
                  self-supervised next-particle prediction, denoising and the
                  relational/direction objectives.
* ``sft``       -- chat-formatted instruction data with a loss mask so that the
                  model is only trained on assistant tokens.

Both are stored as flat packed token arrays (uint16) plus a per-token loss
weight (uint8), which keeps the loader trivial and fast on CPU runners.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np

from . import corpus
from .config import AtlasConfig, build_config
from .tokenizer import AtlasTokenizer, train_tokenizer

EOS = "<eos>"


def _log(msg: str) -> None:
    print(f"[data] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Source documents
# ---------------------------------------------------------------------------

def pretrain_documents(rng: random.Random, n_synth: int = 120_000) -> Iterator[str]:
    """A deterministic-ish mixture of prose and procedurally generated text."""
    for s in corpus.fact_sentences(rng):
        yield s
    for s in corpus.STORIES:
        yield s
    for s in corpus.POEMS:
        yield s
    for _ in range(n_synth):
        r = rng.random()
        if r < 0.22:
            # discourse-level prose is the main source of long-range coherence
            yield corpus.passage(rng)
        elif r < 0.34:
            yield corpus.arithmetic(rng)
        elif r < 0.44:
            yield corpus.word_problem(rng)
        elif r < 0.50:
            yield corpus.syllogism(rng)
        elif r < 0.55:
            yield corpus.logic_puzzle(rng)
        elif r < 0.62:
            yield corpus.explanation(rng)
        elif r < 0.67:
            yield corpus.howto(rng)
        elif r < 0.71:
            yield corpus.compare_passage(rng)
        elif r < 0.93:
            yield corpus.narrative(rng)
        else:
            yield rng.choice(corpus.STORIES)


def sft_examples(rng: random.Random) -> Iterator[tuple[str, str, str, str]]:
    """Yield (question, mode token, thought, answer).

    Plain instruction pairs are answered in the shallow modes, because there is
    no work to show. Reasoning items arrive with a real trace and their own
    mode, so the field learns to condition the presence of thinking on the mode
    particle.
    """
    shallow = ["<quick>", "<light>", "<moderate>"]
    for q, a in corpus.qa_pairs(rng):
        yield q, rng.choice(shallow), "", a
    for q, a in corpus.chat_pairs(rng):
        yield q, rng.choice(shallow), "", a
    for s in rng.sample(list(corpus.STORIES), 6):
        yield "Write a short story.", "<light>", "", s
    for p in corpus.POEMS:
        yield "Write a short poem.", "<light>", "", p
    for _ in range(300):
        yield "Do some arithmetic for me please.", "<quick>", "", corpus.arithmetic(rng)
        yield "Solve this logic puzzle.", "<high>", "", corpus.logic_puzzle(rng)
    # explanatory answers: question first, then a connected explanation
    for _ in range(900):
        ex = corpus.explanation(rng)
        head, _, tail = ex.partition("? ")
        if tail:
            yield head + "?", "<moderate>", "", tail
    for _ in range(400):
        h = corpus.howto(rng)
        head, _, tail = h.partition(". ")
        if tail:
            yield head + ".", "<light>", "", tail
    for _ in range(300):
        c = corpus.compare_passage(rng)
        yield "Compare two things for me.", "<moderate>", "", c

    # mode-conditioned reasoning traces
    yield from corpus.reasoning_pairs(rng, 4000)

    # the same question answered at different depth, so the mode particle is
    # the only thing that changes
    for _ in range(120):
        q, thought, answer = corpus._two_step_arithmetic(rng)
        yield q, "<quick>", "", answer
        yield q, "<max>", thought, answer


# ---------------------------------------------------------------------------
# Packing
# ---------------------------------------------------------------------------

def pack(streams: Iterable[tuple[Sequence[int], Sequence[int]]], max_seq: int) -> tuple[np.ndarray, np.ndarray]:
    """Greedily concatenate encoded documents into fixed-length blocks."""
    tok_buf: list[int] = []
    w_buf: list[int] = []
    out_t: list[np.ndarray] = []
    out_w: list[np.ndarray] = []
    for ids, weights in streams:
        tok_buf.extend(ids)
        w_buf.extend(weights)
        while len(tok_buf) >= max_seq + 1:
            out_t.append(np.asarray(tok_buf[:max_seq + 1], dtype=np.uint16))
            out_w.append(np.asarray(w_buf[:max_seq + 1], dtype=np.uint8))
            tok_buf = tok_buf[max_seq + 1:]
            w_buf = w_buf[max_seq + 1:]
    if out_t:
        return np.stack(out_t), np.stack(out_w)
    return np.zeros((0, max_seq + 1), np.uint16), np.zeros((0, max_seq + 1), np.uint8)


def _chunks(it: Iterable, n: int) -> Iterator[list]:
    buf = []
    for x in it:
        buf.append(x)
        if len(buf) >= n:
            yield buf
            buf = []
    if buf:
        yield buf


def _encode_all(tok: AtlasTokenizer, texts: Iterable[str], weights: int = 1) -> Iterator[tuple[list[int], list[int]]]:
    for chunk in _chunks(texts, 2048):
        for ids in tok.encode_batch([t + "\n" for t in chunk]):
            yield (ids + [tok.eos_id], [weights] * (len(ids) + 1))


def _encode_chat(tok: AtlasTokenizer,
                 pairs: Iterable[tuple[str, str, str, str]]) -> Iterator[tuple[list[int], list[int]]]:
    """Encode one turn: <user>q<end><assistant><mode>[ thinkingtrace</think>]a<end>."""
    for q, mode, thought, a in pairs:
        ids = [tok.bos_id, tok.user_id]
        w = [0, 0]
        qi = tok.encode(q)
        ids += qi + [tok.end_id]
        w += [0] * (len(qi) + 1)
        ids += [tok.assistant_id]
        w += [0]
        ids += [tok.mode_ids[mode]]
        w += [0]                      # the mode is given, never predicted
        if thought:
            ti = tok.encode(thought)
            ids += [tok.think_open_id] + ti + [tok.think_close_id]
            w += [1] * (len(ti) + 2)
        ai = tok.encode(a)
        ids += ai + [tok.end_id]
        w += [1] * (len(ai) + 1)
        yield ids, w


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def build(
    out_dir: str | Path,
    preset: str = "tiny",
    seed: int = 1234,
    max_pretrain_tokens: int = 9_000_000,
    vocab_size: int = 8192,
    use_web: bool = True,
    synth_docs: int = 120_000,
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rng = random.Random(seed)

    _log("collecting documents")
    docs = list(pretrain_documents(random.Random(seed), n_synth=synth_docs))
    if use_web:
        books = corpus.fetch_gutenberg(out / "raw")
        _log(f"fetched {len(books)} public-domain books")
        docs.extend(books)
    _log(f"{len(docs)} documents, {sum(len(d) for d in docs)/1e6:.1f} MB of text")

    _log("training tokenizer")
    tok_path = out / "tokenizer.json"
    if not tok_path.exists():
        # sample by byte budget, not by document count: a count-based sample of
        # a large corpus sees only a sliver of its surface forms and the BPE
        # merges run out long before the requested vocabulary is reached
        stride = max(1, len(docs) // 40_000)
        sample, seen_chars, budget_chars = [], 0, 12_000_000
        for d in docs[::stride]:
            sample.append(d)
            seen_chars += len(d)
            if seen_chars >= budget_chars:
                break
        _log(f"tokenizer sample {len(sample)} documents, {seen_chars/1e6:.1f} MB")
        train_tokenizer(iter(sample), vocab_size=vocab_size, out_path=tok_path)
    tok = AtlasTokenizer.load(tok_path)
    _log(f"tokenizer vocab {tok.vocab_size}")

    # hold out a small slice for validation
    held = [d for i, d in enumerate(docs) if i % 97 == 0]
    train_docs = [d for i, d in enumerate(docs) if i % 97 != 0]

    _log("encoding pretrain stream")
    budget = max_pretrain_tokens
    used = 0
    kept: list[str] = []
    for d in train_docs:
        kept.append(d)
        used += len(d) // 3
        if used > budget * 1.15:
            break
    cfg = build_config(preset)
    Xtr, Wtr = pack(_encode_all(tok, kept), max_seq=cfg.max_seq)
    Xva, Wva = pack(_encode_all(tok, held), max_seq=cfg.max_seq)
    _log(f"pretrain: {Xtr.shape[0]} blocks ({Xtr.size/1e6:.1f}M tokens), val {Xva.shape[0]}")
    np.save(out / "pretrain_train.npy", Xtr)
    np.save(out / "pretrain_train_w.npy", Wtr)
    np.save(out / "pretrain_val.npy", Xva)
    np.save(out / "pretrain_val_w.npy", Wva)
    del kept

    _log("encoding sft stream")
    examples = list(sft_examples(random.Random(seed + 7)))
    rng.shuffle(examples)
    cut = max(1, len(examples) // 40)
    val_pairs, train_pairs = examples[:cut], examples[cut:]
    Xs, Ws = pack(_encode_chat(tok, train_pairs), max_seq=cfg.max_seq)
    Xsv, Wsv = pack(_encode_chat(tok, val_pairs), max_seq=cfg.max_seq)
    _log(f"sft: {Xs.shape[0]} blocks, val {Xsv.shape[0]}")
    np.save(out / "sft_train.npy", Xs)
    np.save(out / "sft_train_w.npy", Ws)
    np.save(out / "sft_val.npy", Xsv)
    np.save(out / "sft_val_w.npy", Wsv)

    meta = {
        "preset": preset,
        "vocab_size": tok.vocab_size,
        "pretrain_blocks": int(Xtr.shape[0]),
        "pretrain_val_blocks": int(Xva.shape[0]),
        "sft_blocks": int(Xs.shape[0]),
        "docs": len(docs),
        "books": len(books) if use_web else 0,
        "built_in_s": round(time.time() - t0, 1),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    _log(f"done in {meta['built_in_s']}s")
    return meta


def load_split(data_dir: str | Path, split: str, kind: str = "train") -> tuple[np.ndarray, np.ndarray]:
    d = Path(data_dir)
    x = np.load(d / f"{split}_{kind}.npy", mmap_mode="r")
    w = np.load(d / f"{split}_{kind}_w.npy", mmap_mode="r")
    return x, w


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--preset", default="tiny")
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--max-tokens", type=int, default=9_000_000)
    ap.add_argument("--synth-docs", type=int, default=120_000)
    ap.add_argument("--no-web", action="store_true")
    a = ap.parse_args()
    build(a.out, a.preset, vocab_size=a.vocab_size, max_pretrain_tokens=a.max_tokens,
          use_web=not a.no_web, synth_docs=a.synth_docs)
