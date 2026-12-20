"""Parity test: PyTorch reference vs the JavaScript browser engine.

    python3 -m tests.parity          # or: python3 tests/parity.py

Writes a float32 export of a smoke-sized model plus reference logits, then
runs `tests/parity_run.js` under node and fails if the two disagree.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atlas.config import build_config  # noqa: E402
from atlas.export import export_model  # noqa: E402
from atlas.model import AtlasModel, refine  # noqa: E402
from atlas.tokenizer import train_tokenizer  # noqa: E402

WORK = Path("/tmp/atlas_parity")
TOL = 2e-3


def main() -> int:
    torch.manual_seed(7)
    WORK.mkdir(parents=True, exist_ok=True)
    corpus = [
        "The quick brown fox jumps over the lazy dog near the river bank.",
        "Paris is the capital of France and Berlin is the capital of Germany.",
        "12 + 30 = 42 and 7 * 6 = 42 as well.",
        "She walked into the garden carrying a red ball, and the air smelled of rain.",
        "A triangle has three sides and its interior angles add up to 180 degrees.",
        "All dogs are mammals. All mammals are animals. Therefore all dogs are animals.",
        "<bos><user>hi<end><assistant>hello<end>",
    ] * 30
    tok = train_tokenizer(iter(corpus), vocab_size=1024, out_path=WORK / "tok.json")
    cfg = build_config("smoke")
    cfg.vocab_size = tok.vocab_size
    model = AtlasModel(cfg)
    # the relation channel starts near zero, which would hide any disagreement
    # with the JS engine; scale it up so the parity check actually bites
    boost = float(os.environ.get("PARITY_PAIR_STD", "0.25"))
    if boost:
        with torch.no_grad():
            r = cfg.pair_rank
            model.pair_a.normal_(std=boost)
            model.pair_b.normal_(std=boost)
            model.pair_c.normal_(std=boost / math.sqrt(r))
    model.eval()

    text = "Paris is the capital of France. 12 + 30 = 42."
    ids = tok.encode(text)[:14]
    T = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        causal = model(T, causal=True)["logits"][0].float().numpy()
        bidir = model(T, causal=False)["logits"][0].float().numpy()

    # tokenizer parity cases
    cases = [
        "Paris is the capital of France.",
        "Hello, world! 42 + 7 = 49?",
        "  leading spaces and\ttabs\nand newlines",
        "don't stop believin' — unicode: café, naïve, 東京",
        "<bos><user>hi there<end>",
    ]
    tok_cases = [{"text": c, "ids": tok.encode(c)} for c in cases]

    info = export_model(model, tok, WORK / "model", meta={"parity": True}, dtype="float32")
    ref = {
        "ids": ids,
        "causal": causal.tolist(),
        "bidir": bidir.tolist(),
        "tokenizer": tok_cases,
        "tolerance": TOL,
    }
    (WORK / "ref.json").write_text(json.dumps(ref))
    print(f"[parity] exported {info['params']/1e6:.2f}M params, {info['bytes']/1e6:.1f} MB (float32)")
    print(f"[parity] sequence length {len(ids)}: {text!r}")

    res = subprocess.run(
        ["node", str(ROOT / "tests" / "parity_run.js"), str(WORK)],
        capture_output=True, text=True,
    )
    print(res.stdout.strip())
    if res.returncode != 0:
        print(res.stderr.strip()[-4000:])
        return 1

    # also check the Python-side self-correction helper runs
    with torch.no_grad():
        seq = torch.tensor([ids], dtype=torch.long)
        fixed = refine(model, seq, prompt_len=4, passes=1)
    assert fixed.shape == seq.shape, "refine changed the sequence length"
    print("[parity] python refine() ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
