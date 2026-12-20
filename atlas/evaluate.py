"""Evaluate a trained checkpoint and write a small JSON report.

    python -m atlas.evaluate --data data --runs runs/main --out docs/eval/report.json

Reports validation cross-entropy / perplexity on every split, next-token
accuracy, and a few sampled completions so the state of the field is visible
without opening a browser.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .config import build_config
from .data import load_split
from .model import AtlasModel
from .tokenizer import AtlasTokenizer

PROBES = [
    ("<bos><user>What is the capital of France?<end><assistant><quick>", 24),
    ("<bos><user>What is 17 + 25 + 8?<end><assistant><high>", 40),
    ("<bos><user>Which is larger, 6 * 7 or 5 + 36?<end><assistant><max>", 48),
    ("<bos><user>Mia has 12 apples, buys 8 more, then gives 5 away. How many does Mia have now?<end><assistant><high>", 64),
    ("<bos><user>Write a short poem about the ocean.<end><assistant><light>", 56),
    ("<bos><user>Why is the sky blue?<end><assistant><moderate>", 56),
]


def pick_ckpt(runs: Path) -> Path | None:
    for name in ("ckpt_finetune.pt", "ckpt_sft.pt", "ckpt_pretrain.pt"):
        p = runs / name
        if p.exists():
            return p
    return None


@torch.no_grad()
def split_metrics(model: AtlasModel, data: Path, split: str, batches: int, bs: int) -> dict:
    try:
        x, w = load_split(data, split, "val")
    except FileNotFoundError:
        return {}
    rng = np.random.default_rng(0)
    model.eval()
    ce_tot, correct, total = 0.0, 0, 0
    for _ in range(batches):
        idx = rng.integers(0, len(x), size=min(bs, len(x)))
        tb = torch.from_numpy(np.asarray(x[idx])).long()
        out = model(tb[:, :-1], causal=True)
        logits = out["logits"]
        tgt = tb[:, 1:]
        ce = torch.nn.functional.cross_entropy(
            logits.reshape(-1, model.cfg.vocab_size), tgt.reshape(-1), reduction="mean"
        )
        ce_tot += float(ce)
        correct += int((logits.argmax(-1) == tgt).sum())
        total += tgt.numel()
    ce = ce_tot / max(1, batches)
    return {"val_ce": round(ce, 4), "val_ppl": round(math.exp(min(ce, 20)), 2),
            "next_token_acc": round(correct / max(1, total), 4), "blocks": int(len(x))}


@torch.no_grad()
def sample(model: AtlasModel, tok: AtlasTokenizer, prompt: str, max_new: int,
           temperature: float = 0.85, top_k: int = 40, seed: int = 0) -> str:
    ids = tok.encode(prompt)
    g = torch.Generator().manual_seed(seed)
    model.eval()
    cur = list(ids)
    for _ in range(max_new):
        if len(cur) >= model.cfg.max_seq:
            break
        t = torch.tensor([cur[-model.cfg.max_seq:]], dtype=torch.long)
        logits = model(t, causal=True)["logits"][0, -1].float() / temperature
        if top_k > 0:
            kth = torch.topk(logits, min(top_k, logits.numel())).values[-1]
            logits = torch.where(logits < kth, torch.full_like(logits, -1e9), logits)
        probs = torch.softmax(logits, dim=-1)
        nxt = int(torch.multinomial(probs, 1, generator=g))
        cur.append(nxt)
        if nxt in (tok.end_id, tok.eos_id, tok.pad_id):
            break
    return tok.decode(cur)[len(tok.decode(ids)):]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--runs", default="runs/main")
    ap.add_argument("--preset", default="tiny")
    ap.add_argument("--out", default="docs/eval/report.json")
    ap.add_argument("--samples", default="docs/eval/samples.txt")
    ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    data, runs = Path(args.data), Path(args.runs)
    tok = AtlasTokenizer.load(data / "tokenizer.json")
    cfg = build_config(args.preset)
    if tok.vocab_size != cfg.vocab_size:
        cfg.vocab_size = tok.vocab_size
    model = AtlasModel(cfg)

    ck = pick_ckpt(runs)
    report: dict = {"generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "params": sum(p.numel() for p in model.parameters()),
                    "vocab_size": cfg.vocab_size, "checkpoint": None, "splits": {}}
    if ck is None:
        report["error"] = "no checkpoint found"
        print(json.dumps(report, indent=2))
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2))
        return

    state = torch.load(ck, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    report["checkpoint"] = ck.name
    report["stage"] = state.get("stage")
    report["step"] = int(state.get("step", 0))
    report["tokens_seen"] = int(state.get("tokens", 0))

    for split in ("pretrain", "sft"):
        m = split_metrics(model, data, split, args.batches, args.batch_size)
        if m:
            report["splits"][split] = m

    lines = [f"checkpoint: {ck.name} step={report['step']} tokens={report['tokens_seen']}", ""]
    for prompt, n in PROBES:
        txt = sample(model, tok, prompt, n, seed=hash(prompt) % 10000)
        clean = txt.replace("\n", " ").strip()
        lines.append(f"PROMPT  {prompt}")
        lines.append(f"REPLY   {clean[:400]}")
        lines.append("")
        print(f"[eval] {prompt[:60]} -> {clean[:120]}")
    Path(args.samples).parent.mkdir(parents=True, exist_ok=True)
    Path(args.samples).write_text("\n".join(lines))
    report["samples_file"] = args.samples

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "splits"}, indent=2))
    for k, v in report["splits"].items():
        print(f"[eval] {k}: {v}")


if __name__ == "__main__":
    main()
