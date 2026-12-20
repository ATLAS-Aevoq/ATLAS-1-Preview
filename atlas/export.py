"""Export ATLAS-1 weights for the browser engine.

The export is deliberately dumb: a flat float16 blob plus a JSON index. The
JavaScript engine reads the same index, so there is exactly one description of
the parameter layout in the project.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from .config import AtlasConfig
from .model import AtlasModel
from .tokenizer import AtlasTokenizer


def iter_tensors(model: AtlasModel) -> Iterable[tuple[str, torch.Tensor]]:
    """Deterministic parameter order shared with the JS engine."""
    yield "emb", model.emb
    yield "pos", model.pos
    yield "w_u", model.w_u
    yield "b_u", model.b_u
    yield "w_s", model.w_s
    yield "b_s", model.b_s
    yield "w_a", model.w_a
    yield "b_a", model.b_a
    yield "w_g", model.w_g
    yield "b_g", model.b_g
    yield "ln_out", model.ln_out
    yield "ln_out_b", model.ln_out_b
    yield "v_topic", model.v_topic
    yield "pair_a", model.pair_a
    yield "pair_b", model.pair_b
    yield "pair_c", model.pair_c
    for i, blk in enumerate(model.blocks):
        p = f"b{i}."
        yield p + "ln_pre", blk.ln_pre
        yield p + "ln_pre_b", blk.ln_pre_b
        yield p + "ln_post", blk.ln_post
        yield p + "ln_post_b", blk.ln_post_b
        yield p + "w_qkv", blk.w_qkv
        yield p + "w_delta", blk.w_delta
        yield p + "beta_u", blk.beta_u
        yield p + "beta_s", blk.beta_s
        yield p + "beta_a", blk.beta_a
        yield p + "pos_bias", blk.pos_bias
        for r, t in enumerate(blk.region_in):
            yield p + f"region_in.{r}", t
        for r, t in enumerate(blk.region_out):
            yield p + f"region_out.{r}", t
        yield p + "w_region", blk.w_region
        yield p + "w_eta", blk.w_eta
        yield p + "b_eta", blk.b_eta
        yield p + "w1", blk.w1
        yield p + "w2", blk.w2


def _pca_basis(model: AtlasModel, k: int = 2) -> np.ndarray:
    """A fixed random-ish projection of latent space to 2D for the field view."""
    e = model.emb.detach().float().numpy()
    e = e - e.mean(0, keepdims=True)
    # power iteration on the covariance for the leading directions
    cov = e.T @ e / max(1, e.shape[0] - 1)
    rng = np.random.default_rng(0)
    q = rng.standard_normal((cov.shape[0], k))
    for _ in range(24):
        q, _ = np.linalg.qr(cov @ q)
    return q.astype(np.float32)


def export_model(
    model: AtlasModel,
    tokenizer: AtlasTokenizer,
    out_dir: str | Path,
    meta: dict | None = None,
    dtype: str = "float16",
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    blobs: list[bytes] = []
    index: dict[str, dict] = {}
    offset = 0
    for name, tensor in iter_tensors(model):
        np_dtype = np.float16 if dtype == "float16" else np.float32
        t = tensor.detach().float().cpu().numpy().astype(np_dtype)
        raw = t.tobytes()
        index[name] = {"shape": list(t.shape), "offset": offset, "n": int(t.size)}
        blobs.append(raw)
        offset += len(raw)
    (out / "weights.bin").write_bytes(b"".join(blobs))

    tok_stats = tokenizer.export_js(out / "tokenizer.json")
    proj = _pca_basis(model)
    payload = {
        "format": "atlas-1-pf16",
        "dtype": dtype,
        "config": model.cfg.to_dict(),
        "tensors": index,
        "bytes": offset,
        "tokenizer": tok_stats,
        "proj": proj.tolist(),
        "meta": meta or {},
    }
    (out / "model.json").write_text(json.dumps(payload, separators=(",", ":")))
    info = {
        "params": sum(int(t.numel()) for _, t in iter_tensors(model)),
        "bytes": offset,
        "symbols": len(index),
    }
    return info
