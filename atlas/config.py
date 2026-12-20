"""Configuration objects for ATLAS-1.

ATLAS-1 is a Particle Field Language Model (PFLM): every subword token is a
particle living in a latent field of up to 256 dimensions. A particle carries

    position   x in R^d          -- where it sits in latent space
    direction  u in R^d, |u|=1   -- how it is oriented / what it points at
    size       s in R            -- log-mass, sigma(s) = probability the token
                                    is (and will be) mentioned
    shape      a in R^d_shape    -- attribute / type code of the particle
    gate       g in (0,1)^d      -- per-dimension support, so different
                                    particles occupy subspaces of different
                                    effective dimensionality
    region     alpha in Delta^R  -- soft membership in R nested regions, each
                                    with its own intrinsic dimensionality

Everything below is a plain dataclass so that the same description can be
serialised to JSON and read by the browser inference engine.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any


@dataclass
class AtlasConfig:
    # ---- vocabulary / sequence -------------------------------------------
    vocab_size: int = 8192
    max_seq: int = 256

    # ---- latent field -----------------------------------------------------
    d_field: int = 256            # maximum dimensionality of the field
    d_shape: int = 32             # dimensionality of the shape code
    region_dims: tuple[int, ...] = (32, 64, 128, 256)
    n_blocks: int = 4             # field evolution blocks
    n_steps: int = 2              # relaxation steps per block
    n_heads: int = 4              # interaction channels
    window: int = 16              # local interaction radius (particles each side)
    d_ff: int = 512
    # low-rank channel that scores how the current particle relates to the
    # particle before it: an explicit multi-token (pair) relation
    pair_rank: int = 24

    # ---- field memory (conversation carry-over) ---------------------------
    memory_slots: int = 32        # particles carried between turns
    memory_decay: float = 0.85    # size decay of carried particles per turn

    # ---- training knobs ---------------------------------------------------
    dropout: float = 0.0
    tie_embeddings: bool = True
    rev_span: int = 3             # mean/median length of denoising spans
    rev_p: float = 0.15           # probability a token is corrupted
    size_horizon: int = 48        # window used to label "will be mentioned"
    dir_temperature: float = 0.2  # contrastive temperature for directions

    # ---- loss weights -----------------------------------------------------
    w_lm: float = 1.0
    w_denoise: float = 0.6
    w_size: float = 0.15
    w_dir: float = 0.05
    w_region_balance: float = 0.01
    w_dim_budget: float = 0.02

    def __post_init__(self) -> None:
        assert self.d_field % self.n_heads == 0, "d_field must divide by n_heads"
        assert max(self.region_dims) <= self.d_field
        assert all(d % 8 == 0 for d in self.region_dims)

    @property
    def n_regions(self) -> int:
        return len(self.region_dims)

    @property
    def head_dim(self) -> int:
        return self.d_field // self.n_heads

    @property
    def n_params_estimate(self) -> int:
        d, S, D = self.d_field, self.d_shape, self.d_ff
        emb = self.vocab_size * d
        init = 3 * d * d + d * S + d + d
        per_block = (
            (2 * d + S + 1) * 3 * d          # qkv from [x,u,a,s]
            + d * d                          # attention output
            + (5 * d + S + 3) * (2 * d + 1 + S)  # delta projection
            + sum(2 * d * r for r in self.region_dims)  # region subspaces
            + 2 * d * D                      # ffn
        )
        heads = d * d + d + self.vocab_size  # readout extras (topic bias)
        return emb + init + per_block * self.n_blocks + heads

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["region_dims"] = list(self.region_dims)
        return d

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "AtlasConfig":
        raw = json.loads(Path(path).read_text())
        raw["region_dims"] = tuple(raw["region_dims"])
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in raw.items() if k in known})


PRESETS: dict[str, dict[str, Any]] = {
    # small enough for a CPU runner and for float16 browser inference
    "tiny": {},
    # a deliberately over-small variant used by CI smoke tests
    "smoke": {
        "d_field": 64,
        "d_shape": 8,
        "region_dims": (8, 16, 32, 64),
        "n_blocks": 2,
        "d_ff": 128,
        "vocab_size": 1024,
        "max_seq": 64,
        "window": 8,
    },
}


def build_config(preset: str = "tiny", **overrides: Any) -> AtlasConfig:
    if preset not in PRESETS:
        raise KeyError(f"unknown preset {preset!r}")
    kwargs = {**PRESETS[preset], **overrides}
    if "region_dims" in kwargs:
        kwargs["region_dims"] = tuple(kwargs["region_dims"])
    return AtlasConfig(**kwargs)
