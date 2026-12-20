"""ATLAS-1: a Particle Field Language Model.

Every subword token becomes a particle with position, direction, size, shape,
subspace gate and soft region membership. A block of the network relaxes the
field for a few steps, then reads the result out as a distribution over the
next particle (token).

The forward pass is written so that it can be reproduced exactly by a small
JavaScript engine (see ``docs/atlas-engine.js``); every operation is a
matmul / elementwise / softmax / layernorm with a fixed order.

Tensor conventions
------------------
x : [B, L, d]      position in latent space
u : [B, L, d]      direction, unit norm
a : [B, L, S]      shape code
s : [B, L]         log size (log-mass); sigma(s) is the mention probability
g : [B, L, d]      subspace gate in (0, 1)
alpha : [B, L, R]  soft region membership
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import AtlasConfig

NEG = -1e9


def gelu(x: torch.Tensor) -> torch.Tensor:
    """Exact-tanh GELU; mirrored bit-for-bit in the browser engine."""
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


def layer_norm(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, keepdim=True, unbiased=False)
    return (x - mu) / torch.sqrt(var + eps) * w + b


@dataclass
class FieldState:
    x: torch.Tensor
    u: torch.Tensor
    a: torch.Tensor
    s: torch.Tensor
    g: torch.Tensor

    def detach(self) -> "FieldState":
        return FieldState(self.x.detach(), self.u.detach(), self.a.detach(),
                          self.s.detach(), self.g.detach())


class FieldBlock(nn.Module):
    def __init__(self, cfg: AtlasConfig):
        super().__init__()
        d, S, R = cfg.d_field, cfg.d_shape, cfg.n_regions
        self.cfg = cfg
        self.ln_pre = nn.Parameter(torch.ones(d))
        self.ln_pre_b = nn.Parameter(torch.zeros(d))
        self.ln_post = nn.Parameter(torch.ones(d))
        self.ln_post_b = nn.Parameter(torch.zeros(d))

        # interaction projections: [z, u, a, sigma(s)] -> q, k, v
        self.w_qkv = nn.Parameter(torch.empty(2 * d + S + 1, 3 * d))
        # pooled field features [v, dx, du, a, ds, gx, gu, p, sp] -> (dx,du,ds,da)
        self.w_delta = nn.Parameter(torch.empty(5 * d + S + 3, 2 * d + 1 + S))
        # per-head coupling strengths
        self.beta_u = nn.Parameter(torch.zeros(cfg.n_heads))
        self.beta_s = nn.Parameter(torch.zeros(cfg.n_heads))
        self.beta_a = nn.Parameter(torch.zeros(cfg.n_heads))
        self.pos_bias = nn.Parameter(torch.zeros(cfg.n_heads, cfg.window + 1))

        # region subspaces with different intrinsic dimensionality
        self.region_in = nn.ParameterList([nn.Parameter(torch.empty(d, r)) for r in cfg.region_dims])
        self.region_out = nn.ParameterList([nn.Parameter(torch.empty(r, d)) for r in cfg.region_dims])
        self.w_region = nn.Parameter(torch.empty(d, R))

        # per-particle relaxation rates, computed from the particle's own state
        # so that settled particles stop moving and active ones keep evolving
        self.w_eta = nn.Parameter(torch.zeros(d + 1 + S, 4))
        self.b_eta = nn.Parameter(torch.zeros(4))

        self.w1 = nn.Parameter(torch.empty(d, cfg.d_ff))
        self.w2 = nn.Parameter(torch.empty(cfg.d_ff, d))
        self._init()

    def _init(self) -> None:
        d, cfg = self.cfg.d_field, self.cfg
        for p in [self.w_qkv, self.w_delta, self.w_region, self.w1, self.w2]:
            nn.init.normal_(p, std=0.02)
        for p in self.region_in:
            nn.init.normal_(p, std=0.02)
        for p in self.region_out:
            nn.init.normal_(p, std=0.02 / math.sqrt(d))
        nn.init.normal_(self.beta_u, std=0.1)
        nn.init.normal_(self.beta_s, std=0.1)
        nn.init.normal_(self.beta_a, std=0.1)
        nn.init.normal_(self.pos_bias, std=0.02)

    # -- interactions -----------------------------------------------------
    def _window_mask(self, L: int, causal: bool, device) -> torch.Tensor:
        idx = torch.arange(L, device=device)
        dist = idx[:, None] - idx[None, :]
        if causal:
            ok = (dist >= 0) & (dist <= self.cfg.window)
        else:
            ok = dist.abs() <= self.cfg.window
        return ok  # [L, L] bool

    def forward_step(self, state: FieldState, causal: bool) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        d, S, H, hd = cfg.d_field, cfg.d_shape, cfg.n_heads, cfg.head_dim
        B, L, _ = state.x.shape
        z = layer_norm(state.x, self.ln_pre, self.ln_pre_b) * state.g
        sp = torch.sigmoid(state.s)
        c = torch.cat([z, state.u, state.a, sp.unsqueeze(-1)], dim=-1)
        qkv = c @ self.w_qkv
        q, k, v = qkv.split(d, dim=-1)
        shape = (B, L, H, hd)
        q = q.view(shape).permute(0, 2, 1, 3)
        k = k.view(shape).permute(0, 2, 1, 3)
        v = v.view(shape).permute(0, 2, 1, 3)

        scores = q @ k.transpose(-1, -2) / math.sqrt(hd)                      # [B,H,L,L]
        uu = (state.u.view(shape).permute(0, 2, 1, 3) @
              state.u.view(shape).permute(0, 2, 1, 3).transpose(-1, -2))
        aa = (state.a @ state.a.transpose(-1, -2)) / math.sqrt(S)             # [B,L,L]
        scores = scores + self.beta_u[None, :, None, None] * uu
        scores = scores + self.beta_s[None, :, None, None] * (sp[:, :, None] * sp[:, None, :])[:, None]
        scores = scores + self.beta_a[None, :, None, None] * aa[:, None]

        idx = torch.arange(L, device=state.x.device)
        dist = (idx[:, None] - idx[None, :])
        if not causal:
            dist = dist.abs()
        clamp = dist.clamp(min=0, max=cfg.window)
        bias = self.pos_bias.t()[clamp].permute(2, 0, 1)                       # [H,L,L]
        scores = scores + bias[None]

        mask = self._window_mask(L, causal, state.x.device)
        scores = scores.masked_fill(~mask[None, None], NEG)
        w = torch.softmax(scores, dim=-1)                                       # [B,H,L,L]

        pooled_v = (w @ v).permute(0, 2, 1, 3).reshape(B, L, d)

        zz = z.view(shape).permute(0, 2, 1, 3)
        uu_h = state.u.view(shape).permute(0, 2, 1, 3)
        disp_x = (w @ zz - zz).permute(0, 2, 1, 3).reshape(B, L, d)
        disp_u = (w @ uu_h - uu_h).permute(0, 2, 1, 3).reshape(B, L, d)

        w_mean = w.mean(dim=1)                                                  # [B,L,L]
        dsz = (w_mean @ state.s.unsqueeze(-1)).squeeze(-1) - state.s
        dshape = w_mean @ state.a - state.a

        # causal / global mean field: mass-weighted centroid of the field
        if causal:
            # prefix (causal) mass-weighted centroid -- computable in one pass
            cm = torch.cumsum(sp, dim=1) + 1e-6                       # [B,L]
            gx = torch.cumsum(sp.unsqueeze(-1) * z, dim=1) / cm.unsqueeze(-1)
            gu = torch.cumsum(sp.unsqueeze(-1) * state.u, dim=1) / cm.unsqueeze(-1)
            n = torch.arange(1, L + 1, device=z.device, dtype=z.dtype)[None, :]
            pg = (cm / n).unsqueeze(-1)
        else:
            # bidirectional: the mean field is the whole sequence
            tot = sp.sum(1, keepdim=True) + 1e-6                      # [B,1]
            gx = ((sp.unsqueeze(-1) * z).sum(1, keepdim=True) / tot.unsqueeze(-1)).expand(-1, L, -1)
            gu = ((sp.unsqueeze(-1) * state.u).sum(1, keepdim=True) / tot.unsqueeze(-1)).expand(-1, L, -1)
            pg = (tot / L).unsqueeze(-1).expand(-1, L, -1)

        feat = torch.cat([pooled_v, disp_x, disp_u, dshape, dsz.unsqueeze(-1),
                          gx, gu, pg, sp.unsqueeze(-1)], dim=-1)
        delta = feat @ self.w_delta
        dx, du = delta[..., :d], delta[..., d:2 * d]
        ds = delta[..., 2 * d]
        da = delta[..., 2 * d + 1:]
        return {"dx": dx, "du": du, "ds": ds, "da": da, "alpha_feat": z}

    def region_mix(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        z = layer_norm(x, self.ln_pre, self.ln_pre_b)
        alpha = torch.softmax(z @ self.w_region, dim=-1)                         # [B,L,R]
        out = 0.0
        for r, (pin, pout) in enumerate(zip(self.region_in, self.region_out)):
            h = gelu(z @ pin) @ pout
            out = out + alpha[..., r:r + 1] * h
        return out, alpha

    def forward(self, state: FieldState, causal: bool = True) -> tuple[FieldState, torch.Tensor]:
        cfg = self.cfg
        rmix, alpha = self.region_mix(state.x)
        x = state.x + rmix
        for _ in range(cfg.n_steps):
            st = FieldState(x, state.u, state.a, state.s, state.g)
            # adaptive step sizes: a function of each particle's own position,
            # mass and shape, recomputed each step so the relaxation rate is
            # dynamic rather than a global constant
            zc = layer_norm(x, self.ln_pre, self.ln_pre_b) * state.g
            sp0 = torch.sigmoid(state.s)
            etas = torch.sigmoid(
                torch.cat([zc, sp0.unsqueeze(-1), state.a], dim=-1) @ self.w_eta + self.b_eta
            )                                                            # [B,L,4]
            d = self.forward_step(st, causal)
            x = x + etas[..., 0:1] * torch.tanh(d["dx"])
            u_new = state.u + etas[..., 1:2] * torch.tanh(d["du"])
            state.u = u_new / (u_new.norm(dim=-1, keepdim=True) + 1e-6)
            state.s = torch.clamp(state.s + etas[..., 2] * torch.tanh(d["ds"]), -8.0, 8.0)
            state.a = state.a + etas[..., 3:4] * torch.tanh(d["da"])
        y = layer_norm(x, self.ln_post, self.ln_post_b)
        x = x + gelu(y @ self.w1) @ self.w2
        return FieldState(x, state.u, state.a, state.s, state.g), alpha


class AtlasModel(nn.Module):
    def __init__(self, cfg: AtlasConfig):
        super().__init__()
        self.cfg = cfg
        d, S = cfg.d_field, cfg.d_shape
        self.emb = nn.Parameter(torch.empty(cfg.vocab_size, d))
        self.pos = nn.Parameter(torch.empty(cfg.max_seq, d))
        self.w_u = nn.Parameter(torch.empty(d, d))
        self.b_u = nn.Parameter(torch.zeros(d))
        self.w_s = nn.Parameter(torch.empty(d, 1))
        self.b_s = nn.Parameter(torch.zeros(1))
        self.w_a = nn.Parameter(torch.empty(d, S))
        self.b_a = nn.Parameter(torch.zeros(S))
        self.w_g = nn.Parameter(torch.empty(d, d))
        self.b_g = nn.Parameter(torch.full((d,), -1.0))
        self.ln_out = nn.Parameter(torch.ones(d))
        self.ln_out_b = nn.Parameter(torch.zeros(d))
        self.v_topic = nn.Parameter(torch.zeros(cfg.vocab_size))
        # pair relation: logits gain a low-rank bilinear term over
        # (read-out particle, embedding of the previous particle)
        r = cfg.pair_rank
        self.pair_a = nn.Parameter(torch.empty(d, r))
        self.pair_b = nn.Parameter(torch.empty(d, r))
        self.pair_c = nn.Parameter(torch.empty(r, cfg.vocab_size))
        self.blocks = nn.ModuleList([FieldBlock(cfg) for _ in range(cfg.n_blocks)])
        self._init()

    def _init(self) -> None:
        d = self.cfg.d_field
        nn.init.normal_(self.emb, std=0.02)
        nn.init.normal_(self.pos, std=0.01)
        nn.init.normal_(self.w_u, std=0.02)
        nn.init.normal_(self.w_s, std=0.02)
        nn.init.normal_(self.w_a, std=0.02)
        nn.init.normal_(self.w_g, std=0.02)
        r = self.cfg.pair_rank
        nn.init.normal_(self.pair_a, std=0.02)
        nn.init.normal_(self.pair_b, std=0.02)
        nn.init.normal_(self.pair_c, std=0.02 / math.sqrt(r))

    # -- initial particle cloud ------------------------------------------
    def ignite(self, tokens: torch.Tensor) -> FieldState:
        B, L = tokens.shape
        e = self.emb[tokens]                                    # [B,L,d]
        x = e + self.pos[:L][None]
        u = e @ self.w_u + self.b_u
        u = u / (u.norm(dim=-1, keepdim=True) + 1e-6)
        s = (e * self.w_s.squeeze(-1)).sum(-1) + self.b_s
        a = e @ self.w_a + self.b_a
        g = torch.sigmoid(e @ self.w_g + self.b_g)
        return FieldState(x, u, a, s, g)

    # -- full forward -----------------------------------------------------
    def forward(self, tokens: torch.Tensor, causal: bool = True) -> dict[str, Any]:
        B, L = tokens.shape
        assert L <= self.cfg.max_seq, f"sequence {L} exceeds max_seq {self.cfg.max_seq}"
        state = self.ignite(tokens)
        alphas = []
        for blk in self.blocks:
            state, alpha = blk.forward(state, causal=causal)
            alphas.append(alpha)
        y = layer_norm(state.x, self.ln_out, self.ln_out_b)
        sp = torch.sigmoid(state.s)
        logits = (y @ self.emb.t()) / math.sqrt(self.cfg.d_field) + sp.unsqueeze(-1) * self.v_topic
        # multi-token relation: how this particle pairs with the one before it
        prev = torch.zeros_like(tokens)
        prev[:, 1:] = tokens[:, :-1]
        h_now = y @ self.pair_a
        h_prev = self.emb[prev] @ self.pair_b
        logits = logits + (h_now * h_prev) @ self.pair_c
        return {
            "logits": logits,
            "size_logit": state.s,
            "alpha": torch.stack(alphas, dim=0),          # [B_blocks,B,L,R]
            "gate": state.g,
            "state": state,
        }


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------

def _mention_targets(tokens: torch.Tensor, horizon: int) -> torch.Tensor:
    """1.0 if the same token id appears again within `horizon` positions."""
    B, L = tokens.shape
    tgt = torch.zeros(B, L, device=tokens.device)
    for h in range(1, horizon + 1):
        if h >= L:
            break
        same = (tokens[:, :-h] == tokens[:, h:]).float()
        tgt[:, :-h] = torch.maximum(tgt[:, :-h], same)
    return tgt


def corrupt(tokens: torch.Tensor, p: float, generator: torch.Generator, vocab: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Replace random spans with plausible wrong tokens; return input and mask."""
    B, L = tokens.shape
    mask = (torch.rand(B, L, generator=generator) < p).float()
    # dilate the mask a little so corruptions form short spans, like real edits
    mask = torch.maximum(mask, torch.roll(mask, 1, dims=1) * (torch.rand(B, L, generator=generator) < 0.5).float())
    rand_ids = torch.randint(0, vocab, (B, L), generator=generator)
    # half the corruptions copy another token from the same sequence (plausible)
    pick = torch.randint(0, L, (B, L), generator=generator)
    borrowed = torch.gather(tokens, 1, pick)
    use_borrowed = (torch.rand(B, L, generator=generator) < 0.5)
    repl = torch.where(use_borrowed, borrowed, rand_ids)
    out = torch.where(mask.bool(), repl, tokens)
    return out, mask


def atlas_loss(
    model: AtlasModel,
    tokens: torch.Tensor,
    weights: torch.Tensor,
    generator: torch.Generator,
    p_denoise: float = 0.35,
) -> tuple[torch.Tensor, dict[str, float]]:
    """One training objective: LM / denoising / size / direction / regularisers."""
    # under DDP the call must go through the wrapper for gradient sync, but the
    # config lives on the wrapped module
    cfg = model.module.cfg if hasattr(model, "module") else model.cfg
    B, L1 = tokens.shape
    tokens = tokens[:, : cfg.max_seq + 1]
    weights = weights[:, : cfg.max_seq + 1].float()
    inp, tgt, w = tokens[:, :-1], tokens[:, 1:], weights[:, 1:]

    do_denoise = bool(torch.rand(1, generator=generator).item() < p_denoise)
    if do_denoise:
        inp2, cmask = corrupt(inp, cfg.rev_p, generator, cfg.vocab_size)
        out = model(inp2, causal=False)
        logits = out["logits"]
        lw = 0.1 + 0.9 * cmask      # learn to keep as well as to repair
        lw = lw * w
        ce = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), tgt.reshape(-1),
                             reduction="none").view(B, -1)
        denom = lw.sum().clamp(min=1e-6)
        lm_loss = (ce * lw).sum() / denom
        size_w = w
    else:
        out = model(inp, causal=True)
        logits = out["logits"]
        ce = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), tgt.reshape(-1),
                             reduction="none").view(B, -1)
        denom = w.sum().clamp(min=1e-6)
        lm_loss = (ce * w).sum() / denom
        size_w = w

    # size: sigma(s) should predict future mention of the same token
    mt = _mention_targets(tgt, cfg.size_horizon)
    bce = F.binary_cross_entropy_with_logits(out["size_logit"], mt, reduction="none")
    size_loss = (bce * size_w).sum() / size_w.sum().clamp(min=1e-6)

    # direction: adjacent particles should point alike, unrelated ones should not
    u = out["state"].u
    tau = cfg.dir_temperature
    pos = (u[:, :-1] * u[:, 1:]).sum(-1) / tau                        # [B,L-1]
    negs = []
    for _ in range(4):
        shift = int(torch.randint(2, u.shape[1], (1,), generator=generator).item())
        neg_u = torch.roll(u, shifts=shift, dims=1)
        negs.append((u[:, :-1] * neg_u[:, :-1]).sum(-1, keepdim=True) / tau)
    all_scores = torch.cat([pos.unsqueeze(-1)] + negs, dim=-1)        # [B,L-1,1+K]
    dir_loss = -(pos - torch.logsumexp(all_scores, -1)).mean()

    # regularisers on the field geometry
    alpha = out["alpha"]                                              # [nblk,B,L,R]
    mean_alpha = alpha.mean(dim=(1, 2))
    region_balance = ((mean_alpha - 1.0 / cfg.n_regions) ** 2).sum()
    # every region should settle on a different effective dimensionality:
    # the mass-weighted mean gate of particles in region r should approach d_r/d
    gate = out["gate"]
    target_gate = torch.tensor([r / cfg.d_field for r in cfg.region_dims], device=gate.device)
    gm = gate.mean(-1)                                                # [B,L] effective dim fraction
    a_mean = alpha.mean(0)                                            # [B,L,R]
    wr = (a_mean * gm.unsqueeze(-1)).sum((0, 1)) / (a_mean.sum((0, 1)) + 1e-6)
    dim_budget = ((wr - target_gate) ** 2).mean()

    total = (cfg.w_lm * lm_loss + cfg.w_size * size_loss + cfg.w_dir * dir_loss
             + cfg.w_region_balance * region_balance + cfg.w_dim_budget * dim_budget)
    stats = {
        "loss": float(total.detach()),
        "lm": float(lm_loss.detach()),
        "denoise": float(do_denoise),
        "size": float(size_loss.detach()),
        "dir": float(dir_loss.detach()),
        "region": float(region_balance.detach()),
        "dim": float(dim_budget.detach()),
    }
    return total, stats


# ---------------------------------------------------------------------------
# Generation utilities (used for evaluation and CLI sampling)
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate(
    model: AtlasModel,
    prompt: torch.Tensor,
    max_new: int = 64,
    temperature: float = 0.8,
    top_k: int = 40,
    eos_id: int | None = None,
    refine_passes: int = 1,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Draft autoregressively, then let the field repair its own output."""
    model.eval()
    seq = prompt.clone()
    cfg = model.cfg
    for _ in range(max_new):
        ctx = seq[:, -cfg.max_seq:]
        out = model(ctx, causal=True)
        logits = out["logits"][:, -1] / max(temperature, 1e-5)
        if top_k > 0:
            kth = torch.topk(logits, min(top_k, logits.shape[-1]), dim=-1).values[..., -1:]
            logits = torch.where(logits < kth, torch.full_like(logits, NEG), logits)
        probs = torch.softmax(logits, -1)
        nxt = torch.multinomial(probs, 1, generator=generator)
        seq = torch.cat([seq, nxt], dim=1)
        if eos_id is not None and int(nxt.item()) == eos_id:
            break
    if refine_passes:
        seq = refine(model, seq, prompt.shape[1], passes=refine_passes, generator=generator)
    return seq


@torch.no_grad()
def refine(
    model: AtlasModel,
    seq: torch.Tensor,
    prompt_len: int,
    passes: int = 1,
    threshold: float = 0.35,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Bidirectional self-correction: the field re-reads the whole reply."""
    model.eval()
    for _ in range(passes):
        ctx = seq[:, -model.cfg.max_seq:]
        out = model(ctx, causal=False)
        probs = torch.softmax(out["logits"], dim=-1)
        pred = probs.argmax(-1)
        conf = probs.max(-1).values
        repl = (conf > threshold) & (pred != ctx)
        # never rewrite the prompt
        keep_mask = torch.ones_like(repl)
        keep_mask[:, : min(prompt_len, ctx.shape[1])] = False
        repl = repl & keep_mask
        if not repl.any():
            break
        ctx = torch.where(repl, pred, ctx)
        seq = torch.cat([seq[:, :-ctx.shape[1]], ctx], dim=1)
    return seq
