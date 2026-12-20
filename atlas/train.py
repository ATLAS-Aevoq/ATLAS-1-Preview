"""Training driver for ATLAS-1.

Run with torchrun for data-parallel training across workers:

    torchrun --nproc_per_node=4 -m atlas.train --data data --out runs/main \
        --minutes 40 --plan pretrain:0.65,sft:0.25,finetune:0.10

The curriculum is a sequence of stages; each stage resumes from its own
checkpoint, so a long training run can be spread over many short CI jobs. After
every stage (and periodically inside a stage) the model is exported to
``--export-dir`` for the browser.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .config import build_config
from .data import load_split
from .export import export_model
from .model import AtlasModel, atlas_loss
from .tokenizer import AtlasTokenizer

STAGE_SPLIT = {"pretrain": "pretrain", "sft": "sft", "finetune": "sft"}
STAGE_LR = {"pretrain": 6e-4, "sft": 2e-4, "finetune": 6e-5}
# optional global multiplier for experiments (env ATLAS_LR_SCALE)
_LR_SCALE = float(os.environ.get("ATLAS_LR_SCALE", "1.0"))
STAGE_LR = {k: v * _LR_SCALE for k, v in STAGE_LR.items()}


def log(msg: str) -> None:
    print(msg, flush=True)


def restore_weights(model, sd, log) -> None:
    """Load whatever still matches, re-initialise the rest.

    The field's parameter set changes whenever the dynamics change, so an
    older checkpoint should act as a warm start with a few fresh tensors
    rather than aborting the run on a shape mismatch.
    """
    tgt = model.state_dict()
    keep, skipped = {}, []
    for k, v in sd.items():
        t = tgt.get(k)
        if t is not None and tuple(t.shape) == tuple(v.shape):
            keep[k] = v
        else:
            skipped.append(k)
    model.load_state_dict(keep, strict=False)
    fresh = [k for k in tgt if k not in keep]
    if skipped or fresh:
        changed = ", ".join(sorted(set(skipped + fresh))[:6])
        log(f"[train] restored {len(keep)} tensors, re-initialised {len(fresh)} "
            f"({changed})")


def is_main() -> bool:
    return (not dist.is_initialized()) or dist.get_rank() == 0


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32))


@torch.no_grad()
def evaluate(model: AtlasModel, x, w, *, batches: int, batch_size: int, seed: int = 0) -> tuple[float, float]:
    model.eval()
    rng = np.random.default_rng(seed)
    tot, n, correct, seen = 0.0, 0, 0, 0
    for _ in range(batches):
        idx = rng.integers(0, len(x), size=batch_size)
        tb = torch.from_numpy(np.asarray(x[idx])).long()
        wb = torch.from_numpy(np.asarray(w[idx])).long()
        out = model(tb[:, :-1], causal=True)
        ce = torch.nn.functional.cross_entropy(
            out["logits"].reshape(-1, model.cfg.vocab_size), tb[:, 1:].reshape(-1), reduction="none"
        ).view(tb.shape[0], -1)
        ww = wb[:, 1:].float()
        tot += float((ce * ww).sum() / ww.sum().clamp(min=1e-6))
        pred = out["logits"].argmax(-1)
        hit = (pred == tb[:, 1:]).float() * ww
        correct += float(hit.sum())
        seen += float(ww.sum())
        n += 1
    model.train()
    return tot / max(1, n), correct / max(seen, 1e-6)


def build_model(data_dir: Path, preset: str, seed: int) -> tuple[AtlasModel, AtlasTokenizer]:
    tok = AtlasTokenizer.load(data_dir / "tokenizer.json")
    cfg = build_config(preset)
    if tok.vocab_size != cfg.vocab_size:
        log(f"[train] adjusting vocab_size {cfg.vocab_size} -> {tok.vocab_size}")
        cfg.vocab_size = tok.vocab_size
    set_seed(seed)
    model = AtlasModel(cfg)
    return model, tok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs/main")
    ap.add_argument("--init-from", default=None,
                    help="checkpoint to warm-start the first stage from (cross-job training)")
    ap.add_argument("--preset", default="tiny")
    ap.add_argument("--plan", default="pretrain:0.65,sft:0.25,finetune:0.10")
    ap.add_argument("--minutes", type=float, default=40.0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--export-dir", default="")
    ap.add_argument("--export-every-minutes", type=float, default=10.0)
    ap.add_argument("--ckpt-every", type=int, default=200)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=10)
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    data_dir = Path(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if ddp:
        dist.init_process_group(backend="gloo")
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank, world = 0, 1

    model, tok = build_model(data_dir, args.preset, args.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=STAGE_LR["pretrain"],
                            betas=(0.9, 0.95), weight_decay=0.05)
    if ddp:
        model = torch.nn.parallel.DistributedDataParallel(model, find_unused_parameters=False)
    raw_model: AtlasModel = model.module if ddp else model

    stages = []
    for item in args.plan.split(","):
        name, share = item.split(":")
        stages.append((name.strip(), float(share)))
    total_share = sum(s for _, s in stages) or 1.0

    if is_main():
        log(f"[train] preset={args.preset} params={sum(p.numel() for p in raw_model.parameters())/1e6:.2f}M "
            f"world={world} budget={args.minutes}min stages={[(n, round(s/total_share,2)) for n,s in stages]}")

    export_dir = Path(args.export_dir) if args.export_dir else out / "export"
    log_path = out / f"log_rank{rank}.jsonl"
    t_start = time.time()

    if args.init_from:
        src = Path(args.init_from)
        if src.exists():
            ck = torch.load(src, map_location="cpu", weights_only=False)
            restore_weights(raw_model, ck["model"], log)
            log(f"[train] warm-started from {src.name} "
                f"(step {ck.get('step', '?')}, tokens {ck.get('tokens', '?')})")
        else:
            log(f"[train] init checkpoint {src} missing, starting from initialisation")

    for si, (stage, share) in enumerate(stages):
        stage_minutes = args.minutes * share / total_share
        ck_path = out / f"ckpt_{stage}.pt"
        start_step, tokens_seen, resumed = 0, 0, False
        if ck_path.exists():
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            restore_weights(raw_model, ck["model"], log)
            try:
                opt.load_state_dict(ck["opt"])
            except Exception:
                log("[train] optimizer state not restored (shape change)")
            start_step, tokens_seen, resumed = ck.get("step", 0), ck.get("tokens", 0), True
        elif si > 0:
            prev = out / f"ckpt_{stages[si - 1][0]}.pt"
            if prev.exists():
                ck = torch.load(prev, map_location="cpu", weights_only=False)
                restore_weights(raw_model, ck["model"], log)
                log(f"[train] stage {stage} warm-started from {prev.name}")

        split = STAGE_SPLIT[stage]
        x, w = load_split(data_dir, split, "train")
        vx, vw = load_split(data_dir, split, "val")
        rng = np.random.default_rng(args.seed * 1000 + rank + sum(map(ord, stage)))
        gen = torch.Generator().manual_seed(args.seed * 7919 + rank)

        for g in opt.param_groups:
            g["lr"] = STAGE_LR[stage]
        model.train()
        step = start_step
        t_stage = time.time()
        stage_tokens = tokens_seen
        budget = stage_minutes * 60
        last_ckpt = time.time()
        last_export = 0.0
        log_every = max(1, args.log_every)
        run_metrics = []
        # adaptive controller: the step size responds to the loss surface
        # instead of following a fixed schedule alone
        ema_loss: float | None = None
        best_ema = float("inf")
        stagnant = 0
        lr_mult = 1.0
        ema_gnorm: float | None = None
        while True:
            now = time.time()
            elapsed = now - t_stage
            if elapsed >= budget:
                break
            frac = min(1.0, elapsed / max(budget, 1e-6))
            # warmup + cosine decay over the stage budget
            warm = min(1.0, step / 60.0)
            lr = STAGE_LR[stage] * warm * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac))) * lr_mult
            for g in opt.param_groups:
                g["lr"] = lr

            idx = rng.integers(0, len(x), size=args.batch_size)
            tb = torch.from_numpy(np.asarray(x[idx])).long()
            wb = torch.from_numpy(np.asarray(w[idx])).long()
            train_model = model
            loss, stats = atlas_loss(train_model, tb, wb, gen, p_denoise=0.35 if stage != "finetune" else 0.5)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            # adaptive clipping: the ceiling follows the recent gradient scale
            max_norm = 1.0 if ema_gnorm is None else min(5.0, max(0.5, 1.5 * ema_gnorm))
            gnorm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm))
            ema_gnorm = gnorm if ema_gnorm is None else 0.9 * ema_gnorm + 0.1 * gnorm
            opt.step()
            step += 1

            # plateau detection drives the learning-rate multiplier
            lv = float(loss.detach())
            ema_loss = lv if ema_loss is None else 0.97 * ema_loss + 0.03 * lv
            if ema_loss < best_ema - 1e-4:
                best_ema, stagnant = ema_loss, 0
            else:
                stagnant += 1
                if stagnant >= 80:
                    lr_mult = max(0.3, lr_mult * 0.8)
                    stagnant = 0
            tokens_seen += tb.numel() * world

            if step % log_every == 0:
                rec = {"t": round(time.time() - t_start, 1), "stage": stage, "step": step,
                       "lr": round(lr, 6), "lrm": round(lr_mult, 3), "gn": round(ema_gnorm or 0, 3),
                       "tok": int(tokens_seen), **{k: round(v, 4) for k, v in stats.items()},
                       "tok_s": round(max(tokens_seen - stage_tokens, 0) / max(elapsed, 1e-6))}
                run_metrics.append(rec)
                if is_main():
                    log(json.dumps(rec))
                    with log_path.open("a") as f:
                        f.write(json.dumps(rec) + "\n")

            if time.time() - last_ckpt > args.ckpt_every:
                last_ckpt = time.time()
                if is_main():
                    torch.save({"model": raw_model.state_dict(), "opt": opt.state_dict(),
                                "step": step, "tokens": tokens_seen, "stage": stage}, ck_path)

            if is_main() and (time.time() - last_export) > args.export_every_minutes * 60 and step > 20:
                last_export = time.time()
                vl, vacc = evaluate(raw_model, vx, vw, batches=4, batch_size=args.batch_size)
                meta = {"stage": stage, "step": step, "tokens": int(tokens_seen),
                        "val_loss": round(vl, 4), "val_ppl": round(math.exp(min(vl, 20)), 2),
                        "val_acc": round(vacc, 4), "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "training": True}
                info = export_model(raw_model, tok, export_dir, meta)
                log(f"[train] exported checkpoint step={step} val_loss={vl:.4f} "
                    f"({info['params']/1e6:.2f}M params, {info['bytes']/1e6:.1f} MB)")

        vl, vacc = evaluate(raw_model, vx, vw, batches=8, batch_size=args.batch_size)
        if is_main():
            torch.save({"model": raw_model.state_dict(), "opt": opt.state_dict(),
                        "step": step, "tokens": tokens_seen, "stage": stage}, ck_path)
            meta = {"stage": stage, "step": step, "tokens": int(tokens_seen),
                    "val_loss": round(vl, 4), "val_ppl": round(math.exp(min(vl, 20)), 2),
                    "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "training": True, "stage_minutes": round(stage_minutes, 1)}
            info = export_model(raw_model, tok, export_dir, meta)
            summary = {"stage": stage, "step": step, "val_loss": round(vl, 4),
                       "val_acc": round(vacc, 4),
                       "minutes": round((time.time() - t_stage) / 60, 1),
                       "tokens": int(tokens_seen), "params": info["params"]}
            log(f"[train] stage done {json.dumps(summary)}")
            with (out / "stages.jsonl").open("a") as f:
                f.write(json.dumps(summary) + "\n")
        if ddp:
            dist.barrier()

    if ddp:
        dist.barrier()
        dist.destroy_process_group()
    if is_main():
        log(f"[train] finished in {(time.time()-t_start)/60:.1f} min")


if __name__ == "__main__":
    main()
