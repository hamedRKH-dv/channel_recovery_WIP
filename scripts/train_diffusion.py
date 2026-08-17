#!/usr/bin/env python
"""
Train the E4 DDPM channel inpainting prior.

    python scripts/train_diffusion.py --config configs/deep_interp_rx96a_diffusion_debug.yaml
    python scripts/train_diffusion.py --config configs/deep_interp_rx96a_diffusion.yaml \
        --set runtime.wandb=true runtime.wandb_project=chanrec

Checkpoints: best.pt / last.pt in runtime.out_dir. Eval uses RePaint-style sampling and the
same rf_nmse_missing / phase metrics as the feedforward path. Sampling is ~sample_steps
forwards per frame — slower than dilated/W-CBADL.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import torch
import yaml

from chanrec import (Config, DifferentiableDASBeamformer, build_dataloaders, evaluate,
                     format_comparison, infinite, nearest_neighbor_fill, zero_fill)
from chanrec.deep_interp import keep_idx_for_task, mask_from_keep_idx
from chanrec.diffusion import (NoiseSchedule, build_diffusion_model, diffusion_loss,
                               masked_sample)
from chanrec.utils import (MetricTracker, RunLogger, autocast_dtype, count_parameters,
                           format_scalars, human_time, resolve_device, set_seed)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--set", nargs="*", default=[], metavar="section.key=value")
    p.add_argument("--resume", default=None)
    return p.parse_args()


def _pin_task_mask(model, cfg: Config) -> torch.Tensor:
    if not cfg.data.task:
        raise ValueError("diffusion training needs data.task for the pinned eval layout")
    keep = keep_idx_for_task(cfg.data.task, cfg.mask.total_channels)
    layout = mask_from_keep_idx(keep, cfg.mask.total_channels)
    model.mask_layer.cfg.trainable = False
    model.mask_layer.freeze(layout)
    if cfg.data.mask_policy == "random":
        model.mask_layer.cfg.randomize = True
        print("mask_policy=random: fresh AFE-legal layout each train step; val stays pinned")
    print(f"mask pinned to task={cfg.data.task} "
          f"({int(layout.sum())}/{cfg.mask.total_channels} active)")
    return layout


def main() -> int:
    args = parse_args()
    cfg = Config.load(args.config).apply_overrides(args.set)
    cfg.validate()
    set_seed(cfg.runtime.seed, cfg.runtime.deterministic)
    device = resolve_device(cfg.runtime.device)
    print(cfg.summary(), "\n")

    beamformer = DifferentiableDASBeamformer(cfg.geometry, cfg.beamformer).to(device)
    model = build_diffusion_model(
        cfg.mask, cfg.net.width, cfg.net.dilations, cfg.net.pad_mode).to(device)
    layout = _pin_task_mask(model, cfg).to(device)
    schedule = NoiseSchedule(cfg.diffusion.timesteps, device=device)

    train_loader, val_loader = build_dataloaders(
        cfg.geometry, cfg.data, cfg.runtime.seed, beamformer, cfg.loss.beam_dynamic_range)
    train_iter = infinite(train_loader)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.optim.net_lr,
                            weight_decay=cfg.optim.weight_decay, betas=tuple(cfg.optim.betas))
    amp_dtype = autocast_dtype(cfg.runtime.precision)
    if amp_dtype is not None and device.type == "cpu":
        print(f"WARNING: precision={cfg.runtime.precision} on CPU; falling back to fp32")
        amp_dtype = None
    scaler = torch.amp.GradScaler(device.type, enabled=(cfg.runtime.precision == "fp16"))

    out_dir = Path(cfg.runtime.out_dir)
    wandb_cfg = None
    if cfg.runtime.wandb:
        wandb_cfg = {
            "project": cfg.runtime.wandb_project,
            "entity": cfg.runtime.wandb_entity,
            "name": cfg.runtime.wandb_run or out_dir.name,
        }
    logger = RunLogger(out_dir, cfg.runtime.tensorboard, wandb_cfg=wandb_cfg,
                       config=cfg.to_dict())
    logger.write_text("config.yaml", yaml.safe_dump(cfg.to_dict(), sort_keys=False))
    total, trainable = count_parameters(model)
    print(f"parameters: {total/1e6:.2f} M total, {trainable/1e6:.2f} M trainable")
    print(f"diffusion: T={cfg.diffusion.timesteps}, sample_steps={cfg.diffusion.sample_steps}")

    step = 0
    best = float("inf")
    if args.resume:
        blob = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(blob["model"])
        if "opt" in blob:
            opt.load_state_dict(blob["opt"])
        step = int(blob.get("step", 0))
        best = float(blob.get("best", best))
        print(f"resumed step={step} best={best:.4f} from {args.resume}")

    meters = MetricTracker()
    t0 = time.time()
    model.train()
    try:
        while step < cfg.optim.max_steps:
            opt.zero_grad(set_to_none=True)
            loss_acc = 0.0
            for _ in range(cfg.optim.accum_steps):
                batch = next(train_iter)
                iq = batch["iq"].to(device, non_blocking=True)
                if model.mask_layer.cfg.randomize and model.training:
                    sparse, mask = model.mask_layer(iq)
                    _ = sparse
                else:
                    mask = layout
                with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    loss = diffusion_loss(model, iq, mask, schedule,
                                          cfg.diffusion.loss_on_missing)
                scaler.scale(loss / cfg.optim.accum_steps).backward()
                loss_acc += float(loss.detach())
            if cfg.optim.grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip)
            scaler.step(opt)
            scaler.update()
            step += 1
            meters.update({"loss": loss_acc / cfg.optim.accum_steps})

            if step % cfg.runtime.log_every == 0 or step == 1:
                avg = meters.averages()
                meters.reset()
                elapsed = human_time(time.time() - t0)
                print(f"step {step}/{cfg.optim.max_steps}  {format_scalars(avg)}  [{elapsed}]")
                logger.log(step, "train", avg)

            if step % cfg.runtime.val_every == 0 or step == cfg.optim.max_steps:
                metrics = _validate(model, val_loader, layout, schedule, cfg, device, beamformer)
                print(f"val   {format_scalars(metrics)}")
                logger.log(step, "val", metrics)
                is_best = metrics["rf_nmse_missing"] < best
                if is_best:
                    best = metrics["rf_nmse_missing"]
                _save(out_dir / "last.pt", model, opt, step, best, cfg)
                if is_best:
                    _save(out_dir / "best.pt", model, opt, step, best, cfg)
                    print(f"  -> best rf_nmse_missing={best:.4f}")
                model.train()
    finally:
        logger.close()
    print(f"\nartifacts written to {out_dir}")
    return 0


@torch.no_grad()
def _validate(model, val_loader, layout, schedule, cfg, device, beamformer) -> dict:
    model.eval()
    preds, gts = [], []
    n_frames = 0
    max_frames = cfg.data.max_val_frames or 32
    for batch in val_loader:
        iq = batch["iq"].to(device)
        sparse = iq * layout.view(1, 1, 1, -1)
        pred = masked_sample(model, sparse, layout, schedule,
                             steps=cfg.diffusion.sample_steps)
        preds.append(pred)
        gts.append(iq)
        n_frames += iq.shape[0]
        if n_frames >= max_frames:
            break
    pred = torch.cat(preds)[:max_frames]
    gt = torch.cat(gts)[:max_frames]
    metrics = evaluate(pred, gt, layout, beamformer, cfg.loss.beam_dynamic_range)
    # Classical rows for the same frames (cheap).
    sparse = gt * layout.view(1, 1, 1, -1)
    nn = evaluate(nearest_neighbor_fill(sparse, layout), gt, layout, beamformer,
                  cfg.loss.beam_dynamic_range)
    zf = evaluate(zero_fill(sparse, layout), gt, layout, beamformer,
                  cfg.loss.beam_dynamic_range)
    table = format_comparison({
        "no_recovery": zf,
        "nearest_neighbor": nn,
        "learned_mask": metrics,
    })
    print(table)
    return metrics


def _save(path: Path, model, opt, step: int, best: float, cfg: Config) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "step": step,
        "best": best,
        "config": cfg.to_dict(),
        "kind": "diffusion",
    }, path)


if __name__ == "__main__":
    sys.exit(main())
