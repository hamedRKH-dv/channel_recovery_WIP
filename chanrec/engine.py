"""Training engine: schedules, AMP, checkpointing, validation, layout convergence."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
import yaml

from .baselines import compare_baselines, format_comparison
from .beamformer import DifferentiableDASBeamformer
from .config import Config
from .losses import ChannelRecoveryLoss, masked_nmse
from .mask import export_hardware_layout, mask_report
from .metrics import evaluate
from .model import ReceiverChannelRecoveryNet
from .utils import (MetricTracker, ModelEMA, RunLogger, autocast_dtype, count_parameters,
                    format_scalars, human_time, resolve_device)


def build_optimizer(model: ReceiverChannelRecoveryNet, cfg: Config) -> torch.optim.Optimizer:
    """
    Two parameter groups. The mask needs a much larger step and no weight decay: decay would
    pull every logit toward zero, where top-k ties are decided by noise, and a shared learning
    rate leaves the layout either frozen or thrashing.
    """
    o = cfg.optim
    mask_params = [model.mask_layer.mask_weights]
    mask_ids = {id(p) for p in mask_params}
    net_params = [p for p in model.parameters() if id(p) not in mask_ids]
    return torch.optim.AdamW(
        [
            {"params": net_params, "lr": o.net_lr, "weight_decay": o.weight_decay,
             "name": "net"},
            {"params": mask_params, "lr": o.mask_lr, "weight_decay": 0.0, "name": "mask"},
        ],
        betas=tuple(o.betas),
    )


def build_scheduler(opt: torch.optim.Optimizer, cfg: Config) -> torch.optim.lr_scheduler.LambdaLR:
    """
    Network: linear warmup then cosine to `min_lr_frac`.
    Mask: zero until `mask_warmup_steps`, then cosine to exactly zero at `mask_freeze_frac`
    of training, so the layout is guaranteed to have stopped moving well before the network
    finishes fitting to it.
    """
    o = cfg.optim
    total = max(o.max_steps, 1)
    freeze_at = max(int(total * o.mask_freeze_frac), o.mask_warmup_steps + 1)

    def net_lambda(step: int) -> float:
        if step < o.warmup_steps:
            return (step + 1) / max(o.warmup_steps, 1)
        p = (step - o.warmup_steps) / max(total - o.warmup_steps, 1)
        return o.min_lr_frac + (1 - o.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))

    def mask_lambda(step: int) -> float:
        if step < o.mask_warmup_steps or step >= freeze_at:
            return 0.0
        p = (step - o.mask_warmup_steps) / max(freeze_at - o.mask_warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(opt, [net_lambda, mask_lambda])


class Trainer:
    def __init__(self, cfg: Config, model: ReceiverChannelRecoveryNet,
                 criterion: ChannelRecoveryLoss, train_iter, val_loader,
                 beamformer: Optional[DifferentiableDASBeamformer] = None):
        self.cfg = cfg
        self.device = resolve_device(cfg.runtime.device)
        self.model = model.to(self.device)
        self.criterion = criterion.to(self.device)
        self.beamformer = beamformer.to(self.device) if beamformer is not None else None
        self.train_iter = train_iter
        self.val_loader = val_loader

        self.opt = build_optimizer(self.model, cfg)
        self.sched = build_scheduler(self.opt, cfg)
        self.amp_dtype = autocast_dtype(cfg.runtime.precision)
        if self.amp_dtype is not None and self.device.type == "cpu":
            # Reduced precision is a CUDA optimisation. On CPU without AMX it runs the
            # convolutions and grid_sample through slow fallback kernels and can be an order
            # of magnitude *slower* than fp32, which looks like a hang rather than an error.
            print(f"WARNING: precision={cfg.runtime.precision} on CPU is typically much "
                  f"slower than fp32; falling back to fp32")
            self.amp_dtype = None
        self.scaler = torch.amp.GradScaler(
            self.device.type, enabled=(cfg.runtime.precision == "fp16"))
        self.ema = ModelEMA(self.model, cfg.optim.ema_decay) if cfg.optim.ema_decay > 0 else None

        self.out_dir = Path(cfg.runtime.out_dir)
        wandb_cfg = None
        if cfg.runtime.wandb:
            wandb_cfg = {
                "project": cfg.runtime.wandb_project,
                "entity": cfg.runtime.wandb_entity,
                "name": cfg.runtime.wandb_run or Path(cfg.runtime.out_dir).name,
            }
        self.logger = RunLogger(
            self.out_dir, cfg.runtime.tensorboard,
            wandb_cfg=wandb_cfg, config=cfg.to_dict())
        self.freeze_at = max(int(cfg.optim.max_steps * cfg.optim.mask_freeze_frac),
                             cfg.optim.mask_warmup_steps + 1)

        self.step = 0
        self.skipped = 0
        self.best = math.inf if cfg.runtime.best_mode == "min" else -math.inf
        self.prev_mask = self.model.mask_layer.hard_mask()
        # Warmup starts with a frozen layout. If train.py already pinned a published
        # keep_idx (mask.trainable=False), hard_mask() returns that pin — re-freeze is a no-op.
        if not self.model.mask_layer.is_frozen:
            self.model.mask_layer.freeze(self.prev_mask)
        self._compile_if_requested()

    # ------------------------------------------------------------------ setup helpers
    def _compile_if_requested(self) -> None:
        if not self.cfg.runtime.compile:
            return
        try:
            self.model = torch.compile(self.model)
            print("torch.compile enabled")
        except Exception as exc:                          # noqa: BLE001
            print(f"torch.compile unavailable ({exc}); continuing eagerly")

    @property
    def core(self) -> ReceiverChannelRecoveryNet:
        """The underlying module, looking through torch.compile's wrapper."""
        return getattr(self.model, "_orig_mod", self.model)

    def _to_device(self, batch: dict) -> dict:
        return {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}

    # ------------------------------------------------------------------ training
    def _forward_loss(self, batch: dict, use_beam: bool):
        gt = batch["iq"]
        pred, mask, _ = self.model(gt)
        hidden = self.core.mask_layer.last_hidden
        loss, terms = self.criterion(
            pred, gt, mask,
            target_beam_img=batch.get("beam_img"),
            target_beam_ref=batch.get("beam_ref"),
            use_beam=use_beam,
            hidden_mask=hidden)
        w_cycle = self.cfg.loss.w_cycle
        if w_cycle > 0:
            cyc = self._cycle_term(pred, gt)
            terms["cycle"] = float(cyc.detach())
            loss = loss + w_cycle * cyc
        w_ei = self.cfg.loss.w_ei
        if w_ei > 0 and self._densify():
            L_ei = self._ei_term(pred)
            terms["ei"] = float(L_ei.detach())
            loss = loss + w_ei * L_ei
        terms["total"] = float(loss.detach())
        return loss, terms

    def _even_mask(self, pred: torch.Tensor) -> torch.Tensor:
        even = self.core.mask_layer.frozen_mask
        if even.numel() == 0:
            even = self.core.mask_layer.hard_mask()
        return even.to(pred.dtype)

    def _cycle_term(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        even = self._even_mask(pred)
        odd = 1.0 - even
        cycle_out = self.core.reconstruct(pred * odd.view(1, 1, 1, -1), odd)
        return masked_nmse(cycle_out, gt, even.view(1, 1, 1, -1))

    def _ei_term(self, pred: torch.Tensor) -> torch.Tensor:
        """f(A T₁ x̂) ≈ T₁ x̂. T₁ = left-shift by 1 so invented odds land on even slots.

        Shift-2 commutes with even-subsample and is already satisfied by linear fill;
        that was the bug in the first d3pp1 draft. Sechaud/Chen EI needs a transform
        that does *not* commute with A.
        """
        even = self._even_mask(pred)
        shifted = F.pad(pred[..., 1:], (0, 1, 0, 0), mode="replicate")
        pred2 = self.core.reconstruct(shifted * even.view(1, 1, 1, -1), even)
        return masked_nmse(pred2[..., 1:-1], shifted[..., 1:-1])

    def _densify(self) -> bool:
        return self.cfg.data.task == "rx128_to_256" or self.cfg.loss.w_hidden > 0

    def train_step(self) -> dict:
        cfg = self.cfg
        core = self.core

        # Derived from the current step rather than edge-triggered on it, so that resuming
        # into the middle of the layout phase restores the right state instead of leaving the
        # mask frozen for the rest of the run. When mask.trainable is False (fixed published
        # keep pattern), never unfreeze.
        learn_mask = core.mask_layer.cfg.trainable
        learning_layout = (
            learn_mask
            and cfg.optim.mask_warmup_steps <= self.step < self.freeze_at
        )
        if learning_layout and core.mask_layer.is_frozen:
            core.mask_layer.unfreeze()
            print(f"[step {self.step}] mask unfrozen -- joint layout optimisation begins")
        elif not learning_layout and not core.mask_layer.is_frozen:
            core.mask_layer.freeze()
            if learn_mask:
                print(f"[step {self.step}] mask LR reached 0; layout frozen for the remainder")
            else:
                print(f"[step {self.step}] mask.trainable=false; layout stays pinned")

        use_beam = (cfg.loss.beam_every <= 1) or (self.step % cfg.loss.beam_every == 0)
        self.opt.zero_grad(set_to_none=True)
        acc = cfg.optim.accum_steps
        terms: dict[str, float] = {}

        for _ in range(acc):
            batch = self._to_device(next(self.train_iter))
            with torch.autocast(self.device.type, dtype=self.amp_dtype,
                                enabled=self.amp_dtype is not None):
                loss, t = self._forward_loss(batch, use_beam)
            self.scaler.scale(loss / acc).backward()
            terms = {k: terms.get(k, 0.0) + v / acc for k, v in t.items()}

        self.scaler.unscale_(self.opt)
        gnorm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.optim.grad_clip)
        # A single non-finite step corrupts every weight and every later loss reads NaN, so
        # the run looks broken from an event thousands of steps earlier. Drop the step and
        # count it instead; a rising count means a loss term needs its floors revisited.
        finite = bool(torch.isfinite(gnorm))
        if finite:
            self.scaler.step(self.opt)
        else:
            self.skipped += 1
        self.scaler.update()
        self.sched.step()
        if self.ema is not None:
            self.ema.update(self.model)

        cur = core.mask_layer.last_mask
        # Logged only when finite: a single NaN would otherwise poison the running average
        # and hide every other metric for the whole interval. The event is in `skipped`.
        if finite:
            terms["grad_norm"] = float(gnorm)
        terms["hamming"] = int((cur != self.prev_mask).sum())
        terms["net_lr"] = self.opt.param_groups[0]["lr"]
        terms["mask_lr"] = self.opt.param_groups[1]["lr"]
        self.prev_mask = cur
        return terms

    # ------------------------------------------------------------------ validation
    @torch.no_grad()
    def validate(self) -> dict:
        core = self.core
        was_frozen = core.mask_layer.is_frozen
        mask = core.mask_layer.freeze()          # deterministic layout for every eval
        self.model.eval()

        def run() -> dict:
            nonlocal viz_batch
            tracker = MetricTracker()
            for batch in self.val_loader:
                batch = self._to_device(batch)
                gt = batch["iq"]
                pred, m, _ = self.model(gt)
                hidden = core.mask_layer.last_hidden
                _, terms = self.criterion(pred, gt, m, batch.get("beam_img"),
                                          batch.get("beam_ref"),
                                          hidden_mask=hidden)
                if self.cfg.loss.w_cycle > 0:
                    terms["cycle"] = float(self._cycle_term(pred, gt).detach())
                if self.cfg.loss.w_ei > 0 and self._densify():
                    terms["ei"] = float(self._ei_term(pred).detach())
                tracker.update(terms, gt.shape[0])
                if self._densify():
                    extra = {}
                    if "nmse_hidden_evens" not in terms:
                        h = hidden.view(1, 1, 1, -1).to(pred.dtype)
                        extra["nmse_hidden_evens"] = float(masked_nmse(pred, gt, h))
                    if hidden.sum() > 0:
                        extra["phase_rmse_hidden_rad"] = float(
                            evaluate(pred, gt, 1.0 - hidden.view(1, -1))["phase_rmse_missing_rad"])
                    if extra:
                        tracker.update(extra, gt.shape[0])
                else:
                    tracker.update(evaluate(pred, gt, m, self.beamformer,
                                            self.cfg.loss.beam_dynamic_range), gt.shape[0])
                if viz_batch is None:
                    viz_batch = (gt[:1].detach(), pred[:1].detach(), m[:1].detach())
            return tracker.averages()

        viz_batch = None
        if self.ema is not None:
            with self.ema.applied_to(self.model):
                out = run()
        else:
            out = run()

        if viz_batch is not None:
            from .viz import log_channel_panel, log_recovery_panel
            gt_v, pred_v, mask_v = viz_batch
            path = log_channel_panel(self.logger, self.step, gt_v, pred_v, mask_v)
            if path is not None:
                print(f"[step {self.step:6d}] saved channel panel -> {path}")
            if self.beamformer is not None:
                path = log_recovery_panel(
                    self.logger, self.step, gt_v, pred_v, mask_v, self.beamformer,
                    self.cfg.loss.beam_dynamic_range)
                if path is not None:
                    print(f"[step {self.step:6d}] saved B-mode panel -> {path}")

        self.model.train()
        if not was_frozen:
            core.mask_layer.unfreeze()
        out["longest_off_run"] = mask_report(mask, core.mask_layer.cfg)["longest_off_run"]
        return out

    # ------------------------------------------------------------------ checkpointing
    def state_dict(self) -> dict:
        return {
            "step": self.step,
            "model": self.core.state_dict(),
            "optimizer": self.opt.state_dict(),
            "scheduler": self.sched.state_dict(),
            "scaler": self.scaler.state_dict(),
            "ema": self.ema.state_dict() if self.ema else None,
            "best": self.best,
            "skipped": self.skipped,
            "config": self.cfg.to_dict(),
        }

    def save_checkpoint(self, tag: str) -> Path:
        path = self.out_dir / f"{tag}.pt"
        torch.save(self.state_dict(), path)
        if tag.startswith("step"):
            self._prune_checkpoints()
        return path

    def _prune_checkpoints(self) -> None:
        keep = self.cfg.runtime.keep_last_n
        ckpts = sorted(self.out_dir.glob("step*.pt"),
                       key=lambda p: int(p.stem.replace("step", "")))
        for p in ckpts[:-keep] if keep > 0 else []:
            p.unlink(missing_ok=True)

    def load_checkpoint(self, path: str | Path, weights_only_model: bool = False) -> None:
        blob = torch.load(Path(path), map_location=self.device, weights_only=False)
        if weights_only_model:
            own = self.core.state_dict()
            incoming = blob["model"]
            matched = {k: v for k, v in incoming.items()
                       if k in own and own[k].shape == v.shape}
            skipped = sorted(set(incoming) - set(matched))
            self.core.load_state_dict(matched, strict=False)
            if skipped:
                print(f"init-from: skipped {len(skipped)} mismatched keys "
                      f"(e.g. {skipped[:3]})")
            return
        self.core.load_state_dict(blob["model"])
        self.opt.load_state_dict(blob["optimizer"])
        self.sched.load_state_dict(blob["scheduler"])
        self.scaler.load_state_dict(blob["scaler"])
        if self.ema is not None and blob.get("ema"):
            self.ema.load_state_dict(blob["ema"])
        self.step = blob["step"]
        self.best = blob.get("best", self.best)
        self.skipped = blob.get("skipped", 0)
        self.prev_mask = self.core.mask_layer.hard_mask()
        print(f"resumed from {path} at step {self.step}")

    def _is_better(self, value: float) -> bool:
        return value < self.best if self.cfg.runtime.best_mode == "min" else value > self.best

    # ------------------------------------------------------------------ main loop
    def fit(self) -> dict:
        cfg = self.cfg
        total, trainable = count_parameters(self.core)
        print(f"parameters: {total/1e6:.2f} M total, {trainable/1e6:.2f} M trainable")
        effective = {None: "fp32", torch.bfloat16: "bf16",
                     torch.float16: "fp16"}[self.amp_dtype]
        print(f"device: {self.device}, precision: {effective}")
        self.logger.write_text("config.yaml", yaml.safe_dump(cfg.to_dict(), sort_keys=False))

        bar = None
        if cfg.runtime.progress:
            try:
                from tqdm import tqdm
                bar = tqdm(total=cfg.optim.max_steps, initial=self.step, dynamic_ncols=True)
            except ImportError:
                pass

        tracker = MetricTracker()
        start = time.time()
        self.model.train()
        while self.step < cfg.optim.max_steps:
            terms = self.train_step()
            tracker.update(terms)
            self.step += 1

            if bar is not None:
                bar.update(1)
                bar.set_postfix(loss=f"{terms['total']:.4f}", ham=terms["hamming"])

            if self.step % cfg.runtime.log_every == 0:
                avg = tracker.averages()
                tracker.reset()
                self.logger.log(self.step, "train", avg)
                if bar is None:
                    print(f"[{self.step:6d}] {format_scalars(avg)}")

            if self.step % cfg.runtime.val_every == 0 or self.step == cfg.optim.max_steps:
                val = self.validate()
                self.logger.log(self.step, "val", val)
                msg = f"[{self.step:6d}] val  {format_scalars(val)}"
                print(msg) if bar is None else bar.write(msg)
                metric = val.get(cfg.runtime.best_metric)
                if metric is not None and self._is_better(metric):
                    self.best = metric
                    self.save_checkpoint("best")

            if cfg.runtime.ckpt_every and self.step % cfg.runtime.ckpt_every == 0:
                self.save_checkpoint(f"step{self.step}")

        if bar is not None:
            bar.close()

        final_mask = self.core.mask_layer.freeze()
        self.save_checkpoint("last")
        layout = mask_report(final_mask, self.core.mask_layer.cfg)
        table = export_hardware_layout(final_mask, self.core.mask_layer.cfg)
        self.logger.write_text("layout.txt", table)
        elapsed = time.time() - start

        if self.skipped:
            print(f"WARNING: skipped {self.skipped}/{cfg.optim.max_steps} steps with "
                  f"non-finite gradients")
        print(f"\ntrained {cfg.optim.max_steps} steps in {human_time(elapsed)}")
        print(table)

        summary = {"steps": cfg.optim.max_steps, "seconds": elapsed, "best": self.best,
                   "skipped_steps": self.skipped, "layout": layout}
        self.logger.write_json("summary.json", summary)
        return summary

    # ------------------------------------------------------------------ final report
    @torch.no_grad()
    def run_baselines(self, num_frames: int = 8) -> dict:
        """
        Evaluate every baseline on the fixed validation frames and persist the table.

        Uses the EMA weights, so the headline table describes the same model that validation
        scored and that `best.pt` was selected on.
        """
        self.core.mask_layer.freeze()
        self.model.eval()
        frames = []
        for batch in self.val_loader:
            frames.append(batch["iq"])
            if sum(f.shape[0] for f in frames) >= num_frames:
                break
        gt = torch.cat(frames)[:num_frames].to(self.device)
        if self.ema is not None:
            with self.ema.applied_to(self.model):
                results = compare_baselines(self.core, gt, self.beamformer)
        else:
            results = compare_baselines(self.core, gt, self.beamformer)
        table = format_comparison(results)
        self.logger.write_json("baselines.json", results)
        self.logger.write_text("baselines.txt", table)
        print("\n" + table)
        return results

    def close(self) -> None:
        self.logger.close()
