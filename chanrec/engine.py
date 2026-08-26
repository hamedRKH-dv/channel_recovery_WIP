"""Training engine: schedules, AMP, checkpointing, validation, layout convergence."""

from __future__ import annotations

import math
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
import yaml

from .align import channel_coherence
from .baselines import compare_baselines, format_comparison, linear_interp_fill
from .beamformer import DifferentiableDASBeamformer
from .config import Config
from .deep_interp import keep_idx_for_task, mask_from_keep_idx
from .distill import BranchedTeacher, load_teacher
from .losses import ChannelRecoveryLoss, masked_nmse, phase_align_loss
from .mask import export_hardware_layout, mask_report
from .metrics import evaluate, phase_rmse
from .model import ReceiverChannelRecoveryNet
from .signal import envelope, fold_angles
from .utils import (MetricTracker, ModelEMA, RunLogger, autocast_dtype, count_parameters,
                    format_scalars, human_time, resolve_device)


def build_optimizer(model: ReceiverChannelRecoveryNet, cfg: Config,
                    extra_params: Optional[list] = None) -> torch.optim.Optimizer:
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
        ] + ([{"params": list(extra_params), "lr": o.net_lr,
               "weight_decay": o.weight_decay, "name": "stage2"}] if extra_params else []),
        betas=tuple(o.betas),
    )


def build_scheduler(opt: torch.optim.Optimizer, cfg: Config) -> torch.optim.lr_scheduler.LambdaLR:
    """
    Network: linear warmup then cosine to `min_lr_frac`.
    Mask: zero until `mask_warmup_steps`, then cosine to exactly zero at `mask_freeze_frac`
    of training, so the layout is guaranteed to have stopped moving well before the network
    finishes fitting to it.
    Cascade stage 2 (if present): zero until `cascade_unfreeze_step`, then the network's own
    cosine behind a fresh linear ramp.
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

    def stage2_lambda(step: int) -> float:
        """A converged 96→128 net handed a full-LR step on its first joint batch loses what
        it was loaded for, so the unfreeze re-ramps instead of stepping in at full cosine."""
        k = cfg.loss.cascade_unfreeze_step
        if step < k:
            return 0.0
        return net_lambda(step) * min(1.0, (step - k + 1) / max(o.warmup_steps, 1))

    lambdas = [net_lambda, mask_lambda] + [stage2_lambda] * (len(opt.param_groups) - 2)
    return torch.optim.lr_scheduler.LambdaLR(opt, lambdas)


def load_stage2(cfg: Config, device, weights: Optional[dict] = None):
    """Build the 96→128 tail. `weights` (from a cascade checkpoint) wins over cascade_ckpt.

    The 96 layout comes from cascade_ckpt's own `data.task`, never from this run's task
    (this run is rx64_to_128). Dropping the ckpt file would silently build a 64-keep tail.
    """
    if not cfg.loss.cascade_ckpt:
        return None, None
    path = Path(cfg.loss.cascade_ckpt)
    if not path.is_file():
        raise FileNotFoundError(f"loss.cascade_ckpt not found: {path}")
    blob = torch.load(path, map_location="cpu", weights_only=False)
    src = Config.from_dict(blob["config"])
    incoming = weights if weights is not None else blob["model"]
    if src.net.n_angles != cfg.net.n_angles:
        raise ValueError(f"cascade tail fuses {src.net.n_angles} angles, this run fuses "
                         f"{cfg.net.n_angles}")
    if src.mask.total_channels != cfg.mask.total_channels:
        raise ValueError(f"cascade tail is on a {src.mask.total_channels}-channel grid, "
                         f"this run is on {cfg.mask.total_channels}")
    n = src.mask.total_channels
    keep1 = keep_idx_for_task(cfg.data.task, n)
    keep2 = keep_idx_for_task(src.data.task, n)
    extra = set(keep1.tolist()) - set(keep2.tolist())
    if extra:
        raise ValueError(
            f"cascade needs stage-1 keep ⊆ stage-2 keep; "
            f"{cfg.data.task} has {len(extra)} channels {src.data.task} drops")
    from .model import build_model
    stage2 = build_model(src.mask, src.net, src.geometry)
    stage2.load_state_dict(incoming)
    stage2.to(device).requires_grad_(False)
    return stage2, mask_from_keep_idx(keep2, n).to(device)


def bind_cascade(model: ReceiverChannelRecoveryNet, stage2, stage2_mask):
    """Make `model.reconstruct` the 64→96→128 product. Eval/viz/baselines all go through this."""
    if stage2 is None:
        return model
    inner = model.reconstruct

    def reconstruct(sparse_iq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        pred = inner(sparse_iq, mask)
        m = stage2_mask.to(dtype=pred.dtype, device=pred.device)
        return stage2.reconstruct(pred * m.view(1, 1, 1, -1), m)

    model.reconstruct = reconstruct
    model._cascade_bound = True  # compare_baselines must not score non-subset layouts
    return model


def transfer_body_weights(dst: torch.nn.Module, incoming: dict) -> list[str]:
    """Load matching network weights, never the acquisition mask.

    `--init-from` is a body transfer. Mask buffers (`frozen_mask`, `eval_hide_idx`,
    `mask_weights`, `pin_bias`) are the same shape on 64 and 96 (both live on a 128-channel
    grid), so a shape-only filter used to copy the source layout and silently score 96-active
    eval on a 64 run. Resume still loads the full state_dict.
    """
    own = dst.state_dict()
    matched = {k: v for k, v in incoming.items()
               if k in own and own[k].shape == v.shape and not k.startswith("mask_layer.")}
    skipped = sorted(set(incoming) - set(matched))
    dst.load_state_dict(matched, strict=False)
    return skipped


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
        self.teacher: Optional[BranchedTeacher] = (
            load_teacher(cfg.loss.teacher_ckpt, self.device)
            if cfg.loss.teacher_ckpt else None
        )
        self.stage2, self.stage2_mask = self._build_stage2()
        # Body params only: stage 2's mask layer is never trained, its layout is the contract.
        # The group exists from step 0 with LR 0 so the unfreeze needs no optimiser surgery.
        self.stage2_params = [] if self.stage2 is None else [
            p for n, p in self.stage2.named_parameters() if not n.startswith("mask_layer.")]
        joint = self.stage2 is not None and cfg.loss.cascade_unfreeze_step > 0

        self.opt = build_optimizer(self.model, cfg,
                                   extra_params=self.stage2_params if joint else None)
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
        # Stage 2 needs its own shadow or validation would score EMA'd stage 1 against raw
        # stage 2 -- a pair that never trained together, which is what best.pt gets selected on.
        self.stage2_ema = (ModelEMA(self.stage2, cfg.optim.ema_decay)
                           if joint and cfg.optim.ema_decay > 0 else None)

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
    def _build_stage2(self):
        """96→128 net composed behind this one, plus its keep layout.

        This net owns the 32 final holes (n%4==3); this run's net owns the 32 mids (n%4==1)
        and is scored through the composition. It starts frozen either way: its 96→128 weights
        were fitted on *measured* 96-channel inputs, and early in training it would be handed
        a garbage third of its aperture. `cascade_unfreeze_step` then lets it adapt to the
        synthesised input it actually receives (freeze-then-joint, not one or the other).
        """
        stage2, mask = load_stage2(self.cfg, self.device)
        if stage2 is None:
            return None, None
        k = self.cfg.loss.cascade_unfreeze_step
        print(f"cascade: stage 2 from {self.cfg.loss.cascade_ckpt} "
              f"({int(mask.sum())}/{mask.numel()} in), "
              f"unfreeze@{k or 'never'}, w_cascade={self.cfg.loss.w_cascade}")
        return stage2, mask

    def _sync_stage2_grads(self) -> None:
        """Flip stage 2 trainable at `cascade_unfreeze_step`. Derived from the step rather than
        edge-triggered, so resuming into the joint phase does not leave it frozen."""
        k = self.cfg.loss.cascade_unfreeze_step
        if not self.stage2_params or k <= 0:
            return
        want = self.step >= k
        if want == self.stage2_params[0].requires_grad:
            return
        for p in self.stage2_params:
            p.requires_grad_(want)
        if want:
            print(f"[step {self.step}] cascade stage 2 unfrozen -- joint 64->96->128 training")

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
        if self.stage2 is not None:
            pred = self._cascade_compose(pred)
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
        w_prod = self._prod_env_weight()
        if w_prod > 0:
            p_env = self._prod_env_term(pred, gt, mask)
            terms["prod_env"] = float(p_env.detach())
            terms["prod_env_w"] = w_prod
            loss = loss + w_prod * p_env
        if self.stage2 is not None:
            cas, mid = self._cascade_terms(pred, gt, mask)
            terms["cascade"], terms["iq_mid"] = float(cas.detach()), float(mid.detach())
            if self.cfg.loss.w_cascade > 0:
                loss = loss + self.cfg.loss.w_cascade * cas
        if self.teacher is not None:
            decay = self._teacher_decay()
            t_terms = self._teacher_terms(pred, gt, mask)
            w_env = self.cfg.loss.w_teacher_env * decay
            w_iq = self.cfg.loss.w_teacher_iq * decay
            if "teacher_env" in t_terms:
                terms["teacher_env"] = float(t_terms["teacher_env"].detach())
                loss = loss + w_env * t_terms["teacher_env"]
            if "teacher_iq" in t_terms:
                terms["teacher_iq"] = float(t_terms["teacher_iq"].detach())
                loss = loss + w_iq * t_terms["teacher_iq"]
            terms["teacher_w"] = decay   # scalar; handy to confirm retirement in logs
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

    def _cascade_compose(self, pred: torch.Tensor) -> torch.Tensor:
        """64→96 (this pred, finals zeroed) then 96→128. Product lives on the 128 grid."""
        m = self.stage2_mask.to(dtype=pred.dtype)
        return self.stage2.reconstruct(pred * m.view(1, 1, 1, -1), m)

    def _cascade_terms(self, composed: torch.Tensor, gt: torch.Tensor,
                       mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Split the composed output's error by who owns the slot: `cascade` = stage 2's 32
        finals, `iq_mid` = stage 1's 32 mids. `iq_missing` is the energy blend of the two."""
        m96 = self.stage2_mask.view(1, 1, 1, -1).to(composed.dtype)
        finals = 1.0 - m96
        mids = m96 * (1.0 - mask.detach().view(1, 1, 1, -1).to(composed.dtype))
        return masked_nmse(composed, gt, finals), masked_nmse(composed, gt, mids)

    def _densify(self) -> bool:
        return self.cfg.data.task == "rx128_to_256" or self.cfg.loss.w_hidden > 0

    # -------------------------------------------------------- production weak supervision
    def _prod_teacher(self, gt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Production `kernel_interpolate` at phase_mode="tx" with zero TX delays, which is
        exactly complex lerp across the aperture -- so the numpy toolkit stays out of the
        train loop and `prod_densify` stays the eval-side reference.

        Built from the channels visible on *this* forward, not the full even layout. Under
        mask_policy=hide_evens the latter would let an odd-slot target encode one of the 32
        hidden evens, which the network could then read back out of its own odd-slot output
        and inflate `nmse_hidden_evens` -- the very metric §0d says is already untrustworthy.
        """
        m = mask.detach().reshape(-1).to(dtype=gt.dtype, device=gt.device)
        return linear_interp_fill(gt * m.view(1, 1, 1, -1), m).detach()

    def _prod_env_term(self, pred: torch.Tensor, gt: torch.Tensor,
                       mask: torch.Tensor) -> torch.Tensor:
        """ENVELOPE NMSE against the production interpolant on the never-measured slots.

        Envelope and not complex, which is the whole point. Measured on 64 labelled val frames
        (`scripts/probe_phase_predictability.py`): prod's interpolated envelope scores NMSE
        0.269 where zero-filling scores 1.0, but its complex fill scores 1.78 -- worse than
        zero-filling, and worse than keeping its own envelope with the phase replaced by
        uniform noise (1.54). Its phase sits at cos(dphi) = -0.04 against a random control of
        -0.00. So the envelope is a 3.7x-informative teacher and the phase is below chance; a
        complex L2 here would pin the odds to a known-wrong phasor. Phase comes from cycle/EI.
        """
        teacher = self._prod_teacher(gt, mask)
        odds = (1.0 - self._even_mask(pred)).view(1, 1, 1, -1)
        e_pred = envelope(fold_angles(pred), dim=1).unsqueeze(1)
        e_teach = envelope(fold_angles(teacher), dim=1).unsqueeze(1)
        err = masked_nmse(e_pred, e_teach, odds)
        tau = float(self.cfg.loss.prod_tau)
        return torch.relu(err - tau) if tau > 0 else err

    def _prod_env_weight(self) -> float:
        """`prod_decay_steps` treats prod as a scaffold rather than a target: the weak label
        is retired linearly and the operator terms are left holding the odd slots alone."""
        w = self.cfg.loss.w_prod_env
        n = self.cfg.loss.prod_decay_steps
        return w * max(0.0, 1.0 - self.step / n) if n > 0 else w

    def _teacher_decay(self) -> float:
        n = self.cfg.loss.teacher_decay_steps
        return max(0.0, 1.0 - self.step / n) if n > 0 else 1.0

    def _teacher_terms(
        self, pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Envelope and IQ distillation losses vs the frozen branched teacher.

        Recovery: score 1-mask (the task holes; those have GT).
        Densify: score the never-measured odds only — live `mask` also hides evens for
        SSDU, and distilling those would fight w_hidden (the only labelled term).
        Teacher still sees the live mask so it cannot peek at hidden evens.
        """
        assert self.teacher is not None
        n = gt.shape[-1]
        t_pred = self.teacher(gt, mask)
        if self._densify():
            slots = (1.0 - self._even_mask(pred)).view(1, 1, 1, n)
        else:
            slots = 1.0 - mask.detach().view(1, 1, 1, n).to(gt.dtype)

        out: dict[str, torch.Tensor] = {}
        if self.cfg.loss.w_teacher_env > 0:
            e_p = envelope(fold_angles(pred), dim=1).unsqueeze(1)   # [B*3, 1, T, N]
            e_t = envelope(fold_angles(t_pred), dim=1).unsqueeze(1)
            out["teacher_env"] = masked_nmse(e_p, e_t, slots)
        if self.cfg.loss.w_teacher_iq > 0:
            out["teacher_iq"] = masked_nmse(pred, t_pred, slots)
        return out

    @torch.no_grad()
    def _prod_diagnostics(self, pred: torch.Tensor, gt: torch.Tensor,
                          mask: torch.Tensor) -> dict:
        """Leak detectors, not scores.

        `cos_odds_vs_prod` near 0 is the INTENDED outcome -- prod's odd-slot phase is below
        chance, so agreeing with it would be a regression. Drifting toward 1 means the anchor
        has escaped the envelope and started teaching the teacher's phase.

        `coherence_net` guards the opposite failure. It is lag-1 complex correlation of the
        output itself, so a smooth interpolant scores high by construction: prod reads 0.804
        while the physical array measures 0.2314 at 0.3 mm. Rising toward prod's value means
        over-smoothing toward the minimum-norm solution, not fidelity.
        """
        teacher = self._prod_teacher(gt, mask)
        even = self._even_mask(pred)
        p, t = fold_angles(pred), fold_angles(teacher)
        rmse, valid = phase_rmse(p, t, even.view(1, -1))
        return {
            "cos_odds_vs_prod": 1.0 - float(
                phase_align_loss(p, t, (1.0 - even).view(1, 1, -1))),
            "phase_rmse_odds_vs_prod_rad": float(rmse),
            "phase_valid_frac_odds": float(valid),
            "coherence_net": channel_coherence(p),
        }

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

        self._sync_stage2_grads()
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
        gnorm = torch.nn.utils.clip_grad_norm_(
            list(self.model.parameters()) + self.stage2_params, cfg.optim.grad_clip)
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
        if self.stage2_ema is not None:
            self.stage2_ema.update(self.stage2)

        cur = core.mask_layer.last_mask
        # Logged only when finite: a single NaN would otherwise poison the running average
        # and hide every other metric for the whole interval. The event is in `skipped`.
        if finite:
            terms["grad_norm"] = float(gnorm)
        terms["hamming"] = int((cur != self.prev_mask).sum())
        terms["net_lr"] = self.opt.param_groups[0]["lr"]
        terms["mask_lr"] = self.opt.param_groups[1]["lr"]
        if len(self.opt.param_groups) > 2:
            terms["stage2_lr"] = self.opt.param_groups[2]["lr"]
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
                if self.stage2 is not None:
                    pred = self._cascade_compose(pred)
                hidden = core.mask_layer.last_hidden
                _, terms = self.criterion(pred, gt, m, batch.get("beam_img"),
                                          batch.get("beam_ref"),
                                          hidden_mask=hidden)
                if self.cfg.loss.w_cycle > 0:
                    terms["cycle"] = float(self._cycle_term(pred, gt).detach())
                if self.cfg.loss.w_ei > 0 and self._densify():
                    terms["ei"] = float(self._ei_term(pred).detach())
                if self.cfg.loss.w_prod_env > 0:
                    terms["prod_env"] = float(self._prod_env_term(pred, gt, m).detach())
                    terms.update(self._prod_diagnostics(pred, gt, m))
                if self.teacher is not None:
                    t_terms = self._teacher_terms(pred, gt, m)
                    terms.update({k: float(v.detach()) for k, v in t_terms.items()})
                if self.stage2 is not None:
                    cas, mid = self._cascade_terms(pred, gt, m)
                    terms["cascade"] = float(cas.detach())
                    terms["iq_mid"] = float(mid.detach())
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
        with ExitStack() as stack:
            if self.ema is not None:
                stack.enter_context(self.ema.applied_to(self.model))
            if self.stage2_ema is not None:
                stack.enter_context(self.stage2_ema.applied_to(self.stage2))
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
            "stage2": None if self.stage2 is None else self.stage2.state_dict(),
            "stage2_ema": self.stage2_ema.state_dict() if self.stage2_ema else None,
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
            skipped = transfer_body_weights(self.core, blob["model"])
            if skipped:
                print(f"init-from: skipped {len(skipped)} keys "
                      f"(mask buffers and shape mismatches, e.g. {skipped[:3]})")
            if self.stage2 is not None and blob.get("stage2"):
                self.stage2.load_state_dict(blob["stage2"])
                print("init-from: loaded cascade stage 2")
            # EMA was snapshotted at Trainer() from random init, before this load.
            # 0.999^500 ≈ 0.61 of that noise is still in the shadow at first val.
            if self.ema is not None:
                self.ema = ModelEMA(self.model, self.cfg.optim.ema_decay)
            if self.stage2_ema is not None:
                self.stage2_ema = ModelEMA(self.stage2, self.cfg.optim.ema_decay)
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
        if self.stage2 is not None and blob.get("stage2"):
            self.stage2.load_state_dict(blob["stage2"])
        if self.stage2_ema is not None and blob.get("stage2_ema"):
            self.stage2_ema.load_state_dict(blob["stage2_ema"])
        self._sync_stage2_grads()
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
        if self.stage2 is not None:
            # compare_baselines also scores uniform/random 64-layouts; those are not a
            # subset of the 96-keep, so the product is undefined. Val already has the number.
            print("skipping run_baselines: cascade product is scored on val, not here")
            return {}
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
