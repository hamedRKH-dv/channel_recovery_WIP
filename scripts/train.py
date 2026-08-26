#!/usr/bin/env python
"""
Train the channel recovery model.

    python scripts/train.py --config configs/synthetic/ch96.yaml
    python scripts/train.py --config configs/synthetic/ch96.yaml --set optim.max_steps=50000 \
                            runtime.device=cuda runtime.precision=bf16
    python scripts/train.py --config configs/synthetic/ch96.yaml --resume runs/ch96/last.pt

    # Real Immersion UT freeze (local Zarr):
    python scripts/train.py --config configs/deep_interp_rx96a.yaml

The feasibility gate runs first and aborts if the geometry makes recovery ill-posed. That is
deliberate: past the sampling limit the loss plateaus and the layout never converges, and no
amount of training time or tuning changes it. Override with runtime.allow_infeasible=true
only when you intend to study the failure.

On ``data.source=deep_interp`` the gate probes *real* frames from the freeze, not the
simulator.
"""

import argparse
import sys

import _bootstrap  # noqa: F401
import torch

from chanrec import (ChannelRecoveryLoss, Config, DifferentiableDASBeamformer,
                     build_dataloaders, build_model, infinite, simulate_frames,
                     spatial_bandwidth_report)
from chanrec.engine import Trainer
from chanrec.utils import resolve_device, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="YAML config path")
    p.add_argument("--set", nargs="*", default=[], metavar="section.key=value",
                   help="dotted config overrides, parsed as YAML")
    p.add_argument("--resume", default=None, help="checkpoint to resume from")
    p.add_argument("--init-from", default=None,
                   help="load model weights only (fine-tune / transfer)")
    p.add_argument("--no-baselines", action="store_true",
                   help="skip the final baseline comparison")
    return p.parse_args()


def _is_deep_interp(cfg: Config) -> bool:
    return cfg.data.source in ("deep_interp", "deep_interp_3ch")


def _probe_frames(cfg: Config) -> torch.Tensor:
    """Frames for the spatial-bandwidth gate — real data when that is the train source."""
    if _is_deep_interp(cfg):
        from chanrec.deep_interp import probe_frames, probe_frames_3ch
        if not cfg.data.release_root:
            raise ValueError(f"data.release_root is required for {cfg.data.source}")
        # The 3-angle probe returns the zero angle only: the gate measures aperture
        # occupancy, which does not depend on how many angles the network fuses, and a
        # [n,2,T,N] probe keeps the number comparable with the single-angle runs.
        probe = probe_frames_3ch if cfg.data.source == "deep_interp_3ch" else probe_frames
        return probe(
            cfg.data.release_root, n=2, split="val",
            sources=cfg.data.sources, seed=cfg.data.val_seed,
            out_channels=cfg.geometry.num_channels,
            profiles=cfg.data.profiles)
    return simulate_frames(cfg.geometry, cfg.data, 2, cfg.data.val_seed)


def _pin_task_mask(model, cfg: Config) -> None:
    """
    Freeze the acquisition layout to the published keep_idx for a supervised task.

    mask_policy='random' pins the same layout for eval but additionally randomises the layout
    on every training forward, so the network sees many legal patterns and is scored on the
    one that ships.

    mask_policy='hide_evens' pins the measured (even) layout then drops `hide_k` of those
    channels each train step; val uses a strided pinned hide set.
    """
    from chanrec.deep_interp import keep_idx_for_task, mask_from_keep_idx

    if cfg.data.mask_policy not in ("fixed", "random", "hide_evens"):
        return
    if not cfg.data.task:
        raise ValueError(f"mask_policy={cfg.data.mask_policy!r} needs data.task")
    keep = keep_idx_for_task(cfg.data.task, cfg.mask.total_channels)
    if keep.numel() != cfg.mask.active_channels:
        raise ValueError(
            f"task {cfg.data.task} keeps {keep.numel()} channels but "
            f"mask.active_channels={cfg.mask.active_channels}"
        )
    layout = mask_from_keep_idx(keep, cfg.mask.total_channels)
    # keep_idx is CPU. freeze() also moves to the module device; pin here so a
    # re-pin after model.to(cuda) / --init-from cannot leave a CPU buffer.
    layout = layout.to(next(model.parameters()).device)
    model.mask_layer.cfg.trainable = False
    if cfg.data.mask_policy == "hide_evens":
        model.mask_layer.cfg.hide_k = cfg.data.hide_k
    model.mask_layer.freeze(layout)
    print(f"mask pinned to task={cfg.data.task} "
          f"({int(layout.sum())}/{cfg.mask.total_channels} active)")
    if cfg.data.mask_policy == "random":
        model.mask_layer.cfg.randomize = True
        print("mask_policy=random: training draws a fresh AFE-legal layout each step; "
              "val/baselines stay on the pinned task layout (expect nonzero hamming in logs)")
    if cfg.data.mask_policy == "hide_evens":
        print(f"mask_policy=hide_evens: hide_k={cfg.data.hide_k} measured channels/step; "
              f"val hide set={tuple(model.mask_layer.eval_hide_idx.tolist()[:8])}...")


def main() -> int:
    args = parse_args()
    cfg = Config.load(args.config).apply_overrides(args.set)
    cfg.validate()

    set_seed(cfg.runtime.seed, cfg.runtime.deterministic)
    if cfg.runtime.threads:
        torch.set_num_threads(cfg.runtime.threads)
    device = resolve_device(cfg.runtime.device)

    print(cfg.summary())
    print()

    # ---- feasibility gate -------------------------------------------------------------
    issues = cfg.geometry.sampling_issues(cfg.mask)
    probe = _probe_frames(cfg)
    if tuple(probe.shape[-2:]) != (cfg.geometry.num_time_samples, cfg.geometry.num_channels):
        print(
            f"WARNING: probe shape {tuple(probe.shape)} does not match geometry "
            f"(T={cfg.geometry.num_time_samples}, N={cfg.geometry.num_channels})"
        )
    report = spatial_bandwidth_report(probe, cfg.geometry, cfg.mask)
    if _is_deep_interp(cfg):
        print("deep_interp occupancy context (abort uses ~99%; synthetic-calibrated):")
        for ef in (0.50, 0.99):
            r = spatial_bandwidth_report(probe, cfg.geometry, cfg.mask,
                                        energy_frac=ef, verbose=False)
            tag = "FEASIBLE" if r["feasible"] else "ILL-POSED"
            print(f"  @{ef:.0%} energy: occupancy={r['occupancy']:.3f}  "
                  f"headroom={r['headroom']:+.3f}  -> {tag}")
        if not report["feasible"] and cfg.runtime.allow_infeasible:
            print("NOTE: allow_infeasible=true — continuing. Beat nearest_neighbor on "
                  "rf_nmse_missing / phase; do not treat B-mode or the gate as the headline.")
    for msg in issues:
        print(f"WARNING: {msg}")
    if (not report["feasible"] or issues) and not cfg.runtime.allow_infeasible:
        print("\nAborting: this geometry cannot support the requested channel budget. Lower "
              "geometry.f0, keep more channels, or set runtime.allow_infeasible=true to "
              "train anyway and study the failure mode.")
        return 2

    # ---- build ------------------------------------------------------------------------
    beamformer = DifferentiableDASBeamformer(cfg.geometry, cfg.beamformer).to(device)
    model = build_model(cfg.mask, cfg.net, cfg.geometry)
    _pin_task_mask(model, cfg)
    criterion = ChannelRecoveryLoss(cfg.loss, beamformer)
    train_loader, val_loader = build_dataloaders(
        cfg.geometry, cfg.data, cfg.runtime.seed, beamformer, cfg.loss.beam_dynamic_range)

    trainer = Trainer(cfg, model, criterion, infinite(train_loader), val_loader, beamformer)
    if args.init_from:
        trainer.load_checkpoint(args.init_from, weights_only_model=True)
        # Pin again: --init-from used to copy same-shaped mask buffers and overwrite the
        # task layout (96→64 transfer evaluated as 96 active). Body-only load skips them;
        # re-pin still owns the published keep_idx if a future load path regresses.
        _pin_task_mask(trainer.core, cfg)
        # --init-from reloads the last conv; residual-on-prod needs it at 0 again.
        if cfg.net.prod_init:
            trainer.core._zero_output_head()
    if args.resume:
        trainer.load_checkpoint(args.resume)

    try:
        trainer.fit()
        if not args.no_baselines and cfg.data.task != "rx128_to_256":
            trainer.run_baselines()
    finally:
        trainer.close()
    print(f"\nartifacts written to {cfg.runtime.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
