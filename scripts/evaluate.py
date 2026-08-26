#!/usr/bin/env python
"""
Evaluate a checkpoint: metrics, the full baseline table, and the hardware layout.

    python scripts/evaluate.py --checkpoint runs/deep_interp_rx96a/best.pt --split test
    python scripts/evaluate.py --checkpoint runs/deep_interp_rx96a/best.pt --frames 32 --save-images out/
"""

import argparse
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import torch

from chanrec import (Config, DifferentiableDASBeamformer, bind_cascade, build_model,
                     compare_baselines, export_hardware_layout, format_comparison,
                     load_stage2, mask_report, simulate_frames, spatial_bandwidth_report)
from chanrec.utils import resolve_device, set_seed
from chanrec.viz import recovery_bmodes, save_bmode_visualizations


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", default=None,
                   help="override the config stored in the checkpoint")
    p.add_argument("--set", nargs="*", default=[], metavar="section.key=value")
    p.add_argument("--frames", type=int, default=16, help="evaluation frames")
    p.add_argument("--split", choices=("val", "test"), default="val",
                   help="deep_interp split to score (default: val)")
    p.add_argument("--seed", type=int, default=4321,
                   help="held-out seed, distinct from data.val_seed")
    p.add_argument("--dt-us", type=float, default=0.25,
                   help="IQ sample period µs for prod_interp baseline (default 0.25)")
    p.add_argument("--save-images", default=None,
                   help="directory for B-mode PNG panels (GT / sparse / recovered)")
    p.add_argument("--save-tensors", action="store_true",
                   help="also write raw log-compressed B-mode tensors as .pt files")
    return p.parse_args()


def _eval_frames(cfg: Config, n: int, seed: int, device: torch.device,
                 split: str = "val") -> torch.Tensor:
    if cfg.data.source == "deep_interp":
        from chanrec.deep_interp import probe_frames
        if not cfg.data.release_root:
            raise ValueError("data.release_root is required for deep_interp")
        return probe_frames(
            cfg.data.release_root, n=n, split=split,
            sources=cfg.data.sources, seed=seed,
        ).to(device)
    if cfg.data.source == "deep_interp_3ch":
        from chanrec.deep_interp import ThreeAngleDataset
        if not cfg.data.release_root:
            raise ValueError("data.release_root is required for deep_interp_3ch")
        # Full [n, 6, T, N] stack. probe_frames_3ch is gate-only (zero angle).
        ds = ThreeAngleDataset(
            cfg.data.release_root, split=split, sources=cfg.data.sources,
            max_frames=n, seed=seed,
            out_channels=cfg.geometry.num_channels,
            profiles=cfg.data.profiles,
        )
        return torch.stack([ds[i]["iq"] for i in range(min(n, len(ds)))]).to(device)
    return simulate_frames(cfg.geometry, cfg.data, n, seed).to(device)


def main() -> int:
    args = parse_args()
    blob = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = Config.load(args.config) if args.config else Config.from_dict(blob["config"])
    cfg = cfg.apply_overrides(args.set)
    cfg.validate()

    set_seed(args.seed)
    device = resolve_device(cfg.runtime.device)
    print(cfg.summary(), "\n")

    beamformer = DifferentiableDASBeamformer(cfg.geometry, cfg.beamformer).to(device)
    model = build_model(cfg.mask, cfg.net, cfg.geometry).to(device)
    model.load_state_dict(blob["model"], strict=False)
    model.mask_layer.freeze()
    model.eval()
    if cfg.loss.cascade_ckpt or blob.get("stage2"):
        s2, m96 = load_stage2(cfg, device, blob.get("stage2"))
        if s2 is not None:
            bind_cascade(model, s2, m96)
            print(f"cascade: scoring the 64→96→128 product ({int(m96.sum())} mid keep)")

    print(f"eval split: {args.split}  frames={args.frames}")
    gt = _eval_frames(cfg, args.frames, args.seed, device, split=args.split)
    spatial_bandwidth_report(gt[:2], cfg.geometry, cfg.mask)

    results = compare_baselines(model, gt, beamformer, dt_us=args.dt_us)
    print("\n" + format_comparison(results))

    mask = model.mask_layer.hard_mask()
    print("\n" + export_hardware_layout(mask, cfg.mask))
    rep = mask_report(mask, cfg.mask)
    print(f"longest disabled run: {rep['longest_off_run']}  "
          f"per-AFE: {rep['per_afe_group']}")

    if args.save_images:
        out = Path(args.save_images)
        with torch.no_grad():
            sparse = gt * mask.view(1, 1, 1, -1)
            pred = model.reconstruct(sparse, mask)
            images = recovery_bmodes(
                gt, pred, mask, beamformer, cfg.loss.beam_dynamic_range,
                dt_us=args.dt_us)
        paths = save_bmode_visualizations(out, images, max_frames=min(8, gt.shape[0]))
        print(f"\nB-mode PNGs written to {out} ({len(paths)} files)")
        for p in paths[:4]:
            print(f"  {p.name}")
        if len(paths) > 4:
            print(f"  ... and {len(paths) - 4} more")
        if args.save_tensors:
            for name, img in images.items():
                torch.save(img.cpu(), out / f"{name}.pt")
            torch.save({"x": beamformer.x_axis.cpu(), "z": beamformer.z_axis.cpu()},
                       out / "axes.pt")
            print("  raw tensors: ground_truth.pt, no_recovery.pt, recovered.pt, axes.pt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
