#!/usr/bin/env python
"""
Score a 128→256 densify checkpoint against production linear densify.

    python scripts/eval_densify256.py --checkpoint runs/deep_interp_rx128_256/best.pt
    python scripts/eval_densify256.py --checkpoint runs/deep_interp_rx64_randmask/best.pt \\
        --config configs/deep_interp_rx128_256.yaml --split test --frames 32
    python scripts/eval_densify256.py --prod-only --frames 8 --dump-prod \\
        runs/densify256_prod_baseline

Compares three DAS images:
  DAS-128 native   128-ch geometry, pitch 0.3 mm (packed measured channels)
  prod-256         attic densify_256, zero TX delays, dt_us=0.25, ZeroAngle
  net-256          checkpoint with hide_k=0 (all 128 measured evens visible)

Both 256 paths use chanrec DAS at num_channels=256, pitch=0.15 mm.
Also reports SSDU hidden-even NMSE, channel coherence, SSIM, and grating-band energy.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F

from chanrec import (CoherenceLoss, Config, DifferentiableDASBeamformer, build_model,
                     channel_coherence, masked_nmse, ssim)
from chanrec.deep_interp import keep_idx_for_task, mask_from_keep_idx, probe_frames
from chanrec.metrics import evaluate
from chanrec.prod_densify import prod_linear_densify_256
from chanrec.signal import envelope, iq_to_complex, log_envelope
from chanrec.utils import resolve_device, set_seed
from chanrec.viz import render_comparison_row


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--config", default=None)
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--frames", type=int, default=32)
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--save-images", default=None)
    p.add_argument("--dt-us", type=float, default=0.25)
    p.add_argument("--prod-only", action="store_true",
                   help="skip the network; dump/score prod densify vs DAS-128")
    p.add_argument("--dump-prod", default=None,
                   help="directory for val_zeroangle_N.pt + zero TX delays")
    return p.parse_args()


def _bmode(bf, iq, ref, dr: float) -> torch.Tensor:
    return log_envelope(bf(iq), dr, ref).unsqueeze(1)


def grating_frac(iq: torch.Tensor) -> float:
    """Fraction of aperture-FFT energy in the upper half (grating / alias band)."""
    k = torch.fft.fft(iq_to_complex(iq), dim=-1)
    p = (k.real.pow(2) + k.imag.pow(2)).mean(dim=(0, 1))
    n = p.numel()
    hi = torch.cat([p[n // 4: 3 * n // 4]])
    return float(hi.sum() / p.sum().clamp_min(1e-12))


def aperture_kspace_img(iq: torch.Tensor, dr: float = 40.0) -> torch.Tensor:
    """Log |FFT along aperture|, fftshifted, [B, T, N] in [0, 1]."""
    k = torch.fft.fftshift(torch.fft.fft(iq_to_complex(iq), dim=-1), dim=-1)
    mag = k.abs().clamp_min(1e-12)
    peak = mag.amax(dim=(-2, -1), keepdim=True)
    db = 20.0 * torch.log10(mag / peak)
    return (db / dr + 1.0).clamp(0.0, 1.0)


def _upsample_lat(img: torch.Tensor, n: int) -> torch.Tensor:
    """[B,1,D,S] → [B,1,D,n] for SSIM against a denser DAS."""
    if img.shape[-1] == n:
        return img
    return F.interpolate(img, size=(img.shape[-2], n), mode="bilinear", align_corners=False)


def main() -> int:
    args = parse_args()
    if args.prod_only and args.checkpoint:
        raise SystemExit("use either --checkpoint or --prod-only")
    if not args.checkpoint and not args.prod_only:
        raise SystemExit("need --checkpoint or --prod-only")

    if args.checkpoint:
        blob = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        cfg = Config.load(args.config) if args.config else Config.from_dict(blob["config"])
    else:
        cfg = Config.load(args.config or "configs/deep_interp_rx128_256.yaml")
    cfg = cfg.apply_overrides(args.set)
    cfg.validate()
    set_seed(cfg.data.val_seed)
    device = resolve_device(cfg.runtime.device)

    even = mask_from_keep_idx(keep_idx_for_task("rx128_to_256", 256), 256).to(device)
    frames = probe_frames(
        cfg.data.release_root, n=args.frames, split=args.split,
        sources=cfg.data.sources, seed=cfg.data.val_seed,
        out_channels=256, profiles=("ZeroAngle",),
    ).to(device)
    packed = frames[..., ::2]
    print(f"eval split={args.split}  frames={frames.shape[0]}  ZeroAngle  "
          f"N256={frames.shape[-1]}  N128={packed.shape[-1]}")

    dr = cfg.loss.beam_dynamic_range

    with torch.no_grad():
        sparse = frames * even.view(1, 1, 1, -1)
        prod = prod_linear_densify_256(frames, dt_us=args.dt_us)
        pred = None
        if args.checkpoint:
            model = build_model(cfg.mask, cfg.net, cfg.geometry).to(device)
            own = model.state_dict()
            incoming = blob["model"]
            matched = {k: v for k, v in incoming.items()
                       if k in own and own[k].shape == v.shape}
            model.load_state_dict(matched, strict=False)
            model.mask_layer.cfg.hide_k = 0
            model.mask_layer.freeze(even)
            model.eval()
            pred = model.reconstruct(sparse, even)

    if args.dump_prod:
        dest = Path(args.dump_prod)
        dest.mkdir(parents=True, exist_ok=True)
        delays = np.zeros(256, dtype=np.float64)
        np.save(dest / "tx_delays_256us.npy", delays)
        payload = {
            "iq_256_scatter": frames.cpu(),
            "iq_128_packed": packed.cpu(),
            "iq_256_prod": prod.cpu(),
            "dt_us": args.dt_us,
            "tx_delays_us": delays,
            "split": args.split,
            "profiles": ("ZeroAngle",),
            "kept_max_abs_err": float((prod[..., ::2] - packed).abs().max()),
        }
        torch.save(payload, dest / f"{args.split}_zeroangle_{frames.shape[0]}.pt")
        (dest / "README.txt").write_text(
            "Offline densify_256 on ZeroAngle frames.\n"
            "tx_delays=0, dt_us=0.25 (flat ZeroAngle plane wave).\n"
            "Fallback for steered: Session --save-tx-delays.\n"
        )
        print(f"dumped prod baseline -> {dest}  kept_max_abs_err={payload['kept_max_abs_err']}")
        if args.prod_only and not args.save_images:
            cf = CoherenceLoss().cf
            print(json.dumps({
                "frames": int(frames.shape[0]),
                "split": args.split,
                "prod_kept_max_abs_err": payload["kept_max_abs_err"],
                "grating_sparse256": grating_frac(sparse),
                "grating_prod": grating_frac(prod),
                "cf_sparse": float(cf(sparse).mean()),
                "cf_prod": float(cf(prod).mean()),
            }, indent=2))
            return 0

    bf256 = DifferentiableDASBeamformer(cfg.geometry, cfg.beamformer).to(device)
    geom128 = replace(cfg.geometry, num_channels=128, pitch=cfg.geometry.pitch * 2.0)
    bf128 = DifferentiableDASBeamformer(geom128, cfg.beamformer).to(device)

    hidden_nmse = None
    hidden_nmse_prod = None
    hidden_metrics = {}
    if pred is not None:
        model.mask_layer.cfg.hide_k = cfg.data.hide_k
        model.mask_layer.freeze(even)
        model.eval()
        with torch.no_grad():
            ssdu_pred, _, _ = model(frames)
            hidden = model.mask_layer.last_hidden
            hidden_nmse = float(masked_nmse(ssdu_pred, frames, hidden.view(1, 1, 1, -1)))
            hidden_metrics = evaluate(ssdu_pred, frames, 1.0 - hidden.view(1, -1))
            # Same proxy task for prod linear densify: refill from the visible
            # evens only, so the hidden channels are interpolated, not copied.
            # Calibrates whether nmse_hidden_evens ranks anything the DAS
            # images agree with. ponytail: CPU toolkit, ~1 extra pass.
            hidden_vis = torch.nonzero(
                (even.view(-1) > 0.5) & (hidden.view(-1) < 0.5)
            ).flatten().cpu().numpy()
            prod_hidden = prod_linear_densify_256(
                frames, dt_us=args.dt_us, element_ids=hidden_vis)
            hidden_nmse_prod = float(
                masked_nmse(prod_hidden, frames, hidden.view(1, 1, 1, -1)))

    cf = CoherenceLoss().cf
    beam_prod = bf256(prod)
    ref256 = envelope(beam_prod, dim=1).amax(dim=(-2, -1), keepdim=True)
    img_prod = _bmode(bf256, prod, ref256, dr)
    img_net = _bmode(bf256, pred, ref256, dr) if pred is not None else None
    beam128 = bf128(packed)
    ref128 = envelope(beam128, dim=1).amax(dim=(-2, -1), keepdim=True)
    img128 = log_envelope(beam128, dr, ref128).unsqueeze(1)
    img128_up = _upsample_lat(img128, img_prod.shape[-1])

    out = {
        "frames": int(frames.shape[0]),
        "split": args.split,
        "ssim_prod_vs_das128": float(ssim(img_prod, img128_up)),
        "grating_sparse256": grating_frac(sparse),
        "grating_prod": grating_frac(prod),
        "coherence_sparse": channel_coherence(sparse),
        "coherence_prod": channel_coherence(prod),
        "coherence_packed128": channel_coherence(packed),
        "cf_sparse": float(cf(sparse).mean()),
        "cf_prod": float(cf(prod).mean()),
        "cf_packed128": float(cf(packed).mean()),
        "prod_kept_max_abs_err": float((prod[..., ::2] - packed).abs().max()),
    }
    if pred is not None:
        out.update({
            "nmse_hidden_evens": hidden_nmse,
            "nmse_hidden_evens_prod": hidden_nmse_prod,
            "phase_rmse_hidden_rad": hidden_metrics["phase_rmse_missing_rad"],
            "ssim_net_vs_prod": float(ssim(img_net, img_prod)),
            "ssim_net_vs_das128": float(ssim(img_net, img128_up)),
            "grating_net": grating_frac(pred),
            "coherence_net": channel_coherence(pred),
            "cf_net": float(cf(pred).mean()),
            "dc_even_max_abs": float((pred * even.view(1, 1, 1, -1) - sparse).abs().max()),
        })
    print(json.dumps(out, indent=2))

    dest = Path(args.save_images) if args.save_images else None
    if dest is not None:
        dest.mkdir(parents=True, exist_ok=True)
        images = {
            "ground_truth": img_prod[:, 0],
            "no_recovery": img128[:, 0],
            "recovered": (img_net if img_net is not None else img_prod)[:, 0],
        }
        titles = ("Prod densify_256", "DAS-128 native",
                  "Net 256" if pred is not None else "Prod densify_256")
        k_panel = {
            "ground_truth": aperture_kspace_img(prod),
            "no_recovery": aperture_kspace_img(sparse),
            "recovered": aperture_kspace_img(pred if pred is not None else prod),
        }
        k_titles = ("k-space prod-256", "k-space sparse-256",
                    "k-space net-256" if pred is not None else "k-space prod-256")
        n_save = min(8, frames.shape[0])
        for i in range(n_save):
            render_comparison_row(images, frame_idx=i, titles=titles).save(
                dest / f"densify256_{i:03d}.png")
            render_comparison_row(k_panel, frame_idx=i, titles=k_titles).save(
                dest / f"kspace_{i:03d}.png")
        (dest / "metrics.json").write_text(json.dumps(out, indent=2))
        print(f"wrote {n_save} B-mode + k-space panels -> {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
