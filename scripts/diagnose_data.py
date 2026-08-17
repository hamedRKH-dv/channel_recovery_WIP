#!/usr/bin/env python
"""
Day-1 data scorecard for the deep-interpolation freeze — run *before* training.

    python scripts/diagnose_data.py --release data/deep-interpolation/v0.1 --task rx96a_to_128

Prints split sizes, spatial correlation, occupancy at 50/90/99% energy, and classical
baselines (zero / nearest_neighbor / linear_interp). On Immersion UT, expect lininterp
NMSE_missing >= 1 (worse than zero) and weak lag-1 complex correlation.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import torch

from chanrec.baselines import linear_interp_fill, nearest_neighbor_fill
from chanrec.deep_interp import (DeepInterpDataset, keep_idx_for_task, load_split_assignments,
                                 mask_from_keep_idx)
from chanrec.geometry import ArrayGeometry
from chanrec.losses import masked_nmse
from chanrec.mask import MaskConfig
from chanrec.metrics import channel_correlation, phase_rmse, spatial_bandwidth_report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--release", default="data/deep-interpolation/v0.1")
    p.add_argument("--task", default="rx96a_to_128",
                   choices=["rx64_to_128", "rx96a_to_128", "rx96b_to_128"])
    p.add_argument("--frames", type=int, default=64, help="frames for baseline scorecard")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def _lag1_complex_corr(iq: torch.Tensor) -> float:
    z = torch.complex(iq[:, 0], iq[:, 1])
    a, b = z[..., :-1], z[..., 1:]
    num = (a * b.conj()).sum()
    den = torch.sqrt(a.abs().pow(2).sum() * b.abs().pow(2).sum()).clamp_min(1e-12)
    return float((num / den).abs())


def _envelope_lag1_autocorr(iq: torch.Tensor) -> float:
    """Mean lag-1 autocorrelation of the aperture envelope at each time sample."""
    env = torch.sqrt(iq.pow(2).sum(dim=1))  # [B,T,N]
    env = env - env.mean(dim=-1, keepdim=True)
    a, b = env[..., :-1], env[..., 1:]
    num = (a * b).sum(dim=-1)
    den = torch.sqrt((a.pow(2).sum(dim=-1) * b.pow(2).sum(dim=-1))).clamp_min(1e-12)
    return float((num / den).mean())


def _frame_counts(release: Path) -> tuple[dict, Counter, Counter]:
    assign = load_split_assignments(release)
    parts = [
        "base_128_lab_zero_angle_dedup.csv",
        "base_128_lab_steered_dedup.csv",
        "base_128_run_zero_angle_dedup.csv",
        "base_128_run_steered_dedup.csv",
    ]
    by_split: Counter = Counter()
    by_source: Counter = Counter()
    for name in parts:
        path = release / "manifests" / name
        if not path.exists():
            continue
        with path.open(newline="") as f:
            for r in csv.DictReader(f):
                sp = assign.get(r["inspection_id"], "?")
                by_split[sp] += 1
                by_source[r.get("source", "?")] += 1
    return assign, by_split, by_source


def _baseline_row(name: str, pred: torch.Tensor, gt: torch.Tensor,
                  mask: torch.Tensor) -> str:
    w = 1.0 - mask.view(1, 1, 1, -1)
    nmse = float(masked_nmse(pred, gt, w))
    ph, vf = phase_rmse(pred, gt, mask)
    corr = float(channel_correlation(pred, gt, mask))
    return (f"  {name:<18} rf_nmse_missing={nmse:8.4f}  "
            f"phase_rmse={float(ph):6.3f}  valid={float(vf):.3f}  chan_corr={corr:6.3f}")


def main() -> int:
    args = parse_args()
    release = Path(args.release)
    if not (release / "processed" / "base_128").is_dir():
        print(f"ERROR: no processed/base_128 under {release}", file=sys.stderr)
        return 2

    print(f"release: {release.resolve()}")
    print(f"task:    {args.task}\n")

    assign, by_split, by_source = _frame_counts(release)
    insp = Counter(assign.values())
    print("=== splits ===")
    print(f"  inspections: train={insp['train']}  val={insp['val']}  test={insp['test']}")
    print(f"  frames:      train={by_split['train']}  val={by_split['val']}  "
          f"test={by_split['test']}")
    print(f"  sources:     {dict(by_source)}")
    if insp["val"] <= 1:
        print("  NOTE: val is a single inspection — treat val tuning as fragile; "
              "quote test inspections for headlines.")

    print("\n=== spatial structure (val sample) ===")
    for src in (("lab",), ("run",), ("lab", "run")):
        try:
            ds = DeepInterpDataset(release, split="val", sources=src,
                                   max_frames=args.frames, seed=args.seed)
        except ValueError:
            continue
        n = min(args.frames, len(ds))
        iq = torch.stack([ds[i]["iq"] for i in range(n)])
        print(f"  sources={list(src)!s:<16} n={n:3d}  "
              f"lag1_complex_corr={_lag1_complex_corr(iq):.3f}  "
              f"env_lag1_ac={_envelope_lag1_autocorr(iq):.3f}")

    print("\n=== spatial occupancy (feasibility context) ===")
    ds = DeepInterpDataset(release, split="val", sources=("lab", "run"),
                           max_frames=max(8, min(args.frames, 32)), seed=args.seed)
    probe = torch.stack([ds[i]["iq"] for i in range(min(8, len(ds)))])
    geom = ArrayGeometry(num_time_samples=probe.shape[-2],
                         num_channels=probe.shape[-1], f0=1.5e6)
    active = keep_idx_for_task(args.task).numel()
    mask_cfg = MaskConfig(active_channels=int(active), total_channels=probe.shape[-1])
    for ef in (0.50, 0.90, 0.99):
        r = spatial_bandwidth_report(probe, geom, mask_cfg, energy_frac=ef, verbose=False)
        tag = "FEASIBLE" if r["feasible"] else "ILL-POSED"
        print(f"  @{ef:.0%} energy: occupancy={r['occupancy']:.3f}  "
              f"budget={r['channel_budget']:.3f}  headroom={r['headroom']:+.3f}  -> {tag}")
    print("  NOTE: the train abort gate uses ~99% energy and was calibrated on *synthetic* "
          "coherent fields. Diffuse Immersion UT speckle often fills bins at 99% even when "
          "a structured keep pattern is still learnable — judge success on channel-domain "
          "metrics, not the gate alone.")

    print(f"\n=== classical baselines on val ({args.task}) ===")
    keep = keep_idx_for_task(args.task)
    mask = mask_from_keep_idx(keep, n_channels=probe.shape[-1])
    # Reuse a larger val batch for baselines
    ds_b = DeepInterpDataset(release, split="val", sources=("lab", "run"),
                             max_frames=args.frames, seed=args.seed)
    n = min(args.frames, len(ds_b))
    gt = torch.stack([ds_b[i]["iq"] for i in range(n)])
    sparse = gt * mask.view(1, 1, 1, -1)
    print(_baseline_row("no_recovery", sparse, gt, mask))
    print(_baseline_row("nearest_neighbor", nearest_neighbor_fill(sparse, mask), gt, mask))
    print(_baseline_row("linear_interp", linear_interp_fill(sparse, mask), gt, mask))

    w = 1.0 - mask.view(1, 1, 1, -1)
    zero = float(masked_nmse(sparse, gt, w))
    lin = float(masked_nmse(linear_interp_fill(sparse, mask), gt, w))
    nn = float(masked_nmse(nearest_neighbor_fill(sparse, mask), gt, w))
    print()
    if lin >= zero - 1e-3:
        print("CALLOUT: linear_interp rf_nmse_missing >= zero-fill. On this freeze, I/Q "
              "linear interpolation is NOT the number to beat — use nearest_neighbor.")
    else:
        print("NOTE: linear_interp beat zero-fill on this sample (more coherent than typical).")
    print(f"CALLOUT: network must beat nearest_neighbor "
          f"(rf_nmse_missing={nn:.4f}), not merely linear_interp ({lin:.4f}).")
    print("\nNext: docs/DAY1.md → deep_interp_debug smoke → deep_interp_rx96a train.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
