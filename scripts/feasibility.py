#!/usr/bin/env python
"""
Feasibility gate. Run this before committing GPU time to a configuration.

    python scripts/feasibility.py --config configs/synthetic/ch96.yaml
    python scripts/feasibility.py --config configs/synthetic/ch64.yaml --sweep-f0 0.8 1.0 1.25 1.5 2.0
    python scripts/feasibility.py --config configs/deep_interp_rx96a.yaml --sweep-f0 1.0 1.5 2.0

Recovery of `total - active` channels requires the array to be *oversampled* relative to the
wavefield's angular support by at least the sub-sampling factor:

    pitch/lambda < active / (2 * total)

At exactly lambda/2 the array is critically sampled: measured occupancy is ~0.86 against a
0.75 budget for 96/128, training plateaus near NMSE 0.9 on the gaps, and the learned layout
never stops flipping. Neither symptom is an architecture problem.
"""

import argparse
import sys

import _bootstrap  # noqa: F401

from chanrec import Config, spatial_bandwidth_report
from chanrec.data import simulate_frames
from chanrec.geometry import ArrayGeometry
from chanrec.utils import set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--set", nargs="*", default=[], metavar="section.key=value")
    p.add_argument("--frames", type=int, default=4)
    p.add_argument("--sweep-f0", nargs="*", type=float, default=None,
                   metavar="MHZ", help="also report these centre frequencies, in MHz")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = Config.load(args.config).apply_overrides(args.set)
    cfg.validate()
    set_seed(cfg.runtime.seed)

    print(cfg.geometry.describe())
    limit = cfg.mask.active_channels / (2.0 * cfg.mask.total_channels)
    print(f"budget {cfg.mask.active_channels}/{cfg.mask.total_channels} "
          f"=> analytic requirement pitch/lambda < {limit:.3f}\n")

    for msg in cfg.geometry.sampling_issues(cfg.mask):
        print(f"WARNING: {msg}\n")

    frames = simulate_frames(cfg.geometry, cfg.data, args.frames, cfg.data.val_seed)
    if cfg.data.source == "deep_interp":
        from chanrec.deep_interp import probe_frames
        print(f"probing real frames from {cfg.data.release_root} "
              f"(sources={list(cfg.data.sources)})")
        frames = probe_frames(
            cfg.data.release_root, n=args.frames, split="val",
            sources=cfg.data.sources, seed=cfg.data.val_seed)
        print("occupancy at multiple energy fractions "
              "(abort gate ≈ 99%; calibrated on synthetic coherent fields):")
        for ef in (0.50, 0.99):
            r = spatial_bandwidth_report(frames, cfg.geometry, cfg.mask,
                                        energy_frac=ef, verbose=False)
            tag = "FEASIBLE" if r["feasible"] else "ILL-POSED"
            print(f"  @{ef:.0%} energy: occupancy={r['occupancy']:.3f}  "
                  f"budget={r['channel_budget']:.3f}  headroom={r['headroom']:+.3f}  -> {tag}")

    report = spatial_bandwidth_report(frames, cfg.geometry, cfg.mask)
    if cfg.data.source == "deep_interp":
        print("\nNOTE: diffuse Immersion UT speckle often fills spatial-frequency bins at "
              "99% energy even when a *structured* keep pattern remains learnable. "
              "runtime.allow_infeasible=true on deep_interp_* configs is expected — not a "
              "free pass. Judge success on rf_nmse_missing / phase / chan_corr vs "
              "nearest_neighbor, not the gate alone.")


    if args.sweep_f0:
        print(f"\nsweep at fixed {cfg.geometry.pitch*1e3:.3f} mm pitch:")
        for mhz in args.sweep_f0:
            alt = ArrayGeometry(**{**cfg.geometry.__dict__, "f0": mhz * 1e6})
            if cfg.data.source == "deep_interp":
                from chanrec.deep_interp import probe_frames
                sweep_frames = probe_frames(
                    cfg.data.release_root, n=args.frames, split="val",
                    sources=cfg.data.sources, seed=cfg.data.val_seed)
            else:
                sweep_frames = simulate_frames(alt, cfg.data, args.frames, cfg.data.val_seed)
            r = spatial_bandwidth_report(sweep_frames, alt, cfg.mask, verbose=False)
            print(f"  f0={mhz:5.2f} MHz  pitch/lambda={r['pitch_per_wavelength']:.3f}  "
                  f"occupancy={r['occupancy']:.3f}  headroom={r['headroom']:+.3f}  "
                  f"{'feasible' if r['feasible'] else 'ILL-POSED'}")

    return 0 if report["feasible"] else 2


if __name__ == "__main__":
    sys.exit(main())
