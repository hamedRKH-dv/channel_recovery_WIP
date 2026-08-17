#!/usr/bin/env python
"""
Precompute a fixed dataset to disk.

    python scripts/make_dataset.py --config configs/synthetic/ch96.yaml --out data/ch96 --train 2048

Worth doing when you iterate on the model rather than the data: simulation dominates CPU step
time, and the cache also stores the ground-truth B-mode, which halves the cost of the
beamformed loss term (that image is a function of the target alone, so recomputing it every
epoch is pure waste).

Trade-off to be aware of: a fixed set can be overfit. Use it for architecture and
hyperparameter search, then confirm the headline number with data.source=simulated.
"""

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

import _bootstrap  # noqa: F401
import torch

from chanrec import Config, DifferentiableDASBeamformer, precompute_beam_targets
from chanrec.data import simulate_frames
from chanrec.utils import resolve_device, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--set", nargs="*", default=[], metavar="section.key=value")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--train", type=int, default=None, help="frames (default data.num_train)")
    p.add_argument("--val", type=int, default=None, help="frames (default data.num_val)")
    p.add_argument("--no-beam", action="store_true",
                   help="skip the cached ground-truth B-modes")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = Config.load(args.config).apply_overrides(args.set)
    cfg.validate()
    set_seed(cfg.runtime.seed)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg.runtime.device)
    bf = None if args.no_beam else DifferentiableDASBeamformer(cfg.geometry,
                                                               cfg.beamformer).to(device)

    for split, count, seed in [("train", args.train or cfg.data.num_train, cfg.runtime.seed),
                               ("val", args.val or cfg.data.num_val, cfg.data.val_seed)]:
        print(f"simulating {count} {split} frames ...", flush=True)
        iq = simulate_frames(cfg.geometry, cfg.data, count, seed)
        blob = {"iq": iq, "meta": {"split": split, "seed": seed, "count": count,
                                   "geometry": cfg.geometry.__dict__}}
        if bf is not None:
            print(f"  beamforming {split} targets ...", flush=True)
            img, ref = precompute_beam_targets(iq.to(device), bf,
                                               cfg.loss.beam_dynamic_range)
            blob["beam_img"], blob["beam_ref"] = img.cpu(), ref.cpu()
            # Recorded so training can detect a cache built with a different beamformer;
            # otherwise a settings change silently optimises toward a stale reference.
            blob["meta"]["beamformer"] = asdict(cfg.beamformer)
            blob["meta"]["dynamic_range"] = cfg.loss.beam_dynamic_range
        path = out / f"{split}.pt"
        torch.save(blob, path)
        mb = path.stat().st_size / 1e6
        print(f"  wrote {path}  ({mb:.1f} MB, iq {tuple(iq.shape)})")

    print(f"\nuse it with:  --set data.source=cached data.cache_dir={out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
