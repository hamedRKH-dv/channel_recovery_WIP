#!/usr/bin/env python
"""
Channel-domain visualization: sparse | prod tx | pred | GT | |prod-GT| | |pred-GT|
per steering profile.

One figure per (inspection, clip, frame): rows are the profiles available for that
frame (ZeroAngle / NegAngle / PosAngle), columns are the sub-sampled input, the
network output, ground truth, and the absolute error — magnitude of the complex
IQ, viridis, raw amplitude scale.

    python scripts/viz_channels.py --checkpoint runs/deep_interp_rx96a/best.pt
    python scripts/viz_channels.py --checkpoint runs/deep_interp_rx96a/best.pt \
        --split test --num-frames 6 --out out/channel_viz
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import torch

from chanrec import Config, build_model
from chanrec.deep_interp import build_frame_rows, remap_shard_path
from chanrec.prod_densify import prod_fill_128
from chanrec.utils import resolve_device, set_seed

_PROFILE_ORDER = {"ZeroAngle": 0, "NegAngle": 1, "PosAngle": 2}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    p.add_argument("--num-frames", type=int, default=4,
                   help="number of (clip, frame) figures to write")
    p.add_argument("--out", default="out/channel_viz", help="output directory")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def _load_frame(row: dict, release_root: Path) -> np.ndarray:
    import zarr
    store = remap_shard_path(row["shard_path"], release_root)
    g = zarr.open_group(str(store), mode="r")
    return np.asarray(g["iq"][int(row["frame_idx"])], dtype=np.complex64)  # (N, T)


def main() -> int:
    args = parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blob = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = Config.from_dict(blob["config"])
    if cfg.data.source != "deep_interp":
        raise SystemExit("this script only makes sense for deep_interp checkpoints")

    set_seed(args.seed)
    device = resolve_device(cfg.runtime.device)
    model = build_model(cfg.mask, cfg.net, cfg.geometry).to(device)
    model.load_state_dict(blob["model"])
    model.mask_layer.freeze()
    model.eval()
    mask = model.mask_layer.hard_mask().to(device)          # [1, N]
    mask_np = mask.reshape(-1).cpu().numpy()

    release_root = Path(cfg.data.release_root)
    rows = build_frame_rows(release_root, args.split, cfg.data.sources)

    # Group profiles of the same physical frame: one figure per (inspection, clip, frame).
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["inspection_id"], r["clip_id"], r["frame_idx"])].append(r)
    # Prefer frames that have all three profiles, deterministic order.
    keys = sorted(groups, key=lambda k: (-len(groups[k]), k))[: args.num_frames]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for gi, key in enumerate(keys):
        inspection, clip, frame_idx = key
        profs = sorted(groups[key], key=lambda r: _PROFILE_ORDER.get(r["profile"], 9))
        n_rows = len(profs)
        fig, axes = plt.subplots(n_rows, 6, figsize=(19, 3.2 * n_rows),
                                 squeeze=False, constrained_layout=True)
        drop_nrmses, prod_nrmses, kept_errs = [], [], []

        for pi, row in enumerate(profs):
            frame = _load_frame(row, release_root)           # (N, T) complex
            peak = np.abs(frame).max().clip(min=1e-12)
            iq = torch.from_numpy(
                np.stack([frame.real, frame.imag], 0).transpose(0, 2, 1).copy()
            ).unsqueeze(0).to(device) / peak                 # [1, 2, T, N]

            with torch.no_grad():
                sparse = iq * mask.view(1, 1, 1, -1)
                pred = model.reconstruct(sparse, mask)
                prod = prod_fill_128(sparse, mask, dt_us=0.25)

            def _env(t: torch.Tensor) -> np.ndarray:
                # [1,2,T,N] -> (N,T) magnitude at raw amplitude scale
                e = torch.sqrt(t[0, 0] ** 2 + t[0, 1] ** 2) * peak
                return e.T.cpu().numpy()

            env_sparse, env_prod, env_pred, env_gt = (
                _env(sparse), _env(prod), _env(pred), _env(iq))
            err_pred = np.abs(env_pred - env_gt)
            err_prod = np.abs(env_prod - env_gt)

            missing = mask_np < 0.5
            gt_m = env_gt[missing]
            denom = np.linalg.norm(gt_m).clip(min=1e-12)
            drop_nrmse = float(np.linalg.norm(env_pred[missing] - gt_m) / denom)
            prod_nrmse = float(np.linalg.norm(env_prod[missing] - gt_m) / denom)
            kept = ~missing
            kept_err = float(np.abs(env_pred[kept] - env_gt[kept]).max())
            drop_nrmses.append(drop_nrmse)
            prod_nrmses.append(prod_nrmse)
            kept_errs.append(kept_err)

            vmax = env_gt.max()
            titles = ("sparse", "prod tx", "pred", "GT", "|prod-GT|", "|pred-GT|")
            panels = [
                (env_sparse, "viridis", vmax),
                (env_prod, "viridis", vmax),
                (env_pred, "viridis", vmax),
                (env_gt, "viridis", vmax),
                (err_prod, "magma", None),
                (err_pred, "magma", None),
            ]
            for ci, (img, cmap, vm) in enumerate(panels):
                ax = axes[pi][ci]
                im = ax.imshow(img, aspect="auto", origin="lower", cmap=cmap,
                               vmin=0, vmax=vm, interpolation="nearest")
                if pi == 0:
                    ax.set_title(titles[ci])
                if ci == 0:
                    ax.set_ylabel(f"{row['profile']}\nRX")
                else:
                    ax.set_yticklabels([])
                if pi == n_rows - 1 and ci == 0:
                    ax.set_xlabel("time sample")
            fig.colorbar(im, ax=axes[pi][5], fraction=0.05)

        fig.suptitle(
            f"[{gi}] {inspection}  clip={clip}  frame={frame_idx}  "
            f"pred_nrmse={np.mean(drop_nrmses):.3f}  "
            f"prod_nrmse={np.mean(prod_nrmses):.3f}  kept_err={max(kept_errs):.2e}",
            fontsize=11,
        )
        path = out_dir / f"{args.split}_{inspection}_{clip}_f{frame_idx}.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        print(f"wrote {path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
