#!/usr/bin/env python
"""
Channel-domain visualization: sparse | prod tx | pred | GT | |prod-GT| | |pred-GT|
per steering profile.

One figure per (inspection, clip, frame): rows are ZeroAngle / NegAngle / PosAngle,
columns are the sub-sampled input, production baseline, network output, ground truth,
and absolute error maps — magnitude of the complex IQ, viridis, raw amplitude scale.

Supports single-angle (deep_interp) and three-angle (deep_interp_3ch) checkpoints.

    python scripts/viz_channels.py --checkpoint runs/deep_interp_rx96a/best.pt
    python scripts/viz_channels.py --checkpoint runs/deep_interp_rx96a_3ch_wcbadl/best.pt \
        --split test --num-frames 6 --out out/channel_viz_rx96a_3ch_test
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional

import _bootstrap  # noqa: F401
import numpy as np
import torch

from chanrec import Config, bind_cascade, build_model, load_stage2
from chanrec.deep_interp import (
    build_3ch_frame_rows,
    build_frame_rows,
    complex_frame_to_iq,
    keep_idx_for_task,
    mask_from_keep_idx,
    remap_shard_path,
    scatter_to_even_grid,
)
from chanrec.prod_densify import prod_fill_128, prod_linear_densify_256
from chanrec.utils import resolve_device, set_seed

_PROFILE_ORDER = {"ZeroAngle": 0, "NegAngle": 1, "PosAngle": 2}
_ANGLE_LABELS = ("ZeroAngle", "NegAngle", "PosAngle")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    p.add_argument("--num-frames", type=int, default=4,
                   help="number of (clip, frame) figures to write")
    p.add_argument("--out", default="out/channel_viz", help="output directory")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dt-us", type=float, default=0.25,
                   help="IQ sample period µs for prod tx baseline")
    return p.parse_args()


def _load_frame(row: dict, release_root: Path, key: str = "shard_path") -> np.ndarray:
    import zarr
    store = remap_shard_path(row[key], release_root)
    g = zarr.open_group(str(store), mode="r")
    return np.asarray(g["iq"][int(row["frame_idx"])], dtype=np.complex64)  # (N, T)


def _pin_eval_mask(model, cfg: Config) -> torch.Tensor:
    """Score on the shipped task layout, not a random train layout."""
    if cfg.data.mask_policy not in ("fixed", "random", "hide_evens"):
        model.mask_layer.freeze()
        return model.mask_layer.hard_mask()
    if not cfg.data.task:
        raise ValueError(f"mask_policy={cfg.data.mask_policy!r} needs data.task for eval viz")
    keep = keep_idx_for_task(cfg.data.task, cfg.mask.total_channels)
    layout = mask_from_keep_idx(keep, cfg.mask.total_channels)
    model.mask_layer.cfg.trainable = False
    model.mask_layer.cfg.randomize = False
    if cfg.data.mask_policy == "hide_evens":
        model.mask_layer.cfg.hide_k = cfg.data.hide_k
    model.mask_layer.freeze(layout)
    return model.mask_layer.hard_mask()


def _maybe_scatter(iq: torch.Tensor, n_out: int) -> torch.Tensor:
    if iq.shape[-1] == n_out:
        return iq
    return scatter_to_even_grid(iq, n_out)


def _env(t: torch.Tensor, peak: float) -> np.ndarray:
    """[1,2,T,N] -> (N,T) magnitude at raw amplitude scale."""
    e = torch.sqrt(t[0, 0] ** 2 + t[0, 1] ** 2) * peak
    return e.T.cpu().numpy()


def _prod_fill(sparse: torch.Tensor, mask: torch.Tensor, dt_us: float) -> torch.Tensor:
    if mask.shape[-1] == 256:
        return prod_linear_densify_256(sparse, dt_us=dt_us)
    return prod_fill_128(sparse, mask, dt_us=dt_us)


def _row_metrics(env_pred, env_prod, env_gt, missing: np.ndarray,
                 task: Optional[str] = None) -> tuple[float, float, float]:
    """Return (pred_nrmse, prod_nrmse, kept_err) for the suptitle.

    rx128_to_256 has no odd-slot ground truth (odds are zero in the freeze), so GT-based
    gap NMSE is meaningless there. Instead report pred-vs-prod NMSE on odd slots.
    """
    kept = ~missing
    kept_err = float(np.abs(env_pred[kept] - env_gt[kept]).max()) if kept.any() else 0.0

    if task == "rx128_to_256":
        odd = missing
        if not odd.any():
            return 0.0, 0.0, kept_err
        denom = np.linalg.norm(env_prod[odd]).clip(min=1e-12)
        pred_vs_prod = float(np.linalg.norm(env_pred[odd] - env_prod[odd]) / denom)
        return pred_vs_prod, 0.0, kept_err

    gt_m = env_gt[missing]
    denom = np.linalg.norm(gt_m).clip(min=1e-12)
    drop_nrmse = float(np.linalg.norm(env_pred[missing] - gt_m) / denom)
    prod_nrmse = float(np.linalg.norm(env_prod[missing] - gt_m) / denom)
    return drop_nrmse, prod_nrmse, kept_err


def _draw_figure(fig, axes, profs, panels_by_row, drop_nrmses, prod_nrmses, kept_errs,
                 title_prefix: str, metric_label: str = "pred_nrmse"):
    import matplotlib.pyplot as plt

    titles = ("sparse", "prod tx", "pred", "GT", "|prod-GT|", "|pred-GT|")
    for pi, (profile, panels) in enumerate(zip(profs, panels_by_row)):
        for ci, (img, cmap, vm) in enumerate(panels):
            ax = axes[pi][ci]
            im = ax.imshow(img, aspect="auto", origin="lower", cmap=cmap,
                           vmin=0, vmax=vm, interpolation="nearest")
            if pi == 0:
                ax.set_title(titles[ci])
            if ci == 0:
                ax.set_ylabel(f"{profile}\nRX")
            else:
                ax.set_yticklabels([])
            if pi == len(profs) - 1 and ci == 0:
                ax.set_xlabel("time sample")
        fig.colorbar(im, ax=axes[pi][5], fraction=0.05)

    fig.suptitle(
        f"{title_prefix}  {metric_label}={np.mean(drop_nrmses):.3f}  "
        f"prod_nrmse={np.mean(prod_nrmses):.3f}  kept_err={max(kept_errs):.2e}",
        fontsize=11,
    )
    return fig


def _panels(env_sparse, env_prod, env_pred, env_gt) -> list[tuple[np.ndarray, str, Optional[float]]]:
    vmax = env_gt.max()
    err_pred = np.abs(env_pred - env_gt)
    err_prod = np.abs(env_prod - env_gt)
    return [
        (env_sparse, "viridis", vmax),
        (env_prod, "viridis", vmax),
        (env_pred, "viridis", vmax),
        (env_gt, "viridis", vmax),
        (err_prod, "magma", None),
        (err_pred, "magma", None),
    ]


def _viz_single_angle(cfg, model, mask, release_root, split, num_frames, out_dir,
                      dt_us, seed, device):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = build_frame_rows(release_root, split, cfg.data.sources)
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["inspection_id"], r["clip_id"], r["frame_idx"])].append(r)
    keys = sorted(groups, key=lambda k: (-len(groups[k]), k))[:num_frames]

    mask_np = mask.reshape(-1).cpu().numpy()
    n_out = mask.shape[-1]

    for gi, key in enumerate(keys):
        inspection, clip, frame_idx = key
        profs = sorted(groups[key], key=lambda r: _PROFILE_ORDER.get(r["profile"], 9))
        fig, axes = plt.subplots(len(profs), 6, figsize=(19, 3.2 * len(profs)),
                                 squeeze=False, constrained_layout=True)
        drop_nrmses, prod_nrmses, kept_errs, panels_by_row = [], [], [], []

        for row in profs:
            frame = _load_frame(row, release_root)
            peak = float(np.abs(frame).max().clip(min=1e-12))
            iq = complex_frame_to_iq(frame).unsqueeze(0).to(device)
            iq = _maybe_scatter(iq, n_out)

            with torch.no_grad():
                sparse = iq * mask.view(1, 1, 1, -1)
                pred = model.reconstruct(sparse, mask)
                prod = _prod_fill(sparse, mask, dt_us)

            env_sparse = _env(sparse, peak)
            env_prod = _env(prod, peak)
            env_pred = _env(pred, peak)
            env_gt = _env(iq, peak)
            missing = mask_np < 0.5
            d, p, k = _row_metrics(env_pred, env_prod, env_gt, missing, cfg.data.task)
            drop_nrmses.append(d)
            prod_nrmses.append(p)
            kept_errs.append(k)
            panels_by_row.append(_panels(env_sparse, env_prod, env_pred, env_gt))

        _draw_figure(fig, axes, [r["profile"] for r in profs], panels_by_row,
                     drop_nrmses, prod_nrmses, kept_errs,
                     f"[{gi}] {inspection}  clip={clip}  frame={frame_idx}")
        path = out_dir / f"{split}_{inspection}_{clip}_f{frame_idx}.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        print(f"wrote {path}  pred={np.mean(drop_nrmses):.3f} prod={np.mean(prod_nrmses):.3f}")


def _viz_three_angle(cfg, model, mask, release_root, split, num_frames, out_dir,
                     dt_us, seed, device):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = build_3ch_frame_rows(release_root, split, cfg.data.sources, seed=seed)
    keys = sorted({(r["inspection_id"], r["clip_id"], r["frame_idx"]) for r in rows})
    keys = keys[:num_frames]

    mask_np = mask.reshape(-1).cpu().numpy()
    n_out = mask.shape[-1]
    row_by_key = {(r["inspection_id"], r["clip_id"], r["frame_idx"]): r for r in rows}

    for gi, key in enumerate(keys):
        row = row_by_key[key]
        inspection, clip, frame_idx = key

        angles = []
        peaks = []
        for shard_key in ("shard_path_zero", "shard_path_neg", "shard_path_pos"):
            frame = _load_frame(row, release_root, key=shard_key)
            peak = float(np.abs(frame).max().clip(min=1e-12))
            iq = complex_frame_to_iq(frame).unsqueeze(0).to(device)
            iq = _maybe_scatter(iq, n_out)
            angles.append(iq)
            peaks.append(peak)

        stack = torch.cat(angles, dim=1)                         # [1, 6, T, N]
        with torch.no_grad():
            sparse_stack = stack * mask.view(1, 1, 1, -1)
            pred_stack = model.reconstruct(sparse_stack, mask)

        fig, axes = plt.subplots(3, 6, figsize=(19, 9.6), squeeze=False,
                                 constrained_layout=True)
        drop_nrmses, prod_nrmses, kept_errs, panels_by_row = [], [], [], []

        for ai, label in enumerate(_ANGLE_LABELS):
            peak = peaks[ai]
            iq = angles[ai]
            sparse = sparse_stack[:, ai * 2:(ai + 1) * 2]
            pred = pred_stack[:, ai * 2:(ai + 1) * 2]
            with torch.no_grad():
                prod = _prod_fill(sparse, mask, dt_us)

            env_sparse = _env(sparse, peak)
            env_prod = _env(prod, peak)
            env_pred = _env(pred, peak)
            env_gt = _env(iq, peak)
            missing = mask_np < 0.5
            d, p, k = _row_metrics(env_pred, env_prod, env_gt, missing, cfg.data.task)
            drop_nrmses.append(d)
            prod_nrmses.append(p)
            kept_errs.append(k)
            panels_by_row.append(_panels(env_sparse, env_prod, env_pred, env_gt))

        label = "pred_vs_prod_odd" if cfg.data.task == "rx128_to_256" else "pred_nrmse"
        _draw_figure(fig, axes, list(_ANGLE_LABELS), panels_by_row,
                     drop_nrmses, prod_nrmses, kept_errs,
                     f"[{gi}] {inspection}  clip={clip}  frame={frame_idx}  (3-angle net)",
                     metric_label=label)
        path = out_dir / f"{split}_{inspection}_{clip}_f{frame_idx}.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        print(f"wrote {path}  {label}={np.mean(drop_nrmses):.3f} prod={np.mean(prod_nrmses):.3f}")


def main() -> int:
    args = parse_args()
    blob = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = Config.from_dict(blob["config"])
    if cfg.data.source not in ("deep_interp", "deep_interp_3ch"):
        raise SystemExit("this script only supports deep_interp and deep_interp_3ch checkpoints")

    set_seed(args.seed)
    device = resolve_device(cfg.runtime.device)
    model = build_model(cfg.mask, cfg.net, cfg.geometry).to(device)
    model.load_state_dict(blob["model"], strict=False)
    model.eval()
    if cfg.loss.cascade_ckpt or blob.get("stage2"):
        s2, m96 = load_stage2(cfg, device, blob.get("stage2"))
        if s2 is not None:
            bind_cascade(model, s2, m96)
    mask = _pin_eval_mask(model, cfg).to(device)

    release_root = Path(cfg.data.release_root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    common = dict(cfg=cfg, model=model, mask=mask, release_root=release_root,
                  split=args.split, num_frames=args.num_frames, out_dir=out_dir,
                  dt_us=args.dt_us, seed=args.seed, device=device)
    if cfg.data.source == "deep_interp_3ch":
        _viz_three_angle(**common)
    else:
        _viz_single_angle(**common)
    return 0


if __name__ == "__main__":
    sys.exit(main())
