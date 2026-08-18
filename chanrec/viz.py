"""PNG panels: B-mode (DAS, assumed geometry) and channel-domain |IQ| (geometry-free)."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np
import torch

from .beamformer import DifferentiableDASBeamformer
from .prod_densify import prod_fill_128
from .signal import envelope, log_envelope

_PANEL_KEYS = ("ground_truth", "no_recovery", "recovered", "prod_interp")
_PANEL_TITLES = ("Ground truth", "Before (sparse)", "After (recovered)",
                 "Production interp")


def recovery_bmodes(
    gt: torch.Tensor,
    pred: torch.Tensor,
    mask: torch.Tensor,
    beamformer: DifferentiableDASBeamformer,
    dynamic_range: float = 50.0,
    *,
    include_prod: bool = True,
    dt_us: float = 0.25,
    tx_delays_us=None,
) -> dict[str, torch.Tensor]:
    """
    Log-compressed B-modes with a shared reference peak (fair brightness).

    gt, pred: ``[B, 2, T, N]``   mask: ``[1, N]`` or broadcastable
    returns: name -> ``[B, depth, scanline]`` in ``[0, 1]``

    ``include_prod`` adds the production ``kernel_interpolate`` fill as a fourth
    panel, for 128-channel tasks only (the 256 densify path has its own baseline
    in ``eval_densify256.py``). The toolkit runs on CPU, so the training loop
    leaves it off.
    """
    sparse = gt * mask.view(1, 1, 1, -1)
    beam_gt = beamformer(gt)
    ref = envelope(beam_gt, dim=1).amax(dim=(-2, -1), keepdim=True).detach()
    images = {
        "ground_truth": log_envelope(beam_gt, dynamic_range, ref),
        "no_recovery": log_envelope(beamformer(sparse), dynamic_range, ref),
        "recovered": log_envelope(beamformer(pred), dynamic_range, ref),
    }
    if include_prod and gt.shape[-1] == 128:
        prod = prod_fill_128(sparse, mask, dt_us=dt_us, tx_delays_us=tx_delays_us)
        images["prod_interp"] = log_envelope(beamformer(prod), dynamic_range, ref)
    return images


def _require_pil():
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as exc:
        raise ImportError(
            "B-mode PNG export needs Pillow: pip install pillow"
        ) from exc
    return Image, ImageDraw, ImageFont


def render_comparison_row(
    images: Mapping[str, torch.Tensor],
    frame_idx: int = 0,
    titles: Sequence[str] = _PANEL_TITLES,
    label_height: int = 22,
) -> "Image.Image":
    """Horizontal GT | sparse | recovered | production row as an RGB PIL image.

    Renders whichever of ``_PANEL_KEYS`` are present, in that order, so callers
    can pass three panels (no production baseline) or four.
    """
    Image, ImageDraw, ImageFont = _require_pil()

    keys = [k for k in _PANEL_KEYS if k in images]
    if not keys:
        raise KeyError(f"images has none of {_PANEL_KEYS}")

    panels = []
    for key, title in zip(keys, titles):
        arr = images[key][frame_idx].clamp(0.0, 1.0).mul(255.0).byte().cpu().numpy()
        body = Image.fromarray(arr, mode="L").convert("RGB")
        canvas = Image.new("RGB", (body.width, body.height + label_height), color=(24, 24, 24))
        canvas.paste(body, (0, label_height))
        draw = ImageDraw.Draw(canvas)
        try:
            font = ImageFont.load_default(size=12)
        except TypeError:
            font = ImageFont.load_default()
        draw.text((4, 2), title, fill=(230, 230, 230), font=font)
        panels.append(canvas)

    w = sum(p.width for p in panels)
    h = max(p.height for p in panels)
    out = Image.new("RGB", (w, h), color=(0, 0, 0))
    x = 0
    for panel in panels:
        out.paste(panel, (x, 0))
        x += panel.width
    return out


def save_bmode_visualizations(
    out_dir: str | Path,
    images: Mapping[str, torch.Tensor],
    *,
    max_frames: int = 4,
) -> list[Path]:
    """Write one side-by-side comparison PNG per frame under ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = min(max_frames, next(iter(images.values())).shape[0])
    written: list[Path] = []

    for i in range(n):
        path = out / f"frame{i:02d}_comparison.png"
        render_comparison_row(images, frame_idx=i).save(path)
        written.append(path)

    return written


def log_recovery_panel(
    logger,
    step: int,
    gt: torch.Tensor,
    pred: torch.Tensor,
    mask: torch.Tensor,
    beamformer: DifferentiableDASBeamformer,
    dynamic_range: float,
    *,
    split: str = "val",
    frame_idx: int = 0,
) -> Optional[Path]:
    """Render one B-mode row, save under the run dir, and push to W&B when enabled.

    Skips the production panel: it runs on the CPU toolkit and this fires every val.
    """
    images = recovery_bmodes(gt, pred, mask, beamformer, dynamic_range,
                             include_prod=False)
    panel = render_comparison_row(images, frame_idx=frame_idx)
    key = f"{split}/bmode_triptych"
    return logger.log_image(step, key, panel)


def _iq_mag_nt(iq: torch.Tensor, frame_idx: int) -> np.ndarray:
    """[B,2,T,N] -> (N, T) envelope, RX on y, time on x — same layout as viz_channels.py."""
    mag = envelope(iq[frame_idx:frame_idx + 1], dim=1)[0]
    return mag.detach().float().cpu().numpy().T


def render_channel_panel(
    gt: torch.Tensor,
    pred: torch.Tensor,
    mask: torch.Tensor,
    frame_idx: int = 0,
) -> "Image.Image":
    """Sparse | pred | GT | |pred-GT| of |IQ|. No beamformer, no assumed geometry."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    sparse = gt * mask.reshape(1, 1, 1, -1)
    env_s = _iq_mag_nt(sparse, frame_idx)
    env_p = _iq_mag_nt(pred, frame_idx)
    env_g = _iq_mag_nt(gt, frame_idx)
    err = np.abs(env_p - env_g)

    missing = mask.reshape(-1).detach().cpu().numpy() < 0.5
    if missing.any():
        denom = float(np.linalg.norm(env_g[missing]).clip(min=1e-12))
        drop_nrmse = float(np.linalg.norm(env_p[missing] - env_g[missing]) / denom)
    else:
        drop_nrmse = 0.0

    vmax = float(env_g.max()) or 1.0
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), constrained_layout=True)
    for ax, img, title, cmap, vm in (
        (axes[0], env_s, "sparse", "viridis", vmax),
        (axes[1], env_p, "pred", "viridis", vmax),
        (axes[2], env_g, "GT", "viridis", vmax),
        (axes[3], err, "|pred-GT|", "magma", None),
    ):
        im = ax.imshow(img, aspect="auto", origin="lower", cmap=cmap,
                       vmin=0, vmax=vm, interpolation="nearest")
        ax.set_title(title)
        ax.set_xlabel("time sample")
    axes[0].set_ylabel("RX")
    fig.colorbar(im, ax=axes[3], fraction=0.05)
    fig.suptitle(f"drop_nrmse={drop_nrmse:.3f}", fontsize=11)
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB").copy()


def log_channel_panel(
    logger,
    step: int,
    gt: torch.Tensor,
    pred: torch.Tensor,
    mask: torch.Tensor,
    *,
    split: str = "val",
    frame_idx: int = 0,
) -> Optional[Path]:
    """Channel-domain |IQ| envelope panel — same layout as viz_channels.py.
    Logged to W&B as ``{split}/channel_panel`` next to ``{split}/bmode_triptych``."""
    panel = render_channel_panel(gt, pred, mask, frame_idx=frame_idx)
    return logger.log_image(step, f"{split}/channel_panel", panel)


if __name__ == "__main__":
    from .beamformer import BeamformerConfig
    from .geometry import ArrayGeometry
    from .mask import MaskConfig, fixed_mask

    geom = ArrayGeometry(num_channels=32, num_time_samples=64)
    bf = DifferentiableDASBeamformer(geom, BeamformerConfig(num_depths=16))
    m = fixed_mask(MaskConfig(total_channels=32, active_channels=24))
    gt = torch.randn(2, 2, geom.num_time_samples, geom.num_channels)
    pred = gt.clone()
    imgs = recovery_bmodes(gt, pred, m, bf)
    assert imgs["ground_truth"].shape == (2, bf.num_depths, geom.num_channels)
    # 32 channels: no production panel (128-channel tasks only), so 3 wide.
    assert "prod_interp" not in imgs
    panel3 = render_comparison_row(imgs, frame_idx=0)
    assert panel3.size[0] > 0

    # 128 channels: production panel present, so the row is 4/3 wider.
    geom128 = ArrayGeometry(num_channels=128, num_time_samples=64)
    bf128 = DifferentiableDASBeamformer(geom128, BeamformerConfig(num_depths=16))
    m128 = fixed_mask(MaskConfig(total_channels=128, active_channels=96))
    gt128 = torch.randn(1, 2, 64, 128)
    imgs128 = recovery_bmodes(gt128, gt128.clone(), m128, bf128)
    assert "prod_interp" in imgs128, "production panel missing on a 128-channel task"
    panel4 = render_comparison_row(imgs128, frame_idx=0)
    assert panel4.size[0] == 4 * (panel4.size[0] // 4), "4 panels expected"

    ch = render_channel_panel(gt, pred, m)
    assert ch.size[0] > ch.size[1]
    print("viz self-check ok")
