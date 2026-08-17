"""PNG panels: B-mode (DAS, assumed geometry) and channel-domain |IQ| (geometry-free)."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np
import torch

from .beamformer import DifferentiableDASBeamformer
from .signal import envelope, log_envelope

_PANEL_KEYS = ("ground_truth", "no_recovery", "recovered")
_PANEL_TITLES = ("Ground truth", "Before (sparse)", "After (recovered)")


def recovery_bmodes(
    gt: torch.Tensor,
    pred: torch.Tensor,
    mask: torch.Tensor,
    beamformer: DifferentiableDASBeamformer,
    dynamic_range: float = 50.0,
) -> dict[str, torch.Tensor]:
    """
    Log-compressed B-modes with a shared reference peak (fair brightness).

    gt, pred: ``[B, 2, T, N]``   mask: ``[1, N]`` or broadcastable
    returns: name -> ``[B, depth, scanline]`` in ``[0, 1]``
    """
    sparse = gt * mask.view(1, 1, 1, -1)
    beam_gt = beamformer(gt)
    ref = envelope(beam_gt, dim=1).amax(dim=(-2, -1), keepdim=True).detach()
    return {
        "ground_truth": log_envelope(beam_gt, dynamic_range, ref),
        "no_recovery": log_envelope(beamformer(sparse), dynamic_range, ref),
        "recovered": log_envelope(beamformer(pred), dynamic_range, ref),
    }


def _require_pil():
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as exc:
        raise ImportError(
            "B-mode PNG export needs Pillow: pip install pillow"
        ) from exc
    return Image, ImageDraw, ImageFont


def render_triptych(
    images: Mapping[str, torch.Tensor],
    frame_idx: int = 0,
    titles: Sequence[str] = _PANEL_TITLES,
    label_height: int = 22,
) -> "Image.Image":
    """Horizontal GT | before | after panel as an RGB PIL image."""
    Image, ImageDraw, ImageFont = _require_pil()

    panels = []
    for key, title in zip(_PANEL_KEYS, titles):
        if key not in images:
            raise KeyError(f"missing {key!r} in images")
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
    also_singles: bool = True,
) -> list[Path]:
    """Write triptych PNGs (and optional single-panel PNGs) under ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = min(max_frames, next(iter(images.values())).shape[0])
    written: list[Path] = []

    for i in range(n):
        path = out / f"frame{i:02d}_triptych.png"
        render_triptych(images, frame_idx=i).save(path)
        written.append(path)

    if also_singles and n > 0:
        Image, _, _ = _require_pil()
        for key in _PANEL_KEYS:
            arr = images[key][0].clamp(0.0, 1.0).mul(255.0).byte().cpu().numpy()
            path = out / f"{key}.png"
            Image.fromarray(arr, mode="L").save(path)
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
    """Render one B-mode triptych, save under the run dir, and push to W&B when enabled."""
    images = recovery_bmodes(gt, pred, mask, beamformer, dynamic_range)
    panel = render_triptych(images, frame_idx=frame_idx)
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
    panel = render_triptych(imgs, frame_idx=0)
    assert panel.size[0] > 0
    ch = render_channel_panel(gt, pred, m)
    assert ch.size[0] > ch.size[1]
    print("viz self-check ok")
