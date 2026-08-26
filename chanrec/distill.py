"""Frozen QC teacher for knowledge distillation.

Response-based KD (Hinton et al. 2015), output-level only — student (Haar W-CBADL) and
teachers (BN U-Nets) do not share a feature space, so FitNets matching is not used.

Amplitude / phase split (Oppenheim & Lim 1981): distill envelope; IQ is an optional knob.
Teachers win on envelope; student already owns phase/coherence.

QC inference scale (must match or frozen BN sees the wrong amplitude):
  recovery  — rms(full 128 GT), then zero holes
  densify   — rms(packed 128), apply to the 256 grid (odds already 0)
When missing-slot energy is ~0, this wrapper uses rms(kept) so the two coincide.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

_EPS = 1e-12
_KIT = frozenset({
    "branched", "branched_unet", "branched_multi_angle",
    "per_angle", "perangle", "per_angle_unet",
})


class KitTeacher(nn.Module):
    """QC kit model in chanrec's [B, 2A, T, N] layout. Frozen, fp32, no_grad."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.model.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, iq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        iq   : [B, 6, T, N]  full GT (recovery) or even-scattered 256 (densify)
        mask : [N] or [1, N]
        """
        b, _, t, n = iq.shape
        keep = mask.to(dtype=iq.dtype, device=iq.device).reshape(1, 1, 1, n)
        scales = _data_rms(iq)
        x_qc = (iq / scales.view(b, 1, 1, 1) * keep).permute(0, 1, 3, 2).contiguous()
        with torch.autocast(x_qc.device.type, enabled=False):
            out_qc = self.model(x_qc.float(), keep_mask=keep.reshape(-1))
        return (out_qc.to(iq.dtype).permute(0, 1, 3, 2) * scales.view(b, 1, 1, 1)).detach()


# ponytail: name kept so existing tests/imports do not churn
BranchedTeacher = KitTeacher


def _data_rms(iq: torch.Tensor) -> torch.Tensor:
    """Per-frame RMS over channels that carry data.

    Reduces to QC's scale in both regimes without needing to know which one we are in:
      recovery — all 128 channels populated -> rms(full frame)
      densify  — only the 128 evens populated on a 256 grid -> rms(packed 128)
    Keying off the live keep mask instead would break under mask_policy=hide_evens: the
    32 hidden evens still carry GT, so the frame would not look "already zeroed" and the
    scale would fall back to the zero-padded rms, low by exactly sqrt(2) on the 256 grid.
    """
    b, c, t, _ = iq.shape
    ch_e = iq.pow(2).sum(dim=(1, 2))                     # [B, N] energy per channel
    live = (ch_e > 0).to(iq.dtype)
    n_live = live.sum(dim=1).clamp_min(1.0)
    return ((ch_e * live).sum(dim=1) / (n_live * c * t)).sqrt().clamp_min(_EPS)


def load_teacher(ckpt_dir: str | Path, device: torch.device) -> KitTeacher:
    ckpt_dir = Path(ckpt_dir)
    cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    model_cfg = cfg.get("model", {})
    name = str(model_cfg.get("name", "")).lower()
    if name not in _KIT:
        raise ValueError(f"teacher_ckpt model.name={name!r} is not a kit teacher ({sorted(_KIT)})")

    root = Path(__file__).resolve().parent.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from inference_qc.models import build_model  # noqa: PLC0415

    model = build_model(model_cfg)
    blob = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(blob["model"])
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"teacher: {name} ({n_params:.1f} M params) task={cfg.get('task_id', '?')} from {ckpt_dir}")
    return KitTeacher(model).to(device)
