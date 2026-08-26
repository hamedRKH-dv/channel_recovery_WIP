"""Vendored model architectures + checkpoint loader."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .sampling import DENSIFY_TASKS, RECOVERY_TASKS, task_kind
    from .wcbadl import WCBADLBody
    from .branched import BranchedBody
except ImportError:
    from sampling import DENSIFY_TASKS, RECOVERY_TASKS, task_kind
    from wcbadl import WCBADLBody
    from branched import BranchedBody

CHECKPOINTS_DIR = Path(__file__).resolve().parent / "checkpoints"

KIT_MODEL_NAMES = frozenset({
    "wcbadl",
    "w_cbadl",
    "chanrec_branched",
    "per_angle",
    "perangle",
    "per_angle_unet",
    "branched",
    "branched_unet",
    "branched_multi_angle",
})


def read_cfg(run_dir: Path) -> dict[str, Any]:
    """Kit `config.json`, or a chanrec `config.yaml` (W-CBADL / chanrec branched)."""
    run_dir = Path(run_dir)
    cfg_path = run_dir / "config.json"
    if cfg_path.is_file():
        return json.loads(cfg_path.read_text(encoding="utf-8"))
    ypath = run_dir / "config.yaml"
    if not ypath.is_file():
        return {}
    try:
        import yaml
    except ImportError:
        return {}
    raw = yaml.safe_load(ypath.read_text(encoding="utf-8")) or {}
    net = raw.get("net") or {}
    geom = raw.get("geometry") or {}
    arch = str(net.get("arch", "")).lower()
    if arch in ("wcbadl", "w_cbadl"):
        model_name = "wcbadl"
    elif arch == "branched":
        model_name = "chanrec_branched"
    else:
        return {}
    keys = ("num_channels", "pitch", "c", "fs", "f0", "t0")
    return {
        "task_id": str((raw.get("data") or {}).get("task") or ""),
        "source_run": run_dir.name,
        "model": {
            "name": model_name,
            "n_angles": int(net.get("n_angles", 1)),
            "width": int(net.get("width", 48)),
            "feed_mask": bool(net.get("feed_mask", True)),
            "dc_mode": net.get("dc_mode", "replace"),
            "pad_mode": net.get("pad_mode", "replicate"),
            "prod_init": bool(net.get("prod_init", False)),
            "align_moveout": bool(net.get("align_moveout", False)),
            "wavelet_levels": int(net.get("wavelet_levels", 2)),
            "cascade": bool((raw.get("loss") or {}).get("cascade_ckpt")),
        },
        "geometry": {k: geom[k] for k in keys if k in geom},
    }


def is_kit_checkpoint(run_dir: Path) -> bool:
    """True when the folder is loadable by `load_checkpoint` (kit json or W-CBADL yaml)."""
    cfg = read_cfg(run_dir)
    return str((cfg.get("model") or {}).get("name", "")).lower() in KIT_MODEL_NAMES


def list_models(task: str | None = None) -> list[str]:
    out: list[str] = []
    if not CHECKPOINTS_DIR.is_dir():
        return out
    for d in sorted(CHECKPOINTS_DIR.iterdir()):
        if not d.is_dir() or not (d / "best.pt").is_file() or not (d / "config.json").is_file():
            continue
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        tid = str(cfg.get("task_id", ""))
        kind = task_kind(tid) if tid in DENSIFY_TASKS | RECOVERY_TASKS else None
        if task is None or kind == task:
            out.append(d.name)
    return out


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _mask_b1ct(mask: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    b, _, c, t = like.shape
    if mask.dim() == 1:
        m = mask.view(1, 1, c, 1).expand(b, 1, c, t)
    elif mask.dim() == 2:
        m = mask.view(b, 1, c, 1).expand(b, 1, c, t)
    else:
        m = mask
    return m.to(device=like.device, dtype=like.dtype)


class PerAngleUNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 6,
        out_channels: int = 6,
        base_channels: int = 48,
        identity_lock: bool = True,
        use_mask_channel: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.identity_lock = bool(identity_lock)
        self.use_mask_channel = bool(use_mask_channel)
        stem_in = 3 if self.use_mask_channel else 2
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8
        self.enc1 = ConvBlock(stem_in, c1)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(c1, c2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ConvBlock(c2, c3, dropout=dropout * 0.5)
        self.pool3 = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(c3, c4, dropout=dropout)
        self.up3 = nn.ConvTranspose2d(c4, c3, 2, stride=2)
        self.dec3 = ConvBlock(c4, c3, dropout=dropout * 0.5)
        self.up2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.dec2 = ConvBlock(c3, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.dec1 = ConvBlock(c2, c1)
        self.head = nn.Conv2d(c1, 2, kernel_size=1)

    def _forward_angle(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))
        d3 = self._match(self.up3(b), e3)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = self._match(self.up2(d3), e2)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self._match(self.up1(d2), e1)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self._match(self.head(d1), x)

    def forward(
        self,
        x: torch.Tensor,
        keep_mask: torch.Tensor | None = None,
        fill_mask: torch.Tensor | None = None,
        baseline: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _ = baseline
        if fill_mask is None and keep_mask is not None:
            fill_mask = 1.0 - keep_mask.to(dtype=x.dtype)
        outs = []
        for a in range(3):
            xa = x[:, 2 * a : 2 * a + 2]
            if self.use_mask_channel:
                m = _mask_b1ct(fill_mask, xa)
                xa_in = torch.cat([xa, m], dim=1)
            else:
                xa_in = xa
            ya = self._forward_angle(xa_in)
            if self.identity_lock and keep_mask is not None:
                mk = _mask_b1ct(keep_mask, ya)
                ya = ya * (1.0 - mk) + xa * mk
            outs.append(ya)
        return torch.cat(outs, dim=1)

    @staticmethod
    def _match(a: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        if a.shape[-2:] == ref.shape[-2:]:
            return a
        _, _, h, w = a.shape
        _, _, hr, wr = ref.shape
        a = a[..., : min(h, hr), : min(w, wr)]
        pad_h, pad_w = hr - a.shape[-2], wr - a.shape[-1]
        if pad_h or pad_w:
            a = F.pad(a, (0, pad_w, 0, pad_h))
        return a


class BranchedMultiAngleUNet(nn.Module):
    """Shared-encoder branched U-Net for 64/96→128 recovery (I/Q × 3 angles)."""

    def __init__(
        self,
        in_channels: int = 6,
        out_channels: int = 6,
        base_channels: int = 48,
        identity_lock: bool = True,
        dropout: float = 0.1,
        use_gate: bool = False,
        use_mask_channel: bool = False,
    ) -> None:
        super().__init__()
        _ = in_channels, use_gate
        if out_channels != 6:
            raise ValueError("BranchedMultiAngleUNet expects out_channels=6")
        self.identity_lock = bool(identity_lock)
        self.use_mask_channel = bool(use_mask_channel)
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8
        enc_in = 3 if self.use_mask_channel else 2
        self.enc1 = ConvBlock(enc_in, c1)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(c1, c2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ConvBlock(c2, c3, dropout=dropout * 0.5)
        self.pool3 = nn.MaxPool2d(2)
        self.fuse = ConvBlock(c3 * 3, c4, dropout=dropout)
        self.bottleneck = ConvBlock(c4, c4, dropout=dropout)
        self.up3 = nn.ConvTranspose2d(c4, c3, 2, stride=2)
        self.dec3 = ConvBlock(c3 * 2 + c3, c3, dropout=dropout * 0.5)
        self.up2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.dec2 = ConvBlock(c2 * 2, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.dec1 = ConvBlock(c1 * 2, c1)
        self.head = nn.Conv2d(c1, 2, kernel_size=1)
        self.fuse_to_e3 = nn.Conv2d(c4, c3, 1)

    def _encode_angle(self, x: torch.Tensor):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        return e1, e2, e3, self.pool3(e3)

    def _decode_angle(
        self,
        e1: torch.Tensor,
        e2: torch.Tensor,
        e3: torch.Tensor,
        fused: torch.Tensor,
        fuse_e3: torch.Tensor,
    ) -> torch.Tensor:
        d3 = self._match(self.up3(fused), e3)
        fe = self._match(fuse_e3, e3)
        d3 = self.dec3(torch.cat([d3, e3, fe], dim=1))
        d2 = self._match(self.up2(d3), e2)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self._match(self.up1(d2), e1)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.head(d1)

    def forward(
        self,
        x: torch.Tensor,
        keep_mask: torch.Tensor | None = None,
        fill_mask: torch.Tensor | None = None,
        baseline: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _ = baseline, fill_mask
        if x.shape[1] != 6:
            raise ValueError(f"expected [B,6,C,T], got {tuple(x.shape)}")
        if self.use_mask_channel:
            if keep_mask is None:
                raise ValueError("use_mask_channel=True requires keep_mask")
            m = _mask_b1ct(keep_mask, x)
            angles = [
                torch.cat([x[:, 0:2], m], dim=1),
                torch.cat([x[:, 2:4], m], dim=1),
                torch.cat([x[:, 4:6], m], dim=1),
            ]
        else:
            angles = [x[:, 0:2], x[:, 2:4], x[:, 4:6]]
        enc = [self._encode_angle(a) for a in angles]
        pooled = torch.cat([e[3] for e in enc], dim=1)
        fused = self.bottleneck(self.fuse(pooled))
        fuse_e3 = self.fuse_to_e3(fused)
        outs = [self._match(self._decode_angle(*e[:3], fused, fuse_e3), x) for e in enc]
        y = torch.cat(outs, dim=1)
        if self.identity_lock and keep_mask is not None:
            mk = _mask_b1ct(keep_mask, y)
            y = y * (1.0 - mk) + x * mk
        return y

    @staticmethod
    def _match(a: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        if a.shape[-2:] == ref.shape[-2:]:
            return a
        _, _, h, w = a.shape
        _, _, hr, wr = ref.shape
        a = a[..., : min(h, hr), : min(w, wr)]
        pad_h, pad_w = hr - a.shape[-2], wr - a.shape[-1]
        if pad_h or pad_w:
            a = F.pad(a, (0, pad_w, 0, pad_h))
        return a


def _fill_prod_odds(sparse_iq: torch.Tensor) -> torch.Tensor:
    """Linear-interp odd slots from adjacent evens. Zero-delay prod_linear_densify_256."""
    evens = sparse_iq[..., 0::2]
    right = F.pad(evens[..., 1:], (0, 1, 0, 0), mode="replicate")
    filled = sparse_iq.clone()
    filled[..., 1::2] = 0.5 * (evens + right)
    return filled


def _rotate_iq(iq: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
               inverse: bool = False) -> torch.Tensor:
    """Multiply [B,2,T,N] analytic I/Q by exp(+i*phi), or exp(-i*phi) when `inverse`."""
    s = -sin if inverse else sin
    c, s = cos.to(iq.dtype), s.to(iq.dtype)
    i, q = iq[:, 0:1], iq[:, 1:2]
    return torch.cat([i * c - q * s, i * s + q * c], dim=1)


class WCBADLAdapter(nn.Module):
    """
    chanrec's W-CBADL recovery net behind the QC contract.

    QC hands us ``[B, 6, C, T]`` plus a keep mask; chanrec works in ``[B, 2*n_angles, T, C]``.
    Single-angle checkpoints run Zero/Neg/Pos independently, three-angle checkpoints fuse
    them in one pass -- see the README before comparing a single-angle model on TT/LL.
    """

    def __init__(self, cfg: dict[str, Any], geometry: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.n_angles = int(cfg.get("n_angles", 1))
        if self.n_angles not in (1, 3):
            raise ValueError(f"n_angles must be 1 or 3, got {self.n_angles}")
        self.feed_mask = bool(cfg.get("feed_mask", True))
        self.dc_mode = str(cfg.get("dc_mode", "replace"))
        self.prod_init = bool(cfg.get("prod_init", False))
        self.cascade = bool(cfg.get("cascade", False))
        self.align_moveout = bool(cfg.get("align_moveout", False))
        if self.align_moveout:
            if self.n_angles != 1:
                raise ValueError("align_moveout is single-angle only")
            missing = {"pitch", "c", "fs", "f0", "t0"} - set(geometry or {})
            if missing:
                raise ValueError(f"align_moveout=true needs geometry keys {sorted(missing)}")
        self.geometry = dict(geometry or {})
        n_iq = 2 * self.n_angles
        in_ch = n_iq + 1 if self.feed_mask else n_iq
        arch = str(cfg.get("name", "wcbadl")).lower()
        if arch == "chanrec_branched":
            self.body = BranchedBody(
                in_ch,
                int(cfg.get("width", 48)),
                str(cfg.get("pad_mode", "replicate")),
                out_ch=n_iq,
                n_angles=self.n_angles,
            )
            self.stage2 = None
        else:
            levels = int(cfg.get("wavelet_levels", 2))
            body_kw = dict(
                width=int(cfg.get("width", 48)),
                pad_mode=str(cfg.get("pad_mode", "replicate")),
                out_ch=n_iq,
                levels=levels,
            )
            self.body = WCBADLBody(in_ch, **body_kw)
            self.stage2 = None
            if self.cascade:
                if self.n_angles != 1:
                    raise ValueError("cascade is single-angle only")
                self.stage2 = WCBADLBody(in_ch, **body_kw)

    def _planes(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Moveout (cos, sin) rebuilt at the clip's own T -- training's 204 does not apply."""
        g = self.geometry
        t, n = x.shape[-2], x.shape[-1]
        tt = torch.arange(t, device=x.device, dtype=torch.float32)
        z = ((float(g["t0"]) + tt / float(g["fs"])) * float(g["c"]) / 2.0).clamp_min(1e-6).view(-1, 1)
        idx = torch.arange(n, device=x.device, dtype=torch.float32)
        pos = ((idx - (n - 1) / 2.0) * float(g["pitch"])).view(1, -1)
        tau = (torch.sqrt(z * z + pos * pos) - z) / float(g["c"])
        phi = 2.0 * math.pi * float(g["f0"]) * tau
        return torch.cos(phi)[None, None], torch.sin(phi)[None, None]

    def _run_body(self, sparse: torch.Tensor, mask: torch.Tensor, body: nn.Module,
                  prod_init: bool) -> torch.Tensor:
        if prod_init and float(mask[0::2].mean()) > 0.5 and float(mask[1::2].mean()) < 0.5:
            sparse = _fill_prod_odds(sparse)
        x = sparse
        cos = sin = None
        if self.align_moveout:
            cos, sin = self._planes(sparse)
            x = _rotate_iq(x, cos, sin)
        if self.feed_mask:
            b, _, t, n = x.shape
            x = torch.cat([x, mask.view(1, 1, 1, n).expand(b, 1, t, n).to(x.dtype)], dim=1)
        out = body(x)
        if cos is not None:
            out = _rotate_iq(out, cos, sin, inverse=True)
        m = mask.view(1, 1, 1, -1).to(out.dtype)
        if self.dc_mode == "replace":
            return sparse + (1.0 - m) * out
        if self.dc_mode == "residual":
            return out + sparse
        if self.dc_mode == "none":
            return out
        raise ValueError(f"unknown dc_mode {self.dc_mode!r}")

    def _reconstruct(self, sparse: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        pred = self._run_body(sparse, mask, self.body, self.prod_init)
        if self.stage2 is None:
            return pred
        m96 = torch.ones(pred.shape[-1], device=pred.device, dtype=pred.dtype)
        m96[3::4] = 0.0
        return self._run_body(pred * m96.view(1, 1, 1, -1), m96, self.stage2, False)

    def forward(
        self,
        x: torch.Tensor,
        keep_mask: torch.Tensor | None = None,
        fill_mask: torch.Tensor | None = None,
        baseline: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _ = fill_mask, baseline
        if keep_mask is None:
            raise ValueError("W-CBADL models require keep_mask")
        if x.shape[1] != 6:
            raise ValueError(f"expected [B,6,C,T], got {tuple(x.shape)}")
        mask = keep_mask.reshape(-1).to(device=x.device, dtype=x.dtype)
        xt = x.permute(0, 1, 3, 2)                      # [B,6,C,T] -> [B,6,T,C]
        if self.n_angles == 3:
            y = self._reconstruct(xt, mask)
        else:
            y = torch.cat([self._reconstruct(xt[:, 2 * a:2 * a + 2], mask) for a in range(3)], dim=1)
        return y.permute(0, 1, 3, 2)


def build_model(cfg: dict[str, Any], geometry: dict[str, Any] | None = None) -> nn.Module:
    name = str(cfg.get("name", "")).lower()
    if name in ("wcbadl", "w_cbadl", "chanrec_branched"):
        return WCBADLAdapter(cfg, geometry)
    if name in ("per_angle", "perangle", "per_angle_unet"):
        return PerAngleUNet(
            in_channels=int(cfg.get("in_channels", 6)),
            out_channels=int(cfg.get("out_channels", 6)),
            base_channels=int(cfg.get("base_channels", 48)),
            identity_lock=bool(cfg.get("identity_lock", True)),
            use_mask_channel=bool(cfg.get("use_mask_channel", True)),
            dropout=float(cfg.get("dropout", 0.1)),
        )
    if name in ("branched", "branched_unet", "branched_multi_angle"):
        return BranchedMultiAngleUNet(
            in_channels=int(cfg.get("in_channels", 6)),
            out_channels=int(cfg.get("out_channels", 6)),
            base_channels=int(cfg.get("base_channels", 48)),
            identity_lock=bool(cfg.get("identity_lock", True)),
            dropout=float(cfg.get("dropout", 0.15)),
            use_gate=bool(cfg.get("use_gate", False)),
            use_mask_channel=bool(cfg.get("use_mask_channel", False)),
        )
    raise ValueError(f"Unknown model name: {name}")


def attach_tx_timing(model: nn.Module, tx_timing: dict[str, Any] | None, *, reverse: bool | None = None) -> None:
    if tx_timing is None or not hasattr(model, "set_tx_timing"):
        return
    model.set_tx_timing(tx_timing, reverse=reverse)


def load_tx_timing(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    z = np.load(p, allow_pickle=False)
    element_ids = np.asarray(z["element_ids"], dtype=np.int64).reshape(-1)
    tx_us = np.asarray(z["tx_us"], dtype=np.float64)
    dt_us = np.asarray(z["dt_us"], dtype=np.float64).reshape(-1)
    reverse = bool(int(np.asarray(z["reverse"]).reshape(())))
    n_elements = int(np.asarray(z["n_elements"]).reshape(())) if "n_elements" in z else int(tx_us.shape[-1])
    if tx_us.ndim == 1:
        tx_us = np.stack([tx_us, tx_us, tx_us], axis=0)
    if dt_us.size == 1:
        dt_us = np.full(3, float(dt_us[0]), dtype=np.float64)
    return {
        "element_ids": element_ids,
        "tx_us": tx_us,
        "dt_us": dt_us,
        "reverse": reverse,
        "n_elements": n_elements,
    }


def load_checkpoint(model_dir: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    ckpt_path = model_dir / "best.pt"
    cfg = read_cfg(model_dir)
    model = build_model(dict(cfg.get("model") or {}), cfg.get("geometry"))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model"]
    if isinstance(model, WCBADLAdapter):
        # chanrec checkpoints also carry mask_layer/align buffers; the QC harness owns both.
        state = {k: v for k, v in state.items() if k.startswith("body.")}
        if not state:
            raise ValueError(f"{ckpt_path}: no body.* weights -- not a W-CBADL checkpoint")
        model.load_state_dict(state, strict=False)
        if getattr(model, "stage2", None) is not None:
            s2 = ckpt.get("stage2") or {}
            s2body = {k[5:]: v for k, v in s2.items() if k.startswith("body.")}
            if not s2body:
                raise ValueError(f"{ckpt_path}: cascade=true but no stage2 body.* weights")
            model.stage2.load_state_dict(s2body, strict=True)
    else:
        model.load_state_dict(state)
    model.eval()
    return model.to(device), cfg
