"""Differentiable plane-wave delay-and-sum beamformer."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometry import ArrayGeometry

EPS = 1e-12


@dataclass
class BeamformerConfig:
    num_depths: int = 128
    f_number: float = 1.5
    apod: str = "hann"             # "hann" | "rect"
    z_min: Optional[float] = None
    z_max: Optional[float] = None
    scanline_chunk: Optional[int] = None   # trade peak memory for a Python loop


class DifferentiableDASBeamformer(nn.Module):
    """
    Plane-wave delay-and-sum written entirely with `F.grid_sample`, so gradients flow from the
    B-mode image back through the delays into the reconstruction network and the mask.

    Geometry is data-independent, so the sampling grid and apodisation are precomputed once as
    buffers; a forward pass is a single `grid_sample` plus a weighted channel sum. I and Q
    share the delays and are beamformed together, so the output stays analytic and the
    envelope is exact rather than a rectified approximation.

    Memory: the grid buffer is D*S*N*2 floats and apodisation D*S*N. At D=128, S=N=128 that is
    ~25 MB total, which is fine; raise `scanline_chunk` if you push D or S much higher.

    Output: [B, 2, num_depths, num_scanlines].
    """

    def __init__(self, geom: ArrayGeometry, cfg: Optional[BeamformerConfig] = None,
                 scanline_x: Optional[torch.Tensor] = None):
        super().__init__()
        cfg = cfg or BeamformerConfig()
        self.geom = geom
        self.cfg = cfg
        self.num_depths = cfg.num_depths
        self.f_number = cfg.f_number
        self.scanline_chunk = cfg.scanline_chunk

        x_el = geom.element_positions()
        x_sl = x_el.clone() if scanline_x is None else scanline_x.to(torch.float32)
        z_min = 1e-3 if cfg.z_min is None else cfg.z_min
        z_max = geom.max_depth * 0.95 if cfg.z_max is None else cfg.z_max
        z = torch.linspace(z_min, z_max, cfg.num_depths)

        d, s, n = cfg.num_depths, x_sl.numel(), geom.num_channels
        zz, xs, xn = z.view(d, 1, 1), x_sl.view(1, s, 1), x_el.view(1, 1, n)

        t_tx = (xs * math.sin(geom.tx_angle) + zz * math.cos(geom.tx_angle)) / geom.c
        t_rx = torch.sqrt(zz.pow(2) + (xs - xn).pow(2)) / geom.c
        sample_idx = (t_tx + t_rx - geom.t0) * geom.fs           # [D,S,N]

        gy = sample_idx / (geom.num_time_samples - 1) * 2.0 - 1.0
        gx = torch.arange(n, dtype=torch.float32) / (n - 1) * 2.0 - 1.0
        gx = gx.view(1, 1, n).expand(d, s, n)
        self.register_buffer("grid", torch.stack([gx, gy], dim=-1))   # [D,S,N,2]

        # f-number dynamic aperture: only elements inside |x_s - x_n| <= z/(2F) contribute,
        # tapered to suppress the rectangular-aperture side lobes that would otherwise
        # dominate the beamformed loss.
        half_ap = (zz / (2.0 * cfg.f_number)).clamp_min(1e-6)
        r = ((xs - xn).abs() / half_ap).clamp(max=1.0)
        if cfg.apod == "hann":
            wgt = 0.5 + 0.5 * torch.cos(math.pi * r)
        elif cfg.apod == "rect":
            wgt = (r < 1.0).to(torch.float32)
        else:
            raise ValueError(f"unknown apod {cfg.apod!r}")
        wgt = wgt * ((xs - xn).abs() <= half_ap).to(wgt.dtype)
        wgt = wgt / wgt.sum(dim=-1, keepdim=True).clamp_min(EPS)
        self.register_buffer("apod", wgt)                              # [D,S,N]
        self.register_buffer("z_axis", z)
        self.register_buffer("x_axis", x_sl)

    def forward(self, iq: torch.Tensor) -> torch.Tensor:
        b, ch, t, n = iq.shape
        if t != self.geom.num_time_samples or n != self.geom.num_channels:
            raise ValueError(
                f"expected [B,{ch},{self.geom.num_time_samples},{self.geom.num_channels}], "
                f"got {tuple(iq.shape)}"
            )
        s = self.grid.shape[1]
        step = self.scanline_chunk or s
        out = []
        for lo in range(0, s, step):
            hi = min(lo + step, s)
            g = self.grid[:, lo:hi].reshape(1, self.num_depths, (hi - lo) * n, 2)
            sampled = F.grid_sample(iq, g.expand(b, -1, -1, -1).to(iq.dtype), mode="bilinear",
                                    padding_mode="zeros", align_corners=True)
            sampled = sampled.view(b, ch, self.num_depths, hi - lo, n)
            out.append((sampled * self.apod[:, lo:hi].to(sampled.dtype)).sum(dim=-1))
        return torch.cat(out, dim=-1)
