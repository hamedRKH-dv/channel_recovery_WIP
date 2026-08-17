"""Reusable network building blocks."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


def make_norm(kind: str, ch: int) -> nn.Module:
    """
    BatchNorm is deliberately not offered. RF amplitude decays by orders of magnitude with
    depth and the hard zero columns from the mask pollute the batch statistics, so its
    running estimates describe nothing physical.
    """
    if kind == "none":
        return nn.Identity()
    if kind == "group":
        return nn.GroupNorm(num_groups=min(8, ch), num_channels=ch)
    raise ValueError(f"unknown norm {kind!r}")


class ChannelPixelShuffle1D(nn.Module):
    """
    Zero-FLOP interleave along the channel (width) axis only.

        [B, C*r, T, W] -> [B, C, T, W*r],  out[b,c,t,w*r+j] = in[b, c*r+j, t, w]

    `nn.PixelShuffle` cannot do this: it only accepts an int factor and rescales height as
    well, which here would corrupt fast time.

    Feature map j of track w lands on physical channel w*r+j, so with r=4 each bottleneck
    track paints one 4-channel block -- the maps aligned with measured channels reproduce the
    measurement, the others synthesise the disabled ones.
    """

    def __init__(self, upscale_factor: int = 4):
        super().__init__()
        self.r = upscale_factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, w = x.shape
        if c % self.r:
            raise ValueError(f"channels {c} not divisible by upscale factor {self.r}")
        x = x.view(b, c // self.r, self.r, t, w)
        return x.permute(0, 1, 3, 4, 2).reshape(b, c // self.r, t, w * self.r)

    def extra_repr(self) -> str:
        return f"upscale_factor={self.r} (width axis only)"


class DilatedWavefrontBlock(nn.Module):
    """
    Stack of 3x3 convolutions with growing dilation, plus a residual path. Dilation d spans
    2d+1 channels, so 1 -> 2 -> 4 reaches 9 channels wide with no extra parameters, and the
    same reach in fast time follows the wavefront slope across the aperture.
    """

    def __init__(self, in_ch: int, out_ch: int, dilations: Sequence[int] = (1, 2, 4),
                 norm: str = "none", pad_mode: str = "replicate"):
        super().__init__()
        layers: list[nn.Module] = []
        ch = in_ch
        for d in dilations:
            layers += [
                nn.Conv2d(ch, out_ch, kernel_size=3, padding=d, dilation=d,
                          padding_mode=pad_mode),
                make_norm(norm, out_ch),
                nn.LeakyReLU(0.1, inplace=True),
            ]
            ch = out_ch
        self.body = nn.Sequential(*layers)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x) + self.skip(x)
