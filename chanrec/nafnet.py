"""NAFNet-lite body (Chen et al., ECCV 2022). No extra deps.

Same contract as WCBADLBody: [B,in_ch,T,N] -> [B,out_ch,T,N]. Two down levels so T=204
does not starve. SimpleGate + channel attention; no transformers.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class NAFBlock(nn.Module):
    def __init__(self, ch: int, pad_mode: str = "replicate"):
        super().__init__()
        self.norm = nn.GroupNorm(1, ch)
        self.conv1 = nn.Conv2d(ch, ch * 2, 1)
        self.dw = nn.Conv2d(ch * 2, ch * 2, 3, padding=1, groups=ch * 2,
                            padding_mode=pad_mode)
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(ch, ch, 1))
        self.conv2 = nn.Conv2d(ch, ch, 1)
        self.gamma = nn.Parameter(torch.zeros(1, ch, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.dw(self.conv1(self.norm(x)))
        a, b = y.chunk(2, dim=1)
        y = a * b
        y = self.conv2(y * self.sca(y))
        return x + y * self.gamma


def _match(a: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    if a.shape[-2:] != ref.shape[-2:]:
        a = F.interpolate(a, size=ref.shape[-2:], mode="bilinear", align_corners=False)
    return a


class NAFNetBody(nn.Module):
    def __init__(self, in_ch: int = 3, width: int = 48, pad_mode: str = "replicate",
                 out_ch: int = 2):
        super().__init__()
        w = width
        self.stem = nn.Conv2d(in_ch, w, 3, padding=1, padding_mode=pad_mode)
        self.enc0 = nn.Sequential(NAFBlock(w, pad_mode), NAFBlock(w, pad_mode))
        self.down1 = nn.Conv2d(w, 2 * w, 4, stride=2, padding=1)
        self.enc1 = nn.Sequential(NAFBlock(2 * w, pad_mode), NAFBlock(2 * w, pad_mode))
        self.down2 = nn.Conv2d(2 * w, 4 * w, 4, stride=2, padding=1)
        self.bot = nn.Sequential(NAFBlock(4 * w, pad_mode), NAFBlock(4 * w, pad_mode))
        self.up1 = nn.ConvTranspose2d(4 * w, 2 * w, 2, stride=2)
        self.mix1 = nn.Conv2d(4 * w, 2 * w, 1)
        self.dec1 = nn.Sequential(NAFBlock(2 * w, pad_mode), NAFBlock(2 * w, pad_mode))
        self.up0 = nn.ConvTranspose2d(2 * w, w, 2, stride=2)
        self.mix0 = nn.Conv2d(2 * w, w, 1)
        self.dec0 = nn.Sequential(NAFBlock(w, pad_mode), NAFBlock(w, pad_mode))
        self.head = nn.Conv2d(w, out_ch, 3, padding=1, padding_mode=pad_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e0 = self.enc0(self.stem(x))
        e1 = self.enc1(self.down1(e0))
        b = self.bot(self.down2(e1))
        d1 = self.dec1(self.mix1(torch.cat([_match(self.up1(b), e1), e1], dim=1)))
        d0 = self.dec0(self.mix0(torch.cat([_match(self.up0(d1), e0), e0], dim=1)))
        return self.head(d0)
