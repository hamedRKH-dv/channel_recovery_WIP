"""Xiao-style branched encoder-decoder (TUFFC 2024). No extra deps.

Input/output layout matches the rest of chanrec: [B, in_ch, T, N] -> [B, out_ch, T, N].
QC's branched net uses [B, 6, C, T]; the ops are the same, axes are swapped.

n_angles=1: one U-Net (the per-angle branch).
n_angles=3: shared encoder, fuse the three pooled codes, decode each angle (the paper).
Measured-channel lock is `dc_mode=replace` in reconstruct(), not duplicated here.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvBlock(nn.Module):
    def __init__(self, i: int, o: int, pad_mode: str = "replicate"):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1, padding_mode=pad_mode, bias=False),
            nn.GroupNorm(1, o),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(o, o, 3, padding=1, padding_mode=pad_mode, bias=False),
            nn.GroupNorm(1, o),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.skip = nn.Conv2d(i, o, 1) if i != o else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.skip(x)


def _match(a: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    if a.shape[-2:] == ref.shape[-2:]:
        return a
    return F.interpolate(a, size=ref.shape[-2:], mode="bilinear", align_corners=False)


class BranchedBody(nn.Module):
    def __init__(self, in_ch: int = 3, width: int = 48, pad_mode: str = "replicate",
                 out_ch: int = 2, n_angles: int = 1):
        super().__init__()
        if n_angles not in (1, 3):
            raise ValueError(f"branched n_angles must be 1 or 3, got {n_angles}")
        self.n_angles = n_angles
        self.iq = 2 * n_angles
        self.feed_mask = in_ch == self.iq + 1
        if out_ch != self.iq:
            raise ValueError(f"branched out_ch must be {self.iq}, got {out_ch}")
        w = width
        c1, c2, c3 = w, 2 * w, 4 * w
        stem_in = 3 if self.feed_mask else 2
        self.enc1 = _ConvBlock(stem_in, c1, pad_mode)
        self.pool1 = nn.AvgPool2d(2)
        self.enc2 = _ConvBlock(c1, c2, pad_mode)
        self.pool2 = nn.AvgPool2d(2)
        self.enc3 = _ConvBlock(c2, c3, pad_mode)
        if n_angles == 3:
            self.fuse = _ConvBlock(c3 * 3, c3, pad_mode)
        else:
            self.fuse = nn.Identity()
        self.bot = _ConvBlock(c3, c3, pad_mode)
        self.up2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.dec2 = _ConvBlock(c2 + c2, c2, pad_mode)
        self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.dec1 = _ConvBlock(c1 + c1, c1, pad_mode)
        self.head = nn.Conv2d(c1, 2, 1)

    def _encode(self, x: torch.Tensor):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        return e1, e2, e3

    def _decode(self, e1: torch.Tensor, e2: torch.Tensor, code: torch.Tensor) -> torch.Tensor:
        d2 = self.dec2(torch.cat([_match(self.up2(code), e2), e2], dim=1))
        d1 = self.dec1(torch.cat([_match(self.up1(d2), e1), e1], dim=1))
        return _match(self.head(d1), e1)

    def _angle_in(self, x: torch.Tensor, a: int) -> torch.Tensor:
        iq = x[:, 2 * a:2 * a + 2]
        if not self.feed_mask:
            return iq
        return torch.cat([iq, x[:, -1:]], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        enc = [self._encode(self._angle_in(x, a)) for a in range(self.n_angles)]
        codes = [e[2] for e in enc]
        fused = self.bot(self.fuse(torch.cat(codes, dim=1) if self.n_angles == 3 else codes[0]))
        outs = [self._decode(e[0], e[1], fused) for e in enc]
        return torch.cat(outs, dim=1)
