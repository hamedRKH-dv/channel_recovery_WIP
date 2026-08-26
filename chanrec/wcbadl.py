"""
W-CBADL-style backbone: Haar wavelet U-Net + CBAM (Wang et al., AI Geosciences 2022).

No new deps. Haar DWT/IWT are fixed linear ops (not learnable filters). Two down levels fit
the Immersion UT frame (T=204, N=128) without cropping. The rest of the harness -- mask,
losses, metrics, data consistency -- is unchanged; only the inpainting body swaps in.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def haar_dwt2d(x: torch.Tensor) -> torch.Tensor:
    """[B,C,H,W] -> [B,4C,H/2,W/2]. Pads +1 if H or W is odd."""
    if x.shape[-2] % 2 or x.shape[-1] % 2:
        x = F.pad(x, (0, x.shape[-1] % 2, 0, x.shape[-2] % 2), mode="replicate")
    er, or_ = x[..., 0::2, :], x[..., 1::2, :]
    ee, eo = er[..., :, 0::2], er[..., :, 1::2]
    oe, oo = or_[..., :, 0::2], or_[..., :, 1::2]
    ll = (ee + eo + oe + oo) * 0.5
    lh = (ee - eo + oe - oo) * 0.5
    hl = (ee + eo - oe - oo) * 0.5
    hh = (ee - eo - oe + oo) * 0.5
    return torch.cat([ll, lh, hl, hh], dim=1)


def haar_iwt2d(y: torch.Tensor, size: tuple[int, int] | None = None) -> torch.Tensor:
    """[B,4C,H,W] -> [B,C,2H,2W], optionally cropped to `size`=(H,W)."""
    c = y.shape[1] // 4
    ll, lh, hl, hh = y[:, :c], y[:, c:2 * c], y[:, 2 * c:3 * c], y[:, 3 * c:]
    ee = (ll + lh + hl + hh) * 0.5
    eo = (ll - lh + hl - hh) * 0.5
    oe = (ll + lh - hl - hh) * 0.5
    oo = (ll - lh - hl + hh) * 0.5
    b, _, h, w = ll.shape
    out = y.new_zeros(b, c, h * 2, w * 2)
    out[..., 0::2, 0::2] = ee
    out[..., 0::2, 1::2] = eo
    out[..., 1::2, 0::2] = oe
    out[..., 1::2, 1::2] = oo
    if size is not None:
        out = out[..., : size[0], : size[1]]
    return out


class CBAM(nn.Module):
    """Channel then spatial attention (Woo et al.)."""

    def __init__(self, ch: int, reduction: int = 8):
        super().__init__()
        mid = max(ch // reduction, 4)
        self.mlp = nn.Sequential(
            nn.Conv2d(ch, mid, 1, bias=False),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(mid, ch, 1, bias=False),
        )
        self.spatial = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ca = torch.sigmoid(self.mlp(x.mean((2, 3), keepdim=True)) +
                           self.mlp(x.amax((2, 3), keepdim=True)))
        x = x * ca
        sa = torch.sigmoid(self.spatial(torch.cat(
            [x.mean(1, keepdim=True), x.amax(1, keepdim=True)], dim=1)))
        return x * sa


class _ConvBlock(nn.Module):
    def __init__(self, i: int, o: int, pad_mode: str = "replicate"):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1, padding_mode=pad_mode),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(o, o, 3, padding=1, padding_mode=pad_mode),
            nn.LeakyReLU(0.1, inplace=True),
            CBAM(o),
        )
        self.skip = nn.Conv2d(i, o, 1) if i != o else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x) + self.skip(x)


class WCBADLBody(nn.Module):
    """
    Wavelet U-Net. Input [B,in_ch,T,N] -> [B,out_ch,T,N].

    ``levels=2`` is the shipped body (T=204 fits without starving time). ``levels=3`` adds
    one coarser scale so the student can hold more of the teacher's envelope. Matching
    names/shapes (enc0, enc1, up1, dec1, up0, dec0, head) still ``--init-from`` a 2-level
    ckpt; new ``enc2`` / ``bot`` / ``up2`` / ``dec2`` start random.

    ``out_ch`` is 2 for single-angle and 2*n_angles when several steering angles are fused
    in one pass.
    """

    def __init__(self, in_ch: int = 3, width: int = 48, pad_mode: str = "replicate",
                 out_ch: int = 2, levels: int = 2):
        super().__init__()
        if levels not in (2, 3):
            raise ValueError(f"WCBADLBody levels must be 2 or 3, got {levels}")
        self.levels = levels
        w = width
        self.enc0 = _ConvBlock(in_ch, w, pad_mode)            # -> w
        self.enc1 = _ConvBlock(4 * w, 2 * w, pad_mode)        # DWT(e0)=4w -> 2w
        if levels == 2:
            self.enc2 = None
            self.bot = _ConvBlock(8 * w, 4 * w, pad_mode)     # DWT(e1)=8w -> 4w
            self.up2 = None
            self.dec2 = None
            self.up1 = nn.Conv2d(4 * w, 4 * (2 * w), 1)       # -> IWT 2w, + e1 2w = 4w
        else:
            self.enc2 = _ConvBlock(8 * w, 4 * w, pad_mode)    # DWT(e1)=8w -> 4w
            self.bot = _ConvBlock(16 * w, 8 * w, pad_mode)    # DWT(e2)=16w -> 8w
            self.up2 = nn.Conv2d(8 * w, 4 * (4 * w), 1)       # -> IWT 4w, + e2 4w = 8w
            self.dec2 = _ConvBlock(8 * w, 4 * w, pad_mode)
            self.up1 = nn.Conv2d(4 * w, 4 * (2 * w), 1)
        self.dec1 = _ConvBlock(4 * w, 2 * w, pad_mode)
        self.up0 = nn.Conv2d(2 * w, 4 * w, 1)                 # -> IWT w, + e0 w = 2w
        self.dec0 = _ConvBlock(2 * w, w, pad_mode)
        self.head = nn.Conv2d(w, out_ch, 3, padding=1, padding_mode=pad_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e0 = self.enc0(x)
        e1 = self.enc1(haar_dwt2d(e0))
        if self.levels == 2:
            b = self.bot(haar_dwt2d(e1))
            d1 = self.dec1(torch.cat([haar_iwt2d(self.up1(b), e1.shape[-2:]), e1], dim=1))
        else:
            e2 = self.enc2(haar_dwt2d(e1))
            b = self.bot(haar_dwt2d(e2))
            d2 = self.dec2(torch.cat([haar_iwt2d(self.up2(b), e2.shape[-2:]), e2], dim=1))
            d1 = self.dec1(torch.cat([haar_iwt2d(self.up1(d2), e1.shape[-2:]), e1], dim=1))
        d0 = self.dec0(torch.cat([haar_iwt2d(self.up0(d1), e0.shape[-2:]), e0], dim=1))
        return self.head(d0)
