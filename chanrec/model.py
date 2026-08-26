"""The receiver channel recovery network."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .align import rotate_iq, rotation_planes
from .geometry import ArrayGeometry
from .mask import HardwareConstrainedMaskLayer, MaskConfig
from .modules import ChannelPixelShuffle1D, DilatedWavefrontBlock


@dataclass
class NetConfig:
    width: int = 48                # feature width at full 128-channel resolution
    dilations: Sequence[int] = (1, 2, 4)
    feed_mask: bool = True         # append the mask as a third input channel
    norm: str = "none"             # "none" | "group"
    pad_mode: str = "replicate"    # channel-axis padding; "zeros" biases the array edges
    direct_shuffle_output: bool = False
    # False: shuffle to `width` features, concatenate the 128-wide skip, then a refine head.
    #        Better phase fidelity on the measured channels.
    # True : literal blueprint -- Conv2d(feat, 2*4) then shuffle straight to [B,2,T,128].
    dc_mode: str = "replace"       # "replace" (hard data consistency) | "residual" | "none"
    prod_init: bool = False        # densify: seed odd holes with linear fill; net learns residual
    align_moveout: bool = False
    # Run the network in the moveout-compensated domain (see chanrec/align.py). Raises lag-1
    # complex correlation across the aperture from ~0.24 to ~0.32 on the Immersion UT freeze,
    # which is the quantity channel interpolation actually depends on. Needs the geometry, so
    # build with build_model(..., geom=cfg.geometry). Losses and metrics stay in raw I/Q.
    arch: str = "dilated"          # dilated | wcbadl | nafnet | branched
    n_angles: int = 1
    # Number of steering angles fused in one forward pass (1 = single-angle, 3 = Zero+Neg+Pos).
    # When n_angles=3 the network expects [B, 6, T, N] input and produces [B, 6, T, N] output
    # (two IQ channels per angle).  align_moveout must be False for n_angles > 1.
    wavelet_levels: int = 2        # W-CBADL Haar depths; 2 is the shipped body, 3 is the extra scale


class ReceiverChannelRecoveryNet(nn.Module):
    """
    Mask-aware dilated encoder/decoder. The channel axis is compressed 128 -> 64 -> 32 and
    restored in one 1x4 pixel-shuffle; fast-time resolution is never reduced, since the phase
    information the beamformer needs lives there.

    Kernel 4 / stride 2 / padding 1 is deliberate: bottleneck track i then has its receptive
    field centred on physical channels [4i, 4i+3] -- the exact block that pixel-shuffle writes
    back -- so no half-channel offset has to be learned.
    """

    def __init__(self, mask_cfg: Optional[MaskConfig] = None,
                 net_cfg: Optional[NetConfig] = None,
                 geom: Optional[ArrayGeometry] = None):
        super().__init__()
        net_cfg = net_cfg or NetConfig()
        self.cfg = net_cfg
        self.mask_layer = HardwareConstrainedMaskLayer(mask_cfg or MaskConfig())

        if net_cfg.align_moveout:
            if geom is None:
                raise ValueError("net.align_moveout=true needs the array geometry: "
                                 "build_model(mask_cfg, net_cfg, geom=cfg.geometry)")
            if net_cfg.n_angles > 1:
                raise ValueError("net.align_moveout is not supported with net.n_angles > 1")
            cos, sin = rotation_planes(geom)
            self.register_buffer("align_cos", cos)
            self.register_buffer("align_sin", sin)
        else:
            self.align_cos = self.align_sin = None

        n_iq = 2 * net_cfg.n_angles          # IQ channels: 2 for single, 6 for 3-angle
        in_ch = n_iq + 1 if net_cfg.feed_mask else n_iq
        if net_cfg.arch == "wcbadl":
            from .wcbadl import WCBADLBody
            self.body = WCBADLBody(in_ch, net_cfg.width, net_cfg.pad_mode,
                                      out_ch=n_iq, levels=net_cfg.wavelet_levels)
            self.stem = self.down1 = self.down2 = self.bottleneck = None
            self.expand = self.head = self.shuffle = None
        elif net_cfg.arch == "nafnet":
            from .nafnet import NAFNetBody
            self.body = NAFNetBody(in_ch, net_cfg.width, net_cfg.pad_mode, out_ch=n_iq)
            self.stem = self.down1 = self.down2 = self.bottleneck = None
            self.expand = self.head = self.shuffle = None
        elif net_cfg.arch == "branched":
            from .branched import BranchedBody
            self.body = BranchedBody(in_ch, net_cfg.width, net_cfg.pad_mode,
                                     out_ch=n_iq, n_angles=net_cfg.n_angles)
            self.stem = self.down1 = self.down2 = self.bottleneck = None
            self.expand = self.head = self.shuffle = None
        elif net_cfg.arch == "dilated":
            self.body = None
            self._build_dilated(net_cfg, in_ch)
        else:
            raise ValueError(f"unknown net.arch {net_cfg.arch!r}; "
                             f"use 'dilated', 'wcbadl', 'nafnet', or 'branched'")
        if net_cfg.prod_init:
            self._zero_output_head()

    def _zero_output_head(self) -> None:
        """Last conv → 0 so reconstruct equals the prod fill at step 0 (residual starts at 0)."""
        last = self.head[-1] if self.head is not None else None
        if last is None and self.body is not None:
            last = getattr(self.body, "head", None)
        if last is None or not isinstance(last, nn.Conv2d):
            return
        nn.init.zeros_(last.weight)
        if last.bias is not None:
            nn.init.zeros_(last.bias)

    def _build_dilated(self, net_cfg: NetConfig, in_ch: int) -> None:
        w = net_cfg.width

        def blk(i: int, o: int) -> DilatedWavefrontBlock:
            return DilatedWavefrontBlock(i, o, net_cfg.dilations, net_cfg.norm,
                                         net_cfg.pad_mode)

        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, w, 3, padding=1, padding_mode=net_cfg.pad_mode),
            nn.LeakyReLU(0.1, inplace=True),
            blk(w, w),
        )
        self.down1 = nn.Sequential(                      # 128 -> 64
            nn.Conv2d(w, 2 * w, (3, 4), stride=(1, 2), padding=(1, 1)),
            nn.LeakyReLU(0.1, inplace=True),
            blk(2 * w, 2 * w),
        )
        self.down2 = nn.Sequential(                      # 64 -> 32 tracks
            nn.Conv2d(2 * w, 4 * w, (3, 4), stride=(1, 2), padding=(1, 1)),
            nn.LeakyReLU(0.1, inplace=True),
            blk(4 * w, 4 * w),
        )
        self.bottleneck = blk(4 * w, 4 * w)

        n_out = 2 * net_cfg.n_angles   # output IQ channels (2 single-angle, 6 three-angle)
        if net_cfg.direct_shuffle_output:
            self.expand = nn.Conv2d(4 * w, n_out * 4, 3, padding=1, padding_mode=net_cfg.pad_mode)
            self.head = None
        else:
            self.expand = nn.Conv2d(4 * w, w * 4, 3, padding=1, padding_mode=net_cfg.pad_mode)
            self.head = nn.Sequential(
                blk(2 * w, w),
                nn.Conv2d(w, n_out, 3, padding=1, padding_mode=net_cfg.pad_mode),
            )
        self.shuffle = ChannelPixelShuffle1D(4)

    def reconstruct(self, sparse_iq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Inpaint an already-masked tensor. Use this for baselines and at inference."""
        if self.cfg.prod_init:
            sparse_iq = _maybe_fill_prod_odds(sparse_iq, mask)
        b, _, t, n = sparse_iq.shape
        aligned = self.align_cos is not None
        # exp(+i*phi) has unit modulus, so unmeasured channels stay exactly zero and the
        # mask still means the same thing inside the network.
        x = rotate_iq(sparse_iq, self.align_cos, self.align_sin) if aligned else sparse_iq
        if self.cfg.feed_mask:
            plane = mask.detach().view(1, 1, 1, n).expand(b, 1, t, n).to(x.dtype)
            x = torch.cat([x, plane], dim=1)

        if self.body is not None:
            out = self.body(x)
        else:
            s0 = self.stem(x)
            feat = self.bottleneck(self.down2(self.down1(s0)))
            out = self.shuffle(self.expand(feat))            # [B, *, T, 128]
            if self.head is not None:
                out = self.head(torch.cat([out, s0], dim=1))
        if aligned:
            out = rotate_iq(out, self.align_cos, self.align_sin, inverse=True)

        m = mask.view(1, 1, 1, n).to(out.dtype)
        if self.cfg.dc_mode == "replace":
            # Measured channels are returned bit-exact; the network only owns the gaps.
            # `sparse_iq` is added rather than re-multiplied by m: m*sparse would make the
            # mask gradient 2*m*gt, which vanishes on exactly the disabled channels the
            # layout search needs to evaluate. As written the gradient is (gt - out), i.e.
            # "how much would the loss improve if this channel were measured instead of
            # synthesised" -- the quantity the STE should be ranking.
            return sparse_iq + (1.0 - m) * out
        if self.cfg.dc_mode == "residual":
            return out + sparse_iq
        if self.cfg.dc_mode == "none":
            return out
        raise ValueError(f"unknown dc_mode {self.cfg.dc_mode!r}")

    def forward(self, full_iq: torch.Tensor):
        """full_iq: fully sampled analytic GT [B,2,T,128] -> (reconstruction, mask, sparse)."""
        sparse_iq, mask = self.mask_layer(full_iq)
        return self.reconstruct(sparse_iq, mask), mask, sparse_iq

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_model(mask_cfg: MaskConfig, net_cfg: NetConfig,
                geom: Optional[ArrayGeometry] = None) -> ReceiverChannelRecoveryNet:
    return ReceiverChannelRecoveryNet(mask_cfg, net_cfg, geom)


def fill_prod_odds(sparse_iq: torch.Tensor) -> torch.Tensor:
    """Linear-interp odd slots from adjacent evens. Zero-delay prod_linear_densify_256."""
    evens = sparse_iq[..., 0::2]
    right = F.pad(evens[..., 1:], (0, 1, 0, 0), mode="replicate")
    filled = sparse_iq.clone()
    filled[..., 1::2] = 0.5 * (evens + right)
    return filled


def _maybe_fill_prod_odds(sparse_iq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Seed holes with linear fill. Skip cycle (odd-keep) so those measurements stay intact."""
    m = mask.reshape(-1)
    if m.numel() < 4:
        return sparse_iq
    even, odd = m[0::2] > 0.5, m[1::2] > 0.5
    if bool(even.all()) and not bool(odd.any()):
        return fill_prod_odds(sparse_iq)
    if not bool(even.any()) and bool(odd.all()):
        return sparse_iq
    from .baselines import linear_interp_fill
    return linear_interp_fill(sparse_iq, mask)
