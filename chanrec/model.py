"""The receiver channel recovery network."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import torch
import torch.nn as nn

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
    align_moveout: bool = False
    # Run the network in the moveout-compensated domain (see chanrec/align.py). Raises lag-1
    # complex correlation across the aperture from ~0.24 to ~0.32 on the Immersion UT freeze,
    # which is the quantity channel interpolation actually depends on. Needs the geometry, so
    # build with build_model(..., geom=cfg.geometry). Losses and metrics stay in raw I/Q.
    arch: str = "dilated"          # "dilated" (default) | "wcbadl" (Haar U-Net + CBAM)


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
            cos, sin = rotation_planes(geom)
            self.register_buffer("align_cos", cos)
            self.register_buffer("align_sin", sin)
        else:
            self.align_cos = self.align_sin = None

        in_ch = 3 if net_cfg.feed_mask else 2
        if net_cfg.arch == "wcbadl":
            from .wcbadl import WCBADLBody
            self.body = WCBADLBody(in_ch, net_cfg.width, net_cfg.pad_mode)
            self.stem = self.down1 = self.down2 = self.bottleneck = None
            self.expand = self.head = self.shuffle = None
        elif net_cfg.arch == "dilated":
            self.body = None
            self._build_dilated(net_cfg, in_ch)
        else:
            raise ValueError(f"unknown net.arch {net_cfg.arch!r}; use 'dilated' or 'wcbadl'")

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

        if net_cfg.direct_shuffle_output:
            self.expand = nn.Conv2d(4 * w, 2 * 4, 3, padding=1, padding_mode=net_cfg.pad_mode)
            self.head = None
        else:
            self.expand = nn.Conv2d(4 * w, w * 4, 3, padding=1, padding_mode=net_cfg.pad_mode)
            self.head = nn.Sequential(
                blk(2 * w, w),
                nn.Conv2d(w, 2, 3, padding=1, padding_mode=net_cfg.pad_mode),
            )
        self.shuffle = ChannelPixelShuffle1D(4)

    def reconstruct(self, sparse_iq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Inpaint an already-masked tensor. Use this for baselines and at inference."""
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
