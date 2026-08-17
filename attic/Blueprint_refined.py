"""
Receiver channel recovery under an AFE / MUX sub-sampling constraint.

Goal: show in software that a 128-element linear array digitised with only 96 (or 64)
simultaneous channels can be reconstructed to full-array fidelity, by jointly learning
(a) *which* channels the hardware should acquire and (b) how to inpaint the rest.

Pipeline
--------
    raw RF [B,1,T,128]
        -> Hilbert -> analytic GT [B,2,T,128]                     (I/Q, section 1)
        -> HardwareConstrainedMaskLayer (grouped top-k + STE)     (section 2)
        -> sparse [B,2,T,128] with exactly 32 zero columns
        -> mask-aware dilated encoder, 128 -> 64 -> 32 tracks     (section 4)
        -> Conv2d(feat -> 4*out) -> ChannelPixelShuffle1D(4)      (section 3)
        -> 128 channels -> data consistency -> [B,2,T,128]
        -> DifferentiableDASBeamformer -> B-mode                  (section 5)
        -> L = a*L_iq + b*L_beam + c*L_coherence + d*L_kspace     (section 6)

Read this before running anything
---------------------------------
Whether "96 channels can match 128" is achievable at all is fixed by the array geometry, not
by the network. A wavefield spanning +-90 deg fills a fraction ~2*pitch/lambda of the
aperture's spatial-frequency bins, and sub-sampling to `active` of `total` channels retains
only `active/total` of the independent spatial modes, so recovery requires

    pitch/lambda  <  active / (2 * total)          (0.375 for 96/128, 0.25 for 64/128)

with a separate, stricter-in-practice requirement that pitch/lambda <= 0.5 or the fully
sampled reference is itself aliased and there is nothing meaningful to match. At exactly
lambda/2 the array is *critically* sampled: measured bin occupancy is ~0.86 against a 0.75
channel budget, and training plateaus near NMSE 0.9 on the gaps no matter what you do to the
architecture. The array must be oversampled relative to the wavefield's angular support by at
least the sub-sampling factor. `spatial_bandwidth_report` measures the real occupancy
(directivity and depth-limited angular support buy back some margin over the bound); run it
on representative data before training and treat it as a gate.

Deviations from the original blueprint, and why
-----------------------------------------------
1. `nn.PixelShuffle(upscale_factor=(1,4))` does not exist: PyTorch only accepts an int
   and would rescale the fast-time axis as well. Replaced by `ChannelPixelShuffle1D`,
   which reorganises the width (channel) axis only, with identical interleaving
   semantics: out[..., w*r + j] = in[:, c*r + j, ..., w].
2. The original beamformer built a grid of shape [B,T,N,129]; `grid_sample` requires a
   trailing dimension of 2, so it could not run. Rewritten with a precomputed geometry
   buffer, f-number dynamic aperture, Hann apodisation and simultaneous I/Q beamforming.
3. A global top-96 over 128 channels is not realisable on a 4x32 AFE: it can starve one
   board and saturate another. The mask now enforces a per-group budget. The default
   `block` mode (1 channel off per 4 adjacent) is the layout the rest of the architecture
   already assumes -- see the note in `MaskConfig`.
4. Encoder stride/kernel changed to k=4,s=2,p=1 so that bottleneck track i is centred on
   physical channels [4i, 4i+3], i.e. exactly the 4-channel block that pixel-shuffle
   writes back. The original k=5,p=2 left a half-channel spatial offset for the network
   to fight.
5. The STE gradient w.r.t. `mask_weights` is an implicit sum over batch and fast-time, so
   its magnitude scales with B*T and makes the mask learning rate un-tunable. Backward now
   rescales by 1/(B*2*T).
6. The mask is fed to the network as a third input channel, so convolutions can tell a
   true zero-crossing from a disabled channel.
7. BatchNorm removed: RF amplitude decays by orders of magnitude with depth and the hard
   zero columns pollute the batch statistics. GroupNorm (off by default) is available.
8. The SLSC normalisation in the original coherence loss floored the result of a sqrt rather
   than its argument, so every sample where two channels were both silent produced a NaN
   gradient and destroyed the run within a few steps. The floor now goes inside the sqrt and
   scales with the signal, and CF uses real^2+imag^2 instead of a complex abs() whose
   derivative is undefined exactly where channels cancel.
9. Every loss term is normalised to O(1) -- the pixel term per region, the beamformed term by
   the reference image variance. Un-normalised, `w_beam=1.0` contributed ~1% of the total, so
   the downstream objective looked enabled while having almost no effect.
10. Reported phase error now comes with a validity fraction. Zero-filling otherwise scores a
   perfect 0.0 rad, because angle(0 * conj(z)) is 0, and appears to be the best method.
11. Added the feasibility gate above, which is what actually decides whether the project's
   central claim is reachable, and a `no_recovery` / `linear_interp` / fixed-layout baseline
   set, without which a plausible-looking loss curve proves nothing.

Reference results
-----------------
Measured with this file: 1200 steps, width=24, T=192, 8 fixed frames of 300 scatterers,
batch 2, CPU, ~20 min per configuration. `rf_nmse_missing` is the NMSE on the unmeasured
channels only, so 1.0 is exactly what zero-filling scores.

    96/128, f0=1.5 MHz (occupancy 0.42 vs budget 0.75)
        method           rf_nmse_missing   phase_rmse [rad]   B-mode SSIM
        no_recovery               1.0000             --            0.8595
        linear_interp             0.0296            0.3015         0.9896
        uniform layout            0.0149            0.3127         0.9507
        random layout             0.0162            0.1962         0.9720
        learned layout            0.0036            0.1295         0.9913

    64/128, f0=1.0 MHz (occupancy 0.31 vs budget 0.50)
        no_recovery               1.0000             --            0.6652
        linear_interp             0.0125            0.1074         0.9853
        uniform layout            0.0491            0.2031         0.9249
        random layout             0.0563            0.1949         0.9319
        learned layout            0.0079            0.0714         0.9790

Three things to take from this. The learned layout beats a uniform one by 4x (96/128) to 6x
(64/128) at identical network weights, which is the case for making the mask trainable at all.
The network beats linear interpolation in the channel domain and on phase, but only by 1.6x at
64/128 -- so quote the channel-domain numbers, not the B-mode, where interpolation is within
noise of the network. And `no_recovery` scores SSIM 0.86 at 96/128 versus 0.67 at 64/128:
delay-and-sum with f-number apodisation barely notices 25% of elements missing, so the 96/128
B-mode is a weak place to demonstrate value and the 64/128 case is the honest headline.

Requires only torch. Run `python Blueprint_refined.py` for the self-test / smoke train.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-12


# =====================================================================================
# 0. Configuration
# =====================================================================================

@dataclass
class ArrayGeometry:
    """
    Physical description of the receive array and the RF record.

    f0 defaults to 1.5 MHz, not the 5 MHz that 0.3 mm pitch might suggest, and the reason is
    the whole feasibility argument of this project. Two thresholds apply, in order:

      pitch/lambda <= 0.5   The *fully sampled* array must not itself alias, or the fidelity
                            reference is invalid and there is nothing meaningful to match.
                            At 0.3 mm and 5 MHz, pitch/lambda = 0.97 -- already broken.

      pitch/lambda < active/(2*total)   Recovery must be information-theoretically possible.
                            A wavefield spanning +-90 deg occupies a fraction ~2*pitch/lambda
                            of the aperture's spatial-frequency bins, and you cannot recover
                            more independent bins than the channels you keep. At exactly
                            lambda/2 the array is *critically* sampled, so 96-of-128 recovery
                            is ill-posed no matter the architecture: measured occupancy is
                            ~0.86 against a 0.75 channel budget, and training plateaus at
                            NMSE ~0.9 on the gaps.

    So 96/128 needs pitch/lambda < 0.375 and 64/128 needs < 0.25. The array must be
    *oversampled* relative to the wavefield's angular support by at least the sub-sampling
    factor. Element directivity and f-number narrow the real angular support and buy some
    margin back, which is why the measured occupancy is a bit below 2*pitch/lambda -- use
    `spatial_bandwidth_report` on real data rather than trusting the bound.
    """
    num_channels: int = 128
    num_time_samples: int = 512
    pitch: float = 0.3e-3          # element spacing [m]
    c: float = 1540.0              # speed of sound [m/s]
    fs: float = 40e6               # RF sampling rate [Hz]
    f0: float = 1.5e6              # transducer centre frequency [Hz]
    tx_angle: float = 0.0          # plane-wave transmit angle [rad]
    t0: float = 0.0                # time of the first RF sample [s]

    def element_positions(self, device=None, dtype=torch.float32) -> torch.Tensor:
        n = self.num_channels
        idx = torch.arange(n, device=device, dtype=dtype)
        return (idx - (n - 1) / 2.0) * self.pitch

    @property
    def wavelength(self) -> float:
        return self.c / self.f0

    @property
    def pitch_per_wavelength(self) -> float:
        return self.pitch / self.wavelength

    @property
    def max_depth(self) -> float:
        """Depth reachable by the last RF sample, two-way."""
        return (self.t0 + self.num_time_samples / self.fs) * self.c / 2.0

    def check_spatial_sampling(self, mask_cfg: Optional["MaskConfig"] = None,
                               warn: bool = True) -> float:
        """
        Verify the two sampling thresholds described in the class docstring. Call this before
        training: both failure modes produce a loss that plateaus for reasons no amount of
        architecture or tuning will address.
        """
        r = self.pitch_per_wavelength
        if warn and r > 0.5 + 1e-6:
            print(f"WARNING: pitch/lambda = {r:.3f} > 0.5. The full {self.num_channels}-"
                  f"element array is itself spatially aliased, so it is not a valid fidelity "
                  f"reference. Use f0 <= {self.c / (2 * self.pitch) / 1e6:.2f} MHz here.")
        if warn and mask_cfg is not None:
            limit = mask_cfg.active_channels / (2.0 * mask_cfg.total_channels)
            if r >= limit:
                print(f"WARNING: pitch/lambda = {r:.3f} >= {limit:.3f} = active/(2*total). "
                      f"Recovering {mask_cfg.total_channels - mask_cfg.active_channels} of "
                      f"{mask_cfg.total_channels} channels is ill-posed at this geometry: the "
                      f"wavefield needs more spatial-frequency bins than you retain channels. "
                      f"Use f0 < {limit * self.c / self.pitch / 1e6:.2f} MHz, a more directive "
                      f"element, or keep more channels.")
        return r


@dataclass
class MaskConfig:
    """
    Hardware sub-sampling constraint.

    total_channels   : array size (128).
    active_channels  : how many can be digitised in one pulse (96 or 64).
    mode             : which topology constraint the learned layout must satisfy.

      "global" : top-k over all 128. Matches the original blueprint. NOT realisable on a
                 4x32 AFE -- keep it only as an upper-bound ablation.
      "afe"    : top-(active/4) inside each 32-channel AFE group. Balances board load.
      "block"  : top-(active/32) inside each group of 4 adjacent channels. RECOMMENDED.

    Why "block" is the default: the 32-track bottleneck and the 1x4 pixel-shuffle already
    hard-code a period-4 decomposition of the aperture -- bottleneck track i owns physical
    channels [4i..4i+3]. `block` mode makes the mask agree with that decomposition, so every
    track sees exactly `active/32` measured channels and 4 - active/32 gaps. It also implies
    `afe` balance for free (8 off per 32-channel board when active=96) and bounds the longest
    run of dead channels at 2 (for 96) instead of a possible 32.

    The tradeoff is explicit: `block` removes the wide contiguous gaps that motivated
    dilation 4 in the first place. Dilation then buys receptive field for steep wavefront
    slopes rather than gap bridging, which is still worth having. If you specifically want
    to study wide gaps, set mode="afe", or mode="block" with block_size=8.

    always_on / always_off let you pin channels (e.g. reserve the aperture centre, or
    exclude known-dead elements). Both are enforced before the top-k.
    """
    total_channels: int = 128
    active_channels: int = 96
    mode: str = "block"
    afe_group_size: int = 32
    block_size: int = 4
    always_on: Sequence[int] = field(default_factory=tuple)
    always_off: Sequence[int] = field(default_factory=tuple)
    ste: str = "identity"          # "identity" (spec) | "reparam" (sigmoid-surrogate)
    tau: float = 0.5               # temperature for the reparam surrogate
    normalize_grad: bool = True    # divide mask grad by B*2*T

    @property
    def group_size(self) -> int:
        if self.mode == "global":
            return self.total_channels
        if self.mode == "afe":
            return self.afe_group_size
        if self.mode == "block":
            return self.block_size
        raise ValueError(f"unknown mask mode {self.mode!r}")

    @property
    def num_groups(self) -> int:
        return self.total_channels // self.group_size

    @property
    def active_per_group(self) -> int:
        return self.active_channels // self.num_groups

    def validate(self) -> None:
        if self.total_channels % self.group_size:
            raise ValueError("total_channels must be divisible by group_size")
        if self.active_channels % self.num_groups:
            raise ValueError(
                f"active_channels={self.active_channels} is not divisible by "
                f"num_groups={self.num_groups}; the per-group budget would be fractional"
            )
        k, g = self.active_per_group, self.group_size
        if not 0 < k <= g:
            raise ValueError(f"per-group budget {k} outside (0, {g}]")
        on, off = set(self.always_on), set(self.always_off)
        if on & off:
            raise ValueError(f"channels in both always_on and always_off: {sorted(on & off)}")
        for gi in range(self.num_groups):
            lo, hi = gi * g, (gi + 1) * g
            n_on = sum(lo <= i < hi for i in on)
            n_off = sum(lo <= i < hi for i in off)
            if n_on > k:
                raise ValueError(f"group {gi}: {n_on} always_on channels exceed budget {k}")
            if n_off > g - k:
                raise ValueError(f"group {gi}: {n_off} always_off channels exceed {g - k} slots")


@dataclass
class NetConfig:
    width: int = 48                # feature width at full 128-channel resolution
    dilations: Sequence[int] = (1, 2, 4)
    feed_mask: bool = True         # append the mask as an extra input channel
    norm: str = "none"             # "none" | "group"
    pad_mode: str = "replicate"    # channel-axis padding; "zeros" biases the array edges
    direct_shuffle_output: bool = False
    # False: shuffle to `width` features, concat the 128-wide skip, then a refine head.
    #        Better phase fidelity on the measured channels.
    # True : literal blueprint -- Conv2d(feat, 2*4) then shuffle straight to [B,2,T,128].
    dc_mode: str = "replace"       # "replace" (hard data consistency) | "residual" | "none"


@dataclass
class LossConfig:
    w_iq: float = 1.0
    w_beam: float = 1.0
    w_coherence: float = 0.5
    w_kspace: float = 0.25
    missing_weight: float = 1.0    # weight on unmeasured channels in L_iq
    measured_weight: float = 0.1   # weight on measured channels (0 under dc_mode="replace")
    beam_dynamic_range: float = 50.0
    slsc_max_lag: int = 8
    slsc_window: int = 32          # fast-time samples per correlation window


# =====================================================================================
# 1. Analytic (I/Q) front-end
# =====================================================================================

def hilbert_analytic(x: torch.Tensor, dim: int = -2) -> torch.Tensor:
    """
    Analytic signal via FFT, differentiable, applied independently per channel.

    x: real tensor with fast-time along `dim`.
    returns: complex tensor of the same shape, real part == x.
    """
    n = x.shape[dim]
    xf = torch.fft.fft(x.to(torch.float32), dim=dim)
    h = torch.zeros(n, device=x.device, dtype=x.dtype)
    h[0] = 1.0
    if n % 2 == 0:
        h[1 : n // 2] = 2.0
        h[n // 2] = 1.0
    else:
        h[1 : (n + 1) // 2] = 2.0
    shape = [1] * x.dim()
    shape[dim] = n
    return torch.fft.ifft(xf * h.view(shape), dim=dim)


def rf_to_iq(rf: torch.Tensor) -> torch.Tensor:
    """[B,1,T,N] real RF -> [B,2,T,N] with channel 0 = I (real), channel 1 = Q."""
    if rf.dim() != 4 or rf.shape[1] != 1:
        raise ValueError(f"expected [B,1,T,N], got {tuple(rf.shape)}")
    z = hilbert_analytic(rf[:, 0], dim=-2)
    return torch.stack([z.real, z.imag], dim=1)


def iq_to_complex(iq: torch.Tensor) -> torch.Tensor:
    """[B,2,T,N] -> complex [B,T,N]."""
    return torch.complex(iq[:, 0], iq[:, 1])


def envelope(iq: torch.Tensor, dim: int = 1) -> torch.Tensor:
    """sqrt(I^2 + Q^2) along the I/Q axis."""
    return torch.sqrt(iq.pow(2).sum(dim=dim).clamp_min(EPS))


# =====================================================================================
# 2. Hardware-constrained mask with a straight-through estimator
# =====================================================================================

class GroupedTopKSTE(torch.autograd.Function):
    """
    Forward : hard binary mask, exactly `k` ones inside every contiguous group of
              `group_size` channels (so exactly `active_channels` ones overall).
    Backward: identity. The top-k threshold has zero gradient a.e., so the STE substitutes
              the incoming gradient, which is what lets the layout co-optimise with the
              reconstruction network.

    `grad_scale` compensates for the mask being broadcast over batch, I/Q and fast-time:
    autograd sums the gradient over all three, so without rescaling the mask gradient grows
    with the batch and record length and no single learning rate works across settings.
    """

    @staticmethod
    def forward(ctx, weights: torch.Tensor, group_size: int, k: int, grad_scale: float):
        ctx.grad_scale = grad_scale
        grouped = weights.reshape(-1, weights.shape[-1] // group_size, group_size)
        mask = torch.zeros_like(grouped)
        _, idx = torch.topk(grouped, k=k, dim=-1)
        mask.scatter_(dim=-1, index=idx, value=1.0)
        return mask.reshape_as(weights)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output * ctx.grad_scale, None, None, None


class HardwareConstrainedMaskLayer(nn.Module):
    """
    Learns which `active_channels` of `total_channels` the AFE should digitise, subject to
    a per-group budget, and applies the resulting hard mask to the fully sampled input.
    """

    def __init__(self, cfg: MaskConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.mask_weights = nn.Parameter(torch.randn(1, cfg.total_channels) * 0.1)

        bias = torch.zeros(1, cfg.total_channels)
        if cfg.always_on:
            bias[0, list(cfg.always_on)] = 1e4
        if cfg.always_off:
            bias[0, list(cfg.always_off)] = -1e4
        self.register_buffer("pin_bias", bias)
        self.register_buffer("frozen_mask", torch.empty(0))

    def freeze(self, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Pin the layout (for eval, baselines, or a fixed-mask ablation)."""
        if mask is None:
            mask = self.hard_mask()
        self.frozen_mask = mask.detach().reshape(1, self.cfg.total_channels).clone()
        return self.frozen_mask

    def unfreeze(self) -> None:
        self.frozen_mask = torch.empty(0, device=self.mask_weights.device)

    def hard_mask(self) -> torch.Tensor:
        """Current layout as [1, total_channels] of 0/1, no autograd path."""
        with torch.no_grad():
            w = self.mask_weights + self.pin_bias
            return GroupedTopKSTE.apply(w, self.cfg.group_size, self.cfg.active_per_group, 1.0)

    def forward(self, full_iq: torch.Tensor):
        """full_iq: [B,2,T,N] fully sampled analytic GT -> (sparse [B,2,T,N], mask [1,N])."""
        b, ch, t, n = full_iq.shape
        if n != self.cfg.total_channels:
            raise ValueError(f"expected {self.cfg.total_channels} channels, got {n}")

        if self.frozen_mask.numel():
            mask = self.frozen_mask.to(full_iq.dtype)
        else:
            cfg = self.cfg
            scale = 1.0 / (b * ch * t) if cfg.normalize_grad else 1.0
            w = self.mask_weights + self.pin_bias
            mask = GroupedTopKSTE.apply(w, cfg.group_size, cfg.active_per_group, scale)
            if cfg.ste == "reparam":
                # Same forward value, but the gradient flows through the sigmoid instead of
                # an identity, which bounds it and lets you anneal tau.
                soft = torch.sigmoid((w - w.mean(dim=-1, keepdim=True)) / cfg.tau)
                mask = mask.detach() + soft - soft.detach()
            elif cfg.ste != "identity":
                raise ValueError(f"unknown ste {cfg.ste!r}")

        return full_iq * mask.view(1, 1, 1, n), mask


def mask_report(mask: torch.Tensor, cfg: MaskConfig) -> dict:
    """Layout diagnostics: per-AFE occupancy and the longest run of disabled channels."""
    m = mask.detach().reshape(-1).round().to(torch.int64)
    per_afe = m.reshape(-1, cfg.afe_group_size).sum(dim=-1).tolist()
    longest, run = 0, 0
    for v in m.tolist():
        run = run + 1 if v == 0 else 0
        longest = max(longest, run)
    return {
        "active": int(m.sum()),
        "off": int(m.numel() - m.sum()),
        "per_afe_group": per_afe,
        "longest_off_run": longest,
        "off_channels": torch.nonzero(m == 0).flatten().tolist(),
    }


# =====================================================================================
# 3. Channel-axis pixel shuffle
# =====================================================================================

class ChannelPixelShuffle1D(nn.Module):
    """
    Zero-FLOP interleave along the channel (width) axis only.

        [B, C*r, T, W] -> [B, C, T, W*r],  out[b,c,t,w*r+j] = in[b, c*r+j, t, w]

    Feature map j of track w lands on physical channel w*r+j, so with r=4 each bottleneck
    track paints one 4-channel block: the maps aligned with measured channels reproduce the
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


# =====================================================================================
# 4. Reconstruction network
# =====================================================================================

def _norm(kind: str, ch: int) -> nn.Module:
    if kind == "none":
        return nn.Identity()
    if kind == "group":
        return nn.GroupNorm(num_groups=min(8, ch), num_channels=ch)
    raise ValueError(f"unknown norm {kind!r}")


class DilatedWavefrontBlock(nn.Module):
    """
    Stack of 3x3 convolutions with growing dilation. Dilation d spans 2d+1 channels, so
    1 -> 2 -> 4 reaches 9 channels wide with no extra parameters, and the same reach in
    fast-time follows the wavefront slope across the aperture.
    """

    def __init__(self, in_ch: int, out_ch: int, dilations: Sequence[int] = (1, 2, 4),
                 norm: str = "none", pad_mode: str = "replicate"):
        super().__init__()
        layers = []
        ch = in_ch
        for d in dilations:
            layers += [
                nn.Conv2d(ch, out_ch, kernel_size=3, padding=d, dilation=d,
                          padding_mode=pad_mode),
                _norm(norm, out_ch),
                nn.LeakyReLU(0.1, inplace=True),
            ]
            ch = out_ch
        self.body = nn.Sequential(*layers)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x) + self.skip(x)


class ReceiverChannelRecoveryNet(nn.Module):
    """
    Mask-aware dilated encoder/decoder. The channel axis is compressed 128 -> 64 -> 32 and
    restored in one 1x4 pixel-shuffle; fast-time resolution is never reduced, since the
    phase information the beamformer needs lives there.

    Kernel 4 / stride 2 / padding 1 is deliberate: bottleneck track i then has its receptive
    field centred on physical channels [4i, 4i+3] -- the exact block that pixel-shuffle
    writes back -- so no half-channel offset has to be learned.
    """

    def __init__(self, mask_cfg: Optional[MaskConfig] = None,
                 net_cfg: Optional[NetConfig] = None):
        super().__init__()
        net_cfg = net_cfg or NetConfig()
        self.cfg = net_cfg
        self.mask_layer = HardwareConstrainedMaskLayer(mask_cfg or MaskConfig())

        w = net_cfg.width
        in_ch = 3 if net_cfg.feed_mask else 2
        blk = lambda i, o: DilatedWavefrontBlock(i, o, net_cfg.dilations, net_cfg.norm,
                                                 net_cfg.pad_mode)

        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, w, kernel_size=3, padding=1, padding_mode=net_cfg.pad_mode),
            nn.LeakyReLU(0.1, inplace=True),
            blk(w, w),
        )
        self.down1 = nn.Sequential(                      # 128 -> 64
            nn.Conv2d(w, 2 * w, kernel_size=(3, 4), stride=(1, 2), padding=(1, 1)),
            nn.LeakyReLU(0.1, inplace=True),
            blk(2 * w, 2 * w),
        )
        self.down2 = nn.Sequential(                      # 64 -> 32 tracks
            nn.Conv2d(2 * w, 4 * w, kernel_size=(3, 4), stride=(1, 2), padding=(1, 1)),
            nn.LeakyReLU(0.1, inplace=True),
            blk(4 * w, 4 * w),
        )
        self.bottleneck = blk(4 * w, 4 * w)

        if net_cfg.direct_shuffle_output:
            self.expand = nn.Conv2d(4 * w, 2 * 4, kernel_size=3, padding=1,
                                    padding_mode=net_cfg.pad_mode)
            self.head = None
        else:
            self.expand = nn.Conv2d(4 * w, w * 4, kernel_size=3, padding=1,
                                    padding_mode=net_cfg.pad_mode)
            self.head = nn.Sequential(
                blk(2 * w, w),
                nn.Conv2d(w, 2, kernel_size=3, padding=1, padding_mode=net_cfg.pad_mode),
            )
        self.shuffle = ChannelPixelShuffle1D(4)

    def reconstruct(self, sparse_iq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Inpaint an already-masked tensor. Use this for baselines and at inference."""
        b, _, t, n = sparse_iq.shape
        x = sparse_iq
        if self.cfg.feed_mask:
            plane = mask.detach().view(1, 1, 1, n).expand(b, 1, t, n).to(x.dtype)
            x = torch.cat([x, plane], dim=1)

        s0 = self.stem(x)
        feat = self.bottleneck(self.down2(self.down1(s0)))
        out = self.shuffle(self.expand(feat))            # [B, *, T, 128]
        if self.head is not None:
            out = self.head(torch.cat([out, s0], dim=1))

        m = mask.view(1, 1, 1, n).to(out.dtype)
        if self.cfg.dc_mode == "replace":
            # Measured channels are returned bit-exact; the network only owns the gaps.
            # `sparse_iq` is already masked, so it is added rather than re-multiplied by m:
            # m*sparse would make the mask gradient 2*m*gt, which vanishes on exactly the
            # disabled channels the layout search needs to evaluate. As written the gradient
            # is (gt - out), i.e. "how much would the loss improve if this channel were
            # measured instead of synthesised" -- the quantity the STE should be ranking.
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


# =====================================================================================
# 5. Differentiable delay-and-sum beamformer
# =====================================================================================

class DifferentiableDASBeamformer(nn.Module):
    """
    Plane-wave delay-and-sum written entirely with `F.grid_sample`, so gradients flow from
    the B-mode image back through the delays into the reconstruction network and the mask.

    Geometry is data-independent, so the sampling grid and apodisation are precomputed once
    as buffers; a forward pass is a single `grid_sample` plus a weighted channel sum. I and Q
    share the delays and are beamformed together, so the output stays analytic and the
    envelope is exact rather than a rectified approximation.

    Output: [B, 2, num_depths, num_scanlines].
    """

    def __init__(self, geom: ArrayGeometry, num_depths: int = 256,
                 scanline_x: Optional[torch.Tensor] = None, f_number: float = 1.5,
                 apod: str = "hann", z_min: Optional[float] = None,
                 z_max: Optional[float] = None, scanline_chunk: Optional[int] = None):
        super().__init__()
        self.geom = geom
        self.num_depths = num_depths
        self.f_number = f_number
        self.scanline_chunk = scanline_chunk

        x_el = geom.element_positions()
        x_sl = x_el.clone() if scanline_x is None else scanline_x.to(torch.float32)
        z_min = 1e-3 if z_min is None else z_min
        z_max = geom.max_depth * 0.95 if z_max is None else z_max
        z = torch.linspace(z_min, z_max, num_depths)

        d, s, n = num_depths, x_sl.numel(), geom.num_channels
        zz = z.view(d, 1, 1)
        xs = x_sl.view(1, s, 1)
        xn = x_el.view(1, 1, n)

        t_tx = (xs * math.sin(geom.tx_angle) + zz * math.cos(geom.tx_angle)) / geom.c
        t_rx = torch.sqrt(zz.pow(2) + (xs - xn).pow(2)) / geom.c
        sample_idx = (t_tx + t_rx - geom.t0) * geom.fs           # [D,S,N]

        gy = sample_idx / (geom.num_time_samples - 1) * 2.0 - 1.0
        gx = (torch.arange(n, dtype=torch.float32) / (n - 1) * 2.0 - 1.0)
        gx = gx.view(1, 1, n).expand(d, s, n)
        self.register_buffer("grid", torch.stack([gx, gy], dim=-1))   # [D,S,N,2]

        # f-number dynamic aperture: only elements inside |x_s - x_n| <= z/(2F) contribute,
        # tapered to suppress the rectangular-aperture side lobes that would otherwise
        # dominate the beamformed loss.
        half_ap = (zz / (2.0 * f_number)).clamp_min(1e-6)
        r = ((xs - xn).abs() / half_ap).clamp(max=1.0)
        if apod == "hann":
            wgt = 0.5 + 0.5 * torch.cos(math.pi * r)
        elif apod == "rect":
            wgt = (r < 1.0).to(torch.float32)
        else:
            raise ValueError(f"unknown apod {apod!r}")
        wgt = wgt * (((xs - xn).abs() <= half_ap).to(wgt.dtype))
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
            sampled = F.grid_sample(iq, g.expand(b, -1, -1, -1), mode="bilinear",
                                    padding_mode="zeros", align_corners=True)
            sampled = sampled.view(b, ch, self.num_depths, hi - lo, n)
            out.append((sampled * self.apod[:, lo:hi]).sum(dim=-1))
        return torch.cat(out, dim=-1)


def log_envelope(beam_iq: torch.Tensor, dynamic_range: float = 50.0,
                 ref: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Log-compressed, dynamic-range-limited B-mode in [0, 1].

    `ref` (usually the ground-truth peak, detached) must be shared between prediction and
    reference, otherwise each image is normalised by its own maximum and a global gain error
    becomes invisible to the loss.
    """
    env = envelope(beam_iq, dim=1)
    if ref is None:
        ref = env.amax(dim=(-2, -1), keepdim=True).detach()
    db = 20.0 * torch.log10((env / ref.clamp_min(EPS)).clamp_min(1e-6))
    return (db.clamp(min=-dynamic_range, max=0.0) + dynamic_range) / dynamic_range


# =====================================================================================
# 6. Losses
# =====================================================================================

def masked_nmse(pred: torch.Tensor, target: torch.Tensor,
                weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Energy-normalised MSE. Normalising by the target energy makes every loss term
    dimensionless and O(1), so the blend weights mean what they say across datasets and
    amplitude scalings.
    """
    diff = (pred - target).pow(2)
    tgt = target.pow(2)
    if weight is not None:
        diff, tgt = diff * weight, tgt * weight
    return diff.sum() / tgt.sum().clamp_min(EPS)


class CoherenceLoss(nn.Module):
    """
    Coherence Factor and Short-Lag Spatial Coherence, matched between prediction and GT.

    CF(t) = |sum_n S_n|^2 / (N sum_n |S_n|^2) is 1 for perfect phase alignment and collapses
    towards 0 when channels interfere destructively, so it detects exactly the phase errors
    that an amplitude MSE tolerates.

    SLSC averages the normalised cross-correlation over a fast-time window; without that
    window the ratio degenerates to cos(phase difference) at a single sample, which is an
    instantaneous phase metric rather than a coherence one.
    """

    def __init__(self, max_lag: int = 8, window: int = 32):
        super().__init__()
        self.max_lag = max_lag
        self.window = window

    @staticmethod
    def _to_complex(x: torch.Tensor) -> torch.Tensor:
        return x if torch.is_complex(x) else iq_to_complex(x)

    def cf(self, iq: torch.Tensor) -> torch.Tensor:
        z = self._to_complex(iq)                              # [B,T,N]
        n = z.shape[-1]
        # real^2 + imag^2 rather than abs()^2: the derivative of a complex abs() is
        # undefined at the origin, and the coherent sum is exactly 0 wherever channels
        # cancel perfectly -- which is precisely the case this metric exists to detect.
        s = z.sum(dim=-1)
        coherent = s.real.pow(2) + s.imag.pow(2)
        incoherent = (z.real.pow(2) + z.imag.pow(2)).sum(dim=-1)
        return coherent / (n * incoherent).clamp_min(EPS)

    def slsc(self, iq: torch.Tensor) -> torch.Tensor:
        z = self._to_complex(iq)
        _, t, n = z.shape
        win = min(self.window, t)
        pool = lambda v: F.avg_pool1d(v.transpose(1, 2), win, stride=win).transpose(1, 2)
        power = z.real.pow(2) + z.imag.pow(2)
        acc, lags = 0.0, 0
        for m in range(1, min(self.max_lag, n - 1) + 1):
            a, b = z[..., : n - m], z[..., m:]
            num = pool(a.real * b.real + a.imag * b.imag)
            prod = pool(power[..., : n - m]) * pool(power[..., m:])
            # The floor must go *inside* the sqrt and scale with the signal: sqrt has an
            # infinite derivative at 0, so clamping the result still yields NaN gradients
            # wherever two channels are both silent, and a fixed absolute floor explodes
            # once the data is normalised.
            floor = 1e-8 * prod.mean().detach().clamp_min(EPS)
            acc = acc + (num / torch.sqrt(prod + floor)).mean(dim=-1)
            lags += 1
        return acc / max(lags, 1)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (F.l1_loss(self.cf(pred), self.cf(target))
                + F.l1_loss(self.slsc(pred), self.slsc(target)))


def kspace_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    L1 on the spatial-frequency spectrum across the aperture. Grating lobes from a sparse
    layout appear as discrete peaks in this axis, so penalising it attacks aliasing directly
    instead of waiting for it to show up as image-domain error.
    """
    kp = torch.fft.fft(iq_to_complex(pred), dim=-1)
    kt = torch.fft.fft(iq_to_complex(target), dim=-1)
    return (kp - kt).abs().sum() / kt.abs().sum().clamp_min(EPS)


class ChannelRecoveryLoss(nn.Module):
    """L = w_iq*L_iq + w_beam*L_beam + w_coh*L_coh + w_k*L_kspace, each term normalised."""

    def __init__(self, cfg: Optional[LossConfig] = None,
                 beamformer: Optional[DifferentiableDASBeamformer] = None):
        super().__init__()
        cfg = cfg or LossConfig()
        self.cfg = cfg
        self.beamformer = beamformer
        self.coherence = CoherenceLoss(cfg.slsc_max_lag, cfg.slsc_window)

    def forward(self, pred_iq: torch.Tensor, target_iq: torch.Tensor, mask: torch.Tensor):
        cfg = self.cfg
        n = target_iq.shape[-1]
        m = mask.detach().view(1, 1, 1, n).to(target_iq.dtype)

        # Normalised per region rather than with one blended weight map: a single denominator
        # would be dominated by the measured channels' energy, so under dc_mode="replace" --
        # where measured error is identically 0 -- the reported "iq" would read ~0.75x the
        # true gap error and no longer be an NMSE you can compare against 1.0 = zero-filling.
        terms = {"iq_missing": masked_nmse(pred_iq, target_iq, 1.0 - m)}
        l_iq = cfg.missing_weight * terms["iq_missing"]
        if cfg.measured_weight > 0:
            terms["iq_measured"] = masked_nmse(pred_iq, target_iq, m)
            l_iq = l_iq + cfg.measured_weight * terms["iq_measured"]
        terms["iq"] = l_iq
        total = cfg.w_iq * l_iq

        if self.beamformer is not None and cfg.w_beam > 0:
            beam_t = self.beamformer(target_iq)
            beam_p = self.beamformer(pred_iq)
            ref = envelope(beam_t, dim=1).amax(dim=(-2, -1), keepdim=True).detach()
            img_t = log_envelope(beam_t, cfg.beam_dynamic_range, ref)
            img_p = log_envelope(beam_p, cfg.beam_dynamic_range, ref)
            # Divided by the variance of the reference image so the term is dimensionless
            # like the others. A raw MSE on a [0,1] log-compressed image sits around 1e-2 and
            # would silently contribute ~1% of the total at w_beam=1.0, i.e. the downstream
            # objective would appear enabled while having almost no influence.
            terms["beam"] = F.mse_loss(img_p, img_t) / img_t.var().detach().clamp_min(EPS)
            total = total + cfg.w_beam * terms["beam"]

        if cfg.w_coherence > 0:
            terms["coherence"] = self.coherence(pred_iq, target_iq)
            total = total + cfg.w_coherence * terms["coherence"]

        if cfg.w_kspace > 0:
            terms["kspace"] = kspace_loss(pred_iq, target_iq)
            total = total + cfg.w_kspace * terms["kspace"]

        terms["total"] = total
        return total, {k: float(v.detach()) for k, v in terms.items()}


# =====================================================================================
# 7. Validation metrics
# =====================================================================================

def _gaussian_window(size: int, sigma: float, device, dtype) -> torch.Tensor:
    g = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2.0
    g = torch.exp(-g.pow(2) / (2 * sigma**2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).view(1, 1, size, size)


def ssim(a: torch.Tensor, b: torch.Tensor, size: int = 11, sigma: float = 1.5,
         data_range: float = 1.0) -> torch.Tensor:
    """SSIM on [B,1,H,W] images in [0, data_range]. Use on the log-compressed B-mode."""
    k = _gaussian_window(size, sigma, a.device, a.dtype)
    pad = size // 2
    blur = lambda v: F.conv2d(F.pad(v, (pad,) * 4, mode="reflect"), k)
    mu_a, mu_b = blur(a), blur(b)
    va = blur(a * a) - mu_a * mu_a
    vb = blur(b * b) - mu_b * mu_b
    vab = blur(a * b) - mu_a * mu_b
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    s = ((2 * mu_a * mu_b + c1) * (2 * vab + c2)) / ((mu_a**2 + mu_b**2 + c1) * (va + vb + c2))
    return s.mean()


def psnr(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    return 10.0 * torch.log10(data_range**2 / F.mse_loss(pred, target).clamp_min(EPS))


def phase_rmse(pred_iq: torch.Tensor, target_iq: torch.Tensor,
               mask: Optional[torch.Tensor] = None, amp_percentile: float = 0.5):
    """
    (RMS phase error in radians, fraction of samples where it is defined).

    Only samples whose GT envelope exceeds `amp_percentile` are scored -- the phase of noise
    is uniform and would swamp the mean. Samples where the *prediction* has no energy are
    excluded too, and reported via the second return value: without that, a zero-filled
    baseline scores a perfect 0.0 rad, because angle(0 * conj(z)) is 0. Always read the two
    numbers together; a low RMSE at a low valid fraction means the channel is simply dead.
    """
    zp, zt = iq_to_complex(pred_iq), iq_to_complex(target_iq)
    err = torch.angle(zp * torch.conj(zt)).abs()
    amp_t, amp_p = zt.abs(), zp.abs()
    flat = amp_t.flatten(1).float()
    # torch.quantile caps out around 2**24 elements per reduction, which a long RF record
    # reaches; a strided subsample estimates the threshold just as well.
    stride = max(1, flat.shape[1] // (1 << 20))
    thresh = torch.quantile(flat[:, ::stride], amp_percentile, dim=1).view(-1, 1, 1)
    region = (amp_t > thresh).to(err.dtype)
    if mask is not None:
        region = region * (1.0 - mask.detach().view(1, 1, -1)).to(err.dtype)
    sel = region * (amp_p > 1e-3 * amp_t).to(err.dtype)
    rmse = torch.sqrt((err.pow(2) * sel).sum() / sel.sum().clamp_min(EPS))
    return rmse, sel.sum() / region.sum().clamp_min(EPS)


def channel_correlation(pred_iq: torch.Tensor, target_iq: torch.Tensor,
                        mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Mean per-channel complex correlation magnitude (1.0 = perfect waveform recovery)."""
    zp, zt = iq_to_complex(pred_iq), iq_to_complex(target_iq)
    num = (zp * torch.conj(zt)).sum(dim=1).abs()
    den = torch.sqrt(zp.abs().pow(2).sum(dim=1) * zt.abs().pow(2).sum(dim=1)).clamp_min(EPS)
    corr = num / den                                          # [B, N]
    if mask is None:
        return corr.mean()
    # expand_as before summing: a [1,N] weight would be summed against a [B,N] numerator and
    # inflate the mean by a factor of B, which reads as a correlation above 1.
    sel = (1.0 - mask.detach().view(1, -1)).to(corr.dtype).expand_as(corr)
    return (corr * sel).sum() / sel.sum().clamp_min(EPS)


def gcnr(image: torch.Tensor, roi: torch.Tensor, background: torch.Tensor,
         bins: int = 64) -> float:
    """
    Generalised contrast-to-noise ratio: 1 - histogram overlap between a lesion ROI and the
    background. Bounded in [0,1] and insensitive to gain/log settings, unlike plain CNR.
    """
    a, b = image[roi].flatten(), image[background].flatten()
    lo = torch.minimum(a.min(), b.min())
    hi = torch.maximum(a.max(), b.max())
    ha = torch.histc(a, bins=bins, min=float(lo), max=float(hi))
    hb = torch.histc(b, bins=bins, min=float(lo), max=float(hi))
    ha, hb = ha / ha.sum().clamp_min(EPS), hb / hb.sum().clamp_min(EPS)
    return float(1.0 - torch.minimum(ha, hb).sum())


@torch.no_grad()
def spatial_bandwidth_report(iq: torch.Tensor, geom: ArrayGeometry, mask_cfg: MaskConfig,
                             energy_frac: float = 0.99, verbose: bool = True) -> dict:
    """
    Feasibility gate. Run this on representative data *before* training anything.

    Transforms the aperture axis and asks how many spatial-frequency bins actually carry the
    wavefield. Sub-sampling to `active` of `total` channels retains that fraction of the
    independent spatial degrees of freedom, so if the occupied fraction exceeds it, the
    unmeasured channels are not determined by the measured ones and the reconstruction is
    ill-posed -- the loss will plateau and the plateau is not an architecture problem.

    This measures the real occupancy, including whatever margin element directivity and
    depth-limited angular support provide, so it is the number to trust over the analytic
    2*pitch/lambda bound.
    """
    k = torch.fft.fft(iq_to_complex(iq), dim=-1)
    p = (k.real.pow(2) + k.imag.pow(2)).sum(dim=(0, 1))
    p = p / p.sum().clamp_min(EPS)
    srt, _ = torch.sort(p, descending=True)
    n_bins = int(torch.searchsorted(torch.cumsum(srt, 0), energy_frac)) + 1
    occupancy = n_bins / p.numel()
    budget = mask_cfg.active_channels / mask_cfg.total_channels
    rep = {
        "pitch_per_wavelength": geom.pitch_per_wavelength,
        "occupied_bins": n_bins,
        "occupancy": occupancy,
        "channel_budget": budget,
        "headroom": budget - occupancy,
        "feasible": occupancy < budget,
    }
    if verbose:
        verdict = "FEASIBLE" if rep["feasible"] else "ILL-POSED"
        print(f"spatial bandwidth: pitch/lambda={rep['pitch_per_wavelength']:.3f}  "
              f"occupancy={occupancy:.3f} ({n_bins}/{p.numel()} bins @ {energy_frac:.0%} "
              f"energy)  budget={budget:.3f}  headroom={rep['headroom']:+.3f}  -> {verdict}")
        if not rep["feasible"]:
            print("  the wavefield needs more independent spatial modes than the retained "
                  "channels can carry; lower f0, narrow the angular support, or keep more "
                  "channels before blaming the network")
    return rep


def lateral_fwhm(bmode_db: torch.Tensor, x_axis: torch.Tensor, depth_index: int,
                 drop_db: float = 6.0) -> float:
    """
    Width of the point-spread function at -`drop_db`, in metres, by linear interpolation on
    one depth row. Read this together with side-lobe level: a recovery that sharpens the main
    lobe while raising side lobes has not matched the full array.
    """
    row = bmode_db[depth_index]
    peak = int(torch.argmax(row))
    target = row[peak] - drop_db

    def cross(rng):
        prev = peak
        for i in rng:
            if row[i] < target:
                f = (row[prev] - target) / (row[prev] - row[i]).clamp_min(EPS)
                return float(x_axis[prev] + f * (x_axis[i] - x_axis[prev]))
            prev = i
        return None

    left = cross(range(peak - 1, -1, -1))
    right = cross(range(peak + 1, row.numel()))
    if left is None or right is None:
        return float("nan")
    return abs(right - left)


@torch.no_grad()
def evaluate(pred_iq: torch.Tensor, target_iq: torch.Tensor, mask: torch.Tensor,
             beamformer: Optional[DifferentiableDASBeamformer] = None,
             dynamic_range: float = 50.0) -> dict:
    ph_rmse, ph_valid = phase_rmse(pred_iq, target_iq, mask)
    out = {
        "rf_nmse": float(masked_nmse(pred_iq, target_iq)),
        "rf_nmse_missing": float(
            masked_nmse(pred_iq, target_iq, (1.0 - mask.view(1, 1, 1, -1)))
        ),
        "phase_rmse_missing_rad": float(ph_rmse),
        "phase_valid_frac": float(ph_valid),
        "chan_corr_missing": float(channel_correlation(pred_iq, target_iq, mask)),
    }
    if beamformer is not None:
        bt, bp = beamformer(target_iq), beamformer(pred_iq)
        ref = envelope(bt, dim=1).amax(dim=(-2, -1), keepdim=True)
        it = log_envelope(bt, dynamic_range, ref).unsqueeze(1)
        ip = log_envelope(bp, dynamic_range, ref).unsqueeze(1)
        out["bmode_ssim"] = float(ssim(ip, it))
        out["bmode_psnr_db"] = float(psnr(ip, it))
    return out


# =====================================================================================
# 8. Synthetic wavefield simulator
# =====================================================================================

class PlaneWaveScattererSimulator:
    """
    Analytic RF from point scatterers under a plane-wave transmit, generated in closed form
    so the ground truth is exact and needs no Hilbert transform:

        s_n(t) = sum_k a_k * G(t - tau_kn) * exp(i 2*pi*f0*(t - tau_kn))
        tau_kn = (x_k sin(th) + z_k cos(th))/c + |p_k - e_n|/c

    Includes 1/sqrt(z) spreading and cosine element directivity. Use `bright_targets=True`
    for resolution/side-lobe study and speckle for SSIM and gCNR, which are meaningless on
    isolated point targets.
    """

    def __init__(self, geom: ArrayGeometry, num_cycles: float = 2.0, device=None):
        self.geom = geom
        self.sigma = num_cycles / (2.0 * geom.f0)
        self.device = device
        self.x_el = geom.element_positions(device=device)
        self.t = torch.arange(geom.num_time_samples, device=device,
                              dtype=torch.float32) / geom.fs + geom.t0

    def _accumulate(self, xs, zs, amps, chunk: int = 32) -> torch.Tensor:
        g, out = self.geom, None
        for lo in range(0, xs.numel(), chunk):
            xk = xs[lo : lo + chunk].view(-1, 1, 1)
            zk = zs[lo : lo + chunk].view(-1, 1, 1)
            ak = amps[lo : lo + chunk].view(-1, 1, 1)
            dx = xk - self.x_el.view(1, 1, -1)
            dist = torch.sqrt(zk.pow(2) + dx.pow(2))
            tau = (xk * math.sin(g.tx_angle) + zk * math.cos(g.tx_angle)) / g.c + dist / g.c
            u = self.t.view(1, -1, 1) - tau
            gain = ak / torch.sqrt(zk.clamp_min(1e-4)) * (zk / dist)   # spreading, directivity
            pulse = gain * torch.exp(-u.pow(2) / (2 * self.sigma**2))
            contrib = torch.complex(pulse * torch.cos(2 * math.pi * g.f0 * u),
                                    pulse * torch.sin(2 * math.pi * g.f0 * u))
            contrib = contrib.sum(dim=0)
            out = contrib if out is None else out + contrib
        return out

    def sample(self, num_speckle: int = 400, bright_targets: bool = True,
               lesion: Optional[tuple] = None, generator=None) -> torch.Tensor:
        """One frame as [2, T, N]. `lesion` = (x, z, radius) is an anechoic void for gCNR."""
        g = self.geom
        half = g.num_channels * g.pitch / 2.0
        rnd = lambda n: torch.rand(n, device=self.device, generator=generator)

        xs = (rnd(num_speckle) - 0.5) * 1.6 * half
        zs = 3e-3 + rnd(num_speckle) * (g.max_depth * 0.85 - 3e-3)
        amps = 0.3 + 0.7 * rnd(num_speckle)
        if lesion is not None:
            lx, lz, lr = lesion
            keep = ((xs - lx).pow(2) + (zs - lz).pow(2)).sqrt() > lr
            xs, zs, amps = xs[keep], zs[keep], amps[keep]
        if bright_targets:
            n_pt = 3
            px = (rnd(n_pt) - 0.5) * 1.2 * half
            pz = 5e-3 + rnd(n_pt) * (g.max_depth * 0.8 - 5e-3)
            xs = torch.cat([xs, px])
            zs = torch.cat([zs, pz])
            amps = torch.cat([amps, torch.full((n_pt,), 12.0, device=self.device)])

        z = self._accumulate(xs, zs, amps)
        iq = torch.stack([z.real, z.imag], dim=0)
        return iq / iq.abs().amax().clamp_min(EPS)

    def batch(self, batch_size: int, generator=None, **kw) -> torch.Tensor:
        return torch.stack([self.sample(generator=generator, **kw) for _ in range(batch_size)])


# =====================================================================================
# 9. Baselines
# =====================================================================================

def fixed_mask(cfg: MaskConfig, kind: str = "uniform", generator=None) -> torch.Tensor:
    """
    Reference layouts to beat. `uniform` is the aliasing-prone regular layout the STE is
    supposed to improve on; `random` is the incoherent-artefact control that isolates how
    much of the gain comes from learning the layout rather than merely breaking periodicity.
    """
    cfg.validate()
    g, k, ng = cfg.group_size, cfg.active_per_group, cfg.num_groups
    mask = torch.zeros(1, cfg.total_channels)
    for gi in range(ng):
        if kind == "uniform":
            sel = torch.arange(k)
        elif kind == "random":
            sel = torch.randperm(g, generator=generator)[:k]
        else:
            raise ValueError(f"unknown baseline layout {kind!r}")
        mask[0, gi * g + sel] = 1.0
    return mask


def linear_interp_fill(sparse_iq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Classical baseline: linear interpolation across the aperture, applied to I and Q
    separately. This is the number the network has to beat to justify its existence.
    """
    n = sparse_iq.shape[-1]
    m = mask.detach().reshape(-1).round()
    known = torch.nonzero(m > 0).flatten()
    if known.numel() < 2:
        return sparse_iq.clone()
    pos = torch.arange(n, device=sparse_iq.device, dtype=sparse_iq.dtype)
    kpos = known.to(sparse_iq.dtype)
    hi = torch.clamp(torch.bucketize(pos, kpos, right=True), 1, known.numel() - 1)
    lo = hi - 1
    x0, x1 = kpos[lo], kpos[hi]
    w = ((pos - x0) / (x1 - x0).clamp_min(EPS)).clamp(0.0, 1.0).view(1, 1, 1, n)
    v0 = sparse_iq.index_select(-1, known[lo])
    v1 = sparse_iq.index_select(-1, known[hi])
    filled = v0 * (1 - w) + v1 * w
    mv = m.view(1, 1, 1, n).to(sparse_iq.dtype)
    return mv * sparse_iq + (1 - mv) * filled


# =====================================================================================
# 10. Training
# =====================================================================================

def build_optimizer(model: ReceiverChannelRecoveryNet, net_lr: float = 2e-4,
                    mask_lr: float = 5e-2, weight_decay: float = 1e-5):
    """
    Two parameter groups. The mask needs a much larger step and no weight decay: decay would
    pull all logits toward zero, where top-k ties are decided by noise, and a shared learning
    rate makes the layout either frozen or thrashing.
    """
    mask_params = [model.mask_layer.mask_weights]
    mask_ids = {id(p) for p in mask_params}
    net_params = [p for p in model.parameters() if id(p) not in mask_ids]
    return torch.optim.AdamW([
        {"params": net_params, "lr": net_lr, "weight_decay": weight_decay},
        {"params": mask_params, "lr": mask_lr, "weight_decay": 0.0},
    ])


def train(model: ReceiverChannelRecoveryNet, simulator: PlaneWaveScattererSimulator,
          criterion: ChannelRecoveryLoss, steps: int = 200, batch_size: int = 2,
          mask_warmup_steps: int = 20, log_every: int = 25, grad_clip: float = 1.0,
          device: str = "cpu", verbose: bool = True,
          frames: Optional[torch.Tensor] = None) -> dict:
    """
    Joint training of the layout and the reconstruction network.

    `frames` [K,2,T,N] trains on a fixed set (needed for a real train/val split, and for
    capacity checks: a correct architecture must be able to drive the loss toward 0 on a
    handful of frames). Left as None, fresh frames are simulated every step, which is the
    regime to use for the actual result since it cannot overfit.

    The mask is held fixed for `mask_warmup_steps`: while the network is still random, the
    gradient reaching the layout is noise, and a layout that flips every step gives the
    convolutions a moving target.

    `hamming` is the number of channels that moved since the previous step and should decay to
    0. A high plateau has two causes and it is worth telling them apart before touching
    mask_lr: measured on a feasible geometry it goes 9.8 -> 0.0 over training, but on an
    ill-posed one (pitch/lambda past the bound in `ArrayGeometry`) it sits at ~13 flips/step
    indefinitely, because no layout is good enough to win the top-k and the search never
    settles. In that regime a fixed uniform layout actually outscores the learned one, since
    mask learning only adds thrash. Check `spatial_bandwidth_report` before assuming it is a
    tuning problem.
    """
    model.to(device).train()
    simulator.geom.check_spatial_sampling(model.mask_layer.cfg)
    opt = build_optimizer(model)
    history, skipped = [], 0
    prev_mask = model.mask_layer.hard_mask()
    model.mask_layer.freeze(prev_mask)
    if frames is not None:
        frames = frames.to(device)

    for step in range(steps):
        if step == mask_warmup_steps:
            model.mask_layer.unfreeze()
            if verbose:
                print(f"[step {step}] mask unfrozen -- joint layout optimisation begins")

        if frames is None:
            gt = simulator.batch(batch_size).to(device)
        else:
            sel = torch.randint(0, frames.shape[0], (batch_size,), device=device)
            gt = frames.index_select(0, sel)
        pred, mask, _ = model(gt)
        loss, terms = criterion(pred, gt, mask)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        # A single non-finite step corrupts every weight and every later loss reads NaN, so
        # the run looks broken from an event thousands of steps earlier. Drop the step and
        # count it instead; a rising count means a loss term needs its floors revisited.
        if torch.isfinite(gnorm):
            opt.step()
        else:
            skipped += 1
        terms["grad_norm"] = float(gnorm)

        cur = model.mask_layer.hard_mask()
        terms["hamming"] = int((cur != prev_mask).sum())
        terms["step"] = step
        prev_mask = cur
        history.append(terms)

        if verbose and (step % log_every == 0 or step == steps - 1):
            print(f"[step {step:4d}] " + "  ".join(
                f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                for k, v in terms.items() if k != "step"))

    final = model.mask_layer.freeze()
    if skipped and verbose:
        print(f"WARNING: skipped {skipped}/{steps} steps with non-finite gradients")
    return {"history": history, "final_mask": final, "skipped_steps": skipped,
            "layout": mask_report(final, model.mask_layer.cfg)}


@torch.no_grad()
def compare_baselines(model: ReceiverChannelRecoveryNet,
                      simulator: PlaneWaveScattererSimulator,
                      beamformer: DifferentiableDASBeamformer,
                      batch_size: int = 2, device: str = "cpu",
                      frames: Optional[torch.Tensor] = None) -> dict:
    """
    The comparison that actually supports the claim. `no_recovery` is the sub-sampled array
    as-is, `linear_interp` is the classical fix, `learned_mask` is the full method, and
    `uniform_mask` / `random_mask` reuse the trained weights on unlearned layouts to separate
    the contribution of the layout from that of the network.

    Note what `no_recovery` will tell you at 96/128: with f-number apodisation, delay-and-sum
    is already tolerant of 25% missing elements, so its B-mode SSIM is a *strong* baseline and
    an undertrained network scores worse than doing nothing. The channel-domain columns
    (rf_nmse_missing, chan_corr_missing) and the 64/128 case are where recovery has to earn
    its place; do not report the 96-channel B-mode alone.
    """
    model.to(device).eval()
    gt = simulator.batch(batch_size).to(device) if frames is None \
        else frames[:batch_size].to(device)
    learned = model.mask_layer.hard_mask().to(device)
    results = {}

    for name, mask in [("learned_mask", learned),
                       ("uniform_mask", fixed_mask(model.mask_layer.cfg, "uniform").to(device)),
                       ("random_mask", fixed_mask(model.mask_layer.cfg, "random").to(device))]:
        sparse = gt * mask.view(1, 1, 1, -1)
        results[name] = evaluate(model.reconstruct(sparse, mask), gt, mask, beamformer)
        if name == "learned_mask":
            results["no_recovery"] = evaluate(sparse, gt, mask, beamformer)
            results["linear_interp"] = evaluate(linear_interp_fill(sparse, mask), gt, mask,
                                                beamformer)
    return results


def export_hardware_layout(mask: torch.Tensor, cfg: MaskConfig) -> str:
    """Final layout as a per-AFE acquisition table, ready to hand to the firmware team."""
    m = mask.detach().reshape(-1).round().to(torch.int64).tolist()
    lines = [f"# learned layout: {sum(m)}/{len(m)} active, mode={cfg.mode}"]
    for gi in range(cfg.total_channels // cfg.afe_group_size):
        lo = gi * cfg.afe_group_size
        grp = m[lo : lo + cfg.afe_group_size]
        on = [lo + i for i, v in enumerate(grp) if v]
        lines.append(f"AFE{gi} ({lo:3d}-{lo + cfg.afe_group_size - 1:3d}): "
                     f"{sum(grp):2d} on  {''.join('X' if v else '.' for v in grp)}")
        lines.append(f"    enable = {on}")
    return "\n".join(lines)


# =====================================================================================
# 11. Self-test
# =====================================================================================

def _self_test() -> None:
    torch.manual_seed(0)
    ok = lambda name, cond: print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    print("\n1. analytic signal")
    t = torch.arange(256, dtype=torch.float32) / 40e6
    rf = torch.cos(2 * math.pi * 5e6 * t).view(1, 1, 256, 1).expand(1, 1, 256, 4).contiguous()
    iq = rf_to_iq(rf)
    env = envelope(iq)[0, 40:200]
    ok("real part preserved", torch.allclose(iq[:, 0], rf[:, 0], atol=1e-5))
    ok("envelope of a pure tone is flat", float(env.std() / env.mean()) < 0.02)

    print("\n2. hardware-constrained mask")
    for mode, active in [("block", 96), ("afe", 96), ("global", 96), ("block", 64)]:
        cfg = MaskConfig(mode=mode, active_channels=active)
        layer = HardwareConstrainedMaskLayer(cfg)
        sparse, mask = layer(torch.randn(2, 2, 32, 128))
        rep = mask_report(mask, cfg)
        per_group = mask.view(-1, cfg.group_size).sum(-1)
        ok(f"{mode}/{active}: {rep['active']} active, per-group budget respected",
           rep["active"] == active and bool((per_group == cfg.active_per_group).all()))
        if mode == "block" and active == 96:
            ok(f"  block mode bounds the dead run at 2 (got {rep['longest_off_run']})",
               rep["longest_off_run"] <= 2)
            ok(f"  AFE load balanced {rep['per_afe_group']}",
               len(set(rep["per_afe_group"])) == 1)
        ok("  masked columns are exactly zero",
           float(sparse[..., mask.view(-1) == 0].abs().max()) == 0.0)

    cfg = MaskConfig(always_on=(64, 65), always_off=(0,))
    layer = HardwareConstrainedMaskLayer(cfg)
    m = layer.hard_mask().view(-1)
    ok("always_on / always_off honoured", m[64] == 1 and m[65] == 1 and m[0] == 0)

    print("\n3. STE gradient reaches the layout")
    layer = HardwareConstrainedMaskLayer(MaskConfig())
    gt = torch.randn(2, 2, 64, 128)
    sparse, msk = layer(gt)
    # The loss must compare against the unmasked target. ||sparse||^2 alone has gradient
    # 2*m*gt^2 w.r.t. the mask, which is identically 0 on the disabled channels -- the layout
    # would then only ever get feedback about channels it already acquires.
    F.mse_loss(sparse, gt).backward()
    g = layer.mask_weights.grad.view(-1)
    off = msk.view(-1) == 0
    ok(f"all {int(off.sum())} disabled channels are scored -- this is what lets the layout "
       f"change", g is not None and float(g[off].abs().min()) > 0)
    ok("acquired channels score 0 here, because a measured channel has no masking error",
       float(g[~off].abs().max()) == 0.0)
    layer2 = HardwareConstrainedMaskLayer(MaskConfig(normalize_grad=False))
    s2, _ = layer2(gt)
    F.mse_loss(s2, gt).backward()
    ratio = float(layer2.mask_weights.grad.abs().mean() / g.abs().mean())
    ok(f"grad normalisation removes the B*2*T scale factor (x{ratio:.0f} without it)",
       ratio > 100)

    print("\n4. channel pixel shuffle")
    r, c, w = 4, 2, 32
    x = torch.arange(c * r * w, dtype=torch.float32).view(1, c * r, 1, w)
    y = ChannelPixelShuffle1D(r)(x)
    ref = torch.stack([x[0, ci * r + j, 0] for ci in range(c) for j in range(r)])
    ref = ref.view(c, r, w).permute(0, 2, 1).reshape(c, w * r)
    ok("out[c,w*r+j] == in[c*r+j,w]", torch.equal(y[0, :, 0], ref))
    ok("shape [1,8,T,32] -> [1,2,T,128]", tuple(ChannelPixelShuffle1D(4)(
        torch.randn(1, 8, 16, 32)).shape) == (1, 2, 16, 128))

    print("\n5. encoder tracks align with pixel-shuffle blocks")
    probe = nn.Sequential(
        nn.Conv2d(1, 1, (3, 4), stride=(1, 2), padding=(1, 1), bias=False),
        nn.Conv2d(1, 1, (3, 4), stride=(1, 2), padding=(1, 1), bias=False),
    )
    for p in probe.parameters():
        nn.init.constant_(p, 1.0)
    imp = torch.zeros(1, 1, 1, 128, requires_grad=True)
    track = 7
    probe(imp)[0, 0, 0, track].backward()
    rf_idx = torch.nonzero(imp.grad[0, 0, 0]).flatten()
    centre = float(rf_idx.float().mean())
    ok(f"track {track} receptive field centred on channels [{4*track}..{4*track+3}] "
       f"(centre {centre:.1f}, want {4*track+1.5})", abs(centre - (4 * track + 1.5)) < 0.01)

    print("\n6. network shapes and data consistency")
    geom = ArrayGeometry(num_time_samples=128)
    model = ReceiverChannelRecoveryNet(MaskConfig(), NetConfig(width=16))
    gt = torch.randn(2, 2, 128, 128)
    pred, mask, sparse = model(gt)
    ok("output [2,2,128,128]", tuple(pred.shape) == (2, 2, 128, 128))
    keep = mask.view(-1) > 0
    ok("dc_mode=replace reproduces measured channels bit-exactly",
       torch.equal(pred[..., keep], gt[..., keep]))
    ok("unmeasured channels are synthesised (non-zero)",
       float(pred[..., ~keep].abs().max()) > 0)
    direct = ReceiverChannelRecoveryNet(MaskConfig(), NetConfig(width=16,
                                                               direct_shuffle_output=True))
    ok("literal-spec variant (8 maps -> shuffle -> 2ch) also runs",
       tuple(direct(gt)[0].shape) == (2, 2, 128, 128))
    F.mse_loss(pred, gt).backward()
    mg = model.mask_layer.mask_weights.grad.view(-1)
    ok("end to end, every channel gets a layout gradient (acquire vs. synthesise)",
       int((mg != 0).sum()) == 128)

    print("\n7. differentiable beamformer")
    bf = DifferentiableDASBeamformer(geom, num_depths=64)
    sim = PlaneWaveScattererSimulator(geom)
    frame = sim.batch(1, num_speckle=40)
    frame.requires_grad_(True)
    beam = bf(frame)
    ok("beam [1,2,64,128]", tuple(beam.shape) == (1, 2, 64, 128))
    log_envelope(beam).mean().backward()
    ok("gradient flows through grid_sample delays",
       frame.grad is not None and float(frame.grad.abs().sum()) > 0)
    focus = log_envelope(bf(frame.detach()), 50.0)[0]
    ok(f"a point target focuses (peak {float(focus.max()):.2f} > mean "
       f"{float(focus.mean()):.2f})", float(focus.max()) > float(focus.mean()) + 0.3)

    print("\n8. losses and metrics")
    crit = ChannelRecoveryLoss(LossConfig(), bf)
    gt = sim.batch(2, num_speckle=60)
    pred, mask, sparse = model(gt)
    loss, terms = crit(pred, gt, mask)
    ok(f"all terms finite {list(terms)}", all(math.isfinite(v) for v in terms.values()))
    zero, _ = crit(gt, gt, mask)
    ok(f"loss is ~0 for a perfect reconstruction ({float(zero):.2e})", float(zero) < 1e-6)
    metrics = evaluate(pred, gt, mask, bf)
    ok(f"metrics finite {metrics}", all(math.isfinite(v) for v in metrics.values()))
    ok("SSIM(x,x) == 1", abs(float(ssim(gt[:, :1, :64], gt[:, :1, :64])) - 1.0) < 1e-4)
    ok("channel correlation is bounded by 1 for any batch size",
       all(float(channel_correlation(gt[:b], gt[:b], mask)) <= 1.0 + 1e-5 for b in (1, 2)))
    ok("channel correlation of a perfect reconstruction is 1",
       abs(float(channel_correlation(gt, gt, mask)) - 1.0) < 1e-4)

    print("\n8b. image-domain metrics on a physical scene")
    lz, lr = float(geom.max_depth) * 0.45, 4e-3
    speckle = sim.batch(1, num_speckle=900, bright_targets=False, lesion=(0.0, lz, lr))
    img = log_envelope(bf(speckle))[0]
    zz = bf.z_axis.view(-1, 1).expand_as(img)
    xx = bf.x_axis.view(1, -1).expand_as(img)
    dist = torch.sqrt((xx - 0.0) ** 2 + (zz - lz) ** 2)
    roi, bg = dist < lr * 0.7, (dist > lr * 1.4) & (dist < lr * 2.6)
    g = gcnr(img, roi, bg)
    ok(f"gCNR separates an anechoic lesion from speckle ({g:.3f} > 0.3)", g > 0.3)
    ok(f"gCNR of a region against itself is ~0 ({gcnr(img, bg, bg):.3f})",
       gcnr(img, bg, bg) < 0.05)

    pt_z = float(geom.max_depth) * 0.5
    single = sim._accumulate(torch.tensor([0.0]), torch.tensor([pt_z]), torch.tensor([1.0]))
    point = torch.stack([single.real, single.imag], dim=0).unsqueeze(0)
    db = 20 * torch.log10(envelope(bf(point), dim=1)[0].clamp_min(1e-12))
    d_idx = int(torch.argmin((bf.z_axis - pt_z).abs()))
    fwhm = lateral_fwhm(db, bf.x_axis, d_idx)
    diffraction = geom.wavelength * bf.f_number
    ok(f"point-target lateral FWHM {fwhm*1e3:.2f} mm is within 3x the diffraction limit "
       f"({diffraction*1e3:.2f} mm)", math.isfinite(fwhm) and fwhm < 3 * diffraction)

    print("\n9. feasibility gate, baselines and spatial sampling")
    ok(f"default geometry is Nyquist-sampled (pitch/lambda="
       f"{geom.pitch_per_wavelength:.3f} <= 0.5)", geom.pitch_per_wavelength <= 0.5)
    cfg96 = MaskConfig(active_channels=96)
    probe = sim.batch(2, num_speckle=300)
    r_ok = spatial_bandwidth_report(probe, geom, cfg96, verbose=False)
    ok(f"default geometry passes the 96/128 gate (occupancy {r_ok['occupancy']:.3f} < "
       f"budget {r_ok['channel_budget']:.3f})", r_ok["feasible"])
    # Occupancy is a property of the scene as well as the array -- a shallower record spans a
    # narrower angular range -- so the probe must use the same depth range as the demo.
    crit_geom = ArrayGeometry(num_time_samples=256, f0=2.5e6)
    r_bad = spatial_bandwidth_report(
        PlaneWaveScattererSimulator(crit_geom).batch(2, num_speckle=300), crit_geom, cfg96,
        verbose=False)
    ok(f"a critically sampled array (pitch/lambda=0.487) is correctly flagged ILL-POSED "
       f"(occupancy {r_bad['occupancy']:.3f} > 0.75)", not r_bad["feasible"])
    ok("occupancy grows with pitch/lambda, as 2*pitch/lambda predicts",
       r_bad["occupancy"] > r_ok["occupancy"])
    w_missing = 1 - mask.view(1, 1, 1, -1)
    interp = linear_interp_fill(sparse, mask)
    ok("linear interp keeps measured channels", torch.allclose(
        interp[..., mask.view(-1) > 0], gt[..., mask.view(-1) > 0], atol=1e-6))
    e_interp = float(masked_nmse(interp, gt, w_missing))
    e_zeros = float(masked_nmse(sparse, gt, w_missing))
    ok(f"linear interp beats zero-filling on the gaps ({e_interp:.3f} < {e_zeros:.3f})",
       e_interp < e_zeros)
    aliased = ArrayGeometry(num_time_samples=128, f0=5e6)
    a_gt = PlaneWaveScattererSimulator(aliased).batch(1, num_speckle=60)
    a_sparse = a_gt * mask.view(1, 1, 1, -1)
    ok("on an aliased array (pitch/lambda=0.97) interpolation is worse than zeros -- "
       "the reference itself is invalid",
       float(masked_nmse(linear_interp_fill(a_sparse, mask), a_gt, w_missing)) > 1.0)
    ok("zero-filling has a near-zero valid phase fraction, so its 0 rad RMSE is not a win",
       float(phase_rmse(sparse, gt, mask)[1]) < 0.05)

    print("\n10. optimisation is stable and reduces the loss")
    model = ReceiverChannelRecoveryNet(MaskConfig(), NetConfig(width=16))
    opt = build_optimizer(model)
    gt = sim.batch(2, num_speckle=60)
    before, finite = None, True
    for _ in range(8):
        pred, mask, _ = model(gt)
        loss, _ = crit(pred, gt, mask)
        before = float(loss) if before is None else before
        opt.zero_grad(set_to_none=True)
        loss.backward()
        finite &= all(torch.isfinite(p.grad).all().item()
                      for p in model.parameters() if p.grad is not None)
        opt.step()
    ok("all gradients stayed finite (SLSC sqrt floor)", finite)
    ok(f"loss {before:.4f} -> {float(loss):.4f}", float(loss) < before)


def _demo() -> None:
    torch.manual_seed(0)
    geom = ArrayGeometry(num_time_samples=256)
    mask_cfg = MaskConfig(mode="block", active_channels=96)
    model = ReceiverChannelRecoveryNet(mask_cfg, NetConfig(width=24))
    bf = DifferentiableDASBeamformer(geom, num_depths=96, f_number=1.5)
    sim = PlaneWaveScattererSimulator(geom)
    crit = ChannelRecoveryLoss(LossConfig(), bf)

    n_par = sum(p.numel() for p in model.parameters())
    print(f"\nmodel parameters: {n_par/1e6:.2f} M   bottleneck tracks: 32   "
          f"active channels: {mask_cfg.active_channels}/{mask_cfg.total_channels}")

    print("\n--- feasibility gate (run this before any training) ---")
    geom.check_spatial_sampling(mask_cfg)
    probe = sim.batch(2, num_speckle=300)
    spatial_bandwidth_report(probe, geom, mask_cfg)
    print(f"  sweep at fixed 0.3 mm pitch, budget {mask_cfg.active_channels}/"
          f"{mask_cfg.total_channels}:")
    for f0 in (1.0e6, 2.0e6, 2.5e6, 5.0e6):
        alt = ArrayGeometry(num_time_samples=256, f0=f0)
        r = spatial_bandwidth_report(
            PlaneWaveScattererSimulator(alt).batch(1, num_speckle=300), alt, mask_cfg,
            verbose=False)
        print(f"  f0={f0/1e6:4.2f} MHz  pitch/lambda={r['pitch_per_wavelength']:.3f}  "
              f"occupancy={r['occupancy']:.3f}  "
              f"{'feasible' if r['feasible'] else 'ILL-POSED'}")

    print("\n--- smoke training (short; raise `steps` for real runs) ---")
    out = train(model, sim, crit, steps=40, batch_size=1, mask_warmup_steps=10, log_every=10)

    print("\n--- learned layout ---")
    print(export_hardware_layout(out["final_mask"], mask_cfg))
    print(f"longest disabled run: {out['layout']['longest_off_run']}")

    print("\n--- baselines (40 steps only; the columns and ordering are the point, "
          "not the absolute values) ---")
    res = compare_baselines(model, sim, bf, batch_size=1)
    keys = ["rf_nmse_missing", "chan_corr_missing", "phase_rmse_missing_rad",
            "phase_valid_frac", "bmode_ssim"]
    print(f"{'method':<15}" + "".join(f"{k:>24}" for k in keys))
    for name, m in res.items():
        print(f"{name:<15}" + "".join(f"{m[k]:>24.4f}" for k in keys))
    print("\nRead phase_rmse together with phase_valid_frac: no_recovery scores 0 rad only "
          "because it has no energy to be wrong about.")
    print("40 steps is far too few for the network to beat linear_interp -- see 'Reference "
          "results' in the module docstring for converged 1200-step numbers.")


if __name__ == "__main__":
    print("=" * 86)
    print("SELF-TEST")
    print("=" * 86)
    _self_test()
    print("\n" + "=" * 86)
    print("DEMO")
    print("=" * 86)
    _demo()
