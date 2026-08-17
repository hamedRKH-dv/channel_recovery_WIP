"""
Moveout phase alignment -- make neighbouring channels coherent before inpainting.

On the Immersion UT freeze, lag-1 *complex* correlation across the aperture is ~0.05-0.12
while the envelope lag-1 autocorrelation is ~0.88. The envelope is smooth; the carrier phase
is not, because a scatterer's echo reaches element n later than the apex by the hyperbolic
moveout

    tau(t, n) = (sqrt(z(t)^2 + x_n^2) - z(t)) / c,     z(t) = c * (t0 + t/fs) / 2

and one sample of moveout at f0 is a large phase step. Rotating each (time, channel) sample
by exp(+i 2*pi*f0*tau) removes that ramp, so I/Q interpolation across channels becomes a
sensible operation instead of averaging incoherent phasors. Delay-compensated training is
what took SSIM 0.74 -> 0.95 for sparse RF channel interpolation in NoGL-Net (IUS 2025).

This is phase-only compensation: no resampling along fast time, so it is exactly invertible
and costs one complex multiply. Cheaper and more stable than interpolating the time axis, at
the price of leaving the envelope's moveout in place -- the network still has to bridge that,
which is the easy part given the 0.88 envelope correlation.

`z(t)` assumes the apex is on the array axis and a zero-angle plane-wave transmit, so it is
approximate for the steered profiles. It is applied and undone around the network, so metrics
stay in the original I/Q domain.

MEASURED OUTCOME ON THE v0.1 FREEZE -- READ BEFORE REUSING THIS
Alignment did NOT help (0.247 vs 0.224 control), and the coherence gain that motivated it is
entirely the depth-INDEPENDENT `2*pi*f0*|x|/c` ramp -- a fixed per-channel rotation the first
conv layer absorbs for free. The depth-dependent curvature, i.e. the actual moveout
compensation, is inert here (coherence 0.2371 -> 0.2370). Cause: 19.1 mm aperture half-width
against 3.91 mm max depth, so the hyperbola is far outside the moveout regime. A coherence
gain alone is not evidence for this transform; see docs/EXPERIMENTS.md and the test
`test_alignment_coherence_gain_is_only_a_static_per_channel_phase`.
"""

from __future__ import annotations

import math

import torch

from .geometry import ArrayGeometry

# ponytail: apex assumed on-axis (no per-scanline moveout), so steered profiles are only
# partially flattened. Upgrade path is a per-transmit-angle tau, once the freeze exposes the
# steering angle per frame.


def moveout_phase(geom: ArrayGeometry, device=None) -> torch.Tensor:
    """Phase ramp to undo, as [T, N] radians."""
    t = torch.arange(geom.num_time_samples, device=device, dtype=torch.float32)
    z = ((geom.t0 + t / geom.fs) * geom.c / 2.0).clamp_min(1e-6).view(-1, 1)   # [T,1]
    x = geom.element_positions(device=device).view(1, -1)                      # [1,N]
    tau = (torch.sqrt(z * z + x * x) - z) / geom.c
    return 2.0 * math.pi * geom.f0 * tau


def rotation_planes(geom: ArrayGeometry, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """(cos, sin) of the moveout phase, each [1, 1, T, N] and ready to broadcast over [B,2,T,N]."""
    phi = moveout_phase(geom, device)
    return torch.cos(phi)[None, None], torch.sin(phi)[None, None]


def rotate_iq(iq: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
              inverse: bool = False) -> torch.Tensor:
    """
    Multiply [B,2,T,N] analytic I/Q by exp(+i*phi) (or exp(-i*phi) when `inverse`).

    Unit modulus, so zeroed (unmeasured) channels stay exactly zero and the acquisition mask
    commutes with the transform.
    """
    if iq.shape[1] != 2:
        raise ValueError(f"expected [B,2,T,N] analytic I/Q, got {tuple(iq.shape)}")
    s = -sin if inverse else sin
    c, s = cos.to(iq.dtype), s.to(iq.dtype)
    i, q = iq[:, 0:1], iq[:, 1:2]
    return torch.cat([i * c - q * s, i * s + q * c], dim=1)


def channel_coherence(iq: torch.Tensor) -> float:
    """
    Mean lag-1 complex correlation across the aperture -- the number alignment must raise.

    |E[z_n conj(z_{n+1})]| / sqrt(E|z_n|^2 E|z_{n+1}|^2), averaged over frames.
    """
    z = torch.complex(iq[:, 0].to(torch.float64), iq[:, 1].to(torch.float64))  # [B,T,N]
    a, b = z[..., :-1], z[..., 1:]
    num = (a * b.conj()).mean(dim=(-2, -1)).abs()
    den = (a.abs().pow(2).mean(dim=(-2, -1)) * b.abs().pow(2).mean(dim=(-2, -1))).sqrt()
    return float((num / den.clamp_min(1e-20)).mean())
