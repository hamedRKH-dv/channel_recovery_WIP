"""Analytic (I/Q) signal front-end.

Tensor convention throughout the project: [B, 2, T, N] where channel 0 is the in-phase
component, channel 1 the quadrature, T is fast time (depth) and N the receive channel.
"""

from __future__ import annotations

from typing import Optional

import torch

EPS = 1e-12


def hilbert_analytic(x: torch.Tensor, dim: int = -2) -> torch.Tensor:
    """
    Analytic signal via FFT, differentiable, applied independently per channel.

    x: real tensor with fast-time along `dim`.
    returns: complex tensor of the same shape whose real part is x.
    """
    n = x.shape[dim]
    xf = torch.fft.fft(x.to(torch.float32), dim=dim)
    h = torch.zeros(n, device=x.device, dtype=torch.float32)
    h[0] = 1.0
    if n % 2 == 0:
        h[1: n // 2] = 2.0
        h[n // 2] = 1.0
    else:
        h[1: (n + 1) // 2] = 2.0
    shape = [1] * x.dim()
    shape[dim] = n
    return torch.fft.ifft(xf * h.view(shape), dim=dim)


def rf_to_iq(rf: torch.Tensor) -> torch.Tensor:
    """[B,1,T,N] real RF -> [B,2,T,N] analytic."""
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


def normalize_frame(iq: torch.Tensor) -> torch.Tensor:
    """Scale a frame to unit peak magnitude. Keeps loss weights comparable across frames."""
    peak = torch.sqrt(iq.pow(2).sum(dim=0)).amax().clamp_min(EPS)
    return iq / peak
