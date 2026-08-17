"""
Minimal DDPM for missing-channel inpainting (RePaint-style clamping).

Train a noise predictor on full I/Q frames. At inference, measured channels are replaced
with the correctly noised ground truth at every reverse step so the model can only fill
gaps — it cannot corrupt real data.

Eval is slower than the feedforward nets (~sample_steps forwards per frame). Score with the
same ``rf_nmse_missing`` / ``phase_rmse_missing_rad`` via ``chanrec.metrics.evaluate``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mask import HardwareConstrainedMaskLayer, MaskConfig
from .modules import ChannelPixelShuffle1D, DilatedWavefrontBlock


@dataclass
class DiffusionConfig:
    timesteps: int = 1000
    sample_steps: int = 50
    loss_on_missing: bool = True   # noise MSE only on disabled channels


def cosine_alphas_cumprod(T: int, s: float = 0.008, device=None, dtype=torch.float32) -> torch.Tensor:
    """Nichol & Dhariwal cosine schedule → ᾱ_t in (0, 1], length T."""
    steps = torch.arange(T + 1, device=device, dtype=dtype)
    f = torch.cos(((steps / T) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas = (f / f[0]).clamp(min=1e-5, max=1.0)
    return alphas[1:]  # drop t=0; index 0 == t=1 in 1-based papers, we use 0..T-1


class NoiseSchedule:
    """Precomputed ᾱ, β, posterior coefficients for DDPM sampling."""

    def __init__(self, timesteps: int = 1000, device=None):
        self.timesteps = timesteps
        ac = cosine_alphas_cumprod(timesteps, device=device)
        self.alphas_cumprod = ac
        self.alphas_cumprod_prev = torch.cat([torch.ones(1, device=ac.device, dtype=ac.dtype), ac[:-1]])
        self.sqrt_alphas_cumprod = ac.sqrt()
        self.sqrt_one_minus_alphas_cumprod = (1.0 - ac).sqrt()
        alphas = ac / self.alphas_cumprod_prev
        self.betas = (1.0 - alphas).clamp(min=1e-5, max=0.999)
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - ac)
        ).clamp_min(1e-20)
        self.posterior_log_variance_clipped = torch.log(self.posterior_variance)
        self.posterior_mean_coef1 = (
            self.betas * self.alphas_cumprod_prev.sqrt() / (1.0 - ac)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev) * alphas.sqrt() / (1.0 - ac)
        )

    def to(self, device) -> "NoiseSchedule":
        for name, val in list(self.__dict__.items()):
            if torch.is_tensor(val):
                setattr(self, name, val.to(device))
        return self

    def _gather(self, buf: torch.Tensor, t: torch.Tensor, ndim: int) -> torch.Tensor:
        out = buf.gather(0, t.long())
        return out.view(-1, *([1] * (ndim - 1)))


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding for integer timesteps [B] → [B, dim]."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class ChannelDiffusionDenoiser(nn.Module):
    """
    Dilated body conditioned on (noisy I/Q, mask plane, timestep).
    Predicts noise ε of shape [B, 2, T, N].
    """

    def __init__(self, mask_cfg: Optional[MaskConfig] = None,
                 width: int = 48, dilations: Sequence[int] = (1, 2, 4),
                 pad_mode: str = "replicate", emb_dim: int = 64):
        super().__init__()
        self.mask_layer = HardwareConstrainedMaskLayer(mask_cfg or MaskConfig())
        self.width = width
        self.emb_dim = emb_dim
        w = width

        self.time_mlp = nn.Sequential(
            nn.Linear(emb_dim, w),
            nn.SiLU(),
            nn.Linear(w, w),
        )

        def blk(i: int, o: int) -> DilatedWavefrontBlock:
            return DilatedWavefrontBlock(i, o, dilations, "none", pad_mode)

        self.stem = nn.Sequential(
            nn.Conv2d(3, w, 3, padding=1, padding_mode=pad_mode),
            nn.LeakyReLU(0.1, inplace=True),
            blk(w, w),
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(w, 2 * w, (3, 4), stride=(1, 2), padding=(1, 1)),
            nn.LeakyReLU(0.1, inplace=True),
            blk(2 * w, 2 * w),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(2 * w, 4 * w, (3, 4), stride=(1, 2), padding=(1, 1)),
            nn.LeakyReLU(0.1, inplace=True),
            blk(4 * w, 4 * w),
        )
        self.bottleneck = blk(4 * w, 4 * w)
        self.expand = nn.Conv2d(4 * w, w * 4, 3, padding=1, padding_mode=pad_mode)
        self.shuffle = ChannelPixelShuffle1D(4)
        self.head = nn.Sequential(
            blk(2 * w, w),
            nn.Conv2d(w, 2, 3, padding=1, padding_mode=pad_mode),
        )

    def forward(self, x_t: torch.Tensor, mask: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        b, _, ht, n = x_t.shape
        plane = mask.detach().view(1, 1, 1, n).expand(b, 1, ht, n).to(x_t.dtype)
        h = self.stem(torch.cat([x_t, plane], dim=1))
        temb = self.time_mlp(timestep_embedding(t, self.emb_dim)).to(h.dtype)
        h = h + temb.view(b, -1, 1, 1)
        s0 = h
        feat = self.bottleneck(self.down2(self.down1(h)))
        out = self.shuffle(self.expand(feat))
        return self.head(torch.cat([out, s0], dim=1))


def q_sample(x0: torch.Tensor, t: torch.Tensor, schedule: NoiseSchedule,
             noise: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor]:
    """x_t = √ᾱ x0 + √(1-ᾱ) ε. Returns (x_t, ε)."""
    if noise is None:
        noise = torch.randn_like(x0)
    sa = schedule._gather(schedule.sqrt_alphas_cumprod, t, x0.ndim)
    so = schedule._gather(schedule.sqrt_one_minus_alphas_cumprod, t, x0.ndim)
    return sa * x0 + so * noise, noise


def diffusion_loss(model: ChannelDiffusionDenoiser, x0: torch.Tensor, mask: torch.Tensor,
                   schedule: NoiseSchedule, loss_on_missing: bool = True) -> torch.Tensor:
    """ε-prediction MSE; optionally only on disabled channels."""
    b = x0.shape[0]
    t = torch.randint(0, schedule.timesteps, (b,), device=x0.device)
    x_t, noise = q_sample(x0, t, schedule)
    pred = model(x_t, mask, t)
    err = (pred - noise).pow(2)
    if loss_on_missing:
        m = mask.view(1, 1, 1, -1).to(err.dtype)
        w = (1.0 - m)
        return (err * w).sum() / w.sum().clamp_min(1.0) / err.shape[1]
    return err.mean()


@torch.no_grad()
def masked_sample(model: ChannelDiffusionDenoiser, sparse_iq: torch.Tensor, mask: torch.Tensor,
                  schedule: NoiseSchedule, steps: Optional[int] = None,
                  generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """
    RePaint-style reverse process: after each denoising step, replace measured channels with
    a fresh sample from q(x_{t-1} | x0=measured).
    """
    model.eval()
    device = sparse_iq.device
    schedule = schedule.to(device)
    T = schedule.timesteps
    steps = steps or min(50, T)
    # Uniformly spaced reverse indices including 0.
    times = torch.linspace(T - 1, 0, steps, device=device).long()
    x = torch.randn(sparse_iq.shape, device=device, dtype=sparse_iq.dtype, generator=generator)
    m = mask.view(1, 1, 1, -1).to(x.dtype)
    x0_known = sparse_iq  # zeros on missing; known channels hold GT

    for i, t_int in enumerate(times.tolist()):
        t = torch.full((x.shape[0],), t_int, device=device, dtype=torch.long)
        eps = model(x, mask, t)
        ac = schedule._gather(schedule.alphas_cumprod, t, x.ndim)
        # Predict x0 from ε, then posterior mean.
        x0_pred = (x - schedule._gather(schedule.sqrt_one_minus_alphas_cumprod, t, x.ndim) * eps) / ac.sqrt().clamp_min(1e-5)
        x0_pred = x0_pred.clamp(-4.0, 4.0)
        mean = (
            schedule._gather(schedule.posterior_mean_coef1, t, x.ndim) * x0_pred
            + schedule._gather(schedule.posterior_mean_coef2, t, x.ndim) * x
        )
        if t_int > 0:
            noise = torch.randn(x.shape, device=device, dtype=x.dtype, generator=generator)
            log_var = schedule._gather(schedule.posterior_log_variance_clipped, t, x.ndim)
            x = mean + (0.5 * log_var).exp() * noise
            # RePaint clamp: known channels ← q(x_{t-1} | x0_known)
            t_prev = torch.full_like(t, times[i + 1].item() if i + 1 < len(times) else 0)
            # Use the next schedule index's ᾱ for the known resample when jumping; for
            # consecutive steps t_prev = t-1. With subsampled steps, noising to times[i+1]
            # keeps known channels on the same noise level as x.
            known_t = t_prev
            x_known, _ = q_sample(x0_known, known_t, schedule)
            x = m * x_known + (1.0 - m) * x
        else:
            x = mean
            x = m * x0_known + (1.0 - m) * x
    return x


def build_diffusion_model(mask_cfg: MaskConfig, width: int = 48,
                          dilations: Sequence[int] = (1, 2, 4),
                          pad_mode: str = "replicate") -> ChannelDiffusionDenoiser:
    return ChannelDiffusionDenoiser(mask_cfg, width, dilations, pad_mode)
