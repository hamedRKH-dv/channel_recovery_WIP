"""Baselines. Without these a falling loss curve proves nothing."""

from __future__ import annotations

from typing import Optional

import torch

from .beamformer import DifferentiableDASBeamformer
from .mask import fixed_mask
from .metrics import evaluate
from .model import ReceiverChannelRecoveryNet
from .prod_densify import prod_fill_128

EPS = 1e-12


def _prod_fill_angles(iq: torch.Tensor, mask: torch.Tensor,
                      dt_us: float = 0.25, tx_delays_us=None) -> torch.Tensor:
    """prod_fill_128 is 2-channel; apply it to each IQ pair of a fused stack."""
    if iq.shape[1] <= 2:
        return prod_fill_128(iq, mask, dt_us=dt_us, tx_delays_us=tx_delays_us)
    if iq.shape[1] % 2:
        raise ValueError(f"expected an even channel count, got {iq.shape[1]}")
    parts = [
        prod_fill_128(iq[:, 2 * a:2 * a + 2], mask, dt_us=dt_us, tx_delays_us=tx_delays_us)
        for a in range(iq.shape[1] // 2)
    ]
    return torch.cat(parts, dim=1)


def zero_fill(sparse_iq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """The sub-sampled array as acquired. Scores rf_nmse_missing = 1.0 by construction."""
    return sparse_iq


def nearest_neighbor_fill(sparse_iq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Copy each missing channel from the nearest measured neighbour (complex sample as-is).

    On Immersion UT frames, lag-1 *complex* correlation is ~0.05–0.12 while the envelope is
    smooth: I/Q linear interpolation invents wrong phasors and scores *worse* than zero-fill.
    Nearest-neighbour is the fair classical baseline the network must beat on that freeze.
    """
    n = sparse_iq.shape[-1]
    m = mask.detach().reshape(-1).round()
    known = torch.nonzero(m > 0).flatten()
    if known.numel() == 0:
        return sparse_iq.clone()
    pos = torch.arange(n, device=sparse_iq.device)
    # For each channel, index of the closest measured channel.
    dist = (pos.view(-1, 1) - known.view(1, -1)).abs()
    nn_idx = known[dist.argmin(dim=-1)]
    filled = sparse_iq.index_select(-1, nn_idx)
    mv = m.view(1, 1, 1, n).to(sparse_iq.dtype)
    return mv * sparse_iq + (1 - mv) * filled


def linear_interp_fill(sparse_iq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Linear interpolation across the aperture, applied to I and Q separately.

    Strong on coherent synthetic wavefields; often *worse than zero-fill* on real Immersion UT
    IQ where neighbouring channels are phase-incoherent. Keep it as an ablation, not the
    headline classical number on that freeze — use :func:`nearest_neighbor_fill` instead.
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


@torch.no_grad()
def compare_baselines(model: ReceiverChannelRecoveryNet, gt: torch.Tensor,
                      beamformer: Optional[DifferentiableDASBeamformer] = None,
                      generator: Optional[torch.Generator] = None,
                      dt_us: float = 0.25,
                      tx_delays_us=None) -> dict:
    """
    The comparison that supports the claim.

    Classical fills (under the *learned* layout unless you freeze a published keep_idx):
      no_recovery        sub-sampled array as acquired (NMSE_missing = 1 by construction)
      nearest_neighbor   copy-nearest baseline on phase-incoherent real IQ
      linear_interp      I/Q spatial lerp (no delay shift); often worse than zero-fill on
                         Immersion UT — kept as an ablation, not the headline number
      prod_interp        production kernel_interpolate: spatial lerp + TX-delay time shift.
                         With tx_delays_us=None (default) uses zero delays — exact for
                         ZeroAngle, approximation for steered. This is the bar to beat.

    Network rows:
      learned_mask       trained weights + current/frozen layout
      uniform_mask / random_mask   same weights on unlearned layouts (layout vs network)

    Headline on real data: beat ``prod_interp`` on ``rf_nmse_missing`` and phase.
    ``nearest_neighbor`` and ``linear_interp`` remain for ablation context.
    """
    was_training = model.training
    model.eval()
    device = gt.device
    cfg = model.mask_layer.cfg
    learned = model.mask_layer.hard_mask().to(device)
    results: dict[str, dict] = {}

    layouts = {"learned_mask": learned}
    # Cascade product is only defined when the 64-keep ⊆ 96-keep. A uniform/random 64
    # can include n%4==3; bind_cascade would zero those measured channels before stage 2.
    if not getattr(model, "_cascade_bound", False):
        layouts["uniform_mask"] = fixed_mask(cfg, "uniform").to(device)
        layouts["random_mask"] = fixed_mask(cfg, "random", generator).to(device)
    for name, mask in layouts.items():
        sparse = gt * mask.view(1, 1, 1, -1)
        results[name] = evaluate(model.reconstruct(sparse, mask), gt, mask, beamformer)
        if name == "learned_mask":
            results["no_recovery"] = evaluate(zero_fill(sparse, mask), gt, mask, beamformer)
            results["nearest_neighbor"] = evaluate(
                nearest_neighbor_fill(sparse, mask), gt, mask, beamformer)
            results["linear_interp"] = evaluate(
                linear_interp_fill(sparse, mask), gt, mask, beamformer)
            results["prod_interp"] = evaluate(
                _prod_fill_angles(sparse, mask, dt_us=dt_us, tx_delays_us=tx_delays_us),
                gt, mask, beamformer)
    if was_training:
        model.train()
    return results


def format_comparison(results: dict, keys: Optional[list[str]] = None) -> str:
    keys = keys or ["rf_nmse_missing", "chan_corr_missing", "phase_rmse_missing_rad",
                    "phase_valid_frac", "bmode_ssim"]
    keys = [k for k in keys if any(k in v for v in results.values())]
    order = ["no_recovery", "nearest_neighbor", "linear_interp", "prod_interp",
             "uniform_mask", "random_mask", "learned_mask"]
    rows = [f"{'method':<18}" + "".join(f"{k:>24}" for k in keys)]
    for name in order:
        if name not in results:
            continue
        m = results[name]
        rows.append(f"{name:<18}" + "".join(
            f"{m[k]:>24.4f}" if k in m else f"{'--':>24}" for k in keys))
    return "\n".join(rows)
