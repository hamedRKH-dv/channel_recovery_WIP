"""Validation metrics and the pre-training feasibility gate."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

from .beamformer import DifferentiableDASBeamformer
from .geometry import ArrayGeometry
from .losses import masked_nmse
from .mask import MaskConfig
from .signal import envelope, fold_angles, iq_to_complex, log_envelope

EPS = 1e-12


# ---------------------------------------------------------------------------- image metrics

def _gaussian_window(size: int, sigma: float, device, dtype) -> torch.Tensor:
    g = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2.0
    g = torch.exp(-g.pow(2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).view(1, 1, size, size)


def ssim(a: torch.Tensor, b: torch.Tensor, size: int = 11, sigma: float = 1.5,
         data_range: float = 1.0) -> torch.Tensor:
    """SSIM on [B,1,H,W] images in [0, data_range]. Use on the log-compressed B-mode."""
    k = _gaussian_window(size, sigma, a.device, a.dtype)
    pad = size // 2

    def blur(v: torch.Tensor) -> torch.Tensor:
        return F.conv2d(F.pad(v, (pad,) * 4, mode="reflect"), k)

    mu_a, mu_b = blur(a), blur(b)
    va = blur(a * a) - mu_a * mu_a
    vb = blur(b * b) - mu_b * mu_b
    vab = blur(a * b) - mu_a * mu_b
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    s = ((2 * mu_a * mu_b + c1) * (2 * vab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
    return s.mean()


def psnr(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    return 10.0 * torch.log10(data_range ** 2 / F.mse_loss(pred, target).clamp_min(EPS))


def gcnr(image: torch.Tensor, roi: torch.Tensor, background: torch.Tensor,
         bins: int = 64) -> float:
    """
    Generalised contrast-to-noise ratio: 1 - histogram overlap between a lesion ROI and the
    background. Bounded in [0,1] and insensitive to gain and log settings, unlike plain CNR.
    """
    a, b = image[roi].flatten(), image[background].flatten()
    lo = torch.minimum(a.min(), b.min())
    hi = torch.maximum(a.max(), b.max())
    ha = torch.histc(a, bins=bins, min=float(lo), max=float(hi))
    hb = torch.histc(b, bins=bins, min=float(lo), max=float(hi))
    ha, hb = ha / ha.sum().clamp_min(EPS), hb / hb.sum().clamp_min(EPS)
    return float(1.0 - torch.minimum(ha, hb).sum())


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


# -------------------------------------------------------------------------- channel metrics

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
    # expand_as before summing: a [1,N] weight summed against a [B,N] numerator inflates the
    # mean by a factor of B, which reads as a correlation above 1.
    sel = (1.0 - mask.detach().view(1, -1)).to(corr.dtype).expand_as(corr)
    return (corr * sel).sum() / sel.sum().clamp_min(EPS)


@torch.no_grad()
def evaluate(pred_iq: torch.Tensor, target_iq: torch.Tensor, mask: torch.Tensor,
             beamformer: Optional[DifferentiableDASBeamformer] = None,
             dynamic_range: float = 50.0) -> dict:
    # Multi-angle stacks are scored as independent frames sharing one layout: the same
    # physical channels are missing in every angle, so the [1, N] mask still applies and the
    # aggregate NMSE is unchanged by the fold.
    pred_iq, target_iq = fold_angles(pred_iq), fold_angles(target_iq)
    ph_rmse, ph_valid = phase_rmse(pred_iq, target_iq, mask)
    out = {
        "rf_nmse": float(masked_nmse(pred_iq, target_iq)),
        "rf_nmse_missing": float(masked_nmse(pred_iq, target_iq,
                                             1.0 - mask.view(1, 1, 1, -1))),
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


# --------------------------------------------------------------------------- feasibility

@torch.no_grad()
def spatial_bandwidth_report(iq: torch.Tensor, geom: ArrayGeometry, mask_cfg: MaskConfig,
                             energy_frac: float = 0.99, verbose: bool = True) -> dict:
    """
    Feasibility gate. Run this on representative data *before* training anything.

    Transforms the aperture axis and asks how many spatial-frequency bins actually carry the
    wavefield. Sub-sampling to `active` of `total` channels retains that fraction of the
    independent spatial degrees of freedom, so if the occupied fraction exceeds it, the
    unmeasured channels are not determined by the measured ones and the reconstruction is
    ill-posed. The loss will plateau near NMSE 0.9 on the gaps and the learned layout will
    never stop flipping -- neither is an architecture problem.

    This measures real occupancy, including whatever margin element directivity and
    depth-limited angular support provide, so trust it over the analytic 2*pitch/lambda bound.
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
        "total_bins": int(p.numel()),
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


def lesion_gcnr(bmode: torch.Tensor, x_axis: torch.Tensor, z_axis: torch.Tensor,
                lesion: tuple, inner: float = 0.7, outer: tuple = (1.4, 2.6)) -> float:
    """gCNR for a circular lesion at `lesion` = (x, z, radius), against a surrounding annulus."""
    lx, lz, lr = lesion
    zz = z_axis.view(-1, 1).expand_as(bmode)
    xx = x_axis.view(1, -1).expand_as(bmode)
    dist = torch.sqrt((xx - lx) ** 2 + (zz - lz) ** 2)
    roi = dist < lr * inner
    bg = (dist > lr * outer[0]) & (dist < lr * outer[1])
    if not bool(roi.any()) or not bool(bg.any()):
        return float("nan")
    return gcnr(bmode, roi, bg)


def point_target_fwhm(bmode_iq: torch.Tensor, beamformer: DifferentiableDASBeamformer,
                      depth: float) -> float:
    """-6 dB lateral width at the depth row nearest `depth`, in metres."""
    db = 20 * torch.log10(envelope(bmode_iq, dim=1)[0].clamp_min(1e-12))
    d_idx = int(torch.argmin((beamformer.z_axis - depth).abs()))
    return lateral_fwhm(db, beamformer.x_axis, d_idx)
