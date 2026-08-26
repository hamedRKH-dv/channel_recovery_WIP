"""Composite objective: pixel, beamformed, coherence and spatial-spectrum terms.

Every term is normalised to O(1) so the blend weights mean what they say. That is not
cosmetic: un-normalised, a raw MSE on a [0,1] log-compressed B-mode sits near 1e-2 and
`w_beam=1.0` would contribute about 1% of the total, i.e. the downstream objective would look
enabled while having almost no influence on the gradient.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .beamformer import DifferentiableDASBeamformer
from .signal import envelope, fold_angles, iq_to_complex, log_envelope

EPS = 1e-12


@dataclass
class LossConfig:
    w_iq: float = 1.0
    w_beam: float = 1.0
    w_coherence: float = 0.5
    w_kspace: float = 0.25
    w_env: float = 0.0             # ENVELOPE NMSE vs GT on missing channels
    missing_weight: float = 1.0    # weight on unmeasured channels in L_iq
    measured_weight: float = 0.1   # weight on measured channels (0 under dc_mode="replace")
    w_hidden: float = 0.0          # NMSE on SSDU-hidden measured channels (densify)
    w_dtw: float = 0.0             # neighbor-alignment prior on odd (invented) channels
    w_cycle: float = 0.0           # cycle: invent odds, then recover evens from odds
    w_ei: float = 0.0              # equivariant-imaging: f(A T₁ x̂) ≈ T₁ x̂ (odd aperture shift)
    w_prod_env: float = 0.0        # densify: ENVELOPE NMSE vs the production interpolant, no-GT slots
    prod_tau: float = 0.0          # hinge on that term: relu(err - tau); 0 = hard anchor
    prod_decay_steps: int = 0      # retire w_prod_env linearly over N steps; 0 = never
    w_phase: float = 0.0           # amplitude-weighted cos(phase error) vs GT, missing channels
    cascade_ckpt: str = ""         # 96→128 weights to compose behind this net; "" = off.
                                   # Its data.task is the intermediate (96) layout.
    cascade_unfreeze_step: int = 0  # train that net from this step on; 0 = frozen all run
    w_cascade: float = 0.0         # EXTRA weight on the 32 slots only stage 2 owns. The
                                   # composed output is already scored there by w_iq's
                                   # `iq_missing`, so this is a reweight, not a new signal.
    dtw_max_lag: int = 8           # samples of integer lag in the soft-alignment prior
    dtw_gamma: float = 0.1
    beam_dynamic_range: float = 50.0
    slsc_max_lag: int = 8
    slsc_window: int = 32          # fast-time samples per correlation window
    beam_every: int = 1            # evaluate the beamformed term every N steps (cost lever)
    # Knowledge distillation from a frozen branched teacher (Hinton et al. 2015).
    # Both terms are restricted to missing channels; the teacher's phase is not used
    # (w_teacher_iq is optional — teacher phase advantage is unproven; raise only after ablation).
    teacher_ckpt: str = ""         # path to branched checkpoint dir; "" = off
    w_teacher_env: float = 0.0    # envelope NMSE on missing channels vs teacher output
    w_teacher_iq: float = 0.0     # complex IQ NMSE on missing channels vs teacher output
    teacher_decay_steps: int = 0  # linearly retire both terms over N steps; 0 = never


def masked_nmse(pred: torch.Tensor, target: torch.Tensor,
                weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Energy-normalised MSE. Normalising by the target energy makes the term dimensionless and
    O(1), and gives it an absolute reference: 1.0 is exactly what zero-filling scores.
    """
    diff = (pred - target).pow(2)
    tgt = target.pow(2)
    if weight is not None:
        diff, tgt = diff * weight, tgt * weight
    return diff.sum() / tgt.sum().clamp_min(EPS)


def phase_align_loss(pred_iq: torch.Tensor, target_iq: torch.Tensor,
                     weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    1 - amplitude-weighted cos(phase error). In [0, 2]; 1.0 is what random phase scores.

    Scale-invariant in `pred`, so unlike an L2 it cannot be satisfied by getting the envelope
    right. That is the D2 failure mode -- `neighbor_soft_dtw` is `envelope()`-only by
    construction, matched amplitudes, and left the phase at chance (coherence 0.013, the worst
    of any densify variant). No other term in this module is blind to amplitude, so no other
    term isolates phase.

    Weighting by the *target* envelope does double duty: it gates out noise-phase samples (the
    phase of a silent sample is uniform and would swamp the mean, the same argument
    `metrics.phase_rmse` makes with its amplitude percentile), and it makes the term ignore
    channels whose target is identically zero. On the 256 grid that second property matters --
    the odd slots are literal zeros in the freeze, so they carry no phase to be wrong about,
    and this term self-restricts to the channels that do have labels.
    """
    zp, zt = iq_to_complex(pred_iq), iq_to_complex(target_iq)
    num = zp.real * zt.real + zp.imag * zt.imag          # |zp||zt| cos(dphi)
    den = zp.abs() * zt.abs()
    # The floor goes inside the denominator and scales with the data, for the reason spelled
    # out in CoherenceLoss.slsc: abs() has an unbounded derivative at the origin, so clamping
    # the quotient still yields NaN gradients wherever a channel is silent, and a fixed
    # absolute floor stops meaning anything once frames are peak-normalised.
    floor = 1e-8 * den.mean().detach().clamp_min(EPS)
    w = zt.abs() if weight is None else zt.abs() * weight
    return 1.0 - (w * num / (den + floor)).sum() / w.sum().clamp_min(EPS)


def neighbor_soft_dtw(pred_iq: torch.Tensor, target_iq: torch.Tensor,
                      max_lag: int = 8, gamma: float = 0.1) -> torch.Tensor:
    """
    Soft-alignment prior on invented odd channels vs their measured even neighbours.

    Full T×T soft-DTW is a 40k-step Python DP at T=204; the anti-alias content of Xu et al.
    is that a neighbour is a *delayed* copy of the same wavelet. Softmin over integer lags
    is that prior, fully batched. Envelope-only: this freeze's complex lag-1 correlation
    is too low for I/Q DTW to mean anything.
    """
    env_p = envelope(pred_iq)       # [B, T, N]
    env_t = envelope(target_iq)
    odd = env_p[..., 1::2]          # invented slots
    left = env_t[..., 0::2]
    right = F.pad(env_t[..., 2::2], (0, 1), mode="replicate")
    return 0.5 * (_soft_lag_l2(odd, left, max_lag, gamma)
                  + _soft_lag_l2(odd, right, max_lag, gamma))


def _soft_lag_l2(a: torch.Tensor, b: torch.Tensor, max_lag: int, gamma: float) -> torch.Tensor:
    """a, b: [B, T, C] → scalar. Softmin_lag mean_t (a[t] - b[t-lag])^2."""
    b_ch, t, c = a.shape
    lags = []
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            lags.append((a[:, -lag:] - b[:, : t + lag]).pow(2).mean(dim=1))
        elif lag > 0:
            lags.append((a[:, : t - lag] - b[:, lag:]).pow(2).mean(dim=1))
        else:
            lags.append((a - b).pow(2).mean(dim=1))
    stacked = torch.stack(lags, dim=0)            # [L, B, C]
    return (-gamma * torch.logsumexp(-stacked / gamma, dim=0)).mean()


class CoherenceLoss(nn.Module):
    """
    Coherence Factor and Short-Lag Spatial Coherence, matched between prediction and GT.

    CF(t) = |sum_n S_n|^2 / (N sum_n |S_n|^2) is 1 for perfect phase alignment and collapses
    toward 0 when channels interfere destructively, so it detects exactly the phase errors an
    amplitude MSE tolerates.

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
        # real^2 + imag^2 rather than abs()^2: the derivative of a complex abs() is undefined
        # at the origin, and the coherent sum is exactly 0 wherever channels cancel perfectly
        # -- precisely the case this metric exists to detect.
        s = z.sum(dim=-1)
        coherent = s.real.pow(2) + s.imag.pow(2)
        incoherent = (z.real.pow(2) + z.imag.pow(2)).sum(dim=-1)
        return coherent / (n * incoherent).clamp_min(EPS)

    def slsc(self, iq: torch.Tensor) -> torch.Tensor:
        z = self._to_complex(iq)
        _, t, n = z.shape
        win = min(self.window, t)

        def pool(v: torch.Tensor) -> torch.Tensor:
            return F.avg_pool1d(v.transpose(1, 2), win, stride=win).transpose(1, 2)

        power = z.real.pow(2) + z.imag.pow(2)
        acc, lags = 0.0, 0
        for m in range(1, min(self.max_lag, n - 1) + 1):
            a, b = z[..., : n - m], z[..., m:]
            num = pool(a.real * b.real + a.imag * b.imag)
            prod = pool(power[..., : n - m]) * pool(power[..., m:])
            # The floor must go *inside* the sqrt and scale with the signal: sqrt has an
            # infinite derivative at 0, so clamping the result still yields NaN gradients
            # wherever two channels are both silent, and a fixed absolute floor explodes once
            # the data is normalised.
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
    layout appear as discrete peaks on this axis, so penalising it attacks aliasing directly
    instead of waiting for it to surface as image-domain error.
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

    def forward(self, pred_iq: torch.Tensor, target_iq: torch.Tensor, mask: torch.Tensor,
                target_beam_img: Optional[torch.Tensor] = None,
                target_beam_ref: Optional[torch.Tensor] = None,
                use_beam: bool = True,
                hidden_mask: Optional[torch.Tensor] = None):
        """
        `target_beam_img` / `target_beam_ref` let a cached dataset supply the ground-truth
        B-mode, halving the beamformer cost per step: the reference image depends only on the
        target, so recomputing it every epoch is pure waste.

        When the network fuses several steering angles the tensors are
        ``[B, 2*n_angles, T, N]``. The IQ-NMSE runs on the full stack (the ``[1, N]`` spatial
        mask broadcasts across every angle pair, and the same physical channels are missing
        in all of them). The complex-valued terms -- beamformer, coherence, DTW, k-space --
        only read channels 0 and 1, so they get the angle-folded view instead.
        """
        cfg = self.cfg
        n = target_iq.shape[-1]
        m = mask.detach().view(1, 1, 1, n).to(target_iq.dtype)
        pred_2ch, gt_2ch = fold_angles(pred_iq), fold_angles(target_iq)

        # Normalised per region rather than with one blended weight map: a single denominator
        # would be dominated by the measured channels' energy, so under dc_mode="replace" --
        # where measured error is identically 0 -- the reported "iq" would read ~0.75x the
        # true gap error and no longer be an NMSE comparable to 1.0 = zero-filling.
        terms = {"iq_missing": masked_nmse(pred_iq, target_iq, 1.0 - m)}
        l_iq = cfg.missing_weight * terms["iq_missing"]
        if cfg.measured_weight > 0:
            terms["iq_measured"] = masked_nmse(pred_iq, target_iq, m)
            l_iq = l_iq + cfg.measured_weight * terms["iq_measured"]
        terms["iq"] = l_iq
        total = cfg.w_iq * l_iq

        if cfg.w_hidden > 0 and hidden_mask is not None:
            h = hidden_mask.detach().view(1, 1, 1, n).to(target_iq.dtype)
            terms["iq_hidden"] = masked_nmse(pred_iq, target_iq, h)
            terms["nmse_hidden_evens"] = terms["iq_hidden"]
            total = total + cfg.w_hidden * terms["iq_hidden"]

        if cfg.w_env > 0:
            # Amplitude-only counterpart to w_phase, against GT. L_iq already covers the
            # envelope implicitly, but only as one component of a complex error whose
            # gradient is dominated by whichever of amplitude/phase is currently worse.
            # This term addresses envelope directly and is the unbiased alternative to
            # distilling a teacher's envelope on slots that have labels.
            e_p = envelope(pred_2ch, dim=1).unsqueeze(1)
            e_t = envelope(gt_2ch, dim=1).unsqueeze(1)
            terms["env"] = masked_nmse(e_p, e_t, 1.0 - m)
            total = total + cfg.w_env * terms["env"]

        if cfg.w_phase > 0:
            # Missing channels only: under dc_mode="replace" the measured ones come back
            # bit-exact and each would contribute cos=1, diluting the term and its gradient.
            terms["phase"] = phase_align_loss(pred_2ch, gt_2ch, (1.0 - m).view(1, 1, n))
            total = total + cfg.w_phase * terms["phase"]

        if cfg.w_dtw > 0:
            terms["dtw"] = neighbor_soft_dtw(
                pred_2ch, gt_2ch, max_lag=cfg.dtw_max_lag, gamma=cfg.dtw_gamma)
            total = total + cfg.w_dtw * terms["dtw"]

        if self.beamformer is not None and cfg.w_beam > 0 and use_beam:
            if target_beam_img is None:
                beam_t = self.beamformer(gt_2ch)
                ref = envelope(beam_t, dim=1).amax(dim=(-2, -1), keepdim=True).detach()
                img_t = log_envelope(beam_t, cfg.beam_dynamic_range, ref)
            else:
                img_t, ref = target_beam_img, target_beam_ref
            img_p = log_envelope(self.beamformer(pred_2ch), cfg.beam_dynamic_range, ref)
            terms["beam"] = F.mse_loss(img_p, img_t) / img_t.var().detach().clamp_min(EPS)
            total = total + cfg.w_beam * terms["beam"]

        if cfg.w_coherence > 0:
            terms["coherence"] = self.coherence(pred_2ch, gt_2ch)
            total = total + cfg.w_coherence * terms["coherence"]

        if cfg.w_kspace > 0:
            terms["kspace"] = kspace_loss(pred_2ch, gt_2ch)
            total = total + cfg.w_kspace * terms["kspace"]

        terms["total"] = total
        return total, {k: float(v.detach()) for k, v in terms.items()}
