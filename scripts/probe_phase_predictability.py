"""Is a linear-interpolated (prod) phasor informative, or is it noise?

Answers one question with real labels: if we hide the odd channels of the stored 128 and
refill them by complex linear interpolation, how well does the interpolated PHASE match the
true phase? That is the labelled analogue of the 128->256 odd slots, whose phase cannot be
checked directly because no odd-slot ground truth exists.

Reports, on the amplitude-gated samples that phase_rmse would score:
  rho_lag1_0p3mm   physical lag-1 complex coherence between adjacent stored channels
  rho_lag2_0p6mm   the same at the spacing the labelled probe interpolates across
  cos_lin_vs_true  amplitude-weighted cos(phase error) of the linear fill  <- the quantity
                   phase_align_loss would drive toward 1.0
  cos_zero_vs_true control: the same statistic for a phase-randomised fill
"""

from __future__ import annotations

import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import torch

from chanrec.align import channel_coherence
from chanrec.baselines import linear_interp_fill, nearest_neighbor_fill
from chanrec.deep_interp import DeepInterpDataset
from chanrec.losses import masked_nmse
from chanrec.metrics import phase_rmse
from chanrec.signal import iq_to_complex


def weighted_cos(pred_iq: torch.Tensor, true_iq: torch.Tensor,
                 sel: torch.Tensor) -> float:
    """Amplitude-weighted mean cos(phase error) on the selected channels."""
    zp, zt = iq_to_complex(pred_iq), iq_to_complex(true_iq)
    num = zp.real * zt.real + zp.imag * zt.imag
    den = zp.abs() * zt.abs()
    floor = 1e-8 * den.mean().clamp_min(1e-12)
    w = zt.abs() * sel.view(1, 1, -1)
    return float((w * num / (den + floor)).sum() / w.sum().clamp_min(1e-12))


def lag_coherence(iq: torch.Tensor, lag: int) -> float:
    z = torch.complex(iq[:, 0].double(), iq[:, 1].double())
    a, b = z[..., :-lag], z[..., lag:]
    num = (a * b.conj()).mean(dim=(-2, -1)).abs()
    den = (a.abs().pow(2).mean(dim=(-2, -1))
           * b.abs().pow(2).mean(dim=(-2, -1))).sqrt()
    return float((num / den.clamp_min(1e-20)).mean())


def main() -> int:
    root = Path(__file__).resolve().parent.parent / "data" / "deep-interpolation" / "v0.1"
    if not (root / "processed" / "base_128").is_dir():
        print("freeze not on disk")
        return 1

    n_frames = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    ds = DeepInterpDataset(root, split="val", sources=("lab", "run"),
                           max_frames=n_frames, seed=0)
    gt = torch.stack([ds[i]["iq"] for i in range(len(ds))])          # [B,2,T,128]
    n = gt.shape[-1]

    mask = torch.zeros(n)
    mask[0::2] = 1.0                                                 # keep evens
    odds = 1.0 - mask
    sparse = gt * mask.view(1, 1, 1, n)

    lin = linear_interp_fill(sparse, mask)
    nn = nearest_neighbor_fill(sparse, mask)
    # Phase-randomised control: correct envelope from the linear fill, random phase.
    g = torch.Generator().manual_seed(0)
    phi = torch.rand(lin.shape[0], lin.shape[2], n, generator=g) * 2 * torch.pi
    env = (lin[:, 0].pow(2) + lin[:, 1].pow(2)).sqrt()
    rand = torch.stack([env * phi.cos(), env * phi.sin()], dim=1)

    print(f"frames={gt.shape[0]}  channels={n}  samples={gt.shape[2]}")
    print(f"rho_lag1_0p3mm      {lag_coherence(gt, 1):.4f}   "
          f"(adjacent stored channels; the 256-grid even spacing)")
    print(f"rho_lag2_0p6mm      {lag_coherence(gt, 2):.4f}   "
          f"(the gap this probe interpolates across)")
    print(f"coherence(full 128) {channel_coherence(gt):.4f}")
    print()
    w = odds.view(1, 1, 1, n)
    env_gt = (gt[:, 0].pow(2) + gt[:, 1].pow(2)).sqrt().unsqueeze(1)

    def env_nmse(x: torch.Tensor) -> float:
        e = (x[:, 0].pow(2) + x[:, 1].pow(2)).sqrt().unsqueeze(1)
        return float(masked_nmse(e, env_gt, w))

    for name, filled in (("zero_fill", sparse), ("linear_interp", lin),
                         ("nearest_neighbor", nn), ("random_phase", rand)):
        cos = weighted_cos(filled, gt, odds)
        rmse, valid = phase_rmse(filled, gt, mask)
        print(f"{name:<18} cos_vs_true={cos:+.4f}   "
              f"phase_rmse={float(rmse):.4f} rad   valid_frac={float(valid):.3f}   "
              f"nmse_complex={float(masked_nmse(filled, gt, w)):.4f}   "
              f"nmse_envelope={env_nmse(filled):.4f}")
    print()
    print("reference: random phase -> cos 0.0, phase_rmse pi/sqrt(3) = 1.8138 rad")
    print("nmse 1.0 = what zero-filling scores in that domain")

    # Phase coherence falls off with element distance; the real 128->256 task
    # interpolates at 0.15 mm, which no measured pair spans. Extrapolate assuming
    # rho(d) = exp(-k*d) on the phase variance (Gaussian-field model).
    r1, r2 = lag_coherence(gt, 1), lag_coherence(gt, 2)
    import math
    s1, s2 = -2 * math.log(max(r1, 1e-9)), -2 * math.log(max(r2, 1e-9))
    print()
    print(f"phase variance 0.3mm={s1:.3f} rad^2, 0.6mm={s2:.3f} rad^2 "
          f"(ratio {s2/s1:.2f}, linear growth would be 2.00)")
    s_half = s1 * (0.15 / 0.30)
    print(f"extrapolated to 0.15mm: var={s_half:.3f} rad^2 -> rho={math.exp(-s_half/2):.3f}, "
          f"circular sd={math.sqrt(s_half):.3f} rad")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
