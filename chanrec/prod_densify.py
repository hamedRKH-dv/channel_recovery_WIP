"""Production channel interpolation (attic toolkit) as torch helpers.

``prod_fill_128``      sparse 64/96 → full 128 (the line-1 production baseline).
``prod_linear_densify_256``  128 measured evens → full 256 (line-2 baseline).

Zero-angle / zero TX-delay path: dt_us=0.25, delays=None → zeros. Steered
profiles need a Session-exported delay NPY (attic/prod_interp_toolkit README).
With zero delays both functions reduce to complex spatial linear interpolation
(identical to linear_interp_fill on ZeroAngle data).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

_TOOLKIT = Path(__file__).resolve().parent.parent / "attic" / "prod_interp_toolkit"


def _ensure_toolkit() -> tuple:
    """Import toolkit utilities, adding the attic path once."""
    if _TOOLKIT.as_posix() not in sys.path:
        sys.path.insert(0, str(_TOOLKIT))
    from utils_channel_interp import (get_interpolation_channel_mapping,  # noqa: PLC0415
                                      interpolate_channel_data)
    return get_interpolation_channel_mapping, interpolate_channel_data


def prod_fill_128(iq: torch.Tensor, mask: torch.Tensor,
                  dt_us: float = 0.25,
                  tx_delays_us: np.ndarray | None = None) -> torch.Tensor:
    """Production fill_128: linear interp with TX-delay time shift.

    Mirrors ``PreProcessParams::m_enableInterpolation`` / ``kernel_interpolate``
    for the 64/96 → 128 task (line 1 production baseline).

    ``iq``  : ``[B, 2, T, 128]`` float32, sparse — zeros at un-measured channels.
    ``mask``: ``[1, 128]`` binary, 1 = measured channel.
    Returns ``[B, 2, T, 128]`` float32 on the same device.

    ``tx_delays_us=None`` → zero delays (exact for ZeroAngle; for steered
    profiles pass a Session-exported 128-element delay array for full accuracy).
    With zero delays this is algebraically identical to ``linear_interp_fill``.
    """
    get_mapping, interp = _ensure_toolkit()

    n_ch = iq.shape[-1]  # 128
    keep_idx = mask.detach().cpu().numpy().flatten().nonzero()[0].astype(np.int64)
    mapping = get_mapping(n_ch, keep_idx)
    delays = (np.zeros(n_ch, dtype=np.float64) if tx_delays_us is None
              else np.asarray(tx_delays_us, dtype=np.float64))

    # chanrec [B, 2, T, N] → packed complex (B, n_kept, T)
    z = torch.complex(iq[:, 0], iq[:, 1]).detach().cpu().numpy()   # [B, T, N]
    z = np.ascontiguousarray(np.transpose(z, (0, 2, 1)))            # [B, N, T]
    packed = np.ascontiguousarray(z[:, keep_idx, :])                # [B, n_kept, T]

    filled = interp(
        packed, mapping, delays, sample_freq=1.0 / dt_us, time_interp="linear",
    )  # [B, 128, T] complex64
    out = np.stack([filled.real, filled.imag], axis=1).transpose(0, 1, 3, 2)
    return torch.from_numpy(np.ascontiguousarray(out, dtype=np.float32)).to(iq.device)


def prod_linear_densify_256(iq: torch.Tensor, dt_us: float = 0.25,
                            tx_delays_us: np.ndarray | None = None,
                            element_ids: np.ndarray | None = None) -> torch.Tensor:
    """
    ``iq``: ``[B, 2, T, 128]`` packed or ``[B, 2, T, 256]`` with measured evens.
    Returns ``[B, 2, T, 256]`` float32 on the same device.

    ``element_ids`` selects which 256-grid elements are treated as measured
    (default: every even element). Pass a subset to score prod on an SSDU hide
    pattern — without it the hidden channels are inputs and prod reproduces
    them exactly, which is leakage rather than interpolation.
    """
    get_mapping, interp = _ensure_toolkit()

    ids = (np.arange(0, 256, 2) if element_ids is None
           else np.asarray(element_ids, dtype=np.int64))
    if iq.shape[-1] == 256:
        packed = iq[..., torch.from_numpy(ids).to(iq.device)]
    elif iq.shape[-1] == 128:
        if element_ids is not None:
            raise ValueError("element_ids requires a 256-channel input")
        packed = iq
    else:
        raise ValueError(f"expected 128 or 256 channels, got {iq.shape[-1]}")
    z = torch.complex(packed[:, 0], packed[:, 1]).detach().cpu().numpy()  # [B, T, nch]
    z = np.ascontiguousarray(np.transpose(z, (0, 2, 1)))                  # [B, nch, T]
    mapping = get_mapping(256, ids)
    delays = (np.zeros(256, dtype=np.float64) if tx_delays_us is None
              else np.asarray(tx_delays_us, dtype=np.float64))
    filled = interp(
        z, mapping, delays, sample_freq=1.0 / dt_us, time_interp="linear",
    )  # [B, 256, T]
    out = np.stack([filled.real, filled.imag], axis=1).transpose(0, 1, 3, 2)
    return torch.from_numpy(np.ascontiguousarray(out, dtype=np.float32)).to(iq.device)
