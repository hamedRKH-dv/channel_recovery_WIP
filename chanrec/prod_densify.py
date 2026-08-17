"""Production linear densify (attic toolkit) as a torch helper.

Zero-angle / zero TX-delay path: dt_us=0.25, delays=0. Steered profiles need a
Session-exported delay NPY (see attic/prod_interp_toolkit README).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

_TOOLKIT = Path(__file__).resolve().parent.parent / "attic" / "prod_interp_toolkit"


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
    if _TOOLKIT.as_posix() not in sys.path:
        sys.path.insert(0, str(_TOOLKIT))
    from utils_channel_interp import (get_interpolation_channel_mapping,
                                      interpolate_channel_data)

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
    mapping = get_interpolation_channel_mapping(256, ids)
    delays = (np.zeros(256, dtype=np.float64) if tx_delays_us is None
              else np.asarray(tx_delays_us, dtype=np.float64))
    filled = interpolate_channel_data(
        z, mapping, delays, sample_freq=1.0 / dt_us, time_interp="linear",
    )  # [B, 256, T]
    out = np.stack([filled.real, filled.imag], axis=1).transpose(0, 1, 3, 2)
    return torch.from_numpy(np.ascontiguousarray(out, dtype=np.float32)).to(iq.device)
