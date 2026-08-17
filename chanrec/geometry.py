"""Array geometry and the sampling-theory feasibility conditions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .mask import MaskConfig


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
                            NMSE ~0.9 on the gaps while the layout never stops flipping.

    So 96/128 needs pitch/lambda < 0.375 and 64/128 needs < 0.25. Element directivity and
    f-number narrow the real angular support and buy some margin back, which is why measured
    occupancy sits a little below 2*pitch/lambda -- use `metrics.spatial_bandwidth_report` on
    real data rather than trusting the bound.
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

    def sampling_issues(self, mask_cfg: Optional["MaskConfig"] = None) -> list[str]:
        """
        Both sampling thresholds, as a list of human-readable problems (empty == fine).

        Check this before training: either failure produces a loss that plateaus for reasons
        no amount of architecture or tuning will address.
        """
        problems: list[str] = []
        r = self.pitch_per_wavelength
        if r > 0.5 + 1e-6:
            problems.append(
                f"pitch/lambda = {r:.3f} > 0.5: the full {self.num_channels}-element array is "
                f"itself spatially aliased, so it is not a valid fidelity reference. "
                f"Use f0 <= {self.c / (2 * self.pitch) / 1e6:.2f} MHz at this pitch."
            )
        if mask_cfg is not None:
            limit = mask_cfg.active_channels / (2.0 * mask_cfg.total_channels)
            if r >= limit:
                n_off = mask_cfg.total_channels - mask_cfg.active_channels
                problems.append(
                    f"pitch/lambda = {r:.3f} >= {limit:.3f} = active/(2*total): recovering "
                    f"{n_off} of {mask_cfg.total_channels} channels is ill-posed at this "
                    f"geometry, because the wavefield needs more spatial-frequency bins than "
                    f"you retain channels. Use f0 < {limit * self.c / self.pitch / 1e6:.2f} "
                    f"MHz, a more directive element, or keep more channels."
                )
        return problems

    def check_spatial_sampling(self, mask_cfg: Optional["MaskConfig"] = None,
                               warn: bool = True) -> float:
        if warn:
            for p in self.sampling_issues(mask_cfg):
                print(f"WARNING: {p}")
        return self.pitch_per_wavelength

    def describe(self) -> str:
        return (f"{self.num_channels} elements @ {self.pitch*1e3:.3f} mm, "
                f"f0={self.f0/1e6:.2f} MHz, lambda={self.wavelength*1e3:.3f} mm, "
                f"pitch/lambda={self.pitch_per_wavelength:.3f}, "
                f"{self.num_time_samples} samples @ {self.fs/1e6:.1f} MHz "
                f"(depth {self.max_depth*1e3:.1f} mm)")
