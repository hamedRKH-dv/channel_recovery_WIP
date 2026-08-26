"""
chanrec -- receiver channel recovery under an AFE / MUX sub-sampling constraint.

Prove in software that a 128-element array digitised with only 96 (or 64) simultaneous
channels can be reconstructed to full-array fidelity, by jointly learning which channels the
hardware should acquire and how to inpaint the rest.

Before training anything, read `ArrayGeometry`'s docstring and run the feasibility gate:

    from chanrec import ArrayGeometry, MaskConfig, PlaneWaveScattererSimulator
    from chanrec import spatial_bandwidth_report
    geom, mask = ArrayGeometry(), MaskConfig(active_channels=96)
    frames = PlaneWaveScattererSimulator(geom).batch(2)
    spatial_bandwidth_report(frames, geom, mask)

Whether the goal is reachable is fixed by array geometry, not by the network: recovery needs
pitch/lambda < active/(2*total). At lambda/2 the array is critically sampled and 96-of-128 is
ill-posed no matter the architecture.
"""

from .align import channel_coherence, moveout_phase, rotate_iq, rotation_planes
from .baselines import (compare_baselines, format_comparison, linear_interp_fill,
                        nearest_neighbor_fill, zero_fill)
from .prod_densify import prod_fill_128, prod_linear_densify_256
from .beamformer import BeamformerConfig, DifferentiableDASBeamformer
from .config import Config, OptimConfig, RuntimeConfig
from .data import (CachedFrameDataset, DataConfig, FrameTensorDataset,
                   PlaneWaveScattererSimulator, RFFileDataset, SimulatedFrames,
                   build_dataloaders, infinite, precompute_beam_targets, simulate_frames)
from .deep_interp import (DeepInterpDataset, keep_idx_for_task, mask_from_keep_idx,
                          probe_frames, remap_shard_path, scatter_to_even_grid)
from .diffusion import (ChannelDiffusionDenoiser, DiffusionConfig, NoiseSchedule,
                        build_diffusion_model, diffusion_loss, masked_sample)
from .engine import (Trainer, bind_cascade, build_optimizer, build_scheduler,
                     load_stage2, transfer_body_weights)
from .geometry import ArrayGeometry
from .losses import (ChannelRecoveryLoss, CoherenceLoss, LossConfig, kspace_loss, masked_nmse,
                     phase_align_loss)
from .mask import (GroupedTopKSTE, HardwareConstrainedMaskLayer, MaskConfig,
                   export_hardware_layout, fixed_mask, mask_report)
from .metrics import (channel_correlation, evaluate, gcnr, lateral_fwhm, phase_rmse, psnr,
                      spatial_bandwidth_report, ssim)
from .model import NetConfig, ReceiverChannelRecoveryNet, build_model
from .modules import ChannelPixelShuffle1D, DilatedWavefrontBlock
from .signal import envelope, hilbert_analytic, iq_to_complex, log_envelope, rf_to_iq

__version__ = "0.1.0"

__all__ = [
    "ArrayGeometry", "MaskConfig", "NetConfig", "LossConfig", "BeamformerConfig",
    "DataConfig", "OptimConfig", "RuntimeConfig", "Config", "DiffusionConfig",
    "HardwareConstrainedMaskLayer", "GroupedTopKSTE", "fixed_mask", "mask_report",
    "export_hardware_layout",
    "ReceiverChannelRecoveryNet", "build_model", "ChannelPixelShuffle1D",
    "DilatedWavefrontBlock",
    "ChannelDiffusionDenoiser", "NoiseSchedule", "build_diffusion_model",
    "diffusion_loss", "masked_sample",
    "DifferentiableDASBeamformer",
    "ChannelRecoveryLoss", "CoherenceLoss", "masked_nmse", "kspace_loss", "phase_align_loss",
    "evaluate", "ssim", "psnr", "gcnr", "lateral_fwhm", "phase_rmse",
    "channel_correlation", "spatial_bandwidth_report",
    "PlaneWaveScattererSimulator", "SimulatedFrames", "FrameTensorDataset",
    "CachedFrameDataset", "RFFileDataset", "DeepInterpDataset",
    "build_dataloaders", "infinite", "precompute_beam_targets", "simulate_frames",
    "remap_shard_path", "keep_idx_for_task", "mask_from_keep_idx", "probe_frames",
    "scatter_to_even_grid",
    "zero_fill", "nearest_neighbor_fill", "linear_interp_fill",
    "prod_fill_128", "prod_linear_densify_256",
    "compare_baselines", "format_comparison",
    "Trainer", "bind_cascade", "build_optimizer", "build_scheduler",
    "load_stage2", "transfer_body_weights",
    "hilbert_analytic", "rf_to_iq", "iq_to_complex", "envelope", "log_envelope",
    "moveout_phase", "rotation_planes", "rotate_iq", "channel_coherence",
]
