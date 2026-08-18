"""Data generation, caching and loading.

Sources, all yielding the same batch dict:

    SimulatedFrames    on-the-fly synthesis; cannot overfit, use for the headline result
    CachedFrameDataset frames precomputed to disk by scripts/make_dataset.py; much faster,
                       and stores the ground-truth B-mode so the beamformed loss needs one
                       beamformer call per step instead of two
    RFFileDataset      your own RF recordings (.npy / .pt), Hilbert-transformed on load
    DeepInterpDataset  Immersion UT Zarr freeze (deep-interpolation v0.1)

Batch dict keys: "iq" [B,2,T,N] always; "beam_img" [B,D,S] and "beam_ref" [B,1,1] when the
cache was built with a beamformer.
"""

from __future__ import annotations

import dataclasses
import glob
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset, get_worker_info

from .beamformer import DifferentiableDASBeamformer
from .geometry import ArrayGeometry
from .signal import EPS, envelope, log_envelope, normalize_frame, rf_to_iq


@dataclass
class DataConfig:
    source: str = "simulated"          # simulated | cached | rf_files | deep_interp | deep_interp_3ch
    cache_dir: Optional[str] = None
    rf_glob: Optional[str] = None
    # deep-interpolation v0.1 freeze (local sync of the S3 release)
    release_root: Optional[str] = None
    task: Optional[str] = None         # rx64_to_128 | rx96a_to_128 | rx96b_to_128 | rx128_to_256
    # learn      : STE searches the layout
    # fixed      : freeze to the task keep_idx
    # random     : fresh AFE-legal layout per training step, eval on the task keep_idx
    # hide_evens : densify SSDU — pin measured evens, hide `hide_k` of them each train step
    mask_policy: str = "learn"
    hide_k: int = 32                   # measured channels hidden per step (hide_evens)
    sources: Sequence[str] = field(default_factory=lambda: ("lab", "run"))
    profiles: Optional[Sequence[str]] = None  # e.g. ("ZeroAngle",); None = all
    # Three-angle layout for deep_interp_3ch source:
    #   "paired" → [I₀,Q₀,I₁,Q₁,I₂,Q₂]  (Zero/Neg/Pos IQ pairs adjacent)
    #   "split"  → [I₀,I₁,I₂,Q₀,Q₁,Q₂]  (I-block first, then Q-block)
    iq_layout: str = "paired"
    max_train_frames: Optional[int] = None   # subsample train for faster iteration
    max_val_frames: Optional[int] = None
    num_train: int = 512               # frames for cached/finite datasets
    num_val: int = 32
    num_speckle: int = 300
    bright_targets: bool = True
    num_cycles: float = 2.0
    lesion: Optional[Sequence[float]] = None   # (x, z, radius) in metres
    batch_size: int = 4
    num_workers: int = 4
    pin_memory: bool = True
    persistent_workers: bool = True
    prefetch_factor: int = 2
    val_seed: int = 1234               # validation frames must be identical across runs


class PlaneWaveScattererSimulator:
    """
    Analytic RF from point scatterers under a plane-wave transmit, generated in closed form so
    the ground truth is exact and needs no Hilbert transform:

        s_n(t) = sum_k a_k * G(t - tau_kn) * exp(i 2*pi*f0*(t - tau_kn))
        tau_kn = (x_k sin(th) + z_k cos(th))/c + |p_k - e_n|/c

    Includes 1/sqrt(z) spreading and cosine element directivity. Use `bright_targets` for
    resolution and side-lobe study, and plenty of speckle for SSIM and gCNR, which are
    meaningless on isolated point targets.
    """

    def __init__(self, geom: ArrayGeometry, num_cycles: float = 2.0, device=None):
        self.geom = geom
        self.sigma = num_cycles / (2.0 * geom.f0)
        self.device = device
        self.x_el = geom.element_positions(device=device)
        self.t = torch.arange(geom.num_time_samples, device=device,
                              dtype=torch.float32) / geom.fs + geom.t0

    def _accumulate(self, xs, zs, amps, chunk: int = 32) -> torch.Tensor:
        g, out = self.geom, None
        for lo in range(0, xs.numel(), chunk):
            xk = xs[lo: lo + chunk].view(-1, 1, 1)
            zk = zs[lo: lo + chunk].view(-1, 1, 1)
            ak = amps[lo: lo + chunk].view(-1, 1, 1)
            dx = xk - self.x_el.view(1, 1, -1)
            dist = torch.sqrt(zk.pow(2) + dx.pow(2))
            tau = (xk * math.sin(g.tx_angle) + zk * math.cos(g.tx_angle)) / g.c + dist / g.c
            u = self.t.view(1, -1, 1) - tau
            gain = ak / torch.sqrt(zk.clamp_min(1e-4)) * (zk / dist)   # spreading, directivity
            pulse = gain * torch.exp(-u.pow(2) / (2 * self.sigma ** 2))
            contrib = torch.complex(pulse * torch.cos(2 * math.pi * g.f0 * u),
                                    pulse * torch.sin(2 * math.pi * g.f0 * u)).sum(dim=0)
            out = contrib if out is None else out + contrib
        return out

    def sample(self, num_speckle: int = 300, bright_targets: bool = True,
               lesion: Optional[Sequence[float]] = None, generator=None) -> torch.Tensor:
        """One frame as [2, T, N], peak-normalised."""
        g = self.geom
        half = g.num_channels * g.pitch / 2.0

        def rnd(n: int) -> torch.Tensor:
            return torch.rand(n, device=self.device, generator=generator)

        xs = (rnd(num_speckle) - 0.5) * 1.6 * half
        zs = 3e-3 + rnd(num_speckle) * (g.max_depth * 0.85 - 3e-3)
        amps = 0.3 + 0.7 * rnd(num_speckle)
        if lesion is not None:
            lx, lz, lr = lesion
            keep = ((xs - lx).pow(2) + (zs - lz).pow(2)).sqrt() > lr
            xs, zs, amps = xs[keep], zs[keep], amps[keep]
        if bright_targets:
            n_pt = 3
            px = (rnd(n_pt) - 0.5) * 1.2 * half
            pz = 5e-3 + rnd(n_pt) * (g.max_depth * 0.8 - 5e-3)
            xs = torch.cat([xs, px])
            zs = torch.cat([zs, pz])
            amps = torch.cat([amps, torch.full((n_pt,), 12.0, device=self.device)])

        z = self._accumulate(xs, zs, amps)
        return normalize_frame(torch.stack([z.real, z.imag], dim=0))

    def batch(self, batch_size: int, generator=None, **kw) -> torch.Tensor:
        return torch.stack([self.sample(generator=generator, **kw) for _ in range(batch_size)])


class SimulatedFrames(IterableDataset):
    """
    Endless stream of freshly simulated frames. Each worker gets a disjoint seed so they do
    not all synthesise the identical sequence, which would silently shrink the effective
    dataset by the worker count.
    """

    def __init__(self, geom: ArrayGeometry, cfg: DataConfig, seed: int = 0):
        super().__init__()
        self.geom, self.cfg, self.seed = geom, cfg, seed

    def __iter__(self):
        info = get_worker_info()
        wid = 0 if info is None else info.id
        gen = torch.Generator().manual_seed(self.seed * 9973 + wid)
        sim = PlaneWaveScattererSimulator(self.geom, self.cfg.num_cycles)
        while True:
            yield {"iq": sim.sample(self.cfg.num_speckle, self.cfg.bright_targets,
                                    self.cfg.lesion, generator=gen)}


class FrameTensorDataset(Dataset):
    """Fixed frames already in memory, optionally with cached ground-truth B-modes."""

    def __init__(self, iq: torch.Tensor, beam_img: Optional[torch.Tensor] = None,
                 beam_ref: Optional[torch.Tensor] = None):
        self.iq = iq
        self.beam_img = beam_img
        self.beam_ref = beam_ref

    def __len__(self) -> int:
        return self.iq.shape[0]

    def __getitem__(self, i: int) -> dict:
        item = {"iq": self.iq[i]}
        if self.beam_img is not None:
            item["beam_img"] = self.beam_img[i]
            item["beam_ref"] = self.beam_ref[i]
        return item


class CachedFrameDataset(FrameTensorDataset):
    """Loads a shard written by scripts/make_dataset.py."""

    def __init__(self, path: str | Path):
        blob = torch.load(Path(path), map_location="cpu", weights_only=False)
        super().__init__(blob["iq"], blob.get("beam_img"), blob.get("beam_ref"))
        self.meta = blob.get("meta", {})


class RFFileDataset(Dataset):
    """
    Your own recordings. Each file holds one frame of real RF shaped [T, N] (or [1, T, N]);
    .npy and .pt are both accepted. Frames are Hilbert-transformed to analytic, peak
    normalised, then cropped or zero-padded to the configured record length and channel count.
    """

    def __init__(self, files: Sequence[str | Path], geom: ArrayGeometry):
        self.files = [Path(f) for f in files]
        if not self.files:
            raise ValueError("RFFileDataset got no files")
        self.geom = geom

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int) -> dict:
        p = self.files[i]
        if p.suffix == ".npy":
            import numpy as np
            arr = torch.from_numpy(np.load(p))
        else:
            arr = torch.load(p, map_location="cpu", weights_only=False)
        if not torch.is_tensor(arr):
            raise TypeError(f"{p} did not contain a tensor/array")
        rf = arr.squeeze().to(torch.float32)
        if rf.dim() != 2:
            raise ValueError(f"{p}: expected a [T,N] frame, got {tuple(rf.shape)}")
        rf = _fit(rf, self.geom.num_time_samples, self.geom.num_channels)
        iq = rf_to_iq(rf.view(1, 1, *rf.shape))[0]
        return {"iq": normalize_frame(iq)}


def _fit(x: torch.Tensor, t: int, n: int) -> torch.Tensor:
    """Crop or zero-pad a [T,N] frame to exactly [t,n]."""
    x = x[:t, :n]
    pad_t, pad_n = t - x.shape[0], n - x.shape[1]
    if pad_t or pad_n:
        x = torch.nn.functional.pad(x, (0, pad_n, 0, pad_t))
    return x


@torch.no_grad()
def precompute_beam_targets(iq: torch.Tensor, beamformer: DifferentiableDASBeamformer,
                            dynamic_range: float = 50.0, chunk: int = 4):
    """
    Ground-truth B-mode and its reference peak, per frame.

    Worth doing whenever the dataset is fixed: the reference image is a function of the target
    alone, so recomputing it every epoch doubles the cost of the most expensive loss term for
    no information.

    Frames are moved to wherever the beamformer lives and the results come back on the CPU,
    since these become dataset tensors that the loader will batch and (optionally) pin.
    """
    device = beamformer.grid.device
    imgs, refs = [], []
    for lo in range(0, iq.shape[0], chunk):
        beam = beamformer(iq[lo: lo + chunk].to(device))
        ref = envelope(beam, dim=1).amax(dim=(-2, -1), keepdim=True)
        imgs.append(log_envelope(beam, dynamic_range, ref).cpu())
        refs.append(ref.cpu())
    return torch.cat(imgs), torch.cat(refs)


def simulate_frames(geom: ArrayGeometry, cfg: DataConfig, count: int,
                    seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    sim = PlaneWaveScattererSimulator(geom, cfg.num_cycles)
    return torch.stack([sim.sample(cfg.num_speckle, cfg.bright_targets, cfg.lesion,
                                   generator=gen) for _ in range(count)])


def check_beam_cache(dataset: "CachedFrameDataset",
                     beamformer: Optional[DifferentiableDASBeamformer],
                     dynamic_range: float) -> None:
    """
    Warn when cached ground-truth B-modes were produced by a different beamformer.

    The cache stores images, not the settings used to form them, so changing `beamformer.*`
    or the dynamic range after building it makes the beamformed loss compare a prediction
    against a target from a different imaging geometry. That trains fine and converges to the
    wrong thing, which is much harder to spot than a crash.
    """
    if beamformer is None or dataset.beam_img is None:
        return
    cached = dataset.meta.get("beamformer")
    if cached is None:
        return
    current = dataclasses.asdict(beamformer.cfg)
    diffs = [k for k in current if cached.get(k) != current[k]]
    if dataset.meta.get("dynamic_range") not in (None, dynamic_range):
        diffs.append("dynamic_range")
    if diffs:
        print(f"WARNING: cached beamform targets were built with different settings "
              f"({', '.join(sorted(diffs))}); rebuild the cache with make_dataset.py or the "
              f"beamformed loss will optimise toward a stale reference")


def _simulated_val_set(geom: ArrayGeometry, cfg: DataConfig,
                       beamformer: Optional[DifferentiableDASBeamformer],
                       dynamic_range: float) -> FrameTensorDataset:
    val_iq = simulate_frames(geom, cfg, cfg.num_val, cfg.val_seed)
    img, ref = (precompute_beam_targets(val_iq, beamformer, dynamic_range)
                if beamformer is not None else (None, None))
    return FrameTensorDataset(val_iq, img, ref)


def build_dataloaders(geom: ArrayGeometry, cfg: DataConfig, seed: int = 0,
                      beamformer: Optional[DifferentiableDASBeamformer] = None,
                      dynamic_range: float = 50.0):
    """
    (train_loader, val_loader), with the validation set drawn from the *same source* as
    training. Validating real acquisitions against synthetic frames would report a number
    that says nothing about the data you actually care about.

    The validation set is fixed and beam-precomputed in every case, so metrics stay
    comparable across checkpoints and runs.
    """
    if cfg.source == "simulated":
        train_set: Dataset = SimulatedFrames(geom, cfg, seed)
        val_set: Dataset = _simulated_val_set(geom, cfg, beamformer, dynamic_range)
        shuffle = False

    elif cfg.source == "cached":
        if not cfg.cache_dir:
            raise ValueError("source='cached' needs data.cache_dir")
        cache = Path(cfg.cache_dir)
        train_set = CachedFrameDataset(cache / "train.pt")
        check_beam_cache(train_set, beamformer, dynamic_range)
        val_path = cache / "val.pt"
        val_set = (CachedFrameDataset(val_path) if val_path.exists()
                   else _simulated_val_set(geom, cfg, beamformer, dynamic_range))
        shuffle = True

    elif cfg.source == "rf_files":
        if not cfg.rf_glob:
            raise ValueError("source='rf_files' needs data.rf_glob")
        # glob() rather than Path().glob(), so absolute patterns work too.
        files = sorted(Path(p) for p in glob.glob(cfg.rf_glob))
        if len(files) <= cfg.num_val:
            raise ValueError(
                f"data.rf_glob matched {len(files)} file(s), which does not leave a training "
                f"split after holding out data.num_val={cfg.num_val} for validation"
            )
        # Deterministic held-out split, so the validation frames never enter training.
        train_set = RFFileDataset(files[: -cfg.num_val], geom)
        val_set = RFFileDataset(files[-cfg.num_val:], geom)
        shuffle = True

    elif cfg.source == "deep_interp":
        from .deep_interp import DeepInterpDataset

        if not cfg.release_root:
            raise ValueError("source='deep_interp' needs data.release_root")
        if cfg.mask_policy not in ("learn", "fixed", "random", "hide_evens"):
            raise ValueError(f"unknown data.mask_policy {cfg.mask_policy!r}")
        if cfg.mask_policy in ("fixed", "random", "hide_evens") and not cfg.task:
            raise ValueError(f"data.mask_policy={cfg.mask_policy!r} requires data.task")
        store_channels = 128 if cfg.task == "rx128_to_256" else geom.num_channels
        train_set = DeepInterpDataset(
            cfg.release_root, split="train", sources=cfg.sources,
            max_frames=cfg.max_train_frames, seed=seed,
            expected_channels=store_channels,
            expected_samples=geom.num_time_samples,
            out_channels=geom.num_channels,
            profiles=cfg.profiles,
        )
        val_set = DeepInterpDataset(
            cfg.release_root, split="val", sources=cfg.sources,
            max_frames=cfg.max_val_frames or cfg.num_val, seed=cfg.val_seed,
            expected_channels=store_channels,
            expected_samples=geom.num_time_samples,
            out_channels=geom.num_channels,
            profiles=cfg.profiles,
        )
        shuffle = True

    elif cfg.source == "deep_interp_3ch":
        from .deep_interp import ThreeAngleDataset

        if not cfg.release_root:
            raise ValueError("source='deep_interp_3ch' needs data.release_root")
        if cfg.mask_policy not in ("learn", "fixed", "random", "hide_evens"):
            raise ValueError(f"unknown data.mask_policy {cfg.mask_policy!r}")
        if cfg.mask_policy in ("fixed", "random", "hide_evens") and not cfg.task:
            raise ValueError(f"data.mask_policy={cfg.mask_policy!r} requires data.task")
        if cfg.iq_layout not in ("paired", "split"):
            raise ValueError(f"data.iq_layout must be 'paired' or 'split', got {cfg.iq_layout!r}")
        train_set = ThreeAngleDataset(
            cfg.release_root, split="train", sources=cfg.sources,
            max_frames=cfg.max_train_frames, seed=seed,
            expected_channels=geom.num_channels,
            expected_samples=geom.num_time_samples,
            iq_layout=cfg.iq_layout,
            profiles=cfg.profiles,
        )
        val_set = ThreeAngleDataset(
            cfg.release_root, split="val", sources=cfg.sources,
            max_frames=cfg.max_val_frames or cfg.num_val, seed=cfg.val_seed,
            expected_channels=geom.num_channels,
            expected_samples=geom.num_time_samples,
            iq_layout=cfg.iq_layout,
            profiles=cfg.profiles,
        )
        shuffle = True

    else:
        raise ValueError(f"unknown data source {cfg.source!r}")

    workers = cfg.num_workers
    common = dict(batch_size=cfg.batch_size, num_workers=workers,
                  pin_memory=cfg.pin_memory and torch.cuda.is_available())
    if workers > 0:
        common.update(persistent_workers=cfg.persistent_workers,
                      prefetch_factor=cfg.prefetch_factor)

    train_loader = DataLoader(train_set, shuffle=shuffle, drop_last=True, **common)
    val_loader = DataLoader(val_set, shuffle=False, drop_last=False,
                            batch_size=cfg.batch_size, num_workers=0)
    return train_loader, val_loader


def infinite(loader: DataLoader):
    """Cycle a finite loader so the trainer can be purely step-based."""
    while True:
        for batch in loader:
            yield batch
