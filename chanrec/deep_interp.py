"""Deep-interpolation v0.1 Zarr release: path remap, keep patterns, frame dataset.

Reads the Immersion UT freeze under ``data/deep-interpolation/v0.1`` (or any sync of
``s3://dv-ml-data/deep-interpolation/releases/v0.1/``).

Tensor contract (matches the freeze README):
  Zarr ``iq`` : complex64, shape ``(N_frames, 128, 204)`` — (frame, channel, sample)
  Dataset out : float32 ``[2, T, N]`` = ``[2, 204, 128]`` I/Q, or ``[2, 204, 256]``
  when the ``rx128_to_256`` task scatters the stored 128 onto even slots.

CSV ``shard_path`` values are Windows absolute paths from the build machine; always remap
via :func:`remap_shard_path` before opening a store.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from .signal import normalize_frame

# Frame-level manifests that carry (shard_path, frame_idx) after within-clip dedup.
_DEDUP_PARTS = (
    "base_128_lab_zero_angle_dedup.csv",
    "base_128_lab_steered_dedup.csv",
    "base_128_run_zero_angle_dedup.csv",
    "base_128_run_steered_dedup.csv",
)

# Keep rules from configs/sampling_patterns.yaml. 128-grid tasks use n in 0..127;
# rx128_to_256 uses n in 0..255 (measured freeze channels live on the even slots).
_TASK_RULES = {
    "rx64_to_128": lambda n: n % 2 == 0,
    "rx96a_to_128": lambda n: n % 4 != 3,
    "rx96b_to_128": lambda n: n % 4 != 1,
    "rx128_to_256": lambda n: n % 2 == 0,
}
_STORE_CHANNELS = 128
_DENSIFY_CHANNELS = 256


def remap_shard_path(shard_path: str, release_root: str | Path) -> Path:
    """Map freeze-time Windows/absolute paths → local ``processed/base_128/...``."""
    root = Path(release_root).resolve()
    p = str(shard_path).replace("\\", "/")
    key = "processed/base_128/"
    if key not in p:
        raise ValueError(f"cannot find {key!r} in shard_path={shard_path!r}")
    out = root / p[p.index(key):]
    return out


def keep_idx_for_task(task: str, n_channels: int = 128) -> torch.Tensor:
    """Channel indices kept by a task (long tensor)."""
    if task not in _TASK_RULES:
        raise ValueError(f"unknown task {task!r}; expected one of {sorted(_TASK_RULES)}")
    if task == "rx128_to_256" and n_channels != _DENSIFY_CHANNELS:
        raise ValueError(
            f"task rx128_to_256 needs n_channels={_DENSIFY_CHANNELS}, got {n_channels}")
    rule = _TASK_RULES[task]
    idx = [i for i in range(n_channels) if rule(i)]
    return torch.tensor(idx, dtype=torch.long)


def scatter_to_even_grid(iq: torch.Tensor, n_out: int = _DENSIFY_CHANNELS) -> torch.Tensor:
    """Place 128 measured channels on even slots of an ``n_out``-wide aperture.

    ``iq`` is ``[..., T, 128]``; returns ``[..., T, n_out]`` with odds left zero.
    """
    n_in = iq.shape[-1]
    if n_out % n_in:
        raise ValueError(f"n_out={n_out} must be a multiple of stored channels {n_in}")
    stride = n_out // n_in
    out = iq.new_zeros(*iq.shape[:-1], n_out)
    out[..., ::stride] = iq
    return out


def mask_from_keep_idx(keep_idx: torch.Tensor, n_channels: int = 128) -> torch.Tensor:
    """Binary layout ``[1, N]`` with ones at ``keep_idx``."""
    m = torch.zeros(1, n_channels, dtype=torch.float32)
    m[0, keep_idx.long()] = 1.0
    return m


def load_split_assignments(release_root: str | Path) -> dict[str, str]:
    path = Path(release_root) / "registries" / "split_assignments.csv"
    with path.open(newline="") as f:
        return {r["inspection_id"]: r["split"] for r in csv.DictReader(f)}


def build_frame_rows(
    release_root: str | Path,
    split: str,
    sources: Sequence[str] = ("lab", "run"),
    max_frames: Optional[int] = None,
    seed: int = 0,
    profiles: Optional[Sequence[str]] = None,
) -> list[dict]:
    """
    Frame-level rows for ``split`` ∈ {train, val, test}.

    Joins the dedup manifests with ``registries/split_assignments.csv`` on
    ``inspection_id``. Optionally subsamples to ``max_frames`` (deterministic).
    """
    root = Path(release_root)
    if split not in ("train", "val", "test"):
        raise ValueError(f"split must be train|val|test, got {split!r}")
    assignments = load_split_assignments(root)
    wanted = set(sources)
    wanted_profiles = set(profiles) if profiles else None
    rows: list[dict] = []
    for part in _DEDUP_PARTS:
        path = root / "manifests" / part
        if not path.exists():
            continue
        with path.open(newline="") as f:
            for r in csv.DictReader(f):
                if r.get("source") not in wanted:
                    continue
                if wanted_profiles is not None and r.get("profile") not in wanted_profiles:
                    continue
                if assignments.get(r["inspection_id"]) != split:
                    continue
                rows.append(r)

    if max_frames is not None and len(rows) > max_frames:
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(len(rows), generator=g).tolist()
        rows = [rows[i] for i in perm[:max_frames]]
    return rows


def complex_frame_to_iq(frame: np.ndarray) -> torch.Tensor:
    """
    Zarr frame ``(128, 204)`` complex64 → chanrec ``[2, 204, 128]`` float32 I/Q.

    Zarr axes are (channel, sample); chanrec is (I/Q, fast-time, channel).
    """
    if frame.ndim != 2:
        raise ValueError(f"expected (channels, samples), got {frame.shape}")
    # (2, C, T) then swap to (2, T, C)
    iq = np.stack([frame.real, frame.imag], axis=0).astype(np.float32, copy=False)
    return normalize_frame(torch.from_numpy(np.transpose(iq, (0, 2, 1)).copy()))


class DeepInterpDataset(Dataset):
    """
    One item = one peak-normalised analytic frame as ``{"iq": [2, T, N]}``.

    Opens Zarr stores lazily and caches the last store handle so consecutive frames
    from the same clip do not re-open the DirectoryStore on every ``__getitem__``.
    """

    def __init__(
        self,
        release_root: str | Path,
        split: str = "train",
        sources: Sequence[str] = ("lab", "run"),
        max_frames: Optional[int] = None,
        seed: int = 0,
        expected_channels: int = 128,
        expected_samples: int = 204,
        out_channels: Optional[int] = None,
        profiles: Optional[Sequence[str]] = None,
    ):
        try:
            import zarr  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "DeepInterpDataset requires zarr (format 2) and numcodecs: "
                'pip install "zarr>=2.16,<3" numcodecs'
            ) from exc

        self.release_root = Path(release_root).resolve()
        if not (self.release_root / "processed" / "base_128").is_dir():
            raise FileNotFoundError(
                f"no processed/base_128 under {self.release_root}; sync the freeze first"
            )
        self.expected_channels = expected_channels
        self.expected_samples = expected_samples
        self.out_channels = out_channels or expected_channels
        self.rows = build_frame_rows(
            self.release_root, split, sources, max_frames, seed, profiles=profiles)
        if not self.rows:
            raise ValueError(
                f"no frames for split={split!r} sources={list(sources)} under "
                f"{self.release_root}"
            )
        self._cache_key: Optional[str] = None
        self._cache_iq = None

    def __len__(self) -> int:
        return len(self.rows)

    def _open_iq(self, shard_path: str):
        import zarr

        key = shard_path
        if key != self._cache_key:
            store = remap_shard_path(shard_path, self.release_root)
            if not store.exists():
                raise FileNotFoundError(store)
            group = zarr.open_group(str(store), mode="r")
            self._cache_iq = group["iq"]
            self._cache_key = key
            shape = self._cache_iq.shape
            if shape[1] != self.expected_channels or shape[2] != self.expected_samples:
                raise ValueError(
                    f"{store}: expected (*, {self.expected_channels}, "
                    f"{self.expected_samples}), got {shape}"
                )
        return self._cache_iq

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        iq_arr = self._open_iq(row["shard_path"])
        frame = np.asarray(iq_arr[int(row["frame_idx"])], dtype=np.complex64)
        iq = complex_frame_to_iq(frame)
        if self.out_channels != iq.shape[-1]:
            iq = scatter_to_even_grid(iq, self.out_channels)
        return {"iq": iq}


def probe_frames(
    release_root: str | Path,
    n: int = 2,
    split: str = "val",
    sources: Sequence[str] = ("lab", "run"),
    seed: int = 0,
    out_channels: Optional[int] = None,
    profiles: Optional[Sequence[str]] = None,
) -> torch.Tensor:
    """Stack ``n`` frames as ``[n, 2, T, N]`` for the feasibility gate."""
    ds = DeepInterpDataset(
        release_root, split=split, sources=sources, max_frames=max(n, 1), seed=seed,
        out_channels=out_channels, profiles=profiles)
    return torch.stack([ds[i]["iq"] for i in range(min(n, len(ds)))])
