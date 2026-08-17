"""Zarr read/write helpers for base_128 IQ stores."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np

from .core import load_release_config


def _require_zarr():
    try:
        import zarr
        from numcodecs import Blosc
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Zarr support requires packages: pip install 'zarr>=2.16,<3' numcodecs"
        ) from exc
    return zarr, Blosc


def zarr_config() -> dict[str, Any]:
    cfg = load_release_config()
    zcfg = cfg.get("zarr", {})
    shape = cfg.get("shape", {})
    return {
        "channels": int(shape.get("channels", 128)),
        "samples": int(shape.get("samples", 204)),
        "chunk_frames": int(zcfg.get("chunk_frames", 1)),
        "compressor": str(zcfg.get("compressor", "blosclz")),
        "clevel": int(zcfg.get("clevel", 5)),
        "shuffle": int(zcfg.get("shuffle", 1)),
    }


def profile_zarr_path(clip_dir: Path, profile: str) -> Path:
    return clip_dir / f"{profile}.zarr"


def is_zarr_store(path: str | Path) -> bool:
    p = Path(path)
    if not p.exists():
        return False
    if p.is_file() and p.suffix == ".npz":
        return False
    # DirectoryStore: has .zgroup / .zarray or nested arrays
    if (p / ".zgroup").is_file() or (p / ".zarray").is_file() or (p / "iq" / ".zarray").is_file():
        return True
    if p.suffix == ".zarr" and p.is_dir():
        return True
    return False


def write_profile_zarr(
    path: Path,
    *,
    iq: np.ndarray,
    channel_frame_idx: np.ndarray,
    attrs: dict[str, Any],
    overwrite: bool = True,
) -> Path:
    """
    Write one profile clip store.

    Arrays
    ------
    iq : complex64 (n_frames, C, T)
    channel_frame_idx : int32 (n_frames,)
    """
    zarr, Blosc = _require_zarr()
    zcfg = zarr_config()
    iq = np.asarray(iq, dtype=np.complex64)
    if iq.ndim != 3:
        raise ValueError(f"iq must be (N,C,T), got {iq.shape}")
    n_frames, c, t = iq.shape
    if c != zcfg["channels"] or t != zcfg["samples"]:
        raise ValueError(
            f"Expected (*, {zcfg['channels']}, {zcfg['samples']}), got {iq.shape}"
        )
    channel_frame_idx = np.asarray(channel_frame_idx, dtype=np.int32)
    if channel_frame_idx.shape != (n_frames,):
        raise ValueError("channel_frame_idx length must match n_frames")

    path = Path(path)
    if path.exists():
        if not overwrite:
            raise FileExistsError(path)
        shutil.rmtree(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    compressor = Blosc(
        cname=zcfg["compressor"],
        clevel=zcfg["clevel"],
        shuffle=zcfg["shuffle"],
    )
    chunk_frames = max(1, min(zcfg["chunk_frames"], n_frames))
    root = zarr.open_group(str(path), mode="w")
    root.create_dataset(
        "iq",
        data=iq,
        chunks=(chunk_frames, c, t),
        dtype=np.complex64,
        compressor=compressor,
        overwrite=True,
    )
    root.create_dataset(
        "channel_frame_idx",
        data=channel_frame_idx,
        chunks=(min(256, n_frames),),
        dtype=np.int32,
        compressor=compressor,
        overwrite=True,
    )
    # Store attrs as JSON-friendly scalars/strings
    for key, value in attrs.items():
        if value is None:
            continue
        if isinstance(value, (np.generic,)):
            value = value.item()
        root.attrs[key] = value
    root.attrs["n_frames"] = int(n_frames)
    root.attrs["channels"] = int(c)
    root.attrs["samples"] = int(t)
    root.attrs["storage_format"] = "zarr"
    return path


def open_profile_zarr(path: str | Path):
    zarr, _ = _require_zarr()
    return zarr.open_group(str(path), mode="r")


def load_iq_frame(path: str | Path, frame_idx: int) -> np.ndarray:
    root = open_profile_zarr(path)
    return np.asarray(root["iq"][int(frame_idx)], dtype=np.complex64)


def load_iq_magnitude_feature(
    path: str | Path,
    frame_idx: int,
    *,
    ch_step: int = 4,
    ax_step: int = 8,
) -> np.ndarray:
    iq = load_iq_frame(path, frame_idx)
    mag = np.abs(iq).astype(np.float32)
    return mag[::ch_step, ::ax_step].ravel()


def read_profile_attrs(path: str | Path) -> dict[str, Any]:
    root = open_profile_zarr(path)
    return dict(root.attrs)


def n_frames_in_store(path: str | Path) -> int:
    root = open_profile_zarr(path)
    return int(root["iq"].shape[0])
