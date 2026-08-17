#!/usr/bin/env python3
"""Run production channel interpolation on a base_128 Zarr IQ store.

Anyone can densify sparse RX on the published Deep Interpolation zarr release
without opening the QC notebook. This is the same linear+TX-delay fill used by
``training.src.bf_qc.production_interp_vols`` / ``production_densify_vols``
(``utils_channel_interp.interpolate_channel_data``, no carrier rotation).

This is a **standalone, shareable copy** of the script from the main
``Deep Interpolation Based Channel Recovery`` repo — it bundles its own
``lib/``, ``configs/``, and ``utils_channel_interp.py`` so it runs without the
rest of the repo or any personal Dropbox path. See ``README.md`` next to this
file for setup / examples.

Modes
-----
``fill_128``  - 64/96 -> 128 on the stored grid (task ``rx64_to_128`` /
                ``rx96a_to_128`` / ``rx96b_to_128``). Pass **packed** kept
                channels into the interpolator (required for correct mapping).
``densify_256`` - measured 128 -> full 256 (even slots kept; odds filled).
                Default element ids are ``0,2,...,254``.

TX delays / sample period
-------------------------
Production fill needs per-element TX delays and IQ sample period. Provide one of:

1. **Offline (preferred for shared zarr use):**
   ``--tx-delays-us delays.npy``  shape ``(n_out,)``
   ``--dt-us 0.25``              IQ sample period in microseconds
2. **Live session (matches BF QC, requires ilipy/ilipyutils installed):**
   ``--env <env>`` plus clip attrs already on the zarr (``inspection_id``,
   ``clip_id``) — loads delays / decimation via ilipy.

Examples
--------
::

  # 64->128 fill on one profile store (offline delays)
  python scripts/run_prod_interp_zarr.py fill_128 \\
      --zarr data/releases/v0.1/processed/base_128/.../ZeroAngle.zarr \\
      --task rx64_to_128 \\
      --tx-delays-us path/to/tx_delays_128us.npy \\
      --dt-us 0.25 \\
      --out-zarr out/ZeroAngle_prod_interp.zarr

  # 128->256 densify with live session
  python scripts/run_prod_interp_zarr.py densify_256 \\
      --zarr path/to/ZeroAngle.zarr \\
      --env production \\
      --out-zarr out/ZeroAngle_dense256.zarr
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent  # holds utils_channel_interp.py (bundled)

for p in (_SCRIPT_DIR, _PROJECT_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lib.sampling import get_task_mask, load_sampling_config  # noqa: E402
from lib.zarr_ops import (  # noqa: E402
    is_zarr_store,
    open_profile_zarr,
    write_profile_zarr,
)
from utils_channel_interp import (  # noqa: E402
    get_interpolation_channel_mapping,
    interpolate_channel_data,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("run_prod_interp_zarr")


# ---------------------------------------------------------------------------
# Zarr I/O
# ---------------------------------------------------------------------------


def load_zarr_iq(path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Return ``iq (N,C,T) complex64``, ``channel_frame_idx (N,)``, attrs."""
    if not is_zarr_store(path):
        raise FileNotFoundError(f"Not a zarr store: {path}")
    root = open_profile_zarr(path)
    iq = np.asarray(root["iq"][:], dtype=np.complex64)
    if "channel_frame_idx" in root:
        cfi = np.asarray(root["channel_frame_idx"][:], dtype=np.int32)
    else:
        cfi = np.arange(iq.shape[0], dtype=np.int32)
    return iq, cfi, dict(root.attrs)


def write_out_zarr(
    path: Path,
    iq: np.ndarray,
    channel_frame_idx: np.ndarray,
    attrs: dict[str, Any],
) -> Path:
    """Write filled IQ; temporarily relax channel count check in zarr_ops."""
    # write_profile_zarr enforces release shape (128, 204). For densify_256 we
    # write directly so 256-channel stores are allowed.
    if iq.shape[1] == 128:
        return write_profile_zarr(
            path, iq=iq, channel_frame_idx=channel_frame_idx, attrs=attrs, overwrite=True
        )
    return _write_zarr_flexible(path, iq=iq, channel_frame_idx=channel_frame_idx, attrs=attrs)


def _write_zarr_flexible(
    path: Path,
    *,
    iq: np.ndarray,
    channel_frame_idx: np.ndarray,
    attrs: dict[str, Any],
) -> Path:
    import shutil

    import zarr
    from numcodecs import Blosc

    iq = np.asarray(iq, dtype=np.complex64)
    if iq.ndim != 3:
        raise ValueError(f"iq must be (N,C,T), got {iq.shape}")
    n_frames, c, t = iq.shape
    channel_frame_idx = np.asarray(channel_frame_idx, dtype=np.int32)
    path = Path(path)
    if path.exists():
        shutil.rmtree(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    compressor = Blosc(cname="blosclz", clevel=5, shuffle=1)
    root = zarr.open_group(str(path), mode="w")
    root.create_dataset(
        "iq",
        data=iq,
        chunks=(1, c, t),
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
    for key, value in attrs.items():
        if value is None:
            continue
        if isinstance(value, np.generic):
            value = value.item()
        root.attrs[key] = value
    root.attrs["n_frames"] = int(n_frames)
    root.attrs["channels"] = int(c)
    root.attrs["samples"] = int(t)
    root.attrs["storage_format"] = "zarr"
    return path


# ---------------------------------------------------------------------------
# TX delays / sample period
# ---------------------------------------------------------------------------


def resolve_timing(
    *,
    n_out: int,
    attrs: dict[str, Any],
    tx_delays_us: Path | None,
    dt_us: float | None,
    env: str | None,
    profile: str,
) -> tuple[np.ndarray, float]:
    """Return ``(tx_delays_us length n_out, dt_us)``."""
    if tx_delays_us is not None and dt_us is not None:
        delays = np.asarray(np.load(tx_delays_us), dtype=np.float64).reshape(-1)
        if delays.size != n_out:
            raise ValueError(
                f"--tx-delays-us has length {delays.size}, expected {n_out}"
            )
        return delays, float(dt_us)

    if env is None:
        raise ValueError(
            "Provide either (--tx-delays-us AND --dt-us) or --env to load "
            "TX delays / IQ decimation from an ilipy session"
        )

    inspection_id = attrs.get("inspection_id")
    clip_id = attrs.get("clip_id")
    if not inspection_id or not clip_id:
        raise ValueError(
            "Zarr attrs missing inspection_id/clip_id; cannot open a session. "
            "Pass --tx-delays-us and --dt-us instead."
        )

    from ilipy import Session
    from ilipy.channeldata import ChannelDataReader, CompressionQuality, ImageProfile
    from ilipy.probes import ProbeMapping, TransmitDelays
    from ilipyutils.configs import SAMPLING_RATE_AFE_MHZ
    from ilipyutils.probemapping import vec2list_to_numpy

    profile_enum = getattr(ImageProfile, str(attrs.get("profile", profile)), None)
    if profile_enum is None:
        profile_enum = getattr(ImageProfile, profile)

    with Session(env) as session:
        session.set_active_inspection(str(inspection_id))
        clip = session.get_clip(str(clip_id))
        reader = ChannelDataReader(
            session,
            clip,
            image_profile=profile_enum,
            compression_quality=CompressionQuality.Compressed,
        )
        dt = float(reader.get_iq_decimation()) / float(SAMPLING_RATE_AFE_MHZ)

        td = TransmitDelays(session, clip)
        d = np.asarray(td.get_transmit_delays(profile_enum), dtype=np.float64)
        if d.size and float(np.nanmax(np.abs(d))) < 1e-2:
            d = d * 1e6  # seconds -> µs
        if d.size == n_out:
            return d, dt

        # Map TX-element delays onto RX channels / dense grid.
        pm = ProbeMapping(session, clip)
        x_rx = vec2list_to_numpy(pm.get_rx_positions_probe_space())[0]
        x_tx = vec2list_to_numpy(pm.get_tx_positions_probe_space())[0]
        rx_ids = np.asarray(
            [int(np.nonzero(np.abs(x_tx - x) < 1e-6)[0].item()) for x in x_rx],
            dtype=np.int64,
        )
        if n_out == rx_ids.size and d.size > rx_ids.size:
            return d[rx_ids], dt
        if n_out == int(d.size):
            return d, dt
        if n_out == 256 and rx_ids.size == 128 and d.size >= 256:
            # densify: delays already on 256 TX elements
            return d[:256], dt
        raise ValueError(
            f"Cannot align TX delays (size={d.size}) to n_out={n_out} "
            f"(rx_ids={rx_ids.size})"
        )


# ---------------------------------------------------------------------------
# Core fill
# ---------------------------------------------------------------------------


def prod_interp_fill_128(
    iq: np.ndarray,
    keep_mask: np.ndarray,
    tx_delays_us: np.ndarray,
    dt_us: float,
    *,
    reverse: bool = False,
) -> np.ndarray:
    """Packed kept channels → full 128-grid (production linear+shift)."""
    keep_mask = np.asarray(keep_mask, dtype=bool)
    keep_idx = np.flatnonzero(keep_mask).astype(np.int64)
    n_ch = int(keep_mask.size)
    if iq.ndim != 3 or iq.shape[1] != n_ch:
        raise ValueError(f"iq shape {iq.shape} incompatible with mask length {n_ch}")
    mapping = get_interpolation_channel_mapping(n_ch, keep_idx)
    packed = np.ascontiguousarray(iq[:, keep_idx, :])
    filled = interpolate_channel_data(
        packed,
        mapping,
        tx_delays_us,
        sample_freq=1.0 / dt_us,
        reverse_interpolation_direction=bool(reverse),
        enable_interpolation=True,
        time_interp="linear",
    ).astype(np.complex64, copy=False)
    err = float(np.max(np.abs(filled[:, keep_idx, :] - packed)))
    logger.info(
        "fill_128: packed%s -> %s  kept_max_abs_err=%.3e",
        packed.shape,
        filled.shape,
        err,
    )
    if err > 1e-3 * (float(np.max(np.abs(packed))) + 1e-12):
        logger.warning("Kept channels were altered — check mapping / delays")
    return filled


def prod_interp_densify_256(
    iq: np.ndarray,
    tx_delays_us: np.ndarray,
    dt_us: float,
    *,
    element_ids: np.ndarray | None = None,
    reverse: bool = False,
    n_elements: int = 256,
) -> np.ndarray:
    """Measured 128 → full ``n_elements`` (default even slots)."""
    if iq.ndim != 3:
        raise ValueError(f"iq must be (N,C,T), got {iq.shape}")
    n_raw = iq.shape[1]
    if element_ids is None:
        element_ids = np.arange(0, n_elements, n_elements // n_raw, dtype=np.int64)
        if element_ids.size != n_raw:
            element_ids = np.linspace(0, n_elements - 1, n_raw, dtype=np.int64)
    element_ids = np.asarray(element_ids, dtype=np.int64)
    if element_ids.size != n_raw:
        raise ValueError(
            f"element_ids length {element_ids.size} != iq channels {n_raw}"
        )
    mapping = get_interpolation_channel_mapping(n_elements, element_ids)
    packed = np.ascontiguousarray(iq)
    filled = interpolate_channel_data(
        packed,
        mapping,
        tx_delays_us,
        sample_freq=1.0 / dt_us,
        reverse_interpolation_direction=bool(reverse),
        enable_interpolation=True,
        time_interp="linear",
    ).astype(np.complex64, copy=False)
    err = float(np.max(np.abs(filled[:, element_ids, :] - packed)))
    logger.info(
        "densify_%d: packed%s -> %s  kept_max_abs_err=%.3e",
        n_elements,
        packed.shape,
        filled.shape,
        err,
    )
    if err > 1e-3 * (float(np.max(np.abs(packed))) + 1e-12):
        logger.warning("Kept channels were altered — check mapping / delays")
    return filled


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--zarr", type=Path, required=True, help="Input profile .zarr store")
    p.add_argument("--out-zarr", type=Path, required=True, help="Output .zarr path")
    p.add_argument(
        "--tx-delays-us",
        type=Path,
        default=None,
        help="NPY of per-output-channel TX delays in µs (length = output C)",
    )
    p.add_argument(
        "--dt-us",
        type=float,
        default=None,
        help="IQ sample period in µs (e.g. decimation / AFE_MHz)",
    )
    p.add_argument(
        "--env",
        default=None,
        help="ilipy Session env; used with zarr attrs inspection_id/clip_id",
    )
    p.add_argument(
        "--profile",
        default="ZeroAngle",
        help="ImageProfile name when loading delays from session",
    )
    p.add_argument(
        "--reverse",
        action="store_true",
        help="reverse_interpolation_direction (production default is False)",
    )
    p.add_argument(
        "--frame-start",
        type=int,
        default=None,
        help="Optional inclusive start frame index",
    )
    p.add_argument(
        "--frame-count",
        type=int,
        default=None,
        help="Optional number of frames from --frame-start",
    )
    p.add_argument(
        "--save-tx-delays",
        type=Path,
        default=None,
        help="Optional path to dump the TX delays used (for reuse offline)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="mode", required=True)

    p128 = sub.add_parser("fill_128", help="64/96 -> 128 production fill")
    _add_common(p128)
    p128.add_argument(
        "--task",
        default="rx64_to_128",
        choices=["rx64_to_128", "rx96a_to_128", "rx96b_to_128"],
        help="Keep-mask task from sampling_patterns.yaml",
    )

    p256 = sub.add_parser("densify_256", help="128 -> 256 production densify")
    _add_common(p256)
    p256.add_argument(
        "--element-ids",
        type=Path,
        default=None,
        help="Optional NPY of measured-channel element indices (default: even)",
    )
    p256.add_argument("--n-elements", type=int, default=256)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    iq, cfi, attrs = load_zarr_iq(args.zarr)
    logger.info("Loaded %s  iq%s  attrs keys=%s", args.zarr, iq.shape, sorted(attrs))

    if args.frame_start is not None:
        start = int(args.frame_start)
        count = int(args.frame_count or (iq.shape[0] - start))
        iq = iq[start : start + count]
        cfi = cfi[start : start + count]

    if args.mode == "fill_128":
        # Ensure patterns config is loadable (validates YAML present).
        load_sampling_config()
        mask = np.asarray(get_task_mask(args.task), dtype=bool)
        n_out = int(mask.size)
        tx, dt = resolve_timing(
            n_out=n_out,
            attrs=attrs,
            tx_delays_us=args.tx_delays_us,
            dt_us=args.dt_us,
            env=args.env,
            profile=args.profile,
        )
        # Zero dropped channels on a copy so callers can also pass already-sparse
        # stores that still have C=128 with zeros in drop slots.
        sparse = iq.copy()
        drop = ~mask
        if np.any(np.abs(sparse[:, drop, :]) > 0):
            logger.info("Zeroing %d dropped channels before packed fill", int(drop.sum()))
            sparse[:, drop, :] = 0
        filled = prod_interp_fill_128(
            sparse, mask, tx, dt, reverse=args.reverse
        )
        attrs = {
            **attrs,
            "prod_interp_mode": "fill_128",
            "prod_interp_task": args.task,
            "prod_interp_reverse": bool(args.reverse),
            "prod_interp_dt_us": float(dt),
            "prod_interp_source_zarr": str(args.zarr),
        }
    else:
        n_out = int(args.n_elements)
        element_ids = None
        if args.element_ids is not None:
            element_ids = np.asarray(np.load(args.element_ids), dtype=np.int64)
        tx, dt = resolve_timing(
            n_out=n_out,
            attrs=attrs,
            tx_delays_us=args.tx_delays_us,
            dt_us=args.dt_us,
            env=args.env,
            profile=args.profile,
        )
        filled = prod_interp_densify_256(
            iq,
            tx,
            dt,
            element_ids=element_ids,
            reverse=args.reverse,
            n_elements=n_out,
        )
        attrs = {
            **attrs,
            "prod_interp_mode": "densify_256",
            "prod_interp_reverse": bool(args.reverse),
            "prod_interp_dt_us": float(dt),
            "prod_interp_n_elements": n_out,
            "prod_interp_source_zarr": str(args.zarr),
        }

    if args.save_tx_delays is not None:
        args.save_tx_delays.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_tx_delays, tx)
        meta = {"dt_us": float(dt), "n": int(tx.size)}
        args.save_tx_delays.with_suffix(".json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        logger.info("Wrote TX delays %s", args.save_tx_delays)

    out = write_out_zarr(args.out_zarr, filled, cfi, attrs)
    logger.info("Wrote %s  iq%s", out, filled.shape)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
