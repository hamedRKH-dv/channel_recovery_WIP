"""Vendored run loading + beamforming for inference QC (no repo imports)."""

from __future__ import annotations

import copy
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from ilipy import Clip, ClipTypes, LogLevel, PipeDistance, Session
from ilipy.beamformer import BfImageType
from ilipy.channeldata import CaptureParams, ChannelDataReader, CompressionQuality, ImageProfile
from ilipy.dataset import FrameBasedDistance
from ilipy.probes import ProbeMapping, TransmitDelays
from ilipyutils.beamforming import Beamformer
from ilipyutils.captureparams import capture_params_to_dict
from ilipyutils.configs import FF_DEFAULTS, LL_DEFAULTS, SAMPLING_RATE_AFE_MHZ
from ilipyutils.probemapping import vec2list_to_numpy

try:
    from .channel_interp import get_interpolation_channel_mapping, interpolate_channel_data
except ImportError:
    from channel_interp import get_interpolation_channel_mapping, interpolate_channel_data

PROFILES = ("ZeroAngle", "NegAngle", "PosAngle")
_FF_ANGLES = PROFILES
_TT_ANGLES = ("NegAngle", "PosAngle")

TT_DEFAULTS: dict[str, Any] = {
    "angle_range_radians": [-0.20943952, 0.20943952],
    "angle_resolution_radians": 0.0008726646192371845,
    "radial_range_mm": [15, 40],
    "radial_resolution_mm": 0.1,
    "enable_directional_filter": False,
}


@dataclass
class FrameWindow:
    mode: str
    nframes: int
    start_idx: int = 0
    start_idxs: dict[str, int] = field(default_factory=dict)
    zero_idx_frames: list[int] = field(default_factory=list)
    center_iframe: int | None = None

    def ff_range(self, angle: str) -> tuple[int, int]:
        if self.mode == "run":
            start = self.start_idxs[angle]
            return start, start + self.nframes
        return self.start_idx, self.start_idx + self.nframes

    def ll_range(self, iframe: int) -> tuple[int, int]:
        if self.mode == "run":
            zero = self.zero_idx_frames[iframe]
            return zero, zero + 1
        start = self.start_idx + iframe
        return start, start + 1

    def tt_range(self, angle: str, iframe: int) -> tuple[int, int]:
        if self.mode == "run":
            start = self.start_idxs[angle] + iframe
            return start, start + 1
        start = self.start_idx + iframe
        return start, start + 1


@dataclass
class JobContext:
    source: str
    inspection_id: str
    clip_id: str
    track_index: int
    nframes: int
    frame_window: FrameWindow
    vols_iq: dict[str, np.ndarray]
    thickness_mm: float
    inner_radius_mm: float
    target_standoff_mm: float
    y_ax_mm: np.ndarray | None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class QcJob:
    ctx: JobContext
    norm_elem_ids: np.ndarray
    sos_fluid: float

    @property
    def vols_iq(self) -> dict[str, np.ndarray]:
        return self.ctx.vols_iq

    @property
    def nframes(self) -> int:
        return self.ctx.nframes


@dataclass
class BeamformSetup:
    beamformer: Beamformer
    bf_params_ff: dict[str, Any]
    bf_params_ll: dict[str, Any]
    bf_params_tt: dict[str, Any]
    bf_params_tt_t: dict[str, Any]
    circles: dict[str, Any] = field(default_factory=dict)
    ff_original: dict[str, Any] = field(default_factory=dict)


@dataclass
class BeamformResult:
    variants: dict[str, dict[str, Any]]
    circles: dict[str, Any]
    ctx: JobContext
    layers: frozenset[str]

    def modes(self) -> list[str]:
        out: list[str] = []
        if "ff" in self.layers:
            out.extend(["ff_zero", "ff_neg", "ff_pos"])
        if "ll" in self.layers:
            out.append("ll")
        if "tt" in self.layers:
            out.extend(["tt_neg", "tt_pos"])
        if "tt_t" in self.layers:
            out.extend(["tt_t_neg", "tt_t_pos"])
        return out


@dataclass
class RunJob:
    inspection_id: str
    track_id: int
    pipe_distance_m: float
    num_frames: int = 6
    environment: str = "prod"


def manifest_clip_key(inspection_id: str, clip_id: str) -> str:
    return f"{inspection_id}_{clip_id}".replace("/", "_")


def normalized_element_ids(pm: ProbeMapping) -> np.ndarray:
    x_rx_mm = vec2list_to_numpy(pm.get_rx_positions_probe_space())[0]
    x_tx_mm = vec2list_to_numpy(pm.get_tx_positions_probe_space())[0]
    element_ids = np.array([np.nonzero(np.abs(x_tx_mm - x) < 1e-6)[0].item() for x in x_rx_mm])
    return element_ids / element_ids.max()


def _nominal_wall_thickness_mm(inner_radius_mm: float, pipe_diameter_in: float = 16.0) -> float:
    return 25.4 * pipe_diameter_in / 2 - inner_radius_mm


def find_closest_clip_at_distance(
    session: Session,
    distance: PipeDistance,
    profile: ImageProfile = ImageProfile.ZeroAngle,
    track: int = 0,
    cliptype: ClipTypes = ClipTypes.ChannelData,
) -> Clip | None:
    clips = [
        clip
        for clip in session.get_clips_by_type_and_track(cliptype, track)
        if clip.odometer_tick_range.min != clip.odometer_tick_range.max
    ]
    for clip in clips:
        fbd = FrameBasedDistance(session, clip, profile)
        dist_min = fbd.get_pipe_distance(clip.odometer_tick_range.min).value
        dist_max = fbd.get_pipe_distance(clip.odometer_tick_range.max).value
        if dist_min <= distance.value <= dist_max:
            return clip
    return None


def compute_frame_windows(
    session: Session,
    clip: Clip,
    channel_data: dict[str, ChannelDataReader],
    pipe_distance: PipeDistance,
    num_frames: int,
) -> tuple[int, dict[str, int], dict[str, int]]:
    nframes = num_frames if num_frames % 2 == 0 else num_frames + 1
    half = nframes // 2
    fbd = FrameBasedDistance(session, clip, ImageProfile.ZeroAngle)
    odo_tick_zero = fbd.get_odometer_ticks(pipe_distance)
    center_idxs: dict[str, int] = {}
    start_idxs: dict[str, int] = {}
    for profile, reader in channel_data.items():
        center = reader.get_closest_frame_index_from_odometer_ticks(odo_tick_zero)
        center_idxs[profile] = center
        start = center - half
        end = start + nframes - 1
        if start < 0 or end >= reader.get_frame_count():
            raise RuntimeError(
                f"{profile}: centered window {start}..{end} out of bounds "
                f"(clip has {reader.get_frame_count()} frames)"
            )
        start_idxs[profile] = start
    return nframes, start_idxs, center_idxs


def load_iq_stack_run(
    session: Session,
    clip: Clip,
    image_profiles: list[ImageProfile],
    start_idxs: dict[str, int],
    nframes: int,
    compression: CompressionQuality,
    pm: ProbeMapping,
) -> tuple[dict[str, np.ndarray], int, np.ndarray, float, float]:
    channel_data = {
        profile.name: ChannelDataReader(session, clip, image_profile=profile, compression_quality=compression)
        for profile in image_profiles
    }
    vols: dict[str, np.ndarray] = {}
    for profile in image_profiles:
        name = profile.name
        raw = channel_data[name].get_iq_frames(start=start_idxs[name], count=nframes, upsample=False)
        vols[name] = (raw[..., 0] + 1j * raw[..., 1]).astype(np.complex64)
    dt_z = channel_data["ZeroAngle"].get_iq_decimation() / SAMPLING_RATE_AFE_MHZ
    dt_a = channel_data["PosAngle"].get_iq_decimation() / SAMPLING_RATE_AFE_MHZ
    return vols, nframes, normalized_element_ids(pm), dt_z, dt_a


def load_run_qc_job(job: RunJob) -> QcJob:
    session = Session(environment=job.environment)
    session.settings.set_log_level(LogLevel.off)
    session.set_active_inspection(job.inspection_id)
    pipe_distance = PipeDistance(float(job.pipe_distance_m))
    clip = find_closest_clip_at_distance(session, pipe_distance, track=job.track_id)
    if clip is None:
        raise RuntimeError(
            f"No clip at {job.pipe_distance_m:.3f} m on track {job.track_id} for {job.inspection_id}"
        )
    profiles = [ImageProfile.ZeroAngle, ImageProfile.NegAngle, ImageProfile.PosAngle]
    channel_data = {
        profile.name: ChannelDataReader(session, clip, image_profile=profile, compression_quality=CompressionQuality.Compressed)
        for profile in profiles
    }
    nframes, start_idxs, center_idxs = compute_frame_windows(
        session, clip, channel_data, pipe_distance, job.num_frames
    )
    pm = ProbeMapping(session, clip)
    vols, nframes, norm_ids, dt_z, dt_a = load_iq_stack_run(
        session, clip, profiles, start_idxs, nframes, CompressionQuality.Compressed, pm
    )
    cp = capture_params_to_dict(CaptureParams(session, clip))
    inner_radius_mm = float(cp["target_scan_radius_mm"])
    sos_fluid = float(cp["speed_of_sound"])
    zero_idx_frames = [start_idxs["ZeroAngle"] + idx for idx in range(nframes)]
    fbd = FrameBasedDistance(session, clip, ImageProfile.ZeroAngle)
    y_ax = np.asarray([fbd.get_pipe_distance(frame_idx).value for frame_idx in zero_idx_frames], dtype=float)
    ctx = JobContext(
        source="run",
        inspection_id=job.inspection_id,
        clip_id=manifest_clip_key(job.inspection_id, str(clip.clip_id)),
        track_index=job.track_id,
        nframes=nframes,
        frame_window=FrameWindow(
            mode="run",
            nframes=nframes,
            start_idxs=start_idxs,
            zero_idx_frames=zero_idx_frames,
            center_iframe=nframes // 2,
        ),
        vols_iq=vols,
        thickness_mm=_nominal_wall_thickness_mm(inner_radius_mm),
        inner_radius_mm=inner_radius_mm,
        target_standoff_mm=float(pm.probe_config.carrier_arm.stand_off_mm),
        y_ax_mm=y_ax,
        meta={
            "session": session,
            "clip": clip,
            "dt_us_zero": dt_z,
            "dt_us_ang": dt_a,
            "sos_fluid": sos_fluid,
            "c1_L": 5920.0,
            "c1_T": 3230.0,
            "start_idxs": start_idxs,
            "center_idxs": center_idxs,
        },
    )
    return QcJob(ctx=ctx, norm_elem_ids=norm_ids, sos_fluid=sos_fluid)


def vols_to_custom_iq(vols_complex: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {
        profile: np.stack([vols_complex[profile].real, vols_complex[profile].imag], axis=-1).astype(np.float32)
        for profile in PROFILES
        if profile in vols_complex
    }


def _rx_element_ids(session, clip) -> np.ndarray:
    pm = ProbeMapping(session, clip)
    x_rx_mm = vec2list_to_numpy(pm.get_rx_positions_probe_space())[0]
    x_tx_mm = vec2list_to_numpy(pm.get_tx_positions_probe_space())[0]
    return np.asarray([int(np.nonzero(np.abs(x_tx_mm - x) < 1e-6)[0].item()) for x in x_rx_mm], dtype=np.int64)


def _tx_delays_us_for_channels(session, clip, profile_name: str, n_ch: int) -> np.ndarray:
    reader = TransmitDelays(session, clip)
    d = np.asarray(reader.get_transmit_delays(getattr(ImageProfile, profile_name)), dtype=np.float64)
    if d.size and float(np.nanmax(np.abs(d))) < 1e-2:
        d = d * 1e6
    if d.size == n_ch:
        return d
    rx_ids = _rx_element_ids(session, clip)
    if d.size > n_ch and rx_ids.size == n_ch and int(rx_ids.max()) < d.size:
        return d[rx_ids]
    raise ValueError(f"{profile_name}: TX delays size={d.size}, n_ch={n_ch}")


def _iq_dt_us(session, clip, profile_name: str) -> float:
    ch = ChannelDataReader(
        session, clip, image_profile=getattr(ImageProfile, profile_name), compression_quality=CompressionQuality.Compressed
    )
    return float(ch.get_iq_decimation()) / float(SAMPLING_RATE_AFE_MHZ)


def production_interp_vols(
    qc: QcJob,
    sparse_vols: dict[str, np.ndarray],
    keep_mask: np.ndarray,
    *,
    reverse_interpolation_direction: bool = False,
) -> dict[str, np.ndarray]:
    keep_mask = np.asarray(keep_mask, dtype=bool)
    keep_idx = np.flatnonzero(keep_mask).astype(np.int64)
    session = qc.ctx.meta["session"]
    clip = qc.ctx.meta["clip"]
    n_ch = int(keep_mask.size)
    mapping = get_interpolation_channel_mapping(n_ch, keep_idx)
    out: dict[str, np.ndarray] = {}
    for angle, vol in sparse_vols.items():
        packed = np.ascontiguousarray(vol[:, keep_idx, :])
        dt_us = _iq_dt_us(session, clip, angle)
        tx = _tx_delays_us_for_channels(session, clip, angle, n_ch)
        filled = interpolate_channel_data(
            packed,
            mapping,
            tx,
            sample_freq=1.0 / dt_us,
            reverse_interpolation_direction=bool(reverse_interpolation_direction),
            enable_interpolation=True,
            time_interp="linear",
        )
        out[angle] = filled.astype(np.complex64, copy=False)
    return out


def production_densify_vols(
    qc: QcJob,
    vols_128: dict[str, np.ndarray],
    *,
    n_elements: int = 256,
    reverse_interpolation_direction: bool = False,
) -> dict[str, np.ndarray]:
    session = qc.ctx.meta["session"]
    clip = qc.ctx.meta["clip"]
    element_ids = _rx_element_ids(session, clip)
    mapping = get_interpolation_channel_mapping(int(n_elements), element_ids)
    out: dict[str, np.ndarray] = {}
    for angle, vol in vols_128.items():
        packed = np.ascontiguousarray(vol)
        dt_us = _iq_dt_us(session, clip, angle)
        tx = _tx_delays_us_for_channels(session, clip, angle, int(n_elements))
        filled = interpolate_channel_data(
            packed,
            mapping,
            tx,
            sample_freq=1.0 / dt_us,
            reverse_interpolation_direction=bool(reverse_interpolation_direction),
            enable_interpolation=True,
            time_interp="linear",
        )
        out[angle] = filled.astype(np.complex64, copy=False)
    return out


def sparsify_vols(vols: dict[str, np.ndarray], keep_mask: np.ndarray) -> dict[str, np.ndarray]:
    keep_mask = np.asarray(keep_mask, dtype=bool)
    out: dict[str, np.ndarray] = {}
    for angle, vol in vols.items():
        v = np.array(vol, dtype=np.complex64, copy=True)
        v[:, ~keep_mask, :] = 0
        out[angle] = v
    return out


def vols_to_ri6(vols: dict[str, np.ndarray], frame_idx: int = 0) -> np.ndarray:
    parts: list[np.ndarray] = []
    for name in PROFILES:
        c = np.asarray(vols[name][frame_idx])
        parts.extend([c.real.astype(np.float32), c.imag.astype(np.float32)])
    return np.stack(parts, axis=0)


def _apply_pci_flag(params_ll, params_tt, params_tt_t, pci: int) -> None:
    params_ll["pci_flag"] = int(pci)
    params_tt["pci_flag"] = int(pci)
    params_tt_t["pci_flag"] = int(pci)


def _inner_wall_from_circles(circles_values, lateral_deg, *, inner_radius_mm, target_standoff_mm):
    def radial_to_radial(theta, radius, xcenter, zcenter):
        r0 = np.hypot(zcenter, xcenter)
        gamma_rad = np.arctan2(xcenter, zcenter)
        theta_shift = theta - gamma_rad
        return r0 * np.cos(theta_shift) + np.sqrt(radius**2 - (r0 * np.sin(theta_shift)) ** 2)

    out = np.zeros((circles_values.shape[0], len(lateral_deg)), dtype=np.float32)
    theta = np.deg2rad(lateral_deg)
    for iframe, (zc, xc, radius, _conf) in enumerate(circles_values):
        out[iframe] = radial_to_radial(theta, radius, xc, zc) - inner_radius_mm + target_standoff_mm
    return out


def _make_beamform_setup(qc: QcJob, *, pci: int = 0) -> BeamformSetup:
    ctx = qc.ctx
    beamformer = Beamformer(session=ctx.meta["session"], clip=ctx.meta["clip"], inspection_id=ctx.inspection_id)
    bf_params_ff = FF_DEFAULTS.copy()
    bf_params_ff["fluid_velocity_mps"] = qc.sos_fluid
    bf_params_ll = LL_DEFAULTS.copy()
    bf_params_ll["fluid_velocity_mps"] = qc.sos_fluid
    bf_params_ll["steel_velocity_longitudinal_mps"] = float(ctx.meta["c1_L"])
    bf_params_tt = TT_DEFAULTS.copy()
    bf_params_tt["fluid_velocity_mps"] = qc.sos_fluid
    bf_params_tt["steel_velocity_transverse_mps"] = float(ctx.meta["c1_T"])
    bf_params_tt_t = TT_DEFAULTS.copy()
    bf_params_tt_t["fluid_velocity_mps"] = qc.sos_fluid
    bf_params_tt_t["steel_velocity_transverse_mps"] = float(ctx.meta["c1_T"])
    bf_params_tt_t["pipe_nominal_thickness_mm"] = ctx.thickness_mm
    _apply_pci_flag(bf_params_ll, bf_params_tt, bf_params_tt_t, pci)
    return BeamformSetup(
        beamformer=beamformer,
        bf_params_ff=bf_params_ff,
        bf_params_ll=bf_params_ll,
        bf_params_tt=bf_params_tt,
        bf_params_tt_t=bf_params_tt_t,
    )


def _resolve_layers(modes: str | list[str] | None) -> frozenset[str]:
    if modes is None or modes == "all":
        return frozenset({"ff", "ll", "tt", "tt_t"})
    if isinstance(modes, str):
        modes = [modes]
    aliases = {"ff": "ff", "ll": "ll", "tt": "tt", "tt_t": "tt_t", "tt-t": "tt_t", "all": "all"}
    layers: set[str] = set()
    for raw in modes:
        key = aliases.get(str(raw).strip().lower())
        if key is None:
            raise ValueError(f"Unknown beamforming mode {raw!r}")
        if key == "all":
            return frozenset({"ff", "ll", "tt", "tt_t"})
        layers.add(key)
    return frozenset(layers)


def _sanitize_circles(circles_da: Any, fixed_radius_mm: float) -> Any:
    vals = np.array(circles_da.values, dtype=np.float64, copy=True)
    fixed_r = float(fixed_radius_mm)
    fitted_r = vals[:, 2].copy()
    mismatch = ~np.isfinite(fitted_r) | (np.abs(fitted_r - fixed_r) > 0.5)
    vals[:, 2] = fixed_r
    if mismatch.any():
        vals[mismatch, 0] = 0.0
        vals[mismatch, 1] = 0.0
    return circles_da.copy(data=vals)


def _circle_radius_mm(circles_subset: Any, fallback_radius_mm: float) -> float:
    row = np.asarray(circles_subset.values, dtype=np.float64).reshape(-1, 4)[0]
    r = float(row[2])
    return float(fallback_radius_mm) if (not np.isfinite(r) or r <= 1.0) else r


def _bf_params_128ch(params: dict[str, Any]) -> dict[str, Any]:
    out = dict(params)
    out["enable_interpolation"] = False
    out["upsample_iq"] = False
    out.pop("pci_flag", None)
    return out


def _bf_params_dense256(params: dict[str, Any]) -> dict[str, Any]:
    out = dict(params)
    out["enable_interpolation"] = True
    out["upsample_iq"] = False
    out.pop("pci_flag", None)
    return out


class _InterpolatedIqOverrideHook:
    def __init__(self) -> None:
        from ilipy.beamformer import BfImagePipeline

        self._cls = BfImagePipeline
        self._orig = BfImagePipeline.set_override_channel_data

    def __enter__(self):
        cls = self._cls

        def _redirect(pipeline, override_data):
            pipeline.set_interpolated_channel_data(override_data)

        cls.set_override_channel_data = _redirect
        return self

    def __exit__(self, *exc):
        self._cls.set_override_channel_data = self._orig


def _require_interpolated_channel_api() -> bool:
    from ilipy.beamformer import BfImagePipeline

    return hasattr(BfImagePipeline, "set_interpolated_channel_data")


class _DasCoord:
    def __init__(self, values: np.ndarray) -> None:
        self.values = values


class _DasDs:
    """Minimal stand-in for an ilipy xarray so mode_volume/plot keep working."""

    def __init__(self, data: np.ndarray, lateral_deg: np.ndarray, radial_mm: np.ndarray) -> None:
        self.data = data
        self.coords = {
            "y": {"image_lateral_deg": _DasCoord(lateral_deg)},
            "z": {"image_depth_mm": _DasCoord(radial_mm)},
        }


def _chanrec_das():
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from chanrec.beamformer import BeamformerConfig, DifferentiableDASBeamformer
    from chanrec.geometry import ArrayGeometry

    return ArrayGeometry, DifferentiableDASBeamformer, BeamformerConfig


def _das_profile(
    vol_nct: np.ndarray,
    *,
    pitch_m: float,
    dt_us: float,
    c_mps: float,
    z_min_mm: float = 15.0,
    z_max_mm: float = 33.0,
    n_depths: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Plane-wave DAS on (N,C,T) IQ. Used when ilipy cannot inject 256-ch frames."""
    import torch

    ArrayGeometry, DAS, Cfg = _chanrec_das()
    n_fr, n_ch, n_t = vol_nct.shape
    geom = ArrayGeometry(
        num_channels=n_ch,
        num_time_samples=n_t,
        pitch=float(pitch_m),
        c=float(c_mps),
        fs=1.0 / (float(dt_us) * 1e-6),
        tx_angle=0.0,
        t0=0.0,
    )
    bf = DAS(geom, Cfg(num_depths=n_depths, z_min=z_min_mm * 1e-3, z_max=z_max_mm * 1e-3))
    iq = np.stack([vol_nct.real, vol_nct.imag], axis=1).transpose(0, 1, 3, 2)
    out = bf(torch.from_numpy(np.ascontiguousarray(iq, dtype=np.float32)))
    data = (out[:, 0].numpy() + 1j * out[:, 1].numpy()).astype(np.complex64)
    x_m = np.asarray(bf.x_axis.cpu().numpy(), dtype=np.float64)
    z_m = np.asarray(bf.z_axis.cpu().numpy(), dtype=np.float64)
    lateral_deg = np.rad2deg(np.arctan2(x_m, max(z_min_mm, 1.0) * 1e-3))
    return data, lateral_deg, z_m * 1e3


def _pitch_m(n_ch: int) -> float:
    return 0.15e-3 if int(n_ch) >= 192 else 0.3e-3


def _das_variant(vols: dict[str, np.ndarray], layers: frozenset[str], *, dt_us: float, c_mps: float) -> dict[str, Any]:
    n_ch = next(iter(vols.values())).shape[1]
    pitch = _pitch_m(n_ch)
    out: dict[str, Any] = {}
    cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def one(angle: str):
        if angle not in cache:
            cache[angle] = _das_profile(vols[angle], pitch_m=pitch, dt_us=dt_us, c_mps=c_mps)
        return cache[angle]

    if "ff" in layers:
        out["ff"] = {ang: _DasDs(*one(ang)) for ang in _FF_ANGLES if ang in vols}
    if "ll" in layers:
        out["ll"] = one("ZeroAngle")
    if "tt" in layers:
        # ponytail: DAS has no compound TT; each steered profile is beamformed on its own IQ
        out["tt"] = {ang: one(ang) for ang in _TT_ANGLES if ang in vols}
    if "tt_t" in layers:
        out["tt_t"] = {ang: one(ang) for ang in _TT_ANGLES if ang in vols}
    return out


def _dummy_circles(nframes: int, radius_mm: float) -> dict[str, Any]:
    vals = np.zeros((nframes, 4), dtype=np.float64)
    vals[:, 2] = radius_mm
    vals[:, 3] = 1.0

    class _C:
        def __init__(self, values):
            self.values = values

    return {name: _C(vals) for name in _FF_ANGLES}


def _fixed_radius_mm(qc: QcJob) -> float:
    return float(qc.ctx.inner_radius_mm)


def _compound_stack(setup, ctx, circles, radius, *, bf_type, bf_params, angle_key, custom_iq, range_fn):
    bf_vol: list[np.ndarray] = []
    lateral_deg = radial_mm = None
    cfg = dict(bf_params)
    for iframe in range(ctx.nframes):
        circles_subset = circles["ZeroAngle"][iframe : iframe + 1]
        cfg["pipe_inner_radius_mm"] = _circle_radius_mm(circles_subset, radius)
        kwargs: dict[str, Any] = {
            "frame_range": range_fn(iframe) if angle_key is None else range_fn(angle_key, iframe),
            "bf_type": bf_type,
            "bf_configs": cfg,
            "circles": circles_subset,
        }
        if custom_iq is not None:
            key = "ZeroAngle" if angle_key is None else angle_key
            kwargs["custom_iq_frames"] = custom_iq[key][iframe : iframe + 1]
        ds = setup.beamformer.beamform_compound_data(**kwargs)
        bf_vol.append(ds.data[0])
        if iframe == 0:
            lateral_deg = ds.coords["y"]["image_lateral_deg"].values
            radial_mm = ds.coords["z"]["image_depth_mm"].values
    return np.array(bf_vol), lateral_deg, radial_mm


def _fit_ff_circles(setup, fw, radius, bf_params_ff, ff_types):
    circles: dict[str, Any] = {}
    ds_zero = setup.beamformer.beamform_data(
        frame_range=fw.ff_range("ZeroAngle"),
        bf_type=ff_types[0],
        bf_configs=bf_params_ff,
        calc_circles=True,
        use_fixed_circles=True,
        fixed_circles_radii=radius,
        custom_iq_frames=None,
    )
    circles["ZeroAngle"] = _sanitize_circles(ds_zero.circles, radius)
    setup.ff_original["ZeroAngle"] = ds_zero
    for idx, angle_key in enumerate(_FF_ANGLES):
        if angle_key == "ZeroAngle":
            continue
        ds = setup.beamformer.beamform_data(
            frame_range=fw.ff_range(angle_key),
            bf_type=ff_types[idx],
            bf_configs=bf_params_ff,
            calc_circles=False,
            use_fixed_circles=True,
            fixed_circles_radii=radius,
            custom_iq_frames=None,
        )
        setup.ff_original[angle_key] = ds
        circles[angle_key] = circles["ZeroAngle"]
    setup.circles = circles
    return circles


def beamform_densify_variants(
    qc: QcJob,
    *,
    custom_vols: dict[str, dict[str, np.ndarray]] | None = None,
    modes: str | list[str] | None = ("FF", "LL", "TT", "TT_T"),
    fixed_radius_mm: float | None = None,
    prod_enable_interpolation: bool = True,
) -> BeamformResult:
    can_inject_256 = _require_interpolated_channel_api()
    if custom_vols and not can_inject_256:
        print(
            "stock ilipy has no 256-ch inject; DAS 256-ch volumes "
            "(prod_densify = attic toolkit fill, original = DAS of measured 128)"
        )
        layers = _resolve_layers(modes)
        radius = float(fixed_radius_mm) if fixed_radius_mm is not None else _fixed_radius_mm(qc)
        dt_us = float(qc.ctx.meta.get("dt_us_zero", 0.25))
        c_mps = float(qc.sos_fluid)
        out: dict[str, dict[str, Any]] = {
            "original": _das_variant(qc.vols_iq, layers, dt_us=dt_us, c_mps=c_mps),
        }
        for label, vols in custom_vols.items():
            out[label] = _das_variant(vols, layers, dt_us=dt_us, c_mps=c_mps)
        try:
            setup = _make_beamform_setup(qc, pci=0)
            setup.bf_params_ff = copy.deepcopy(FF_DEFAULTS)
            setup.bf_params_ff["fluid_velocity_mps"] = qc.sos_fluid
            ff_types = [
                BfImageType.InnerSurfaceDetect,
                BfImageType.InnerSurfaceDetect_NegAngle,
                BfImageType.InnerSurfaceDetect_PosAngle,
            ]
            circles = _fit_ff_circles(setup, qc.ctx.frame_window, radius, setup.bf_params_ff, ff_types)
        except Exception as exc:
            print(f"circle fit skipped ({exc})")
            circles = _dummy_circles(qc.nframes, radius)
        return BeamformResult(variants=out, circles=circles, ctx=qc.ctx, layers=layers)
    setup = _make_beamform_setup(qc, pci=0)
    ctx = qc.ctx
    fw = ctx.frame_window
    layers = _resolve_layers(modes)
    radius = float(fixed_radius_mm) if fixed_radius_mm is not None else _fixed_radius_mm(qc)
    setup.bf_params_ff = copy.deepcopy(FF_DEFAULTS)
    setup.bf_params_ff["fluid_velocity_mps"] = qc.sos_fluid
    setup.bf_params_ff["radial_range_mm"] = [15.0, 33.0]
    setup.bf_params_ll = copy.deepcopy(LL_DEFAULTS)
    setup.bf_params_ll["fluid_velocity_mps"] = qc.sos_fluid
    setup.bf_params_ll["steel_velocity_longitudinal_mps"] = float(ctx.meta["c1_L"])
    setup.bf_params_ll["radial_range_mm"] = [15.0, 35.0]
    for params in (setup.bf_params_ff, setup.bf_params_ll, setup.bf_params_tt, setup.bf_params_tt_t):
        params["enable_interpolation"] = bool(prod_enable_interpolation)
        params["upsample_iq"] = False
        params.pop("pci_flag", None)
    bf_ff_dense = _bf_params_dense256(setup.bf_params_ff)
    bf_ll_dense = _bf_params_dense256(setup.bf_params_ll)
    bf_tt_dense = _bf_params_dense256(setup.bf_params_tt)
    bf_tt_t_dense = _bf_params_dense256(setup.bf_params_tt_t)
    ff_types = [
        BfImageType.InnerSurfaceDetect,
        BfImageType.InnerSurfaceDetect_NegAngle,
        BfImageType.InnerSurfaceDetect_PosAngle,
    ]
    circles = _fit_ff_circles(setup, fw, radius, setup.bf_params_ff, ff_types)
    out: dict[str, dict[str, Any]] = {"original": {}}
    if "ff" in layers:
        out["original"]["ff"] = setup.ff_original
    if "ll" in layers:
        out["original"]["ll"] = _compound_stack(
            setup, ctx, circles, radius,
            bf_type=BfImageType.OuterSurfaceDetect, bf_params=setup.bf_params_ll,
            angle_key=None, custom_iq=None, range_fn=lambda iframe: fw.ll_range(iframe),
        )
    if "tt" in layers:
        out["original"]["tt"] = {}
        tt_types = [BfImageType.OuterSurfaceVerify_NegAngle, BfImageType.OuterSurfaceVerify_PosAngle]
        for idx, angle_key in enumerate(_TT_ANGLES):
            out["original"]["tt"][angle_key] = _compound_stack(
                setup, ctx, circles, radius,
                bf_type=tt_types[idx], bf_params=setup.bf_params_tt,
                angle_key=angle_key, custom_iq=None, range_fn=fw.tt_range,
            )
    if "tt_t" in layers:
        out["original"]["tt_t"] = {}
        tt_t_types = [BfImageType.CrackDetectOuterSurface_NegAngle, BfImageType.CrackDetectOuterSurface_PosAngle]
        for idx, angle_key in enumerate(_TT_ANGLES):
            out["original"]["tt_t"][angle_key] = _compound_stack(
                setup, ctx, circles, radius,
                bf_type=tt_t_types[idx], bf_params=setup.bf_params_tt_t,
                angle_key=angle_key, custom_iq=None, range_fn=fw.tt_range,
            )
    with _InterpolatedIqOverrideHook():
        for label, vols in (custom_vols or {}).items():
            custom_iq = vols_to_custom_iq(vols)
            out[label] = {}
            if "ff" in layers:
                ff_results = {}
                for idx, angle_key in enumerate(_FF_ANGLES):
                    ds = setup.beamformer.beamform_data(
                        frame_range=fw.ff_range(angle_key),
                        bf_type=ff_types[idx],
                        bf_configs=bf_ff_dense,
                        calc_circles=False,
                        use_fixed_circles=True,
                        fixed_circles_radii=radius,
                        custom_iq_frames=custom_iq[angle_key],
                    )
                    ff_results[angle_key] = ds
                out[label]["ff"] = ff_results
            if "ll" in layers:
                out[label]["ll"] = _compound_stack(
                    setup, ctx, circles, radius,
                    bf_type=BfImageType.OuterSurfaceDetect, bf_params=bf_ll_dense,
                    angle_key=None, custom_iq=custom_iq, range_fn=lambda iframe: fw.ll_range(iframe),
                )
            if "tt" in layers:
                out[label]["tt"] = {}
                tt_types = [BfImageType.OuterSurfaceVerify_NegAngle, BfImageType.OuterSurfaceVerify_PosAngle]
                for idx, angle_key in enumerate(_TT_ANGLES):
                    out[label]["tt"][angle_key] = _compound_stack(
                        setup, ctx, circles, radius,
                        bf_type=tt_types[idx], bf_params=bf_tt_dense,
                        angle_key=angle_key, custom_iq=custom_iq, range_fn=fw.tt_range,
                    )
            if "tt_t" in layers:
                out[label]["tt_t"] = {}
                tt_t_types = [BfImageType.CrackDetectOuterSurface_NegAngle, BfImageType.CrackDetectOuterSurface_PosAngle]
                for idx, angle_key in enumerate(_TT_ANGLES):
                    out[label]["tt_t"][angle_key] = _compound_stack(
                        setup, ctx, circles, radius,
                        bf_type=tt_t_types[idx], bf_params=bf_tt_t_dense,
                        angle_key=angle_key, custom_iq=custom_iq, range_fn=fw.tt_range,
                    )
    return BeamformResult(variants=out, circles=circles, ctx=ctx, layers=layers)


def beamform_recovery_variants(
    qc: QcJob,
    *,
    custom_vols: dict[str, dict[str, np.ndarray]] | None = None,
    modes: str | list[str] | None = ("FF", "LL", "TT", "TT_T"),
    fixed_radius_mm: float | None = None,
) -> BeamformResult:
    setup = _make_beamform_setup(qc, pci=0)
    ctx = qc.ctx
    fw = ctx.frame_window
    layers = _resolve_layers(modes)
    radius = float(fixed_radius_mm) if fixed_radius_mm is not None else _fixed_radius_mm(qc)
    setup.bf_params_ff = copy.deepcopy(FF_DEFAULTS)
    setup.bf_params_ff["fluid_velocity_mps"] = qc.sos_fluid
    setup.bf_params_ff["radial_range_mm"] = [15.0, 33.0]
    setup.bf_params_ll = copy.deepcopy(LL_DEFAULTS)
    setup.bf_params_ll["fluid_velocity_mps"] = qc.sos_fluid
    setup.bf_params_ll["steel_velocity_longitudinal_mps"] = float(ctx.meta["c1_L"])
    setup.bf_params_ll["radial_range_mm"] = [15.0, 35.0]
    for params in (setup.bf_params_ff, setup.bf_params_ll, setup.bf_params_tt, setup.bf_params_tt_t):
        params["enable_interpolation"] = False
        params["upsample_iq"] = False
        params.pop("pci_flag", None)
    bf_ff_128 = _bf_params_128ch(setup.bf_params_ff)
    bf_ll_128 = _bf_params_128ch(setup.bf_params_ll)
    bf_tt_128 = _bf_params_128ch(setup.bf_params_tt)
    bf_tt_t_128 = _bf_params_128ch(setup.bf_params_tt_t)
    ff_types = [
        BfImageType.InnerSurfaceDetect,
        BfImageType.InnerSurfaceDetect_NegAngle,
        BfImageType.InnerSurfaceDetect_PosAngle,
    ]
    circles = _fit_ff_circles(setup, fw, radius, setup.bf_params_ff, ff_types)
    out: dict[str, dict[str, Any]] = {"original": {}}
    if "ff" in layers:
        out["original"]["ff"] = setup.ff_original
    if "ll" in layers:
        out["original"]["ll"] = _compound_stack(
            setup, ctx, circles, radius,
            bf_type=BfImageType.OuterSurfaceDetect, bf_params=setup.bf_params_ll,
            angle_key=None, custom_iq=None, range_fn=lambda iframe: fw.ll_range(iframe),
        )
    if "tt" in layers:
        out["original"]["tt"] = {}
        tt_types = [BfImageType.OuterSurfaceVerify_NegAngle, BfImageType.OuterSurfaceVerify_PosAngle]
        for idx, angle_key in enumerate(_TT_ANGLES):
            out["original"]["tt"][angle_key] = _compound_stack(
                setup, ctx, circles, radius,
                bf_type=tt_types[idx], bf_params=setup.bf_params_tt,
                angle_key=angle_key, custom_iq=None, range_fn=fw.tt_range,
            )
    if "tt_t" in layers:
        out["original"]["tt_t"] = {}
        tt_t_types = [BfImageType.CrackDetectOuterSurface_NegAngle, BfImageType.CrackDetectOuterSurface_PosAngle]
        for idx, angle_key in enumerate(_TT_ANGLES):
            out["original"]["tt_t"][angle_key] = _compound_stack(
                setup, ctx, circles, radius,
                bf_type=tt_t_types[idx], bf_params=setup.bf_params_tt_t,
                angle_key=angle_key, custom_iq=None, range_fn=fw.tt_range,
            )
    for label, vols in (custom_vols or {}).items():
        custom_iq = vols_to_custom_iq(vols)
        out[label] = {}
        if "ff" in layers:
            ff_results = {}
            for idx, angle_key in enumerate(_FF_ANGLES):
                ds = setup.beamformer.beamform_data(
                    frame_range=fw.ff_range(angle_key),
                    bf_type=ff_types[idx],
                    bf_configs=bf_ff_128,
                    calc_circles=False,
                    use_fixed_circles=True,
                    fixed_circles_radii=radius,
                    custom_iq_frames=custom_iq[angle_key],
                )
                ff_results[angle_key] = ds
            out[label]["ff"] = ff_results
        if "ll" in layers:
            out[label]["ll"] = _compound_stack(
                setup, ctx, circles, radius,
                bf_type=BfImageType.OuterSurfaceDetect, bf_params=bf_ll_128,
                angle_key=None, custom_iq=custom_iq, range_fn=lambda iframe: fw.ll_range(iframe),
            )
        if "tt" in layers:
            out[label]["tt"] = {}
            tt_types = [BfImageType.OuterSurfaceVerify_NegAngle, BfImageType.OuterSurfaceVerify_PosAngle]
            for idx, angle_key in enumerate(_TT_ANGLES):
                out[label]["tt"][angle_key] = _compound_stack(
                    setup, ctx, circles, radius,
                    bf_type=tt_types[idx], bf_params=bf_tt_128,
                    angle_key=angle_key, custom_iq=custom_iq, range_fn=fw.tt_range,
                )
        if "tt_t" in layers:
            out[label]["tt_t"] = {}
            tt_t_types = [BfImageType.CrackDetectOuterSurface_NegAngle, BfImageType.CrackDetectOuterSurface_PosAngle]
            for idx, angle_key in enumerate(_TT_ANGLES):
                out[label]["tt_t"][angle_key] = _compound_stack(
                    setup, ctx, circles, radius,
                    bf_type=tt_t_types[idx], bf_params=bf_tt_t_128,
                    angle_key=angle_key, custom_iq=custom_iq, range_fn=fw.tt_range,
                )
    return BeamformResult(variants=out, circles=circles, ctx=ctx, layers=layers)


def mode_volume(result: BeamformResult, variant: str, mode: str):
    res = result.variants[variant]
    ctx = result.ctx
    if mode == "ff_zero":
        ds = res["ff"]["ZeroAngle"]
        data = np.asarray(ds.data)
        lateral = np.asarray(ds.coords["y"]["image_lateral_deg"].values)
        radial = np.asarray(ds.coords["z"]["image_depth_mm"].values)
        fits = _inner_wall_from_circles(
            result.circles["ZeroAngle"].values,
            lateral,
            inner_radius_mm=ctx.inner_radius_mm,
            target_standoff_mm=ctx.target_standoff_mm,
        )
        return data, lateral, radial, fits
    if mode == "ff_neg":
        ds = res["ff"]["NegAngle"]
        return np.asarray(ds.data), np.asarray(ds.coords["y"]["image_lateral_deg"].values), np.asarray(ds.coords["z"]["image_depth_mm"].values), None
    if mode == "ff_pos":
        ds = res["ff"]["PosAngle"]
        return np.asarray(ds.data), np.asarray(ds.coords["y"]["image_lateral_deg"].values), np.asarray(ds.coords["z"]["image_depth_mm"].values), None
    if mode == "ll":
        data, lateral, radial = res["ll"]
        fits = _inner_wall_from_circles(result.circles["ZeroAngle"].values, np.asarray(lateral), inner_radius_mm=ctx.inner_radius_mm, target_standoff_mm=ctx.target_standoff_mm)
        return np.asarray(data), np.asarray(lateral), np.asarray(radial), fits
    if mode in ("tt_neg", "tt_pos"):
        key = "NegAngle" if mode == "tt_neg" else "PosAngle"
        data, lateral, radial = res["tt"][key]
        fits = _inner_wall_from_circles(result.circles["ZeroAngle"].values, np.asarray(lateral), inner_radius_mm=ctx.inner_radius_mm, target_standoff_mm=ctx.target_standoff_mm)
        return np.asarray(data), np.asarray(lateral), np.asarray(radial), fits
    if mode in ("tt_t_neg", "tt_t_pos"):
        key = "NegAngle" if mode == "tt_t_neg" else "PosAngle"
        data, lateral, radial = res["tt_t"][key]
        fits = _inner_wall_from_circles(result.circles["ZeroAngle"].values, np.asarray(lateral), inner_radius_mm=ctx.inner_radius_mm, target_standoff_mm=ctx.target_standoff_mm)
        return np.asarray(data), np.asarray(lateral), np.asarray(radial), fits
    raise ValueError(f"Unknown mode {mode!r}")


def ff_frame_mag(data, lateral, radial, fi: int):
    mag = np.abs(data[fi].astype(np.complex128))
    nlat, nrad = len(lateral), len(radial)
    # Prefer (radial, lateral) first so a square 128-ch DAS stack is not
    # transposed relative to 256-ch (N, D, S) DAS.
    if mag.shape == (nrad, nlat):
        img = mag
    elif mag.shape == (nlat, nrad):
        img = mag.T
    else:
        img = mag.T
    extent = [float(lateral[0]), float(lateral[-1]), float(radial[-1]), float(radial[0])]
    return img, extent


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    vol = (rng.normal(size=(2, 256, 48)) + 1j * rng.normal(size=(2, 256, 48))).astype(np.complex64)
    data, lat, rad = _das_profile(vol, pitch_m=0.15e-3, dt_us=0.25, c_mps=1540.0)
    assert data.shape == (2, 128, 256), data.shape
    img, _ = ff_frame_mag(data, lat, rad, 0)
    assert img.shape == (128, 256), img.shape
    vol128 = (rng.normal(size=(2, 128, 48)) + 1j * rng.normal(size=(2, 128, 48))).astype(np.complex64)
    d128, lat128, rad128 = _das_profile(vol128, pitch_m=0.3e-3, dt_us=0.25, c_mps=1540.0)
    img128, _ = ff_frame_mag(d128, lat128, rad128, 0)
    assert img128.shape == (len(rad128), len(lat128)), img128.shape
    print("das fallback ok", data.shape, img.shape, img128.shape)
