"""Simple inference + beamforming QC for export to teammates."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from ilipy.beamformer import BfImageType

try:
    from . import bf_core as bf
    from .infer_iq import predict_densify_ri6, predict_recovery_ri6
    from .models import attach_tx_timing, list_models, load_checkpoint, load_tx_timing
    from .sampling import binary_mask, keep_indices, task_kind
except ImportError:
    import bf_core as bf
    from infer_iq import predict_densify_ri6, predict_recovery_ri6
    from models import attach_tx_timing, list_models, load_checkpoint, load_tx_timing
    from sampling import binary_mask, keep_indices, task_kind

PACKAGE_DIR = Path(__file__).resolve().parent
CHECKPOINTS_DIR = PACKAGE_DIR / "checkpoints"
OUTPUTS_DIR = PACKAGE_DIR / "outputs"

PROFILE_KEYS = ("ZeroAngle", "NegAngle", "PosAngle")
COMPARE_MODES = ["ff_zero", "ll", "tt_neg", "tt_pos", "tt_t_neg", "tt_t_pos"]
MODE_LABELS = {
    "ff_zero": "FF ZeroAngle",
    "ll": "LL",
    "tt_neg": "TT NegAngle",
    "tt_pos": "TT PosAngle",
    "tt_t_neg": "TT-T NegAngle",
    "tt_t_pos": "TT-T PosAngle",
}


def _complex_to_ri(iq: np.ndarray) -> np.ndarray:
    return np.stack([iq.real.astype(np.float32), iq.imag.astype(np.float32)], axis=0)


def _ri_to_complex(ri6: np.ndarray) -> np.ndarray:
    parts = []
    for a in range(3):
        parts.append(ri6[2 * a] + 1j * ri6[2 * a + 1])
    return np.stack(parts, axis=0)


def _align_vols_t(vols: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Pad/truncate all angles to a common T (max across angles)."""
    t_max = max(v.shape[-1] for v in vols.values())
    out: dict[str, np.ndarray] = {}
    for k, v in vols.items():
        if v.shape[-1] == t_max:
            out[k] = v
        elif v.shape[-1] > t_max:
            out[k] = v[..., :t_max]
        else:
            pad = t_max - v.shape[-1]
            out[k] = np.pad(v, [(0, 0), (0, 0), (0, pad)], mode="constant")
    return out


def _vols_to_ri6_window(vols: dict[str, np.ndarray]) -> np.ndarray:
    """``{Angle: (N,C,T)}`` -> ``(N,6,C,T)`` real/imag."""
    n = vols["ZeroAngle"].shape[0]
    out = np.zeros((n, 6, vols["ZeroAngle"].shape[1], vols["ZeroAngle"].shape[2]), dtype=np.float32)
    for i, name in enumerate(PROFILE_KEYS):
        c = vols[name]
        out[:, 2 * i] = c.real.astype(np.float32)
        out[:, 2 * i + 1] = c.imag.astype(np.float32)
    return out


def _ri6_window_to_vols(ri6: np.ndarray) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for i, name in enumerate(PROFILE_KEYS):
        out[name] = (ri6[:, 2 * i] + 1j * ri6[:, 2 * i + 1]).astype(np.complex64)
    return out


class InferenceQC:
    """One-model inference + beamforming QC at a run pipe distance."""

    def __init__(
        self,
        *,
        task: str,
        model_name: str | list[str],
        inspection_id: str,
        track_id: int,
        pipe_distance_m: float,
        environment: str = "prod",
        num_frames: int = 6,
        modes: list[str] | None = None,
        package_dir: Path | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        self.task = str(task).lower()
        if self.task not in ("densify", "recovery"):
            raise ValueError("task must be 'densify' or 'recovery'")
        names = [model_name] if isinstance(model_name, str) else list(model_name)
        if not names:
            raise ValueError("model_name required")
        self.model_names = names
        self.model_name = names[0]
        self.inspection_id = inspection_id
        self.track_id = int(track_id)
        self.pipe_distance_m = float(pipe_distance_m)
        self.environment = environment
        self.num_frames = int(num_frames)
        self.modes = modes or ["FF", "LL", "TT", "TT_T"]
        self.package_dir = Path(package_dir) if package_dir else PACKAGE_DIR
        self.checkpoints_dir = self.package_dir / "checkpoints"
        self.outputs_dir = self.package_dir / "outputs"
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.qc: bf.QcJob | None = None
        self.qc_frame: int | None = None
        self.model: torch.nn.Module | None = None
        self.cfg: dict[str, Any] = {}
        self.keep_mask: np.ndarray | None = None
        self.bf_result: bf.BeamformResult | None = None
        self.variant_order: list[str] = []
        self.metrics_rows: list[dict[str, Any]] = []
        self._circle_fit_params: dict[str, Any] | None = None

    def load(self) -> None:
        model_dir = self.checkpoints_dir / self.model_name
        if not (model_dir / "best.pt").is_file():
            raise FileNotFoundError(f"No checkpoint at {model_dir / 'best.pt'}")
        self.model, self.cfg = load_checkpoint(model_dir, self.device)
        tid = str(self.cfg.get("task_id", ""))
        if task_kind(tid) != self.task:
            raise ValueError(f"Model {self.model_name} is task={tid!r}, notebook expects {self.task!r}")
        self.keep_mask = binary_mask(tid)
        tx_path = self.checkpoints_dir / "tx_timing.npz"
        if self.task == "densify" and tx_path.is_file():
            attach_tx_timing(
                self.model,
                load_tx_timing(tx_path),
                reverse=bool(self.cfg.get("data", {}).get("reverse_interpolation_direction", False)),
            )
        job = bf.RunJob(
            inspection_id=self.inspection_id,
            track_id=self.track_id,
            pipe_distance_m=self.pipe_distance_m,
            num_frames=self.num_frames,
            environment=self.environment,
        )
        self.qc = bf.load_run_qc_job(job)
        self.qc_frame = int(self.qc.ctx.frame_window.center_iframe or self.qc.nframes // 2)
        fw = self.qc.ctx.frame_window
        print(
            f"loaded model={self.model_name} task={tid} device={self.device}\n"
            f"clip={self.qc.ctx.clip_id} nframes={self.qc.nframes} qc_frame={self.qc_frame}\n"
            f"pipe_distance window (m): {self.qc.ctx.y_ax_mm}\n"
            f"start_idxs={fw.start_idxs} center_idxs={self.qc.ctx.meta.get('center_idxs')}"
        )

    @torch.no_grad()
    def infer(self) -> None:
        if self.qc is None or self.model is None or self.keep_mask is None:
            raise RuntimeError("call load() first")
        assert self.model is not None
        vols128_native = self.qc.vols_iq
        vols128 = _align_vols_t(vols128_native)
        n = self.qc.nframes
        tid = str(self.cfg.get("task_id", ""))

        if self.task == "recovery":
            ri6 = _vols_to_ri6_window(vols128)
            keep_bool = self.keep_mask.astype(bool)
            sparse = bf.sparsify_vols(vols128_native, keep_bool)
            prod = bf.production_interp_vols(self.qc, sparse, keep_bool)
            self._pred_by_model = {}
            for name in self.model_names:
                if name == self.model_name:
                    model, keep = self.model, self.keep_mask
                else:
                    model, cfg = load_checkpoint(self.checkpoints_dir / name, self.device)
                    tid_i = str(cfg.get("task_id", ""))
                    if task_kind(tid_i) != self.task:
                        raise ValueError(f"Model {name} is task={tid_i!r}, notebook expects {self.task!r}")
                    keep = binary_mask(tid_i)
                keep_f = keep.astype(np.float32)
                preds_aligned: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in vols128.items()}
                for fi in range(n):
                    pred = predict_recovery_ri6(model, ri6[fi], keep_f, self.device)
                    pred_ri = _ri_to_complex(pred)
                    for i, pname in enumerate(PROFILE_KEYS):
                        preds_aligned[pname][fi] = pred_ri[i]
                preds = {}
                for pname in PROFILE_KEYS:
                    nat_t = vols128_native[pname].shape[-1]
                    preds[pname] = preds_aligned[pname][..., :nat_t].astype(np.complex64)
                self._pred_by_model[name] = preds
                print(f"recovery infer done  model={name}")
            self._pred_vols = self._pred_by_model[self.model_name]
            self._sparse_vols = sparse
            self._prod_vols = prod
            self._gt_vols = vols128_native
            err = float(np.max(np.abs(prod["ZeroAngle"][:, keep_bool] - vols128_native["ZeroAngle"][:, keep_bool])))
            print(f"recovery infer done  prod kept_max_abs_err={err:.3e}")
            return

        # densify — one or more checkpoints, same 128-ch input
        self._pred_by_model: dict[str, dict[str, np.ndarray]] = {}
        tx_path = self.checkpoints_dir / "tx_timing.npz"
        for name in self.model_names:
            if name == self.model_name:
                model, cfg, keep = self.model, self.cfg, self.keep_mask
            else:
                model, cfg = load_checkpoint(self.checkpoints_dir / name, self.device)
                tid_i = str(cfg.get("task_id", ""))
                if task_kind(tid_i) != self.task:
                    raise ValueError(f"Model {name} is task={tid_i!r}, notebook expects {self.task!r}")
                keep = binary_mask(tid_i)
                if tx_path.is_file():
                    attach_tx_timing(
                        model,
                        load_tx_timing(tx_path),
                        reverse=bool(cfg.get("data", {}).get("reverse_interpolation_direction", False)),
                    )
                tid = tid_i
            keep_idx = keep_indices(str(cfg.get("task_id", tid)))
            n256 = int(keep.size)
            ri6_128 = _vols_to_ri6_window(vols128)
            ri6_256 = np.zeros((n, 6, n256, ri6_128.shape[-1]), dtype=np.float32)
            keep256 = keep.astype(np.float32)
            for fi in range(n):
                ri6_256[fi] = predict_densify_ri6(model, ri6_128[fi], keep256, keep_idx, self.device)
            pred_vols_aligned = _ri6_window_to_vols(ri6_256)
            pred_vols = {}
            for pname in PROFILE_KEYS:
                nat_t = vols128_native[pname].shape[-1]
                pred_vols[pname] = pred_vols_aligned[pname][..., :nat_t].astype(np.complex64)
            self._pred_by_model[name] = pred_vols
            print(f"densify infer done  model={name} pred shape={pred_vols['ZeroAngle'].shape}")
        self._pred_vols = self._pred_by_model[self.model_name]
        self._prod_vols = bf.production_densify_vols(self.qc, vols128_native)
        self._input_vols = {k: vols128_native[k].copy() for k in vols128_native}

    def beamform(self) -> None:
        if self.qc is None:
            raise RuntimeError("call load() and infer() first")
        radius = float(self.qc.ctx.inner_radius_mm)
        custom: dict[str, dict[str, np.ndarray]] = {}
        if self.task == "densify":
            custom["prod_densify"] = self._prod_vols
            preds = getattr(self, "_pred_by_model", {self.model_name: self._pred_vols})
            for name, vols in preds.items():
                custom[f"pred:{name}"] = vols
            self.variant_order = ["original", "prod_densify"] + [f"pred:{n}" for n in preds]
            self.bf_result = bf.beamform_densify_variants(
                self.qc, custom_vols=custom, modes=self.modes, fixed_radius_mm=radius
            )
        else:
            custom["gt"] = self._gt_vols
            custom["sparse"] = self._sparse_vols
            custom["prod_interp"] = self._prod_vols
            preds = getattr(self, "_pred_by_model", {self.model_name: self._pred_vols})
            for name, vols in preds.items():
                custom[f"pred:{name}"] = vols
            self.variant_order = ["original", "gt", "sparse", "prod_interp"] + [f"pred:{n}" for n in preds]
            self.bf_result = bf.beamform_recovery_variants(
                self.qc, custom_vols=custom, modes=self.modes, fixed_radius_mm=radius
            )
        print("BF variants:", list(self.bf_result.variants))
        print("modes:", self.bf_result.modes())

    def _output_subdir(self) -> Path:
        models = "+".join(getattr(self, "model_names", [self.model_name]))
        tag = f"{self.inspection_id}_track{self.track_id}_{self.pipe_distance_m:.1f}m_{models}"
        out = self.outputs_dir / tag.replace("/", "_")
        out.mkdir(parents=True, exist_ok=True)
        return out

    def plot(self, *, save: bool = True, show: bool = True, pclip: float = 0.995) -> None:
        if self.bf_result is None or self.qc_frame is None:
            raise RuntimeError("call beamform() first")
        out_dir = self._output_subdir()
        fi = self.qc_frame
        for mode in COMPARE_MODES:
            if mode not in self.bf_result.modes():
                continue
            panels = []
            names = []
            vmax = 0.0
            for name in self.variant_order:
                if name not in self.bf_result.variants:
                    continue
                data, lateral, radial, _ = bf.mode_volume(self.bf_result, name, mode)
                if fi >= data.shape[0]:
                    continue
                img, extent = bf.ff_frame_mag(data, lateral, radial, fi)
                vmax = max(vmax, float(np.percentile(img, pclip * 100.0)))
                panels.append((name, img, extent))
                names.append(name)
            if not panels:
                continue
            fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 4.2), constrained_layout=True)
            if len(panels) == 1:
                axes = [axes]
            for ax, (name, img, extent) in zip(axes, panels):
                im = ax.imshow(img, cmap="jet", aspect="auto", origin="upper", vmin=0, vmax=vmax, extent=extent)
                ax.set_title(name)
                ax.set_xlabel("deg")
                ax.set_ylabel("mm")
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            fig.suptitle(f"{MODE_LABELS.get(mode, mode)}  frame={fi}  pipe≈{self.pipe_distance_m:.1f} m")
            if save:
                png = out_dir / f"{mode}.png"
                fig.savefig(png, dpi=130)
                print(f"saved {png}")
            if show:
                plt.show()
            else:
                plt.close(fig)

    def metrics(self, *, save: bool = True) -> list[dict[str, Any]]:
        if self.bf_result is None or self.qc_frame is None:
            raise RuntimeError("call beamform() first")
        rows: list[dict[str, Any]] = []
        fi = self.qc_frame
        # Densify original is 128-ch DAS; prod/pred are 256-ch. Masks must
        # come from a same-grid reference.
        if self.task == "densify" and "prod_densify" in self.bf_result.variants:
            ref_name = "prod_densify"
        else:
            ref_name = "original"
        for mode in COMPARE_MODES:
            if mode not in self.bf_result.modes():
                continue
            ref_data, lat, rad, fits = bf.mode_volume(self.bf_result, ref_name, mode)
            ref_img, _ = bf.ff_frame_mag(ref_data, lat, rad, fi)
            ref_img = np.asarray(ref_img, dtype=np.float64)
            robust_max = float(np.percentile(ref_img, 99.9))
            on = ref_img >= 0.15 * robust_max
            off = ~on
            wall_band = on
            gt_img = None
            if "gt" in self.bf_result.variants:
                gd, gla, gra, _ = bf.mode_volume(self.bf_result, "gt", mode)
                gt_img, _ = bf.ff_frame_mag(gd, gla, gra, fi)
                gt_img = np.asarray(gt_img, dtype=np.float64)
            for name in self.variant_order:
                if name not in self.bf_result.variants:
                    continue
                data, la, ra, _ = bf.mode_volume(self.bf_result, name, mode)
                img, _ = bf.ff_frame_mag(data, la, ra, fi)
                img = np.asarray(img, dtype=np.float64)
                if img.shape != ref_img.shape:
                    print(
                        f"{mode:10s} {name:18s}  skipped "
                        f"(shape {img.shape} != {ref_name} {ref_img.shape})"
                    )
                    continue
                off_ratio = float(img[off].mean() / max(ref_img[on].mean(), 1e-12))
                wall_peak = float(img[wall_band].max() / max(ref_img[wall_band].max(), 1e-12))
                if gt_img is not None and name != "gt" and gt_img.shape == img.shape:
                    nrmse = float(np.linalg.norm(img - gt_img) / max(np.linalg.norm(gt_img), 1e-12))
                else:
                    nrmse = float("nan")
                row = {
                    "mode": mode,
                    "variant": name,
                    "ref": ref_name,
                    "off_reflector_ratio": off_ratio,
                    "wall_peak_ratio_vs_original": wall_peak,
                    "nrmse_vs_gt": nrmse,
                }
                rows.append(row)
                print(
                    f"{mode:10s} {name:18s}  off_refl={off_ratio:.4f}  "
                    f"wall_peak={wall_peak:.3f}  nrmse_gt={nrmse:.4f}"
                )
        self.metrics_rows = rows
        if save:
            out_dir = self._output_subdir()
            csv_path = out_dir / "metrics.csv"
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
                if rows:
                    w.writeheader()
                    w.writerows(rows)
            print(f"saved {csv_path}")
        return rows

    def plot_circle_fit(self, frame_idx: int | None = None, *, show: bool = True) -> None:
        if self.bf_result is None:
            raise RuntimeError("call beamform() first")
        fi = self.qc_frame if frame_idx is None else int(frame_idx)
        data, lateral, radial, fits = bf.mode_volume(self.bf_result, "original", "ff_zero")
        img, extent = bf.ff_frame_mag(data, lateral, radial, fi)
        fig, ax = plt.subplots(figsize=(5.6, 4.8), constrained_layout=True)
        vmax = float(np.percentile(img, 99.5))
        ax.imshow(img, cmap="jet", aspect="auto", origin="upper", vmin=0, vmax=vmax, extent=extent)
        if fits is not None and fi < fits.shape[0]:
            ax.plot(lateral, fits[fi], color="white", lw=0.9, alpha=0.85, label="wall fit")
        circ = np.asarray(self.bf_result.circles["ZeroAngle"].values)[fi]
        ax.set_title(f"original FF + circle fit  R={circ[2]:.2f} mm  conf={circ[3]:.3f}")
        ax.set_xlabel("deg")
        ax.set_ylabel("mm")
        ax.legend(loc="upper right")
        out = self._output_subdir() / "circle_fit_ff_zero.png"
        fig.savefig(out, dpi=130)
        print(f"saved {out}")
        if show:
            plt.show()
        else:
            plt.close(fig)

    def explore_circle_fit(self, frame_idx: int | None = None) -> None:
        try:
            import beamformer as bfplot
        except ImportError as exc:
            raise RuntimeError("beamformer plot package not installed") from exc
        fi = self.qc_frame if frame_idx is None else int(frame_idx)
        data, lateral, radial, fits = bf.mode_volume(self.bf_result, "original", "ff_zero")
        mag = np.abs(data.astype(np.complex128))
        bfplot.plot.set_inline()
        bfplot.plot.image_explorer(
            mag,
            x=lateral,
            z=radial,
            unit_x="deg",
            unit_z="mm",
            label_x="deg",
            label_z="mm",
            ix0=fi,
            fits=fits,
        )

    def refit_circles(
        self,
        circle_fit_params: dict[str, Any],
        *,
        fixed_radius_mm: float | None = None,
    ) -> None:
        """Re-beamform with custom circle_fit_params (use when default fit looks wrong)."""
        if self.qc is None:
            raise RuntimeError("call load() first")
        self._circle_fit_params = dict(circle_fit_params)
        radius = float(fixed_radius_mm or self.qc.ctx.inner_radius_mm)
        setup = bf._make_beamform_setup(self.qc, pci=0)
        params = setup.bf_params_ff.copy()
        params["circle_fit_params"] = dict(circle_fit_params)
        params["fluid_velocity_mps"] = self.qc.sos_fluid
        params["radial_range_mm"] = [15.0, 33.0]
        fw = self.qc.ctx.frame_window
        ds = setup.beamformer.beamform_data(
            frame_range=fw.ff_range("ZeroAngle"),
            bf_type=BfImageType.InnerSurfaceDetect,
            bf_configs=params,
            calc_circles=True,
            use_fixed_circles=True,
            fixed_circles_radii=radius,
            custom_iq_frames=None,
        )
        circles = bf._sanitize_circles(ds.circles, radius)
        if self.bf_result is not None:
            self.bf_result.circles["ZeroAngle"] = circles
            self.bf_result.circles["NegAngle"] = circles
            self.bf_result.circles["PosAngle"] = circles
        print("refit circles:\n", np.asarray(circles.values))
        self.beamform()
