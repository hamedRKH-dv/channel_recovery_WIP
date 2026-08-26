"""Canonical IQ inference for friend + W-CBADL checkpoints. No ili.

This is the same tensor path as `qc_utils.InferenceQC.infer`. Both families
take `x` as `[1, 6, C, T]` (I/Q × Zero/Neg/Pos, channel then time) plus
`keep_mask` `[1, C]`. W-CBADL permutes internally; kit teachers do not.

Do not RMS in your own trainer loop and then call this — the script RMS-scales
per frame, zeros recovery holes, and (densify) scatters 128 → 256 evens.

Input npz (any one of):
  ZeroAngle, NegAngle, PosAngle  complex64 [F, C, T]
  x                              float32   [F, 6, C, T]   --layout ct  (QC / DI)
  x                              float32   [F, 6, T, C]   --layout tc  (chanrec train)

C is 128 for recovery (full grid; holes may be GT or already zero) and 128
measured for densify (script scatters onto 256).

Examples:
  python infer_iq.py --list
  python infer_iq.py --suite 96 --input clip.npz --out-dir ./out
  python infer_iq.py --models branched_64 wcbadl_rx64_best --input clip.npz
  python infer_iq.py --suite 256 --input clip.npz --layout ct
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from models import attach_tx_timing, load_checkpoint, load_tx_timing, read_cfg
from sampling import binary_mask, keep_indices, task_kind

PROFILE_KEYS = ("ZeroAngle", "NegAngle", "PosAngle")

SUITES: dict[str, list[str]] = {
    "64": [
        "wcbadl_rx64_cascade",
        "wcbadl_rx64_residual",
        "wcbadl_rx64_best",
        "branched_64",
    ],
    "96": [
        "wcbadl_rx96a_newfreeze_env",
        "wcbadl_rx96a_best_beam_ft",
        "branched_96",
        "wcbadl_rx96a_3ch_distill_haar3",
        "rx96a_3ch_branched",
    ],
    "256": [
        "wcbadl_rx128_256_prodenv",
        "wcbadl_rx128_256_distill",
        "wcbadl_rx128_256_distill_w24",
        "v17a",
    ],
}


def frame_rms(x: np.ndarray, eps: float = 1e-6) -> float:
    return float(np.sqrt(np.mean(np.square(x))).clip(min=eps))


def scatter_to_dense(src: np.ndarray, keep_idx: np.ndarray, n_out: int) -> np.ndarray:
    out = np.zeros((src.shape[0], n_out, src.shape[-1]), dtype=np.float32)
    out[:, keep_idx, :] = src
    return out


def ri_to_complex(ri6: np.ndarray) -> np.ndarray:
    parts = [ri6[2 * a] + 1j * ri6[2 * a + 1] for a in range(3)]
    return np.stack(parts, axis=0)


def vols_to_ri6(vols: dict[str, np.ndarray]) -> np.ndarray:
    """`{Angle: (F,C,T)}` complex -> `(F,6,C,T)` float."""
    f, c, t = vols["ZeroAngle"].shape
    out = np.zeros((f, 6, c, t), dtype=np.float32)
    for i, name in enumerate(PROFILE_KEYS):
        v = vols[name]
        out[:, 2 * i] = v.real.astype(np.float32)
        out[:, 2 * i + 1] = v.imag.astype(np.float32)
    return out


def ri6_to_vols(ri6: np.ndarray) -> dict[str, np.ndarray]:
    """`(F,6,C,T)` float -> `{Angle: (F,C,T)}` complex64."""
    out: dict[str, np.ndarray] = {}
    for i, name in enumerate(PROFILE_KEYS):
        out[name] = (ri6[:, 2 * i] + 1j * ri6[:, 2 * i + 1]).astype(np.complex64)
    return out


@torch.no_grad()
def predict_recovery_ri6(
    model: torch.nn.Module,
    ri6: np.ndarray,
    keep: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """One 128-ch frame `[6, C, T]` -> same shape. RMS, zero holes, forward, unscale."""
    keep_f = keep.astype(np.float32)
    scale = frame_rms(ri6)
    x = (ri6 * keep_f[None, :, None] / scale).astype(np.float32)
    xt = torch.from_numpy(x).unsqueeze(0).to(device)
    kt = torch.from_numpy(keep_f).unsqueeze(0).to(device)
    pred = model(xt, keep_mask=kt)[0].cpu().numpy() * scale
    return pred.astype(np.float32)


@torch.no_grad()
def predict_densify_ri6(
    model: torch.nn.Module,
    ri6_128: np.ndarray,
    keep: np.ndarray,
    keep_idx: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Measured 128 `[6, 128, T]` -> dense 256 `[6, 256, T]`. RMS on packed 128."""
    n256 = int(keep.size)
    dense = scatter_to_dense(ri6_128, keep_idx, n256)
    scale = frame_rms(ri6_128)
    x = (dense / scale).astype(np.float32)
    xt = torch.from_numpy(x).unsqueeze(0).to(device)
    kt = torch.from_numpy(keep.astype(np.float32)).unsqueeze(0).to(device)
    pred = model(xt, keep_mask=kt)[0].cpu().numpy() * scale
    return pred.astype(np.float32)


def load_input(path: Path, *, layout: str) -> np.ndarray:
    """Return `x` as `[F, 6, C, T]` float32."""
    path = Path(path)
    if path.suffix == ".npy":
        x = np.load(path)
        keys = None
    else:
        z = np.load(path)
        keys = list(z.files)
        if "ZeroAngle" in z.files:
            vols = {k: np.asarray(z[k]) for k in PROFILE_KEYS}
            x = vols_to_ri6(vols)
            if layout == "tc":
                x = np.transpose(x, (0, 1, 3, 2))
            return x.astype(np.float32)
        x = np.asarray(z["x"] if "x" in z.files else z[keys[0]])
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 3:
        x = x[None]
    if x.ndim != 4 or x.shape[1] != 6:
        raise ValueError(f"{path}: expected [F,6,C,T] or [F,6,T,C], got {x.shape}")
    if layout == "tc":
        x = np.transpose(x, (0, 1, 3, 2))
    return np.ascontiguousarray(x)


def save_vols(path: Path, vols: dict[str, np.ndarray], **meta: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: np.asarray(v) for k, v in vols.items()}
    for k, v in meta.items():
        payload[k] = np.asarray(v)
    np.savez_compressed(path, **payload)


def _load_ready(
    name: str,
    ckpt_root: Path,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any], np.ndarray]:
    model_dir = ckpt_root / name
    model, cfg = load_checkpoint(model_dir, device)
    tid = str(cfg.get("task_id", ""))
    keep = binary_mask(tid)
    if task_kind(tid) == "densify":
        tx_path = ckpt_root / "tx_timing.npz"
        if tx_path.is_file():
            attach_tx_timing(
                model,
                load_tx_timing(tx_path),
                reverse=bool(cfg.get("data", {}).get("reverse_interpolation_direction", False)),
            )
    n_ang = int((cfg.get("model") or {}).get("n_angles", 3))
    print(f"loaded {name}  task={tid}  n_angles={n_ang}  C={keep.size}  keep={int(keep.sum())}")
    return model, cfg, keep


def infer_models(
    names: list[str],
    x_ct: np.ndarray,
    *,
    ckpt_root: Path,
    device: torch.device,
) -> dict[str, dict[str, np.ndarray]]:
    """`x_ct` is `[F,6,C,T]`. Returns `{model: {angle: (F,C_out,T)}}`."""
    out: dict[str, dict[str, np.ndarray]] = {}
    for name in names:
        model_dir = ckpt_root / name
        if not (model_dir / "best.pt").is_file():
            print(f"skip {name}: no {model_dir / 'best.pt'}")
            continue
        model, cfg, keep = _load_ready(name, ckpt_root, device)
        tid = str(cfg.get("task_id", ""))
        kind = task_kind(tid)
        f, _, c_in, t = x_ct.shape
        if kind == "recovery":
            if c_in != keep.size:
                raise ValueError(f"{name}: recovery wants C={keep.size}, input C={c_in}")
            pred = np.zeros_like(x_ct)
            for fi in range(f):
                pred[fi] = predict_recovery_ri6(model, x_ct[fi], keep, device)
        else:
            idx = keep_indices(tid)
            if c_in == 128:
                src128 = x_ct
            elif c_in == 256:
                src128 = x_ct[:, :, idx, :]
            else:
                raise ValueError(f"{name}: densify wants C=128 (or 256 to gather evens), got {c_in}")
            pred = np.zeros((f, 6, int(keep.size), t), dtype=np.float32)
            for fi in range(f):
                pred[fi] = predict_densify_ri6(model, src128[fi], keep, idx, device)
        out[name] = ri6_to_vols(pred)
        model.to("cpu")
        print(f"infer done  {name}  pred {out[name]['ZeroAngle'].shape}")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true", help="print checkpoints and exit")
    p.add_argument("--suite", choices=sorted(SUITES), help="64, 96, or 256 default model lists")
    p.add_argument("--models", nargs="+", help="checkpoint folder names under --ckpt-root")
    p.add_argument("--input", type=Path, help="npz/npy IQ")
    p.add_argument("--layout", choices=("ct", "tc"), default="ct", help="x axis order: C then T (QC/DI) or T then C (chanrec)")
    p.add_argument("--out-dir", type=Path, default=PKG / "outputs" / "infer_iq")
    p.add_argument("--ckpt-root", type=Path, default=PKG / "checkpoints")
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)

    if args.list:
        for d in sorted(args.ckpt_root.iterdir()) if args.ckpt_root.is_dir() else []:
            if not (d / "best.pt").is_file():
                continue
            cfg = read_cfg(d)
            tid = str(cfg.get("task_id", "?"))
            n_ang = (cfg.get("model") or {}).get("n_angles", "?")
            print(f"{d.name:40s}  task={tid:16s}  n_angles={n_ang}")
        return 0

    names = list(args.models or [])
    if args.suite:
        names = list(SUITES[args.suite]) + names
    # de-dupe, keep order
    seen: set[str] = set()
    names = [n for n in names if not (n in seen or seen.add(n))]
    if not names or args.input is None:
        p.error("pass --list, or --input plus --suite/--models")

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else (args.device if args.device != "auto" else "cpu")
    )
    x = load_input(args.input, layout=args.layout)
    print(f"input {args.input}  x={tuple(x.shape)}  layout={args.layout}  device={device}")
    preds = infer_models(names, x, ckpt_root=args.ckpt_root, device=device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, vols in preds.items():
        dest = args.out_dir / f"{name}.npz"
        save_vols(dest, vols, model=name)
        print(f"wrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
