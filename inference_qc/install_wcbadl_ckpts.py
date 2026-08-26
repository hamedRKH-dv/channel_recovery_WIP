"""
Copy chanrec W-CBADL checkpoints into the QC kit. Run from the repo root; teammates
never need this -- it only builds `checkpoints/<name>/{best.pt,config.json}`.

    python inference_qc/install_wcbadl_ckpts.py

Re-run to pick up a newer best.pt (e.g. when the prodenv densify run finishes).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"

# MODEL_NAME -> run dir under runs/. See inference_qc/README.md.
RUNS = {
    "wcbadl_rx64_best": "deep_interp_rx64_best",
    "wcbadl_rx64_residual": "deep_interp_rx64_best_residual",
    "wcbadl_rx64_cascade": "deep_interp_rx64_cascade96",
    "wcbadl_rx96a_newfreeze_env": "deep_interp_rx96a_newfreeze_env",
    "wcbadl_rx96a_best_beam_ft": "deep_interp_rx96a_best_beam_ft",
    "wcbadl_rx96a_3ch_distill_haar3": "deep_interp_rx96a_3ch_distill_haar3",
    "rx96a_3ch_branched": "deep_interp_rx96a_3ch_branched",
    "wcbadl_rx128_256_prodenv": "deep_interp_rx128_256_3ch_prodenv",
    "wcbadl_rx128_256_distill": "deep_interp_rx128_256_3ch_wcbadl_distill",
    "wcbadl_rx128_256_distill_w24": "deep_interp_rx128_256_3ch_wcbadl_distill_w24",
}


def main() -> None:
    for name, run in RUNS.items():
        src = REPO / "runs" / run
        best, cfg_path = src / "best.pt", src / "config.yaml"
        if not best.is_file() or not cfg_path.is_file():
            print(f"skip {name}: missing best.pt or config.yaml in {src}")
            continue
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        net, geom = cfg["net"], cfg["geometry"]
        arch = str(net.get("arch", ""))
        if arch == "wcbadl":
            model_name = "wcbadl"
        elif arch == "branched":
            model_name = "chanrec_branched"
        else:
            raise ValueError(f"{run}: arch={arch!r}, expected wcbadl or branched")
        out = CKPT_DIR / name
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps({
            "task_id": cfg["data"]["task"],
            "source_run": run,
            "model": {
                "name": model_name,
                "n_angles": int(net.get("n_angles", 1)),
                "width": int(net["width"]),
                "feed_mask": bool(net["feed_mask"]),
                "dc_mode": net["dc_mode"],
                "pad_mode": net["pad_mode"],
                "prod_init": bool(net["prod_init"]),
                "align_moveout": bool(net["align_moveout"]),
                "wavelet_levels": int(net.get("wavelet_levels", 2)),
                "cascade": bool((cfg.get("loss") or {}).get("cascade_ckpt")),
            },
            "geometry": {k: geom[k] for k in ("num_channels", "pitch", "c", "fs", "f0", "t0")},
        }, indent=2) + "\n", encoding="utf-8")
        shutil.copy2(best, out / "best.pt")
        print(f"installed {name}  task={cfg['data']['task']}  n_angles={net.get('n_angles', 1)}")


if __name__ == "__main__":
    main()
