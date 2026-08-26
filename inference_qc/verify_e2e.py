"""End-to-end verification (requires ilipy + run access)."""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))

from qc_utils import InferenceQC


def run_recovery() -> None:
    qc = InferenceQC(
        task="recovery",
        model_name="wcbadl_rx64_best",
        inspection_id="0ABP0TFUSH1",
        track_id=10,
        pipe_distance_m=141402.526,
        environment="prod",
        num_frames=6,
        package_dir=PKG,
    )
    qc.load()
    qc.infer()
    qc.beamform()
    qc.plot(save=True, show=False)
    qc.metrics(save=True)
    print("recovery E2E OK")


def run_densify() -> None:
    qc = InferenceQC(
        task="densify",
        model_name="v17a",
        inspection_id="0ABP0TFUSH1",
        track_id=10,
        pipe_distance_m=141402.526,
        environment="prod",
        num_frames=6,
        package_dir=PKG,
    )
    qc.load()
    qc.infer()
    qc.beamform()
    qc.plot(save=True, show=False)
    qc.metrics(save=True)
    print("densify E2E OK")


def portability_check() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="inference_qc_port_"))
    dst = tmp / "inference_qc"
    shutil.copytree(PKG, dst, ignore=shutil.ignore_patterns("outputs", "__pycache__", "*.pyc"))
    sys.path.insert(0, str(dst))
    import importlib

    importlib.invalidate_caches()
    from qc_utils import list_models  # noqa: WPS433

    found = set(list_models("recovery"))
    assert {"branched_96", "wcbadl_rx96a_newfreeze_env", "wcbadl_rx64_best"} <= found, found
    print(f"portability OK at {dst}")


if __name__ == "__main__":
    portability_check()
    if "--recovery-only" in sys.argv:
        run_recovery()
    elif "--densify-only" in sys.argv:
        run_densify()
    else:
        run_recovery()
        try:
            run_densify()
        except Exception as exc:
            print("densify E2E skipped/failed (needs ilipy-interp):", exc)
