"""Generate the two inference QC notebooks."""

from __future__ import annotations

import json
from pathlib import Path

PKG = Path(__file__).resolve().parent


def _cell(kind: str, source: str):
    return {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True), "outputs": []}


def _nb(cells):
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "cells": cells,
    }


def densify_nb():
    return _nb(
        [
            _cell(
                "markdown",
                """# Densify inference QC (128 → 256)

Compare **production original**, **prod_densify**, and one model prediction at a run pipe distance.

**Kernel:** `ilipy-interp` (needs custom 256-ch injection API).

Edit the config cell only, then run all cells.""",
            ),
            _cell(
                "code",
                """import sys
from pathlib import Path

PKG = Path.cwd()
if not (PKG / "qc_utils.py").is_file():
    PKG = Path(r"inference_qc")  # if launched from repo root
sys.path.insert(0, str(PKG.resolve()))

from qc_utils import InferenceQC, list_models

# --- user config ---
MODEL_NAME = "v13"
INSPECTION_ID = "0ABP0TFUSH1"
TRACK_ID = 10
PIPE_DISTANCE_M = 141402.526
ENVIRONMENT = "prod"
NUM_FRAMES = 6
MODES = ["FF", "LL", "TT", "TT_T"]
SAVE_IMAGES = True

print("available densify models:", list_models("densify"))""",
            ),
            _cell(
                "code",
                """qc = InferenceQC(
    task="densify",
    model_name=MODEL_NAME,
    inspection_id=INSPECTION_ID,
    track_id=TRACK_ID,
    pipe_distance_m=PIPE_DISTANCE_M,
    environment=ENVIRONMENT,
    num_frames=NUM_FRAMES,
    modes=MODES,
    package_dir=PKG,
)
qc.load()""",
            ),
            _cell("code", "qc.infer()"),
            _cell("code", "qc.beamform()"),
            _cell("code", "qc.plot(save=SAVE_IMAGES, show=True)"),
            _cell("markdown", "## Image evaluation metrics"),
            _cell("code", "qc.metrics(save=SAVE_IMAGES)"),
            _cell(
                "markdown",
                """## Circle fit debug (commented)

Uncomment if the inner wall on **original FF** looks wrong.""",
            ),
            _cell(
                "code",
                """# qc.plot_circle_fit()
# qc.explore_circle_fit()  # needs research beamformer plot package
# qc.refit_circles({"threshold": 0.3, "ransac_threshold_mm": 0.3}, fixed_radius_mm=193.675)
# qc.plot(save=SAVE_IMAGES)""",
            ),
        ]
    )


def recovery_nb():
    return _nb(
        [
            _cell(
                "markdown",
                """# Recovery inference QC (64/96 → 128)

Compare **ground truth**, **sparse**, **prod_interp**, and one model at a run pipe distance.

**Kernel:** `ilipy-research`.

Edit the config cell only, then run all cells.""",
            ),
            _cell(
                "code",
                """import sys
from pathlib import Path

PKG = Path.cwd()
if not (PKG / "qc_utils.py").is_file():
    PKG = Path(r"inference_qc")
sys.path.insert(0, str(PKG.resolve()))

from qc_utils import InferenceQC, list_models

# --- user config ---
MODEL_NAME = "branched_64"
INSPECTION_ID = "0ABP0TFUSH1"
TRACK_ID = 10
PIPE_DISTANCE_M = 141402.526
ENVIRONMENT = "prod"
NUM_FRAMES = 6
MODES = ["FF", "LL", "TT", "TT_T"]
SAVE_IMAGES = True

print("available recovery models:", list_models("recovery"))""",
            ),
            _cell(
                "code",
                """qc = InferenceQC(
    task="recovery",
    model_name=MODEL_NAME,
    inspection_id=INSPECTION_ID,
    track_id=TRACK_ID,
    pipe_distance_m=PIPE_DISTANCE_M,
    environment=ENVIRONMENT,
    num_frames=NUM_FRAMES,
    modes=MODES,
    package_dir=PKG,
)
qc.load()""",
            ),
            _cell("code", "qc.infer()"),
            _cell("code", "qc.beamform()"),
            _cell("code", "qc.plot(save=SAVE_IMAGES, show=True)"),
            _cell("markdown", "## Image evaluation metrics"),
            _cell("code", "qc.metrics(save=SAVE_IMAGES)"),
            _cell(
                "markdown",
                """## Circle fit debug (commented)

Uncomment if the inner wall on **original FF** looks wrong.""",
            ),
            _cell(
                "code",
                """# qc.plot_circle_fit()
# qc.explore_circle_fit()
# qc.refit_circles({"threshold": 0.3, "ransac_threshold_mm": 0.3}, fixed_radius_mm=193.675)
# qc.plot(save=SAVE_IMAGES)""",
            ),
        ]
    )


def main() -> None:
    for name, builder in (
        ("inference_densify_128to256.ipynb", densify_nb),
        ("inference_recovery_64_96_to_128.ipynb", recovery_nb),
    ):
        path = PKG / name
        path.write_text(json.dumps(builder(), indent=1), encoding="utf-8")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
