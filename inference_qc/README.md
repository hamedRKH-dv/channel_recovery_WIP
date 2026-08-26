# Inference QC Notebooks

Self-contained package for teammates. **No DI repo or Deconvolution imports** — zip this folder and send.

## Requirements

| Notebook | Python env | Why |
|---|---|---|
| `inference_densify_128to256.ipynb` | **ilipy-interp** | 256-ch `set_interpolated_channel_data` API |
| `inference_recovery_64_96_to_128.ipynb` | **ilipy-research** | standard 128-ch override path |

Also needs: `torch`, `numpy`, `matplotlib`, `ilipy`, `ilipyutils`, `numba` (optional, speeds channel interp).

## Quick start

**Same IQ path for Derrel's and W-CBADL** (no ili). Dump 128-ch IQ to npz and:

```bash
python infer_iq.py --list
python infer_iq.py --suite 64 --input clip.npz --out-dir ./out
python infer_iq.py --suite 96 --input clip.npz --out-dir ./out
python infer_iq.py --suite 256 --input clip.npz --out-dir ./out
```

`--layout ct` is QC/DI `[F,6,C,T]`. `--layout tc` is chanrec train `[F,6,T,C]`.
Angle dumps also work: `ZeroAngle` / `NegAngle` / `PosAngle` complex `[F,C,T]`.

Notebooks (ili + beamform):

1. Open the notebook for your task.
2. Edit **only the config cell**: `MODEL_NAME`, `INSPECTION_ID`, `TRACK_ID`, `PIPE_DISTANCE_M`, `ENVIRONMENT`.
3. Run all cells.
4. Images + metrics CSV appear under `outputs/<inspection>_track<id>_<distance>m_<model>/`.

## Add a model

Copy a folder into `checkpoints/`:

```
checkpoints/my_model/
  best.pt
  config.json
```

The folder name becomes `MODEL_NAME`. Task type (densify vs recovery) is inferred from `config.json` → `task_id`.

Densify models also need `checkpoints/tx_timing.npz` (included).

## Models

| `MODEL_NAME` | Task | Angles | Notes |
|---|---|---|---|
| `wcbadl_rx96a_newfreeze_env` | recovery 96→128 | 1, run 3× | **top 96** 1-look |
| `wcbadl_rx96a_best_beam_ft` | recovery 96→128 | 1, run 3× | **top 96** 1-look ft |
| `branched_96` | recovery 96→128 | 3 fused | **top 96**  teacher |
| `wcbadl_rx96a_3ch_distill_haar3` | recovery 96→128 | 3 fused | Haar-3 distill of `branched_96` |
| `rx96a_3ch_branched` | recovery 96→128 | 3 fused | chanrec branched student; not `branched_96` |
| `wcbadl_rx64_cascade` | recovery 64→128 | 1, run 3× | **top 64** 64→96→128 compose |
| `wcbadl_rx64_residual` | recovery 64→128 | 1, run 3× | **top 64** `prod_init` |
| `wcbadl_rx64_best` | recovery 64→128 | 1, run 3× | **top 64** 1-look |
| `wcbadl_rx128_256_prodenv` | densify | 3 fused | **top 256** prod-env student |
| `wcbadl_rx128_256_distill` | densify | 3 fused | **top 256** v17a env distill |
| `wcbadl_rx128_256_distill_w24` | densify | 3 fused | width-24 v17a env distill |
| `v17a` | densify | 3 fused | **top 256**  teacher |

**Comparing single- vs three-angle fairly.** A three-angle model inpaints Zero/Neg/Pos in one
pass, so gaps can borrow from the other looks. The `1, run 3×` models see one angle at a time.
FF (ZeroAngle) is close to a fair comparison; LL and TT mix three independently recovered
volumes and will flatter the fused models. Same task, not the same inputs.

Rebuild the W-CBADL checkpoints from the training repo with
`python inference_qc/install_wcbadl_ckpts.py` (not needed by teammates — the folders ship
with the zip).

## Variants compared

**Densify (128→256):** `original` (prod ilipy interp), `prod_densify` (utils linear+shift), `pred:<model>`

**Recovery (64/96→128):** `original`, `gt`, `sparse`, `prod_interp`, `pred:<model>`

Beamforming modes: FF (zero angle shown), LL, TT (neg/pos), TT-T (neg/pos).

QC is on the frame closest to `PIPE_DISTANCE_M` (center of the 6-frame window).

## Circle fit debug

If the inner wall on `original` FF looks wrong, uncomment the last notebook section and tune:

```python
qc.refit_circles({"threshold": 0.3, "ransac_threshold_mm": 0.3}, fixed_radius_mm=193.675)
qc.plot()
```

Or use `qc.explore_circle_fit()` if the research `beamformer` plot package is installed.

## Folder layout

```
inference_qc/
  qc_utils.py          # InferenceQC class
  bf_core.py           # run loading + beamforming
  models.py            # vendored architectures + checkpoint listing/loading
  wcbadl.py            # vendored W-CBADL backbone (Haar U-Net + CBAM)
  channel_interp.py    # production linear+shift fill
  sampling.py          # keep-mask rules
  checkpoints/         # models compared in the inference_* notebooks
  outputs/             # created at runtime
  inference_densify_128to256.ipynb
  inference_recovery_64_96_to_128.ipynb
  README.md
```
