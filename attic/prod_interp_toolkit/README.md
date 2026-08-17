# Production Channel Interpolation — standalone toolkit

Fills sparse RX channel data (64/96 → 128, or 128 → 256) using the **exact same
algorithm as the production beamformer** (`PreProcessParams::m_enableInterpolation`
/ `kernel_interpolate`): linear interpolation with a TX-delay time shift, no
carrier-phase rotation. This is a self-contained copy of
`scripts/run_prod_interp_zarr.py` from the `Deep Interpolation Based Channel
Recovery` repo — everything it needs (`lib/`, `configs/`,
`utils_channel_interp.py`) is bundled here, so you don't need the rest of the
repo, the training code, or any personal Dropbox path.

## What it does

- **`fill_128`** — 64-of-128 or 96-of-128 recorded RX → full 128-channel grid.
  Use this on the sparse-sampled datasets we generated for the deep-interpolation
  project (tasks `rx64_to_128`, `rx96a_to_128`, `rx96b_to_128`).
- **`densify_256`** — measured 128 RX (even element slots) → full 256-element
  grid (odd slots filled).

Both write a new `.zarr` store next to your input; the original is untouched,
and kept/recorded channels are copied through exactly (the script asserts this
and warns if it isn't the case).

## Setup

```powershell
python -m pip install -r requirements.txt
```

Requires Python 3.10+. `numba` is optional (falls back to a slower pure-NumPy
kernel automatically if it isn't installed).

## Quick start: fill_128 on a dataset zarr store

You need per-channel **TX delays** (µs) and the **IQ sample period** (`dt_us`)
that were used to record the data. Two ways to get them:

### Option A — offline delays (recommended; no ilipy install needed)

If someone has already exported the delays for you (e.g. a `tx_delays_128us.npy`
+ `dt-us` value — ask in the team channel or see "Producing the offline delay
file" below), just point at them:

```powershell
python scripts/run_prod_interp_zarr.py fill_128 `
  --zarr "path\to\dataset\<...>\ZeroAngle.zarr" `
  --task rx64_to_128 `
  --tx-delays-us "path\to\tx_delays_128us.npy" `
  --dt-us 0.25 `
  --out-zarr "out\ZeroAngle_prod_interp.zarr"
```

`--task` must match how the store was sampled: `rx64_to_128` (every other
channel), `rx96a_to_128`, or `rx96b_to_128`.

### Option B — live session (requires `ilipy` / `ilipyutils` installed)

If the zarr store still has `inspection_id` / `clip_id` attrs (our exports do)
and you have access to an ilipy environment:

```powershell
python scripts/run_prod_interp_zarr.py fill_128 `
  --zarr "path\to\dataset\<...>\ZeroAngle.zarr" `
  --task rx64_to_128 `
  --env <env> `
  --out-zarr "out\ZeroAngle_prod_interp.zarr" `
  --save-tx-delays "out\tx_delays_128us.npy"
```

`--save-tx-delays` dumps the delays it loaded (plus a `.json` with `dt_us`) so
you — or a teammate without ilipy — can rerun fully offline afterward (Option A).

## Densify 128 → 256

Same idea, other subcommand:

```powershell
python scripts/run_prod_interp_zarr.py densify_256 `
  --zarr "path\to\ZeroAngle.zarr" `
  --env <env> `
  --out-zarr "out\ZeroAngle_dense256.zarr" `
  --save-tx-delays "out\tx_delays_256us.npy"
```

## Batch: run over every clip/profile in a dataset folder

The tool processes one `.zarr` store at a time. To apply it to every store
under a dataset root, loop over them (PowerShell example, reusing one saved
offline delay file for all stores of the same profile):

```powershell
Get-ChildItem -Path "path\to\dataset" -Recurse -Filter "ZeroAngle.zarr" -Directory |
  ForEach-Object {
    $out = Join-Path $_.Parent.FullName "ZeroAngle_prod_interp.zarr"
    python scripts/run_prod_interp_zarr.py fill_128 `
      --zarr $_.FullName `
      --task rx64_to_128 `
      --tx-delays-us "out\tx_delays_128us.npy" `
      --dt-us 0.25 `
      --out-zarr $out
  }
```

## Other useful flags

- `--reverse` — flips `reverse_interpolation_direction` (production default is
  `False`). Only change this if QC shows the fill is misaligned.
- `--frame-start` / `--frame-count` — process a subset of frames (useful for a
  quick spot-check before running on a whole store).

## Loading the result in Python

```python
import zarr

root = zarr.open_group("out/ZeroAngle_prod_interp.zarr", mode="r")
iq = root["iq"][:]              # complex64 (n_frames, C, T)
attrs = dict(root.attrs)        # includes prod_interp_mode / task / dt_us etc.
```

## Layout of this toolkit

```
prod_interp_toolkit/
  README.md
  requirements.txt
  utils_channel_interp.py     # production interpolation math (linear + TX-delay shift)
  scripts/
    run_prod_interp_zarr.py   # the CLI you run
    lib/                      # zarr I/O + sampling-pattern helpers
    configs/
      sampling_patterns.yaml  # rx64_to_128 / rx96a_to_128 / rx96b_to_128 masks
      release.yaml            # expected (channels, samples) shape for 128-ch writes
```

## Questions / issues

This is a snapshot from the `Deep Interpolation Based Channel Recovery` repo
(`scripts/run_prod_interp_zarr.py`, `training/src/bf_qc.py`
`production_interp_vols` / `production_densify_vols`). Ping the deep-interp
project owner if the fill looks off on your data — the most common gotcha is
passing a mismatched `--task` for how the store was sampled.
