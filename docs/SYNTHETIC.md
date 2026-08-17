# Synthetic simulator track

The Immersion UT freeze is the primary path ([`DAY1.md`](DAY1.md)). This note covers the
in-package plane-wave scatterer simulator used for geometry / STE ablations when real data
is not the question.

## Why a simulator at all

Whether recovery is reachable is fixed by array geometry, not by the network. A wavefield
spanning ±90° occupies ≈ `2·pitch/λ` of the aperture's spatial-frequency bins; sub-sampling
to `active/total` keeps only that fraction of modes. Recovery needs

```
pitch/λ  <  active / (2 · total)          0.375 for 96/128,  0.25 for 64/128
```

and separately `pitch/λ ≤ 0.5`. At 0.3 mm pitch and 5 MHz both fail. That is why the
synthetic configs use **1.5 MHz (96)** and **1.0 MHz (64)** — not because those are probe
truth, but so the claim is well-posed.

```bash
python scripts/feasibility.py --config configs/synthetic/ch96.yaml --sweep-f0 1.0 1.5 2.0 2.5 5.0
```

`scripts/train.py` aborts when the gate fails unless `runtime.allow_infeasible=true`.

## Quick start

```bash
python scripts/train.py --config configs/synthetic/debug.yaml       # ~1 min CPU smoke
python scripts/train.py --config configs/synthetic/ch96.yaml

# Faster iteration — precompute once (~5.5× faster steps):
python scripts/make_dataset.py --config configs/synthetic/ch96.yaml --out data/ch96 --train 2048
python scripts/train.py --config configs/synthetic/ch96.yaml \
    --set data.source=cached data.cache_dir=data/ch96 runtime.precision=bf16

python scripts/evaluate.py --checkpoint runs/ch96/best.pt --frames 32 --save-images out/
```

Configs live under [`configs/synthetic/`](../configs/synthetic/) (`base.yaml`, `ch96.yaml`,
`ch64.yaml`, `debug.yaml`). Shared defaults are in `base.yaml`; deep-interp configs inherit
via `_base_: synthetic/base.yaml`.

## Reading synthetic scores

On coherent synthetic fields, **linear interpolation is a strong baseline**. Beating it on
`rf_nmse_missing` and phase is the result. Do **not** quote these tables as Immersion UT
results — real IQ has lag-1 complex correlation ~0.05–0.12 and lininterp often loses to zero.

## Reference numbers (synthetic only)

One A10G, 6000 steps, `width=48`, 512 cached frames, batch 4, bf16, 32 val frames.

**96/128** (`ch96.yaml`, f0=1.5 MHz): learned layout `rf_nmse_missing≈0.0007`, phase≈0.022 rad
(vs lininterp ≈0.30 / 0.71). **64/128** (`ch64.yaml`, f0=1.0 MHz): same order. Neither run
had fully converged at 6k steps.

## Own RF files

```bash
python scripts/train.py --config configs/synthetic/ch96.yaml \
    --set data.source=rf_files 'data.rf_glob=data/frames/*.npy'
```

Each file is one `[T, N]` RF frame (`.npy` / `.pt`). Set `geometry` to the real probe and
run the feasibility gate on those frames before a long train.

## Design notes (shared with the real-data path)

- Grouped top-k STE (`mask.mode=block|afe`), not global top-k — matches 4×32 AFE hardware.
- Data consistency is `sparse + (1-m)·out` so the mask gradient scores disabled channels.
- Mask LR anneals to 0 by `mask_freeze_frac`; watch `hamming` fall to 0.
- Every loss term is normalised to O(1); floors go inside `sqrt`, not after.
- Historical single-file prototypes live in [`attic/`](../attic/).
