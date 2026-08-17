# Experiment matrix — Immersion UT channel recovery

Run [`docs/DAY1.md`](DAY1.md) first. Score every run the same way: **`rf_nmse_missing` and
`phase_rmse_missing_rad` on the pinned `rx96a` layout, against `nearest_neighbor`**. Beating
`linear_interp` on this freeze proves nothing. Prefer `--split test` for final numbers.

## Implemented

| Run | Config | Train command |
|---|---|---|
| Control | `deep_interp_rx96a.yaml` | `scripts/train.py` |
| E1 alignment | `deep_interp_rx96a_align.yaml` | same |
| E2 random masks | `deep_interp_rx96a_randmask.yaml` | same |
| E1+E2 | `deep_interp_rx96a_align_randmask.yaml` | same |
| E3 W-CBADL | `deep_interp_rx96a_randmask_wcbadl.yaml` | same |
| E4 diffusion | `deep_interp_rx96a_diffusion.yaml` | **`scripts/train_diffusion.py`** |
| fp32 A/B | `deep_interp_rx96a_fp32.yaml` | `scripts/train.py` |
| STE long | `deep_interp_learn96_long.yaml` | `scripts/train.py` |
| 64 randmask (P0) | `deep_interp_rx64_randmask.yaml` | `scripts/train.py` |
| D1 128→256 SSDU | `deep_interp_rx128_256.yaml` | `scripts/train.py` |
| D2 + neighbor DTW | `deep_interp_rx128_256_dtw.yaml` | `scripts/train.py` |
| D3 + cycle | `deep_interp_rx128_256_cycle.yaml` | `scripts/train.py` |

```bash
# Feedforward matrix
for c in rx96a rx96a_align rx96a_randmask rx96a_align_randmask rx96a_randmask_wcbadl; do
  python scripts/train.py --config configs/deep_interp_$c.yaml \
    --set runtime.wandb=true runtime.wandb_project=chanrec
done

# Score held-out test inspections (never used for val)
python scripts/evaluate.py --checkpoint runs/deep_interp_rx96a/best.pt --split test --frames 64

# Precision A/B (compare to bf16 control)
python scripts/train.py --config configs/deep_interp_rx96a_fp32.yaml \
  --set runtime.wandb=true runtime.wandb_project=chanrec

# STE with a schedule long enough to settle
python scripts/train.py --config configs/deep_interp_learn96_long.yaml \
  --set runtime.wandb=true runtime.wandb_project=chanrec

# E4 diffusion (separate trainer; smoke first)
python scripts/train_diffusion.py --config configs/deep_interp_rx96a_diffusion_debug.yaml
python scripts/train_diffusion.py --config configs/deep_interp_rx96a_diffusion.yaml \
  --set runtime.wandb=true runtime.wandb_project=chanrec
```

### E1 — moveout phase alignment — NEGATIVE RESULT, do not extend

Rotate every `(time, channel)` sample by `exp(+i·2π·f0·τ)` before the network and undo it
after ([`chanrec/align.py`](../chanrec/align.py)). Precedent: NoGL-Net (IUS 2025).

**Outcome:** 0.247 vs the control's 0.224 — slightly worse. The original justification
("coherence 0.24 → 0.32") does not survive decomposing the phase, measured on 16 real val
frames:

| rotation applied | coherence | lininterp NMSE |
|---|---|---|
| raw | 0.2371 | 1.8047 |
| full moveout (as shipped) | 0.3097 | 1.2234 |
| depth-independent \|x\| ramp only | 0.3467 | 1.2188 |
| depth-dependent curvature only | 0.2370 | 1.8164 |

All of the gain is the **static per-channel phase**, which is a fixed linear per-channel map
the first conv layer absorbs for free — so it adds no information, and the leftover
depth-dependent term is a nuisance the network must undo. The curvature alone is inert.

**Root cause:** the freeze has 19.1 mm aperture half-width against 3.91 mm max depth
(`z/x ≈ 0.2` at the edge), so the hyperbola is nowhere near the moveout regime — the static
ramp spans 18.6 cycles, the curvature 3.4. `pitch/fs/f0/c` are also assumed, not in the freeze.

Locked in by `test_alignment_coherence_gain_is_only_a_static_per_channel_phase`. A coherence
gain alone is **not** evidence for a moveout variant: the metric is not invariant to a static
ramp. Revisit only if the probe team confirms a geometry where depth is comparable to aperture.

### E2 — random-mask training

Fresh AFE-legal 96/128 layout every training step; val/baselines stay on pinned `rx96a`.
`hamming ≈ 48` in logs is intentional. Precedent: Wang et al. (SPIE 2025) random-skip training.

### E3 — W-CBADL backbone

Haar DWT/IWT U-Net + CBAM ([Wang et al. 2022](https://doi.org/10.1016/j.aiig.2022.12.001)).
Control: `deep_interp_rx96a_randmask.yaml` (`net.arch=dilated`).

### E4 — diffusion inpainting

DDPM on full frames; RePaint-style clamp of measured channels at every reverse step
([`chanrec/diffusion.py`](../chanrec/diffusion.py)). Eval is ~`sample_steps` forwards per
frame — slower than the regression nets. Use when the feedforward path has plateaued and the
remaining error looks like mode ambiguity (speckle) rather than optimisation failure.

### Precision A/B + STE long

- `deep_interp_rx96a_fp32.yaml` — same as control except `runtime.precision=fp32`. Answers
  whether bf16 hurts complex I/Q.
- `deep_interp_learn96_long.yaml` — 60k steps, longer mask warmup, later freeze. The 30k STE
  run froze the layout while loss was still falling.

### 128→256 densify (no odd-slot labels)

Scatter stored 128 onto even slots of a 256 grid. Score hidden-even NMSE in training;
score beamformed images vs attic `densify_256` (zero TX delays, `dt_us=0.25`, ZeroAngle)
with `scripts/eval_densify256.py`. Sequential launcher waits for GPU (queued in `screen -r densify`,
log `runs/densify_matrix.log`):

```bash
bash scripts/run_densify_matrix.sh
```

Prod linear baseline (ZeroAngle val, already dumped): `runs/densify256_prod_baseline/val_zeroangle_8.pt`.

```bash
bash scripts/run_densify_matrix.sh
```

D0 transfer eval (after the 64 randmask run):

```bash
python scripts/eval_densify256.py \
  --checkpoint runs/deep_interp_rx64_randmask/best.pt \
  --config configs/deep_interp_rx128_256.yaml \
  --save-images runs/densify256_eval/d0
```

## Next ideas (methods / architectures / losses)

See [`docs/NEXT.md`](NEXT.md).
