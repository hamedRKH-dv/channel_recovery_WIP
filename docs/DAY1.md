# Day 1 — Immersion UT channel recovery

Do this **before** a long GPU run. The synthetic simulator and this freeze are different
problems: on real IQ, lag-1 *complex* correlation is ~0.05–0.12 and I/Q linear interpolation
is often **worse than zero-fill**. Your network must beat **nearest_neighbor**, not
`linear_interp`.

## Prerequisites

```bash
cd RnD/channel_recovery
pip install -r requirements.txt   # includes zarr<3, numcodecs
# data already at data/deep-interpolation/v0.1/  (~4 GB)
```

## 1. Diagnose (no training)

```bash
python scripts/diagnose_data.py --release data/deep-interpolation/v0.1 --task rx96a_to_128
```

Read the scorecard. Expect:

- val = **1 inspection** (fragile for tuning)
- `linear_interp` rf_nmse_missing **≥** zero-fill
- occupancy @99% energy ≈ ILL-POSED; @50% often fine

Do **not** start STE (`deep_interp_learn96`) yet.

## 2. Smoke plumbing (~minutes)

```bash
python scripts/train.py --config configs/deep_interp_debug.yaml --no-baselines
```

Check the log: mask pinned to `XXX.` (rx96a), Hamming stays 0, loss is finite.

## 3. First real run (fixed rx96a)

```bash
python scripts/train.py --config configs/deep_interp_rx96a.yaml
```

Defaults: batch 8 × accum 2, 30k steps, `w_beam=0.25`, bf16.
Headline metrics in val logs: **`rf_nmse_missing`**, **`phase_rmse_missing_rad`**,
**`chan_corr_missing`**. Treat B-mode SSIM as secondary until probe `fs/f0/pitch` are confirmed.

## 4. Evaluate

```bash
python scripts/evaluate.py --checkpoint runs/deep_interp_rx96a/best.pt --frames 32
```

Table order: `no_recovery` → `nearest_neighbor` → `linear_interp` → layout ablations →
`learned_mask`.

## 5. Stop criteria

**Pass:** `learned_mask` beats **`nearest_neighbor`** on `rf_nmse_missing` **and** phase
(with comparable `phase_valid_frac`).

**Not a pass:** only beating `linear_interp` on this freeze (that baseline is often broken).

## 6. Only if (5) holds

```bash
python scripts/train.py --config configs/deep_interp_learn96.yaml   # STE layout
```

Then confirm SPACE-CODEC geometry with the probe team and revisit `w_beam` / DAS.

## Ignore for now

- Quoting synthetic `ch96`/`ch64` reference tables as Immersion UT results
- Using B-mode SSIM as the headline on T=204 (~3.9 mm at assumed 40 MHz)
- Tuning STE before fixed-mask beats nearest_neighbor

## Next: variants worth running

Once the control run above has a number, [`docs/EXPERIMENTS.md`](EXPERIMENTS.md) has the
full matrix (align, randmask, W-CBADL, diffusion, fp32 A/B, STE-long). Ordered follow-ups
for methods / architectures / losses: [`docs/NEXT.md`](NEXT.md).

## Related

- Freeze card: [`data/deep-interpolation/v0.1/README.md`](../data/deep-interpolation/v0.1/README.md)
- Zarr primer: [`data/deep-interpolation/README.md`](../data/deep-interpolation/README.md)
- Package README: [`README.md`](../README.md)
- Synthetic track: [`docs/SYNTHETIC.md`](SYNTHETIC.md)
