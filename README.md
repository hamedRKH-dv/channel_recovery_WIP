# chanrec — recover missing receive channels under an AFE budget

Can a 128-element Immersion UT array digitised with only **96 (or 64)** simultaneous channels
be reconstructed to full-array fidelity? This package trains a network that inpaints the gaps
(and optionally learns which channels to keep), then scores it against classical fills.

**Start here:** [`docs/DAY1.md`](docs/DAY1.md) → diagnose → smoke → fixed `rx96a`.
Experiments: [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).
Synthetic simulator track: [`docs/SYNTHETIC.md`](docs/SYNTHETIC.md).

---

## Three commands

```bash
cd RnD/channel_recovery
pip install -r requirements.txt

python scripts/diagnose_data.py --release data/deep-interpolation/v0.1
python scripts/train.py --config configs/deep_interp_rx96a.yaml
python scripts/evaluate.py --checkpoint runs/deep_interp_rx96a/best.pt --split test --frames 64
```

Smoke first if you like: `python scripts/train.py --config configs/deep_interp_debug.yaml --no-baselines`

---

## Layout

```
chanrec/          library (model, mask, losses, metrics, data, diffusion, …)
scripts/          diagnose_data · train · evaluate · train_diffusion · feasibility · viz
configs/          real-data YAMLs (deep_interp_*) + synthetic/ for the simulator track
docs/             DAY1 · EXPERIMENTS · SYNTHETIC
tests/            regression checks
attic/            old single-file prototypes (not on the training path)
data/  runs/      artifacts (gitignored)
```

Tensors are `[B, 2, T, N]` throughout: I/Q, fast time, receive channel.

---

## Configs you will actually use

| Config | What it does |
|---|---|
| `deep_interp_debug.yaml` | 40-step smoke |
| `deep_interp_rx96a.yaml` | Control — fixed published rx96a, dilated net |
| `deep_interp_rx96a_align.yaml` | + moveout phase alignment |
| `deep_interp_rx96a_randmask.yaml` | + random AFE-legal masks at train time |
| `deep_interp_rx96a_align_randmask.yaml` | both |
| `deep_interp_rx96a_randmask_wcbadl.yaml` | randmask + W-CBADL backbone |
| `deep_interp_rx96a_fp32.yaml` | control in fp32 (bf16 A/B) |
| `deep_interp_rx96a_diffusion.yaml` | E4 DDPM inpainting |
| `deep_interp_learn96.yaml` | STE learns the 96-channel layout |
| `deep_interp_learn96_long.yaml` | STE with longer schedule |
| `deep_interp_rx64.yaml` | fixed 64→128 |

Override anything: `--set section.key=value` (YAML-parsed). Unknown keys are rejected.

---

## How to read scores

Headline on this freeze: **`rf_nmse_missing`** and **`phase_rmse_missing_rad`**.
Beat **`nearest_neighbor`**, not `linear_interp` (I/Q lininterp is often worse than zero here).
B-mode SSIM is secondary until probe `pitch/fs/f0` are confirmed in the freeze.

`best.pt` / `last.pt` / `step*.pt` land in `runtime.out_dir` with `log.csv`, `config.yaml`,
`layout.txt`, `baselines.txt`. Resume with `--resume`; weight-only transfer with `--init-from`.

---

## Data

```text
data/deep-interpolation/v0.1/     # ~4 GB Zarr + manifests (gitignored)
```

Re-sync: `aws2 s3 sync s3://dv-ml-data/deep-interpolation/releases/v0.1/ data/deep-interpolation/v0.1/`

Freeze primer: [`data/deep-interpolation/README.md`](data/deep-interpolation/README.md).

---

## Troubleshooting

| Symptom | Cause |
|---|---|
| Loss plateaus near `iq_missing ≈ 0.9` | Ill-posed geometry — run `scripts/feasibility.py`; do not tune. |
| Only beats `linear_interp` | Not a win on Immersion UT — beat `nearest_neighbor`. |
| Config value is a string | Unsigned YAML exponent (`1.5e6`). Write `1.5e+6`. |
| `import wandb` has no `.init` | A local `wandb/` folder is shadowing the package — delete it. |
