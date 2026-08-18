# chanrec — recover missing receive channels under an AFE budget

Can a 128-element Immersion UT array digitised with only **96 (or 64)** simultaneous channels
be reconstructed to full-array fidelity? This package trains a network that inpaints the gaps
(and optionally learns which channels to keep), then scores it against classical fills.

**Start here:** [`docs/DAY1.md`](docs/DAY1.md) → diagnose → smoke → fixed `rx96a`.
Experiments: [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).
Synthetic simulator track: [`docs/SYNTHETIC.md`](docs/SYNTHETIC.md).

---

## Setup on a new machine

### 1. Install Python dependencies

```bash
cd RnD/channel_recovery
pip install -r requirements.txt
```

Requires Python 3.9+. The only mandatory packages are `torch>=2.1` and `PyYAML`; everything else is optional (see `requirements.txt` comments). For the real-data path also install the Zarr readers:

```bash
pip install "zarr>=2.16,<3" numcodecs
```

### 2. Authenticate with AWS (DarkVision SSO)

The training data lives in S3 and requires DarkVision AWS SSO. Run this once per session:

```bash
# interactive browser auth:
aws2 sso login --profile default --no-browser
# or if ili-auth is in your shell:
ili-auth
```

AWS profile `default` is configured for account `817803527794`, region `us-west-2`.

### 3. Download the training data

```bash
mkdir -p data/deep-interpolation
aws2 s3 sync s3://dv-ml-data/deep-interpolation/releases/v0.1/ \
    data/deep-interpolation/v0.1/ --no-progress
```

After the sync completes (~5.4 GB, ~183 Zarr stores):

```bash
python scripts/diagnose_data.py --release data/deep-interpolation/v0.1
```

Expect `45850` deduped frames and a `ZeroAngle / NegAngle / PosAngle` split of 17 k + each.
An updated `*_3ch_dedup.csv` manifest (Aug 17 2026) adds **22 141** aligned Zero+Neg+Pos triples
for future multi-angle work; the existing train configs only use the per-profile stores.

### 4. Smoke test

```bash
python scripts/train.py --config configs/deep_interp_debug.yaml --no-baselines
```

If this finishes without error, the environment is ready.

---

## Quick start (after setup)

```bash
python scripts/train.py --config configs/deep_interp_rx96a.yaml
python scripts/evaluate.py --checkpoint runs/deep_interp_rx96a/best.pt --split test --frames 64
```

---

## Layout

```
chanrec/          library (model, mask, losses, metrics, data, diffusion, …)
scripts/          diagnose_data · train · evaluate · train_diffusion · feasibility · viz
configs/          real-data YAMLs (deep_interp_*) + synthetic/ for the simulator track
docs/             DAY1 · EXPERIMENTS · NEXT · SYNTHETIC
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
| `deep_interp_rx96a_randmask.yaml` | + random AFE-legal masks at train time (**best 96→128**) |
| `deep_interp_rx96a_randmask_wcbadl.yaml` | randmask + W-CBADL backbone |
| `deep_interp_rx64_randmask.yaml` | 64→128 random masks |
| `deep_interp_rx64_randmask_from96.yaml` | 64→128 warm-start from best 96 checkpoint |
| `deep_interp_rx64_randmask_wcbadl_from96.yaml` | same with W-CBADL |
| `deep_interp_rx128_256.yaml` | D1 — 128→256 SSDU densify |
| `deep_interp_rx128_256_cycle.yaml` | D3 — + cycle loss (best unsupervised densify) |
| `deep_interp_rx128_256_d3pp1.yaml` | D3++ — cycle + EI + residual-on-prod |
| `deep_interp_rx96a_diffusion.yaml` | DDPM inpainting (reference) |
| `deep_interp_learn96.yaml` | STE learns the 96-channel layout |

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
data/deep-interpolation/v0.1/     # ~5.4 GB Zarr + manifests (gitignored)
  processed/base_128/             # 183 Zarr stores (61 clips × 3 profiles)
  manifests/                      # frame CSVs, task CSVs, 3ch triple CSVs
  registries/                     # split_assignments, inventory
```

S3 source: `s3://dv-ml-data/deep-interpolation/releases/v0.1/` (DarkVision SSO required).
Full Zarr primer: [`data/deep-interpolation/README.md`](data/deep-interpolation/README.md).

---

## Troubleshooting

| Symptom | Cause |
|---|---|
| Loss plateaus near `iq_missing ≈ 0.9` | Ill-posed geometry — run `scripts/feasibility.py`; do not tune. |
| Only beats `linear_interp` | Not a win on Immersion UT — beat `nearest_neighbor`. |
| Config value is a string | Unsigned YAML exponent (`1.5e6`). Write `1.5e+6`. |
| `import wandb` has no `.init` | A local `wandb/` folder is shadowing the package — delete it. |
| `codec not available: 'blosc'` | `pip install numcodecs` |
| `module 'zarr' has no attribute 'open_group'` | Wrong Zarr version — pin `zarr>=2.16,<3` |
| `Token has expired` on S3 | Re-run `ili-auth` or `aws2 sso login --profile default --no-browser` |
