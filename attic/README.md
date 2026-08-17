# Attic — historical scratch, not part of the training path

Single-file prototypes that predate the `chanrec/` package, plus a parallel
`prod_interp_toolkit` that is not wired into config → train → evaluate.

Use `chanrec/` + `scripts/train.py` instead. Nothing here is imported by the
live pipeline.

## Dataset exploration

[`explore_freeze.ipynb`](explore_freeze.ipynb) — browse the Immersion UT v0.1 freeze:
split counts, I/Q and envelope images, per-channel A-scans, keep-masks, overall stats.

```bash
cd RnD/channel_recovery
jupyter notebook attic/explore_freeze.ipynb
# or: jupyter lab attic/explore_freeze.ipynb
```
