#!/usr/bin/env bash
# Width-24 128→256 env-only KD. Run from a screen whose argv is this file,
# not an inline python cmdline (that made pgrep waiters match themselves).
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
mkdir -p runs/deep_interp_rx128_256_3ch_wcbadl_distill_w24
exec python scripts/train.py \
  --config configs/deep_interp_rx128_256_3ch_wcbadl_distill_w24.yaml \
  2>&1 | tee runs/deep_interp_rx128_256_3ch_wcbadl_distill_w24/train.log
