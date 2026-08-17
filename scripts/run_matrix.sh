#!/usr/bin/env bash
# Sequential experiment matrix after the rx96a control.
# Logs: runs/_matrix_queue.log
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-/home/ubuntu/core-learning/ilipython/bin/python}"
export MPLCONFIGDIR=/tmp/mpl
export PYTHONUNBUFFERED=1

WANDB=()  # wandb on by default in configs/synthetic/base.yaml
LOG=runs/_matrix_queue.log
mkdir -p runs out/channel_viz

run_one() {
  local name="$1" cfg="$2"
  echo "========== $(date -u +%Y-%m-%dT%H:%M:%SZ) START $name ==========" | tee -a "$LOG"
  "$PY" scripts/train.py --config "$cfg" "${WANDB[@]}" 2>&1 | tee -a "runs/${name}_train.log"
  echo "========== $(date -u +%Y-%m-%dT%H:%M:%SZ) EVAL $name ==========" | tee -a "$LOG"
  if [[ -f "runs/${name}/best.pt" ]]; then
    "$PY" scripts/evaluate.py --checkpoint "runs/${name}/best.pt" --frames 16 \
      --save-images "out/bmode_viz_${name}" 2>&1 | tee -a "runs/${name}_eval.log"
    "$PY" scripts/viz_channels.py --checkpoint "runs/${name}/best.pt" \
      --split val --num-frames 3 --out "out/channel_viz_${name}" 2>&1 | tee -a "runs/${name}_eval.log"
  else
    echo "WARNING: no best.pt for $name" | tee -a "$LOG"
  fi
  echo "========== $(date -u +%Y-%m-%dT%H:%M:%SZ) DONE $name ==========" | tee -a "$LOG"
}

# E1, E2 first (single factor), then combined, then STE layout learning.
run_one deep_interp_rx96a_align           configs/deep_interp_rx96a_align.yaml
run_one deep_interp_rx96a_randmask        configs/deep_interp_rx96a_randmask.yaml
run_one deep_interp_rx96a_align_randmask  configs/deep_interp_rx96a_align_randmask.yaml
run_one deep_interp_learn96               configs/deep_interp_learn96.yaml

echo "========== $(date -u +%Y-%m-%dT%H:%M:%SZ) ALL DONE ==========" | tee -a "$LOG"
