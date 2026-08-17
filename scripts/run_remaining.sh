#!/usr/bin/env bash
# Remaining experiments (W&B on by default in configs/synthetic/base.yaml).
#
# Already done — do not re-run: rx96a, align, randmask, align+randmask, wcbadl,
# learn96, learn96_long (learn96_2 recipe).
#
#   bash scripts/run_remaining.sh
#   FORCE=1 bash scripts/run_remaining.sh          # retrain even if best.pt exists
#   SKIP_DIFFUSION=1 bash scripts/run_remaining.sh # train fp32 + rx64 only
#
# Detach-friendly:
#   screen -S chanrec -dm bash -lc 'cd ~/core-learning/RnD/channel_recovery && bash scripts/run_remaining.sh'

set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-/home/ubuntu/core-learning/ilipython/bin/python}"
[[ -x "$PY" ]] || PY=python
export MPLCONFIGDIR=/tmp/mpl
export PYTHONUNBUFFERED=1

LOG=runs/_remaining.log
mkdir -p runs out
echo "========== $(date -u +%Y-%m-%dT%H:%M:%SZ) QUEUE START ==========" | tee -a "$LOG"

train_if_needed() {
  local name="$1" cfg="$2" trainer="${3:-scripts/train.py}"
  if [[ -f "runs/${name}/best.pt" && "${FORCE:-0}" != "1" ]]; then
    echo "SKIP train $name (runs/${name}/best.pt exists; FORCE=1 to retrain)" | tee -a "$LOG"
    return 0
  fi
  echo "========== $(date -u +%Y-%m-%dT%H:%M:%SZ) TRAIN $name ==========" | tee -a "$LOG"
  "$PY" "$trainer" --config "$cfg" 2>&1 | tee "runs/${name}_train.log"
}

eval_split() {
  local name="$1" split="$2" frames="${3:-32}"
  local ckpt="runs/${name}/best.pt"
  if [[ ! -f "$ckpt" ]]; then
    echo "SKIP eval $name ($ckpt missing)" | tee -a "$LOG"
    return 0
  fi
  local out="out/eval_${name}_${split}"
  mkdir -p "$out/bmode" "$out/channels"
  echo "========== $(date -u +%Y-%m-%dT%H:%M:%SZ) EVAL $name --split $split ==========" | tee -a "$LOG"
  "$PY" scripts/evaluate.py --checkpoint "$ckpt" --split "$split" --frames "$frames" \
    --save-images "$out/bmode" 2>&1 | tee "$out/summary.txt"
  "$PY" scripts/viz_channels.py --checkpoint "$ckpt" --split "$split" --num-frames 3 \
    --out "$out/channels" 2>&1 | tee -a "$out/summary.txt"
}

# --- train remaining ----------------------------------------------------------
train_if_needed deep_interp_rx96a_fp32     configs/deep_interp_rx96a_fp32.yaml
train_if_needed deep_interp_rx64           configs/deep_interp_rx64.yaml
if [[ "${SKIP_DIFFUSION:-0}" != "1" ]]; then
  train_if_needed deep_interp_rx96a_diffusion configs/deep_interp_rx96a_diffusion.yaml \
    scripts/train_diffusion.py
fi

# --- test-split score: remaining + current winners ----------------------------
for name in \
  deep_interp_rx96a \
  deep_interp_rx96a_randmask \
  deep_interp_rx96a_randmask_wcbadl \
  deep_interp_rx96a_fp32 \
  deep_interp_rx64
do
  eval_split "$name" test 32
done

echo "========== $(date -u +%Y-%m-%dT%H:%M:%SZ) QUEUE DONE ==========" | tee -a "$LOG"
echo "logs: $LOG   tables: out/eval_*_test/summary.txt"
