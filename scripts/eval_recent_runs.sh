#!/usr/bin/env bash
# Re-score + visualize recent deep_interp checkpoints (same as evaluate.py --save-images).
#
#   bash scripts/eval_recent_runs.sh
#   bash scripts/eval_recent_runs.sh --split test --frames 32
#   RUNS="deep_interp_rx96a deep_interp_rx96a_randmask" bash scripts/eval_recent_runs.sh
#
# Writes:
#   out/eval_<run>/          baselines table (stdout also tee'd to summary.txt)
#   out/eval_<run>/bmode/    GT / sparse / recovered B-mode PNGs
#   out/eval_<run>/channels/ channel-domain panels (viz_channels.py)

set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-/home/ubuntu/core-learning/ilipython/bin/python}"
[[ -x "$PY" ]] || PY=python

SPLIT=val
FRAMES=16
CHANNEL_FRAMES=3
while [[ $# -gt 0 ]]; do
  case "$1" in
    --split) SPLIT="$2"; shift 2 ;;
    --frames) FRAMES="$2"; shift 2 ;;
    --channel-frames) CHANNEL_FRAMES="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

# Default: real experiment runs with a best.pt (skip smokes / diffusion trainer ckpts).
if [[ -z "${RUNS:-}" ]]; then
  RUNS=(
    deep_interp_rx96a
    deep_interp_rx96a_align
    deep_interp_rx96a_randmask
    deep_interp_rx96a_align_randmask
    deep_interp_rx96a_randmask_wcbadl
    deep_interp_learn96
    deep_interp_learn96_long
  )
else
  # shellcheck disable=SC2206
  RUNS=($RUNS)
fi

mkdir -p out
for name in "${RUNS[@]}"; do
  ckpt="runs/${name}/best.pt"
  if [[ ! -f "$ckpt" ]]; then
    echo "SKIP $name (no $ckpt)"
    continue
  fi
  # evaluate.py loads ReceiverChannelRecoveryNet; skip diffusion-only checkpoints.
  if "$PY" -c "import torch; d=torch.load('$ckpt',map_location='cpu',weights_only=False); raise SystemExit(0 if d.get('kind')!='diffusion' else 1)" 2>/dev/null; then
    :
  else
    echo "SKIP $name (diffusion checkpoint — use scripts/train_diffusion.py eval path)"
    continue
  fi

  out="out/eval_${name}"
  mkdir -p "$out/bmode" "$out/channels"
  echo "========== $name → $out =========="
  "$PY" scripts/evaluate.py \
    --checkpoint "$ckpt" \
    --split "$SPLIT" \
    --frames "$FRAMES" \
    --save-images "$out/bmode" \
    2>&1 | tee "$out/summary.txt"

  "$PY" scripts/viz_channels.py \
    --checkpoint "$ckpt" \
    --split "$SPLIT" \
    --num-frames "$CHANNEL_FRAMES" \
    --out "$out/channels" \
    2>&1 | tee -a "$out/summary.txt"

  echo "wrote $out/bmode/ and $out/channels/"
done

echo "done. Browse out/eval_*/"
