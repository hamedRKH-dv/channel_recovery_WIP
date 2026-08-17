#!/usr/bin/env bash
# Sequential 128→256 densify matrix. Waits until the GPU has headroom, then
# P0 (64 randmask) → D1/D2/D3 (60k each) → D0 eval → D4 20k warm-start.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
SET=(runtime.wandb=true runtime.wandb_project=chanrec)

wait_gpu() {
  local need="${1:-8000}"
  while true; do
    local used
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [[ -n "$used" && "$used" -lt "$need" ]]; then
      echo "GPU free enough (${used} MiB used, need < ${need})"
      return 0
    fi
    echo "GPU busy (${used:-?} MiB); sleeping 60s"
    sleep 60
  done
}

train() {
  echo "===== $1 ====="
  python scripts/train.py --config "$2" --set "${SET[@]}" "${@:3}"
}

eval256() {
  local ckpt="$1" dest="$2"
  shift 2
  python scripts/eval_densify256.py --checkpoint "$ckpt" "$@" \
    --split val --frames 32 --save-images "$dest"
}

wait_gpu 8000

# D1-D3 first: they are self-contained (SSDU needs no pretrained weights), so under
# `set -e` a P0 crash must not take the line-2 deliverable down with it. Only D0/D4
# read runs/deep_interp_rx64_randmask/best.pt.
train D1_ssdu configs/deep_interp_rx128_256.yaml
train D2_dtw configs/deep_interp_rx128_256_dtw.yaml
train D3_cycle configs/deep_interp_rx128_256_cycle.yaml

eval256 runs/deep_interp_rx128_256/best.pt runs/densify256_eval/d1
eval256 runs/deep_interp_rx128_256_dtw/best.pt runs/densify256_eval/d2
eval256 runs/deep_interp_rx128_256_cycle/best.pt runs/densify256_eval/d3

train rx64_randmask configs/deep_interp_rx64_randmask.yaml

eval256 runs/deep_interp_rx64_randmask/best.pt runs/densify256_eval/d0 \
  --config configs/deep_interp_rx128_256.yaml

echo "===== D4 warm-start from 64 randmask ====="
python scripts/train.py --config configs/deep_interp_rx128_256.yaml \
  --init-from runs/deep_interp_rx64_randmask/best.pt \
  --set runtime.wandb=true runtime.wandb_project=chanrec \
       optim.max_steps=20000 runtime.out_dir=runs/deep_interp_rx128_256_ft64 \
       runtime.wandb_run=rx128_256_ft64
eval256 runs/deep_interp_rx128_256_ft64/best.pt runs/densify256_eval/d4

echo "densify matrix done"
