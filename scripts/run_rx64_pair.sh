#!/usr/bin/env bash
# Run the two missing 64-channel transfer runs, sequentially, with guards.
#
#   screen -S rx64
#   bash scripts/run_rx64_pair.sh
#   # Ctrl-A D to detach; screen -r rx64 to check
#
# VRAM plan (24 GB 3090, prodenv densify holds ~8 GB):
#   run 1 (1-angle W-CBADL) needs ~7 GB  -> coexists with prodenv
#   run 2 (3-angle W-CBADL) needs ~10 GB -> still fits; if OOM, drop batch via
#     --set data.batch_size=4 optim.accum_steps=8 (same effective batch)
#
# Guards (both are the documented failure modes):
#   1. init-from must print "skipped ... mask" -- transfer_body_weights refuses
#      mask_layer.* keys, so the 96 frozen_mask can no longer leak.
#   2. after each run, layout.txt must say 64/128 active, else abort.

set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate

echo "=== preflight: configs + 96→64 body transfer (must skip mask, keep 64 pin) ==="
python - <<'PY'
from pathlib import Path
import torch
from chanrec import Config, build_model
from chanrec.deep_interp import keep_idx_for_task, mask_from_keep_idx
from chanrec.engine import transfer_body_weights

def pin(model, cfg):
    keep = keep_idx_for_task(cfg.data.task, cfg.mask.total_channels)
    layout = mask_from_keep_idx(keep, cfg.mask.total_channels)
    model.mask_layer.cfg.trainable = False
    model.mask_layer.freeze(layout)
    if cfg.data.mask_policy == "random":
        model.mask_layer.cfg.randomize = True
    return layout

pairs = [
    ("configs/deep_interp_rx64_best.yaml",
     "runs/deep_interp_rx96a_randmask_wcbadl_newfreeze/best.pt"),
    ("configs/deep_interp_rx64_3ch_wcbadl_from96.yaml",
     "runs/deep_interp_rx96a_3ch_wcbadl/best.pt"),
]
assert Path("data/deep-interpolation/v0.1/processed/base_128").is_dir(), "freeze missing"
for cfg_path, ckpt_path in pairs:
    cfg = Config.load(cfg_path)
    cfg.validate()
    assert cfg.data.task == "rx64_to_128" and cfg.mask.active_channels == 64
    assert cfg.net.arch == "wcbadl" and cfg.runtime.allow_infeasible
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    src = Config.from_dict(blob["config"])
    assert src.net.arch == cfg.net.arch and src.net.n_angles == cfg.net.n_angles
    assert src.net.width == cfg.net.width
    model = build_model(cfg.mask, cfg.net, cfg.geometry)
    layout = pin(model, cfg)
    skipped = transfer_body_weights(model, blob["model"])
    body = [k for k in skipped if not k.startswith("mask_layer.")]
    assert not body, f"{cfg_path}: body keys skipped {body}"
    assert any(k.startswith("mask_layer.") for k in skipped)
    assert int(model.mask_layer.hard_mask().sum()) == 64
    assert torch.equal(model.mask_layer.hard_mask().cpu().reshape(-1), layout.reshape(-1))
    print(f"OK {cfg_path} <- {ckpt_path}  skipped_mask={sum(k.startswith('mask_layer.') for k in skipped)} body_miss=0")
print("preflight passed")
PY

check_layout() {
  local run_dir=$1
  if ! head -1 "$run_dir/layout.txt" | grep -q "64/128 active"; then
    echo "FATAL: $run_dir/layout.txt is not a 64-channel layout:"
    head -1 "$run_dir/layout.txt"
    exit 1
  fi
  echo "OK: $run_dir scored on a 64/128 layout"
}

echo "=== 1/2: canonical 1-angle 64 (rx64_best) ==="
python scripts/train.py --config configs/deep_interp_rx64_best.yaml \
  --init-from runs/deep_interp_rx96a_randmask_wcbadl_newfreeze/best.pt \
  --set runtime.wandb=true runtime.wandb_project=chanrec
check_layout runs/deep_interp_rx64_best

echo "=== eval 1/2 on held-out test ==="
python scripts/evaluate.py --checkpoint runs/deep_interp_rx64_best/best.pt \
  --split test --frames 64 | tee runs/deep_interp_rx64_best/test_eval.txt

echo "=== 2/2: 3-angle 64 (the 96 formula at 2x) ==="
python scripts/train.py --config configs/deep_interp_rx64_3ch_wcbadl_from96.yaml \
  --init-from runs/deep_interp_rx96a_3ch_wcbadl/best.pt \
  --set runtime.wandb=true runtime.wandb_project=chanrec
check_layout runs/deep_interp_rx64_3ch_wcbadl_from96

echo "=== eval 2/2 on held-out test ==="
python scripts/evaluate.py --checkpoint runs/deep_interp_rx64_3ch_wcbadl_from96/best.pt \
  --split test --frames 64 | tee runs/deep_interp_rx64_3ch_wcbadl_from96/test_eval.txt

echo
echo "ALL DONE. Bars to beat (test, 64 frames):"
echo "  scratch 64 randmask  rf_nmse_missing 0.312"
echo "  prod / linear        1.550"
echo "  96-channel ceiling   0.219 (different task)"
