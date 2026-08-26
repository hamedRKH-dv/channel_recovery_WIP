#!/usr/bin/env bash
# One detached screen per 96 SoTA arm. Activates .venv, waits for the GPU lock,
# trains, then leaves the session open so you can scroll the log.
#
#   bash scripts/run_sota96_screens.sh
#   INCLUDE_3CH=1 bash scripts/run_sota96_screens.sh
#
#   screen -ls
#   screen -r rx96a_beam          # Ctrl-A D to detach
#   screen -r rx96a_nafnet
#   screen -r rx96a_branched
#
# One 3090: keep the flock. All three at once will OOM.

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOCK="${LOCK:-/tmp/chanrec_gpu.lock}"
PY="${ROOT}/.venv/bin/python"
CKPT96="${ROOT}/runs/deep_interp_rx96a_randmask_wcbadl_newfreeze/best.pt"

[[ -x "$PY" ]] || { echo "missing $PY"; exit 1; }
[[ -f "$CKPT96" ]] || { echo "missing $CKPT96"; exit 1; }

launch() {
  local name="$1"
  local cmd="$2"
  if screen -list 2>/dev/null | grep -q "[.]${name}[[:space:]]"; then
    echo "SKIP $name (already running; screen -S $name -X quit to replace)"
    return 0
  fi
  screen -dmS "$name" bash -lc "
    cd '$ROOT'
    source .venv/bin/activate
    export PYTHONUNBUFFERED=1
    echo '===== $name  '\$(date -u +%Y-%m-%dT%H:%M:%SZ)' ====='
    echo \"venv=\$(which python)  gpu=\${CUDA_VISIBLE_DEVICES:-all}\"
    flock '$LOCK' $cmd
    echo '===== $name DONE  '\$(date -u +%Y-%m-%dT%H:%M:%SZ)' ====='
    exec bash
  "
  echo "started screen $name"
}

launch rx96a_beam \
  "$PY scripts/train.py --config configs/deep_interp_rx96a_best_beam.yaml --init-from $CKPT96"
launch rx96a_nafnet \
  "$PY scripts/train.py --config configs/deep_interp_rx96a_nafnet.yaml"
launch rx96a_branched \
  "$PY scripts/train.py --config configs/deep_interp_rx96a_branched.yaml"

if [[ "${INCLUDE_3CH:-0}" == "1" ]]; then
  launch rx96a_3ch_branched \
    "$PY scripts/train.py --config configs/deep_interp_rx96a_3ch_branched.yaml"
fi

echo
screen -ls || true
echo
echo "attach:  screen -r rx96a_beam | rx96a_nafnet | rx96a_branched"
echo "lock:    $LOCK  (one trains, the others wait)"
