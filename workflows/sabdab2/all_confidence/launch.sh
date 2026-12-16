#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
: "${SABDAB2_TRAIN_READY:?Set training-ready directory}"
: "${ALL_CONFIDENCE_WORK:?Set the training work directory}"
: "${PROTENIX_PYTHON:?Set the Protenix environment}"
: "${PROTENIX_SHIPPED:?Set the shipped checkpoint}"
: "${CORRECTED_RUNTIME:?Set the pinned pose-mapped training runtime}"
: "${PHYSICS_WORKFLOW:?Set the existing guarded-fold-handoff workflow}"
w=$ALL_CONFIDENCE_WORK
unit=sabdab2-full-confidence-lr1e4
helper="$PHYSICS_WORKFLOW/fit_handoff.py"
python=/usr/bin/python3
main=("$python" -u "$here/folding_queue.py" --ready "$SABDAB2_TRAIN_READY" --work "$w" --helper "$helper")
recover="$python $here/folding_queue.py --ready $SABDAB2_TRAIN_READY --work $w --helper $helper --recover"
test -s "$w/checkpoints/cpu-preflight.json"
test ! -e "$w/folding-lease.json"
systemd-run --user --collect --unit="$unit" \
  -p AllowedCPUs=106-121 -p CPUQuota=1400% -p MemoryHigh=24000000000 -p MemoryMax=32000000000 \
  -p "StandardOutput=append:$w/queue.log" -p "StandardError=append:$w/queue.log" \
  -p "ExecStopPost=$recover" -p TimeoutStopSec=480 \
  --setenv=PYTHONDONTWRITEBYTECODE=1 --setenv=OMP_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 \
  --setenv=OPENBLAS_NUM_THREADS=1 "${main[@]}" --runtime "$CORRECTED_RUNTIME" \
  --shipped "$PROTENIX_SHIPPED" --python "$PROTENIX_PYTHON"
systemd-run --user --collect --unit="$unit-guard" -p CPUQuota=100% -p MemoryMax=128M \
  "$python" -u "$PHYSICS_WORKFLOW/resource_guard.py" --unit "$unit.service" --base-quota 1400 \
  --log "$w/resource-guard.jsonl"
