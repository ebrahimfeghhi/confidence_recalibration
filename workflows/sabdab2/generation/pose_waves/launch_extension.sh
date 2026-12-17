#!/usr/bin/env bash
set -euo pipefail
: "${POSE_WAVE_RUN:?Set the existing fold_preflight/train_pose15 directory}"
: "${PROTENIX_PYTHON:?Set the Protenix Python environment}"
if [[ $# -ne 3 ]]; then
    echo "Supply the verified existing holder PIDs for GPUs 3, 4 and 7 in that order." >&2
    exit 2
fi
run=$POSE_WAVE_RUN
test -s "$run/inventory_train_val.json"
test -s "$run/existing_scores_train_val.csv"
systemd-run --user --collect --unit=sabdab2-pose30-waves \
    -p "AllowedCPUs=48-79 94-105" -p CPUQuota=4400% -p MemoryMax=140G \
    -p Restart=on-failure -p RestartSec=120 -p StartLimitIntervalSec=900 -p StartLimitBurst=3 \
    -p "StandardOutput=append:$run/pose30-waves.log" -p "StandardError=append:$run/pose30-waves.log" \
    --setenv=OMP_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 \
    --setenv=PYTHONDONTWRITEBYTECODE=1 \
    "$PROTENIX_PYTHON" -u "$run/extend_pose_dataset.py" launch --cards 3 4 7 --holders "$@"
