#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
: "${SABDAB2_TRAIN_READY:?Specify the training-ready directory}"
: "${PHYSICS_WORK:?Specify writable output outside Git}"
: "${PHYSICS_PYTHON:?Specify the pinned Python 3.10}"
: "${FIT_PYTHON:?Specify the pinned Torch Python}"
: "${PHYSICS_CPUS:?Specify the preflight-approved extraction CPU affinity}"
mode=${1:-overnight}
unit=${PHYSICS_UNIT:-sabdab2-physics-rank-issue22}
out="$PHYSICS_WORK/audits/preflight"
mkdir -p "$out"
systemd-run --user --collect --unit="$unit" \
    -p "AllowedCPUs=$PHYSICS_CPUS" -p CPUQuota=1400% \
    -p MemoryHigh=9663676416 -p MemoryMax=15000000000 \
    -p "StandardOutput=append:$out/overnight.log" -p "StandardError=append:$out/overnight.log" \
    --setenv="SABDAB2_TRAIN_READY=$SABDAB2_TRAIN_READY" --setenv="PHYSICS_WORK=$PHYSICS_WORK" \
    --setenv="PHYSICS_PYTHON=$PHYSICS_PYTHON" --setenv="FIT_PYTHON=$FIT_PYTHON" \
    --setenv="PHYSICS_WORKERS=${PHYSICS_WORKERS:-12}" /bin/bash "$here/launch.sh" "$mode"
systemd-run --user --collect --unit="$unit-guard" -p CPUQuota=100% -p MemoryMax=128M \
    /usr/bin/python3 -u "$here/resource_guard.py" --unit "$unit.service" \
    --base-quota 1400 --log "$out/resource-guard.jsonl"
