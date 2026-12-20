#!/usr/bin/env bash
set -euo pipefail
work=$(cd "$(dirname "$0")" && pwd)
ready=$(dirname "$(dirname "$work")")
library=$ready/native-train/libcuda_pae_streamed_eval.so
python=$HOME/Protenix/.venv/bin/python
assigned=()
for card in 4 7; do
    uuid=$(nvidia-smi -i "$card" --query-gpu=uuid --format=csv,noheader)
    pids=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader,nounits)
    for pid in $pids; do
        if ! [[ $pid =~ ^[0-9]+$ && -O /proc/$pid ]] ||
            ! tr '\0' '\n' <"/proc/$pid/cmdline" 2>/dev/null | grep -Eq '(^|/)gpu_hold\.py$'; then
            printf 'GPU %s is in use by PID %s.\n' "$card" "$pid" >&2
            exit 1
        fi
    done
    assigned+=("$uuid")
done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LAYERNORM_TYPE=openfold
export CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES=$(IFS=,; printf '%s' "${assigned[*]}")
exec "$python" -m torch.distributed.run --standalone --nproc_per_node=2 "$work/train_native_pae.py" \
    --workflow "$ready/first-run-code/workflows/sabdab2" --manifest "$work/manifest.json" \
    --shipped "$HOME/checkpoint/protenix-v2.pt" \
    --native-bundle "$(dirname "$ready")/cuda_weights/af3am-protenix2" --library "$library" \
    --output "$work/checkpoints" --crop-size 768 --lr 0.001 "$@"
