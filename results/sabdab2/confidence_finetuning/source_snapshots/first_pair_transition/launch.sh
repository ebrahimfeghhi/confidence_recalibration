#!/usr/bin/env bash
set -euo pipefail
work=$(cd "$(dirname "$0")" && pwd)
ready=$(dirname "$(dirname "$work")")
library=$work/libcuda_pose_readout_first_transition.so
python=$HOME/Protenix/.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LAYERNORM_TYPE=openfold
export CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES=$("$python" "$work/select_gpus.py")
IFS=, read -r -a assigned <<< "$CUDA_VISIBLE_DEVICES"
exec "$python" -m torch.distributed.run --standalone --nproc_per_node="${#assigned[@]}" "$work/train_native_pae.py" \
    --workflow "$ready/first-run-code/workflows/sabdab2" --manifest "$ready/first-run/manifest.json" \
    --shipped "$HOME/checkpoint/protenix-v2.pt" \
    --native-bundle "$(dirname "$ready")/cuda_weights/af3am-protenix2" --library "$library" \
    --output "$work/checkpoints" --crop-size 768 --lr 0.001 \
    --train-scope pose-readout-first-transition --epochs 1 --eval-epochs 1 \
    --train-eval-cohort "$ready/native-train/train-eval-random500.json" "$@"
