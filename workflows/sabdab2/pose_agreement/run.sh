#!/usr/bin/env bash
set -euo pipefail
p="$(cd "$(dirname "$0")" && pwd)"
fold="$1"
output="$2"
export CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python="$HOME/Protenix/.venv/bin/python"
"$python" -uB "$p/score.py" "$fold" "$output" --workers "${3:-36}"
"$python" -uB "$p/link_master.py" "$fold" "$output" "$fold/train_pose15/sabdab2_train_val_master_with_agreement.csv"
