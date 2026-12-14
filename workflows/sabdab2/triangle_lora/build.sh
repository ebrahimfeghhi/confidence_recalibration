#!/usr/bin/env bash
set -euo pipefail
code=$(cd "$(dirname "$0")" && pwd)
work=${LORA_RUN_DIR:?Set LORA_RUN_DIR}
overlay=${SABDAB2_CUDA_OVERLAY:-$(dirname "$work")/streamed-eval-overlay}
partial="$work/libcuda_triangle_lora.part"
trap 'rm -f -- "$partial"' EXIT
nice -n 10 /usr/local/cuda/bin/nvcc -std=c++17 -O2 -arch=sm_120 --default-stream per-thread -shared \
    -Xcompiler=-fPIC -I "$overlay" "$code/cuda_cached_confidence.cu" \
    -o "$partial" -lcublas -lcublasLt -ldl -lcurand
nm -D "$partial" | grep ' T confidence_train_triangle_lora$'
mv -- "$partial" "$work/libcuda_triangle_lora.so"
