#!/usr/bin/env bash
set -euo pipefail

source_dir=$(cd -- "$(dirname -- "$0")" && pwd)
run=${DOCKQ_RUN_DIR:?Set DOCKQ_RUN_DIR to the run workspace.}
ready=${SABDAB2_TRAIN_READY:?Set SABDAB2_TRAIN_READY to the frozen training-ready directory.}
cuda=${COLABFOLD_CUDA:-"$ready/../colabfold-cuda-trainer"}
cuda_base=d136a12e8f5b71f02815318601f29fe069fb5177
cpp_base=cd05bd71cca14d4fab052dec3e3ab5e540d93b1d
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}

mkdir -p -- "$run"
overlay=$(mktemp -d "$run/.native.XXXXXXXX")
trap 'rm -rf -- "$overlay"' EXIT
git -C "$cuda" archive "$cuda_base" -- af3 grad plm | tar -xf - -C "$overlay"
mkdir -- "$overlay/cpp"
git -C "$cuda/cpp" archive "$cpp_base" | tar -xf - -C "$overlay/cpp"
(export GIT_CEILING_DIRECTORIES=$(cd -- "$run" && pwd)
     cd "$overlay" && git apply --check "$source_dir/native.patch" && git apply "$source_dir/native.patch")

nice -n 8 "$nvcc" -std=c++17 -O2 -arch=sm_120 --default-stream per-thread -shared \
    -Xcompiler=-fPIC -I "$overlay" "$source_dir/cuda_cached_confidence.cu" \
    -o "$overlay/libcuda_dockq_percentile.so" -lcublas -lcublasLt -ldl -lcurand
nm -D "$overlay/libcuda_dockq_percentile.so" | grep ' T confidence_pair_features'
mv -- "$overlay/libcuda_dockq_percentile.so" "$run/libcuda_dockq_percentile.so"
