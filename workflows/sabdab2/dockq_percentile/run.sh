#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 ]]; then
    printf 'Usage: %s GPU_INDEX GPU_INDEX GPU_INDEX\n' "$0" >&2
    exit 2
fi
source_dir=$(cd -- "$(dirname -- "$0")" && pwd)
run=${DOCKQ_RUN_DIR:?Set DOCKQ_RUN_DIR to the run workspace.}
python=${PROTENIX_PYTHON:-"${PROTENIX_CHECKOUT:-$HOME/Protenix}/.venv/bin/python"}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LAYERNORM_TYPE=openfold
mkdir -p -- "$run"
exec 9>"$run/.launch.lock"
flock -n 9
bash "$source_dir/prepare_runtime.sh"
test -s "$run/libcuda_dockq_percentile.so"
if [[ ! -s "$run/targets/coverage.json" ]]; then
    "$python" -Bu "$source_dir/build_targets.py"
fi
test "$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)" -gt 300000000
CUDA_VISIBLE_DEVICES=$("$python" "$source_dir/wait_cards.py" --timeout 30 "$@")
export CUDA_VISIBLE_DEVICES
"$source_dir/../with_training_memory.sh" "$python" -m torch.distributed.run \
    --standalone --nproc_per_node=3 "$source_dir/train_dockq.py" \
    --crop-mode "${DOCKQ_CROP_MODE:-pose-mapped}"
