#!/usr/bin/env bash
set -euo pipefail

source_dir=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(git -C "$source_dir" rev-parse --show-toplevel)
run=${GT_ITM_RUN_DIR:?Set GT_ITM_RUN_DIR to the analysis workspace.}
ready=${SABDAB2_TRAIN_READY:?Set SABDAB2_TRAIN_READY to the frozen training-ready directory.}
python=${PROTENIX_PYTHON:-"${PROTENIX_CHECKOUT:-$HOME/Protenix}/.venv/bin/python"}
base=b01e6921fb854ba68c4b9251a76faf7f476eb6c3
snapshot=357574a0f6d5e4ab15c43b30b93ed837d3aa1bf8

mkdir -p -- "$run"
test -s "$ready/first-run/manifest.json"
exec 9>"$run/.launch.lock"
flock -n 9
if [[ ! -d "$run/pae-runtime" ]]; then
    stage=$(mktemp -d "$run/.pae-runtime.XXXXXXXX")
    trap 'rm -rf -- "$stage"' EXIT
    git -C "$repo" archive "$base" -- workflows/sabdab2/{data,dead_ops,lean_readouts,train}.py | tar -xf - -C "$stage"
    git -C "$repo" show "$snapshot:workflows/sabdab2/dockq_percentile/runtime.patch" > "$stage/runtime.patch"
    (export GIT_CEILING_DIRECTORIES=$(cd -- "$run" && pwd)
     cd "$stage" && git apply --check runtime.patch && git apply runtime.patch)
    mv -- "$stage" "$run/pae-runtime"
fi
export SABDAB2_WORKFLOW="$run/pae-runtime/workflows/sabdab2"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 LAYERNORM_TYPE=openfold
scope=(systemd-run --user --scope --quiet -p CPUQuota=1200% -p MemoryHigh=24G -p MemoryMax=40G --)
if [[ "${1:-}" == --pilot ]]; then
    "${scope[@]}" nice -n 12 ionice -c 3 "$python" -Bu "$source_dir/score.py" "$@"
else
    "${scope[@]}" nice -n 12 ionice -c 3 /bin/bash -c '
        set -e
        python=$1
        scorer=$2
        shift 2
        "$python" -Bu "$scorer/score.py" "$@"
        exec "$python" -Bu "$scorer/verify_and_summarize.py"
    ' ground-truth-itm "$python" "$source_dir" "$@"
fi
