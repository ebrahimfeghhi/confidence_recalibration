#!/usr/bin/env bash
set -euo pipefail

source_dir=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(git -C "$source_dir" rev-parse --show-toplevel)
base=b01e6921fb854ba68c4b9251a76faf7f476eb6c3
run=${DOCKQ_RUN_DIR:?Set DOCKQ_RUN_DIR to the run workspace.}
mkdir -p -- "$run"

if [[ ! -d "$run/runtime-pose-crop-v1" ]]; then
    stage=$(mktemp -d "$run/.runtime.XXXXXXXX")
    trap 'rm -rf -- "$stage"' EXIT
    git -C "$repo" archive "$base" -- workflows/sabdab2/{data,dead_ops,lean_readouts,train}.py | tar -xf - -C "$stage"
    (export GIT_CEILING_DIRECTORIES=$(cd -- "$run" && pwd)
     cd "$stage" && git apply --check "$source_dir/runtime.patch" && git apply "$source_dir/runtime.patch")
    mv -- "$stage" "$run/runtime-pose-crop-v1"
fi
