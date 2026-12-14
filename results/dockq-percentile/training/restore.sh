#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    printf 'Usage: %s NEW_DIRECTORY\n' "$0" >&2
    exit 2
fi

archive=$(cd -- "$(dirname -- "$0")" && pwd)
destination=$1
base_repository=${DOCKQ_PERCENTILE_GIT_SOURCE:-https://github.com/ebrahimfeghhi/confidence_recalibration.git}
base_commit=98194df88feaab6893261db1563b812084a6a06d

mkdir -- "$destination"
git -C "$destination" init --quiet
git -C "$destination" fetch --quiet --depth=1 "$base_repository" "$base_commit"
GIT_LFS_SKIP_SMUDGE=1 git -C "$destination" checkout --quiet --detach "$base_commit"
git -C "$destination" apply --check "$archive/runtime.patch"
git -C "$destination" apply "$archive/runtime.patch"
cp -R -- "$archive/source/." "$destination/"
printf 'Restored the DockQ percentile trainer in %s\n' "$destination"
