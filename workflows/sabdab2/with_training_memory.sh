#!/usr/bin/env bash
set -euo pipefail

if [[ $# -eq 0 ]]; then
    printf 'Usage: %s TRAINING_COMMAND [ARGS...]\n' "$0" >&2
    exit 2
fi

exec systemd-run --user --scope --quiet \
    --property=MemoryHigh=64G --property=MemoryMax=200G -- "$@"
