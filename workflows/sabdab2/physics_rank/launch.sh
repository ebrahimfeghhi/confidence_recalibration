#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
here="$(cd "$(dirname "$0")" && pwd)"
: "${SABDAB2_TRAIN_READY:?Specify the training-ready directory}"
: "${PHYSICS_WORK:?Specify writable output outside Git}"
: "${PHYSICS_PYTHON:?Specify the pinned Python 3.10}"
: "${FIT_PYTHON:?Specify the pinned Torch Python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=
export PHYSICS_SASA_SO="$PHYSICS_WORK/sasa.so"
mkdir -p "$PHYSICS_WORK/audits/preflight"
if [[ ! -x "$PHYSICS_SASA_SO" || "$here/sasa.cpp" -nt "$PHYSICS_SASA_SO" ]]; then
    g++ -O3 -std=c++17 -fPIC -shared "$here/sasa.cpp" -o "$PHYSICS_SASA_SO.tmp"
    mv "$PHYSICS_SASA_SO.tmp" "$PHYSICS_SASA_SO"
fi
"$PHYSICS_PYTHON" -u -X faulthandler "$here/test_physics.py"
mode=${1:-overnight}
case "$mode" in
    overnight|all) cache_mode=all ;;
    pilot|audit) cache_mode=$mode ;;
    *) printf '%s\n' 'Use pilot, all, audit, or overnight' >&2 ; exit 2 ;;
esac
"$PHYSICS_PYTHON" -u -X faulthandler "$here/cache.py" "$cache_mode" --ready "$SABDAB2_TRAIN_READY" --work "$PHYSICS_WORK" --workers "${PHYSICS_WORKERS:-4}"
if [[ "$mode" == overnight ]]; then
    exec "$FIT_PYTHON" -u "$here/fit_handoff.py" --ready "$SABDAB2_TRAIN_READY" --work "$PHYSICS_WORK"
fi
