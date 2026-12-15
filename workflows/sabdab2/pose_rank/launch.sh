#!/usr/bin/env bash
# Run from a dedicated checkout. No scheduler or GPU allocation changes.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$here"
: "${SABDAB2_TRAIN_READY:?Set the absolute path to training_ready}"
: "${RANK_WORK:?Set an absolute scratch directory outside the checkout}"
[[ "$RANK_WORK" = /* && "$SABDAB2_TRAIN_READY" = /* ]] || { echo "Use absolute paths" >&2; exit 1; }
py=${RANK_PYTHON:-python}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
manifest="$SABDAB2_TRAIN_READY/first-run/manifest.json"
cohort="$SABDAB2_TRAIN_READY/native-train/train-eval-random500.json"
cache="$RANK_WORK/cache"
mkdir -p "$RANK_WORK"
phase=${1:-smoke}
log="$RANK_WORK/${phase//[^a-zA-Z0-9_-]/_}-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
{
    git rev-parse HEAD
    command -v zstd
    sha256sum "$manifest" "$cohort"
    "$py" -c 'import sys,numpy,scipy,gemmi,torch;print(sys.version,numpy.__version__,scipy.__version__,gemmi.__version__,torch.__version__,torch.version.cuda)'
    case "$phase" in
        smoke)
            "$py" test_archive.py
            "$py" test_pose_rank.py
            "$py" test_run.py
            "$py" -u preflight.py --manifest "$manifest" --out "$cache" --workers "${WORKERS:-4}"
            ;;
        cache)
            "$py" -u preflight.py --manifest "$manifest" --out "$cache" --workers "${WORKERS:-4}" --full
            ;;
        fit)
            : "${CUDA_VISIBLE_DEVICES:?Use an assigned GPU only}"
            "$py" -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
            "$py" -u run.py --manifest "$manifest" --cache "$cache" --device cuda:0 \
                --batch-size "${RANK_BATCH:-8}" --train500 "$cohort" --output "$RANK_WORK/${RANK_NAME:-primary}"
            ;;
        *) echo "Expected smoke, cache or fit" >&2; exit 2 ;;
    esac
} 2>&1 | tee "$log"
