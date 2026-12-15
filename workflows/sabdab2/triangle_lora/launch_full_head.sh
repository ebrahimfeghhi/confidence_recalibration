#!/usr/bin/env bash
set -euo pipefail
code=$(cd "$(dirname "$0")" && pwd)
work=${FULL_HEAD_RUN_DIR:?Set FULL_HEAD_RUN_DIR to the queued run directory}
native=$(dirname "$work")
ready=$(dirname "$native")
python=${SABDAB2_PYTHON:-$HOME/Protenix/.venv/bin/python}
workflow="$work/runtime-pose-crop-v1/workflows/sabdab2"
library="$native/libcuda_pae_streamed_eval.so"
checkpoints="$work/checkpoints-epochs2-adam"
export TZ=America/New_York OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LAYERNORM_TYPE=openfold
stamp() { printf '%s %s\n' "$(date '+%F %T %Z')" "$*"; }

test -s "$native/crop768-triangle-lora-epochs2/complete.json"
test -f "$work/cpu-preflight.ok"
test -s "$workflow/eval_metrics.py"
test -s "$library"
test "$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)" -gt 300000000
devices=$("$python" "$code/wait_cards.py" --timeout 7200 3 4 7)
arguments=(--scope full-head --workflow "$workflow" --manifest "$ready/first-run/manifest.json"
    --train-cohort "$native/train-eval-random500.json" --shipped "$HOME/checkpoint/protenix-v2.pt"
    --native-bundle "$(dirname "$ready")/cuda_weights/af3am-protenix2" --output "$checkpoints"
    --library "$library")
mkdir -p "$checkpoints"
if [[ ! -s "$checkpoints/gpu-preflight.json" ]]; then
    stamp 'Checking corrected 768-token crop and plain Adam update on GPU 3.'
    CUDA_VISIBLE_DEVICES=${devices%%,*} "$python" "$code/train_triangles.py" "${arguments[@]}" --smoke full-head
fi
test -s "$checkpoints/gpu-preflight.json"
CUDA_VISIBLE_DEVICES=$("$python" "$code/wait_cards.py" --timeout 7200 3 4 7)
export CUDA_VISIBLE_DEVICES
resume=()
for checkpoint in epoch02.pt epoch02-half.pt epoch01.pt epoch01-half.pt; do
    if [[ -s "$checkpoints/$checkpoint" ]]; then
        resume=(--resume "$checkpoints/$checkpoint")
        break
    fi
done
stamp "Launching two full-head epochs with LR 1e-4 and plain Adam on GPUs 3, 4 and 7 ${resume[*]}."
"$python" -m torch.distributed.run --standalone --nproc_per_node=3 "$code/train_triangles.py" \
    "${arguments[@]}" "${resume[@]}"
for file in epoch01-half.pt epoch01.pt epoch02-half.pt epoch02.pt; do test -s "$checkpoints/$file"; done
for epoch in 01 02; do
    for split in val train_random500; do test -s "$checkpoints/${split}_epoch$epoch.json"; done
done
printf '{"completed":true,"finished":"%s"}\n' "$(date --iso-8601=seconds)" > "$checkpoints/.complete.json"
mv -- "$checkpoints/.complete.json" "$checkpoints/complete.json"
stamp 'Both full-head epochs and all uncropped checks are complete.'
