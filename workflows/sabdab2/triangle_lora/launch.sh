#!/usr/bin/env bash
set -euo pipefail
code=$(cd "$(dirname "$0")" && pwd)
work=${LORA_RUN_DIR:?Set LORA_RUN_DIR to a fresh run directory}
native=${SABDAB2_NATIVE_DIR:-$(dirname "$work")}
ready=$(dirname "$native")
python=${SABDAB2_PYTHON:-$HOME/Protenix/.venv/bin/python}
previous=sabdab2-native-dockq-percentile-epoch1.service
prior="$native/crop768-dockq-percentile-epoch1/checkpoints"
checkpoints="$work/checkpoints"
baseline="$native/libcuda_pae_streamed_eval.so"
library="$work/libcuda_triangle_lora.so"
export TZ=America/New_York OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LAYERNORM_TYPE=openfold
stamp() { printf '%s %s\n' "$(date '+%F %T %Z')" "$*"; }

stamp 'Issue #18 queued after DockQ epoch 1 and its Val and Train checks.'
while systemctl --user is-active --quiet "$previous"; do sleep 15; done
for file in epoch01.pt val_epoch01.json train_random500_epoch01.json; do
    test -s "$prior/$file"
done
test -s "$library"
test -s "$baseline"
test -s "$work/cpu-preflight.log"
test -f "$work/cpu-preflight.ok"
workflow="$work/runtime-pose-crop-v1/workflows/sabdab2"
test -s "$workflow/eval_metrics.py"
test "$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)" -gt 300000000
devices=$("$python" "$code/wait_cards.py" --timeout 7200 3 4 7)

arguments=(--workflow "$workflow" --manifest "$ready/first-run/manifest.json"
    --train-cohort "$native/train-eval-random500.json" --shipped "$HOME/checkpoint/protenix-v2.pt"
    --native-bundle "$(dirname "$ready")/cuda_weights/af3am-protenix2" --output "$checkpoints")
mkdir -p "$checkpoints"
if [[ ! -s "$checkpoints/gpu-preflight.json" ]]; then
    stamp 'Running shipped-logit parity and LoRA gradient checks on GPU 3.'
    smoke=(--smoke-logits "$work/shipped-smoke-logits.pt")
    CUDA_VISIBLE_DEVICES=${devices%%,*} "$python" "$code/train_triangles.py"         "${arguments[@]}" --library "$baseline" "${smoke[@]}" --smoke baseline
    CUDA_VISIBLE_DEVICES=${devices%%,*} "$python" "$code/train_triangles.py"         "${arguments[@]}" --library "$library" "${smoke[@]}" --smoke lora
    rm -- "$work/shipped-smoke-logits.pt"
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
stamp "Launching issue #18 on GPUs 3, 4 and 7 ${resume[*]}."
"$python" -m torch.distributed.run --standalone --nproc_per_node=3 "$code/train_triangles.py" \
    "${arguments[@]}" --library "$library" "${resume[@]}"
for file in epoch01-half.pt epoch01.pt epoch02-half.pt epoch02.pt; do test -s "$checkpoints/$file"; done
for epoch in 01 02; do
    for split in val train_random500; do test -s "$checkpoints/${split}_epoch$epoch.json"; done
done
printf '{"completed":true,"finished":"%s"}\n' "$(date --iso-8601=seconds)" > "$work/.complete.json"
mv -- "$work/.complete.json" "$work/complete.json"
stamp 'Both LoRA epochs and all uncropped checks are complete. Releasing the lower-LR PAE arm.'
