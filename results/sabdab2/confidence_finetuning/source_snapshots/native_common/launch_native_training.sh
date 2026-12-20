#!/usr/bin/env bash
set -euo pipefail

ready=$1
shipped=$2
work=$ready/native-train
baseline=$ready/uncropped-train-pae-native/train_epoch00.json
python=$HOME/Protenix/.venv/bin/python
library=${SABDAB_NATIVE_LIBRARY:-$work/libcuda_pae_no_checkpoint.so}

printf '%s Waiting for the native epoch-0 baseline before starting full-head training.\n' "$(date -Is)"
while systemctl --user is-active --quiet sabdab2-native-pae-epoch0.service; do sleep 15; done
if [[ ! -s "$baseline" ]]; then
    printf '%s Native epoch 0 has not completed.\n' "$(date -Is)" >&2
    exit 1
fi
"$python" -c 'import json,sys; report=json.load(open(sys.argv[1])); assert report["distinct_inputs"] == 500 and report["pose_rows"] == 136950' "$baseline"
while systemctl --user is-active --quiet sabdab2-native-pae-no-ckpt-build.service; do sleep 5; done
if [[ ! -s "$library" ]]; then
    printf '%s The native build without activation checkpointing is unavailable.\n' "$(date -Is)" >&2
    exit 1
fi

while true; do
    assigned=()
    for card in 1 3 4 7; do
        uuid=$(nvidia-smi -i "$card" --query-gpu=uuid --format=csv,noheader)
        pids=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader,nounits)
        free=1
        for pid in $pids; do
            if ! [[ $pid =~ ^[0-9]+$ && -O /proc/$pid ]] ||
                ! tr '\0' '\n' <"/proc/$pid/cmdline" 2>/dev/null | grep -Eq '(^|/)gpu_hold\.py$'; then
                free=0
                break
            fi
        done
        if (( free )); then assigned+=("$uuid"); fi
    done
    if (( ${#assigned[@]} == 4 )); then break; fi
    sleep 15
done

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LAYERNORM_TYPE=openfold
export CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES=$(IFS=,; printf '%s' "${assigned[*]}")
IFS=, read -r -a eval_epochs <<<"${SABDAB_NATIVE_EVAL_EPOCHS:-5,10}"
epochs=${SABDAB_NATIVE_TOTAL_EPOCHS:-10}
previous_library=()
if [[ -n ${SABDAB_NATIVE_PREVIOUS_LIBRARY:-} ]]; then
    previous_library=(--previous-library "$SABDAB_NATIVE_PREVIOUS_LIBRARY")
fi
run=("$python" -m torch.distributed.run --standalone --nproc_per_node="${#assigned[@]}"
     "$work/train_native_pae.py" --workflow "$ready/first-run-code/workflows/sabdab2"
     --manifest "$ready/first-run/manifest.json" --shipped "$shipped"
     --native-bundle "$(dirname "$ready")/cuda_weights/af3am-protenix2"
     --library "$library" --epochs "$epochs" --lr 0.001 --eval-epochs "${eval_epochs[@]}"
     "${previous_library[@]}")
mkdir -p "$work/benchmarks"
for backend in native pytorch; do
    output=$work/benchmarks/$backend
    if [[ ! -s "$output/half_epoch.json" ]]; then
        printf '%s Starting %s half-epoch benchmark on %s GPUs.\n' "$(date -Is)" "$backend" "${#assigned[@]}"
        "${run[@]}" --backend "$backend" --output "$output" --half-epoch
    fi
done

winner=$("$python" - "$work/benchmarks" <<'PY'
import json
from pathlib import Path
import sys

directory = Path(sys.argv[1])
trials = [json.loads((directory / name / "half_epoch.json").read_text()) for name in ("native", "pytorch")]
if len({(trial["steps"], trial["poses"], trial["gpus"]) for trial in trials}) != 1:
    raise ValueError("The two training timing trials used different work or GPU counts")
for trial in trials:
    print(f'{trial["backend"]}: {trial["seconds"]:.1f}s, {trial["poses"]} poses, '
          f'{trial["parameter_elements"]} trainable elements', file=sys.stderr)
print(min(trials, key=lambda trial: trial["seconds"])["backend"])
PY
)
output=$work/benchmarks/$winner
checkpoint=${3:-$output/epoch01-half.pt}
if [[ ! -s "$checkpoint" || $(dirname "$checkpoint") != "$output" ]]; then
    printf 'Cannot resume from checkpoint %s\n' "$checkpoint" >&2
    exit 1
fi
printf '%s Resuming %s full-head PAE training to epoch %s.\n' "$(date -Is)" "$winner" "$epochs"
if [[ -n ${SABDAB_NATIVE_FULL_TRAIN_EVAL_EPOCHS:-} ]]; then
    IFS=, read -r -a full_train_epochs <<<"$SABDAB_NATIVE_FULL_TRAIN_EVAL_EPOCHS"
    run+=(--full-train-eval-epochs "${full_train_epochs[@]}")
fi
exec "${run[@]}" --backend "$winner" --output "$output" --resume "$checkpoint"
