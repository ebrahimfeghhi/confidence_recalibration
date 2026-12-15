# SAbDab2 PAE fine-tuning

The Oxford SAbDab2 v0.3.0 protein-antigen training split has 4,180 reference examples. The 2,000-token generation cap leaves 4,165 examples, 2,500 distinct model inputs, and 12,500 seed bundles. Each bundle contains 30 poses, a lossless compressed trunk, and chain-pair iPTM matrices. The official 822-example test split is reserved for final evaluation.

| Path | What it does |
| --- | --- |
| [prepare/](prepare/) | Verifies prepared paired and unpaired MSAs, audits and normalizes reference chains, and creates Protenix input JSONs. |
| [generation/](generation/) | Folds seed bundles, aligns predicted and reference chains, and publishes the DockQ/iPTM table. |
| [validation/](validation/) | Builds and records a cluster-held-out split within Oxford train. |
| [triangle_lora/](triangle_lora/) | Native PAE training for full-head and triangle LoRA runs, plus uncropped Train and Val evaluations. |
| [train.py](train.py) | Manifest preparation and PyTorch reference tools. |
| [with_training_memory.sh](with_training_memory.sh) | Runs the trainer and its workers inside the Alderaan host-memory budget. |
| [dockq_percentile/](dockq_percentile/) | Records and launches the separate full-head DockQ percentile experiment on the frozen Train and Val cohorts. |
| [ground_truth_itm/](ground_truth_itm/) | Scores cached Train and Val poses with mean, max, and median ground-truth iTM on CPU. |
| [data.py](data.py) | Builds reference-coordinate labels and loads aligned crops from the compressed cache. |
| [dead_ops.py](dead_ops.py), [lean_readouts.py](lean_readouts.py) | Verify the shipped head's ten zero-residual operations and keep only the needed readouts. |

## Inputs

Use the release directory containing `splits_final/`, the prepared SAbDab2 MSA inputs, and `fold_preflight/`. The [generation guide](generation/) explains the CUDA build and the expected scored-cache layout. The pinned native environment is the [Protenix checkout at `bbc26ef9`](https://github.com/ebrahimfeghhi/Protenix/tree/bbc26ef978b95244857b7e7b2eef1b5d01da585a) with the [confidence patch](generation/patches/protenix-confidence.patch). Set `PROTENIX_CHECKOUT` if it is outside `~/Protenix` and use its Python environment.

## Native PAE training

The full-head and triangle LoRA scopes share these defaults.

- Corrected 768-token crops. The reference crop is mapped separately for each pose using its saved OpenStructure chain assignment.
- Plain Adam with coupled weight decay `1e-8`, betas `(0.9, 0.95)`, epsilon `1e-8`, a 20-update warmup, and a gradient norm cap of 25.
- 30 distinct model inputs per full update, one seed per input, and 10 poses from that seed. The 30 poses from each seed are split into three disjoint groups, so each pose appears once per epoch.
- Checkpoints every half epoch. Uncropped Val and fixed random-500 Train evaluations follow each full epoch.

On Alderaan, the training launcher puts the whole job in one systemd scope with a 64 GiB soft host-memory limit and a 200 GiB emergency ceiling. The soft limit keeps streamed trunk archives from accumulating a large file cache charged to the job. These settings apply to the launcher and all its workers.

Run from the repository root with the frozen Train and Val manifest and the random-500 Train cohort. Set `CUDA_VISIBLE_DEVICES` to the assigned devices and `ranks` to their count.

```bash
workflow="$PWD/workflows/sabdab2"
release=/path/to/SAbDab2_v0.3.0
ready="$release/fold_preflight/training_ready"
py="${PROTENIX_CHECKOUT:-$HOME/Protenix}/.venv/bin/python"
run="$ready/native-train/my-new-run"

DOCKQ_RUN_DIR="$run" bash "$workflow/dockq_percentile/prepare_runtime.sh"
LORA_RUN_DIR="$run" bash "$workflow/triangle_lora/build.sh"

export LAYERNORM_TYPE=openfold
bash "$workflow/with_training_memory.sh" "$py" -m torch.distributed.run \
  --standalone --nproc_per_node="$ranks" "$workflow/triangle_lora/train_triangles.py" \
  --scope full-head --workflow "$run/runtime-pose-crop-v1/workflows/sabdab2" \
  --manifest "$ready/first-run/manifest.json" \
  --train-cohort "$ready/native-train/train-eval-random500.json" \
  --shipped "$HOME/checkpoint/protenix-v2.pt" \
  --native-bundle "$release/fold_preflight/cuda_weights/af3am-protenix2" \
  --library "$run/libcuda_triangle_lora.so" --output "$run/checkpoints"
```

Use `--scope triangle-lora` for the adapter arm. See the [native training guide](triangle_lora/) for the trainable parameters and peak learning rates for each scope. The uncropped CSVs contain per-pose PAE, DockQ, and iPTM on the mapped chain pair. Resume from a saved checkpoint with `--resume` using the same input files and scope.
