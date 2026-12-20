# SAbDab2 PAE fine-tuning

[All SAbDab2 Train/Val experiments and results](../../results/sabdab2/README.md)

The Oxford SAbDab2 v0.3.0 protein-antigen training split has 4,180 reference examples. The 2,000-token generation cap leaves 4,165 examples, 2,500 distinct model inputs, and 12,500 seed bundles. Each bundle contains 30 poses, a lossless compressed trunk, and chain-pair iPTM matrices. The official 822-example test split is reserved for final evaluation.

| Path | What it does |
| --- | --- |
| [prepare/](prepare/) | Verifies prepared paired and unpaired MSAs, audits and normalizes reference chains, and creates Protenix input JSONs. |
| [generation/](generation/) | Folds seed bundles, aligns predicted and reference chains, and publishes the DockQ/iPTM table. |
| [validation/](validation/) | Builds and records a cluster-held-out split within Oxford train. |
| [train.py](train.py) | Freezes the manifest, trains the confidence head, and evaluates uncropped poses. |
| [with_training_memory.sh](with_training_memory.sh) | Runs the trainer and its workers inside the Alderaan host-memory budget. |
| [dockq_percentile/](dockq_percentile/) | Records and launches the separate full-head DockQ percentile experiment on the frozen Train and Val cohorts. |
| [ground_truth_itm/](ground_truth_itm/) | Scores cached Train and Val poses with mean, max, and median ground-truth iTM on CPU. |
| [data.py](data.py) | Builds reference-coordinate labels and loads aligned crops from the compressed cache. |
| [dead_ops.py](dead_ops.py), [lean_readouts.py](lean_readouts.py) | Verify the shipped head's ten zero-residual operations and keep only the needed readouts. |

## Inputs

Use the release directory containing `splits_final/`, the prepared SAbDab2 MSA inputs, and `fold_preflight/`. The [generation guide](generation/) explains the CUDA build and the expected scored-cache layout. The pinned native environment is the [Protenix checkout at `bbc26ef9`](https://github.com/ebrahimfeghhi/Protenix/tree/bbc26ef978b95244857b7e7b2eef1b5d01da585a) with the [confidence patch](generation/patches/protenix-confidence.patch). Set `PROTENIX_CHECKOUT` if it is outside `~/Protenix` and use its Python environment.

## Train

On Alderaan, the training launcher puts the whole job in one systemd scope with a 64 GiB soft host-memory limit and a 200 GiB emergency ceiling. The soft limit keeps streamed trunk archives from accumulating a large file cache charged to the job. These settings apply to the launcher and all its workers.

Run from the repository root. Fill in the release and assigned GPU indices for your environment.

```bash
workflow="$PWD/workflows/sabdab2"
release=/path/to/SAbDab2_v0.3.0
ready="$release/fold_preflight/training_ready"
py="${PROTENIX_CHECKOUT:-$HOME/Protenix}/.venv/bin/python"
checkpoint=/path/to/protenix-v2.pt

# Build labels when setting up a new release directory.
"$py" "$workflow/data.py" "$release" "$ready/labels" --workers 3

# Use the approved list of validation PDBs. The checked-in draft has 502 examples.
"$py" "$workflow/train.py" freeze --release "$release" --labels "$ready/labels"   --val-pdbs "$workflow/validation/val-pdbs.txt" --manifest "$ready/run_manifest.json"

export LAYERNORM_TYPE=openfold
# Set CUDA_VISIBLE_DEVICES to three or four assigned cards and ranks to their count.
bash "$workflow/with_training_memory.sh" "$py" -m torch.distributed.run \
  --standalone --nproc_per_node="$ranks" "$workflow/train.py" train \
  --manifest "$ready/run_manifest.json" --checkpoint "$checkpoint" --output "$ready/run"
```

The trainer starts from the shipped head and updates the two pose-distance projections, PAE LayerNorm, and PAE readout. It uses standard PAE cross-entropy and AdamW at 0.001. One full epoch visits all five seeds and all 30 poses per seed for every training example. Four seeds use 256-token interface crops. One rotating seed uses up to 768 tokens, or the full input when shorter. The defaults are 20 full epochs and uncropped validation every two epochs.

Each epoch saves a checkpoint. Validation writes `val_epochNN.csv` with per-pose PAE, DockQ, and iPTM on the mapped chain pair. Resume with the same manifest, shipped checkpoint, crop limit, and output directory. The job can resume on three or four GPUs. Pass `--val-every 1` if the next segment should validate every epoch.
