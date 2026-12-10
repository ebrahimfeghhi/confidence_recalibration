# Generate and score the fixed pose bank

| Path | What it does |
| --- | --- |
| [generate.py](generate.py) | Plans the five seeds, runs one fold worker per assigned GPU, and launches CPU scoring workers. |
| [cuda_training_cache.py](cuda_training_cache.py) | Packs native Protenix features and exports the CUDA trunk, all 30 poses, and chain-pair iPTM matrices. |
| [score_cuda_poses.py](score_cuda_poses.py), [ost_dockq.py](ost_dockq.py) | Use OpenStructure to score interfaces and assign chains for each pose. |
| [publish_interface_scores.py](publish_interface_scores.py) | Verifies bundle coverage and mappings and publishes the master score table. |
| [trunk_archive_shuffle.c](trunk_archive_shuffle.c) | Applies the reversible byte rearrangement used before Zstandard compression. |
| [gpu_hold.py](gpu_hold.py) | Starts an identifiable small CUDA memory holder for an assigned card. |
| [run_scope.json](run_scope.json) | Records the 2,000-token input cap for this run. |
| [patches/](patches/) | Records local changes to the pinned CUDA and native Protenix sources. |

## Environment

Set `SABDAB2_RELEASE` to the Oxford release directory. Generation reads model input JSONs from `fold_preflight/msa_only_jobs/` and references from `fold_preflight/scoring_references/`. It writes under `fold_preflight/train_generation/`. Model weights, MMseqs2 databases, and generated bundles live outside Git.

Build [ColabFold-CUDA `d136a12e`](https://github.com/sokrypton/colabfold-cuda/tree/d136a12e8f5b71f02815318601f29fe069fb5177) with its C++ submodule and the [CUDA export patch](patches/colabfold-cuda.patch). Put `cf-af3` under `fold_preflight/colabfold-cuda-trainer/` and the Protenix-v2 INT8 weights under `fold_preflight/cuda_weights/af3am-protenix2/`. Apply the [unknown-residue patch](patches/colabfold-cpp.patch) in the C++ submodule at [`cd05bd71`](https://github.com/sokrypton/colabfold-cpp/tree/cd05bd71cca14d4fab052dec3e3ab5e540d93b1d) and build its `af3-featurise` binary. Pass that binary to generation with `--featuriser`. The native Protenix environment supplies the MSA features. The CCD is read from `~/common/components.cif`. Set `OST_BIN` and `OST_LIB` for the OpenStructure environment if it differs from the Alderaan setup.

```bash
g="$PWD/workflows/sabdab2/generation"
export SABDAB2_RELEASE=/path/to/SAbDab2_v0.3.0
gen="$SABDAB2_RELEASE/fold_preflight/train_generation"
mkdir -p "$gen"
cp -n "$g/run_scope.json" "$gen/run_scope.json"
cc -O3 "$g/trunk_archive_shuffle.c" -o "$gen/trunk_archive_shuffle"
python3 "$g/generate.py" plan
```

Use one fold worker per assigned card. For this run, pass `--gpu-memory-gb 90 --prioritize-above-tokens 1618 --keep-going` and the patched featuriser path. If that GPU has a holder, pass its verified PID with `--holder-pid`.

```bash
python3 -u "$g/generate.py" fold --gpu "$card" --gpu-memory-gb 90   --prioritize-above-tokens 1618 --keep-going --featuriser "$featuriser"
python3 -u "$g/generate.py" score --ost-cpus "$cpu_pair" --follow
python3 -u "$g/publish_interface_scores.py"
```

Run the scorer on assigned CPU pairs and run one publisher. Each bundle uses 10 trunk passes and 200 diffusion steps. Scoring uses the chain mapping for the individual pose. Sequence-equivalent chains use a one-to-one assignment that maximizes total DockQ across native interfaces. The publisher verifies that iPTM comes from the same predicted pair. Rows without native contact retain their identity and have empty score fields.

The master table is `$gen/sabdab2_train_interface_scores.csv`. It combines the scored pose bundles for all eligible SAbDab2 development examples. The split manifests assign those examples to Train or Val. The published Test set is separate. Individual paper figures use the inputs listed in the [paper guide](../../paper/).
