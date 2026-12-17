# SAbDab2 pose-only Train and Val waves through 30 seeds

The original 15-seed Train campaign completes first. Its scorer and generator
stay untouched while the combined inventory is prepared. The extension uses
the frozen manifest from the original five-seed Train/Val bank. It excludes
the official Test set. No reranker or confidence training is launched.

| Stage | Train seeds | Val seeds | New seed bundles |
| --- | ---: | ---: | ---: |
| Original Train wave 2 | 15 | 5 | 10,675 |
| Val catch-up 1 | 15 | 10 | 1,820 |
| Val catch-up 2 | 15 | 15 | 1,820 |
| Joint wave 3 | 20 | 20 | 12,495 |
| Joint wave 4 | 25 | 25 | 12,495 |
| Joint wave 5 | 30 | 30 | 12,495 |

Final coverage: 2,135 Train inputs, 364 Val inputs, 900 uncropped poses
per input (2,249,100 distinct coordinates), and 7,719,300 reference-interface
score rows. Each stage validates the exact new input/seed keys and the
expected Train/Val row counts before opening the next stage.

## Data and launch

The existing fold path retains the pose-only CUDA exporter (ten trunk passes,
200 diffusion steps, 30 samples) and the same joint OpenStructure chain
assignment and matching chain-pair iPTM. Each new archive contains its 30
mmCIF members only. New archives use lossless zstd level 12; a six-archive
probe measured 79.3% of the level-1 size and about 0.38 s per compression.
The combined master `sabdab2_train_val_master.csv` replaces the previous
Train-only master after its Wave 2 receipt. It includes a `split` column and
the existing interface score, chain mapping, archive and member fields.

`pose_dataset.py` is the existing pose-only backend; its import and fold/score
code are reused directly. `extend_pose_dataset.py` contains the staging,
combined publication, and new-wave schedule. `reclaim_archives.py` only drops
clean inactive file pages from verified-duration, owner-owned pose and trunk
archive files. It preserves data on disk.

The active copies live under the release's `fold_preflight/train_pose15/`.
Prepare the new inventory without editing the live original campaign:

```bash
export POSE_WAVE_RUN="$SABDAB2_RELEASE/fold_preflight/train_pose15"
export PROTENIX_PYTHON="$HOME/Protenix/.venv/bin/python"
"$PROTENIX_PYTHON" "$POSE_WAVE_RUN/extend_pose_dataset.py" prepare
bash "$POSE_WAVE_RUN/launch_extension.sh" HOLDER3 HOLDER4 HOLDER7
```

The extension waits for the original `sabdab2-pose15-waves.service` to exit
with its verified Wave 2 receipt. It then acquires the same campaign lock,
validates the three existing GPU holders and starts Val catch-up. The
scope uses the prior 44-core allocation and checks aggregate account CPU,
RAM and disk headroom. A 100 GB disk-quota reserve applies to every fold and
publication. An incomplete wave is retried once before refusing later waves.
