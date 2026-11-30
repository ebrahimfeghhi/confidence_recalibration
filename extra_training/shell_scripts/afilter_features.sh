#!/bin/bash
# AFilter's Rosetta interface features for all 15 poses, train then val83, 80 cores.
# Derived from training/fold/deeprank_features_argv.txt so a pose scored here is the pose
# DeepRank was shown: same --fold/--roles/--results, same --extra DIR:BASE pairs, same samples.
# Samples 110-114 (poses_extra3) are still generating on card 4 and get their own batch later.
cd /home/ebrahim/confidence_recalibration/extra_training || exit 1
P=training/runs/afilter/.venv/bin/python
S=0-4,100-104,105-109
echo "=== TRAIN start $(TZ=America/New_York date '+%-I:%M %p %Z') ==="
$P -I run_logging/afilter_features.py \
  --fold training/fold \
  --extra training/fold/poses_extra:100 \
  --extra training/fold/poses_extra2:105 \
  --samples $S --tag p15 \
  --out-dir training/fold/afilter_features \
  --jobs 64 --report-every 25
echo "=== VAL start $(TZ=America/New_York date '+%-I:%M %p %Z') ==="
$P -I run_logging/afilter_features.py \
  --fold validation/fold \
  --roles validation/fold/chain_roles_all83.csv \
  --results validation/fold/results.csv \
  --extra validation/fold/poses_extra:100 \
  --extra validation/fold/poses_extra2:105 \
  --samples $S --tag p15 \
  --out-dir validation/fold/afilter_features \
  --jobs 64 --report-every 25
echo "=== DONE $(TZ=America/New_York date '+%-I:%M %p %Z') ==="
