#!/bin/bash
# DockQ's THREE COMPONENTS for the regenerated poses, so "what varies within a seed" can be
# asked of fnat, iRMSD and LRMSD separately instead of only of the scalar they combine into.
#
# WHY A SEPARATE PASS AND A SEPARATE CSV. The hourly pinned pass appends to a csv whose header
# was written without these columns; widening its rows mid-file would corrupt it. So the
# components are opt-in (--with-components) and land in their own file. The hourly pass is
# byte-identical in behaviour and is deliberately NOT touched.
#
# IDEMPOTENT. dockq_poses_extra.py keys finished work on (iface, seed, sample) read back from
# --out, so re-running costs one pass over the npz units and scores only what is missing. Safe
# to kill and restart, and safe to restart at a larger --workers once the hourly loops exit.
#
# CORES. 8 workers. The hourly DockQ pass peaks at 48 and the hourly DeepRank pass holds 32,
# which is 80 of the 90 this box allows us; 8 keeps the peak at 88.
set -u
cd /home/ebrahim/confidence_recalibration/extra_training || exit 1
P=/home/ebrahim/Protenix/.venv/bin/python
OUT=training/fold/dockq_components.csv
W=${W:-8}

for spec in "training/fold/poses_extra 100" \
            "training/fold/poses_extra2 105" \
            "validation/fold/poses_extra 100" \
            "validation/fold/poses_extra2 105"; do
  set -- $spec
  dir=$1; base=$2
  [ -d "$dir" ] || { echo "== skip $dir (absent)"; continue; }
  echo "== $(TZ=America/New_York date '+%-I:%M %p %Z')  $dir  sample-base $base  workers $W"
  $P -I run_logging/dockq_poses_extra.py \
      --poses-dir "$dir" --sample-base "$base" \
      --workers "$W" --with-components \
      --scratch /tmp/dockq_components --out "$OUT" 2>&1 | tail -4
done
echo "== DONE $(TZ=America/New_York date '+%-I:%M %p %Z')  rows: $(( $(wc -l < $OUT) - 1 ))"
