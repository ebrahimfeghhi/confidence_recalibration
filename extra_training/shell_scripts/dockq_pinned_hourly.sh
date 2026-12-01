#!/usr/bin/env bash
# DockQ FOR THE PINNED-NOISE POSES, once an hour, beside the GPU job still writing them.
#
# WHY A LOOP. The generation run takes ~30 h, and the pinned seed-scaling curve is only
# drawable on units whose poses exist AND are scored. dockq_poses_extra.py keys what it has
# already done on (iface, seed, sample) read back from --out, so re-running it costs one pass
# over the npz files and scores only what is new. That makes an hourly re-run safe and
# idempotent rather than duplicative.
#
# --sample-base 200 MATTERS. It is the sample id of pose 0 in each npz and must match
# rediffuse_batch's --sample-base for this batch (see training/fold/poses_pinned/argv_card4.txt).
# Getting it wrong silently labels the pinned poses as some other batch's samples.
#
# Workers: 48 is dockq_poses_extra.py's own enforced ceiling, inside the 90-core budget.
set -u
cd "$(dirname "$0")/.."
PY=/home/ebrahim/Protenix/.venv/bin/python
SCRATCH=${SCRATCH:-/tmp/dockq_pinned}

while true; do
  echo "=== PASS START $(TZ=America/New_York date '+%-I:%M %p %Z') ==="

  $PY -I run_logging/dockq_poses_extra.py \
    --poses-dir training/fold/poses_pinned --fold training/fold --refs training/refs \
    --pool-csv training/combined/pool.csv --results training/fold/results_with_trunks.csv \
    --sample-base 200 --workers 48 --scratch "$SCRATCH/train" \
    --out training/fold/poses_pinned/dockq_pinned.csv 2>&1 | tail -4

  # val83 has not started generating yet; score it only once poses appear.
  if ls validation/fold/poses_pinned/*/*.npz >/dev/null 2>&1; then
    $PY -I run_logging/dockq_poses_extra.py \
      --poses-dir validation/fold/poses_pinned --fold validation/fold --refs validation/refs \
      --pool-csv validation/fold/pool.csv --results validation/fold/results_with_trunks.csv \
      --sample-base 200 --workers 48 --scratch "$SCRATCH/val" \
      --out validation/fold/poses_pinned/dockq_pinned.csv 2>&1 | tail -4
  fi

  TR=$(ls training/fold/poses_pinned/*/*.npz 2>/dev/null | wc -l)
  ROWS=$(( $(wc -l < training/fold/poses_pinned/dockq_pinned.csv 2>/dev/null || echo 1) - 1 ))
  echo "=== PASS DONE $(TZ=America/New_York date '+%-I:%M %p %Z') | $TR train unit(s) on disk, $ROWS DockQ row(s) ==="

  # Stop on its own once generation has finished and a whole pass added nothing new.
  if [ ! -d /proc/2105191 ] && [ "$ROWS" = "${PREV:-}" ]; then
    echo "generation done and nothing new scored -- exiting"
    break
  fi
  PREV=$ROWS
  sleep 3600
done
