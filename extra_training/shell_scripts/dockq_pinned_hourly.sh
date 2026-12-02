#!/usr/bin/env bash
# DockQ FOR THE PINNED-NOISE POSES, once an hour, beside the GPU job still writing them.
#
# WHY A LOOP. The fill takes ~65 h across five partitions, and a pinned pose is only usable once it
# has BOTH an ipTM (which rediffuse_batch writes in its own loop) and a DockQ (which it does not).
# dockq_poses_extra.py keys what it has already done on (iface, seed, sample) read back from --out,
# so re-running it costs one pass over the npz files and scores only what is new. That makes an
# hourly re-run idempotent rather than duplicative.
#
# THE MASTER NEEDS THIS, not just the figures. merge_all_results.py takes the INNER join of the
# DockQ and ipTM files for a pose set, so a pose with an ipTM and no DockQ is not in
# training/fold/abag_all_results.csv at all. Until this loop covers a pose directory, that
# directory's poses are invisible in the master however complete their generation is.
#
# FIVE STORES, NOT ONE, AND EACH WITH ITS OWN --sample-base. Bringing every in-scope structure to
# 15 pinned poses took five passes into five --out-dir with five different --sample-base, because
# rediffuse_batch skips a unit whose npz already exists and because 15 samples in one batch does
# not fit on the card above ~1,800 tokens. --sample-base is the sample id of pose 0 in each npz and
# MUST match the rediffuse_batch --sample-base that wrote it (each directory's argv_card4.txt
# records its own). Getting it wrong does not fail -- it silently labels one batch's poses as
# another batch's samples, and the join to ipTM then succeeds against the wrong pose.
#
#     dir                              --sample-base   written by
#     training/fold/poses_pinned             200       arm 1,       --nsample 5
#     training/fold/poses_pinned2            205       partition A, --nsample 10
#     training/fold/poses_pinned_b           200       partition B, --nsample 15
#     training/fold/poses_pinned_c1          200       partition C1,--nsample 10
#     training/fold/poses_pinned_c2          210       partition C2,--nsample 5
#     validation/fold/poses_pinned           200       partition V, --nsample 15
#
# The pose COUNT is not configured here: dockq_poses_extra.py reads it from the npz
# (coords.shape[0], line 179) and labels pose i as --sample-base + i, so one setting per directory
# is the whole contract.
#
# A DIRECTORY THAT DOES NOT EXIST YET IS SKIPPED, not an error. The partitions run sequentially, so
# for most of the fill most of these directories are empty or absent; listing them all now means
# the loop picks each one up the hour after it starts filling, with no edit.
#
# LIVENESS IS NOT A HARD-CODED PID ANY MORE. This loop used `[ ! -d /proc/2105191 ]`, the pid of
# arm 1, which is dead -- so the loop was one quiet pass from exiting just as the fill it exists to
# score was starting. shell_scripts/pinned_generation_live.sh asks the filesystem instead: the
# chain driver's pid file, or a live pid in any pinned out-dir's rediffuse lock. That survives the
# five-partition handover and a partition resumed by hand, neither of which a pid can.
#
# Workers: 48 is dockq_poses_extra.py's own enforced ceiling, inside the 90-core budget. With six
# stores a pass is longer than the ~14 min it was with one, so it can now overlap the DeepRank
# pass's continuous 32 -- 80 of 90 combined, which still fits, which is why the stores are scored
# sequentially rather than in parallel.
set -u
cd "$(dirname "$0")/.."
PY=/home/ebrahim/Protenix/.venv/bin/python
SCRATCH=${SCRATCH:-/tmp/dockq_pinned}

# dir | sample-base | fold | refs | pool-csv | results | scratch tag
STORES="
training/fold/poses_pinned|200|training/fold|training/refs|training/combined/pool.csv|training/fold/results_with_trunks.csv|train
training/fold/poses_pinned2|205|training/fold|training/refs|training/combined/pool.csv|training/fold/results_with_trunks.csv|train_a
training/fold/poses_pinned_b|200|training/fold|training/refs|training/combined/pool.csv|training/fold/results_with_trunks.csv|train_b
training/fold/poses_pinned_c1|200|training/fold|training/refs|training/combined/pool.csv|training/fold/results_with_trunks.csv|train_c1
training/fold/poses_pinned_c2|210|training/fold|training/refs|training/combined/pool.csv|training/fold/results_with_trunks.csv|train_c2
validation/fold/poses_pinned|200|validation/fold|validation/refs|validation/fold/pool.csv|validation/fold/results.csv|val
"
# --results IS val's results.csv, NOT results_with_trunks.csv. The val fold has no
# results_with_trunks.csv -- that name is train's -- and the version of this loop that shipped
# tonight named it anyway. It did not fail, because dockq_poses_extra.py opens --results only when
# --verify is non-zero (line 110) and --verify defaults to 0, so the wrong path sat there unread.
# It is corrected rather than left, because the first person to pass --verify would hit it.

while true; do
  echo "=== PASS START $(TZ=America/New_York date '+%-I:%M %p %Z') ==="
  TOTAL_NPZ=0
  TOTAL_ROWS=0
  for S in $STORES; do
    DIR=$(echo "$S" | cut -d'|' -f1); SB=$(echo "$S" | cut -d'|' -f2)
    FOLD=$(echo "$S" | cut -d'|' -f3); REFS=$(echo "$S" | cut -d'|' -f4)
    POOL=$(echo "$S" | cut -d'|' -f5); RES=$(echo "$S" | cut -d'|' -f6)
    TAG=$(echo "$S" | cut -d'|' -f7)
    # No poses yet -> nothing to score. Not an error: the partitions run one at a time.
    ls "$DIR"/*/*.npz >/dev/null 2>&1 || { echo "--- $DIR: no poses yet, skipped"; continue; }
    echo "--- $DIR (--sample-base $SB)"
    $PY -I run_logging/dockq_poses_extra.py \
      --poses-dir "$DIR" --fold "$FOLD" --refs "$REFS" \
      --pool-csv "$POOL" --results "$RES" \
      --sample-base "$SB" --workers 48 --scratch "$SCRATCH/$TAG" \
      --out "$DIR/dockq_pinned.csv" 2>&1 | tail -4
    N=$(ls "$DIR"/*/*.npz 2>/dev/null | wc -l)
    R=$(( $(wc -l < "$DIR/dockq_pinned.csv" 2>/dev/null || echo 1) - 1 ))
    TOTAL_NPZ=$(( TOTAL_NPZ + N )); TOTAL_ROWS=$(( TOTAL_ROWS + R ))
  done
  echo "=== PASS DONE $(TZ=America/New_York date '+%-I:%M %p %Z') | $TOTAL_NPZ unit(s) on disk, $TOTAL_ROWS DockQ row(s) ==="

  # Stop on its own once generation has finished AND a whole pass added nothing new. Both
  # conditions, because a pass can legitimately add nothing while the next partition is still
  # loading its model.
  if ! bash shell_scripts/pinned_generation_live.sh && [ "$TOTAL_ROWS" = "${PREV:-}" ]; then
    echo "generation done and nothing new scored -- exiting"
    break
  fi
  PREV=$TOTAL_ROWS
  sleep 3600
done
