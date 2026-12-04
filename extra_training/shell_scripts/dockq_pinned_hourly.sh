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
#     training/fold/poses_extra3             110       free-noise batch 110-114, --nsample 5
#     validation/fold/poses_extra3           110       free-noise batch 110-114, --nsample 5
#
# POSES_EXTRA3 IS NOT PINNED, and it is here because of the same inner join this file's header
# describes, not because it belongs to the pinned fill. It is the free-noise 110-114 batch, 6,721
# train units with 65,890 ipTM rows in results_extra.csv and NO DockQ store at all -- so
# merge_all_results.py, whose REGEN_SOURCES already names
# training/fold/poses_extra3/dockq_extra.csv, found the file missing and every one of those poses
# was absent from the master while generation reported itself complete. Exactly the failure the
# header warns about, in a directory nothing was scoring. The val half has produced nothing yet
# and is skipped by the `ls` guard until it does.
#
# HENCE AN OUT-FILE FIELD. The pinned stores write dockq_pinned.csv; the regen stores are read by
# merge_all_results.py under the name dockq_extra.csv. The name is not cosmetic -- the merge
# globs for one specific basename per source -- so it is a column in the table rather than
# hard-coded in the --out line.
#
# --nsample 15 IS LOAD-BEARING AND WAS THE BUG IN THE FIRST VERSION OF THIS FILE. The pose count
# is NOT read from the npz alone: dockq_poses_extra.py:179-180 is
#
#     n_i = len(cifs) if a.originals else coords.shape[0]
#     for i in range(min(int(a.nsample), n_i)):
#
# -- a min(), not n_i -- and --nsample defaults to 5. Omitting it, as the first version of this
# loop did, scores only the first five poses of every npz: 210-214 of partition A, 205-214 of B
# and of val83, 205-209 of C1. About 48,000 of the fill's ~122,000 pinned poses would have had an
# ipTM and no DockQ, and because merge_all_results.py takes the INNER join they would have been
# absent from the master while the fill reported itself complete. 15 is safe for every store
# because the min() clamps down to each npz's real count (5, 10 or 15).
#
# BACKFILLING IS FREE. Nothing already written is wrong, only truncated, and the idempotence key
# is (iface, seed, sample) read back from --out (dockq_poses_extra.py:205), so the next pass scores
# the missing ids and duplicates nothing.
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
# || exit, NOT a bare cd. Without it a failed cd leaves the loop in the wrong directory, every
# store skips as "no poses yet", TOTAL_ROWS sticks at 0 and the liveness call fails -- which,
# before the exit-code split below, read as "generation finished" and stopped the loop.
cd "$(dirname "$0")/.." || exit 1
PY=/home/ebrahim/Protenix/.venv/bin/python
SCRATCH=${SCRATCH:-/tmp/dockq_pinned}
# ONLY and ONCE exist so a store added to the table can be scored NOW without restarting the
# hourly loop that is already running. A running bash holds an open fd on this file and keeps
# executing the body it has already parsed, so editing the table does not reach the live loop --
# it reaches the next launch. Rather than hand-type the argv below a second time (which is how the
# --nsample bug got in), run this same file with ONLY=<substring> ONCE=1: same argv, same table,
# one pass, no sleep. WORKERS exists for the same reason -- a one-shot run beside the live loop
# has to fit the core budget the loop is already spending, so it can ask for fewer than 48.
ONLY=${ONLY:-}
ONCE=${ONCE:-0}
WORKERS=${WORKERS:-48}

# dir | sample-base | fold | refs | pool-csv | results | scratch tag | out basename
STORES="
training/fold/poses_pinned|200|training/fold|training/refs|training/combined/pool.csv|training/fold/results_with_trunks.csv|train|dockq_pinned.csv
training/fold/poses_pinned2|205|training/fold|training/refs|training/combined/pool.csv|training/fold/results_with_trunks.csv|train_a|dockq_pinned.csv
training/fold/poses_pinned_b|200|training/fold|training/refs|training/combined/pool.csv|training/fold/results_with_trunks.csv|train_b|dockq_pinned.csv
training/fold/poses_pinned_c1|200|training/fold|training/refs|training/combined/pool.csv|training/fold/results_with_trunks.csv|train_c1|dockq_pinned.csv
training/fold/poses_pinned_c2|210|training/fold|training/refs|training/combined/pool.csv|training/fold/results_with_trunks.csv|train_c2|dockq_pinned.csv
validation/fold/poses_pinned|200|validation/fold|validation/refs|validation/fold/pool.csv|validation/fold/results.csv|val|dockq_pinned.csv
training/fold/poses_extra3|110|training/fold|training/refs|training/combined/pool.csv|training/fold/results_with_trunks.csv|train_x3|dockq_extra.csv
validation/fold/poses_extra3|110|validation/fold|validation/refs|validation/fold/pool.csv|validation/fold/results.csv|val_x3|dockq_extra.csv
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
    TAG=$(echo "$S" | cut -d'|' -f7); OUT=$(echo "$S" | cut -d'|' -f8)
    # ONLY filters by substring of the directory, so ONLY=poses_extra3 takes both its halves.
    case "$DIR" in *"$ONLY"*) ;; *) continue ;; esac
    # No poses yet -> nothing to score. Not an error: the partitions run one at a time.
    ls "$DIR"/*/*.npz >/dev/null 2>&1 || { echo "--- $DIR: no poses yet, skipped"; continue; }
    echo "--- $DIR (--sample-base $SB)"
    $PY -I run_logging/dockq_poses_extra.py \
      --poses-dir "$DIR" --fold "$FOLD" --refs "$REFS" \
      --pool-csv "$POOL" --results "$RES" \
      --sample-base "$SB" --nsample 15 --workers "$WORKERS" --scratch "$SCRATCH/$TAG" \
      --out "$DIR/$OUT" 2>&1 | tail -4
    N=$(ls "$DIR"/*/*.npz 2>/dev/null | wc -l)
    R=$(( $(wc -l < "$DIR/$OUT" 2>/dev/null || echo 1) - 1 ))
    TOTAL_NPZ=$(( TOTAL_NPZ + N )); TOTAL_ROWS=$(( TOTAL_ROWS + R ))
  done
  echo "=== PASS DONE $(TZ=America/New_York date '+%-I:%M %p %Z') | $TOTAL_NPZ unit(s) on disk, $TOTAL_ROWS DockQ row(s) ==="

  # Stop on its own once generation has finished AND a whole pass added nothing new. Both
  # conditions, because a pass can legitimately add nothing while the next partition is still
  # loading its model.
  #
  # ONLY EXIT CODE 1 MEANS "FINISHED". `! cmd` would treat every non-zero the same, so a missing
  # or broken pinned_generation_live.sh (127, 2, a bad cd) would stop this loop mid-fill. Code 2
  # is "could not tell" and keeps scoring, which is the safe direction: a loop that runs too long
  # costs a no-op scan an hour, one that stops too early costs the master its DockQ rows.
  # ONCE=1 stops here, BEFORE the liveness call and the sleep: a one-shot pass has no business
  # deciding whether the fill is finished, and nothing should wait an hour for it.
  [ "$ONCE" = 1 ] && { echo "ONCE=1 -- single pass done"; break; }
  bash shell_scripts/pinned_generation_live.sh
  LIVE=$?
  if [ "$LIVE" = 1 ] && [ "$TOTAL_ROWS" = "${PREV:-}" ]; then
    echo "generation done and nothing new scored -- exiting"
    break
  fi
  [ "$LIVE" -gt 1 ] && echo "WARNING: liveness check returned $LIVE (could not tell) -- continuing"
  PREV=$TOTAL_ROWS
  sleep 3600
done
