#!/bin/bash
# DeepRank-Ab ON THE PINNED POSES, hourly, so Figure 5's cohort grows with generation.
#
# WHY A LOOP. Figure 5 compares ipTM and DeepRank-Ab on the interfaces BOTH cover, and
# DeepRank is the binding constraint: 156 interfaces against ipTM's 307, purely because the
# feature pass ran once while generation was a third done. deeprank_features.py returns
# without writing a graph for a case whose poses do not exist yet, and skips a case whose
# graph it already has, so re-running it costs one pass over the case list and picks up
# exactly what generation has added since.
#
# OFFSET BY 30 MINUTES from dockq_pinned_hourly.sh. That pass bursts to 48 cores for ~14 min
# on the hour; this one holds 32 continuously. Running them on the same schedule would peak at
# 80 against a 90-core budget with nothing left for anything else. The DockQ pass now covers six
# pose stores instead of one, so it runs longer and the two CAN overlap -- 48 + 32 = 80 of 90,
# which still fits, so the offset is a preference rather than a constraint.
#
# --extra BASE must be 200, matching rediffuse_batch --sample-base for this batch. Wrong, and
# the pinned poses are silently labelled as another batch's samples.
#
# THIS COVERS ALL FIFTEEN PINNED POSES, 200-214. The fill adds ten more per
# train unit (205-214, partition A) plus fifteen for every unit of B, C and val83, and a DeepRank
# graph is built per pose -- so widening --samples to 200-214 roughly tripled a pass that already
# held 32 cores continuously. TAKEN: the owner asked for ipTM and DeepRank on the full 15-pose
# set, so this loop now covers 200-214 across all six pose stores under --tag pinned15. The
# previous 5-pose graphs (*pinned_graph.hdf5) are left on disk and still back the 5-pose figures
# until the 15-pose set is complete.
#
# LIVENESS IS NOT A HARD-CODED PID ANY MORE. This loop used `[ ! -d /proc/2105191 ]`, the pid of
# arm 1, which is dead -- so it was one quiet pass from exiting. See
# shell_scripts/pinned_generation_live.sh for what replaced it and why a pid cannot work here.
set -u
cd "$(dirname "$0")/.."
PY=/home/ebrahim/Protenix/.venv/bin/python
SD=/tmp/claude-1004/-home-ebrahim-confidence-recalibration/d68d923a-c929-4ce4-bdef-d5300b0cc024/scratchpad

sleep 1800        # land on the half hour, away from the DockQ pass
while true; do
  echo "=== PASS START $(TZ=America/New_York date '+%-I:%M %p %Z') ==="
  # ALL FIFTEEN PINNED POSES, not the first five. The owner took the cost decision the header
  # describes. Every pose store gets its own --extra DIR:BASE because the base is what labels a
  # pose: get it wrong and the poses are silently filed as another batch's samples.
  #
  # THE TAG HAD TO CHANGE. deeprank_features returns "cached" when <pdb>_<ag>__<tag>_graph.hdf5
  # exists and covers the seeds -- keyed on SEEDS, not on samples -- so reusing --tag pinned
  # would have reported every case cached and added not one of the ten new poses. pinned15 is a
  # new keyspace; the old *pinned_graph.hdf5 files stay on disk untouched and still serve the
  # 5-pose figures until the 15-pose set is complete.
  $PY -I run_logging/deeprank_features.py \
    --fold training/fold \
    --extra training/fold/poses_pinned:200 \
    --extra training/fold/poses_pinned2:205 \
    --extra training/fold/poses_pinned_b:200 \
    --extra training/fold/poses_pinned_c1:200 \
    --extra training/fold/poses_pinned_c2:210 \
    --samples 200-214 --tag pinned15 \
    --out-dir training/fold/deeprank_features \
    --work-dir $SD/drfeat_pinned_work \
    --jobs 8 --graph-cores 4 2>&1 | tail -3

  # VAL83 IS A SEPARATE --fold, so it cannot ride along in the call above: deeprank_features
  # resolves trunks and references under --fold, and val's live under validation/fold. Skipped
  # silently while partition V has produced nothing, rather than failing a pass every hour.
  if [ -n "$(ls validation/fold/poses_pinned/*/*.npz 2>/dev/null | head -1)" ]; then
    $PY -I run_logging/deeprank_features.py \
      --fold validation/fold \
      --extra validation/fold/poses_pinned:200 \
      --samples 200-214 --tag pinned15 \
      --out-dir training/fold/deeprank_features \
      --work-dir $SD/drfeat_pinned_work \
      --jobs 8 --graph-cores 4 2>&1 | tail -3
  fi

  # --prefer-tag pinned15 IS REQUIRED HERE, and its absence silently stalled this loop for three
  # passes. collect_deeprank_scores treats batch tags as a partition of the sample ids, which the
  # header's decision deliberately breaks: pinned15 covers 200-214 while the old pinned graphs
  # cover 200-204 and are kept on disk to serve the 5-pose figures. Every pass therefore built its
  # graphs, reached the collect, hit `STOP: ('10fj','C',500004,204) appears in batch pinned15 and
  # pinned` and wrote no scores -- the features advanced and the score table did not, which no
  # counter in this log distinguishes from a quiet pass. MEASURED before choosing the winner: the
  # two tags agree on all 39,296 shared poses (max |diff| 1e-06, 39,293 bit-identical) and
  # pinned15 is a strict superset, so preferring it loses nothing.
  $PY -I run_logging/collect_deeprank_scores.py \
    --features-dir training/fold/deeprank_features \
    --prefer-tag pinned15 \
    --out $SD/deeprank_scores_with_pinned.csv 2>&1 | tail -1

  N=$(ls training/fold/deeprank_features/*pinned15_graph.hdf5 2>/dev/null | wc -l)
  echo "=== PASS DONE $(TZ=America/New_York date '+%-I:%M %p %Z') | $N pinned case(s) scored ==="
  # ONLY EXIT CODE 1 MEANS "FINISHED" -- see the same guard in dockq_pinned_hourly.sh. Code 2 is
  # "could not tell" and must not stop the loop.
  bash shell_scripts/pinned_generation_live.sh
  LIVE=$?
  if [ "$LIVE" = 1 ] && [ "$N" = "${PREV:-}" ]; then
    echo "generation done and nothing new scored -- exiting"
    break
  fi
  [ "$LIVE" -gt 1 ] && echo "WARNING: liveness check returned $LIVE (could not tell) -- continuing"
  PREV=$N
  sleep 3600
done
