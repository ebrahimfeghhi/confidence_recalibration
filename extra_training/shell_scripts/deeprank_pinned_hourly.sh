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
# THIS STILL COVERS ONLY ARM 1's FIVE POSES, 200-204, DELIBERATELY. The fill adds ten more per
# train unit (205-214, partition A) plus fifteen for every unit of B, C and val83, and a DeepRank
# graph is built per pose -- so widening --samples to 200-214 roughly triples a pass that already
# holds 32 cores continuously, across ~3x the units. That is an eval-cost decision, not a bug fix,
# so it is left for the owner to take: the change is `--extra <dir>:<base>` per pose store and
# `--samples 200-214`, exactly mirroring the table in dockq_pinned_hourly.sh. Until then this loop
# keeps arm 1's cohort complete and Figure 5 stays a 5-pose comparison.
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
  $PY -I run_logging/deeprank_features.py \
    --fold training/fold \
    --extra training/fold/poses_pinned:200 \
    --samples 200-204 --tag pinned \
    --out-dir training/fold/deeprank_features \
    --work-dir $SD/drfeat_pinned_work \
    --jobs 8 --graph-cores 4 2>&1 | tail -3

  $PY -I run_logging/collect_deeprank_scores.py \
    --features-dir training/fold/deeprank_features \
    --out $SD/deeprank_scores_with_pinned.csv 2>&1 | tail -1

  N=$(ls training/fold/deeprank_features/*pinned_graph.hdf5 2>/dev/null | wc -l)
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
