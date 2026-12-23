#!/bin/bash
# DeepRank-Ab for the ANTIGEN COPIES THAT NEVER HAD A CASE. Argv copied from
# training/fold/deeprank_features_argv.txt, with --extra/--samples for the second batch added so
# both halves of the free axis are covered; nothing else is retyped.
#
# WHY. enumerate_cases keyed a case on the canonical antigen of a surviving interface, so a
# structure whose reference names one antigen copy got one case -- while DockQ lays the model over
# whichever copy fits each pose, which is routinely the other one. 9md4 names ref J (model D) and
# only 9md4_D was ever built, but DockQ assigns 155 of 225 9md4_JK poses and 182 of 225 9md4_JL
# poses to model C, a chain that is not even present in the D ensemble. 992 grid rows across 4
# structures have no DeepRank score under any key as a result, and they are the GOOD poses --
# median DockQ 0.437, 49% at DockQ >= 0.49. Verified geometrically on 8zyx seed 500002 sample 0
# (DockQ 0.870): 549 atom pairs under 5 A from the antibody to copy D, ZERO to copy C, and only
# the C case existed.
#
# THE FIX IS IN enumerate_cases, not here: it now emits a case for every model chain carrying an
# ag* role. This script just runs the pass that builds the backlog -- 7 of 644 antigen chains in
# this cohort (8vgm_D, 8zyx_D, 9md4_C, 9o4o_C, 8vy9_D, 8jgb_D, 8vr9_D), of which the first four
# are the ones with grid rows waiting.
#
# EVERY OTHER CASE REPORTS CACHED. deeprank_features returns without work when
# <pdb>_<ag>__<tag>_graph.hdf5 exists and covers the seeds, and the existing case keys and rows
# are unchanged by the fix, so this pass does real work only on the 7 new ones.
#
# TRAIN ONLY: all four structures with waiting rows are train, and the val fold's cases are built
# from its own roles file by a separate invocation that is unaffected.
#
# --jobs 8 --graph-cores 4 is 32 cores, matching the reference argv. Measured before launch: 21
# cores in use by this user against a 90-core budget.
set -u
cd "$(dirname "$0")/.." || exit 1
P=/home/ebrahim/Protenix/.venv/bin/python
W=/tmp/claude-1004/-home-ebrahim-confidence-recalibration/d68d923a-c929-4ce4-bdef-d5300b0cc024/scratchpad/drfeat_work
echo "=== BATCH 0-4,100-104 start $(TZ=America/New_York date '+%-I:%M %p %Z') ==="
$P -I run_logging/deeprank_features.py \
  --fold training/fold \
  --extra training/fold/poses_extra:100 \
  --samples 0-4,100-104 \
  --out-dir training/fold/deeprank_features \
  --work-dir $W \
  --jobs 8 --graph-cores 4
echo "=== BATCH 105-109 start $(TZ=America/New_York date '+%-I:%M %p %Z') ==="
$P -I run_logging/deeprank_features.py \
  --fold training/fold \
  --extra training/fold/poses_extra2:105 \
  --samples 105-109 \
  --out-dir training/fold/deeprank_features \
  --work-dir $W \
  --jobs 8 --graph-cores 4
echo "=== DONE $(TZ=America/New_York date '+%-I:%M %p %Z') ==="
