#!/usr/bin/env bash
# Epoch-10 trained-head ipTM over train80 x 30 poses, one arm, sharded across GPUs 0 and 1.
# ARM NAME FIRST, then the run id -- the arm is what it IS, the id is bookkeeping.
set -u
ARM="$1"; CKPT="$2"
cd /home/ebrahim/confidence_recalibration/extra_training
say(){ echo "### $(TZ=America/New_York date '+%I:%M %p %Z') $*"; }
[ -f "$CKPT" ] || { say "STOP: $CKPT missing"; exit 1; }
say "ARM $ARM  ckpt $CKPT"
pids=()
for SH in 0 1; do
  CUDA_VISIBLE_DEVICES=$SH /home/ebrahim/Protenix/.venv/bin/python -I \
    run_logging/cohort_iptm_forward.py \
    --plan "analysis/ep10_iptm/plan_shard${SH}.csv" \
    --ckpt "$CKPT" --roots training/fold \
    --extra-rel poses_extra:100,poses_extra2:105,poses_pinned:200,poses_pinned2:205 \
    --device cuda:0 \
    --out "analysis/ep10_iptm/iptm_${ARM}_shard${SH}.csv" \
    > "analysis/ep10_iptm/log_${ARM}_shard${SH}.log" 2>&1 &
  pids+=($!)
  say "  shard $SH on GPU $SH, pid ${pids[-1]}"
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
say "ARM $ARM done rc=$rc"
# PROPAGATE IT, for the same reason launch_centred_pae.sh had to be fixed: a chain that cannot see a
# failed stage advances as though it passed.
exit $rc
