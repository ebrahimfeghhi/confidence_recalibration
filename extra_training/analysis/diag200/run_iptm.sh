#!/usr/bin/env bash
# Epoch-10 ipTM over the fixed 200-complex x 30-pose diagnostic set, both arms, GPUs 0 and 1.
set -u
cd /home/ebrahim/confidence_recalibration/extra_training
say(){ echo "### $(TZ=America/New_York date '+%I:%M %p %Z') $*"; }
run_arm(){
  local ARM="$1" CKPT="$2"
  [ -f "$CKPT" ] || { say "STOP: $CKPT missing"; return 1; }
  say "ARM $ARM  $CKPT"
  local pids=()
  for SH in 0 1; do
    CUDA_VISIBLE_DEVICES=$SH /home/ebrahim/Protenix/.venv/bin/python -I \
      run_logging/cohort_iptm_forward.py \
      --plan "analysis/diag200/plan_shard${SH}.csv" \
      --ckpt "$CKPT" --roots training/fold \
      --extra-rel poses_extra:100,poses_extra2:105,poses_pinned:200,poses_pinned2:205 \
      --device cuda:0 \
      --out "analysis/diag200/iptm_${ARM}_shard${SH}.csv" \
      > "analysis/diag200/log_${ARM}_shard${SH}.log" 2>&1 &
    pids+=($!); say "  shard $SH -> GPU $SH pid ${pids[-1]}"
  done
  local rc=0
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  say "ARM $ARM rc=$rc"
  return $rc
}
run_arm lam0.1 training/runs/aew5x4/head_ep10_step6570.pt || say "lam0.1 FAILED"
run_arm lam1.0 training/runs/4atrhq/head_ep10_step6570.pt || say "lam1.0 FAILED"
say "DIAG200 IPTM COMPLETE"
