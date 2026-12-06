#!/usr/bin/env bash
# Epoch-10 diagnostic: 200 complexes x 1 blueprint x 30 poses, uncropped, lambda=0.1 and 1.0.
# All eight metrics from ONE forward per unit. GPUs 0 and 1 only.
set -u
cd /home/ebrahim/confidence_recalibration/extra_training
export LAYERNORM_TYPE=openfold          # without it coordinates are silently NaN
say(){ echo "### $(TZ=America/New_York date '+%I:%M %p %Z') $*"; }
run_arm(){
  local ARM="$1" CKPT="$2"
  [ -f "$CKPT" ] || { say "STOP: $CKPT missing"; return 1; }
  say "ARM $ARM  $CKPT"
  local pids=()
  for SH in 0 1; do
    CUDA_VISIBLE_DEVICES=$SH /home/ebrahim/Protenix/.venv/bin/python -I \
      run_logging/diag200_forward.py \
      --plan "analysis/diag200/plan_shard${SH}.csv" --arm "$ARM" --ckpt "$CKPT" \
      --device cuda:0 \
      --out-metrics "analysis/diag200/metrics_${ARM}_shard${SH}.csv" \
      --out-iptm    "analysis/diag200/iptm_${ARM}_shard${SH}.csv" \
      > "analysis/diag200/log_${ARM}_shard${SH}.log" 2>&1 &
    pids+=($!); say "  shard $SH -> GPU $SH pid ${pids[-1]}"
  done
  local rc=0
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  say "ARM $ARM rc=$rc  metrics rows: $(cat analysis/diag200/metrics_${ARM}_shard*.csv 2>/dev/null | grep -vc '^arm,')"
  return $rc
}
run_arm lam0.1 training/runs/aew5x4/head_ep10_step6570.pt || say "lam0.1 FAILED"
run_arm lam1.0 training/runs/4atrhq/head_ep10_step6570.pt || say "lam1.0 FAILED"
say "DIAG200 COMPLETE"
