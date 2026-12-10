#!/usr/bin/env bash
set -u
cd /home/ebrahim/confidence_recalibration/extra_training
say(){ echo "### $(TZ=America/New_York date '+%I:%M %p %Z') $*"; }
# LAMBDA=0.1 FIRST, then 1.0, as asked. Sequential: each arm already uses both free GPUs.
bash analysis/ep10_iptm/run_arm.sh lam0.1 training/runs/aew5x4/head_ep10_step6570.pt || say "lam0.1 FAILED"
bash analysis/ep10_iptm/run_arm.sh lam1.0 training/runs/4atrhq/head_ep10_step6570.pt || say "lam1.0 FAILED"
say "BOTH ARMS COMPLETE"
