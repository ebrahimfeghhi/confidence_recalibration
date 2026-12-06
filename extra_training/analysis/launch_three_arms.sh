#!/usr/bin/env bash
# THE THREE CENTRED-PAE ARMS, SEQUENTIAL ON CARDS 4 AND 7.
# Order is the owner's: median gradient parity first, then 0 (the matched control), then 1.
# LAMBDA FOR ARM 1 IS READ FROM THE PROBE'S CSV, NOT TYPED. A hardcoded number drifts from the
# measurement it claims to be; this reads the same file the figure will cite.
set -uo pipefail
cd /home/ebrahim/confidence_recalibration/extra_training || exit 1
PY=/home/ebrahim/Protenix/.venv/bin/python
R="$PWD"
say() { echo "### $(TZ=America/New_York date '+%I:%M %p %Z') $*"; }

PARCSV="$R/analysis/centred_parity/parity_speed_2rank.csv"
# LAMBDA IS RESOLVED AFTER THE PROBE EXITS, NOT HERE. Reading it at launch took the median of a
# PARTIAL epoch (563 of 688 batches), because the card gate below had not yet let the probe finish.
rc=0
# SET BY THE CALLER, CONSUMED BY THE FIRST ARM ONLY. Must be initialised: the script runs
# under `set -u`, so referencing it unset would abort the driver on the first arm.
RESUME_FIRST="${RESUME_FIRST:-}"
# 0.1, NOT THE RAW MEDIAN. The probe measured 0.091724 over 657 batches; the owner
# chose the round number on 2026-12-05, which is within 9% of the measurement and is
# what the paper will quote. The measured value stays on record in
# analysis/centred_parity/parity_speed_2rank.csv and lambda_parity_used.txt.
for LAM in 0.1 0 1; do
  say "WAITING for cards 4 and 7 to be free before arm lambda=$LAM"
  for _ in $(seq 1 480); do
    B4=$($PY -I "$R/run_logging/cards_busy.py" 4 2>/dev/null | tail -1)
    B7=$($PY -I "$R/run_logging/cards_busy.py" 7 2>/dev/null | tail -1)
    [ "$B4" = "0" ] && [ "$B7" = "0" ] && break
    sleep 60
  done
  if [ "$B4" != "0" ] || [ "$B7" != "0" ]; then say "cards never came free (4=$B4 7=$B7); stopping"; exit 1; fi
  # THE FULL-EPOCH MEDIAN, resolved now that the probe has exited and its csv is complete.
  if [ "$LAM" = "PARITY" ]; then   # dead unless someone puts PARITY back in the list
    NB=$(( $(wc -l < "$PARCSV") - 1 ))
    LAM=$($PY -I -c "
import csv, numpy as np
r=list(csv.DictReader(open('$PARCSV')))
pa=np.array([float(x['parity']) for x in r]); gc=np.array([float(x['g_ctr']) for x in r]); gs=np.array([float(x['g_std']) for x in r])
ok=pa[np.isfinite(pa)&(gc>0)&(gs>0)]
print(f'{np.median(ok):.6f}')
")
    say "lambda_parity = $LAM (full-epoch median over $NB batches)"
    echo "$LAM" > "$R/analysis/centred_parity/lambda_parity_used.txt"
  fi
  say "LAUNCHING arm lambda=$LAM"
  export MASTER_PORT=29590
  # ARM 1 RESUMES from the fp32 epoch-1 bundle; arms 2 and 3 start fresh. TF32 is on for ALL of
  # them, so the three arms match each other from epoch 2 onward. NOTED, NOT HIDDEN: arm 1's epoch 1
  # was computed in fp32 and the other arms' epoch 1 will be TF32, which is a small asymmetry the
  # owner accepted on 2026-12-05 in exchange for not redoing that epoch.
  RES=""
  if [ -n "$RESUME_FIRST" ]; then RES="$RESUME_FIRST"; RESUME_FIRST=""; fi
  # EXPORTED, NOT INLINE. `${RES:+RESUME="$RES"}` in the env-assignment position is parsed by bash
  # as a COMMAND, not an assignment: it failed with `RESUME=/path: command not found` and the arm
  # died instantly while the driver moved on to the next lambda. An empty RESUME is what the
  # launcher already treats as "no resume", so exporting it unconditionally is correct and simpler.
  export RESUME="$RES"
  DRY=0 CARDS=4,7 EPOCHS=10 LAMBDA="$LAM" GROUPK=8 NSAMPLE=8 CENTREDLOG=50 \
    CKPT_THRESH=99999 LEAN_SINGLE=1 SKIPLDDT=1 LR=0.0005 SAVE_EVERY=688 TF32=1 \
    bash shell_scripts/launch_centred_pae.sh || { rc=1; say "arm lambda=$LAM FAILED -- STOPPING the chain so the failure is not buried under the next arm"; exit 1; }
  say "arm lambda=$LAM finished"
  sleep 120
done
say "all arms done rc=$rc"
