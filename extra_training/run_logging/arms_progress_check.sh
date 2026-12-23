#!/usr/bin/env bash
# ONE LINE SAYING WHETHER THE ARMS ADVANCED SINCE THE LAST CALL. Progress is VERIFIED by comparing
# against the previous call's state, not asserted from a snapshot: a run with a healthy-looking log
# that has not moved a step in 30 minutes is the failure this is for.
set -uo pipefail
cd /home/ebrahim/confidence_recalibration/extra_training || exit 1
PY=/home/ebrahim/Protenix/.venv/bin/python
D="/tmp/claude-1004/-home-ebrahim-confidence-recalibration/d68d923a-c929-4ce4-bdef-d5300b0cc024/scratchpad/arms"
STATE="$D/progress_state.txt"
R=$(ls -t training/runs/ 2>/dev/null | grep -vE 'index.csv|latest' | head -1)
[ -z "$R" ] && { echo "NO RUN FOUND"; exit 0; }
LAM=$($PY -I -c "import json;print(json.load(open('training/runs/$R/args.json')).get('centred_pae_lambda'))" 2>/dev/null)
EP=$(ls training/runs/$R/resume_ep*.pt 2>/dev/null | wc -l)
ROWS=$(wc -l < training/runs/$R/trajectory_rank0.csv 2>/dev/null)
ROWS=${ROWS:-0}
# NO `|| echo 0` HERE: grep -c already prints 0 when it matches nothing, and it EXITS 1 while doing
# so, which fired the fallback too and produced a two-line "0\n0" that broke every comparison.
ERR=$(grep -cE 'Traceback|STOP:|NON-FINITE GRADIENT|CUDA out of memory' "training/runs/$R/run.log" 2>/dev/null)
ERR=${ERR:-0}
AGE=$(( ($(date +%s) - $(stat -c %Y "training/runs/$R/run.log" 2>/dev/null || date +%s)) / 60 ))
DRV=$(ps -eo pid,cmd --no-headers | awk -v s="$D/run.sh" '$0 ~ s && $0 !~ /awk/' | wc -l)
# which arms are finished, across ALL runs of this chain
DONE_ARMS=$(ls -d training/runs/*/ 2>/dev/null | while read d; do
  l=$($PY -I -c "import json;print(json.load(open('$d/args.json')).get('centred_pae_lambda'))" 2>/dev/null)
  n=$(ls $d/resume_ep*.pt 2>/dev/null | wc -l)
  [ "$n" -ge 9 ] && echo "$l"
done | sort -u | tr '\n' ',' )
PREV_ROWS=0; PREV_EP=0; PREV_R=""
[ -f "$STATE" ] && { PREV_R=$(sed -n 1p "$STATE"); PREV_EP=$(sed -n 2p "$STATE"); PREV_ROWS=$(sed -n 3p "$STATE"); }
printf '%s\n%s\n%s\n' "$R" "$EP" "$ROWS" > "$STATE"
VERDICT="PROGRESSING"
if [ "$ERR" != "0" ]; then VERDICT="ERRORS($ERR)"
elif [ "$DRV" = "0" ]; then VERDICT="DRIVER GONE"
elif [ "$R" = "$PREV_R" ] && [ "$ROWS" -le "$PREV_ROWS" ] && [ -n "$PREV_R" ]; then VERDICT="NO PROGRESS in 30m"
elif [ "$AGE" -gt 20 ]; then VERDICT="LOG STALE ${AGE}m"
fi
DELTA=$(( ROWS - PREV_ROWS ))
[ "$R" != "$PREV_R" ] && DELTA=0
echo "$VERDICT | arm lam=$LAM run $R | ep $EP/10 | +$DELTA rows/30m | logage ${AGE}m | err $ERR | arms done: ${DONE_ARMS:-none}"
