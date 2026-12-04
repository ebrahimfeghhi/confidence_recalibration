#!/usr/bin/env bash
# THE PINNED FILL, IN ORDER, ON ONE CARD. Usage: bash shell_scripts/pinned_fill_chain.sh
#
# Partition A is 6,555 units and partitions B, C1 and C2 are 300, 30 and 30. One card, one GPU job
# at a time, so they are a queue rather than a fan-out. This is the queue.
#
# ================================= HOW A KILL BEHAVES ==================================
# This is the whole point of the file, because the opposite behaviour is what rolled train into
# val83 earlier tonight: a wrapper chained two stages, its python was killed, and it read the kill
# as "stage finished" and started the next stage.
#
#   kill <this driver's pid>      The chain stops. Nothing further is launched. A stage python
#                                 already running is NOT killed -- it is this process's child, it
#                                 keeps its card allocation and finishes its own partition, and
#                                 pinned_fill.sh still writes its exit record. This is the safe
#                                 direction: you lose the queue, not the work.
#
#   kill <a stage python's pid>   The chain stops. pinned_fill.sh exits with the python's code
#                                 (143 on SIGTERM, 137 on SIGKILL), the driver sees a non-zero rc
#                                 and refuses to advance. A kill NEVER promotes the next stage.
#
#   touch training/fold/.pinned_chain_stop     The chain stops before the next stage. A stage
#                                 already running is untouched. This is the way to drain the queue
#                                 without killing anything: the file is checked before each stage
#                                 and the driver exits saying so. Remove it to re-enable, then
#                                 re-launch this script -- it skips partitions that are complete.
#
# THE TRAIN -> VAL BOUNDARY IS GATED TWICE, because this is the exact transition that went wrong
# tonight: a wrapper chained train into val83, train's python was killed, and val started anyway
# and generated 135 units nobody asked for.
#   1. Stage V is reached only through four consecutive rc 0 stages. A killed python anywhere in
#      A, B, C1 or C2 is a non-zero rc and the chain exits -- val is not reached by a kill.
#   2. Even after four clean exits, V additionally requires every train partition to hold its full
#      expected unit count on disk. "train first, val after" is then a checked precondition rather
#      than an ordering coincidence. If a train partition is genuinely short by a few failed units
#      and the owner wants val anyway, re-launch with ALLOW_SHORT=1; there is deliberately no
#      built-in tolerance, because any number chosen here would be invented.
#
# ADVANCING REQUIRES A CLEAN rc 0, AND NOTHING ELSE COUNTS. rediffuse_batch absorbs per-unit
# failures and still exits 0, so rc 0 does not mean "no unit failed" -- it means "the process ran
# to its own end". That is the right bar for advancing (a partition with three failed units should
# not block the next partition) and the wrong bar for calling the fill finished, so the driver
# prints the npz count against the expected count after every stage and leaves the judgement to a
# reader. It does not retry. A partition that ended short is resumed by re-running
# pinned_fill.sh for it, which skips the units already on disk.
#
# STAGE 0 IS A WAIT, NOT A LAUNCH. Partition A was launched by hand before this driver existed, so
# the driver does not start it -- it waits for A's own exit record in
# training/fold/poses_pinned2/.launch_attempts and reads the rc out of it. Same rule: rc 0
# advances, anything else stops. If A has already exited 0 when this starts, the wait returns at
# once. If A is not running and has no exit record at all, the driver refuses rather than guessing.
#
# THE CARD IS RE-CHECKED BEFORE EVERY STAGE, by pinned_fill.sh's own idle gate. If something else
# has taken card 4 in the meantime the stage refuses, which is a non-zero rc, which stops the
# chain. That is deliberate: partition C1's measured peak is 68,535 MiB of 97,887 and a
# co-resident job would OOM it into silently-failed units.
#
# USAGE
#   DRY=1 bash shell_scripts/pinned_fill_chain.sh                 # print the plan, launch nothing
#   setsid nohup bash shell_scripts/pinned_fill_chain.sh > /tmp/pinned_chain.log 2>&1 &
set -u
cd "$(dirname "$0")/.." || exit 1
DRY="${DRY:-0}"
STOP=training/fold/.pinned_chain_stop
WAIT_FOR="${WAIT_FOR:-A}"          # the partition whose exit record gates the first stage
STAGES="${STAGES:-B C1 C2 V}"
ALLOW_SHORT="${ALLOW_SHORT:-0}"
TRAIN_PARTS="A B C1 C2"
say(){ echo "=== $(TZ=America/New_York date '+%-I:%M:%S %p %Z') chain: $*"; }

expected(){ case "$1" in A) echo 6555;; B) echo 300;; C1|C2) echo 30;; V) echo 1245;; *) echo 0;; esac; }
outdir(){ case "$1" in A) echo training/fold/poses_pinned2;; B) echo training/fold/poses_pinned_b;;
                       C1) echo training/fold/poses_pinned_c1;; C2) echo training/fold/poses_pinned_c2;;
                       V) echo validation/fold/poses_pinned;; esac; }
onpdisk(){ find "$(outdir "$1")" -name '*.npz' 2>/dev/null | wc -l; }

# ---- ONE CHAIN AT A TIME. Two drivers would both wait for A and then both launch B; B's own
# flock would refuse the second, but the second would read that refusal as a failed stage.
#
# EVERY CHILD GETS fd 8 CLOSED (8>&- below), and that is not tidiness. A redirect-held flock is
# released when the last fd on it closes, and children inherit the fd -- so without 8>&- a killed
# driver left its orphaned `sleep 300` holding this lock, and a running stage's python would hold
# it for the stage's whole ~50 h. Either way a legitimate re-launch of the chain is refused by a
# process that is not a chain. Measured, not theorised: it happened on the first launch tonight. ----
exec 8>training/fold/.pinned_chain.lock
if ! flock -n 8; then say "REFUSING: another chain holds training/fold/.pinned_chain.lock"; exit 1; fi

# ---- THE PID THE HOURLY SCORING LOOPS WATCH. While this process lives there are more partitions
# queued, so shell_scripts/pinned_generation_live.sh keeps DockQ and DeepRank up even in the gap
# between two partitions when no python is running at all. Written after the lock is taken, so the
# file always names the chain that actually holds the queue. ----
echo $$ > training/fold/.pinned_chain.pid
say "plan: wait for partition $WAIT_FOR, then $STAGES"
if [ "$DRY" = "1" ]; then
  for p in $STAGES; do
    say "DRY: would run -- bash shell_scripts/pinned_fill.sh $p   -> $(outdir "$p"), $(expected "$p") unit(s)"
  done
  say "DRY: launched nothing"; exit 0
fi

# ---- STAGE 0: wait for partition A's exit record and read its rc. ----
AREC="$(outdir "$WAIT_FOR")/.launch_attempts"
if [ ! -f "$AREC" ]; then
  say "REFUSING: no launch record at $AREC -- partition $WAIT_FOR was never started."
  exit 1
fi
say "waiting on partition $WAIT_FOR (record $AREC)"
# TWO WAYS OUT, because there are two ways partition A can end.
#
#   (1) Its wrapper writes an `exit ... rc N` line. That is the normal end, and also what a kill
#       of the PYTHON produces (rc 143/137), which is why a kill stops the chain.
#   (2) Its wrapper was killed but its python was not. The python is then an orphan: it keeps the
#       card and finishes the partition, but NOTHING ever writes an exit record, so waiting on the
#       record alone would wait forever and B, C and val would never run. So the loop also
#       accepts "the out-dir's rediffuse lock names a dead pid AND the partition's unit count is
#       complete" -- an end state that is true only if the work actually finished.
#
# Case (2) is deliberately the stricter of the two: it demands the full unit count, where case (1)
# only demands rc 0. Without an exit record there is no other evidence the run ended cleanly.
AWANT=$(expected "$WAIT_FOR")
ALOCK="$(dirname "$(outdir "$WAIT_FOR")")/.$(basename "$(outdir "$WAIT_FOR")").lock"
while :; do
  [ -f "$STOP" ] && { say "STOPPING: $STOP exists"; exit 0; }
  # THE EXIT LINE MUST COME AFTER THE LAST attempt LINE. .launch_attempts is append-only across
  # attempts (pinned_fill.sh writes `attempt` on launch and `exit` on return), so a bare
  # `grep '^exit' | tail -1` reads a PREVIOUS attempt's rc. If A had exited once and were being
  # resumed by hand, a chain launched during that resume would see the old rc 0 and start B while
  # A's resume still held card 4. B's idle gate would refuse and the chain would stop -- but it
  # would be reported as "partition B exited 1" rather than "A is still running". So the record is
  # read as a whole and the last line must be the exit, not merely contain one.
  LAST=$(grep -E '^(attempt|exit)' "$AREC" | tail -1)
  case "$LAST" in
    exit*) RCLINE="$LAST"; break;;
  esac
  LPID=$(head -1 "$ALOCK" 2>/dev/null | tr -dc '0-9')
  if [ -n "$LPID" ] && [ ! -d "/proc/$LPID" ]; then
    LON=$(onpdisk "$WAIT_FOR")
    if [ "$LON" -ge "$AWANT" ]; then
      say "partition $WAIT_FOR: no exit record, but its python (pid $LPID) is gone and all"
      say "  $LON of $AWANT unit(s) are on disk -- its wrapper was killed, the work finished."
      RCLINE="exit (inferred: wrapper killed, $LON/$AWANT units complete) rc 0"
      break
    fi
    say "partition $WAIT_FOR: python pid $LPID is gone with only $LON of $AWANT unit(s) on disk."
    say "  Not treating that as done. Resume with 'bash shell_scripts/pinned_fill.sh $WAIT_FOR'"
    say "  (it skips what is already on disk); this chain will pick up its exit record."
  fi
  sleep 300 8>&-
done
ARC=$(echo "$RCLINE" | awk '{print $NF}')
say "partition $WAIT_FOR exited rc $ARC ($RCLINE)"
say "partition $WAIT_FOR left $(onpdisk "$WAIT_FOR") of $(expected "$WAIT_FOR") unit(s) on disk"
if [ "$ARC" != "0" ]; then
  say "STOPPING: partition $WAIT_FOR did not exit 0. A kill or a crash does not promote the next"
  say "  stage. Resume it with 'bash shell_scripts/pinned_fill.sh $WAIT_FOR' (it skips what is"
  say "  already on disk), then re-launch this chain."
  exit 1
fi

# ---- STAGES 1..n ----
for P in $STAGES; do
  [ -f "$STOP" ] && { say "STOPPING before $P: $STOP exists"; exit 0; }
  # ---- GATE 2 AT THE TRAIN -> VAL BOUNDARY, see the header. ----
  if [ "$P" = V ]; then
    SHORT=""
    for T in $TRAIN_PARTS; do
      HAVE=$(onpdisk "$T"); WANT=$(expected "$T")
      say "  train check: $T $HAVE of $WANT unit(s)"
      [ "$HAVE" -lt "$WANT" ] && SHORT="$SHORT $T($HAVE/$WANT)"
    done
    if [ -n "$SHORT" ] && [ "$ALLOW_SHORT" != "1" ]; then
      say "STOPPING before val83: train is short -$SHORT"
      say "  Val runs after train, and that is checked rather than assumed. Resume the short"
      say "  partition with 'bash shell_scripts/pinned_fill.sh <P>' (it skips what is on disk),"
      say "  or re-launch this chain with ALLOW_SHORT=1 STAGES=V to take val anyway."
      exit 1
    fi
    [ -n "$SHORT" ] && say "  ALLOW_SHORT=1: proceeding to val although train is short -$SHORT"
  fi
  say "starting partition $P"
  bash shell_scripts/pinned_fill.sh "$P" 8>&-
  RC=$?
  ON=$(find "$(outdir "$P")" -name '*.npz' 2>/dev/null | wc -l)
  say "partition $P rc $RC, $ON of $(expected "$P") unit(s) on disk"
  if [ "$RC" != "0" ]; then
    say "STOPPING: partition $P exited $RC. Nothing further will be launched."
    exit "$RC"
  fi
done
say "chain complete: $STAGES"
