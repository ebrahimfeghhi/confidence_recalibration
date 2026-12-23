#!/usr/bin/env bash
# IS THE PINNED-NOISE GENERATION STILL GOING? exit 0 = yes, exit 1 = no.
#
# WHY THIS EXISTS. The hourly DockQ and DeepRank loops stop themselves once generation has finished
# and a whole pass has added nothing new -- otherwise they would scan forever. Both encoded that as
# `[ ! -d /proc/2105191 ]`, the pid of pinned arm 1. Arm 1 is dead, so both loops were one quiet
# pass away from exiting while the fill they exist to score was about to start. A hard-coded pid
# cannot survive the job it watches being restarted, and the fill is now FIVE sequential jobs
# (A, B, C1, C2, V) with five different pids. So the question is asked of the filesystem instead.
#
# TWO SIGNALS, EITHER ONE COUNTS:
#
#   1. The chain driver's pid, in training/fold/.pinned_chain.pid. While that process lives there
#      are more partitions queued, so scoring must stay up even in the gap between two partitions
#      when no python is running at all. This is the signal a pid-per-job scheme cannot express.
#
#   2. Any pinned --out-dir's rediffuse lock. rediffuse_batch writes its own pid into
#      $(dirname OUT)/.<basename OUT>.lock and holds an exclusive flock on it for the life of the
#      run (rediffuse_batch.py, the fcntl block). So a live pid in one of those files is a live
#      generation, whichever partition it belongs to and however it was launched -- including a
#      partition resumed by hand, which no pidfile written at launch time would know about.
#
# A STALE PID IS NOT A FALSE POSITIVE: the pid is checked against /proc, not merely read. The
# lock files are left behind after a run and that is fine.
#
# DERIVING PIDS FROM /proc AND FROM FILES, NEVER FROM A PATTERN. A pgrep/pkill by pattern here has
# twice matched the shell running it and killed the session; nothing in this file matches a process
# by its command line.
#
# THREE EXIT CODES, NOT TWO, AND CALLERS MUST SPLIT THEM. 0 = live, 1 = definitively not live,
# anything else = COULD NOT TELL. The callers stop themselves on "not live", so collapsing
# "could not tell" into it would make any failure here -- a bad cd, a missing file, 127 from a
# renamed script -- read as "generation finished" and shut the scoring loops down mid-fill. That is
# the same fail-dangerous shape as the hard-coded pid this file replaced, so the ambiguous case
# gets its own code (2) and the callers treat it as live.
#
# Usage:  bash shell_scripts/pinned_generation_live.sh; case $? in 0) live;; 1) done;; *) unknown;; esac
#         VERBOSE=1 bash shell_scripts/pinned_generation_live.sh      # say which signal fired
set -u
cd "$(dirname "$0")/.." || exit 2
VERBOSE="${VERBOSE:-0}"
say(){ [ "$VERBOSE" = 1 ] && echo "$*"; return 0; }

CHAIN_PID_FILE=training/fold/.pinned_chain.pid
LOCKS="training/fold/.poses_pinned.lock
training/fold/.poses_pinned2.lock
training/fold/.poses_pinned_b.lock
training/fold/.poses_pinned_c1.lock
training/fold/.poses_pinned_c2.lock
validation/fold/.poses_pinned.lock"

if [ -f "$CHAIN_PID_FILE" ]; then
  CP=$(head -1 "$CHAIN_PID_FILE" | tr -dc '0-9')
  if [ -n "$CP" ] && [ -d "/proc/$CP" ]; then
    say "live: chain driver pid $CP"
    exit 0
  fi
fi

for L in $LOCKS; do
  [ -f "$L" ] || continue
  P=$(head -1 "$L" | tr -dc '0-9')
  [ -n "$P" ] || continue
  if [ -d "/proc/$P" ]; then
    say "live: rediffuse_batch pid $P holds $L"
    exit 0
  fi
done

say "not live: no chain driver and no rediffuse_batch pid in any pinned lock"
exit 1
