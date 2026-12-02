#!/bin/bash
# ############################## SUPERSEDED -- DO NOT RUN ##############################
# Use shell_scripts/pinned_fill.sh A instead. This script was written before two restrictions
# landed and it violates both, silently:
#
#   1. NO --only. It runs over all 856 train structures, so it would generate 205-214 for the 42
#      structures that do not have 200-204 yet (partitions B and C). Those units would then hold
#      poses 205-214 and no 200-204, and the B/C passes -- which generate 200-214 in one batch --
#      would write a SECOND, different pose under each of ids 205-214 in another directory. Two
#      different poses sharing one sample id is invisible once the tables are merged.
#   2. NO SEED WINDOW. It runs over the 394 single-seed and 3 ten-seed structures too, which no
#      seed-scaling figure can use (they cannot supply 15 seeds), and over any seed beyond the
#      15 lowest.
#
# Its argv and its gates are the ancestor of pinned_fill.sh's and are kept here as the record of
# where they came from; its val83 block below is where partition V's paths came from. The file is
# left in place rather than deleted because training/fold/poses_pinned2/argv_card4.txt was first
# written by its dry run and this is what that record points at.
# ######################################################################################
#
# THE SECOND PINNED-NOISE ARM ON TRAIN: 10 more poses per unit, sample ids 205-214.
#
# WHY. Arm 1 (samples 200-204, seed-base 555000, training/fold/poses_pinned) gives every train
# unit 5 pinned poses. The target is 15, so that diffusion-diversity scaling and seed-diversity
# scaling are read off the SAME units along two axes instead of two differently-sized pools.
# This arm supplies the remaining 10.
#
# ONE BATCHED CALL, NOT TWO RUNS OF 5. sample_diffusion takes N_sample and draws the initial
# noise as a single torch.randn of shape [N_sample, N_atom, 3] (generator.py:191), so --nsample 10
# gives ten poses from one 200-step sampler pass and one confidence-head forward. Two runs of 5
# would pay the trunk load, the featurise and the head twice.
#
# A NEW --out-dir IS NOT COSMETIC. rediffuse_batch's _wanted() (rediffuse_batch.py:160) treats a
# unit as done when $OUT/<pdb>/<unit>.npz exists, so pointing this arm at poses_pinned would skip
# all 7,309 units, print "nothing to do" and exit 0 having generated nothing. The arm needs its own
# directory, and gets its own scores csv beside it so the 5-pose and 15-pose worlds stay separable.
#
# A NEW --seed-base IS NOT COSMETIC EITHER. The initial noise is one randn filled row-major, so a
# 10-sample draw at 555000 would reproduce arm 1's five poses as 205-209 and only 210-214 would be
# new. 555001 is a different Philox key and a different MT19937 state, i.e. a genuinely independent
# pinned draw. This is the same trap poses_extra3 documented: "reusing 888000 would reproduce
# 105-109 exactly".
#
# WHAT --pin-noise BUYS, PRECISELY. With it the diffusion seed is --seed-base itself rather than
# --seed-base + the unit's seed index (rediffuse_batch.py:296), and torch, cuda and numpy are all
# seeded from it. So every unit of one structure draws the SAME noise and the only thing that
# differs between two seeds of that structure is z_trunk. Across structures the same stream is cut
# to a different N_atom, so pinning there is free and means nothing -- not a second control.
#
# IT DOES NOT CHAIN INTO VAL83, DELIBERATELY. The arm-1 wrapper ran train and then val from one
# script, which is why val83 is now about to start before train has its 15. One script, one fold.
# The val83 piece is a separate invocation, run only once this one has finished:
#   --fold validation/fold --indices validation/prep/val83_indices.csv
#   --bio-dir validation/prep/job_bioassembly --mmcif-dir validation/prep/job_cifs
#   --roles validation/fold/chain_roles_all83.csv --pool-csv validation/fold/pool.csv
#   --out-dir validation/fold/poses_pinned --scores-out .../results_pinned.csv
#   --nsample 15 --sample-base 200 --seed-base 555000 --pin-noise
#
# SAFE TO RUN TWICE. Three independent reasons: the flock below refuses a second simultaneous
# launch; rediffuse_batch takes its own exclusive flock on $(dirname OUT)/.<basename OUT>.lock and
# refuses a second instance on the same --out-dir; and generation is natively resumable because a
# unit with an npz on disk is skipped. So a re-run after an interruption resumes rather than
# duplicating, and that is why this does NOT refuse on a .launch_attempt record the way
# launch_sab98_fold.sh does -- there, a second attempt would fold over half-written state; here it
# is the intended recovery path. Attempts are appended to the record instead.
#
# CARD 4 ONLY, AND ONLY WHEN CARD 4 IS IDLE. Arm 1 holds 26,200 MiB for 5 samples; the
# N_sample-proportional part of that roughly doubles at 10, so a co-resident peak lands around
# 70-73 GiB of the card's 97,887 MiB. It would probably fit, but both peaks occur on the largest
# structures and rediffuse_batch swallows a per-unit exception and continues -- so an OOM caused by
# this arm would be charged to arm 1 as silently failed units. The owner's ordering (train to 15
# before val83 gets anything) means nothing needs to share the card, so this refuses instead.
#
# USAGE
#   DRY=1 bash shell_scripts/pinned_arm2.sh          # print every gate and the argv, launch nothing
#   setsid nohup bash shell_scripts/pinned_arm2.sh > /tmp/pinned_arm2_launch.log 2>&1 &
set -u
cd "$(dirname "$0")/.." || exit 1
PY=/home/ebrahim/Protenix/.venv/bin/python
CARD=4
DRY="${DRY:-0}"
ALLOW_BUSY="${ALLOW_BUSY:-0}"
IDLE_MIB="${IDLE_MIB:-2000}"
MIN_HEADROOM_GB="${MIN_HEADROOM_GB:-40}"
OUT=training/fold/poses_pinned2
SCORES=$OUT/results_pinned2.csv
LOG=$OUT/run_card4.log
ATT=$OUT/.launch_attempts
say(){ echo "### $(TZ=America/New_York date '+%-I:%M:%S %p %Z') $*"; }

# THE ARGV IS BUILT ONCE AND USED FOR BOTH THE DRY RUN AND THE LAUNCH, so the thing printed for
# review is byte-for-byte the thing that runs. Every path below is copied from the live arm-1
# process (/proc/2105191/cmdline); only --out-dir, --scores-out, --nsample, --sample-base and
# --seed-base differ.
ARGS=(
  "$PY" -I run_logging/rediffuse_batch.py
  --fold training/fold
  --indices training/prep/all857_indices.csv
  --bio-dir training/prep/job_bioassembly
  --mmcif-dir training/prep/job_cifs
  --roles training/fold/chain_roles_all.csv
  --pool-csv training/combined/pool.csv
  --out-dir "$OUT"
  --scores-out "$SCORES"
  --nsample 10
  --sample-base 205
  --seed-base 555001
  --pin-noise
)

say "pinned arm 2: --nsample 10, samples 205-214, seed-base 555001 -> $OUT"
mkdir -p "$OUT"

# ---- GATE: one launch at a time. Held for the life of the run on fd 9. ----
exec 9>"$OUT/.launch.lock"
if ! flock -n 9; then
  say "REFUSING: another launch of this arm holds $OUT/.launch.lock."
  exit 1
fi

# ---- GATE: every input must exist. A missing --roles or --pool-csv does not fail loudly; it
# yields zero scorable interfaces and the arm generates poses with no ipTM at all. ----
MISS=0
for f in training/fold/trunks training/prep/all857_indices.csv training/prep/job_bioassembly \
         training/prep/job_cifs training/fold/chain_roles_all.csv training/combined/pool.csv; do
  [ -e "$f" ] || { say "REFUSING: missing input $f"; MISS=1; }
done
[ "$MISS" = 0 ] || exit 1

# ---- GATE: the pose id space 205-214 must be unused. Audited on 2026-12-01 -- the only sample
# ids on disk are 0-4 (free grid), 100-114 (poses_extra/2/3) and 200-204 (pinned arm 1) -- but a
# later arm could take them, and a collision is invisible once the tables are merged. ----
CLASH=$($PY -I - <<'PYX'
import csv, glob, os, sys
R = "."
hits = []
for f in (glob.glob(f"{R}/training/fold/poses_*/results_*.csv")
          + glob.glob(f"{R}/training/fold/poses_*/dockq_*.csv")
          + [f"{R}/training/fold/results_with_trunks.csv"]):
    if not os.path.exists(f) or "poses_pinned2" in f:
        continue
    try:
        with open(f) as fh:
            rd = csv.DictReader(fh)
            if "sample" not in (rd.fieldnames or []):
                continue
            bad = {int(r["sample"]) for r in rd
                   if r.get("sample", "").strip().lstrip("-").isdigit()
                   and 205 <= int(r["sample"]) <= 214}
    except Exception as e:                                    # noqa: BLE001
        print(f"UNREADABLE {f}: {e}", file=sys.stderr)
        continue
    if bad:
        hits.append(f"{os.path.relpath(f, R)} -> {sorted(bad)}")
print("; ".join(hits))
PYX
)
if [ -n "$CLASH" ]; then
  say "REFUSING: sample ids 205-214 are already used: $CLASH"
  exit 1
fi
say "pose id space 205-214 is unused"

# ---- GATE: card 4, idle. A DRY RUN IS NOT GATED ON THE CARD -- capturing and reviewing the argv
# while arm 1 still holds the card is exactly when a dry run is wanted, and refusing there is what
# made an earlier launcher's dry run useless at the only moment it mattered.
#
# THE 2,000 MiB FLOOR IS CHOSEN TO TOLERATE THE DELIBERATE HOLD, not to be generous. gpu_hold.sh
# keeps a small block on card 4 so a neighbour does not read an idle-looking card as free; it has
# been resident since 2026-11-24 and currently reads 1,186 MiB. If that hold is ever raised to the
# 10 GiB its own comment describes, this gate will refuse a legitimate launch -- pass
# IDLE_MIB=11000 then, having checked that the only thing on the card IS the hold. ----
U=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$CARD" 2>/dev/null)
case "$U" in ''|*[!0-9]*) U=unreadable;; esac
say "card $CARD holds ${U} MiB"
if [ "$DRY" = "1" ]; then
  say "DRY RUN: card gate skipped"
elif [ "$U" = unreadable ]; then
  say "REFUSING: card $CARD memory is unreadable."
  exit 1
elif [ "$U" -gt "$IDLE_MIB" ] && [ "$ALLOW_BUSY" != "1" ]; then
  say "REFUSING: card $CARD holds ${U} MiB, over the ${IDLE_MIB} MiB idle floor."
  say "  Pinned arm 1 must finish before this one starts -- a co-resident 10-sample peak can OOM"
  say "  its units, and rediffuse_batch counts an OOM as a failed unit rather than stopping."
  say "  Override with ALLOW_BUSY=1 only if you have decided the card can take both."
  exit 1
fi

# ---- GATE: quota headroom. 3,072 GiB hard limit, no grace period. This arm writes ~3.6 GiB of
# npz (measured: arm 1 is 1.7 GiB for 6,950 units x 5 poses), but it also unblocks a DockQ pass
# and a DeepRank feature pass whose graph hdf5 run ~67 kB per pose, i.e. ~16 GiB for ten. ----
H=$(quota -u ebrahim 2>/dev/null | awk '/^ *\/dev\//{printf "%.0f", ($4-$2)/1048576}')
case "$H" in ''|*[!0-9]*) H=unreadable;; esac
say "quota headroom ${H} GiB"
if [ "$DRY" = "1" ]; then
  say "DRY RUN: quota gate skipped"
elif [ "$H" = unreadable ]; then
  say "REFUSING: quota headroom is unreadable."
  exit 1
elif [ "$H" -lt "$MIN_HEADROOM_GB" ]; then
  say "REFUSING: ${H} GiB headroom is under the ${MIN_HEADROOM_GB} GiB floor."
  exit 1
fi

# ---- What a resume would pick up, so the launch line is never a surprise. ----
ON_DISK=$(find "$OUT" -name '*.npz' 2>/dev/null | wc -l)
say "$ON_DISK of 7,309 unit(s) already have an npz in $OUT (0 = a fresh arm, more = a resume)"

# ---- THE ARGV RECORD, written before the launch and beside the poses, the way poses_extra2 and
# poses_extra3 recorded theirs. This is what a later reader joins the sample ids back to. ----
{
  echo "# pinned arm 2 -- samples 205-214, seed-base 555001, --nsample 10, card 4, train only."
  echo "# Arm 1 is samples 200-204 at seed-base 555000 in training/fold/poses_pinned."
  echo "# A new seed-base is required: at 555000 a 10-draw's first five poses reproduce arm 1's."
  echo "# written $(TZ=America/New_York date '+%Y-%m-%d %-I:%M:%S %p %Z')"
  echo "CUDA_VISIBLE_DEVICES=$CARD LAYERNORM_TYPE=openfold ${ARGS[*]}"
} > "$OUT/argv_card4.txt"
say "argv recorded at $OUT/argv_card4.txt"

if [ "$DRY" = "1" ]; then
  say "DRY RUN -- the command that would run, and nothing else:"
  echo "    CUDA_VISIBLE_DEVICES=$CARD LAYERNORM_TYPE=openfold ${ARGS[*]} >> $LOG 2>&1"
  say "DRY RUN: launched nothing"
  exit 0
fi

echo "attempt   $(TZ=America/New_York date '+%Y-%m-%d %-I:%M:%S %p %Z')  pid $$  ${ON_DISK} npz on disk" >> "$ATT"
say "LAUNCHING on card $CARD -- log $LOG"
{
  echo "=== ARM2 START $(TZ=America/New_York date '+%-I:%M %p %Z') (${ON_DISK} unit(s) already done) ==="
} >> "$LOG"
CUDA_VISIBLE_DEVICES=$CARD LAYERNORM_TYPE=openfold "${ARGS[@]}" >> "$LOG" 2>&1
RC=$?
echo "=== ARM2 EXIT $RC $(TZ=America/New_York date '+%-I:%M %p %Z') ===" >> "$LOG"
echo "exit      $(TZ=America/New_York date '+%Y-%m-%d %-I:%M:%S %p %Z')  rc $RC" >> "$ATT"
say "arm 2 exited $RC"
# A NON-ZERO EXIT IS NOT A REASON TO RE-RUN BLINDLY. rediffuse_batch absorbs per-unit failures and
# still exits 0, so rc 0 with a "N failed" tail in the log is the case to look for; and any unit
# that got an npz but no ipTM row needs --rescore-only, not a regeneration, because a regenerated
# pose is a different pose than the one DockQ was computed from.
exit $RC
