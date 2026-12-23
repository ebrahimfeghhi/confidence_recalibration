#!/usr/bin/env bash
# ONE PARTITION OF THE PINNED-NOISE FILL, ON CARD 4. Usage: bash shell_scripts/pinned_fill.sh A
#
# THE GOAL. Every IN-SCOPE train structure at 15 pinned-noise poses, so diffusion-diversity
# scaling and seed-diversity scaling are read off the SAME units along two axes instead of two
# differently-sized pools. Pinned arm 1 (--nsample 5 --sample-base 200 --seed-base 555000, into
# training/fold/poses_pinned) was stopped at 6,950 of 7,309 units, and because rediffuse_batch
# walks structures cheapest-first what it left behind is not a random remainder -- it is the whole
# large-token tail. So the fill is not one uniform arm.
#
# IN SCOPE means a structure with all 15 seeds, capped to its 15 numerically lowest seed ids. The
# trunk store is ragged (train: 459 structures at 15 seeds, 3 at 10, 394 at 1) while every
# seed-scaling figure takes np.sort(seeds)[:15] and drops a structure that cannot supply 15 --
# paper_figures/trunk_vs_diffusion_selectability.py:168 and
# paper_figures/within_seed_variance_shares.py:31. Enforced twice on purpose: --only carries the
# partition's pdb list, and --min-seeds 15 --max-seeds 15 re-derive the same window inside the
# python, so a wrong --only cannot quietly generate out-of-scope poses.
#
# THE PARTITIONS, and why they cannot be one run:
#
#   A   train, 437 structures / 6,555 units -- already hold all of their 200-204
#       --nsample 10 --sample-base 205 --seed-base 555001
#   B   train,  20 structures /   300 units -- hold none, and are under 1,800 tokens
#       --nsample 15 --sample-base 200 --seed-base 555000
#   C1  train,   2 structures /    30 units -- hold none, and are 1,800 tokens or more
#       --nsample 10 --sample-base 200 --seed-base 555000
#   C2  the same 2 structures, the other five poses
#       --nsample 5  --sample-base 210 --seed-base 555002
#   V   val83,  83 structures / 1,245 units -- hold none, all under 900 tokens
#       --nsample 15 --sample-base 200 --seed-base 555000, --fold validation/fold
#
# WHY C IS SPLIT. Measured tonight on an idle card 4 (97,887 MiB): --nsample 15 on 8vba, 1,786
# tokens, peaked 43,533 MiB and completed a unit; --nsample 10 on 9q5m, 2,354 tokens and the
# largest structure in the set, peaked 68,535 MiB. Cost tracks token count far harder than sample
# count, so 9q5m's 68.5 GiB taken from 10 samples to 15 lands past the card. The cut at 1,800 sits
# in the gap between partition B's largest member (9bbn, 1,783 tokens -- i.e. the measured
# 15-sample success, to three tokens) and partition C's smallest (9e7x, 1,879). Any cut in
# (1783, 1879] gives this same split; 1,800 is as good as any of them.
#
# A SEPARATE --out-dir PER PARTITION IS NOT COSMETIC. rediffuse_batch's _wanted()
# (rediffuse_batch.py:204) treats a unit as done when $OUT/<pdb>/<unit>.npz exists, so pointing
# partition A at poses_pinned would skip every unit, print "nothing to do" and exit 0 having
# generated nothing -- and pointing C2 at C1's directory would skip all 30 of C1's units for the
# same reason. Each partition gets its own directory and its own scores csv.
#
# A SEPARATE --seed-base IS NOT COSMETIC EITHER. sample_diffusion draws the initial noise as a
# single torch.randn of shape [N_sample, N_atom, 3] filled row-major (generator.py:191), so a
# 10-sample draw at 555000 reproduces arm 1's five poses as 205-209 and only 210-214 would be new.
# A moves to 555001 and C2 to 555002; B keeps 555000 precisely because none of ITS units were ever
# drawn at it, so for B 555000 is a first draw rather than a repeat. Same trap poses_extra3
# documented: "reusing 888000 would reproduce 105-109 exactly".
#
# WHAT --pin-noise BUYS. With it the diffusion seed is --seed-base itself rather than --seed-base
# plus the unit's seed index (rediffuse_batch.py:341), and torch, cuda and numpy are all seeded
# from it. Every unit of one structure therefore draws the SAME noise and the only thing differing
# between two seeds of that structure is z_trunk. Across structures the same stream is cut to a
# different N_atom, so pinning there is free and means nothing -- not a second control.
#
# THIS SCRIPT RUNS ONE PARTITION AND EXITS. It does not chain. Chaining inside a wrapper that
# outlives its python is what rolled train into val83 earlier tonight: the python was killed, the
# wrapper took that as "stage done" and started the next stage. shell_scripts/pinned_fill_chain.sh
# is the chain, and it advances only on a clean rc 0 from this script -- so killing a python stops
# the whole chain rather than advancing it.
#
# SAFE TO RUN TWICE. The flock below refuses a second simultaneous launch; rediffuse_batch takes
# its own exclusive flock on $(dirname OUT)/.<basename OUT>.lock and refuses a second instance on
# the same --out-dir; and generation is natively resumable because a unit with an npz on disk is
# skipped. A re-run after an interruption resumes rather than duplicating.
#
# USAGE
#   DRY=1 bash shell_scripts/pinned_fill.sh B      # print every gate and the argv, launch nothing
#   setsid nohup bash shell_scripts/pinned_fill.sh B > /tmp/pinned_fill_B.log 2>&1 &
set -u
cd "$(dirname "$0")/.." || exit 1
PY=/home/ebrahim/Protenix/.venv/bin/python
CARD=4
DRY="${DRY:-0}"
ALLOW_BUSY="${ALLOW_BUSY:-0}"
IDLE_MIB="${IDLE_MIB:-2000}"
MIN_HEADROOM_GB="${MIN_HEADROOM_GB:-40}"
say(){ echo "### $(TZ=America/New_York date '+%-I:%M:%S %p %Z') $*"; }

PART="${1:-}"
# THE PARTITION TABLE, IN ONE PLACE. tag | emit | fold | out-dir | nsample | sample-base |
# seed-base | the sample-id range this partition claims | the structure count it must match.
#
# V IS VAL83, AND IT IS A PARTITION-B SHAPE. All 83 val structures are under 1,800 tokens (174 to
# 899, median 482 -- well under the 1,786-token / 43,533 MiB measured 15-sample success), so val
# needs no 10-then-5 split anywhere and takes 555000 as a first draw because its pose store is
# empty. Its paths are the ones recorded in shell_scripts/pinned_arm2.sh's val block, which were
# copied from the live arm-1 process rather than retyped.
case "$PART" in
  A)  EMIT=A; FOLD=training/fold;   OUT=training/fold/poses_pinned2;  NS=10; SB=205; SEED=555001; LO=205; HI=214; NST=437;;
  B)  EMIT=B; FOLD=training/fold;   OUT=training/fold/poses_pinned_b; NS=15; SB=200; SEED=555000; LO=200; HI=214; NST=20;;
  C1) EMIT=C; FOLD=training/fold;   OUT=training/fold/poses_pinned_c1;NS=10; SB=200; SEED=555000; LO=200; HI=209; NST=2;;
  C2) EMIT=C; FOLD=training/fold;   OUT=training/fold/poses_pinned_c2;NS=5;  SB=210; SEED=555002; LO=210; HI=214; NST=2;;
  V)  EMIT=B; FOLD=validation/fold; OUT=validation/fold/poses_pinned; NS=15; SB=200; SEED=555000; LO=200; HI=214; NST=83; IGN=--ignore-poses;;
  *)  echo "usage: $0 A|B|C1|C2|V"; exit 2;;
esac
# THE FOLD'S OWN INPUTS. Nothing below names training/ or validation/ directly.
case "$FOLD" in
  training/fold)   IDX=training/prep/all857_indices.csv;  BIO=training/prep/job_bioassembly
                   CIF=training/prep/job_cifs;            ROLES=training/fold/chain_roles_all.csv
                   POOL=training/combined/pool.csv;;
  validation/fold) IDX=validation/prep/val83_indices.csv; BIO=validation/prep/job_bioassembly
                   CIF=validation/prep/job_cifs;          ROLES=validation/fold/chain_roles_all83.csv
                   POOL=validation/fold/pool.csv;;
  *) echo "no input set for fold $FOLD"; exit 2;;
esac
SCORES=$OUT/results_pinned_$(echo "$PART" | tr 'A-Z' 'a-z').csv
[ "$PART" = A ] && SCORES=$OUT/results_pinned2.csv   # the name poses_pinned2/argv_card4.txt records
LOG=$OUT/run_card4.log
ATT=$OUT/.launch_attempts

say "partition $PART: --nsample $NS, samples $LO-$HI, seed-base $SEED -> $OUT"
mkdir -p "$OUT"

# ---- GATE: one launch at a time, held for the life of the run on fd 9. ----
exec 9>"$OUT/.launch.lock"
if ! flock -n 9; then
  say "REFUSING: another launch of partition $PART holds $OUT/.launch.lock."
  exit 1
fi

# ---- GATE: THE POSES MUST LAND INSIDE THE FOLD THEY WERE READ FROM, asserted rather than
# assumed. The thing that went wrong earlier tonight was a train job that became a val83 job, so
# the invariant is checked instead of trusted. A val partition writing into training/fold, or the
# reverse, is a wrong-pool bug that is invisible once the tables are merged. ----
case "$OUT" in "$FOLD"/*) :;; *) say "REFUSING: --out-dir $OUT is not under $FOLD"; exit 1;; esac

# ---- GATE: every input must exist. A missing --roles or --pool-csv does not fail loudly; it
# yields zero scorable interfaces and the arm generates poses with no ipTM at all. ----
MISS=0
for f in "$FOLD/trunks" "$IDX" "$BIO" "$CIF" "$ROLES" "$POOL" \
         run_logging/pinned_partitions.py; do
  [ -e "$f" ] || { say "REFUSING: missing input $f"; MISS=1; }
done
[ "$MISS" = 0 ] || exit 1

# ---- GATE: the partition's pdb list, and it must be the size the partition is supposed to be.
# An --only that came back empty would silently become "no structures" and the run would exit 0
# having generated nothing; an --only that came back TOO BIG would generate out-of-scope poses. ----
IGN="${IGN:-}"
ONLY=$($PY -I run_logging/pinned_partitions.py --fold "$FOLD" --poses "$FOLD/poses_pinned" \
          --indices "$IDX" $IGN --emit "$EMIT") || { say "REFUSING: --emit $EMIT failed"; exit 1; }
[ -n "$ONLY" ] || { say "REFUSING: partition $EMIT is empty"; exit 1; }
GOT=$(echo "$ONLY" | tr ',' '\n' | grep -c .)
if [ "$GOT" != "$NST" ]; then
  say "REFUSING: partition $EMIT has $GOT structure(s), expected $NST."
  say "  The inventory moved since this table was written. Re-read"
  say "  'python -I run_logging/pinned_partitions.py' and update the case block above."
  exit 1
fi
say "partition $EMIT: $GOT structure(s)"

# ---- GATE: the sample id space $LO-$HI must be unused BY THESE STRUCTURES. Scoped, not global:
# 200-204 is in use across the board by arm 1, and partition B legitimately claims 200-204 because
# none of ITS structures were reached before arm 1 stopped. A global check would refuse B; an
# unscoped one would miss a real collision inside the partition. ----
CLASH=$(ONLY="$ONLY" LO="$LO" HI="$HI" FOLD="$FOLD" MINE="$SCORES" MYDIR="$OUT" $PY -I - <<'PYX'
import csv, glob, os, sys
R = os.environ["FOLD"]
only = {x.strip() for x in os.environ["ONLY"].split(",") if x.strip()}
lo, hi = int(os.environ["LO"]), int(os.environ["HI"])
# THIS PARTITION'S OWN OUTPUT DIRECTORY IS EXCLUDED, not merely its scores csv. Everything in
# that directory describes this partition's own poses by construction: the generator writes
# results_pinned2.csv there and the hourly DockQ loop writes dockq_pinned.csv there, scoring the
# very poses this run produced. Excluding only the scores csv was right until the DockQ loop
# started writing alongside it; after that, resuming partition A was refused by the scores of its
# own 4,102 completed units -- 2,740 pdb/sample pairs reported as a collision with "another
# batch". Everything OUTSIDE the directory is still checked, which is the collision this gate
# exists for and the one that is invisible once the tables are merged.
mine = os.environ.get("MINE", "")
mydir = os.path.abspath(os.environ.get("MYDIR", "")) if os.environ.get("MYDIR") else None
hits = []
for f in (glob.glob(f"{R}/poses_*/results_*.csv")
          + glob.glob(f"{R}/poses_*/dockq_*.csv")
          + [f"{R}/results_with_trunks.csv"]):
    if not os.path.exists(f) or (mine and os.path.abspath(f) == os.path.abspath(mine)):
        continue
    if mydir and os.path.dirname(os.path.abspath(f)) == mydir:
        continue
    try:
        with open(f) as fh:
            rd = csv.DictReader(fh)
            if "sample" not in (rd.fieldnames or []):
                continue
            bad = set()
            for r in rd:
                s = (r.get("sample") or "").strip()
                p = (r.get("pdb") or (r.get("iface") or "_").split("_")[0]).strip()
                if p in only and s.lstrip("-").isdigit() and lo <= int(s) <= hi:
                    bad.add((p, int(s)))
    except Exception as e:                                    # noqa: BLE001
        print(f"UNREADABLE {f}: {e}", file=sys.stderr)
        continue
    if bad:
        hits.append(f"{os.path.relpath(f, R)} -> {sorted(bad)[:6]} "
                    f"({len(bad)} pdb/sample pair(s))")
print("; ".join(hits))
PYX
)
if [ -n "$CLASH" ]; then
  say "REFUSING: sample ids $LO-$HI are already used by partition $EMIT structures: $CLASH"
  say "  This partition's own output dir ($OUT) is excluded, so a plain resume does not trip"
  say "  this. A hit here means ANOTHER batch already holds these ids for these structures, and"
  say "  generating over them would make two different poses share one id in the merged tables."
  exit 1
fi
say "sample id space $LO-$HI is unused by these $GOT structure(s)"

# ---- THE ARGV, BUILT ONCE and used for both the dry run and the launch, so the thing printed for
# review is byte-for-byte the thing that runs. Every path is copied from poses_pinned2/argv_card4.txt
# (itself copied from the live arm-1 process); only --out-dir, --scores-out, --nsample,
# --sample-base, --seed-base, --only and the seed window differ. ----
ARGS=(
  "$PY" -I run_logging/rediffuse_batch.py
  --fold "$FOLD"
  --indices "$IDX"
  --bio-dir "$BIO"
  --mmcif-dir "$CIF"
  --roles "$ROLES"
  --pool-csv "$POOL"
  --out-dir "$OUT"
  --scores-out "$SCORES"
  --nsample "$NS"
  --sample-base "$SB"
  --seed-base "$SEED"
  --pin-noise
  --min-seeds 15
  --max-seeds 15
  --only "$ONLY"
)

# ---- GATE: card 4, idle. A DRY RUN IS NOT GATED ON THE CARD -- capturing and reviewing the argv
# while something else holds the card is exactly when a dry run is wanted.
#
# THE 2,000 MiB FLOOR TOLERATES THE DELIBERATE HOLD, it is not generosity. gpu_hold.sh keeps a
# small block on card 4 so a neighbour does not read an idle-looking card as free; it has been
# resident since 2026-11-24 and reads 1,186 MiB (pid 2172461). If that hold is ever raised to the
# 10 GiB its own comment describes, this gate will refuse a legitimate launch -- pass IDLE_MIB=11000
# then, having checked that the only thing on the card IS the hold. ----
U=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$CARD" 2>/dev/null)
case "$U" in ''|*[!0-9]*) U=unreadable;; esac
say "card $CARD holds ${U} MiB of 97,887"
if [ "$DRY" = "1" ]; then
  say "DRY RUN: card gate skipped"
elif [ "$U" = unreadable ]; then
  say "REFUSING: card $CARD memory is unreadable."
  exit 1
elif [ "$U" -gt "$IDLE_MIB" ] && [ "$ALLOW_BUSY" != "1" ]; then
  say "REFUSING: card $CARD holds ${U} MiB, over the ${IDLE_MIB} MiB idle floor."
  say "  One GPU job at a time. Partition C1's peak is 68,535 MiB measured, so a co-resident"
  say "  second job can OOM it -- and rediffuse_batch swallows a per-unit exception and continues,"
  say "  so the OOM would be charged to the OTHER job as silently failed units."
  say "  Override with ALLOW_BUSY=1 only if you have decided the card can take both."
  exit 1
fi

# ---- GATE: quota headroom. 3,072 GiB hard limit, no grace period. The whole fill writes ~5 GiB of
# npz (measured: arm 1 is 1.7 GiB for 6,950 units x 5 poses, i.e. ~49 kB per pose), but it also
# unblocks a DockQ pass and a DeepRank feature pass whose graph hdf5 run ~67 kB per pose. ----
H=$(quota -u ebrahim 2>/dev/null | awk '/^ *\/dev\//{printf "%.0f", ($4-$2)/1048576}')
case "$H" in ''|*[!0-9]*) H=unreadable;; esac
say "quota headroom ${H} GiB of 3,072"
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
say "$ON_DISK unit(s) already have an npz in $OUT (0 = a fresh partition, more = a resume)"

# ---- THE ARGV RECORD, written before the launch and beside the poses, the way poses_extra2 and
# poses_extra3 recorded theirs. This is what a later reader joins the sample ids back to. ----
{
  echo "# pinned fill, partition $PART -- samples $LO-$HI, seed-base $SEED, --nsample $NS, card 4,"
  echo "# fold $FOLD."
  echo "# In scope: structures with all 15 seeds, capped to the 15 lowest seed ids (--min/--max-seeds 15)."
  echo "# $GOT structure(s) in this partition."
  # THE PROVENANCE NOTE IS PER FOLD. The first version printed train's arm-1 note into val83's
  # record too, so validation/fold/poses_pinned/argv_card4.txt asserted the wrong fold -- and that
  # file is exactly what a later reader joins sample ids back to.
  if [ "$FOLD" = training/fold ]; then
    echo "# Arm 1 is samples 200-204 at seed-base 555000 in training/fold/poses_pinned; a 10-draw"
    echo "# at 555000 would reproduce its first five poses, which is why partition A uses 555001."
  else
    echo "# val83 has no earlier pinned arm: its pose store was empty when this was written, so"
    echo "# seed-base 555000 is a first draw here and samples 200-214 come from one --nsample 15."
  fi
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
say "LAUNCHING partition $PART on card $CARD -- log $LOG"
echo "=== $PART START $(TZ=America/New_York date '+%-I:%M %p %Z') (${ON_DISK} unit(s) already done) ===" >> "$LOG"
# LAYERNORM_TYPE=openfold IS LOAD-BEARING: build_model exits without it.
CUDA_VISIBLE_DEVICES=$CARD LAYERNORM_TYPE=openfold "${ARGS[@]}" >> "$LOG" 2>&1
RC=$?
echo "=== $PART EXIT $RC $(TZ=America/New_York date '+%-I:%M %p %Z') ===" >> "$LOG"
echo "exit      $(TZ=America/New_York date '+%Y-%m-%d %-I:%M:%S %p %Z')  rc $RC" >> "$ATT"
say "partition $PART exited $RC"
# A NON-ZERO EXIT IS NOT A REASON TO RE-RUN BLINDLY. rediffuse_batch absorbs per-unit failures and
# still exits 0, so rc 0 with a "N failed" tail in the log is the case to look for; and any unit
# that got an npz but no ipTM row needs --rescore-only, not a regeneration, because a regenerated
# pose is a DIFFERENT pose than the one DockQ was computed from.
exit $RC
