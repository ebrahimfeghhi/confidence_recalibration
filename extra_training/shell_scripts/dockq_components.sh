#!/bin/bash
# DockQ's THREE COMPONENTS for ALL 15 poses per seed plus the pinned-noise poses, so "what
# varies within a seed" can be asked of fnat, iRMSD and LRMSD separately instead of only of the
# scalar they combine into.
#
# WHAT IT COVERS, and why in this order:
#   originals   samples 0-4, scored from their own cifs on disk -- no substitution, and no
#               sample_index permutation, because sample_cifs returns them in k order and k IS
#               the fold's sample id (verified: 30/30 rows reproduce results_with_trunks.csv
#               exactly). --fold selects train or validation.
#   extra       samples 100-104   } regenerated poses, rebuilt from npz into a template cif
#   extra2      samples 105-109   } the way the original scoring pass did it
#   pinned      samples 200-204, the pinned-diffusion-noise arm. STILL BEING GENERATED, so this
#               pass catches only what exists today and wants a re-run once generation ends.
#
# WHY A SEPARATE PASS AND A SEPARATE CSV. The hourly pinned pass appends to a csv whose header
# was written without these columns; widening its rows mid-file would corrupt it. So the
# components are opt-in (--with-components) and land in their own file. The hourly pass is
# byte-identical in behaviour and is deliberately NOT touched.
#
# IDEMPOTENT. dockq_poses_extra.py keys finished work on (iface, seed, sample) read back from
# --out, and the four sources use disjoint sample ids, so re-running costs one pass over the
# units and scores only what is missing. Safe to kill and restart, and safe to restart at a
# larger --workers once the hourly loops exit.
#
# CORES. 8 workers by default. The hourly DockQ pass peaks at 48 and the hourly DeepRank pass
# holds 32, which is 80 of the 90 this box allows us; 8 keeps the peak at 88. Raise with W=.
set -u
cd /home/ebrahim/confidence_recalibration/extra_training || exit 1
P=/home/ebrahim/Protenix/.venv/bin/python
OUT=training/fold/dockq_components.csv
W=${W:-8}

run() {  # label, then the flags that select the source
  echo "== $(TZ=America/New_York date '+%-I:%M %p %Z')  $1  workers $W"
  shift
  $P -I run_logging/dockq_poses_extra.py "$@" \
      --workers "$W" --with-components \
      --scratch /tmp/dockq_components --out "$OUT" 2>&1 | tail -4
}

run "train originals 0-4"   --originals --fold training/fold
run "val   originals 0-4"   --originals --fold validation/fold
for d in training validation; do
  [ -d "$d/fold/poses_extra"  ] && run "$d extra 100-104"  --poses-dir "$d/fold/poses_extra"  --sample-base 100
  [ -d "$d/fold/poses_extra2" ] && run "$d extra2 105-109" --poses-dir "$d/fold/poses_extra2" --sample-base 105
done
[ -d training/fold/poses_pinned ] && run "train pinned 200-204" --poses-dir training/fold/poses_pinned --sample-base 200
[ -d validation/fold/poses_pinned ] && run "val pinned 200-204" --poses-dir validation/fold/poses_pinned --sample-base 200

echo "== DONE $(TZ=America/New_York date '+%-I:%M %p %Z')  rows: $(( $(wc -l < $OUT) - 1 ))"
