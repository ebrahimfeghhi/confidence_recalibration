#!/usr/bin/env python
"""ONE DeepRank score table per split, from the per-pair csvs that the feature runs leave behind.

WHY THIS EXISTS. DeepRank's scores arrived in two shapes from two runs. The original scoring run
(training/runs/deeprank_ab_cpu/score_training.py) wrote one csv per antibody-antigen pair under
.../scores/ and DISCARDED the graphs, covering samples 0-4 only. This session's run
(run_logging/deeprank_features.py) keeps the graphs and writes its own predictions csv beside each
one, covering 0-4, 100-104 and 105-109. The old store is a strict subset: all 42,093 of its scores
appear in the new files and agree to 2.4e-7, which is float32 rounding. So there is nothing to
merge between them -- there is one source of truth and 1,077 files of it per batch, which is why
nobody could say where "the DeepRank results" were.

WHAT THIS WRITES. <fold>/deeprank_scores.csv, one row per (pdb, antigen, seed, sample), with the
batch tag kept so a row can be traced back to the file it came from. Rebuild it any time; it reads
only and never writes into deeprank_features/.

THE KEY IS AN ANTIGEN, NOT AN INTERFACE, and that matters for joining it to the master table.
DeepRank scores a whole antibody-antigen complex, so one score covers BOTH the heavy-antigen and
the light-antigen interface of that antigen. The master is per interface, so a join duplicates the
score across those two rows. That is correct and is not a bug, but a column called
deeprank_dockq on an interface row is not an interface-specific quantity and should not be read as
one.

POSES WITH NO CONTACTS ARE ABSENT BY CONSTRUCTION, not lost. pdb2sql finds no contact atoms, the
graph is never built, and DeepRank has nothing to score -- 2.1% of poses on the 10-pose batch.
Those are DockQ ~ 0 poses, so a consumer wanting a complete ranking can place a missing score last
for free rather than treating the gap as a failure. --report prints how many per batch.
"""
import argparse
import collections
import csv
import glob
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLS = ["pdb", "antigen", "seed", "sample", "predicted_dockq",
        "HL_contact_flag", "vdw_clash_flag", "batch"]


def rows_from(path):
    """(pdb, antigen, seed, sample, score, flags, batch) for one pair's predictions csv."""
    base = os.path.basename(path)
    stem = base[:-len("_predictions.csv")]
    pair, _, batch = stem.partition("__")
    pdb, _, antigen = pair.partition("_")
    with open(path) as fh:
        for r in csv.DictReader(fh):
            ident = (r.get("pdb_id") or "").strip()
            if not ident.startswith("pose"):
                continue
            seed, _, sample = ident[4:].partition("s")
            value = (r.get("predicted_dockq") or "").strip()
            if not value:
                yield None, (pdb, antigen, batch)       # scored row with an empty score
                continue
            try:
                yield {
                    "pdb": pdb, "antigen": antigen,
                    "seed": int(seed), "sample": int(sample),
                    "predicted_dockq": f"{float(value):.6f}",
                    "HL_contact_flag": r.get("HL_contact_flag", ""),
                    "vdw_clash_flag": r.get("vdw_clash_flag", ""),
                    "batch": batch,
                }, None
            except ValueError:
                yield None, (pdb, antigen, batch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-dir", default=f"{ROOT}/training/fold/deeprank_features")
    ap.add_argument("--out", default=f"{ROOT}/training/fold/deeprank_scores.csv")
    ap.add_argument("--report", action="store_true",
                    help="also print per-batch coverage and how many poses have no score")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.features_dir, "*_predictions.csv")))
    if not files:
        raise SystemExit(f"STOP: no *_predictions.csv under {a.features_dir}")

    out, bad = {}, collections.Counter()
    per_batch = collections.Counter()
    pairs_per_batch = collections.defaultdict(set)
    for f in files:
        for row, err in rows_from(f):
            if row is None:
                bad[err[2]] += 1
                continue
            key = (row["pdb"], row["antigen"], row["seed"], row["sample"])
            # A POSE BELONGS TO ONE BATCH. The batches partition the sample ids (0-4, 100-104,
            # 105-109), so a repeat means two files claim the same pose and the tags are wrong.
            if key in out and out[key]["batch"] != row["batch"]:
                raise SystemExit(
                    f"STOP: {key} appears in batch {out[key]['batch']} and {row['batch']}. The "
                    f"batches are supposed to partition the sample ids; a pose in two of them "
                    f"means a --samples/--tag mismatch and the table cannot say which score is "
                    f"which pose.")
            out[key] = row
            per_batch[row["batch"]] += 1
            pairs_per_batch[row["batch"]].add((row["pdb"], row["antigen"]))

    tmp = a.out + ".part"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        for k in sorted(out):
            w.writerow(out[k])
    os.replace(tmp, a.out)

    print(f"{len(files)} predictions file(s) -> {len(out)} pose score(s) -> "
          f"{os.path.relpath(a.out, ROOT)}")
    if a.report:
        print(f"\n{'batch':<14}{'pairs':>7}{'pose scores':>13}{'blank':>8}")
        for b in sorted(per_batch):
            print(f"{b:<14}{len(pairs_per_batch[b]):7}{per_batch[b]:13}{bad[b]:8}")
        n_seed = collections.Counter()
        for pdb, ag, seed, _s in out:
            n_seed[(pdb, ag, seed)] += 1
        hist = collections.Counter(n_seed.values())
        print("\nposes scored per (pdb, antigen, seed) -- 15 is complete, less means DeepRank "
              "found no antibody-antigen contact in the rest:")
        for k in sorted(hist):
            print(f"  {k:3} pose(s): {hist[k]:6} unit(s)")


if __name__ == "__main__":
    main()
