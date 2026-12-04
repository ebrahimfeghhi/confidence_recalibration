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
    # WHY THIS IS NOT JUST "LAST ONE WINS". The tags are supposed to partition the sample ids and
    # usually do, so an unexplained repeat is a real --samples/--tag mismatch and must stay a hard
    # stop. pinned15 vs pinned is the one case where the overlap is deliberate: pinned15 covers
    # 200-214 and the older pinned graphs cover 200-204, kept on disk so the 5-pose figures keep
    # working. Naming the precedence explicitly says which overlaps are intended and leaves every
    # other one fatal. MEASURED on the 39,296 poses the two tags share: max |diff| 1e-06, mean
    # 7.6e-11, 39,293 bit-identical, and pinned15 is a strict superset (0 poses only in pinned) --
    # so preferring it loses nothing.
    ap.add_argument("--prefer-tag", action="append", default=[], metavar="TAG",
                    help="batch tag that wins when two batches claim the same pose, highest "
                         "priority first; repeat for a precedence list. Without it, and for any "
                         "pair where neither tag is listed, a repeat is still a hard stop.")
    a = ap.parse_args()
    rank = {t: i for i, t in enumerate(a.prefer_tag)}

    files = sorted(glob.glob(os.path.join(a.features_dir, "*_predictions.csv")))
    if not files:
        raise SystemExit(f"STOP: no *_predictions.csv under {a.features_dir}")

    out, bad = {}, collections.Counter()
    superseded = collections.Counter()
    for f in files:
        for row, err in rows_from(f):
            if row is None:
                bad[err[2]] += 1
                continue
            key = (row["pdb"], row["antigen"], row["seed"], row["sample"])
            # A POSE BELONGS TO ONE BATCH. The batches partition the sample ids (0-4, 100-104,
            # 105-109), so a repeat means two files claim the same pose and the tags are wrong --
            # unless --prefer-tag names the precedence, which is how the deliberate pinned15/pinned
            # overlap is declared.
            if key in out and out[key]["batch"] != row["batch"]:
                old_b, new_b = out[key]["batch"], row["batch"]
                if old_b not in rank and new_b not in rank:
                    raise SystemExit(
                        f"STOP: {key} appears in batch {old_b} and {new_b}. The batches are "
                        f"supposed to partition the sample ids; a pose in two of them means a "
                        f"--samples/--tag mismatch and the table cannot say which score is which "
                        f"pose. Pass --prefer-tag if the overlap is intended.")
                # An unlisted tag ranks below every listed one, so naming only the winner is enough.
                # KEYED (winner, loser). The branch that continues KEEPS the row already in
                # `out`, so there the winner is old_b -- getting this pair backwards printed the
                # precedence inverted while writing the right table, which is the worst kind of
                # wrong because the data looks fine.
                if rank.get(new_b, len(rank)) >= rank.get(old_b, len(rank)):
                    superseded[(old_b, new_b)] += 1
                    continue
                superseded[(new_b, old_b)] += 1
            out[key] = row

    # COUNTED FROM `out`, NOT FROM THE ROWS READ. With a precedence in play those differ: a pose
    # read from pinned and then superseded by pinned15 would otherwise be counted under both, and
    # the per-batch table would add up to more poses than the file has.
    per_batch = collections.Counter(r["batch"] for r in out.values())
    pairs_per_batch = collections.defaultdict(set)
    for r in out.values():
        pairs_per_batch[r["batch"]].add((r["pdb"], r["antigen"]))

    tmp = a.out + ".part"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        for k in sorted(out):
            w.writerow(out[k])
    os.replace(tmp, a.out)

    print(f"{len(files)} predictions file(s) -> {len(out)} pose score(s) -> "
          f"{os.path.relpath(a.out, ROOT)}")
    for (winner, loser), n in sorted(superseded.items()):
        print(f"  {n} pose(s) taken from {winner} rather than {loser} (--prefer-tag)")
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
