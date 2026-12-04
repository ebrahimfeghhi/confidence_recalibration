#!/usr/bin/env python
"""HOW MANY INTERFACES BOTH REWARD SEED DIVERSITY AND STILL HAVE POSE HEADROOM?

THE QUESTION. Two quantities per interface, at a matched pool of 15 candidates:

  SELECTION GAIN   what the selector picks from 15 seeds x 1 pose, minus what it picks from
                   1 seed x 15 poses. Both pools hold 15 candidates, so pool size is held fixed
                   and the only difference is whether the 15 came from 15 trunks or from one. A
                   large value means the selector CAN use across-seed variation.

  ORACLE GAIN      the best pose in 15 seeds x 15 poses, minus the best in 15 seeds x 1 pose.
                   A large value means there IS real quality hiding inside the seeds.

An interface with both is one where the selector demonstrably works across seeds and there is
something within seeds for it to find -- the population where "it cannot rank poses inside a
seed" is a statement about the selector rather than about missing headroom.

THE AVERAGING. `1 seed x 15 poses` is averaged over which of the 15 seeds you got, exactly. The
two arms that take one random pose per seed cannot be enumerated (15^15 combinations), so they
are Monte Carlo over --draws draws, the same 300 paired draws the figures use, and the SAME draw
feeds the selected and oracle arms so the two are paired.

THE THRESHOLD IS SWEPT, not chosen -- "big" is the reader's call, so the table reports several.
"""
import argparse
import collections
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", default=f"{ROOT}/training/fold/abag_all_results.csv")
    ap.add_argument("--split", default="train")
    ap.add_argument("--dataset", default="sabdab")
    ap.add_argument("--score", default="iptm", help="selector column: iptm or deeprank_dockq")
    ap.add_argument("--seeds", type=int, default=15, help="seeds in the diverse arm")
    ap.add_argument("--poses", type=int, default=15, help="poses per seed in the redundant arm")
    ap.add_argument("--draws", type=int, default=300)
    ap.add_argument("--rng", type=int, default=0)
    ap.add_argument("--thresholds", default="0.05,0.10,0.20,0.30")
    ap.add_argument("--dump", default="", help="write the per-interface table here")
    a = ap.parse_args()

    import numpy as np

    # ---- dockq and the selector score, per (interface, seed, pose) ------------------------
    dq = collections.defaultdict(dict)
    sc = collections.defaultdict(dict)
    for r in csv.DictReader(open(a.master)):
        if r["dataset"] != a.dataset or r["split"] != a.split or not r["dockq"]:
            continue
        if not r.get(a.score):
            continue
        k = (int(r["seed"]), int(r["pose"]))
        dq[r["interface"]][k] = float(r["dockq"])
        sc[r["interface"]][k] = float(r[a.score])

    rng = np.random.default_rng(a.rng)
    rows, skipped = [], collections.Counter()
    for iface in sorted(dq):
        by_seed = collections.defaultdict(list)
        for (s, p), v in dq[iface].items():
            if (s, p) in sc[iface]:
                by_seed[s].append((p, v, sc[iface][(s, p)]))
        full = [s for s in by_seed if len(by_seed[s]) >= a.poses]
        if len(full) < a.seeds:
            skipped["too few complete seeds"] += 1
            continue
        seeds = sorted(full)[:a.seeds]
        # Q[i, j] dockq and S[i, j] score of seed i's pose j
        Q = np.array([[v for _p, v, _s in sorted(by_seed[s])][:a.poses] for s in seeds])
        S = np.array([[x for _p, _v, x in sorted(by_seed[s])][:a.poses] for s in seeds])

        # ARM A  1 seed x `poses`: exact over which seed you got
        a_sel = float(np.mean(Q[np.arange(len(seeds)), S.argmax(1)]))
        a_ora = float(np.mean(Q.max(1)))

        # ARMS B and C  `seeds` seeds x 1 random pose, the same draw for selected and oracle
        j = rng.integers(0, a.poses, size=(a.draws, len(seeds)))
        i = np.arange(len(seeds))[None, :]
        Qd, Sd = Q[i, j], S[i, j]                      # (draws, seeds)
        b_sel = float(np.mean(Qd[np.arange(a.draws), Sd.argmax(1)]))
        c_ora = float(np.mean(Qd.max(1)))

        d_ora = float(Q.max())                          # ARM D  all seeds x all poses, exact
        rows.append((iface, b_sel - a_sel, d_ora - c_ora, a_sel, b_sel, c_ora, d_ora))

    if not rows:
        print(f"nothing comparable: {dict(skipped)}")
        return 1

    sel = np.array([r[1] for r in rows])
    ora = np.array([r[2] for r in rows])
    n = len(rows)
    print(f"{n} interface(s) with >= {a.seeds} seeds that each have {a.poses} poses"
          + (f"   (skipped: {dict(skipped)})" if skipped else ""))
    print(f"selector = {a.score}, {a.draws} draws\n")
    print(f"  mean selection gain  (15 seeds x 1 pose) - (1 seed x 15 poses) = {sel.mean():+.4f}")
    print(f"  mean oracle gain     (15 x 15) - (15 x 1)                      = {ora.mean():+.4f}\n")
    print(f"  {'threshold':>10}{'selection gain':>16}{'oracle gain':>14}{'BOTH':>8}{'both %':>9}")
    for t in [float(x) for x in a.thresholds.split(",")]:
        ns, no = int((sel >= t).sum()), int((ora >= t).sum())
        nb = int(((sel >= t) & (ora >= t)).sum())
        print(f"  {t:>10.2f}{ns:>16d}{no:>14d}{nb:>8d}{nb / n:>8.1%}")

    t = 0.10
    big_s, big_o = sel >= t, ora >= t
    print(f"\n  2x2 at {t:.2f}:")
    print(f"    {'':<22}{'oracle gain big':>18}{'oracle gain small':>20}")
    print(f"    {'selection gain big':<22}{int((big_s & big_o).sum()):>18d}"
          f"{int((big_s & ~big_o).sum()):>20d}")
    print(f"    {'selection gain small':<22}{int((~big_s & big_o).sum()):>18d}"
          f"{int((~big_s & ~big_o).sum()):>20d}")
    print(f"\n  correlation of the two gains: {np.corrcoef(sel, ora)[0, 1]:+.3f}")

    if a.dump:
        with open(a.dump, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["interface", "selection_gain", "oracle_gain", "sel_1seed_15poses",
                        "sel_15seeds_1pose", "oracle_15seeds_1pose", "oracle_15seeds_15poses"])
            for r in sorted(rows, key=lambda x: -min(x[1], x[2])):
                w.writerow([r[0]] + [f"{v:.4f}" for v in r[1:]])
        print(f"\n  per-interface table -> {a.dump}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
