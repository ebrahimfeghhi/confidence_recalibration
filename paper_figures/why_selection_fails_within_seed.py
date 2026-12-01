"""Is the scorer missing the good poses, or fooled by the bad ones?

THE QUESTION. Both selectors convert far less of the diffusion headroom than of the trunk
headroom. "Selection is worse" is compatible with two opposite faults, and they call for
different fixes:

  BLIND TO THE GOOD   the best pose is there, and the scorer simply does not see that it is
                      good -- it lands mid-pack in the scorer's order. A calibration or a
                      re-weighting could still surface it.
  FOOLED BY THE BAD   the scorer recognises the good pose fine, but something it likes even
                      more sits on a genuinely poor pose and outranks it. That is a false
                      positive problem, and no amount of boosting the good pose helps.

TWO STATISTICS, both read on the same pools, that separate them.

  RANK OF THE TRUTH   where the pose with the highest true DockQ lands in the SCORER's order,
                      as a percentile (100 = the scorer also put it first, 50 = mid-pack, 0 =
                      the scorer put it last). Falling towards 50 is "blind to the good".
  TRUTH OF THE PICK   where the scorer's own top pick lands in the TRUE order, as a percentile
                      (100 = it really was the best). Falling towards 50 is "fooled by the bad".

They are not redundant. A scorer that is pure noise sends both to 50 together. A scorer that
ranks most poses sensibly but has one bad blind spot keeps the first high and drops the second.
A scorer that is mildly right everywhere but never confident keeps the second high-ish and
drops the first. The PAIR is the diagnosis, which is why one number was never going to answer
this.

Read within a seed and across seeds on the same interfaces, so the comparison is the arm and
not the cohort. Percentiles rather than raw DockQ because an interface whose poses are all bad
and one whose poses are all good must count equally.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

N = 15
POSES = np.array([*range(5), *range(100, 110)])
DRAWS = 300
SCORES = [("iptm", "ipTM"), ("deeprank_dockq", "DeepRank-Ab")]


def pct(order, idx):
    """Percentile of position `idx` within `order` (higher = nearer the top of that order)."""
    n = order.shape[-1]
    return 100.0 * (n - order[..., idx]) / (n - 1) if n > 1 else np.nan


def stats_for(q, s):
    """(rank of the truth, truth of the pick) for one pool: q = DockQ, s = score, both [k, N]."""
    rq = rankdata(-q, axis=1)                 # 1 = best DockQ
    rs = rankdata(-s, axis=1)                 # 1 = best score
    best = q.argmax(axis=1)                   # the truly best pose
    pick = s.argmax(axis=1)                   # what the scorer takes
    rows = np.arange(len(q))
    truth_rank = 100.0 * (N - rs[rows, best]) / (N - 1)
    pick_truth = 100.0 * (N - rq[rows, pick]) / (N - 1)
    return truth_rank.mean(), pick_truth.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", required=True)
    ap.add_argument("--stem", default="why_selection_fails_within_seed")
    a = ap.parse_args()

    cols = ["dataset", "structure", "interface", "seed", "pose", "pose_set", "dockq",
            *[c for c, _ in SCORES]]
    m = pd.read_csv(a.master, usecols=cols)
    keep = m.dataset.eq("sabdab") & (
        (m.pose_set.eq("orig") & m.pose.between(0, 4)) |
        (m.pose_set.eq("regen") & m.pose.between(100, 109)))
    m = m[keep].dropna(subset=["dockq", *[c for c, _ in SCORES]])
    full = m.groupby(["interface", "seed"]).pose.transform("nunique").eq(N)
    m = m[full]
    ok = m.groupby("interface").seed.nunique()
    m = m[m.interface.isin(ok[ok >= N].index)]
    first = m.groupby("interface").seed.transform(lambda s: s.isin(np.sort(s.unique())[:N]))
    m = m[first].sort_values(["interface", "seed", "pose"])

    rng = np.random.default_rng(0)
    rows = []
    for interface, g in m.groupby("interface", sort=True):
        if len(g) != N * N:
            continue
        q = g.dockq.to_numpy().reshape(N, N)
        draws = rng.integers(N, size=(DRAWS, N))
        take = np.arange(N)[None, :]
        for col, label in SCORES:
            s = g[col].to_numpy(float).reshape(N, N)
            tr_w, pt_w = stats_for(q, s)                                   # within a seed
            tr_a, pt_a = stats_for(q[take, draws], s[take, draws])         # across seeds
            rows.append((interface, g.structure.iloc[0], label,
                         tr_w, pt_w, tr_a, pt_a))

    d = pd.DataFrame(rows, columns=["interface", "structure", "selector",
                                    "truth_rank_within", "pick_truth_within",
                                    "truth_rank_across", "pick_truth_across"])
    d.to_csv(Path(__file__).resolve().parent / f"{a.stem}.csv", index=False)

    print(f"\n{d.interface.nunique()} interfaces, {d.structure.nunique()} structures. "
          f"50 = indifferent, 100 = perfect.\n")
    print(f"{'selector':13s} {'':9s} {'rank of the truth':>18s} {'truth of the pick':>19s}")
    for label in [l for _, l in SCORES]:
        g = d[d.selector.eq(label)]
        for arm, a1, a2 in (("across seeds", "truth_rank_across", "pick_truth_across"),
                            ("within a seed", "truth_rank_within", "pick_truth_within")):
            print(f"{label:13s} {arm:13s} {g[a1].mean():14.1f} {g[a2].mean():19.1f}")
        dr = g.truth_rank_across.mean() - g.truth_rank_within.mean()
        dp = g.pick_truth_across.mean() - g.pick_truth_within.mean()
        # WHICHEVER DROP IS LARGER IS NOT AUTOMATICALLY THE DIAGNOSIS. The two statistics fall
        # together when a scorer simply carries less information on that axis, and apart only
        # when the fault is one-sided, so a verdict is only earned once the difference between
        # the drops is bigger than the noise on it. Paired by interface, since both come from
        # the same pools.
        da = (g.truth_rank_across - g.truth_rank_within).to_numpy()
        db = (g.pick_truth_across - g.pick_truth_within).to_numpy()
        diff = da - db
        se = diff.std(ddof=1) / np.sqrt(len(diff))
        if abs(diff.mean()) < 1.96 * se:
            worse = (f"neither: the two drops are the same to within noise "
                     f"({diff.mean():+.1f} +- {1.96 * se:.1f}), which is what a scorer that has "
                     f"simply lost information looks like")
        else:
            worse = ("blind to the good" if diff.mean() > 0 else "fooled by the bad") + \
                    f" ({diff.mean():+.1f} +- {1.96 * se:.1f})"
        print(f"{'':13s} {'drop':13s} {dr:14.1f} {dp:19.1f}")
        print(f"{'':13s} -> {worse}\n")
    print(f"wrote {a.stem}.csv")


if __name__ == "__main__":
    main()
