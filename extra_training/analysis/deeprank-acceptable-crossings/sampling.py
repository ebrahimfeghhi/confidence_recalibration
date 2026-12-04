"""Sampling schedule shared with the SAbDab2 seed-scaling figure."""
import numpy as np
import pandas as pd

KEY = ["structure", "interface", "seed", "pose"]
POSE_IDS = np.array([*range(5), *range(100, 110)])
N = len(POSE_IDS)
DRAWS = 300


def sampled_interfaces(master, score_column, *, n_draws=DRAWS):
    """Yield matched draw indices [draw, seed, pose] and deterministic score priorities."""
    cols = [*KEY, "dataset", "pose_set", "dockq", score_column]
    data = pd.read_csv(master, usecols=cols)
    use = data.dataset.eq("sabdab") & (
        (data.pose_set.eq("orig") & data.pose.between(0, 4)) |
        (data.pose_set.eq("regen") & data.pose.between(100, 109)))
    data = data.loc[use].sort_values(KEY)
    assert not data.duplicated(KEY).any()
    assert np.isfinite(data.dockq).all()
    complete = data[data.groupby(KEY[:3]).pose.transform("size").eq(N)]
    cohort = complete[complete.groupby(KEY[:2]).seed.transform("nunique").ge(N)]
    seed_pool = data.groupby("structure").seed.unique()
    seed_rng = np.random.default_rng(20261128)
    pose_rng = np.random.default_rng(20261129)
    for pdb, group in cohort.groupby("structure"):
        all_seeds = np.sort(seed_pool[pdb])
        shape = (n_draws, len(all_seeds))
        seed_priority = seed_rng.random(shape)
        first = seed_rng.integers(5, size=shape)
        # Share sample identities across interfaces of a structure. The original
        # sample is first, followed by a permutation of the remaining 14.
        pose_priority = pose_rng.random((*shape, N))
        np.put_along_axis(pose_priority, first[:, :, None], -1, axis=2)
        pose_order = pose_priority.argsort(axis=2)
        # Advance the RNG on the same structures as Figure 2 before filtering
        # unscored seeds. Thus shared structures retain paired physical draws.
        group = group[np.isfinite(group[score_column])]
        group = group[group.groupby(KEY[:3])[score_column].transform("size").eq(N)]
        for _, site in group.groupby("interface"):
            seeds = site.seed.unique()
            if len(seeds) < N:
                continue
            np.testing.assert_array_equal(site.pose.to_numpy().reshape(-1,N),
                                          np.tile(POSE_IDS, (len(seeds),1)))
            cols = np.searchsorted(all_seeds, seeds)
            chosen = seed_priority[:,cols].argsort(axis=1)[:,:N]
            samples = pose_order[np.arange(n_draws)[:,None], cols[chosen]]
            ids = N*chosen[:,:,None] + samples
            q = site.dockq.to_numpy()
            # Sorting stable on the seed/sample-sorted input implements ipTM ties.
            ordered = np.argsort(-site[score_column].to_numpy(), kind="stable")
            priority = np.argsort(ordered)
            yield pdb, ids, q, priority, ordered
