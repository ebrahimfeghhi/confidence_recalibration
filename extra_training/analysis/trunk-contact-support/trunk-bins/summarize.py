"""Summarize the trunk's entire cross-chain distogram and locate its strongest predicted contacts."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2] / 'phases'))
from score import BOUNDS, float_block, load_unit, read_head

CUTOFF = 10.125
N_CLOSE = np.searchsorted(BOUNDS, CUTOFF, side='right')
N_TOP = 10


def summarize(rows, fold, weight, bias):
    z, tokens, coords = load_unit(rows, fold, weight)
    masses = np.zeros(64)
    frames = []
    for chain_pair, group in rows.groupby('model_pair', sort=False):
        ab, ag = (tokens[c] for c in chain_pair.split('+'))
        blocks = []
        for start in range(0, len(ab), 32):
            a = ab[start:start + 32]
            forward = float_block(z[a[:, None], ag]) @ weight.T + bias
            reverse = float_block(z[ag[:, None], a]) @ weight.T + bias
            p = softmax(forward + reverse.transpose(1, 0, 2), axis=2)
            masses += p.sum(axis=(0, 1), dtype=np.float64)
            blocks.append(p[:, :, :N_CLOSE].sum(axis=2, dtype=np.float64))
        contact = np.concatenate(blocks)
        top = np.argsort(-contact.ravel(), kind='stable')[:N_TOP]
        i, j = np.unravel_index(top, contact.shape)
        top_pairs = pd.DataFrame(dict(model_pair=chain_pair, ab_token=ab[i], ag_token=ag[j], p_close=contact[i, j]))
        for r in group.itertuples():
            xyz = coords[r.pose]
            touches = cdist(xyz[ab], xyz[ag]) <= CUTOFF
            expected = contact[touches].mean() if touches.any() else np.nan
            assert np.isclose(expected, r.trunk_contact_support, equal_nan=True, atol=2e-6)
            top_pairs[f'epitope_hit_{r.pose}'] = touches.any(axis=0)[j]
            top_pairs[f'pair_hit_{r.pose}'] = touches[i, j]
        frames.append(top_pairs)
    n_pairs = sum(len(tokens[a]) * len(tokens[b]) for a, b in
                  (pair.split('+') for pair in rows.model_pair.unique()))
    assert np.isclose(masses.sum(), n_pairs)
    masses /= n_pairs
    best = rows.sort_values(['dockq', 'pose'], ascending=[False, True]).iloc[0]
    top = pd.concat(frames, ignore_index=True).sort_values('p_close', kind='stable', ascending=False).head(N_TOP)
    # An identical antigen copy can switch between poses. Unassigned copies are untested in that pose.
    best_copy = top.loc[top.model_pair.eq(best.model_pair)]
    same_epitope = best_copy[['model_pair', 'ag_token', f'epitope_hit_{best.pose}']].drop_duplicates()
    pair_cols = [c for c in top if c.startswith('pair_hit_')]
    summary = dict(n_pairs=n_pairs, mean_bin=masses @ np.arange(1, 65), p_last=masses[-1],
                   top10_mean=top.p_close.mean(), max_p_close=top.p_close.max(),
                   best_pose=best.pose, best_dockq=best.dockq, best_copy_pairs=len(best_copy),
                   top_pairs_in_best=best_copy[f'pair_hit_{best.pose}'].sum(),
                   top_pairs_in_any=top[pair_cols].eq(True).any(axis=1).sum(),
                   best_copy_ag_residues=len(same_epitope),
                   top_ag_residues_in_best=same_epitope[f'epitope_hit_{best.pose}'].sum())
    return summary, masses, top


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    args = parser.parse_args()
    roster = pd.read_csv(HERE.parent / 'cb-10.125/scores.csv')
    weight, bias = read_head(args.checkpoint)
    summaries, mass_rows, pair_rows = [], [], []
    for (cohort, interface, seed), rows in roster.groupby(['cohort', 'interface', 'seed'], sort=False):
        split = {'train': 'training', 'val83': 'validation'}[rows.iloc[0].split]
        summary, masses, top = summarize(rows, args.data_root / split / 'fold', weight, bias)
        keys = dict(cohort=cohort, interface=interface, seed=seed)
        summaries.append(dict(**keys, **summary))
        for bin_id, mass in enumerate(masses, start=1):
            mass_rows.append(dict(**keys, bin=bin_id, probability=mass))
        pair_rows.append(top.assign(**keys))
    pd.DataFrame(summaries).to_csv(HERE/'trunks.csv', index=False)
    pd.DataFrame(mass_rows).to_csv(HERE/'bins.csv', index=False)
    pd.concat(pair_rows, ignore_index=True).to_csv(HERE/'top-pairs.csv', index=False)


if __name__ == '__main__':
    main()
