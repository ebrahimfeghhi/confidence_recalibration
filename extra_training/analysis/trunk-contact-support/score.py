"""Mean trunk probability within a specified distance cutoff on observed model-chain contacts, one row per pose."""
import argparse
from pathlib import Path
import sys

import gemmi
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
import torch

HERE = Path(__file__).resolve().parent
BOUNDS = np.linspace(2.3125, 21.6875, 63)
CUTOFF = 5.125
N_BINS = int(np.searchsorted(BOUNDS, CUTOFF, side="right"))
SAMPLES = {0, 1, 2, 3, 4, *range(100, 110)}
assert BOUNDS[N_BINS - 1] == CUTOFF


def read_head(checkpoint):
    params = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    state = params.get("model", params)
    def parameter(name):
        [tensor] = [v for k, v in state.items() if k.endswith("distogram_head.linear." + name)]
        return tensor.detach().float().numpy().copy()
    weight, bias = parameter("weight"), parameter("bias")
    assert weight.shape[0] == bias.size == len(BOUNDS) + 1
    return weight, bias


def float_block(z):
    if z.dtype == np.uint16:  # The pose cache stores bfloat16 as its raw bits.
        return (z.astype(np.uint32) << 16).view(np.float32)
    return z.astype(np.float32, copy=False)


def original_index(original, model, pair, tokens):
    matches = set(range(len(original)))
    for chain in pair:
        residues = [r for r in model[chain] if gemmi.find_tabulated_residue(r.name).is_amino_acid()]
        atoms = [r.find_atom("CB", "*") or r.find_atom("CA", "*") for r in residues]
        assert len(atoms) == len(tokens[chain]) and all(a is not None for a in atoms)
        xyz = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in atoms])
        delta = np.abs(original[:, tokens[chain]] - xyz).max(axis=(1, 2))
        matches.intersection_update(np.flatnonzero(delta < .012))
    [idx] = matches
    return idx


def load_unit(group, fold, weight):
    from phase_j_build_cache import sample_cifs, seed_dir
    from phase_j_rescore_cache import npy_memmap
    first = group.iloc[0]
    pdb, seed = first.structure, int(first.seed)
    archive = fold / "trunks" / pdb / f"free_{seed}.npz"
    z = npy_memmap(str(archive), "z_trunk")
    with np.load(archive) as f:
        if z is None:
            z = f["z_trunk"]
        asym = f["ci_feat_asym_id"]
        atom_to_token = f["ci_feat_atom_to_token_idx"]
        rep = f["ci_feat_distogram_rep_atom_mask"].astype(bool)
        np.testing.assert_array_equal(atom_to_token[rep], np.arange(len(asym)))
        original = f["ci_coordinate"][:, rep]
    assert z.shape == (len(asym), len(asym), weight.shape[1])
    tokens = {chr(65+i): np.flatnonzero(asym == a) for i, a in enumerate(np.unique(asym))}
    cifs = sample_cifs(seed_dir(str(fold), pdb, seed), pdb)
    assert len(cifs) == 5
    coords, indices = {}, []
    for r in group[group.pose < 5].itertuples():
        model = gemmi.read_structure(cifs[r.pose])[0]
        idx = original_index(original, model, r.model_pair.split("+"), tokens)
        coords[r.pose] = original[idx]
        indices.append(idx)
    assert sorted(indices) == list(range(5))
    for offset, batch in [(100, "poses_extra"), (105, "poses_extra2")]:
        with np.load(fold / batch / pdb / f"free_{seed}.npz") as f:
            np.testing.assert_array_equal(f["atom_to_token_idx"], atom_to_token)
            np.testing.assert_array_equal(f["asym_id"], asym)
            assert str(f["pdb"].item()).lower() == pdb
            xyz = f["coords"][:, rep]
            assert xyz.shape == original.shape
            coords.update({i+offset: x for i, x in enumerate(xyz)})
    return z, tokens, coords


def score_unit(group, fold, weight, bias, cutoff=CUTOFF):
    n_bins = int(np.searchsorted(BOUNDS, cutoff, side="right"))
    if cutoff not in BOUNDS:
        raise ValueError("Use an exact distogram bin boundary.")
    first = group.iloc[0]
    pdb, seed = first.structure, int(first.seed)
    z, tokens, coords = load_unit(group, fold, weight)
    result = []
    for pair, poses in group.groupby("model_pair", sort=False):
        a, b = [tokens[c] for c in pair.split("+")]
        pose_ids = poses.pose.to_list()
        sums = np.zeros(len(poses))
        counts = np.zeros(len(poses), dtype=int)
        nll = np.zeros(len(poses))
        for k in range(0, len(a), 32):
            ar = a[k:k+32]
            forward = float_block(z[ar[:, None], b[None, :]]) @ weight.T + bias
            reverse = float_block(z[b[:, None], ar[None, :]]) @ weight.T + bias
            logits = forward + reverse.transpose(1, 0, 2)
            logp = logits - logsumexp(logits, axis=-1, keepdims=True)
            prob = np.exp(logp[:, :, :n_bins]).sum(axis=-1, dtype=np.float64)
            i, j = np.indices(prob.shape)
            for t, sample in enumerate(pose_ids):
                xyz = coords[sample]
                distances = cdist(xyz[ar], xyz[b])
                assert np.isfinite(distances).all()
                mask = distances <= cutoff
                bins = np.searchsorted(BOUNDS, distances, side="left")
                assert np.array_equal(mask, bins < n_bins)
                counts[t] += np.count_nonzero(mask)
                sums[t] += prob[mask].sum(dtype=np.float64)
                nll[t] -= logp[i, j, bins].sum(dtype=np.float64)
        for sample, total, count, loss in zip(pose_ids, sums, counts, nll):
            score = total / count if count else np.nan
            assert not count or 0 <= score <= 1
            result.append(dict(structure=pdb, interface=first.interface, seed=seed, pose=sample,
                               contacts=count, trunk_contact_support=score,
                               all_pair_loss=loss/(len(a)*len(b))))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--data-root", type=Path, required=True, help="extra_training directory containing training and validation")
    p.add_argument("--poses", type=Path, default=HERE / "poses.csv")
    p.add_argument("--cutoff", type=float, choices=[5.125, 10.125], default=CUTOFF)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    sys.path.insert(0, str(HERE.parents[1] / "phases"))
    roster = pd.read_csv(args.poses)
    weight, bias = read_head(args.checkpoint)
    key = ["structure", "interface", "seed", "pose"]
    assert not roster.duplicated(key).any()
    scored = []
    folders = {"train": "training", "val83": "validation"}
    for (split, _, _, _), g in roster.groupby(["split", *key[:3]], sort=False):
        assert len(g) == 15 and set(g.pose) == SAMPLES
        scored.extend(score_unit(g, args.data_root / folders[split] / "fold", weight, bias, args.cutoff))
    rows = roster.merge(pd.DataFrame(scored), on=key, validate="one_to_one")
    assert len(rows) == len(roster)
    if args.cutoff != CUTOFF:
        rows["cutoff_angstrom"] = args.cutoff
    directory = HERE if args.cutoff == CUTOFF else HERE / f"cb-{args.cutoff}"
    output = args.output or directory / "scores.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(output, index=False)

if __name__ == "__main__":
    main()
