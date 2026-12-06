"""Geometry and reproducible sampling for the antibody–antigen crop pool."""

import binascii
import os

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANCHOR_A = 15.0
SEEDS = range(500000, 500015)


def unit_tensors(fold, pdb, seed):
    """(asym, has_frame, frame_atom_index, rep_atom_mask, trunk, label) or None. From itm_ceiling."""
    tp = os.path.join(ROOT, fold, "trunks", pdb, f"free_{seed}.npz")
    lp = os.path.join(ROOT, fold, "labels", pdb, f"free_{seed}.npz")
    if not (os.path.exists(tp) and os.path.exists(lp)):
        return None
    tr = np.load(tp, allow_pickle=True)
    lb = np.load(lp, allow_pickle=True)
    return (torch.as_tensor(tr["ci_feat_asym_id"]).long(),
            torch.as_tensor(lb["lf_has_frame"]).bool(),
            torch.as_tensor(lb["lf_frame_atom_index"]).long(),
            torch.as_tensor(lb["lf_pae_rep_atom_mask"]).bool(),
            tr, lb)


def token_geometry(lb, rep):
    """(token xyz [N,3] float32, resolved mask [N] bool) from the TRUE structure of pose 0.

    Protenix crops the ground-truth bioassembly, so the distances that define the crop come from
    true coordinates. Representative atoms are the token positions.
    """
    xyz = torch.as_tensor(lb["label_coordinate"][0]).float()
    msk = torch.as_tensor(lb["label_coordinate_mask"][0]).bool()
    return xyz[rep], msk[rep]


def sample_crops_pair_anchor(xyz, resolved, chain_id, ifaces, crop_size, n_crops, rng_seed):
    """Crops whose ANCHOR must sit at a scored interface, not just any inter-chain contact.

    THE CHANGE, AND ONLY THIS CHANGE. Protenix's get_interface_token accepts a contact with ANY
    distinct chain -- `chain_id[None,:] != chain_id[:,None]` -- so on an antibody-antigen complex a
    heavy-chain token qualifies by packing against the light chain, and an anchor there crops away
    from the epitope. 27.6% of its crops left the scored interface with no surviving cross-chain
    row at all. Here a token is eligible only if it is within ANCHOR_A of a token on the OTHER
    member of a scored pair.

    EVERYTHING DOWNSTREAM IS PROTENIX'S, DELIBERATELY. The k-nearest selection runs over the WHOLE
    assembly with the same crop size and the same arange*1e-3 tie-break -- the restriction is on
    which token may ANCHOR, never on what context may remain. Restricting the candidate pool too
    would conflate two changes and quietly strip the third chains the head may still need.

    One crop per STRUCTURE, shared by every interface and every pose: 82% of the analysed
    structures carry more than one scored interface, so a crop that serves one and not the others
    forces more than one forward pass and gives back the speedup that motivated cropping.
    """
    torch.manual_seed(rng_seed)
    N = xyz.shape[0]
    elig = torch.zeros(N, dtype=torch.bool)
    for _if, ax, ay in ifaces:
        a = (chain_id == ax) & resolved
        b = (chain_id == ay) & resolved
        if not (a.any() and b.any()):
            continue
        dab = torch.cdist(xyz[a], xyz[b])
        elig[torch.nonzero(a, as_tuple=True)[0][(dab < ANCHOR_A).any(1)]] = True
        elig[torch.nonzero(b, as_tuple=True)[0][(dab < ANCHOR_A).any(0)]] = True
    cand = torch.nonzero(elig, as_tuple=True)[0]
    if cand.numel() == 0:
        return [], 0
    # ENUMERATE, DO NOT SAMPLE. The crop is topk(distance to anchor) and therefore DETERMINISTIC
    # given the anchor, so the number of distinct crops a structure can ever have is exactly its
    # number of eligible anchors -- median 116 across the manifest, max 414. Sampling 1000 times
    # just redraws the same ~116 crops nine times each; the smoke test showed 38 unique of 50.
    # Enumerating gives every structure its true maximum diversity, is exact rather than a
    # sampling artefact, and is cheaper because there is no redundancy. n_crops is a CAP.
    if n_crops < cand.numel():
        g = torch.Generator().manual_seed(rng_seed)
        cand = cand[torch.randperm(cand.numel(), generator=g)[:n_crops]].sort().values
    noise = torch.arange(N).float() * 1e-3            # Protenix's own tie-break
    out = []
    for a_idx in cand.tolist():
        dist = torch.cdist(xyz[int(a_idx):int(a_idx) + 1], xyz)[0]
        dist = torch.where(resolved, dist, torch.inf)
        k = min(crop_size, N)
        out.append(torch.topk(dist + noise, k, largest=False).indices.sort().values.numpy())
    return out, int(elig.sum())


def crop_seed(base, iface):
    """A per-interface seed that is the SAME on every invocation.

    This was `base + hash(iface) % 10**6`. str.__hash__ is salted per process in Python 3, so two
    runs of this script drew DIFFERENT crops while the docstring promised reproducibility -- the
    kind of defect that only shows up when someone tries to reproduce a number months later.
    crc32 is stable across processes, versions and machines.
    """
    return int(base) + int(binascii.crc32(iface.encode())) % 10 ** 6
