"""Reference sparse features from predicted heavy atoms, with no native information."""

import numpy as np
from scipy.spatial import cKDTree


def _frames(n, ca, c):
    # Local right-handed axes from backbone atoms, indexed by residue.
    def unit(t):
        return t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-8)

    x = unit(c - ca)
    z = unit(np.cross(x, n - ca))
    if (np.linalg.norm(z, axis=1) < 0.99).any():
        raise ValueError("Degenerate backbone frame")
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


def contacts(n, ca, c, heavy, owner, is_antibody, aa, equivalent=None):
    """Make one pose's sparse records. Coordinates in Angstroms.

    n,ca,c [R,3] in a stable residue order across all predicted chains.
    heavy [A,3] includes all non-hydrogen atoms, including backbone atoms.
    owner [A] indexes residues 0..R-1. is_antibody [R] is the role mask.
    aa [R] is one integer per residue from 0 to 20.
    equivalent [R] can collapse copies for recurrence. This does not change geometry.
    """
    n, ca, c, heavy = [np.asarray(a, dtype=np.float64) for a in [n, ca, c, heavy]]
    owner, aa, ab = map(np.asarray, [owner, aa, is_antibody])
    eq = np.arange(len(ca)) if equivalent is None else np.asarray(equivalent)
    r = len(ca)
    if any(a.shape != (r, 3) for a in [n, ca, c]) or heavy.shape != (len(owner), 3):
        raise ValueError("Check coordinate shapes")
    if (
        any(a.shape != (r,) for a in [ab, aa, eq])
        or owner.ndim != 1
        or owner.dtype.kind not in "iu"
    ):
        raise ValueError("Check residue indices")
    if not all(np.isfinite(a).all() for a in (n, ca, c, heavy)):
        raise ValueError("Nonfinite coordinates")
    if set(np.unique(ab)) != {False, True} or not np.array_equal(
        np.unique(owner), np.arange(r)
    ):
        raise ValueError("Expected both partners and heavy atoms for every residue")
    frames = _frames(n, ca, c)
    ab = ab.astype(bool)
    left = np.flatnonzero(ab[owner])
    right = np.flatnonzero(~ab[owner])
    hits = cKDTree(heavy[left]).sparse_distance_matrix(
        cKDTree(heavy[right]), 8.0, output_type="ndarray"
    )
    i = owner[left[hits["i"]]].astype(np.int64)
    j = owner[right[hits["j"]]].astype(np.int64)
    pairs, inverse = np.unique(i * r + j, return_inverse=True)
    minimum = np.full(len(pairs), np.inf)
    np.minimum.at(minimum, inverse.reshape(-1), hits["v"])
    i, j = divmod(pairs, r)
    vector = ca[j] - ca[i]
    length = np.linalg.norm(vector, axis=1)
    u = vector / np.maximum(length[:, None], 1e-8)
    direction = np.column_stack(
        (np.einsum("ijk,ik->ij", frames[i], u), np.einsum("ijk,ik->ij", frames[j], -u))
    )
    return {
        "left": i,
        "right": j,
        "aa": np.column_stack((aa[i], aa[j])),
        "dist": np.column_stack((length, minimum)),
        "direction": direction,
        "equivalence": np.column_stack((eq[i], eq[j])),
    }


def make_pool(iptm, records):
    """Pass records in seed-major, sample-minor order. No scoring data required."""
    from pose_rank import prepare

    if len(records) != np.size(iptm):
        raise ValueError("One contact record per candidate required")
    poses = np.repeat(np.arange(len(records)), [len(r["left"]) for r in records])
    return prepare(
        iptm, poses, **{k: np.concatenate([r[k] for r in records]) for k in records[0]}
    )
