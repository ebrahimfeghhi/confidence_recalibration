"""Spatial-interface crop with antibody/antigen anchor eligibility.

Protenix's SpatialInterfaceCropping (protenix/utils/cropping.py, get_spatial_crop_index) draws one
anchor token at random from those within `interface_minimal_distance` = 15 A of ANY other chain,
then keeps the k nearest tokens across the whole assembly. This changes exactly one thing: which
anchors are eligible. Everything else -- 15 A, the random draw, the distance ordering, the
`arange * 1e-3` tie-break, pushing unresolved tokens to +inf, k = min(crop_size, n_tokens), the
crop spanning the WHOLE assembly rather than the two reference chains -- is kept.

WHY THE ANCHOR RULE CHANGES. The stock rule qualifies any inter-chain contact, so on an antibody-
antigen complex the heavy-light interface is eligible and in practice dominates: it is large, it is
always present, and it is not what the experiment is about. Restricting anchors to antibody tokens
near antigen (or antigen near antibody) enriches crops for the contact the pose selection actually
turns on. H-L and antigen-antigen contacts do not qualify an anchor.

WHAT IS *NOT* RESTRICTED. Only anchor ELIGIBILITY. The crop still takes the nearest tokens across
the assembly, so H-L and intra-chain pairs appear inside it freely, and neither loss is restricted
to antibody-antigen pairs or to benchmark-scored chain pairs. Narrowing the loss as well as the
anchor would change the objective, not just the sampling.

ROLES COME FROM METADATA, NOT A GUESS. chain_roles_all.csv gives a role per (pdb, model_chain):
H and L are antibody, ag0..agN are antigen. Model chains are lettered A, B, C... in asym_id order
by write_job_cif (phase_k_eval.py:138), which is what maps the trunk's per-token ci_feat_asym_id
onto those letters. A structure whose roles do not resolve is REFUSED and counted, never cropped
with a default role.

GEOMETRY IS THE TRUE STRUCTURE'S. Cropping on a pose's own coordinates would give each sibling a
different crop and make cross-pose centring meaningless; the design requires one crop per blueprint
visit shared by all K siblings. Distances use each token's representative atom, and tokens whose
representative atom is unresolved are neither eligible anchors nor selectable.

PARTIAL MOLECULES. The original drops molecules only partly inside the crop (drop_uncompleted_mol,
keyed on ref_space_uid). For a standard protein residue one token IS the molecule-level unit here,
so the step can only bite on ligands and nonstandard residues; measured over 120 sampled trunks
this cohort has ZERO ligand atoms. Rather than assume that holds everywhere, a ligand atom in the
input raises -- the crop refuses instead of silently skipping a step the original performs.
"""
from __future__ import annotations

import csv
import os
from functools import lru_cache

import numpy as np

INTERFACE_MIN_DIST = 15.0      # Protenix's interface_minimal_distance
TIE_BREAK = 1e-3               # Protenix's arange * 1e-3
AB_ROLES = ("h", "l")


@lru_cache(maxsize=8)
def _roles_table(path: str) -> dict:
    """(pdb, model_chain) -> role string, lowercased."""
    out = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            out[(r["pdb"].strip().lower(), r["model_chain"].strip())] = r["role"].strip().lower()
    return out


def token_roles(pdb: str, asym_id: np.ndarray, roles_csv: str) -> np.ndarray:
    """Per-token role code: +1 antibody, -1 antigen, 0 unknown.

    Raises if no chain resolves, since an all-unknown structure has no eligible anchor and the
    caller must count it as a refusal rather than crop it.
    """
    tab = _roles_table(roles_csv)
    asym = np.asarray(asym_id).reshape(-1)
    uniq = sorted(set(int(x) for x in asym.tolist()))
    code = np.zeros(asym.shape[0], dtype=np.int8)
    letters = {}
    for pos, a in enumerate(uniq):
        # A, B, C ... in asym_id order; beyond 26 chains write_job_cif's lettering would need
        # checking, so refuse rather than guess.
        if pos >= 26:
            raise ValueError(f"{pdb}: more than 26 chains, chain lettering not verified")
        letters[a] = chr(ord("A") + pos)
    known = 0
    for a, ch in letters.items():
        role = tab.get((pdb.lower(), ch))
        if role is None:
            continue
        known += 1
        if role in AB_ROLES:
            code[asym == a] = 1
        elif role.startswith("ag"):
            code[asym == a] = -1
    if known == 0:
        raise ValueError(f"{pdb}: no chain role resolved from {os.path.basename(roles_csv)}")
    return code


def token_centres(coords: np.ndarray, coord_mask: np.ndarray, rep_atom_mask: np.ndarray):
    """True-structure token representative-atom coordinates and their resolved mask."""
    rep = np.asarray(rep_atom_mask).astype(bool).reshape(-1)
    c = np.asarray(coords)[..., rep, :]
    m = np.asarray(coord_mask).astype(bool).reshape(-1)[rep]
    return c, m


def eligible_anchors(cen: np.ndarray, resolved: np.ndarray, role: np.ndarray):
    """Tokens that are antibody within 15 A of antigen, or antigen within 15 A of antibody."""
    ab = (role == 1) & resolved
    ag = (role == -1) & resolved
    if not ab.any() or not ag.any():
        return np.zeros(cen.shape[0], dtype=bool), None
    d = np.linalg.norm(cen[:, None, :] - cen[None, :, :], axis=-1)
    near = d < INTERFACE_MIN_DIST
    elig = np.zeros(cen.shape[0], dtype=bool)
    elig[ab] = near[np.ix_(ab, ag)].any(axis=1)
    elig[ag] = near[np.ix_(ag, ab)].any(axis=1)
    return elig, d


def spatial_interface_crop_abag(
    pdb: str,
    true_coords: np.ndarray,
    coord_mask: np.ndarray,
    rep_atom_mask: np.ndarray,
    asym_id: np.ndarray,
    is_ligand: np.ndarray,
    roles_csv: str,
    crop_size: int = 256,
    rng: np.random.Generator | None = None,
) -> dict:
    """One crop for one blueprint visit, shared by every sibling pose.

    Returns a dict with `tokens` (sorted selected token indices), `anchor`, `n_tokens`,
    `n_eligible` and the anchor's role. Raises ValueError when the blueprint must be refused:
    no resolved antibody/antigen pair, no eligible anchor, or a ligand present (see module note).
    """
    if np.asarray(is_ligand).sum() > 0:
        raise ValueError(f"{pdb}: ligand atoms present; partial-molecule dropping is not "
                         f"implemented and the original crop performs it")
    rng = rng or np.random.default_rng()
    cen, resolved = token_centres(true_coords, coord_mask, rep_atom_mask)
    role = token_roles(pdb, asym_id, roles_csv)
    if role.shape[0] != cen.shape[0]:
        raise ValueError(f"{pdb}: {role.shape[0]} role token(s) vs {cen.shape[0]} centre(s)")
    elig, d = eligible_anchors(cen, resolved, role)
    n_elig = int(elig.sum())
    if n_elig == 0:
        raise ValueError(f"{pdb}: no antibody/antigen anchor within {INTERFACE_MIN_DIST} A")

    anchor = int(rng.choice(np.flatnonzero(elig)))
    dist = d[anchor].astype(np.float64).copy()
    dist[~resolved] = np.inf                       # unresolved tokens are never selected
    k = min(crop_size, cen.shape[0])
    order = np.argsort(dist + np.arange(dist.shape[0]) * TIE_BREAK, kind="stable")
    tokens = np.sort(order[:k])
    return {"tokens": tokens, "anchor": anchor, "anchor_role": int(role[anchor]),
            "n_tokens": int(cen.shape[0]), "n_eligible": n_elig, "n_crop": int(tokens.shape[0])}
