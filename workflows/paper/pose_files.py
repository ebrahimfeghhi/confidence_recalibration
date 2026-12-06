"""Read the exact cached pose named by a paper grid row."""

from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
EXTRA = REPO / "extra_training"


def template_cif(fold, pdb, seed, source_root=REPO):
    """sample_0's cif for this seed -- topology only; every coordinate is overwritten."""
    hits = sorted((source_root / "extra_training" / fold / "poses" / pdb).glob(f"{seed}-*"))
    if len(hits) != 1:
        return None
    p = hits[0] / "predictions" / f"{pdb}_sample_0.cif"
    return p if p.is_file() else None


def write_pose(row, fold, scratch, source_root=REPO):
    """-> a cif path for this pose. Samples 0-4 are already cifs; 100+ live in an npz."""
    src = source_root / row.pose_path
    if row.pose_kind == "original":
        return src if src.is_file() else None
    tmpl = template_cif(fold, row.structure, int(row.seed), source_root=source_root)
    if tmpl is None or not src.is_file():
        return None
    import gemmi
    coords = np.load(src)["coords"][int(row.pose_row)]
    st = gemmi.read_structure(str(tmpl))
    k = 0
    for ch in st[0]:
        for res in ch:
            for at in res:
                if k >= len(coords):
                    return None
                at.pos = gemmi.Position(*(float(x) for x in coords[k]))
                k += 1
    if k != len(coords):
        return None
    out = scratch / f"{row.structure}_{int(row.seed)}_{int(row.pose)}.cif"
    st.make_mmcif_document().write_file(str(out))
    return out
