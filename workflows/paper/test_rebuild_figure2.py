import tempfile
import sys
from pathlib import Path
import unittest

import gemmi
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dockq_torch import load_poses
from rebuild_figure2 import POSES, Pose, agreement, ordered_pairs, read_cached, verify_pose_path


class Figure2RebuildTest(unittest.TestCase):
    def test_native_pair_order_and_mismatch(self):
        table = pd.DataFrame([{
            "structure": "test", "interface": "test_XY", "seed": 500000, "pose": 106,
            "dockq_chains": "A+B", "iptm_chains": "B+A",
        }])
        roles = {("test", "A"): "ag0", ("test", "B"): "l"}
        np.testing.assert_array_equal(ordered_pairs(table, roles), [["B", "A"]])
        table.loc[0, "iptm_chains"] = "A+C"
        with self.assertRaisesRegex(ValueError, "model pairs disagree"):
            ordered_pairs(table, roles)

    def test_cached_agreement_is_joined_by_sample_id_and_uses_both_directions(self):
        poses = np.asarray(POSES)
        order = np.random.default_rng(8).permutation(len(POSES))
        directional = np.random.default_rng(9).random((len(POSES), len(POSES)))
        antigens = np.asarray([f"chain{pose}" for pose in POSES])
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "matrix.npz"
            np.savez_compressed(path, poses=poses[order], antibody="B", antigens=antigens[order],
                                dockq=directional[np.ix_(order, order)])
            pairs, matrix = read_cached(path)
        np.testing.assert_array_equal(pairs[:, 1], antigens)
        np.testing.assert_array_equal(matrix, directional)
        expected = [np.mean([directional[i, j] + directional[j, i]
                             for j in range(len(POSES)) if j != i]) / 2
                    for i in range(len(POSES))]
        np.testing.assert_allclose(agreement(matrix), expected, atol=1e-12)

    def test_coordinate_bank_row_matches_candidate_id(self):
        path = "extra_training/training/fold/poses_extra2/test/free_500000.npz"
        verify_pose_path(Pose("test", 500000, 106, "rediffuse", path, 1))
        with self.assertRaisesRegex(ValueError, "does not match the sample ID"):
            verify_pose_path(Pose("test", 500000, 106, "rediffuse", path, 2))

    def test_exact_chain_labels_and_equal_size_sequence_mismatch(self):
        with tempfile.TemporaryDirectory() as scratch:
            base = Path(scratch) / "base.cif"
            changed = Path(scratch) / "changed.cif"
            self.write_cif(base, "ALA")
            self.write_cif(changed, "GLY")
            load_poses([(base, "X", "Y"), (base, "X", "Y")], "cpu", check_layout=True)
            with self.assertRaisesRegex(ValueError, "residue and atom layout differs"):
                load_poses([(base, "X", "Y"), (changed, "X", "Y")], "cpu", check_layout=True)

    @staticmethod
    def write_cif(path, name):
        structure = gemmi.Structure()
        model = gemmi.Model("1")
        for label, author, residue_name in (("X", "author-ab", name), ("Y", "author-ag", "SER")):
            chain = gemmi.Chain(author)
            residue = gemmi.Residue()
            residue.name = residue_name
            residue.seqid = gemmi.SeqId(1, " ")
            residue.subchain = label
            for coord, atom_name in enumerate(("CA", "C", "N", "O")):
                atom = gemmi.Atom()
                atom.name = atom_name
                atom.element = gemmi.Element(atom_name[0])
                atom.pos = gemmi.Position(float(coord), 0.0, 0.0)
                residue.add_atom(atom)
            chain.add_residue(residue)
            model.add_chain(chain)
        structure.add_model(model)
        structure.setup_entities()
        structure.make_mmcif_document().write_file(str(path))


if __name__ == "__main__":
    unittest.main()
