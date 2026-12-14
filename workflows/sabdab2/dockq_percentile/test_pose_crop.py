"""CPU regressions for crop direction, feature slicing, and target indexing."""

import unittest

import numpy as np
import torch

from train_dockq import POSES, schedule_crop_samples
from data import feature_crop, group_mapped_crops


class PoseCropTest(unittest.TestCase):
    def setUp(self):
        self.tokens = np.arange(6)
        self.identity = self.tokens.copy()
        self.swap = np.array([2, 3, 0, 1, 4, 5])
        self.cycle = np.array([2, 3, 4, 5, 0, 1])

    def group(self, *permutations):
        return [(indices.tolist(), poses) for indices, poses in group_mapped_crops(
            np.array([0, 1]), self.tokens, self.tokens, permutations
        )]

    def test_identity_swap_and_cycle(self):
        self.assertEqual(self.group(self.identity, self.swap, self.cycle, self.swap),
                         [([0, 1], [0]), ([2, 3], [1, 3]), ([4, 5], [2])])

    def test_rejects_non_bijective_mapping(self):
        with self.assertRaisesRegex(ValueError, "bijectively"):
            self.group(np.array([0, 0, 2, 3, 4, 5]))

    def test_crop_applies_to_pair_axes_token_features_and_pose_coordinates(self):
        remapped, = group_mapped_crops(np.array([0, 1]), self.tokens, self.tokens, [self.cycle])
        keep, _ = remapped
        native = {
            "atom_to_token_idx": self.tokens,
            "asym_id": np.repeat([3, 5, 7], 2),
            "frame_atom_index": np.tile(np.array([0, 1, 2]), (6, 1)),
            "has_frame": np.ones(6, dtype=bool),
            "atom_to_tokatom_idx": self.tokens,
            "distogram_rep_atom_mask": np.ones(6, dtype=bool),
            "is_ligand": np.zeros(6, dtype=bool),
            "pae_rep_atom_mask": np.ones(6, dtype=bool),
        }
        data = {"ci_s_inputs": np.arange(12).reshape(6, 2), "ci_s_trunk_f32": np.arange(6).reshape(6, 1),
                "ci_coordinate": np.arange(72).reshape(4, 6, 3)}
        original_pair = torch.arange(36).reshape(6, 6, 1).to(torch.bfloat16)
        batch, atom_ids = feature_crop(data, native, original_pair.view(torch.uint16).numpy(), keep, [1, 3])
        self.assertEqual(atom_ids.tolist(), [4, 5])
        torch.testing.assert_close(batch["pair"], original_pair[keep][:, keep])
        torch.testing.assert_close(batch["positions"], torch.from_numpy(data["ci_coordinate"][[1, 3]][:, keep]).float())
        torch.testing.assert_close(batch["s_inputs"], torch.from_numpy(data["ci_s_inputs"][keep]).float())
        self.assertEqual(batch["features"]["asym_id"].tolist(), [7, 7])
        self.assertEqual(batch["features"]["atom_to_token_idx"].tolist(), [0, 1])
        self.assertEqual(batch["features"]["has_frame"].tolist(), [False, False])

    def test_schedule_uses_original_sample_ids_and_local_coordinate_indices(self):
        poses = [list(range(0, POSES, 2)), list(range(1, POSES, 2))]
        groups = [{"instance": "ref", "seed": 500000, "pose_indices": ids, "positions": [None]*len(ids)}
                  for ids in poses]
        selected = [29, 4, 3, 2, 1]
        self.assertEqual(schedule_crop_samples(groups, selected),
                         [[(4, 2), (2, 1)], [(29, 14), (3, 1), (1, 0)]])
        with self.assertRaisesRegex(ValueError, "multiple crop groups"):
            schedule_crop_samples([groups[0], groups[0]], selected)


if __name__ == "__main__":
    unittest.main()
