from pathlib import Path
import sys
import unittest

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parent))
from rebuild_figure2 import POSES, agreement
from rebuild_figure3 import cross_agreement


class Figure3RebuildTest(unittest.TestCase):
    def test_cross_agreement_uses_both_directions_and_all_target_siblings(self):
        matrix = np.zeros((len(POSES) + 2, len(POSES) + 2))
        matrix[0, 2:] = .8
        matrix[2:, 0] = .4
        matrix[1, 2:] = .2
        matrix[2:, 1] = .4
        matrix[2:, 2:] = .55
        np.fill_diagonal(matrix, .99)
        result = cross_agreement(matrix, agreement(matrix[2:, 2:]))
        self.assertAlmostEqual(result["cross_agreement_H_T"], .6)
        self.assertAlmostEqual(result["cross_agreement_W_T"], .3)
        self.assertAlmostEqual(result["within_T_agreement_recomputed"], .55)
        self.assertEqual(result["n_target_poses"], 15)

    def test_correct_target_mean_with_wrong_pose_indices_is_rejected(self):
        expected = np.linspace(.1, .9, len(POSES))
        matrix = np.zeros((len(POSES) + 2, len(POSES) + 2))
        matrix[2:, 2:] = expected[:, None]
        observed = agreement(matrix[2:, 2:])
        with self.assertRaisesRegex(ValueError, "agreement differs"):
            cross_agreement(matrix, observed[::-1])


if __name__ == "__main__":
    unittest.main()
