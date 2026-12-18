import unittest

import numpy as np

from metrics import fitted_rmsd, summarize_replicas


class TestMetrics(unittest.TestCase):
    def test_rigid_motion(self):
        xyz = np.array([[0, 0, 0], [1, 2, 0], [0, 1, 3], [2, 1, 4]])
        rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        self.assertAlmostEqual(fitted_rmsd(xyz @ rotation + 100, xyz), 0, places=10)
        self.assertGreater(fitted_rmsd(xyz * 2, xyz), 0)
        self.assertGreater(fitted_rmsd(xyz * [-1, 1, 1], xyz), 0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            fitted_rmsd(np.zeros((3, 3)), np.zeros((4, 3)))
        with self.assertRaises(ValueError):
            summarize_replicas([[1, np.nan]])

    def test_replica_summary(self):
        result = summarize_replicas([[1, 3], [3, 5]])
        self.assertEqual(result['replica_averaged_mean'], 3)
        self.assertEqual(result['replica_averaged_max'], 4)
        self.assertEqual(result['replica_averaged_sd'], 1)


if __name__ == '__main__':
    unittest.main()
