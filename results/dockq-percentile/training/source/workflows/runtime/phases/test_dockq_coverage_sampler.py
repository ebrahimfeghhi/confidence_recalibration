"""CPU regressions for full-pool DockQ coverage and crop fallback."""

from collections import Counter
import csv
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dockq_coverage_sampler import (
    POSE_IDS, SEEDS, choose_scorable_crop, epoch_steps, make_pool, rows_for_samples,
)


class CoverageSamplerTest(unittest.TestCase):
    def test_real_manifest_covers_every_pose_once_per_pass(self):
        manifest = Path(__file__).resolve().parents[2] / "manifests/centred_pae_train80_full_seeds.csv"
        with manifest.open(newline="") as stream:
            rows = [r for r in csv.DictReader(stream) if r["pdb"] not in {"9mx1", "4zto", "9q5m"}]
        units = []
        for r in rows:
            lo, hi = map(int, r["seeds"].split("-"))
            units.extend((r["pdb"], f"free_{seed}.npz", []) for seed in range(lo, hi + 1))
        pool = make_pool(units)
        self.assertEqual(len(pool), 365)
        costs = {r["pdb"]: int(r["tokens"]) ** 2 for r in rows}
        expected = {(pdb, f"free_{seed}.npz", pose)
                    for pdb in pool for seed in SEEDS for pose in POSE_IDS}
        seen = set()
        first = list(epoch_steps(pool, seed=0, epoch=0, world=3, rank_cost=costs))
        self.assertEqual(first, list(epoch_steps(make_pool(reversed(units)), 0, 0, 3, costs)))
        for epoch in range(30):
            if epoch % 10 == 0:
                seen.clear()
            n_seeds = 4 + epoch % 2
            sizes = []
            structures = set()
            for count, ranks in epoch_steps(pool, 0, epoch, 3, costs):
                self.assertEqual(len(ranks), 3)
                self.assertLessEqual(max(map(len, ranks)) - min(map(len, ranks)), 1)
                all_groups = [g for rank in ranks for g in rank]
                by_pdb = Counter(group.pdb for group in all_groups)
                self.assertTrue(structures.isdisjoint(by_pdb))
                self.assertTrue(all(n == n_seeds for n in by_pdb.values()))
                self.assertEqual(len(set((g.pdb, g.label) for g in all_groups)), len(all_groups))
                structures.update(by_pdb)
                self.assertEqual(count, 10 * len(all_groups))
                sizes.append(count)
                poses = {(g.pdb, g.label, p) for g in all_groups for p in g.pose_ids}
                self.assertEqual(len(poses), count)
                self.assertTrue(poses.isdisjoint(seen))
                seen.update(poses)
            self.assertEqual(structures, set(pool))
            self.assertEqual(sizes, [60 * n_seeds] * 60 + [50 * n_seeds])
            if epoch % 10 == 9:
                self.assertEqual(seen, expected)

    def test_sample_lookup_uses_saved_ids(self):
        saved = POSE_IDS[::-1]
        rows = rows_for_samples(saved, POSE_IDS[:10])
        self.assertEqual(tuple(saved[row] for row in rows), POSE_IDS[:10])
        with self.assertRaises(ValueError):
            rows_for_samples(saved[:-1], POSE_IDS[:10])

    def test_crop_fallback_covers_each_pose_and_preserves_rotation(self):
        asym = np.array([0, 0, 1, 1, 2, 2])
        crops = [np.array([0, 1, 2]), np.array([0, 2, 4]), np.array([0, 1, 4])]
        pairs = Counter({((0, 1),): 1, ((0, 2),): 1})
        self.assertEqual(choose_scorable_crop(crops, range(3), 0, asym, pairs), 1)
        self.assertEqual(choose_scorable_crop(crops, range(3), 1, asym, pairs), 1)
        with self.assertRaisesRegex(ValueError, "No allowed crop"):
            choose_scorable_crop(crops, (0, 2), 0, asym, pairs)

    def test_crop_preserves_secondary_interfaces_and_weights_by_pose_count(self):
        asym = np.array([0, 1, 2, 3])
        crops = [np.array([0, 1, 2]), np.array([0, 1, 3]), np.arange(4)]
        pairs = Counter({((0, 1), (0, 2)): 1, ((0, 1), (0, 3)): 4})
        self.assertEqual(choose_scorable_crop(crops, range(3), 0, asym, pairs), 2)
        self.assertEqual(choose_scorable_crop(crops, range(2), 0, asym, pairs), 1)


if __name__ == "__main__":
    unittest.main()
