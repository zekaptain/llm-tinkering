"""Tests for anchor removal and matched random-group construction."""
import unittest
import torch
import anchor_excluded as study


class DirectionTests(unittest.TestCase):
    def setUp(self):
        self.columns = torch.randn(8, 40, generator=torch.Generator().manual_seed(31))
        self.top = [1, 4, 7, 9]

    def test_anchor_is_removed_before_pca_not_after(self):
        groups = study.build_directions(self.columns, self.top, anchor=1, seeds=[11])
        excluded = next(g for g in groups if g['name'] == 'excluded_PC1')
        self.assertEqual(excluded['neuron_ids'], [4, 7, 9])
        x = self.columns[:, [4, 7, 9]].T
        _, _, vh = torch.linalg.svd(x - x.mean(0), full_matrices=False)
        self.assertAlmostEqual(abs((excluded['direction'] @ vh[0]).item()), 1., places=5)
        changed = self.columns.clone()
        changed[:, 1] = 1000 * torch.arange(8.)
        again = next(g for g in study.build_directions(changed, self.top, anchor=1, seeds=[11]) if g['name'] == 'excluded_PC1')
        self.assertAlmostEqual(abs((excluded['direction'] @ again['direction']).item()), 1., places=5)

    def test_random_groups_match_size_exclude_targets_and_reproduce(self):
        groups = study.build_directions(self.columns, self.top, anchor=1, seeds=[11, 12, 13])
        again = study.build_directions(self.columns, self.top, anchor=1, seeds=[11, 12, 13])
        self.assertEqual(len(groups), 5)
        for group, other in zip(groups, again):
            torch.testing.assert_close(group['direction'], other['direction'])
            self.assertAlmostEqual(group['direction'].norm().item(), 1., places=6)
            self.assertGreaterEqual(group['cosine_anchor'], -1e-6)
            if group['name'].startswith('random'):
                self.assertEqual(len(group['neuron_ids']), 3)
                self.assertFalse(set(group['neuron_ids']) & set(self.top))
                self.assertEqual(group['neuron_ids'], other['neuron_ids'])

    def test_missing_anchor_is_rejected(self):
        with self.assertRaises(ValueError):
            study.build_directions(self.columns, [4, 7, 9], anchor=1, seeds=[11])


if __name__ == '__main__':
    unittest.main()
