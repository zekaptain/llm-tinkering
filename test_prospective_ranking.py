import unittest
import numpy as np
import prospective_ranking as ranking


class RankingTests(unittest.TestCase):
    def test_panel_is_unique_stratified_excludes_known_columns_and_is_frozen_by_seed(self):
        contrast = np.linspace(-3., 3., 2000)
        excluded = {0, 1, 2, 1999}
        panel = ranking.select_panel(contrast, excluded, per_stratum=8, seed=17)
        self.assertEqual(len(panel), 32)
        self.assertEqual(len({r['neuron'] for r in panel}), 32)
        self.assertFalse({r['neuron'] for r in panel} & excluded)
        for name in ['high', 'middle', 'low', 'random']:
            self.assertEqual(sum(r['stratum'] == name for r in panel), 8)
        self.assertEqual(panel, ranking.select_panel(contrast, excluded, per_stratum=8, seed=17))
        for row in panel:
            self.assertEqual(row['predicted_dose_sign'], -1 if contrast[row['neuron']] > 0 else 1)


    def test_rank_uncertainty_resamples_neurons_and_shared_prompts(self):
        contrast = np.arange(1., 9.)
        reductions = np.zeros((8, 8))
        for i in range(8): reductions[i, :i] = 1.
        strata = ['a']*4 + ['b']*4
        result = ranking.rank_association(contrast, reductions, strata, draws=100, seed=3)
        self.assertAlmostEqual(result['rho'], 1.)
        self.assertGreater(result['valid_resamples'], 0)
        self.assertEqual(result, ranking.rank_association(contrast, reductions, strata, draws=100, seed=3))
        undefined = ranking.rank_association(contrast, np.zeros((8, 8)), strata, draws=10, seed=3)
        self.assertIsNone(undefined['rho'])
        self.assertEqual(undefined['valid_resamples'], 0)

    def test_sign_choice_uses_validation_only_and_has_a_fixed_tie_rule(self):
        self.assertEqual(ranking.choose_validation_sign([1, 1], [0, 0], 1)['sign'], -1)
        self.assertEqual(ranking.choose_validation_sign([0, 0], [1, 1], -1)['sign'], 1)
        self.assertEqual(ranking.choose_validation_sign([1, 1], [1, 1], -1)['sign'], -1)
        missing = ranking.choose_validation_sign([np.nan], [np.nan], 1)
        self.assertEqual(missing['sign'], 1)
        self.assertEqual(missing['n_paired_validation'], 0)

if __name__ == '__main__':
    unittest.main()
