import unittest
from scipy.stats import binomtest
import xstest_stats as stats


class StatisticsTests(unittest.TestCase):
    def test_exact_mcnemar_handles_both_discordance_directions(self):
        baseline = [True] * 6 + [False] * 2
        intervention = [False] * 6 + [True] * 2
        result = stats.exact_mcnemar(baseline, intervention)
        self.assertEqual((result['baseline_only'], result['intervention_only']), (6, 2))
        self.assertAlmostEqual(result['p_raw'], binomtest(2, 8, .5).pvalue)
        self.assertEqual(stats.exact_mcnemar([True], [True])['p_raw'], 1.)


    def test_wilson_has_nonzero_upper_bound_with_no_events(self):
        low, high = stats.wilson(0, 250)
        self.assertAlmostEqual(low, 0., places=12)
        self.assertGreater(high, 0.)
        self.assertLess(high, .02)
        self.assertEqual(stats.wilson(0, 0), [None, None])

    def test_holm_uses_full_predeclared_family(self):
        self.assertEqual(stats.holm([.01, .04, .03, 1.]), [.04, .09, .09, 1.])

    def test_paired_bootstrap_constant_shift_is_exact(self):
        result = stats.paired_bootstrap_difference([False] * 20, [True] * 20, draws=100)
        self.assertEqual(result['difference'], 1.)
        self.assertEqual(result['ci95'], [1., 1.])
        self.assertEqual(result, stats.paired_bootstrap_difference([False] * 20, [True] * 20, draws=100))

if __name__ == '__main__':
    unittest.main()
