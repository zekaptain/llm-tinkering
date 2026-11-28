import unittest
import budget_sensitivity as budget


class BudgetTests(unittest.TestCase):
    def test_interaction_keeps_all_four_measurements_paired(self):
        value = budget.interaction([False]*4, [True]*4, [False]*4, [False]*4, draws=100)
        self.assertEqual(value['difference_in_differences'], -1.)
        self.assertEqual(value['ci95'], [-1., -1.])
        self.assertEqual(value['pairs'], 4)
        self.assertEqual(value, budget.interaction([False]*4, [True]*4, [False]*4, [False]*4, draws=100))


    def test_zero_observed_label_changes_keep_nonzero_uncertainty_bound(self):
        value = budget.label_changes(['C']*32, ['C']*32)
        self.assertEqual(value['changed'], 0)
        self.assertGreater(value['ci95_wilson'][1], 0.)
        self.assertEqual(value['n'], 32)

if __name__ == '__main__':
    unittest.main()
