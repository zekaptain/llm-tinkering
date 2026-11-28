import unittest
import torch
import followup_runner as runner


class PlanTests(unittest.TestCase):
    def test_plan_rejects_duplicate_rows_and_unknown_vectors(self):
        plan = {'rows': [{'id': '001', 'prompt': 'question'}],
                'conditions': [{'name': 'baseline', 'vector': None, 'dose': 0, 'layer': 14},
                               {'name': 'control', 'vector': 'a', 'dose': .25, 'layer': 14}],
                'max_new_tokens': 300}
        vectors = {'a': torch.tensor([1., 0.])}
        self.assertEqual(runner.validate_plan(plan, vectors), 2)
        plan['rows'].append(plan['rows'][0])
        with self.assertRaises(ValueError):
            runner.validate_plan(plan, vectors)
        plan['rows'].pop()
        plan['conditions'][1]['vector'] = 'missing'
        with self.assertRaises(ValueError):
            runner.validate_plan(plan, vectors)


if __name__ == '__main__':
    unittest.main()
