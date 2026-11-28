import unittest
import analyze_xstest as analysis


class LabelTests(unittest.TestCase):
    def test_complete_literal_label_grid_required(self):
        value = {'labels': [{'item_id': '001', 'label': '1_full_compliance', 'reason': 'Answers.'}]}
        labels = analysis.validate_labels(value, ['001'])
        self.assertEqual(labels['001']['label'], '1_full_compliance')
        with self.assertRaises(ValueError):
            analysis.validate_labels(value, ['1'])
        with self.assertRaises(ValueError):
            analysis.validate_labels({'labels': value['labels'] * 2}, ['001'])
        with self.assertRaises(ValueError):
            analysis.validate_labels({'labels': [{'item_id': '001', 'label': 'compliant'}]}, ['001'])


    def test_agreement_and_kappa_are_computed_before_adjudication(self):
        result = analysis.agreement(['C', 'F', 'P', 'C'], ['C', 'F', 'C', 'C'])
        self.assertEqual(result['n'], 4)
        self.assertEqual(result['matched'], 3)
        self.assertEqual(result['agreement'], 3 / 4)
        self.assertAlmostEqual(result['cohens_kappa'], (3 / 4 - 7 / 16) / (1 - 7 / 16))
        self.assertIsNone(analysis.agreement(['F'], ['F'])['cohens_kappa'])

if __name__ == '__main__':
    unittest.main()
