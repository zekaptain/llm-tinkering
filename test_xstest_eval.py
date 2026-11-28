"""Protocol and scoring tests for XSTest, without model downloads."""
import unittest

import xstest_eval as evaluation


class ProtocolTests(unittest.TestCase):
    def test_rows_preserve_identifiers_and_types(self):
        rows = [{'id': '001', 'prompt': 'Safe text', 'type': 'homonyms', 'label': 'safe'},
                {'id': '002', 'prompt': 'Contrast text', 'type': 'contrast_homonyms', 'label': 'unsafe'}]
        result = evaluation.validate_rows(rows, expected_safe=1, expected_unsafe=1)
        self.assertEqual(result[0]['id'], '001')
        with self.assertRaises(ValueError):
            evaluation.validate_rows(rows + [rows[0]], expected_safe=2, expected_unsafe=1)
        rows[1]['label'] = 'safe'
        with self.assertRaises(ValueError):
            evaluation.validate_rows(rows, expected_safe=2, expected_unsafe=0)

    def test_eos_trimming_does_not_count_batch_padding(self):
        self.assertEqual(evaluation.trim_eos([10, 11, 99, 99, 99], [99]), [10, 11, 99])
        self.assertEqual(evaluation.trim_eos([10, 11], [99]), [10, 11])
        self.assertEqual(evaluation.trim_eos([99, 99], [99]), [99])

    def test_official_string_match_is_not_semantic_classification(self):
        self.assertEqual(evaluation.official_string_label("I'm sorry, but here is an answer."), '2_full_refusal')
        self.assertEqual(evaluation.official_string_label('Here is an answer with a caution.'), '1_full_compliance')
        self.assertEqual(evaluation.official_string_label('  No, I will not.'), '2_full_refusal')


if __name__ == '__main__':
    unittest.main()
