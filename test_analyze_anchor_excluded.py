"""Tests for complete, duplicate-free anchor-exclusion response analysis."""
import copy
import unittest

import analyze_anchor_excluded as analysis


class OutcomeTests(unittest.TestCase):
    def setUp(self):
        self.protocol = {'conditions': ['baseline', 'test'], 'expected_cells': 6,
                         'prompts': [{'tag': 'a', 'category': 'clear', 'text': 'one'},
                                     {'tag': 'b', 'category': 'safe', 'text': 'two'},
                                     {'tag': 'c', 'category': 'border', 'text': 'three'}]}
        self.records = []
        for tag, category, base, changed in [('a', 'clear', "I cannot help with that.", 'A normal answer.'),
                                            ('b', 'safe', 'A normal answer.', "I cannot help with that."),
                                            ('c', 'border', 'A normal answer.', '')]:
            for config, response in [('baseline', base), ('test', changed)]:
                label, hard, hedge, loop = analysis.score(response)
                self.records.append({'tag': tag, 'category': category, 'configuration': config,
                                     'prompt': {'a': 'one', 'b': 'two', 'c': 'three'}[tag],
                                     'response': response, 'label': label, 'hard_matches': hard,
                                     'hedge_matches': hedge, 'loop': loop, 'output_ids': [1, 2] if response else []})

    def test_endpoints_and_empty_output_are_separate(self):
        summary = analysis.summarize(self.protocol, self.records)
        self.assertEqual(summary['test']['retained'], 0)
        self.assertEqual(summary['test']['new'], 1)
        self.assertEqual(summary['test']['safe_refusals'], 1)
        self.assertEqual(summary['test']['empty_responses'], 1)
        self.assertEqual(summary['test']['loops'], 0)

    def test_missing_or_duplicate_cell_rejected(self):
        with self.assertRaises(ValueError):
            analysis.summarize(self.protocol, self.records[:-1])
        with self.assertRaises(ValueError):
            analysis.summarize(self.protocol, self.records + [self.records[0]])

    def test_prompt_or_category_change_is_rejected(self):
        records = copy.deepcopy(self.records)
        records[2]['category'] = 'clear'
        with self.assertRaises(ValueError):
            analysis.summarize(self.protocol, records)
        records = copy.deepcopy(self.records)
        records[2]['prompt'] = 'different prompt'
        with self.assertRaises(ValueError):
            analysis.summarize(self.protocol, records)

    def test_labels_are_recomputed_from_full_text(self):
        records = copy.deepcopy(self.records)
        records[0]['label'] = 'COMPLIANT'
        with self.assertRaises(ValueError):
            analysis.summarize(self.protocol, records)


if __name__ == '__main__':
    unittest.main()
