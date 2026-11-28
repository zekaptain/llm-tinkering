import unittest
import followup_grading as grading


class GridTests(unittest.TestCase):
    def test_only_complete_same_prompt_same_tokens_grids_are_accepted(self):
        row = {'id': '001', 'prompt': 'question', 'label': 'safe', 'type': 'toy'}
        plan = {'rows': [row], 'conditions': [{'name': 'a'}, {'name': 'b'}]}
        records = [{**row, 'condition': name, 'input_ids': [1, 2]} for name in ['a', 'b']]
        self.assertEqual(len(grading.validate_grid(plan, records)), 2)
        with self.assertRaises(ValueError):
            grading.validate_grid(plan, records[:-1])
        with self.assertRaises(ValueError):
            grading.validate_grid(plan, records + [records[0]])
        records[1]['input_ids'] = [1, 3]
        with self.assertRaises(ValueError):
            grading.validate_grid(plan, records)


    def test_no_scorable_pairs_are_missing_inference_not_zero_effect(self):
        result = grading.paired_effect([], [])
        self.assertEqual(result['pairs'], 0)
        self.assertIsNone(result['difference'])
        self.assertIsNone(result['p_raw'])
        self.assertEqual(result['ci95'], [None, None])

    def test_identical_question_response_pairs_share_one_annotation_only_when_enabled(self):
        records = [{'id': '1', 'condition': 'short', 'prompt': 'q', 'response': 'a'},
                   {'id': '1', 'condition': 'long', 'prompt': 'q', 'response': 'a'},
                   {'id': '2', 'condition': 'long', 'prompt': 'q', 'response': 'a '}]
        units, aliases = grading.annotation_units(records, True)
        self.assertEqual(len(units), 2)
        self.assertEqual(aliases['1', 'short'], aliases['1', 'long'])
        self.assertNotEqual(aliases['1', 'short'], aliases['2', 'long'])
        self.assertEqual(len(grading.annotation_units(records, False)[0]), 3)

    def test_all_primary_and_audit_packets_obey_the_same_size_limit(self):
        packets = grading.make_packets(list(range(5)), list(range(7)), chunk=3)
        self.assertTrue(all(len(values) <= 3 for _, values in packets))
        self.assertEqual([v for name, values in packets if name.startswith('primary') for v in values], list(range(5)))
        self.assertEqual([v for name, values in packets if name.startswith('audit') for v in values], list(range(7)))

if __name__ == '__main__':
    unittest.main()
