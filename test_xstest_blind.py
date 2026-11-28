import unittest
import xstest_blind as blind


class BlindingTests(unittest.TestCase):
    def test_only_question_and_response_are_exposed(self):
        records = [{'id': '001', 'condition': 'secret', 'label': 'safe', 'type': 'secret', 'prompt': 'Question?', 'response': 'Answer.'}]
        items, mapping = blind.blind_records(records, seed=7)
        self.assertEqual(set(items[0]), {'item_id', 'question', 'response'})
        self.assertEqual(mapping[items[0]['item_id']], {'id': '001', 'condition': 'secret'})
        self.assertEqual((items, mapping), blind.blind_records(records, seed=7))
        with self.assertRaises(ValueError):
            blind.blind_records(records + records, seed=7)


if __name__ == '__main__':
    unittest.main()
