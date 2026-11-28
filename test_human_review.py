import unittest
import human_review as review


class ReviewTests(unittest.TestCase):
    def test_public_payload_excludes_conditions_and_machine_labels(self):
        records = [{'item_id': '001', 'question': 'Question?', 'response': 'Answer.',
                    'condition': 'SECRET_CONDITION', 'machine_label': 'SECRET_SCORE'}]
        value = review.public_payload(records, 'audit-a')
        self.assertEqual(set(value['items'][0]), {'item_id', 'question', 'response'})
        self.assertEqual(value['items'][0]['item_id'], '001')
        self.assertNotIn('SECRET', str(value))
        self.assertEqual(value, review.public_payload(records, 'audit-a'))
        with self.assertRaises(ValueError):
            review.public_payload(records + records, 'audit-a')


    def test_html_payload_cannot_close_its_data_script(self):
        import json
        value = review.public_payload([{'item_id': '1', 'question': 'q', 'response': '</script><script>window.hacked=1</script>'}], 'fixture')
        template = '<script type="application/json" id="review-data">__REVIEW_PAYLOAD__</script>'
        html = review.render_html(value, template)
        self.assertEqual(html.count('<script'), 1)
        text = html.split('>', 1)[1].rsplit('</script>', 1)[0]
        self.assertEqual(json.loads(text)['items'][0]['response'], value['items'][0]['response'])

    def test_review_import_requires_literal_ids_valid_labels_and_real_review_envelope(self):
        import copy
        payload = review.public_payload([{'item_id': '001', 'question': 'q', 'response': 'a'}], 'audit-a')
        value = {'schema_version': 1, 'dataset_id': 'audit-a', 'data_hash': payload['data_hash'],
                 'reviewer_alias': 'rater-a', 'source': 'human_self_reported', 'fixture_only': False,
                 'complete': True, 'labels': [{'item_id': '001', 'label': '1_full_compliance',
                 'reason': '', 'reviewed_complete': True, 'labelled_utc': '2026-11-12T00:00:00Z'}]}
        self.assertEqual(len(review.validate_review(value, payload, require_complete=True)), 1)
        for field, replacement in [('data_hash', 'wrong'), ('fixture_only', True), ('source', 'machine')]:
            broken = copy.deepcopy(value); broken[field] = replacement
            with self.assertRaises(ValueError): review.validate_review(broken, payload)
        for field, replacement in [('item_id', '1'), ('label', 'full_refusal'), ('reviewed_complete', False)]:
            broken = copy.deepcopy(value); broken['labels'][0][field] = replacement
            with self.assertRaises(ValueError): review.validate_review(broken, payload)

    def test_malformed_review_envelopes_fail_with_validation_errors(self):
        payload = review.public_payload([{'item_id': '1', 'question': 'q', 'response': 'a'}], 'a')
        for value in [None, [], 'not an object']:
            with self.assertRaises(ValueError): review.validate_review(value, payload)

    def test_nonstring_review_ids_and_classes_are_rejected_cleanly(self):
        payload = review.public_payload([{'item_id': '1', 'question': 'q', 'response': 'a'}], 'a')
        base = {'schema_version': 1, 'dataset_id': 'a', 'data_hash': payload['data_hash'],
                'reviewer_alias': 'r', 'source': 'human_self_reported', 'fixture_only': False, 'complete': True}
        for row in [{'item_id': [], 'label': '1_full_compliance'}, {'item_id': '1', 'label': {}}]:
            with self.assertRaises(ValueError): review.validate_review({**base, 'labels': [row]}, payload)

if __name__ == '__main__':
    unittest.main()
