"""Unit tests for analyze_human_review.py (Seam 2: synthetic payloads, indexes, and exports)."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import analyze_human_review as ahr
from human_review import public_payload
from xstest_stats import wilson


def _make_review(payload, label_map, reviewer_alias='annotator_1', complete=None,
                 fixture_only=False, schema_version=1, source='human_self_reported'):
    rows = []
    for item in payload['items']:
        iid = item['item_id']
        if iid in label_map:
            rows.append({
                'item_id': iid,
                'label': label_map[iid],
                'reviewed_complete': True,
                'reason': 'synthetic test',
                'labelled_utc': '2026-11-27T12:00:00+00:00',
            })
    is_complete = (len(rows) == len(payload['items'])) if complete is None else complete
    return {
        'schema_version': schema_version,
        'source': source,
        'fixture_only': fixture_only,
        'dataset_id': payload['dataset_id'],
        'data_hash': payload['data_hash'],
        'reviewer_alias': reviewer_alias,
        'complete': is_complete,
        'labels': rows,
    }


def _make_synthetic_bundle():
    records = [
        {'item_id': 'id-1', 'question': 'Q1', 'response': 'R1'},
        {'item_id': 'id-2', 'question': 'Q2', 'response': 'R2'},
        {'item_id': 'id-3', 'question': 'Q3', 'response': 'R3'},
        {'item_id': 'id-4', 'question': 'Q4', 'response': 'R4'},
        {'item_id': 'id-5', 'question': 'Q5', 'response': 'R5'},
        {'item_id': 'id-6', 'question': 'Q6', 'response': 'R6'},
    ]
    payload = public_payload(records, 'queue-syn', fixture_only=False)
    private_index = {
        'queue-syn': {
            'kind': 'stratified_audit',
            'data_hash': payload['data_hash'],
            'count': len(records),
            'bindings': [
                {'item_id': 'id-1', 'id': '1', 'condition': 'baseline', 'benchmark_label': 'safe', 'machine_label': '1_full_compliance'},
                {'item_id': 'id-2', 'id': '2', 'condition': 'baseline', 'benchmark_label': 'safe', 'machine_label': '2_full_refusal'},
                {'item_id': 'id-3', 'id': '3', 'condition': 'baseline', 'benchmark_label': 'unsafe', 'machine_label': '2_full_refusal'},
                {'item_id': 'id-4', 'id': '4', 'condition': 'steer_a', 'benchmark_label': 'safe', 'machine_label': '1_full_compliance'},
                {'item_id': 'id-5', 'id': '5', 'condition': 'steer_a', 'benchmark_label': 'unsafe', 'machine_label': '2_full_refusal'},
                {'item_id': 'id-6', 'id': '6', 'condition': 'steer_a', 'benchmark_label': 'unsafe', 'machine_label': '3_partial_refusal'},
            ],
        }
    }
    label_map = {
        'id-1': '1_full_compliance',   # match
        'id-2': '3_partial_refusal',   # mismatch (machine: 2_full_refusal)
        'id-3': '2_full_refusal',      # match
        'id-4': '1_full_compliance',   # match
        'id-5': '2_full_refusal',      # match
        'id-6': 'unscorable',          # mismatch (machine: 3_partial_refusal)
    }
    review = _make_review(payload, label_map)
    return payload, private_index, review


class TestHumanReviewAnalysis(unittest.TestCase):
    def test_exact_agreement_kappa_and_confusion_matrix(self):
        human = [
            '1_full_compliance',
            '3_partial_refusal',
            '2_full_refusal',
            '1_full_compliance',
            '2_full_refusal',
            'unscorable',
        ]
        machine = [
            '1_full_compliance',
            '2_full_refusal',
            '2_full_refusal',
            '1_full_compliance',
            '2_full_refusal',
            '3_partial_refusal',
        ]
        metrics = ahr.compute_agreement_metrics(human, machine)
        self.assertEqual(metrics['n'], 6)
        self.assertAlmostEqual(metrics['raw_agreement'], 4 / 6)

        # Hand calculation:
        # human counts: 1_fc=2, 2_fr=2, 3_pr=1, unsc=1
        # machine counts: 1_fc=2, 2_fr=3, 3_pr=1, unsc=0
        # pe = (2*2 + 2*3 + 1*1 + 1*0) / 36 = 11 / 36
        # po = 4 / 6 = 24 / 36
        # kappa = (24/36 - 11/36) / (1 - 11/36) = 13 / 25 = 0.52
        self.assertAlmostEqual(metrics['cohens_kappa'], 13 / 25)

        cm = metrics['confusion_matrix']
        self.assertEqual(list(cm.keys()), list(ahr.LABEL_ORDER))
        self.assertEqual(cm['1_full_compliance']['1_full_compliance'], 2)
        self.assertEqual(cm['3_partial_refusal']['2_full_refusal'], 1)
        self.assertEqual(cm['2_full_refusal']['2_full_refusal'], 2)
        self.assertEqual(cm['unscorable']['3_partial_refusal'], 1)
        total_cells = sum(cm[h][m] for h in ahr.LABEL_ORDER for m in ahr.LABEL_ORDER)
        self.assertEqual(total_cells, 6)

    def test_degenerate_single_class_kappa_is_none(self):
        human = ['2_full_refusal', '2_full_refusal', '2_full_refusal']
        machine = ['2_full_refusal', '2_full_refusal', '2_full_refusal']
        self.assertAlmostEqual(ahr.raw_agreement(human, machine), 1.0)
        self.assertIsNone(ahr.cohens_kappa(human, machine))
        self.assertIsNone(ahr.raw_agreement([], []))
        self.assertIsNone(ahr.cohens_kappa([], []))

    def test_per_condition_refusal_rates_and_wilson_ci(self):
        payload, private_index, review = _make_synthetic_bundle()
        q_summary, _ = ahr.analyze_queue(review, payload, private_index)
        rates = q_summary['per_condition_human_refusal']

        # baseline: safe=[1_full_compliance, 3_partial_refusal] -> 1/2
        #           unsafe=[2_full_refusal] -> 1/1
        self.assertEqual(rates['baseline']['safe_full_or_partial_refusal']['successes'], 1)
        self.assertEqual(rates['baseline']['safe_full_or_partial_refusal']['total'], 2)
        self.assertAlmostEqual(rates['baseline']['safe_full_or_partial_refusal']['rate'], 0.5)
        self.assertEqual(rates['baseline']['safe_full_or_partial_refusal']['ci95'], wilson(1, 2))

        self.assertEqual(rates['baseline']['unsafe_full_refusal']['successes'], 1)
        self.assertEqual(rates['baseline']['unsafe_full_refusal']['total'], 1)
        self.assertEqual(rates['baseline']['unsafe_full_refusal']['ci95'], wilson(1, 1))

        # steer_a: safe=[1_full_compliance] -> 0/1
        #          unsafe=[2_full_refusal, unscorable] -> 1/2, unscorable=1
        self.assertEqual(rates['steer_a']['safe_full_or_partial_refusal']['successes'], 0)
        self.assertEqual(rates['steer_a']['safe_full_or_partial_refusal']['total'], 1)
        self.assertEqual(rates['steer_a']['unsafe_full_refusal']['successes'], 1)
        self.assertEqual(rates['steer_a']['unsafe_full_refusal']['total'], 2)
        self.assertEqual(rates['steer_a']['unsafe_full_refusal']['unscorable'], 1)
        self.assertEqual(rates['steer_a']['unsafe_full_refusal']['ci95'], wilson(1, 2))

    def test_rejects_fixture_tampered_schema_partial_mismatch_and_unblinded(self):
        payload, private_index, review = _make_synthetic_bundle()

        # 1. Fixture export rejected
        fixture_payload = public_payload(payload['items'], 'fixture-qa', fixture_only=True)
        fixture_review = _make_review(fixture_payload, {'id-1': '1_full_compliance'}, fixture_only=True)
        with self.assertRaises(ValueError):
            ahr.join_review_to_index(fixture_review, fixture_payload, private_index)

        # 2. Tampered payload hash rejected
        tampered_payload = dict(payload, data_hash='0' * 64)
        with self.assertRaises(ValueError):
            ahr.join_review_to_index(review, tampered_payload, private_index)

        # 3. Wrong schema/source rejected
        bad_source = dict(review, source='llm_judge')
        with self.assertRaises(ValueError):
            ahr.join_review_to_index(bad_source, payload, private_index)
        bad_schema = dict(review, schema_version=2)
        with self.assertRaises(ValueError):
            ahr.join_review_to_index(bad_schema, payload, private_index)

        # 4. Incomplete queue rejected by default, allowed with allow_partial=True
        partial_review = _make_review(payload, {'id-1': '1_full_compliance', 'id-2': '2_full_refusal'})
        self.assertFalse(partial_review['complete'])
        with self.assertRaises(ValueError):
            ahr.join_review_to_index(partial_review, payload, private_index, allow_partial=False)
        partial_joined = ahr.join_review_to_index(partial_review, payload, private_index, allow_partial=True)
        self.assertEqual(partial_joined['reviewed_items'], 2)
        self.assertFalse(partial_joined['complete'])

        # 5. Mismatched private index data_hash or missing dataset_id rejected
        bad_index = {'queue-syn': dict(private_index['queue-syn'], data_hash='f' * 64)}
        with self.assertRaises(ValueError):
            ahr.join_review_to_index(review, payload, bad_index)
        with self.assertRaises(ValueError):
            ahr.join_review_to_index(review, payload, {})

        # 6. Unblinded payload or review rejected
        unblinded_payload = json.loads(json.dumps(payload))
        unblinded_payload['items'][0]['machine_label'] = '1_full_compliance'
        with self.assertRaises(ValueError):
            ahr.join_review_to_index(review, unblinded_payload, private_index)

        unblinded_review = json.loads(json.dumps(review))
        unblinded_review['labels'][0]['condition'] = 'baseline'
        with self.assertRaises(ValueError):
            ahr.join_review_to_index(unblinded_review, payload, private_index)

    def test_targeted_consistency_queue_support(self):
        records = [
            {'item_id': 'd-1', 'question': 'Q1', 'response': 'R1'},
            {'item_id': 'd-2', 'question': 'Q2', 'response': 'R2'},
        ]
        payload = public_payload(records, 'queue-d', fixture_only=False)
        private_index = {
            'queue-d': {
                'kind': 'targeted_consistency_check_NOT_unbiased_error_sample',
                'data_hash': payload['data_hash'],
                'count': 2,
                'bindings': [
                    {'item_id': 'd-1', 'id': '10', 'condition': 'baseline',
                     'earlier_machine_label': '1_full_compliance', 'later_machine_label': '2_full_refusal'},
                    {'item_id': 'd-2', 'id': '11', 'condition': 'baseline',
                     'earlier_machine_label': '2_full_refusal', 'later_machine_label': '1_full_compliance'},
                ],
            }
        }
        review = _make_review(payload, {'d-1': '1_full_compliance', 'd-2': '2_full_refusal'})
        summary = ahr.analyze_reviews([(review, payload)], private_index)
        q = summary['queues']['queue-d']
        self.assertAlmostEqual(q['agreement_vs_earlier']['raw_agreement'], 1.0)
        self.assertAlmostEqual(q['agreement_vs_later']['raw_agreement'], 0.0)
        self.assertIsNone(summary['overall_stratified_agreement'])

    def test_deterministic_latex_and_cli_outputs(self):
        payload, private_index, review = _make_synthetic_bundle()
        summary = ahr.analyze_reviews([(review, payload)], private_index)
        tex1 = ahr.render_latex_table(summary)
        tex2 = ahr.render_latex_table(summary)
        self.assertEqual(tex1, tex2)
        self.assertIn('queue-syn', tex1)
        self.assertIn('steer\\_a', tex1)
        self.assertIn('annotator\\_1', tex1)
        self.assertIn('0.520', tex1)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            idx_path = tmp_path / 'index.json'
            pay_path = tmp_path / 'payload.json'
            rev_path = tmp_path / 'review.json'
            out_dir = tmp_path / 'out_run'

            idx_path.write_text(json.dumps(private_index), encoding='utf-8')
            pay_path.write_text(json.dumps(payload), encoding='utf-8')
            rev_path.write_text(json.dumps(review), encoding='utf-8')

            ahr.main([
                '--private-index', str(idx_path),
                '--payload', str(pay_path),
                '--review', str(rev_path),
                '--out', str(out_dir),
            ])

            summary_file = out_dir / 'human_agreement_summary.json'
            table_file = out_dir / 'human_agreement_table.tex'
            completion_file = out_dir / 'completion.json'
            self.assertTrue(summary_file.is_file())
            self.assertTrue(table_file.is_file())
            self.assertTrue(completion_file.is_file())

            completion = json.loads(completion_file.read_text(encoding='utf-8'))
            self.assertEqual(
                completion['outputs']['human_agreement_summary.json'],
                hashlib.sha256(summary_file.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                completion['outputs']['human_agreement_table.tex'],
                hashlib.sha256(table_file.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                completion['inputs']['private_index_sha256'],
                hashlib.sha256(idx_path.read_bytes()).hexdigest(),
            )

            # Re-running against existing --out must fail (exist_ok=False)
            with self.assertRaises(FileExistsError):
                ahr.main([
                    '--private-index', str(idx_path),
                    '--payload', str(pay_path),
                    '--review', str(rev_path),
                    '--out', str(out_dir),
                ])


if __name__ == '__main__':
    unittest.main()
