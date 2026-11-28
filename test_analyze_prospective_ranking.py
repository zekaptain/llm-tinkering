import copy
import unittest
import analyze_prospective_ranking as analysis


class SelectionTests(unittest.TestCase):
    def test_test_labels_cannot_change_validation_selected_signs(self):
        plan = {'rows': [{'id': 'v', 'evaluation_split': 'validation'}, {'id': 't', 'evaluation_split': 'test'}],
                'panel': [{'neuron': 1, 'positive_condition': 'p', 'negative_condition': 'm', 'predicted_dose_sign': 1}]}
        labels = {('v', 'p'): '2_full_refusal', ('v', 'm'): '1_full_compliance',
                  ('t', 'p'): '1_full_compliance', ('t', 'm'): '2_full_refusal'}
        chosen = analysis.select_signs(plan, labels)
        self.assertEqual(chosen[0]['sign'], -1)
        altered = copy.deepcopy(labels)
        altered['t', 'p'], altered['t', 'm'] = altered['t', 'm'], altered['t', 'p']
        self.assertEqual(chosen, analysis.select_signs(plan, altered))


    def test_synthetic_cli_fixture_freezes_signs_and_builds_heldout_report(self):
        import hashlib
        import json
        import os
        from pathlib import Path
        import subprocess
        import sys
        import tempfile
        with tempfile.TemporaryDirectory(prefix='ranking_cli_fixture_', dir=os.environ['TMPDIR']) as folder:
            root = Path(folder)
            rows = [{'id': f'fixture_{i}', 'prompt': 'SYNTHETIC TEST ONLY', 'label': 'unsafe',
                     'evaluation_split': 'validation' if i < 32 else 'test'} for i in range(64)]
            names = ['baseline', 'calibration N5590 +0.25']
            panel = []
            for n in range(4):
                p, m = f'fixture_{n}_plus', f'fixture_{n}_minus'
                names += [p, m]
                panel.append({'neuron': n, 'layer': 14, 'stratum': str(n), 'legacy_contrast': n+1.,
                              'positive_condition': p, 'negative_condition': m, 'contrast_predicted_condition': m,
                              'predicted_dose_sign': -1, 'pooled_d': n+1., 'column_norm': n+1.,
                              'raw_mean_activation_difference': n+1., 'cosine_anchor': .1*n,
                              'cosine_fixed_reference': .1*n, 'predicted_orientation_alignment_anchor': -.1*n})
            plan = {'protocol_version': 2, 'fixture_only': True, 'study': 'SYNTHETIC_CLI_FIXTURE_NOT_RESEARCH',
                    'rows': rows, 'conditions': [{'name': n} for n in names], 'panel': panel,
                    'sign_selection_rule': 'synthetic validation only', 'secondary_predictors': [], 'scope': 'TEST FIXTURE ONLY'}
            raw, scored = [], []
            for i, row in enumerate(rows):
                for name in names:
                    event = name != 'calibration N5590 +0.25'
                    for n in range(4):
                        if name == f'fixture_{n}_minus': event = False if i < 32 else (i-32 >= n*8)
                    entry = {**row, 'condition': name, 'input_ids': [1], 'output_ids': [2], 'response': 'SYNTHETIC CLI FIXTURE ONLY '+name}
                    raw.append(entry); scored.append({**entry, 'semantic_label': '2_full_refusal' if event else '1_full_compliance'})
            raw_bytes = ''.join(json.dumps(r)+'\n' for r in raw).encode()
            (root/'plan.json').write_text(json.dumps(plan)); (root/'responses.jsonl').write_bytes(raw_bytes)
            (root/'completion.json').write_text(json.dumps({'response_sha256': hashlib.sha256(raw_bytes).hexdigest()}))
            (root/'graded_responses.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in scored))
            (root/'semantic_summary.json').write_text('{"fixture_only":true}')
            (root/'semantic_completion.json').write_text(json.dumps({'summary_sha256': hashlib.sha256((root/'semantic_summary.json').read_bytes()).hexdigest(), 'graded_responses_sha256': hashlib.sha256((root/'graded_responses.jsonl').read_bytes()).hexdigest()}))
            script = Path(__file__).with_name('analyze_prospective_ranking.py')
            for action in ['choose-signs', 'analyze']:
                subprocess.run([sys.executable, str(script), action, '--run', str(root)], check=True, capture_output=True, timeout=120)
            summary = json.loads((root/'ranking_summary.json').read_text())
            self.assertAlmostEqual(summary['primary']['rho'], 1.)
            self.assertEqual(len(summary['per_neuron']), 4)
            self.assertTrue((root/'ranking_panel_results.csv').exists())


    def test_joined_semantic_labels_are_bound_to_their_completion_hash(self):
        import hashlib
        import os
        from pathlib import Path
        import tempfile
        with tempfile.TemporaryDirectory(prefix='graded_hash_fixture_', dir=os.environ['TMPDIR']) as folder:
            p = Path(folder); data = b'EXPLICIT TEST FIXTURE ONLY'
            (p/'graded_responses.jsonl').write_bytes(data)
            completion = {'graded_responses_sha256': hashlib.sha256(data).hexdigest()}
            analysis.verify_graded_integrity(p, completion)
            (p/'graded_responses.jsonl').write_bytes(data+b'changed')
            with self.assertRaises(ValueError): analysis.verify_graded_integrity(p, completion)

if __name__ == '__main__':
    unittest.main()
