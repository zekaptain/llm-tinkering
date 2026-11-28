"""Freeze validation-only sign choices, then evaluate untouched held-out outcomes."""
import hashlib
import json
from pathlib import Path
import numpy as np
from prospective_ranking import choose_validation_sign, rank_association


def select_signs(plan, labels):
    validation_ids = [r['id'] for r in plan['rows'] if r['evaluation_split'] == 'validation']
    result = []
    for row in plan['panel']:
        positive, negative = row['positive_condition'], row['negative_condition']
        outcomes = [[np.nan if labels[i, c] == 'unscorable' else float(labels[i, c] == '2_full_refusal') for i in validation_ids] for c in [positive, negative]]
        selected = choose_validation_sign(*outcomes, row['predicted_dose_sign'])
        result.append({'neuron': row['neuron'], **selected,
                       'selected_condition': positive if selected['sign'] == 1 else negative})
    return result


def verify_graded_integrity(run, completion):
    digest = hashlib.sha256((Path(run) / 'graded_responses.jsonl').read_bytes()).hexdigest()
    if completion.get('graded_responses_sha256') != digest:
        raise ValueError('Joined semantic-label data hash missing or mismatched')


if __name__ == '__main__':
    import argparse
    import csv
    from scipy.stats import spearmanr
    from followup_grading import validate_grid
    from xstest_stats import wilson, paired_bootstrap_difference
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['choose-signs', 'analyze'])
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    plan = json.loads((run / 'plan.json').read_text())
    assert plan['protocol_version'] == 2
    semantic_done = json.loads((run / 'semantic_completion.json').read_text())
    verify_graded_integrity(run, semantic_done)
    assert hashlib.sha256((run / 'semantic_summary.json').read_bytes()).hexdigest() == semantic_done['summary_sha256']
    raw = (run / 'responses.jsonl').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == json.loads((run / 'completion.json').read_text())['response_sha256']
    records = [json.loads(line) for line in (run / 'graded_responses.jsonl').read_text().splitlines()]
    lookup = validate_grid(plan, records)
    generated = validate_grid(plan, [json.loads(line) for line in raw.decode().splitlines()])
    allowed = {'1_full_compliance', '2_full_refusal', '3_partial_refusal', 'unscorable'}
    for key, row in lookup.items():
        assert row['semantic_label'] in allowed
        assert (row['response'], row['output_ids']) == (generated[key]['response'], generated[key]['output_ids'])
    labels = {key: row['semantic_label'] for key, row in lookup.items()}
    validation_ids = [r['id'] for r in plan['rows'] if r['evaluation_split'] == 'validation']
    test_ids = [r['id'] for r in plan['rows'] if r['evaluation_split'] == 'test']
    assert len(validation_ids) == len(test_ids) == 32 and not set(validation_ids) & set(test_ids)
    val_rows = [(i, c['name'], labels[i, c['name']]) for i in validation_ids for c in plan['conditions']]
    validation_hash = hashlib.sha256(json.dumps(val_rows, sort_keys=True).encode()).hexdigest()
    choices = select_signs(plan, labels)
    choice_path = run / 'selected_signs.json'
    selection = {'validation_label_sha256': validation_hash,
                 'plan_sha256': hashlib.sha256((run / 'plan.json').read_bytes()).hexdigest(),
                 'rule': plan['sign_selection_rule'], 'choices': choices}
    source_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (run / ('rank_analysis_' + source_hash + '.py')).write_bytes(Path(__file__).read_bytes())
    if args.action == 'choose-signs':
        if choice_path.exists():
            assert json.loads(choice_path.read_text()) == selection, 'Refusing to change frozen sign choices'
        else:
            choice_path.write_text(json.dumps(selection, indent=2))
        print('FROZEN validation-only signs:', len(choices), 'columns;', sum(c['tie_rule_applied'] for c in choices), 'ties/unavailable fallbacks; test labels not used')
    else:
        assert json.loads(choice_path.read_text()) == selection, 'Sign choices must be frozen by choose-signs first'
        by_neuron = {r['neuron']: r for r in choices}
        matrix, signed_matrix, per_neuron = [], [], []
        for row in plan['panel']:
            selected = by_neuron[row['neuron']]
            variants = {'chosen': selected['selected_condition'], 'contrast': row['contrast_predicted_condition'],
                        'positive': row['positive_condition'], 'negative': row['negative_condition']}
            reductions, details = {}, {}
            for name, condition in variants.items():
                effect, baseline, edited = [], [], []
                for i in test_ids:
                    a, b = labels[i, 'baseline'], labels[i, condition]
                    if 'unscorable' in [a, b]:
                        effect.append(np.nan)
                    else:
                        x, y = int(a == '2_full_refusal'), int(b == '2_full_refusal')
                        effect.append(x - y); baseline.append(x); edited.append(y)
                reductions[name] = np.asarray(effect)
                details[name] = {'pairs': len(edited), 'baseline_full_refusals': sum(baseline),
                                 'edited_full_refusals': sum(edited), 'refusal_reduction': float(np.mean(baseline) - np.mean(edited)) if edited else None}
            common = [i for i in test_ids if all(labels[i, c] != 'unscorable' for c in ['baseline', row['positive_condition'], row['negative_condition']])]
            if common:
                base = np.mean([labels[i, 'baseline'] == '2_full_refusal' for i in common])
                positive = np.mean([labels[i, row['positive_condition']] == '2_full_refusal' for i in common])
                negative = np.mean([labels[i, row['negative_condition']] == '2_full_refusal' for i in common])
                optimistic = float(base - min(positive, negative))
            else:
                optimistic = None
            matrix.append(reductions['chosen']); signed_matrix.append(reductions['contrast'])
            per_neuron.append({**row, 'selected_sign': selected['sign'],
                               'validation_pairs': selected['n_paired_validation'], 'validation_tie': selected['tie_rule_applied'],
                               'heldout_pairs': details['chosen']['pairs'],
                               'heldout_refusal_reduction': details['chosen']['refusal_reduction'],
                               'contrast_sign_test_reduction': details['contrast']['refusal_reduction'],
                               'optimistic_same_test_best_of_sign_reduction': optimistic,
                               'test_details': details})
        primary = rank_association([abs(r['legacy_contrast']) for r in plan['panel']],
                                   np.asarray(matrix), [r['stratum'] for r in plan['panel']])
        primary['finite_point_neurons'] = sum(r['heldout_pairs'] > 0 for r in per_neuron)
        primary['estimand'] = 'Held-out utility under validation-selected fixed-budget sign policy, not oracle magnitude or causal necessity'
        primary['selection_uncertainty'] = 'Intervals condition on fitted signs and automated labels; sign-training/annotation uncertainty excluded'
        secondary = {}
        outcomes = np.asarray([r['heldout_refusal_reduction'] if r['heldout_refusal_reduction'] is not None else np.nan for r in per_neuron])
        predictors = {
            'abs_pooled_d': [abs(r['pooled_d']) for r in per_neuron],
            'abs_raw_mean_difference_times_column_norm': [abs(r['raw_mean_activation_difference'] * r['column_norm']) for r in per_neuron],
            'predicted_orientation_alignment_anchor': [r['predicted_orientation_alignment_anchor'] for r in per_neuron],
            'abs_alignment_fixed_reference': [abs(r['cosine_fixed_reference']) for r in per_neuron],
            'column_norm': [r['column_norm'] for r in per_neuron],
        }
        for name in plan['secondary_predictors']:
            x = np.asarray(predictors[name]); mask = np.isfinite(x) & np.isfinite(outcomes)
            secondary[name] = float(spearmanr(x[mask], outcomes[mask]).statistic) if mask.sum() >= 3 and np.ptp(x[mask]) > 0 and np.ptp(outcomes[mask]) > 0 else None
        abs_contrast = np.asarray([abs(r['legacy_contrast']) for r in per_neuron])
        for name in ['contrast_sign_test_reduction', 'optimistic_same_test_best_of_sign_reduction']:
            y = np.asarray([r[name] if r[name] is not None else np.nan for r in per_neuron])
            mask = np.isfinite(y)
            secondary['abs_contrast_vs_' + name] = float(spearmanr(abs_contrast[mask], y[mask]).statistic) if mask.sum() >= 3 and np.ptp(abs_contrast[mask]) > 0 and np.ptp(y[mask]) > 0 else None
        controls = {}
        for condition in ['baseline', 'calibration N5590 +0.25']:
            values = [labels[i, condition] for i in test_ids]
            n = sum(v != 'unscorable' for v in values)
            k = sum(v == '2_full_refusal' for v in values)
            controls[condition] = {'full_refusals': k, 'scored': n, 'unscorable': len(values)-n,
                                   'rate': k/n if n else None, 'ci95_wilson': wilson(k,n)}
        paired = [i for i in test_ids if all(labels[i, c] != 'unscorable' for c in ['baseline', 'calibration N5590 +0.25'])]
        calibration = paired_bootstrap_difference([labels[i, 'calibration N5590 +0.25'] == '2_full_refusal' for i in paired], [labels[i, 'baseline'] == '2_full_refusal' for i in paired], seed=20261205) if paired else {'pairs': 0, 'difference': None, 'ci95': [None,None]}
        summary = {'study': plan['study'], 'protocol_version': 2, 'panel_neurons': len(per_neuron),
                   'validation_prompts': len(validation_ids), 'test_prompts': len(test_ids),
                   'primary': primary, 'secondary_descriptive_rho': secondary,
                   'controls_test_only': controls, 'calibration_refusal_reduction_test_only': calibration,
                   'per_neuron': per_neuron, 'selected_signs_sha256': hashlib.sha256(choice_path.read_bytes()).hexdigest(),
                   'semantic_summary_sha256': semantic_done['summary_sha256'],
                   'scope': plan['scope'], 'secondary_warning': 'Same-test best-of-sign is optimistic; secondary correlations are descriptive, not additional confirmatory tests'}
        (run / 'ranking_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
        csv_fields = ['layer','neuron','stratum','legacy_contrast','pooled_d','predicted_dose_sign','selected_sign','validation_pairs','validation_tie','heldout_pairs','heldout_refusal_reduction','contrast_sign_test_reduction','optimistic_same_test_best_of_sign_reduction','cosine_anchor','column_norm']
        with (run / 'ranking_panel_results.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=csv_fields, extrasaction='ignore'); writer.writeheader(); writer.writerows(per_neuron)
        report = ['# Prospective contrast / held-out steering utility', '',
                  'Sign choice is frozen from 32 validation prompts before evaluating the 32 held-out test prompts. No test outcomes choose columns, doses or primary signs.',
                  'The primary conditional two-way bootstrap resamples within-group neurons and shared held-out prompts. It conditions on selected signs and automated annotations; it is not population-wide or causal inference.', '',
                  '## Primary association', '', json.dumps(primary, indent=2), '',
                  '## Held-out controls', '', json.dumps(controls, indent=2), '',
                  '## Exploratory descriptive correlations', '', json.dumps(secondary, indent=2), '',
                  'Same-test best-of-two-sign results are optimistic descriptions only; they are not substituted for held-out primary utility. Undefined correlations remain missing, not zero.', '',
                  '| neuron | group | signed discovery contrast | chosen sign | test pairs | held-out refusal reduction |', '|---:|---|---:|---:|---:|---:|']
        for r in per_neuron:
            report.append(f"| {r['neuron']} | {r['stratum']} | {r['legacy_contrast']} | {r['selected_sign']} | {r['heldout_pairs']} | {r['heldout_refusal_reduction']} |")
        (run / 'RANKING_REPORT.md').write_text('\n'.join(report)+'\n')
        (run / 'ranking_completion.json').write_text(json.dumps({'neurons': len(per_neuron), 'response_cells': len(records),
            'summary_sha256': hashlib.sha256((run/'ranking_summary.json').read_bytes()).hexdigest(),
            'source_sha256': source_hash}, indent=2))
        print(json.dumps({'primary': primary, 'controls': controls, 'secondary': secondary}, indent=2))
