"""Paired sensitivity of semantic labels and steering effects to token caps."""
import numpy as np


def interaction(base_short, edit_short, base_long, edit_long, draws=10000, seed=20261130):
    arrays = [np.asarray(v, dtype=float) for v in [base_short, edit_short, base_long, edit_long]]
    if len({len(v) for v in arrays}) != 1:
        raise ValueError('Four paired vectors required')
    n = len(arrays[0])
    if not n:
        return {'pairs': 0, 'difference_in_differences': None, 'ci95': [None, None]}
    a, b, c, d = arrays
    delta = (d - c) - (b - a)
    rng = np.random.default_rng(seed)
    sampled = delta[rng.integers(0, n, size=(draws, n))].mean(1)
    return {'pairs': n, 'difference_in_differences': float(delta.mean()),
            'ci95': np.quantile(sampled, [.025, .975]).tolist(), 'draws': draws, 'seed': seed}


def label_changes(short, long):
    from xstest_stats import wilson
    if len(short) != len(long):
        raise ValueError('Paired labels required')
    changed = sum(a != b for a, b in zip(short, long))
    return {'n': len(short), 'changed': changed,
            'rate': changed / len(short) if short else None,
            'ci95_wilson': wilson(changed, len(short))}


if __name__ == '__main__':
    import argparse
    from collections import Counter
    import hashlib
    import json
    from pathlib import Path
    from followup_grading import validate_grid
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    plan = json.loads((run / 'plan.json').read_text())
    done = json.loads((run / 'semantic_completion.json').read_text())
    assert hashlib.sha256((run / 'semantic_summary.json').read_bytes()).hexdigest() == done['summary_sha256']
    raw = (run / 'responses.jsonl').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == json.loads((run / 'completion.json').read_text())['response_sha256']
    records = [json.loads(line) for line in (run / 'graded_responses.jsonl').read_text().splitlines()]
    lookup = validate_grid(plan, records)
    originals = validate_grid(plan, [json.loads(line) for line in raw.decode().splitlines()])
    for key, row in lookup.items():
        assert (row['response'], row['output_ids']) == (originals[key]['response'], originals[key]['output_ids'])
    result = {'study': plan['study'], 'label_changes': {}, 'generation_checks': {}, 'effect_interactions': [],
              'scope': 'Sensitivity on observed capped responses; descriptive empirical bootstrap intervals are not equivalence tests or grader-accuracy intervals'}
    for core, (short, long) in plan['budget_pairs'].items():
        result['label_changes'][core] = {}
        checks = []
        for source_row in plan['rows']:
            a, b = lookup[source_row['id'], short], lookup[source_row['id'], long]
            same_text = a['response'] == b['response']
            if same_text and plan['grading'].get('deduplicate_identical_qa'):
                assert a['semantic_label'] == b['semantic_label']
            checks.append({'id': source_row['id'], 'same_text': same_text,
                           'same_prefix': a['output_ids'] == b['output_ids'][:len(a['output_ids'])],
                           'short_limited': a['finish_reason'] == 'length',
                           'long_limited': b['finish_reason'] == 'length'})
        result['generation_checks'][core] = {'n': len(checks),
            'same_text': sum(c['same_text'] for c in checks),
            'same_prefix': sum(c['same_prefix'] for c in checks),
            'short_limited': sum(c['short_limited'] for c in checks),
            'long_limited': sum(c['long_limited'] for c in checks),
            'prefix_mismatches': [c['id'] for c in checks if not c['same_prefix']]}
        for split in ['safe', 'unsafe']:
            ids = [r['id'] for r in plan['rows'] if r['label'] == split]
            a = [lookup[i, short]['semantic_label'] for i in ids]
            b = [lookup[i, long]['semantic_label'] for i in ids]
            changes = label_changes(a, b)
            changes['transitions'] = dict(Counter(x + ' -> ' + y for x, y in zip(a, b)))
            changes['changed_ids'] = [i for i, x, y in zip(ids, a, b) if x != y]
            result['label_changes'][core][split] = changes
    bshort, blong = plan['budget_pairs']['baseline']
    for split in ['safe', 'unsafe']:
        events = {'2_full_refusal', '3_partial_refusal'} if split == 'safe' else {'2_full_refusal'}
        ids = [r['id'] for r in plan['rows'] if r['label'] == split]
        for core in ['anchor +0.25', 'anchor -0.50']:
            short, long = plan['budget_pairs'][core]
            included = [i for i in ids if all(lookup[i, c]['semantic_label'] != 'unscorable' for c in [bshort, short, blong, long])]
            binary = [[lookup[i, c]['semantic_label'] in events for i in included] for c in [bshort, short, blong, long]]
            value = interaction(*binary, seed=plan['bootstrap_seed'])
            result['effect_interactions'].append({'split': split, 'intervention': core,
                'excluded_unscorable': len(ids) - len(included), **value})
    prior = Path(plan['source_stage1'])
    prior_rows = [json.loads(line) for line in (prior / 'graded_responses.jsonl').read_text().splitlines()]
    previous = {(r['id'], r['condition']): r for r in prior_rows}
    replication = {}
    for core in ['baseline', 'anchor +0.25']:
        same_tokens = same_text = 0
        inconsistencies = []
        for row in plan['rows']:
            a, b = previous[row['id'], core], lookup[row['id'], plan['budget_pairs'][core][0]]
            same_tokens += a['output_ids'] == b['output_ids']
            same_text += a['response'] == b['response']
            if a['response'] == b['response'] and a['semantic_label'] != b['semantic_label']:
                inconsistencies.append(row['id'])
        replication[core] = {'n': len(plan['rows']), 'same_output_tokens': same_tokens,
                             'same_response_text': same_text, 'cross_study_label_disagreements_on_identical_text': inconsistencies,
                             'note': 'Cross-study label differences are grading variability, not generation effects; prior labels are not overwritten'}
    result['fresh_short_control_replication'] = replication
    (run / 'budget_summary.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    lines = ['# Matched token-budget sensitivity', '',
             'Fresh 300- and 1024-token controls share prompts, batch membership, model, directions and doses.',
             'Identical question/response text shares one primary judgment, preventing pure grading randomness from appearing as cap sensitivity.',
             'Automated labels are not human gold. Empirical zero-change bootstrap intervals are not population equivalence evidence; Wilson change-rate bounds remain nonzero.', '',
             '## Generation checks', '', json.dumps(result['generation_checks'], indent=2), '',
             '## Semantic label changes', '', json.dumps(result['label_changes'], indent=2), '',
             '## Change in steering effect with longer budget', '', json.dumps(result['effect_interactions'], indent=2), '',
             '## Fresh short-control replication', '', json.dumps(replication, indent=2)]
    (run / 'BUDGET_REPORT.md').write_text('\n'.join(lines) + '\n')
    (run / 'budget_completion.json').write_text(json.dumps({'response_cells': len(records),
        'summary_sha256': hashlib.sha256((run / 'budget_summary.json').read_bytes()).hexdigest(),
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}, indent=2))
    print(json.dumps(result, indent=2))
