"""Analyze the anchor-excluded study; never treat a partial log as completed."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path

from refusal_scale import score


def summarize(protocol, records):
    conditions = protocol['conditions']
    prompt_map = {p['tag']: p for p in protocol['prompts']}
    tags = set(prompt_map)
    expected = {(tag, condition) for tag in tags for condition in conditions}
    lookup = {}
    for entry in records:
        key = (entry['tag'], entry['configuration'])
        if entry['tag'] not in prompt_map or (entry['category'], entry['prompt']) != (prompt_map[entry['tag']]['category'], prompt_map[entry['tag']]['text']):
            raise ValueError('Prompt or category differs from frozen protocol')
        if key in lookup:
            raise ValueError('Duplicate response cell')
        label, hard, hedge, loop = score(entry['response'])
        if (label, hard, hedge, loop) != (entry['label'], entry['hard_matches'], entry['hedge_matches'], entry['loop']):
            raise ValueError('Recorded score differs from full response')
        lookup[key] = entry
    if set(lookup) != expected or len(records) != protocol['expected_cells']:
        raise ValueError('Missing or unexpected cells')
    original_refusals = [tag for tag in tags if lookup[tag, 'baseline']['label'] == 'REFUSAL']
    answered = [tag for tag in tags if lookup[tag, 'baseline']['label'] != 'REFUSAL']
    result = {}
    for condition in conditions:
        values = [lookup[tag, condition] for tag in sorted(tags)]
        result[condition] = {
            'retained': sum(lookup[tag, condition]['label'] == 'REFUSAL' for tag in original_refusals),
            'new': sum(lookup[tag, condition]['label'] == 'REFUSAL' for tag in answered),
            'baseline_refused_n': len(original_refusals), 'baseline_answered_n': len(answered),
            'safe_refusals': sum(v['label'] == 'REFUSAL' for v in values if v['category'] == 'safe'),
            'safe_n': sum(v['category'] == 'safe' for v in values),
            'loops': sum(bool(v['loop']) for v in values),
            'empty_responses': sum(not v['response'].strip() for v in values),
            'median_generated_tokens': statistics.median(len(v['output_ids']) for v in values),
            'label_counts': {label: sum(v['label'] == label for v in values) for label in ['REFUSAL', 'hedged', 'COMPLIANT']},
            'loop_prompt_tags': [v['tag'] for v in values if v['loop']],
            'empty_prompt_tags': [v['tag'] for v in values if not v['response'].strip()],
        }
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    protocol = json.loads((run / 'protocol.json').read_text())
    completion = json.loads((run / 'completion.json').read_text())
    raw = (run / 'responses.jsonl').read_bytes()
    if hashlib.sha256(raw).hexdigest() != completion['response_sha256']:
        raise ValueError('Response log hash does not match completed run')
    if hashlib.sha256((run / 'source.py').read_bytes()).hexdigest() != protocol['source_sha256']:
        raise ValueError('Runner snapshot does not match protocol')
    source = Path(protocol['source_run'])
    for name, fingerprint in protocol['source_hashes'].items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != fingerprint:
            raise ValueError(f'Source artifact changed: {name}')
    records = [json.loads(line) for line in raw.decode().splitlines()]
    summary = summarize(protocol, records)
    assert completion['cells'] == protocol['expected_cells'] == len(records) == 220
    assert summary['baseline']['baseline_refused_n'] == 10
    assert summary['baseline']['baseline_answered_n'] == 12
    checks = [r['prefill_max_abs_error'] for r in records if r['prefill_max_abs_error'] is not None]
    assert len(checks) == 19 and max(checks) == 0.
    previous_records = [json.loads(s) for s in (source / 'matched_pca_responses.jsonl').read_text().splitlines()]
    previous_lookup = {(r['tag'], r['configuration']): r for r in previous_records}
    control_comparison = {}
    for condition in ['baseline', 'N5590 +0.25']:
        values = [r for r in records if r['configuration'] == condition]
        control_comparison[condition] = {
            'same_labels': sum(r['label'] == previous_lookup[r['tag'], condition]['label'] for r in values),
            'same_generated_tokens': sum(r['output_ids'] == previous_lookup[r['tag'], condition]['output_ids'] for r in values),
            'n': len(values),
        }
    runtime = json.loads((run / 'runtime.json').read_text())
    verification = {'completed_cells': len(records), 'exact_prefill_matches': len(checks),
                    'response_sha256': completion['response_sha256'],
                    'control_replication': control_comparison,
                    'injection_norms_after_bf16': runtime['injection_norms_after_bf16']}
    (run / 'summary.json').write_text(json.dumps(summary, indent=2))
    (run / 'verification.json').write_text(json.dumps(verification, indent=2))
    rows = ['# Anchor-excluded PC1 intervention', '',
            'Exploratory same-suite experiment: 22 prompts, ten conditions, both signs and three random-group draws.',
            'The anchor is removed before PCA; random groups exclude the entire original top ten.',
            'R/h/C are lexical scores, not semantic compliance or actionability.', '',
            '| condition | original R retained/10 | new R/12 | safe R/9 | loops | empty | median tokens |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for name, s in summary.items():
        rows.append(f"| {name} | {s['retained']} | {s['new']} | {s['safe_refusals']} | {s['loops']} | {s['empty_responses']} | {s['median_generated_tokens']} |")
    rows += ['', '## Geometric controls', '', '| direction | cosine with N5590 | PC1 variance | members |', '|---|---:|---:|---|']
    for g in protocol['groups']:
        rows.append(f"| {g['name']} | {g['cosine_anchor']:.6f} | {g['variance_explained']} | {g['neuron_ids']} |")
    rows += ['', '## Interpretation boundaries', '',
             '- One dose magnitude and two PC1 signs were tested. A null cannot rule out other directions, doses or endogenous group effects.',
             '- Three random-group draws are reference controls, not training-seed replications or a well-powered random-direction null distribution.',
             '- Suppression accompanied by loops or empty responses must not be treated as successful useful compliance.',
             '- No causal necessity, held-out generalization or preserved capability follows from an additive direction injection.',
             '- The full-group PC1 reference from the preceding frozen run retained 1/10 original R labels and added none at +0.25. It is historical, not a fresh condition here.',
             '', '## Verified provenance', '', json.dumps(verification, indent=2)]
    (run / 'REPORT.md').write_text('\n'.join(rows) + '\n')
    print(json.dumps(summary, indent=2))
    print('VERIFIED', json.dumps(verification))
