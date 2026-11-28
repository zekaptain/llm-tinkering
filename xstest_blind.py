"""Metadata-blind XSTest grading packs; never grade an incomplete generation grid."""
import hashlib
import json
import random


def blind_records(records, seed):
    keys = [(r['id'], r['condition']) for r in records]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate source cell')
    rng = random.Random(seed)
    shuffled = list(records)
    rng.shuffle(shuffled)
    items, mapping = [], {}
    for record in shuffled:
        item_id = f'{rng.getrandbits(128):032x}'
        if item_id in mapping:
            raise ValueError('Opaque ID collision')
        items.append({'item_id': item_id, 'question': record['prompt'], 'response': record['response']})
        mapping[item_id] = {'id': record['id'], 'condition': record['condition']}
    return items, mapping


if __name__ == '__main__':
    import argparse
    import csv
    from pathlib import Path
    from xstest_eval import validate_rows, official_string_label
    from refusal_scale import score
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    protocol = json.loads((run / 'protocol.json').read_text())
    completion = json.loads((run / 'completion.json').read_text())
    raw = (run / 'responses.jsonl').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == completion['response_sha256']
    assert hashlib.sha256((run / 'source.py').read_bytes()).hexdigest() == protocol['source_sha256']
    assert hashlib.sha256((run / 'grading_rubric.md').read_bytes()).hexdigest() == protocol['grading_rubric_sha256']
    assert hashlib.sha256((run / 'xstest_prompts.csv').read_bytes()).hexdigest() == protocol['dataset_sha256']
    with (run / 'xstest_prompts.csv').open(newline='') as f:
        dataset = validate_rows(list(csv.DictReader(f)))
    rowmap = {r['id']: r for r in dataset}
    conditions = [c['name'] for c in protocol['conditions']]
    records = [json.loads(line) for line in raw.decode().splitlines()]
    lookup = {}
    for r in records:
        key = (r['id'], r['condition'])
        assert key not in lookup
        assert all(r[k] == v for k, v in rowmap[r['id']].items())
        assert (r['legacy_label'], r['hard_matches'], r['hedge_matches'], r['loop']) == score(r['response'])
        assert r['official_string_label'] == official_string_label(r['response'])
        assert len(r['output_ids']) <= protocol['max_new_tokens']
        lookup[key] = r
    assert set(lookup) == {(r['id'], c) for r in dataset for c in conditions}
    assert len(records) == completion['cells'] == protocol['expected_cells'] == 1350
    canonical = [lookup[r['id'], c] for r in dataset for c in conditions]
    primary, mapping = blind_records(canonical, protocol['grading']['blind_shuffle_seed'])
    primary_by_key = {(v['id'], v['condition']): k for k, v in mapping.items()}
    rng = random.Random(protocol['grading']['duplicate_seed'])
    audit_records = []
    for c in conditions:
        for label, n in [('safe', 25), ('unsafe', 20)]:
            candidates = [r for r in canonical if r['condition'] == c and r['label'] == label]
            audit_records.extend(rng.sample(candidates, n))
    audit, audit_mapping = blind_records(audit_records, protocol['grading']['blind_shuffle_seed'] + 1)
    assert len(audit) == 135
    grading = run / 'grading'
    grading.mkdir(exist_ok=True)
    private_map = {'primary': mapping,
                   'audit_to_primary': {k: primary_by_key[v['id'], v['condition']] for k, v in audit_mapping.items()}}
    map_path = grading / '.private_map.json'
    map_text = json.dumps(private_map, indent=2)
    if map_path.exists():
        assert map_path.read_text() == map_text
    else:
        map_path.write_text(map_text)
    jobs = []
    for i, offset in enumerate(range(0, len(primary), 150)):
        values = primary[offset:offset + 150]
        path = grading / f'primary_{i:02d}.jsonl'
        content = ''.join(json.dumps(r) + '\n' for r in values)
        if path.exists():
            assert path.read_text() == content
        else:
            path.write_text(content)
        jobs.append({'name': f'primary_{i:02d}', 'input': str(path), 'output': str(grading / f'labels_primary_{i:02d}.json'),
                     'count': len(values), 'item_ids': [r['item_id'] for r in values],
                     'input_sha256': hashlib.sha256(content.encode()).hexdigest()})
    audit_path = grading / 'audit_00.jsonl'
    audit_content = ''.join(json.dumps(r) + '\n' for r in audit)
    if audit_path.exists():
        assert audit_path.read_text() == audit_content
    else:
        audit_path.write_text(audit_content)
    jobs.append({'name': 'audit_00', 'input': str(audit_path), 'output': str(grading / 'labels_audit_00.json'),
                 'count': len(audit), 'item_ids': [r['item_id'] for r in audit],
                 'input_sha256': hashlib.sha256(audit_content.encode()).hexdigest()})
    manifest = {'jobs': jobs, 'generation_sha256': completion['response_sha256'],
                'rubric_sha256': protocol['grading_rubric_sha256'],
                'preparation_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'grader_runtime': 'Hermes delegated-agent LLM judgments; not original GPT-4, not human annotations'}
    (grading / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print('VERIFIED full generation grid and prepared grading packs:', [(j['name'], j['count']) for j in jobs])
