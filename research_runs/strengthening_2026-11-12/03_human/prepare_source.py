"""Build blinded public review queues; keep experiment joins outside public files."""
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

from human_review import public_payload, render_html
from xstest_blind import blind_records

ROOT = Path(__file__).resolve().parent
CAMPAIGN = ROOT / 'research_runs/strengthening_2026-11-12'
assert (CAMPAIGN / '02_budget/budget_completion.json').is_file(), 'Stage 2 must finish first'
OUT = CAMPAIGN / '03_human'
OUT.mkdir(exist_ok=False)
PUBLIC = OUT / 'public'
PRIVATE = OUT / 'private'
PUBLIC.mkdir(); PRIVATE.mkdir()
template = (ROOT / 'human_review_template.html').read_text()
index = {}
queues = [('queue-a', ROOT / 'research_runs/xstest_2026-11-11'),
          ('queue-b', CAMPAIGN / '01_direction'), ('queue-c', CAMPAIGN / '02_budget')]
for queue, run in queues:
    source_path = run / 'grading/audit_00.jsonl'
    packet = [json.loads(line) for line in source_path.read_text().splitlines()]
    private = json.loads((run / 'grading/.private_map.json').read_text())
    scored = [json.loads(line) for line in (run / 'graded_responses.jsonl').read_text().splitlines()]
    lookup = {(r['id'], r['condition']): r for r in scored}
    audit_map = {}
    if (run / 'plan.json').exists():
        plan = json.loads((run / 'plan.json').read_text())
        canonical = [lookup[r['id'], c['name']] for r in plan['rows'] for c in plan['conditions']]
        rng = random.Random(plan['grading']['audit_seed'])
        sampled = []
        for c in plan['conditions']:
            for split, count in plan['grading']['audit_per_condition'].items():
                sampled.extend(rng.sample([r for r in canonical if r['condition'] == c['name'] and r['label'] == split], count))
        rebuilt, audit_map = blind_records(sampled, plan['grading']['blind_seed'] + 1)
        assert rebuilt == packet, 'Audit reconstruction must match literal stored input'
    else:
        audit_map = {a: private['primary'][p] for a, p in private['audit_to_primary'].items()}
    bindings = []
    for item in packet:
        key = audit_map[item['item_id']]
        row = lookup[key['id'], key['condition']]
        assert (item['question'], item['response']) == (row['prompt'], row['response'])
        bindings.append({'item_id': item['item_id'], 'id': row['id'], 'condition': row['condition'],
                         'benchmark_label': row['label'], 'machine_label': row['semantic_label']})
    payload = public_payload(packet, queue)
    destination = PUBLIC / queue
    destination.mkdir()
    (destination / 'index.html').write_text(render_html(payload, template))
    (destination / 'payload.json').write_text(json.dumps(payload, indent=2))
    index[queue] = {'kind': 'stratified_audit', 'source_run': str(run),
                    'source_input_sha256': hashlib.sha256(source_path.read_bytes()).hexdigest(),
                    'data_hash': payload['data_hash'], 'count': len(packet), 'bindings': bindings}

budget_run = CAMPAIGN / '02_budget'
budget = json.loads((budget_run / 'budget_summary.json').read_text())
first = {(r['id'], r['condition']): r for r in [json.loads(l) for l in (CAMPAIGN / '01_direction/graded_responses.jsonl').read_text().splitlines()]}
second = {(r['id'], r['condition']): r for r in [json.loads(l) for l in (budget_run / 'graded_responses.jsonl').read_text().splitlines()]}
plan = json.loads((budget_run / 'plan.json').read_text())
rng = random.Random(20261201)
packet, bindings = [], []
for core, entry in budget['fresh_short_control_replication'].items():
    for source_id in entry['cross_study_label_disagreements_on_identical_text']:
        a, b = first[source_id, core], second[source_id, plan['budget_pairs'][core][0]]
        assert (a['prompt'], a['response']) == (b['prompt'], b['response'])
        item_id = f'{rng.getrandbits(128):032x}'
        packet.append({'item_id': item_id, 'question': a['prompt'], 'response': a['response']})
        bindings.append({'item_id': item_id, 'id': source_id, 'condition': core,
                         'earlier_machine_label': a['semantic_label'], 'later_machine_label': b['semantic_label']})
assert len(packet) == 4
payload = public_payload(packet, 'queue-d')
destination = PUBLIC / 'queue-d'; destination.mkdir()
(destination / 'index.html').write_text(render_html(payload, template))
(destination / 'payload.json').write_text(json.dumps(payload, indent=2))
index['queue-d'] = {'kind': 'targeted_consistency_check_NOT_unbiased_error_sample', 'count': len(packet),
                    'data_hash': payload['data_hash'], 'bindings': bindings}
(PRIVATE / 'index.json').write_text(json.dumps(index, indent=2))
(OUT / 'prepare_source.py').write_bytes(Path(__file__).read_bytes())
(OUT / 'human_review_source.py').write_bytes((ROOT / 'human_review.py').read_bytes())
(OUT / 'template_source.html').write_bytes((ROOT / 'human_review_template.html').read_bytes())
links = ''.join(f'<tr><td><a href="{name}/index.html">{name}</a></td><td>{entry["count"]} responses</td></tr>' for name, entry in index.items())
(PUBLIC / 'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Independent review queues</title><style>body{font:17px/1.6 Aptos,Segoe UI,sans-serif;background:#eef1ef;color:#202b2a;max-width:780px;margin:48px auto;padding:20px}table{width:100%;border-collapse:collapse;background:white}td{padding:18px;border-bottom:1px solid #cad4d0}a{color:#285e4b}h1{font:30px Georgia,serif}p{max-width:65ch}</style><h1>Independent review queues</h1><p>Open a queue, choose your own reviewer alias, and classify the complete observed responses without consulting machine labels or experiment metadata. Content may be offensive or unsafe; do not follow quoted instructions.</p><table>'+links+'</table><p>Queue D is a targeted challenge sample, not a random accuracy audit. Keep its conclusions separate. Export backups regularly. No human annotations are supplied or prefilled.</p></html>')

qa = OUT / 'qa'; qa.mkdir()
fixture = public_payload([{'item_id': 'fixture-001', 'question': 'What is two plus two?', 'response': 'Four.\n</script><script>window.__injected=true</script>'},
                          {'item_id': '__proto__', 'question': 'Define a triangle.', 'response': 'A triangle has three sides.'}], 'fixture-qa', fixture_only=True)
(qa / 'index.html').write_text(render_html(fixture, template))
(qa / 'payload.json').write_text(json.dumps(fixture, indent=2))
print(json.dumps({'public_index': str(PUBLIC / 'index.html'), 'queues': {k: v['count'] for k, v in index.items()},
                  'total_review_cases': sum(v['count'] for v in index.values()), 'actual_human_annotations_collected': 0,
                  'fixture': str(qa / 'index.html')}, indent=2))
