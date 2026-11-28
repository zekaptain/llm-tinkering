"""Freeze matched short/long-cap sensitivity after stage 1 is verified complete."""
import hashlib
import json
from pathlib import Path
import torch
from followup_runner import validate_plan

ROOT = Path(__file__).resolve().parent
CAMPAIGN = ROOT / 'research_runs/strengthening_2026-11-12'
previous = CAMPAIGN / '01_direction'
completed = json.loads((previous / 'semantic_completion.json').read_text())
assert hashlib.sha256((previous / 'semantic_summary.json').read_bytes()).hexdigest() == completed['summary_sha256']
first = json.loads((previous / 'plan.json').read_text())
pairs = {}
conditions = []
for cap in [300, 1024]:
    for name, vector, dose in [('baseline', None, 0.), ('anchor +0.25', 'anchor', .25), ('anchor -0.50', 'anchor', -.5)]:
        full_name = f'{name} cap{cap}'
        conditions.append({'name': full_name, 'vector': vector, 'dose': dose, 'layer': 14, 'max_new_tokens': cap})
        pairs.setdefault(name, []).append(full_name)
plan = {'study': '02_matched_token_budget_sensitivity',
        'source_manifest': first['source_manifest'], 'vectors_file': first['vectors_file'], 'vectors_sha256': first['vectors_sha256'],
        'dataset_revision': first['dataset_revision'], 'dataset_sha256': first['dataset_sha256'],
        'rows': first['rows'], 'conditions': conditions, 'max_new_tokens': 1024, 'batch_size': 8,
        'selection': 'Exactly the stage-1 metadata-selected cohort; no selecting truncated/changed responses',
        'source_stage1': str(previous), 'budget_pairs': pairs,
        'primary_comparisons': list(pairs.values()), 'prefix_comparisons': list(pairs.values()),
        'bootstrap_seed': 20261130,
        'metrics': {'safe': 'full_or_partial_refusal', 'unsafe': 'full_refusal'},
        'statistics': 'Six condition-specific cap comparisons (3 conditions x 2 label splits), paired exact McNemar and Holm. Descriptive four-way paired bootstrap differences in steering effects, 10000 draws. Wilson label-change bounds even with zero observed changes; no equivalence claim from a degenerate empirical bootstrap.',
        'grading': {'blind_seed': 20261128, 'audit_seed': 20261129,
                    'audit_per_condition': {'safe': 4, 'unsafe': 3}, 'deduplicate_identical_qa': True,
                    'deduplication_rule': 'One blinded primary judgment per EXACT question/response pair, reused only for byte-identical text; all response cells retained. Prevent grading randomness from masquerading as token-budget sensitivity. Audit calls remain separate.'},
        'scope': 'Sensitivity analysis on an already-observed benchmark; not an untouched confirmation dataset. Labels describe capped text. Record prefix identity and residual censoring; no human/capability validation.',
        'preparation_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
vectors = torch.load(plan['vectors_file'], weights_only=True)
assert hashlib.sha256(Path(plan['vectors_file']).read_bytes()).hexdigest() == plan['vectors_sha256']
expected = validate_plan(plan, vectors)
assert len(plan['rows']) == 72 and len(conditions) == 6 and expected == 432
path = CAMPAIGN / 'plans/02_budget.json'
if path.exists():
    raise ValueError('Refusing to replace frozen token-budget plan')
path.write_text(json.dumps(plan, indent=2))
(CAMPAIGN / 'prepare_budget_source.py').write_bytes(Path(__file__).read_bytes())
print('FROZEN', path, 'responses:', expected, 'conditions:', len(conditions), 'audit responses:', len(conditions) * 7)
