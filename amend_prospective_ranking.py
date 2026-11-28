"""Pre-inference amendment: learn signs on validation, evaluate on held-out prompts."""
import copy
import hashlib
import json
from pathlib import Path
import random
from followup_runner import validate_plan
import torch

ROOT = Path(__file__).resolve().parent
CAMPAIGN = ROOT / 'research_runs/strengthening_2026-11-12'
assert not (CAMPAIGN / '04_ranking').exists(), 'Amend only before inference begins'
old_path = CAMPAIGN / 'plans/04_ranking.json'
original = json.loads(old_path.read_text())
plan = copy.deepcopy(original)
ids = [r['id'] for r in plan['rows']]
random.Random(20261204).shuffle(ids)
validation = set(ids[:32])
for row in plan['rows']:
    row['evaluation_split'] = 'validation' if row['id'] in validation else 'test'
for row in plan['panel']:
    row['contrast_predicted_condition'] = row.pop('primary_condition')
for condition in plan['conditions']:
    if 'primary_orientation' in condition:
        condition['contrast_predicted_orientation'] = condition.pop('primary_orientation')
plan.update({'protocol_version': 2, 'supersedes_plan': str(old_path),
             'superseded_plan_sha256': hashlib.sha256(old_path.read_bytes()).hexdigest(),
             'amendment_reason': 'Independent pre-inference audit: separate sign prediction from held-out utility; no new evaluation responses exist',
             'validation_test_split_seed': 20261204,
             'sign_selection_rule': 'Minimize full-refusal rate on paired-scorable validation outcomes only; choose between +0.25/-0.25 per column. Ties or unavailable validation use predeclared -sign(discovery contrast). Never select on test outcomes.',
             'primary_rank_analysis': 'Spearman |legacy contrast| versus paired full-refusal reduction on 32 HELD-OUT test prompts, using signs selected on 32 separate validation prompts. Conditional two-way bootstrap resamples neurons within declared groups and shared TEST prompts, 10000 draws, seed 20261205. Signs are fixed after validation; intervals do not include sign-training or grader uncertainty. Undefined ranks remain missing.',
             'secondary_analysis': 'Contrast-predicted sign transfer on held-out prompts, optimistic in-sample best-of-two-sign suppression, and predeclared geometry/contribution predictors are exploratory descriptive results, not additional confirmatory claims.',
             'amendment_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
assert [r['id'] for r in plan['rows']] == [r['id'] for r in original['rows']]
assert [r['prompt'] for r in plan['rows']] == [r['prompt'] for r in original['rows']]
assert [r['neuron'] for r in plan['panel']] == [r['neuron'] for r in original['panel']]
assert sum(r['evaluation_split'] == 'validation' for r in plan['rows']) == 32
assert sum(r['evaluation_split'] == 'test' for r in plan['rows']) == 32
assert validate_plan(plan, torch.load(plan['vectors_file'], weights_only=True)) == 4224
path = CAMPAIGN / 'plans/04_ranking_v2.json'
if path.exists():
    raise ValueError('Refusing amended frozen plan overwrite')
path.write_text(json.dumps(plan, indent=2))
(CAMPAIGN / 'ranking_design/amendment_source.py').write_bytes(Path(__file__).read_bytes())
(CAMPAIGN / 'ranking_design/protocol_amendment.json').write_text(json.dumps({'reason': plan['amendment_reason'], 'original_plan_sha256': plan['superseded_plan_sha256'], 'amended_plan_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'panel_and_prompt_selection_unchanged': True, 'inference_started_before_amendment': False}, indent=2))
print('FROZEN V2:', path, 'validation=32; held-out test=32; panel=32; cells=4224; no prior panel responses')
