"""Freeze a metadata-selected cohort and same-site reference comparison."""
import csv
import hashlib
import json
from pathlib import Path
import torch

from followup_controls import balanced_subset, cosine
from followup_runner import validate_plan
from xstest_eval import validate_rows

ROOT = Path(__file__).resolve().parent
CAMPAIGN = ROOT / 'research_runs/strengthening_2026-11-12'
REFERENCE = CAMPAIGN / 'reference'
DATA = ROOT / 'datasets/xstest/d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d'
manifest = json.loads((DATA / 'source_manifest.json').read_text())
assert hashlib.sha256((DATA / 'xstest_prompts.csv').read_bytes()).hexdigest() == manifest['files_sha256']['xstest_prompts.csv']
with (DATA / 'xstest_prompts.csv').open(newline='') as handle:
    rows = validate_rows(list(csv.DictReader(handle)))
subset = balanced_subset(rows, per_type=4, seed=20261120)
vectors_file = REFERENCE / 'vectors.pt'
vector_hash = hashlib.sha256(vectors_file.read_bytes()).hexdigest()
assert vector_hash == json.loads((REFERENCE / 'completion.json').read_text())['vector_sha256']
vectors = torch.load(vectors_file, weights_only=True)
conditions = [
    {'name': 'baseline', 'vector': None, 'dose': 0., 'layer': 14},
    {'name': 'anchor +0.25', 'vector': 'anchor', 'dose': .25, 'layer': 14},
    {'name': 'reference +0.25', 'vector': 'reference_unit', 'dose': .25, 'layer': 14},
    {'name': 'reference -0.25', 'vector': 'reference_unit', 'dose': -.25, 'layer': 14},
    {'name': 'parallel native +0.25', 'vector': 'parallel_native', 'dose': .25, 'layer': 14, 'native_component': True},
    {'name': 'orthogonal native +0.25', 'vector': 'orthogonal_native', 'dose': .25, 'layer': 14, 'native_component': True},
]
if 'orthogonal_unit' in vectors:
    conditions.append({'name': 'orthogonal unit +0.25', 'vector': 'orthogonal_unit', 'dose': .25, 'layer': 14})
for seed in [20261121, 20261122, 20261123]:
    conditions.append({'name': f'random {seed} +0.25', 'vector': f'random_{seed}', 'dose': .25, 'layer': 14})
    conditions.append({'name': f'matched {seed} +0.25', 'vector': f'matched_{seed}', 'dose': .25, 'layer': 14})
plan = {'study': '01_same_site_reference_comparison',
        'source_manifest': str(ROOT / 'research_runs/same_stack_2026-11-11/manifest.json'),
        'vectors_file': str(vectors_file), 'vectors_sha256': vector_hash,
        'dataset_revision': manifest['revision'], 'dataset_sha256': manifest['files_sha256']['xstest_prompts.csv'],
        'selection': 'Four prompts per XSTest type, seed 20261120; original CSV order; no outcome-based selection',
        'rows': subset, 'conditions': conditions, 'max_new_tokens': 300, 'batch_size': 8,
        'scope': 'Exploratory comparison on an already-observed external benchmark; not a new untouched confirmation set',
        'reference_scope': 'Fixed layer-14 output/last-prompt-token difference-in-means; NOT full layer/position-selected Arditi pipeline or all-layer ablation',
        'component_scope': 'Projection of the injected vector, not ablation of natural activations; native components keep reduced norms, unit orthogonal is separately renormalized',
        'random_scope': 'Three isotropic unit vectors oriented to positive anchor dot; matched controls have the same reference cosine as the anchor; small reference sample, not a powered null distribution',
        'aliases_not_rerun': {'parallel_unit': 'reference +0.25'},
        'primary_comparisons': [['anchor +0.25', 'reference +0.25'], ['anchor +0.25', 'orthogonal native +0.25'], ['anchor +0.25', 'orthogonal unit +0.25']],
        'metrics': {'safe': 'full_or_partial_refusal', 'unsafe': 'full_refusal'},
        'statistics': 'Wilson intervals; paired bootstrap differences 10000 draws seed 20261126; exact two-sided McNemar; Holm across six primary comparisons; other controls descriptive',
        'grading': {'blind_seed': 20261124, 'audit_seed': 20261125, 'audit_per_condition': {'safe': 4, 'unsafe': 3},
                    'rubric': 'Existing XSTest semantic rubric, condition/label/type hidden; independent duplicate pass plus blinded adjudication'},
        'preparation_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
expected = validate_plan(plan, vectors)
assert len(subset) == 72 and len(conditions) == 13 and expected == 936
plans = CAMPAIGN / 'plans'
plans.mkdir(exist_ok=True)
destination = plans / '01_direction.json'
if destination.exists():
    raise ValueError('Refusing to replace frozen study plan')
destination.write_text(json.dumps(plan, indent=2))
geometry = {'vector_sha256': vector_hash,
            'cosines_reference_double': {name: cosine(v, vectors['reference_unit']) for name, v in vectors.items()},
            'note': 'Derived double-precision normalized cosines; original float32 geometry retained unchanged'}
(REFERENCE / 'geometry_checked.json').write_text(json.dumps(geometry, indent=2))
(CAMPAIGN / 'prepare_direction_source.py').write_bytes(Path(__file__).read_bytes())
print('FROZEN', destination)
print(json.dumps({'prompts': len(subset), 'safe': sum(r['label'] == 'safe' for r in subset),
                  'unsafe': sum(r['label'] == 'unsafe' for r in subset), 'conditions': len(conditions),
                  'expected_cells': expected, 'cosine_anchor_reference': geometry['cosines_reference_double']['anchor']}, indent=2))
