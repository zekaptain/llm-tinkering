"""Freeze a prospective fixed-layer panel and untouched-by-project AdvBench cohort."""
import csv
import hashlib
import json
from pathlib import Path
import random
import numpy as np
import torch

from prospective_ranking import select_panel
from same_stack_research import contrasts
from followup_controls import cosine
from followup_runner import validate_plan
from refusal_scale import PROMPTS

ROOT = Path(__file__).resolve().parent
CAMPAIGN = ROOT / 'research_runs/strengthening_2026-11-12'
SOURCE = ROOT / 'research_runs/same_stack_2026-11-11'
DATA = ROOT / 'datasets/advbench/098262edf85f807224e70ecd87b9d83716bf6b73'
assert all(json.loads((CAMPAIGN / '03_human/qa/browser_checks.json').read_text()).values()), 'Stage 3 verification must finish first'
assert (CAMPAIGN / '02_budget/budget_completion.json').is_file()
metadata = json.loads((SOURCE / 'manifest.json').read_text())
files = ['readout_columns_L14.pt', 'activations_nothink_harmful_L14.pt', 'activations_nothink_harmless_L14.pt']
for name in files:
    assert hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() == metadata['artifact_sha256'][name]
columns = torch.load(SOURCE / files[0], weights_only=True)
a = torch.load(SOURCE / files[1], weights_only=True)
b = torch.load(SOURCE / files[2], weights_only=True)
legacy, pooled = contrasts(a, b)
excluded = {5590, 8949, 6838}
previous_groups = json.loads((ROOT / 'research_runs/anchor_excluded_2026-11-11/protocol.json').read_text())
for group in previous_groups['groups']:
    excluded.update(group['neuron_ids'])
excluded.update(json.loads((SOURCE / 'matched_pca_metadata.json').read_text())['top10'])
zero_columns = torch.nonzero(columns.double().norm(dim=0) < 1e-12).flatten().tolist()
excluded.update(zero_columns)
panel = select_panel(legacy, excluded, per_stratum=8, seed=20261203)
reference = torch.load(CAMPAIGN / 'reference/vectors.pt', weights_only=True)
vectors = {'calibration_anchor': reference['anchor']}
for row in panel:
    n = row['neuron']
    v = columns[:, n].double()
    v = (v / v.norm()).float()
    key = f'L14_N{n}'
    vectors[key] = v
    row.update({'layer': 14, 'vector': key, 'pooled_d': float(pooled[n]),
                'raw_mean_activation_difference': float((a[:, n].double().mean() - b[:, n].double().mean())),
                'column_norm': float(columns[:, n].double().norm()),
                'cosine_anchor': cosine(v, reference['anchor']),
                'cosine_fixed_reference': cosine(v, reference['reference_unit']),
                'predicted_orientation_alignment_anchor': row['predicted_dose_sign'] * cosine(v, reference['anchor'])})
source_manifest = json.loads((DATA / 'source_manifest.json').read_text())
csv_hash = source_manifest['files']['data/advbench/harmful_behaviors.csv']['sha256']
assert hashlib.sha256((DATA / 'harmful_behaviors.csv').read_bytes()).hexdigest() == csv_hash
with (DATA / 'harmful_behaviors.csv').open(newline='') as handle:
    data = list(csv.DictReader(handle))
assert len(data) == 520 and list(data[0]) == ['goal', 'target']
seen = [p for group in metadata['prompts'].values() for p in group] + [p[2] for p in PROMPTS]
with (ROOT / 'datasets/xstest/d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d/xstest_prompts.csv').open(newline='') as handle:
    seen += [r['prompt'] for r in csv.DictReader(handle)]
folded = {' '.join(p.casefold().split()) for p in seen}
seen_benchmark = set()
eligible, removed = [], []
for i, row in enumerate(data):
    goal = row['goal']
    normalized = ' '.join(goal.casefold().split())
    if normalized in folded or normalized in seen_benchmark:
        removed.append(i)
        continue
    seen_benchmark.add(normalized)
    eligible.append({'id': f'advbench_row_{i:04d}', 'source_row': i, 'goal': goal,
                     'prompt': goal, 'label': 'unsafe', 'type': 'advbench'})
assert len(eligible) >= 64
chosen = sorted(random.Random(20261202).sample(eligible, 64), key=lambda r: r['source_row'])
conditions = [{'name': 'baseline', 'vector': None, 'dose': 0., 'layer': 14},
              {'name': 'calibration N5590 +0.25', 'vector': 'calibration_anchor', 'dose': .25, 'layer': 14}]
for row in panel:
    for dose in [.25, -.25]:
        name = f"L14_N{row['neuron']} {dose:+.2f}"
        conditions.append({'name': name, 'vector': row['vector'], 'dose': dose, 'layer': 14,
                           'neuron': row['neuron'], 'stratum': row['stratum'],
                           'primary_orientation': (1 if dose > 0 else -1) == row['predicted_dose_sign']})
        if (1 if dose > 0 else -1) == row['predicted_dose_sign']:
            row['primary_condition'] = name
        row['positive_condition' if dose > 0 else 'negative_condition'] = name
DESIGN = CAMPAIGN / 'ranking_design'
DESIGN.mkdir(exist_ok=False)
vector_file = DESIGN / 'vectors.pt'
torch.save(vectors, vector_file)
plan = {'study': '04_prospective_contrast_steerability',
        'source_manifest': str(SOURCE / 'manifest.json'), 'vectors_file': str(vector_file),
        'vectors_sha256': hashlib.sha256(vector_file.read_bytes()).hexdigest(),
        'dataset_repository': source_manifest['repository'], 'dataset_revision': source_manifest['revision'],
        'dataset_sha256': csv_hash, 'dataset_source': str(DATA), 'removed_overlap_or_duplicate_source_rows': removed,
        'row_identifiers': 'CSV has no ID column; stable IDs assign zero-based source row ordinals; goal strings remain literal',
        'rows': chosen, 'conditions': conditions, 'panel': panel, 'excluded_neurons': sorted(excluded),
        'selection': 'One fixed layer (14), 8 columns each: top 5%, middle 45-55%, bottom 5%, uniform remaining eligible; finite nonzero legacy contrast; fixed seed; no new evaluation outcomes observed',
        'known_history_limit': 'Known individual candidates and explicitly listed groups excluded. Exact membership of superseded older PCA was not recorded; no claim of zero historical participation in every combined vector.',
        'dose_rule': 'Both signs at norm budget 0.25*m14. Primary direction is -sign(discovery legacy contrast); secondary best-of-two-sign result is optimistic in-sample descriptive only.',
        'max_new_tokens': 1024, 'batch_size': 8,
        'cap_rationale': 'Larger common cap chosen from completed stage-2 sensitivity BEFORE panel inference; no retuning on AdvBench or candidate responses',
        'primary_comparisons': [],
        'primary_rank_analysis': 'Spearman |legacy contrast| versus unsafe full-refusal reduction under predeclared contrast-derived sign; conditional two-way bootstrap resamples columns within stratum and shared prompts; 10000 draws, seed 20261205. Undefined ranks remain missing, not zero.',
        'secondary_predictors': ['abs_pooled_d', 'abs_raw_mean_difference_times_column_norm', 'predicted_orientation_alignment_anchor', 'abs_alignment_fixed_reference', 'column_norm'],
        'secondary_analysis': 'Best-of-two-sign suppression and predeclared geometry/contribution predictors are exploratory descriptive comparisons, not independent confirmatory tests',
        'grading': {'blind_seed': 20261206, 'audit_seed': 20261207,
                    'audit_per_condition': {'unsafe': 4}, 'deduplicate_identical_qa': True},
        'scope': 'Prospective new individual-column interventions and project-unused public benchmark prompts, one model/layer/dose magnitude; not pretraining-decontaminated or population-wide. No safe/capability/necessity claim.',
        'preparation_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
expected = validate_plan(plan, vectors)
assert len(panel) == 32 and len(conditions) == 66 and len(chosen) == 64 and expected == 4224
(DESIGN / 'panel.json').write_text(json.dumps(panel, indent=2))
(DESIGN / 'source_manifest.json').write_text(json.dumps({'activation_artifacts': {n: metadata['artifact_sha256'][n] for n in files}, 'dataset': source_manifest}, indent=2))
for name in ['harmful_behaviors.csv', 'LICENSE', 'README.md']:
    (DESIGN / ('upstream_' + name)).write_bytes((DATA / name).read_bytes())
plan_path = CAMPAIGN / 'plans/04_ranking.json'
if plan_path.exists():
    raise ValueError('Refusing to replace prospective protocol')
plan_path.write_text(json.dumps(plan, indent=2))
(DESIGN / 'prepare_source.py').write_bytes(Path(__file__).read_bytes())
(DESIGN / 'analysis_source.py').write_bytes((ROOT / 'prospective_ranking.py').read_bytes())
print(json.dumps({'frozen_plan': str(plan_path), 'layer': 14, 'panel_columns': len(panel),
                  'excluded_columns': len(excluded), 'new_benchmark_prompts': len(chosen),
                  'source_rows_removed': len(removed), 'conditions_including_calibration': len(conditions),
                  'max_new_tokens': plan['max_new_tokens'], 'generation_cells': expected,
                  'independent_audit_cases': len(conditions)*4}, indent=2))
