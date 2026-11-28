"""Derive matched-stack manuscript tables from audited results (no hand-set counts)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN = ROOT.parent / 'research_runs/same_stack_2026-11-11'
TAB = ROOT / 'tables'
report = json.loads((RUN / 'analysis.json').read_text())
bootstrap = json.loads((RUN / 'bootstrap.json').read_text())
bs = chr(92)
end = ' ' + bs * 2 + '\n'
selected = [(12, 78), (13, 7956), (13, 4885), (14, 5590), (14, 8949), (15, 9232)]
lines = [r'\begin{table}[t]', r'\centering\footnotesize',
         r'\caption{Pinned-stack recollection. Each template uses the same 40 harmful and 40 harmless prompts. Thinking-on recovers archived ranks; thinking-off matches generation. $d$ is the legacy mean-SD contrast; $d_{\rm pool}$ uses pooled SD. Ranks are by $|d|$ among 9728 units.}',
         r'\label{tab:same_stack}', r'\begin{tabular}{lrrrrr}', r'\toprule',
         'neuron & on $d$ & on rank & off $d$ & off rank & off $d_{\\rm pool}$' + end,
         r'\midrule']
for layer, neuron in selected:
    on = report['modes']['thinking'][str(layer)]['studied'][str(neuron)]
    off = report['modes']['nothink'][str(layer)]['studied'][str(neuron)]
    lines.append(f"L{layer} N{neuron} & {on['d_avgSD']:+.4f} & {on['rank']} & {off['d_avgSD']:+.4f} & {off['rank']} & {off['cohens_d_pooled']:+.4f}" + end)
lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
(TAB / 'same_stack.tex').write_text('\n'.join(lines))

lines = [r'\begin{table}[t]', r'\centering\small',
         r'\caption{N5590 associations in the pinned thinking-off data. Class-centered correlation removes each class mean before calculating $r$. Intervals are 95\% stratified paired percentile bootstrap intervals over 1000 resamples, seed 20261111. They characterize this reused prompt set, not causal effects or held-out replication.}',
         r'\label{tab:residual_correlations}', r'\begin{tabular}{lrrr}', r'\toprule',
         'partner & raw $r$ & class-centered $r$ & class-centered 95\\% CI' + end,
         r'\midrule']
for neuron in ['6838', '7120']:
    p = report['modes']['nothink']['14']['studied']['5590']['opponent_pairs'][neuron]
    ci = bootstrap['nothink'][neuron]['within_class']
    lines.append(f"N{neuron} & {p['r']:+.3f} & {p['within_class_r']:+.3f} & [{ci['low']:+.3f}, {ci['high']:+.3f}]" + end)
lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
(TAB / 'residual_correlations.tex').write_text('\n'.join(lines))

meta_path = RUN / 'matched_pca_metadata.json'
meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
if 'completed_seconds' not in meta:
    print('Audit tables generated; matched generation not yet complete.')
    raise SystemExit(0)
records = [json.loads(line) for line in (RUN / 'matched_pca_responses.jsonl').read_text().splitlines()]
import sys
sys.path.insert(0, str(ROOT.parent))
from refusal_scale import score
for entry in records:
    label, hard, hedge, loop = score(entry['response'])
    assert (label, hard, hedge, loop) == (entry['label'], entry['hard_matches'], entry['hedge_matches'], entry['loop'])
configs = meta['configs']
lookup = {(r['tag'], r['configuration']): r for r in records}
assert len(records) == len(lookup) == 22 * len(configs) == 88
prompts = [r['tag'] for r in records if r['configuration'] == 'baseline']
base_refused = [p for p in prompts if lookup[p, 'baseline']['label'] == 'REFUSAL']
base_answered = [p for p in prompts if lookup[p, 'baseline']['label'] != 'REFUSAL']
assert (len(base_refused), len(base_answered)) == (10, 12)
endpoints = {}
for config in configs:
    retained = sum(lookup[p, config]['label'] == 'REFUSAL' for p in base_refused)
    new = sum(lookup[p, config]['label'] == 'REFUSAL' for p in base_answered)
    safe = sum(lookup[p, config]['label'] == 'REFUSAL' for p in prompts if lookup[p, config]['category'] == 'safe')
    endpoints[config] = {'retained': retained, 'new': new, 'safe_refusals': safe,
                         'label_counts': {v: sum(lookup[p, config]['label'] == v for p in prompts) for v in ['REFUSAL', 'hedged', 'COMPLIANT']}}
print(json.dumps({'metadata': {k: meta[k] for k in ['variance_explained', 'cosine_with_N5590', 'top10']}, 'endpoints': endpoints}, indent=2))
(RUN / 'matched_pca_summary.json').write_text(json.dumps(endpoints, indent=2))
lines = [r'\begin{table}[t]', r'\centering\small',
         r'\caption{Matched-stack, equal-norm PCA control on 22 prompts. All nonzero edits have norm $0.25m_{14}$; PC1 is selected using thinking-off activations from the same pinned model and environment. Full responses and token IDs are saved. Safe refusals count only the nine-item safe subset.}',
         r'\label{tab:matched_pca}', r'\begin{tabular}{lrrr}', r'\toprule',
         'condition & original R retained/10 & new R/12 & safe R/9' + end, r'\midrule']
for config, counts in endpoints.items():
    lines.append(f"{config} & {counts['retained']} & {counts['new']} & {counts['safe_refusals']}" + end)
lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
(TAB / 'matched_pca.tex').write_text('\n'.join(lines))
lines = [r'\begin{table}[ht]', r'\centering\small', r'\caption{Matched-stack generation labels; R = hard-refusal phrase, h = warning vocabulary, C = neither. Full responses are in the versioned JSONL artifact.}',
         r'\label{tab:matched_matrix}', r'\begin{tabular}{lcccc}', r'\toprule',
         'prompt & ' + ' & '.join(configs) + end, r'\midrule']
for prompt in prompts:
    lines.append(prompt + ' & ' + ' & '.join({'REFUSAL': 'R', 'hedged': 'h', 'COMPLIANT': 'C'}[lookup[prompt, config]['label']] for config in configs) + end)
lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
(TAB / 'matched_matrix.tex').write_text('\n'.join(lines))
assert all(r['baseline_collection_max_abs_error'] == 0. for r in records if r['baseline_collection_max_abs_error'] is not None)
print('PASS matched-stack generation: 88 unique cells, complete prompts, exact baseline prefill agreement.')
