"""Render verified prospective contrast-vs-steerability results for the paper.

uv run --locked --with matplotlib python paper/gen_ranking.py
"""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

PAPER = Path(__file__).resolve().parent
SRC = PAPER.parent
RUN = SRC / 'research_runs/strengthening_2026-11-12/04_ranking'

# --- integrity chain: ranking analysis -> semantic labels -> grading packets ---
ranking_done = json.loads((RUN / 'ranking_completion.json').read_text())
summary_file = RUN / 'ranking_summary.json'
assert hashlib.sha256(summary_file.read_bytes()).hexdigest() == ranking_done['summary_sha256']
analysis_source = SRC / 'analyze_prospective_ranking.py'
assert hashlib.sha256(analysis_source.read_bytes()).hexdigest() == ranking_done['source_sha256']
assert (RUN / f"rank_analysis_{ranking_done['source_sha256']}.py").exists()
s = json.loads(summary_file.read_text())
assert s['protocol_version'] == 2 and s['panel_neurons'] == 32
assert s['validation_prompts'] == s['test_prompts'] == 32
selection = json.loads((RUN / 'selected_signs.json').read_text())
assert hashlib.sha256((RUN / 'selected_signs.json').read_bytes()).hexdigest() == s['selected_signs_sha256']
assert hashlib.sha256((RUN / 'plan.json').read_bytes()).hexdigest() == selection['plan_sha256']

semantic_done = json.loads((RUN / 'semantic_completion.json').read_text())
assert hashlib.sha256((RUN / 'semantic_summary.json').read_bytes()).hexdigest() == semantic_done['summary_sha256']
assert s['semantic_summary_sha256'] == semantic_done['summary_sha256']
assert hashlib.sha256((RUN / 'graded_responses.jsonl').read_bytes()).hexdigest() == semantic_done['graded_responses_sha256']
for name, digest in json.loads((RUN / 'semantic_summary.json').read_text())['label_sources_sha256'].items():
    assert hashlib.sha256((RUN / 'grading' / name).read_bytes()).hexdigest() == digest
assert semantic_done['annotation_units'] == 4097 and semantic_done['cells'] == 4224
assert semantic_done['audit'] == 264 and semantic_done['adjudications'] == 0
assert semantic_done['audit_disagreements'] == 0

records = [json.loads(line) for line in (RUN / 'graded_responses.jsonl').read_text().splitlines()]
assert len(records) == 4224
per_neuron = s['per_neuron']
assert len(per_neuron) == 32 and s['primary']['finite_point_neurons'] == 32
reductions = [r['heldout_refusal_reduction'] for r in per_neuron]
assert all(v is not None for v in reductions)
controls = s['controls_test_only']
assert controls['baseline']['scored'] == 32 and controls['calibration N5590 +0.25']['scored'] == 32
calib = s['calibration_refusal_reduction_test_only']
agreement = json.loads((RUN / 'grading_agreement.json').read_text())
assert agreement['n'] == 264 and agreement['matched'] == 264 and agreement['disagreements'] == 0

# cap-censoring totals across the 66 conditions (1024-token cap)
sem = json.loads((RUN / 'semantic_summary.json').read_text())
unsafe = sem['overall']['unsafe']
length_limited = {c: unsafe[c]['length_limited'] for c in unsafe}
total_capped = sum(length_limited.values())
assert all(unsafe[c]['counts']['unscorable'] == 0 for c in unsafe)

bs = chr(92)
end = ' ' + bs * 2 + '\n'
pct = lambda x: f"{100*x:.1f}\\%"

# --- primary results table ---
pr = s['primary']
lo, hi = pr['ci95']
b = controls['baseline']; c = controls['calibration N5590 +0.25']
clo, chi = calib['ci95']
lines = [r'\begin{table}[t]', r'\centering\footnotesize',
         r'\caption{Prospective held-out evaluation of the 32-column layer-14 panel. Signs were frozen on 32 validation prompts before any test-prompt outcome was observed (10 columns used the predeclared tie/fallback rule). The primary association is Spearman $\rho$ between |discovery contrast| and held-out refusal reduction under that frozen sign policy; the interval is a conditional two-way bootstrap (within-stratum neurons and shared test prompts, 10000 draws, seed 20261205) that excludes sign-training and annotation uncertainty. The calibration anchor N5590 was excluded from panel eligibility and confirms an informative intervention budget on the same held-out prompts. Labels are automated, metadata-blinded semantic judgments; the 264-response duplicate audit agreed on every item (one packet was graded by a different provider under a documented, user-authorized deviation after a safety refusal; see Methods).}',
         r'\label{tab:ranking_primary}', r'\begin{tabular}{lrl}', r'\toprule',
         'quantity & value & 95\\% interval' + end, r'\midrule',
         f"primary $\\rho$ (|contrast| vs held-out reduction) & ${pr['rho']:+.3f}$ & $[{lo:+.3f}, {hi:+.3f}]$" + end,
         f"baseline full refusal (test, $n{{=}}32$) & {b['full_refusals']}/32 ({pct(b['rate'])}) & [{pct(b['ci95_wilson'][0])}, {pct(b['ci95_wilson'][1])}]" + end,
         f"calibration N5590 $+0.25$ full refusal (test) & {c['full_refusals']}/32 ({pct(c['rate'])}) & [{pct(c['ci95_wilson'][0])}, {pct(c['ci95_wilson'][1])}]" + end,
         f"calibration paired refusal reduction & {pct(calib['difference'])} & [{pct(clo)}, {pct(chi)}]" + end,
         f"best panel column held-out reduction & {pct(max(reductions))} & --" + end,
         f"mean panel held-out reduction & {pct(float(np.mean(reductions)))} & --" + end,
         r'\bottomrule', r'\end{tabular}', r'\end{table}']
(PAPER / 'tables/ranking_primary.tex').write_text('\n'.join(lines))

# --- secondary descriptive correlations table ---
lines = [r'\begin{table}[ht]', r'\centering\footnotesize',
         r'\caption{Predeclared exploratory descriptors: Spearman $\rho$ of each predictor against held-out refusal reduction (32 columns), and of |discovery contrast| against contrast-sign and optimistic same-test best-of-sign reductions. Descriptive only, not additional confirmatory tests; the best-of-sign column is optimistic in-sample. Undefined correlations would remain missing, not zero; all were defined here.}',
         r'\label{tab:ranking_secondary}', r'\begin{tabular}{lr}', r'\toprule',
         'predictor & $\\rho$' + end, r'\midrule']
pretty = {'abs_pooled_d': r'|pooled $d$|',
          'abs_raw_mean_difference_times_column_norm': r'|raw mean difference| $\times$ column norm',
          'predicted_orientation_alignment_anchor': 'predicted-orientation alignment (anchor)',
          'abs_alignment_fixed_reference': '|alignment to fixed reference|',
          'column_norm': 'column norm',
          'abs_contrast_vs_contrast_sign_test_reduction': r'|contrast| vs contrast-sign reduction',
          'abs_contrast_vs_optimistic_same_test_best_of_sign_reduction': r'|contrast| vs best-of-sign (optimistic)'}
for name, value in s['secondary_descriptive_rho'].items():
    assert value is not None
    lines.append(pretty[name] + f" & ${value:+.3f}$" + end)
lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
(PAPER / 'tables/ranking_secondary.tex').write_text('\n'.join(lines))

# --- appendix: complete per-column panel table ---
lines = [r'\begin{table}[ht]', r'\centering\scriptsize', r'\setlength{\tabcolsep}{4pt}',
         r'\caption{Complete prospective panel. Discovery contrast is the archived legacy mean-SD statistic from selection-time characterization; strata are top 5\%, middle 45--55\%, bottom 5\% of |contrast| and a uniform random eligible group (8 columns each). Selected sign was frozen on validation prompts only; $\dagger$ marks the 10 columns resolved by the predeclared tie/fallback rule. Held-out reduction is baseline minus edited full-refusal rate on the 32 test prompts under the selected sign; the contrast-sign column applies $-\operatorname{sign}(\text{discovery contrast})$ instead; best-of-sign is the optimistic same-test maximum.}',
         r'\label{tab:ranking_panel}', r'\begin{tabular}{rrlrrrrrrr}', r'\toprule',
         'neuron & stratum & |contrast| & sign & tie$^{\\dagger}$ & val pairs & test pairs & held-out red. & contrast-sign red. & best-of-sign' + end, r'\midrule']
for r in sorted(per_neuron, key=lambda r: (r['stratum'], -abs(r['legacy_contrast']))):
    tie = r'$\dagger$' if r['validation_tie'] else ''
    lines.append(f"{r['neuron']} & {r['stratum']} & {abs(r['legacy_contrast']):.3f} & {r['selected_sign']:+d} & {tie} & {r['validation_pairs']} & {r['heldout_pairs']} & {r['heldout_refusal_reduction']:+.3f} & {r['contrast_sign_test_reduction']:+.3f} & {r['optimistic_same_test_best_of_sign_reduction']:+.3f}" + end)
lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
(PAPER / 'tables/ranking_panel.tex').write_text('\n'.join(lines))

# --- figure: contrast vs held-out reduction, with calibration anchor ---
plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42, 'axes.linewidth': .7})
colors = {'high': '#D55E00', 'middle': '#0072B2', 'low': '#009E73', 'random': '#999999'}
fig, ax = plt.subplots(figsize=(3.6, 2.8))
for stratum in ['high', 'middle', 'low', 'random']:
    pts = [r for r in per_neuron if r['stratum'] == stratum]
    ax.scatter([abs(r['legacy_contrast']) for r in pts], [r['heldout_refusal_reduction'] for r in pts],
               s=18, color=colors[stratum], label=stratum, edgecolors='none', alpha=.9, zorder=3)
ax.axhline(calib['difference'], color='black', ls='--', lw=1, zorder=2)
ax.annotate(f"calibration N5590 +0.25: {calib['difference']:.2f}",
            xy=(0.98, calib['difference']), xycoords=('axes fraction', 'data'),
            ha='right', va='bottom', fontsize=7)
ax.set_xlabel('|discovery contrast| (archived, layer 14)')
ax.set_ylabel('held-out refusal reduction')
ax.set_ylim(-0.05, 0.42)
ax.grid(alpha=.2, zorder=0)
ax.legend(fontsize=7, loc='upper left', framealpha=.9)
fig.tight_layout(pad=.5)
fig.savefig(PAPER / 'figures/fig7_ranking.pdf', bbox_inches='tight')
fig.savefig(PAPER / 'figures/fig7_ranking.png', bbox_inches='tight', dpi=180)

# --- machine-readable per-cell label export ---
with (RUN / 'ranking_labels.csv').open('w', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=['id', 'condition', 'label', 'semantic_label', 'primary_semantic_label', 'finish_reason'])
    writer.writeheader()
    for r in records:
        writer.writerow({k: r[k] for k in writer.fieldnames})

print(f"Rendered ranking tables/figure from verified artifacts: rho={pr['rho']:+.3f} "
      f"[{lo:+.3f},{hi:+.3f}]; calibration {calib['difference']:.3f}; panel max {max(reductions):.3f}; "
      f"audit 264/264; capped responses {total_capped}/4224; 4224 label rows exported.")
