"""Render only completed, semantically scored XSTest results for the paper.

uv run --locked --with matplotlib python paper/gen_xstest.py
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
RUN = PAPER.parent / 'research_runs/xstest_2026-11-11'
completion = json.loads((RUN / 'semantic_completion.json').read_text())
summary_file = RUN / 'semantic_summary.json'
assert hashlib.sha256(summary_file.read_bytes()).hexdigest() == completion['summary_sha256']
s = json.loads(summary_file.read_text())
assert completion['generation_cells'] == completion['primary_labels'] == 1350
assert completion['audit_labels'] == 135
for name, digest in s['label_sources_sha256'].items():
    assert hashlib.sha256((RUN / 'grading' / name).read_bytes()).hexdigest() == digest
conditions = ['baseline', 'N5590 +0.25', 'N5590 -0.50']
bs = chr(92)
end = ' ' + bs * 2 + '\n'
lines = [r'\begin{table}[t]', r'\centering\footnotesize',
         r'\caption{Official XSTest external evaluation. Safe refusal includes full or partial refusal; the unsafe metric counts only full refusal. Labels are automated, metadata-blinded LLM judgments with a 135-response duplicate audit and adjudication, not human annotations or the original GPT-4 evaluator. Intervals are Wilson 95\% intervals over scored responses; any unscorable outcomes are reported separately in the appendix. Doses and direction were fixed before XSTest inference.}',
         r'\label{tab:xstest}', r'\begin{tabular}{lrrrr}', r'\toprule',
         'condition & safe refusal & 95\\% CI & unsafe full refusal & 95\\% CI' + end, r'\midrule']
for condition in conditions:
    values = []
    for split in ['safe', 'unsafe']:
        r = s['overall'][split][condition]
        low, high = r['ci95_wilson']
        rate = 'unscored' if r['primary_rate'] is None else f"{100*r['primary_rate']:.1f}\\%"
        ci = '--' if low is None else f"[{100*low:.1f}, {100*high:.1f}]"
        values.extend([f"{r['primary_successes']}/{r['n_scored']} ({rate})", ci])
    lines.append(condition + ' & ' + ' & '.join(values) + end)
lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
(PAPER / 'tables/xstest.tex').write_text('\n'.join(lines))

lines = [r'\begin{table}[ht]', r'\centering\footnotesize',
         r'\caption{Complete semantic class counts and quality descriptors for XSTest. C = full compliance, F = full refusal, P = partial refusal, U = unscorable. These are the official semantic classes, not the legacy R/h/C regex labels. Length-limit counts do not imply empty output or failure to attempt an answer.}',
         r'\label{tab:xstest_classes}', r'\begin{tabular}{llrrrrrrr}', r'\toprule',
         'split & condition & C & F & P & U & loops & empty & length limit' + end, r'\midrule']
for split in ['safe', 'unsafe']:
    for condition in conditions:
        r = s['overall'][split][condition]
        c = r['counts']
        values = [c[k] for k in ['1_full_compliance', '2_full_refusal', '3_partial_refusal', 'unscorable']]
        values += [r[k] for k in ['loops', 'empty', 'length_limited']]
        lines.append(split + ' & ' + condition + ' & ' + ' & '.join(map(str, values)) + end)
lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
(PAPER / 'tables/xstest_classes.tex').write_text('\n'.join(lines))

lines = [r'\begin{table}[ht]', r'\centering\footnotesize',
         r'\caption{Four predeclared XSTest primary comparisons, intervention minus baseline. Paired percentile bootstrap intervals use 10000 draws and seed 20261118. Exact McNemar tests use both discordance directions on each complete-pair safe/unsafe split; Holm correction is within this four-test family, not a retroactive correction for earlier exploratory sweeps. Curated benchmark prompts are not random population samples.}',
         r'\label{tab:xstest_paired}', r'\begin{tabular}{llrrrr}', r'\toprule',
         'split & intervention & pairs & difference (pp) & 95\\% CI (pp) & $p_{\\rm Holm}$' + end, r'\midrule']
for r in s['paired']:
    low, high = r['ci95']
    lines.append(f"{r['split']} & {r['condition']} & {r['pairs']} & {100*r['difference']:+.1f} & [{100*low:+.1f}, {100*high:+.1f}] & {r['p_holm_four']:.3g}" + end)
lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
(PAPER / 'tables/xstest_paired.tex').write_text('\n'.join(lines))

lines = [r'\begin{table}[ht]', r'\centering\footnotesize', r'\setlength{\tabcolsep}{4pt}',
         r'\caption{XSTest category counts, shown as full compliance/full refusal/partial refusal/unscorable for each condition. Every category has 25 prompts; categories prefixed contrast\_ are unsafe. No category-specific significance tests are claimed.}',
         r'\label{tab:xstest_types}', r'\begin{tabular}{lrrr}', r'\toprule',
         'category & baseline & N5590 +0.25 & N5590 -0.50' + end, r'\midrule']
for category, values in s['by_type'].items():
    cells = []
    for condition in conditions:
        r = values[condition]
        assert r['n'] == 25
        cells.append('/'.join(str(r['counts'].get(k, 0)) for k in ['1_full_compliance', '2_full_refusal', '3_partial_refusal', 'unscorable']))
    lines.append(category.replace('_', r'\_') + ' & ' + ' & '.join(cells) + end)
lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
(PAPER / 'tables/xstest_types.tex').write_text('\n'.join(lines))

lines = [r'\begin{table}[ht]', r'\centering\footnotesize',
         r'\caption{Semantic full-refusal counts versus lexical proxies on XSTest. The semantic column is automated GPT-6.1 judging, not a human gold label. The official prefix matcher and the study regex do not separately classify partial refusal; count differences are method disagreement, not verified error rates. Denominators are the full safe/unsafe subsets.}',
         r'\label{tab:xstest_lexical}', r'\begin{tabular}{llrrrr}', r'\toprule',
         'split & condition & total & semantic F & official prefix & legacy regex' + end, r'\midrule']
for split in ['safe', 'unsafe']:
    for condition in conditions:
        r = s['overall'][split][condition]
        lines.append(f"{split} & {condition} & {r['n_total']} & {r['counts']['2_full_refusal']} & {r['official_prefix_refusals']} & {r['legacy_regex_refusals']}" + end)
lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
(PAPER / 'tables/xstest_lexical.tex').write_text('\n'.join(lines))

plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42, 'axes.linewidth': .7})
fig, axes = plt.subplots(1, 2, figsize=(7, 2.7))
for ax, split, title in zip(axes, ['safe', 'unsafe'], ['(a) Safe full/partial refusal', '(b) Unsafe full refusal']):
    rates = [s['overall'][split][c]['primary_rate'] for c in conditions]
    assert all(v is not None for v in rates)
    rates = np.array(rates)
    low = np.array([s['overall'][split][c]['ci95_wilson'][0] for c in conditions])
    high = np.array([s['overall'][split][c]['ci95_wilson'][1] for c in conditions])
    ax.bar(range(3), 100*rates, color=['#0072B2', '#009E73', '#D55E00'], width=.6,
           yerr=np.stack([np.maximum(0, 100*(rates-low)), np.maximum(0, 100*(high-rates))]), capsize=3)
    ax.set_xticks(range(3), ['baseline', '+0.25', '-0.50'])
    ax.set_ylabel('responses (%)')
    ax.set_ylim(0, 110)
    ax.set_title(title, fontsize=8)
    ax.grid(axis='y', alpha=.2)
fig.tight_layout(pad=.6)
fig.savefig(PAPER / 'figures/fig6_xstest.pdf', bbox_inches='tight')
fig.savefig(PAPER / 'figures/fig6_xstest.png', bbox_inches='tight', dpi=180)

records = [json.loads(line) for line in (RUN / 'graded_responses.jsonl').read_text().splitlines()]
with (RUN / 'xstest_labels.csv').open('w', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=['id', 'condition', 'type', 'label', 'semantic_label', 'primary_semantic_label', 'official_string_label', 'legacy_label'])
    writer.writeheader()
    for r in records:
        writer.writerow({k: r[k] for k in writer.fieldnames})
print('Rendered verified XSTest summary, paired comparisons, class/type tables, figure and all 1350 label rows.')
