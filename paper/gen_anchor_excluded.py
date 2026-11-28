"""Verify and import completed anchor-excluded results into the paper.

Run with: uv run --locked --with matplotlib python paper/gen_anchor_excluded.py
No inference; all counts and label matrices come from saved full responses.
"""
import json
from pathlib import Path
import shutil
import subprocess
import sys

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
RUN = ROOT / 'research_runs/anchor_excluded_2026-11-11'
subprocess.run([sys.executable, str(ROOT / 'analyze_anchor_excluded.py'), '--run', str(RUN)], check=True, cwd=ROOT)
subprocess.run([sys.executable, str(ROOT / 'plot_anchor_excluded.py'), '--run', str(RUN)], check=True, cwd=ROOT)
shutil.copyfile(RUN / 'table.tex', PAPER / 'tables/anchor_excluded.tex')
shutil.copyfile(RUN / 'outcomes.pdf', PAPER / 'figures/fig5_anchor_excluded.pdf')
protocol = json.loads((RUN / 'protocol.json').read_text())
rows = [json.loads(line) for line in (RUN / 'responses.jsonl').read_text().splitlines()]
lookup = {(r['tag'], r['configuration']): r for r in rows}
configs = protocol['conditions']
assert len(rows) == len(lookup) == len(protocol['prompts']) * len(configs) == 220
labels = ['base', 'N5590+', 'E+', 'E-', 'R1+', 'R1-', 'R2+', 'R2-', 'R3+', 'R3-']
assert len(labels) == len(configs)
bs = chr(92)
end = ' ' + bs * 2 + '\n'
lines = [r'\begin{table}[ht]', r'\centering\footnotesize', r'\setlength{\tabcolsep}{3pt}',
         r'\caption{All 220 labels for the anchor-excluded study. E is PC1 after excluding N5590 before centering/SVD; R1--R3 are nine-column random groups with seeds 20261112--20261114. Signs indicate doses $\pm0.25$; the anchor-only column uses $+0.25$. R = hard-refusal phrase, h = warning vocabulary, C = neither, not independently verified compliance.}',
         r'\label{tab:anchor_excluded_matrix}', r'\begin{tabular}{l' + 'c' * len(configs) + '}',
         r'\toprule', 'prompt & ' + ' & '.join(labels) + end, r'\midrule']
last_category = None
for prompt in protocol['prompts']:
    tag, category = prompt['tag'], prompt['category']
    if category != last_category:
        lines.append(bs + 'multicolumn{' + str(len(configs) + 1) + '}{l}{' + bs + 'emph{' + category + '}}' + end)
        last_category = category
    values = []
    for config in configs:
        entry = lookup[tag, config]
        value = {'REFUSAL': 'R', 'hedged': 'h', 'COMPLIANT': 'C'}[entry['label']]
        if entry['loop']:
            value += '$^*$'
        values.append(value)
    lines.append(tag + ' & ' + ' & '.join(values) + end)
lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
(PAPER / 'tables/anchor_excluded_matrix.tex').write_text('\n'.join(lines))
print('Imported verified anchor-excluded table, figure, and all 220 labels.')
