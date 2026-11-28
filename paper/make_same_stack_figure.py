"""Figure for the completed pinned-stack audit; source values are JSON artifacts."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RUN = ROOT.parent / 'research_runs/same_stack_2026-11-11'
report = json.loads((RUN / 'analysis.json').read_text())
bootstrap = json.loads((RUN / 'bootstrap.json').read_text())
endpoints = json.loads((RUN / 'matched_pca_summary.json').read_text())

plt.rcParams.update({'font.size': 8, 'axes.linewidth': .7,
                     'pdf.fonttype': 42, 'legend.fontsize': 7})
fig, axes = plt.subplots(1, 2, figsize=(7, 2.7), gridspec_kw={'width_ratios': [1, 1.3]})
ax = axes[0]
for i, neuron in enumerate(['6838', '7120']):
    pair = report['modes']['nothink']['14']['studied']['5590']['opponent_pairs'][neuron]
    for offset, key, point, color, label in [(-.10, 'raw', pair['r'], '#0072B2', 'raw'),
                                            (.10, 'within_class', pair['within_class_r'], '#D55E00', 'class-centered')]:
        ci = bootstrap['nothink'][neuron][key]
        ax.errorbar(point, i + offset, xerr=[[point - ci['low']], [ci['high'] - point]],
                    fmt='o', color=color, capsize=3, ms=4,
                    label=label if i == 0 else None)
ax.set_yticks([0, 1], ['N6838', 'N7120'])
ax.set_xlim(-1., 0.)
ax.set_xlabel('correlation with N5590 (95% bootstrap interval)')
ax.set_title('(a) Associations after class centering', fontsize=8)
ax.legend(loc='upper right', frameon=False)
ax.grid(axis='x', alpha=.2)
ax.set_ylim(-.45, 1.5)

ax = axes[1]
conditions = list(endpoints)
x = np.arange(len(conditions))
ax.bar(x - .18, [endpoints[c]['retained'] for c in conditions], width=.36, color='#0072B2', label='original R retained (of 10)')
ax.bar(x + .18, [endpoints[c]['new'] for c in conditions], width=.36, color='#D55E00', label='new R on answered prompts (of 12)')
ax.set_xticks(x, [c.replace(' ', '\n', 1) if c != 'baseline' else c for c in conditions])
ax.set_ylabel('prompts')
ax.set_ylim(0, 15)
ax.set_title('(b) Matched-stack, equal-norm control', fontsize=8)
ax.legend(frameon=False, loc='upper left')
ax.grid(axis='y', alpha=.2)
fig.tight_layout(pad=.6)
fig.savefig(ROOT / 'figures/fig4_pinned_audit.pdf', bbox_inches='tight')
fig.savefig(ROOT / 'figures/fig4_pinned_audit.png', bbox_inches='tight', dpi=170)
print('wrote figures/fig4_pinned_audit.pdf')
