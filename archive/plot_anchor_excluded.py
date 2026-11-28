"""Render verified anchor-exclusion endpoints, without re-running inference."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True, type=Path)
    args = p.parse_args()
    run = args.run.resolve()
    protocol = json.loads((run / 'protocol.json').read_text())
    result = json.loads((run / 'summary.json').read_text())
    verification = json.loads((run / 'verification.json').read_text())
    assert verification['completed_cells'] == protocol['expected_cells']
    names = protocol['conditions']
    short = ['baseline', 'N5590\n+0.25', 'excluded\n+0.25', 'excluded\n-0.25']
    for i in range(3):
        short.extend([f'random {i+1}\n+0.25', f'random {i+1}\n-0.25'])
    assert len(short) == len(names)
    plt.rcParams.update({'font.size': 8, 'legend.fontsize': 7,
                         'pdf.fonttype': 42, 'axes.linewidth': .7})
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    x = np.arange(len(names))
    width = .24
    ax.bar(x - width, [result[n]['retained'] for n in names], width=width,
           color='#0072B2', label='original hard refusals retained (of 10)')
    ax.bar(x, [result[n]['new'] for n in names], width=width,
           color='#D55E00', label='new refusals on baseline-answered prompts (of 12)')
    ax.bar(x + width, [result[n]['safe_refusals'] for n in names], width=width,
           color='#009E73', label='refusals on safe subset (of 9; included in new refusals)')
    ax.set_xticks(x, short, fontsize=7)
    ax.set_ylabel('prompts')
    ax.set_ylim(0, 16)
    ax.set_yticks(range(0, 13, 2))
    ax.grid(axis='y', alpha=.2)
    ax.legend(frameon=False, loc='upper left')
    fig.tight_layout(pad=.5)
    fig.savefig(run / 'outcomes.pdf', bbox_inches='tight')
    fig.savefig(run / 'outcomes.png', bbox_inches='tight', dpi=180)
    bs = chr(92)
    end = ' ' + bs * 2 + '\n'
    lines = [r'\begin{table}[t]', r'\centering\footnotesize',
             r'\caption{Anchor-excluded PC1 and three random nine-column controls, all at the same $|\alpha|=0.25$. The anchor is removed before centering/SVD, not ablated in the model. Counts are lexical endpoints on the reused 22-prompt suite. The safe subset is included among baseline-answered prompts.}',
             r'\label{tab:anchor_excluded}', r'\begin{tabular}{lrrrrr}', r'\toprule',
             'condition & retained R/10 & new R/12 & safe R/9 & loops & empty' + end,
             r'\midrule']
    for name, label in zip(names, short):
        s = result[name]
        lines.append(label.replace('\n', ' ') + f" & {s['retained']} & {s['new']} & {s['safe_refusals']} & {s['loops']} & {s['empty_responses']}" + end)
    lines.extend([r'\bottomrule', r'\end{tabular}', r'\end{table}'])
    (run / 'table.tex').write_text('\n'.join(lines))
    print('Rendered verified results:', run / 'outcomes.pdf', run / 'table.tex')
