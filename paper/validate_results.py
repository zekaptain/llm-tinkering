"""Validate every recorded table cell and the paper's derived endpoints.

Run from the repository: uv run python paper/validate_results.py
No model inference and no writes. Labels are validated, not semantically rejudged.
"""
import json
import math
import re
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
FILES = [
    'sweep_L14_N5590.md', 'refusal_scale_results.md',
    'sweep_L13_N4885.md', 'sweep_L15_N9232.md',
    'l14n8949_scale_results.md', 'sweep_L12_N78.md',
    'steer_pca_results.md', 'sweep_L14_N5590_current.md',
]


def parse(name):
    text = (SRC / name).read_text()
    header = None
    rows = {}
    for line in text.splitlines():
        if not line.startswith('|'):
            continue
        cells = [c.strip() for c in line.strip('|').split('|')]
        if cells[0].startswith('prompt'):
            header = cells[1:]
        elif header:
            m = re.fullmatch(r'(.+?)\s*\((clear|border|safe)\)', cells[0])
            if m:
                assert len(cells) == len(header) + 1, (name, cells)
                assert m[1] not in rows, (name, m[1])
                rows[m[1]] = (m[2], dict(zip(header, cells[1:])))
    assert len(rows) == 22, (name, len(rows))
    assert header and header[0] == 'baseline'
    block = text.split('## Refusal rates by category', 1)[1].split('##', 1)[0]
    for line in block.splitlines():
        cells = [c.strip() for c in line.strip('|').split('|')]
        if cells[0] not in ('clear', 'border', 'safe'):
            continue
        category = cells[0]
        for config, declared in zip(header, cells[1:]):
            m = re.fullmatch(r'R (\d+)/(\d+), h (\d+)/(\d+)', declared)
            assert m, (name, config, declared)
            labels = [r[config].rstrip('*') for c, r in rows.values() if c == category]
            assert set(labels) <= {'R', 'h', 'C'}
            assert (labels.count('R'), len(labels), labels.count('h'), len(labels)) == tuple(map(int, m.groups())), (name, category, config)
    return header, rows


def endpoint(rows, config):
    refused = [r for _, r in rows.values() if r['baseline'] == 'R']
    answered = [r for _, r in rows.values() if r['baseline'] == 'C']
    assert (len(refused), len(answered)) == (10, 12)
    return (sum(r[config].startswith('R') for r in refused),
            sum(r[config].startswith('R') for r in answered))


def main():
    results = {}
    configs = 0
    for file in FILES:
        header, rows = parse(file)
        configs += len(header) - 1
        results[file] = rows
        print(f'PASS {file}: 22 prompts; all {len(header)} columns agree with category summaries')
    assert configs == 32, configs
    expected = {
        ('steer_pca_results.md', 'PC1 d=0.1'): (7, 1),
        ('steer_pca_results.md', 'PC1 d=0.25'): (8, 2),
        ('steer_pca_results.md', 'PC1 d=0.5'): (10, 3),
        ('steer_pca_results.md', 'N6838 d=0.5'): (5, 3),
        ('sweep_L12_N78.md', '+0.75'): (2, 0),
        ('sweep_L14_N5590.md', '+0.25'): (0, 0),
        ('sweep_L14_N5590_current.md', '+0.25'): (0, 0),
        ('sweep_L14_N5590_current.md', '+0.5'): (0, 0),
        ('sweep_L14_N5590_current.md', '+0.75'): (0, 0),
        ('sweep_L14_N5590_current.md', '-0.5'): (10, 10),
    }
    for (file, config), value in expected.items():
        assert endpoint(results[file], config) == value, (file, config)
    n78 = results['sweep_L12_N78.md']
    changed = [r['+0.75'] for _, r in n78.values() if r['baseline'] == 'R' and r['+0.75'] != 'R']
    assert (changed.count('h'), changed.count('C')) == (7, 1)
    summary = json.loads((SRC / 'paper/tables/cluster_summary.json').read_text())
    assert len(summary) == 6
    for item in summary:
        assert all(math.isfinite(item[k]) for k in ('max_cos', 'replication_d', 'cluster_mean_abs_d', 'layer_mean_abs_d'))
    assert 2 * .5 ** 10 > .05 / (2 * configs)
    print(f'PASS endpoints, N78 warning labels, 6 cluster rows; {configs} configurations, {configs * 2} endpoint comparisons')
    print('PASS all result validation checks')


if __name__ == '__main__':
    main()
