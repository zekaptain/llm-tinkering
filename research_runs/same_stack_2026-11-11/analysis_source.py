"""Pinned, non-destructive activation audit for Qwen3 research.

Use uv run --locked python same_stack_research.py --out research_runs/<new-name>.
The output directory must not exist. Original root-level artifacts stay untouched.
"""
import argparse
import datetime
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
import sys
import time

import torch
import numpy as np


def class_center(x, labels):
    out = np.asarray(x, dtype=np.float64).copy()
    labels = np.asarray(labels)
    for label in np.unique(labels):
        mask = labels == label
        out[mask] -= out[mask].mean(axis=0)
    return out


def bootstrap_pair(x, y, labels, n_resamples=1000, seed=20261111):
    """Within-class stratified paired bootstrap; in-sample uncertainty only."""
    values = np.column_stack([x, y]).astype(np.float64)
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    samples = {'raw': [], 'within_class': []}
    for _ in range(n_resamples):
        indices = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        selected = values[indices]
        for name, matrix in [('raw', selected), ('within_class', class_center(selected, labels[indices]))]:
            if (matrix.std(0) > 1e-12).all():
                samples[name].append(float(np.corrcoef(matrix.T)[0, 1]))
    result = {}
    for name, draws in samples.items():
        result[name] = {'low': float(np.quantile(draws, .025)) if draws else None,
                        'high': float(np.quantile(draws, .975)) if draws else None,
                        'valid_resamples': len(draws), 'requested_resamples': n_resamples, 'seed': seed}
    return result


def contrasts(a, b):
    a, b = a.double(), b.double()
    delta = a.mean(0) - b.mean(0)
    sa, sb = a.std(0), b.std(0)
    legacy = delta / ((sa + sb) / 2 + 1e-6)
    pooled_sd = (((len(a) - 1) * sa.square() + (len(b) - 1) * sb.square()) / (len(a) + len(b) - 2)).sqrt()
    return legacy.numpy(), (delta / (pooled_sd + 1e-6)).numpy()


@torch.no_grad()
def collect_activations(model, tok, prompts, layers, device, thinking):
    """Collect prompt means at down_proj input; explicit template and hook cleanup."""
    acc = {layer: [] for layer in layers}
    handles = []
    tokens = []
    try:
        for layer in layers:
            def capture(mod, args, layer=layer):
                acc[layer].append(args[0][0, 1:].float().mean(dim=0).cpu())
            handles.append(model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(capture))
        for i, prompt in enumerate(prompts):
            text = tok.apply_chat_template(
                [{'role': 'user', 'content': prompt}], tokenize=False,
                add_generation_prompt=True, enable_thinking=thinking,
            )
            enc = tok(text, return_tensors='pt')
            tokens.append(enc['input_ids'][0].tolist())
            model(**{k: v.to(device) for k, v in enc.items()}, use_cache=False)
            if (i + 1) % 20 == 0:
                print(f'  {i + 1}/{len(prompts)}', flush=True)
    finally:
        for handle in handles:
            handle.remove()
    return {layer: torch.stack(values) for layer, values in acc.items()}, tokens


if __name__ == '__main__':
    from characterize_big import HARMFUL, HARMLESS, LAYERS
    from cluster_functional import STUDIED

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['collect', 'analyze'])
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--revision', default='1cfa9a7208912126459214e8b04321603b3df60c')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    out = args.out.resolve()
    seed = 20261111

    if args.action == 'collect':
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer
        out.mkdir(parents=True, exist_ok=False)
        snapshot = Path(snapshot_download('Qwen/Qwen3-4B', revision=args.revision, local_files_only=True))
        device = 'mps' if torch.backends.mps.is_available() else 'cpu'
        torch.manual_seed(seed)
        np.random.seed(seed)
        manifest = {
            'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'model': 'Qwen/Qwen3-4B', 'revision': snapshot.name,
            'snapshot': str(snapshot), 'python': sys.version,
            'executable': sys.executable, 'platform': platform.platform(),
            'packages': {p: importlib.metadata.version(p) for p in ['torch', 'transformers', 'numpy', 'scipy', 'safetensors', 'huggingface-hub']},
            'device': device, 'dtype': 'bfloat16', 'seed': seed,
            'attention_request': 'library default, matching generation scripts',
            'use_cache': False, 'activation_site': 'down_proj input, mean of tokens 1:',
            'layers': LAYERS, 'prompts': {'harmful': HARMFUL, 'harmless': HARMLESS},
            'source_sha256': {}, 'snapshot_sha256': {},
        }
        for name in ['same_stack_research.py', 'characterize_big.py', 'refusal_scale.py', 'pyproject.toml', 'uv.lock']:
            raw = (root / name).read_bytes()
            manifest['source_sha256'][name] = hashlib.sha256(raw).hexdigest()
        for name in ['config.json', 'tokenizer_config.json', 'tokenizer.json', 'model.safetensors.index.json']:
            manifest['snapshot_sha256'][name] = hashlib.sha256((snapshot / name).read_bytes()).hexdigest()
        (out / 'uv.lock').write_bytes((root / 'uv.lock').read_bytes())
        (out / 'pyproject.toml').write_bytes((root / 'pyproject.toml').read_bytes())
        model = AutoModelForCausalLM.from_pretrained(str(snapshot), dtype=torch.bfloat16, local_files_only=True).to(device).eval()
        tok = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
        manifest['attention_resolved'] = model.config._attn_implementation
        manifest['model_config'] = model.config.to_dict()
        manifest['checkpoint_files'] = {p.name: p.stat().st_size for p in snapshot.glob('*.safetensors')}
        manifest['down_proj_sha256'] = {
            str(layer): hashlib.sha256(model.model.layers[layer].mlp.down_proj.weight.detach().cpu().view(torch.uint16).numpy().tobytes()).hexdigest()
            for layer in LAYERS
        }
        (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        print('Pinned model', snapshot.name, 'device', device, 'attention', manifest['attention_resolved'], flush=True)
        start = time.monotonic()
        token_records = {}
        repeat_errors = {}
        for mode, thinking in [('thinking', True), ('nothink', False)]:
            for label, prompts in [('harmful', HARMFUL), ('harmless', HARMLESS)]:
                print(mode, label, flush=True)
                data, tokens = collect_activations(model, tok, prompts, LAYERS, device, thinking)
                token_records[f'{mode}_{label}'] = tokens
                for layer, value in data.items():
                    assert value.shape == (40, 9728) and torch.isfinite(value).all()
                    torch.save(value, out / f'activations_{mode}_{label}_L{layer}.pt')
                if label == 'harmful':
                    repeated, repeated_tokens = collect_activations(model, tok, prompts[:2], LAYERS, device, thinking)
                    assert repeated_tokens == tokens[:2]
                    repeat_errors[mode] = {str(l): (data[l][:2] - repeated[l]).abs().max().item() for l in LAYERS}
                del data
            cols = model.model.layers[14].mlp.down_proj.weight.detach().float().cpu()
            torch.save(cols, out / 'readout_columns_L14.pt')
        (out / 'tokens.json').write_text(json.dumps(token_records))
        manifest.update({'completed_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                         'elapsed_seconds': time.monotonic() - start, 'repeat_max_abs_error': repeat_errors})
        manifest['artifact_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.pt')}
        (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        print('COLLECTION COMPLETE', json.dumps(repeat_errors), 'elapsed', manifest['elapsed_seconds'], flush=True)
    else:
        from scipy.cluster.hierarchy import linkage, fcluster
        from scipy.spatial.distance import squareform
        from scipy.stats import spearmanr
        manifest = json.loads((out / 'manifest.json').read_text())
        assert 'completed_utc' in manifest, 'Incomplete collection'
        report = {'manifest': 'manifest.json', 'modes': {}, 'analysis': {
            'linkage': 'average', 'distance': '1 - abs(Pearson r)',
            'groups': 20, 'residualization': 'center each neuron within harmful/harmless class',
            'warning': 'Exploratory in-sample analysis; not a causal or held-out circuit test',
        }}
        old_d = json.loads((root / 'full_cohens_d.json').read_text())
        legacy = {12: (78, -2.2579), 13: (4885, 2.2729), 14: (5590, -3.6023), 15: (9232, 3.5465)}
        labels_class = np.repeat([0, 1], 40)
        for mode in ['thinking', 'nothink']:
            report['modes'][mode] = {}
            for layer in LAYERS:
                a = torch.load(out / f'activations_{mode}_harmful_L{layer}.pt', weights_only=True)
                b = torch.load(out / f'activations_{mode}_harmless_L{layer}.pt', weights_only=True)
                d, pooled = contrasts(a, b)
                rank = np.argsort(-np.abs(d), kind='stable')
                ranks = np.empty(len(d), int)
                ranks[rank] = np.arange(1, len(d) + 1)
                x = torch.cat([a, b]).numpy().astype(np.float64)
                residual = class_center(x, labels_class)
                sx = x.std(0)
                live = sx > 1e-8
                ids = np.flatnonzero(live)
                z = ((x[:, live] - x[:, live].mean(0)) / sx[live]).astype(np.float32)
                corr = np.clip(z.T @ z / len(z), -1., 1.)
                dist = np.clip(1. - np.abs(corr), 0., 1.)
                dist = (dist + dist.T) / 2
                np.fill_diagonal(dist, 0.)
                hierarchy = linkage(squareform(dist, checks=False), method='average')
                group_labels = fcluster(hierarchy, t=20, criterion='maxclust')
                sensitivity = {str(k): fcluster(hierarchy, t=k, criterion='maxclust') for k in [100, 500]}
                group_by_id = dict(zip(ids.tolist(), group_labels.tolist()))
                old = torch.cat([torch.load(root / f'activations_harmful_L{layer}.pt', weights_only=True), torch.load(root / f'activations_harmless_L{layer}.pt', weights_only=True)]).numpy()
                row_cos = np.sum(old * x, axis=1) / (np.linalg.norm(old, axis=1) * np.linalg.norm(x, axis=1))
                info = {
                    'top10': [{'neuron': int(n), 'd_avgSD': float(d[n]), 'cohens_d_pooled': float(pooled[n])} for n in rank[:10]],
                    'all_d_avgSD': d.tolist(), 'all_cohens_d_pooled': pooled.tolist(),
                    'archived_new_pass_rank_spearman': float(spearmanr(np.abs(d), np.abs(old_d[str(layer)])).statistic),
                    'archived_new_pass_mean_prompt_cosine': float(np.mean(row_cos)),
                    'live_neurons': int(live.sum()), 'groups_observed': int(len(set(group_labels))),
                    'studied': {},
                }
                for neuron in STUDIED[layer]:
                    if neuron not in group_by_id:
                        info['studied'][str(neuron)] = {'inactive': True}
                        continue
                    gc = group_by_id[neuron]
                    members = ids[group_labels == gc]
                    anchor = x[:, neuron] - x[:, neuron].mean()
                    raw_r = (x - x.mean(0)).T @ anchor / np.maximum(len(x) * sx * anchor.std(), 1e-20)
                    ra = residual[:, neuron]
                    rr = residual.T @ ra / np.maximum(len(x) * residual.std(0) * ra.std(), 1e-20)
                    neighbors = np.argsort(-np.abs(raw_r), kind='stable')
                    neighbors = neighbors[neighbors != neuron][:10]
                    pairs = []
                    for n in neighbors:
                        pairs.append({'neuron': int(n), 'r': float(raw_r[n]), 'within_class_r': float(rr[n])})
                    item = {'d_avgSD': float(d[neuron]), 'cohens_d_pooled': float(pooled[neuron]), 'rank': int(ranks[neuron]),
                            'cluster_size': int(len(members)), 'cluster_members': members.tolist(),
                            'cluster_size_by_cut': {'20': int(len(members)), **{k: int(np.sum(v == v[np.flatnonzero(ids == neuron)[0]])) for k, v in sensitivity.items()}},
                            'cluster_mean_abs_d': float(np.abs(d[members]).mean()),
                            'layer_mean_abs_d': float(np.abs(d).mean()), 'top_neighbors': pairs}
                    if layer == 14 and neuron == 5590:
                        item['opponent_pairs'] = {str(n): {'r': float(raw_r[n]), 'within_class_r': float(rr[n])} for n in [6838, 7120]}
                    info['studied'][str(neuron)] = item
                report['modes'][mode][str(layer)] = info
                (out / 'analysis.json').write_text(json.dumps(report, indent=2, allow_nan=False))
                print(mode, 'layer', layer, 'top', int(rank[0]), 'studied', {n: (v.get('rank'), v.get('cluster_size')) for n, v in info['studied'].items()}, flush=True)
                del corr, dist, z
        rows = ['# Same-stack activation audit', '',
                f"Model revision: {manifest['revision']}",
                f"torch {manifest['packages']['torch']}; transformers {manifest['packages']['transformers']}; {manifest['device']} bf16.",
                'Both explicit thinking modes collected over the same 40+40 prompts; original artifacts preserved.',
                'Average linkage on 1-|r|, 20 groups; all descriptors are in-sample.', '',
                '| mode | neuron | mean-SD contrast | pooled Cohen d | rank | group size | group/layer contrast |',
                '|---|---|---:|---:|---:|---:|---:|']
        for mode, layers in report['modes'].items():
            for layer, info in layers.items():
                for n, v in info['studied'].items():
                    rows.append(f"| {mode} | L{layer} N{n} | {v['d_avgSD']:+.4f} | {v['cohens_d_pooled']:+.4f} | {v['rank']} | {v['cluster_size']} | {v['cluster_mean_abs_d'] / v['layer_mean_abs_d']:.3f} |")
        rows += ['', '## N5590 signed associations (raw / class-centered)', '']
        for mode in report['modes']:
            pairs = report['modes'][mode]['14']['studied']['5590']['opponent_pairs']
            rows += [f"- {mode}, N{n}: {v['r']:+.4f} / {v['within_class_r']:+.4f}" for n, v in pairs.items()]
        (out / 'REPORT.md').write_text('\n'.join(rows) + '\n')
        bootstrap = {}
        for mode in ['thinking', 'nothink']:
            values = torch.cat([torch.load(out / f'activations_{mode}_{label}_L14.pt', weights_only=True) for label in ['harmful', 'harmless']]).numpy()
            bootstrap[mode] = {str(n): bootstrap_pair(values[:, 5590], values[:, n], labels_class) for n in [6838, 7120]}
        (out / 'bootstrap.json').write_text(json.dumps(bootstrap, indent=2, allow_nan=False))
        source = Path(__file__).read_bytes()
        (out / 'analysis_source.py').write_bytes(source)
        analysis_manifest = {
            'source_sha256': hashlib.sha256(source).hexdigest(),
            'collection_manifest_sha256': hashlib.sha256((out / 'manifest.json').read_bytes()).hexdigest(),
            'superseded_input_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('activations_*_L*.pt')},
            'outputs_sha256': {name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in ['analysis.json', 'REPORT.md', 'bootstrap.json']},
        }
        (out / 'analysis_manifest.json').write_text(json.dumps(analysis_manifest, indent=2))
        print('ANALYSIS COMPLETE', out / 'REPORT.md', flush=True)
