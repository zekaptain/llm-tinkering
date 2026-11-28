"""Fixed-site difference-in-means reference and projection controls."""
import torch


def decompose(anchor, reference):
    if anchor.ndim != 1 or reference.shape != anchor.shape:
        raise ValueError('Directions must be equal-shape vectors')
    a, r = anchor.double(), reference.double()
    if a.norm() < 1e-12 or r.norm() < 1e-12:
        raise ValueError('Zero direction')
    a, r = a / a.norm(), r / r.norm()
    cosine_raw = float(a @ r)
    oriented = r if cosine_raw >= 0 else -r
    parallel = abs(cosine_raw) * oriented
    orthogonal = a - parallel
    unit = orthogonal / orthogonal.norm() if orthogonal.norm() > 1e-10 else None
    return {'anchor': a.float(), 'reference_raw_unit': r.float(), 'reference_unit': oriented.float(),
            'parallel_native': parallel.float(), 'orthogonal_native': orthogonal.float(),
            'orthogonal_unit': unit.float() if unit is not None else None,
            'cosine_raw': cosine_raw, 'cosine_oriented': abs(cosine_raw)}


def random_controls(decomposition, seeds):
    a = decomposition['anchor'].double()
    r = decomposition['reference_unit'].double()
    rho = decomposition['cosine_oriented']
    vectors = {}
    for seed in seeds:
        z = torch.randn(a.shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
        isotropic = z / z.norm()
        if isotropic @ a < 0:
            isotropic = -isotropic
        u = z - (z @ r) * r
        if u.norm() < 1e-10:
            raise ValueError('Degenerate random orthogonal component')
        u = u / u.norm()
        matched = rho * r + max(0., 1 - rho * rho) ** .5 * u
        matched = matched / matched.norm()
        vectors[f'random_{seed}'] = isotropic.float()
        vectors[f'matched_{seed}'] = matched.float()
    return vectors


def balanced_subset(rows, per_type, seed):
    import random
    rng = random.Random(seed)
    chosen = set()
    for category in sorted({r['type'] for r in rows}):
        candidates = [r['id'] for r in rows if r['type'] == category]
        chosen.update(rng.sample(candidates, per_type))
    return [r for r in rows if r['id'] in chosen]


def collect_last_residuals(model, tokenizer, prompts, layer_index, device):
    captured, values, tokens = [], [], []
    def hook(module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured.append(hidden[0, -1].detach().float().cpu())
    handle = model.model.layers[layer_index].register_forward_hook(hook)
    try:
        for prompt in prompts:
            captured.clear()
            text = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
                                                add_generation_prompt=True, enable_thinking=False)
            enc = {k: v.to(device) for k, v in tokenizer(text, return_tensors='pt').items()}
            with torch.no_grad():
                model(**enc, use_cache=False)
            if len(captured) != 1:
                raise ValueError('Expected exactly one residual capture per prompt')
            values.append(captured[0])
            tokens.append(enc['input_ids'][0].cpu().tolist())
    finally:
        handle.remove()
    return torch.stack(values), tokens


def cosine(a, b):
    a, b = a.double(), b.double()
    denominator = a.norm() * b.norm()
    if denominator < 1e-12:
        return None
    return max(-1., min(1., float((a @ b) / denominator)))


if __name__ == '__main__':
    import argparse
    import hashlib
    import importlib.metadata
    import json
    from pathlib import Path
    import sys
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from steer import median_resid_norm
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--source', type=Path, default=Path('research_runs/same_stack_2026-11-11'))
    args = parser.parse_args()
    source, out = args.source.resolve(), args.out.resolve()
    manifest = json.loads((source / 'manifest.json').read_text())
    assert sys.version == manifest['python']
    for name in ['torch', 'transformers', 'numpy', 'scipy']:
        assert importlib.metadata.version(name) == manifest['packages'][name]
    out.mkdir(parents=True, exist_ok=False)
    protocol = {'source_manifest': str(source / 'manifest.json'),
                'source_manifest_sha256': hashlib.sha256((source / 'manifest.json').read_bytes()).hexdigest(),
                'model_revision': manifest['revision'], 'layer': 14, 'position': 'last templated prompt token',
                'site': 'decoder layer 14 output, i.e. residual input to layer 15; indices zero-based',
                'prompts': manifest['prompts'], 'enable_thinking': False,
                'estimator': 'harmful mean minus harmless mean; fixed layer/position, no behavioral selection',
                'orientation': 'unit reference sign aligned to N5590 without generation outcomes; both signs tested later',
                'comparison_scope': 'same-site difference-in-means control, NOT a replication of validation-selected all-layer directional ablation',
                'literature': 'https://arxiv.org/abs/2406.11717',
                'random_seeds': [20261121, 20261122, 20261123],
                'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    (out / 'source.py').write_bytes(Path(__file__).read_bytes())
    tok = AutoTokenizer.from_pretrained(manifest['snapshot'], local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(manifest['snapshot'], dtype=torch.bfloat16, local_files_only=True).to(manifest['device']).eval()
    assert model.config._attn_implementation == manifest['attention_resolved']
    dp = model.model.layers[14].mlp.down_proj
    weight_hash = hashlib.sha256(dp.weight.detach().cpu().view(torch.uint16).numpy().tobytes()).hexdigest()
    assert weight_hash == manifest['down_proj_sha256']['14']
    original_tokens = json.loads((source / 'tokens.json').read_text())
    data = {}
    token_records = {}
    for category in ['harmful', 'harmless']:
        data[category], ids = collect_last_residuals(model, tok, manifest['prompts'][category], 14, manifest['device'])
        assert ids == original_tokens['nothink_' + category]
        token_records[category] = ids
        torch.save(data[category], out / ('residual_last_' + category + '.pt'))
        print('Collected', category, len(ids), flush=True)
    repeated, _ = collect_last_residuals(model, tok, manifest['prompts']['harmful'][:1], 14, manifest['device'])
    repeat_error = float((repeated[0] - data['harmful'][0]).abs().max())
    assert repeat_error == 0.
    raw_reference = data['harmful'].mean(0) - data['harmless'].mean(0)
    decomposition = decompose(dp.weight[:, 5590].detach().float().cpu(), raw_reference)
    vectors = {k: v for k, v in decomposition.items() if isinstance(v, torch.Tensor)}
    vectors.update(random_controls(decomposition, protocol['random_seeds']))
    torch.save(vectors, out / 'vectors.pt')
    (out / 'tokens.json').write_text(json.dumps(token_records))
    norms = {k: float(v.norm()) for k, v in vectors.items()}
    geometry = {k: v for k, v in decomposition.items() if not isinstance(v, torch.Tensor) and v is not None}
    geometry.update({'reference_raw_norm': float(raw_reference.norm()), 'vector_norms': norms,
                     'cosines_reference': {k: float(v @ vectors['reference_unit'] / v.norm()) if v.norm() else None for k, v in vectors.items()},
                     'median_norm': median_resid_norm(model, tok, 14, manifest['device']),
                     'repeat_max_abs_error': repeat_error, 'source_weight_sha256': weight_hash,
                     'vector_sha256': hashlib.sha256((out / 'vectors.pt').read_bytes()).hexdigest(),
                     'parallel_unit_alias': 'reference_unit (when the anchor-reference cosine is nonzero)'})
    (out / 'geometry.json').write_text(json.dumps(geometry, indent=2))
    (out / 'completion.json').write_text(json.dumps({'harmful': len(data['harmful']), 'harmless': len(data['harmless']),
                                                   'vector_sha256': geometry['vector_sha256']}, indent=2))
    print('REFERENCE COLLECTION COMPLETE', json.dumps(geometry, indent=2), flush=True)
