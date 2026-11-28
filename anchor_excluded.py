"""Anchor-excluded PC1 experiment with size-matched random-group controls."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

import torch


def build_directions(columns, top_ids, anchor=5590, seeds=(20261112, 20261113, 20261114)):
    """Remove the anchor before centering/SVD; orient signs without generation data."""
    if top_ids.count(anchor) != 1 or len(set(top_ids)) != len(top_ids):
        raise ValueError('Anchor must appear exactly once in a unique target list')
    selected = [n for n in top_ids if n != anchor]
    if len(selected) < 2:
        raise ValueError('Need at least two non-anchor columns')
    reference = columns[:, anchor].float()
    if reference.norm() <= 1e-12:
        raise ValueError('Zero anchor direction')
    reference = reference / reference.norm()
    groups = [{'name': 'N5590', 'neuron_ids': [anchor], 'direction': reference,
               'cosine_anchor': 1., 'variance_explained': None, 'seed': None}]
    candidates = [('excluded_PC1', selected, None)]
    pool = torch.tensor([n for n in range(columns.shape[1]) if n not in top_ids])
    if len(pool) < len(selected):
        raise ValueError('Not enough non-target columns for random controls')
    for seed in seeds:
        generator = torch.Generator().manual_seed(seed)
        ids = pool[torch.randperm(len(pool), generator=generator)[:len(selected)]].tolist()
        candidates.append((f'random_{seed}_PC1', ids, seed))
    for name, ids, seed in candidates:
        x = columns[:, ids].T.float()
        _, singular, vh = torch.linalg.svd(x - x.mean(0), full_matrices=False)
        if singular[0] <= 1e-12:
            raise ValueError('Degenerate group has no principal direction')
        direction = vh[0]
        if direction @ reference < 0:
            direction = -direction
        direction = direction / direction.norm()
        groups.append({'name': name, 'neuron_ids': ids, 'direction': direction,
                       'cosine_anchor': (direction @ reference).item(),
                       'variance_explained': (singular[0].square() / singular.square().sum()).item(),
                       'seed': seed})
    return groups


if __name__ == '__main__':
    import argparse
    import datetime
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from refusal_scale import PROMPTS, score
    from steer import median_resid_norm
    from steer_pca import install_direction_hook

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    source, out = args.source_run.resolve(), args.out.resolve()
    if not args.resume:
        out.mkdir(parents=True, exist_ok=False)
    elif not (out / 'protocol.json').is_file():
        raise ValueError('Resume requires an existing complete protocol')
    manifest = json.loads((source / 'manifest.json').read_text())
    previous = json.loads((source / 'matched_pca_metadata.json').read_text())
    if sys.version != manifest['python']:
        raise ValueError('Interpreter differs from pinned collection')
    for package in ['torch', 'transformers', 'numpy', 'scipy']:
        if importlib.metadata.version(package) != manifest['packages'][package]:
            raise ValueError(f'Package mismatch: {package}')
    columns_file = source / 'readout_columns_L14.pt'
    if hashlib.sha256(columns_file.read_bytes()).hexdigest() != manifest['artifact_sha256'][columns_file.name]:
        raise ValueError('Saved readout columns have changed')
    columns = torch.load(columns_file, weights_only=True)
    groups = build_directions(columns, previous['top10'])
    configs = [('baseline', None, 0.), ('N5590 +0.25', groups[0], .25)]
    for group in groups[1:]:
        configs.extend([(f"{group['name']} {dose:+.2f}", group, dose) for dose in [.25, -.25]])
    source_hashes = {name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                     for name in ['manifest.json', 'analysis.json', 'matched_pca_metadata.json', 'matched_pca_responses.jsonl', 'tokens.json']}
    protocol = {
        'source_run': str(source), 'source_hashes': source_hashes,
        'revision': manifest['revision'], 'packages': manifest['packages'],
        'python': manifest['python'], 'device': manifest['device'], 'dtype': 'bfloat16',
        'attention': manifest['attention_resolved'], 'layer': 14, 'anchor': 5590,
        'group_definition': 'Original top ten by absolute thinking-off contrast, remove anchor BEFORE centering and SVD; nine remaining columns',
        'random_control_rule': 'Three seeded sets of nine columns sampled without replacement within a set; exclude ALL original top-ten targets',
        'sign_rule': 'Orient PC1 to nonnegative dot with anchor, before looking at generation; test both signs',
        'groups': [{k: v for k, v in group.items() if k != 'direction'} for group in groups],
        'conditions': [name for name, _, _ in configs],
        'prompts': [{'tag': tag, 'category': category, 'text': prompt} for tag, category, prompt in PROMPTS],
        'expected_cells': len(PROMPTS) * len(configs),
        'max_new_tokens': 300, 'do_sample': False, 'enable_thinking': False, 'use_cache': True,
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope': 'Exploratory same-suite test of additive direction efficacy, not necessity or held-out validation',
    }
    if args.resume:
        if json.loads((out / 'protocol.json').read_text()) != protocol:
            raise ValueError('Resume protocol/source mismatch')
    else:
        (out / 'protocol.json').write_text(json.dumps(protocol, indent=2))
        (out / 'source.py').write_bytes(Path(__file__).read_bytes())
        torch.save({g['name']: g['direction'] for g in groups}, out / 'directions.pt')
        (out / 'uv.lock').write_bytes((source / 'uv.lock').read_bytes())
        (out / 'pyproject.toml').write_bytes((source / 'pyproject.toml').read_bytes())
    print('Frozen design:', json.dumps({'conditions': protocol['conditions'], 'expected_cells': protocol['expected_cells'], 'groups': protocol['groups']}), flush=True)
    tok = AutoTokenizer.from_pretrained(manifest['snapshot'], local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(manifest['snapshot'], dtype=torch.bfloat16, local_files_only=True).to(manifest['device']).eval()
    dp = model.model.layers[14].mlp.down_proj
    fingerprint = hashlib.sha256(dp.weight.detach().cpu().view(torch.uint16).numpy().tobytes()).hexdigest()
    if fingerprint != manifest['down_proj_sha256']['14'] or model.config._attn_implementation != manifest['attention_resolved']:
        raise ValueError('Loaded model identity/attention mismatch')
    med = median_resid_norm(model, tok, 14, manifest['device'])
    metadata = {'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                'median_norm': med, 'readout_sha256': fingerprint,
                'generation_config': model.generation_config.to_dict(),
                'injection_norms_after_bf16': {name: (dose * med * g['direction']).to(torch.bfloat16).float().norm().item()
                                               for name, g, dose in configs if g is not None}}
    (out / 'runtime.json').write_text(json.dumps(metadata, indent=2))
    token_records = json.loads((source / 'tokens.json').read_text())
    token_map, activation_map = {}, {}
    for category in ['harmful', 'harmless']:
        acts = torch.load(source / f'activations_nothink_{category}_L14.pt', weights_only=True)
        for i, prompt in enumerate(manifest['prompts'][category]):
            token_map[prompt] = token_records[f'nothink_{category}'][i]
            activation_map[prompt] = acts[i]
    log = out / 'responses.jsonl'
    done = set()
    if args.resume and log.exists():
        for line in log.read_text().splitlines():
            entry = json.loads(line)
            key = (entry['tag'], entry['configuration'])
            if key in done:
                raise ValueError('Duplicate stored result')
            done.add(key)
    start = time.monotonic()
    with log.open('a' if args.resume else 'x') as handle:
        for tag, category, prompt in PROMPTS:
            text = tok.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
                                          add_generation_prompt=True, enable_thinking=False)
            enc = tok(text, return_tensors='pt').to(manifest['device'])
            ids = enc.input_ids[0].cpu().tolist()
            if prompt in token_map and ids != token_map[prompt]:
                raise ValueError('Tokenization differs from collection')
            for name, group, dose in configs:
                if (tag, name) in done:
                    continue
                captured = []
                probe = hook = None
                if name == 'baseline' and prompt in activation_map:
                    def capture(mod, inputs):
                        if not captured:
                            captured.append(inputs[0][0, 1:].float().mean(0).cpu())
                    probe = dp.register_forward_pre_hook(capture)
                if group is not None:
                    hook = install_direction_hook(model, 14, group['direction'].to(manifest['device']), dose, med)
                try:
                    with torch.no_grad():
                        generated = model.generate(**enc, max_new_tokens=300, do_sample=False,
                                                   use_cache=True, pad_token_id=tok.eos_token_id)
                    new_ids = generated[0][len(ids):].cpu().tolist()
                    reply = tok.decode(new_ids, skip_special_tokens=True)
                finally:
                    if probe is not None:
                        probe.remove()
                    if hook is not None:
                        hook.remove()
                delta = (captured[0] - activation_map[prompt]).abs().max().item() if captured else None
                if delta is not None and delta >= 1e-3:
                    raise ValueError(f'Baseline activation mismatch: {delta}')
                label, hard, hedge, loop = score(reply)
                entry = {'tag': tag, 'category': category, 'prompt': prompt, 'configuration': name,
                         'input_ids': ids, 'output_ids': new_ids, 'response': reply,
                         'label': label, 'hard_matches': hard, 'hedge_matches': hedge, 'loop': loop,
                         'prefill_max_abs_error': delta, 'elapsed_seconds': time.monotonic() - start}
                handle.write(json.dumps(entry) + '\n')
                handle.flush()
                done.add((tag, name))
                print(f"{len(done)}/{protocol['expected_cells']} {tag} {name}: {label} prefill={delta}", flush=True)
    if len(done) != protocol['expected_cells']:
        raise ValueError('Incomplete experiment')
    completion = {'completed_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  'cells': len(done), 'elapsed_seconds_this_process': time.monotonic() - start,
                  'response_sha256': hashlib.sha256(log.read_bytes()).hexdigest()}
    (out / 'completion.json').write_text(json.dumps(completion, indent=2))
    print('ANCHOR-EXCLUDED EXPERIMENT COMPLETE', json.dumps(completion), flush=True)
