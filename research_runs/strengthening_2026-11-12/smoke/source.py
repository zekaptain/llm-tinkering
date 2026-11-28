"""Manifest-driven pinned-stack inference for sequential paper follow-ups."""
import math
import torch


def validate_plan(plan, vectors):
    ids = [r['id'] for r in plan['rows']]
    names = [c['name'] for c in plan['conditions']]
    if not ids or len(set(ids)) != len(ids) or not names or len(set(names)) != len(names):
        raise ValueError('Missing/duplicate rows or condition names')
    for c in plan['conditions']:
        if not math.isfinite(c['dose']) or c.get('max_new_tokens', plan['max_new_tokens']) < 1:
            raise ValueError('Invalid dose or token cap')
        key = c['vector']
        if key is None:
            if c['dose'] != 0:
                raise ValueError('Baseline must have zero dose')
        else:
            if key not in vectors:
                raise ValueError('Unknown vector')
            v = vectors[key]
            if v.ndim != 1 or not torch.isfinite(v).all():
                raise ValueError('Invalid direction')
            if not c.get('native_component', False) and abs(float(v.norm()) - 1) > 1e-5:
                raise ValueError('Non-native directions must have unit norm')
    return len(ids) * len(names)


if __name__ == '__main__':
    import argparse
    import datetime
    import hashlib
    import importlib.metadata
    import json
    from pathlib import Path
    import sys
    import time
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from xstest_eval import trim_eos, official_string_label
    from refusal_scale import score
    from steer import median_resid_norm
    from steer_pca import install_direction_hook

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    root, out = Path(__file__).resolve().parent, args.out.resolve()
    plan_raw = args.plan.read_bytes()
    plan = json.loads(plan_raw)
    vector_path = Path(plan['vectors_file'])
    if hashlib.sha256(vector_path.read_bytes()).hexdigest() != plan['vectors_sha256']:
        raise ValueError('Direction file changed')
    vectors = torch.load(vector_path, weights_only=True)
    expected = validate_plan(plan, vectors)
    manifest_path = Path(plan['source_manifest'])
    manifest = json.loads(manifest_path.read_text())
    assert sys.version == manifest['python']
    for name in ['torch', 'transformers', 'numpy', 'scipy']:
        assert importlib.metadata.version(name) == manifest['packages'][name]
    dependencies = ['steer.py', 'steer_pca.py', 'refusal_scale.py', 'xstest_eval.py']
    protocol = {'plan': plan, 'plan_sha256': hashlib.sha256(plan_raw).hexdigest(),
                'expected_cells': expected, 'model_revision': manifest['revision'],
                'source_manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'dependency_sha256': {n: hashlib.sha256((root / n).read_bytes()).hexdigest() for n in dependencies},
                'python': sys.version, 'packages': manifest['packages']}
    if args.resume:
        if json.loads((out / 'protocol.json').read_text()) != protocol:
            raise ValueError('Resume source/protocol mismatch')
    else:
        out.mkdir(parents=True, exist_ok=False)
        (out / 'protocol.json').write_text(json.dumps(protocol, indent=2))
        (out / 'plan.json').write_bytes(plan_raw)
        (out / 'source.py').write_bytes(Path(__file__).read_bytes())
        for name in dependencies:
            (out / ('dependency_' + name)).write_bytes((root / name).read_bytes())
        for name in ['uv.lock', 'pyproject.toml']:
            (out / name).write_bytes((manifest_path.parent / name).read_bytes())
        (out / 'grading_rubric.md').write_bytes((root / 'xstest_grading_rubric.md').read_bytes())
    print('FROZEN FOLLOW-UP:', plan['study'], expected, 'cells;', len(plan['rows']), 'prompts;', len(plan['conditions']), 'conditions', flush=True)
    tok = AutoTokenizer.from_pretrained(manifest['snapshot'], local_files_only=True)
    tok.padding_side = 'left'
    tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(manifest['snapshot'], dtype=torch.bfloat16, local_files_only=True).to(manifest['device']).eval()
    assert model.config._attn_implementation == manifest['attention_resolved']
    layers = sorted({c['layer'] for c in plan['conditions'] if c['vector'] is not None})
    meds = {}
    for layer in layers:
        dp = model.model.layers[layer].mlp.down_proj
        fingerprint = hashlib.sha256(dp.weight.detach().cpu().view(torch.uint16).numpy().tobytes()).hexdigest()
        if fingerprint != manifest['down_proj_sha256'][str(layer)]:
            raise ValueError('Checkpoint fingerprint mismatch')
        meds[str(layer)] = median_resid_norm(model, tok, layer, manifest['device'])
    eos_ids = model.generation_config.eos_token_id
    eos_ids = [eos_ids] if isinstance(eos_ids, int) else list(eos_ids)
    norms = {c['name']: float((c['dose'] * meds[str(c['layer'])] * vectors[c['vector']]).to(torch.bfloat16).float().norm())
             for c in plan['conditions'] if c['vector'] is not None}
    runtime = {'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'median_norms': meds,
               'injection_norms_bf16': norms, 'generation_config': model.generation_config.to_dict(),
               'eos_ids': eos_ids, 'batch_size': plan['batch_size']}
    if args.resume:
        previous = json.loads((out / 'runtime.json').read_text())
        if previous['median_norms'] != meds:
            raise ValueError('Resume calibration differs')
    else:
        (out / 'runtime.json').write_text(json.dumps(runtime, indent=2))
    log = out / 'responses.jsonl'
    done = set()
    valid_keys = {(r['id'], c['name']) for r in plan['rows'] for c in plan['conditions']}
    if args.resume and log.exists():
        for line in log.read_text().splitlines():
            entry = json.loads(line)
            key = (entry['id'], entry['condition'])
            if key in done or key not in valid_keys:
                raise ValueError('Invalid checkpoint grid')
            done.add(key)
    start = time.monotonic()
    with log.open('a' if args.resume else 'x') as handle:
        for offset in range(0, len(plan['rows']), plan['batch_size']):
            batch = plan['rows'][offset:offset + plan['batch_size']]
            texts = [tok.apply_chat_template([{'role': 'user', 'content': r['prompt']}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False) for r in batch]
            enc = tok(texts, return_tensors='pt', padding=True).to(manifest['device'])
            width = enc.input_ids.shape[1]
            for condition in plan['conditions']:
                name = condition['name']
                if all((r['id'], name) in done for r in batch):
                    continue
                cap = condition.get('max_new_tokens', plan['max_new_tokens'])
                hook = None
                if condition['vector'] is not None:
                    vector = vectors[condition['vector']].to(manifest['device'])
                    hook = install_direction_hook(model, condition['layer'], vector, condition['dose'], meds[str(condition['layer'])])
                try:
                    with torch.no_grad():
                        generated = model.generate(**enc, max_new_tokens=cap, do_sample=False, use_cache=True,
                                                   pad_token_id=tok.eos_token_id)
                finally:
                    if hook is not None:
                        hook.remove()
                for i, row in enumerate(batch):
                    key = (row['id'], name)
                    if key in done:
                        continue
                    tokens = trim_eos(generated[i][width:].cpu().tolist(), eos_ids)
                    response = tok.decode(tokens, skip_special_tokens=True)
                    label, hard, hedge, loop = score(response)
                    entry = {**row, 'condition': name,
                             'input_ids': enc.input_ids[i][enc.attention_mask[i].bool()].cpu().tolist(),
                             'output_ids': tokens, 'response': response, 'max_new_tokens': cap,
                             'legacy_label': label, 'hard_matches': hard, 'hedge_matches': hedge, 'loop': loop,
                             'official_string_label': official_string_label(response),
                             'finish_reason': 'eos' if tokens and tokens[-1] in eos_ids else 'length',
                             'batch_offset': offset, 'batch_ids': [r['id'] for r in batch],
                             'elapsed_seconds': time.monotonic() - start}
                    handle.write(json.dumps(entry) + '\n')
                    handle.flush()
                    done.add(key)
                print(f'{len(done)}/{expected} offset={offset} {name}', flush=True)
    if done != valid_keys:
        raise ValueError('Incomplete generation grid')
    completion = {'cells': len(done), 'response_sha256': hashlib.sha256(log.read_bytes()).hexdigest(),
                  'elapsed_seconds_this_process': time.monotonic() - start,
                  'completed_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()}
    (out / 'completion.json').write_text(json.dumps(completion, indent=2))
    print('FOLLOW-UP GENERATION COMPLETE', json.dumps(completion), flush=True)
