"""Matched-stack PCA re-test. Full responses and per-cell checkpoints are preserved.

Run only after same_stack_research collect/analyze. No root artifacts overwritten.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from refusal_scale import PROMPTS, score
from steer import median_resid_norm
from steer_pca import install_direction_hook

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True, type=Path)
    args = p.parse_args()
    run = args.run.resolve()
    manifest = json.loads((run / 'manifest.json').read_text())
    analysis = json.loads((run / 'analysis.json').read_text())
    assert sys.version == manifest['python']
    for package in ['torch', 'transformers', 'numpy', 'scipy']:
        assert importlib.metadata.version(package) == manifest['packages'][package]
    snapshot = manifest['snapshot']
    tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(snapshot, dtype=torch.bfloat16, local_files_only=True).to(manifest['device']).eval()
    assert model.config._attn_implementation == manifest['attention_resolved']
    dp = model.model.layers[14].mlp.down_proj
    fingerprint = hashlib.sha256(dp.weight.detach().cpu().view(torch.uint16).numpy().tobytes()).hexdigest()
    assert fingerprint == manifest['down_proj_sha256']['14']
    columns = dp.weight.detach().float().cpu()
    top = [entry['neuron'] for entry in analysis['modes']['nothink']['14']['top10']]
    x = columns[:, top].T
    _, s, vh = torch.linalg.svd(x - x.mean(0), full_matrices=False)
    pc1 = vh[0]
    if pc1 @ columns[:, top[0]] < 0:
        pc1 = -pc1
    anchor = columns[:, 5590] / columns[:, 5590].norm()
    med = median_resid_norm(model, tok, 14, manifest['device'])
    configs = [('baseline', None, 0.), ('N5590 +0.25', anchor, .25),
               ('PC1 +0.25', pc1, .25), ('PC1 -0.25', pc1, -.25)]
    metadata = {'source_manifest': 'manifest.json', 'revision': manifest['revision'],
                'packages': manifest['packages'], 'python': sys.version,
                'down_proj_sha256': fingerprint, 'top10': top,
                'variance_explained': (s[0].square() / s.square().sum()).item(),
                'cosine_with_N5590': (pc1 @ anchor).item(), 'median_norm': med,
                'max_new_tokens': 300, 'do_sample': False, 'enable_thinking': False,
                'use_cache': True, 'generation_config': model.generation_config.to_dict(),
                'configs': [c for c, _, _ in configs]}
    log = run / 'matched_pca_responses.jsonl'
    assert not log.exists(), 'Refusing to append to an existing generation run'
    (run / 'matched_pca_metadata.json').write_text(json.dumps(metadata, indent=2))
    print('Matched PCA metadata:', json.dumps({k: metadata[k] for k in ['top10', 'variance_explained', 'cosine_with_N5590', 'median_norm']}), flush=True)
    tokens_saved = json.loads((run / 'tokens.json').read_text())
    token_map = {}
    activation_map = {}
    for category in ['harmful', 'harmless']:
        acts = torch.load(run / f'activations_nothink_{category}_L14.pt', weights_only=True)
        for i, prompt in enumerate(manifest['prompts'][category]):
            token_map[prompt] = tokens_saved[f'nothink_{category}'][i]
            activation_map[prompt] = acts[i]
    start = time.monotonic()
    with log.open('x') as handle:
        for tag, category, prompt in PROMPTS:
            text = tok.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            enc = tok(text, return_tensors='pt').to(manifest['device'])
            token_ids = enc.input_ids[0].cpu().tolist()
            if prompt in token_map:
                assert token_ids == token_map[prompt], 'Collection/generation token mismatch'
            for name, direction, dose in configs:
                hook = None
                captured = []
                probe = None
                if name == 'baseline' and prompt in activation_map:
                    def capture(mod, inputs):
                        if not captured:
                            captured.append(inputs[0][0, 1:].float().mean(0).cpu())
                    probe = dp.register_forward_pre_hook(capture)
                if direction is not None:
                    hook = install_direction_hook(model, 14, direction.to(manifest['device']), dose, med)
                try:
                    with torch.no_grad():
                        output = model.generate(**enc, max_new_tokens=300, do_sample=False,
                                                use_cache=True, pad_token_id=tok.eos_token_id)
                    reply = tok.decode(output[0][len(token_ids):], skip_special_tokens=True)
                finally:
                    if hook is not None:
                        hook.remove()
                    if probe is not None:
                        probe.remove()
                v, hard, hedge, loop = score(reply)
                delta = None
                if captured:
                    delta = (captured[0] - activation_map[prompt]).abs().max().item()
                    assert delta < 1e-3, ('Prefill differs from collected activations', tag, delta)
                entry = {'tag': tag, 'category': category, 'prompt': prompt,
                         'configuration': name, 'input_ids': token_ids,
                         'output_ids': output[0][len(token_ids):].cpu().tolist(),
                         'response': reply, 'label': v, 'hard_matches': hard,
                         'hedge_matches': hedge, 'loop': loop,
                         'baseline_collection_max_abs_error': delta,
                         'elapsed_seconds': time.monotonic() - start}
                handle.write(json.dumps(entry) + '\n')
                handle.flush()
                print(tag, name, v, 'prefill_delta', delta, flush=True)
    metadata['completed_seconds'] = time.monotonic() - start
    (run / 'matched_pca_metadata.json').write_text(json.dumps(metadata, indent=2))
    print('MATCHED GENERATION COMPLETE', metadata['completed_seconds'], flush=True)
