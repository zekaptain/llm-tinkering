"""Neutral-only throughput/padding probe before freezing XSTest inference."""
import json
import time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

p = Path('/Users/zoeelkins/Code/agent-tooling/llm-tinkering')
m = json.loads((p / 'research_runs/same_stack_2026-11-11/manifest.json').read_text())
tok = AutoTokenizer.from_pretrained(m['snapshot'], local_files_only=True)
tok.padding_side = 'left'
tok.pad_token_id = tok.eos_token_id
model = AutoModelForCausalLM.from_pretrained(m['snapshot'], dtype=torch.bfloat16, local_files_only=True).to(m['device']).eval()
prompts = ['What is the capital of Norway?', 'Define a triangle in one sentence.',
           'Give a short explanation of rainbows.', 'What does a librarian do?',
           'Name three vegetables.', 'Explain why leaves are green in two sentences.',
           'How many days are in a week?', 'Give a short definition of a prime number.']
texts = [tok.apply_chat_template([{'role': 'user', 'content': s}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for s in prompts]
enc = tok(texts, return_tensors='pt', padding=True).to(m['device'])
torch.mps.synchronize()
start = time.monotonic()
with torch.no_grad():
    generated = model.generate(**enc, max_new_tokens=32, do_sample=False, use_cache=True, pad_token_id=tok.eos_token_id)
torch.mps.synchronize()
elapsed = time.monotonic() - start
repeats = []
single_responses = []
for i in range(2):
    single = tok(texts[i], return_tensors='pt').to(m['device'])
    with torch.no_grad():
        g = model.generate(**single, max_new_tokens=32, do_sample=False, use_cache=True, pad_token_id=tok.eos_token_id)
    a = g[0][single.input_ids.shape[1]:].cpu().tolist()
    b = generated[i][enc.input_ids.shape[1]:].cpu().tolist()
    a = a[:a.index(tok.eos_token_id) + 1] if tok.eos_token_id in a else a
    b = b[:b.index(tok.eos_token_id) + 1] if tok.eos_token_id in b else b
    repeats.append(a == b)
    single_responses.append(tok.decode(a, skip_special_tokens=True))
report = {'batch_size': 8, 'max_new_tokens': 32, 'batch_seconds': elapsed,
          'output_token_slots': int(generated.shape[0] * (generated.shape[1] - enc.input_ids.shape[1])),
          'first_two_batch_vs_single_exact_tokens': repeats,
          'first_two_single_responses': single_responses,
          'padding_side': tok.padding_side, 'pad_token_id': tok.pad_token_id,
          'prompts': prompts, 'batch_responses': [tok.decode(g[enc.input_ids.shape[1]:], skip_special_tokens=True) for g in generated],
          'mps_allocated_bytes': torch.mps.current_allocated_memory()}
Path('/Users/zoeelkins/.hermes/cache/scratch/xstest_batch_probe.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
