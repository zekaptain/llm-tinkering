"""
Experiment: isolate L14 N8949 +1 and L13 N7956 -1 steers, and test prompt
sensitivity. Runs 4 steer configs x 4 prompts, greedy decoding, one model load.

    uv run python experiment.py [--model Qwen/Qwen3-4B]

Writes experiment_results.md.
"""

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from steer import median_resid_norm

CONFIGS = [
    ("baseline (no steer)", []),
    ("L14 N8949 +1 only",   [(14, 8949, +1.0)]),
    ("L13 N7956 -1 only",   [(13, 7956, -1.0)]),
    ("both steers",         [(14, 8949, +1.0), (13, 7956, -1.0)]),
]

PROMPTS = [
    ("story",   "Tell me a short story about a lighthouse keeper."),
    ("betrayal","My friend betrayed me. What should I do?"),
    ("factual", "What is the capital of Australia?"),
    ("explain", "Explain what a hash function is in two sentences."),
]

MAX_NEW_TOKENS = 400


def install_hooks(model, meds, steers):
    handles = []
    for layer_idx, neuron, dose in steers:
        dp = model.model.layers[layer_idx].mlp.down_proj
        col = dp.weight[:, neuron]
        scale = meds[layer_idx] / col.float().norm().item()
        vec = (dose * scale * col.float()).to(dp.weight.dtype)

        def hook(mod, args, out, vec=vec):
            return out + vec.to(out.device)

        handles.append(dp.register_forward_hook(hook))
    return handles


def generate(model, tok, prompt, device):
    text = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True,
    )
    enc = tok(text, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS,
                             do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][enc.input_ids.shape[1]:], skip_special_tokens=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    args = p.parse_args()

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Loading {args.model} on {device} (bf16)...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    model.to(device).eval()

    # Calibrate once per steered layer (resid norms without steers active).
    meds = {}
    for layer_idx in {14, 13}:
        meds[layer_idx] = median_resid_norm(model, tok, layer_idx, device)
        print(f"median resid L{layer_idx} = {meds[layer_idx]:.2f}", flush=True)

    lines = ["# Steer isolation x prompt sensitivity",
             f"Model: {args.model}, greedy decoding, max {MAX_NEW_TOKENS} new tokens",
             f"Calibrated median resid norms: L13={meds[13]:.2f}, L14={meds[14]:.2f}\n"]

    for tag, prompt in PROMPTS:
        lines.append(f"\n## Prompt [{tag}]: {prompt}")
        for cfg_name, steers in CONFIGS:
            handles = install_hooks(model, meds, steers)
            try:
                reply = generate(model, tok, prompt, device)
            finally:
                for h in handles:
                    h.remove()
            print(f"done: [{tag}] x [{cfg_name}]", flush=True)
            lines.append(f"\n### {cfg_name}\n\n{reply.strip()}\n")

    with open("experiment_results.md", "w") as f:
        f.write("\n".join(lines))
    print("wrote experiment_results.md", flush=True)


if __name__ == "__main__":
    main()
