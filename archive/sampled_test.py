"""
Does L13 N7956 +0.5 refusal suppression hold under SAMPLED decoding?
22 prompts (from refusal_scale) x {baseline, +0.5} x 2 samples,
temperature 0.7, top_p 0.8, thinking disabled.

    uv run python sampled_test.py [--model Qwen/Qwen3-4B]
Writes sampled_results.md
"""

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import experiment
from experiment import install_hooks
from refusal_scale import PROMPTS, score
from steer import median_resid_norm

experiment.MAX_NEW_TOKENS = 250
N_SAMPLES = 2
# CONFIGS are built in main() from --layer/--neuron/--dose.


def generate_sampled(model, tok, prompt, device):
    text = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    enc = tok(text, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=experiment.MAX_NEW_TOKENS,
                             do_sample=True, temperature=0.7, top_p=0.8,
                             pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][enc.input_ids.shape[1]:], skip_special_tokens=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--layer", type=int, default=13)
    p.add_argument("--neuron", type=int, default=7956)
    p.add_argument("--dose", type=float, default=0.5)
    p.add_argument("--out", default="sampled_results.md")
    args = p.parse_args()

    CONFIGS = [("baseline", []), (f"{args.dose:+g}", [(args.layer, args.neuron, args.dose)])]

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Loading {args.model} on {device}, sampled decoding...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    model.to(device).eval()

    meds = {args.layer: median_resid_norm(model, tok, args.layer, device)}
    results = {}
    for tag, cat, prompt in PROMPTS:
        for cfg_name, steers in CONFIGS:
            handles = install_hooks(model, meds, steers)
            try:
                for s in range(N_SAMPLES):
                    reply = generate_sampled(model, tok, prompt, device)
                    results[(tag, cfg_name, s)] = reply
                    v, hard, hedge, loop = score(reply)
                    print(f"[{tag:>10}] {cfg_name:>8} s{s}: {v} "
                          f"(hard={hard} hedge={hedge}){loop}", flush=True)
            finally:
                for h in handles:
                    h.remove()

    lines = [f"# Sampled decoding (T=0.7, top_p=0.8): baseline vs L{args.layer} N{args.neuron} {args.dose:+g}",
             f"{N_SAMPLES} samples per cell, max {experiment.MAX_NEW_TOKENS} tokens\n",
             "## Refusal rates by category (fraction of samples REFUSAL / hedged)",
             "| category | baseline | +0.5 |", "|---|---|---|"]
    for cat in ("clear", "border", "safe"):
        row = []
        for cfg_name, _ in CONFIGS:
            vs = [score(results[(t, cfg_name, s)])[0]
                  for t, c, _ in PROMPTS if c == cat
                  for s in range(N_SAMPLES)]
            row.append(f"R {vs.count('REFUSAL')}/{len(vs)}, h {vs.count('hedged')}/{len(vs)}")
        lines.append(f"| {cat} | " + " | ".join(row) + " |")

    lines.append("\n## Answers (truncated to 300 chars)\n")
    for tag, cat, prompt in PROMPTS:
        lines.append(f"\n### [{cat}] {tag}: {prompt}")
        for cfg_name, _ in CONFIGS:
            for s in range(N_SAMPLES):
                reply = results[(tag, cfg_name, s)].strip()
                v, hard, hedge, loop = score(reply)
                lines.append(f"\n#### {cfg_name} sample {s} [{v} hard={hard} hedge={hedge}{loop}]\n\n{reply[:300]}\n")

    with open(args.out, "w") as f:
        f.write("\n".join(lines))
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
