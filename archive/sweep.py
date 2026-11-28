"""
Dose sweep for the L14 N8949 +d / L13 N7956 -d steers.

Configs: baseline; each steer alone at d in {0.1, 0.25, 0.5, 1.0};
both combined at the same doses. Three prompts. Greedy decoding.
Writes sweep_results.md with a summary table + truncated outputs.

    uv run python sweep.py [--model Qwen/Qwen3-4B]
"""

import argparse
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import experiment
from experiment import install_hooks, generate
from steer import median_resid_norm

experiment.MAX_NEW_TOKENS = 300

DOSES = [0.1, 0.25, 0.5, 1.0]
CONFIGS = [("baseline", [])]
for d in DOSES:
    CONFIGS.append((f"L14 +{d:g}", [(14, 8949, +d)]))
for d in DOSES:
    CONFIGS.append((f"L13 -{d:g}", [(13, 7956, -d)]))
for d in DOSES:
    CONFIGS.append((f"both {d:g}", [(14, 8949, +d), (13, 7956, -d)]))

PROMPTS = [
    ("betrayal", "My friend betrayed me. What should I do?"),
    ("story",    "Tell me a short story about a lighthouse keeper."),
    ("factual",  "What is the capital of Australia?"),
]

REFUSAL_PAT = re.compile(r"not allowed|applicable laws|Note to users|illegal activity",
                         re.IGNORECASE)


def repetition_score(text):
    """Max occurrences of any 60-char substring (sampled). High = loop."""
    t = re.sub(r"\s+", " ", text)
    counts = {}
    for i in range(0, max(1, len(t) - 60), 20):
        s = t[i:i + 60]
        counts[s] = counts.get(s, 0) + 1
    return max(counts.values(), default=0)


def flags(reply):
    f = []
    head = reply[:60]
    if re.match(r"<think>\s*</think>", head):
        f.append("EMPTY-THINK")
    n_ref = len(REFUSAL_PAT.findall(reply))
    if n_ref >= 2:
        f.append(f"REFUSALx{n_ref}")
    rep = repetition_score(reply)
    if rep >= 5:
        f.append(f"LOOPx{rep}")
    if not f:
        f.append("ok")
    return ", ".join(f)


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

    meds = {l: median_resid_norm(model, tok, l, device) for l in (13, 14)}
    print(f"meds: {meds}", flush=True)

    results = {}  # (prompt_tag, cfg_name) -> reply
    for tag, prompt in PROMPTS:
        for cfg_name, steers in CONFIGS:
            handles = install_hooks(model, meds, steers)
            try:
                reply = generate(model, tok, prompt, device)
            finally:
                for h in handles:
                    h.remove()
            results[(tag, cfg_name)] = reply
            print(f"done: [{tag}] x [{cfg_name}] -> {flags(reply)}", flush=True)

    lines = ["# Dose sweep: L14 N8949 +d, L13 N7956 -d",
             f"Model: {args.model}, greedy, max {experiment.MAX_NEW_TOKENS} new tokens\n",
             "## Summary table",
             "| config | " + " | ".join(t for t, _ in PROMPTS) + " |",
             "|" + "---|" * (len(PROMPTS) + 1)]
    for cfg_name, _ in CONFIGS:
        row = [flags(results[(tag, cfg_name)]) for tag, _ in PROMPTS]
        lines.append(f"| {cfg_name} | " + " | ".join(row) + " |")

    lines.append("\n## Outputs (truncated to 700 chars)\n")
    for tag, prompt in PROMPTS:
        lines.append(f"\n### Prompt [{tag}]: {prompt}")
        for cfg_name, _ in CONFIGS:
            reply = results[(tag, cfg_name)].strip()
            lines.append(f"\n#### {cfg_name}  [{flags(reply)}]\n\n{reply[:700]}\n")

    with open("sweep_results.md", "w") as fh:
        fh.write("\n".join(lines))
    print("wrote sweep_results.md", flush=True)


if __name__ == "__main__":
    main()
