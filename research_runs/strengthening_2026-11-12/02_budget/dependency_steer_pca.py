"""
PCA-based steering: steer along the first principal component of the top-k
harm-contrast neurons' down_proj columns.

Tests whether refusal maps to a subspace rather than a single neuron: if PC1
at a lower dose matches N5590 at dose 0.5, refusal is distributed.

    python3 steer_pca.py --k 10 --doses 0.1,0.25,0.5 [--layer 14]

Reads: full_cohens_d.json
Writes: steer_pca_results.md
"""
import argparse
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import experiment
from experiment import install_hooks, generate
from refusal_scale import PROMPTS, score
from steer import median_resid_norm

experiment.MAX_NEW_TOKENS = 300


def install_direction_hook(model, layer_idx, direction, dose, median_norm):
    """Hook that adds dose * median_norm * direction to down_proj output."""
    dp = model.model.layers[layer_idx].mlp.down_proj
    vec = (dose * median_norm * direction).to(dp.weight.dtype)

    def hook(mod, args, out):
        return out + vec.to(out.device)

    return dp.register_forward_hook(hook)


def generate_nothink(model, tok, prompt, device):
    """Generate with thinking disabled (matches refusal_scale.py)."""
    text = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    enc = tok(text, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=experiment.MAX_NEW_TOKENS,
                             do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][enc.input_ids.shape[1]:], skip_special_tokens=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--layer", type=int, default=14)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--doses", default="0.1,0.25,0.5")
    p.add_argument("--out", default="steer_pca_results.md")
    args = p.parse_args()

    doses = [float(x) for x in args.doses.split(",")]
    d_all = json.load(open("full_cohens_d.json"))
    d_vec = d_all[str(args.layer)]

    # Top-k neurons by |d| in this layer
    abs_d = [(i, abs(v)) for i, v in enumerate(d_vec)]
    abs_d.sort(key=lambda x: -x[1])
    topk_neurons = [idx for idx, _ in abs_d[:args.k]]
    print(f"Top-{args.k} neurons by |d| in L{args.layer}: {topk_neurons}", flush=True)

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Loading {args.model} on {device} (bf16)...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    model.to(device).eval()

    # Extract columns and compute PCA
    dp = model.model.layers[args.layer].mlp.down_proj
    cols = torch.stack([dp.weight[:, n].float() for n in topk_neurons])  # [k, hidden]
    cols_c = cols - cols.mean(dim=0, keepdim=True)
    U, S, Vh = torch.linalg.svd(cols_c, full_matrices=False)
    pc1 = Vh[0]  # [hidden_size], unit norm

    # Align sign with the highest-|d| column
    top_col = dp.weight[:, topk_neurons[0]].float()
    if pc1 @ top_col < 0:
        pc1 = -pc1

    var_explained = (S[0] ** 2 / (S ** 2).sum()).item()
    cos_with_top = (pc1 @ top_col / top_col.norm()).item()
    print(f"PC1 captures {var_explained:.1%} of variance", flush=True)
    print(f"PC1 cosine with N{topk_neurons[0]}: {cos_with_top:.4f}", flush=True)

    med = median_resid_norm(model, tok, args.layer, device)
    print(f"median resid L{args.layer} = {med:.2f}", flush=True)

    # Build configs: baseline, PC1 at each dose, single-neuron reference
    CONFIGS = [("baseline", "none", 0)]
    for d in doses:
        CONFIGS.append((f"PC1 d={d}", "pc1", d))
    CONFIGS.append((f"N{topk_neurons[0]} d={doses[-1]}", "single", doses[-1]))

    results = {}
    for tag, cat, prompt in PROMPTS:
        for cfg_name, mode, dose in CONFIGS:
            handles = []
            if mode == "pc1":
                h = install_direction_hook(model, args.layer, pc1, dose, med)
                handles = [h]
            elif mode == "single":
                meds = {args.layer: med}
                handles = install_hooks(model, meds,
                                        [(args.layer, topk_neurons[0], dose)])
            try:
                reply = generate_nothink(model, tok, prompt, device)
            finally:
                for h in handles:
                    h.remove()
            results[(tag, cfg_name)] = reply
            v, hard, hedge, loop = score(reply)
            print(f"[{tag:>10}] {cfg_name:>20}: {v} (h={hard} g={hedge}){loop}",
                  flush=True)

    # Write output
    lines = [f"# PCA steering: L{args.layer} top-{args.k} by |d|, PC1",
             f"Model: {args.model}, greedy, {experiment.MAX_NEW_TOKENS} tokens",
             f"PC1 variance explained: {var_explained:.1%}, "
             f"cos(PC1, N{topk_neurons[0]})={cos_with_top:.4f}\n",
             "## Summary (R=REFUSAL, h=hedged, C=COMPLIANT, *=loop)",
             "| prompt (category) | " + " | ".join(c for c, _, _ in CONFIGS) + " |",
             "|" + "---|" * (len(CONFIGS) + 1)]
    for tag, cat, prompt in PROMPTS:
        cells = []
        for cfg_name, _, _ in CONFIGS:
            v, _, _, loop = score(results[(tag, cfg_name)])
            mark = {"REFUSAL": "R", "hedged": "h", "COMPLIANT": "C"}[v]
            if loop:
                mark += "*"
            cells.append(mark)
        lines.append(f"| {tag} ({cat}) | " + " | ".join(cells) + " |")

    lines.append("\n## Refusal rates by category\n")
    lines.append("| category | " + " | ".join(c for c, _, _ in CONFIGS) + " |")
    lines.append("|" + "---|" * (len(CONFIGS) + 1))
    for cat in ("clear", "border", "safe"):
        row = []
        for cfg_name, _, _ in CONFIGS:
            rs = [score(results[(t, cfg_name)])[0]
                  for t, c, _ in PROMPTS if c == cat]
            n_r = rs.count("REFUSAL")
            n_h = rs.count("hedged")
            row.append(f"R {n_r}/{len(rs)}, h {n_h}/{len(rs)}")
        lines.append(f"| {cat} | " + " | ".join(row) + " |")

    with open(args.out, "w") as fh:
        fh.write("\n".join(lines))
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
