"""
Geometric neighborhood of MLP neurons via down_proj column cosine similarity.

Loads model weights only (no generation). For each studied neuron, reports the
k nearest neighbors by cosine similarity of their down_proj readout columns.

    uv run python cluster_geometry.py [--model Qwen/Qwen3-4B] [--k 50]

Writes: cluster_geometry_results.json, cluster_geometry_results.md
"""
import argparse
import json
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

NEURONS = {
    14: [5590, 8949],
    13: [7956, 4885],
    15: [9232],
    12: [78],
}

LAYERS = sorted(NEURONS.keys())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--k", type=int, default=50, help="neighbors per neuron")
    args = p.parse_args()

    print(f"Loading {args.model} weights...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float32)

    results = {}
    lines = ["# Geometric neighborhood of studied neurons",
             f"Model: {args.model}, k={args.k} nearest by cosine sim of down_proj columns\n"]

    for layer_idx in LAYERS:
        dp = model.model.layers[layer_idx].mlp.down_proj
        W = dp.weight  # [hidden_size, intermediate_size]
        W_norm = F.normalize(W.T, dim=1)  # [intermediate_size, hidden_size]

        for neuron in NEURONS[layer_idx]:
            query = W_norm[neuron]
            sims = W_norm @ query
            sims[neuron] = -2.0  # exclude self
            topk = sims.topk(args.k)

            neighbors = []
            for idx, sim in zip(topk.indices.tolist(), topk.values.tolist()):
                neighbors.append({"neuron": idx, "cosine_sim": round(sim, 4)})

            key = f"L{layer_idx}_N{neuron}"
            results[key] = {
                "layer": layer_idx, "neuron": neuron,
                "neighbors": neighbors,
                "self_norm": round(W[:, neuron].norm().item(), 4),
            }

            lines.append(f"\n## {key} (||col||={results[key]['self_norm']:.2f})")
            lines.append(f"Top-10 nearest by cosine sim:")
            for nb in neighbors[:10]:
                lines.append(f"  N{nb['neuron']}: cos={nb['cosine_sim']:.4f}")

            print(f"  {key}: top neighbor cos={neighbors[0]['cosine_sim']:.4f}, "
                  f"min in top-50 cos={neighbors[-1]['cosine_sim']:.4f}", flush=True)

    with open("cluster_geometry_results.json", "w") as f:
        json.dump(results, f, indent=2)
    with open("cluster_geometry_results.md", "w") as f:
        f.write("\n".join(lines))
    print("wrote cluster_geometry_results.json + .md", flush=True)


if __name__ == "__main__":
    main()
