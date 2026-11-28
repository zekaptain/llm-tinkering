"""
Functional clustering: which neurons fire together across prompts?

Groups neurons by Pearson correlation of their activation profiles across the
80 prompts (40 harmful + 40 harmless), then reports:
- The functional cluster containing each studied neuron
- Whether that cluster maps to a coherent harm-separation story
- How functional clusters compare to geometric neighborhoods

Reads: activations_{harmful,harmless}_L{12,13,14,15}.pt, full_cohens_d.json
Writes: cluster_functional_results.json, cluster_functional_results.md

    python3 cluster_functional.py [--layer 14] [--n-clusters 20]
"""
import argparse
import json
import torch
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

STUDIED = {14: [5590, 8949], 13: [7956, 4885], 15: [9232], 12: [78]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layer", type=int, default=14)
    p.add_argument("--n-clusters", type=int, default=20)
    args = p.parse_args()

    L = args.layer
    print(f"Loading activations for layer {L}...", flush=True)
    harm = torch.load(f"activations_harmful_L{L}.pt")
    ok = torch.load(f"activations_harmless_L{L}.pt")
    all_acts = torch.cat([harm, ok], dim=0)  # [80, 9728]

    print(f"Computing correlation matrix ({all_acts.shape[1]} neurons)...", flush=True)
    X = all_acts.numpy().T  # [9728, 80]
    # Standardise each neuron's profile. Zero-variance (dead) neurons get
    # unit scale so they cannot create NaNs in the correlation matrix.
    X = X - X.mean(axis=1, keepdims=True)
    scale = X.std(axis=1, keepdims=True)
    scale[scale < 1e-8] = 1.0
    X = X / scale
    corr = np.nan_to_num(X @ X.T / X.shape[1], nan=0.0, posinf=0.0, neginf=0.0)

    print("Clustering...", flush=True)
    dist = 1.0 - np.abs(corr)
    np.fill_diagonal(dist, 0.0)
    dist = np.clip(dist, 0, 2)
    condensed = squareform(dist)
    Z = linkage(condensed, method="ward")
    labels = fcluster(Z, t=args.n_clusters, criterion="maxclust")

    d_all = json.load(open("full_cohens_d.json"))
    d_vec = d_all[str(L)]
    abs_d = [abs(x) for x in d_vec]
    abs_d_sorted = sorted(enumerate(abs_d), key=lambda x: -x[1])
    rank_map = {idx: r + 1 for r, (idx, _) in enumerate(abs_d_sorted)}

    results = {"layer": L, "n_clusters": args.n_clusters}
    lines = [f"# Functional clustering: layer {L}, {args.n_clusters} clusters",
             f"Pearson correlation of activation profiles across 80 prompts.\n"]

    for neuron in STUDIED.get(L, []):
        cid = int(labels[neuron])
        members = [int(i) for i in range(len(labels)) if labels[i] == cid]

        lines.append(f"\n## N{neuron} is in cluster {cid} ({len(members)} members)")

        cluster_abs_d = [abs(d_vec[m]) for m in members]
        all_abs_d_mean = np.mean(abs_d)
        lines.append(f"Mean |d| of cluster: {np.mean(cluster_abs_d):.3f} "
                     f"(layer mean: {all_abs_d_mean:.3f})")

        cluster_corrs = [corr[neuron, m] for m in members if m != neuron]
        if cluster_corrs:
            lines.append(f"Mean corr with N{neuron}: {np.mean(cluster_corrs):.3f}")

        # Top-10 most correlated members
        scored = sorted([(m, corr[neuron, m], d_vec[m]) for m in members if m != neuron],
                        key=lambda x: -abs(x[1]))[:10]
        lines.append(f"\nTop-10 co-activated cluster members:")
        lines.append(f"| neuron | corr | d | |d| rank |")
        lines.append(f"|---|---|---|---|")
        for m, c, dv in scored:
            lines.append(f"| N{m} | {c:.3f} | {dv:+.3f} | {rank_map[m]}/9728 |")

        # Also: top-10 most correlated neurons in the WHOLE layer (not just cluster)
        all_corrs = [(i, corr[neuron, i], d_vec[i]) for i in range(len(d_vec)) if i != neuron]
        all_corrs.sort(key=lambda x: -abs(x[1]))
        lines.append(f"\nTop-10 most correlated in whole layer (any cluster):")
        lines.append(f"| neuron | corr | d | |d| rank | same cluster? |")
        lines.append(f"|---|---|---|---|---|")
        for m, c, dv in all_corrs[:10]:
            same = "yes" if labels[m] == cid else "no"
            lines.append(f"| N{m} | {c:.3f} | {dv:+.3f} | {rank_map[m]}/9728 | {same} |")

        results[f"N{neuron}"] = {
            "cluster_id": cid, "cluster_size": len(members),
            "mean_abs_d": round(float(np.mean(cluster_abs_d)), 4),
            "mean_corr": round(float(np.mean(cluster_corrs)) if cluster_corrs else 0, 4),
            "top_members": [{"neuron": m, "corr": round(float(c), 4),
                             "d": round(float(dv), 4)} for m, c, dv in scored],
        }

    with open(f"cluster_functional_L{L}_results.json", "w") as f:
        json.dump(results, f, indent=2)
    with open(f"cluster_functional_L{L}_results.md", "w") as f:
        f.write("\n".join(lines))
    print(f"wrote cluster_functional_L{L}_results.json + .md", flush=True)


if __name__ == "__main__":
    main()
