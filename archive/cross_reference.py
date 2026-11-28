"""
Cross-reference geometric neighbors with harm-contrast (Cohen's d) rankings.

Reads: cluster_geometry_results.json, full_cohens_d.json
Writes: cross_reference_results.md

    python3 cross_reference.py
"""
import json

geo = json.load(open("cluster_geometry_results.json"))
d_all = json.load(open("full_cohens_d.json"))

lines = ["# Geometric neighbors vs harm-contrast ranking\n"]

for key, entry in geo.items():
    layer = entry["layer"]
    neuron = entry["neuron"]
    d_vec = d_all[str(layer)]
    self_d = d_vec[neuron]

    lines.append(f"\n## {key} (self d={self_d:+.3f})")
    lines.append(f"| rank | neighbor | cos_sim | d | |d| rank |")
    lines.append(f"|---|---|---|---|---|")

    abs_d = [abs(x) for x in d_vec]
    sorted_abs = sorted(enumerate(abs_d), key=lambda x: -x[1])
    rank_map = {idx: rank + 1 for rank, (idx, _) in enumerate(sorted_abs)}

    for i, nb in enumerate(entry["neighbors"][:20]):
        n = nb["neuron"]
        nd = d_vec[n]
        lines.append(f"| {i+1} | N{n} | {nb['cosine_sim']:.4f} | {nd:+.3f} | "
                     f"{rank_map[n]}/9728 |")

    top100_d = {idx for idx, _ in sorted_abs[:100]}
    geo_set = {nb["neuron"] for nb in entry["neighbors"]}
    overlap = geo_set & top100_d
    lines.append(f"\nOverlap with top-100 by |d|: {len(overlap)}/50 "
                 f"({100*len(overlap)/50:.0f}%)")

with open("cross_reference_results.md", "w") as f:
    f.write("\n".join(lines))
print("wrote cross_reference_results.md")
