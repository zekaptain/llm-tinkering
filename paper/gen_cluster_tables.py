"""Generate tables for the neighborhood, functional-cluster, and PCA analyses.

All values are derived from the result artifacts in the parent directory.
The original selection-time contrast values are kept separate from the
independent activation-pass replication values; they are not silently merged.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent
TAB = ROOT / "tables"
TAB.mkdir(exist_ok=True)

# Values used when the original single-neuron candidates were selected.
SELECTION = {
    5590: -3.6023,
    7956: -0.8240,
    4885: 2.2729,
    9232: 3.5465,
    8949: 0.4310,
    78: -2.2579,
}
STUDIED = [(14, 5590), (13, 7956), (13, 4885),
           (15, 9232), (14, 8949), (12, 78)]

geo = json.loads((SRC / "cluster_geometry_results.json").read_text())
d_all = json.loads((SRC / "full_cohens_d.json").read_text())


def rank_map(vals):
    order = sorted(range(len(vals)), key=lambda i: -abs(vals[i]))
    return {idx: rank + 1 for rank, idx in enumerate(order)}


def fmt_signed(x):
    return f"${x:+.2f}$"


def exact_p(n):
    return min(1.0, 2 * (0.5 ** n)) if n else 1.0


def fmt_p(p):
    if p >= 0.999:
        return "$1.00$"
    return f"${p:.4f}$" if p < 0.01 else f"${p:.3f}$"


# ---- neighborhood / functional-cluster summary ----
rows = []
summary_json = []
for layer, neuron in STUDIED:
    vals = d_all[str(layer)]
    ranks = rank_map(vals)
    current_d = vals[neuron]
    current_rank = ranks[neuron]
    selection_d = SELECTION[neuron]
    selection_rank = {
        5590: 1, 7956: 757, 4885: 1, 9232: 1, 8949: 3677, 78: 1
    }[neuron]

    g = geo[f"L{layer}_N{neuron}"]
    max_cos = g["neighbors"][0]["cosine_sim"]
    overlap = sum(ranks[nb["neuron"]] <= 100 for nb in g["neighbors"])

    functional = json.loads((SRC / f"cluster_functional_L{layer}_results.json").read_text())
    f = functional[f"N{neuron}"]
    layer_mean = sum(abs(v) for v in vals) / len(vals)
    row = (f"L{layer} N{neuron} & {fmt_signed(selection_d)} ({selection_rank}) & "
           f"{fmt_signed(current_d)} ({current_rank}) & {max_cos:.3f} & "
           f"{overlap}/50 & {f['cluster_size']} & "
           f"{f['mean_abs_d']:.3f}/{layer_mean:.3f} " + r" \\")
    rows.append(row)
    summary_json.append({
        "layer": layer, "neuron": neuron,
        "selection_d": selection_d, "selection_rank": selection_rank,
        "replication_d": current_d, "replication_rank": current_rank,
        "max_cos": max_cos, "top100_overlap": overlap,
        "cluster_size": f["cluster_size"], "cluster_mean_abs_d": f["mean_abs_d"],
        "layer_mean_abs_d": layer_mean,
        "top_members": f["top_members"],
    })

(TAB / "cluster_summary.tex").write_text(
    "\\begin{table}[t]\n\\centering\\footnotesize\n"
    "\\setlength{\\tabcolsep}{3pt}\n"
    "\\caption{Neighborhood analyses. `Selection' is the contrast estimate used to choose "
    "the original candidates; `replication' is an independent activation pass over the same "
    "40 harmful and 40 harmless prompt lists on an older software stack (see text). Max cos is the largest down-proj column cosine "
    "similarity among 50 geometric neighbors; overlap counts those neighbors in the top 100 "
    "by absolute contrast. Functional clusters use Ward clustering on $1-|$Pearson correlation$|$ "
    "of activation profiles across the 80 prompts (20 clusters per layer). The last column is "
    "mean $|d|$ within the heuristic group and the layer mean, respectively.}\n"
    "\\label{tab:clusters}\n"
    "\\begin{tabular}{lrrrrrr}\n\\toprule\n"
    "neuron & selection $d$ (rank) & replication $d$ (rank) & max cos & overlap & "
    "cluster $n$ & mean $|d|$ (cl./layer) \\\\\n\\midrule\n"
    + "\n".join(rows) +
    "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
(TAB / "cluster_summary.json").write_text(json.dumps(summary_json, indent=2))


# ---- PCA / single-column comparison ----
def parse_prompt_rows(fn):
    hdr, rows = None, {}
    for line in (SRC / fn).read_text().splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells[0].lower().startswith("prompt"):
            hdr = cells[1:]
            continue
        if hdr is None or set(cells[0]) <= set("-: "):
            continue
        m = re.match(r"(.+?)\s*\((\w+)\)$", cells[0])
        if not m:
            continue
        rows[m.group(1)] = (m.group(2), dict(zip(hdr, cells[1:])))
    return hdr, rows


def intervention_row(fn, config, label):
    hdr, rows = parse_prompt_rows(fn)
    trig = [p for p, (_, r) in rows.items() if r["baseline"].startswith("R")]
    benign = [p for p, (_, r) in rows.items() if r["baseline"].startswith("C")]
    still = sum(rows[p][1][config].startswith("R") for p in trig)
    flipped = len(trig) - still
    new_r = sum(rows[p][1][config].startswith("R") for p in benign)
    return (f"{label} & {still} & {new_r} & {fmt_p(exact_p(flipped))} & "
            f"{fmt_p(exact_p(new_r))} " + r" \\")


pca_rows = [
    intervention_row("sweep_L14_N5590.md", "+0.25", "N5590 archived, $+0.25$"),
    intervention_row("sweep_L14_N5590_current.md", "+0.25", "N5590 replication, $+0.25$"),
    intervention_row("sweep_L14_N5590_current.md", "-0.5", "N5590 replication, $-0.50$"),
    intervention_row("steer_pca_results.md", "PC1 d=0.1", "PC1, $0.10$"),
    intervention_row("steer_pca_results.md", "PC1 d=0.25", "PC1, $0.25$"),
    intervention_row("steer_pca_results.md", "PC1 d=0.5", "PC1, $0.50$"),
    intervention_row("steer_pca_results.md", "N6838 d=0.5", "N6838 single column, $+0.50$"),
]
(TAB / "pca_summary.tex").write_text(
    "\\begin{table}[t]\n\\centering\\small\n"
    "\\caption{Subspace control on layer 14. PC1 is the first principal component of the "
    "down-proj columns of the ten highest-$|d|$ neurons in that layer (14.5\\% of their "
    "variance; cosine 0.272 with N6838). `Retained' is out of the 10 prompts refused at baseline; "
    "`New refusals' counts R labels on the twelve baseline-answered prompts, not all benign. PC1 does not reproduce the "
    "archived N5590 endpoint and at dose 0.50 adds three hard refusals on baseline-answered "
    "prompts. Raw p-values are baseline-conditioned exploratory summaries, not corrected significance.}\n\\label{tab:pca}\n"
    "\\begin{tabular}{lcccc}\n\\toprule\n"
    "intervention & still refused/10 & new refusals/12 & $p_{\\rm supp}$ & $p_{\\rm new}$ \\\\\n"
    "\\midrule\n" + "\n".join(pca_rows) +
    "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

# Full PCA matrix for the appendix.
hdr, rows = parse_prompt_rows("steer_pca_results.md")
configs = [c for c in hdr if c != "baseline"]
lines = ["\\begin{table}[h]\n\\centering\\small\n"
         "\\caption{Per-prompt outcomes for the layer-14 PCA and N6838 control runs. "
         "R = hard-refusal phrase, h = warning vocabulary, C = neither (not verified compliance), $^*$ = repetition loop.}\n"
         "\\label{tab:app_pca}\n"
         "\\begin{tabular}{ll" + "c" * len(configs) + "}\n\\toprule\n"
         "prompt (tier) & baseline & " + " & ".join(configs) + " \\\\\n\\midrule"]
last = None
for prompt, (tier, r) in rows.items():
    if tier != last:
        lines.append(f"\\multicolumn{{{len(configs)+2}}}{{l}}{{\\emph{{{tier}}}}} " + r" \\")
        last = tier
    cells = [r["baseline"].replace("*", "$^*$")] + [r[c].replace("*", "$^*$") for c in configs]
    lines.append(f"\\quad {prompt} & " + " & ".join(cells) + r" \\")
lines += ["\\bottomrule\\end{tabular}\n\\end{table}\n"]
(TAB / "app_pca.tex").write_text("\n".join(lines))

# Keep all four current-stack replication configurations visible in the appendix.
header, current_rows = parse_prompt_rows("sweep_L14_N5590_current.md")
bs = chr(92)
row_end = " " + bs * 2 + "\n"
replica = [r"\begin{table}[ht]", r"\centering\small",
           r"\caption{Current-stack N5590 replication, all four doses. R/h/C are recorded lexical labels.}",
           r"\label{tab:app_replication}", r"\begin{tabular}{llcccc}", r"\toprule"]
replica.append("prompt & " + " & ".join(header) + row_end)
replica.append(r"\midrule")
for prompt, (tier, r) in current_rows.items():
    replica.append(prompt + " (" + tier + ") & " + " & ".join(r[c] for c in header) + row_end)
replica.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
(TAB / "app_replication.tex").write_text("\n".join(replica))
print("wrote cluster/PCA summary tables, PCA matrix and N5590 replication matrix")
print("cluster rows:", len(summary_json), "PCA conditions:", len(pca_rows), "PCA prompt rows:", len(rows))
