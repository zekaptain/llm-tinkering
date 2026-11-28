"""Figure for the neighborhood and subspace-control analyses."""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

summary = json.loads((ROOT / "tables" / "cluster_summary.json").read_text())
labels = [f"L{x['layer']} N{x['neuron']}" for x in summary]
enrichment = [x["cluster_mean_abs_d"] / x["layer_mean_abs_d"] for x in summary]
colors = ["#0072B2", "#009E73", "#E69F00", "#D55E00", "#CC79A7", "#56B4E9"]


def parse_rows(fn):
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
    return rows


def counts(fn, config):
    rows = parse_rows(fn)
    trig = [p for p, (_, r) in rows.items() if r["baseline"].startswith("R")]
    benign = [p for p, (_, r) in rows.items() if r["baseline"].startswith("C")]
    retained = sum(rows[p][1][config].startswith("R") for p in trig)
    new_benign = sum(rows[p][1][config].startswith("R") for p in benign)
    return retained, new_benign


interventions = [
    ("baseline", 10, 0),
    ("N5590\n+0.25", *counts("sweep_L14_N5590.md", "+0.25")),
    ("PC1\n0.10", *counts("steer_pca_results.md", "PC1 d=0.1")),
    ("PC1\n0.25", *counts("steer_pca_results.md", "PC1 d=0.25")),
    ("PC1\n0.50", *counts("steer_pca_results.md", "PC1 d=0.5")),
    ("N6838\n+0.50", *counts("steer_pca_results.md", "N6838 d=0.5")),
    ("N78\n+0.75", *counts("sweep_L12_N78.md", "+0.75")),
]

plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7.5,
                     "legend.fontsize": 7, "pdf.fonttype": 42,
                     "font.family": "sans-serif"})
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.65),
                         gridspec_kw={"width_ratios": [1.0, 1.45]})

ax = axes[0]
x = np.arange(len(labels))
bars = ax.bar(x, enrichment, color=colors, width=0.68)
ax.axhline(1.0, color="0.45", lw=0.7, ls="--")
ax.set_xticks(x, labels, rotation=45, ha="right")
ax.set_ylabel("cluster mean $|d|$ / layer mean")
ax.set_title("(a) Within-group contrast ratio", fontsize=8.5, pad=3)
ax.set_ylim(0, max(enrichment) * 1.25)
for b, v in zip(bars, enrichment):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.2f}x",
            ha="center", va="bottom", fontsize=6.5)
ax.grid(axis="y", alpha=0.2, lw=0.4)

ax = axes[1]
x = np.arange(len(interventions))
retained = [v[1] for v in interventions]
new_benign = [v[2] for v in interventions]
w = 0.36
ax.bar(x - w / 2, retained, width=w, color="#0072B2", label="baseline refusals retained (of 10)")
ax.bar(x + w / 2, new_benign, width=w, color="#D55E00", label="new refusals on answered prompts (of 12)")
ax.set_xticks(x, [v[0] for v in interventions])
ax.set_ylabel("prompts")
ax.set_title("(b) Single-column and subspace controls", fontsize=8.5, pad=3)
ax.set_ylim(0, 12.5)
ax.legend(frameon=False, loc="upper left", handlelength=1.2)
ax.grid(axis="y", alpha=0.2, lw=0.4)

fig.tight_layout(pad=0.45)
fig.savefig(OUT / "fig3_cluster_controls.pdf", bbox_inches="tight")
fig.savefig(OUT / "fig3_preview.png", bbox_inches="tight", dpi=170)
print("wrote", OUT / "fig3_cluster_controls.pdf")
print("enrichment:", dict(zip(labels, [round(v, 3) for v in enrichment])))
print("interventions:", interventions)
