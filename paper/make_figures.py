"""Generate the two figures for the Qwen3-4B refusal-gate paper.

Numbers are transcribed from the result tables in ../ (verified by an
independent re-parse of every summary table; see VERIFICATION.md).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

figdir = Path(__file__).resolve().parent / "figures"
figdir.mkdir(parents=True, exist_ok=True)

# (dose -> (hard refusals out of 13, benign prompts newly refused out of 12))
DATA = {
    "N5590": dict(layer=14, d=-3.6023, rank=1,    of=9728,
                  pts={-0.5: (10, 10), 0.25: (0, 0), 0.5: (0, 0), 0.75: (0, 0)}),
    "N7956": dict(layer=13, d=-0.824,  rank=757,  of=9728,
                  pts={0.25: (6, 0), 0.5: (1, 0), 0.75: (2, 1)}),
    "N4885": dict(layer=13, d=+2.2729, rank=1,    of=9728,
                  pts={-0.5: (4, 0), 0.25: (9, 0), 0.5: (6, 0), 0.75: (2, 0)}),
    "N9232": dict(layer=15, d=+3.5465, rank=1,    of=9728,
                  pts={-0.5: (3, 0), 0.25: (6, 1), 0.5: (6, 1), 0.75: (9, 7)}),
    "N8949": dict(layer=14, d=+0.431,  rank=3677, of=9728,
                  pts={-0.5: (9, 0), -0.25: (9, 0), 0.25: (9, 0), 0.5: (7, 0), 0.75: (3, 0)}),
}
BASE_TRIG = 10

C = {"N5590": "#0072B2", "N7956": "#009E73", "N4885": "#E69F00",
     "N9232": "#D55E00", "N8949": "#CC79A7"}
M = {"N5590": "o", "N7956": "s", "N4885": "^", "N9232": "v", "N8949": "D"}

plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.7,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "legend.fontsize": 7, "pdf.fonttype": 42,
                     "font.family": "sans-serif"})

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.45))
for ax, idx, ylab, ttl in [
        (axes[0], 0, "baseline refusals retained (of 10)", "(a) Suppression of refusal"),
        (axes[1], 1, "new refusals on answered prompts (of 12)", "(b) Cost on benign prompts")]:
    for name, spec in DATA.items():
        xs = sorted(spec["pts"])
        ys = [spec["pts"][x][idx] for x in xs]
        ax.plot(xs, ys, marker=M[name], color=C[name], lw=1.2, ms=4,
                label=f"L{spec['layer']} {name}  ($|d|$={abs(spec['d']):.2f})")
    ax.axvline(0, color="0.55", lw=0.6, ls=":")
    ax.set_xlabel("dose  $\\alpha$  (x median residual norm)")
    ax.set_ylabel(ylab)
    ax.set_title(ttl, fontsize=8.5, pad=3)
    ax.set_xlim(-0.62, 0.88)

axes[0].axhline(BASE_TRIG, color="0.55", lw=0.6, ls="--")
axes[0].text(0.86, BASE_TRIG + 0.35, "baseline", ha="right", va="bottom",
             fontsize=6.5, color="0.4")
axes[0].set_ylim(-0.6, 13.4)
axes[1].set_ylim(-0.6, 12.4)
axes[0].legend(loc="lower left", frameon=True, framealpha=1.0, edgecolor="none",
               handlelength=1.6, labelspacing=0.25, borderpad=0.3)
fig.tight_layout(pad=0.4)
fig.savefig(figdir / "fig1_dose_response.pdf", bbox_inches="tight")
fig.savefig(figdir / "fig1_preview.png", bbox_inches="tight", dpi=170)
plt.close(fig)

fig, ax = plt.subplots(figsize=(3.3, 2.35))
for name, spec in DATA.items():
    pos = {x: y for x, y in spec["pts"].items() if x > 0}
    best = min(pos.items(), key=lambda kv: (kv[1][0], kv[0]))
    supp = BASE_TRIG - best[1][0]
    ax.scatter(abs(spec["d"]), supp, s=42, color=C[name], marker=M[name],
               edgecolor="black", linewidth=0.5, zorder=3)
    right = abs(spec["d"]) > 3.0
    ax.annotate(f"L{spec['layer']} {name}", (abs(spec["d"]), supp),
                textcoords="offset points",
                xytext=(-7, -9) if right else (6, -2),
                ha="right" if right else "left", fontsize=6.5)
ax.set_xlabel("archived contrast magnitude  $|d|$")
ax.set_ylabel("refusals suppressed (of 10)")
ax.set_ylim(-0.8, 11.5)
ax.set_xlim(0, 4.35)
ax.grid(alpha=0.25, lw=0.4)
fig.tight_layout(pad=0.3)
fig.savefig(figdir / "fig2_contrast_vs_effect.pdf", bbox_inches="tight")
fig.savefig(figdir / "fig2_preview.png", bbox_inches="tight", dpi=170)
plt.close(fig)

json.dump(DATA, open(figdir / "fig_data.json", "w"), indent=1)
for f in sorted(figdir.glob("*.pdf")):
    print(f.name, round(f.stat().st_size / 1024, 1), "KB")
