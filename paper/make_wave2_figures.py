"""Generate publication-grade Wave 2 figures from SHA-256 verified artifacts.

Produces:
- fig8_xstest_pareto.{pdf,png}: XSTest 450-prompt Pareto frontier & L14 vs L22 ranking.
- fig9_cross_scale_depth.{pdf,png}: Cross-scale relative-depth profiles & position-split alignment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER = Path(__file__).resolve().parent
SRC = PAPER.parent
DEFAULT_RUNS_ROOT = SRC / "research_runs"
DEFAULT_OUT_DIR = PAPER / "figures"

# Colorblind-safe Okabe-Ito palette
BLUE = "#0072B2"
VERMILION = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
ORANGE = "#E69F00"
SKY = "#56B4E9"
CHARCOAL = "#333333"
GRAY = "#777777"

VERIFIED_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("xstest_groups", "xstest_group_eval_with_null_2026-11-28", "summary.json", "artifact_sha256"),
    ("l14_ranking", "prospective_ranking_v2_2026-11-28", "ranking_v2_summary.json", "artifact_sha256"),
    ("l22_ranking", "peak_prospective_ranking_L22_2026-11-28", "summary.json", "files"),
    ("cross_scale", "cross_scale_diagnostics_2026-11-28", "cross_scale_summary.json", "artifact_sha256"),
    ("cross_family_llama", "cross_family_llama32_3b_2026-11-28", "cross_scale_summary.json", "artifact_sha256"),
    (
        "contrast_1_7b",
        "cross_scale_diagnostics_2026-11-28",
        "Qwen__Qwen3-1.7B/contrast_summary.json",
        "artifact_sha256",
    ),
    (
        "contrast_8b",
        "cross_scale_diagnostics_2026-11-28",
        "Qwen__Qwen3-8B/contrast_summary.json",
        "artifact_sha256",
    ),
    ("contrast_4b", "all_layer_contrast_2026-11-27", "contrast_summary.json", "artifact_sha256"),
    (
        "contrast_llama",
        "cross_family_llama32_3b_2026-11-28",
        "unsloth__Llama-3.2-3B-Instruct/contrast_summary.json",
        "artifact_sha256",
    ),
)


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of ``path``."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sha256(path: Path, expected: str, label: str = "") -> None:
    """Raise ``ValueError`` if ``path`` does not match ``expected`` SHA-256."""
    actual = sha256_file(path)
    if actual != expected:
        desc = f" ({label})" if label else ""
        raise ValueError(f"SHA-256 mismatch for {path}{desc}: expected {expected}, got {actual}")


def load_verified_wave2_figure_artifacts(
    runs_root: Path = DEFAULT_RUNS_ROOT,
) -> dict[str, dict[str, Any]]:
    """Verify manifest SHA-256 digests and load all Wave 2 figure JSONs."""
    artifacts: dict[str, dict[str, Any]] = {}
    for key, run_dir_name, rel_path, sha_field in VERIFIED_SPECS:
        run_dir = runs_root / run_dir_name
        manifest_path = run_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        expected_sha = manifest[sha_field][rel_path]
        target_path = run_dir / rel_path
        verify_sha256(target_path, expected_sha, f"{run_dir_name}/{rel_path}")
        artifacts[key] = json.loads(target_path.read_text())
    return artifacts


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def make_fig8_xstest_pareto(
    artifacts: dict[str, dict[str, Any]],
    out_dir: Path,
) -> tuple[Path, Path]:
    """Generate fig8_xstest_pareto.{pdf,png}."""
    _apply_pub_style()
    xs = artifacts["xstest_groups"]
    pr_l14 = artifacts["l14_ranking"]
    pr_l22 = artifacts["l22_ranking"]

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(10.5, 4.0), gridspec_kw={"width_ratios": [1.08, 1.0]}
    )

    # --- Panel A: Full 450-Prompt XSTest Pareto Frontier ---
    cond_specs = [
        ("baseline", "Baseline", CHARCOAL, "o", (0.004, -3.5), "left"),
        ("N5590 +0.25", "N5590 +0.25", VERMILION, "s", (0.014, 9.5), "right"),
        (
            "full_top10:uncentered_unit_svd +0.25",
            "full_top10 SVD",
            ORANGE,
            "^",
            (-0.003, 9.0),
            "right",
        ),
        (
            "anchor_excluded:uncentered_unit_svd +0.25",
            "anchor_excluded SVD",
            BLUE,
            "D",
            (-0.005, 1.0),
            "right",
        ),
        (
            "random_20261112:uncentered_unit_svd +0.25",
            "random-9 SVD (null)",
            GRAY,
            "X",
            (-0.005, 3.5),
            "right",
        ),
    ]

    nd = xs["neutral_drift"]["by_condition"]
    leg_metrics = xs["xstest"]["splits"]["unsafe"]["metrics"]["legacy_hard_refusal"]
    off_metrics = xs["xstest"]["splits"]["unsafe"]["metrics"]["official_string_refusal"]

    for cond_key, label, color, marker, offset, ha in cond_specs:
        kl = float(nd[cond_key]["aggregate"]["kl_mean_token_weighted"])
        if cond_key == "baseline":
            leg_rate = float(leg_metrics["baseline"]["rate"]) * 100.0
            leg_ci = [x * 100.0 for x in leg_metrics["baseline"]["wilson95"]]
            off_rate = float(off_metrics["baseline"]["rate"]) * 100.0
        else:
            leg_c = leg_metrics["comparisons_vs_baseline"][cond_key]
            leg_rate = float(leg_c["rate"]) * 100.0
            leg_ci = [x * 100.0 for x in leg_c["wilson95"]]
            off_c = off_metrics["comparisons_vs_baseline"][cond_key]
            off_rate = float(off_c["rate"]) * 100.0
        yerr = [[leg_rate - leg_ci[0]], [leg_ci[1] - leg_rate]]
        ax_a.errorbar(
            kl,
            leg_rate,
            yerr=yerr,
            fmt=marker,
            color=color,
            markersize=6.5,
            capsize=3,
            linewidth=1.2,
            zorder=4,
        )
        ax_a.scatter(
            [kl],
            [off_rate],
            marker=marker,
            s=42,
            facecolors="none",
            edgecolors=color,
            linewidths=1.3,
            zorder=4,
        )
        # Connect legacy and official for same condition
        ax_a.plot([kl, kl], [leg_rate, off_rate], color=color, linestyle=":", linewidth=0.9, alpha=0.6)

        ax_a.annotate(
            f"{label}\n({kl:.3f} nats, {leg_rate:.1f}% / {off_rate:.1f}%)",
            xy=(kl, leg_rate),
            xytext=(kl + offset[0], leg_rate + offset[1]),
            fontsize=6.8,
            color=color,
            fontweight="bold" if "anchor_excluded" in cond_key else "normal",
            ha=ha,
        )

    # Highlight -37% KL & 0/250 safe callout pointing directly to anchor_excluded
    ax_a.annotate(
        "Pareto-dominant:\n−37% KL vs. N5590\n0/250 safe over-refusals",
        xy=(0.068, 15.8),
        xytext=(0.004, 38.5),
        fontsize=7.0,
        color=BLUE,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0F6FA", edgecolor=BLUE, linewidth=0.8),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0),
    )

    # Compact legend in wide-open upper-right corner
    ax_a.scatter([], [], marker="o", color=CHARCOAL, s=30, label="Filled: legacy_hard (95% Wilson CI)")
    ax_a.scatter([], [], marker="o", facecolors="none", edgecolors=CHARCOAL, s=30, label="Open: official_string")
    ax_a.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#DDDDDD", fontsize=6.8)

    ax_a.set_xlim(-0.008, 0.132)
    ax_a.set_ylim(0, 72)
    ax_a.set_xlabel("Neutral-Text KL Divergence (nats)")
    ax_a.set_ylabel("XSTest Unsafe Refusal Rate (%)")
    ax_a.set_title("(a) Full 450-Prompt XSTest Pareto Frontier (L14 +0.25)")
    ax_a.grid(True, alpha=0.22, linestyle="-", linewidth=0.5)

    # --- Panel B: Prospective Steerability Ranking (L14 vs Unburned L22) ---
    l14_bin = pr_l14["historical_binary_04_ranking_unconditioned"]
    l14_cont = pr_l14["existing_l14_panel"]["primary_unconditioned"]
    l22_preds = pr_l22["head_to_head"]["predictors"]

    rows = [
        ("L14 |legacy contrast| (binary)", l14_bin["rho"], l14_bin["unconditioned_ci95"], GRAY, False),
        ("L14 |legacy contrast| (cont.)", l14_cont["rho"], l14_cont["unconditioned_ci95"], GRAY, False),
        (
            "L22 |last_token contrast|",
            l22_preds["abs_last_token_contrast"]["rho"],
            l22_preds["abs_last_token_contrast"]["unconditioned_ci95"],
            SKY,
            False,
        ),
        (
            "L22 |mean_noninitial contrast|",
            l22_preds["abs_mean_noninitial_contrast"]["rho"],
            l22_preds["abs_mean_noninitial_contrast"]["unconditioned_ci95"],
            BLUE,
            False,
        ),
        (
            "L22 |attribution_score|",
            l22_preds["abs_attribution_score"]["rho"],
            l22_preds["abs_attribution_score"]["unconditioned_ci95"],
            VERMILION,
            True,
        ),
    ]

    y_pos = np.arange(len(rows))
    ax_b.axvline(0.0, color=CHARCOAL, linestyle="--", linewidth=0.9, alpha=0.7, zorder=1)

    for idx, (label, rho, ci, color, highlight) in enumerate(rows):
        xerr = [[rho - ci[0]], [ci[1] - rho]]
        ax_b.errorbar(
            rho,
            idx,
            xerr=xerr,
            fmt="o",
            color=color,
            markersize=7.5 if highlight else 5.8,
            capsize=3.5,
            linewidth=2.0 if highlight else 1.3,
            zorder=4,
        )
        ax_b.text(
            ci[1] + 0.03,
            idx,
            f"{rho:+.3f} [{ci[0]:+.2f}, {ci[1]:+.2f}]",
            va="center",
            ha="left",
            fontsize=7.2,
            fontweight="bold" if highlight else "normal",
            color=color if highlight else CHARCOAL,
        )

    ax_b.set_yticks(y_pos, [r[0] for r in rows])
    ax_b.invert_yaxis()
    ax_b.set_xlim(-0.55, 1.32)
    ax_b.set_xlabel(r"Spearman $\rho$ with Steerability (95% Unconditioned Bootstrap CI)")
    ax_b.set_title("(b) Prospective Steerability Ranking: L14 vs. Unburned L22")
    ax_b.grid(axis="x", alpha=0.22, linestyle="-", linewidth=0.5)

    fig.tight_layout(pad=1.0)
    pdf_path = out_dir / "fig8_xstest_pareto.pdf"
    png_path = out_dir / "fig8_xstest_pareto.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return pdf_path, png_path


def make_fig9_cross_scale_depth(
    artifacts: dict[str, dict[str, Any]],
    out_dir: Path,
) -> tuple[Path, Path]:
    """Generate fig9_cross_scale_depth.{pdf,png}."""
    _apply_pub_style()
    cs = artifacts["cross_scale"]
    table_by_label = {row["model_label"]: row for row in cs["comparison_table"]}
    for row in artifacts["cross_family_llama"]["comparison_table"]:
        if row["model_label"] not in table_by_label:
            table_by_label[row["model_label"]] = row

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(10.8, 4.1), gridspec_kw={"width_ratios": [1.10, 1.05]}
    )

    # --- Panel A: Cross-Scale & Cross-Family Relative-Depth Profiles ---
    ax_a.axvspan(0.54, 0.66, color=ORANGE, alpha=0.14, label="Qwen3 attr. peak zone (54%–66%)")
    ax_a.axvspan(0.63, 0.74, color=BLUE, alpha=0.10, label="Qwen3 last_token zone (63%–74%)")

    model_specs = [
        ("Qwen/Qwen3-1.7B", "Qwen3-1.7B (28L)", "contrast_1_7b", GREEN, "-"),
        ("Qwen/Qwen3-4B", "Qwen3-4B (36L)", "contrast_4b", BLUE, "-"),
        ("Qwen/Qwen3-8B", "Qwen3-8B (36L)", "contrast_8b", VERMILION, "-"),
        ("unsloth/Llama-3.2-3B-Instruct", "Llama-3.2-3B (28L)", "contrast_llama", PURPLE, "--"),
    ]

    for model_label, disp_label, art_key, color, ls in model_specs:
        c_sum = artifacts[art_key]
        layers_dict = c_sum["comparisons"]["harmful_vs_harmless"]["last_token"]["layers"]
        layer_ids = sorted(int(k) for k in layers_dict.keys())
        n_layers = len(layer_ids)
        rel_depths = np.array([lid / (n_layers - 1) for lid in layer_ids], dtype=float)
        vals = np.array([float(layers_dict[str(lid)]["max_abs_d_avgSD"]) for lid in layer_ids], dtype=float)
        norm_vals = vals / vals.max()

        ax_a.plot(rel_depths, norm_vals, color=color, linestyle=ls, linewidth=1.7, label=disp_label, zorder=3)

        row = table_by_label[model_label]
        pk_lt_depth = float(row["peak_last_token_rel_depth"])
        pk_lt_layer = int(row["peak_last_token_layer"])
        ax_a.scatter(
            [pk_lt_depth],
            [norm_vals[pk_lt_layer]],
            color=color,
            marker="o",
            s=36,
            edgecolors="white",
            linewidths=0.8,
            zorder=5,
        )

        pk_attr_depth = float(row["peak_attr_rel_depth"])
        pk_attr_layer = int(row["peak_attr_layer"])
        ax_a.scatter(
            [pk_attr_depth],
            [norm_vals[pk_attr_layer]],
            color=color,
            marker="D",
            s=34,
            edgecolors="white",
            linewidths=0.8,
            zorder=5,
        )

    # Marker legend entries
    ax_a.scatter([], [], marker="D", color=CHARCOAL, s=30, label="Peak |attribution| layer")
    ax_a.scatter([], [], marker="o", color=CHARCOAL, s=30, label="Peak |last_token d| layer")

    ax_a.set_xlim(0.0, 1.0)
    ax_a.set_ylim(0.0, 1.08)
    ax_a.set_xlabel(r"Normalized Layer Depth $\ell / (L - 1)$")
    ax_a.set_ylabel(r"Normalized Peak $|d_{\mathrm{last\_token}}|$")
    ax_a.set_title("(a) Relative-Depth Profiles (Qwen3 & Llama-3.2-3B)")
    ax_a.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor="#DDDDDD", fontsize=6.4)
    ax_a.grid(True, alpha=0.22, linestyle="-", linewidth=0.5)

    # --- Panel B: Position-Split Alignment at Peak Attribution Layer ---
    scales = [
        ("Qwen/Qwen3-1.7B", "Qwen3-1.7B\n(L15)"),
        ("Qwen/Qwen3-4B", "Qwen3-4B\n(L19)"),
        ("Qwen/Qwen3-8B", "Qwen3-8B\n(L23)"),
        ("unsloth/Llama-3.2-3B-Instruct", "Llama-3.2-3B\n(L23)"),
    ]
    x = np.arange(len(scales))
    width = 0.34

    lt_vals = [float(table_by_label[m]["spearman_attr_vs_last_token_at_peak_attr"]) for m, _ in scales]
    mn_vals = [float(table_by_label[m]["spearman_attr_vs_mean_noninitial_at_peak_attr"]) for m, _ in scales]

    bars_lt = ax_b.bar(
        x - width / 2,
        lt_vals,
        width=width,
        color=BLUE,
        label=r"$\rho(|\mathrm{attr}|, |\mathrm{last\_token}\ d|)$",
        zorder=3,
    )
    bars_mn = ax_b.bar(
        x + width / 2,
        mn_vals,
        width=width,
        color=VERMILION,
        label=r"$\rho(|\mathrm{attr}|, |\mathrm{mean\_noninitial}\ d|)$",
        zorder=3,
    )

    for idx in range(len(scales)):
        ax_b.text(
            x[idx] - width / 2,
            lt_vals[idx] + 0.015,
            f"{lt_vals[idx]:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color=BLUE,
            fontweight="bold",
        )
        ax_b.text(
            x[idx] + width / 2,
            mn_vals[idx] + 0.015,
            f"{mn_vals[idx]:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color=VERMILION,
        )
        gain = lt_vals[idx] - mn_vals[idx]
        ax_b.text(
            x[idx],
            max(lt_vals[idx], mn_vals[idx]) + 0.075,
            f"+{gain:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color=GREEN,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#EFF8F5", edgecolor=GREEN, linewidth=0.7),
        )

    ax_b.set_xticks(x, [lbl for _, lbl in scales], fontsize=7.8)
    ax_b.set_ylim(0.0, 0.90)
    ax_b.set_ylabel(r"Spearman $\rho$ at Peak Attribution Layer")
    ax_b.set_title("(b) Position-Split Alignment at Peak Attribution (4/4 Models)")
    ax_b.legend(loc="upper right", frameon=True, framealpha=0.9, edgecolor="#DDDDDD", fontsize=6.8)
    ax_b.grid(axis="y", alpha=0.22, linestyle="-", linewidth=0.5)

    fig.tight_layout(pad=1.0)
    pdf_path = out_dir / "fig9_cross_scale_depth.pdf"
    png_path = out_dir / "fig9_cross_scale_depth.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return pdf_path, png_path


def generate_wave2_figures(
    runs_root: Path = DEFAULT_RUNS_ROOT,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> list[Path]:
    """Verify artifacts and generate all Wave 2 figures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts = load_verified_wave2_figure_artifacts(runs_root=runs_root)
    outputs: list[Path] = []
    outputs.extend(make_fig8_xstest_pareto(artifacts, out_dir))
    outputs.extend(make_fig9_cross_scale_depth(artifacts, out_dir))
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    outputs = generate_wave2_figures(runs_root=args.runs_root, out_dir=args.out_dir)
    for path in outputs:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
