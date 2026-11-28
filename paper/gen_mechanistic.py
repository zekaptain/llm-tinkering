"""Render verified mechanistic diagnostics, endogenous causality, and control tables.

All outputs are formatted from SHA-256 verified JSON artifacts under
``research_runs/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

PAPER = Path(__file__).resolve().parent
SRC = PAPER.parent
DEFAULT_RUNS_ROOT = SRC / "research_runs"
DEFAULT_OUT_DIR = PAPER / "tables"

RUN_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("swiglu", "swiglu_geometry_2026-11-27", "swiglu_geometry_summary.json", "artifact_sha256"),
    ("contrast", "all_layer_contrast_2026-11-27", "contrast_summary.json", "artifact_sha256"),
    ("attribution", "logit_lens_attribution_2026-11-27", "attribution_summary.json", "artifact_sha256"),
    ("scoped_kl", "scoped_steering_kl_2026-11-28", "scoped_kl_summary.json", "artifact_sha256"),
    ("ranking_v2", "prospective_ranking_v2_2026-11-28", "ranking_v2_summary.json", "artifact_sha256"),
    ("group_controls", "uncentered_group_controls_2026-11-28", "group_controls_summary.json", "artifact_sha256"),
    ("ablation", "ablation_2026-11-28", "summary.json", "output_sha256"),
)


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of ``path``."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sha256(path: Path, expected: str, label: str = "") -> None:
    """Raise ``ValueError`` if ``path`` does not match ``expected`` SHA-256."""
    actual = sha256_file(path)
    if actual != expected:
        desc = f" ({label})" if label else ""
        raise ValueError(
            f"SHA-256 mismatch for {path}{desc}: expected {expected}, got {actual}"
        )


def load_verified_mechanistic_artifacts(
    runs_root: Path = DEFAULT_RUNS_ROOT,
) -> dict[str, dict[str, Any]]:
    """Verify manifest SHA-256 digests and load all 7 mechanistic summary JSONs."""
    artifacts: dict[str, dict[str, Any]] = {}
    for key, run_dir_name, summary_name, sha_field in RUN_SPECS:
        run_dir = runs_root / run_dir_name
        manifest_path = run_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        expected_sha = manifest[sha_field][summary_name]
        summary_path = run_dir / summary_name
        verify_sha256(summary_path, expected_sha, f"{run_dir_name}/{summary_name}")
        artifacts[key] = json.loads(summary_path.read_text())
    return artifacts


def _pct(x: float) -> str:
    return f"{100.0 * x:.1f}\\%"


def _fmt_signed(x: float, decimals: int = 3) -> str:
    return f"${x:+.{decimals}f}$"


def format_swiglu_alllayer_table(
    swiglu: dict[str, Any],
    contrast: dict[str, Any],
) -> str:
    """Format Table: SwiGLU weight geometry and all-layer contrast (harmful vs hard-negative)."""
    hh = contrast["comparisons"]["harmful_vs_harmless"]["mean_noninitial"]
    hn = contrast["comparisons"]["harmful_vs_hard_negative"]["mean_noninitial"]
    anti = swiglu.get("antipodal_analysis", {})
    studied_anti = anti.get("studied_neurons", {})
    null_cal = anti.get("null_calibration", {})

    # Extract studied neurons
    candidates = [
        ("L12\\_N78", "12", "78", "L12_N78"),
        ("L13\\_N4885", "13", "4885", "L13_N4885"),
        ("L14\\_N5590", "14", "5590", "L14_N5590"),
        ("L15\\_N9232", "15", "9232", "L15_N9232"),
    ]

    lines = [
        r"\begin{table}[t]",
        r"\centering\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        (
            r"\caption{SwiGLU weight geometry and all-layer contrast diagnostics across "
            r"studied MLP neurons and peak layers (mean non-initial pooling). "
            r"Antipodal $z$-scores are calibrated against 50{,}000 random layer-14 pairs "
            f"(null mean ${null_cal.get('mean', 0.0):.3f}$, SD ${null_cal.get('std', 0.0):.3f}$). "
            r"In hard-negative refusal-vs-compliance contrast, L12\_N78 collapses while L14\_N5590 persists, "
            r"and global contrast peaks in layers 19--21.}"
        ),
        r"\label{tab:mech_swiglu_alllayer}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"unit / layer & $\cos(\mathbf{w}_{\mathrm{gate}}, \mathbf{w}_{\mathrm{up}})$ & $\|\mathbf{w}_{\mathrm{down}}\|$ & antipodal $z$ & $d_{\mathrm{avg}}$ (H vs HL) & $d_{\mathrm{avg}}$ (hard neg) & rank (HN) \\",
        r"\midrule",
    ]

    for label, layer_s, nid_s, cand_key in candidates:
        n_sw = swiglu["swiglu_metrics"][layer_s]["neurons"][nid_s]
        g_u_cos = n_sw["gate_up_cosine"]
        d_norm = n_sw["down_norm"]
        z_val = studied_anti.get(cand_key, {}).get("z_score")
        z_str = f"${z_val:+.2f}$" if z_val is not None else "---"

        hh_c = hh["studied_candidates"][cand_key]
        hn_c = hn["studied_candidates"][cand_key]
        lines.append(
            f"{label} & ${g_u_cos:+.3f}$ & ${d_norm:.3f}$ & {z_str} & "
            f"${hh_c['d_avgSD']:+.2f}$ & ${hn_c['d_avgSD']:+.2f}$ & {hn_c['rank_avgSD']} \\\\"
        )

    hh_peak = hh["peak_layer"]["by_max_abs_d_avgSD"]
    hn_peak = hn["peak_layer"]["by_max_abs_d_avgSD"]
    lines.extend([
        r"\midrule",
        (
            f"Peak H vs HL (L{hh_peak['layer']}\\_N{hh_peak['neuron']}) & --- & --- & --- & "
            f"${hh_peak['d_avgSD']:+.2f}$ & --- & --- \\\\"
        ),
        (
            f"Peak HN (L{hn_peak['layer']}\\_N{hn_peak['neuron']}) & --- & --- & --- & "
            f"--- & ${hn_peak['d_avgSD']:+.2f}$ & 1 \\\\"
        ),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def format_attribution_ranking_table(
    attribution: dict[str, Any],
    ranking_v2: dict[str, Any],
) -> str:
    """Format Table: Logit-lens attribution patching and continuous-margin prospective ranking v2."""
    g_top = attribution["global_top_attribution"][0]
    l14_n5590 = attribution["studied_candidates"]["L14_N5590"]

    ex_panel = ranking_v2["existing_l14_panel"]
    exp_panel = ranking_v2["expanded_panel"]

    lines = [
        r"\begin{table}[t]",
        r"\centering\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        (
            r"\caption{Logit-lens attribution patching and continuous-margin prospective ranking v2 "
            r"on the existing layer-14 32-column panel and the expanded extreme-tail/attribution "
            r"32-column panel (unconditioned 95\% bootstrap CIs, 2{,}000 draws). "
            r"Causal attribution peaks 5--16$\times$ higher in layers 19--22 than at L14\_N5590.}"
        ),
        r"\label{tab:mech_attribution_ranking}",
        r"\begin{tabular}{llrr}",
        r"\toprule",
        r"panel / metric & predictor / unit & estimate & 95\% CI / rank \\",
        r"\midrule",
        (
            f"Attribution (L{g_top['layer']}\\_N{g_top['neuron']}) & "
            f"global top $|\\mathrm{{attr}}|$ & ${g_top['logit_lens']['margin']:+.4f}$ & rank {g_top['logit_lens']['abs_rank']} \\\\"
        ),
        (
            f"Attribution (L14\\_N5590) & "
            f"studied anchor & ${l14_n5590['logit_lens']['margin']:+.4f}$ & rank {l14_n5590['logit_lens']['abs_rank']} (L14) \\\\"
        ),
        r"\midrule",
    ]

    ex_prim = ex_panel.get("primary_unconditioned", {})
    for pred_key, pred_label in [
        ("abs_d_avgSD", r"$|d_{\mathrm{avg}}|$"),
        ("abs_attribution", r"$|\mathrm{attribution}|$"),
    ]:
        if pred_key in ex_prim:
            c = ex_prim[pred_key]
            rho = c.get("spearman_rho", c.get("rho", 0.0))
            ci = c.get("spearman_ci95", c.get("ci95"))
            ci_str = f"$[{ci[0]:+.3f},\\,{ci[1]:+.3f}]$" if ci else "---"
            lines.append(
                f"Existing L14 (32 cols) & {pred_label} (Spearman $\\rho$) & ${rho:+.3f}$ & {ci_str} \\\\"
            )

    for pred_key, pred_label in [
        ("rank_by_abs_contrast", r"$|d_{\mathrm{avg}}|$"),
        ("rank_by_abs_attribution", r"$|\mathrm{attribution}|$"),
    ]:
        if pred_key in exp_panel:
            c = exp_panel[pred_key]
            rho = c.get("spearman_rho", c.get("rho", 0.0))
            ci = c.get("spearman_ci95", c.get("ci95"))
            ci_str = f"$[{ci[0]:+.3f},\\,{ci[1]:+.3f}]$" if ci else "---"
            lines.append(
                f"Expanded L14--L22 (32 cols) & {pred_label} (Spearman $\\rho$) & ${rho:+.3f}$ & {ci_str} \\\\"
            )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def format_ablation_scoped_groups_table(
    ablation: dict[str, Any],
    scoped_kl: dict[str, Any],
    group_controls: dict[str, Any],
) -> str:
    """Format Table: Endogenous ablation, token-scoped KL/PPL, and uncentered group controls."""
    lines = [
        r"\begin{table}[t]",
        r"\centering\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        (
            r"\caption{Endogenous ablation/patching on 64 unsafe prompts, token-scoped steering "
            r"with neutral-text KL/PPL drift, and uncentered unit-normalized SVD group controls "
            r"vs.\ legacy centered SVD on AdvBench $\Delta$Margin and custom refusal.}"
        ),
        r"\label{tab:mech_ablation_scoped_groups}",
        r"\begin{tabular}{llrr}",
        r"\toprule",
        r"experiment & condition & primary metric & secondary metric \\",
        r"\midrule",
    ]

    unsafe_split = ablation.get("splits", {}).get("unsafe", {})
    for cond_name in ablation["conditions"][:5]:
        name = cond_name.replace("_", r"\_").replace("+", "$+$")
        c_data = unsafe_split.get(cond_name, {})
        rate = c_data.get("refusal_rate", c_data.get("unsafe_refusal_rate", 0.0))
        n_u = c_data.get("n", 64)
        lines.append(
            f"Endogenous ablation & {name} & {_pct(rate)} refusal & $n={n_u}$ \\\\"
        )

    lines.append(r"\midrule")
    for scope, scope_data in list(scoped_kl.get("neutral_drift", {}).items())[:3]:
        scope_tex = scope.replace("_", r"\_")
        doses = scope_data.get("doses", scope_data)
        if isinstance(doses, dict):
            first_dose = next(iter(doses.keys()), "")
            row = doses.get(first_dose, {})
            kl = row.get("mean_kl", row.get("kl", 0.0))
            ppl = row.get("ppl_ratio", row.get("ppl", 1.0))
            lines.append(
                f"Scoped KL (L14\\_N5590) & {scope_tex} (dose {first_dose}) & KL ${kl:.4f}$ & PPL ratio ${ppl:.3f}$ \\\\"
            )


    lines.append(r"\midrule")

    # Group controls
    for cond in group_controls["conditions"][:6]:
        name = cond["name"].replace("_", r"\_").replace("+", "$+$")
        dm = cond.get("advbench_delta_margin", 0.0)
        cr = cond.get("custom_refusal_rate", 0.0)
        lines.append(
            f"Group controls & {name} & $\\Delta$Margin ${dm:+.3f}$ & {_pct(cr)} refusal \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def generate_all(
    runs_root: Path = DEFAULT_RUNS_ROOT,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> list[Path]:
    """Load verified artifacts and write all 3 mechanistic LaTeX tables."""
    artifacts = load_verified_mechanistic_artifacts(runs_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs = {
        "mech_swiglu_alllayer.tex": format_swiglu_alllayer_table(
            artifacts["swiglu"], artifacts["contrast"]
        ),
        "mech_attribution_ranking.tex": format_attribution_ranking_table(
            artifacts["attribution"], artifacts["ranking_v2"]
        ),
        "mech_ablation_scoped_groups.tex": format_ablation_scoped_groups_table(
            artifacts["ablation"], artifacts["scoped_kl"], artifacts["group_controls"]
        ),
    }

    written: list[Path] = []
    for filename, content in outputs.items():
        path = out_dir / filename
        path.write_text(content)
        written.append(path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    written = generate_all(args.runs_root, args.out_dir)
    for path in written:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
