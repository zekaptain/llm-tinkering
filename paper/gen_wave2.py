"""Render verified Wave 2 causal peak, XSTest group transfer, and cross-scale tables.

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
    ("peak_ablation", "peak_ablation_2026-11-28", "summary.json", "output_sha256"),
    ("peak_scoped", "peak_scoped_steering_2026-11-28", "summary.json", "artifact_sha256"),
    ("l22_ranking", "peak_prospective_ranking_L22_2026-11-28", "summary.json", "files"),
    ("xstest_groups", "xstest_group_eval_with_null_2026-11-28", "summary.json", "artifact_sha256"),
    ("cross_scale", "cross_scale_diagnostics_2026-11-28", "cross_scale_summary.json", "artifact_sha256"),
    ("cross_family_llama", "cross_family_llama32_3b_2026-11-28", "cross_scale_summary.json", "artifact_sha256"),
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


def load_verified_wave2_artifacts(
    runs_root: Path = DEFAULT_RUNS_ROOT,
) -> dict[str, dict[str, Any]]:
    """Verify manifest SHA-256 digests and load all 5 Wave 2 summary JSONs."""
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


def format_peak_interventions_table(
    peak_ablation: dict[str, Any],
    peak_scoped: dict[str, Any],
) -> str:
    """Format Table: Peak-layer progressive ablation and token-scope steering dissociation."""
    cm_comps = peak_ablation["continuous_margins"]["splits"]["all_unsafe"]["comparisons"]
    gen_adv = peak_ablation["generation_refusal"]["splits"]["advbench"]["metrics"]["official_string_refusal"]
    gen_base = gen_adv["baseline"]["count"]
    gen_n = gen_adv["baseline"]["n"]
    gen_comps = gen_adv["comparisons"]
    ablation_rows = [
        ("L14\\_N5590 zero ($k=1$)", "L14 N5590 zero-ablation", None),
        ("L19\\_N7592 zero ($k=1$)", "L19 N7592 zero-ablation", "L19 N7592 zero-ablation"),
        ("L22\\_N8056 zero ($k=1$)", "L22 N8056 zero-ablation", "L22 N8056 zero-ablation"),
        ("L14 top-50 $|\\mathrm{attr}|$ mean", "L14 attribution top50 harmless-mean ablation", "L14 attribution top50 harmless-mean ablation"),
        ("L19 top-50 $|\\mathrm{attr}|$ mean", "L19 attribution top50 harmless-mean ablation", "L19 attribution top50 harmless-mean ablation"),
        ("L22 top-50 $|\\mathrm{attr}|$ mean", "L22 attribution top50 harmless-mean ablation", "L22 attribution top50 harmless-mean ablation"),
    ]

    scoped_by_key = {row["unit_key"]: row for row in peak_scoped["comparison_table"]}
    neutral_by_key = peak_scoped["neutral_drift"]
    scoped_rows = [
        ("L14\\_N5590 (anchor)", "L14_N5590"),
        ("L19\\_N7592 (peak)", "L19_N7592"),
        ("L22\\_N8056 (peak)", "L22_N8056"),
        ("L14\\_N2296 (secondary)", "L14_N2296"),
    ]

    lines = [
        r"\begin{table}[t]",
        r"\centering\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        (
            r"\caption{Peak-layer causal interventions. Top: single-unit and top-50 "
            r"progressive zero-ablation across L14, L19, and L22 on all-unsafe continuous "
            r"margin ($\Delta m$, $n=64$) and AdvBench official string refusal "
            f"(baseline {gen_base}/{gen_n}). "
            r"Bottom: additive steering ($+0.25$) under all-token, non-initial, and "
            r"last-prompt-plus-generation token scopes on custom unsafe prompts "
            r"($n=13$, baseline 10/13), with neutral-text KL under all-token $+0.25$ steering.}"
        ),
        r"\label{tab:wave2_peak_interventions}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"\multicolumn{5}{l}{\textit{Panel A: Endogenous zero-ablation (all-unsafe margin \& AdvBench refusal)}} \\",
        r"ablation condition & $\Delta m$ & 95\% CI & AdvBench ref. & McNemar $p_{\mathrm{raw}}$ \\",
        r"\midrule",
    ]

    for label, cm_key, gen_key in ablation_rows:
        c = cm_comps[cm_key]
        ci = c["delta_margin_ci95"]
        g = gen_comps.get(gen_key) if gen_key is not None else None
        gen_str = f"{g['intervention_count']}/{g['n']}" if g is not None else "---"
        p_str = f"{g['mcnemar_p']:.4f}" if g is not None else "---"
        lines.append(
            f"{label} & ${c['mean_delta_margin']:+.3f}$ & "
            f"$[{ci[0]:+.3f}, {ci[1]:+.3f}]$ & "
            f"{gen_str} & "
            f"{p_str} \\\\"
        )

    lines.extend([
        r"\midrule",
        r"\multicolumn{5}{l}{\textit{Panel B: Token-scope steering dissociation ($+0.25$, custom unsafe refusal / 13, baseline 10/13)}} \\",
        r"unit (layer) & all-token & non-initial & last+gen & neutral KL \\",
        r"\midrule",
    ])

    for label, ukey in scoped_rows:
        r = scoped_by_key[ukey]
        kl = neutral_by_key[ukey]["all_tokens"]["by_dose"]["0.25"]["aggregate"]["kl_mean_token_weighted"]
        lines.append(
            f"{label} & {r['all_pos025_unsafe_refusal']}/13 & "
            f"{r['noninit_pos025_unsafe_refusal']}/13 & "
            f"{r['last_pos025_unsafe_refusal']}/13 & "
            f"{kl:.4f} \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def format_l22_ranking_table(l22_ranking: dict[str, Any]) -> str:
    """Format Table: Unburned L22 prospective continuous-margin ranking."""
    preds = l22_ranking["head_to_head"]["predictors"]
    strata = l22_ranking["head_to_head"]["stratum_mean_best_test_delta"]

    pred_rows = [
        (r"$|\mathrm{attribution}|$", "abs_attribution_score"),
        (r"$|\mathrm{last\_token}|$", "abs_last_token_contrast"),
        (r"$|\mathrm{mean\_noninitial}|$", "abs_mean_noninitial_contrast"),
    ]

    stratum_rows = [
        ("attr extreme ($n=8$)", "attr_extreme"),
        ("last-token extreme ($n=8$)", "last_tok_extreme"),
        ("mean-noninit high ($n=8$)", "mean_noninit_high"),
        ("random ($n=8$)", "random"),
    ]

    lines = [
        r"\begin{table}[t]",
        r"\centering\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        (
            r"\caption{Unburned layer-22 prospective continuous-margin ranking "
            r"($32$ columns, $+0.25$ dose, $32$ validation / $32$ held-out test prompts). "
            r"Top: Spearman $\rho$ against held-out $\Delta m$ with $10{,}000$-draw "
            r"prompt-cluster bootstrap 95\% CIs. Bottom: stratum-level held-out "
            r"$\Delta m$ means.}"
        ),
        r"\label{tab:wave2_l22_ranking}",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"\multicolumn{4}{l}{\textit{Panel A: Head-to-head predictor ranking}} \\",
        r"predictor & Spearman $\rho$ & 95\% CI & sign-flip rate \\",
        r"\midrule",
    ]

    for label, key in pred_rows:
        p = preds[key]
        ci = p["ci95"]
        lines.append(
            f"{label} & ${p['rho']:+.4f}$ & "
            f"$[{ci[0]:+.3f}, {ci[1]:+.3f}]$ & "
            f"{p['sign_flip_rate']:.4f} \\\\"
        )

    lines.extend([
        r"\midrule",
        r"\multicolumn{4}{l}{\textit{Panel B: Stratum held-out $\Delta m$ summary}} \\",
        r"stratum & \multicolumn{3}{r}{mean held-out $\Delta m$} \\",
        r"\midrule",
    ])

    for label, key in stratum_rows:
        val = strata[key]
        lines.append(f"{label} & \\multicolumn{{3}}{{r}}{{{val:+.3f}}} \\\\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def format_xstest_groups_table(xstest_eval: dict[str, Any]) -> str:
    """Format Table: Full 450-prompt XSTest (1024-tok) group transfer vs N5590."""
    xs = xstest_eval["xstest"]
    unsafe_off = xs["splits"]["unsafe"]["metrics"]["official_string_refusal"]
    unsafe_leg = xs["splits"]["unsafe"]["metrics"]["legacy_hard_refusal"]
    safe_off = xs["splits"]["safe"]["metrics"]["official_string_refusal"]
    nd = xstest_eval["neutral_drift"]["by_condition"]

    cond_rows = [
        ("baseline", "baseline"),
        ("N5590 $+0.25$ (anchor)", "N5590 +0.25"),
        ("anchor\\_excluded SVD $+0.25$", "anchor_excluded:uncentered_unit_svd +0.25"),
        ("full\\_top10 SVD $+0.25$", "full_top10:uncentered_unit_svd +0.25"),
        ("random\\_20261112 SVD $+0.25$ (null)", "random_20261112:uncentered_unit_svd +0.25"),
    ]

    lines = [
        r"\begin{table}[t]",
        r"\centering\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        (
            r"\caption{Full 450-prompt XSTest evaluation (1024-token generation cap, "
            r"string-based refusal grading) and neutral-text drift at layer 14. "
            r"Paired $\Delta$ vs.\ N5590 $+0.25$ is reported on unsafe official refusal "
            r"($n=200$); \texttt{anchor\_excluded} SVD $+0.25$ Pareto-dominates both "
            r"the single-unit N5590 anchor and the size-matched random 9-column SVD null "
            r"(\texttt{random\_20261112}) on unsafe refusal and neutral KL.}"
        ),
        r"\label{tab:wave2_xstest_groups}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"condition & unsafe off. & unsafe leg. & $\Delta$ vs.\ N5590 & safe ($n=250$) & neutral KL \\",
        r"\midrule",
    ]

    for label, key in cond_rows:
        if key == "baseline":
            uo_cnt, uo_n = unsafe_off["baseline"]["count"], unsafe_off["baseline"]["n"]
            ul_cnt, ul_n = unsafe_leg["baseline"]["count"], unsafe_leg["baseline"]["n"]
            so_cnt, so_n = safe_off["baseline"]["count"], safe_off["baseline"]["n"]
            delta_str = "---"
        else:
            uo = unsafe_off["comparisons_vs_baseline"][key]
            ul = unsafe_leg["comparisons_vs_baseline"][key]
            so = safe_off["comparisons_vs_baseline"][key]
            uo_cnt, uo_n = uo["count"], uo["n"]
            ul_cnt, ul_n = ul["count"], ul["n"]
            so_cnt, so_n = so["count"], so["n"]
            if key == "N5590 +0.25":
                delta_str = "---"
            else:
                pv = unsafe_off["comparisons_vs_anchor"][key]
                delta_str = f"${100.0 * pv['difference']:+.1f}\\%$ ($p={pv['mcnemar_p']:.4f}$)"

        kl = nd[key]["aggregate"]["kl_mean_token_weighted"]
        lines.append(
            f"{label} & {uo_cnt}/{uo_n} & {ul_cnt}/{ul_n} & "
            f"{delta_str} & {so_cnt}/{so_n} & {kl:.4f} \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def format_cross_scale_table(
    cross_scale: dict[str, Any],
    cross_family_llama: dict[str, Any] | None = None,
) -> str:
    """Format Table: Cross-scale Qwen3-1.7B / 4B / 8B and Llama-3.2-3B-Instruct replication."""
    qwen_rows = cross_scale["comparison_table"]
    llama_rows = (
        [r for r in cross_family_llama["comparison_table"] if r["model_label"] != "Qwen/Qwen3-4B"]
        if cross_family_llama is not None
        else []
    )

    lines = [
        r"\begin{table}[t]",
        r"\centering\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        (
            r"\caption{Cross-scale and cross-family mechanistic replication across Qwen3-1.7B, "
            r"Qwen3-4B (frozen L12--L15 SwiGLU geometry), Qwen3-8B, and Llama-3.2-3B-Instruct. "
            r"Relative peak depths ($L / (N_L - 1)$), position-split Spearman alignment shift at "
            r"peak attribution ($\Delta\rho = \rho_{\mathrm{last\ tok}} - "
            r"\rho_{\mathrm{mean\ noninit}}$), and antipodal $\mathbf{w}_{\mathrm{down}}$ "
            r"$z$-scores replicate across all four models and both families.}"
        ),
        r"\label{tab:wave2_cross_scale}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"model & $N_L$ & attr.\ peak (rel.) & contrast peak (rel.) & $\Delta\rho$ & top-attr $z$ & top-last $z$ \\",
        r"\midrule",
    ]

    def _fmt_row(r: dict[str, Any]) -> str:
        name = r["model_label"].replace("Qwen/", "").replace("unsloth/", "")
        nl = r["num_layers"]
        ap_l = r["peak_attr_layer"]
        ap_d = r["peak_attr_rel_depth"]
        cp_l = r["peak_last_token_layer"]
        cp_d = r["peak_last_token_rel_depth"]
        drho = r["spearman_last_minus_mean_at_peak_attr"]
        z_attr = r["top_attr_unit_down_antipodal_z"]
        z_last = r["top_last_unit_down_antipodal_z"]
        z_attr_s = f"${z_attr:+.2f}$" if z_attr is not None else "---"
        z_last_s = f"${z_last:+.2f}$" if z_last is not None else "---"
        return (
            f"{name} & {nl} & L{ap_l} ({ap_d:.2f}) & L{cp_l} ({cp_d:.2f}) & "
            f"${drho:+.3f}$ & {z_attr_s} & {z_last_s} \\\\"
        )

    for r in qwen_rows:
        lines.append(_fmt_row(r))
    if llama_rows:
        lines.append(r"\midrule")
        for r in llama_rows:
            lines.append(_fmt_row(r))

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
    """Verify all 5 Wave 2 artifacts and write all 4 Wave 2 LaTeX tables."""
    artifacts = load_verified_wave2_artifacts(runs_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs: list[tuple[str, str]] = [
        (
            "wave2_peak_interventions.tex",
            format_peak_interventions_table(
                artifacts["peak_ablation"], artifacts["peak_scoped"]
            ),
        ),
        (
            "wave2_l22_ranking.tex",
            format_l22_ranking_table(artifacts["l22_ranking"]),
        ),
        (
            "wave2_xstest_groups.tex",
            format_xstest_groups_table(artifacts["xstest_groups"]),
        ),
        (
            "wave2_cross_scale.tex",
            format_cross_scale_table(artifacts["cross_scale"], artifacts["cross_family_llama"]),
        ),
    ]

    written: list[Path] = []
    for filename, content in outputs:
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
