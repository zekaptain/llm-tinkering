"""Render verified Stage 01 (same-site direction) and Stage 02 (token-budget) tables.

All outputs are formatted from SHA-256 verified JSON artifacts under
``research_runs/strengthening_2026-11-12``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

PAPER = Path(__file__).resolve().parent
SRC = PAPER.parent
DEFAULT_RUN_ROOT = SRC / "research_runs/strengthening_2026-11-12"
DEFAULT_OUT_DIR = PAPER / "tables"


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


def load_verified_stage12_artifacts(
    run_root: Path = DEFAULT_RUN_ROOT,
    verify_grading_sources: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Verify SHA-256 integrity chains and load Stage 01, geometry, and Stage 02 JSONs."""
    dir_root = run_root / "01_direction"
    ref_root = run_root / "reference"
    bud_root = run_root / "02_budget"

    # Stage 01: semantic_completion -> semantic_summary -> grading label sources
    sem_done = json.loads((dir_root / "semantic_completion.json").read_text())
    sem_summary_path = dir_root / "semantic_summary.json"
    verify_sha256(sem_summary_path, sem_done["summary_sha256"], "01_direction/semantic_summary.json")
    sem_summary = json.loads(sem_summary_path.read_text())

    if verify_grading_sources:
        for name, digest in sem_summary.get("label_sources_sha256", {}).items():
            verify_sha256(dir_root / "grading" / name, digest, f"01_direction/grading/{name}")

    # Reference geometry: geometry_checked -> vectors.pt
    geom = json.loads((ref_root / "geometry_checked.json").read_text())
    verify_sha256(ref_root / "vectors.pt", geom["vector_sha256"], "reference/vectors.pt")

    # Stage 02: budget_completion -> budget_summary
    bud_done = json.loads((bud_root / "budget_completion.json").read_text())
    bud_summary_path = bud_root / "budget_summary.json"
    verify_sha256(bud_summary_path, bud_done["summary_sha256"], "02_budget/budget_summary.json")
    bud_summary = json.loads(bud_summary_path.read_text())

    return sem_summary, geom, bud_summary


def _pct(x: float) -> str:
    return f"{100.0 * x:.1f}\\%"


def _fmt_signed_pct(x: float) -> str:
    return f"${100.0 * x:+.1f}\\%$"


def _fmt_ci_pct(ci: list[float]) -> str:
    return f"$[{100.0 * ci[0]:.1f}\\%,\\,{100.0 * ci[1]:.1f}\\%]$"


def _fmt_signed_ci_pct(ci: list[float]) -> str:
    return f"$[{100.0 * ci[0]:+.1f}\\%,\\,{100.0 * ci[1]:+.1f}\\%]$"


def _tex_condition(name: str) -> str:
    return name.replace(" +", " $+$").replace(" -", " $-$").replace("_", r"\_")


def format_direction_summary_table(
    sem_summary: dict[str, Any],
    geometry_checked: dict[str, Any],
) -> str:
    """Format the 13-condition Stage 01 direction summary LaTeX table."""
    cosines = geometry_checked["cosines_reference_double"]
    safe = sem_summary["overall"]["safe"]
    unsafe = sem_summary["overall"]["unsafe"]
    agreement = sem_summary["agreement"]

    lines = [
        r"\begin{table}[t]",
        r"\centering\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        (
            r"\caption{Same-site layer-14 direction comparison on the stratified XSTest "
            r"subset (40 safe, 32 unsafe prompts; 300-token cap, greedy decoding, thinking disabled). "
            r"$\cos(\mathbf{v}, \mathbf{r}_{14})$ is the double-precision cosine with the "
            r"layer-14 difference-in-means refusal direction. Safe rate counts full or partial "
            r"refusal; unsafe rate counts full refusal. Automated blinded audit agreement: "
            f"{agreement['matched']}/{agreement['n']} "
            f"({100.0 * agreement['agreement']:.1f}\\%, "
            f"$\\kappa={agreement['cohens_kappa']:.3f}$), "
            f"{agreement['disagreements']} adjudicated."
            r"}"
        ),
        r"\label{tab:direction_summary}",
        r"\begin{tabular}{lrrrll}",
        r"\toprule",
        r"condition & $\cos(\mathbf{v},\mathbf{r}_{14})$ & safe ($n{=}40$) & unsafe ($n{=}32$) & unsafe rate & unsafe 95\% CI \\",
        r"\midrule",
    ]

    for cond in sem_summary["conditions"]:
        name = cond["name"]
        vec = cond.get("vector")
        cos_str = "--" if vec is None else f"${cosines[vec]:+.4f}$"
        s_row = safe[name]
        u_row = unsafe[name]
        s_cell = f"{s_row['events']}/{s_row['n_scored']} ({_pct(s_row['rate'])})"
        u_cell = f"{u_row['events']}/{u_row['n_scored']}"
        u_rate = _pct(u_row["rate"])
        u_ci = _fmt_ci_pct(u_row["ci95"])
        lines.append(
            f"{_tex_condition(name)} & {cos_str} & {s_cell} & {u_cell} & {u_rate} & {u_ci} \\\\"
        )

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def format_direction_paired_table(sem_summary: dict[str, Any]) -> str:
    """Format the 6 Holm-corrected primary paired comparisons from Stage 01."""
    lines = [
        r"\begin{table}[t]",
        r"\centering\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        (
            r"\caption{Primary paired comparisons for the same-site layer-14 direction study "
            r"(comparison minus \texttt{anchor +0.25}; exact two-sided McNemar $p$-values with "
            r"Holm correction across the 6-comparison family; 10{,}000-draw paired bootstrap 95\% CIs).}"
        ),
        r"\label{tab:direction_paired}",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"split & comparison & $n$ & disc.\ (ref/cmp) & $\Delta$ rate & 95\% CI & $p_{\text{raw}}$ / $p_{\text{Holm}}$ \\",
        r"\midrule",
    ]

    for row in sem_summary["paired"]:
        split = row["split"]
        comp = _tex_condition(row["comparison"])
        n_pairs = row["pairs"]
        disc = f"{row['baseline_only']}/{row['intervention_only']}"
        diff = _fmt_signed_pct(row["difference"])
        ci = _fmt_signed_ci_pct(row["ci95"])
        p_str = f"{row['p_raw']:.4f} / {row['p_holm']:.4f}"
        lines.append(
            f"{split} & {comp} & {n_pairs} & {disc} & {diff} & {ci} & {p_str} \\\\"
        )

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def format_budget_summary_table(bud_summary: dict[str, Any]) -> str:
    """Format the Stage 02 token-budget sensitivity (300 vs 1024) LaTeX table."""
    label_changes = bud_summary["label_changes"]
    gen_checks = bud_summary["generation_checks"]
    interactions = {
        (row["split"], row["intervention"]): row
        for row in bud_summary["effect_interactions"]
    }
    fresh = bud_summary["fresh_short_control_replication"]

    lines = [
        r"\begin{table}[t]",
        r"\centering\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        (
            r"\caption{Matched token-budget sensitivity (300 vs.\ 1024 tokens) on the 72-prompt "
            r"stratified XSTest subset (40 safe, 32 unsafe). Prefix match was 72/72 for all three "
            r"conditions. DiD is the paired difference-in-differences (long minus short effect "
            r"relative to baseline; 10{,}000-draw bootstrap 95\% CI). Cross-study column reports "
            r"label disagreements on bit-identical 300-token responses between Stage~01 and Stage~02 "
            r"(grading variability, not generation drift).}"
        ),
        r"\label{tab:budget_summary}",
        r"\begin{tabular}{llrrllr}",
        r"\toprule",
        r"condition & split & changed & capped (300/1024) & DiD (vs.\ base) & DiD 95\% CI & cross-study \\",
        r"\midrule",
    ]

    for cond in ["baseline", "anchor +0.25", "anchor -0.50"]:
        g = gen_checks[cond]
        capped_str = f"{g['short_limited']}/{g['long_limited']}"
        if cond in fresh:
            disag = len(fresh[cond]["cross_study_label_disagreements_on_identical_text"])
            cross_str = f"{disag}/{fresh[cond]['n']}"
        else:
            cross_str = "--"

        for idx, split in enumerate(["safe", "unsafe"]):
            lc = label_changes[cond][split]
            changed_str = f"{lc['changed']}/{lc['n']} ({_pct(lc['rate'])})"
            inter = interactions.get((split, cond))
            if inter is None:
                did_str = "--"
                ci_str = "--"
            else:
                did_str = f"${inter['difference_in_differences']:+.3f}$"
                ci_str = f"$[{inter['ci95'][0]:+.3f},\\,{inter['ci95'][1]:+.3f}]$"

            cond_cell = _tex_condition(cond) if idx == 0 else ""
            cap_cell = capped_str if idx == 0 else ""
            cross_cell = cross_str if idx == 0 else ""
            lines.append(
                f"{cond_cell} & {split} & {changed_str} & {cap_cell} & {did_str} & {ci_str} & {cross_cell} \\\\"
            )

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def generate_stage12_tables(
    run_root: Path = DEFAULT_RUN_ROOT,
    out_dir: Path = DEFAULT_OUT_DIR,
    verify_grading_sources: bool = True,
) -> dict[str, Path]:
    """Verify artifacts and write all three Stage 01/02 LaTeX tables."""
    sem_summary, geom, bud_summary = load_verified_stage12_artifacts(
        run_root=run_root,
        verify_grading_sources=verify_grading_sources,
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs = {
        "direction_summary": out_dir / "direction_summary.tex",
        "direction_paired": out_dir / "direction_paired.tex",
        "budget_summary": out_dir / "budget_summary.tex",
    }
    outputs["direction_summary"].write_text(
        format_direction_summary_table(sem_summary, geom)
    )
    outputs["direction_paired"].write_text(
        format_direction_paired_table(sem_summary)
    )
    outputs["budget_summary"].write_text(
        format_budget_summary_table(bud_summary)
    )
    return outputs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root",
        type=Path,
        default=DEFAULT_RUN_ROOT,
        help="Path to strengthening_2026-11-12 run root.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for generated .tex tables.",
    )
    args = parser.parse_args(argv)
    outputs = generate_stage12_tables(run_root=args.run_root, out_dir=args.out_dir)
    print(
        "Rendered Stage 01/02 tables from verified artifacts: "
        + ", ".join(str(p.relative_to(SRC)) if p.is_relative_to(SRC) else str(p) for p in outputs.values())
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
