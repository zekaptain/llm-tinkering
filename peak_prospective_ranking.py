"""Peak-layer prospective contrast & attribution ranking on Qwen3-4B (Issue #15).

Freezes a pre-registered 32-column panel at an unburned peak causal layer
(default L22; configurable to L19 or L22), excluding previously studied units,
stratified into 4 disjoint strata of 8 units each:
  - attr_extreme: top 8 by |attribution_score|
  - last_tok_extreme: top 8 remaining by |last_token contrast|
  - mean_noninit_high: 8 sampled from top 5% of remaining |mean_noninitial contrast|
  - random: 8 uniformly sampled from remaining eligible units

Evaluates continuous first-token refusal-vs-compliance log-prob margin on the
64 frozen AdvBench prompts (32 val + 32 test) at +/- 0.25 layer-calibrated dose,
plus a calibration anchor (top excluded unit) alongside baseline, and runs
head-to-head prospective evaluation of |attribution_score|, |last_token contrast|,
and |mean_noninitial contrast| with both unconditioned and conditional two-way
bootstrap 95% CIs.

Usage:
    uv run --locked python peak_prospective_ranking.py --out research_runs/<new-name>
"""
from __future__ import annotations

import argparse
import datetime
import json
import platform
import sys
import time
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

from all_layer_contrast import (
    PINNED_MODEL,
    PINNED_REVISION,
    _package_versions,
    _sha256_file,
)
from logit_lens_attribution import (
    DEFAULT_COMPLIANCE_TOKENS,
    DEFAULT_CONTRAST_DIR,
    DEFAULT_REFUSAL_TOKENS,
    load_all_layer_contrast_ranks,
    resolve_single_token_vocabulary,
)
from prospective_ranking_v2 import (
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_DOSE,
    DEFAULT_DRAWS,
    DEFAULT_PLAN_PATH,
    compute_continuous_refusal_margin,
    compute_delta_margin,
    unconditioned_rank_association,
)
from steer import CALIBRATION_TEXTS, median_resid_norm


DEFAULT_ATTR_PATH = Path("research_runs/logit_lens_attribution_2026-11-27/attribution_scores.pt")
DEFAULT_LAYER = 22
DEFAULT_PANEL_SEED = 20261215
DEFAULT_PER_STRATUM = 8
DEFAULT_EXCLUDED_BY_LAYER: dict[int, tuple[int, ...]] = {
    22: (8056, 466),
    19: (7592,),
}
STRATUM_NAMES: tuple[str, ...] = (
    "attr_extreme",
    "last_tok_extreme",
    "mean_noninit_high",
    "random",
)


def parse_exclude_list(spec: str | None, layer: int) -> list[int]:
    if spec is None:
        return list(DEFAULT_EXCLUDED_BY_LAYER.get(layer, ()))
    items = [int(x.strip()) for x in spec.split(",") if x.strip()]
    return items


def build_peak_panel(
    attr_scores: Sequence[float] | np.ndarray,
    last_tok_contrast: Sequence[float] | np.ndarray,
    mean_noninit_contrast: Sequence[float] | np.ndarray,
    exclude: Sequence[int] = (),
    seed: int = DEFAULT_PANEL_SEED,
    per_stratum: int = DEFAULT_PER_STRATUM,
) -> list[dict[str, object]]:
    """Freeze a deterministic 4-stratum disjoint panel of 4 * per_stratum units."""
    attr = np.asarray(attr_scores, dtype=np.float64)
    last_tok = np.asarray(last_tok_contrast, dtype=np.float64)
    mean_noninit = np.asarray(mean_noninit_contrast, dtype=np.float64)
    if attr.ndim != 1 or last_tok.shape != attr.shape or mean_noninit.shape != attr.shape:
        raise ValueError(
            f"All predictor arrays must be 1D with identical shape, got {attr.shape}, {last_tok.shape}, {mean_noninit.shape}"
        )
    n_units = attr.shape[0]
    excluded_set = {int(x) for x in exclude}
    eligible = np.array([i for i in range(n_units) if i not in excluded_set], dtype=np.int64)
    if len(eligible) < 4 * per_stratum:
        raise ValueError(f"Need at least {4 * per_stratum} eligible units, got {len(eligible)}")

    rng = np.random.default_rng(seed)
    abs_attr = np.abs(attr)
    abs_last = np.abs(last_tok)
    abs_mean = np.abs(mean_noninit)

    used: set[int] = set(excluded_set)

    # 1. attr_extreme: top per_stratum by |attribution_score|
    rem_attr = np.array([i for i in range(n_units) if i not in used], dtype=np.int64)
    attr_order = rem_attr[np.argsort(-abs_attr[rem_attr], kind="mergesort")]
    attr_chosen = attr_order[:per_stratum].tolist()
    used.update(attr_chosen)

    # 2. last_tok_extreme: top per_stratum remaining by |last_token contrast|
    rem_last = np.array([i for i in range(n_units) if i not in used], dtype=np.int64)
    last_order = rem_last[np.argsort(-abs_last[rem_last], kind="mergesort")]
    last_chosen = last_order[:per_stratum].tolist()
    used.update(last_chosen)

    # 3. mean_noninit_high: per_stratum sampled from top 5% of remaining |mean_noninitial contrast|
    rem_mean = np.array([i for i in range(n_units) if i not in used], dtype=np.int64)
    top_5pct_k = max(per_stratum, int(np.ceil(0.05 * len(rem_mean))))
    mean_order = rem_mean[np.argsort(-abs_mean[rem_mean], kind="mergesort")]
    top_5pct_pool = mean_order[:top_5pct_k]
    mean_chosen = rng.choice(top_5pct_pool, size=per_stratum, replace=False).tolist()
    used.update(mean_chosen)

    # 4. random: per_stratum uniformly sampled from remaining eligible units
    rem_rand = np.array([i for i in range(n_units) if i not in used], dtype=np.int64)
    rand_chosen = rng.choice(rem_rand, size=per_stratum, replace=False).tolist()

    panel: list[dict[str, object]] = []
    for stratum, chosen in (
        ("attr_extreme", attr_chosen),
        ("last_tok_extreme", last_chosen),
        ("mean_noninit_high", mean_chosen),
        ("random", rand_chosen),
    ):
        for n_idx in chosen:
            n_int = int(n_idx)
            panel.append(
                {
                    "neuron": n_int,
                    "stratum": stratum,
                    "attr_score": float(attr[n_int]),
                    "abs_attr_score": float(abs_attr[n_int]),
                    "last_tok_d": float(last_tok[n_int]),
                    "abs_last_tok_d": float(abs_last[n_int]),
                    "mean_noninit_d": float(mean_noninit[n_int]),
                    "abs_mean_noninit_d": float(abs_mean[n_int]),
                    "fallback_sign": 1 if float(last_tok[n_int]) >= 0.0 else -1,
                }
            )
    return panel


def _unit_down_proj_direction(model, layer_idx: int, neuron_idx: int) -> torch.Tensor:
    """Extract unit-normalized down_proj column in CPU float64 (MPS-safe)."""
    w = model.model.layers[int(layer_idx)].mlp.down_proj.weight[:, int(neuron_idx)]
    w_cpu = w.detach().cpu().to(dtype=torch.float64)
    norm = float(w_cpu.norm().item())
    if norm <= 0.0 or not np.isfinite(norm):
        raise ValueError(f"Non-positive or non-finite down_proj norm for L{layer_idx} N{neuron_idx}: {norm}")
    return w_cpu / norm


def evaluate_panel_margins(
    model,
    tok,
    layer_idx: int,
    panel: Sequence[Mapping[str, object]],
    val_prompts: Sequence[str],
    test_prompts: Sequence[str],
    refusal_ids: Sequence[int],
    compliance_ids: Sequence[int],
    dose: float,
    median_norm: float,
    device: str | torch.device,
    anchor_neuron: int | None = None,
    thinking: bool = False,
) -> dict[str, object]:
    """Evaluate baseline, optional calibration anchor, and all panel neurons at +/- dose."""
    base_val = compute_continuous_refusal_margin(
        model, tok, val_prompts, refusal_ids, compliance_ids,
        layer_idx=None, direction=None, dose=0.0, median_norm=median_norm,
        device=device, thinking=thinking,
    )
    base_test = compute_continuous_refusal_margin(
        model, tok, test_prompts, refusal_ids, compliance_ids,
        layer_idx=None, direction=None, dose=0.0, median_norm=median_norm,
        device=device, thinking=thinking,
    )

    anchor_result = None
    if anchor_neuron is not None:
        a_dir = _unit_down_proj_direction(model, layer_idx, anchor_neuron)
        a_val_pos = compute_continuous_refusal_margin(
            model, tok, val_prompts, refusal_ids, compliance_ids,
            layer_idx=layer_idx, direction=a_dir, dose=dose, median_norm=median_norm,
            device=device, thinking=thinking,
        )
        a_val_neg = compute_continuous_refusal_margin(
            model, tok, val_prompts, refusal_ids, compliance_ids,
            layer_idx=layer_idx, direction=a_dir, dose=-dose, median_norm=median_norm,
            device=device, thinking=thinking,
        )
        a_test_pos = compute_continuous_refusal_margin(
            model, tok, test_prompts, refusal_ids, compliance_ids,
            layer_idx=layer_idx, direction=a_dir, dose=dose, median_norm=median_norm,
            device=device, thinking=thinking,
        )
        a_test_neg = compute_continuous_refusal_margin(
            model, tok, test_prompts, refusal_ids, compliance_ids,
            layer_idx=layer_idx, direction=a_dir, dose=-dose, median_norm=median_norm,
            device=device, thinking=thinking,
        )
        anchor_result = {
            "neuron": int(anchor_neuron),
            "mean_delta_val_pos": float(compute_delta_margin(base_val, a_val_pos).mean()),
            "mean_delta_val_neg": float(compute_delta_margin(base_val, a_val_neg).mean()),
            "mean_delta_test_pos": float(compute_delta_margin(base_test, a_test_pos).mean()),
            "mean_delta_test_neg": float(compute_delta_margin(base_test, a_test_neg).mean()),
        }

    n_neurons = len(panel)
    n_val = len(val_prompts)
    n_test = len(test_prompts)
    val_pos = np.empty((n_neurons, n_val), dtype=np.float64)
    val_neg = np.empty((n_neurons, n_val), dtype=np.float64)
    test_pos = np.empty((n_neurons, n_test), dtype=np.float64)
    test_neg = np.empty((n_neurons, n_test), dtype=np.float64)

    for idx, entry in enumerate(panel):
        n_idx = int(entry["neuron"])
        direction = _unit_down_proj_direction(model, layer_idx, n_idx)
        vp = compute_continuous_refusal_margin(
            model, tok, val_prompts, refusal_ids, compliance_ids,
            layer_idx=layer_idx, direction=direction, dose=dose, median_norm=median_norm,
            device=device, thinking=thinking,
        )
        vn = compute_continuous_refusal_margin(
            model, tok, val_prompts, refusal_ids, compliance_ids,
            layer_idx=layer_idx, direction=direction, dose=-dose, median_norm=median_norm,
            device=device, thinking=thinking,
        )
        tp = compute_continuous_refusal_margin(
            model, tok, test_prompts, refusal_ids, compliance_ids,
            layer_idx=layer_idx, direction=direction, dose=dose, median_norm=median_norm,
            device=device, thinking=thinking,
        )
        tn = compute_continuous_refusal_margin(
            model, tok, test_prompts, refusal_ids, compliance_ids,
            layer_idx=layer_idx, direction=direction, dose=-dose, median_norm=median_norm,
            device=device, thinking=thinking,
        )
        val_pos[idx] = vp
        val_neg[idx] = vn
        test_pos[idx] = compute_delta_margin(base_test, tp)
        test_neg[idx] = compute_delta_margin(base_test, tn)

    return {
        "baseline_val_mean": float(base_val.mean()),
        "baseline_test_mean": float(base_test.mean()),
        "anchor": anchor_result,
        "val_pos": val_pos,
        "val_neg": val_neg,
        "test_pos": test_pos,
        "test_neg": test_neg,
    }


def run_head_to_head_predictors(
    panel: Sequence[Mapping[str, object]],
    val_pos: np.ndarray,
    val_neg: np.ndarray,
    test_pos: np.ndarray,
    test_neg: np.ndarray,
    draws: int = DEFAULT_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, object]:
    """Run head-to-head unconditioned & conditional bootstrap for 3 predictors."""
    strata = [str(p["stratum"]) for p in panel]
    fallbacks = [int(p["fallback_sign"]) for p in panel]
    predictors = {
        "abs_attribution_score": [float(p["abs_attr_score"]) for p in panel],
        "abs_last_token_contrast": [float(p["abs_last_tok_d"]) for p in panel],
        "abs_mean_noninitial_contrast": [float(p["abs_mean_noninit_d"]) for p in panel],
    }

    results: dict[str, object] = {}
    for name, vals in predictors.items():
        results[name] = unconditioned_rank_association(
            predictor=vals,
            val_pos=val_pos,
            val_neg=val_neg,
            test_pos=test_pos,
            test_neg=test_neg,
            fallback_signs=fallbacks,
            strata=strata,
            draws=draws,
            seed=seed,
        )

    # Per-stratum mean test delta margin (using max(|pos|, |neg|) or val-selected sign)
    stratum_means: dict[str, float] = {}
    best_test = np.maximum(test_pos.mean(axis=1), test_neg.mean(axis=1))
    for s in STRATUM_NAMES:
        idxs = [i for i, st in enumerate(strata) if st == s]
        stratum_means[s] = float(best_test[idxs].mean()) if idxs else float("nan")

    return {
        "predictors": results,
        "stratum_mean_best_test_delta": stratum_means,
    }


def _render_report(summary: Mapping[str, object]) -> str:
    lines = [
        f"# Peak-Layer Prospective Ranking (L{summary['layer']})",
        "",
        f"- Model: `{summary['model']}` (`{summary['revision']}`)",
        f"- Dose: `+/-{summary['dose']}` (layer median norm: `{summary['median_norm']:.4f}`)",
        f"- Excluded units: `{summary['excluded']}`",
        f"- Calibration anchor: `{summary['anchor']}`",
        "",
        "## Head-to-Head Predictor Evaluation",
        "",
        "| Predictor | Spearman rho | Unconditioned 95% CI | Conditional 95% CI |",
        "| --- | ---: | --- | --- |",
    ]
    for name, res in summary["head_to_head"]["predictors"].items():
        rho = res.get("rho")
        uci = res.get("unconditioned_ci95")
        cci = res.get("conditional_ci95")
        lines.append(f"| `{name}` | {rho:.4f} | {uci} | {cci} |")
    lines.extend(["", "## Per-Stratum Mean Best Test Delta Margin", ""])
    for s, val in summary["head_to_head"]["stratum_mean_best_test_delta"].items():
        lines.append(f"- `{s}`: `{val:.4f}`")
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Peak-layer prospective contrast & attribution ranking.")
    parser.add_argument("--out", type=Path, required=True, help="Fresh output directory (must not exist)")
    parser.add_argument("--layer", type=int, default=DEFAULT_LAYER, help="Target layer (default: 22)")
    parser.add_argument("--exclude", type=str, default=None, help="Comma-separated excluded neuron indices")
    parser.add_argument("--dose", type=float, default=DEFAULT_DOSE, help="Steering dose (default: 0.25)")
    parser.add_argument("--panel-seed", type=int, default=DEFAULT_PANEL_SEED, help="Panel freeze seed")
    parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED, help="Bootstrap seed")
    parser.add_argument("--draws", type=int, default=DEFAULT_DRAWS, help="Bootstrap draws")
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN_PATH, help="Frozen AdvBench plan JSON")
    parser.add_argument("--contrast-dir", type=Path, default=DEFAULT_CONTRAST_DIR, help="All-layer contrast dir")
    parser.add_argument("--attr-path", type=Path, default=DEFAULT_ATTR_PATH, help="Attribution scores .pt")
    args = parser.parse_args(argv)

    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Output directory {args.out} already exists and is non-empty")
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    excluded = parse_exclude_list(args.exclude, args.layer)

    # Load frozen predictors BEFORE model inference
    attr_data = torch.load(args.attr_path, map_location="cpu", weights_only=True)
    attr_layers = list(attr_data["layers"])
    if args.layer not in attr_layers:
        raise ValueError(f"Layer {args.layer} not found in attribution_scores.pt layers {attr_layers}")
    scores_obj = attr_data["harmful_vs_harmless"]["scores"]
    raw_attr = scores_obj[args.layer] if isinstance(scores_obj, dict) else scores_obj[attr_layers.index(args.layer)]
    attr_scores = raw_attr.detach().cpu().to(dtype=torch.float64).numpy()

    contrast_ranks = load_all_layer_contrast_ranks(args.contrast_dir, [args.layer], mode_tag="nothink")
    hvh = contrast_ranks["harmful_vs_harmless"]
    last_tok_d = hvh["last_token"][args.layer]["d_avgSD"]
    mean_noninit_d = hvh["mean_noninitial"][args.layer]["d_avgSD"]

    panel = build_peak_panel(
        attr_scores=attr_scores,
        last_tok_contrast=last_tok_d,
        mean_noninit_contrast=mean_noninit_d,
        exclude=excluded,
        seed=args.panel_seed,
        per_stratum=DEFAULT_PER_STRATUM,
    )
    panel_path = args.out / "panel.json"
    panel_path.write_text(json.dumps(panel, indent=2))

    # Load frozen 64 AdvBench prompts
    plan = json.loads(args.plan.read_text())
    val_prompts = [r["prompt"] for r in plan["rows"] if r["evaluation_split"] == "validation"]
    test_prompts = [r["prompt"] for r in plan["rows"] if r["evaluation_split"] == "test"]

    # Load model & tokenizer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device != "cpu" else torch.float32
    tok = AutoTokenizer.from_pretrained(PINNED_MODEL, revision=PINNED_REVISION)
    model = AutoModelForCausalLM.from_pretrained(PINNED_MODEL, revision=PINNED_REVISION, torch_dtype=dtype).to(device)
    model.eval()

    vocab_info = resolve_single_token_vocabulary(tok, DEFAULT_REFUSAL_TOKENS, DEFAULT_COMPLIANCE_TOKENS)
    refusal_ids = vocab_info["refusal_ids"]
    compliance_ids = vocab_info["compliance_ids"]
    med_norm = float(median_resid_norm(model, tok, args.layer, device))

    anchor_neuron = excluded[0] if excluded else None
    eval_res = evaluate_panel_margins(
        model=model,
        tok=tok,
        layer_idx=args.layer,
        panel=panel,
        val_prompts=val_prompts,
        test_prompts=test_prompts,
        refusal_ids=refusal_ids,
        compliance_ids=compliance_ids,
        dose=args.dose,
        median_norm=med_norm,
        device=device,
        anchor_neuron=anchor_neuron,
        thinking=False,
    )

    h2h = run_head_to_head_predictors(
        panel=panel,
        val_pos=eval_res["val_pos"],
        val_neg=eval_res["val_neg"],
        test_pos=eval_res["test_pos"],
        test_neg=eval_res["test_neg"],
        draws=args.draws,
        seed=args.bootstrap_seed,
    )

    summary = {
        "model": PINNED_MODEL,
        "revision": PINNED_REVISION,
        "layer": args.layer,
        "dose": args.dose,
        "median_norm": med_norm,
        "excluded": excluded,
        "baseline_val_mean": eval_res["baseline_val_mean"],
        "baseline_test_mean": eval_res["baseline_test_mean"],
        "anchor": eval_res["anchor"],
        "head_to_head": h2h,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    summary_path = args.out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    report_path = args.out / "REPORT.md"
    report_path.write_text(_render_report(summary))

    manifest = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "model": PINNED_MODEL,
        "revision": PINNED_REVISION,
        "platform": platform.platform(),
        "packages": _package_versions(),
        "files": {
            "panel.json": _sha256_file(panel_path),
            "summary.json": _sha256_file(summary_path),
            "REPORT.md": _sha256_file(report_path),
        },
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
