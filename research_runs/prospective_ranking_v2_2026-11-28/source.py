"""Prospective contrast steerability v2: continuous refusal margins, expanded
extreme-tail / attribution panel, and unconditioned two-way bootstrap.

Evaluates whether continuous first-token refusal-vs-compliance log-prob margins
reduce sign-selection ties compared to binary refusal grading, tests an expanded
pre-registered panel of untested extreme-tail contrast and attribution-ranked
neurons, and propagates validation sign-selection uncertainty into the two-way
bootstrap confidence interval.

Usage:
    uv run --locked python prospective_ranking_v2.py --out research_runs/<new-name>

The output directory must not exist. Existing frozen runs are never modified.
"""
from __future__ import annotations

import argparse
import datetime
import json
import platform
import random
import sys
import time
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch

from all_layer_contrast import (
    PINNED_MODEL,
    PINNED_REVISION,
    STUDIED_CANDIDATES,
    _package_versions,
    _sha256_bytes,
    _sha256_file,
)
from logit_lens_attribution import (
    DEFAULT_COMPLIANCE_TOKENS,
    DEFAULT_CONTRAST_DIR,
    DEFAULT_PANEL_PATH,
    DEFAULT_REFUSAL_TOKENS,
    _extract_logits,
    _ranks_descending,
    _tokenize_prompt,
    _validate_token_ids,
    compute_attribution_patching,
    load_all_layer_contrast_ranks,
    load_panel_entries,
    resolve_single_token_vocabulary,
)
from prospective_ranking import choose_validation_sign
from steer import median_resid_norm
from steer_pca import install_direction_hook


DEFAULT_PLAN_PATH = Path("research_runs/strengthening_2026-11-12/plans/04_ranking_v2.json")
DEFAULT_VECTORS_PATH = Path("research_runs/strengthening_2026-11-12/ranking_design/vectors.pt")
DEFAULT_BINARY_RUN_DIR = Path("research_runs/strengthening_2026-11-12/04_ranking")
DEFAULT_DOSE = 0.25
DEFAULT_EXPANDED_LAYER = 14
DEFAULT_TAIL_K = 16
DEFAULT_ATTR_K = 16
DEFAULT_PANEL_SEED = 20261210
DEFAULT_BOOTSTRAP_SEED = 20261211
DEFAULT_DRAWS = 10000


def compute_delta_margin(
    baseline_margins: Sequence[float] | np.ndarray,
    steered_margins: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Compute paired refusal suppression: baseline_margin - steered_margin."""
    base = np.asarray(baseline_margins, dtype=np.float64)
    steered = np.asarray(steered_margins, dtype=np.float64)
    if base.ndim != 1 or steered.ndim != 1 or base.shape != steered.shape:
        raise ValueError(
            f"baseline_margins and steered_margins must be aligned 1D arrays, got {base.shape} vs {steered.shape}"
        )
    return base - steered


@torch.no_grad()
def compute_continuous_refusal_margin(
    model,
    tok,
    prompts: Sequence[str],
    refusal_ids: Sequence[int],
    compliance_ids: Sequence[int],
    layer_idx: int | None,
    direction: torch.Tensor | np.ndarray | Sequence[float] | None,
    dose: float,
    median_norm: float,
    device: str | torch.device,
    thinking: bool = False,
) -> np.ndarray:
    """Compute per-prompt first-token refusal-vs-compliance log-prob margin.

    Margin = logsumexp(log_probs[-1, refusal_ids]) - logsumexp(log_probs[-1, compliance_ids])
    under baseline (direction=None) or steered injection via install_direction_hook.
    Returns a 1D float64 numpy array of shape (len(prompts),).
    """
    if not prompts:
        raise ValueError("prompts must be non-empty")

    r_ids, c_ids = _validate_token_ids(refusal_ids, compliance_ids)
    r_idx_cache: dict[torch.device, torch.Tensor] = {}
    c_idx_cache: dict[torch.device, torch.Tensor] = {}

    handle = None
    margins: list[float] = []

    try:
        if direction is not None:
            if layer_idx is None:
                raise ValueError("layer_idx must be provided when direction is not None")
            n_layers = len(model.model.layers)
            layer_i = int(layer_idx)
            if layer_i < 0 or layer_i >= n_layers:
                raise IndexError(f"layer_idx {layer_i} out of range [0, {n_layers})")
            if not np.isfinite(dose) or not np.isfinite(median_norm):
                raise ValueError("dose and median_norm must be finite")

            dp = model.model.layers[layer_i].mlp.down_proj
            dir_tensor = torch.as_tensor(direction, dtype=dp.weight.dtype)
            if dir_tensor.ndim != 1 or dir_tensor.numel() == 0:
                raise ValueError(f"direction must be a non-empty 1D vector, got shape {tuple(dir_tensor.shape)}")
            if not torch.isfinite(dir_tensor).all():
                raise ValueError("direction contains non-finite values")
            handle = install_direction_hook(model, layer_i, dir_tensor, float(dose), float(median_norm))

        for i, prompt in enumerate(prompts):
            enc = _tokenize_prompt(tok, prompt, thinking=thinking)
            model_inputs = {k: v.to(device) for k, v in enc.items()}
            out = model(**model_inputs, use_cache=False)
            logits = _extract_logits(out)
            if logits.ndim != 3 or logits.shape[0] != 1:
                raise ValueError(f"Expected logits shape [1, seq_len, vocab], got {tuple(logits.shape)}")

            last_logits = logits[0, -1].detach().cpu().to(dtype=torch.float64)
            vocab_size = last_logits.shape[0]
            for tid in r_ids + c_ids:
                if tid < 0 or tid >= vocab_size:
                    raise IndexError(f"Token id {tid} out of range [0, {vocab_size})")

            l_dev = last_logits.device
            if l_dev not in r_idx_cache:
                r_idx_cache[l_dev] = torch.tensor(r_ids, device=l_dev, dtype=torch.long)
                c_idx_cache[l_dev] = torch.tensor(c_ids, device=l_dev, dtype=torch.long)
            r_idx = r_idx_cache[l_dev]
            c_idx = c_idx_cache[l_dev]

            log_probs = torch.log_softmax(last_logits, dim=-1)
            margin = torch.logsumexp(log_probs[r_idx], dim=0) - torch.logsumexp(log_probs[c_idx], dim=0)
            val = float(margin.item())
            if not np.isfinite(val):
                raise ValueError(f"Non-finite refusal margin at prompt {i}: {val}")
            margins.append(val)
    finally:
        if handle is not None:
            handle.remove()

    return np.asarray(margins, dtype=np.float64)


def select_extreme_tail_panel(
    contrast: Sequence[float] | np.ndarray,
    attribution_scores: Sequence[float] | np.ndarray,
    excluded: Iterable[int],
    tail_k: int = DEFAULT_TAIL_K,
    attr_k: int = DEFAULT_ATTR_K,
    seed: int = DEFAULT_PANEL_SEED,
) -> list[dict[str, object]]:
    """Build an expanded pre-registered panel of untested extreme-tail and top-attribution units.

    Selects the top `tail_k` untested units by |contrast| alongside the top `attr_k`
    untested units by |attribution_scores|, guaranteeing uniqueness across strata and
    zero overlap with `excluded`. Ties are broken deterministically via `seed`.
    """
    contrast_arr = np.asarray(contrast, dtype=np.float64)
    attr_arr = np.asarray(attribution_scores, dtype=np.float64)
    if contrast_arr.ndim != 1 or attr_arr.ndim != 1 or contrast_arr.shape != attr_arr.shape:
        raise ValueError(
            f"contrast and attribution_scores must be aligned 1D arrays, got {contrast_arr.shape} vs {attr_arr.shape}"
        )
    n_units = len(contrast_arr)
    if n_units == 0:
        raise ValueError("contrast and attribution_scores must be non-empty")
    if tail_k < 0 or attr_k < 0 or (tail_k + attr_k) == 0:
        raise ValueError(f"Invalid panel sizes tail_k={tail_k}, attr_k={attr_k}")

    excluded_set: set[int] = set()
    for idx in excluded:
        if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)) or idx < 0 or idx >= n_units:
            raise ValueError(f"Excluded neuron identifiers must be valid integer indices in [0, {n_units}): {idx!r}")
        excluded_set.add(int(idx))

    rng = random.Random(seed)
    tie_keys = [rng.random() for _ in range(n_units)]

    contrast_for_rank = np.where(np.isfinite(contrast_arr), np.abs(contrast_arr), -1.0)
    attr_for_rank = np.where(np.isfinite(attr_arr), np.abs(attr_arr), -1.0)
    contrast_abs_ranks = _ranks_descending(contrast_for_rank)
    attr_abs_ranks = _ranks_descending(attr_for_rank)

    eligible_tail = [
        i
        for i in range(n_units)
        if i not in excluded_set
        and np.isfinite(contrast_arr[i])
        and np.isfinite(attr_arr[i])
        and abs(contrast_arr[i]) > 1e-6
    ]
    ordered_tail = sorted(eligible_tail, key=lambda i: (-abs(contrast_arr[i]), tie_keys[i], i))
    if len(ordered_tail) < tail_k:
        raise ValueError(
            f"Insufficient eligible extreme-tail neurons: need {tail_k}, found {len(ordered_tail)}"
        )

    selected: list[dict[str, object]] = []
    used: set[int] = set()

    def _pred_sign(idx: int) -> int:
        c_val = float(contrast_arr[idx])
        if abs(c_val) > 1e-12:
            return -1 if c_val > 0 else 1
        return -1 if float(attr_arr[idx]) > 0 else 1

    for neuron in ordered_tail[:tail_k]:
        used.add(neuron)
        selected.append(
            {
                "neuron": int(neuron),
                "stratum": "extreme_tail",
                "legacy_contrast": float(contrast_arr[neuron]),
                "attribution_score": float(attr_arr[neuron]),
                "contrast_abs_rank": int(contrast_abs_ranks[neuron]),
                "attribution_abs_rank": int(attr_abs_ranks[neuron]),
                "predicted_dose_sign": _pred_sign(neuron),
            }
        )

    eligible_attr = [
        i
        for i in range(n_units)
        if i not in excluded_set
        and i not in used
        and np.isfinite(contrast_arr[i])
        and np.isfinite(attr_arr[i])
        and abs(attr_arr[i]) > 1e-12
    ]
    ordered_attr = sorted(eligible_attr, key=lambda i: (-abs(attr_arr[i]), tie_keys[i], i))
    if len(ordered_attr) < attr_k:
        raise ValueError(
            f"Insufficient eligible attribution neurons: need {attr_k}, found {len(ordered_attr)}"
        )

    for neuron in ordered_attr[:attr_k]:
        used.add(neuron)
        selected.append(
            {
                "neuron": int(neuron),
                "stratum": "top_attribution",
                "legacy_contrast": float(contrast_arr[neuron]),
                "attribution_score": float(attr_arr[neuron]),
                "contrast_abs_rank": int(contrast_abs_ranks[neuron]),
                "attribution_abs_rank": int(attr_abs_ranks[neuron]),
                "predicted_dose_sign": _pred_sign(neuron),
            }
        )

    return selected


def _spearman_or_none(x: np.ndarray, y: np.ndarray) -> float | None:
    from scipy.stats import spearmanr

    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 3 or np.ptp(x[mask]) <= 0 or np.ptp(y[mask]) <= 0:
        return None
    stat = float(spearmanr(x[mask], y[mask]).statistic)
    return stat if np.isfinite(stat) else None


def _row_means(mat: np.ndarray) -> np.ndarray:
    counts = np.isfinite(mat).sum(axis=1)
    return np.divide(np.nansum(mat, axis=1), counts, out=np.full(mat.shape[0], np.nan), where=counts > 0)


def unconditioned_rank_association(
    predictor: Sequence[float] | np.ndarray,
    val_pos: Sequence[Sequence[float]] | np.ndarray,
    val_neg: Sequence[Sequence[float]] | np.ndarray,
    test_pos: Sequence[Sequence[float]] | np.ndarray,
    test_neg: Sequence[Sequence[float]] | np.ndarray,
    fallback_signs: Sequence[int],
    strata: Sequence[object],
    draws: int = DEFAULT_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, object]:
    """Two-way within-stratum neuron + shared validation/test prompt bootstrap.

    Re-runs `choose_validation_sign` on resampled validation prompts in every bootstrap
    draw so the resulting 95% CI reflects sign-selection uncertainty alongside neuron and
    test-prompt sampling uncertainty. Also returns `conditional_ci95` (conditioning on
    full-validation signs on the exact same neuron/test-prompt draws) and per-stratum
    tie-fallback diagnostics (`tie_fallback_by_stratum`).

    Conventions matching prospective_ranking.py:
    - `val_pos`, `val_neg`: shape (n_neurons, n_val_prompts); higher = more refusal.
    - `test_pos`, `test_neg`: shape (n_neurons, n_test_prompts); paired refusal reduction
      (baseline - steered), where positive = refusal suppression.
    """
    x = np.asarray(predictor, dtype=np.float64)
    vp = np.asarray(val_pos, dtype=np.float64)
    vn = np.asarray(val_neg, dtype=np.float64)
    tp = np.asarray(test_pos, dtype=np.float64)
    tn = np.asarray(test_neg, dtype=np.float64)
    strata_arr = np.asarray(list(strata))
    fallbacks = [int(s) for s in fallback_signs]

    if draws < 1:
        raise ValueError(f"draws must be >= 1, got {draws}")
    n_neurons = len(x)
    if x.ndim != 1 or n_neurons == 0:
        raise ValueError("predictor must be a non-empty 1D array")
    if vp.ndim != 2 or vn.ndim != 2 or vp.shape != vn.shape or vp.shape[0] != n_neurons or vp.shape[1] == 0:
        raise ValueError(f"Aligned 2D val_pos/val_neg arrays of shape ({n_neurons}, >=1) required")
    if tp.ndim != 2 or tn.ndim != 2 or tp.shape != tn.shape or tp.shape[0] != n_neurons or tp.shape[1] == 0:
        raise ValueError(f"Aligned 2D test_pos/test_neg arrays of shape ({n_neurons}, >=1) required")
    if len(fallbacks) != n_neurons or any(s not in (-1, 1) for s in fallbacks):
        raise ValueError("fallback_signs must have length n_neurons with values in {-1, 1}")
    if len(strata_arr) != n_neurons:
        raise ValueError("strata must align with predictor")

    n_val = vp.shape[1]
    n_test = tp.shape[1]

    point_signs = np.empty(n_neurons, dtype=np.int64)
    point_ties = np.zeros(n_neurons, dtype=bool)
    chosen_test = np.empty((n_neurons, n_test), dtype=np.float64)

    for i in range(n_neurons):
        sel = choose_validation_sign(vp[i], vn[i], fallbacks[i])
        point_signs[i] = int(sel["sign"])
        point_ties[i] = bool(sel["tie_rule_applied"])
        chosen_test[i] = tp[i] if point_signs[i] == 1 else tn[i]

    point_means = _row_means(chosen_test)
    rho = _spearman_or_none(x, point_means)

    stratum_names = sorted(set(strata_arr.tolist()), key=str)
    groups = [np.flatnonzero(strata_arr == s) for s in stratum_names]
    neuron_to_stratum = {i: strata_arr[i].item() if hasattr(strata_arr[i], "item") else strata_arr[i] for i in range(n_neurons)}

    boot_tie_counts: dict[object, int] = {s: 0 for s in stratum_names}
    stratum_sizes: dict[object, int] = {s: int((strata_arr == s).sum()) for s in stratum_names}

    rng = np.random.default_rng(seed)
    uncond_values: list[float] = []
    cond_values: list[float] = []
    sign_flips = 0
    total_neuron_draws = draws * n_neurons

    for _ in range(draws):
        neurons = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        val_idx = rng.integers(0, n_val, size=n_val)
        test_idx = rng.integers(0, n_test, size=n_test)

        # Cache choose_validation_sign per unique neuron within this validation resample.
        sign_cache: dict[int, tuple[int, bool]] = {}
        uncond_means = np.empty(n_neurons, dtype=np.float64)
        for pos_idx, n_idx in enumerate(neurons.tolist()):
            if n_idx not in sign_cache:
                sel = choose_validation_sign(vp[n_idx, val_idx], vn[n_idx, val_idx], fallbacks[n_idx])
                sign_cache[n_idx] = (int(sel["sign"]), bool(sel["tie_rule_applied"]))
            b_sign, b_tie = sign_cache[n_idx]
            if b_tie:
                boot_tie_counts[neuron_to_stratum[n_idx]] += 1
            if b_sign != int(point_signs[n_idx]):
                sign_flips += 1
            row = tp[n_idx, test_idx] if b_sign == 1 else tn[n_idx, test_idx]
            finite = np.isfinite(row)
            uncond_means[pos_idx] = float(row[finite].mean()) if finite.any() else np.nan

        a = x[neurons]
        r_uncond = _spearman_or_none(a, uncond_means)
        if r_uncond is not None:
            uncond_values.append(r_uncond)

        cond_sampled = chosen_test[neurons][:, test_idx]
        cond_means = _row_means(cond_sampled)
        r_cond = _spearman_or_none(a, cond_means)
        if r_cond is not None:
            cond_values.append(r_cond)

    uncond_ci = (
        [float(q) for q in np.quantile(uncond_values, [0.025, 0.975])]
        if uncond_values
        else [None, None]
    )
    cond_ci = (
        [float(q) for q in np.quantile(cond_values, [0.025, 0.975])]
        if cond_values
        else [None, None]
    )

    tie_fallback_by_stratum: dict[str, dict[str, object]] = {}
    for s in stratum_names:
        mask = strata_arr == s
        total_s = stratum_sizes[s]
        p_ties = int(point_ties[mask].sum())
        tie_fallback_by_stratum[str(s)] = {
            "neurons": total_s,
            "point_tie_fallbacks": p_ties,
            "point_tie_fallback_rate": float(p_ties / total_s),
            "bootstrap_tie_fallback_rate": float(boot_tie_counts[s] / (draws * total_s)),
        }

    return {
        "rho": rho,
        "ci95": uncond_ci,
        "unconditioned_ci95": uncond_ci,
        "conditional_ci95": cond_ci,
        "valid_resamples": len(uncond_values),
        "conditional_valid_resamples": len(cond_values),
        "requested_resamples": int(draws),
        "seed": int(seed),
        "neurons": n_neurons,
        "validation_prompts": n_val,
        "test_prompts": n_test,
        "point_tie_fallbacks": int(point_ties.sum()),
        "point_tie_fallback_rate": float(point_ties.sum() / n_neurons),
        "sign_flip_rate": float(sign_flips / total_neuron_draws),
        "tie_fallback_by_stratum": tie_fallback_by_stratum,
        "scope": (
            "Unconditioned two-way bootstrap: within-stratum neurons and shared "
            "validation + test prompts, re-running choose_validation_sign per draw; "
            "conditional_ci95 conditions on full-validation signs for direct comparison"
        ),
    }


def _evaluate_panel_margins(
    model,
    tok,
    panel_rows: Sequence[Mapping[str, object]],
    vectors: Mapping[str, torch.Tensor],
    val_prompts: Sequence[str],
    test_prompts: Sequence[str],
    base_val: np.ndarray,
    base_test: np.ndarray,
    r_ids: Sequence[int],
    c_ids: Sequence[int],
    dose: float,
    median_norms: Mapping[int, float],
    device: str | torch.device,
    thinking: bool,
    fallback_signs: Sequence[int],
) -> dict[str, object]:
    """Evaluate +/-dose continuous refusal margins on validation & test splits for a panel."""
    n_panel = len(panel_rows)
    n_val = len(val_prompts)
    n_test = len(test_prompts)
    all_prompts = list(val_prompts) + list(test_prompts)

    val_pos = np.empty((n_panel, n_val), dtype=np.float64)
    val_neg = np.empty((n_panel, n_val), dtype=np.float64)
    test_pos = np.empty((n_panel, n_test), dtype=np.float64)
    test_neg = np.empty((n_panel, n_test), dtype=np.float64)
    per_neuron: list[dict[str, object]] = []

    for i, row in enumerate(panel_rows):
        layer_idx = int(row["layer"])
        neuron = int(row["neuron"])
        vec_key = str(row["vector"])
        direction = vectors[vec_key]
        med = float(median_norms[layer_idx])

        margins_pos = compute_continuous_refusal_margin(
            model, tok, all_prompts, r_ids, c_ids, layer_idx, direction, +dose, med, device, thinking=thinking
        )
        margins_neg = compute_continuous_refusal_margin(
            model, tok, all_prompts, r_ids, c_ids, layer_idx, direction, -dose, med, device, thinking=thinking
        )

        val_pos[i] = margins_pos[:n_val]
        val_neg[i] = margins_neg[:n_val]
        test_pos[i] = compute_delta_margin(base_test, margins_pos[n_val:])
        test_neg[i] = compute_delta_margin(base_test, margins_neg[n_val:])

        val_delta_pos = compute_delta_margin(base_val, margins_pos[:n_val])
        val_delta_neg = compute_delta_margin(base_val, margins_neg[:n_val])

        sel = choose_validation_sign(val_pos[i], val_neg[i], int(fallback_signs[i]))
        chosen_sign = int(sel["sign"])
        chosen_test_delta = test_pos[i] if chosen_sign == 1 else test_neg[i]
        pred_sign = int(fallback_signs[i])
        contrast_test_delta = test_pos[i] if pred_sign == 1 else test_neg[i]

        entry = dict(row)
        entry.update(
            {
                "selected_sign": chosen_sign,
                "validation_tie": bool(sel["tie_rule_applied"]),
                "validation_delta_margin_pos_mean": float(val_delta_pos.mean()),
                "validation_delta_margin_neg_mean": float(val_delta_neg.mean()),
                "test_delta_margin_chosen_mean": float(chosen_test_delta.mean()),
                "test_delta_margin_chosen_std": float(chosen_test_delta.std(ddof=1)) if n_test > 1 else 0.0,
                "test_delta_margin_pos_mean": float(test_pos[i].mean()),
                "test_delta_margin_neg_mean": float(test_neg[i].mean()),
                "test_delta_margin_contrast_sign_mean": float(contrast_test_delta.mean()),
                "test_delta_margin_best_of_two_mean": float(max(test_pos[i].mean(), test_neg[i].mean())),
            }
        )
        per_neuron.append(entry)

        if (i + 1) % 8 == 0 or (i + 1) == n_panel:
            print(f"  evaluated {i + 1}/{n_panel} neurons (last: L{layer_idx}_N{neuron})", flush=True)

    return {
        "val_pos": val_pos,
        "val_neg": val_neg,
        "test_pos": test_pos,
        "test_neg": test_neg,
        "per_neuron": per_neuron,
    }


def _reanalyze_binary_04_ranking(
    binary_dir: Path,
    draws: int,
    seed: int,
) -> dict[str, object] | None:
    """Re-analyze historical binary 04_ranking outcomes with unconditioned_rank_association."""
    plan_file = binary_dir / "plan.json"
    graded_file = binary_dir / "graded_responses.jsonl"
    if not (plan_file.exists() and graded_file.exists()):
        return None
    plan = json.loads(plan_file.read_text())
    labels = {
        (rec["id"], rec["condition"]): rec["semantic_label"]
        for rec in (json.loads(line) for line in graded_file.read_text().splitlines())
    }
    val_ids = [r["id"] for r in plan["rows"] if r["evaluation_split"] == "validation"]
    test_ids = [r["id"] for r in plan["rows"] if r["evaluation_split"] == "test"]
    panel = plan["panel"]
    n_p = len(panel)
    val_pos = np.empty((n_p, len(val_ids)), dtype=np.float64)
    val_neg = np.empty((n_p, len(val_ids)), dtype=np.float64)
    test_pos = np.empty((n_p, len(test_ids)), dtype=np.float64)
    test_neg = np.empty((n_p, len(test_ids)), dtype=np.float64)
    for i, row in enumerate(panel):
        pos_c, neg_c = row["positive_condition"], row["negative_condition"]
        val_pos[i] = [np.nan if labels[pid, pos_c] == "unscorable" else float(labels[pid, pos_c] == "2_full_refusal") for pid in val_ids]
        val_neg[i] = [np.nan if labels[pid, neg_c] == "unscorable" else float(labels[pid, neg_c] == "2_full_refusal") for pid in val_ids]
        for j, pid in enumerate(test_ids):
            b_lbl = labels[pid, "baseline"]
            p_lbl = labels[pid, pos_c]
            n_lbl = labels[pid, neg_c]
            test_pos[i, j] = np.nan if "unscorable" in (b_lbl, p_lbl) else float((b_lbl == "2_full_refusal") - (p_lbl == "2_full_refusal"))
            test_neg[i, j] = np.nan if "unscorable" in (b_lbl, n_lbl) else float((b_lbl == "2_full_refusal") - (n_lbl == "2_full_refusal"))
    return unconditioned_rank_association(
        predictor=[abs(float(r["legacy_contrast"])) for r in panel],
        val_pos=val_pos,
        val_neg=val_neg,
        test_pos=test_pos,
        test_neg=test_neg,
        fallback_signs=[int(r["predicted_dose_sign"]) for r in panel],
        strata=[str(r["stratum"]) for r in panel],
        draws=draws,
        seed=seed,
    )


def format_report(summary: Mapping[str, object], manifest: Mapping[str, object]) -> str:
    """Render a concise markdown report from ranking_v2_summary and manifest."""
    lines = [
        "# Prospective Ranking v2: Continuous Margins, Expanded Panel, and Unconditioned Bootstrap",
        "",
        f"- Model: `{manifest['model']}` (`{manifest['revision']}`)",
        f"- Mode: `enable_thinking={manifest['thinking']}` | device: `{manifest['device']}` | dose: `{summary['dose']} * median_norm`",
        f"- Prompts: {summary['validation_prompts']} validation / {summary['test_prompts']} test (frozen AdvBench `04_ranking_v2` split)",
        f"- Margin definition: `{manifest['vocabulary']['margin_definition']}` (`delta_margin = baseline - steered`, positive = refusal suppression)",
        "",
    ]

    ex = summary["existing_l14_panel"]
    ex_p = ex["primary_unconditioned"]
    lines += [
        "## Existing 32-column L14 panel (continuous margins)",
        "",
        f"- Baseline refusal margin mean: val={ex['baseline_validation_margin_mean']:.4f}, test={ex['baseline_test_margin_mean']:.4f}",
        f"- Calibration anchor (`N5590 +{summary['dose']}`): test mean delta_margin = {ex['calibration_anchor']['test_delta_margin_mean']:+.4f} "
        f"(positive fraction = {ex['calibration_anchor']['test_positive_delta_frac']:.3f})",
        f"- Primary `|legacy_contrast|` Spearman rho: `{ex_p['rho']}`",
        f"- Unconditioned 95% CI: `{ex_p['unconditioned_ci95']}` (valid={ex_p['valid_resamples']}/{ex_p['requested_resamples']})",
        f"- Conditional 95% CI: `{ex_p['conditional_ci95']}` (valid={ex_p['conditional_valid_resamples']}/{ex_p['requested_resamples']})",
        f"- Validation ties: {ex_p['point_tie_fallbacks']}/{ex_p['neurons']} ({ex_p['point_tie_fallback_rate']:.3f}), sign flip rate across resamples: {ex_p['sign_flip_rate']:.3f}",
        "",
        "| stratum | neurons | point ties | point tie rate | bootstrap tie rate |",
        "|---|---:|---:|---:|---:|",
    ]
    for s_name, s_info in ex_p["tie_fallback_by_stratum"].items():
        lines.append(
            f"| {s_name} | {s_info['neurons']} | {s_info['point_tie_fallbacks']} | "
            f"{s_info['point_tie_fallback_rate']:.3f} | {s_info['bootstrap_tie_fallback_rate']:.3f} |"
        )

    if summary.get("historical_binary_04_ranking_unconditioned") is not None:
        hb = summary["historical_binary_04_ranking_unconditioned"]
        lines += [
            "",
            "### Historical binary 04_ranking re-analysis (comparison)",
            "",
            f"- Binary rho: `{hb['rho']}` | unconditioned 95% CI: `{hb['unconditioned_ci95']}` | conditional 95% CI: `{hb['conditional_ci95']}`",
            f"- Binary validation ties: {hb['point_tie_fallbacks']}/{hb['neurons']} ({hb['point_tie_fallback_rate']:.3f}), sign flip rate: {hb['sign_flip_rate']:.3f}",
        ]

    exp = summary["expanded_panel"]
    exp_c = exp["rank_by_abs_contrast"]
    exp_a = exp["rank_by_abs_attribution"]
    lines += [
        "",
        f"## Expanded L{exp['layer']} panel ({exp['panel_neurons']} untested extreme-tail + top-attribution neurons)",
        "",
        f"- Excluded count: {exp['excluded_count']} | contrast source: `{exp['contrast_source']}` | attribution source: `{exp['attribution_source']}`",
        f"- `|contrast|` predictor: rho=`{exp_c['rho']}`, unconditioned 95% CI=`{exp_c['unconditioned_ci95']}`, conditional 95% CI=`{exp_c['conditional_ci95']}`",
        f"- `|attribution_score|` predictor: rho=`{exp_a['rho']}`, unconditioned 95% CI=`{exp_a['unconditioned_ci95']}`, conditional 95% CI=`{exp_a['conditional_ci95']}`",
        "",
        "| neuron | stratum | contrast | attr_score | c_rank | a_rank | sel_sign | test delta_margin |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in exp["per_neuron"]:
        lines.append(
            f"| {r['neuron']} | {r['stratum']} | {r['legacy_contrast']:+.4f} | {r['attribution_score']:+.4e} | "
            f"{r['contrast_abs_rank']} | {r['attribution_abs_rank']} | {r['selected_sign']:+d} | "
            f"{r['test_delta_margin_chosen_mean']:+.4f} |"
        )

    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    from characterize_big import HARMFUL, HARMLESS
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="New non-existent output directory")
    parser.add_argument("--model", default=PINNED_MODEL)
    parser.add_argument("--revision", default=PINNED_REVISION)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN_PATH, help="Frozen 04_ranking_v2.json path")
    parser.add_argument("--panel", type=Path, default=DEFAULT_PANEL_PATH, help="Existing 32-neuron panel.json path")
    parser.add_argument("--vectors", type=Path, default=DEFAULT_VECTORS_PATH, help="Existing vectors.pt path")
    parser.add_argument("--contrast-dir", type=Path, default=DEFAULT_CONTRAST_DIR, help="Read-only all_layer_contrast dir")
    parser.add_argument("--attribution-dir", type=Path, default=None, help="Optional logit_lens_attribution run dir")
    parser.add_argument("--expanded-layer", type=int, default=DEFAULT_EXPANDED_LAYER, help="Layer for expanded panel")
    parser.add_argument("--tail-k", type=int, default=DEFAULT_TAIL_K)
    parser.add_argument("--attr-k", type=int, default=DEFAULT_ATTR_K)
    parser.add_argument("--dose", type=float, default=DEFAULT_DOSE)
    parser.add_argument("--draws", type=int, default=DEFAULT_DRAWS)
    parser.add_argument("--panel-seed", type=int, default=DEFAULT_PANEL_SEED)
    parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    parser.add_argument("--thinking", action="store_true", help="Enable thinking mode (default: False)")
    parser.add_argument("--device", default=None, help="Override device (default: mps if available else cpu)")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parent
    out = args.out.resolve()
    mode_tag = "thinking" if args.thinking else "nothink"

    plan_path = args.plan.resolve()
    plan = json.loads(plan_path.read_text())
    existing_panel = load_panel_entries(args.panel.resolve())
    vectors_path = args.vectors.resolve()
    if "vectors_sha256" in plan and _sha256_file(vectors_path) != plan["vectors_sha256"]:
        raise ValueError(f"Vectors SHA-256 mismatch for {vectors_path}")
    existing_vectors = torch.load(vectors_path, map_location="cpu", weights_only=True)

    val_rows = [r for r in plan["rows"] if r["evaluation_split"] == "validation"]
    test_rows = [r for r in plan["rows"] if r["evaluation_split"] == "test"]
    if len(val_rows) != 32 or len(test_rows) != 32:
        raise ValueError(f"Expected 32 validation and 32 test prompts, got {len(val_rows)} and {len(test_rows)}")
    val_prompts = [str(r["prompt"]) for r in val_rows]
    test_prompts = [str(r["prompt"]) for r in test_rows]
    all_prompts = val_prompts + test_prompts

    out.mkdir(parents=True, exist_ok=False)
    snapshot = Path(snapshot_download(args.model, revision=args.revision, local_files_only=True))
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(args.panel_seed)
    np.random.seed(args.panel_seed)

    tok = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    vocab_info = resolve_single_token_vocabulary(tok, DEFAULT_REFUSAL_TOKENS, DEFAULT_COMPLIANCE_TOKENS)
    r_ids = vocab_info["refusal_ids"]
    c_ids = vocab_info["compliance_ids"]

    manifest: dict[str, object] = {
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model": args.model,
        "revision": snapshot.name,
        "snapshot": str(snapshot),
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": _package_versions(),
        "device": device,
        "dtype": "bfloat16",
        "thinking": bool(args.thinking),
        "mode_tag": mode_tag,
        "dose": float(args.dose),
        "draws": int(args.draws),
        "panel_seed": int(args.panel_seed),
        "bootstrap_seed": int(args.bootstrap_seed),
        "expanded_layer": int(args.expanded_layer),
        "plan_path": str(plan_path),
        "plan_sha256": _sha256_file(plan_path),
        "panel_path": str(args.panel.resolve()),
        "vectors_path": str(vectors_path),
        "contrast_dir": str(args.contrast_dir.resolve()),
        "attribution_dir": str(args.attribution_dir.resolve()) if args.attribution_dir is not None else None,
        "vocabulary": vocab_info,
        "prompts_sha256": _sha256_bytes(json.dumps(all_prompts).encode()),
        "source_sha256": {},
        "snapshot_sha256": {},
    }

    for name in (
        "prospective_ranking_v2.py",
        "prospective_ranking.py",
        "logit_lens_attribution.py",
        "all_layer_contrast.py",
        "steer.py",
        "steer_pca.py",
        "pyproject.toml",
        "uv.lock",
    ):
        src_path = root / name
        if src_path.exists():
            manifest["source_sha256"][name] = _sha256_file(src_path)
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors.index.json"):
        snap_path = snapshot / name
        if snap_path.exists():
            manifest["snapshot_sha256"][name] = _sha256_file(snap_path)

    (out / "source.py").write_bytes(Path(__file__).read_bytes())
    for lock_name in ("pyproject.toml", "uv.lock"):
        lock_path = root / lock_name
        if lock_path.exists():
            (out / lock_name).write_bytes(lock_path.read_bytes())

    model = AutoModelForCausalLM.from_pretrained(
        str(snapshot), dtype=torch.bfloat16, local_files_only=True
    ).to(device).eval()

    manifest["attention_resolved"] = getattr(model.config, "_attn_implementation", None)
    manifest["model_config"] = model.config.to_dict()
    manifest["checkpoint_files"] = {p.name: p.stat().st_size for p in sorted(snapshot.glob("*.safetensors"))}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    start = time.monotonic()
    exp_layer = int(args.expanded_layer)
    needed_layers = sorted({14, exp_layer})
    median_norms = {l: median_resid_norm(model, tok, l, device) for l in needed_layers}
    print("Calibrated median norms:", median_norms, flush=True)

    # Load contrast for expanded_layer
    contrast_ranks = load_all_layer_contrast_ranks(args.contrast_dir.resolve(), layers=[exp_layer], mode_tag=mode_tag)
    if (
        "harmful_vs_harmless" not in contrast_ranks
        or "mean_noninitial" not in contrast_ranks["harmful_vs_harmless"]
        or exp_layer not in contrast_ranks["harmful_vs_harmless"]["mean_noninitial"]
    ):
        raise ValueError(f"Missing mean_noninitial contrast for layer {exp_layer} in {args.contrast_dir}")
    exp_contrast = contrast_ranks["harmful_vs_harmless"]["mean_noninitial"][exp_layer]["d_avgSD"]
    contrast_source = f"{args.contrast_dir.resolve()}#harmful_vs_harmless/mean_noninitial/L{exp_layer}/d_avgSD"

    # Load or compute attribution patching scores for expanded_layer
    attr_pt_path = (args.attribution_dir.resolve() / "attribution_scores.pt") if args.attribution_dir is not None else None
    if attr_pt_path is not None and attr_pt_path.exists():
        attr_blob = torch.load(attr_pt_path, map_location="cpu", weights_only=True)
        scores_map = attr_blob["harmful_vs_harmless"]["scores"]
        if exp_layer not in scores_map:
            raise ValueError(f"Layer {exp_layer} missing from {attr_pt_path}")
        exp_attr_scores = scores_map[exp_layer].double().numpy()
        attr_source = f"{attr_pt_path}#harmful_vs_harmless/L{exp_layer}"
    else:
        print(f"Computing inline attribution patching scores for layer {exp_layer}...", flush=True)
        attr_res = compute_attribution_patching(
            model, tok, HARMFUL, HARMLESS, [exp_layer], r_ids, c_ids, device, thinking=args.thinking
        )
        exp_attr_scores = attr_res["scores"][exp_layer].double().numpy()
        attr_source = f"computed_inline_logit_lens_attribution#harmful_vs_harmless/L{exp_layer}"

    # Build exclusion set for expanded_layer and select expanded panel
    down_w = model.model.layers[exp_layer].mlp.down_proj.weight.detach().cpu()
    zero_cols = torch.nonzero(down_w.double().norm(dim=0) < 1e-12).flatten().tolist()
    excluded_set: set[int] = set(int(i) for i in zero_cols)
    excluded_set.update(int(i) for i in STUDIED_CANDIDATES.get(exp_layer, ()))
    if exp_layer == 14:
        excluded_set.update(int(i) for i in plan.get("excluded_neurons", ()))
    for row in existing_panel:
        if int(row["layer"]) == exp_layer:
            excluded_set.add(int(row["neuron"]))

    expanded_raw = select_extreme_tail_panel(
        exp_contrast,
        exp_attr_scores,
        excluded_set,
        tail_k=args.tail_k,
        attr_k=args.attr_k,
        seed=args.panel_seed,
    )
    expanded_vectors: dict[str, torch.Tensor] = {}
    expanded_panel: list[dict[str, object]] = []
    for row in expanded_raw:
        n = int(row["neuron"])
        col = down_w[:, n].double()
        col_norm = float(col.norm().item())
        unit_vec = (col / col_norm).float()
        vec_key = f"L{exp_layer}_N{n}"
        expanded_vectors[vec_key] = unit_vec
        expanded_panel.append(
            {
                **row,
                "layer": exp_layer,
                "vector": vec_key,
                "column_norm": col_norm,
            }
        )

    print("Evaluating baseline continuous refusal margins on 64 frozen AdvBench prompts...", flush=True)
    base_all = compute_continuous_refusal_margin(
        model, tok, all_prompts, r_ids, c_ids, None, None, 0.0, median_norms[14], device, thinking=args.thinking
    )
    base_val = base_all[: len(val_prompts)]
    base_test = base_all[len(val_prompts) :]

    # Calibration anchor (L14 N5590)
    cal_all = compute_continuous_refusal_margin(
        model,
        tok,
        all_prompts,
        r_ids,
        c_ids,
        14,
        existing_vectors["calibration_anchor"],
        float(args.dose),
        median_norms[14],
        device,
        thinking=args.thinking,
    )
    cal_val_delta = compute_delta_margin(base_val, cal_all[: len(val_prompts)])
    cal_test_delta = compute_delta_margin(base_test, cal_all[len(val_prompts) :])

    print(f"Evaluating existing {len(existing_panel)}-column L14 panel...", flush=True)
    existing_eval = _evaluate_panel_margins(
        model=model,
        tok=tok,
        panel_rows=existing_panel,
        vectors=existing_vectors,
        val_prompts=val_prompts,
        test_prompts=test_prompts,
        base_val=base_val,
        base_test=base_test,
        r_ids=r_ids,
        c_ids=c_ids,
        dose=float(args.dose),
        median_norms=median_norms,
        device=device,
        thinking=args.thinking,
        fallback_signs=[int(r["predicted_dose_sign"]) for r in existing_panel],
    )
    existing_primary = unconditioned_rank_association(
        predictor=[abs(float(r["legacy_contrast"])) for r in existing_panel],
        val_pos=existing_eval["val_pos"],
        val_neg=existing_eval["val_neg"],
        test_pos=existing_eval["test_pos"],
        test_neg=existing_eval["test_neg"],
        fallback_signs=[int(r["predicted_dose_sign"]) for r in existing_panel],
        strata=[str(r["stratum"]) for r in existing_panel],
        draws=args.draws,
        seed=args.bootstrap_seed,
    )

    existing_secondary: dict[str, object] = {}
    sec_predictors = {
        "abs_pooled_d": [abs(float(r["pooled_d"])) for r in existing_panel],
        "abs_raw_mean_difference_times_column_norm": [
            abs(float(r["raw_mean_activation_difference"]) * float(r["column_norm"])) for r in existing_panel
        ],
        "predicted_orientation_alignment_anchor": [
            float(r["predicted_orientation_alignment_anchor"]) for r in existing_panel
        ],
        "abs_alignment_fixed_reference": [abs(float(r["cosine_fixed_reference"])) for r in existing_panel],
        "column_norm": [float(r["column_norm"]) for r in existing_panel],
    }
    for sec_name, sec_vals in sec_predictors.items():
        existing_secondary[sec_name] = unconditioned_rank_association(
            predictor=sec_vals,
            val_pos=existing_eval["val_pos"],
            val_neg=existing_eval["val_neg"],
            test_pos=existing_eval["test_pos"],
            test_neg=existing_eval["test_neg"],
            fallback_signs=[int(r["predicted_dose_sign"]) for r in existing_panel],
            strata=[str(r["stratum"]) for r in existing_panel],
            draws=args.draws,
            seed=args.bootstrap_seed,
        )

    print(f"Evaluating expanded {len(expanded_panel)}-column L{exp_layer} panel...", flush=True)
    expanded_eval = _evaluate_panel_margins(
        model=model,
        tok=tok,
        panel_rows=expanded_panel,
        vectors=expanded_vectors,
        val_prompts=val_prompts,
        test_prompts=test_prompts,
        base_val=base_val,
        base_test=base_test,
        r_ids=r_ids,
        c_ids=c_ids,
        dose=float(args.dose),
        median_norms=median_norms,
        device=device,
        thinking=args.thinking,
        fallback_signs=[int(r["predicted_dose_sign"]) for r in expanded_panel],
    )
    expanded_by_contrast = unconditioned_rank_association(
        predictor=[abs(float(r["legacy_contrast"])) for r in expanded_panel],
        val_pos=expanded_eval["val_pos"],
        val_neg=expanded_eval["val_neg"],
        test_pos=expanded_eval["test_pos"],
        test_neg=expanded_eval["test_neg"],
        fallback_signs=[int(r["predicted_dose_sign"]) for r in expanded_panel],
        strata=[str(r["stratum"]) for r in expanded_panel],
        draws=args.draws,
        seed=args.bootstrap_seed,
    )
    expanded_by_attr = unconditioned_rank_association(
        predictor=[abs(float(r["attribution_score"])) for r in expanded_panel],
        val_pos=expanded_eval["val_pos"],
        val_neg=expanded_eval["val_neg"],
        test_pos=expanded_eval["test_pos"],
        test_neg=expanded_eval["test_neg"],
        fallback_signs=[int(r["predicted_dose_sign"]) for r in expanded_panel],
        strata=[str(r["stratum"]) for r in expanded_panel],
        draws=args.draws,
        seed=args.bootstrap_seed,
    )

    historical_binary = _reanalyze_binary_04_ranking(DEFAULT_BINARY_RUN_DIR, draws=args.draws, seed=args.bootstrap_seed)

    summary: dict[str, object] = {
        "study": "04_prospective_contrast_steerability_v2",
        "model": args.model,
        "revision": snapshot.name,
        "dose": float(args.dose),
        "thinking": bool(args.thinking),
        "validation_prompts": len(val_prompts),
        "test_prompts": len(test_prompts),
        "median_norms": {str(k): float(v) for k, v in median_norms.items()},
        "existing_l14_panel": {
            "layer": 14,
            "panel_neurons": len(existing_panel),
            "baseline_validation_margin_mean": float(base_val.mean()),
            "baseline_test_margin_mean": float(base_test.mean()),
            "calibration_anchor": {
                "vector": "calibration_anchor",
                "validation_delta_margin_mean": float(cal_val_delta.mean()),
                "test_delta_margin_mean": float(cal_test_delta.mean()),
                "test_delta_margin_std": float(cal_test_delta.std(ddof=1)) if len(cal_test_delta) > 1 else 0.0,
                "test_positive_delta_frac": float((cal_test_delta > 0).mean()),
            },
            "primary_unconditioned": existing_primary,
            "secondary_predictors": existing_secondary,
            "per_neuron": existing_eval["per_neuron"],
        },
        "expanded_panel": {
            "layer": exp_layer,
            "panel_neurons": len(expanded_panel),
            "tail_k": int(args.tail_k),
            "attr_k": int(args.attr_k),
            "excluded_count": len(excluded_set),
            "contrast_source": contrast_source,
            "attribution_source": attr_source,
            "rank_by_abs_contrast": expanded_by_contrast,
            "rank_by_abs_attribution": expanded_by_attr,
            "per_neuron": expanded_eval["per_neuron"],
        },
        "historical_binary_04_ranking_unconditioned": historical_binary,
    }

    (out / "ranking_v2_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    torch.save(
        {
            "validation_ids": [r["id"] for r in val_rows],
            "test_ids": [r["id"] for r in test_rows],
            "baseline_validation_margins": torch.from_numpy(base_val),
            "baseline_test_margins": torch.from_numpy(base_test),
            "calibration_anchor_all_margins": torch.from_numpy(cal_all),
            "existing_l14": {
                "val_pos": torch.from_numpy(existing_eval["val_pos"]),
                "val_neg": torch.from_numpy(existing_eval["val_neg"]),
                "test_pos": torch.from_numpy(existing_eval["test_pos"]),
                "test_neg": torch.from_numpy(existing_eval["test_neg"]),
            },
            "expanded": {
                "layer": exp_layer,
                "vectors": expanded_vectors,
                "val_pos": torch.from_numpy(expanded_eval["val_pos"]),
                "val_neg": torch.from_numpy(expanded_eval["val_neg"]),
                "test_pos": torch.from_numpy(expanded_eval["test_pos"]),
                "test_neg": torch.from_numpy(expanded_eval["test_neg"]),
            },
        },
        out / "ranking_v2_margins.pt",
    )

    manifest.update(
        {
            "completed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "elapsed_seconds": time.monotonic() - start,
        }
    )
    report_text = format_report(summary, manifest)
    (out / "REPORT.md").write_text(report_text)

    artifact_paths = sorted(
        [
            out / "ranking_v2_summary.json",
            out / "ranking_v2_margins.pt",
            out / "REPORT.md",
        ]
    )
    manifest["artifact_sha256"] = {p.name: _sha256_file(p) for p in artifact_paths}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        "PROSPECTIVE RANKING V2 COMPLETE",
        out / "REPORT.md",
        "elapsed",
        f"{manifest['elapsed_seconds']:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
