"""Pinned, non-destructive SwiGLU weight geometry diagnostics for Qwen3-4B.

Computes exact float64 weight-space geometry without generation:
1. Per-neuron SwiGLU norms (gate_proj, up_proj, down_proj), gate/up cosines,
   and layer-wide empirical norm percentiles.
2. Empirical random-pair null-calibrated positive and antipodal (negative)
   cosine neighbors across down_proj, gate_proj, and up_proj, plus explicit
   named-partner lookups (e.g. L14 N5590 vs N6838 and N7120).
3. Cross-layer down_proj readout alignment across all transformer layers.

Usage:
    uv run --locked python swiglu_geometry.py --out research_runs/<new-name>

The output directory must not exist. Frozen runs under research_runs/ stay untouched.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch


DEFAULT_MODEL = "Qwen/Qwen3-4B"
DEFAULT_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
DEFAULT_SEED = 20261127
DEFAULT_NULL_PAIRS = 50000
DEFAULT_K = 50
DEFAULT_CROSS_LAYER_TOP_K = 5
DEFAULT_PANEL_PATH = Path("research_runs/strengthening_2026-11-12/ranking_design/panel.json")

STUDIED_NEURONS: dict[int, list[int]] = {
    12: [78],
    13: [7956, 4885],
    14: [5590, 8949],
    15: [9232],
}

NAMED_PARTNERS: dict[tuple[int, int], list[int]] = {
    (14, 5590): [6838, 7120],
}


def empirical_percentile(values: torch.Tensor, target: float) -> float:
    """Midrank empirical percentile in [0.0, 100.0]: 100 * (count(< target) + 0.5 * count(== target)) / N."""
    if values.numel() == 0:
        raise ValueError("values must be non-empty")
    less = int((values < target).sum().item())
    equal = int((values == target).sum().item())
    return 100.0 * (less + 0.5 * equal) / float(values.numel())


def _population_summary(values: torch.Tensor) -> dict[str, float]:
    """Summary statistics over a complete 1D float64 tensor."""
    if values.ndim != 1 or values.numel() == 0:
        raise ValueError("values must be a non-empty 1D tensor")
    sorted_vals = torch.sort(values).values
    return {
        "mean": float(values.mean().item()),
        "std": float(values.std(unbiased=False).item()),
        "min": float(sorted_vals[0].item()),
        "q05": float(torch.quantile(sorted_vals, 0.05).item()),
        "q25": float(torch.quantile(sorted_vals, 0.25).item()),
        "median": float(torch.quantile(sorted_vals, 0.50).item()),
        "q75": float(torch.quantile(sorted_vals, 0.75).item()),
        "q95": float(torch.quantile(sorted_vals, 0.95).item()),
        "max": float(sorted_vals[-1].item()),
    }


def _dedupe_int_ids(ids: Sequence[int], n_units: int, label: str = "neuron_id") -> list[int]:
    seen: set[int] = set()
    out: list[int] = []
    for raw in ids:
        idx = int(raw)
        if idx < 0 or idx >= n_units:
            raise ValueError(f"{label} {idx} out of bounds for n_units={n_units}")
        if idx not in seen:
            seen.add(idx)
            out.append(idx)
    return out


def _as_weight_f64(item: Any) -> torch.Tensor:
    weight = item.weight if hasattr(item, "weight") else item
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise ValueError("Expected a 2D weight tensor or module with 2D .weight")
    return weight.detach().to(device="cpu", dtype=torch.float64)


def _tensor_sha256(tensor: torch.Tensor) -> str:
    t = tensor.detach().cpu().contiguous()
    if t.dtype == torch.bfloat16:
        raw = t.view(torch.uint16).numpy().tobytes()
    else:
        raw = t.reshape(-1).view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def extract_swiglu_metrics(layer_mlp: Any, neuron_ids: Sequence[int]) -> dict[str, Any]:
    """Extract float64 SwiGLU input/output norms, gate/up cosine, and layer-wide norm percentiles.

    Expects `layer_mlp` with `gate_proj.weight` (`[n_units, hidden]`),
    `up_proj.weight` (`[n_units, hidden]`), and `down_proj.weight` (`[hidden, n_units]`).
    For neuron `n`, inspects:
      - `gate_proj.weight[n, :]`
      - `up_proj.weight[n, :]`
      - `down_proj.weight[:, n]`
    """
    gate_w = _as_weight_f64(layer_mlp.gate_proj)
    up_w = _as_weight_f64(layer_mlp.up_proj)
    down_w = _as_weight_f64(layer_mlp.down_proj)

    if gate_w.shape != up_w.shape:
        raise ValueError(f"gate_proj shape {tuple(gate_w.shape)} != up_proj shape {tuple(up_w.shape)}")
    n_units, hidden_size = gate_w.shape
    if down_w.shape != (hidden_size, n_units):
        raise ValueError(
            f"down_proj shape {tuple(down_w.shape)} incompatible with gate/up shape {(n_units, hidden_size)}"
        )

    ids = _dedupe_int_ids(neuron_ids, n_units)

    all_gate_norms = torch.linalg.vector_norm(gate_w, dim=1)
    all_up_norms = torch.linalg.vector_norm(up_w, dim=1)
    all_down_norms = torch.linalg.vector_norm(down_w, dim=0)

    denom = all_gate_norms * all_up_norms
    dots = (gate_w * up_w).sum(dim=1)
    all_gate_up_cos = torch.where(
        denom > 0.0,
        (dots / denom.clamp_min(1e-30)).clamp(-1.0, 1.0),
        torch.zeros_like(dots),
    )

    neurons: dict[int, dict[str, Any]] = {}
    for n in ids:
        gn = float(all_gate_norms[n].item())
        un = float(all_up_norms[n].item())
        dn = float(all_down_norms[n].item())
        guc = float(all_gate_up_cos[n].item())
        neurons[n] = {
            "neuron": n,
            "gate_norm": gn,
            "up_norm": un,
            "down_norm": dn,
            "gate_up_cosine": guc,
            "gate_norm_percentile": empirical_percentile(all_gate_norms, gn),
            "up_norm_percentile": empirical_percentile(all_up_norms, un),
            "down_norm_percentile": empirical_percentile(all_down_norms, dn),
            "gate_up_cosine_percentile": empirical_percentile(all_gate_up_cos, guc),
            "gate_to_up_norm_ratio": float(gn / un) if un > 0.0 else None,
        }

    return {
        "n_units": int(n_units),
        "hidden_size": int(hidden_size),
        "layer_summary": {
            "gate_norm": _population_summary(all_gate_norms),
            "up_norm": _population_summary(all_up_norms),
            "down_norm": _population_summary(all_down_norms),
            "gate_up_cosine": _population_summary(all_gate_up_cos),
        },
        "neurons": neurons,
    }


def _calibrate_cosine(
    cos_val: float,
    tail: str,
    null_sorted: torch.Tensor,
    null_abs_sorted: torch.Tensor,
    null_mean: float,
    null_std: float,
) -> dict[str, Any]:
    """Compute z-score and empirical percentiles for a single cosine against a sorted null."""
    m = int(null_sorted.numel())
    v = torch.tensor([cos_val], dtype=torch.float64)
    abs_v = torch.tensor([abs(cos_val)], dtype=torch.float64)

    left = int(torch.searchsorted(null_sorted, v, side="left")[0].item())
    right = int(torch.searchsorted(null_sorted, v, side="right")[0].item())
    count_less = left
    count_equal = right - left
    count_ge = m - left
    count_le = right

    abs_left = int(torch.searchsorted(null_abs_sorted, abs_v, side="left")[0].item())
    count_abs_ge = m - abs_left

    emp_pct = 100.0 * (count_less + 0.5 * count_equal) / float(m)
    upper_tail_pct = 100.0 * count_ge / float(m)
    lower_tail_pct = 100.0 * count_le / float(m)
    two_sided_tail_pct = 100.0 * count_abs_ge / float(m)

    if tail == "upper":
        tail_count = count_ge
        tail_pct = upper_tail_pct
    elif tail == "lower":
        tail_count = count_le
        tail_pct = lower_tail_pct
    else:
        if cos_val >= null_mean:
            tail_count = count_ge
            tail_pct = upper_tail_pct
        else:
            tail_count = count_le
            tail_pct = lower_tail_pct

    if null_std > 0.0:
        z_score: float | None = float((cos_val - null_mean) / null_std)
    elif abs(cos_val - null_mean) < 1e-15:
        z_score = 0.0
    else:
        z_score = None

    return {
        "cosine": float(cos_val),
        "z_score": z_score,
        "empirical_percentile": float(emp_pct),
        "empirical_tail_percentile": float(tail_pct),
        "upper_tail_percentile": float(upper_tail_pct),
        "lower_tail_percentile": float(lower_tail_pct),
        "two_sided_tail_percentile": float(two_sided_tail_pct),
        "empirical_tail_p_upper_bound": float((tail_count + 1) / float(m + 1)),
    }


def calibrated_neighbors(
    matrix: torch.Tensor,
    query_ids: Sequence[int],
    k: int = DEFAULT_K,
    null_pairs: int = DEFAULT_NULL_PAIRS,
    seed: int = DEFAULT_SEED,
    partner_ids: Mapping[int, Sequence[int]] | Sequence[int] | None = None,
    transpose: bool = False,
) -> dict[str, Any]:
    """Compute top-k positive & antipodal cosine neighbors calibrated against a seeded random-pair null.

    Args:
        matrix: Weight tensor of shape `[n_units, hidden]` (or `[hidden, n_units]` with `transpose=True`).
        query_ids: Sequence of unit indices to query.
        k: Number of top positive and top negative (antipodal) neighbors per query (clamped to `n_units - 1`).
        null_pairs: Number of deterministic random non-self pairs `(i, j)` with `i != j` for null calibration.
        seed: RNG seed for deterministic null sampling.
        partner_ids: Optional explicit partner indices to look up. May be either a mapping
            `{query_id: [partner_id, ...]}` or a flat sequence applied to every query.
        transpose: If True, transpose `matrix` before analysis (convenient for raw `down_proj.weight`).
    """
    mat = _as_weight_f64(matrix)
    if transpose:
        mat = mat.T.contiguous()

    n_units, hidden_size = mat.shape
    if n_units < 2:
        raise ValueError(f"Need at least 2 units to compute non-self neighbors/null, got {n_units}")
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    if null_pairs < 1:
        raise ValueError(f"null_pairs must be >= 1, got {null_pairs}")

    queries = _dedupe_int_ids(query_ids, n_units, label="query_id")
    k_eff = min(int(k), n_units - 1)

    partner_map: dict[int, list[int]] = {}
    if partner_ids is not None:
        if isinstance(partner_ids, Mapping):
            for q_raw, p_list in partner_ids.items():
                q_int = int(q_raw)
                if q_int < 0 or q_int >= n_units:
                    raise ValueError(f"partner_ids key {q_int} out of bounds for n_units={n_units}")
                partner_map[q_int] = _dedupe_int_ids(p_list, n_units, label="partner_id")
        else:
            shared = _dedupe_int_ids(partner_ids, n_units, label="partner_id")
            for q in queries:
                partner_map[q] = list(shared)

    norms = torch.linalg.vector_norm(mat, dim=1)
    zero_mask = norms == 0.0
    safe_norms = torch.where(zero_mask, torch.ones_like(norms), norms)
    unit = mat / safe_norms.unsqueeze(1)
    unit[zero_mask] = 0.0

    # Deterministic random ordered pairs (i, j) guaranteed to satisfy i != j.
    rng = np.random.default_rng(int(seed))
    idx_i_np = rng.integers(0, n_units, size=int(null_pairs), dtype=np.int64)
    offsets_np = rng.integers(1, n_units, size=int(null_pairs), dtype=np.int64)
    idx_j_np = (idx_i_np + offsets_np) % n_units

    idx_i = torch.from_numpy(idx_i_np)
    idx_j = torch.from_numpy(idx_j_np)

    chunk_size = 4096
    null_chunks: list[torch.Tensor] = []
    for start in range(0, int(null_pairs), chunk_size):
        end = min(start + chunk_size, int(null_pairs))
        dots = (unit[idx_i[start:end]] * unit[idx_j[start:end]]).sum(dim=1)
        null_chunks.append(dots.clamp(-1.0, 1.0))
    null_cos = torch.cat(null_chunks, dim=0)
    null_abs = null_cos.abs()

    null_sorted = torch.sort(null_cos).values
    null_abs_sorted = torch.sort(null_abs).values
    null_mean = float(null_cos.mean().item())
    null_std = float(null_cos.std(unbiased=True).item()) if null_pairs > 1 else 0.0
    null_abs_mean = float(null_abs.mean().item())
    null_abs_std = float(null_abs.std(unbiased=True).item()) if null_pairs > 1 else 0.0

    query_results: dict[int, dict[str, Any]] = {}
    for q in queries:
        sims = (unit @ unit[q]).clamp(-1.0, 1.0)
        sims_np = sims.numpy()

        pos_scores = sims_np.copy()
        pos_scores[q] = -np.inf
        pos_order_full = np.argsort(-pos_scores, kind="stable")[: n_units - 1]
        pos_top_ids = pos_order_full[:k_eff]

        neg_scores = sims_np.copy()
        neg_scores[q] = np.inf
        neg_order_full = np.argsort(neg_scores, kind="stable")[: n_units - 1]
        neg_top_ids = neg_order_full[:k_eff]

        pos_neighbors = []
        for rank_idx, nb in enumerate(pos_top_ids.tolist(), start=1):
            cal = _calibrate_cosine(
                float(sims_np[nb]), "upper", null_sorted, null_abs_sorted, null_mean, null_std
            )
            pos_neighbors.append({"rank": rank_idx, "neuron": int(nb), **cal})

        neg_neighbors = []
        for rank_idx, nb in enumerate(neg_top_ids.tolist(), start=1):
            cal = _calibrate_cosine(
                float(sims_np[nb]), "lower", null_sorted, null_abs_sorted, null_mean, null_std
            )
            neg_neighbors.append({"rank": rank_idx, "neuron": int(nb), **cal})

        named_partners: dict[int, dict[str, Any]] = {}
        partners_for_q = partner_map.get(q, [])
        if partners_for_q:
            pos_rank_lookup = {int(n): r for r, n in enumerate(pos_order_full.tolist(), start=1)}
            neg_rank_lookup = {int(n): r for r, n in enumerate(neg_order_full.tolist(), start=1)}
            for p in partners_for_q:
                cal = _calibrate_cosine(
                    float(sims_np[p]), "auto", null_sorted, null_abs_sorted, null_mean, null_std
                )
                named_partners[p] = {
                    "neuron": int(p),
                    "partner_norm": float(norms[p].item()),
                    "positive_rank": pos_rank_lookup.get(p),
                    "negative_rank": neg_rank_lookup.get(p),
                    **cal,
                }

        query_results[q] = {
            "query_neuron": int(q),
            "self_norm": float(norms[q].item()),
            "positive_neighbors": pos_neighbors,
            "negative_neighbors": neg_neighbors,
            "named_partners": named_partners,
        }

    return {
        "n_units": int(n_units),
        "hidden_size": int(hidden_size),
        "k": int(k_eff),
        "null": {
            "n_pairs": int(null_pairs),
            "seed": int(seed),
            "mean": null_mean,
            "std": null_std,
            "abs_mean": null_abs_mean,
            "abs_std": null_abs_std,
            "min": float(null_sorted[0].item()),
            "max": float(null_sorted[-1].item()),
            "quantiles": {
                "q001": float(torch.quantile(null_sorted, 0.001).item()),
                "q01": float(torch.quantile(null_sorted, 0.01).item()),
                "q05": float(torch.quantile(null_sorted, 0.05).item()),
                "q50": float(torch.quantile(null_sorted, 0.50).item()),
                "q95": float(torch.quantile(null_sorted, 0.95).item()),
                "q99": float(torch.quantile(null_sorted, 0.99).item()),
                "q999": float(torch.quantile(null_sorted, 0.999).item()),
            },
        },
        "queries": query_results,
    }


def _summarize_cross_layer_entry(
    layer_idx: int,
    sims_np: np.ndarray,
    col_norms_np: np.ndarray,
    exclude_idx: int | None,
    top_k: int,
) -> dict[str, Any]:
    n_units = int(sims_np.shape[0])
    excluded_self = exclude_idx is not None
    eligible_count = n_units - 1 if excluded_self else n_units
    k_eff = min(int(top_k), eligible_count)

    pos_scores = sims_np.copy()
    neg_scores = sims_np.copy()
    if excluded_self:
        assert exclude_idx is not None
        pos_scores[exclude_idx] = -np.inf
        neg_scores[exclude_idx] = np.inf
        mask = np.ones(n_units, dtype=bool)
        mask[exclude_idx] = False
        eligible = sims_np[mask]
    else:
        eligible = sims_np

    pos_ids = np.argsort(-pos_scores, kind="stable")[:k_eff]
    neg_ids = np.argsort(neg_scores, kind="stable")[:k_eff]

    top_positive = [
        {
            "rank": rank_idx,
            "neuron": int(idx),
            "cosine": float(sims_np[idx]),
            "column_norm": float(col_norms_np[idx]),
        }
        for rank_idx, idx in enumerate(pos_ids.tolist(), start=1)
    ]
    top_negative = [
        {
            "rank": rank_idx,
            "neuron": int(idx),
            "cosine": float(sims_np[idx]),
            "column_norm": float(col_norms_np[idx]),
        }
        for rank_idx, idx in enumerate(neg_ids.tolist(), start=1)
    ]

    if eligible.size > 0:
        max_pos = float(np.max(eligible))
        min_neg = float(np.min(eligible))
        max_abs = float(max(abs(max_pos), abs(min_neg)))
        mean_cos = float(np.mean(eligible))
        std_cos = float(np.std(eligible, ddof=0))
        rms_cos = float(np.sqrt(np.mean(eligible * eligible)))
    else:
        max_pos = min_neg = max_abs = mean_cos = std_cos = rms_cos = None

    return {
        "layer": int(layer_idx),
        "n_units": n_units,
        "excluded_self": excluded_self,
        "max_positive_cosine": max_pos,
        "min_negative_cosine": min_neg,
        "max_abs_cosine": max_abs,
        "mean_cosine": mean_cos,
        "std_cosine": std_cos,
        "rms_cosine": rms_cos,
        "top_positive": top_positive,
        "top_negative": top_negative,
    }


def _finalize_cross_layer_result(
    query_layer: int,
    query_neuron: int,
    query_norm: float,
    n_layers: int,
    top_k: int,
    layers_dict: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    best_pos: dict[str, Any] | None = None
    best_neg: dict[str, Any] | None = None
    best_abs: dict[str, Any] | None = None

    for layer_idx, info in layers_dict.items():
        if layer_idx == query_layer:
            continue
        if info["top_positive"]:
            cand = info["top_positive"][0]
            if best_pos is None or cand["cosine"] > best_pos["cosine"]:
                best_pos = {"layer": layer_idx, "neuron": cand["neuron"], "cosine": cand["cosine"]}
            if best_abs is None or abs(cand["cosine"]) > abs(best_abs["cosine"]):
                best_abs = {
                    "layer": layer_idx,
                    "neuron": cand["neuron"],
                    "cosine": cand["cosine"],
                    "abs_cosine": abs(cand["cosine"]),
                    "sign": "positive" if cand["cosine"] >= 0.0 else "negative",
                }
        if info["top_negative"]:
            cand = info["top_negative"][0]
            if best_neg is None or cand["cosine"] < best_neg["cosine"]:
                best_neg = {"layer": layer_idx, "neuron": cand["neuron"], "cosine": cand["cosine"]}
            if best_abs is None or abs(cand["cosine"]) > abs(best_abs["cosine"]):
                best_abs = {
                    "layer": layer_idx,
                    "neuron": cand["neuron"],
                    "cosine": cand["cosine"],
                    "abs_cosine": abs(cand["cosine"]),
                    "sign": "negative" if cand["cosine"] < 0.0 else "positive",
                }

    return {
        "query_layer": int(query_layer),
        "query_neuron": int(query_neuron),
        "query_norm": float(query_norm),
        "n_layers": int(n_layers),
        "top_k": int(top_k),
        "layers": layers_dict,
        "best_other_layer_positive": best_pos,
        "best_other_layer_negative": best_neg,
        "best_other_layer_abs": best_abs,
    }


def cross_layer_alignment_many(
    down_proj_list: Sequence[Any],
    queries: Sequence[tuple[int, int]],
    top_k: int = DEFAULT_CROSS_LAYER_TOP_K,
) -> dict[tuple[int, int], dict[str, Any]]:
    """Compute cross-layer readout alignments for multiple `(layer, neuron)` queries in one pass."""
    n_layers = len(down_proj_list)
    if n_layers < 1:
        raise ValueError("down_proj_list must contain at least one layer")
    if top_k < 0:
        raise ValueError(f"top_k must be >= 0, got {top_k}")

    deduped_queries: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for q_layer_raw, q_neuron_raw in queries:
        q_layer, q_neuron = int(q_layer_raw), int(q_neuron_raw)
        if q_layer < 0 or q_layer >= n_layers:
            raise ValueError(f"query_layer {q_layer} out of bounds for n_layers={n_layers}")
        key = (q_layer, q_neuron)
        if key not in seen:
            seen.add(key)
            deduped_queries.append(key)

    if not deduped_queries:
        return {}

    # Extract normalized query vectors from their respective layers once.
    by_q_layer: dict[int, list[int]] = {}
    for q_layer, q_neuron in deduped_queries:
        by_q_layer.setdefault(q_layer, []).append(q_neuron)

    query_units: dict[tuple[int, int], torch.Tensor] = {}
    query_norms: dict[tuple[int, int], float] = {}
    hidden_size: int | None = None

    for q_layer, q_neurons in by_q_layer.items():
        w = _as_weight_f64(down_proj_list[q_layer])
        if hidden_size is None:
            hidden_size = int(w.shape[0])
        elif int(w.shape[0]) != hidden_size:
            raise ValueError(f"Layer {q_layer} hidden_size {w.shape[0]} != expected {hidden_size}")
        n_units_q = int(w.shape[1])
        for q_neuron in q_neurons:
            if q_neuron < 0 or q_neuron >= n_units_q:
                raise ValueError(f"query_neuron {q_neuron} out of bounds for layer {q_layer} (n_units={n_units_q})")
            vec = w[:, q_neuron]
            norm = float(torch.linalg.vector_norm(vec).item())
            query_norms[(q_layer, q_neuron)] = norm
            query_units[(q_layer, q_neuron)] = vec / norm if norm > 0.0 else torch.zeros_like(vec)

    assert hidden_size is not None
    query_mat = torch.stack([query_units[q] for q in deduped_queries], dim=0)  # [n_queries, hidden]
    per_query_layers: dict[tuple[int, int], dict[int, dict[str, Any]]] = {q: {} for q in deduped_queries}

    for layer_idx in range(n_layers):
        w = _as_weight_f64(down_proj_list[layer_idx])
        if int(w.shape[0]) != hidden_size:
            raise ValueError(f"Layer {layer_idx} hidden_size {w.shape[0]} != expected {hidden_size}")
        col_norms = torch.linalg.vector_norm(w, dim=0)  # [n_units_L]
        safe_norms = torch.where(col_norms > 0.0, col_norms, torch.ones_like(col_norms))
        w_unit = w / safe_norms.unsqueeze(0)
        w_unit[:, col_norms == 0.0] = 0.0

        # [n_queries, n_units_L]
        sims_all = (query_mat @ w_unit).clamp(-1.0, 1.0).numpy()
        col_norms_np = col_norms.numpy()

        for q_idx, (q_layer, q_neuron) in enumerate(deduped_queries):
            exclude = q_neuron if layer_idx == q_layer else None
            per_query_layers[(q_layer, q_neuron)][layer_idx] = _summarize_cross_layer_entry(
                layer_idx, sims_all[q_idx], col_norms_np, exclude, top_k
            )

    return {
        (q_layer, q_neuron): _finalize_cross_layer_result(
            q_layer,
            q_neuron,
            query_norms[(q_layer, q_neuron)],
            n_layers,
            top_k,
            per_query_layers[(q_layer, q_neuron)],
        )
        for q_layer, q_neuron in deduped_queries
    }


def cross_layer_alignment(
    down_proj_list: Sequence[Any],
    query_layer: int,
    query_neuron: int,
    top_k: int = DEFAULT_CROSS_LAYER_TOP_K,
) -> dict[str, Any]:
    """Compute top signed and antipodal cosine alignments of W_down[query_layer][:, query_neuron] across all layers."""
    return cross_layer_alignment_many(
        down_proj_list, [(int(query_layer), int(query_neuron))], top_k=top_k
    )[(int(query_layer), int(query_neuron))]


def load_panel_entries(panel_path: Path) -> list[dict[str, Any]]:
    """Load prospective ranking panel metadata from a frozen panel.json file."""
    data = json.loads(panel_path.read_text())
    if not isinstance(data, list) or not data:
        raise ValueError(f"Expected non-empty JSON list in {panel_path}")
    entries: list[dict[str, Any]] = []
    for row in data:
        if "neuron" not in row or "layer" not in row:
            raise ValueError(f"Panel entry missing 'neuron' or 'layer': {row}")
        entries.append(dict(row))
    return entries


def analyze_swiglu_geometry(
    model: Any,
    studied_neurons: Mapping[int, Sequence[int]],
    panel_entries: Sequence[Mapping[str, Any]],
    named_partners: Mapping[tuple[int, int], Sequence[int]] | None = None,
    *,
    k: int = DEFAULT_K,
    null_pairs: int = DEFAULT_NULL_PAIRS,
    seed: int = DEFAULT_SEED,
    cross_layer_top_k: int = DEFAULT_CROSS_LAYER_TOP_K,
    model_name: str = DEFAULT_MODEL,
    revision: str = DEFAULT_REVISION,
) -> dict[str, Any]:
    """Run all three SwiGLU weight-geometry analyses on a loaded CausalLM model."""
    layers = model.model.layers
    n_layers = len(layers)
    named_partners = named_partners or {}

    panel_by_layer: dict[int, list[dict[str, Any]]] = {}
    for entry in panel_entries:
        layer_idx = int(entry["layer"])
        panel_by_layer.setdefault(layer_idx, []).append(dict(entry))

    target_layers = sorted(set(int(l) for l in studied_neurons.keys()) | set(panel_by_layer.keys()))

    # Collect per-layer query lists and partner maps.
    layer_metric_ids: dict[int, list[int]] = {}
    layer_neighbor_ids: dict[int, list[int]] = {}
    layer_partner_maps: dict[int, dict[int, list[int]]] = {}

    for layer_idx in target_layers:
        studied_ids = [int(n) for n in studied_neurons.get(layer_idx, [])]
        panel_ids = [int(e["neuron"]) for e in panel_by_layer.get(layer_idx, [])]
        partner_map: dict[int, list[int]] = {}
        extra_partner_ids: list[int] = []
        for (pl, pq), p_list in named_partners.items():
            if int(pl) == layer_idx:
                partner_map[int(pq)] = [int(p) for p in p_list]
                extra_partner_ids.extend(int(p) for p in p_list)

        n_units_layer = int(layers[layer_idx].mlp.gate_proj.weight.shape[0])
        layer_neighbor_ids[layer_idx] = _dedupe_int_ids(studied_ids + panel_ids, n_units_layer)
        layer_metric_ids[layer_idx] = _dedupe_int_ids(
            studied_ids + panel_ids + extra_partner_ids, n_units_layer
        )
        layer_partner_maps[layer_idx] = partner_map

    # 1 & 2. Per-layer SwiGLU metrics + calibrated neighbors (down, gate, up).
    swiglu_metrics: dict[str, Any] = {}
    calibrated_by_layer: dict[str, Any] = {}

    for layer_idx in target_layers:
        mlp = layers[layer_idx].mlp
        swiglu_metrics[str(layer_idx)] = extract_swiglu_metrics(mlp, layer_metric_ids[layer_idx])
        q_ids = layer_neighbor_ids[layer_idx]
        p_map = layer_partner_maps[layer_idx] or None
        calibrated_by_layer[str(layer_idx)] = {
            "down_proj": calibrated_neighbors(
                mlp.down_proj.weight,
                q_ids,
                k=k,
                null_pairs=null_pairs,
                seed=seed,
                partner_ids=p_map,
                transpose=True,
            ),
            "gate_proj": calibrated_neighbors(
                mlp.gate_proj.weight,
                q_ids,
                k=k,
                null_pairs=null_pairs,
                seed=seed,
                partner_ids=p_map,
                transpose=False,
            ),
            "up_proj": calibrated_neighbors(
                mlp.up_proj.weight,
                q_ids,
                k=k,
                null_pairs=null_pairs,
                seed=seed,
                partner_ids=p_map,
                transpose=False,
            ),
        }

    # 3. Cross-layer alignment across all layers for all studied + panel neurons.
    all_cross_queries: list[tuple[int, int]] = []
    for layer_idx in target_layers:
        for n in layer_neighbor_ids[layer_idx]:
            all_cross_queries.append((layer_idx, n))

    down_proj_list = [layer.mlp.down_proj for layer in layers]
    cross_raw = cross_layer_alignment_many(down_proj_list, all_cross_queries, top_k=cross_layer_top_k)
    cross_by_key = {f"L{layer_idx}_N{n}": res for (layer_idx, n), res in cross_raw.items()}

    # Build prospective panel summary table (L14 in Qwen3-4B; inferred for synthetic models).
    panel_layers = sorted(panel_by_layer.keys())
    panel_layer = panel_layers[0] if len(panel_layers) == 1 else 14
    panel_layer_str = str(panel_layer)
    panel_entries_selected = panel_by_layer.get(panel_layer, [])
    panel_rows: list[dict[str, Any]] = []
    for entry in panel_entries_selected:
        n = int(entry["neuron"])
        key = f"L{panel_layer}_N{n}"
        m = swiglu_metrics[panel_layer_str]["neurons"][n]
        nb = calibrated_by_layer[panel_layer_str]["down_proj"]["queries"][n]
        cl = cross_by_key[key]
        pos1 = nb["positive_neighbors"][0] if nb["positive_neighbors"] else None
        neg1 = nb["negative_neighbors"][0] if nb["negative_neighbors"] else None
        best_abs = cl["best_other_layer_abs"]
        panel_rows.append(
            {
                "key": key,
                "layer": panel_layer,
                "neuron": n,
                "stratum": entry.get("stratum"),
                "legacy_contrast": entry.get("legacy_contrast"),
                "pooled_d": entry.get("pooled_d"),
                "panel_column_norm": entry.get("column_norm"),
                "gate_norm": m["gate_norm"],
                "up_norm": m["up_norm"],
                "down_norm": m["down_norm"],
                "gate_up_cosine": m["gate_up_cosine"],
                "gate_norm_percentile": m["gate_norm_percentile"],
                "up_norm_percentile": m["up_norm_percentile"],
                "down_norm_percentile": m["down_norm_percentile"],
                "down_top1_pos_neuron": pos1["neuron"] if pos1 else None,
                "down_top1_pos_cosine": pos1["cosine"] if pos1 else None,
                "down_top1_pos_z": pos1["z_score"] if pos1 else None,
                "down_top1_pos_tail_pct": pos1["empirical_tail_percentile"] if pos1 else None,
                "down_top1_neg_neuron": neg1["neuron"] if neg1 else None,
                "down_top1_neg_cosine": neg1["cosine"] if neg1 else None,
                "down_top1_neg_z": neg1["z_score"] if neg1 else None,
                "down_top1_neg_tail_pct": neg1["empirical_tail_percentile"] if neg1 else None,
                "best_other_layer_abs_layer": best_abs["layer"] if best_abs else None,
                "best_other_layer_abs_neuron": best_abs["neuron"] if best_abs else None,
                "best_other_layer_abs_cosine": best_abs["cosine"] if best_abs else None,
            }
        )

    by_stratum: dict[str, dict[str, Any]] = {}
    for row in panel_rows:
        st = str(row["stratum"])
        by_stratum.setdefault(st, {"count": 0, "_rows": []})
        by_stratum[st]["count"] += 1
        by_stratum[st]["_rows"].append(row)

    for st, bucket in by_stratum.items():
        rows_st = bucket.pop("_rows")
        for field in [
            "gate_norm",
            "up_norm",
            "down_norm",
            "gate_up_cosine",
            "down_top1_pos_cosine",
            "down_top1_neg_cosine",
        ]:
            vals = [float(r[field]) for r in rows_st if r[field] is not None]
            bucket[f"mean_{field}"] = float(np.mean(vals)) if vals else None
            bucket[f"median_{field}"] = float(np.median(vals)) if vals else None
        abs_cl = [abs(float(r["best_other_layer_abs_cosine"])) for r in rows_st if r["best_other_layer_abs_cosine"] is not None]
        bucket["mean_best_other_layer_abs_cosine"] = float(np.mean(abs_cl)) if abs_cl else None

    hidden_size = int(layers[0].mlp.gate_proj.weight.shape[1])
    intermediate_size = int(layers[0].mlp.gate_proj.weight.shape[0])

    return {
        "config": {
            "model": model_name,
            "revision": revision,
            "seed": int(seed),
            "k": int(k),
            "null_pairs": int(null_pairs),
            "cross_layer_top_k": int(cross_layer_top_k),
            "n_layers": int(n_layers),
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "studied_neurons": {str(l): [int(n) for n in ns] for l, ns in sorted(studied_neurons.items())},
            "named_partners": {f"L{l}_N{q}": [int(p) for p in ps] for (l, q), ps in sorted(named_partners.items())},
            "panel_layer": panel_layer,
            "panel_count": len(panel_rows),
            "panel_neurons": [r["neuron"] for r in panel_rows],
        },
        "swiglu_metrics": swiglu_metrics,
        "calibrated_neighbors": calibrated_by_layer,
        "cross_layer_alignment": cross_by_key,
        "panel_L14_summary": {
            "n_panel": len(panel_rows),
            "by_stratum": by_stratum,
            "entries": panel_rows,
        },
    }


def _fmt_opt(val: float | None, fmt: str = "+.4f") -> str:
    return "n/a" if val is None else format(val, fmt)


def render_report(summary: Mapping[str, Any], manifest: Mapping[str, Any] | None = None) -> str:
    """Render a concise Markdown report summarizing SwiGLU weight geometry."""
    cfg = summary["config"]
    lines = [
        "# SwiGLU Weight Geometry Diagnostics",
        "",
        f"- Model: `{cfg['model']}`",
        f"- Revision: `{cfg['revision']}`",
        f"- Architecture: {cfg['n_layers']} layers, hidden_size={cfg['hidden_size']}, intermediate_size={cfg['intermediate_size']}",
        f"- Calibration: float64 weight math, k={cfg['k']}, null_pairs={cfg['null_pairs']}, seed={cfg['seed']}, cross_layer_top_k={cfg['cross_layer_top_k']}",
        "- Mode: weight-only geometry (`enable_thinking=False`, no prompt generation).",
    ]
    if manifest is not None and "packages" in manifest:
        pkgs = manifest["packages"]
        lines.append(
            f"- Stack: torch {pkgs.get('torch')}, transformers {pkgs.get('transformers')}, "
            f"numpy {pkgs.get('numpy')}, device={manifest.get('device')}, load_dtype={manifest.get('load_dtype')}, "
            f"analysis_dtype={manifest.get('analysis_dtype')}."
        )

    lines += [
        "",
        "## 1. Studied Candidates — SwiGLU Norms and Gate/Up Alignment",
        "",
        "| Unit | gate_norm (pct) | up_norm (pct) | down_norm (pct) | gate_up_cos (pct) | gate/up ratio |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for layer_str, neuron_list in cfg["studied_neurons"].items():
        layer_metrics = summary["swiglu_metrics"][layer_str]["neurons"]
        for n in neuron_list:
            m = layer_metrics[n] if n in layer_metrics else layer_metrics[str(n)]
            lines.append(
                f"| L{layer_str} N{n} | {m['gate_norm']:.4f} ({m['gate_norm_percentile']:.1f}%) | "
                f"{m['up_norm']:.4f} ({m['up_norm_percentile']:.1f}%) | "
                f"{m['down_norm']:.4f} ({m['down_norm_percentile']:.1f}%) | "
                f"{m['gate_up_cosine']:+.4f} ({m['gate_up_cosine_percentile']:.1f}%) | "
                f"{_fmt_opt(m['gate_to_up_norm_ratio'], '.3f')} |"
            )

    lines += [
        "",
        "## 2. Studied Candidates — Null-Calibrated Top-1 Positive and Antipodal Neighbors",
        "",
        "| Unit | Projection | Null mean ± std | Top-1 (+) | Top-1 (-) antipodal |",
        "|---|---|---:|---|---|",
    ]
    for layer_str, neuron_list in cfg["studied_neurons"].items():
        for n in neuron_list:
            for proj in ("down_proj", "gate_proj", "up_proj"):
                block = summary["calibrated_neighbors"][layer_str][proj]
                null = block["null"]
                q_dict = block["queries"]
                q = q_dict[n] if n in q_dict else q_dict[str(n)]
                p1 = q["positive_neighbors"][0] if q["positive_neighbors"] else None
                n1 = q["negative_neighbors"][0] if q["negative_neighbors"] else None
                p1_str = (
                    f"N{p1['neuron']} cos={p1['cosine']:+.4f} (z={_fmt_opt(p1['z_score'], '+.2f')}, tail={p1['empirical_tail_percentile']:.3f}%)"
                    if p1
                    else "n/a"
                )
                n1_str = (
                    f"N{n1['neuron']} cos={n1['cosine']:+.4f} (z={_fmt_opt(n1['z_score'], '+.2f')}, tail={n1['empirical_tail_percentile']:.3f}%)"
                    if n1
                    else "n/a"
                )
                lines.append(
                    f"| L{layer_str} N{n} | {proj} | {null['mean']:+.5f} ± {null['std']:.5f} | {p1_str} | {n1_str} |"
                )

    if cfg.get("named_partners"):
        lines += [
            "",
            "## 3. Named Partner Lookups",
            "",
            "| Query | Partner | Projection | Cosine | z-score | Empirical Pct | Tail % | Pos Rank | Neg Rank |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for query_key, partner_list in cfg["named_partners"].items():
            layer_str = query_key.split("_")[0][1:]
            q_num = int(query_key.split("_N")[1])
            for partner in partner_list:
                for proj in ("down_proj", "gate_proj", "up_proj"):
                    q_dict = summary["calibrated_neighbors"][layer_str][proj]["queries"]
                    q = q_dict[q_num] if q_num in q_dict else q_dict[str(q_num)]
                    np_dict = q["named_partners"]
                    p = np_dict[partner] if partner in np_dict else np_dict[str(partner)]
                    lines.append(
                        f"| {query_key} | N{partner} | {proj} | {p['cosine']:+.4f} | "
                        f"{_fmt_opt(p['z_score'], '+.2f')} | {p['empirical_percentile']:.2f}% | "
                        f"{p['empirical_tail_percentile']:.3f}% | {p['positive_rank']} | {p['negative_rank']} |"
                    )

    lines += [
        "",
        "## 4. Studied Candidates — Cross-Layer Readout Alignment (`down_proj`)",
        "",
        "| Unit | Best Other Layer (+) | Best Other Layer (-) | Best Other Layer (|cos|) | Same-Layer Top (+) | Same-Layer Top (-) |",
        "|---|---|---|---|---|---|",
    ]
    for layer_str, neuron_list in cfg["studied_neurons"].items():
        for n in neuron_list:
            key = f"L{layer_str}_N{n}"
            cl = summary["cross_layer_alignment"][key]
            bp = cl["best_other_layer_positive"]
            bn = cl["best_other_layer_negative"]
            ba = cl["best_other_layer_abs"]
            same = cl["layers"][int(layer_str)] if int(layer_str) in cl["layers"] else cl["layers"][layer_str]
            sp = same["top_positive"][0] if same["top_positive"] else None
            sn = same["top_negative"][0] if same["top_negative"] else None
            bp_str = f"L{bp['layer']} N{bp['neuron']} ({bp['cosine']:+.4f})" if bp else "n/a"
            bn_str = f"L{bn['layer']} N{bn['neuron']} ({bn['cosine']:+.4f})" if bn else "n/a"
            ba_str = f"L{ba['layer']} N{ba['neuron']} ({ba['cosine']:+.4f})" if ba else "n/a"
            sp_str = f"N{sp['neuron']} ({sp['cosine']:+.4f})" if sp else "n/a"
            sn_str = f"N{sn['neuron']} ({sn['cosine']:+.4f})" if sn else "n/a"
            lines.append(f"| {key} | {bp_str} | {bn_str} | {ba_str} | {sp_str} | {sn_str} |")

    panel_sum = summary["panel_L14_summary"]
    lines += [
        "",
        f"## 5. Prospective L{cfg.get('panel_layer', 14)} Panel Summary (n={panel_sum['n_panel']})",
        "",
        "| Stratum | n | mean gate_norm | mean up_norm | mean down_norm | mean gate_up_cos | mean top1 (+) cos | mean top1 (-) cos | mean best other-layer |cos| |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for stratum, st in panel_sum["by_stratum"].items():
        lines.append(
            f"| {stratum} | {st['count']} | {_fmt_opt(st['mean_gate_norm'], '.4f')} | "
            f"{_fmt_opt(st['mean_up_norm'], '.4f')} | {_fmt_opt(st['mean_down_norm'], '.4f')} | "
            f"{_fmt_opt(st['mean_gate_up_cosine'], '+.4f')} | {_fmt_opt(st['mean_down_top1_pos_cosine'], '+.4f')} | "
            f"{_fmt_opt(st['mean_down_top1_neg_cosine'], '+.4f')} | "
            f"{_fmt_opt(st['mean_best_other_layer_abs_cosine'], '.4f')} |"
        )

    lines += [
        "",
        "| Panel Unit | Stratum | pooled_d | gate_norm | up_norm | down_norm | gate_up_cos | down top1 (+) | down top1 (-) | best other-layer |",
        "|---|---|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for r in panel_sum["entries"]:
        pos_str = f"N{r['down_top1_pos_neuron']} ({r['down_top1_pos_cosine']:+.4f}, z={_fmt_opt(r['down_top1_pos_z'], '+.1f')})" if r["down_top1_pos_neuron"] is not None else "n/a"
        neg_str = f"N{r['down_top1_neg_neuron']} ({r['down_top1_neg_cosine']:+.4f}, z={_fmt_opt(r['down_top1_neg_z'], '+.1f')})" if r["down_top1_neg_neuron"] is not None else "n/a"
        cl_str = (
            f"L{r['best_other_layer_abs_layer']} N{r['best_other_layer_abs_neuron']} ({r['best_other_layer_abs_cosine']:+.4f})"
            if r["best_other_layer_abs_layer"] is not None
            else "n/a"
        )
        lines.append(
            f"| {r['key']} | {r['stratum']} | {_fmt_opt(r['pooled_d'], '+.3f')} | "
            f"{r['gate_norm']:.4f} | {r['up_norm']:.4f} | {r['down_norm']:.4f} | "
            f"{r['gate_up_cosine']:+.4f} | {pos_str} | {neg_str} | {cl_str} |"
        )

    return "\n".join(lines) + "\n"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="New non-existent output directory")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="HuggingFace model ID")
    parser.add_argument("--revision", default=DEFAULT_REVISION, help="Pinned model revision SHA")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed")
    parser.add_argument("--null-pairs", type=int, default=DEFAULT_NULL_PAIRS, help="Random non-self pairs for null calibration")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="Top-k positive and negative neighbors per query")
    parser.add_argument("--cross-layer-top-k", type=int, default=DEFAULT_CROSS_LAYER_TOP_K, help="Top-k cross-layer alignments per layer")
    parser.add_argument("--panel-path", type=Path, default=DEFAULT_PANEL_PATH, help="Frozen L14 prospective panel JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parent
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)

    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM
    panel_path = args.panel_path
    if not panel_path.is_absolute() and not panel_path.exists():
        candidate = root / panel_path
        if candidate.exists():
            panel_path = candidate
    panel_path = panel_path.resolve()
    panel_entries = load_panel_entries(panel_path)

    snapshot = Path(snapshot_download(args.model, revision=args.revision, local_files_only=True))
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    device = "cpu"
    load_dtype = torch.bfloat16
    started_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    start = time.monotonic()

    manifest: dict[str, Any] = {
        "started_utc": started_utc,
        "model": args.model,
        "revision": snapshot.name,
        "requested_revision": args.revision,
        "snapshot": str(snapshot),
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": {
            p: importlib.metadata.version(p)
            for p in ["torch", "transformers", "numpy", "scipy", "safetensors", "huggingface-hub"]
        },
        "device": device,
        "dtype": "bfloat16",
        "load_dtype": "bfloat16",
        "analysis_dtype": "float64",
        "enable_thinking": False,
        "weight_only": True,
        "seed": int(args.seed),
        "null_pairs": int(args.null_pairs),
        "k": int(args.k),
        "cross_layer_top_k": int(args.cross_layer_top_k),
        "source_sha256": {},
        "input_sha256": {panel_path.name: _file_sha256(panel_path)},
        "input_paths": {"panel": str(panel_path)},
        "snapshot_sha256": {},
    }

    for name in ["swiglu_geometry.py", "pyproject.toml", "uv.lock"]:
        p = root / name
        if p.exists():
            manifest["source_sha256"][name] = _file_sha256(p)
    for name in ["config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors.index.json"]:
        p = snapshot / name
        if p.exists():
            manifest["snapshot_sha256"][name] = _file_sha256(p)

    print(f"Loading pinned checkpoint {args.model}@{snapshot.name} on {device} (bfloat16)...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(snapshot), dtype=load_dtype, local_files_only=True
    ).to(device).eval()

    manifest["model_config"] = model.config.to_dict()
    manifest["checkpoint_files"] = {
        p.name: p.stat().st_size for p in sorted(snapshot.glob("*.safetensors"))
    }
    manifest["studied_mlp_weight_sha256"] = {
        str(layer): {
            "gate_proj": _tensor_sha256(model.model.layers[layer].mlp.gate_proj.weight),
            "up_proj": _tensor_sha256(model.model.layers[layer].mlp.up_proj.weight),
            "down_proj": _tensor_sha256(model.model.layers[layer].mlp.down_proj.weight),
        }
        for layer in sorted(STUDIED_NEURONS.keys())
    }
    manifest["all_layers_down_proj_sha256"] = {
        str(layer): _tensor_sha256(model.model.layers[layer].mlp.down_proj.weight)
        for layer in range(len(model.model.layers))
    }

    summary = analyze_swiglu_geometry(
        model,
        STUDIED_NEURONS,
        panel_entries,
        NAMED_PARTNERS,
        k=args.k,
        null_pairs=args.null_pairs,
        seed=args.seed,
        cross_layer_top_k=args.cross_layer_top_k,
        model_name=args.model,
        revision=snapshot.name,
    )

    summary_path = out / "swiglu_geometry_summary.json"
    report_path = out / "REPORT.md"
    manifest_path = out / "manifest.json"

    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    report_path.write_text(render_report(summary, manifest))

    manifest["completed_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    manifest["elapsed_seconds"] = time.monotonic() - start
    manifest["artifact_sha256"] = {
        summary_path.name: _file_sha256(summary_path),
        report_path.name: _file_sha256(report_path),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")

    print(f"SWIGLU GEOMETRY COMPLETE: {report_path} ({manifest['elapsed_seconds']:.2f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
