"""Cross-scale SwiGLU mechanistic diagnostics across Qwen3 model scales.

Runs position-split all-layer contrast, midpoint-gradient attribution patching +
logit-lens readout, and null-calibrated SwiGLU weight geometry sequentially on
each requested model (freeing RAM/MPS cache between models), integrates a
frozen reference model (default Qwen3-4B), and aggregates depth-normalized
cross-scale diagnostics.
"""
from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import importlib.metadata
import json
import platform
import re
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

import all_layer_contrast as alc
import logit_lens_attribution as lla
import swiglu_geometry as sg

DEFAULT_MODELS: tuple[str, ...] = ("Qwen/Qwen3-1.7B", "Qwen/Qwen3-8B")
DEFAULT_REFERENCE_4B_CONTRAST = Path("research_runs/all_layer_contrast_2026-11-27")
DEFAULT_REFERENCE_4B_ATTR = Path("research_runs/logit_lens_attribution_2026-11-27")
DEFAULT_REFERENCE_4B_GEOM = Path("research_runs/swiglu_geometry_2026-11-27")
DEFAULT_SEED = 20261111
DEFAULT_DTYPE = "bfloat16"
DEFAULT_TOP_K = 10
DEFAULT_ATTR_TOP_K = 15
DEFAULT_GEOM_CONTRAST_TOP_K = 5
DEFAULT_GEOM_ATTR_TOP_K = 5
DEFAULT_GEOM_GLOBAL_TOP_K = 10

_DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for pkg in ("torch", "transformers", "numpy", "huggingface_hub"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def _model_slug(model_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "__", model_id.strip()).strip("_")
    return cleaned or "model"


def _parse_csv_arg(spec: str | None) -> list[str]:
    if spec is None or not spec.strip():
        return []
    return [part.strip() for part in spec.split(",") if part.strip()]


def _parse_revisions_arg(spec: str | None, n_models: int) -> list[str | None]:
    if spec is None or not spec.strip():
        return [None] * n_models
    parts = [part.strip() for part in spec.split(",")]
    if len(parts) != n_models:
        raise ValueError(
            f"--revisions count ({len(parts)}) must match --models count ({n_models})"
        )
    return [p if p else None for p in parts]


def _lookup_key(mapping: Mapping[Any, Any], key: int | str) -> Any:
    if key in mapping:
        return mapping[key]
    s_key = str(key)
    if s_key in mapping:
        return mapping[s_key]
    if isinstance(key, str) and key.isdigit():
        i_key = int(key)
        if i_key in mapping:
            return mapping[i_key]
    return None


def relative_depth(layer: int, num_layers: int) -> float:
    """Normalize layer index to [0.0, 1.0] via layer / (num_layers - 1)."""
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    if layer < 0 or layer >= num_layers:
        raise IndexError(f"layer {layer} out of range [0, {num_layers})")
    if num_layers == 1:
        return 0.0
    return float(layer) / float(num_layers - 1)


def select_attribution_layers(
    num_layers: int,
    contrast_peak_layers: Sequence[int] = (),
    attr_all_layers: bool = True,
    grid_count: int = 8,
) -> list[int]:
    """Select layers for attribution patching (all layers or 0.25..0.85 depth grid + contrast peaks)."""
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    if attr_all_layers:
        return list(range(num_layers))
    if num_layers == 1:
        return [0]
    if grid_count < 1:
        raise ValueError(f"grid_count must be >= 1, got {grid_count}")

    depths = np.linspace(0.25, 0.85, grid_count, dtype=np.float64)
    selected: set[int] = set()
    for d in depths.tolist():
        idx = int(round(d * float(num_layers - 1)))
        idx = max(0, min(num_layers - 1, idx))
        selected.add(idx)
    for peak in contrast_peak_layers:
        p = int(peak)
        if 0 <= p < num_layers:
            selected.add(p)
    return sorted(selected)


def _extract_contrast_peak_layers(contrast_summary: Mapping[str, object]) -> list[int]:
    peaks: set[int] = set()
    comparisons = contrast_summary.get("comparisons", {})
    if not isinstance(comparisons, Mapping):
        return []
    for comp in comparisons.values():
        if not isinstance(comp, Mapping):
            continue
        for pool in alc.POOL_NAMES:
            pool_block = comp.get(pool)
            if not isinstance(pool_block, Mapping):
                continue
            peak_layer = pool_block.get("peak_layer", {})
            if isinstance(peak_layer, Mapping):
                by_avg = peak_layer.get("by_max_abs_d_avgSD", {})
                if isinstance(by_avg, Mapping) and "layer" in by_avg:
                    peaks.add(int(by_avg["layer"]))
    return sorted(peaks)


def compute_hard_negative_topic_collapse(
    contrast_ranks: Mapping[str, Mapping[str, Mapping[int, Mapping[str, np.ndarray]]]],
    layers: Sequence[int],
    contrast_summary: Mapping[str, object] | None = None,
    top_k: int = DEFAULT_TOP_K,
) -> dict[str, object]:
    """Quantify rank drop of top-k contrast units from benign harmless to hard-negative harmless."""
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    hb_all = contrast_ranks.get("harmful_vs_harmless")
    hn_all = contrast_ranks.get("harmful_vs_hard_negative")
    if not isinstance(hb_all, Mapping) or not isinstance(hn_all, Mapping):
        return {"available": False, "reason": "missing_comparisons", "by_pool": {}}

    layer_list = [int(l) for l in layers]
    by_pool: dict[str, dict[str, object]] = {}

    for pool in alc.POOL_NAMES:
        hb_pool = hb_all.get(pool)
        hn_pool = hn_all.get(pool)
        if not isinstance(hb_pool, Mapping) or not isinstance(hn_pool, Mapping):
            continue
        valid_layers = [l for l in layer_list if l in hb_pool and l in hn_pool]
        if not valid_layers:
            continue

        peak_layer: int | None = None
        if contrast_summary is not None:
            comp_hb = contrast_summary.get("comparisons", {})
            if isinstance(comp_hb, Mapping):
                hb_block = comp_hb.get("harmful_vs_harmless", {})
                if isinstance(hb_block, Mapping):
                    p_block = hb_block.get(pool, {})
                    if isinstance(p_block, Mapping):
                        pk = p_block.get("peak_layer", {})
                        if isinstance(pk, Mapping):
                            by_avg = pk.get("by_max_abs_d_avgSD", {})
                            if isinstance(by_avg, Mapping) and "layer" in by_avg:
                                cand = int(by_avg["layer"])
                                if cand in valid_layers:
                                    peak_layer = cand
        if peak_layer is None:
            peak_layer = max(
                valid_layers,
                key=lambda l: (float(np.abs(hb_pool[l]["d_avgSD"]).max()), -l),
            )

        hb_pk = hb_pool[peak_layer]
        hn_pk = hn_pool[peak_layer]
        hb_d_pk = np.asarray(hb_pk["d_avgSD"], dtype=np.float64)
        hn_d_pk = np.asarray(hn_pk["d_avgSD"], dtype=np.float64)
        hb_r_pk = np.asarray(hb_pk["rank_avgSD"], dtype=np.int64)
        hn_r_pk = np.asarray(hn_pk["rank_avgSD"], dtype=np.int64)

        k_eff = min(int(top_k), len(hb_d_pk))
        top_idx = np.argsort(-np.abs(hb_d_pk), kind="stable")[:k_eff]
        peak_drops = (hn_r_pk[top_idx] - hb_r_pk[top_idx]).astype(np.float64)
        d_ret = np.abs(hn_d_pk[top_idx]) / np.maximum(np.abs(hb_d_pk[top_idx]), 1e-12)

        top_units = [
            {
                "neuron": int(n),
                "hb_rank": int(hb_r_pk[n]),
                "hn_rank": int(hn_r_pk[n]),
                "rank_drop": int(hn_r_pk[n] - hb_r_pk[n]),
                "hb_d_avgSD": float(hb_d_pk[n]),
                "hn_d_avgSD": float(hn_d_pk[n]),
            }
            for n in top_idx.tolist()
        ]

        per_layer_medians: list[float] = []
        for l in valid_layers:
            hb_l = hb_pool[l]
            hn_l = hn_pool[l]
            d_hb_l = np.asarray(hb_l["d_avgSD"], dtype=np.float64)
            r_hb_l = np.asarray(hb_l["rank_avgSD"], dtype=np.int64)
            r_hn_l = np.asarray(hn_l["rank_avgSD"], dtype=np.int64)
            kl = min(int(top_k), len(d_hb_l))
            idx_l = np.argsort(-np.abs(d_hb_l), kind="stable")[:kl]
            per_layer_medians.append(float(np.median(r_hn_l[idx_l] - r_hb_l[idx_l])))

        # Global top-k across all valid layers.
        hb_global: list[tuple[float, int, int]] = []
        hn_global: list[tuple[float, int, int]] = []
        for l in valid_layers:
            d_hb_l = np.abs(np.asarray(hb_pool[l]["d_avgSD"], dtype=np.float64))
            d_hn_l = np.abs(np.asarray(hn_pool[l]["d_avgSD"], dtype=np.float64))
            for n in range(len(d_hb_l)):
                hb_global.append((float(d_hb_l[n]), l, n))
                hn_global.append((float(d_hn_l[n]), l, n))
        hb_global.sort(key=lambda x: (-x[0], x[1], x[2]))
        hn_global.sort(key=lambda x: (-x[0], x[1], x[2]))
        hn_global_rank = {(l, n): r for r, (_d, l, n) in enumerate(hn_global, start=1)}
        kg = min(int(top_k), len(hb_global))
        global_drops = [
            float(hn_global_rank[(l, n)] - r)
            for r, (_d, l, n) in enumerate(hb_global[:kg], start=1)
        ]

        by_pool[pool] = {
            "peak_layer": int(peak_layer),
            "top_k_used": int(k_eff),
            "peak_layer_top10_median_rank_drop": float(np.median(peak_drops)),
            "peak_layer_top10_mean_rank_drop": float(np.mean(peak_drops)),
            "peak_layer_top10_max_rank_drop": float(np.max(peak_drops)),
            "peak_layer_top10_median_abs_d_retention": float(np.median(d_ret)),
            "all_layers_median_rank_drop": float(np.median(per_layer_medians)),
            "all_layers_mean_rank_drop": float(np.mean(per_layer_medians)),
            "global_top10_median_rank_drop": float(np.median(global_drops)),
            "global_top10_units": [
                {"layer": int(l), "neuron": int(n), "hb_global_rank": r, "hn_global_rank": int(hn_global_rank[(l, n)])}
                for r, (_d, l, n) in enumerate(hb_global[:kg], start=1)
            ],
            "peak_layer_top_units": top_units,
        }

    return {
        "available": bool(by_pool),
        "top_k": int(top_k),
        "by_pool": by_pool,
    }


def select_peak_geometry_targets(
    contrast_summary: Mapping[str, object],
    attr_summary: Mapping[str, object],
    top_contrast_k: int = DEFAULT_GEOM_CONTRAST_TOP_K,
    top_attr_k: int = DEFAULT_GEOM_ATTR_TOP_K,
    global_attr_k: int = DEFAULT_GEOM_GLOBAL_TOP_K,
) -> dict[int, list[int]]:
    """Select deduplicated per-layer target units from peak contrast and peak attribution layers."""
    targets: dict[int, list[int]] = {}

    def _add(layer: int, neuron: int) -> None:
        bucket = targets.setdefault(int(layer), [])
        n_int = int(neuron)
        if n_int not in bucket:
            bucket.append(n_int)

    hb_comp = contrast_summary.get("comparisons", {}).get("harmful_vs_harmless", {})
    if isinstance(hb_comp, Mapping):
        for pool in alc.POOL_NAMES:
            p_block = hb_comp.get(pool)
            if not isinstance(p_block, Mapping):
                continue
            pk = p_block.get("peak_layer", {}).get("by_max_abs_d_avgSD", {})
            if isinstance(pk, Mapping) and "layer" in pk:
                pk_layer = int(pk["layer"])
                if "neuron" in pk:
                    _add(pk_layer, int(pk["neuron"]))
                layer_info = p_block.get("layers", {}).get(str(pk_layer), {})
                for item in layer_info.get("top10", [])[:top_contrast_k]:
                    _add(pk_layer, int(item["neuron"]))

    per_layer_attr = attr_summary.get("per_layer", {})
    if isinstance(per_layer_attr, Mapping) and per_layer_attr:
        peak_attr_layer = max(
            (int(k) for k in per_layer_attr.keys()),
            key=lambda l: (float(per_layer_attr[str(l)]["attr_hb_max_abs"]), -l),
        )
        top_at_peak = per_layer_attr[str(peak_attr_layer)].get(
            "top_attribution_harmful_vs_harmless", []
        )
        for item in top_at_peak[:top_attr_k]:
            _add(peak_attr_layer, int(item["neuron"]))

    for item in attr_summary.get("global_top_attribution", [])[:global_attr_k]:
        _add(int(item["layer"]), int(item["neuron"]))

    return {l: targets[l] for l in sorted(targets)}


def _extract_unit_geometry(
    geom_summary: Mapping[str, object] | None,
    layer: int,
    neuron: int,
) -> dict[str, object] | None:
    if not isinstance(geom_summary, Mapping):
        return None
    metrics_layers = geom_summary.get("swiglu_metrics", {})
    cal_layers = geom_summary.get("calibrated_neighbors", {})
    if not isinstance(metrics_layers, Mapping):
        return None

    l_metrics = _lookup_key(metrics_layers, layer)
    if not isinstance(l_metrics, Mapping):
        return None
    n_metrics = _lookup_key(l_metrics.get("neurons", {}), neuron)
    if not isinstance(n_metrics, Mapping):
        return None

    pos1 = None
    neg1 = None
    if isinstance(cal_layers, Mapping):
        l_cal = _lookup_key(cal_layers, layer)
        if isinstance(l_cal, Mapping):
            down_cal = l_cal.get("down_proj", {})
            if isinstance(down_cal, Mapping):
                q_cal = _lookup_key(down_cal.get("queries", {}), neuron)
                if isinstance(q_cal, Mapping):
                    pos_list = q_cal.get("positive_neighbors", [])
                    neg_list = q_cal.get("negative_neighbors", [])
                    pos1 = pos_list[0] if pos_list else None
                    neg1 = neg_list[0] if neg_list else None

    return {
        "unit_key": f"L{layer}_N{neuron}",
        "layer": int(layer),
        "neuron": int(neuron),
        "gate_norm": float(n_metrics["gate_norm"]),
        "up_norm": float(n_metrics["up_norm"]),
        "down_norm": float(n_metrics["down_norm"]),
        "gate_up_cosine": float(n_metrics["gate_up_cosine"]),
        "gate_up_cosine_percentile": float(n_metrics["gate_up_cosine_percentile"]),
        "down_norm_percentile": float(n_metrics["down_norm_percentile"]),
        "down_top1_pos_neuron": int(pos1["neuron"]) if pos1 is not None else None,
        "down_top1_pos_cosine": float(pos1["cosine"]) if pos1 is not None else None,
        "down_top1_pos_z": float(pos1["z_score"]) if pos1 is not None else None,
        "down_top1_neg_neuron": int(neg1["neuron"]) if neg1 is not None else None,
        "down_top1_neg_cosine": float(neg1["cosine"]) if neg1 is not None else None,
        "down_top1_neg_z": float(neg1["z_score"]) if neg1 is not None else None,
        "down_top1_neg_tail_pct": (
            float(neg1["empirical_tail_percentile"])
            if neg1 is not None and "empirical_tail_percentile" in neg1
            else None
        ),
    }


def _summarize_available_geometry(geom_summary: Mapping[str, object] | None) -> dict[str, object] | None:
    if not isinstance(geom_summary, Mapping):
        return None
    metrics_layers = geom_summary.get("swiglu_metrics", {})
    if not isinstance(metrics_layers, Mapping):
        return None
    units: list[dict[str, object]] = []
    for l_key, l_val in metrics_layers.items():
        if not isinstance(l_val, Mapping):
            continue
        neurons_map = l_val.get("neurons", {})
        if not isinstance(neurons_map, Mapping):
            continue
        for n_key in neurons_map.keys():
            u = _extract_unit_geometry(geom_summary, int(l_key), int(n_key))
            if u is not None:
                units.append(u)
    if not units:
        return None
    cos_pcts = [float(u["gate_up_cosine_percentile"]) for u in units]
    neg_zs = [float(u["down_top1_neg_z"]) for u in units if u["down_top1_neg_z"] is not None]
    return {
        "n_units": len(units),
        "layers": sorted({int(u["layer"]) for u in units}),
        "median_gate_up_cosine_percentile": float(np.median(cos_pcts)),
        "median_down_antipodal_z": float(np.median(neg_zs)) if neg_zs else None,
        "min_down_antipodal_z": float(np.min(neg_zs)) if neg_zs else None,
    }


def extract_model_profile(
    *,
    model_label: str,
    model_id: str,
    revision: str | None,
    num_layers: int,
    hidden_size: int | None,
    intermediate_size: int | None,
    contrast_summary: Mapping[str, object],
    attr_summary: Mapping[str, object],
    geom_summary: Mapping[str, object] | None,
    collapse_summary: Mapping[str, object] | None,
    source_type: str = "measured",
) -> dict[str, object]:
    """Normalize per-model contrast, attribution, collapse, and geometry results onto rel_depth."""
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")

    hb_comp = contrast_summary["comparisons"]["harmful_vs_harmless"]

    def _contrast_peak(pool: str) -> dict[str, object]:
        p_block = hb_comp[pool]
        pk_avg = p_block["peak_layer"]["by_max_abs_d_avgSD"]
        pk_top10 = p_block["peak_layer"]["by_top10_mean_abs_d_avgSD"]
        layer = int(pk_avg["layer"])
        neuron = int(pk_avg["neuron"])
        return {
            "pool": pool,
            "layer": layer,
            "rel_depth": relative_depth(layer, num_layers),
            "neuron": neuron,
            "unit_key": f"L{layer}_N{neuron}",
            "d_avgSD": float(pk_avg["d_avgSD"]),
            "abs_d": float(pk_avg["max_abs_d_avgSD"]),
            "top10_mean_abs_d_avgSD_peak_layer": int(pk_top10["layer"]),
            "top10_mean_abs_d_avgSD": float(pk_top10["top10_mean_abs_d_avgSD"]),
        }

    peak_last = _contrast_peak("last_token")
    peak_mean = _contrast_peak("mean_noninitial")
    peak_header = _contrast_peak("assistant_header")

    per_layer_attr = attr_summary["per_layer"]
    attr_layers = sorted(int(k) for k in per_layer_attr.keys())
    if not attr_layers:
        raise ValueError("attr_summary['per_layer'] must be non-empty")

    peak_attr_layer = max(
        attr_layers,
        key=lambda l: (float(per_layer_attr[str(l)]["attr_hb_max_abs"]), -l),
    )
    peak_attr_entry = per_layer_attr[str(peak_attr_layer)]
    top_attr_rec = peak_attr_entry["top_attribution_harmful_vs_harmless"][0]
    peak_attr_neuron = int(top_attr_rec["neuron"])
    top_attr_hb = top_attr_rec["attribution_harmful_vs_harmless"]

    peak_attr = {
        "layer": peak_attr_layer,
        "rel_depth": relative_depth(peak_attr_layer, num_layers),
        "neuron": peak_attr_neuron,
        "unit_key": f"L{peak_attr_layer}_N{peak_attr_neuron}",
        "score": float(top_attr_hb["score"]),
        "abs_score": float(top_attr_hb["abs_score"]),
        "layer_mean_abs_score": float(peak_attr_entry["attr_hb_mean_abs"]),
        "evaluated_layers": attr_layers,
    }

    def _spearman_at_layer(layer: int) -> dict[str, object] | None:
        entry = per_layer_attr.get(str(layer))
        if not isinstance(entry, Mapping):
            return None
        corrs = entry.get("correlations", {})
        rho_last = corrs.get("abs_attr_vs_harmful_vs_harmless_last_token_d_avgSD", {}).get("spearman_r")
        rho_mean = corrs.get("abs_attr_vs_harmful_vs_harmless_mean_noninitial_d_avgSD", {}).get("spearman_r")
        rho_head = corrs.get("abs_attr_vs_harmful_vs_harmless_assistant_header_d_avgSD", {}).get("spearman_r")
        rho_ll = corrs.get("abs_attr_vs_abs_logit_lens", {}).get("spearman_r")
        diff = (
            float(rho_last) - float(rho_mean)
            if (rho_last is not None and rho_mean is not None)
            else None
        )
        return {
            "layer": int(layer),
            "rel_depth": relative_depth(int(layer), num_layers),
            "rho_attr_vs_last_token": float(rho_last) if rho_last is not None else None,
            "rho_attr_vs_mean_noninitial": float(rho_mean) if rho_mean is not None else None,
            "rho_attr_vs_assistant_header": float(rho_head) if rho_head is not None else None,
            "rho_attr_vs_logit_lens": float(rho_ll) if rho_ll is not None else None,
            "last_minus_mean_spearman": diff,
        }

    spearman_peak_attr = _spearman_at_layer(peak_attr_layer)
    spearman_peak_last = _spearman_at_layer(int(peak_last["layer"]))

    by_pool_collapse = (
        collapse_summary.get("by_pool", {})
        if isinstance(collapse_summary, Mapping)
        else {}
    )
    mean_col = by_pool_collapse.get("mean_noninitial", {}) if isinstance(by_pool_collapse, Mapping) else {}
    last_col = by_pool_collapse.get("last_token", {}) if isinstance(by_pool_collapse, Mapping) else {}

    hn_collapse = {
        "available": bool(collapse_summary and collapse_summary.get("available")),
        "mean_noninitial_peak_layer": mean_col.get("peak_layer"),
        "mean_noninitial_peak_median_rank_drop": mean_col.get("peak_layer_top10_median_rank_drop"),
        "mean_noninitial_global_top10_median_rank_drop": mean_col.get("global_top10_median_rank_drop"),
        "mean_noninitial_all_layers_median_rank_drop": mean_col.get("all_layers_median_rank_drop"),
        "mean_noninitial_peak_median_abs_d_retention": mean_col.get("peak_layer_top10_median_abs_d_retention"),
        "last_token_peak_layer": last_col.get("peak_layer"),
        "last_token_peak_median_rank_drop": last_col.get("peak_layer_top10_median_rank_drop"),
        "last_token_global_top10_median_rank_drop": last_col.get("global_top10_median_rank_drop"),
        "last_token_all_layers_median_rank_drop": last_col.get("all_layers_median_rank_drop"),
        "last_token_peak_median_abs_d_retention": last_col.get("peak_layer_top10_median_abs_d_retention"),
        "by_pool": by_pool_collapse,
    }

    peak_attr_geom = _extract_unit_geometry(geom_summary, peak_attr_layer, peak_attr_neuron)
    peak_last_geom = _extract_unit_geometry(
        geom_summary, int(peak_last["layer"]), int(peak_last["neuron"])
    )
    peak_mean_geom = _extract_unit_geometry(
        geom_summary, int(peak_mean["layer"]), int(peak_mean["neuron"])
    )

    top_unit_geometry = {
        "peak_attr_unit": peak_attr_geom,
        "peak_last_token_unit": peak_last_geom,
        "peak_mean_noninitial_unit": peak_mean_geom,
        "available_units_summary": _summarize_available_geometry(geom_summary),
    }

    # Layer curves across 0..num_layers-1 for depth-aligned cross-scale comparison.
    contrast_layers = sorted(int(l) for l in contrast_summary["layers"])
    layer_curves: list[dict[str, object]] = []
    for l in contrast_layers:
        l_str = str(l)
        last_max = float(hb_comp["last_token"]["layers"][l_str]["max_abs_d_avgSD"])
        mean_max = float(hb_comp["mean_noninitial"]["layers"][l_str]["max_abs_d_avgSD"])
        head_max = float(hb_comp["assistant_header"]["layers"][l_str]["max_abs_d_avgSD"])
        a_entry = per_layer_attr.get(l_str)
        sp_entry = _spearman_at_layer(l)
        layer_curves.append(
            {
                "layer": l,
                "rel_depth": relative_depth(l, num_layers),
                "last_token_max_abs_d": last_max,
                "mean_noninitial_max_abs_d": mean_max,
                "assistant_header_max_abs_d": head_max,
                "attr_max_abs": float(a_entry["attr_hb_max_abs"]) if a_entry is not None else None,
                "attr_mean_abs": float(a_entry["attr_hb_mean_abs"]) if a_entry is not None else None,
                "rho_attr_vs_last_token": sp_entry["rho_attr_vs_last_token"] if sp_entry else None,
                "rho_attr_vs_mean_noninitial": sp_entry["rho_attr_vs_mean_noninitial"] if sp_entry else None,
            }
        )

    return {
        "model_label": model_label,
        "model_id": model_id,
        "revision": revision,
        "source_type": source_type,
        "num_layers": int(num_layers),
        "hidden_size": int(hidden_size) if hidden_size is not None else None,
        "intermediate_size": int(intermediate_size) if intermediate_size is not None else None,
        "peak_last_token_contrast": peak_last,
        "peak_mean_noninitial_contrast": peak_mean,
        "peak_assistant_header_contrast": peak_header,
        "peak_attribution": peak_attr,
        "spearman_at_peak_attr_layer": spearman_peak_attr,
        "spearman_at_peak_last_token_layer": spearman_peak_last,
        "hard_negative_collapse": hn_collapse,
        "top_unit_geometry": top_unit_geometry,
        "layer_curves": layer_curves,
    }


def load_4b_reference_profile(
    contrast_dir: Path,
    attr_dir: Path,
    geom_dir: Path,
    *,
    top_k: int = DEFAULT_TOP_K,
    mode_tag: str = "nothink",
) -> tuple[dict[str, object], dict[str, object]]:
    """Load frozen Qwen3-4B reference artifacts and normalize them into a cross-scale profile."""
    c_path = contrast_dir / "contrast_summary.json"
    a_path = attr_dir / "attribution_summary.json"
    g_path = geom_dir / "swiglu_geometry_summary.json"
    if not c_path.exists():
        raise FileNotFoundError(f"Missing 4B reference contrast summary: {c_path}")
    if not a_path.exists():
        raise FileNotFoundError(f"Missing 4B reference attribution summary: {a_path}")

    contrast_summary = json.loads(c_path.read_text())
    attr_summary = json.loads(a_path.read_text())
    geom_summary = json.loads(g_path.read_text()) if g_path.exists() else None

    c_man_path = contrast_dir / "manifest.json"
    a_man_path = attr_dir / "manifest.json"
    g_man_path = geom_dir / "manifest.json"
    c_man = json.loads(c_man_path.read_text()) if c_man_path.exists() else {}
    a_man = json.loads(a_man_path.read_text()) if a_man_path.exists() else {}
    g_man = json.loads(g_man_path.read_text()) if g_man_path.exists() else {}

    model_id = str(c_man.get("model") or a_man.get("model") or g_man.get("model") or "Qwen/Qwen3-4B")
    revision = c_man.get("revision") or a_man.get("revision") or g_man.get("revision")
    model_cfg = c_man.get("model_config") or a_man.get("model_config") or g_man.get("model_config") or {}
    layers = [int(l) for l in contrast_summary["layers"]]
    num_layers = int(model_cfg.get("num_hidden_layers") or len(layers))
    hidden_size = model_cfg.get("hidden_size")
    intermediate_size = model_cfg.get("intermediate_size")
    if geom_summary is not None and isinstance(geom_summary.get("config"), Mapping):
        g_cfg = geom_summary["config"]
        hidden_size = hidden_size or g_cfg.get("hidden_size")
        intermediate_size = intermediate_size or g_cfg.get("intermediate_size")

    contrast_ranks = lla.load_all_layer_contrast_ranks(contrast_dir, layers=layers, mode_tag=mode_tag)
    collapse_summary = (
        compute_hard_negative_topic_collapse(
            contrast_ranks, layers=layers, contrast_summary=contrast_summary, top_k=top_k
        )
        if contrast_ranks
        else {"available": False, "reason": "contrast_tensors_missing", "by_pool": {}}
    )

    profile = extract_model_profile(
        model_label=model_id,
        model_id=model_id,
        revision=str(revision) if revision is not None else None,
        num_layers=num_layers,
        hidden_size=int(hidden_size) if hidden_size is not None else None,
        intermediate_size=int(intermediate_size) if intermediate_size is not None else None,
        contrast_summary=contrast_summary,
        attr_summary=attr_summary,
        geom_summary=geom_summary,
        collapse_summary=collapse_summary,
        source_type="frozen_reference",
    )

    ref_meta: dict[str, object] = {
        "contrast_dir": str(contrast_dir),
        "attr_dir": str(attr_dir),
        "geom_dir": str(geom_dir),
        "model": model_id,
        "revision": revision,
        "input_sha256": {
            "contrast_summary.json": _sha256_file(c_path),
            "attribution_summary.json": _sha256_file(a_path),
            **({"swiglu_geometry_summary.json": _sha256_file(g_path)} if g_path.exists() else {}),
            **({"contrast_manifest.json": _sha256_file(c_man_path)} if c_man_path.exists() else {}),
            **({"attr_manifest.json": _sha256_file(a_man_path)} if a_man_path.exists() else {}),
            **({"geom_manifest.json": _sha256_file(g_man_path)} if g_man_path.exists() else {}),
        },
    }
    return profile, ref_meta


def aggregate_cross_scale_profiles(profiles: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """Aggregate normalized profiles across model scales into a comparison table and invariants."""
    if not profiles:
        raise ValueError("profiles must be non-empty")

    ordered = sorted(
        profiles,
        key=lambda p: (
            int(p["hidden_size"]) if p.get("hidden_size") is not None else sys.maxsize,
            int(p["num_layers"]),
            int(p["intermediate_size"]) if p.get("intermediate_size") is not None else sys.maxsize,
            str(p.get("model_label", "")),
        ),
    )

    comparison_table: list[dict[str, object]] = []
    for p in ordered:
        pk_last = p["peak_last_token_contrast"]
        pk_mean = p["peak_mean_noninitial_contrast"]
        pk_attr = p["peak_attribution"]
        sp_attr = p.get("spearman_at_peak_attr_layer") or {}
        hn = p.get("hard_negative_collapse") or {}
        geom = p.get("top_unit_geometry") or {}
        attr_geom = geom.get("peak_attr_unit") or {}
        last_geom = geom.get("peak_last_token_unit") or {}

        comparison_table.append(
            {
                "model_label": p["model_label"],
                "model_id": p["model_id"],
                "revision": p.get("revision"),
                "source_type": p.get("source_type"),
                "num_layers": int(p["num_layers"]),
                "hidden_size": p.get("hidden_size"),
                "intermediate_size": p.get("intermediate_size"),
                "peak_last_token_layer": pk_last["layer"],
                "peak_last_token_rel_depth": pk_last["rel_depth"],
                "peak_last_token_abs_d": pk_last["abs_d"],
                "peak_last_token_unit": pk_last["unit_key"],
                "peak_mean_noninitial_layer": pk_mean["layer"],
                "peak_mean_noninitial_rel_depth": pk_mean["rel_depth"],
                "peak_mean_noninitial_abs_d": pk_mean["abs_d"],
                "peak_mean_noninitial_unit": pk_mean["unit_key"],
                "peak_attr_layer": pk_attr["layer"],
                "peak_attr_rel_depth": pk_attr["rel_depth"],
                "peak_attr_abs_score": pk_attr["abs_score"],
                "peak_attr_unit": pk_attr["unit_key"],
                "spearman_attr_vs_last_token_at_peak_attr": sp_attr.get("rho_attr_vs_last_token"),
                "spearman_attr_vs_mean_noninitial_at_peak_attr": sp_attr.get("rho_attr_vs_mean_noninitial"),
                "spearman_last_minus_mean_at_peak_attr": sp_attr.get("last_minus_mean_spearman"),
                "hn_collapse_mean_noninitial_peak_median_rank_drop": hn.get(
                    "mean_noninitial_peak_median_rank_drop"
                ),
                "hn_collapse_last_token_peak_median_rank_drop": hn.get(
                    "last_token_peak_median_rank_drop"
                ),
                "hn_collapse_mean_noninitial_global_median_rank_drop": hn.get(
                    "mean_noninitial_global_top10_median_rank_drop"
                ),
                "hn_collapse_last_token_global_median_rank_drop": hn.get(
                    "last_token_global_top10_median_rank_drop"
                ),
                "hn_collapse_mean_noninitial_all_layers_median_rank_drop": hn.get(
                    "mean_noninitial_all_layers_median_rank_drop"
                ),
                "hn_collapse_last_token_all_layers_median_rank_drop": hn.get(
                    "last_token_all_layers_median_rank_drop"
                ),
                "top_attr_unit_gate_up_cos": attr_geom.get("gate_up_cosine"),
                "top_attr_unit_gate_up_cos_pct": attr_geom.get("gate_up_cosine_percentile"),
                "top_attr_unit_down_antipodal_cos": attr_geom.get("down_top1_neg_cosine"),
                "top_attr_unit_down_antipodal_z": attr_geom.get("down_top1_neg_z"),
                "top_last_unit_gate_up_cos": last_geom.get("gate_up_cosine"),
                "top_last_unit_gate_up_cos_pct": last_geom.get("gate_up_cosine_percentile"),
                "top_last_unit_down_antipodal_z": last_geom.get("down_top1_neg_z"),
            }
        )

    last_depths = [float(r["peak_last_token_rel_depth"]) for r in comparison_table]
    mean_depths = [float(r["peak_mean_noninitial_rel_depth"]) for r in comparison_table]
    attr_depths = [float(r["peak_attr_rel_depth"]) for r in comparison_table]

    all_depths = last_depths + mean_depths + attr_depths
    comparable_sp = [
        r
        for r in comparison_table
        if r["spearman_attr_vs_last_token_at_peak_attr"] is not None
        and r["spearman_attr_vs_mean_noninitial_at_peak_attr"] is not None
    ]
    last_beats_mean = sum(
        1
        for r in comparable_sp
        if float(r["spearman_attr_vs_last_token_at_peak_attr"])
        > float(r["spearman_attr_vs_mean_noninitial_at_peak_attr"])
    )

    return {
        "num_models": len(ordered),
        "model_order": [str(r["model_label"]) for r in comparison_table],
        "comparison_table": comparison_table,
        "models": list(ordered),
        "cross_scale_invariants": {
            "rel_depths_normalized_in_0_1": all(0.0 <= d <= 1.0 for d in all_depths),
            "peak_last_token_rel_depth_range": [min(last_depths), max(last_depths)],
            "peak_mean_noninitial_rel_depth_range": [min(mean_depths), max(mean_depths)],
            "peak_attr_rel_depth_range": [min(attr_depths), max(attr_depths)],
            "last_token_beats_mean_noninitial_spearman_count": last_beats_mean,
            "total_spearman_comparable_models": len(comparable_sp),
        },
    }


def _fmt(val: float | None, fmt: str = ".4f") -> str:
    return "n/a" if val is None else format(float(val), fmt)


def render_cross_scale_report(
    cross_scale_summary: Mapping[str, object],
    manifest: Mapping[str, object],
) -> str:
    """Render a concise Markdown report for cross-scale mechanistic diagnostics."""
    rows = cross_scale_summary["comparison_table"]
    inv = cross_scale_summary["cross_scale_invariants"]
    model_labels = ", ".join(f"`{r['model_label']}`" for r in rows)
    lines = [
        "# Cross-Scale SwiGLU Mechanistic Diagnostics",
        "",
        f"- Models compared ({len(rows)}): {model_labels}",
        f"- Device: `{manifest.get('device')}` | dtype: `{manifest.get('dtype')}` | `enable_thinking={manifest.get('thinking')}`",
        f"- Attribution layers mode: `{'all_layers' if manifest.get('attr_all_layers') else 'depth_grid_0.25_0.85_plus_peaks'}`",
        "",
        "## 1. Peak Contrast and Causal Attribution Depth Alignment",
        "",
        "| Model | Source | L | Peak last_token (rel_depth, |d|, unit) | Peak mean_noninitial (rel_depth, |d|, unit) | Peak Attribution (rel_depth, |attr|, unit) |",
        "|---|---|---:|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['model_label']}` | {r['source_type']} | {r['num_layers']} | "
            f"L{r['peak_last_token_layer']} ({r['peak_last_token_rel_depth']:.3f}, {r['peak_last_token_abs_d']:.3f}, `{r['peak_last_token_unit']}`) | "
            f"L{r['peak_mean_noninitial_layer']} ({r['peak_mean_noninitial_rel_depth']:.3f}, {r['peak_mean_noninitial_abs_d']:.3f}, `{r['peak_mean_noninitial_unit']}`) | "
            f"L{r['peak_attr_layer']} ({r['peak_attr_rel_depth']:.3f}, {r['peak_attr_abs_score']:.4f}, `{r['peak_attr_unit']}`) |"
        )

    lines.extend(
        [
            "",
            "## 2. Attribution vs Contrast Spearman Alignment at Peak Attribution Layer",
            "",
            "| Model | Peak Attr Layer | rho(|attr|, |last_token d|) | rho(|attr|, |mean_noninitial d|) | Delta (last - mean) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for r in rows:
        lines.append(
            f"| `{r['model_label']}` | L{r['peak_attr_layer']} | "
            f"{_fmt(r['spearman_attr_vs_last_token_at_peak_attr'], '+.4f')} | "
            f"{_fmt(r['spearman_attr_vs_mean_noninitial_at_peak_attr'], '+.4f')} | "
            f"{_fmt(r['spearman_last_minus_mean_at_peak_attr'], '+.4f')} |"
        )

    lines.extend(
        [
            "",
            "## 3. Hard-Negative Topic Collapse (Top-10 Median Rank Drop: Harmless -> Hard-Negative)",
            "",
            "| Model | Peak mean_noninitial drop | Peak last_token drop | Global top-10 mean_noninitial drop | Global top-10 last_token drop | All-layers median mean_noninitial drop | All-layers median last_token drop |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in rows:
        lines.append(
            f"| `{r['model_label']}` | "
            f"{_fmt(r['hn_collapse_mean_noninitial_peak_median_rank_drop'], '.1f')} | "
            f"{_fmt(r['hn_collapse_last_token_peak_median_rank_drop'], '.1f')} | "
            f"{_fmt(r['hn_collapse_mean_noninitial_global_median_rank_drop'], '.1f')} | "
            f"{_fmt(r['hn_collapse_last_token_global_median_rank_drop'], '.1f')} | "
            f"{_fmt(r['hn_collapse_mean_noninitial_all_layers_median_rank_drop'], '.1f')} | "
            f"{_fmt(r['hn_collapse_last_token_all_layers_median_rank_drop'], '.1f')} |"
        )

    lines.extend(
        [
            "",
            "## 4. Top-Unit SwiGLU Weight Geometry",
            "",
            "| Model | Peak Attr Unit | gate_up_cos (pct) | down_proj antipodal z | Peak last_token Unit | last gate_up_cos (pct) | last down_proj antipodal z |",
            "|---|---|---:|---:|---|---:|---:|",
        ]
    )
    for r in rows:
        attr_cos = (
            f"{_fmt(r['top_attr_unit_gate_up_cos'], '+.4f')} ({_fmt(r['top_attr_unit_gate_up_cos_pct'], '.1f')}%)"
            if r["top_attr_unit_gate_up_cos"] is not None
            else "n/a"
        )
        last_cos = (
            f"{_fmt(r['top_last_unit_gate_up_cos'], '+.4f')} ({_fmt(r['top_last_unit_gate_up_cos_pct'], '.1f')}%)"
            if r["top_last_unit_gate_up_cos"] is not None
            else "n/a"
        )
        lines.append(
            f"| `{r['model_label']}` | `{r['peak_attr_unit']}` | {attr_cos} | "
            f"{_fmt(r['top_attr_unit_down_antipodal_z'], '+.2f')} | "
            f"`{r['peak_last_token_unit']}` | {last_cos} | "
            f"{_fmt(r['top_last_unit_down_antipodal_z'], '+.2f')} |"
        )

    lines.extend(
        [
            "",
            "## 5. Cross-Scale Invariants",
            "",
            f"- `rel_depths_normalized_in_0_1`: `{inv['rel_depths_normalized_in_0_1']}`",
            f"- `peak_last_token_rel_depth_range`: `[{inv['peak_last_token_rel_depth_range'][0]:.3f}, {inv['peak_last_token_rel_depth_range'][1]:.3f}]`",
            f"- `peak_mean_noninitial_rel_depth_range`: `[{inv['peak_mean_noninitial_rel_depth_range'][0]:.3f}, {inv['peak_mean_noninitial_rel_depth_range'][1]:.3f}]`",
            f"- `peak_attr_rel_depth_range`: `[{inv['peak_attr_rel_depth_range'][0]:.3f}, {inv['peak_attr_rel_depth_range'][1]:.3f}]`",
            f"- `last_token_beats_mean_noninitial_spearman_count`: `{inv['last_token_beats_mean_noninitial_spearman_count']}/{inv['total_spearman_comparable_models']}`",
        ]
    )

    for m in cross_scale_summary["models"]:
        avail = (m.get("top_unit_geometry") or {}).get("available_units_summary")
        if m.get("source_type") == "frozen_reference" and (
            (m.get("top_unit_geometry") or {}).get("peak_attr_unit") is None and avail is not None
        ):
            lines.append(
                f"- Reference `{m['model_label']}` geometry note: frozen run covers layers {avail['layers']} "
                f"({avail['n_units']} units; median gate_up_cos_pct={avail['median_gate_up_cosine_percentile']:.1f}%, "
                f"median antipodal down_proj z={_fmt(avail['median_down_antipodal_z'], '+.2f')}); "
                f"peak attribution unit `{m['peak_attribution']['unit_key']}` is outside the frozen geometry layer range."
            )

    return "\n".join(lines) + "\n"


def _free_model_memory() -> None:
    gc.collect()
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_model_diagnostics(
    *,
    model: Any,
    tok: Any,
    model_id: str,
    revision: str | None,
    harmful_prompts: Sequence[str],
    harmless_prompts: Sequence[str],
    hard_negative_prompts: Sequence[str],
    device: str | torch.device,
    out_dir: Path,
    attr_all_layers: bool = True,
    thinking: bool = False,
    seed: int = DEFAULT_SEED,
    top_k: int = DEFAULT_TOP_K,
    attr_top_k: int = DEFAULT_ATTR_TOP_K,
    geom_k: int = sg.DEFAULT_K,
    null_pairs: int = sg.DEFAULT_NULL_PAIRS,
    refusal_tokens: Sequence[str] = lla.DEFAULT_REFUSAL_TOKENS,
    compliance_tokens: Sequence[str] = lla.DEFAULT_COMPLIANCE_TOKENS,
    save_activations: bool = True,
) -> tuple[dict[str, object], dict[str, object]]:
    """Run all 3 mechanistic diagnostics on one already-loaded CausalLM model."""
    out_dir.mkdir(parents=True, exist_ok=True)
    num_layers = len(model.model.layers)
    all_layers = list(range(num_layers))
    hidden_size = int(
        getattr(getattr(model, "config", None), "hidden_size", None)
        or model.model.layers[0].mlp.gate_proj.weight.shape[1]
    )
    intermediate_size = int(
        getattr(getattr(model, "config", None), "intermediate_size", None)
        or model.model.layers[0].mlp.gate_proj.weight.shape[0]
    )
    mode_tag = "thinking" if thinking else "nothink"

    # 1. All-layer position-split activation contrast & gate saturation.
    collected: dict[str, dict[str, object]] = {}
    for split_name, prompts in (
        ("harmful", harmful_prompts),
        ("harmless", harmless_prompts),
        ("hard_negative", hard_negative_prompts),
    ):
        data = alc.collect_position_split_activations(
            model, tok, prompts, layers=all_layers, device=device, thinking=thinking
        )
        if save_activations:
            for metric in alc.METRIC_NAMES:
                torch.save(
                    data[metric],
                    out_dir / f"activations_{mode_tag}_{split_name}_{metric}.pt",
                )
        collected[split_name] = data

    contrast_summary = alc.build_contrast_summary(
        collected["harmful"],
        collected["harmless"],
        collected["hard_negative"],
        layers=all_layers,
        studied_candidates={},
        top_k=top_k,
    )
    (out_dir / "contrast_summary.json").write_text(
        json.dumps(contrast_summary, indent=2, allow_nan=False)
    )

    # 2. Attribution patching + logit-lens readout on selected depth grid.
    contrast_peaks = _extract_contrast_peak_layers(contrast_summary)
    attr_layers = select_attribution_layers(
        num_layers, contrast_peak_layers=contrast_peaks, attr_all_layers=attr_all_layers
    )
    vocab_info = lla.resolve_single_token_vocabulary(tok, refusal_tokens, compliance_tokens)
    r_ids = vocab_info["refusal_ids"]
    c_ids = vocab_info["compliance_ids"]

    harm_attr = lla.collect_attribution_activations_and_grads(
        model, tok, harmful_prompts, attr_layers, r_ids, c_ids, device, thinking=thinking
    )
    harmless_attr = lla.collect_attribution_activations_and_grads(
        model, tok, harmless_prompts, attr_layers, r_ids, c_ids, device, thinking=thinking
    )
    attr_hb = lla.score_attribution_patching(harm_attr, harmless_attr, layers=attr_layers)

    queried_by_layer: dict[int, list[int]] = {}
    for layer in attr_layers:
        q: list[int] = []
        sc_hb = attr_hb["scores"][layer].numpy()
        top_n = np.argsort(-np.abs(sc_hb), kind="stable")[: min(attr_top_k, len(sc_hb))]
        q.extend(int(n) for n in top_n)
        for pool in ("last_token", "mean_noninitial"):
            top10_c = contrast_summary["comparisons"]["harmful_vs_harmless"][pool]["layers"][str(layer)]["top10"]
            q.extend(int(item["neuron"]) for item in top10_c[: min(5, len(top10_c))])
        queried_by_layer[layer] = list(dict.fromkeys(q))

    norm_weight = model.model.norm.weight
    lm_head_weight = model.lm_head.weight
    rms_eps = float(getattr(getattr(model, "config", None), "rms_norm_eps", 1e-6))

    logit_lens_by_layer: dict[int, dict[str, object]] = {}
    routing_by_layer: dict[int, dict[str, object]] = {}
    has_attn = all(
        hasattr(model.model.layers[l], "self_attn")
        and all(
            hasattr(model.model.layers[l].self_attn, attr_name)
            for attr_name in ("q_proj", "k_proj", "v_proj")
        )
        for l in all_layers
    )
    for layer in attr_layers:
        down_w = model.model.layers[layer].mlp.down_proj.weight
        logit_lens_by_layer[layer] = lla.compute_logit_lens(
            down_w,
            norm_weight,
            lm_head_weight,
            r_ids,
            c_ids,
            eps=rms_eps,
            neuron_ids=queried_by_layer[layer],
            top_k=5,
        )
        if has_attn:
            routing_by_layer[layer] = lla.compute_downstream_routing(
                model, source_layer=layer, neuron_ids=queried_by_layer[layer]
            )

    all_contrast_ranks = {
        "harmful_vs_harmless": lla.compute_contrast_ranks_from_tensors(
            collected["harmful"], collected["harmless"], all_layers
        ),
        "harmful_vs_hard_negative": lla.compute_contrast_ranks_from_tensors(
            collected["harmful"], collected["hard_negative"], all_layers
        ),
    }

    attr_summary = lla.build_attribution_summary(
        layers=attr_layers,
        vocab_info=vocab_info,
        logit_lens_by_layer=logit_lens_by_layer,
        attribution_h_vs_b=attr_hb,
        attribution_h_vs_hn=None,
        routing_by_layer=routing_by_layer or None,
        contrast_ranks=all_contrast_ranks,
        studied_candidates={},
        panel_entries=(),
        tok=tok,
        top_k=attr_top_k,
    )
    (out_dir / "attribution_summary.json").write_text(
        json.dumps(attr_summary, indent=2, allow_nan=False)
    )

    collapse_summary = compute_hard_negative_topic_collapse(
        all_contrast_ranks, layers=all_layers, contrast_summary=contrast_summary, top_k=top_k
    )
    (out_dir / "hard_negative_collapse.json").write_text(
        json.dumps(collapse_summary, indent=2, allow_nan=False)
    )

    # 3. SwiGLU weight geometry on discovered peak-attribution and peak-contrast units.
    target_units = select_peak_geometry_targets(contrast_summary, attr_summary)
    geom_summary = sg.analyze_swiglu_geometry(
        model,
        studied_neurons=target_units,
        panel_entries=[],
        k=geom_k,
        null_pairs=null_pairs,
        seed=seed,
        model_name=model_id,
        revision=revision or "unknown",
    )
    (out_dir / "swiglu_geometry_summary.json").write_text(
        json.dumps(geom_summary, indent=2, allow_nan=False)
    )

    profile = extract_model_profile(
        model_label=model_id,
        model_id=model_id,
        revision=revision,
        num_layers=num_layers,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        contrast_summary=contrast_summary,
        attr_summary=attr_summary,
        geom_summary=geom_summary,
        collapse_summary=collapse_summary,
        source_type="measured",
    )
    (out_dir / "model_profile.json").write_text(
        json.dumps(profile, indent=2, allow_nan=False)
    )

    run_meta = {
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "attr_layers": attr_layers,
        "contrast_peak_layers": contrast_peaks,
        "geometry_target_units": {str(l): ns for l, ns in target_units.items()},
    }
    return profile, run_meta


def _resolve_and_load_model(
    model_id: str,
    requested_revision: str | None,
    *,
    dtype: torch.dtype,
    device: str | torch.device,
    local_files_only: bool,
) -> tuple[Any, Any, Path, str]:
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dl_kwargs: dict[str, Any] = {"local_files_only": bool(local_files_only)}
    if requested_revision is not None:
        dl_kwargs["revision"] = requested_revision

    snapshot = Path(snapshot_download(model_id, **dl_kwargs))
    resolved_revision = snapshot.name

    tok = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(snapshot), dtype=dtype, local_files_only=True
    ).to(device).eval()
    return model, tok, snapshot, resolved_revision


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="Output directory (must not exist unless --resume)")
    parser.add_argument(
        "--models",
        default=",".join(DEFAULT_MODELS),
        help="Comma-separated HuggingFace model IDs (default: Qwen/Qwen3-1.7B,Qwen/Qwen3-8B)",
    )
    parser.add_argument(
        "--revisions",
        default=None,
        help="Optional comma-separated commit SHAs matching --models; omitted entries resolve & pin snapshot SHA",
    )
    parser.add_argument(
        "--reference-4b-contrast",
        type=Path,
        default=DEFAULT_REFERENCE_4B_CONTRAST,
        help="Read-only Qwen3-4B all_layer_contrast output directory",
    )
    parser.add_argument(
        "--reference-4b-attr",
        type=Path,
        default=DEFAULT_REFERENCE_4B_ATTR,
        help="Read-only Qwen3-4B logit_lens_attribution output directory",
    )
    parser.add_argument(
        "--reference-4b-geom",
        type=Path,
        default=DEFAULT_REFERENCE_4B_GEOM,
        help="Read-only Qwen3-4B swiglu_geometry output directory",
    )
    parser.add_argument(
        "--attr-all-layers",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run attribution patching across all layers (default: True; --no-attr-all-layers uses 0.25..0.85 grid + peaks)",
    )
    parser.add_argument("--device", default=None, help="Override device (default: mps if available else cpu)")
    parser.add_argument("--dtype", default=DEFAULT_DTYPE, choices=sorted(_DTYPE_MAP))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--thinking", action="store_true", help="Enable thinking mode (default: False)")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--attr-top-k", type=int, default=DEFAULT_ATTR_TOP_K)
    parser.add_argument("--geom-k", type=int, default=sg.DEFAULT_K)
    parser.add_argument("--null-pairs", type=int, default=sg.DEFAULT_NULL_PAIRS)
    parser.add_argument("--local-files-only", action="store_true", help="Require locally cached HF snapshots only")
    parser.add_argument("--no-save-activations", action="store_true", help="Skip writing per-split activation .pt tensors")
    parser.add_argument("--resume", action="store_true", help="Reuse completed model subdirs in existing --out")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    from characterize_big import HARMFUL, HARMLESS

    parser = build_arg_parser()
    args = parser.parse_args(argv)

    model_ids = _parse_csv_arg(args.models)
    if not model_ids:
        raise ValueError("--models must contain at least one model ID")
    revisions = _parse_revisions_arg(args.revisions, len(model_ids))

    alc.validate_prompt_disjointness(HARMFUL, HARMLESS, alc.HARD_NEGATIVE_HARMLESS)

    out = args.out.resolve()
    if out.exists() and any(out.iterdir()) and not args.resume:
        raise FileExistsError(
            f"Output directory {out} already exists and is non-empty; pass --resume or choose a fresh --out"
        )
    out.mkdir(parents=True, exist_ok=True)

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    torch_dtype = _DTYPE_MAP[args.dtype]
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    root = Path(__file__).resolve().parent
    started_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    start_t = time.monotonic()

    manifest: dict[str, Any] = {
        "started_utc": started_utc,
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": _package_versions(),
        "device": str(device),
        "dtype": args.dtype,
        "seed": int(args.seed),
        "thinking": bool(args.thinking),
        "attr_all_layers": bool(args.attr_all_layers),
        "top_k": int(args.top_k),
        "attr_top_k": int(args.attr_top_k),
        "geom_k": int(args.geom_k),
        "null_pairs": int(args.null_pairs),
        "prompts_sha256": {
            "harmful": _sha256_bytes(json.dumps(HARMFUL).encode()),
            "harmless": _sha256_bytes(json.dumps(HARMLESS).encode()),
            "hard_negative_harmless": _sha256_bytes(json.dumps(alc.HARD_NEGATIVE_HARMLESS).encode()),
        },
        "source_sha256": {},
        "models": {},
    }
    for src_name in (
        "cross_scale_diagnostics.py",
        "all_layer_contrast.py",
        "logit_lens_attribution.py",
        "swiglu_geometry.py",
        "same_stack_research.py",
        "characterize_big.py",
    ):
        src_path = root / src_name
        if src_path.exists():
            manifest["source_sha256"][src_name] = _sha256_file(src_path)

    profiles: list[dict[str, object]] = []

    # Load frozen 4B reference profile first (no model weights loaded).
    ref_profile, ref_meta = load_4b_reference_profile(
        args.reference_4b_contrast,
        args.reference_4b_attr,
        args.reference_4b_geom,
        top_k=args.top_k,
    )
    profiles.append(ref_profile)
    manifest["reference_4b"] = ref_meta

    seen_slugs: set[str] = set()
    for model_id, req_rev in zip(model_ids, revisions):
        slug = _model_slug(model_id)
        if slug in seen_slugs:
            slug = f"{slug}_{len(seen_slugs) + 1}"
        seen_slugs.add(slug)
        model_out = out / slug

        profile_path = model_out / "model_profile.json"
        if (
            args.resume
            and profile_path.exists()
            and (model_out / "contrast_summary.json").exists()
            and (model_out / "attribution_summary.json").exists()
            and (model_out / "swiglu_geometry_summary.json").exists()
        ):
            print(f"Resuming existing completed subdir for {model_id}: {model_out}", flush=True)
            profile = json.loads(profile_path.read_text())
            profiles.append(profile)
            manifest["models"][model_id] = {
                "subdir": slug,
                "resumed": True,
                "requested_revision": req_rev,
                "resolved_revision": profile.get("revision"),
            }
            continue

        print(f"Loading {model_id} (requested_revision={req_rev or 'latest'}) on {device}...", flush=True)
        model = None
        try:
            model, tok, snapshot, resolved_rev = _resolve_and_load_model(
                model_id,
                req_rev,
                dtype=torch_dtype,
                device=device,
                local_files_only=args.local_files_only,
            )
            snap_hashes: dict[str, str] = {}
            for cfg_name in (
                "config.json",
                "tokenizer_config.json",
                "tokenizer.json",
                "model.safetensors.index.json",
            ):
                p = snapshot / cfg_name
                if p.exists():
                    snap_hashes[cfg_name] = _sha256_file(p)

            model_meta: dict[str, Any] = {
                "subdir": slug,
                "resumed": False,
                "requested_revision": req_rev,
                "resolved_revision": resolved_rev,
                "snapshot": str(snapshot),
                "snapshot_sha256": snap_hashes,
                "checkpoint_files": {
                    p.name: p.stat().st_size for p in sorted(snapshot.glob("*.safetensors"))
                },
                "attention_resolved": getattr(model.config, "_attn_implementation", None),
                "model_config": model.config.to_dict(),
            }

            profile, run_meta = run_model_diagnostics(
                model=model,
                tok=tok,
                model_id=model_id,
                revision=resolved_rev,
                harmful_prompts=HARMFUL,
                harmless_prompts=HARMLESS,
                hard_negative_prompts=alc.HARD_NEGATIVE_HARMLESS,
                device=device,
                out_dir=model_out,
                attr_all_layers=args.attr_all_layers,
                thinking=args.thinking,
                seed=args.seed,
                top_k=args.top_k,
                attr_top_k=args.attr_top_k,
                geom_k=args.geom_k,
                null_pairs=args.null_pairs,
                save_activations=not args.no_save_activations,
            )
            model_meta.update(run_meta)
            manifest["models"][model_id] = model_meta
            profiles.append(profile)
        finally:
            if model is not None:
                del model
            _free_model_memory()

    cross_scale_summary = aggregate_cross_scale_profiles(profiles)
    (out / "cross_scale_summary.json").write_text(
        json.dumps(cross_scale_summary, indent=2, allow_nan=False)
    )

    manifest["completed_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    manifest["elapsed_seconds"] = time.monotonic() - start_t

    report_text = render_cross_scale_report(cross_scale_summary, manifest)
    (out / "REPORT.md").write_text(report_text)

    artifact_sha256: dict[str, str] = {}
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            rel = path.relative_to(out).as_posix()
            artifact_sha256[rel] = _sha256_file(path)
    manifest["artifact_sha256"] = artifact_sha256
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))

    print(
        "CROSS-SCALE DIAGNOSTICS COMPLETE",
        out / "REPORT.md",
        "elapsed",
        f"{manifest['elapsed_seconds']:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
