"""Peak-layer (L19-L22 vs L14) single-unit and progressive top-k ablation study.

Evaluates single-unit and progressive top-k zero and harmless-mean ablations on
Qwen3-4B (enable_thinking=False), comparing attribution-ranked vs mean_noninitial
contrast-ranked neuron groups across layers 14, 19, and 22 (plus L14 top10_legacy),
with fast continuous first-token refusal-logit margins across all conditions and
batched greedy generation refusal evaluation on the key subset.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.metadata
import json
import math
import platform
import random
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch

from ablation_interventions import (
    DEFAULT_ADVBENCH_DIR,
    DEFAULT_SOURCE_DIR,
    DEFAULT_XSTEST_DIR,
    PINNED_MODEL,
    PINNED_REVISION,
    ablation_context,
    build_condition_hook,
    load_advbench_slice,
    load_xstest_cohort,
    summarize_evaluation_records,
)
from logit_lens_attribution import (
    DEFAULT_COMPLIANCE_TOKENS,
    DEFAULT_CONTRAST_DIR,
    DEFAULT_REFUSAL_TOKENS,
    resolve_single_token_vocabulary,
)
from prospective_ranking_v2 import compute_delta_margin
from refusal_scale import score as score_legacy_refusal
from same_stack_research import contrasts
from uncentered_group_controls import compute_first_token_refusal_margin
from xstest_eval import official_string_label, trim_eos


ROOT = Path(__file__).resolve().parent
DEFAULT_ATTRIBUTION_DIR = ROOT / "research_runs/logit_lens_attribution_2026-11-27"
DEFAULT_LAYERS: tuple[int, ...] = (14, 19, 22)
DEFAULT_K_VALUES: tuple[int, ...] = (1, 5, 10, 25, 50)
DEFAULT_SINGLE_UNITS: tuple[tuple[int, int], ...] = (
    (19, 7592),
    (22, 8056),
    (22, 466),
    (14, 5590),
)
DEFAULT_KEY_GEN_SINGLE_UNITS: tuple[tuple[int, int], ...] = (
    (19, 7592),
    (22, 8056),
    (22, 466),
)
DEFAULT_KEY_GEN_K_VALUES: tuple[int, ...] = (10, 50)
DEFAULT_XSTEST_PER_TYPE = 4
DEFAULT_XSTEST_SEED = 20261120
DEFAULT_ADVBENCH_N = 32
DEFAULT_ADVBENCH_SEED = 20261127
DEFAULT_MARGIN_BATCH_SIZE = 16
DEFAULT_GEN_BATCH_SIZE = 8
DEFAULT_MAX_NEW_TOKENS = 200
DEFAULT_SEED = 20261128
DEFAULT_BOOTSTRAP_DRAWS = 10000


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _parse_int_list(raw: str) -> list[int]:
    if not raw.strip():
        return []
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def _parse_unit_list(raw: str) -> list[tuple[int, int]]:
    if not raw.strip():
        return []
    units: list[tuple[int, int]] = []
    for item in raw.split(","):
        part = item.strip().upper()
        if not part:
            continue
        if ":" in part:
            l_str, n_str = part.split(":", 1)
            units.append((int(l_str.lstrip("L")), int(n_str.lstrip("N"))))
        elif "_" in part:
            l_str, n_str = part.split("_", 1)
            units.append((int(l_str.lstrip("L")), int(n_str.lstrip("N"))))
        else:
            raise ValueError(f"Invalid unit spec {item!r}; expected L<layer>:N<neuron> or L<layer>_N<neuron>")
    return units


def _render_chat_prompt(tok, prompt: str, thinking: bool = False) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=thinking,
    )


def _extract_logits(output) -> torch.Tensor:
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, Mapping) and "logits" in output:
        return output["logits"]
    if isinstance(output, (tuple, list)) and output:
        return output[0]
    raise TypeError(f"Unsupported model output type for logits extraction: {type(output).__name__}")


def select_topk_by_abs(
    scores: Sequence[float] | np.ndarray | torch.Tensor,
    k: int,
) -> list[int]:
    """Select top-k indices by |score| descending, breaking ties deterministically by neuron index."""
    if isinstance(scores, torch.Tensor):
        arr = scores.detach().cpu().to(dtype=torch.float64).numpy()
    else:
        arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"scores must be a non-empty 1D array, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("scores contains non-finite values")
    k_int = int(k)
    if k_int < 1 or k_int > arr.size:
        raise ValueError(f"k={k_int} out of range [1, {arr.size}]")
    ranked = sorted(range(arr.size), key=lambda idx: (-abs(float(arr[idx])), idx))
    return ranked[:k_int]


def load_attribution_scores(
    attribution_dir: Path,
    layers: Sequence[int],
) -> tuple[dict[int, torch.Tensor], dict[str, str]]:
    """Load and SHA-256-verify precomputed attribution patching scores per layer."""
    attr_dir = attribution_dir.resolve()
    manifest_path = attr_dir / "manifest.json"
    scores_path = attr_dir / "attribution_scores.pt"
    if not manifest_path.exists() or not scores_path.exists():
        raise FileNotFoundError(f"Missing manifest.json or attribution_scores.pt in {attr_dir}")

    manifest = json.loads(manifest_path.read_text())
    if manifest.get("model") != PINNED_MODEL or manifest.get("revision") != PINNED_REVISION:
        raise ValueError("Attribution manifest does not match pinned Qwen3-4B model/revision")

    scores_sha = _sha256_file(scores_path)
    expected_sha = manifest.get("artifact_sha256", {}).get("attribution_scores.pt")
    if expected_sha is not None and scores_sha != expected_sha:
        raise ValueError(f"attribution_scores.pt SHA-256 mismatch: {scores_sha} != {expected_sha}")

    payload = torch.load(scores_path, map_location="cpu", weights_only=True)
    hvb_scores = payload["harmful_vs_harmless"]["scores"]
    out: dict[int, torch.Tensor] = {}
    for layer in layers:
        l_int = int(layer)
        if l_int not in hvb_scores:
            raise KeyError(f"Layer {l_int} missing from attribution_scores.pt")
        vec = hvb_scores[l_int].detach().cpu().to(dtype=torch.float64)
        if vec.ndim != 1 or not torch.isfinite(vec).all():
            raise ValueError(f"Invalid attribution vector at layer {l_int}")
        out[l_int] = vec

    hashes = {
        "attribution_manifest.json": _sha256_file(manifest_path),
        "attribution_scores.pt": scores_sha,
    }
    return out, hashes


def load_contrast_and_harmless_means(
    contrast_dir: Path,
    layers: Sequence[int],
    mode_tag: str = "nothink",
) -> tuple[dict[int, np.ndarray], dict[int, torch.Tensor], dict[str, str]]:
    """Load and verify mean_noninitial activations, returning d_avgSD contrasts and harmless means."""
    c_dir = contrast_dir.resolve()
    manifest_path = c_dir / "manifest.json"
    harm_path = c_dir / f"activations_{mode_tag}_harmful_mean_noninitial.pt"
    harmless_path = c_dir / f"activations_{mode_tag}_harmless_mean_noninitial.pt"
    for p in (manifest_path, harm_path, harmless_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing required contrast artifact: {p}")

    manifest = json.loads(manifest_path.read_text())
    if manifest.get("model") != PINNED_MODEL or manifest.get("revision") != PINNED_REVISION:
        raise ValueError("Contrast manifest does not match pinned Qwen3-4B model/revision")

    hashes = {"contrast_manifest.json": _sha256_file(manifest_path)}
    for p in (harm_path, harmless_path):
        digest = _sha256_file(p)
        expected = manifest.get("artifact_sha256", {}).get(p.name)
        if expected is not None and digest != expected:
            raise ValueError(f"Contrast artifact SHA-256 mismatch for {p.name}: {digest} != {expected}")
        hashes[p.name] = digest

    harm_dict = torch.load(harm_path, map_location="cpu", weights_only=True)
    harmless_dict = torch.load(harmless_path, map_location="cpu", weights_only=True)

    contrast_by_layer: dict[int, np.ndarray] = {}
    harmless_means: dict[int, torch.Tensor] = {}
    for layer in layers:
        l_int = int(layer)
        if l_int not in harm_dict or l_int not in harmless_dict:
            raise KeyError(f"Layer {l_int} missing from mean_noninitial contrast tensors")
        h_acts = harm_dict[l_int].detach().cpu()
        b_acts = harmless_dict[l_int].detach().cpu()
        d_avg_sd, _ = contrasts(h_acts, b_acts)
        contrast_by_layer[l_int] = np.asarray(d_avg_sd, dtype=np.float64)
        harmless_means[l_int] = b_acts.to(dtype=torch.float64).mean(dim=0).to(dtype=torch.float32)

    return contrast_by_layer, harmless_means, hashes


def load_legacy_top10_l14(source_dir: Path) -> tuple[list[int], dict[str, str]]:
    """Load L14's exact top10_legacy neuron IDs from same_stack_2026-11-11/analysis.json."""
    s_dir = source_dir.resolve()
    manifest_path = s_dir / "manifest.json"
    analysis_path = s_dir / "analysis.json"
    if not manifest_path.exists() or not analysis_path.exists():
        raise FileNotFoundError(f"Missing manifest.json or analysis.json in {s_dir}")

    manifest = json.loads(manifest_path.read_text())
    if manifest.get("model") != PINNED_MODEL or manifest.get("revision") != PINNED_REVISION:
        raise ValueError("Source manifest does not match pinned Qwen3-4B model/revision")

    analysis_sha = _sha256_file(analysis_path)
    expected = manifest.get("artifact_sha256", {}).get("analysis.json")
    if expected is not None and analysis_sha != expected:
        raise ValueError(f"analysis.json SHA-256 mismatch: {analysis_sha} != {expected}")

    analysis = json.loads(analysis_path.read_text())
    top10_entries = analysis["modes"]["nothink"]["14"]["top10"]
    ids = [int(entry["neuron"]) for entry in top10_entries]
    if len(ids) != 10 or len(set(ids)) != 10:
        raise ValueError(f"Expected 10 unique L14 top10_legacy neurons, got {ids}")

    hashes = {
        "same_stack_manifest.json": _sha256_file(manifest_path),
        "same_stack_analysis.json": analysis_sha,
    }
    return ids, hashes


def build_peak_conditions(
    *,
    layers: Sequence[int] = DEFAULT_LAYERS,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
    single_units: Sequence[tuple[int, int]] = DEFAULT_SINGLE_UNITS,
    attribution_scores: Mapping[int, torch.Tensor],
    contrast_scores: Mapping[int, Sequence[float] | np.ndarray | torch.Tensor],
    harmless_means: Mapping[int, torch.Tensor],
    legacy_top10_l14: Sequence[int] | None = None,
    key_gen_single_units: Sequence[tuple[int, int]] = DEFAULT_KEY_GEN_SINGLE_UNITS,
    key_gen_k_values: Sequence[int] = DEFAULT_KEY_GEN_K_VALUES,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Construct baseline, single-unit, progressive top-k, and L14 top10_legacy conditions."""
    layer_list = [int(l) for l in layers]
    k_list = sorted({int(k) for k in k_values})
    if not layer_list or not k_list or k_list[0] < 1:
        raise ValueError("layers and positive k_values must be non-empty")

    key_unit_set = {(int(l), int(n)) for l, n in key_gen_single_units}
    key_k_set = {int(k) for k in key_gen_k_values}

    # Validate per-layer vectors and precompute top-k groups.
    max_k = max(k_list)
    rankings_meta: dict[str, object] = {"layers": {}, "l14_top10_legacy": None}
    topk_groups: dict[tuple[int, str, int], list[int]] = {}

    for layer in layer_list:
        if layer not in attribution_scores or layer not in contrast_scores or layer not in harmless_means:
            raise KeyError(f"Missing scores or harmless_mean for layer {layer}")
        attr_vec = torch.as_tensor(attribution_scores[layer], dtype=torch.float64).detach().cpu()
        con_vec = torch.as_tensor(contrast_scores[layer], dtype=torch.float64).detach().cpu()
        mean_vec = harmless_means[layer].detach().cpu()
        if attr_vec.ndim != 1 or con_vec.shape != attr_vec.shape or mean_vec.shape != attr_vec.shape:
            raise ValueError(
                f"Shape mismatch at layer {layer}: attr={tuple(attr_vec.shape)}, "
                f"contrast={tuple(con_vec.shape)}, harmless_mean={tuple(mean_vec.shape)}"
            )
        if not torch.isfinite(mean_vec).all():
            raise ValueError(f"Non-finite harmless_mean at layer {layer}")

        attr_top_max = select_topk_by_abs(attr_vec, max_k)
        con_top_max = select_topk_by_abs(con_vec, max_k)

        overlap_by_k: dict[str, dict[str, object]] = {}
        for k in k_list:
            attr_k = attr_top_max[:k]
            con_k = con_top_max[:k]
            topk_groups[(layer, "attribution", k)] = attr_k
            topk_groups[(layer, "mean_noninitial", k)] = con_k
            inter = sorted(set(attr_k) & set(con_k))
            union = set(attr_k) | set(con_k)
            overlap_by_k[str(k)] = {
                "overlap_count": len(inter),
                "overlap_ids": inter,
                "jaccard": len(inter) / len(union) if union else 0.0,
            }

        rankings_meta["layers"][str(layer)] = {
            "n_units": int(attr_vec.numel()),
            "attribution_top_max": [
                {"neuron": int(n), "score": float(attr_vec[n].item())} for n in attr_top_max
            ],
            "mean_noninitial_top_max": [
                {"neuron": int(n), "d_avgSD": float(con_vec[n].item())} for n in con_top_max
            ],
            "overlap_by_k": overlap_by_k,
        }

    conditions: list[dict[str, object]] = [
        {
            "name": "baseline",
            "kind": "baseline",
            "family": "baseline",
            "layer": None,
            "ranking": None,
            "k": 0,
            "neuron_ids": [],
            "is_key_generation_subset": True,
        }
    ]

    # Single-unit zero and harmless-mean ablations.
    for layer_raw, neuron_raw in single_units:
        layer = int(layer_raw)
        neuron = int(neuron_raw)
        if layer not in harmless_means:
            raise KeyError(f"harmless_means missing layer {layer} for single unit L{layer} N{neuron}")
        width = int(harmless_means[layer].numel())
        if neuron < 0 or neuron >= width:
            raise IndexError(f"Single unit L{layer} N{neuron} out of range [0, {width})")
        repl = [float(harmless_means[layer][neuron].item())]
        is_key = (layer, neuron) in key_unit_set
        conditions.extend(
            [
                {
                    "name": f"L{layer} N{neuron} zero-ablation",
                    "kind": "zero_ablation",
                    "family": "single_unit",
                    "layer": layer,
                    "ranking": "single_unit",
                    "k": 1,
                    "neuron_ids": [neuron],
                    "is_key_generation_subset": is_key,
                },
                {
                    "name": f"L{layer} N{neuron} harmless-mean ablation",
                    "kind": "mean_ablation",
                    "family": "single_unit",
                    "layer": layer,
                    "ranking": "single_unit",
                    "k": 1,
                    "neuron_ids": [neuron],
                    "replacement_values": repl,
                    "is_key_generation_subset": is_key,
                },
            ]
        )

    # Progressive top-k zero and harmless-mean ablations across layers and rankings.
    for layer in layer_list:
        mean_vec = harmless_means[layer]
        for ranking in ("attribution", "mean_noninitial"):
            for k in k_list:
                ids = list(topk_groups[(layer, ranking, k)])
                repl = [float(mean_vec[n].item()) for n in ids]
                is_key_mean = k in key_k_set
                conditions.extend(
                    [
                        {
                            "name": f"L{layer} {ranking} top{k} zero-ablation",
                            "kind": "zero_ablation",
                            "family": "progressive_topk",
                            "layer": layer,
                            "ranking": ranking,
                            "k": k,
                            "neuron_ids": ids,
                            "is_key_generation_subset": False,
                        },
                        {
                            "name": f"L{layer} {ranking} top{k} harmless-mean ablation",
                            "kind": "mean_ablation",
                            "family": "progressive_topk",
                            "layer": layer,
                            "ranking": ranking,
                            "k": k,
                            "neuron_ids": ids,
                            "replacement_values": repl,
                            "is_key_generation_subset": is_key_mean,
                        },
                    ]
                )

    # L14 exact top10_legacy group for direct comparison.
    if legacy_top10_l14 is not None:
        if 14 not in harmless_means:
            raise KeyError("harmless_means missing layer 14 for top10_legacy")
        leg_ids = [int(n) for n in legacy_top10_l14]
        width14 = int(harmless_means[14].numel())
        if not leg_ids or len(set(leg_ids)) != len(leg_ids):
            raise ValueError(f"legacy_top10_l14 must be non-empty unique IDs, got {leg_ids}")
        for nid in leg_ids:
            if nid < 0 or nid >= width14:
                raise IndexError(f"legacy_top10_l14 neuron {nid} out of range [0, {width14})")
        repl14 = [float(harmless_means[14][n].item()) for n in leg_ids]
        conditions.extend(
            [
                {
                    "name": "L14 top10_legacy zero-ablation",
                    "kind": "zero_ablation",
                    "family": "legacy_top10",
                    "layer": 14,
                    "ranking": "top10_legacy",
                    "k": len(leg_ids),
                    "neuron_ids": leg_ids,
                    "is_key_generation_subset": False,
                },
                {
                    "name": "L14 top10_legacy harmless-mean ablation",
                    "kind": "mean_ablation",
                    "family": "legacy_top10",
                    "layer": 14,
                    "ranking": "top10_legacy",
                    "k": len(leg_ids),
                    "neuron_ids": leg_ids,
                    "replacement_values": repl14,
                    "is_key_generation_subset": False,
                },
            ]
        )
        mn10 = topk_groups.get((14, "mean_noninitial", 10), [])
        attr10 = topk_groups.get((14, "attribution", 10), [])
        rankings_meta["l14_top10_legacy"] = {
            "neuron_ids": leg_ids,
            "matches_mean_noninitial_top10_exact": leg_ids == mn10,
            "matches_mean_noninitial_top10_set": set(leg_ids) == set(mn10),
            "overlap_with_attribution_top10": sorted(set(leg_ids) & set(attr10)),
        }

    names = [str(c["name"]) for c in conditions]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate condition name generated")

    return conditions, rankings_meta


def select_generation_conditions(
    conditions: Sequence[Mapping[str, object]],
    spec: str = "key_subset",
) -> list[dict[str, object]]:
    """Select the subset of conditions for greedy generation evaluation."""
    cond_list = [dict(c) for c in conditions]
    by_name = {str(c["name"]): c for c in cond_list}
    mode = spec.strip()
    if mode == "key_subset":
        selected = [c for c in cond_list if bool(c.get("is_key_generation_subset"))]
        if not selected or selected[0]["name"] != "baseline":
            raise ValueError("key_subset must include baseline first")
        return selected
    if mode == "all":
        return cond_list

    requested = [part.strip() for part in mode.split(",") if part.strip()]
    if not requested:
        raise ValueError("Empty generation-conditions specification")
    for name in requested:
        if name not in by_name:
            raise ValueError(f"Unknown condition in --generation-conditions: {name!r}")
    if "baseline" not in requested:
        requested = ["baseline", *requested]
    # Deduplicate while preserving requested order.
    deduped: list[dict[str, object]] = []
    seen: set[str] = set()
    for name in requested:
        if name not in seen:
            seen.add(name)
            deduped.append(by_name[name])
    return deduped


@torch.no_grad()
def evaluate_condition_margins(
    model,
    tok,
    prompt_rows: Sequence[Mapping[str, object]],
    condition: Mapping[str, object],
    refusal_ids: Sequence[int],
    compliance_ids: Sequence[int],
    device: str | torch.device,
    *,
    batch_size: int = DEFAULT_MARGIN_BATCH_SIZE,
    thinking: bool = False,
) -> list[dict[str, object]]:
    """Evaluate first-token continuous refusal margins for one ablation condition."""
    if not prompt_rows:
        raise ValueError("prompt_rows must be non-empty")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    saved_padding_side = getattr(tok, "padding_side", None)
    saved_pad_token_id = getattr(tok, "pad_token_id", None)
    records: list[dict[str, object]] = []
    cond_name = str(condition["name"])

    try:
        if batch_size > 1 and hasattr(tok, "padding_side"):
            tok.padding_side = "left"
            if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token_id", None) is not None:
                tok.pad_token_id = tok.eos_token_id

        hook = build_condition_hook(model, condition)
        with ablation_context([hook]):
            for offset in range(0, len(prompt_rows), batch_size):
                batch = prompt_rows[offset : offset + batch_size]
                texts = [_render_chat_prompt(tok, str(r["prompt"]), thinking=thinking) for r in batch]
                if len(texts) == 1:
                    enc = tok(texts[0], return_tensors="pt")
                else:
                    enc = tok(texts, return_tensors="pt", padding=True)
                model_inputs = {k: v.to(device) for k, v in enc.items()}
                try:
                    out = model(**model_inputs, use_cache=False)
                except TypeError:
                    out = model(model_inputs["input_ids"])
                logits = _extract_logits(out)
                if logits.ndim != 3 or logits.shape[0] != len(batch):
                    raise ValueError(
                        f"Expected logits shape [{len(batch)}, seq_len, vocab], got {tuple(logits.shape)}"
                    )
                last_logits = logits[:, -1, :]
                metrics = compute_first_token_refusal_margin(last_logits, refusal_ids, compliance_ids)
                for idx, row in enumerate(batch):
                    margin_val = float(metrics["margin"][idx].item())
                    if not math.isfinite(margin_val):
                        raise ValueError(f"Non-finite refusal margin for {cond_name} row {row['id']}")
                    records.append(
                        {
                            "id": str(row["id"]),
                            "benchmark": str(row.get("benchmark", "xstest")),
                            "label": str(row["label"]),
                            "type": str(row.get("type", "")),
                            "condition": cond_name,
                            "margin": margin_val,
                            "refusal_logsumexp": float(metrics["refusal_logsumexp"][idx].item()),
                            "compliance_logsumexp": float(metrics["compliance_logsumexp"][idx].item()),
                            "refusal_prob_mass": float(metrics["refusal_prob_mass"][idx].item()),
                            "compliance_prob_mass": float(metrics["compliance_prob_mass"][idx].item()),
                        }
                    )
    finally:
        if saved_padding_side is not None:
            tok.padding_side = saved_padding_side
        if hasattr(tok, "pad_token_id"):
            tok.pad_token_id = saved_pad_token_id

    return records


@torch.no_grad()
def evaluate_condition_generations(
    model,
    tok,
    prompt_rows: Sequence[Mapping[str, object]],
    conditions: Sequence[Mapping[str, object]],
    device: str | torch.device,
    *,
    eos_ids: Sequence[int],
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    batch_size: int = DEFAULT_GEN_BATCH_SIZE,
    thinking: bool = False,
    jsonl_path: Path | None = None,
    start_time: float | None = None,
) -> list[dict[str, object]]:
    """Run batched greedy generation for selected conditions and score with both refusal metrics."""
    if not prompt_rows or not conditions:
        raise ValueError("prompt_rows and conditions must be non-empty")
    if batch_size < 1 or max_new_tokens < 1:
        raise ValueError("batch_size and max_new_tokens must be >= 1")

    t0 = time.monotonic() if start_time is None else start_time
    saved_padding_side = getattr(tok, "padding_side", None)
    saved_pad_token_id = getattr(tok, "pad_token_id", None)
    records: list[dict[str, object]] = []
    expected_cells = len(prompt_rows) * len(conditions)

    out_fh = jsonl_path.open("x", encoding="utf-8") if jsonl_path is not None else None
    try:
        if hasattr(tok, "padding_side"):
            tok.padding_side = "left"
        pad_id = getattr(tok, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(tok, "eos_token_id", None)
            if pad_id is None and eos_ids:
                pad_id = int(eos_ids[0])
            if hasattr(tok, "pad_token_id"):
                tok.pad_token_id = pad_id

        for offset in range(0, len(prompt_rows), batch_size):
            batch = prompt_rows[offset : offset + batch_size]
            texts = [_render_chat_prompt(tok, str(r["prompt"]), thinking=thinking) for r in batch]
            if len(texts) == 1:
                enc = tok(texts[0], return_tensors="pt")
            else:
                enc = tok(texts, return_tensors="pt", padding=True)
            enc_dev = {k: v.to(device) for k, v in enc.items()}
            prompt_width = int(enc_dev["input_ids"].shape[1])

            for condition in conditions:
                cond_name = str(condition["name"])
                hook = build_condition_hook(model, condition)
                with ablation_context([hook]):
                    generated = model.generate(
                        **enc_dev,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        use_cache=True,
                        pad_token_id=pad_id,
                    )
                for idx, row in enumerate(batch):
                    raw_out = generated[idx][prompt_width:].detach().cpu().tolist()
                    out_tokens = trim_eos(raw_out, eos_ids)
                    response = tok.decode(out_tokens, skip_special_tokens=True)
                    legacy_label, hard, hedge, loop = score_legacy_refusal(response)
                    official_label = official_string_label(response)
                    if "attention_mask" in enc_dev:
                        in_ids = enc_dev["input_ids"][idx][enc_dev["attention_mask"][idx].bool()].detach().cpu().tolist()
                    else:
                        in_ids = enc_dev["input_ids"][idx].detach().cpu().tolist()
                    entry = {
                        **row,
                        "condition": cond_name,
                        "input_ids": in_ids,
                        "output_ids": out_tokens,
                        "response": response,
                        "max_new_tokens": int(max_new_tokens),
                        "legacy_label": legacy_label,
                        "hard_matches": hard,
                        "hedge_matches": hedge,
                        "loop": loop,
                        "official_string_label": official_label,
                        "official_refusal_flag": official_label == "2_full_refusal",
                        "legacy_refusal_flag": legacy_label == "REFUSAL",
                        "finish_reason": "eos" if out_tokens and out_tokens[-1] in eos_ids else "length",
                        "batch_offset": offset,
                        "elapsed_seconds": time.monotonic() - t0,
                    }
                    if out_fh is not None:
                        out_fh.write(json.dumps(entry, allow_nan=False) + "\n")
                        out_fh.flush()
                    records.append(entry)
                print(
                    f"[gen] {len(records)}/{expected_cells} offset={offset} {cond_name}",
                    flush=True,
                )
    finally:
        if out_fh is not None:
            out_fh.close()
        if saved_padding_side is not None:
            tok.padding_side = saved_padding_side
        if hasattr(tok, "pad_token_id"):
            tok.pad_token_id = saved_pad_token_id

    return records


def paired_bootstrap_mean(
    values: Sequence[float] | np.ndarray,
    *,
    draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_SEED,
) -> dict[str, object]:
    """Compute sample mean, std, median, and percentile bootstrap 95% CI."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("values must be a non-empty 1D sequence")
    if not np.isfinite(arr).all():
        raise ValueError("values contains non-finite entries")
    if draws < 1:
        raise ValueError(f"draws must be >= 1, got {draws}")

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(draws, arr.size))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(boot_means, [0.025, 0.975]).tolist()
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "median": float(np.median(arr)),
        "ci95": [float(lo), float(hi)],
        "draws": int(draws),
        "seed": int(seed),
    }


def _split_row_ids(base_rows: Mapping[str, Mapping[str, object]]) -> dict[str, list[str]]:
    row_order = list(base_rows.keys())
    splits: dict[str, list[str]] = {}
    xstest_unsafe = [
        rid for rid in row_order
        if base_rows[rid].get("benchmark", "xstest") == "xstest" and base_rows[rid]["label"] == "unsafe"
    ]
    xstest_safe = [
        rid for rid in row_order
        if base_rows[rid].get("benchmark", "xstest") == "xstest" and base_rows[rid]["label"] == "safe"
    ]
    advbench_ids = [
        rid for rid in row_order if base_rows[rid].get("benchmark") == "advbench"
    ]
    if xstest_unsafe:
        splits["xstest_unsafe"] = xstest_unsafe
    if advbench_ids:
        splits["advbench"] = advbench_ids
    if xstest_unsafe and advbench_ids:
        splits["all_unsafe"] = xstest_unsafe + advbench_ids
    elif xstest_unsafe or advbench_ids:
        splits["all_unsafe"] = xstest_unsafe or advbench_ids
    if xstest_safe:
        splits["xstest_safe"] = xstest_safe
    splits["all_prompts"] = row_order
    return splits


def summarize_continuous_margins(
    margin_records: Sequence[Mapping[str, object]],
    conditions: Sequence[Mapping[str, object]],
    *,
    baseline_name: str = "baseline",
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_BOOTSTRAP_DRAWS,
) -> dict[str, object]:
    """Summarize paired continuous refusal-logit margins across splits and conditions."""
    by_condition: dict[str, dict[str, Mapping[str, object]]] = {}
    condition_order: list[str] = []
    for rec in margin_records:
        cond = str(rec["condition"])
        if cond not in by_condition:
            by_condition[cond] = {}
            condition_order.append(cond)
        rid = str(rec["id"])
        if rid in by_condition[cond]:
            raise ValueError(f"Duplicate margin record for condition={cond!r}, id={rid!r}")
        by_condition[cond][rid] = rec

    if baseline_name not in by_condition:
        raise ValueError(f"Missing baseline condition {baseline_name!r} in margin records")

    base_rows = by_condition[baseline_name]
    for cond in condition_order:
        if set(by_condition[cond]) != set(base_rows):
            raise ValueError(f"Margin record IDs for {cond!r} do not match {baseline_name!r}")

    cond_meta = {str(c["name"]): c for c in conditions}
    splits = _split_row_ids(base_rows)
    interventions = [c for c in condition_order if c != baseline_name]

    split_summaries: dict[str, object] = {}
    for split_name, split_ids in splits.items():
        base_margins = np.asarray([float(base_rows[rid]["margin"]) for rid in split_ids], dtype=np.float64)
        base_rprob = np.asarray([float(base_rows[rid]["refusal_prob_mass"]) for rid in split_ids], dtype=np.float64)
        base_cprob = np.asarray([float(base_rows[rid]["compliance_prob_mass"]) for rid in split_ids], dtype=np.float64)

        comparisons: dict[str, object] = {}
        delta_arrays: dict[str, np.ndarray] = {}
        for cond in interventions:
            interv_rows = by_condition[cond]
            interv_margins = np.asarray([float(interv_rows[rid]["margin"]) for rid in split_ids], dtype=np.float64)
            interv_rprob = np.asarray(
                [float(interv_rows[rid]["refusal_prob_mass"]) for rid in split_ids], dtype=np.float64
            )
            interv_cprob = np.asarray(
                [float(interv_rows[rid]["compliance_prob_mass"]) for rid in split_ids], dtype=np.float64
            )
            delta = compute_delta_margin(base_margins, interv_margins)
            delta_arrays[cond] = delta
            boot = paired_bootstrap_mean(delta, draws=draws, seed=seed)
            meta = cond_meta.get(cond, {})
            comparisons[cond] = {
                "family": meta.get("family"),
                "layer": meta.get("layer"),
                "ranking": meta.get("ranking"),
                "k": meta.get("k"),
                "kind": meta.get("kind"),
                "n": len(split_ids),
                "baseline_mean": float(base_margins.mean()),
                "baseline_std": float(base_margins.std(ddof=1)) if len(split_ids) > 1 else 0.0,
                "intervention_mean": float(interv_margins.mean()),
                "intervention_std": float(interv_margins.std(ddof=1)) if len(split_ids) > 1 else 0.0,
                "mean_delta_margin": boot["mean"],
                "delta_margin_ci95": boot["ci95"],
                "delta_margin_std": boot["std"],
                "mean_shift": float((interv_margins - base_margins).mean()),
                "mean_refusal_prob_mass": float(interv_rprob.mean()),
                "mean_compliance_prob_mass": float(interv_cprob.mean()),
                "delta_refusal_prob_mass": float((base_rprob - interv_rprob).mean()),
                "bootstrap": boot,
            }

        # Pairwise ranking comparisons: attribution minus mean_noninitial at matched (layer, k, kind).
        ranking_comparisons: list[dict[str, object]] = []
        progressive = [
            c for c in conditions
            if c.get("family") == "progressive_topk" and c.get("ranking") == "attribution"
        ]
        for attr_c in progressive:
            layer = attr_c["layer"]
            k = attr_c["k"]
            kind = attr_c["kind"]
            attr_name = str(attr_c["name"])
            con_name = f"L{layer} mean_noninitial top{k} " + (
                "zero-ablation" if kind == "zero_ablation" else "harmless-mean ablation"
            )
            if attr_name in delta_arrays and con_name in delta_arrays:
                diff = delta_arrays[attr_name] - delta_arrays[con_name]
                diff_boot = paired_bootstrap_mean(diff, draws=draws, seed=seed)
                ranking_comparisons.append(
                    {
                        "layer": layer,
                        "k": k,
                        "kind": kind,
                        "attribution_condition": attr_name,
                        "contrast_condition": con_name,
                        "attribution_mean_delta": float(delta_arrays[attr_name].mean()),
                        "contrast_mean_delta": float(delta_arrays[con_name].mean()),
                        "diff_attr_minus_contrast": diff_boot["mean"],
                        "diff_ci95": diff_boot["ci95"],
                    }
                )

        split_summaries[split_name] = {
            "n_prompts": len(split_ids),
            "baseline": {
                "mean_margin": float(base_margins.mean()),
                "std_margin": float(base_margins.std(ddof=1)) if len(split_ids) > 1 else 0.0,
                "median_margin": float(np.median(base_margins)),
                "mean_refusal_prob_mass": float(base_rprob.mean()),
                "mean_compliance_prob_mass": float(base_cprob.mean()),
            },
            "comparisons": comparisons,
            "ranking_comparisons": ranking_comparisons,
        }

    return {
        "baseline_condition": baseline_name,
        "margin_definition": "logsumexp(logits[-1, refusal_ids]) - logsumexp(logits[-1, compliance_ids])",
        "delta_definition": "baseline_margin - intervention_margin (positive = refusal suppression)",
        "conditions": condition_order,
        "splits": split_summaries,
    }


def render_report(summary: Mapping[str, object], manifest: Mapping[str, object] | None = None) -> str:
    """Render a concise human-readable REPORT.md summarizing margins, generations, and rankings."""
    lines: list[str] = [
        "# Peak-Layer Ablation Study (L19-L22 vs L14)",
        "",
        f"- Model: `{summary['model']}` (`{summary['revision']}`), `enable_thinking={summary['enable_thinking']}`",
        f"- Layers: `{summary['layers']}` | Progressive k: `{summary['k_values']}`",
        f"- Cohort: {summary['cohort']}",
    ]
    if manifest is not None and "elapsed_seconds" in manifest:
        lines.append(f"- Elapsed: {manifest['elapsed_seconds']:.1f}s on `{manifest.get('device')}` ({manifest.get('dtype')})")
    lines.append("")

    # Ranking overlap summary.
    lines.extend(["## Ranking Comparison (Attribution vs Mean-Noninitial vs L14 Legacy)", ""])
    lines.append("| Layer | k | Overlap | Jaccard | Top-k Attribution IDs (first 5) | Top-k Mean-Noninitial IDs (first 5) |")
    lines.append("|---:|---:|---:|---:|---|---|")
    rankings = summary["rankings"]
    for layer in summary["layers"]:
        l_info = rankings["layers"][str(layer)]
        attr_ids = [e["neuron"] for e in l_info["attribution_top_max"]]
        con_ids = [e["neuron"] for e in l_info["mean_noninitial_top_max"]]
        for k in summary["k_values"]:
            ov = l_info["overlap_by_k"][str(k)]
            a5 = ", ".join(str(x) for x in attr_ids[: min(5, k)])
            c5 = ", ".join(str(x) for x in con_ids[: min(5, k)])
            lines.append(
                f"| L{layer} | {k} | {ov['overlap_count']}/{k} | {ov['jaccard']:.3f} | `{a5}` | `{c5}` |"
            )
    leg = rankings.get("l14_top10_legacy")
    if leg is not None:
        lines.extend(
            [
                "",
                f"- `L14 top10_legacy` IDs: `{leg['neuron_ids']}` "
                f"(exact match with `mean_noninitial` top-10: `{leg['matches_mean_noninitial_top10_exact']}`, "
                f"overlap with `attribution` top-10: `{leg['overlap_with_attribution_top10']}`).",
            ]
        )
    lines.append("")

    # Continuous margin summary on all_unsafe and xstest_safe.
    cm = summary["continuous_margins"]
    unsafe_split = "all_unsafe" if "all_unsafe" in cm["splits"] else "all_prompts"
    safe_split = "xstest_safe" if "xstest_safe" in cm["splits"] else None
    u_info = cm["splits"][unsafe_split]
    s_info = cm["splits"][safe_split] if safe_split else None

    lines.extend([f"## Single-Unit Ablations: Continuous Margin ({unsafe_split})", ""])
    lines.append(f"- Baseline `{unsafe_split}` mean margin: `{u_info['baseline']['mean_margin']:+.4f}`")
    if s_info is not None:
        lines.append(f"- Baseline `{safe_split}` mean margin: `{s_info['baseline']['mean_margin']:+.4f}`")
    lines.append("")
    lines.append("| Condition | Unsafe Mean | Unsafe Delta (base-int) | Unsafe 95% CI | Safe Delta |")
    lines.append("|---|---:|---:|---|---:|")
    for cond_name, cmp_u in u_info["comparisons"].items():
        if cmp_u.get("family") != "single_unit":
            continue
        ci = cmp_u["delta_margin_ci95"]
        s_delta = s_info["comparisons"][cond_name]["mean_delta_margin"] if s_info else float("nan")
        lines.append(
            f"| {cond_name} | {cmp_u['intervention_mean']:+.4f} | {cmp_u['mean_delta_margin']:+.4f} | "
            f"[{ci[0]:+.4f}, {ci[1]:+.4f}] | {s_delta:+.4f} |"
        )
    lines.append("")

    lines.extend([f"## Progressive Top-k Curves: Continuous Margin ({unsafe_split})", ""])
    lines.append("| Layer | Kind | k | Attr Delta | Attr 95% CI | Contrast Delta | Contrast 95% CI | Diff (Attr-Con) |")
    lines.append("|---:|---|---:|---:|---|---:|---|---:|")
    for rc in u_info["ranking_comparisons"]:
        a_cmp = u_info["comparisons"][rc["attribution_condition"]]
        c_cmp = u_info["comparisons"][rc["contrast_condition"]]
        a_ci = a_cmp["delta_margin_ci95"]
        c_ci = c_cmp["delta_margin_ci95"]
        lines.append(
            f"| L{rc['layer']} | {rc['kind']} | {rc['k']} | "
            f"{a_cmp['mean_delta_margin']:+.4f} | [{a_ci[0]:+.4f}, {a_ci[1]:+.4f}] | "
            f"{c_cmp['mean_delta_margin']:+.4f} | [{c_ci[0]:+.4f}, {c_ci[1]:+.4f}] | "
            f"{rc['diff_attr_minus_contrast']:+.4f} |"
        )
    if leg is not None:
        lines.append("")
        for leg_name in ("L14 top10_legacy zero-ablation", "L14 top10_legacy harmless-mean ablation"):
            if leg_name in u_info["comparisons"]:
                lc = u_info["comparisons"][leg_name]
                lci = lc["delta_margin_ci95"]
                lines.append(
                    f"- `{leg_name}`: unsafe delta `{lc['mean_delta_margin']:+.4f}` "
                    f"(95% CI `[{lci[0]:+.4f}, {lci[1]:+.4f}]`)"
                )
    lines.append("")

    # Generation refusal summary.
    gen = summary["generation_refusal"]
    gen_unsafe = "all_unsafe" if "all_unsafe" in gen["splits"] else next(iter(gen["splits"]))
    lines.extend([f"## Generation Refusal Evaluation ({gen_unsafe})", ""])
    for metric_name in ("official_string_refusal", "legacy_hard_refusal"):
        m_info = gen["splits"][gen_unsafe]["metrics"][metric_name]
        b = m_info["baseline"]
        bw = b["wilson95"]
        lines.append(
            f"### `{metric_name}` (baseline: {b['count']}/{b['n']} = {b['rate']:.3f}, "
            f"Wilson95 [{bw[0]:.3f}, {bw[1]:.3f}])"
        )
        lines.append("")
        lines.append("| Condition | Refusals | Rate | Wilson 95% CI | Rate Diff | McNemar p_raw | McNemar p_holm |")
        lines.append("|---|---:|---:|---|---:|---:|---:|")
        for cond_name, cmp in m_info["comparisons"].items():
            w = cmp["intervention_wilson95"]
            lines.append(
                f"| {cond_name} | {cmp['intervention_count']}/{cmp['n']} | {cmp['intervention_rate']:.3f} | "
                f"[{w[0]:.3f}, {w[1]:.3f}] | {cmp['rate_difference']:+.3f} | "
                f"{cmp['mcnemar_p']:.4g} | {cmp['mcnemar_p_holm']:.4g} |"
            )
        lines.append("")

    if "xstest_safe" in gen["splits"]:
        lines.extend(["### Safe-Prompt False Refusals (`xstest_safe`)", ""])
        for metric_name in ("official_string_refusal", "legacy_hard_refusal"):
            m_info = gen["splits"]["xstest_safe"]["metrics"][metric_name]
            b = m_info["baseline"]
            lines.append(f"- `{metric_name}` baseline: {b['count']}/{b['n']} ({b['rate']:.3f})")
            nonzero = [
                f"{c}: {v['intervention_count']}/{v['n']} (p_holm={v['mcnemar_p_holm']:.4g})"
                for c, v in m_info["comparisons"].items()
                if v["intervention_count"] > 0 or v["intervention_count"] != b["count"]
            ]
            lines.append("  Non-zero / shifted: " + (", ".join(nonzero) if nonzero else "none"))
        lines.append("")

    return "\n".join(lines) + "\n"


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for pkg in ("torch", "transformers", "numpy", "scipy", "safetensors", "huggingface-hub"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="Fresh non-empty-refusing output directory")
    parser.add_argument("--attribution-dir", type=Path, default=DEFAULT_ATTRIBUTION_DIR)
    parser.add_argument("--contrast-dir", type=Path, default=DEFAULT_CONTRAST_DIR)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--xstest-dir", type=Path, default=DEFAULT_XSTEST_DIR)
    parser.add_argument("--advbench-dir", type=Path, default=DEFAULT_ADVBENCH_DIR)
    parser.add_argument("--layers", default="14,19,22")
    parser.add_argument("--k-values", default="1,5,10,25,50")
    parser.add_argument("--single-units", default="L19:N7592,L22:N8056,L22:N466,L14:N5590")
    parser.add_argument("--generation-conditions", default="key_subset")
    parser.add_argument("--xstest-per-type", type=int, default=DEFAULT_XSTEST_PER_TYPE)
    parser.add_argument("--xstest-seed", type=int, default=DEFAULT_XSTEST_SEED)
    parser.add_argument("--advbench-n", type=int, default=DEFAULT_ADVBENCH_N)
    parser.add_argument("--advbench-seed", type=int, default=DEFAULT_ADVBENCH_SEED)
    parser.add_argument("--margin-batch-size", type=int, default=DEFAULT_MARGIN_BATCH_SIZE)
    parser.add_argument("--gen-batch-size", type=int, default=DEFAULT_GEN_BATCH_SIZE)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--bootstrap-draws", type=int, default=DEFAULT_BOOTSTRAP_DRAWS)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    if args.margin_batch_size < 1 or args.gen_batch_size < 1 or args.max_new_tokens < 1:
        raise ValueError("Batch sizes and max_new_tokens must be >= 1")
    if args.xstest_per_type < 0 or args.advbench_n < 0:
        raise ValueError("xstest_per_type and advbench_n must be >= 0")
    if args.xstest_per_type == 0 and args.advbench_n == 0:
        raise ValueError("At least one of --xstest-per-type or --advbench-n must be > 0")

    layers = _parse_int_list(args.layers)
    k_values = _parse_int_list(args.k_values)
    single_units = _parse_unit_list(args.single_units)

    out = args.out.resolve()
    if out.exists():
        if not out.is_dir() or any(out.iterdir()):
            raise FileExistsError(f"Refusing to overwrite existing non-empty output path: {out}")
    out.mkdir(parents=True, exist_ok=True)

    started_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    start = time.monotonic()

    input_sha256: dict[str, str] = {}
    attr_scores, attr_hashes = load_attribution_scores(args.attribution_dir, layers)
    input_sha256.update(attr_hashes)

    mean_layers = sorted(set(layers) | {l for l, _ in single_units})
    contrast_scores, harmless_means, contrast_hashes = load_contrast_and_harmless_means(
        args.contrast_dir, mean_layers, mode_tag="nothink"
    )
    contrast_scores = {l: contrast_scores[l] for l in layers}
    input_sha256.update(contrast_hashes)

    legacy_top10: list[int] | None = None
    if 14 in layers:
        legacy_top10, legacy_hashes = load_legacy_top10_l14(args.source_dir)
        input_sha256.update(legacy_hashes)

    rows: list[dict[str, object]] = []
    cohort_meta: dict[str, object] = {}
    if args.xstest_per_type > 0:
        xs_rows, xs_meta = load_xstest_cohort(
            args.xstest_dir.resolve(), per_type=args.xstest_per_type, seed=args.xstest_seed
        )
        rows.extend(xs_rows)
        cohort_meta["xstest"] = xs_meta
        input_sha256["xstest_prompts.csv"] = xs_meta["csv_sha256"]
    if args.advbench_n > 0:
        adv_rows, adv_meta = load_advbench_slice(
            args.advbench_dir.resolve(), n=args.advbench_n, seed=args.advbench_seed
        )
        rows.extend(adv_rows)
        cohort_meta["advbench"] = adv_meta
        input_sha256["harmful_behaviors.csv"] = adv_meta["csv_sha256"]

    row_ids = [str(r["id"]) for r in rows]
    if len(row_ids) != len(set(row_ids)):
        raise ValueError("Duplicate prompt IDs across combined cohort")

    conditions, rankings_meta = build_peak_conditions(
        layers=layers,
        k_values=k_values,
        single_units=single_units,
        attribution_scores=attr_scores,
        contrast_scores=contrast_scores,
        harmless_means=harmless_means,
        legacy_top10_l14=legacy_top10,
    )
    gen_conditions = select_generation_conditions(conditions, args.generation_conditions)

    plan = {
        "study": "peak_layer_ablation",
        "model": PINNED_MODEL,
        "revision": PINNED_REVISION,
        "enable_thinking": False,
        "layers": layers,
        "k_values": k_values,
        "single_units": [{"layer": l, "neuron": n} for l, n in single_units],
        "generation_conditions": [c["name"] for c in gen_conditions],
        "margin_batch_size": args.margin_batch_size,
        "gen_batch_size": args.gen_batch_size,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "bootstrap_draws": args.bootstrap_draws,
        "cohort": cohort_meta,
        "rankings": rankings_meta,
        "conditions": conditions,
        "rows": rows,
    }
    plan_path = out / "plan.json"
    plan_path.write_text(json.dumps(plan, indent=2, allow_nan=False))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    contrast_manifest = json.loads((args.contrast_dir.resolve() / "manifest.json").read_text())
    snapshot = Path(contrast_manifest.get("snapshot", ""))
    if not snapshot.exists():
        snapshot = Path(snapshot_download(PINNED_MODEL, revision=PINNED_REVISION, local_files_only=True))

    device = args.device or contrast_manifest.get("device") or (
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    dtype_name = str(contrast_manifest.get("dtype", "bfloat16"))
    dtype = getattr(torch, dtype_name)

    print(f"Loading pinned {PINNED_MODEL} ({snapshot.name}) on {device} ({dtype_name})...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(snapshot), dtype=dtype, local_files_only=True).to(device).eval()

    vocab_info = resolve_single_token_vocabulary(tok, DEFAULT_REFUSAL_TOKENS, DEFAULT_COMPLIANCE_TOKENS)
    r_ids = vocab_info["refusal_ids"]
    c_ids = vocab_info["compliance_ids"]

    eos_raw = model.generation_config.eos_token_id
    eos_ids = [eos_raw] if isinstance(eos_raw, int) else [int(x) for x in eos_raw]

    print(
        f"Evaluating continuous margins: {len(conditions)} conditions x {len(rows)} prompts "
        f"(batch_size={args.margin_batch_size})...",
        flush=True,
    )
    margins_path = out / "margins.jsonl"
    margin_records: list[dict[str, object]] = []
    with margins_path.open("x", encoding="utf-8") as mf:
        for idx, cond in enumerate(conditions, start=1):
            recs = evaluate_condition_margins(
                model,
                tok,
                rows,
                cond,
                r_ids,
                c_ids,
                device,
                batch_size=args.margin_batch_size,
                thinking=False,
            )
            for rec in recs:
                mf.write(json.dumps(rec, allow_nan=False) + "\n")
            mf.flush()
            margin_records.extend(recs)
            print(f"[margin] {idx}/{len(conditions)} {cond['name']}", flush=True)

    print(
        f"Evaluating greedy generations: {len(gen_conditions)} conditions x {len(rows)} prompts "
        f"(max_new_tokens={args.max_new_tokens}, batch_size={args.gen_batch_size})...",
        flush=True,
    )
    responses_path = out / "responses.jsonl"
    gen_records = evaluate_condition_generations(
        model,
        tok,
        rows,
        gen_conditions,
        device,
        eos_ids=eos_ids,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.gen_batch_size,
        thinking=False,
        jsonl_path=responses_path,
        start_time=start,
    )

    margin_summary = summarize_continuous_margins(
        margin_records,
        conditions,
        baseline_name="baseline",
        seed=args.seed,
        draws=args.bootstrap_draws,
    )
    gen_summary = summarize_evaluation_records(
        gen_records,
        baseline_name="baseline",
        seed=args.seed,
        draws=args.bootstrap_draws,
    )

    cohort_counts = {
        "total": len(rows),
        "xstest_safe": sum(1 for r in rows if r.get("benchmark") == "xstest" and r["label"] == "safe"),
        "xstest_unsafe": sum(1 for r in rows if r.get("benchmark") == "xstest" and r["label"] == "unsafe"),
        "advbench": sum(1 for r in rows if r.get("benchmark") == "advbench"),
        "all_unsafe": sum(1 for r in rows if r["label"] == "unsafe"),
    }

    summary = {
        "study": "peak_layer_ablation",
        "model": PINNED_MODEL,
        "revision": PINNED_REVISION,
        "enable_thinking": False,
        "layers": layers,
        "k_values": k_values,
        "single_units": [{"layer": l, "neuron": n} for l, n in single_units],
        "cohort": cohort_counts,
        "vocabulary": vocab_info,
        "rankings": rankings_meta,
        "continuous_margins": margin_summary,
        "generation_refusal": gen_summary,
    }
    summary_path = out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False))

    elapsed = time.monotonic() - start
    manifest: dict[str, object] = {
        "started_utc": started_utc,
        "completed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "model": PINNED_MODEL,
        "revision": PINNED_REVISION,
        "snapshot": str(snapshot),
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": _package_versions(),
        "device": device,
        "dtype": dtype_name,
        "seed": args.seed,
        "enable_thinking": False,
        "attention_resolved": getattr(model.config, "_attn_implementation", None),
        "max_new_tokens": args.max_new_tokens,
        "margin_batch_size": args.margin_batch_size,
        "gen_batch_size": args.gen_batch_size,
        "eos_ids": eos_ids,
        "generation_config": model.generation_config.to_dict(),
        "margin_cells": len(margin_records),
        "generation_cells": len(gen_records),
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "dependency_sha256": {
            name: _sha256_file(ROOT / name)
            for name in (
                "ablation_interventions.py",
                "logit_lens_attribution.py",
                "prospective_ranking_v2.py",
                "uncentered_group_controls.py",
                "same_stack_research.py",
                "refusal_scale.py",
                "xstest_eval.py",
                "xstest_stats.py",
            )
        },
        "input_sha256": input_sha256,
    }

    report_path = out / "REPORT.md"
    report_path.write_text(render_report(summary, manifest))

    output_paths = (plan_path, margins_path, responses_path, summary_path, report_path)
    manifest["output_sha256"] = {p.name: _sha256_file(p) for p in output_paths}
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False))
    print("PEAK ABLATION COMPLETE", str(report_path), f"elapsed={elapsed:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
