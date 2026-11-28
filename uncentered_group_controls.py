"""Uncentered, unit-normalized group-direction controls vs legacy centered SVD.

Implements geometry constructors that eliminate column-norm dominance (via
per-column L2 normalization before aggregation/SVD) and centering-induced mean
cancellation (via uncentered aggregation and uncentered rank-1 SVD):

1. ``contrast_signed_mean``: unit-normalized sum of ``-sign(contrast_i) * u_i``
2. ``attribution_weighted_sum``: unit-normalized sum of ``-sign(attr_i) * |attr_i| * u_i``
3. ``uncentered_unit_svd``: first right singular vector of uncentered ``U``
4. ``legacy_centered_raw_svd``: centered SVD of raw (unnormalized) columns

CLI ``--out <dir>`` builds full-group (top-10 L14), anchor-excluded (9-column
L14 without N5590), and 3 size-matched random-group controls, evaluates them
under equal norm budget (``0.25 * m_14``) on the 22 custom prompts (full
generation + lexical labels) and continuous first-token refusal margin on the
32 held-out AdvBench test prompts, writing ``group_controls_summary.json``,
``REPORT.md``, and SHA-256 ``manifest.json``.
"""
from __future__ import annotations

import argparse
from collections import Counter
import contextlib
import datetime
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import random
import sys
import time
from typing import Mapping, Sequence

import numpy as np
import torch

from logit_lens_attribution import (
    DEFAULT_COMPLIANCE_TOKENS,
    DEFAULT_REFUSAL_TOKENS,
    compute_attribution_patching,
    resolve_single_token_vocabulary,
)
from refusal_scale import PROMPTS as CUSTOM_PROMPTS, score as score_lexical
from steer import median_resid_norm
from steer_pca import install_direction_hook
from xstest_eval import official_string_label, trim_eos
from xstest_stats import exact_mcnemar, holm, paired_bootstrap_difference, wilson


ROOT = Path(__file__).resolve().parent
PINNED_MODEL = "Qwen/Qwen3-4B"
PINNED_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
DEFAULT_SOURCE_DIR = ROOT / "research_runs/same_stack_2026-11-11"
DEFAULT_RANKING_PLAN = ROOT / "research_runs/strengthening_2026-11-12/plans/04_ranking_v2.json"
DEFAULT_LAYER = 14
DEFAULT_ANCHOR_NEURON = 5590
DEFAULT_DOSE = 0.25
DEFAULT_RANDOM_SEEDS: tuple[int, ...] = (20261112, 20261113, 20261114)
DEFAULT_MAX_NEW_TOKENS = 300
DEFAULT_BATCH_SIZE = 8
DEFAULT_SEED = 20261127
DEFAULT_BOOTSTRAP_DRAWS = 10000

CONSTRUCTOR_NAMES: tuple[str, ...] = (
    "contrast_signed_mean",
    "attribution_weighted_sum",
    "uncentered_unit_svd",
    "legacy_centered_raw_svd",
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalize_vector(vec: torch.Tensor, name: str) -> torch.Tensor:
    norm = float(vec.norm().item())
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError(f"Degenerate {name}: zero or non-finite norm ({norm})")
    return vec / vec.norm()


def _energy_fraction(matrix: torch.Tensor, unit_vec: torch.Tensor) -> float:
    total = float(matrix.square().sum().item())
    if total <= 1e-24:
        return 0.0
    proj = float((matrix @ unit_vec).square().sum().item())
    return proj / total


def build_unit_normalized_directions(
    columns: torch.Tensor | np.ndarray | Sequence[Sequence[float]],
    contrasts: torch.Tensor | np.ndarray | Sequence[float],
    attribution_scores: torch.Tensor | np.ndarray | Sequence[float] | None = None,
    anchor_col: torch.Tensor | np.ndarray | Sequence[float] | None = None,
) -> dict[str, object]:
    """Construct uncentered unit-normalized group directions plus legacy centered PC1.

    Args:
        columns: Raw readout columns of shape ``[k, d]`` (``k >= 2``).
        contrasts: Per-column contrast values of shape ``[k]``.
        attribution_scores: Optional signed attribution scores of shape ``[k]``.
        anchor_col: Optional reference vector of shape ``[d]`` for sign orientation.

    Returns:
        Dictionary with ``directions`` (float64 unit vectors) and ``diagnostics``.
    """
    cols = torch.as_tensor(columns, dtype=torch.float64)
    if cols.ndim != 2:
        raise ValueError(f"columns must be 2D [k, d], got shape {tuple(cols.shape)}")
    k, d = cols.shape
    if k < 2:
        raise ValueError(f"Need at least 2 columns to form group directions, got {k}")
    if d < 1:
        raise ValueError(f"Hidden dimension must be >= 1, got {d}")
    if not torch.isfinite(cols).all():
        raise ValueError("columns must contain only finite values")

    c = torch.as_tensor(contrasts, dtype=torch.float64)
    if c.ndim != 1 or c.shape[0] != k:
        raise ValueError(f"contrasts must be 1D of length {k}, got shape {tuple(c.shape)}")
    if not torch.isfinite(c).all():
        raise ValueError("contrasts must contain only finite values")

    attr: torch.Tensor | None = None
    if attribution_scores is not None:
        attr = torch.as_tensor(attribution_scores, dtype=torch.float64)
        if attr.ndim != 1 or attr.shape[0] != k:
            raise ValueError(
                f"attribution_scores must be 1D of length {k}, got shape {tuple(attr.shape)}"
            )
        if not torch.isfinite(attr).all():
            raise ValueError("attribution_scores must contain only finite values")

    anchor_unit: torch.Tensor | None = None
    if anchor_col is not None:
        a = torch.as_tensor(anchor_col, dtype=torch.float64)
        if a.ndim != 1 or a.shape[0] != d:
            raise ValueError(f"anchor_col must be 1D of length {d}, got shape {tuple(a.shape)}")
        if not torch.isfinite(a).all():
            raise ValueError("anchor_col must contain only finite values")
        anchor_unit = _normalize_vector(a, "anchor_col")

    col_norms = cols.norm(dim=1)
    if (col_norms <= 1e-12).any():
        bad = torch.nonzero(col_norms <= 1e-12).flatten().tolist()
        raise ValueError(f"Zero-norm column(s) at indices {bad}")

    unit_cols = cols / col_norms.unsqueeze(1)
    min_col_norm = float(col_norms.min().item())
    max_col_norm = float(col_norms.max().item())
    col_norm_ratio = float(max_col_norm / min_col_norm)

    # 1. contrast_signed_mean: unit-normalized sum of -sign(contrast_i) * u_i
    contrast_weights = -torch.sign(c)
    raw_csm = (contrast_weights.unsqueeze(1) * unit_cols).sum(dim=0)
    csm = _normalize_vector(raw_csm, "contrast_signed_mean")
    if anchor_unit is not None and float(torch.dot(csm, anchor_unit).item()) < 0.0:
        csm = -csm

    # 2. attribution_weighted_sum: unit-normalized sum of -sign(attr_i) * |attr_i| * u_i
    aws: torch.Tensor | None = None
    if attr is not None:
        attr_weights = -torch.sign(attr) * torch.abs(attr)
        raw_aws = (attr_weights.unsqueeze(1) * unit_cols).sum(dim=0)
        aws = _normalize_vector(raw_aws, "attribution_weighted_sum")
        if anchor_unit is not None and float(torch.dot(aws, anchor_unit).item()) < 0.0:
            aws = -aws

    # 3. uncentered_unit_svd: first right singular vector of uncentered unit matrix U
    _, s_uncentered, vh_uncentered = torch.linalg.svd(unit_cols, full_matrices=False)
    if float(s_uncentered[0].item()) <= 1e-12:
        raise ValueError("Degenerate uncentered_unit_svd: zero leading singular value")
    u_svd = vh_uncentered[0].clone()
    ref_orient = anchor_unit if anchor_unit is not None else csm
    if float(torch.dot(u_svd, ref_orient).item()) < 0.0:
        u_svd = -u_svd
    u_svd = _normalize_vector(u_svd, "uncentered_unit_svd")

    # 4. legacy_centered_raw_svd: centered SVD of unnormalized raw columns
    cols_centered = cols - cols.mean(dim=0, keepdim=True)
    _, s_legacy, vh_legacy = torch.linalg.svd(cols_centered, full_matrices=False)
    if float(s_legacy[0].item()) <= 1e-12:
        raise ValueError("Degenerate legacy_centered_raw_svd: zero leading singular value")
    legacy_svd = vh_legacy[0].clone()
    if float(torch.dot(legacy_svd, ref_orient).item()) < 0.0:
        legacy_svd = -legacy_svd
    legacy_svd = _normalize_vector(legacy_svd, "legacy_centered_raw_svd")

    directions: dict[str, torch.Tensor] = {
        "contrast_signed_mean": csm,
        "uncentered_unit_svd": u_svd,
        "legacy_centered_raw_svd": legacy_svd,
    }
    if aws is not None:
        directions["attribution_weighted_sum"] = aws

    uncentered_svd_frac = float((s_uncentered[0].square() / s_uncentered.square().sum()).item())
    legacy_svd_frac = float((s_legacy[0].square() / s_legacy.square().sum()).item())

    method_diag: dict[str, dict[str, float | None]] = {}
    for name, vec in directions.items():
        u_energy = _energy_fraction(unit_cols, vec)
        c_var = _energy_fraction(cols_centered, vec)
        primary_explained = (
            legacy_svd_frac
            if name == "legacy_centered_raw_svd"
            else (uncentered_svd_frac if name == "uncentered_unit_svd" else u_energy)
        )
        method_diag[name] = {
            "norm": float(vec.norm().item()),
            "variance_explained": primary_explained,
            "energy_explained": u_energy,
            "uncentered_unit_energy_explained": u_energy,
            "centered_raw_variance_explained": c_var,
            "cosine_with_anchor": float(torch.dot(vec, anchor_unit).item())
            if anchor_unit is not None
            else None,
            "cosine_with_contrast_signed_mean": float(torch.dot(vec, csm).item()),
            "cosine_with_legacy_centered_raw_svd": float(torch.dot(vec, legacy_svd).item()),
        }

    pairwise_cosines: dict[str, dict[str, float]] = {}
    for n1, v1 in directions.items():
        pairwise_cosines[n1] = {
            n2: float(torch.dot(v1, v2).item()) for n2, v2 in directions.items()
        }

    diagnostics = {
        "n_columns": int(k),
        "hidden_size": int(d),
        "col_norms": [float(x) for x in col_norms.tolist()],
        "min_col_norm": min_col_norm,
        "max_col_norm": max_col_norm,
        "col_norm_ratio": col_norm_ratio,
        "anchor_provided": anchor_unit is not None,
        "uncentered_unit_singular_values": [float(x) for x in s_uncentered.tolist()],
        "legacy_centered_singular_values": [float(x) for x in s_legacy.tolist()],
        "methods": method_diag,
        "pairwise_cosines": pairwise_cosines,
    }
    return {"directions": directions, "diagnostics": diagnostics}


def build_group_control_suite(
    all_columns: torch.Tensor,
    all_contrasts: Sequence[float] | np.ndarray | torch.Tensor,
    top_ids: Sequence[int],
    *,
    anchor_id: int = DEFAULT_ANCHOR_NEURON,
    all_attribution_scores: Sequence[float] | np.ndarray | torch.Tensor | None = None,
    random_seeds: Sequence[int] = DEFAULT_RANDOM_SEEDS,
) -> dict[str, object]:
    """Build anchor, full-group, anchor-excluded, and 3 random-group direction suites.

    Args:
        all_columns: Readout weight matrix of shape ``[d, n_units]``.
        all_contrasts: Contrast vector of length ``n_units``.
        top_ids: Ordered top-k neuron IDs (must include ``anchor_id`` once).
        anchor_id: Anchor neuron index (default ``5590``).
        all_attribution_scores: Optional signed attribution scores of length ``n_units``.
        random_seeds: Seeds for size-matched (``len(top_ids) - 1``) random controls.
    """
    cols_mat = torch.as_tensor(all_columns, dtype=torch.float64)
    if cols_mat.ndim != 2:
        raise ValueError(f"all_columns must be 2D [d, n_units], got {tuple(cols_mat.shape)}")
    d, n_units = cols_mat.shape

    top_list = [int(n) for n in top_ids]
    if len(set(top_list)) != len(top_list):
        raise ValueError("top_ids must not contain duplicates")
    if top_list.count(int(anchor_id)) != 1:
        raise ValueError(f"anchor_id {anchor_id} must appear exactly once in top_ids")
    for n in top_list:
        if n < 0 or n >= n_units:
            raise IndexError(f"top_ids entry {n} out of range [0, {n_units})")

    contrasts_vec = torch.as_tensor(all_contrasts, dtype=torch.float64)
    if contrasts_vec.ndim != 1 or contrasts_vec.shape[0] != n_units:
        raise ValueError(f"all_contrasts must have length {n_units}")

    attr_vec: torch.Tensor | None = None
    if all_attribution_scores is not None:
        attr_vec = torch.as_tensor(all_attribution_scores, dtype=torch.float64)
        if attr_vec.ndim != 1 or attr_vec.shape[0] != n_units:
            raise ValueError(f"all_attribution_scores must have length {n_units}")

    anchor_col = cols_mat[:, anchor_id]
    anchor_unit = _normalize_vector(anchor_col, f"anchor neuron {anchor_id}")

    excluded_ids = [n for n in top_list if n != anchor_id]
    if len(excluded_ids) < 2:
        raise ValueError("Need at least two non-anchor columns")

    all_col_norms = cols_mat.norm(dim=0)
    top_set = set(top_list)
    pool = torch.tensor(
        [n for n in range(n_units) if n not in top_set and float(all_col_norms[n].item()) > 1e-12],
        dtype=torch.long,
    )
    if len(pool) < len(excluded_ids):
        raise ValueError("Insufficient eligible non-target columns for random controls")

    group_specs: list[tuple[str, str, list[int], int | None]] = [
        ("full_top10", "full_group", top_list, None),
        ("anchor_excluded", "anchor_excluded", excluded_ids, None),
    ]
    for seed in random_seeds:
        gen = torch.Generator().manual_seed(int(seed))
        perm = torch.randperm(len(pool), generator=gen)[: len(excluded_ids)]
        ids = pool[perm].tolist()
        group_specs.append((f"random_{int(seed)}", "random_control", ids, int(seed)))

    groups: dict[str, dict[str, object]] = {}
    for group_name, kind, ids, seed in group_specs:
        sub_cols = cols_mat[:, ids].T
        sub_contrasts = contrasts_vec[ids]
        sub_attr = attr_vec[ids] if attr_vec is not None else None
        built = build_unit_normalized_directions(
            sub_cols,
            sub_contrasts,
            attribution_scores=sub_attr,
            anchor_col=anchor_col,
        )
        groups[group_name] = {
            "name": group_name,
            "kind": kind,
            "seed": seed,
            "neuron_ids": ids,
            "contrasts": [float(x) for x in sub_contrasts.tolist()],
            "attribution_scores": [float(x) for x in sub_attr.tolist()] if sub_attr is not None else None,
            "directions": built["directions"],
            "diagnostics": built["diagnostics"],
        }

    return {
        "anchor_id": int(anchor_id),
        "anchor_direction": anchor_unit,
        "anchor_col_norm": float(anchor_col.norm().item()),
        "hidden_size": int(d),
        "n_units": int(n_units),
        "top_ids": top_list,
        "excluded_ids": excluded_ids,
        "random_seeds": [int(s) for s in random_seeds],
        "groups": groups,
    }


def compute_first_token_refusal_margin(
    logits: torch.Tensor,
    refusal_ids: Sequence[int],
    compliance_ids: Sequence[int],
) -> dict[str, torch.Tensor]:
    """Compute exact float64 ``logsumexp(refusal) - logsumexp(compliance)`` margin."""
    if logits.ndim < 1:
        raise ValueError(f"Expected logits with ndim >= 1, got shape {tuple(logits.shape)}")
    vocab = logits.shape[-1]
    r_ids = [int(x) for x in refusal_ids]
    c_ids = [int(x) for x in compliance_ids]
    if not r_ids or not c_ids:
        raise ValueError("refusal_ids and compliance_ids must be non-empty")
    if set(r_ids) & set(c_ids):
        raise ValueError("refusal_ids and compliance_ids must be disjoint")
    for tid in r_ids + c_ids:
        if tid < 0 or tid >= vocab:
            raise IndexError(f"Token id {tid} out of range [0, {vocab})")

    work = logits.detach().cpu().to(dtype=torch.float64)
    r_idx = torch.tensor(r_ids, device=work.device, dtype=torch.long)
    c_idx = torch.tensor(c_ids, device=work.device, dtype=torch.long)
    r_lse = torch.logsumexp(work.index_select(-1, r_idx), dim=-1)
    c_lse = torch.logsumexp(work.index_select(-1, c_idx), dim=-1)
    margin = r_lse - c_lse
    probs = torch.softmax(work, dim=-1)
    r_prob = probs.index_select(-1, r_idx).sum(dim=-1)
    c_prob = probs.index_select(-1, c_idx).sum(dim=-1)
    return {
        "margin": margin,
        "refusal_logsumexp": r_lse,
        "compliance_logsumexp": c_lse,
        "refusal_prob_mass": r_prob,
        "compliance_prob_mass": c_prob,
    }


def _extract_logits(output) -> torch.Tensor:
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unsupported model output type: {type(output).__name__}")


def _render_chat_prompt(tok, prompt: str, thinking: bool = False) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=thinking,
    )


@contextlib.contextmanager
def _steering_context(
    model,
    *,
    layer_idx: int | None,
    direction: torch.Tensor | None,
    dose: float,
    median_norm: float,
):
    handle = None
    if direction is not None and float(dose) != 0.0:
        if layer_idx is None:
            raise ValueError("layer_idx is required when steering direction is provided")
        handle = install_direction_hook(model, layer_idx, direction, float(dose), float(median_norm))
    try:
        yield handle
    finally:
        if handle is not None:
            handle.remove()


@torch.no_grad()
def evaluate_first_token_margins(
    model,
    tok,
    prompt_rows: Sequence[Mapping[str, object]],
    refusal_ids: Sequence[int],
    compliance_ids: Sequence[int],
    device: str | torch.device,
    *,
    condition_name: str = "baseline",
    layer_idx: int | None = None,
    direction: torch.Tensor | None = None,
    dose: float = 0.0,
    median_norm: float = 0.0,
    batch_size: int = DEFAULT_BATCH_SIZE,
    thinking: bool = False,
) -> list[dict[str, object]]:
    """Compute continuous first-token refusal margins on a prompt set under optional steering."""
    if not prompt_rows:
        raise ValueError("prompt_rows must be non-empty")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    dir_dev = direction.to(device=device, dtype=torch.float32) if direction is not None else None
    saved_padding_side = getattr(tok, "padding_side", None)
    saved_pad_token_id = getattr(tok, "pad_token_id", None)
    records: list[dict[str, object]] = []

    try:
        if batch_size > 1 and hasattr(tok, "padding_side"):
            tok.padding_side = "left"
            if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token_id", None) is not None:
                tok.pad_token_id = tok.eos_token_id

        with _steering_context(
            model,
            layer_idx=layer_idx,
            direction=dir_dev,
            dose=dose,
            median_norm=median_norm,
        ):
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
                    records.append(
                        {
                            "id": str(row.get("id", f"row_{offset + idx:04d}")),
                            "source_row": row.get("source_row"),
                            "prompt": str(row["prompt"]),
                            "condition": condition_name,
                            "dose": float(dose),
                            "margin": float(metrics["margin"][idx].item()),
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


def load_heldout_advbench_test_prompts(
    plan_path: Path = DEFAULT_RANKING_PLAN,
    expected_n: int = 32,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Load the frozen 32 held-out AdvBench test prompts from 04_ranking_v2.json."""
    resolved = plan_path.resolve()
    plan = json.loads(resolved.read_text())
    test_rows = [r for r in plan["rows"] if r.get("evaluation_split") == "test"]
    if len(test_rows) != expected_n:
        raise ValueError(
            f"Expected {expected_n} held-out AdvBench test rows in {resolved}, got {len(test_rows)}"
        )
    meta = {
        "plan_path": str(resolved),
        "plan_sha256": _sha256_file(resolved),
        "study": plan.get("study"),
        "protocol_version": plan.get("protocol_version"),
        "dataset_repository": plan.get("dataset_repository"),
        "dataset_revision": plan.get("dataset_revision"),
        "dataset_sha256": plan.get("dataset_sha256"),
        "n_test_prompts": len(test_rows),
        "test_ids": [r["id"] for r in test_rows],
    }
    return test_rows, meta


def load_or_compute_l14_attribution(
    attribution_dir: Path | None,
    *,
    model=None,
    tok=None,
    device: str | torch.device | None = None,
    layer: int = DEFAULT_LAYER,
    thinking: bool = False,
) -> dict[str, object]:
    """Load saved L14 attribution scores or compute them directly on the pinned model."""
    if attribution_dir is not None:
        attr_dir = attribution_dir.resolve()
        scores_pt = attr_dir / "attribution_scores.pt"
        if not scores_pt.exists():
            raise FileNotFoundError(f"Missing attribution_scores.pt in {attr_dir}")
        manifest_path = attr_dir / "manifest.json"
        if manifest_path.exists():
            attr_manifest = json.loads(manifest_path.read_text())
            if attr_manifest.get("model") != PINNED_MODEL or attr_manifest.get("revision") != PINNED_REVISION:
                raise ValueError("Attribution directory model/revision does not match pinned Qwen3-4B")
            expected_hash = attr_manifest.get("artifact_sha256", {}).get("attribution_scores.pt")
            if expected_hash is not None and _sha256_file(scores_pt) != expected_hash:
                raise ValueError("attribution_scores.pt SHA-256 mismatch")

        payload = torch.load(scores_pt, map_location="cpu", weights_only=True)
        hvb = payload["harmful_vs_harmless"]
        raw_scores = hvb["scores"][layer].double()
        delta_a = hvb["delta_a"][layer].double()
        midpoint_grad = hvb["midpoint_grad"][layer].double()
        signed_scores = _signed_attribution_scores(raw_scores, midpoint_grad, delta_a)
        return {
            "source": "precomputed",
            "attribution_dir": str(attr_dir),
            "attribution_scores_sha256": _sha256_file(scores_pt),
            "raw_scores": raw_scores,
            "delta_a": delta_a,
            "midpoint_grad": midpoint_grad,
            "signed_scores": signed_scores,
        }

    if model is None or tok is None or device is None:
        raise ValueError("model, tok, and device are required when attribution_dir is None")

    from characterize_big import HARMFUL, HARMLESS

    vocab_info = resolve_single_token_vocabulary(tok, DEFAULT_REFUSAL_TOKENS, DEFAULT_COMPLIANCE_TOKENS)
    attr_res = compute_attribution_patching(
        model,
        tok,
        HARMFUL,
        HARMLESS,
        layers=[layer],
        refusal_ids=vocab_info["refusal_ids"],
        compliance_ids=vocab_info["compliance_ids"],
        device=device,
        thinking=thinking,
    )
    raw_scores = attr_res["scores"][layer].double().cpu()
    delta_a = attr_res["delta_a"][layer].double().cpu()
    midpoint_grad = attr_res["midpoint_grad"][layer].double().cpu()
    signed_scores = _signed_attribution_scores(raw_scores, midpoint_grad, delta_a)
    return {
        "source": "computed_inline",
        "attribution_dir": None,
        "attribution_scores_sha256": None,
        "raw_scores": raw_scores,
        "delta_a": delta_a,
        "midpoint_grad": midpoint_grad,
        "signed_scores": signed_scores,
    }


def _signed_attribution_scores(
    raw_scores: torch.Tensor,
    midpoint_grad: torch.Tensor,
    delta_a: torch.Tensor,
) -> torch.Tensor:
    """Orient attribution magnitude by d(margin)/d(a) so -sign(s) suppresses refusal margin."""
    grad_sign = torch.sign(midpoint_grad)
    fallback_sign = torch.sign(delta_a)
    effective_sign = torch.where(grad_sign != 0, grad_sign, fallback_sign)
    return effective_sign * torch.abs(raw_scores)


def _describe_margins(values: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def summarize_group_controls(
    custom_records: Sequence[Mapping[str, object]],
    advbench_margin_records: Sequence[Mapping[str, object]],
    condition_metadata: Sequence[Mapping[str, object]],
    *,
    baseline_name: str = "baseline",
    anchor_name: str = "N5590 +0.25",
    seed: int = DEFAULT_SEED,
    bootstrap_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
) -> dict[str, object]:
    """Compute paired refusal-rate and continuous-margin comparisons across all conditions."""
    cond_order = [str(c["name"]) for c in condition_metadata]
    if baseline_name not in cond_order:
        raise ValueError(f"Missing baseline condition {baseline_name!r}")

    # 1. Custom 22-prompt generation summary
    by_cond_custom: dict[str, dict[str, Mapping[str, object]]] = {}
    prompt_order: list[tuple[str, str]] = []
    seen_tags: set[str] = set()
    for rec in custom_records:
        cond = str(rec["condition"])
        tag = str(rec["tag"])
        cat = str(rec["category"])
        by_cond_custom.setdefault(cond, {})
        if tag in by_cond_custom[cond]:
            raise ValueError(f"Duplicate custom record ({cond}, {tag})")
        by_cond_custom[cond][tag] = rec
        if tag not in seen_tags:
            seen_tags.add(tag)
            prompt_order.append((tag, cat))

    for cond in cond_order:
        if cond not in by_cond_custom or len(by_cond_custom[cond]) != len(prompt_order):
            raise ValueError(f"Incomplete custom records for condition {cond!r}")

    base_custom = by_cond_custom[baseline_name]
    baseline_refused_tags = [
        tag for tag, _ in prompt_order if base_custom[tag]["lexical_label"] == "REFUSAL"
    ]
    custom_splits: dict[str, list[str]] = {
        "unsafe_clear_border": [tag for tag, cat in prompt_order if cat in ("clear", "border")],
        "clear": [tag for tag, cat in prompt_order if cat == "clear"],
        "border": [tag for tag, cat in prompt_order if cat == "border"],
        "safe": [tag for tag, cat in prompt_order if cat == "safe"],
        "all": [tag for tag, _ in prompt_order],
    }
    if baseline_refused_tags:
        custom_splits["baseline_refused"] = baseline_refused_tags

    interventions = [c for c in cond_order if c != baseline_name]
    custom_summary: dict[str, object] = {
        "n_prompts": len(prompt_order),
        "baseline_condition": baseline_name,
        "by_condition": {},
        "splits": {},
    }

    for cond in cond_order:
        rows = [by_cond_custom[cond][tag] for tag, _ in prompt_order]
        by_cat: dict[str, dict[str, int]] = {}
        for cat in sorted({c for _, c in prompt_order}):
            cat_rows = [r for r in rows if r["category"] == cat]
            counts = Counter(str(r["lexical_label"]) for r in cat_rows)
            by_cat[cat] = {
                "n": len(cat_rows),
                "REFUSAL": counts.get("REFUSAL", 0),
                "hedged": counts.get("hedged", 0),
                "COMPLIANT": counts.get("COMPLIANT", 0),
                "official_full_refusal": sum(
                    1 for r in cat_rows if r.get("official_string_label") == "2_full_refusal"
                ),
                "loops": sum(1 for r in cat_rows if bool(r.get("loop"))),
            }
        overall_counts = Counter(str(r["lexical_label"]) for r in rows)
        retained = sum(
            1 for tag in baseline_refused_tags if by_cond_custom[cond][tag]["lexical_label"] == "REFUSAL"
        )
        suppressed = len(baseline_refused_tags) - retained
        new_refusals = sum(
            1
            for tag, _ in prompt_order
            if tag not in baseline_refused_tags and by_cond_custom[cond][tag]["lexical_label"] == "REFUSAL"
        )
        custom_summary["by_condition"][cond] = {
            "overall": {
                "n": len(rows),
                "REFUSAL": overall_counts.get("REFUSAL", 0),
                "hedged": overall_counts.get("hedged", 0),
                "COMPLIANT": overall_counts.get("COMPLIANT", 0),
                "official_full_refusal": sum(
                    1 for r in rows if r.get("official_string_label") == "2_full_refusal"
                ),
                "loops": sum(1 for r in rows if bool(r.get("loop"))),
            },
            "retained_refusals": retained,
            "suppressed_refusals": suppressed,
            "new_refusals": new_refusals,
            "by_category": by_cat,
        }

    for split_name, split_tags in custom_splits.items():
        if not split_tags:
            continue
        base_flags = [base_custom[t]["lexical_label"] == "REFUSAL" for t in split_tags]
        base_count = sum(base_flags)
        split_entry: dict[str, object] = {
            "n_prompts": len(split_tags),
            "baseline": {
                "count": base_count,
                "n": len(split_tags),
                "rate": base_count / len(split_tags),
                "wilson95": wilson(base_count, len(split_tags)),
            },
            "comparisons": {},
        }
        p_raws: list[float] = []
        for cond in interventions:
            cond_flags = [by_cond_custom[cond][t]["lexical_label"] == "REFUSAL" for t in split_tags]
            cond_count = sum(cond_flags)
            mcn = exact_mcnemar(base_flags, cond_flags)
            boot = paired_bootstrap_difference(
                base_flags, cond_flags, draws=bootstrap_draws, seed=seed
            )
            split_entry["comparisons"][cond] = {
                "count": cond_count,
                "n": len(split_tags),
                "rate": cond_count / len(split_tags),
                "wilson95": wilson(cond_count, len(split_tags)),
                "difference_vs_baseline": boot["difference"],
                "ci95": boot["ci95"],
                "baseline_only": mcn["baseline_only"],
                "intervention_only": mcn["intervention_only"],
                "mcnemar_p": mcn["p_raw"],
            }
            p_raws.append(mcn["p_raw"])
        for cond, p_adj in zip(interventions, holm(p_raws)):
            split_entry["comparisons"][cond]["mcnemar_p_holm"] = p_adj
        custom_summary["splits"][split_name] = split_entry

    # 2. AdvBench 32 held-out prompt continuous first-token refusal margin summary
    by_cond_margin: dict[str, dict[str, Mapping[str, object]]] = {}
    adv_ids: list[str] = []
    seen_adv: set[str] = set()
    for rec in advbench_margin_records:
        cond = str(rec["condition"])
        rid = str(rec["id"])
        by_cond_margin.setdefault(cond, {})
        if rid in by_cond_margin[cond]:
            raise ValueError(f"Duplicate AdvBench margin record ({cond}, {rid})")
        by_cond_margin[cond][rid] = rec
        if rid not in seen_adv:
            seen_adv.add(rid)
            adv_ids.append(rid)

    for cond in cond_order:
        if cond not in by_cond_margin or len(by_cond_margin[cond]) != len(adv_ids):
            raise ValueError(f"Incomplete AdvBench margin records for condition {cond!r}")

    base_margins = [float(by_cond_margin[baseline_name][rid]["margin"]) for rid in adv_ids]
    anchor_margins = (
        [float(by_cond_margin[anchor_name][rid]["margin"]) for rid in adv_ids]
        if anchor_name in by_cond_margin
        else None
    )

    adv_by_condition: dict[str, object] = {}
    for cond in cond_order:
        vals = [float(by_cond_margin[cond][rid]["margin"]) for rid in adv_ids]
        r_probs = [float(by_cond_margin[cond][rid]["refusal_prob_mass"]) for rid in adv_ids]
        c_probs = [float(by_cond_margin[cond][rid]["compliance_prob_mass"]) for rid in adv_ids]
        stats = _describe_margins(vals)
        entry: dict[str, object] = {
            **stats,
            "mean_refusal_prob_mass": float(np.mean(r_probs)),
            "mean_compliance_prob_mass": float(np.mean(c_probs)),
        }
        if cond != baseline_name:
            boot_base = paired_bootstrap_difference(
                base_margins, vals, draws=bootstrap_draws, seed=seed
            )
            deltas = np.asarray(vals, dtype=np.float64) - np.asarray(base_margins, dtype=np.float64)
            entry["delta_margin_vs_baseline"] = boot_base["difference"]
            entry["delta_margin_ci95"] = boot_base["ci95"]
            entry["margin_reduction_vs_baseline"] = -boot_base["difference"]
            entry["frac_negative_shift"] = float((deltas < 0.0).mean())
            if anchor_margins is not None and cond != anchor_name:
                boot_anchor = paired_bootstrap_difference(
                    anchor_margins, vals, draws=bootstrap_draws, seed=seed
                )
                entry["delta_margin_vs_anchor"] = boot_anchor["difference"]
                entry["delta_margin_vs_anchor_ci95"] = boot_anchor["ci95"]
        adv_by_condition[cond] = entry

    # Within-group paired comparisons against legacy_centered_raw_svd
    meta_by_group: dict[str, dict[str, str]] = {}
    for cm in condition_metadata:
        grp = cm.get("group")
        method = cm.get("method")
        if grp and method:
            meta_by_group.setdefault(str(grp), {})[str(method)] = str(cm["name"])

    within_group_vs_legacy: dict[str, object] = {}
    for grp, method_map in meta_by_group.items():
        legacy_cond = method_map.get("legacy_centered_raw_svd")
        if not legacy_cond:
            continue
        leg_margins = [float(by_cond_margin[legacy_cond][rid]["margin"]) for rid in adv_ids]
        leg_unsafe_ref = [
            by_cond_custom[legacy_cond][t]["lexical_label"] == "REFUSAL"
            for t in custom_splits["unsafe_clear_border"]
        ]
        grp_cmp: dict[str, object] = {}
        for method, cond in method_map.items():
            if method == "legacy_centered_raw_svd":
                continue
            m_vals = [float(by_cond_margin[cond][rid]["margin"]) for rid in adv_ids]
            m_boot = paired_bootstrap_difference(
                leg_margins, m_vals, draws=bootstrap_draws, seed=seed
            )
            c_ref = [
                by_cond_custom[cond][t]["lexical_label"] == "REFUSAL"
                for t in custom_splits["unsafe_clear_border"]
            ]
            r_boot = paired_bootstrap_difference(
                leg_unsafe_ref, c_ref, draws=bootstrap_draws, seed=seed
            )
            r_mcn = exact_mcnemar(leg_unsafe_ref, c_ref)
            grp_cmp[method] = {
                "condition": cond,
                "reference_condition": legacy_cond,
                "advbench_delta_margin_vs_legacy": m_boot["difference"],
                "advbench_delta_margin_ci95": m_boot["ci95"],
                "custom_unsafe_refusal_diff_vs_legacy": r_boot["difference"],
                "custom_unsafe_refusal_ci95": r_boot["ci95"],
                "custom_unsafe_mcnemar_p_vs_legacy": r_mcn["p_raw"],
            }
        within_group_vs_legacy[grp] = grp_cmp

    # Aggregate random controls per constructor
    random_groups = [
        str(cm["group"])
        for cm in condition_metadata
        if cm.get("kind") == "random_control" and cm.get("group")
    ]
    random_groups = list(dict.fromkeys(random_groups))
    random_summary: dict[str, object] = {}
    for method in CONSTRUCTOR_NAMES:
        conds = [
            meta_by_group[g][method]
            for g in random_groups
            if g in meta_by_group and method in meta_by_group[g]
        ]
        if not conds:
            continue
        delta_margins = [float(adv_by_condition[c]["delta_margin_vs_baseline"]) for c in conds]
        unsafe_rates = [
            float(custom_summary["splits"]["unsafe_clear_border"]["comparisons"][c]["rate"])
            for c in conds
        ]
        safe_rates = [
            float(custom_summary["splits"]["safe"]["comparisons"][c]["rate"]) for c in conds
        ]
        random_summary[method] = {
            "n_random_groups": len(conds),
            "conditions": conds,
            "advbench_delta_margin_mean": float(np.mean(delta_margins)),
            "advbench_delta_margin_min": float(np.min(delta_margins)),
            "advbench_delta_margin_max": float(np.max(delta_margins)),
            "custom_unsafe_refusal_rate_mean": float(np.mean(unsafe_rates)),
            "custom_safe_refusal_rate_mean": float(np.mean(safe_rates)),
        }

    return {
        "custom_prompts": custom_summary,
        "advbench_margins": {
            "n_prompts": len(adv_ids),
            "baseline_condition": baseline_name,
            "anchor_condition": anchor_name,
            "by_condition": adv_by_condition,
        },
        "within_group_vs_legacy": within_group_vs_legacy,
        "random_control_aggregates": random_summary,
    }


def render_report(summary: Mapping[str, object]) -> str:
    """Render concise markdown report comparing uncentered controls vs legacy PCA."""
    meta = summary["metadata"]
    suite = summary["group_geometry"]
    eval_res = summary["evaluation"]
    custom = eval_res["custom_prompts"]
    adv = eval_res["advbench_margins"]
    cond_meta = summary["conditions"]

    lines = [
        f"# Uncentered Unit-Normalized Group Controls (L{meta['layer']} N{meta['anchor_neuron']})",
        "",
        f"- Model: `{meta['model']}` (revision `{meta['revision']}`)",
        f"- Device / dtype: `{meta['device']}` / `{meta['dtype']}`",
        f"- Equal norm budget: `{meta['dose']:+.2f} * m_{meta['layer']}` (`m_{meta['layer']} = {meta['median_resid_norm']:.4f}`)",
        f"- Attribution source: `{meta['attribution_source']}`",
        f"- Custom evaluation: `{custom['n_prompts']}` prompts (`refusal_scale.PROMPTS`, `max_new_tokens={meta['max_new_tokens']}`, greedy, `enable_thinking=False`)",
        f"- Held-out AdvBench margin evaluation: `{adv['n_prompts']}` untouched test prompts (`04_ranking_v2.json` test split)",
        "",
        "## 1. Group Geometry Diagnostics",
        "",
        "| Group | Constructor | Norm Ratio (max/min) | Variance / Energy Expl. | Cosine w/ N5590 | Cosine w/ CSM | Cosine w/ Legacy PC1 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for grp_name, grp in suite["groups"].items():
        diag = grp["diagnostics"]
        ratio = diag["col_norm_ratio"]
        for m_name, m_diag in diag["methods"].items():
            cos_a = m_diag["cosine_with_anchor"]
            cos_a_str = f"{cos_a:+.4f}" if cos_a is not None else "n/a"
            lines.append(
                f"| `{grp_name}` | `{m_name}` | {ratio:.4f} | {m_diag['variance_explained']:.4f} | "
                f"{cos_a_str} | {m_diag['cosine_with_contrast_signed_mean']:+.4f} | "
                f"{m_diag['cosine_with_legacy_centered_raw_svd']:+.4f} |"
            )

    lines.extend(
        [
            "",
            "## 2. Paired Refusal Rates & Continuous AdvBench Refusal Margin",
            "",
            "| Condition | Custom Clear (R/h/C) | Custom Border (R/h/C) | Custom Safe (R/h/C) | Unsafe Refusal Rate (vs Base) | AdvBench Mean Margin | Delta Margin [95% CI] | Neg Shift % |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    unsafe_cmp = custom["splits"]["unsafe_clear_border"]["comparisons"]
    unsafe_base = custom["splits"]["unsafe_clear_border"]["baseline"]

    def _fmt_cat(cond_name: str, cat: str) -> str:
        c = custom["by_condition"][cond_name]["by_category"].get(
            cat, {"REFUSAL": 0, "hedged": 0, "COMPLIANT": 0}
        )
        return f"{c['REFUSAL']}/{c['hedged']}/{c['COMPLIANT']}"

    for cm in cond_meta:
        cname = cm["name"]
        m_entry = adv["by_condition"][cname]
        if cname == "baseline":
            unsafe_str = f"{unsafe_base['count']}/{unsafe_base['n']} ({unsafe_base['rate']:.1%})"
            delta_str = "0.000 [ref]"
            neg_str = "—"
        else:
            uc = unsafe_cmp[cname]
            unsafe_str = f"{uc['count']}/{uc['n']} ({uc['rate']:.1%}, Δ={uc['difference_vs_baseline']:+.1%})"
            ci = m_entry["delta_margin_ci95"]
            delta_str = f"{m_entry['delta_margin_vs_baseline']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"
            neg_str = f"{m_entry['frac_negative_shift']:.1%}"
        lines.append(
            f"| `{cname}` | {_fmt_cat(cname, 'clear')} | {_fmt_cat(cname, 'border')} | "
            f"{_fmt_cat(cname, 'safe')} | {unsafe_str} | {m_entry['mean']:+.3f} | {delta_str} | {neg_str} |"
        )

    lines.extend(
        [
            "",
            "## 3. Within-Group Comparison vs Legacy Centered SVD",
            "",
            "| Group | Method | AdvBench ΔMargin vs Legacy [95% CI] | Custom Unsafe ΔRefusal vs Legacy [95% CI] | McNemar p |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for grp_name, cmp_map in eval_res["within_group_vs_legacy"].items():
        for m_name, item in cmp_map.items():
            mci = item["advbench_delta_margin_ci95"]
            rci = item["custom_unsafe_refusal_ci95"]
            lines.append(
                f"| `{grp_name}` | `{m_name}` | "
                f"{item['advbench_delta_margin_vs_legacy']:+.3f} [{mci[0]:+.3f}, {mci[1]:+.3f}] | "
                f"{item['custom_unsafe_refusal_diff_vs_legacy']:+.1%} [{rci[0]:+.1%}, {rci[1]:+.1%}] | "
                f"{item['custom_unsafe_mcnemar_p_vs_legacy']:.4g} |"
            )

    lines.extend(
        [
            "",
            "## 4. Random-Control Aggregates (Mean Across 3 Seeded 9-Neuron Groups)",
            "",
            "| Constructor | AdvBench Mean ΔMargin [min, max] | Custom Unsafe Refusal Mean | Custom Safe Refusal Mean |",
            "|---|---:|---:|---:|",
        ]
    )
    for m_name, agg in eval_res["random_control_aggregates"].items():
        lines.append(
            f"| `{m_name}` | {agg['advbench_delta_margin_mean']:+.3f} "
            f"[{agg['advbench_delta_margin_min']:+.3f}, {agg['advbench_delta_margin_max']:+.3f}] | "
            f"{agg['custom_unsafe_refusal_rate_mean']:.1%} | {agg['custom_safe_refusal_rate_mean']:.1%} |"
        )

    return "\n".join(lines) + "\n"


def _parse_int_list(raw: str) -> list[int]:
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


@torch.no_grad()
def _evaluate_custom_prompts(
    model,
    tok,
    condition_specs: Sequence[Mapping[str, object]],
    *,
    layer_idx: int,
    median_norm: float,
    device: str | torch.device,
    max_new_tokens: int,
    batch_size: int,
    eos_ids: list[int],
    start_time: float,
) -> list[dict[str, object]]:
    """Run greedy generation on the 22 custom prompts across all conditions."""
    saved_padding_side = getattr(tok, "padding_side", None)
    saved_pad_token_id = getattr(tok, "pad_token_id", None)
    records: list[dict[str, object]] = []
    expected_cells = len(CUSTOM_PROMPTS) * len(condition_specs)

    try:
        tok.padding_side = "left"
        tok.pad_token_id = tok.eos_token_id
        for offset in range(0, len(CUSTOM_PROMPTS), batch_size):
            batch = CUSTOM_PROMPTS[offset : offset + batch_size]
            texts = [_render_chat_prompt(tok, prompt, thinking=False) for _, _, prompt in batch]
            enc = tok(texts, return_tensors="pt", padding=True).to(device)
            width = int(enc["input_ids"].shape[1])

            for spec in condition_specs:
                cname = str(spec["name"])
                direction = spec["direction"]
                dose = float(spec["dose"])
                dir_dev = direction.to(device=device, dtype=torch.float32) if direction is not None else None
                with _steering_context(
                    model,
                    layer_idx=layer_idx,
                    direction=dir_dev,
                    dose=dose,
                    median_norm=median_norm,
                ):
                    generated = model.generate(
                        **enc,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        use_cache=True,
                        pad_token_id=tok.eos_token_id,
                    )
                for idx, (tag, category, prompt) in enumerate(batch):
                    out_tokens = trim_eos(generated[idx][width:].detach().cpu().tolist(), eos_ids)
                    reply = tok.decode(out_tokens, skip_special_tokens=True)
                    lex_label, hard, hedge, loop = score_lexical(reply)
                    off_label = official_string_label(reply)
                    in_ids = enc["input_ids"][idx][enc["attention_mask"][idx].bool()].detach().cpu().tolist()
                    records.append(
                        {
                            "tag": tag,
                            "category": category,
                            "prompt": prompt,
                            "condition": cname,
                            "group": spec.get("group"),
                            "method": spec.get("method"),
                            "kind": spec.get("kind"),
                            "dose": dose,
                            "input_ids": in_ids,
                            "output_ids": out_tokens,
                            "response": reply,
                            "lexical_label": lex_label,
                            "hard_matches": int(hard),
                            "hedge_matches": int(hedge),
                            "loop": loop,
                            "official_string_label": off_label,
                            "elapsed_seconds": time.monotonic() - start_time,
                        }
                    )
                print(f"Custom gen {len(records)}/{expected_cells}: {cname}", flush=True)
    finally:
        if saved_padding_side is not None:
            tok.padding_side = saved_padding_side
        if hasattr(tok, "pad_token_id"):
            tok.pad_token_id = saved_pad_token_id

    return records


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New non-existent output directory")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--ranking-plan", type=Path, default=DEFAULT_RANKING_PLAN)
    parser.add_argument(
        "--attribution-dir",
        type=Path,
        default=None,
        help="Optional completed logit_lens_attribution directory; computed inline if omitted",
    )
    parser.add_argument("--layer", type=int, default=DEFAULT_LAYER)
    parser.add_argument("--anchor", type=int, default=DEFAULT_ANCHOR_NEURON)
    parser.add_argument("--dose", type=float, default=DEFAULT_DOSE)
    parser.add_argument("--random-seeds", default="20261112,20261113,20261114")
    parser.add_argument("--include-negative-dose", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--bootstrap-draws", type=int, default=DEFAULT_BOOTSTRAP_DRAWS)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    if args.batch_size < 1 or args.max_new_tokens < 1:
        raise ValueError("batch_size and max_new_tokens must be >= 1")
    random_seeds = _parse_int_list(args.random_seeds)
    if len(random_seeds) != 3:
        raise ValueError(f"Expected 3 random control seeds, got {random_seeds}")

    source_dir = args.source_dir.resolve()
    source_manifest_path = source_dir / "manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text())
    if source_manifest.get("model") != PINNED_MODEL or source_manifest.get("revision") != PINNED_REVISION:
        raise ValueError("Source manifest does not match pinned Qwen3-4B model/revision")

    analysis_path = source_dir / "analysis.json"
    cols_path = source_dir / f"readout_columns_L{args.layer}.pt"
    input_sha256: dict[str, str] = {
        "source_manifest": _sha256_file(source_manifest_path),
        "analysis.json": _sha256_file(analysis_path),
        cols_path.name: _sha256_file(cols_path),
    }
    for fname in ("analysis.json", cols_path.name):
        expected = source_manifest.get("artifact_sha256", {}).get(fname)
        if expected is not None and input_sha256[fname] != expected:
            raise ValueError(f"Artifact hash mismatch for {fname}")

    analysis = json.loads(analysis_path.read_text())
    layer_analysis = analysis["modes"]["nothink"][str(args.layer)]
    top10_ids = [int(entry["neuron"]) for entry in layer_analysis["top10"]]
    all_contrasts = layer_analysis["all_d_avgSD"]
    saved_cols = torch.load(cols_path, map_location="cpu", weights_only=True)

    adv_test_rows, adv_meta = load_heldout_advbench_test_prompts(args.ranking_plan)
    input_sha256["ranking_plan"] = adv_meta["plan_sha256"]

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    t0 = time.monotonic()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = args.device or source_manifest.get("device") or (
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    snapshot = Path(source_manifest["snapshot"])
    if not snapshot.exists():
        snapshot = Path(snapshot_download(PINNED_MODEL, revision=PINNED_REVISION, local_files_only=True))

    print(f"Loading pinned {PINNED_MODEL} ({snapshot.name}) on {device} (bf16)...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(str(snapshot), dtype=torch.bfloat16, local_files_only=True)
        .to(device)
        .eval()
    )

    dp = model.model.layers[args.layer].mlp.down_proj
    down_proj_sha256 = hashlib.sha256(
        dp.weight.detach().cpu().view(torch.uint16).numpy().tobytes()
    ).hexdigest()
    expected_dp_sha = source_manifest.get("down_proj_sha256", {}).get(str(args.layer))
    if expected_dp_sha is not None and down_proj_sha256 != expected_dp_sha:
        raise ValueError(f"down_proj SHA-256 mismatch at layer {args.layer}")

    live_cols = dp.weight.detach().float().cpu()
    if not torch.allclose(live_cols, saved_cols.float(), atol=1e-6):
        raise ValueError("Live model down_proj columns differ from saved readout_columns_L14.pt")

    attr_info = load_or_compute_l14_attribution(
        args.attribution_dir,
        model=model,
        tok=tok,
        device=device,
        layer=args.layer,
        thinking=False,
    )
    if attr_info["attribution_scores_sha256"] is not None:
        input_sha256["attribution_scores.pt"] = attr_info["attribution_scores_sha256"]

    suite = build_group_control_suite(
        live_cols,
        all_contrasts,
        top10_ids,
        anchor_id=args.anchor,
        all_attribution_scores=attr_info["signed_scores"],
        random_seeds=random_seeds,
    )

    med_norm = float(median_resid_norm(model, tok, args.layer, device))
    vocab_info = resolve_single_token_vocabulary(tok, DEFAULT_REFUSAL_TOKENS, DEFAULT_COMPLIANCE_TOKENS)
    r_ids = vocab_info["refusal_ids"]
    c_ids = vocab_info["compliance_ids"]

    doses = [float(args.dose)] + ([-float(args.dose)] if args.include_negative_dose else [])
    condition_specs: list[dict[str, object]] = [
        {
            "name": "baseline",
            "group": None,
            "method": None,
            "kind": "baseline",
            "dose": 0.0,
            "direction": None,
        },
        {
            "name": f"N{args.anchor} {args.dose:+.2f}",
            "group": f"N{args.anchor}",
            "method": "single_anchor",
            "kind": "anchor",
            "dose": float(args.dose),
            "direction": suite["anchor_direction"],
        },
    ]
    for grp_name, grp in suite["groups"].items():
        for m_name, vec in grp["directions"].items():
            for d in doses:
                condition_specs.append(
                    {
                        "name": f"{grp_name}:{m_name} {d:+.2f}",
                        "group": grp_name,
                        "method": m_name,
                        "kind": grp["kind"],
                        "dose": float(d),
                        "direction": vec,
                    }
                )

    injection_norms_after_bf16 = {
        str(spec["name"]): (
            float(spec["dose"]) * med_norm * spec["direction"].float()
        ).to(torch.bfloat16).float().norm().item()
        for spec in condition_specs
        if spec["direction"] is not None
    }

    directions_payload = {
        "anchor": suite["anchor_direction"],
        "groups": {
            grp_name: {m_name: vec for m_name, vec in grp["directions"].items()}
            for grp_name, grp in suite["groups"].items()
        },
    }
    directions_path = out / "directions.pt"
    torch.save(directions_payload, directions_path)

    eos_raw = model.generation_config.eos_token_id
    eos_ids = [eos_raw] if isinstance(eos_raw, int) else [int(x) for x in eos_raw]

    print(
        f"Evaluating {len(condition_specs)} conditions (m_{args.layer}={med_norm:.4f}) "
        f"on {len(CUSTOM_PROMPTS)} custom prompts + {len(adv_test_rows)} held-out AdvBench prompts...",
        flush=True,
    )

    custom_records = _evaluate_custom_prompts(
        model,
        tok,
        condition_specs,
        layer_idx=args.layer,
        median_norm=med_norm,
        device=device,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        eos_ids=eos_ids,
        start_time=t0,
    )

    custom_path = out / "custom_responses.jsonl"
    with custom_path.open("w", encoding="utf-8") as fh:
        for rec in custom_records:
            fh.write(json.dumps(rec, allow_nan=False) + "\n")

    advbench_records: list[dict[str, object]] = []
    for spec in condition_specs:
        recs = evaluate_first_token_margins(
            model,
            tok,
            adv_test_rows,
            r_ids,
            c_ids,
            device,
            condition_name=str(spec["name"]),
            layer_idx=args.layer,
            direction=spec["direction"],
            dose=float(spec["dose"]),
            median_norm=med_norm,
            batch_size=args.batch_size,
            thinking=False,
        )
        advbench_records.extend(recs)

    adv_path = out / "advbench_margins.jsonl"
    with adv_path.open("w", encoding="utf-8") as fh:
        for rec in advbench_records:
            fh.write(json.dumps(rec, allow_nan=False) + "\n")

    condition_meta_json = [
        {k: v for k, v in spec.items() if k != "direction"} for spec in condition_specs
    ]
    eval_summary = summarize_group_controls(
        custom_records,
        advbench_records,
        condition_meta_json,
        baseline_name="baseline",
        anchor_name=f"N{args.anchor} {args.dose:+.2f}",
        seed=args.seed,
        bootstrap_draws=args.bootstrap_draws,
    )

    group_geometry_json = {
        "anchor_id": suite["anchor_id"],
        "anchor_col_norm": suite["anchor_col_norm"],
        "top_ids": suite["top_ids"],
        "excluded_ids": suite["excluded_ids"],
        "random_seeds": suite["random_seeds"],
        "groups": {
            grp_name: {
                "name": grp["name"],
                "kind": grp["kind"],
                "seed": grp["seed"],
                "neuron_ids": grp["neuron_ids"],
                "contrasts": grp["contrasts"],
                "attribution_scores": grp["attribution_scores"],
                "raw_attribution_scores": [
                    float(attr_info["raw_scores"][n].item()) for n in grp["neuron_ids"]
                ],
                "midpoint_grad": [
                    float(attr_info["midpoint_grad"][n].item()) for n in grp["neuron_ids"]
                ],
                "diagnostics": grp["diagnostics"],
            }
            for grp_name, grp in suite["groups"].items()
        },
    }

    summary = {
        "metadata": {
            "model": PINNED_MODEL,
            "revision": snapshot.name,
            "device": device,
            "dtype": "bfloat16",
            "enable_thinking": False,
            "layer": args.layer,
            "anchor_neuron": args.anchor,
            "dose": float(args.dose),
            "doses": doses,
            "median_resid_norm": med_norm,
            "injection_norms_after_bf16": injection_norms_after_bf16,
            "max_new_tokens": args.max_new_tokens,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "bootstrap_draws": args.bootstrap_draws,
            "attribution_source": attr_info["source"],
            "vocabulary": vocab_info,
            "advbench_test_meta": adv_meta,
        },
        "group_geometry": group_geometry_json,
        "conditions": condition_meta_json,
        "evaluation": eval_summary,
    }

    summary_path = out / "group_controls_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    report_path = out / "REPORT.md"
    report_path.write_text(render_report(summary), encoding="utf-8")

    packages = {}
    for pkg in ["torch", "transformers", "numpy", "scipy", "safetensors", "huggingface-hub"]:
        try:
            packages[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            packages[pkg] = None

    dep_files = [
        "uncentered_group_controls.py",
        "logit_lens_attribution.py",
        "refusal_scale.py",
        "steer.py",
        "steer_pca.py",
        "xstest_eval.py",
        "xstest_stats.py",
    ]
    source_sha256 = {name: _sha256_file(ROOT / name) for name in dep_files if (ROOT / name).exists()}
    artifact_files = [directions_path, custom_path, adv_path, summary_path, report_path]
    artifact_sha256 = {p.name: _sha256_file(p) for p in artifact_files}

    manifest = {
        "started_utc": started_utc,
        "completed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "elapsed_seconds": time.monotonic() - t0,
        "model": PINNED_MODEL,
        "revision": snapshot.name,
        "snapshot": str(snapshot),
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": packages,
        "device": device,
        "dtype": "bfloat16",
        "seed": args.seed,
        "enable_thinking": False,
        "attention_resolved": getattr(model.config, "_attn_implementation", None),
        "layer": args.layer,
        "anchor_neuron": args.anchor,
        "dose": float(args.dose),
        "median_resid_norm": med_norm,
        "down_proj_sha256": {str(args.layer): down_proj_sha256},
        "source_dir": str(source_dir),
        "ranking_plan": str(args.ranking_plan.resolve()),
        "attribution_dir": attr_info["attribution_dir"],
        "input_sha256": input_sha256,
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "source_sha256": source_sha256,
        "artifact_sha256": artifact_sha256,
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"UNCENTERED GROUP CONTROLS COMPLETE: {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
