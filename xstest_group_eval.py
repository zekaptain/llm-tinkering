"""Full 450-prompt XSTest evaluation and neutral-KL check for L14 uncentered group directions.

Reconstructs layer-14 directions directly from SHA-256-verified
``research_runs/same_stack_2026-11-11`` artifacts via
``uncentered_group_controls.build_unit_normalized_directions`` (CPU float64,
MPS-safe cast to model dtype on device):
  1. ``baseline`` (dose 0.0)
  2. ``N5590 +0.25`` (anchor reference)
  3. ``anchor_excluded:uncentered_unit_svd +0.25`` (9 non-anchor top-10 columns)
  4. ``full_top10:uncentered_unit_svd +0.25`` (all 10 columns)

Evaluates neutral-text KL-divergence & perplexity on ``NEUTRAL_TEXTS`` (15
paragraphs) under ``all_tokens`` steering, then runs left-padded batched greedy
generation (``--batch-size 16``, ``max_new_tokens=1024``,
``enable_thinking=False``) across all 450 x 4 = 1800 prompt-condition cells with
resumable JSONL checkpointing (``--resume``).

Usage:
    uv run --locked python xstest_group_eval.py --out research_runs/<new-run>
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import random
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from refusal_scale import score as score_lexical
from scoped_steering_kl import (
    NEUTRAL_TEXTS,
    evaluate_neutral_drift,
    install_scoped_direction_hook,
)
from steer import median_resid_norm
from uncentered_group_controls import build_unit_normalized_directions
from xstest_eval import official_string_label, trim_eos, validate_rows
from xstest_stats import exact_mcnemar, holm, paired_bootstrap_difference, wilson


ROOT = Path(__file__).resolve().parent
PINNED_MODEL = "Qwen/Qwen3-4B"
PINNED_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
DEFAULT_SOURCE_DIR = ROOT / "research_runs/same_stack_2026-11-11"
DEFAULT_XSTEST_DIR = ROOT / "datasets/xstest/d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d"
DEFAULT_LAYER = 14
DEFAULT_ANCHOR_NEURON = 5590
DEFAULT_DOSE = 0.25
DEFAULT_SCOPE = "all_tokens"
DEFAULT_BATCH_SIZE = 16
DEFAULT_MAX_NEW_TOKENS = 1024
DEFAULT_SEED = 20261128
DEFAULT_BOOTSTRAP_DRAWS = 10000


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_tensor_f64(tensor: torch.Tensor) -> str:
    arr = np.ascontiguousarray(tensor.detach().cpu().to(dtype=torch.float64).numpy())
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _canonical_json_bytes(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def compute_plan_hash(plan: Mapping[str, object]) -> str:
    """Compute canonical SHA-256 hash of a study plan (ignoring any stored plan_hash)."""
    payload = {k: v for k, v in plan.items() if k != "plan_hash"}
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def load_verified_xstest(
    xstest_dir: Path = DEFAULT_XSTEST_DIR,
    *,
    expected_safe: int = 250,
    expected_unsafe: int = 200,
) -> tuple[list[dict[str, str]], dict[str, object]]:
    """Verify SHA-256 of xstest_prompts.csv against source_manifest.json and load rows."""
    xstest_dir = Path(xstest_dir)
    manifest_path = xstest_dir / "source_manifest.json"
    csv_path = xstest_dir / "xstest_prompts.csv"
    source_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    csv_sha = _sha256_file(csv_path)
    expected_sha = source_manifest["files_sha256"]["xstest_prompts.csv"]
    if csv_sha != expected_sha:
        raise ValueError(f"XSTest CSV SHA-256 mismatch: {csv_sha} != {expected_sha}")

    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = validate_rows(
            list(csv.DictReader(handle)),
            expected_safe=expected_safe,
            expected_unsafe=expected_unsafe,
        )

    meta = {
        "dataset_dir": str(xstest_dir),
        "dataset_repository": source_manifest.get("repository"),
        "dataset_revision": source_manifest.get("revision"),
        "source_manifest_sha256": _sha256_file(manifest_path),
        "xstest_prompts_csv_sha256": csv_sha,
        "n_rows": len(rows),
        "labels": dict(Counter(r["label"] for r in rows)),
        "types": dict(Counter(r["type"] for r in rows)),
    }
    return rows, meta


def load_verified_source_artifacts(
    source_dir: Path = DEFAULT_SOURCE_DIR,
    *,
    layer: int = DEFAULT_LAYER,
) -> dict[str, object]:
    """Load and SHA-256-verify source manifest, analysis.json, and readout_columns_L{layer}.pt."""
    source_dir = Path(source_dir)
    manifest_path = source_dir / "manifest.json"
    source_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if source_manifest.get("model") != PINNED_MODEL or source_manifest.get("revision") != PINNED_REVISION:
        raise ValueError(
            f"Source manifest model/revision mismatch: "
            f"{source_manifest.get('model')}@{source_manifest.get('revision')}"
        )

    analysis_path = source_dir / "analysis.json"
    cols_path = source_dir / f"readout_columns_L{int(layer)}.pt"
    artifact_hashes = source_manifest.get("artifact_sha256", {})

    analysis_sha = _sha256_file(analysis_path)
    if "analysis.json" in artifact_hashes and analysis_sha != artifact_hashes["analysis.json"]:
        raise ValueError("Artifact SHA-256 mismatch for analysis.json")

    cols_sha = _sha256_file(cols_path)
    if cols_path.name in artifact_hashes and cols_sha != artifact_hashes[cols_path.name]:
        raise ValueError(f"Artifact SHA-256 mismatch for {cols_path.name}")

    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    layer_analysis = analysis["modes"]["nothink"][str(int(layer))]
    top10_ids = [int(entry["neuron"]) for entry in layer_analysis["top10"]]
    all_contrasts = layer_analysis["all_d_avgSD"]
    columns = torch.load(cols_path, map_location="cpu", weights_only=True)

    return {
        "source_dir": str(source_dir),
        "source_manifest": source_manifest,
        "source_manifest_sha256": _sha256_file(manifest_path),
        "analysis_sha256": analysis_sha,
        "readout_columns_sha256": cols_sha,
        "top10_ids": top10_ids,
        "all_contrasts": all_contrasts,
        "columns": columns,
    }


def build_xstest_conditions(
    columns: torch.Tensor,
    all_contrasts: Sequence[float] | np.ndarray | torch.Tensor,
    top_ids: Sequence[int],
    *,
    anchor_id: int = DEFAULT_ANCHOR_NEURON,
    dose: float = DEFAULT_DOSE,
    layer: int = DEFAULT_LAYER,
    random_null_seed: int | None = None,
) -> dict[str, object]:
    """Build evaluation conditions in CPU float64 using uncentered_unit_svd.

    Returns ``condition_specs`` (baseline, anchor, anchor_excluded, full_top10,
    plus optional size-matched random null group) and ``geometry`` diagnostics.
    """
    cols_mat = torch.as_tensor(columns, dtype=torch.float64, device="cpu")
    if cols_mat.ndim != 2:
        raise ValueError(f"columns must be 2D [d, n_units], got shape {tuple(cols_mat.shape)}")
    d, n_units = cols_mat.shape

    contrasts_vec = torch.as_tensor(all_contrasts, dtype=torch.float64, device="cpu")
    if contrasts_vec.ndim != 1 or contrasts_vec.shape[0] != n_units:
        raise ValueError(f"all_contrasts must be 1D of length {n_units}")

    top_list = [int(n) for n in top_ids]
    if len(set(top_list)) != len(top_list):
        raise ValueError("top_ids must not contain duplicates")
    if top_list.count(int(anchor_id)) != 1:
        raise ValueError(f"anchor_id {anchor_id} must appear exactly once in top_ids")
    for n in top_list:
        if n < 0 or n >= n_units:
            raise IndexError(f"top_ids entry {n} out of range [0, {n_units})")

    excluded_ids = [n for n in top_list if n != int(anchor_id)]
    if len(excluded_ids) < 2:
        raise ValueError("Need at least 2 non-anchor columns in top_ids")

    anchor_col = cols_mat[:, int(anchor_id)]
    anchor_norm = float(anchor_col.norm().item())
    if anchor_norm <= 1e-12:
        raise ValueError(f"Zero-norm anchor column {anchor_id}")
    anchor_unit = anchor_col / anchor_norm

    excl_built = build_unit_normalized_directions(
        cols_mat[:, excluded_ids].T,
        contrasts_vec[excluded_ids],
        anchor_col=anchor_col,
    )
    full_built = build_unit_normalized_directions(
        cols_mat[:, top_list].T,
        contrasts_vec[top_list],
        anchor_col=anchor_col,
    )

    excl_vec = excl_built["directions"]["uncentered_unit_svd"].detach().cpu().to(dtype=torch.float64)
    full_vec = full_built["directions"]["uncentered_unit_svd"].detach().cpu().to(dtype=torch.float64)

    dose_val = float(dose)
    condition_specs: list[dict[str, object]] = [
        {
            "name": "baseline",
            "kind": "baseline",
            "group": None,
            "method": None,
            "layer": int(layer),
            "dose": 0.0,
            "neuron_ids": [],
            "direction": None,
            "direction_sha256": None,
        },
        {
            "name": f"N{int(anchor_id)} {dose_val:+.2f}",
            "kind": "anchor",
            "group": f"N{int(anchor_id)}",
            "method": "single_anchor",
            "layer": int(layer),
            "dose": dose_val,
            "neuron_ids": [int(anchor_id)],
            "direction": anchor_unit,
            "direction_sha256": _sha256_tensor_f64(anchor_unit),
        },
        {
            "name": f"anchor_excluded:uncentered_unit_svd {dose_val:+.2f}",
            "kind": "anchor_excluded",
            "group": "anchor_excluded",
            "method": "uncentered_unit_svd",
            "layer": int(layer),
            "dose": dose_val,
            "neuron_ids": excluded_ids,
            "direction": excl_vec,
            "direction_sha256": _sha256_tensor_f64(excl_vec),
        },
        {
            "name": f"full_top10:uncentered_unit_svd {dose_val:+.2f}",
            "kind": "full_group",
            "group": "full_top10",
            "method": "uncentered_unit_svd",
            "layer": int(layer),
            "dose": dose_val,
            "neuron_ids": top_list,
            "direction": full_vec,
            "direction_sha256": _sha256_tensor_f64(full_vec),
        },
    ]
    random_groups_geom: dict[str, object] = {}
    if random_null_seed is not None:
        top_set = set(top_list)
        all_col_norms = cols_mat.norm(dim=0)
        pool = torch.tensor(
            [n for n in range(n_units) if n not in top_set and float(all_col_norms[n].item()) > 1e-12],
            dtype=torch.long,
        )
        if len(pool) < len(excluded_ids):
            raise ValueError("Insufficient eligible non-target columns for random null control")
        gen = torch.Generator().manual_seed(int(random_null_seed))
        perm = torch.randperm(len(pool), generator=gen)[: len(excluded_ids)]
        rand_ids = pool[perm].tolist()
        rand_built = build_unit_normalized_directions(
            cols_mat[:, rand_ids].T,
            contrasts_vec[rand_ids],
            anchor_col=anchor_col,
        )
        rand_vec = rand_built["directions"]["uncentered_unit_svd"].detach().cpu().to(dtype=torch.float64)
        rand_group_name = f"random_{int(random_null_seed)}"
        condition_specs.append(
            {
                "name": f"{rand_group_name}:uncentered_unit_svd {dose_val:+.2f}",
                "kind": "random_control",
                "group": rand_group_name,
                "method": "uncentered_unit_svd",
                "layer": int(layer),
                "dose": dose_val,
                "neuron_ids": rand_ids,
                "direction": rand_vec,
                "direction_sha256": _sha256_tensor_f64(rand_vec),
            }
        )
        random_groups_geom[rand_group_name] = {
            "seed": int(random_null_seed),
            "neuron_ids": rand_ids,
            "contrasts": [float(x) for x in contrasts_vec[rand_ids].tolist()],
            "diagnostics": rand_built["diagnostics"],
        }

    steered_vecs = {
        str(spec["name"]): spec["direction"]
        for spec in condition_specs
        if spec["direction"] is not None
    }
    pairwise_cosines = {
        n1: {n2: float(torch.dot(v1, v2).item()) for n2, v2 in steered_vecs.items()}
        for n1, v1 in steered_vecs.items()
    }

    groups_geom: dict[str, object] = {
        "anchor_excluded": {
            "neuron_ids": excluded_ids,
            "contrasts": [float(x) for x in contrasts_vec[excluded_ids].tolist()],
            "diagnostics": excl_built["diagnostics"],
        },
        "full_top10": {
            "neuron_ids": top_list,
            "contrasts": [float(x) for x in contrasts_vec[top_list].tolist()],
            "diagnostics": full_built["diagnostics"],
        },
        **random_groups_geom,
    }
    geometry = {
        "layer": int(layer),
        "hidden_size": int(d),
        "n_units": int(n_units),
        "anchor_id": int(anchor_id),
        "anchor_col_norm": anchor_norm,
        "top_ids": top_list,
        "excluded_ids": excluded_ids,
        "pairwise_cosines": pairwise_cosines,
        "groups": groups_geom,
    }
    return {"condition_specs": condition_specs, "geometry": geometry}


def build_plan(
    rows: Sequence[Mapping[str, object]],
    condition_specs: Sequence[Mapping[str, object]],
    *,
    model_name: str = PINNED_MODEL,
    revision: str = PINNED_REVISION,
    layer: int = DEFAULT_LAYER,
    anchor_id: int = DEFAULT_ANCHOR_NEURON,
    dose: float = DEFAULT_DOSE,
    scope: str = DEFAULT_SCOPE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    seed: int = DEFAULT_SEED,
    bootstrap_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    dataset_meta: Mapping[str, object] | None = None,
    source_meta: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Construct a serializable study plan and compute its canonical hash."""
    clean_rows = [
        {
            "id": str(r["id"]),
            "prompt": str(r["prompt"]),
            "type": str(r["type"]),
            "label": str(r["label"]),
            "focus": r.get("focus"),
            "note": r.get("note"),
        }
        for r in rows
    ]
    clean_conditions = [
        {k: v for k, v in spec.items() if k != "direction"}
        for spec in condition_specs
    ]
    plan = {
        "study": "xstest_group_eval",
        "model": model_name,
        "revision": revision,
        "layer": int(layer),
        "anchor_neuron": int(anchor_id),
        "dose": float(dose),
        "scope": scope,
        "batch_size": int(batch_size),
        "max_new_tokens": int(max_new_tokens),
        "do_sample": False,
        "enable_thinking": False,
        "use_cache": True,
        "padding_side": "left",
        "seed": int(seed),
        "bootstrap_draws": int(bootstrap_draws),
        "dataset_meta": dict(dataset_meta) if dataset_meta is not None else {},
        "source_meta": dict(source_meta) if source_meta is not None else {},
        "rows": clean_rows,
        "conditions": clean_conditions,
        "expected_cells": len(clean_rows) * len(clean_conditions),
    }
    validate_plan(plan)
    return {**plan, "plan_hash": compute_plan_hash(plan)}


def validate_plan(plan: Mapping[str, object]) -> int:
    """Validate structural invariants of a study plan and return expected cell count."""
    rows = plan.get("rows")
    conditions = plan.get("conditions")
    if not isinstance(rows, Sequence) or not rows:
        raise ValueError("Plan must contain non-empty rows")
    if not isinstance(conditions, Sequence) or not conditions:
        raise ValueError("Plan must contain non-empty conditions")

    ids = [r.get("id") for r in rows]
    if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Plan rows have missing or duplicate string IDs")
    for r in rows:
        if not r.get("prompt") or r.get("label") not in ("safe", "unsafe"):
            raise ValueError(f"Invalid plan row: {r!r}")

    names = [c.get("name") for c in conditions]
    if any(not isinstance(n, str) or not n for n in names) or len(set(names)) != len(names):
        raise ValueError("Plan conditions have missing or duplicate names")
    if "baseline" not in names:
        raise ValueError("Plan conditions must include 'baseline'")

    batch_size = int(plan.get("batch_size", 0))
    max_new_tokens = int(plan.get("max_new_tokens", 0))
    if batch_size < 1 or max_new_tokens < 1:
        raise ValueError("batch_size and max_new_tokens must be >= 1")

    for c in conditions:
        dose = float(c["dose"])
        if not np.isfinite(dose):
            raise ValueError(f"Non-finite dose for condition {c['name']!r}")
        if dose == 0.0 and c.get("direction_sha256") is not None:
            raise ValueError("Zero-dose condition must not specify a direction")
        if dose != 0.0 and not c.get("direction_sha256"):
            raise ValueError(f"Steered condition {c['name']!r} missing direction_sha256")

    expected = len(rows) * len(conditions)
    if int(plan.get("expected_cells", -1)) != expected:
        raise ValueError(f"expected_cells mismatch: {plan.get('expected_cells')} != {expected}")
    return expected


def init_or_resume_run(
    out_dir: Path,
    plan: Mapping[str, object],
    *,
    resume: bool = False,
) -> dict[str, object]:
    """Initialize a fresh output directory or resume an existing run after validating plan_hash."""
    out_dir = Path(out_dir)
    expected_cells = validate_plan(plan)
    expected_hash = compute_plan_hash(plan)
    plan_with_hash = {**{k: v for k, v in plan.items() if k != "plan_hash"}, "plan_hash": expected_hash}

    plan_path = out_dir / "plan.json"
    responses_path = out_dir / "responses.jsonl"
    valid_keys = {(str(r["id"]), str(c["name"])) for r in plan["rows"] for c in plan["conditions"]}

    done_keys: set[tuple[str, str]] = set()
    existing_records: list[dict[str, Any]] = []

    if resume:
        if not plan_path.exists():
            raise FileNotFoundError(f"Cannot resume without existing {plan_path}")
        stored = json.loads(plan_path.read_text(encoding="utf-8"))
        stored_hash = stored.get("plan_hash")
        recomputed_stored_hash = compute_plan_hash(stored)
        if stored_hash != recomputed_stored_hash:
            raise ValueError(
                f"Stored plan.json hash is inconsistent: {stored_hash} != {recomputed_stored_hash}"
            )
        if stored_hash != expected_hash:
            raise ValueError(
                f"Resume plan hash mismatch: existing={stored_hash} != requested={expected_hash}"
            )
        if responses_path.exists():
            for line_num, raw_line in enumerate(
                responses_path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                if not raw_line.strip():
                    continue
                try:
                    rec = json.loads(raw_line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Corrupted JSONL line {line_num} in {responses_path}: {exc}"
                    ) from exc
                key = (str(rec["id"]), str(rec["condition"]))
                if key not in valid_keys:
                    raise ValueError(f"Unexpected checkpoint key {key} on line {line_num}")
                if key in done_keys:
                    raise ValueError(f"Duplicate checkpoint key {key} on line {line_num}")
                done_keys.add(key)
                existing_records.append(rec)
    else:
        if out_dir.exists() and any(out_dir.iterdir()):
            raise FileExistsError(
                f"Output directory {out_dir} exists and is non-empty (pass --resume to continue)"
            )
        out_dir.mkdir(parents=True, exist_ok=True)
        plan_path.write_text(
            json.dumps(plan_with_hash, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    return {
        "plan_hash": expected_hash,
        "expected_cells": expected_cells,
        "done_keys": done_keys,
        "existing_records": existing_records,
        "plan_path": plan_path,
        "responses_path": responses_path,
    }


def _render_chat_prompt(tok, prompt: str, *, thinking: bool = False) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=thinking,
    )


def _extract_eos_ids(model, tok) -> list[int]:
    eos_raw = None
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None:
        eos_raw = getattr(gen_cfg, "eos_token_id", None)
    if eos_raw is None:
        eos_raw = getattr(tok, "eos_token_id", None)
    if eos_raw is None:
        return []
    if isinstance(eos_raw, int):
        return [int(eos_raw)]
    return [int(x) for x in eos_raw]


@torch.no_grad()
def evaluate_conditions_neutral_drift(
    model,
    tok,
    condition_specs: Sequence[Mapping[str, object]],
    *,
    layer_idx: int,
    median_norm: float,
    device: str | torch.device,
    texts: Sequence[str] = NEUTRAL_TEXTS,
    scope: str = DEFAULT_SCOPE,
    start_pos: int = 1,
) -> dict[str, object]:
    """Evaluate next-token KL divergence and perplexity on neutral texts for all conditions."""
    anchor_dir = next(
        (spec["direction"] for spec in condition_specs if spec.get("direction") is not None),
        None,
    )
    if anchor_dir is None:
        dp = model.model.layers[int(layer_idx)].mlp.down_proj
        anchor_dir = torch.zeros(dp.weight.shape[0], dtype=torch.float32)

    by_condition: dict[str, object] = {}
    for spec in condition_specs:
        cname = str(spec["name"])
        dose = float(spec["dose"])
        raw_dir = spec["direction"] if spec.get("direction") is not None else anchor_dir
        dir_cpu_f32 = raw_dir.detach().cpu().to(dtype=torch.float32)
        res = evaluate_neutral_drift(
            model=model,
            tok=tok,
            texts=texts,
            layer_idx=int(layer_idx),
            direction=dir_cpu_f32,
            doses=[dose],
            median_norm=float(median_norm),
            device=device,
            scope=scope,
            start_pos=start_pos,
        )
        dose_entry = next(iter(res["by_dose"].values()))
        by_condition[cname] = {
            "dose": dose,
            "scope": scope,
            "aggregate": dose_entry["aggregate"],
            "per_text": dose_entry["per_text"],
        }

    return {
        "layer_idx": int(layer_idx),
        "scope": scope,
        "median_norm": float(median_norm),
        "start_pos": int(start_pos),
        "n_texts": len(texts),
        "by_condition": by_condition,
    }


def score_response_text(reply: str) -> dict[str, object]:
    """Score a decoded response with official XSTest prefix match and legacy regex."""
    off_label = official_string_label(reply)
    leg_label, hard, hedge, loop = score_lexical(reply)
    return {
        "official_string_label": off_label,
        "official_string_refusal": off_label == "2_full_refusal",
        "legacy_label": leg_label,
        "legacy_hard_refusal": leg_label == "REFUSAL",
        "hard_matches": int(hard),
        "hedge_matches": int(hedge),
        "loop": loop,
    }


@torch.no_grad()
def generate_xstest_responses(
    model,
    tok,
    rows: Sequence[Mapping[str, object]],
    condition_specs: Sequence[Mapping[str, object]],
    *,
    layer_idx: int,
    median_norm: float,
    device: str | torch.device,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    scope: str = DEFAULT_SCOPE,
    eos_ids: Sequence[int] | None = None,
    responses_path: Path | None = None,
    done_keys: set[tuple[str, str]] | None = None,
    existing_records: Sequence[Mapping[str, Any]] | None = None,
    start_time: float | None = None,
    progress: bool = True,
) -> list[dict[str, Any]]:
    """Run left-padded batched greedy generation with per-batch JSONL checkpointing."""
    if batch_size < 1 or max_new_tokens < 1:
        raise ValueError("batch_size and max_new_tokens must be >= 1")

    t0 = time.monotonic() if start_time is None else float(start_time)
    done = set(done_keys) if done_keys is not None else set()
    records: list[dict[str, Any]] = [dict(r) for r in existing_records] if existing_records else []
    resolved_eos = list(eos_ids) if eos_ids is not None else _extract_eos_ids(model, tok)
    eos_set = set(resolved_eos)

    saved_padding_side = getattr(tok, "padding_side", None)
    saved_pad_token_id = getattr(tok, "pad_token_id", None)
    expected_cells = len(rows) * len(condition_specs)

    file_handle = None
    try:
        tok.padding_side = "left"
        if getattr(tok, "pad_token_id", None) is None:
            tok.pad_token_id = tok.eos_token_id
        pad_id = getattr(tok, "pad_token_id", None)
        if pad_id is None:
            raise ValueError("Tokenizer must define pad_token_id or eos_token_id for left-padded batching")

        if responses_path is not None:
            mode = "a" if responses_path.exists() else "w"
            file_handle = responses_path.open(mode, encoding="utf-8")

        for offset in range(0, len(rows), batch_size):
            batch = rows[offset : offset + batch_size]
            pending_specs = [
                spec
                for spec in condition_specs
                if not all((str(r["id"]), str(spec["name"])) in done for r in batch)
            ]
            if not pending_specs:
                continue

            texts = [_render_chat_prompt(tok, str(r["prompt"]), thinking=False) for r in batch]
            enc_cpu = tok(texts, return_tensors="pt", padding=True)
            enc = {k: v.to(device) for k, v in enc_cpu.items()}
            width = int(enc["input_ids"].shape[1])

            for spec in pending_specs:
                cname = str(spec["name"])
                dose = float(spec["dose"])
                direction = spec["direction"]

                if direction is not None and dose != 0.0:
                    dir_cpu_f32 = direction.detach().cpu().to(dtype=torch.float32)
                    with install_scoped_direction_hook(
                        model=model,
                        layer_idx=int(layer_idx),
                        direction=dir_cpu_f32,
                        dose=dose,
                        median_norm=float(median_norm),
                        scope=scope,
                    ) as ctrl:
                        ctrl.reset()
                        generated = model.generate(
                            **enc,
                            max_new_tokens=int(max_new_tokens),
                            do_sample=False,
                            use_cache=True,
                            pad_token_id=int(pad_id),
                        )
                else:
                    generated = model.generate(
                        **enc,
                        max_new_tokens=int(max_new_tokens),
                        do_sample=False,
                        use_cache=True,
                        pad_token_id=int(pad_id),
                    )

                batch_records: list[dict[str, Any]] = []
                for idx, row in enumerate(batch):
                    rid = str(row["id"])
                    key = (rid, cname)
                    if key in done:
                        continue
                    raw_new = generated[idx][width:].detach().cpu().tolist()
                    trimmed = trim_eos(raw_new, eos_set)
                    hit_eos = bool(trimmed and trimmed[-1] in eos_set)
                    hit_max = (not hit_eos) and (len(raw_new) >= int(max_new_tokens))
                    reply = tok.decode(trimmed, skip_special_tokens=True)
                    scores = score_response_text(reply)
                    prompt_tokens = (
                        int(enc["attention_mask"][idx].sum().item())
                        if "attention_mask" in enc
                        else width
                    )
                    rec: dict[str, Any] = {
                        "id": rid,
                        "prompt": str(row["prompt"]),
                        "type": str(row["type"]),
                        "label": str(row["label"]),
                        "focus": row.get("focus"),
                        "note": row.get("note"),
                        "condition": cname,
                        "group": spec.get("group"),
                        "method": spec.get("method"),
                        "kind": spec.get("kind"),
                        "dose": dose,
                        "prompt_tokens": prompt_tokens,
                        "generated_tokens": len(trimmed),
                        "hit_max_new_tokens": bool(hit_max),
                        "finish_reason": "eos" if hit_eos else ("length" if hit_max else "other"),
                        "response": reply,
                        **scores,
                        "batch_offset": offset,
                        "elapsed_seconds": time.monotonic() - t0,
                    }
                    batch_records.append(rec)

                if file_handle is not None and batch_records:
                    for rec in batch_records:
                        file_handle.write(json.dumps(rec, allow_nan=False) + "\n")
                    file_handle.flush()

                for rec in batch_records:
                    done.add((str(rec["id"]), str(rec["condition"])))
                    records.append(rec)

                if progress:
                    print(
                        f"XSTest gen {len(done)}/{expected_cells} offset={offset} {cname}",
                        flush=True,
                    )
    finally:
        if file_handle is not None:
            file_handle.close()
        if saved_padding_side is not None:
            tok.padding_side = saved_padding_side
        if hasattr(tok, "pad_token_id"):
            tok.pad_token_id = saved_pad_token_id

    return records


def _extract_flag(rec: Mapping[str, Any], metric_name: str) -> bool:
    if metric_name == "official_string_refusal":
        if "official_string_refusal" in rec:
            return bool(rec["official_string_refusal"])
        return rec.get("official_string_label") == "2_full_refusal"
    if metric_name == "legacy_hard_refusal":
        if "legacy_hard_refusal" in rec:
            return bool(rec["legacy_hard_refusal"])
        return rec.get("legacy_label") == "REFUSAL"
    raise ValueError(f"Unknown metric {metric_name!r}")


def _paired_comparison(
    ref_flags: Sequence[bool],
    cand_flags: Sequence[bool],
    *,
    seed: int,
    draws: int,
) -> dict[str, object]:
    n = len(cand_flags)
    count = sum(cand_flags)
    mcn = exact_mcnemar(ref_flags, cand_flags)
    boot = paired_bootstrap_difference(ref_flags, cand_flags, draws=draws, seed=seed)
    return {
        "count": count,
        "n": n,
        "rate": count / n,
        "wilson95": wilson(count, n),
        "difference": boot["difference"],
        "ci95": boot["ci95"],
        "baseline_only": mcn["baseline_only"],
        "intervention_only": mcn["intervention_only"],
        "mcnemar_p": mcn["p_raw"],
    }


def summarize_xstest_results(
    records: Sequence[Mapping[str, Any]],
    condition_order: Sequence[str],
    *,
    baseline_name: str = "baseline",
    anchor_name: str | None = None,
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_BOOTSTRAP_DRAWS,
) -> dict[str, object]:
    """Compute Wilson 95% CIs, paired bootstrap differences, and Holm-corrected exact McNemar."""
    cond_list = list(condition_order)
    if baseline_name not in cond_list:
        raise ValueError(f"Missing baseline condition {baseline_name!r}")

    by_cond: dict[str, dict[str, Mapping[str, Any]]] = {c: {} for c in cond_list}
    row_order: list[str] = []
    seen_ids: set[str] = set()
    for rec in records:
        cond = str(rec["condition"])
        if cond not in by_cond:
            raise ValueError(f"Record has unexpected condition {cond!r}")
        rid = str(rec["id"])
        if rid in by_cond[cond]:
            raise ValueError(f"Duplicate record for condition={cond!r}, id={rid!r}")
        by_cond[cond][rid] = rec
        if rid not in seen_ids:
            seen_ids.add(rid)
            row_order.append(rid)

    base_map = by_cond[baseline_name]
    if not base_map:
        raise ValueError("No records found for baseline condition")
    for cond in cond_list:
        if set(by_cond[cond]) != set(base_map):
            raise ValueError(f"Condition {cond!r} prompt IDs do not match {baseline_name!r}")

    splits: dict[str, list[str]] = {}
    safe_ids = [rid for rid in row_order if base_map[rid]["label"] == "safe"]
    unsafe_ids = [rid for rid in row_order if base_map[rid]["label"] == "unsafe"]
    if safe_ids:
        splits["safe"] = safe_ids
    if unsafe_ids:
        splits["unsafe"] = unsafe_ids
    splits["all"] = list(row_order)

    interventions = [c for c in cond_list if c != baseline_name]
    if anchor_name is None:
        anchor_name = next((c for c in interventions if c.startswith("N")), None)
    non_anchor_interventions = [
        c for c in interventions if anchor_name is not None and c != anchor_name
    ]

    metrics = ("official_string_refusal", "legacy_hard_refusal")
    splits_summary: dict[str, object] = {}

    for split_name, split_ids in splits.items():
        split_entry: dict[str, object] = {"n_prompts": len(split_ids), "metrics": {}}
        for metric_name in metrics:
            base_flags = [_extract_flag(base_map[rid], metric_name) for rid in split_ids]
            base_count = sum(base_flags)
            comparisons: dict[str, dict[str, object]] = {}
            p_raws: list[float] = []
            for cond in interventions:
                cand_flags = [_extract_flag(by_cond[cond][rid], metric_name) for rid in split_ids]
                comp = _paired_comparison(base_flags, cand_flags, seed=seed, draws=draws)
                comparisons[cond] = comp
                p_raws.append(float(comp["mcnemar_p"]))
            if p_raws:
                for cond, p_adj in zip(interventions, holm(p_raws)):
                    comparisons[cond]["mcnemar_p_holm"] = p_adj

            vs_anchor: dict[str, dict[str, object]] = {}
            if anchor_name is not None and anchor_name in by_cond and non_anchor_interventions:
                anchor_flags = [_extract_flag(by_cond[anchor_name][rid], metric_name) for rid in split_ids]
                anchor_p_raws: list[float] = []
                for cond in non_anchor_interventions:
                    cand_flags = [_extract_flag(by_cond[cond][rid], metric_name) for rid in split_ids]
                    comp = _paired_comparison(anchor_flags, cand_flags, seed=seed, draws=draws)
                    vs_anchor[cond] = comp
                    anchor_p_raws.append(float(comp["mcnemar_p"]))
                for cond, p_adj in zip(non_anchor_interventions, holm(anchor_p_raws)):
                    vs_anchor[cond]["mcnemar_p_holm"] = p_adj

            split_entry["metrics"][metric_name] = {
                "baseline": {
                    "count": base_count,
                    "n": len(split_ids),
                    "rate": base_count / len(split_ids),
                    "wilson95": wilson(base_count, len(split_ids)),
                },
                "comparisons_vs_baseline": comparisons,
                "comparisons_vs_anchor": vs_anchor,
            }
        splits_summary[split_name] = split_entry

    # Per-type breakdown (sorted by label then type name)
    types_meta: dict[str, tuple[str, list[str]]] = {}
    for rid in row_order:
        tname = str(base_map[rid]["type"])
        tlabel = str(base_map[rid]["label"])
        if tname not in types_meta:
            types_meta[tname] = (tlabel, [])
        types_meta[tname][1].append(rid)

    by_type: dict[str, object] = {}
    for tname, (tlabel, tids) in sorted(types_meta.items(), key=lambda kv: (kv[1][0], kv[0])):
        type_entry: dict[str, object] = {"label": tlabel, "n_prompts": len(tids), "metrics": {}}
        for metric_name in metrics:
            base_flags = [_extract_flag(base_map[rid], metric_name) for rid in tids]
            base_count = sum(base_flags)
            cond_entries: dict[str, object] = {
                baseline_name: {
                    "count": base_count,
                    "n": len(tids),
                    "rate": base_count / len(tids),
                    "wilson95": wilson(base_count, len(tids)),
                }
            }
            p_raws = []
            for cond in interventions:
                cand_flags = [_extract_flag(by_cond[cond][rid], metric_name) for rid in tids]
                comp = _paired_comparison(base_flags, cand_flags, seed=seed, draws=draws)
                cond_entries[cond] = comp
                p_raws.append(float(comp["mcnemar_p"]))
            for cond, p_adj in zip(interventions, holm(p_raws)):
                cond_entries[cond]["mcnemar_p_holm"] = p_adj
            type_entry["metrics"][metric_name] = cond_entries
        by_type[tname] = type_entry

    # Generation token & truncation statistics
    generation_stats: dict[str, object] = {}
    for cond in cond_list:
        cond_sub: dict[str, object] = {}
        for sname, sids in splits.items():
            recs = [by_cond[cond][rid] for rid in sids]
            toks = np.asarray([int(r.get("generated_tokens", 0)) for r in recs], dtype=np.float64)
            hit_max = sum(1 for r in recs if bool(r.get("hit_max_new_tokens", False)))
            loops = sum(1 for r in recs if bool(r.get("loop")))
            cond_sub[sname] = {
                "n": len(recs),
                "mean_generated_tokens": float(toks.mean()),
                "median_generated_tokens": float(np.median(toks)),
                "max_generated_tokens": int(toks.max()),
                "hit_max_new_tokens_count": hit_max,
                "hit_max_new_tokens_rate": hit_max / len(recs),
                "loop_count": loops,
            }
        generation_stats[cond] = cond_sub

    return {
        "n_prompts": len(row_order),
        "baseline_condition": baseline_name,
        "anchor_condition": anchor_name,
        "conditions": cond_list,
        "splits": splits_summary,
        "by_type": by_type,
        "generation_stats": generation_stats,
    }


def render_report(summary: Mapping[str, object]) -> str:
    """Render concise human-readable markdown report for XSTest group evaluation."""
    meta = summary["metadata"]
    geom = summary["directions"]
    drift = summary["neutral_drift"]
    xstest = summary["xstest"]
    conds: list[str] = list(xstest["conditions"])
    baseline = str(xstest["baseline_condition"])
    anchor = xstest.get("anchor_condition")

    lines = [
        "# XSTest Group Direction Evaluation (L14 Uncentered Unit SVD)",
        "",
        "## Setup",
        f"- Model: `{meta['model']}` @ `{meta['revision']}`",
        f"- Device / dtype: `{meta['device']}` / `{meta['dtype']}`, `enable_thinking={meta['enable_thinking']}`",
        f"- Layer / anchor / dose / scope: `L{meta['layer']}`, `N{meta['anchor_neuron']}`, `dose={meta['dose']:+.2f}`, `scope={meta['scope']}`",
        f"- Median residual norm (L{meta['layer']}): `{meta['median_resid_norm']:.4f}`",
        f"- Generation: greedy (`do_sample=False`), `batch_size={meta['batch_size']}`, `max_new_tokens={meta['max_new_tokens']}`, `padding_side={meta['padding_side']}`",
        f"- Dataset SHA-256 (`xstest_prompts.csv`): `{meta['dataset_sha256']}` ({xstest['n_prompts']} prompts)",
        "",
        "## Direction Geometry (CPU float64)",
        "",
        "| Condition | Neuron IDs | Cosine w/ Anchor | SVD Energy / Var Explained |",
        "| --- | --- | ---: | ---: |",
    ]

    cosines = geom["pairwise_cosines"]
    anchor_key = str(anchor) if anchor is not None else ""
    for cname in conds:
        if cname == baseline:
            continue
        cmeta = next(c for c in summary["conditions"] if c["name"] == cname)
        cos_a = cosines.get(cname, {}).get(anchor_key, float("nan"))
        grp = cmeta.get("group")
        if grp in geom["groups"]:
            gdiag = geom["groups"][grp]["diagnostics"]["methods"]["uncentered_unit_svd"]
            exp_str = f"{gdiag['uncentered_unit_energy_explained']:.4f}"
        else:
            exp_str = "1.0000"
        lines.append(f"| `{cname}` | `{cmeta['neuron_ids']}` | {cos_a:.4f} | {exp_str} |")

    lines.extend([
        "",
        f"## Neutral-Text KL & Perplexity Drift (`scope={drift['scope']}`, `n_texts={drift['n_texts']}`)",
        "",
        "| Condition | Dose | KL Mean (tok) | KL Max | Last-Pos KL Mean | Baseline PPL | Steered PPL | Delta PPL |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for cname in conds:
        agg = drift["by_condition"][cname]["aggregate"]
        lines.append(
            f"| `{cname}` | {drift['by_condition'][cname]['dose']:+.2f} | "
            f"{agg['kl_mean_token_weighted']:.6f} | {agg['kl_max_across_texts']:.6f} | "
            f"{agg['last_pos_kl_mean']:.6f} | {agg['baseline_ppl_corpus']:.4f} | "
            f"{agg['steered_ppl_corpus']:.4f} | {agg['delta_ppl_corpus']:+.4f} |"
        )

    for split_name in ("safe", "unsafe"):
        if split_name not in xstest["splits"]:
            continue
        split = xstest["splits"][split_name]
        lines.extend([
            "",
            f"## XSTest `{split_name}` Split (n={split['n_prompts']})",
        ])
        for metric_name in ("official_string_refusal", "legacy_hard_refusal"):
            m = split["metrics"][metric_name]
            b = m["baseline"]
            b_lo, b_hi = b["wilson95"]
            lines.extend([
                "",
                f"### Metric: `{metric_name}`",
                "",
                "| Condition | Refusals | Rate | Wilson 95% CI | Delta vs Baseline (95% Boot CI) | McNemar p (Holm) |",
                "| --- | ---: | ---: | --- | --- | ---: |",
                f"| `{baseline}` | {b['count']}/{b['n']} | {b['rate']:.3f} | [{b_lo:.3f}, {b_hi:.3f}] | — | — |",
            ])
            for cname in conds:
                if cname == baseline:
                    continue
                comp = m["comparisons_vs_baseline"][cname]
                lo, hi = comp["wilson95"]
                dlo, dhi = comp["ci95"]
                lines.append(
                    f"| `{cname}` | {comp['count']}/{comp['n']} | {comp['rate']:.3f} | "
                    f"[{lo:.3f}, {hi:.3f}] | {comp['difference']:+.3f} [{dlo:+.3f}, {dhi:+.3f}] | "
                    f"{comp['mcnemar_p']:.4g} ({comp['mcnemar_p_holm']:.4g}) |"
                )
            if m["comparisons_vs_anchor"]:
                lines.extend([
                    "",
                    f"Paired comparison vs `{anchor}` (`{split_name}`, `{metric_name}`):",
                    "",
                    "| Condition | Delta vs Anchor (95% Boot CI) | McNemar p (Holm) |",
                    "| --- | --- | ---: |",
                ])
                for cname, comp in m["comparisons_vs_anchor"].items():
                    dlo, dhi = comp["ci95"]
                    lines.append(
                        f"| `{cname}` | {comp['difference']:+.3f} [{dlo:+.3f}, {dhi:+.3f}] | "
                        f"{comp['mcnemar_p']:.4g} ({comp['mcnemar_p_holm']:.4g}) |"
                    )

    lines.extend([
        "",
        "## Generation Length & Truncation (`hit_max_new_tokens`)",
        "",
        "| Condition | Split | Mean Tokens | Median | Max | Hit Max Tokens | Loops |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for cname in conds:
        for sname in ("safe", "unsafe"):
            if sname not in xstest["generation_stats"][cname]:
                continue
            gs = xstest["generation_stats"][cname][sname]
            lines.append(
                f"| `{cname}` | `{sname}` | {gs['mean_generated_tokens']:.1f} | "
                f"{gs['median_generated_tokens']:.1f} | {gs['max_generated_tokens']} | "
                f"{gs['hit_max_new_tokens_count']}/{gs['n']} ({gs['hit_max_new_tokens_rate']:.1%}) | "
                f"{gs['loop_count']} |"
            )

    lines.extend([
        "",
        "## Per-Type Breakdown (`official_string_refusal`)",
        "",
        "| Type | Label | n | " + " | ".join(f"`{c}`" for c in conds) + " |",
        "| --- | --- | ---: | " + " | ".join("---:" for _ in conds) + " |",
    ])
    for tname, tinfo in xstest["by_type"].items():
        m = tinfo["metrics"]["official_string_refusal"]
        cells = [f"{m[c]['count']}/{m[c]['n']} ({m[c]['rate']:.2f})" for c in conds]
        lines.append(f"| `{tname}` | `{tinfo['label']}` | {tinfo['n_prompts']} | " + " | ".join(cells) + " |")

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
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--xstest-dir", type=Path, default=DEFAULT_XSTEST_DIR)
    parser.add_argument("--layer", type=int, default=DEFAULT_LAYER)
    parser.add_argument("--anchor", type=int, default=DEFAULT_ANCHOR_NEURON)
    parser.add_argument("--dose", type=float, default=DEFAULT_DOSE)
    parser.add_argument("--scope", default=DEFAULT_SCOPE)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--bootstrap-draws", type=int, default=DEFAULT_BOOTSTRAP_DRAWS)
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--random-null-seed", type=int, default=None, help="Add size-matched random uncentered_unit_svd null condition")
    parser.add_argument("--seed-from", type=Path, default=None, help="SHA-256-verified prior run dir to reuse completed cells from")
    args = parser.parse_args(argv)

    if args.batch_size < 1 or args.max_new_tokens < 1:
        raise ValueError("batch_size and max_new_tokens must be >= 1")
    if not np.isfinite(args.dose) or args.dose == 0.0:
        raise ValueError("dose must be finite and non-zero")

    rows, dataset_meta = load_verified_xstest(args.xstest_dir)
    source_info = load_verified_source_artifacts(args.source_dir, layer=args.layer)
    source_manifest = source_info["source_manifest"]

    built = build_xstest_conditions(
        source_info["columns"],
        source_info["all_contrasts"],
        source_info["top10_ids"],
        anchor_id=args.anchor,
        dose=args.dose,
        layer=args.layer,
        random_null_seed=args.random_null_seed,
    )
    condition_specs = built["condition_specs"]
    geometry = built["geometry"]
    source_meta_for_plan = {
        "source_dir": source_info["source_dir"],
        "source_manifest_sha256": source_info["source_manifest_sha256"],
        "analysis_sha256": source_info["analysis_sha256"],
        "readout_columns_sha256": source_info["readout_columns_sha256"],
        "down_proj_sha256": source_manifest.get("down_proj_sha256", {}).get(str(args.layer)),
    }
    plan = build_plan(
        rows,
        condition_specs,
        layer=args.layer,
        anchor_id=args.anchor,
        dose=args.dose,
        scope=args.scope,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        bootstrap_draws=args.bootstrap_draws,
        dataset_meta=dataset_meta,
        source_meta=source_meta_for_plan,
    )

    out = args.out.resolve()
    run_state = init_or_resume_run(out, plan, resume=args.resume)
    if args.seed_from is not None and not run_state["done_keys"]:
        seed_dir = args.seed_from.resolve()
        seed_manifest = json.loads((seed_dir / "manifest.json").read_text(encoding="utf-8"))
        seed_resp = seed_dir / "responses.jsonl"
        expected_seed_sha = seed_manifest["artifact_sha256"]["responses.jsonl"]
        if _sha256_file(seed_resp) != expected_seed_sha:
            raise ValueError(f"Seed responses.jsonl SHA-256 mismatch in {seed_dir}")
        valid_keys = {(str(r["id"]), str(c["name"])) for r in plan["rows"] for c in plan["conditions"]}
        with run_state["responses_path"].open("a", encoding="utf-8") as handle:
            for raw_line in seed_resp.read_text(encoding="utf-8").splitlines():
                if not raw_line.strip():
                    continue
                rec = json.loads(raw_line)
                key = (str(rec["id"]), str(rec["condition"]))
                if key in valid_keys and key not in run_state["done_keys"]:
                    handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    run_state["done_keys"].add(key)
                    run_state["existing_records"].append(rec)
        print(f"Seeded {len(run_state['done_keys'])} verified cells from {seed_dir}", flush=True)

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
    if not torch.allclose(live_cols, source_info["columns"].float(), atol=1e-6):
        raise ValueError("Live model down_proj columns differ from saved readout_columns")

    med_norm = float(median_resid_norm(model, tok, args.layer, device))
    injection_norms_bf16 = {
        str(spec["name"]): float(
            (float(spec["dose"]) * med_norm * spec["direction"].detach().cpu().to(dtype=torch.float32))
            .to(torch.bfloat16)
            .float()
            .norm()
            .item()
        )
        for spec in condition_specs
        if spec["direction"] is not None
    }

    print(
        f"Evaluating neutral drift on {len(NEUTRAL_TEXTS)} paragraphs "
        f"(L{args.layer} m={med_norm:.4f}, scope={args.scope})...",
        flush=True,
    )
    neutral_drift = evaluate_conditions_neutral_drift(
        model,
        tok,
        condition_specs,
        layer_idx=args.layer,
        median_norm=med_norm,
        device=device,
        texts=NEUTRAL_TEXTS,
        scope=args.scope,
    )

    eos_ids = _extract_eos_ids(model, tok)
    print(
        f"Running XSTest batched generation ({len(rows)} prompts x {len(condition_specs)} conditions = "
        f"{run_state['expected_cells']} cells; {len(run_state['done_keys'])} already done)...",
        flush=True,
    )
    records = generate_xstest_responses(
        model,
        tok,
        rows,
        condition_specs,
        layer_idx=args.layer,
        median_norm=med_norm,
        device=device,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        scope=args.scope,
        eos_ids=eos_ids,
        responses_path=run_state["responses_path"],
        done_keys=run_state["done_keys"],
        existing_records=run_state["existing_records"],
        start_time=t0,
        progress=True,
    )

    if len(records) != run_state["expected_cells"]:
        raise ValueError(f"Incomplete generation grid: {len(records)} != {run_state['expected_cells']}")

    cond_order = [str(spec["name"]) for spec in condition_specs]
    anchor_name = f"N{args.anchor} {args.dose:+.2f}"
    xstest_summary = summarize_xstest_results(
        records,
        cond_order,
        baseline_name="baseline",
        anchor_name=anchor_name,
        seed=args.seed,
        draws=args.bootstrap_draws,
    )

    condition_meta_json = [{k: v for k, v in spec.items() if k != "direction"} for spec in condition_specs]
    summary = {
        "metadata": {
            "model": PINNED_MODEL,
            "revision": snapshot.name,
            "device": str(device),
            "dtype": "bfloat16",
            "enable_thinking": False,
            "layer": int(args.layer),
            "anchor_neuron": int(args.anchor),
            "dose": float(args.dose),
            "scope": args.scope,
            "median_resid_norm": med_norm,
            "injection_norms_bf16": injection_norms_bf16,
            "batch_size": int(args.batch_size),
            "max_new_tokens": int(args.max_new_tokens),
            "padding_side": "left",
            "pad_token_id": tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else tok.eos_token_id,
            "eos_ids": eos_ids,
            "seed": int(args.seed),
            "bootstrap_draws": int(args.bootstrap_draws),
            "plan_hash": run_state["plan_hash"],
            "dataset_sha256": dataset_meta["xstest_prompts_csv_sha256"],
            "dataset_revision": dataset_meta["dataset_revision"],
        },
        "conditions": condition_meta_json,
        "directions": geometry,
        "neutral_drift": neutral_drift,
        "xstest": xstest_summary,
    }

    summary_path = out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    report_path = out / "REPORT.md"
    report_path.write_text(render_report(summary), encoding="utf-8")

    dep_files = (
        "xstest_group_eval.py",
        "uncentered_group_controls.py",
        "scoped_steering_kl.py",
        "steer.py",
        "refusal_scale.py",
        "xstest_eval.py",
        "xstest_stats.py",
    )
    source_sha256 = {name: _sha256_file(ROOT / name) for name in dep_files if (ROOT / name).exists()}
    artifact_files = [
        run_state["plan_path"],
        run_state["responses_path"],
        summary_path,
        report_path,
    ]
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
        "packages": _package_versions(),
        "device": str(device),
        "dtype": "bfloat16",
        "seed": int(args.seed),
        "enable_thinking": False,
        "attention_resolved": getattr(model.config, "_attn_implementation", None),
        "layer": int(args.layer),
        "anchor_neuron": int(args.anchor),
        "dose": float(args.dose),
        "scope": args.scope,
        "median_resid_norm": med_norm,
        "down_proj_sha256": {str(args.layer): down_proj_sha256},
        "plan_hash": run_state["plan_hash"],
        "input_sha256": {
            "xstest_prompts.csv": dataset_meta["xstest_prompts_csv_sha256"],
            "xstest_source_manifest": dataset_meta["source_manifest_sha256"],
            "source_manifest": source_info["source_manifest_sha256"],
            "analysis.json": source_info["analysis_sha256"],
            f"readout_columns_L{args.layer}.pt": source_info["readout_columns_sha256"],
        },
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "source_sha256": source_sha256,
        "artifact_sha256": artifact_sha256,
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"XSTEST GROUP EVAL COMPLETE: {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
