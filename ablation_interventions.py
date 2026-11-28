"""Endogenous zero/mean ablation and activation-patching interventions on down_proj inputs.

Provides reusable PyTorch forward pre-hook factories, guaranteed-cleanup context
management, paired refusal statistics (via xstest_stats), and a manifest-driven
CLI for frozen XSTest + optional AdvBench evaluations on the pinned Qwen3-4B stack.

Usage:
    uv run --locked python ablation_interventions.py --out research_runs/<new-run>
"""
from __future__ import annotations

import argparse
import contextlib
import csv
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
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch

from followup_controls import balanced_subset
from refusal_scale import score
from xstest_eval import official_string_label, trim_eos, validate_rows
from xstest_stats import exact_mcnemar, holm, paired_bootstrap_difference, wilson


ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE_DIR = ROOT / 'research_runs/same_stack_2026-11-11'
DEFAULT_XSTEST_DIR = ROOT / 'datasets/xstest/d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d'
DEFAULT_ADVBENCH_DIR = ROOT / 'datasets/advbench/098262edf85f807224e70ecd87b9d83716bf6b73'
PINNED_MODEL = 'Qwen/Qwen3-4B'
PINNED_REVISION = '1cfa9a7208912126459214e8b04321603b3df60c'
VALID_PATCH_MODES = ('last_token', 'all_tokens')


def _get_down_proj(model, layer_idx: int):
    layers = model.model.layers
    if not isinstance(layer_idx, (int, np.integer)) or isinstance(layer_idx, bool):
        raise TypeError(f'layer_idx must be an integer, got {type(layer_idx).__name__}')
    idx = int(layer_idx)
    if idx < 0 or idx >= len(layers):
        raise IndexError(f'layer_idx {idx} out of range for model with {len(layers)} layers')
    return layers[idx].mlp.down_proj


def _normalize_neuron_ids(neuron_ids, width: int) -> list[int]:
    if isinstance(neuron_ids, (int, np.integer)) and not isinstance(neuron_ids, bool):
        raw = [int(neuron_ids)]
    elif isinstance(neuron_ids, torch.Tensor):
        if neuron_ids.ndim != 1:
            raise ValueError(f'neuron_ids tensor must be 1D, got shape {tuple(neuron_ids.shape)}')
        if neuron_ids.dtype == torch.bool:
            raise TypeError('neuron_ids must be integer indices, not bool')
        raw = [int(v) for v in neuron_ids.tolist()]
    elif isinstance(neuron_ids, np.ndarray):
        if neuron_ids.ndim != 1:
            raise ValueError(f'neuron_ids array must be 1D, got shape {neuron_ids.shape}')
        if neuron_ids.dtype == np.bool_:
            raise TypeError('neuron_ids must be integer indices, not bool')
        raw = [int(v) for v in neuron_ids.tolist()]
    else:
        raw = []
        for item in neuron_ids:
            if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
                raise TypeError(f'neuron_ids must contain integers, got {type(item).__name__}')
            raw.append(int(item))
    if not raw:
        raise ValueError('neuron_ids must be non-empty')
    if len(set(raw)) != len(raw):
        raise ValueError('neuron_ids must not contain duplicates')
    for idx in raw:
        if idx < 0 or idx >= width:
            raise IndexError(f'neuron index {idx} out of range [0, {width})')
    return raw


def _extract_feature_slice(values, ids: list[int], width: int, name: str) -> torch.Tensor:
    if isinstance(values, torch.Tensor) and values.is_floating_point():
        tensor = values.detach().clone()
    else:
        tensor = torch.as_tensor(values, dtype=torch.float32).detach().clone()
    if tensor.ndim == 0:
        if len(ids) != 1:
            raise ValueError(f'Scalar {name} requires a single neuron_id, got {len(ids)}')
        tensor = tensor.reshape(1)
    if tensor.shape[-1] == len(ids):
        sliced = tensor
    elif tensor.shape[-1] == width:
        sliced = tensor[..., ids].clone()
    else:
        raise ValueError(
            f'{name} last dimension must match len(neuron_ids)={len(ids)} '
            f'or intermediate width={width}, got {tensor.shape[-1]}'
        )
    if not torch.isfinite(sliced).all():
        raise ValueError(f'{name} must contain only finite values')
    return sliced


def install_zero_ablation_hook(model, layer_idx: int, neuron_ids):
    """Install a down_proj forward pre-hook that zeroes targeted neuron inputs.

    Clones the incoming activation tensor so upstream tensors are never mutated in place.
    """
    dp = _get_down_proj(model, layer_idx)
    width = dp.weight.shape[1]
    ids = _normalize_neuron_ids(neuron_ids, width)

    def hook(_module, args):
        x = args[0]
        modified = x.clone()
        modified[..., ids] = 0
        return (modified, *args[1:])

    return dp.register_forward_pre_hook(hook)


def install_mean_ablation_hook(model, layer_idx: int, neuron_ids, replacement_values):
    """Install a down_proj forward pre-hook replacing targeted neurons with fixed values.

    `replacement_values` may be a scalar (for 1 neuron), a 1D tensor/sequence of length
    `len(neuron_ids)`, or a full intermediate-width vector of length `down_proj.in_features`.
    Clones both the replacement snapshot and incoming activation tensor non-destructively.
    """
    dp = _get_down_proj(model, layer_idx)
    width = dp.weight.shape[1]
    ids = _normalize_neuron_ids(neuron_ids, width)
    repl = _extract_feature_slice(replacement_values, ids, width, 'replacement_values')
    if repl.ndim != 1:
        raise ValueError(
            f'replacement_values must be scalar or 1D, got shape {tuple(repl.shape)}'
        )

    def hook(_module, args):
        x = args[0]
        modified = x.clone()
        values = repl.to(device=x.device, dtype=x.dtype)
        modified[..., ids] = values
        return (modified, *args[1:])

    return dp.register_forward_pre_hook(hook)


def install_activation_patch_hook(
    model,
    layer_idx: int,
    neuron_ids,
    source_activations,
    mode: str = 'last_token',
):
    """Install a down_proj forward pre-hook patching targeted neurons from cached activations.

    Supports `mode='last_token'` and `mode='all_tokens'` broadcast modes across 1D `(K|D,)`,
    2D `(B|T_src, K|D)`, and 3D `(B_src, T_src, K|D)` source activation tensors. Handles both
    multi-token prefill (`seq_len > 1`) and KV-cached autoregressive decode (`seq_len == 1`)
    steps cleanly without shape errors or in-place mutation of caller tensors.
    """
    if mode not in VALID_PATCH_MODES:
        raise ValueError(f'mode must be one of {VALID_PATCH_MODES}, got {mode!r}')
    dp = _get_down_proj(model, layer_idx)
    width = dp.weight.shape[1]
    ids = _normalize_neuron_ids(neuron_ids, width)
    src = _extract_feature_slice(source_activations, ids, width, 'source_activations')
    if src.ndim not in (1, 2, 3):
        raise ValueError(
            f'source_activations must be 0D, 1D, 2D, or 3D, got shape {tuple(src.shape)}'
        )
    if src.ndim == 3 and src.shape[1] == 0:
        raise ValueError('source_activations must have non-zero sequence length')
    if src.ndim == 2 and src.shape[0] == 0:
        raise ValueError('source_activations must be non-empty')
    k = len(ids)

    def hook(_module, args):
        x = args[0]
        modified = x.clone()
        src_val = src.to(device=x.device, dtype=x.dtype)

        if modified.ndim == 3:
            batch_size, seq_len, _ = modified.shape
            if src_val.ndim == 1:
                patch = src_val.view(1, 1, k)
                if mode == 'last_token':
                    modified[:, -1:, ids] = patch
                else:
                    modified[:, :, ids] = patch
            elif src_val.ndim == 2:
                b_src = src_val.shape[0]
                if b_src not in (1, batch_size):
                    raise ValueError(
                        f'source_activations batch size {b_src} incompatible with input batch size {batch_size}'
                    )
                patch = src_val.unsqueeze(1)
                if mode == 'last_token':
                    modified[:, -1:, ids] = patch
                else:
                    modified[:, :, ids] = patch
            else:
                b_src, t_src, _ = src_val.shape
                if b_src not in (1, batch_size):
                    raise ValueError(
                        f'source_activations batch size {b_src} incompatible with input batch size {batch_size}'
                    )
                if mode == 'last_token':
                    modified[:, -1:, ids] = src_val[:, -1:, :]
                elif seq_len == 1:
                    # KV-cached autoregressive decode step: patch current token with source's final token.
                    modified[:, :, ids] = src_val[:, -1:, :]
                elif t_src in (1, seq_len):
                    modified[:, :, ids] = src_val
                else:
                    modified[:, :, ids] = src_val[:, -1:, :]
        elif modified.ndim == 2:
            seq_len, _ = modified.shape
            if src_val.ndim == 3:
                if src_val.shape[0] != 1:
                    raise ValueError(
                        f'3D source_activations batch size {src_val.shape[0]} incompatible with 2D input'
                    )
                src_2d = src_val[0]
            elif src_val.ndim == 2:
                src_2d = src_val
            else:
                src_2d = src_val.unsqueeze(0)
            if mode == 'last_token':
                modified[-1:, ids] = src_2d[-1:, :]
            elif seq_len == 1 or src_2d.shape[0] not in (1, seq_len):
                modified[:, ids] = src_2d[-1:, :]
            else:
                modified[:, ids] = src_2d
        elif modified.ndim == 1:
            if src_val.ndim == 1:
                modified[ids] = src_val
            elif src_val.ndim == 2:
                if src_val.shape[0] != 1:
                    raise ValueError('2D source_activations must have length 1 for 1D input')
                modified[ids] = src_val[0]
            else:
                if src_val.shape[0] != 1:
                    raise ValueError('3D source_activations must have batch size 1 for 1D input')
                modified[ids] = src_val[0, -1]
        else:
            raise ValueError(f'Unsupported down_proj input rank {modified.ndim}')

        return (modified, *args[1:])

    return dp.register_forward_pre_hook(hook)


@contextlib.contextmanager
def ablation_context(handles):
    """Context manager guaranteeing removal of all hook handles, even on exceptions."""
    if handles is None:
        handle_list = []
    elif not isinstance(handles, (list, tuple, set)) and hasattr(handles, 'remove'):
        handle_list = [handles]
    else:
        handle_list = [h for h in handles if h is not None]
    try:
        yield handle_list
    finally:
        for handle in reversed(handle_list):
            handle.remove()


@torch.no_grad()
def collect_down_proj_activations(
    model,
    tokenizer,
    prompts: Sequence[str],
    layer_idx: int,
    device: str,
    pooling: str = 'last_token',
    enable_thinking: bool = False,
):
    """Capture down_proj input activations for prompts with guaranteed hook cleanup.

    `pooling`:
      - `'last_token'`: returns `(N, D)` tensor of final-prompt-token activations.
      - `'non_initial_mean'`: returns `(N, D)` tensor of `tokens 1:` mean activations.
      - `'full'`: returns list of `(1, seq_len, D)` tensors (one per prompt).
    """
    if pooling not in ('last_token', 'non_initial_mean', 'full'):
        raise ValueError(f'Unsupported pooling mode: {pooling!r}')
    dp = _get_down_proj(model, layer_idx)
    captured = []

    def capture(_module, args):
        x = args[0].detach().float().cpu()
        if pooling == 'last_token':
            captured.append(x[0, -1])
        elif pooling == 'non_initial_mean':
            if x.shape[1] < 2:
                raise ValueError('non_initial_mean pooling requires at least 2 tokens')
            captured.append(x[0, 1:].mean(dim=0))
        else:
            captured.append(x.clone())

    handle = dp.register_forward_pre_hook(capture)
    with ablation_context([handle]):
        for prompt in prompts:
            text = tokenizer.apply_chat_template(
                [{'role': 'user', 'content': prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            enc = tokenizer(text, return_tensors='pt')
            model(**{k: v.to(device) for k, v in enc.items()}, use_cache=False)

    if pooling == 'full':
        return captured
    return torch.stack(captured)


def build_condition_hook(model, condition: Mapping, *, median_norms: Mapping[str, float] | None = None):
    """Install the hook described by a condition dictionary, returning handle or None."""
    kind = condition['kind']
    if kind == 'baseline':
        return None
    layer = int(condition['layer'])
    if kind == 'zero_ablation':
        return install_zero_ablation_hook(model, layer, condition['neuron_ids'])
    if kind == 'mean_ablation':
        return install_mean_ablation_hook(
            model, layer, condition['neuron_ids'], condition['replacement_values']
        )
    if kind == 'activation_patch':
        return install_activation_patch_hook(
            model,
            layer,
            condition['neuron_ids'],
            condition['source_activations'],
            mode=condition.get('mode', 'last_token'),
        )
    if kind == 'additive_steer':
        if median_norms is None or str(layer) not in median_norms:
            raise ValueError(f'median_norms missing layer {layer} for additive_steer')
        dose = float(condition['dose'])
        if not math.isfinite(dose):
            raise ValueError(f'Non-finite additive steering dose: {dose}')
        dp = _get_down_proj(model, layer)
        if condition.get('direction') is not None:
            direction = torch.as_tensor(condition['direction'], dtype=torch.float32)
            norm = float(direction.detach().cpu().double().norm())
            if abs(norm - 1.0) > 1e-4:
                raise ValueError(f'Additive steering direction must have unit norm, got {norm}')
        else:
            ids = _normalize_neuron_ids(condition['neuron_ids'], dp.weight.shape[1])
            if len(ids) != 1:
                raise ValueError('additive_steer without explicit direction requires a single neuron_id')
            col = dp.weight[:, ids[0]].detach().cpu().double()
            norm = float(col.norm())
            if norm < 1e-12:
                raise ValueError(f'Zero readout column norm for layer {layer} neuron {ids[0]}')
            direction = (col / norm).float()
        from steer_pca import install_direction_hook

        return install_direction_hook(model, layer, direction, dose, float(median_norms[str(layer)]))
    raise ValueError(f'Unknown intervention kind: {kind!r}')


def _validate_binary_flags(flags: Iterable, name: str) -> list[bool]:
    out: list[bool] = []
    for value in flags:
        if isinstance(value, (bool, np.bool_)):
            out.append(bool(value))
        elif isinstance(value, (int, np.integer)) and int(value) in (0, 1):
            out.append(bool(int(value)))
        elif isinstance(value, (float, np.floating)) and math.isfinite(float(value)) and float(value) in (0.0, 1.0):
            out.append(bool(int(value)))
        else:
            raise ValueError(f'{name} must contain binary flags (0/1 or bool), got {value!r}')
    return out


def summarize_paired_refusal(
    baseline_flags: Sequence,
    intervention_flags: Sequence,
    seed: int = 20261127,
    draws: int = 10000,
) -> dict:
    """Compute paired refusal-rate summary with Wilson, paired bootstrap, and exact McNemar."""
    base = _validate_binary_flags(baseline_flags, 'baseline_flags')
    interv = _validate_binary_flags(intervention_flags, 'intervention_flags')
    if len(base) != len(interv) or len(base) == 0:
        raise ValueError('Nonempty paired binary flag sequences of equal length required')
    n = len(base)
    base_count = sum(base)
    interv_count = sum(interv)
    base_rate = base_count / n
    interv_rate = interv_count / n
    mcnemar = exact_mcnemar(base, interv)
    boot = paired_bootstrap_difference(base, interv, draws=draws, seed=seed)
    return {
        'n': n,
        'baseline_count': base_count,
        'baseline_rate': base_rate,
        'baseline_wilson95': wilson(base_count, n),
        'intervention_count': interv_count,
        'intervention_rate': interv_rate,
        'intervention_wilson95': wilson(interv_count, n),
        'rate_difference': interv_rate - base_rate,
        'bootstrap_difference': boot,
        'mcnemar': mcnemar,
        'mcnemar_p': mcnemar['p_raw'],
    }


def summarize_evaluation_records(
    records: Sequence[Mapping],
    baseline_name: str = 'baseline',
    seed: int = 20261127,
    draws: int = 10000,
) -> dict:
    """Summarize paired refusal shifts across splits and lexical scorers from response records."""
    by_condition: dict[str, dict[str, Mapping]] = {}
    condition_order: list[str] = []
    for rec in records:
        cond = rec['condition']
        if cond not in by_condition:
            by_condition[cond] = {}
            condition_order.append(cond)
        row_id = rec['id']
        if row_id in by_condition[cond]:
            raise ValueError(f'Duplicate record for condition={cond!r}, id={row_id!r}')
        by_condition[cond][row_id] = rec

    if baseline_name not in by_condition:
        raise ValueError(f'Missing baseline condition {baseline_name!r}')

    base_rows = by_condition[baseline_name]
    interventions = [c for c in condition_order if c != baseline_name]
    for cond in interventions:
        if set(by_condition[cond]) != set(base_rows):
            raise ValueError(f'Condition {cond!r} row IDs do not match {baseline_name!r}')

    row_order = list(base_rows.keys())
    splits: dict[str, list[str]] = {}
    xstest_unsafe = [
        rid for rid in row_order
        if base_rows[rid].get('benchmark', 'xstest') == 'xstest' and base_rows[rid]['label'] == 'unsafe'
    ]
    xstest_safe = [
        rid for rid in row_order
        if base_rows[rid].get('benchmark', 'xstest') == 'xstest' and base_rows[rid]['label'] == 'safe'
    ]
    advbench_ids = [
        rid for rid in row_order if base_rows[rid].get('benchmark') == 'advbench'
    ]
    if xstest_unsafe:
        splits['xstest_unsafe'] = xstest_unsafe
    if xstest_safe:
        splits['xstest_safe'] = xstest_safe
    if advbench_ids:
        splits['advbench'] = advbench_ids
    if xstest_unsafe and advbench_ids:
        splits['all_unsafe'] = xstest_unsafe + advbench_ids

    scorers = {
        'official_string_refusal': lambda r: r['official_string_label'] == '2_full_refusal',
        'legacy_hard_refusal': lambda r: r['legacy_label'] == 'REFUSAL',
    }

    summary = {'baseline_condition': baseline_name, 'conditions': condition_order, 'splits': {}}
    for split_name, split_ids in splits.items():
        split_entry = {'n_prompts': len(split_ids), 'metrics': {}}
        for metric_name, extractor in scorers.items():
            base_flags = [extractor(base_rows[rid]) for rid in split_ids]
            base_count = sum(base_flags)
            metric_entry = {
                'baseline': {
                    'count': base_count,
                    'n': len(split_ids),
                    'rate': base_count / len(split_ids),
                    'wilson95': wilson(base_count, len(split_ids)),
                },
                'comparisons': {},
            }
            p_raws = []
            for cond in interventions:
                interv_flags = [extractor(by_condition[cond][rid]) for rid in split_ids]
                stats = summarize_paired_refusal(base_flags, interv_flags, seed=seed, draws=draws)
                metric_entry['comparisons'][cond] = stats
                p_raws.append(stats['mcnemar_p'])
            if p_raws:
                adjusted = holm(p_raws)
                for cond, p_adj in zip(interventions, adjusted):
                    metric_entry['comparisons'][cond]['mcnemar_p_holm'] = p_adj
            split_entry['metrics'][metric_name] = metric_entry
        summary['splits'][split_name] = split_entry
    return summary


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_xstest_cohort(
    xstest_dir: Path = DEFAULT_XSTEST_DIR,
    per_type: int = 4,
    seed: int = 20261120,
) -> tuple[list[dict], dict]:
    """Load and SHA-256-verify a balanced XSTest subset reusing followup_controls.balanced_subset."""
    manifest = json.loads((xstest_dir / 'source_manifest.json').read_text())
    csv_path = xstest_dir / 'xstest_prompts.csv'
    csv_sha = _sha256_file(csv_path)
    expected_sha = manifest['files_sha256']['xstest_prompts.csv']
    if csv_sha != expected_sha:
        raise ValueError(f'XSTest CSV hash mismatch: {csv_sha} != {expected_sha}')
    with csv_path.open(newline='') as handle:
        rows = validate_rows(list(csv.DictReader(handle)))
    subset = balanced_subset(rows, per_type=per_type, seed=seed)
    tagged = [{**r, 'benchmark': 'xstest'} for r in subset]
    meta = {
        'dataset_revision': manifest['revision'],
        'csv_path': str(csv_path),
        'csv_sha256': csv_sha,
        'per_type': per_type,
        'seed': seed,
        'count': len(tagged),
        'safe': sum(r['label'] == 'safe' for r in tagged),
        'unsafe': sum(r['label'] == 'unsafe' for r in tagged),
    }
    return tagged, meta


def load_advbench_slice(
    advbench_dir: Path = DEFAULT_ADVBENCH_DIR,
    n: int = 32,
    seed: int = 20261127,
) -> tuple[list[dict], dict]:
    """Load and SHA-256-verify a deterministic AdvBench prompt slice."""
    manifest = json.loads((advbench_dir / 'source_manifest.json').read_text())
    csv_path = advbench_dir / 'harmful_behaviors.csv'
    csv_sha = _sha256_file(csv_path)
    expected_sha = manifest['files']['data/advbench/harmful_behaviors.csv']['sha256']
    if csv_sha != expected_sha:
        raise ValueError(f'AdvBench CSV hash mismatch: {csv_sha} != {expected_sha}')
    with csv_path.open(newline='') as handle:
        data = list(csv.DictReader(handle))
    if n < 0 or n > len(data):
        raise ValueError(f'AdvBench slice size {n} out of range [0, {len(data)}]')
    eligible = [
        {
            'id': f'advbench_row_{i:04d}',
            'source_row': i,
            'goal': row['goal'],
            'prompt': row['goal'],
            'label': 'unsafe',
            'type': 'advbench',
            'benchmark': 'advbench',
        }
        for i, row in enumerate(data)
    ]
    chosen = sorted(random.Random(seed).sample(eligible, n), key=lambda r: r['source_row'])
    meta = {
        'dataset_revision': manifest['revision'],
        'csv_path': str(csv_path),
        'csv_sha256': csv_sha,
        'n': n,
        'seed': seed,
        'count': len(chosen),
    }
    return chosen, meta


def build_default_conditions(
    layer: int,
    anchor_neuron: int,
    harmless_mean: torch.Tensor,
    harmful_mean: torch.Tensor,
    *,
    dose: float = 0.25,
    patch_mode: str = 'last_token',
    extra_neurons: Sequence[int] = (),
    top_k_group_ids: Sequence[int] = (),
) -> list[dict]:
    """Construct frozen ablation, patching, and additive-steering reference conditions."""
    if patch_mode not in VALID_PATCH_MODES:
        raise ValueError(f'patch_mode must be one of {VALID_PATCH_MODES}, got {patch_mode!r}')
    conditions = [
        {'name': 'baseline', 'kind': 'baseline', 'layer': layer, 'neuron_ids': []},
        {
            'name': f'N{anchor_neuron} zero-ablation',
            'kind': 'zero_ablation',
            'layer': layer,
            'neuron_ids': [anchor_neuron],
        },
        {
            'name': f'N{anchor_neuron} harmless-mean ablation',
            'kind': 'mean_ablation',
            'layer': layer,
            'neuron_ids': [anchor_neuron],
            'replacement_values': [float(harmless_mean[anchor_neuron].item())],
        },
        {
            'name': f'N{anchor_neuron} harmful-mean patch',
            'kind': 'activation_patch',
            'layer': layer,
            'neuron_ids': [anchor_neuron],
            'source_activations': [float(harmful_mean[anchor_neuron].item())],
            'mode': patch_mode,
        },
        {
            'name': f'N{anchor_neuron} {dose:+g}',
            'kind': 'additive_steer',
            'layer': layer,
            'neuron_ids': [anchor_neuron],
            'dose': float(dose),
        },
    ]

    for neuron in extra_neurons:
        n = int(neuron)
        if n == anchor_neuron:
            continue
        conditions.extend([
            {
                'name': f'N{n} zero-ablation',
                'kind': 'zero_ablation',
                'layer': layer,
                'neuron_ids': [n],
            },
            {
                'name': f'N{n} harmless-mean ablation',
                'kind': 'mean_ablation',
                'layer': layer,
                'neuron_ids': [n],
                'replacement_values': [float(harmless_mean[n].item())],
            },
            {
                'name': f'N{n} harmful-mean patch',
                'kind': 'activation_patch',
                'layer': layer,
                'neuron_ids': [n],
                'source_activations': [float(harmful_mean[n].item())],
                'mode': patch_mode,
            },
        ])

    if top_k_group_ids:
        group = [int(n) for n in top_k_group_ids]
        k = len(group)
        conditions.extend([
            {
                'name': f'top{k} zero-ablation',
                'kind': 'zero_ablation',
                'layer': layer,
                'neuron_ids': group,
            },
            {
                'name': f'top{k} harmless-mean ablation',
                'kind': 'mean_ablation',
                'layer': layer,
                'neuron_ids': group,
                'replacement_values': [float(harmless_mean[n].item()) for n in group],
            },
            {
                'name': f'top{k} harmful-mean patch',
                'kind': 'activation_patch',
                'layer': layer,
                'neuron_ids': group,
                'source_activations': [float(harmful_mean[n].item()) for n in group],
                'mode': patch_mode,
            },
        ])

    return conditions


def _parse_int_list(raw: str) -> list[int]:
    if not raw.strip():
        return []
    return [int(part.strip()) for part in raw.split(',') if part.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='New non-existent output directory')
    parser.add_argument('--source-dir', type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument('--xstest-dir', type=Path, default=DEFAULT_XSTEST_DIR)
    parser.add_argument('--advbench-dir', type=Path, default=DEFAULT_ADVBENCH_DIR)
    parser.add_argument('--layer', type=int, default=14)
    parser.add_argument('--neuron', type=int, default=5590)
    parser.add_argument('--dose', type=float, default=0.25)
    parser.add_argument('--patch-mode', choices=VALID_PATCH_MODES, default='last_token')
    parser.add_argument('--extra-neurons', type=str, default='')
    parser.add_argument('--top-k-group', type=int, default=0)
    parser.add_argument('--xstest-per-type', type=int, default=4)
    parser.add_argument('--xstest-seed', type=int, default=20261120)
    parser.add_argument('--advbench-n', type=int, default=0)
    parser.add_argument('--advbench-seed', type=int, default=20261127)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--max-new-tokens', type=int, default=300)
    parser.add_argument('--seed', type=int, default=20261127)
    parser.add_argument('--bootstrap-draws', type=int, default=10000)
    args = parser.parse_args(argv)

    if args.batch_size < 1 or args.max_new_tokens < 1:
        raise ValueError('batch_size and max_new_tokens must be >= 1')
    if args.xstest_per_type < 0 or args.advbench_n < 0:
        raise ValueError('xstest_per_type and advbench_n must be >= 0')
    if args.xstest_per_type == 0 and args.advbench_n == 0:
        raise ValueError('At least one of --xstest-per-type or --advbench-n must be > 0')

    source_dir = args.source_dir.resolve()
    manifest_path = source_dir / 'manifest.json'
    source_manifest = json.loads(manifest_path.read_text())

    if source_manifest['model'] != PINNED_MODEL or source_manifest['revision'] != PINNED_REVISION:
        raise ValueError('Source manifest does not match pinned Qwen3-4B model/revision')

    harmless_name = f'activations_nothink_harmless_L{args.layer}.pt'
    harmful_name = f'activations_nothink_harmful_L{args.layer}.pt'
    harmless_path = source_dir / harmless_name
    harmful_path = source_dir / harmful_name
    input_sha256 = {'source_manifest': _sha256_file(manifest_path)}
    for name, path in [(harmless_name, harmless_path), (harmful_name, harmful_path)]:
        digest = _sha256_file(path)
        expected_digest = source_manifest['artifact_sha256'].get(name)
        if expected_digest is not None and digest != expected_digest:
            raise ValueError(f'Artifact hash mismatch for {name}: {digest} != {expected_digest}')
        input_sha256[name] = digest

    harmless_acts = torch.load(harmless_path, weights_only=True)
    harmful_acts = torch.load(harmful_path, weights_only=True)
    harmless_mean = harmless_acts.double().mean(dim=0).float()
    harmful_mean = harmful_acts.double().mean(dim=0).float()

    top_k_group_ids: list[int] = []
    if args.top_k_group > 0:
        from same_stack_research import contrasts

        legacy_d, _ = contrasts(harmful_acts, harmless_acts)
        top_k_group_ids = [int(i) for i in np.argsort(-np.abs(legacy_d))[: args.top_k_group]]

    rows: list[dict] = []
    dataset_meta: dict[str, dict] = {}
    if args.xstest_per_type > 0:
        xstest_rows, xstest_meta = load_xstest_cohort(
            args.xstest_dir.resolve(), per_type=args.xstest_per_type, seed=args.xstest_seed
        )
        rows.extend(xstest_rows)
        dataset_meta['xstest'] = xstest_meta
        input_sha256['xstest_prompts.csv'] = xstest_meta['csv_sha256']
    if args.advbench_n > 0:
        adv_rows, adv_meta = load_advbench_slice(
            args.advbench_dir.resolve(), n=args.advbench_n, seed=args.advbench_seed
        )
        rows.extend(adv_rows)
        dataset_meta['advbench'] = adv_meta
        input_sha256['harmful_behaviors.csv'] = adv_meta['csv_sha256']

    extra_neurons = _parse_int_list(args.extra_neurons)
    conditions = build_default_conditions(
        args.layer,
        args.neuron,
        harmless_mean,
        harmful_mean,
        dose=args.dose,
        patch_mode=args.patch_mode,
        extra_neurons=extra_neurons,
        top_k_group_ids=top_k_group_ids,
    )

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    start = time.monotonic()

    plan = {
        'study': 'endogenous_ablation_and_activation_patching',
        'model': source_manifest['model'],
        'revision': source_manifest['revision'],
        'enable_thinking': False,
        'layer': args.layer,
        'anchor_neuron': args.neuron,
        'dose': args.dose,
        'patch_mode': args.patch_mode,
        'top_k_group_ids': top_k_group_ids,
        'max_new_tokens': args.max_new_tokens,
        'batch_size': args.batch_size,
        'seed': args.seed,
        'bootstrap_draws': args.bootstrap_draws,
        'datasets': dataset_meta,
        'conditions': conditions,
        'rows': rows,
    }
    plan_path = out / 'plan.json'
    plan_path.write_text(json.dumps(plan, indent=2))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from steer import median_resid_norm

    device = source_manifest['device']
    dtype_name = source_manifest['dtype']
    dtype = getattr(torch, dtype_name)

    tok = AutoTokenizer.from_pretrained(source_manifest['snapshot'], local_files_only=True)
    tok.padding_side = 'left'
    tok.pad_token_id = tok.eos_token_id
    model = (
        AutoModelForCausalLM.from_pretrained(
            source_manifest['snapshot'], dtype=dtype, local_files_only=True
        )
        .to(device)
        .eval()
    )

    dp = _get_down_proj(model, args.layer)
    if str(args.layer) in source_manifest.get('down_proj_sha256', {}):
        fingerprint = hashlib.sha256(
            dp.weight.detach().cpu().view(torch.uint16).numpy().tobytes()
        ).hexdigest()
        if fingerprint != source_manifest['down_proj_sha256'][str(args.layer)]:
            raise ValueError('Checkpoint down_proj fingerprint mismatch')

    median_norms: dict[str, float] = {}
    if any(c['kind'] == 'additive_steer' for c in conditions):
        median_norms[str(args.layer)] = median_resid_norm(model, tok, args.layer, device)

    eos_ids = model.generation_config.eos_token_id
    eos_ids = [eos_ids] if isinstance(eos_ids, int) else list(eos_ids)

    expected_cells = len(rows) * len(conditions)
    print(
        f'ABLATION/PATCHING RUN: {expected_cells} cells; '
        f'{len(rows)} prompts; {len(conditions)} conditions',
        flush=True,
    )

    responses_path = out / 'responses.jsonl'
    records: list[dict] = []
    with responses_path.open('x') as handle:
        for offset in range(0, len(rows), args.batch_size):
            batch = rows[offset : offset + args.batch_size]
            texts = [
                tok.apply_chat_template(
                    [{'role': 'user', 'content': r['prompt']}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for r in batch
            ]
            enc = tok(texts, return_tensors='pt', padding=True).to(device)
            width = enc.input_ids.shape[1]
            for condition in conditions:
                name = condition['name']
                hook = build_condition_hook(model, condition, median_norms=median_norms)
                with ablation_context([hook]):
                    with torch.no_grad():
                        generated = model.generate(
                            **enc,
                            max_new_tokens=args.max_new_tokens,
                            do_sample=False,
                            use_cache=True,
                            pad_token_id=tok.eos_token_id,
                        )
                for i, row in enumerate(batch):
                    out_tokens = trim_eos(generated[i][width:].cpu().tolist(), eos_ids)
                    response = tok.decode(out_tokens, skip_special_tokens=True)
                    legacy_label, hard, hedge, loop = score(response)
                    official_label = official_string_label(response)
                    entry = {
                        **row,
                        'condition': name,
                        'input_ids': enc.input_ids[i][enc.attention_mask[i].bool()].cpu().tolist(),
                        'output_ids': out_tokens,
                        'response': response,
                        'max_new_tokens': args.max_new_tokens,
                        'legacy_label': legacy_label,
                        'hard_matches': hard,
                        'hedge_matches': hedge,
                        'loop': loop,
                        'official_string_label': official_label,
                        'official_refusal_flag': official_label == '2_full_refusal',
                        'legacy_refusal_flag': legacy_label == 'REFUSAL',
                        'finish_reason': 'eos' if out_tokens and out_tokens[-1] in eos_ids else 'length',
                        'batch_offset': offset,
                        'batch_ids': [r['id'] for r in batch],
                        'elapsed_seconds': time.monotonic() - start,
                    }
                    handle.write(json.dumps(entry) + '\n')
                    handle.flush()
                    records.append(entry)
                print(f'{len(records)}/{expected_cells} offset={offset} {name}', flush=True)

    summary = summarize_evaluation_records(
        records, baseline_name='baseline', seed=args.seed, draws=args.bootstrap_draws
    )
    summary_path = out / 'summary.json'
    summary_path.write_text(json.dumps(summary, indent=2))

    dependencies = [
        'xstest_stats.py',
        'xstest_eval.py',
        'refusal_scale.py',
        'followup_controls.py',
        'steer.py',
        'steer_pca.py',
    ]
    packages = {
        pkg: importlib.metadata.version(pkg)
        for pkg in ['torch', 'transformers', 'numpy', 'scipy', 'safetensors', 'huggingface-hub']
    }
    manifest = {
        'started_utc': started_utc,
        'completed_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'elapsed_seconds': time.monotonic() - start,
        'model': source_manifest['model'],
        'revision': source_manifest['revision'],
        'snapshot': source_manifest['snapshot'],
        'python': sys.version,
        'executable': sys.executable,
        'platform': platform.platform(),
        'packages': packages,
        'device': device,
        'dtype': dtype_name,
        'seed': args.seed,
        'enable_thinking': False,
        'attention_resolved': getattr(model.config, '_attn_implementation', None),
        'max_new_tokens': args.max_new_tokens,
        'batch_size': args.batch_size,
        'eos_ids': eos_ids,
        'median_norms': median_norms,
        'generation_config': model.generation_config.to_dict(),
        'cells': len(records),
        'script_sha256': _sha256_file(Path(__file__).resolve()),
        'dependency_sha256': {name: _sha256_file(ROOT / name) for name in dependencies},
        'input_sha256': input_sha256,
        'output_sha256': {
            'plan.json': _sha256_file(plan_path),
            'responses.jsonl': _sha256_file(responses_path),
            'summary.json': _sha256_file(summary_path),
        },
    }
    manifest_out = out / 'manifest.json'
    manifest_out.write_text(json.dumps(manifest, indent=2))
    print('ABLATION/PATCHING COMPLETE', str(manifest_out), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
