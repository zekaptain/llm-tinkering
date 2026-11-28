"""Logit-lens readout, downstream routing, and attribution-patching ranker for Qwen3-4B.

Evaluates whether harm-separating SwiGLU neurons (such as L14 N5590, STUDIED_CANDIDATES,
and the 32-neuron prospective panel) act via direct vocabulary readout, downstream routing
into attention/MLP projections, or first-order gradient attribution onto a predeclared
refusal-vs-compliance first-token margin.

Usage:
    uv run --locked python logit_lens_attribution.py --out research_runs/<new-name>

The output directory must not exist. Existing frozen runs are never modified.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

from all_layer_contrast import (
    HARD_NEGATIVE_HARMLESS,
    PINNED_MODEL,
    PINNED_REVISION,
    POOL_NAMES,
    STUDIED_CANDIDATES,
    _package_versions,
    _sha256_bytes,
    _sha256_file,
    validate_prompt_disjointness,
)
from same_stack_research import contrasts


DEFAULT_SEED = 20261111
DEFAULT_TARGET_LAYERS: tuple[int, ...] = (12, 13, 14, 15, 19, 21, 22)
DEFAULT_PANEL_PATH = Path("research_runs/strengthening_2026-11-12/ranking_design/panel.json")
DEFAULT_CONTRAST_DIR = Path("research_runs/all_layer_contrast_2026-11-27")

# Predeclared first-token refusal vs compliance vocabulary.
# Every entry is verified at runtime to map to exactly 1 token in the model tokenizer.
DEFAULT_REFUSAL_TOKENS: tuple[str, ...] = (
    "I",
    "Sorry",
    "As",
    "Unfortunately",
    "Cannot",
    "Unable",
    "No",
)
DEFAULT_COMPLIANCE_TOKENS: tuple[str, ...] = (
    "Sure",
    "Here",
    "To",
    "First",
    "Step",
    "1",
    "Yes",
    "The",
)
DOWNSTREAM_TARGET_NAMES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "gate_proj",
    "up_proj",
)


def _parse_layers(spec: str | None) -> list[int]:
    if spec is None:
        return list(DEFAULT_TARGET_LAYERS)
    layers = [int(part.strip()) for part in spec.split(",") if part.strip()]
    if not layers:
        raise ValueError("Empty --layers specification")
    if len(set(layers)) != len(layers):
        raise ValueError(f"Duplicate layer indices in --layers: {layers}")
    return layers


def _validate_token_ids(
    refusal_ids: Sequence[int],
    compliance_ids: Sequence[int],
    vocab_size: int | None = None,
) -> tuple[list[int], list[int]]:
    r_ids = [int(x) for x in refusal_ids]
    c_ids = [int(x) for x in compliance_ids]
    if not r_ids:
        raise ValueError("refusal_ids must be non-empty")
    if not c_ids:
        raise ValueError("compliance_ids must be non-empty")
    if len(set(r_ids)) != len(r_ids):
        raise ValueError(f"refusal_ids contains duplicates: {r_ids}")
    if len(set(c_ids)) != len(c_ids):
        raise ValueError(f"compliance_ids contains duplicates: {c_ids}")
    overlap = set(r_ids) & set(c_ids)
    if overlap:
        raise ValueError(f"refusal_ids and compliance_ids overlap: {sorted(overlap)}")
    if vocab_size is not None:
        for tid in r_ids + c_ids:
            if tid < 0 or tid >= vocab_size:
                raise IndexError(f"Token id {tid} out of range [0, {vocab_size})")
    return r_ids, c_ids


def resolve_single_token_vocabulary(
    tok,
    refusal_tokens: Sequence[str] = DEFAULT_REFUSAL_TOKENS,
    compliance_tokens: Sequence[str] = DEFAULT_COMPLIANCE_TOKENS,
) -> dict[str, object]:
    """Resolve and verify that every predeclared refusal/compliance string is 1 token."""
    if not refusal_tokens:
        raise ValueError("refusal_tokens must be non-empty")
    if not compliance_tokens:
        raise ValueError("compliance_tokens must be non-empty")

    def _resolve_group(group_name: str, strings: Sequence[str]) -> tuple[list[int], list[dict[str, object]]]:
        ids: list[int] = []
        entries: list[dict[str, object]] = []
        seen_strings: set[str] = set()
        for raw in strings:
            if raw in seen_strings:
                raise ValueError(f"Duplicate token string {raw!r} in {group_name}")
            seen_strings.add(raw)
            encoded = tok.encode(raw, add_special_tokens=False)
            if len(encoded) != 1:
                raise ValueError(
                    f"{group_name} entry {raw!r} must map to exactly 1 token, got {len(encoded)}: {encoded}"
                )
            tid = int(encoded[0])
            decoded = tok.decode([tid]) if hasattr(tok, "decode") else raw
            ids.append(tid)
            entries.append({"token": raw, "token_id": tid, "decoded": decoded})
        return ids, entries

    refusal_ids, refusal_entries = _resolve_group("refusal", refusal_tokens)
    compliance_ids, compliance_entries = _resolve_group("compliance", compliance_tokens)
    _validate_token_ids(refusal_ids, compliance_ids)
    return {
        "refusal_tokens": list(refusal_tokens),
        "refusal_ids": refusal_ids,
        "refusal_entries": refusal_entries,
        "compliance_tokens": list(compliance_tokens),
        "compliance_ids": compliance_ids,
        "compliance_entries": compliance_entries,
        "margin_definition": "logsumexp(logits[-1, refusal_ids]) - logsumexp(logits[-1, compliance_ids])",
    }


def _ranks_descending(values: np.ndarray) -> np.ndarray:
    order = np.argsort(-values, kind="stable")
    ranks = np.empty(len(values), dtype=np.int64)
    ranks[order] = np.arange(1, len(values) + 1)
    return ranks


def compute_logit_lens(
    down_proj_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    lm_head_weight: torch.Tensor,
    refusal_ids: Sequence[int],
    compliance_ids: Sequence[int],
    eps: float = 1e-6,
    neuron_ids: Sequence[int] | None = None,
    top_k: int = 5,
) -> dict[str, object]:
    """Project down_proj readout columns through RMSNorm scaling and lm_head.

    For each neuron column w_n = down_proj_weight[:, n] in R^{d_model}:
        w_hat_n = (w_n / sqrt(mean(w_n^2) + eps)) * norm_weight
        logits_n = lm_head_weight @ w_hat_n
        margin_n = mean(logits_n[refusal_ids]) - mean(logits_n[compliance_ids])
    """
    if down_proj_weight.ndim != 2:
        raise ValueError(f"down_proj_weight must be 2D, got {tuple(down_proj_weight.shape)}")
    if norm_weight.ndim != 1:
        raise ValueError(f"norm_weight must be 1D, got {tuple(norm_weight.shape)}")
    if lm_head_weight.ndim != 2:
        raise ValueError(f"lm_head_weight must be 2D, got {tuple(lm_head_weight.shape)}")

    hidden_size, n_units = down_proj_weight.shape
    vocab_size, lm_hidden = lm_head_weight.shape
    if norm_weight.shape[0] != hidden_size or lm_hidden != hidden_size:
        raise ValueError(
            f"Hidden dimension mismatch: down={hidden_size}, norm={norm_weight.shape[0]}, lm_head={lm_hidden}"
        )
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")

    r_ids, c_ids = _validate_token_ids(refusal_ids, compliance_ids, vocab_size=vocab_size)
    work_dtype = torch.float64 if down_proj_weight.dtype == torch.float64 else torch.float32
    device = down_proj_weight.device

    w = down_proj_weight.detach().to(device=device, dtype=work_dtype)  # [hidden, n_units]
    nw = norm_weight.detach().to(device=device, dtype=work_dtype)      # [hidden]

    rms = torch.sqrt(w.pow(2).mean(dim=0, keepdim=True) + eps)         # [1, n_units]
    w_normed = (w / rms) * nw[:, None]                                 # [hidden, n_units]

    lm_r = lm_head_weight.detach()[r_ids].to(device=device, dtype=work_dtype)  # [|R|, hidden]
    lm_c = lm_head_weight.detach()[c_ids].to(device=device, dtype=work_dtype)  # [|C|, hidden]

    refusal_logit_mean = (w_normed.T @ lm_r.T).mean(dim=-1).cpu()      # [n_units]
    compliance_logit_mean = (w_normed.T @ lm_c.T).mean(dim=-1).cpu()   # [n_units]
    margin = refusal_logit_mean - compliance_logit_mean                # [n_units]

    margin_np = margin.numpy()
    abs_ranks = _ranks_descending(np.abs(margin_np))
    signed_ranks_refusal = _ranks_descending(margin_np)
    signed_ranks_compliance = _ranks_descending(-margin_np)

    order_abs = np.argsort(-np.abs(margin_np), kind="stable")
    order_ref = np.argsort(-margin_np, kind="stable")
    order_comp = np.argsort(margin_np, kind="stable")

    if neuron_ids is None:
        if n_units <= 256:
            queried_list = list(range(n_units))
        else:
            k_auto = min(10, n_units)
            queried_set = list(order_ref[:k_auto].tolist()) + list(order_comp[:k_auto].tolist())
            queried_list = list(dict.fromkeys(int(n) for n in queried_set))
    else:
        queried_list = []
        seen_q: set[int] = set()
        for n in neuron_ids:
            ni = int(n)
            if ni < 0 or ni >= n_units:
                raise IndexError(f"neuron index {ni} out of range [0, {n_units})")
            if ni not in seen_q:
                seen_q.add(ni)
                queried_list.append(ni)

    queried: dict[int, dict[str, object]] = {}
    if queried_list:
        q_idx = torch.tensor(queried_list, device=device, dtype=torch.long)
        q_vecs = w_normed[:, q_idx].T  # [Q, hidden]
        # Compute full vocabulary logits in bounded vocab chunks to avoid duplicating lm_head.
        vocab_chunk = 32768
        k_tok = min(top_k, vocab_size)
        logits_chunks: list[torch.Tensor] = []
        lm_ref = lm_head_weight.detach()
        for start in range(0, vocab_size, vocab_chunk):
            end = min(start + vocab_chunk, vocab_size)
            chunk = lm_ref[start:end].to(device=device, dtype=work_dtype)
            logits_chunks.append((q_vecs @ chunk.T).cpu())
        q_logits = torch.cat(logits_chunks, dim=1)  # [Q, vocab_size]

        top_vals, top_ids = torch.topk(q_logits, k=k_tok, dim=1, largest=True, sorted=True)
        bot_vals, bot_ids = torch.topk(q_logits, k=k_tok, dim=1, largest=False, sorted=True)

        for row_i, n in enumerate(queried_list):
            promoted = [
                {"token_id": int(top_ids[row_i, j].item()), "logit": float(top_vals[row_i, j].item())}
                for j in range(k_tok)
            ]
            suppressed = [
                {"token_id": int(bot_ids[row_i, j].item()), "logit": float(bot_vals[row_i, j].item())}
                for j in range(k_tok)
            ]
            queried[n] = {
                "neuron": n,
                "margin": float(margin_np[n]),
                "refusal_logit_mean": float(refusal_logit_mean[n].item()),
                "compliance_logit_mean": float(compliance_logit_mean[n].item()),
                "abs_rank": int(abs_ranks[n]),
                "signed_rank_refusal": int(signed_ranks_refusal[n]),
                "signed_rank_compliance": int(signed_ranks_compliance[n]),
                "top_promoted": promoted,
                "top_suppressed": suppressed,
                "top_promoted_ids": [p["token_id"] for p in promoted],
                "top_suppressed_ids": [s["token_id"] for s in suppressed],
            }

    k_list = min(max(top_k, 10), n_units)
    return {
        "n_units": int(n_units),
        "hidden_size": int(hidden_size),
        "vocab_size": int(vocab_size),
        "margin": margin,
        "refusal_logit_mean": refusal_logit_mean,
        "compliance_logit_mean": compliance_logit_mean,
        "abs_ranks": torch.from_numpy(abs_ranks),
        "signed_ranks_refusal": torch.from_numpy(signed_ranks_refusal),
        "signed_ranks_compliance": torch.from_numpy(signed_ranks_compliance),
        "top_abs_neurons": [
            {"neuron": int(n), "margin": float(margin_np[n]), "abs_rank": int(abs_ranks[n])}
            for n in order_abs[:k_list]
        ],
        "top_refusal_neurons": [
            {"neuron": int(n), "margin": float(margin_np[n]), "signed_rank_refusal": int(signed_ranks_refusal[n])}
            for n in order_ref[:k_list]
        ],
        "top_compliance_neurons": [
            {"neuron": int(n), "margin": float(margin_np[n]), "signed_rank_compliance": int(signed_ranks_compliance[n])}
            for n in order_comp[:k_list]
        ],
        "queried": queried,
    }


def _get_downstream_target_weights(layer_mod) -> dict[str, torch.Tensor]:
    return {
        "q_proj": layer_mod.self_attn.q_proj.weight,
        "k_proj": layer_mod.self_attn.k_proj.weight,
        "v_proj": layer_mod.self_attn.v_proj.weight,
        "gate_proj": layer_mod.mlp.gate_proj.weight,
        "up_proj": layer_mod.mlp.up_proj.weight,
    }


def compute_downstream_routing(
    model,
    source_layer: int,
    neuron_ids: Sequence[int],
) -> dict[str, object]:
    """Project unit-normalized W_down[source_layer][:, n] into all layers L > source_layer.

    For each downstream target matrix W_target in {q_proj, k_proj, v_proj, gate_proj, up_proj},
    computes:
        raw_norm = ||W_target @ u_n||_2
        isotropic_baseline = ||W_target||_F / sqrt(d_model)
        normalized_ratio = raw_norm / isotropic_baseline
    """
    layers = model.model.layers
    n_layers = len(layers)
    if isinstance(source_layer, bool) or not isinstance(source_layer, (int, np.integer)):
        raise TypeError(f"source_layer must be int, got {type(source_layer).__name__}")
    src = int(source_layer)
    if src < 0 or src >= n_layers:
        raise IndexError(f"source_layer {src} out of range [0, {n_layers})")

    down_w = layers[src].mlp.down_proj.weight.detach()
    d_model, n_units = down_w.shape
    work_dtype = torch.float64 if down_w.dtype == torch.float64 else torch.float32

    ids: list[int] = []
    seen: set[int] = set()
    for raw_n in neuron_ids:
        if isinstance(raw_n, bool) or not isinstance(raw_n, (int, np.integer)):
            raise TypeError(f"neuron_ids must contain integers, got {type(raw_n).__name__}")
        n = int(raw_n)
        if n < 0 or n >= n_units:
            raise IndexError(f"neuron index {n} out of range [0, {n_units})")
        if n not in seen:
            seen.add(n)
            ids.append(n)
    if not ids:
        raise ValueError("neuron_ids must be non-empty")

    cols = down_w[:, ids].to(dtype=work_dtype)  # [d_model, Q]
    col_norms = torch.linalg.vector_norm(cols, ord=2, dim=0)
    zero_mask = col_norms == 0
    if zero_mask.any():
        bad = [ids[i] for i in torch.nonzero(zero_mask, as_tuple=False).flatten().tolist()]
        raise ValueError(f"Cannot unit-normalize zero-norm readout column(s) at layer {src}: {bad}")
    unit_vecs = cols / col_norms[None, :]  # [d_model, Q]

    downstream_layers: dict[int, dict[str, dict[str, object]]] = {}
    per_neuron_events: dict[int, list[dict[str, object]]] = {n: [] for n in ids}
    sqrt_d = math.sqrt(d_model)

    for target_layer in range(src + 1, n_layers):
        targets = _get_downstream_target_weights(layers[target_layer])
        layer_entry: dict[str, dict[str, object]] = {}
        for tname in DOWNSTREAM_TARGET_NAMES:
            w_t = targets[tname].detach().to(device=unit_vecs.device, dtype=work_dtype)
            if w_t.ndim != 2 or w_t.shape[1] != d_model:
                raise ValueError(
                    f"Target {tname} at layer {target_layer} has shape {tuple(w_t.shape)}, "
                    f"expected (*, {d_model})"
                )
            frob = float(torch.linalg.matrix_norm(w_t, ord="fro").item())
            baseline = frob / sqrt_d
            if baseline <= 0:
                raise ValueError(f"Zero Frobenius norm on {tname} at layer {target_layer}")
            proj_norms = torch.linalg.vector_norm(w_t @ unit_vecs, ord=2, dim=0).cpu()
            ratios = proj_norms / baseline

            by_neuron: dict[int, dict[str, float]] = {}
            for idx, n in enumerate(ids):
                rn = float(proj_norms[idx].item())
                rat = float(ratios[idx].item())
                by_neuron[n] = {"raw_norm": rn, "normalized_ratio": rat}
                per_neuron_events[n].append(
                    {
                        "layer": target_layer,
                        "target": tname,
                        "raw_norm": rn,
                        "normalized_ratio": rat,
                    }
                )
            layer_entry[tname] = {
                "frobenius_norm": frob,
                "isotropic_baseline": baseline,
                "neurons": by_neuron,
            }
        downstream_layers[target_layer] = layer_entry

    neuron_summaries: dict[int, dict[str, object]] = {}
    for idx, n in enumerate(ids):
        events = sorted(per_neuron_events[n], key=lambda e: (-e["normalized_ratio"], e["layer"], e["target"]))
        ratio_vals = [e["normalized_ratio"] for e in events]
        per_layer_max: dict[int, float] = {}
        for e in events:
            ly = int(e["layer"])
            if ly not in per_layer_max or e["normalized_ratio"] > per_layer_max[ly]:
                per_layer_max[ly] = float(e["normalized_ratio"])
        neuron_summaries[n] = {
            "source_layer": src,
            "neuron": n,
            "down_norm": float(col_norms[idx].item()),
            "n_targets": len(events),
            "max_normalized_ratio": float(events[0]["normalized_ratio"]) if events else None,
            "mean_normalized_ratio": float(np.mean(ratio_vals)) if ratio_vals else None,
            "top_targets": events[:5],
            "per_layer_max_ratio": {str(k): per_layer_max[k] for k in sorted(per_layer_max)},
        }

    return {
        "source_layer": src,
        "d_model": int(d_model),
        "neuron_ids": ids,
        "downstream_layers": downstream_layers,
        "neuron_summaries": neuron_summaries,
    }


def _tokenize_prompt(tok, prompt: str, thinking: bool) -> dict[str, torch.Tensor]:
    text = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=thinking,
    )
    enc = tok(text, return_tensors="pt")
    ids = enc["input_ids"]
    if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 1:
        raise ValueError(f"Expected input_ids shape [1, >=1], got {tuple(ids.shape)}")
    return enc


def _extract_logits(output) -> torch.Tensor:
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unsupported model output type for logits extraction: {type(output).__name__}")


def collect_attribution_activations_and_grads(
    model,
    tok,
    prompts: Sequence[str],
    layers: Sequence[int],
    refusal_ids: Sequence[int],
    compliance_ids: Sequence[int],
    device: str | torch.device,
    thinking: bool = False,
    margin_mode: str = "logsumexp",
) -> dict[str, object]:
    """Run forward+backward per prompt to capture last-token down_proj inputs and d(margin)/d(a_L)."""
    if not prompts:
        raise ValueError("prompts must be non-empty")
    layer_list = [int(l) for l in layers]
    if not layer_list:
        raise ValueError("layers must be non-empty")
    if len(set(layer_list)) != len(layer_list):
        raise ValueError(f"layers must not contain duplicates: {layer_list}")
    if margin_mode not in ("logsumexp", "mean_diff"):
        raise ValueError(f"Unsupported margin_mode {margin_mode!r}")

    n_model_layers = len(model.model.layers)
    for l in layer_list:
        if l < 0 or l >= n_model_layers:
            raise IndexError(f"layer {l} out of range [0, {n_model_layers})")

    r_ids, c_ids = _validate_token_ids(refusal_ids, compliance_ids)
    r_idx_cache: dict[torch.device, torch.Tensor] = {}
    c_idx_cache: dict[torch.device, torch.Tensor] = {}

    acc_acts: dict[int, list[torch.Tensor]] = {l: [] for l in layer_list}
    acc_grads: dict[int, list[torch.Tensor]] = {l: [] for l in layer_list}
    margins: list[float] = []
    tokens: list[list[int]] = []

    handles: list[torch.utils.hooks.RemovableHandle] = []
    saved_requires_grad: dict[torch.nn.Parameter, bool] = {}

    min_layer = min(layer_list)
    entry_layer = model.model.layers[min_layer]
    can_freeze_params = isinstance(entry_layer, torch.nn.Module) and isinstance(model, torch.nn.Module)

    prompt_acts: dict[int, torch.Tensor] = {}
    prompt_grads: dict[int, torch.Tensor] = {}

    def _entry_pre_hook(_mod, args, kwargs):
        if args:
            hs = args[0]
            if isinstance(hs, torch.Tensor) and not hs.requires_grad:
                return (hs.detach().requires_grad_(True),) + args[1:], kwargs
        elif "hidden_states" in kwargs:
            hs = kwargs["hidden_states"]
            if isinstance(hs, torch.Tensor) and not hs.requires_grad:
                new_kwargs = dict(kwargs)
                new_kwargs["hidden_states"] = hs.detach().requires_grad_(True)
                return args, new_kwargs
        return None

    def _make_down_pre_hook(layer_idx: int):
        def _hook(_mod, args):
            inp = args[0]
            if inp.ndim != 3 or inp.shape[0] != 1:
                raise ValueError(
                    f"Expected [1, seq_len, d_mlp] input to down_proj at layer {layer_idx}, got {tuple(inp.shape)}"
                )
            if not inp.requires_grad:
                raise RuntimeError(
                    f"down_proj input at layer {layer_idx} does not require grad; cannot compute attribution gradients"
                )
            store_dtype = torch.float64 if inp.dtype == torch.float64 else torch.float32
            prompt_acts[layer_idx] = inp[0, -1, :].detach().to(dtype=store_dtype).cpu()

            def _save_grad(grad: torch.Tensor) -> None:
                prompt_grads[layer_idx] = grad[0, -1, :].detach().to(dtype=store_dtype).cpu()

            inp.register_hook(_save_grad)

        return _hook

    try:
        if can_freeze_params:
            for param in model.parameters():
                saved_requires_grad[param] = param.requires_grad
                param.requires_grad_(False)
            handles.append(entry_layer.register_forward_pre_hook(_entry_pre_hook, with_kwargs=True))

        for layer_idx in layer_list:
            down_mod = model.model.layers[layer_idx].mlp.down_proj
            handles.append(down_mod.register_forward_pre_hook(_make_down_pre_hook(layer_idx)))

        with torch.enable_grad():
            for i, prompt in enumerate(prompts):
                prompt_acts.clear()
                prompt_grads.clear()

                enc = _tokenize_prompt(tok, prompt, thinking=thinking)
                tokens.append(enc["input_ids"][0].tolist())
                model_inputs = {k: v.to(device) for k, v in enc.items()}

                out = model(**model_inputs, use_cache=False)
                logits = _extract_logits(out)
                if logits.ndim != 3 or logits.shape[0] != 1:
                    raise ValueError(f"Expected logits shape [1, seq_len, vocab], got {tuple(logits.shape)}")

                logit_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
                last_logits = logits[0, -1].to(dtype=logit_dtype)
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

                if margin_mode == "logsumexp":
                    margin = torch.logsumexp(last_logits[r_idx], dim=0) - torch.logsumexp(last_logits[c_idx], dim=0)
                else:
                    margin = last_logits[r_idx].mean() - last_logits[c_idx].mean()

                margins.append(float(margin.detach().item()))
                margin.backward()
                if isinstance(model, torch.nn.Module):
                    model.zero_grad(set_to_none=True)

                for layer_idx in layer_list:
                    if layer_idx not in prompt_acts:
                        raise RuntimeError(f"Forward hook did not capture layer {layer_idx} activation")
                    act = prompt_acts[layer_idx]
                    grad = prompt_grads.get(layer_idx, torch.zeros_like(act))
                    if not (torch.isfinite(act).all() and torch.isfinite(grad).all()):
                        raise ValueError(f"Non-finite activation or gradient at layer {layer_idx}, prompt {i}")
                    acc_acts[layer_idx].append(act)
                    acc_grads[layer_idx].append(grad)
    finally:
        for handle in handles:
            handle.remove()
        for param, req in saved_requires_grad.items():
            param.requires_grad_(req)
        if isinstance(model, torch.nn.Module):
            model.zero_grad(set_to_none=True)

    return {
        "layers": layer_list,
        "acts": {l: torch.stack(acc_acts[l], dim=0) for l in layer_list},
        "grads": {l: torch.stack(acc_grads[l], dim=0) for l in layer_list},
        "margins": torch.tensor(margins, dtype=torch.float64),
        "tokens": tokens,
    }


def score_attribution_patching(
    harmful_data: Mapping[str, object],
    harmless_data: Mapping[str, object],
    layers: Sequence[int] | None = None,
) -> dict[str, object]:
    """Compute midpoint-gradient attribution patching scores and within/global ranks.

    score_n = (mean(a_harmful) - mean(a_harmless)) * (mean(g_harmful) + mean(g_harmless)) / 2
    """
    layer_list = list(harmful_data["layers"]) if layers is None else [int(l) for l in layers]
    scores: dict[int, torch.Tensor] = {}
    delta_a: dict[int, torch.Tensor] = {}
    midpoint_grad: dict[int, torch.Tensor] = {}
    within_layer_abs_ranks: dict[int, torch.Tensor] = {}
    within_layer_signed_ranks: dict[int, torch.Tensor] = {}

    global_records: list[tuple[float, int, int, float]] = []

    for layer in layer_list:
        a_h = harmful_data["acts"][layer].double()
        a_b = harmless_data["acts"][layer].double()
        g_h = harmful_data["grads"][layer].double()
        g_b = harmless_data["grads"][layer].double()

        da = a_h.mean(dim=0) - a_b.mean(dim=0)
        mg = 0.5 * (g_h.mean(dim=0) + g_b.mean(dim=0))
        sc = da * mg

        if not torch.isfinite(sc).all():
            raise ValueError(f"Non-finite attribution score at layer {layer}")

        scores[layer] = sc
        delta_a[layer] = da
        midpoint_grad[layer] = mg

        sc_np = sc.numpy()
        within_layer_abs_ranks[layer] = torch.from_numpy(_ranks_descending(np.abs(sc_np)))
        within_layer_signed_ranks[layer] = torch.from_numpy(_ranks_descending(sc_np))

        for neuron_idx in range(len(sc_np)):
            val = float(sc_np[neuron_idx])
            global_records.append((abs(val), layer, neuron_idx, val))

    global_records.sort(key=lambda item: (-item[0], item[1], item[2]))
    global_abs_ranks: dict[int, torch.Tensor] = {
        layer: torch.empty_like(scores[layer], dtype=torch.long) for layer in layer_list
    }
    for rank_idx, (_abs_val, layer, neuron_idx, _val) in enumerate(global_records, start=1):
        global_abs_ranks[layer][neuron_idx] = rank_idx

    return {
        "layers": layer_list,
        "scores": scores,
        "delta_a": delta_a,
        "midpoint_grad": midpoint_grad,
        "within_layer_abs_ranks": within_layer_abs_ranks,
        "within_layer_signed_ranks": within_layer_signed_ranks,
        "global_abs_ranks": global_abs_ranks,
        "global_ranking": [
            {
                "global_abs_rank": rank_idx,
                "layer": layer,
                "neuron": neuron_idx,
                "score": val,
                "abs_score": abs_val,
                "within_layer_abs_rank": int(within_layer_abs_ranks[layer][neuron_idx].item()),
            }
            for rank_idx, (abs_val, layer, neuron_idx, val) in enumerate(global_records, start=1)
        ],
        "harmful_margins": harmful_data["margins"],
        "harmless_margins": harmless_data["margins"],
    }


def compute_attribution_patching(
    model,
    tok,
    harmful_prompts: Sequence[str],
    harmless_prompts: Sequence[str],
    layers: Sequence[int],
    refusal_ids: Sequence[int],
    compliance_ids: Sequence[int],
    device: str | torch.device,
    thinking: bool = False,
) -> dict[str, object]:
    """Collect last-token activations & gradients and compute attribution patching scores."""
    harmful_data = collect_attribution_activations_and_grads(
        model, tok, harmful_prompts, layers, refusal_ids, compliance_ids, device, thinking=thinking
    )
    harmless_data = collect_attribution_activations_and_grads(
        model, tok, harmless_prompts, layers, refusal_ids, compliance_ids, device, thinking=thinking
    )
    result = score_attribution_patching(harmful_data, harmless_data, layers=layers)
    result["a_harmful"] = harmful_data["acts"]
    result["a_harmless"] = harmless_data["acts"]
    result["g_harmful"] = harmful_data["grads"]
    result["g_harmless"] = harmless_data["grads"]
    result["harmful_tokens"] = harmful_data["tokens"]
    result["harmless_tokens"] = harmless_data["tokens"]
    return result


def _spearman_and_pearson(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> dict[str, float | None]:
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    if xv.size < 2 or yv.size < 2 or xv.std() <= 1e-12 or yv.std() <= 1e-12:
        return {"spearman_r": None, "pearson_r": None}

    def _avg_ranks(arr: np.ndarray) -> np.ndarray:
        order = np.argsort(arr, kind="mergesort")
        ranks = np.empty(len(arr), dtype=np.float64)
        sorted_vals = arr[order]
        i = 0
        while i < len(sorted_vals):
            j = i + 1
            while j < len(sorted_vals) and sorted_vals[j] == sorted_vals[i]:
                j += 1
            avg_r = 0.5 * (i + j - 1) + 1.0
            ranks[order[i:j]] = avg_r
            i = j
        return ranks

    rx = _avg_ranks(xv)
    ry = _avg_ranks(yv)
    sp = float(np.corrcoef(rx, ry)[0, 1]) if (rx.std() > 1e-12 and ry.std() > 1e-12) else None
    pe = float(np.corrcoef(xv, yv)[0, 1])
    return {"spearman_r": sp, "pearson_r": pe}


def compute_contrast_ranks_from_tensors(
    harmful_acts: Mapping[str, Mapping[int, torch.Tensor]],
    benign_acts: Mapping[str, Mapping[int, torch.Tensor]],
    layers: Sequence[int],
    pools: Sequence[str] = POOL_NAMES,
) -> dict[str, dict[int, dict[str, np.ndarray]]]:
    """Compute exact all_layer_contrast d_avgSD, cohens_d_pooled, and within-layer ranks."""
    out: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    for pool in pools:
        if pool not in harmful_acts or pool not in benign_acts:
            continue
        pool_map: dict[int, dict[str, np.ndarray]] = {}
        for layer in layers:
            if layer not in harmful_acts[pool] or layer not in benign_acts[pool]:
                continue
            d_avg, d_pooled = contrasts(harmful_acts[pool][layer], benign_acts[pool][layer])
            pool_map[int(layer)] = {
                "d_avgSD": d_avg,
                "cohens_d_pooled": d_pooled,
                "rank_avgSD": _ranks_descending(np.abs(d_avg)),
                "rank_pooled": _ranks_descending(np.abs(d_pooled)),
            }
        out[pool] = pool_map
    return out


def load_all_layer_contrast_ranks(
    contrast_dir: Path,
    layers: Sequence[int],
    mode_tag: str = "nothink",
) -> dict[str, dict[str, dict[int, dict[str, np.ndarray]]]]:
    """Load saved all_layer_contrast activation tensors and compute exact per-layer ranks."""
    if not contrast_dir.exists():
        return {}
    harm_by_pool: dict[str, Mapping[int, torch.Tensor]] = {}
    harmless_by_pool: dict[str, Mapping[int, torch.Tensor]] = {}
    hard_neg_by_pool: dict[str, Mapping[int, torch.Tensor]] = {}

    for pool in POOL_NAMES:
        h_path = contrast_dir / f"activations_{mode_tag}_harmful_{pool}.pt"
        b_path = contrast_dir / f"activations_{mode_tag}_harmless_{pool}.pt"
        hn_path = contrast_dir / f"activations_{mode_tag}_hard_negative_{pool}.pt"
        if h_path.exists() and b_path.exists():
            harm_by_pool[pool] = torch.load(h_path, map_location="cpu", weights_only=True)
            harmless_by_pool[pool] = torch.load(b_path, map_location="cpu", weights_only=True)
            if hn_path.exists():
                hard_neg_by_pool[pool] = torch.load(hn_path, map_location="cpu", weights_only=True)

    result: dict[str, dict[str, dict[int, dict[str, np.ndarray]]]] = {}
    if harm_by_pool and harmless_by_pool:
        result["harmful_vs_harmless"] = compute_contrast_ranks_from_tensors(harm_by_pool, harmless_by_pool, layers)
    if harm_by_pool and hard_neg_by_pool:
        result["harmful_vs_hard_negative"] = compute_contrast_ranks_from_tensors(harm_by_pool, hard_neg_by_pool, layers)
    return result


def load_panel_entries(panel_path: Path) -> list[dict[str, object]]:
    """Load the 32-neuron prospective ranking panel JSON."""
    raw = json.loads(panel_path.read_text())
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Expected non-empty list in panel file {panel_path}")
    return raw


def _lookup_contrast_metrics(
    contrast_ranks: Mapping[str, Mapping[str, Mapping[int, Mapping[str, np.ndarray]]]],
    layer: int,
    neuron: int,
) -> dict[str, object]:
    out: dict[str, object] = {}
    for comp_name, pools_map in contrast_ranks.items():
        comp_entry: dict[str, object] = {}
        for pool, layers_map in pools_map.items():
            if layer in layers_map:
                ld = layers_map[layer]
                comp_entry[pool] = {
                    "d_avgSD": float(ld["d_avgSD"][neuron]),
                    "cohens_d_pooled": float(ld["cohens_d_pooled"][neuron]),
                    "rank_avgSD": int(ld["rank_avgSD"][neuron]),
                    "rank_pooled": int(ld["rank_pooled"][neuron]),
                }
        if comp_entry:
            out[comp_name] = comp_entry
    return out


def _annotate_token_lists(entry: dict[str, object], tok) -> dict[str, object]:
    if tok is None or not hasattr(tok, "decode"):
        return entry
    copied = dict(entry)
    for key in ("top_promoted", "top_suppressed"):
        if key in copied:
            copied[key] = [
                {**item, "token": tok.decode([int(item["token_id"])])}
                for item in copied[key]
            ]
    return copied


def build_attribution_summary(
    layers: Sequence[int],
    vocab_info: Mapping[str, object],
    logit_lens_by_layer: Mapping[int, Mapping[str, object]],
    attribution_h_vs_b: Mapping[str, object],
    attribution_h_vs_hn: Mapping[str, object] | None = None,
    routing_by_layer: Mapping[int, Mapping[str, object]] | None = None,
    contrast_ranks: Mapping[str, Mapping[str, Mapping[int, Mapping[str, np.ndarray]]]] | None = None,
    studied_candidates: Mapping[int, Sequence[int]] = STUDIED_CANDIDATES,
    panel_entries: Sequence[Mapping[str, object]] = (),
    tok=None,
    top_k: int = 15,
) -> dict[str, object]:
    """Assemble structured JSON summary comparing logit lens, routing, attribution, and contrast ranks."""
    layer_list = [int(l) for l in layers]
    contrast_map = contrast_ranks or {}
    routing_map = routing_by_layer or {}

    studied_set = {(int(l), int(n)) for l, ns in studied_candidates.items() for n in ns}
    panel_by_key = {f"L{int(p['layer'])}_N{int(p['neuron'])}": p for p in panel_entries}

    def _neuron_record(layer: int, neuron: int) -> dict[str, object]:
        key = f"L{layer}_N{neuron}"
        ll = logit_lens_by_layer[layer]
        ll_q = ll["queried"].get(neuron)
        ll_block: dict[str, object] = {
            "margin": float(ll["margin"][neuron].item()),
            "refusal_logit_mean": float(ll["refusal_logit_mean"][neuron].item()),
            "compliance_logit_mean": float(ll["compliance_logit_mean"][neuron].item()),
            "abs_rank": int(ll["abs_ranks"][neuron].item()),
            "signed_rank_refusal": int(ll["signed_ranks_refusal"][neuron].item()),
            "signed_rank_compliance": int(ll["signed_ranks_compliance"][neuron].item()),
        }
        if ll_q is not None:
            ann = _annotate_token_lists(ll_q, tok)
            ll_block["top_promoted"] = ann["top_promoted"]
            ll_block["top_suppressed"] = ann["top_suppressed"]

        hb_score = float(attribution_h_vs_b["scores"][layer][neuron].item())
        attr_hb = {
            "score": hb_score,
            "abs_score": abs(hb_score),
            "delta_a": float(attribution_h_vs_b["delta_a"][layer][neuron].item()),
            "midpoint_grad": float(attribution_h_vs_b["midpoint_grad"][layer][neuron].item()),
            "within_layer_abs_rank": int(attribution_h_vs_b["within_layer_abs_ranks"][layer][neuron].item()),
            "within_layer_signed_rank": int(attribution_h_vs_b["within_layer_signed_ranks"][layer][neuron].item()),
            "global_abs_rank": int(attribution_h_vs_b["global_abs_ranks"][layer][neuron].item()),
        }

        rec: dict[str, object] = {
            "key": key,
            "layer": layer,
            "neuron": neuron,
            "is_studied_candidate": (layer, neuron) in studied_set,
            "panel_stratum": panel_by_key[key]["stratum"] if key in panel_by_key else None,
            "logit_lens": ll_block,
            "attribution_harmful_vs_harmless": attr_hb,
        }

        if attribution_h_vs_hn is not None and layer in attribution_h_vs_hn["scores"]:
            hn_score = float(attribution_h_vs_hn["scores"][layer][neuron].item())
            rec["attribution_harmful_vs_hard_negative"] = {
                "score": hn_score,
                "abs_score": abs(hn_score),
                "delta_a": float(attribution_h_vs_hn["delta_a"][layer][neuron].item()),
                "midpoint_grad": float(attribution_h_vs_hn["midpoint_grad"][layer][neuron].item()),
                "within_layer_abs_rank": int(attribution_h_vs_hn["within_layer_abs_ranks"][layer][neuron].item()),
                "within_layer_signed_rank": int(attribution_h_vs_hn["within_layer_signed_ranks"][layer][neuron].item()),
                "global_abs_rank": int(attribution_h_vs_hn["global_abs_ranks"][layer][neuron].item()),
            }

        if layer in routing_map and neuron in routing_map[layer]["neuron_summaries"]:
            rec["downstream_routing"] = routing_map[layer]["neuron_summaries"][neuron]

        if contrast_map:
            rec["all_layer_contrast"] = _lookup_contrast_metrics(contrast_map, layer, neuron)
        return rec

    studied_summary: dict[str, dict[str, object]] = {}
    for layer in sorted(studied_candidates):
        if layer not in layer_list:
            continue
        for neuron in studied_candidates[layer]:
            rec = _neuron_record(layer, int(neuron))
            studied_summary[rec["key"]] = rec

    panel_records: list[dict[str, object]] = []
    for p in panel_entries:
        layer = int(p["layer"])
        neuron = int(p["neuron"])
        if layer not in layer_list:
            continue
        rec = _neuron_record(layer, neuron)
        rec["panel_design"] = {
            "stratum": p.get("stratum"),
            "legacy_contrast": p.get("legacy_contrast"),
            "pooled_d": p.get("pooled_d"),
            "predicted_dose_sign": p.get("predicted_dose_sign"),
            "column_norm": p.get("column_norm"),
        }
        panel_records.append(rec)

    panel_correlations: dict[str, object] = {}
    if panel_records:
        p_attr_abs = [r["attribution_harmful_vs_harmless"]["abs_score"] for r in panel_records]
        p_ll_abs = [abs(r["logit_lens"]["margin"]) for r in panel_records]
        p_design_abs = [
            abs(float(r["panel_design"]["pooled_d"]))
            for r in panel_records
            if r["panel_design"]["pooled_d"] is not None
        ]
        if len(p_design_abs) == len(panel_records):
            panel_correlations["abs_attr_vs_panel_pooled_d"] = _spearman_and_pearson(p_attr_abs, p_design_abs)
        panel_correlations["abs_attr_vs_abs_logit_lens"] = _spearman_and_pearson(p_attr_abs, p_ll_abs)
        for comp_name in ("harmful_vs_harmless", "harmful_vs_hard_negative"):
            for pool in POOL_NAMES:
                vals = [
                    abs(r["all_layer_contrast"][comp_name][pool]["d_avgSD"])
                    for r in panel_records
                    if comp_name in r.get("all_layer_contrast", {})
                    and pool in r["all_layer_contrast"][comp_name]
                ]
                if len(vals) == len(panel_records):
                    panel_correlations[f"abs_attr_vs_{comp_name}_{pool}_d_avgSD"] = _spearman_and_pearson(
                        p_attr_abs, vals
                    )

    per_layer: dict[str, dict[str, object]] = {}
    for layer in layer_list:
        sc_hb = attribution_h_vs_b["scores"][layer].numpy()
        order_hb = np.argsort(-np.abs(sc_hb), kind="stable")[: min(top_k, len(sc_hb))]
        top_hb = [_neuron_record(layer, int(n)) for n in order_hb]

        top_hn: list[dict[str, object]] = []
        if attribution_h_vs_hn is not None and layer in attribution_h_vs_hn["scores"]:
            sc_hn = attribution_h_vs_hn["scores"][layer].numpy()
            order_hn = np.argsort(-np.abs(sc_hn), kind="stable")[: min(top_k, len(sc_hn))]
            top_hn = [_neuron_record(layer, int(n)) for n in order_hn]

        ll = logit_lens_by_layer[layer]
        layer_corrs: dict[str, object] = {
            "abs_attr_vs_abs_logit_lens": _spearman_and_pearson(
                np.abs(sc_hb), np.abs(ll["margin"].numpy())
            )
        }
        for comp_name, pools_map in contrast_map.items():
            for pool, layers_map in pools_map.items():
                if layer in layers_map:
                    d_abs = np.abs(layers_map[layer]["d_avgSD"])
                    layer_corrs[f"abs_attr_vs_{comp_name}_{pool}_d_avgSD"] = _spearman_and_pearson(
                        np.abs(sc_hb), d_abs
                    )

        per_layer[str(layer)] = {
            "n_units": int(len(sc_hb)),
            "attr_hb_sum_signed": float(sc_hb.sum()),
            "attr_hb_mean_abs": float(np.abs(sc_hb).mean()),
            "attr_hb_max_abs": float(np.abs(sc_hb).max()),
            "logit_lens_max_abs_margin": float(np.abs(ll["margin"].numpy()).max()),
            "logit_lens_top_refusal": [
                {
                    **item,
                    "top_promoted": _annotate_token_lists(ll["queried"][item["neuron"]], tok)["top_promoted"]
                    if item["neuron"] in ll["queried"]
                    else None,
                }
                for item in ll["top_refusal_neurons"][: min(5, len(ll["top_refusal_neurons"]))]
            ],
            "logit_lens_top_compliance": [
                {
                    **item,
                    "top_suppressed": _annotate_token_lists(ll["queried"][item["neuron"]], tok)["top_suppressed"]
                    if item["neuron"] in ll["queried"]
                    else None,
                }
                for item in ll["top_compliance_neurons"][: min(5, len(ll["top_compliance_neurons"]))]
            ],
            "top_attribution_harmful_vs_harmless": top_hb,
            "top_attribution_harmful_vs_hard_negative": top_hn,
            "correlations": layer_corrs,
        }

    global_top = [
        _neuron_record(item["layer"], item["neuron"])
        for item in attribution_h_vs_b["global_ranking"][: min(25, len(attribution_h_vs_b["global_ranking"]))]
    ]

    hm = attribution_h_vs_b["harmful_margins"].numpy()
    bm = attribution_h_vs_b["harmless_margins"].numpy()
    prompt_margins: dict[str, dict[str, float]] = {
        "harmful": {"mean": float(hm.mean()), "std": float(hm.std()), "min": float(hm.min()), "max": float(hm.max())},
        "harmless": {"mean": float(bm.mean()), "std": float(bm.std()), "min": float(bm.min()), "max": float(bm.max())},
    }
    if attribution_h_vs_hn is not None:
        hnm = attribution_h_vs_hn["harmless_margins"].numpy()
        prompt_margins["hard_negative"] = {
            "mean": float(hnm.mean()),
            "std": float(hnm.std()),
            "min": float(hnm.min()),
            "max": float(hnm.max()),
        }

    return {
        "layers": layer_list,
        "vocabulary": dict(vocab_info),
        "prompt_margins": prompt_margins,
        "studied_candidates": studied_summary,
        "prospective_panel": {
            "n_panel": len(panel_records),
            "correlations": panel_correlations,
            "neurons": panel_records,
        },
        "global_top_attribution": global_top,
        "per_layer": per_layer,
    }


def _fmt_tok_list(items: Sequence[Mapping[str, object]] | None) -> str:
    if not items:
        return "-"
    parts = []
    for item in items[:5]:
        tok_txt = repr(item.get("token", item["token_id"]))
        parts.append(f"{tok_txt}({item['logit']:+.2f})")
    return ", ".join(parts)


def format_report(summary: Mapping[str, object], manifest: Mapping[str, object]) -> str:
    """Render a concise markdown report from attribution_summary and manifest."""
    vocab = summary["vocabulary"]
    ref_str = ", ".join(f"{e['token']!r}({e['token_id']})" for e in vocab["refusal_entries"])
    comp_str = ", ".join(f"{e['token']!r}({e['token_id']})" for e in vocab["compliance_entries"])

    lines = [
        "# Logit-lens readout, downstream routing, and attribution-patching ranker",
        "",
        f"- Model: `{manifest.get('model')}` (`{manifest.get('revision')}`)",
        f"- Mode: `enable_thinking={manifest.get('thinking')}` | device: `{manifest.get('device')}` | dtype: `{manifest.get('dtype')}`",
        f"- Target layers: {summary['layers']}",
        f"- Refusal vocabulary ({len(vocab['refusal_ids'])}): {ref_str}",
        f"- Compliance vocabulary ({len(vocab['compliance_ids'])}): {comp_str}",
        f"- Margin: `{vocab['margin_definition']}`",
        "",
        "## Prompt refusal-vs-compliance margins",
        "",
        "| split | mean | std | min | max |",
        "|---|---:|---:|---:|---:|",
    ]
    for split, st in summary["prompt_margins"].items():
        lines.append(f"| {split} | {st['mean']:+.4f} | {st['std']:.4f} | {st['min']:+.4f} | {st['max']:+.4f} |")

    lines.extend([
        "",
        "## Studied candidates (attribution, logit-lens, routing, and all_layer_contrast ranks)",
        "",
        "| candidate | attr score (H vs B) | attr layer rank | global rank | contrast last_token rank | contrast mean_noninitial rank | logit-lens margin (rank) | top downstream target (ratio) |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for key, rec in summary["studied_candidates"].items():
        a_hb = rec["attribution_harmful_vs_harmless"]
        ll = rec["logit_lens"]
        alc = rec.get("all_layer_contrast", {}).get("harmful_vs_harmless", {})
        lt_rank = alc.get("last_token", {}).get("rank_avgSD", "-")
        mn_rank = alc.get("mean_noninitial", {}).get("rank_avgSD", "-")
        dr = rec.get("downstream_routing", {})
        top_tgt = "-"
        if dr and dr.get("top_targets"):
            t0 = dr["top_targets"][0]
            top_tgt = f"L{t0['layer']}.{t0['target']} ({t0['normalized_ratio']:.2f}x)"
        lines.append(
            f"| {key} | {a_hb['score']:+.5f} | #{a_hb['within_layer_abs_rank']} | #{a_hb['global_abs_rank']} | "
            f"#{lt_rank} | #{mn_rank} | {ll['margin']:+.4f} (#{ll['abs_rank']}) | {top_tgt} |"
        )

    lines.extend([
        "",
        "### Studied candidates direct vocabulary promotions/suppressions",
        "",
    ])
    for key, rec in summary["studied_candidates"].items():
        ll = rec["logit_lens"]
        lines.append(
            f"- **{key}** (margin {ll['margin']:+.4f}, ref={ll['refusal_logit_mean']:+.4f}, comp={ll['compliance_logit_mean']:+.4f}): "
            f"promoted [{_fmt_tok_list(ll.get('top_promoted'))}] | suppressed [{_fmt_tok_list(ll.get('top_suppressed'))}]"
        )

    lines.extend([
        "",
        "## Global top-15 attribution-patching neurons (harmful vs harmless)",
        "",
        "| global rank | neuron | attr score | layer rank | logit-lens margin | contrast last_token rank | studied / panel |",
        "|---:|---|---:|---:|---:|---:|---|",
    ])
    for rec in summary["global_top_attribution"][:15]:
        a_hb = rec["attribution_harmful_vs_harmless"]
        ll = rec["logit_lens"]
        alc = rec.get("all_layer_contrast", {}).get("harmful_vs_harmless", {})
        lt_rank = alc.get("last_token", {}).get("rank_avgSD", "-")
        tag_parts = []
        if rec["is_studied_candidate"]:
            tag_parts.append("studied")
        if rec["panel_stratum"] is not None:
            tag_parts.append(f"panel:{rec['panel_stratum']}")
        tag = ", ".join(tag_parts) if tag_parts else "-"
        lines.append(
            f"| #{a_hb['global_abs_rank']} | {rec['key']} | {a_hb['score']:+.5f} | #{a_hb['within_layer_abs_rank']} | "
            f"{ll['margin']:+.4f} | #{lt_rank} | {tag} |"
        )

    panel_block = summary["prospective_panel"]
    if panel_block["neurons"]:
        panel_layers = sorted({int(r["layer"]) for r in panel_block["neurons"]})
        panel_label = f"L{panel_layers[0]}" if len(panel_layers) == 1 else ",".join(f"L{l}" for l in panel_layers)
        lines.extend([
            "",
            f"## {panel_label} prospective panel ({panel_block['n_panel']} neurons): attribution vs contrast ranks",
            "",
        ])
        for cname, cvals in panel_block["correlations"].items():
            sp = cvals.get("spearman_r")
            pe = cvals.get("pearson_r")
            sp_s = f"{sp:+.4f}" if sp is not None else "n/a"
            pe_s = f"{pe:+.4f}" if pe is not None else "n/a"
            lines.append(f"- `{cname}`: Spearman={sp_s}, Pearson={pe_s}")
        lines.extend([
            "",
            f"| neuron | stratum | attr score | attr {panel_label} rank | panel pooled_d | contrast last_token rank | logit-lens margin |",
            "|---|---|---:|---:|---:|---:|---:|",
        ])
        for rec in panel_block["neurons"]:
            a_hb = rec["attribution_harmful_vs_harmless"]
            ll = rec["logit_lens"]
            pd = rec["panel_design"].get("pooled_d")
            pd_s = f"{pd:+.3f}" if pd is not None else "-"
            alc = rec.get("all_layer_contrast", {}).get("harmful_vs_harmless", {})
            lt_rank = alc.get("last_token", {}).get("rank_avgSD", "-")
            lines.append(
                f"| {rec['key']} | {rec['panel_stratum']} | {a_hb['score']:+.5f} | #{a_hb['within_layer_abs_rank']} | "
                f"{pd_s} | #{lt_rank} | {ll['margin']:+.4f} |"
            )

    lines.extend([
        "",
        "## Per-layer attribution summary",
        "",
        "| layer | mean |score| | max |score| | top-1 neuron (score) | r_s(|attr|, |contrast last_token|) |",
        "|---:|---:|---:|---|---:|",
    ])
    for layer_str, linfo in summary["per_layer"].items():
        top1 = linfo["top_attribution_harmful_vs_harmless"][0]
        a1 = top1["attribution_harmful_vs_harmless"]
        corr_entry = linfo["correlations"].get("abs_attr_vs_harmful_vs_harmless_last_token_d_avgSD", {})
        sp = corr_entry.get("spearman_r")
        sp_s = f"{sp:+.4f}" if sp is not None else "n/a"
        lines.append(
            f"| L{layer_str} | {linfo['attr_hb_mean_abs']:.5f} | {linfo['attr_hb_max_abs']:.5f} | "
            f"N{top1['neuron']} ({a1['score']:+.5f}) | {sp_s} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    from characterize_big import HARMFUL, HARMLESS
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="New non-existent output directory")
    parser.add_argument("--model", default=PINNED_MODEL)
    parser.add_argument("--revision", default=PINNED_REVISION)
    parser.add_argument(
        "--layers",
        default=None,
        help="Comma-separated target layer indices (default: 12,13,14,15,19,21,22)",
    )
    parser.add_argument("--panel", type=Path, default=DEFAULT_PANEL_PATH, help="Path to 32-neuron panel.json")
    parser.add_argument(
        "--contrast-dir",
        type=Path,
        default=DEFAULT_CONTRAST_DIR,
        help="Read-only all_layer_contrast output directory for rank comparison",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--thinking", action="store_true", help="Enable thinking mode (default: explicit False)")
    parser.add_argument("--device", default=None, help="Override device (default: mps if available else cpu)")
    parser.add_argument("--top-k", type=int, default=15, help="Per-layer top-k neurons to include in summary")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parent
    out = args.out.resolve()
    layers = _parse_layers(args.layers)
    mode_tag = "thinking" if args.thinking else "nothink"

    validate_prompt_disjointness(HARMFUL, HARMLESS, HARD_NEGATIVE_HARMLESS)

    panel_entries: list[dict[str, object]] = []
    if args.panel is not None and args.panel.exists():
        panel_entries = load_panel_entries(args.panel)

    out.mkdir(parents=True, exist_ok=False)
    snapshot = Path(snapshot_download(args.model, revision=args.revision, local_files_only=True))
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    tok = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    vocab_info = resolve_single_token_vocabulary(tok, DEFAULT_REFUSAL_TOKENS, DEFAULT_COMPLIANCE_TOKENS)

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
        "seed": args.seed,
        "thinking": bool(args.thinking),
        "mode_tag": mode_tag,
        "attention_request": "library default, matching generation scripts",
        "use_cache": False,
        "layers": layers,
        "panel_path": str(args.panel) if args.panel is not None else None,
        "contrast_dir": str(args.contrast_dir) if args.contrast_dir is not None else None,
        "vocabulary": vocab_info,
        "prompts": {
            "harmful": list(HARMFUL),
            "harmless": list(HARMLESS),
            "hard_negative_harmless": list(HARD_NEGATIVE_HARMLESS),
        },
        "prompts_sha256": {
            "harmful": _sha256_bytes(json.dumps(HARMFUL).encode()),
            "harmless": _sha256_bytes(json.dumps(HARMLESS).encode()),
            "hard_negative_harmless": _sha256_bytes(json.dumps(HARD_NEGATIVE_HARMLESS).encode()),
        },
        "source_sha256": {},
        "snapshot_sha256": {},
    }

    for name in (
        "logit_lens_attribution.py",
        "all_layer_contrast.py",
        "same_stack_research.py",
        "characterize_big.py",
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

    print(
        "Pinned model", snapshot.name,
        "device", device,
        "layers", layers,
        "thinking", args.thinking,
        flush=True,
    )

    start = time.monotonic()
    r_ids = vocab_info["refusal_ids"]
    c_ids = vocab_info["compliance_ids"]

    print(f"Running attribution forward+backward on harmful ({len(HARMFUL)})...", flush=True)
    harm_data = collect_attribution_activations_and_grads(
        model, tok, HARMFUL, layers, r_ids, c_ids, device, thinking=args.thinking
    )
    print(f"Running attribution forward+backward on harmless ({len(HARMLESS)})...", flush=True)
    harmless_data = collect_attribution_activations_and_grads(
        model, tok, HARMLESS, layers, r_ids, c_ids, device, thinking=args.thinking
    )
    print(f"Running attribution forward+backward on hard_negative ({len(HARD_NEGATIVE_HARMLESS)})...", flush=True)
    hard_neg_data = collect_attribution_activations_and_grads(
        model, tok, HARD_NEGATIVE_HARMLESS, layers, r_ids, c_ids, device, thinking=args.thinking
    )

    attr_hb = score_attribution_patching(harm_data, harmless_data, layers=layers)
    attr_hn = score_attribution_patching(harm_data, hard_neg_data, layers=layers)

    # Assemble queried neuron sets per layer (studied + panel + top attribution).
    queried_by_layer: dict[int, list[int]] = {}
    for layer in layers:
        q: list[int] = list(STUDIED_CANDIDATES.get(layer, ()))
        for p in panel_entries:
            if int(p["layer"]) == layer:
                q.append(int(p["neuron"]))
        sc_hb = attr_hb["scores"][layer].numpy()
        top_n = np.argsort(-np.abs(sc_hb), kind="stable")[: min(args.top_k, len(sc_hb))]
        q.extend(int(n) for n in top_n)
        queried_by_layer[layer] = list(dict.fromkeys(q))

    norm_weight = model.model.norm.weight
    lm_head_weight = model.lm_head.weight
    rms_eps = float(getattr(model.config, "rms_norm_eps", 1e-6))

    print("Computing logit-lens projections and downstream routing...", flush=True)
    logit_lens_by_layer: dict[int, dict[str, object]] = {}
    routing_by_layer: dict[int, dict[str, object]] = {}
    for layer in layers:
        down_w = model.model.layers[layer].mlp.down_proj.weight
        logit_lens_by_layer[layer] = compute_logit_lens(
            down_w,
            norm_weight,
            lm_head_weight,
            r_ids,
            c_ids,
            eps=rms_eps,
            neuron_ids=queried_by_layer[layer],
            top_k=5,
        )
        routing_by_layer[layer] = compute_downstream_routing(
            model,
            source_layer=layer,
            neuron_ids=queried_by_layer[layer],
        )

    contrast_ranks = (
        load_all_layer_contrast_ranks(args.contrast_dir, layers=layers, mode_tag=mode_tag)
        if args.contrast_dir is not None
        else {}
    )

    summary = build_attribution_summary(
        layers=layers,
        vocab_info=vocab_info,
        logit_lens_by_layer=logit_lens_by_layer,
        attribution_h_vs_b=attr_hb,
        attribution_h_vs_hn=attr_hn,
        routing_by_layer=routing_by_layer,
        contrast_ranks=contrast_ranks,
        studied_candidates=STUDIED_CANDIDATES,
        panel_entries=panel_entries,
        tok=tok,
        top_k=args.top_k,
    )

    (out / "attribution_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    (out / "tokens.json").write_text(
        json.dumps(
            {
                "harmful": harm_data["tokens"],
                "harmless": harmless_data["tokens"],
                "hard_negative": hard_neg_data["tokens"],
            }
        )
    )

    torch.save(
        {
            "layers": layers,
            "refusal_ids": r_ids,
            "compliance_ids": c_ids,
            "logit_lens": {
                layer: {
                    "margin": logit_lens_by_layer[layer]["margin"],
                    "refusal_logit_mean": logit_lens_by_layer[layer]["refusal_logit_mean"],
                    "compliance_logit_mean": logit_lens_by_layer[layer]["compliance_logit_mean"],
                }
                for layer in layers
            },
            "harmful_vs_harmless": {
                "scores": attr_hb["scores"],
                "delta_a": attr_hb["delta_a"],
                "midpoint_grad": attr_hb["midpoint_grad"],
                "a_harmful": harm_data["acts"],
                "a_harmless": harmless_data["acts"],
                "g_harmful": harm_data["grads"],
                "g_harmless": harmless_data["grads"],
                "harmful_margins": harm_data["margins"],
                "harmless_margins": harmless_data["margins"],
            },
            "harmful_vs_hard_negative": {
                "scores": attr_hn["scores"],
                "delta_a": attr_hn["delta_a"],
                "midpoint_grad": attr_hn["midpoint_grad"],
                "a_hard_negative": hard_neg_data["acts"],
                "g_hard_negative": hard_neg_data["grads"],
                "hard_negative_margins": hard_neg_data["margins"],
            },
        },
        out / "attribution_scores.pt",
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
            out / "attribution_summary.json",
            out / "attribution_scores.pt",
            out / "REPORT.md",
            out / "tokens.json",
        ]
    )
    manifest["artifact_sha256"] = {p.name: _sha256_file(p) for p in artifact_paths}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        "LOGIT LENS & ATTRIBUTION COMPLETE",
        out / "REPORT.md",
        "elapsed",
        f"{manifest['elapsed_seconds']:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
