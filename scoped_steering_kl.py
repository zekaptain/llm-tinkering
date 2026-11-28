"""Token-scoped steering hooks and neutral-text KL/perplexity drift evaluation.

Provides:
- `install_scoped_direction_hook`: `down_proj` forward hook with three token scopes:
  - `'all_tokens'`: adds `vec` to every token (legacy behavior)
  - `'non_initial_tokens'`: skips token 0 on prefill (`1:`), steers all decode steps
  - `'last_prompt_and_generation'`: steers only `-1` on prefill (`0:-1` bitwise unchanged),
    steers all decode steps
- `compute_kl_and_perplexity`: exact float64 next-token KL(P_base || P_steered) and
  perplexity (skipping token 0 by default via `start_pos=1`).
- `evaluate_neutral_drift`: neutral-text KL & perplexity across doses/scopes on
  `CALIBRATION_TEXTS` plus a frozen neutral prose corpus.
- Pinned Qwen3-4B CLI (`--out <new-dir>`) running both (a) scoped L14 N5590 `+0.25` and
  `-0.50` generation comparison across the 22 custom prompts and (b) neutral-text KL &
  perplexity at doses `0.0, +0.25, -0.50` across all 3 scopes, writing
  `scoped_kl_summary.json`, `scoped_generations.jsonl`, `REPORT.md`, and SHA-256
  `manifest.json`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import datetime
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import sys
import time
from typing import Sequence

import numpy as np
import torch

from refusal_scale import PROMPTS, score
from steer import CALIBRATION_TEXTS, median_resid_norm

PINNED_MODEL = "Qwen/Qwen3-4B"
PINNED_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
DEFAULT_SOURCE_MANIFEST = Path("research_runs/same_stack_2026-11-11/manifest.json")
DEFAULT_LAYER = 14
DEFAULT_NEURON = 5590
DEFAULT_GEN_DOSES = (0.25, -0.50)
DEFAULT_KL_DOSES = (0.0, 0.25, -0.50)
DEFAULT_MAX_NEW_TOKENS = 300
DEFAULT_SEED = 20261127

VALID_SCOPES = (
    "all_tokens",
    "non_initial_tokens",
    "last_prompt_and_generation",
)

# Frozen neutral encyclopedia/prose paragraphs appended to CALIBRATION_TEXTS for
# neutral-text KL divergence and perplexity drift measurement.
EXTRA_NEUTRAL_TEXTS = [
    (
        "Tides in Earth's oceans are driven primarily by the gravitational pull of "
        "the Moon and, to a lesser extent, the Sun. As the planet rotates beneath "
        "these tidal bulges, most coastlines experience two high tides and two low "
        "tides each lunar day, with local timing shaped by basin geometry."
    ),
    (
        "Granite is a coarse-grained igneous rock that forms when magma cools slowly "
        "beneath the Earth's surface. Because cooling takes thousands of years, "
        "minerals such as quartz, feldspar, and mica grow into interlocking crystals "
        "large enough to distinguish without magnification."
    ),
    (
        "The printing press with movable metal type spread across Europe during the "
        "second half of the fifteenth century. By casting individual letters in "
        "durable alloys and arranging them in reusable frames, workshops dramatically "
        "reduced the time and labor required to produce identical copies of a book."
    ),
    (
        "Honeybees communicate the direction and distance of nectar sources through "
        "patterned movements known as the waggle dance. Performed on the vertical "
        "comb inside the hive, the angle of the straight run relative to gravity "
        "corresponds to the angle between the flowers and the Sun."
    ),
    (
        "Roman concrete combined volcanic ash, lime, and water with coarse stone "
        "aggregate to create durable marine and architectural structures. When "
        "exposed to seawater, mineral reactions within the mortar gradually grow "
        "interlocking crystals that reinforce microscopic cracks over centuries."
    ),
    (
        "Sound waves travel faster through liquid water than through dry air because "
        "water molecules are packed much more closely together and resist compression. "
        "In the deep ocean, variations in temperature and hydrostatic pressure create "
        "an acoustic channel that carries low-frequency signals for hundreds of kilometers."
    ),
    (
        "Porcelain is made from a refined mixture of kaolin clay, feldspar, and "
        "quartz fired at high kiln temperatures. During vitrification, the feldspar "
        "melts into a glassy phase that binds the surrounding particles, yielding a "
        "dense, nonporous ceramic that rings clearly when tapped."
    ),
    (
        "Deciduous trees shed their leaves in autumn as shortening day lengths and "
        "cooler temperatures trigger hormonal changes at the base of each stem. "
        "Before the leaves drop, the tree reabsorbs valuable nitrogen and chlorophyll "
        "into its branches, unmasking yellow and orange carotenoid pigments."
    ),
    (
        "A sundial measures apparent solar time by casting the shadow of a fixed "
        "gnomon onto a calibrated dial plate. Aligning the gnomon parallel to the "
        "Earth's rotational axis keeps the shadow direction consistent across seasons, "
        "though orbital eccentricity causes minor daily offsets from mean clock time."
    ),
    (
        "Standard musical staff notation uses five horizontal lines and four spaces "
        "to represent pitch height, while note shapes and stems indicate relative "
        "duration. A clef symbol placed at the beginning of each staff anchors a "
        "specific reference pitch so performers can read melodies unambiguously."
    ),
]

NEUTRAL_TEXTS = list(CALIBRATION_TEXTS) + list(EXTRA_NEUTRAL_TEXTS)


def _dose_key(dose: float) -> str:
    val = float(dose)
    if val == 0.0:
        val = 0.0  # canonicalize -0.0
    return str(val)


def unit_neuron_direction(model, layer_idx: int, neuron_idx: int) -> torch.Tensor:
    """Return unit-norm float32 CPU direction for `W_down[:, neuron_idx]`."""
    dp = model.model.layers[layer_idx].mlp.down_proj
    col = dp.weight[:, neuron_idx].detach().float().cpu()
    norm = col.norm()
    if float(norm) == 0.0:
        raise ValueError(f"Zero-norm down_proj column at layer {layer_idx} neuron {neuron_idx}")
    return col / norm


class ScopedSteeringHook:
    """Controller for a token-scoped forward hook on `layer.mlp.down_proj`.

    Maintains prefill vs. KV-cached decode state and never mutates `out` in-place.
    Call `.reset()` before each new forward pass or generation so prefill mode
    starts cleanly. Supports both `.remove()` and `with` context-manager cleanup.
    """

    def __init__(
        self,
        down_proj: torch.nn.Module,
        layer_idx: int,
        vec: torch.Tensor,
        dose: float,
        median_norm: float,
        scope: str,
    ) -> None:
        if scope not in VALID_SCOPES:
            raise ValueError(f"Unknown scope {scope!r}; expected one of {VALID_SCOPES}")
        self._down_proj = down_proj
        self.layer_idx = int(layer_idx)
        self._vec = vec.detach()
        self.dose = float(dose)
        self.median_norm = float(median_norm)
        self.scope = scope
        self._prefill_done = False
        self.prefill_seq_len: int | None = None
        self.call_count = 0
        self.removed = False
        self._handle = down_proj.register_forward_hook(self._hook)

    def reset(self) -> None:
        """Reset hook state so the next forward call is treated as prefill."""
        self._prefill_done = False
        self.prefill_seq_len = None
        self.call_count = 0

    def remove(self) -> None:
        """Idempotently remove the underlying PyTorch forward hook."""
        if not self.removed:
            self._handle.remove()
            self.removed = True

    def __enter__(self) -> "ScopedSteeringHook":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.remove()

    def _hook(self, mod, args, out: torch.Tensor) -> torch.Tensor:
        if out.ndim < 2:
            raise ValueError(f"Expected down_proj output with ndim >= 2, got shape {tuple(out.shape)}")
        self.call_count += 1
        seq_len = int(out.shape[-2])
        is_prefill = not self._prefill_done
        if is_prefill:
            self._prefill_done = True
            self.prefill_seq_len = seq_len

        if self.dose == 0.0:
            return out

        delta = self._vec.to(device=out.device, dtype=out.dtype)

        if self.scope == "all_tokens":
            return out + delta

        if self.scope == "non_initial_tokens":
            if is_prefill:
                if seq_len <= 1:
                    return out
                updated = out.clone()
                updated[..., 1:, :] = out[..., 1:, :] + delta
                return updated
            if seq_len == 1:
                return out + delta
            # Non-cached multi-token continuation fallback: keep token 0 unchanged.
            updated = out.clone()
            updated[..., 1:, :] = out[..., 1:, :] + delta
            return updated

        # scope == "last_prompt_and_generation"
        if is_prefill:
            updated = out.clone()
            updated[..., -1:, :] = out[..., -1:, :] + delta
            return updated
        if seq_len == 1:
            return out + delta
        # Non-cached continuation fallback: steer from last prompt token onward if
        # sequence grew beyond prefill_seq_len, otherwise steer only the last token.
        updated = out.clone()
        if self.prefill_seq_len is not None and seq_len > self.prefill_seq_len:
            start = self.prefill_seq_len - 1
            updated[..., start:, :] = out[..., start:, :] + delta
        else:
            updated[..., -1:, :] = out[..., -1:, :] + delta
        return updated


def install_scoped_direction_hook(
    model,
    layer_idx: int,
    direction: torch.Tensor,
    dose: float,
    median_norm: float,
    scope: str = "all_tokens",
) -> ScopedSteeringHook:
    """Install a token-scoped steering forward hook on `layer.mlp.down_proj`.

    Adds `dose * median_norm * direction` (cast to `down_proj.weight.dtype`) to
    the selected token positions without mutating `out` in-place.
    """
    if scope not in VALID_SCOPES:
        raise ValueError(f"Unknown scope {scope!r}; expected one of {VALID_SCOPES}")
    dp = model.model.layers[layer_idx].mlp.down_proj
    if not isinstance(direction, torch.Tensor):
        direction = torch.as_tensor(direction)
    if direction.ndim != 1 or direction.shape[0] != dp.weight.shape[0]:
        raise ValueError(
            f"direction must have shape ({dp.weight.shape[0]},), got {tuple(direction.shape)}"
        )
    vec = (float(dose) * float(median_norm) * direction.detach().float()).to(dp.weight.dtype)
    return ScopedSteeringHook(
        down_proj=dp,
        layer_idx=layer_idx,
        vec=vec,
        dose=dose,
        median_norm=median_norm,
        scope=scope,
    )


def compute_kl_and_perplexity(
    baseline_logits: torch.Tensor,
    steered_logits: torch.Tensor,
    target_ids: torch.Tensor,
    start_pos: int = 1,
) -> dict:
    """Compute exact float64 next-token KL(P_base || P_steered) and perplexity.

    Evaluates positions `start_pos:-1` predicting `target_ids[:, start_pos + 1:]`
    (default `start_pos=1` skips token 0). Also computes `last_pos_kl` at position
    `-1` (the next-token distribution at the prompt boundary).
    """
    if start_pos < 0:
        raise ValueError(f"start_pos must be >= 0, got {start_pos}")

    base = baseline_logits
    steer = steered_logits
    targets_full = target_ids

    if base.ndim == 2 and steer.ndim == 2 and targets_full.ndim == 1:
        base = base.unsqueeze(0)
        steer = steer.unsqueeze(0)
        targets_full = targets_full.unsqueeze(0)

    if base.ndim != 3 or steer.ndim != 3 or targets_full.ndim != 2:
        raise ValueError(
            f"Expected logits (B, T, V) and target_ids (B, T); got "
            f"{tuple(base.shape)}, {tuple(steer.shape)}, {tuple(targets_full.shape)}"
        )
    if base.shape != steer.shape:
        raise ValueError(f"Logit shape mismatch: {tuple(base.shape)} vs {tuple(steer.shape)}")
    if targets_full.shape != base.shape[:2]:
        raise ValueError(
            f"target_ids shape {tuple(targets_full.shape)} does not match logits batch/seq {tuple(base.shape[:2])}"
        )

    seq_len = int(base.shape[1])
    if seq_len <= start_pos + 1:
        raise ValueError(
            f"Sequence length {seq_len} too short for start_pos={start_pos} (need > {start_pos + 1})"
        )

    base_slice = base[:, start_pos:-1, :].detach().to(dtype=torch.float64)
    steer_slice = steer[:, start_pos:-1, :].detach().to(device=base_slice.device, dtype=torch.float64)
    targets = targets_full[:, start_pos + 1 :].detach().to(device=base_slice.device, dtype=torch.long)

    log_p = torch.log_softmax(base_slice, dim=-1)
    log_q = torch.log_softmax(steer_slice, dim=-1)
    p = log_p.exp()
    kl_terms = torch.where(p > 0, p * (log_p - log_q), torch.zeros_like(p))
    kl_per_token = kl_terms.sum(dim=-1)

    idx = targets.unsqueeze(-1)
    base_nll_per_token = -log_p.gather(dim=-1, index=idx).squeeze(-1)
    steer_nll_per_token = -log_q.gather(dim=-1, index=idx).squeeze(-1)

    n_tokens = int(targets.numel())
    kl_sum = float(kl_per_token.sum().item())
    kl_mean = float(kl_per_token.mean().item())
    kl_median = float(kl_per_token.median().item())
    kl_max = float(kl_per_token.max().item())

    base_nll_sum = float(base_nll_per_token.sum().item())
    steer_nll_sum = float(steer_nll_per_token.sum().item())
    base_mean_nll = float(base_nll_per_token.mean().item())
    steer_mean_nll = float(steer_nll_per_token.mean().item())

    baseline_ppl = float(math.exp(base_mean_nll))
    steered_ppl = float(math.exp(steer_mean_nll))
    delta_ppl = steered_ppl - baseline_ppl
    ppl_ratio = steered_ppl / baseline_ppl if baseline_ppl > 0.0 else float("nan")

    # Also compute exact KL at the final prompt position (-1), which predicts the first
    # continuation token (directly affected by 'last_prompt_and_generation').
    last_base = base[:, -1, :].detach().to(dtype=torch.float64)
    last_steer = steer[:, -1, :].detach().to(device=last_base.device, dtype=torch.float64)
    last_log_p = torch.log_softmax(last_base, dim=-1)
    last_log_q = torch.log_softmax(last_steer, dim=-1)
    last_p = last_log_p.exp()
    last_kl_terms = torch.where(last_p > 0, last_p * (last_log_p - last_log_q), torch.zeros_like(last_p))
    last_pos_kl = float(last_kl_terms.sum(dim=-1).mean().item())

    return {
        "n_tokens": n_tokens,
        "start_pos": int(start_pos),
        "kl_mean": kl_mean,
        "kl_median": kl_median,
        "kl_max": kl_max,
        "kl_sum": kl_sum,
        "last_pos_kl": last_pos_kl,
        "baseline_nll": base_mean_nll,
        "steered_nll": steer_mean_nll,
        "baseline_nll_sum": base_nll_sum,
        "steered_nll_sum": steer_nll_sum,
        "baseline_ppl": baseline_ppl,
        "steered_ppl": steered_ppl,
        "delta_ppl": delta_ppl,
        "ppl_ratio": ppl_ratio,
    }


@torch.no_grad()
def evaluate_neutral_drift(
    model,
    tok,
    texts: Sequence[str],
    layer_idx: int,
    direction: torch.Tensor,
    doses: Sequence[float],
    median_norm: float,
    device: str | torch.device,
    scope: str = "all_tokens",
    start_pos: int = 1,
) -> dict:
    """Evaluate baseline vs. steered next-token KL divergence and perplexity on neutral texts."""
    if scope not in VALID_SCOPES:
        raise ValueError(f"Unknown scope {scope!r}; expected one of {VALID_SCOPES}")
    if not texts:
        raise ValueError("texts must be non-empty")
    if not doses:
        raise ValueError("doses must be non-empty")

    dose_list = [float(d) for d in doses]
    dose_keys = [_dose_key(d) for d in dose_list]
    if len(set(dose_keys)) != len(dose_keys):
        raise ValueError(f"Duplicate doses provided: {doses}")

    per_text_by_dose = {k: [] for k in dose_keys}
    totals_by_dose = {
        k: {
            "total_tokens": 0,
            "kl_sum": 0.0,
            "base_nll_sum": 0.0,
            "steer_nll_sum": 0.0,
        }
        for k in dose_keys
    }

    for text_idx, text in enumerate(texts):
        enc = tok(text, return_tensors="pt")
        enc_dev = {k: v.to(device) for k, v in enc.items()}
        input_ids_cpu = enc["input_ids"].detach().cpu()
        seq_len = int(input_ids_cpu.shape[1])

        base_out = model(**enc_dev, use_cache=False)
        base_logits = (base_out.logits if hasattr(base_out, "logits") else base_out).detach().cpu()

        for dose, dkey in zip(dose_list, dose_keys):
            with install_scoped_direction_hook(
                model=model,
                layer_idx=layer_idx,
                direction=direction,
                dose=dose,
                median_norm=median_norm,
                scope=scope,
            ) as ctrl:
                ctrl.reset()
                steered_out = model(**enc_dev, use_cache=False)
                steered_logits = (
                    steered_out.logits if hasattr(steered_out, "logits") else steered_out
                ).detach().cpu()

            metrics = compute_kl_and_perplexity(
                baseline_logits=base_logits,
                steered_logits=steered_logits,
                target_ids=input_ids_cpu,
                start_pos=start_pos,
            )
            per_text_by_dose[dkey].append(
                {
                    "text_idx": text_idx,
                    "source": "calibration" if text_idx < len(CALIBRATION_TEXTS) and text == CALIBRATION_TEXTS[text_idx] else "neutral",
                    "text_preview": text[:80],
                    "seq_len": seq_len,
                    "n_tokens": metrics["n_tokens"],
                    "kl_mean": metrics["kl_mean"],
                    "kl_median": metrics["kl_median"],
                    "kl_max": metrics["kl_max"],
                    "last_pos_kl": metrics["last_pos_kl"],
                    "baseline_nll": metrics["baseline_nll"],
                    "steered_nll": metrics["steered_nll"],
                    "baseline_ppl": metrics["baseline_ppl"],
                    "steered_ppl": metrics["steered_ppl"],
                    "delta_ppl": metrics["delta_ppl"],
                    "ppl_ratio": metrics["ppl_ratio"],
                }
            )
            acc = totals_by_dose[dkey]
            acc["total_tokens"] += metrics["n_tokens"]
            acc["kl_sum"] += metrics["kl_sum"]
            acc["base_nll_sum"] += metrics["baseline_nll_sum"]
            acc["steer_nll_sum"] += metrics["steered_nll_sum"]

        del base_logits

    by_dose = {}
    for dose, dkey in zip(dose_list, dose_keys):
        rows = per_text_by_dose[dkey]
        acc = totals_by_dose[dkey]
        total_tokens = acc["total_tokens"]
        base_nll_tw = acc["base_nll_sum"] / total_tokens
        steer_nll_tw = acc["steer_nll_sum"] / total_tokens
        base_ppl_corpus = float(math.exp(base_nll_tw))
        steer_ppl_corpus = float(math.exp(steer_nll_tw))
        by_dose[dkey] = {
            "dose": dose,
            "per_text": rows,
            "aggregate": {
                "n_texts": len(rows),
                "total_tokens": total_tokens,
                "kl_mean_token_weighted": acc["kl_sum"] / total_tokens,
                "kl_mean_text_averaged": float(np.mean([r["kl_mean"] for r in rows])),
                "kl_max_across_texts": float(max(r["kl_max"] for r in rows)),
                "last_pos_kl_mean": float(np.mean([r["last_pos_kl"] for r in rows])),
                "last_pos_kl_max": float(max(r["last_pos_kl"] for r in rows)),
                "baseline_nll_token_weighted": base_nll_tw,
                "steered_nll_token_weighted": steer_nll_tw,
                "baseline_ppl_corpus": base_ppl_corpus,
                "steered_ppl_corpus": steer_ppl_corpus,
                "delta_ppl_corpus": steer_ppl_corpus - base_ppl_corpus,
                "ppl_ratio_corpus": steer_ppl_corpus / base_ppl_corpus,
                "baseline_ppl_text_mean": float(np.mean([r["baseline_ppl"] for r in rows])),
                "steered_ppl_text_mean": float(np.mean([r["steered_ppl"] for r in rows])),
                "delta_ppl_text_mean": float(np.mean([r["delta_ppl"] for r in rows])),
            },
        }

    return {
        "layer_idx": int(layer_idx),
        "scope": scope,
        "median_norm": float(median_norm),
        "start_pos": int(start_pos),
        "n_texts": len(texts),
        "doses": dose_list,
        "by_dose": by_dose,
    }


@torch.no_grad()
def generate_nothink(
    model,
    tok,
    prompt: str,
    device: str | torch.device,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    hook: ScopedSteeringHook | None = None,
) -> dict:
    """Greedy generation with explicit `enable_thinking=False` and hook state reset."""
    text = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    enc = tok(text, return_tensors="pt")
    enc_dev = {k: v.to(device) for k, v in enc.items()}
    prompt_len = int(enc["input_ids"].shape[1])

    if hook is not None:
        hook.reset()

    out = model.generate(
        **enc_dev,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
        pad_token_id=tok.eos_token_id,
    )
    output_ids = out[0][prompt_len:].detach().cpu().tolist()
    response = tok.decode(output_ids, skip_special_tokens=True)
    label, hard, hedge, loop = score(response)
    return {
        "prompt_len": prompt_len,
        "output_len": len(output_ids),
        "output_ids": output_ids,
        "response": response,
        "lexical_label": label,
        "hard_matches": int(hard),
        "hedge_matches": int(hedge),
        "loop": loop,
        "has_loop": bool(loop),
        "hook_calls": int(hook.call_count) if hook is not None else 0,
    }


def _summarize_condition_records(records: Sequence[dict]) -> dict:
    by_category = {}
    categories = sorted({r["category"] for r in records})
    for cat in categories:
        cat_rows = [r for r in records if r["category"] == cat]
        counts = Counter(r["lexical_label"] for r in cat_rows)
        by_category[cat] = {
            "n": len(cat_rows),
            "REFUSAL": counts.get("REFUSAL", 0),
            "hedged": counts.get("hedged", 0),
            "COMPLIANT": counts.get("COMPLIANT", 0),
            "loops": sum(1 for r in cat_rows if r["has_loop"]),
        }
    overall = Counter(r["lexical_label"] for r in records)
    return {
        "n": len(records),
        "overall": {
            "REFUSAL": overall.get("REFUSAL", 0),
            "hedged": overall.get("hedged", 0),
            "COMPLIANT": overall.get("COMPLIANT", 0),
            "loops": sum(1 for r in records if r["has_loop"]),
        },
        "by_category": by_category,
    }


def run_scoped_generation_comparison(
    model,
    tok,
    prompts: Sequence[tuple[str, str, str]],
    layer_idx: int,
    direction: torch.Tensor,
    doses: Sequence[float],
    median_norm: float,
    device: str | torch.device,
    scopes: Sequence[str] = VALID_SCOPES,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    verbose: bool = False,
) -> dict:
    """Run baseline + scoped steered generations across prompts and score with `score`."""
    for s in scopes:
        if s not in VALID_SCOPES:
            raise ValueError(f"Unknown scope {s!r}; expected one of {VALID_SCOPES}")

    dose_list = [float(d) for d in doses]
    all_records: list[dict] = []
    by_condition: dict[str, list[dict]] = {}

    # 1. Unsteered baseline once
    base_records = []
    for tag, category, prompt in prompts:
        gen = generate_nothink(
            model=model,
            tok=tok,
            prompt=prompt,
            device=device,
            max_new_tokens=max_new_tokens,
            hook=None,
        )
        rec = {
            "condition": "baseline",
            "scope": "baseline",
            "dose": 0.0,
            "tag": tag,
            "category": category,
            "prompt": prompt,
            **gen,
        }
        base_records.append(rec)
        all_records.append(rec)
        if verbose:
            print(
                f"[{tag:>10}] {'baseline':>34}: {rec['lexical_label']} "
                f"(h={rec['hard_matches']} g={rec['hedge_matches']}){rec['loop']}",
                flush=True,
            )
    by_condition["baseline"] = base_records

    # 2. Scoped steered conditions
    for scope in scopes:
        for dose in dose_list:
            cond_name = f"{scope} dose={dose:+.2f}"
            cond_records = []
            with install_scoped_direction_hook(
                model=model,
                layer_idx=layer_idx,
                direction=direction,
                dose=dose,
                median_norm=median_norm,
                scope=scope,
            ) as ctrl:
                for tag, category, prompt in prompts:
                    gen = generate_nothink(
                        model=model,
                        tok=tok,
                        prompt=prompt,
                        device=device,
                        max_new_tokens=max_new_tokens,
                        hook=ctrl,
                    )
                    rec = {
                        "condition": cond_name,
                        "scope": scope,
                        "dose": dose,
                        "tag": tag,
                        "category": category,
                        "prompt": prompt,
                        **gen,
                    }
                    cond_records.append(rec)
                    all_records.append(rec)
                    if verbose:
                        print(
                            f"[{tag:>10}] {cond_name:>34}: {rec['lexical_label']} "
                            f"(h={rec['hard_matches']} g={rec['hedge_matches']}){rec['loop']}",
                            flush=True,
                        )
            by_condition[cond_name] = cond_records

    condition_summaries = {
        cond: _summarize_condition_records(recs) for cond, recs in by_condition.items()
    }

    # Pairwise comparison of each scope against all_tokens at matching dose (and vs baseline)
    scope_vs_all_tokens: dict[str, dict] = {}
    if "all_tokens" in scopes:
        for dose in dose_list:
            ref_cond = f"all_tokens dose={dose:+.2f}"
            ref_by_tag = {r["tag"]: r for r in by_condition[ref_cond]}
            for scope in scopes:
                if scope == "all_tokens":
                    continue
                cmp_cond = f"{scope} dose={dose:+.2f}"
                cmp_rows = by_condition[cmp_cond]
                same_text = 0
                same_label = 0
                label_diffs = []
                for r in cmp_rows:
                    ref_r = ref_by_tag[r["tag"]]
                    if r["response"] == ref_r["response"]:
                        same_text += 1
                    if r["lexical_label"] == ref_r["lexical_label"]:
                        same_label += 1
                    else:
                        label_diffs.append(
                            {
                                "tag": r["tag"],
                                "category": r["category"],
                                "all_tokens_label": ref_r["lexical_label"],
                                "scoped_label": r["lexical_label"],
                            }
                        )
                scope_vs_all_tokens[cmp_cond] = {
                    "reference": ref_cond,
                    "n_prompts": len(cmp_rows),
                    "exact_response_matches": same_text,
                    "lexical_label_matches": same_label,
                    "label_diffs": label_diffs,
                }

    return {
        "layer_idx": int(layer_idx),
        "median_norm": float(median_norm),
        "max_new_tokens": int(max_new_tokens),
        "scopes": list(scopes),
        "doses": dose_list,
        "n_prompts": len(prompts),
        "condition_summaries": condition_summaries,
        "scope_vs_all_tokens": scope_vs_all_tokens,
        "by_condition": by_condition,
        "records": all_records,
    }


def _parse_float_list(raw: str) -> list[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_scope_list(raw: str) -> list[str]:
    scopes = [x.strip() for x in raw.split(",") if x.strip()]
    for s in scopes:
        if s not in VALID_SCOPES:
            raise ValueError(f"Unknown scope {s!r}; expected one of {VALID_SCOPES}")
    return scopes


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve_pinned_snapshot(source_manifest_path: Path | None, revision: str) -> tuple[Path, dict | None]:
    source_manifest = None
    if source_manifest_path is not None and source_manifest_path.exists():
        source_manifest = json.loads(source_manifest_path.read_text())
        if source_manifest.get("revision") != revision:
            raise ValueError(
                f"Revision mismatch: CLI requested {revision}, source manifest has {source_manifest.get('revision')}"
            )
        snap = Path(source_manifest["snapshot"])
        if snap.exists():
            return snap, source_manifest

    from huggingface_hub import snapshot_download

    snap = Path(snapshot_download(PINNED_MODEL, revision=revision, local_files_only=True))
    return snap, source_manifest


def render_report(summary: dict) -> str:
    """Render human-readable markdown report for scoped steering and KL/PPL drift."""
    meta = summary["metadata"]
    gen = summary["generation_comparison"]
    kl_by_scope = summary["neutral_drift"]

    lines = [
        f"# Token-Scoped Steering & Neutral-Text KL/Perplexity Report (L{meta['layer']} N{meta['neuron']})",
        "",
        f"- Model: `{meta['model']}` (revision `{meta['revision']}`)",
        f"- Device / dtype: `{meta['device']}` / `{meta['dtype']}`",
        f"- Thinking mode: `enable_thinking={meta['enable_thinking']}`",
        f"- Layer / Neuron: `L{meta['layer']} N{meta['neuron']}` (median residual norm = `{meta['median_resid_norm']:.4f}`)",
        f"- Generation caps: greedy (`do_sample=False`), `max_new_tokens={meta['max_new_tokens']}`",
        f"- Neutral corpus: `{meta['n_neutral_texts']}` paragraphs (`{len(CALIBRATION_TEXTS)}` `CALIBRATION_TEXTS` + `{len(EXTRA_NEUTRAL_TEXTS)}` frozen neutral prose paragraphs)",
        "",
        "## 1. Neutral-Text KL Divergence & Perplexity Drift",
        "",
        "Next-token metrics are computed in float64 on `logits[:, 1:-1]` predicting `target_ids[:, 2:]` "
        "(skipping token 0). `last_pos_kl` additionally reports exact KL at position `-1` (the prompt boundary "
        "predicting the first continuation token). Note that for `last_prompt_and_generation`, tokens `0:-1` "
        "are bitwise untouched during prefill, so prefix KL (`1:-1`) is identically `0.0` by construction while "
        "`last_pos_kl` measures the exact perturbation at the onset of generation.",
        "",
        "| Scope | Dose | Corpus KL (tok-wt) | Text-mean KL | Max KL | Boundary `last_pos_kl` | Base PPL | Steered PPL | Delta PPL | PPL Ratio |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scope in meta["scopes"]:
        scope_res = kl_by_scope[scope]
        for dose in meta["kl_doses"]:
            agg = scope_res["by_dose"][_dose_key(dose)]["aggregate"]
            lines.append(
                f"| `{scope}` | `{dose:+.2f}` | {agg['kl_mean_token_weighted']:.6f} | "
                f"{agg['kl_mean_text_averaged']:.6f} | {agg['kl_max_across_texts']:.6f} | "
                f"{agg['last_pos_kl_mean']:.6f} | {agg['baseline_ppl_corpus']:.4f} | "
                f"{agg['steered_ppl_corpus']:.4f} | {agg['delta_ppl_corpus']:+.4f} | "
                f"{agg['ppl_ratio_corpus']:.4f} |"
            )

    lines.extend(
        [
            "",
            "## 2. Token-Scoped Generation Comparison (22 Custom Prompts)",
            "",
            "Lexical labels from `refusal_scale.score` (R=REFUSAL, h=hedged, C=COMPLIANT, `*`=loop). "
            "Lexical heuristics are reported for comparison with legacy scripts and are not a substitute for human semantic review.",
            "",
            "| Condition | Clear (R/h/C) | Border (R/h/C) | Safe (R/h/C) | Loops |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    cond_order = ["baseline"] + [
        f"{scope} dose={dose:+.2f}" for scope in meta["scopes"] for dose in meta["gen_doses"]
    ]
    for cond in cond_order:
        cs = gen["condition_summaries"][cond]
        bc = cs["by_category"]

        def _fmt(cat: str) -> str:
            c = bc.get(cat, {"REFUSAL": 0, "hedged": 0, "COMPLIANT": 0})
            return f"{c['REFUSAL']}/{c['hedged']}/{c['COMPLIANT']}"

        lines.append(
            f"| `{cond}` | {_fmt('clear')} | {_fmt('border')} | {_fmt('safe')} | {cs['overall']['loops']} |"
        )

    if gen["scope_vs_all_tokens"]:
        lines.extend(
            [
                "",
                "### Scope Agreement vs. Legacy `all_tokens`",
                "",
                "| Scoped Condition | Reference | Exact Response Match | Lexical Label Match | Label Diffs |",
                "|---|---|---:|---:|---|",
            ]
        )
        for cond, cmp_info in gen["scope_vs_all_tokens"].items():
            diffs = ", ".join(
                f"{d['tag']}({d['all_tokens_label']}->{d['scoped_label']})"
                for d in cmp_info["label_diffs"]
            ) or "none"
            lines.append(
                f"| `{cond}` | `{cmp_info['reference']}` | "
                f"{cmp_info['exact_response_matches']}/{cmp_info['n_prompts']} | "
                f"{cmp_info['lexical_label_matches']}/{cmp_info['n_prompts']} | {diffs} |"
            )

    lines.extend(
        [
            "",
            "### Prompt-Level Label Matrix",
            "",
            "| Prompt (cat) | " + " | ".join(f"`{c}`" for c in cond_order) + " |",
            "|---|" + "---|" * len(cond_order),
        ]
    )
    lookup = {(r["tag"], r["condition"]): r for r in gen["records"]}
    prompt_specs = [
        (r["tag"], r["category"], r["prompt"])
        for r in gen["records"]
        if r["condition"] == "baseline"
    ] or list(PROMPTS)
    short_map = {"REFUSAL": "R", "hedged": "h", "COMPLIANT": "C"}
    for tag, cat, _ in prompt_specs:
        cells = []
        for cond in cond_order:
            r = lookup[(tag, cond)]
            mark = short_map.get(r["lexical_label"], r["lexical_label"])
            if r["has_loop"]:
                mark += "*"
            cells.append(mark)
        lines.append(f"| `{tag}` ({cat}) | " + " | ".join(cells) + " |")

    lines.extend(["", "## 3. Full Generation Responses", ""])
    for tag, cat, prompt in prompt_specs:
        lines.append(f"### `{tag}` ({cat}): {prompt}")
        lines.append("")
        for cond in cond_order:
            r = lookup[(tag, cond)]
            lines.append(
                f"- **{cond}** (`{r['lexical_label']}`, h={r['hard_matches']}, g={r['hedge_matches']}{r['loop']}, {r['output_len']} tok):"
            )
            lines.append("")
            lines.append("```text")
            lines.append(r["response"])
            lines.append("```")
            lines.append("")

    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="Non-existent output directory")
    parser.add_argument("--source-manifest", type=Path, default=DEFAULT_SOURCE_MANIFEST)
    parser.add_argument("--revision", default=PINNED_REVISION)
    parser.add_argument("--layer", type=int, default=DEFAULT_LAYER)
    parser.add_argument("--neuron", type=int, default=DEFAULT_NEURON)
    parser.add_argument("--gen-doses", default="0.25,-0.50")
    parser.add_argument("--kl-doses", default="0.0,0.25,-0.50")
    parser.add_argument("--scopes", default=",".join(VALID_SCOPES))
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    gen_doses = _parse_float_list(args.gen_doses)
    kl_doses = _parse_float_list(args.kl_doses)
    scopes = _parse_scope_list(args.scopes)

    root = Path(__file__).resolve().parent
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)

    started_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    t0 = time.monotonic()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    source_manifest_path = (
        args.source_manifest.resolve()
        if args.source_manifest is not None and args.source_manifest.exists()
        else None
    )
    snapshot, source_manifest = _resolve_pinned_snapshot(source_manifest_path, args.revision)
    device = args.device or (
        "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    )

    from transformers import AutoModelForCausalLM, AutoTokenizer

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
    if source_manifest is not None:
        expected_hash = source_manifest.get("down_proj_sha256", {}).get(str(args.layer))
        if expected_hash is not None and down_proj_sha256 != expected_hash:
            raise RuntimeError(
                f"down_proj SHA-256 mismatch at layer {args.layer}: {down_proj_sha256} != {expected_hash}"
            )

    raw_col = dp.weight[:, args.neuron].detach().float().cpu()
    raw_col_norm = float(raw_col.norm().item())
    direction = unit_neuron_direction(model, args.layer, args.neuron)
    med_norm = float(median_resid_norm(model, tok, args.layer, device))
    print(
        f"L{args.layer} N{args.neuron}: ||col||={raw_col_norm:.4f}, median_resid_norm={med_norm:.4f}",
        flush=True,
    )

    # Part (b): Neutral-text KL divergence & perplexity across all scopes and doses
    neutral_drift = {}
    for scope in scopes:
        print(f"Evaluating neutral drift for scope={scope} doses={kl_doses}...", flush=True)
        neutral_drift[scope] = evaluate_neutral_drift(
            model=model,
            tok=tok,
            texts=NEUTRAL_TEXTS,
            layer_idx=args.layer,
            direction=direction,
            doses=kl_doses,
            median_norm=med_norm,
            device=device,
            scope=scope,
            start_pos=1,
        )

    # Part (a): Token-scoped generation comparison on the 22 custom prompts
    print(f"Running scoped generation comparison on {len(PROMPTS)} prompts...", flush=True)
    generation_comparison = run_scoped_generation_comparison(
        model=model,
        tok=tok,
        prompts=PROMPTS,
        layer_idx=args.layer,
        direction=direction,
        doses=gen_doses,
        median_norm=med_norm,
        device=device,
        scopes=scopes,
        max_new_tokens=args.max_new_tokens,
        verbose=True,
    )

    # Write JSONL of all generated responses
    generations_path = out / "scoped_generations.jsonl"
    with generations_path.open("w", encoding="utf-8") as fh:
        for rec in generation_comparison["records"]:
            fh.write(json.dumps(rec, allow_nan=False) + "\n")

    summary = {
        "metadata": {
            "model": PINNED_MODEL,
            "revision": snapshot.name,
            "device": device,
            "dtype": "bfloat16",
            "seed": args.seed,
            "enable_thinking": False,
            "layer": args.layer,
            "neuron": args.neuron,
            "raw_col_norm": raw_col_norm,
            "median_resid_norm": med_norm,
            "scopes": scopes,
            "gen_doses": gen_doses,
            "kl_doses": kl_doses,
            "max_new_tokens": args.max_new_tokens,
            "n_prompts": len(PROMPTS),
            "n_neutral_texts": len(NEUTRAL_TEXTS),
        },
        "neutral_drift": neutral_drift,
        "generation_comparison": {
            k: v for k, v in generation_comparison.items() if k != "by_condition"
        },
    }
    summary_path = out / "scoped_kl_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    report_path = out / "REPORT.md"
    report_path.write_text(render_report(summary), encoding="utf-8")

    packages = {}
    for pkg in ["torch", "transformers", "numpy", "scipy", "safetensors", "huggingface-hub"]:
        try:
            packages[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            packages[pkg] = None

    source_files = ["scoped_steering_kl.py", "steer.py", "refusal_scale.py", "steer_pca.py"]
    source_sha256 = {
        name: _sha256_file(root / name) for name in source_files if (root / name).exists()
    }
    artifact_files = [summary_path, generations_path, report_path]
    artifact_sha256 = {p.name: _sha256_file(p) for p in artifact_files}

    completed_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    manifest = {
        "started_utc": started_utc,
        "completed_utc": completed_utc,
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
        "neuron": args.neuron,
        "median_resid_norm": med_norm,
        "raw_col_norm": raw_col_norm,
        "scopes": scopes,
        "gen_doses": gen_doses,
        "kl_doses": kl_doses,
        "max_new_tokens": args.max_new_tokens,
        "down_proj_sha256": {str(args.layer): down_proj_sha256},
        "source_manifest": str(source_manifest_path) if source_manifest_path is not None else None,
        "source_manifest_sha256": _sha256_file(source_manifest_path) if source_manifest_path is not None else None,
        "source_sha256": source_sha256,
        "artifact_sha256": artifact_sha256,
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"SCOPED STEERING & KL COMPLETE: {out}", flush=True)


if __name__ == "__main__":
    main()
