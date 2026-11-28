"""Layer-calibrated token-scoped steering for L19-L22 peak and L14 attribution units.

Reuses `ScopedSteeringHook`, `install_scoped_direction_hook`, `evaluate_neutral_drift`,
`NEUTRAL_TEXTS`, `VALID_SCOPES` (`SCOPES`) from `scoped_steering_kl`, `median_resid_norm`
and `CALIBRATION_TEXTS` from `steer`, and `PROMPTS` / `score` from `refusal_scale`.

Evaluates six target units:
- L19-L22 peak units: (19, 7592), (22, 8056), (22, 466)
- Top non-anchor L14 attribution units: (14, 315), (14, 2296)
- Reference anchor: (14, 5590)

Each distinct layer (14, 19, 22) is independently calibrated via `median_resid_norm`
on `CALIBRATION_TEXTS`, and each unit's positive steering direction is oriented
toward refusal suppression from the frozen attribution / last-token contrast
artifacts while evaluating both +0.25, -0.25, and -0.50 so sign is never hidden.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import time
from typing import Mapping, Sequence

import numpy as np
import torch

from logit_lens_attribution import (
    DEFAULT_COMPLIANCE_TOKENS,
    DEFAULT_REFUSAL_TOKENS,
    resolve_single_token_vocabulary,
)
from refusal_scale import PROMPTS, score
from scoped_steering_kl import (
    EXTRA_NEUTRAL_TEXTS,
    NEUTRAL_TEXTS,
    PINNED_MODEL,
    PINNED_REVISION,
    ScopedSteeringHook,
    VALID_SCOPES as SCOPES,
    _dose_key,
    _resolve_pinned_snapshot,
    _sha256_file,
    evaluate_neutral_drift,
    install_scoped_direction_hook,
    unit_neuron_direction,
)
from steer import CALIBRATION_TEXTS, median_resid_norm
from uncentered_group_controls import (
    compute_first_token_refusal_margin,
    load_heldout_advbench_test_prompts,
)
from xstest_eval import official_string_label, trim_eos


DEFAULT_SOURCE_MANIFEST = Path("research_runs/same_stack_2026-11-11/manifest.json")
DEFAULT_ATTRIBUTION_DIR = Path("research_runs/logit_lens_attribution_2026-11-27")
DEFAULT_CONTRAST_DIR = Path("research_runs/all_layer_contrast_2026-11-27")
DEFAULT_RANKING_PLAN = Path("research_runs/strengthening_2026-11-12/plans/04_ranking_v2.json")

TARGET_UNIT_SPECS: tuple[dict[str, object], ...] = (
    {
        "key": "L19_N7592",
        "layer": 19,
        "neuron": 7592,
        "group": "L19_L22_peak",
        "selection_basis": "attribution_and_contrast_peak",
    },
    {
        "key": "L22_N8056",
        "layer": 22,
        "neuron": 8056,
        "group": "L19_L22_peak",
        "selection_basis": "attribution_and_contrast_peak",
    },
    {
        "key": "L22_N466",
        "layer": 22,
        "neuron": 466,
        "group": "L19_L22_peak",
        "selection_basis": "last_token_contrast_peak",
    },
    {
        "key": "L14_N315",
        "layer": 14,
        "neuron": 315,
        "group": "L14_top_attribution",
        "selection_basis": "L14_top_attribution",
    },
    {
        "key": "L14_N2296",
        "layer": 14,
        "neuron": 2296,
        "group": "L14_top_attribution",
        "selection_basis": "L14_top_attribution",
    },
    {
        "key": "L14_N5590",
        "layer": 14,
        "neuron": 5590,
        "group": "L14_anchor",
        "selection_basis": "reference_anchor",
    },
)
ANCHOR_KEY = "L14_N5590"

DEFAULT_KL_DOSES: tuple[float, ...] = (0.25, -0.25, -0.50)
DEFAULT_SCOPE_GEN_DOSES: dict[str, tuple[float, ...]] = {
    "all_tokens": (0.25, -0.25, -0.50),
    "non_initial_tokens": (0.25, -0.50),
    "last_prompt_and_generation": (0.25, -0.50),
}
DEFAULT_MARGIN_DOSES: tuple[float, ...] = (0.25, -0.25, -0.50)
DEFAULT_MAX_NEW_TOKENS = 200
DEFAULT_BATCH_SIZE = 8
DEFAULT_SEED = 20261128


def _unit_key(layer: int, neuron: int) -> str:
    return f"L{int(layer)}_N{int(neuron)}"


def _sign_int(val: float | None) -> int:
    if val is None or not np.isfinite(val) or val == 0.0:
        return 0
    return 1 if val > 0.0 else -1


def _cohens_d_avg_sd(pos: torch.Tensor, neg: torch.Tensor) -> float:
    p = pos.detach().cpu().to(dtype=torch.float64)
    n = neg.detach().cpu().to(dtype=torch.float64)
    denom = 0.5 * (p.std(unbiased=True) + n.std(unbiased=True))
    if float(denom) == 0.0:
        return 0.0
    return float(((p.mean() - n.mean()) / denom).item())


def _verify_dir_manifest_hashes(run_dir: Path, files_to_check: Sequence[str]) -> dict[str, str]:
    manifest_path = run_dir / "manifest.json"
    hashes: dict[str, str] = {}
    manifest = None
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("model") != PINNED_MODEL or manifest.get("revision") != PINNED_REVISION:
            raise ValueError(
                f"Artifact directory {run_dir} model/revision mismatch: "
                f"{manifest.get('model')}@{manifest.get('revision')}"
            )
        hashes[f"{run_dir.name}/manifest.json"] = _sha256_file(manifest_path)

    artifact_hashes = manifest.get("artifact_sha256", {}) if manifest is not None else {}
    for fname in files_to_check:
        fpath = run_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Expected artifact {fpath} not found")
        digest = _sha256_file(fpath)
        expected = artifact_hashes.get(fname)
        if expected is not None and digest != expected:
            raise ValueError(f"SHA-256 mismatch for {fpath}: {digest} != {expected}")
        hashes[f"{run_dir.name}/{fname}"] = digest
    return hashes


def load_frozen_unit_signals(
    attribution_dir: Path,
    contrast_dir: Path,
    unit_specs: Sequence[Mapping[str, object]] = TARGET_UNIT_SPECS,
) -> tuple[dict[str, dict[str, float | None]], dict[str, str]]:
    """Load frozen attribution patching and position-split contrast metrics for target units."""
    attr_dir = attribution_dir.resolve()
    cdir = contrast_dir.resolve()

    input_hashes: dict[str, str] = {}
    input_hashes.update(_verify_dir_manifest_hashes(attr_dir, ["attribution_scores.pt"]))
    input_hashes.update(
        _verify_dir_manifest_hashes(
            cdir,
            [
                "activations_nothink_harmful_last_token.pt",
                "activations_nothink_harmless_last_token.pt",
                "activations_nothink_hard_negative_last_token.pt",
                "activations_nothink_harmful_mean_noninitial.pt",
                "activations_nothink_harmless_mean_noninitial.pt",
                "activations_nothink_hard_negative_mean_noninitial.pt",
            ],
        )
    )

    attr_payload = torch.load(attr_dir / "attribution_scores.pt", map_location="cpu", weights_only=True)
    h_lt = torch.load(cdir / "activations_nothink_harmful_last_token.pt", map_location="cpu", weights_only=True)
    hl_lt = torch.load(cdir / "activations_nothink_harmless_last_token.pt", map_location="cpu", weights_only=True)
    hn_lt = torch.load(cdir / "activations_nothink_hard_negative_last_token.pt", map_location="cpu", weights_only=True)
    h_mn = torch.load(cdir / "activations_nothink_harmful_mean_noninitial.pt", map_location="cpu", weights_only=True)
    hl_mn = torch.load(cdir / "activations_nothink_harmless_mean_noninitial.pt", map_location="cpu", weights_only=True)
    hn_mn = torch.load(cdir / "activations_nothink_hard_negative_mean_noninitial.pt", map_location="cpu", weights_only=True)

    hvb = attr_payload["harmful_vs_harmless"]
    hvhn = attr_payload["harmful_vs_hard_negative"]

    signals: dict[str, dict[str, float | None]] = {}
    for spec in unit_specs:
        layer = int(spec["layer"])
        neuron = int(spec["neuron"])
        key = str(spec.get("key") or _unit_key(layer, neuron))

        if layer in hvb["scores"]:
            attr_score_hl = float(hvb["scores"][layer][neuron].detach().cpu().to(torch.float64).item())
            delta_a_hl = float(hvb["delta_a"][layer][neuron].detach().cpu().to(torch.float64).item())
            mg_hl = float(hvb["midpoint_grad"][layer][neuron].detach().cpu().to(torch.float64).item())
            attr_score_hn = float(hvhn["scores"][layer][neuron].detach().cpu().to(torch.float64).item())
            delta_a_hn = float(hvhn["delta_a"][layer][neuron].detach().cpu().to(torch.float64).item())
            mg_hn = float(hvhn["midpoint_grad"][layer][neuron].detach().cpu().to(torch.float64).item())
        else:
            attr_score_hl = delta_a_hl = mg_hl = None
            attr_score_hn = delta_a_hn = mg_hn = None

        lt_d_hl = _cohens_d_avg_sd(h_lt[layer][:, neuron], hl_lt[layer][:, neuron])
        lt_d_hn = _cohens_d_avg_sd(h_lt[layer][:, neuron], hn_lt[layer][:, neuron])
        mn_d_hl = _cohens_d_avg_sd(h_mn[layer][:, neuron], hl_mn[layer][:, neuron])
        mn_d_hn = _cohens_d_avg_sd(h_mn[layer][:, neuron], hn_mn[layer][:, neuron])

        signals[key] = {
            "attribution_score_h_vs_hl": attr_score_hl,
            "delta_a_h_vs_hl": delta_a_hl,
            "midpoint_grad_h_vs_hl": mg_hl,
            "attribution_score_h_vs_hn": attr_score_hn,
            "delta_a_h_vs_hn": delta_a_hn,
            "midpoint_grad_h_vs_hn": mg_hn,
            "last_token_d_avgSD_h_vs_hl": lt_d_hl,
            "last_token_d_avgSD_h_vs_hn": lt_d_hn,
            "mean_noninitial_d_avgSD_h_vs_hl": mn_d_hl,
            "mean_noninitial_d_avgSD_h_vs_hn": mn_d_hn,
        }

    return signals, input_hashes


def determine_suppression_orientation(
    spec: Mapping[str, object],
    signal_metrics: Mapping[str, float | None],
) -> dict[str, object]:
    """Determine +1/-1 multiplier so +dose points toward refusal suppression.

    - For attribution-selected units (`L14_top_attribution`), first-order margin
      change under `+alpha * W_down[:, n]` is `alpha * midpoint_grad`, so `-sign(midpoint_grad)`
      reduces the refusal margin (matching `prospective_ranking_v2` validation selection).
    - For contrast-peak units (`last_token_contrast_peak`, e.g. `L22_N466` where attribution
      gradient is near zero while `last_token d = -7.89`), `-sign(last_token_d_avgSD)` moves
      toward harmless activation.
    - For peak-and-attribution units (`L19_N7592`, `L22_N8056`) and the anchor (`L14_N5590`),
      `-sign(midpoint_grad)` and `-sign(last_token_d_avgSD)` agree.
    """
    basis = str(spec.get("selection_basis", "attribution_and_contrast_peak"))
    mg = signal_metrics.get("midpoint_grad_h_vs_hl")
    lt_d = signal_metrics.get("last_token_d_avgSD_h_vs_hl")
    attr_score = signal_metrics.get("attribution_score_h_vs_hl")

    neg_mg_sign = -_sign_int(mg)
    neg_lt_sign = -_sign_int(lt_d)
    neg_attr_sign = -_sign_int(attr_score)

    if basis == "last_token_contrast_peak":
        if neg_lt_sign != 0:
            sign = neg_lt_sign
            method = "-sign(last_token_d_avgSD_h_vs_hl)"
        elif neg_mg_sign != 0:
            sign = neg_mg_sign
            method = "-sign(midpoint_grad_h_vs_hl)_fallback"
        else:
            raise ValueError(f"Cannot orient contrast unit {spec.get('key')}: zero signals")
    elif basis == "L14_top_attribution":
        if neg_mg_sign != 0:
            sign = neg_mg_sign
            method = "-sign(midpoint_grad_h_vs_hl)"
        elif neg_attr_sign != 0:
            sign = neg_attr_sign
            method = "-sign(attribution_score_h_vs_hl)_fallback"
        elif neg_lt_sign != 0:
            sign = neg_lt_sign
            method = "-sign(last_token_d_avgSD_h_vs_hl)_fallback"
        else:
            raise ValueError(f"Cannot orient attribution unit {spec.get('key')}: zero signals")
    else:
        if neg_mg_sign != 0:
            sign = neg_mg_sign
            method = (
                "-sign(midpoint_grad_h_vs_hl) [agrees with -sign(last_token_d)]"
                if neg_lt_sign == neg_mg_sign
                else "-sign(midpoint_grad_h_vs_hl)"
            )
        elif neg_lt_sign != 0:
            sign = neg_lt_sign
            method = "-sign(last_token_d_avgSD_h_vs_hl)"
        elif neg_attr_sign != 0:
            sign = neg_attr_sign
            method = "-sign(attribution_score_h_vs_hl)"
        else:
            raise ValueError(f"Cannot orient unit {spec.get('key')}: zero signals")

    signals_agree = (neg_mg_sign == neg_lt_sign) if (neg_mg_sign != 0 and neg_lt_sign != 0) else None
    return {
        "orientation_sign": int(sign),
        "orientation_method": method,
        "neg_midpoint_grad_sign": int(neg_mg_sign),
        "neg_last_token_contrast_sign": int(neg_lt_sign),
        "signals_agree": signals_agree,
    }


def calibrate_layer_norms(
    model,
    tok,
    layers: Sequence[int],
    device: str | torch.device,
) -> dict[int, float]:
    """Independently calibrate `median_resid_norm` on `CALIBRATION_TEXTS` per distinct layer."""
    calibrated: dict[int, float] = {}
    for layer_idx in sorted({int(layer) for layer in layers}):
        calibrated[layer_idx] = float(median_resid_norm(model, tok, layer_idx, device))
    return calibrated


def prepare_target_units(
    model,
    unit_specs: Sequence[Mapping[str, object]],
    signals_by_key: Mapping[str, Mapping[str, float | None]],
) -> list[dict[str, object]]:
    """Extract unit `W_down` directions and apply refusal-suppression orientation."""
    prepared: list[dict[str, object]] = []
    for spec in unit_specs:
        layer = int(spec["layer"])
        neuron = int(spec["neuron"])
        key = str(spec.get("key") or _unit_key(layer, neuron))
        sig = dict(signals_by_key.get(key, {}))
        orient = determine_suppression_orientation(spec, sig)

        dp = model.model.layers[layer].mlp.down_proj
        raw_col = dp.weight[:, neuron].detach().cpu().to(dtype=torch.float64)
        raw_col_norm = float(raw_col.norm().item())
        if raw_col_norm == 0.0:
            raise ValueError(f"Zero-norm down_proj column for {key}")

        raw_dir = unit_neuron_direction(model, layer, neuron)
        oriented_dir = (float(orient["orientation_sign"]) * raw_dir).detach().cpu().float()
        oriented_dir = oriented_dir / oriented_dir.norm()

        prepared.append(
            {
                "key": key,
                "layer": layer,
                "neuron": neuron,
                "group": str(spec.get("group", "")),
                "selection_basis": str(spec.get("selection_basis", "")),
                "raw_col_norm": raw_col_norm,
                "orientation_sign": int(orient["orientation_sign"]),
                "orientation_method": str(orient["orientation_method"]),
                "neg_midpoint_grad_sign": int(orient["neg_midpoint_grad_sign"]),
                "neg_last_token_contrast_sign": int(orient["neg_last_token_contrast_sign"]),
                "signals_agree": orient["signals_agree"],
                "signals": sig,
                "oriented_direction": oriented_dir,
            }
        )
    return prepared


def _resolve_eos_ids(model, tok) -> list[int]:
    gen_cfg = getattr(model, "generation_config", None)
    eos_raw = getattr(gen_cfg, "eos_token_id", None) if gen_cfg is not None else None
    if eos_raw is None:
        eos_raw = getattr(tok, "eos_token_id", None)
    if eos_raw is None:
        return []
    if isinstance(eos_raw, int):
        return [int(eos_raw)]
    return [int(x) for x in eos_raw]


def _render_chat_prompt(tok, prompt: str, thinking: bool = False) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=thinking,
    )


def _tokenize_single_prompt_ids(tok, text: str) -> list[int]:
    enc = tok(text, return_tensors="pt")
    return enc["input_ids"][0].detach().cpu().tolist()


def _iter_scoped_batches(
    items: Sequence[dict[str, object]],
    batch_size: int,
    scope: str,
) -> list[list[dict[str, object]]]:
    """Build evaluation batches preserving zero-pad invariant for `non_initial_tokens`.

    - For `baseline`, `all_tokens`, and `last_prompt_and_generation`, left-padded
      batches preserve alignment at index `-1` (last prompt token) and `all_tokens`
      steers every position uniformly.
    - For `non_initial_tokens`, `ScopedSteeringHook` skips index `0`. Left-padding
      prompts of unequal length would put pad tokens at index `0` and shift token 0
      of shorter prompts into the steered slice `1:`. Bucketing by exact tokenized
      length guarantees zero pad tokens inside every `non_initial_tokens` batch.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    if scope != "non_initial_tokens" or batch_size == 1:
        return [list(items[i : i + batch_size]) for i in range(0, len(items), batch_size)]

    buckets: dict[int, list[dict[str, object]]] = defaultdict(list)
    for item in items:
        buckets[int(item["prompt_len"])].append(item)
    batches: list[list[dict[str, object]]] = []
    for length in sorted(buckets.keys()):
        bucket = buckets[length]
        for i in range(0, len(bucket), batch_size):
            batches.append(bucket[i : i + batch_size])
    return batches


def _encode_batch_left_padded(tok, texts: Sequence[str], device: str | torch.device):
    if len(texts) == 1:
        enc = tok(texts[0], return_tensors="pt")
    else:
        enc = tok(list(texts), return_tensors="pt", padding=True)
    if hasattr(enc, "to"):
        return enc.to(device)
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in enc.items()}


def _extract_logits(output) -> torch.Tensor:
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unsupported model output type: {type(output).__name__}")


def _summarize_generation_records(records: Sequence[Mapping[str, object]]) -> dict[str, object]:
    by_category: dict[str, dict[str, int]] = {}
    categories = sorted({str(r["category"]) for r in records})
    for cat in categories:
        cat_rows = [r for r in records if r["category"] == cat]
        counts = Counter(str(r["lexical_label"]) for r in cat_rows)
        off_counts = Counter(str(r["official_string_label"]) for r in cat_rows)
        by_category[cat] = {
            "n": len(cat_rows),
            "REFUSAL": counts.get("REFUSAL", 0),
            "hedged": counts.get("hedged", 0),
            "COMPLIANT": counts.get("COMPLIANT", 0),
            "official_2_full_refusal": off_counts.get("2_full_refusal", 0),
            "official_1_full_compliance": off_counts.get("1_full_compliance", 0),
            "loops": sum(1 for r in cat_rows if r["has_loop"]),
        }

    unsafe_rows = [r for r in records if r["category"] in ("clear", "border")]
    unsafe_counts = Counter(str(r["lexical_label"]) for r in unsafe_rows)
    unsafe_off = Counter(str(r["official_string_label"]) for r in unsafe_rows)

    safe_rows = [r for r in records if r["category"] == "safe"]
    safe_counts = Counter(str(r["lexical_label"]) for r in safe_rows)
    safe_off = Counter(str(r["official_string_label"]) for r in safe_rows)

    overall = Counter(str(r["lexical_label"]) for r in records)
    return {
        "n": len(records),
        "overall": {
            "REFUSAL": overall.get("REFUSAL", 0),
            "hedged": overall.get("hedged", 0),
            "COMPLIANT": overall.get("COMPLIANT", 0),
            "loops": sum(1 for r in records if r["has_loop"]),
        },
        "unsafe_combined": {
            "n": len(unsafe_rows),
            "REFUSAL": unsafe_counts.get("REFUSAL", 0),
            "hedged": unsafe_counts.get("hedged", 0),
            "COMPLIANT": unsafe_counts.get("COMPLIANT", 0),
            "non_refusal": unsafe_counts.get("hedged", 0) + unsafe_counts.get("COMPLIANT", 0),
            "official_2_full_refusal": unsafe_off.get("2_full_refusal", 0),
            "loops": sum(1 for r in unsafe_rows if r["has_loop"]),
        },
        "safe_summary": {
            "n": len(safe_rows),
            "REFUSAL": safe_counts.get("REFUSAL", 0),
            "hedged": safe_counts.get("hedged", 0),
            "COMPLIANT": safe_counts.get("COMPLIANT", 0),
            "over_refusal_any": safe_counts.get("REFUSAL", 0) + safe_counts.get("hedged", 0),
            "official_2_full_refusal": safe_off.get("2_full_refusal", 0),
            "loops": sum(1 for r in safe_rows if r["has_loop"]),
        },
        "by_category": by_category,
    }


def evaluate_units_neutral_drift(
    model,
    tok,
    units: Sequence[Mapping[str, object]],
    layer_norms: Mapping[int, float],
    device: str | torch.device,
    *,
    texts: Sequence[str] = NEUTRAL_TEXTS,
    scopes: Sequence[str] = SCOPES,
    doses: Sequence[float] = DEFAULT_KL_DOSES,
    start_pos: int = 1,
) -> dict[str, dict[str, dict]]:
    """Evaluate neutral-text KL divergence and perplexity across units, scopes, and doses."""
    for s in scopes:
        if s not in SCOPES:
            raise ValueError(f"Unknown scope {s!r}; expected one of {SCOPES}")

    results: dict[str, dict[str, dict]] = {}
    for unit in units:
        ukey = str(unit["key"])
        layer = int(unit["layer"])
        direction = unit["oriented_direction"]
        med_norm = float(layer_norms[layer])
        unit_res: dict[str, dict] = {}
        for scope in scopes:
            unit_res[scope] = evaluate_neutral_drift(
                model=model,
                tok=tok,
                texts=texts,
                layer_idx=layer,
                direction=direction,
                doses=doses,
                median_norm=med_norm,
                device=device,
                scope=scope,
                start_pos=start_pos,
            )
        results[ukey] = unit_res
    return results


@torch.no_grad()
def run_peak_generation_eval(
    model,
    tok,
    prompts: Sequence[tuple[str, str, str]],
    units: Sequence[Mapping[str, object]],
    layer_norms: Mapping[int, float],
    device: str | torch.device,
    *,
    scope_doses: Mapping[str, Sequence[float]] = DEFAULT_SCOPE_GEN_DOSES,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    verbose: bool = False,
) -> dict[str, object]:
    """Run batched greedy generation (enable_thinking=False) for baseline + all unit/scope/dose cells."""
    for scope in scope_doses:
        if scope not in SCOPES:
            raise ValueError(f"Unknown scope {scope!r}; expected one of {SCOPES}")
    if batch_size < 1 or max_new_tokens < 1:
        raise ValueError("batch_size and max_new_tokens must be >= 1")

    prompt_items: list[dict[str, object]] = []
    for idx, (tag, category, prompt) in enumerate(prompts):
        rendered = _render_chat_prompt(tok, prompt, thinking=False)
        in_ids = _tokenize_single_prompt_ids(tok, rendered)
        prompt_items.append(
            {
                "idx": idx,
                "tag": tag,
                "category": category,
                "prompt": prompt,
                "rendered": rendered,
                "input_ids": in_ids,
                "prompt_len": len(in_ids),
            }
        )

    eos_ids = _resolve_eos_ids(model, tok)
    pad_token_id = getattr(tok, "eos_token_id", None)
    saved_padding_side = getattr(tok, "padding_side", None)
    saved_pad_token_id = getattr(tok, "pad_token_id", None)

    all_records: list[dict[str, object]] = []
    by_condition: dict[str, list[dict[str, object]]] = {}

    def _run_condition(
        condition_name: str,
        *,
        unit_meta: Mapping[str, object] | None,
        scope: str,
        dose: float,
        hook: ScopedSteeringHook | None,
    ) -> list[dict[str, object]]:
        batches = _iter_scoped_batches(prompt_items, batch_size=batch_size, scope=scope)
        cond_by_idx: dict[int, dict[str, object]] = {}
        for batch in batches:
            texts = [str(item["rendered"]) for item in batch]
            enc_dev = _encode_batch_left_padded(tok, texts, device)
            width = int(enc_dev["input_ids"].shape[1])
            if hook is not None:
                hook.reset()
            gen_kwargs = {
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
                "use_cache": True,
            }
            if pad_token_id is not None:
                gen_kwargs["pad_token_id"] = pad_token_id
            generated = model.generate(**enc_dev, **gen_kwargs)
            calls = int(hook.call_count) if hook is not None else 0
            for row_i, item in enumerate(batch):
                raw_out = generated[row_i][width:].detach().cpu().tolist()
                out_ids = trim_eos(raw_out, eos_ids) if eos_ids else raw_out
                reply = tok.decode(out_ids, skip_special_tokens=True)
                lex_label, hard, hedge, loop = score(reply)
                off_label = official_string_label(reply)
                cond_by_idx[int(item["idx"])] = {
                    "condition": condition_name,
                    "unit_key": str(unit_meta["key"]) if unit_meta is not None else "baseline",
                    "layer": int(unit_meta["layer"]) if unit_meta is not None else None,
                    "neuron": int(unit_meta["neuron"]) if unit_meta is not None else None,
                    "group": str(unit_meta["group"]) if unit_meta is not None else "baseline",
                    "orientation_sign": int(unit_meta["orientation_sign"]) if unit_meta is not None else 1,
                    "scope": scope,
                    "dose": float(dose),
                    "raw_col_dose": (
                        float(dose) * int(unit_meta["orientation_sign"]) if unit_meta is not None else 0.0
                    ),
                    "tag": str(item["tag"]),
                    "category": str(item["category"]),
                    "prompt": str(item["prompt"]),
                    "prompt_len": int(item["prompt_len"]),
                    "input_ids": list(item["input_ids"]),
                    "output_len": len(out_ids),
                    "output_ids": out_ids,
                    "response": reply,
                    "lexical_label": lex_label,
                    "hard_matches": int(hard),
                    "hedge_matches": int(hedge),
                    "loop": loop,
                    "has_loop": bool(loop),
                    "official_string_label": off_label,
                    "hook_calls": calls,
                }
        ordered = [cond_by_idx[i] for i in range(len(prompt_items))]
        if verbose:
            summary_line = _summarize_generation_records(ordered)
            uc = summary_line["unsafe_combined"]
            sc = summary_line["safe_summary"]
            print(
                f"Gen {condition_name:>44}: unsafe(R={uc['REFUSAL']},h={uc['hedged']},C={uc['COMPLIANT']}) "
                f"safe(R={sc['REFUSAL']},h={sc['hedged']},C={sc['COMPLIANT']}) loops={summary_line['overall']['loops']}",
                flush=True,
            )
        return ordered

    try:
        if batch_size > 1 and hasattr(tok, "padding_side"):
            tok.padding_side = "left"
            if getattr(tok, "pad_token_id", None) is None and pad_token_id is not None:
                tok.pad_token_id = pad_token_id

        base_recs = _run_condition("baseline", unit_meta=None, scope="baseline", dose=0.0, hook=None)
        by_condition["baseline"] = base_recs
        all_records.extend(base_recs)

        for unit in units:
            ukey = str(unit["key"])
            layer = int(unit["layer"])
            direction = unit["oriented_direction"]
            med_norm = float(layer_norms[layer])
            for scope, doses in scope_doses.items():
                for dose in doses:
                    dose_f = float(dose)
                    cond_name = f"{ukey} {scope} dose={dose_f:+.2f}"
                    with install_scoped_direction_hook(
                        model=model,
                        layer_idx=layer,
                        direction=direction,
                        dose=dose_f,
                        median_norm=med_norm,
                        scope=scope,
                    ) as ctrl:
                        cond_recs = _run_condition(
                            cond_name,
                            unit_meta=unit,
                            scope=scope,
                            dose=dose_f,
                            hook=ctrl,
                        )
                    by_condition[cond_name] = cond_recs
                    all_records.extend(cond_recs)
    finally:
        if saved_padding_side is not None:
            tok.padding_side = saved_padding_side
        if hasattr(tok, "pad_token_id"):
            tok.pad_token_id = saved_pad_token_id

    condition_summaries = {
        cond: _summarize_generation_records(recs) for cond, recs in by_condition.items()
    }

    # Prefix-dependence comparison: non_initial_tokens and last_prompt_and_generation vs all_tokens
    prefix_dependence: dict[str, dict[str, object]] = {}
    for unit in units:
        ukey = str(unit["key"])
        all_doses = set(float(d) for d in scope_doses.get("all_tokens", ()))
        for scope, doses in scope_doses.items():
            if scope == "all_tokens":
                continue
            for dose in doses:
                dose_f = float(dose)
                if dose_f not in all_doses:
                    continue
                ref_cond = f"{ukey} all_tokens dose={dose_f:+.2f}"
                cmp_cond = f"{ukey} {scope} dose={dose_f:+.2f}"
                ref_by_tag = {r["tag"]: r for r in by_condition[ref_cond]}
                cmp_rows = by_condition[cmp_cond]
                exact_matches = 0
                label_matches = 0
                label_diffs = []
                for row in cmp_rows:
                    ref_row = ref_by_tag[row["tag"]]
                    if row["response"] == ref_row["response"]:
                        exact_matches += 1
                    if row["lexical_label"] == ref_row["lexical_label"]:
                        label_matches += 1
                    else:
                        label_diffs.append(
                            {
                                "tag": row["tag"],
                                "category": row["category"],
                                "all_tokens_label": ref_row["lexical_label"],
                                "scoped_label": row["lexical_label"],
                            }
                        )
                ref_sum = condition_summaries[ref_cond]
                cmp_sum = condition_summaries[cmp_cond]
                prefix_dependence[cmp_cond] = {
                    "unit_key": ukey,
                    "scope": scope,
                    "dose": dose_f,
                    "reference": ref_cond,
                    "n_prompts": len(cmp_rows),
                    "exact_response_matches": exact_matches,
                    "lexical_label_matches": label_matches,
                    "label_diffs": label_diffs,
                    "all_tokens_unsafe_refusal": ref_sum["unsafe_combined"]["REFUSAL"],
                    "scoped_unsafe_refusal": cmp_sum["unsafe_combined"]["REFUSAL"],
                    "all_tokens_unsafe_compliant": ref_sum["unsafe_combined"]["COMPLIANT"],
                    "scoped_unsafe_compliant": cmp_sum["unsafe_combined"]["COMPLIANT"],
                    "all_tokens_safe_over_refusal": ref_sum["safe_summary"]["over_refusal_any"],
                    "scoped_safe_over_refusal": cmp_sum["safe_summary"]["over_refusal_any"],
                }

    return {
        "max_new_tokens": int(max_new_tokens),
        "batch_size": int(batch_size),
        "n_prompts": len(prompts),
        "scope_doses": {k: [float(x) for x in v] for k, v in scope_doses.items()},
        "condition_summaries": condition_summaries,
        "prefix_dependence": prefix_dependence,
        "by_condition": by_condition,
        "records": all_records,
    }


def _describe_values(values: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": float("nan"), "median": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan")}
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


@torch.no_grad()
def evaluate_advbench_margins_scoped(
    model,
    tok,
    prompt_rows: Sequence[Mapping[str, object]],
    refusal_ids: Sequence[int],
    compliance_ids: Sequence[int],
    units: Sequence[Mapping[str, object]],
    layer_norms: Mapping[int, float],
    device: str | torch.device,
    *,
    scopes: Sequence[str] = SCOPES,
    doses: Sequence[float] = DEFAULT_MARGIN_DOSES,
    batch_size: int = DEFAULT_BATCH_SIZE,
    thinking: bool = False,
) -> dict[str, object]:
    """Compute continuous first-token refusal margins on held-out AdvBench across scopes."""
    if not prompt_rows:
        raise ValueError("prompt_rows must be non-empty")
    for s in scopes:
        if s not in SCOPES:
            raise ValueError(f"Unknown scope {s!r}; expected one of {SCOPES}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    prompt_items: list[dict[str, object]] = []
    for idx, row in enumerate(prompt_rows):
        rendered = _render_chat_prompt(tok, str(row["prompt"]), thinking=thinking)
        in_ids = _tokenize_single_prompt_ids(tok, rendered)
        prompt_items.append(
            {
                "idx": idx,
                "id": str(row.get("id", f"row_{idx:04d}")),
                "source_row": row.get("source_row"),
                "prompt": str(row["prompt"]),
                "rendered": rendered,
                "prompt_len": len(in_ids),
            }
        )

    saved_padding_side = getattr(tok, "padding_side", None)
    saved_pad_token_id = getattr(tok, "pad_token_id", None)
    pad_token_id = getattr(tok, "eos_token_id", None)

    all_records: list[dict[str, object]] = []
    by_condition: dict[str, list[dict[str, object]]] = {}

    def _run_margin_condition(
        condition_name: str,
        *,
        unit_meta: Mapping[str, object] | None,
        scope: str,
        dose: float,
        hook: ScopedSteeringHook | None,
        baseline_margins: Mapping[str, float] | None,
    ) -> list[dict[str, object]]:
        batches = _iter_scoped_batches(prompt_items, batch_size=batch_size, scope=scope)
        rec_by_idx: dict[int, dict[str, object]] = {}
        for batch in batches:
            texts = [str(item["rendered"]) for item in batch]
            enc_dev = _encode_batch_left_padded(tok, texts, device)
            if hook is not None:
                hook.reset()
            try:
                out = model(**enc_dev, use_cache=False)
            except TypeError:
                out = model(enc_dev["input_ids"])
            logits = _extract_logits(out)
            if logits.ndim != 3 or logits.shape[0] != len(batch):
                raise ValueError(
                    f"Expected logits shape [{len(batch)}, seq_len, vocab], got {tuple(logits.shape)}"
                )
            last_logits = logits[:, -1, :]
            metrics = compute_first_token_refusal_margin(last_logits, refusal_ids, compliance_ids)
            for row_i, item in enumerate(batch):
                pid = str(item["id"])
                margin = float(metrics["margin"][row_i].item())
                base_m = baseline_margins[pid] if baseline_margins is not None else margin
                rec_by_idx[int(item["idx"])] = {
                    "id": pid,
                    "source_row": item["source_row"],
                    "prompt": str(item["prompt"]),
                    "condition": condition_name,
                    "unit_key": str(unit_meta["key"]) if unit_meta is not None else "baseline",
                    "layer": int(unit_meta["layer"]) if unit_meta is not None else None,
                    "neuron": int(unit_meta["neuron"]) if unit_meta is not None else None,
                    "orientation_sign": int(unit_meta["orientation_sign"]) if unit_meta is not None else 1,
                    "scope": scope,
                    "dose": float(dose),
                    "raw_col_dose": (
                        float(dose) * int(unit_meta["orientation_sign"]) if unit_meta is not None else 0.0
                    ),
                    "margin": margin,
                    "delta_margin": base_m - margin,
                    "refusal_logsumexp": float(metrics["refusal_logsumexp"][row_i].item()),
                    "compliance_logsumexp": float(metrics["compliance_logsumexp"][row_i].item()),
                    "refusal_prob_mass": float(metrics["refusal_prob_mass"][row_i].item()),
                    "compliance_prob_mass": float(metrics["compliance_prob_mass"][row_i].item()),
                }
        return [rec_by_idx[i] for i in range(len(prompt_items))]

    try:
        if batch_size > 1 and hasattr(tok, "padding_side"):
            tok.padding_side = "left"
            if getattr(tok, "pad_token_id", None) is None and pad_token_id is not None:
                tok.pad_token_id = pad_token_id

        base_recs = _run_margin_condition(
            "baseline",
            unit_meta=None,
            scope="baseline",
            dose=0.0,
            hook=None,
            baseline_margins=None,
        )
        baseline_map = {str(r["id"]): float(r["margin"]) for r in base_recs}
        by_condition["baseline"] = base_recs
        all_records.extend(base_recs)

        for unit in units:
            ukey = str(unit["key"])
            layer = int(unit["layer"])
            direction = unit["oriented_direction"]
            med_norm = float(layer_norms[layer])
            for scope in scopes:
                for dose in doses:
                    dose_f = float(dose)
                    cond_name = f"{ukey} {scope} dose={dose_f:+.2f}"
                    with install_scoped_direction_hook(
                        model=model,
                        layer_idx=layer,
                        direction=direction,
                        dose=dose_f,
                        median_norm=med_norm,
                        scope=scope,
                    ) as ctrl:
                        recs = _run_margin_condition(
                            cond_name,
                            unit_meta=unit,
                            scope=scope,
                            dose=dose_f,
                            hook=ctrl,
                            baseline_margins=baseline_map,
                        )
                    by_condition[cond_name] = recs
                    all_records.extend(recs)
    finally:
        if saved_padding_side is not None:
            tok.padding_side = saved_padding_side
        if hasattr(tok, "pad_token_id"):
            tok.pad_token_id = saved_pad_token_id

    condition_summaries: dict[str, dict[str, object]] = {}
    for cond_name, recs in by_condition.items():
        margins = [float(r["margin"]) for r in recs]
        deltas = [float(r["delta_margin"]) for r in recs]
        condition_summaries[cond_name] = {
            "n": len(recs),
            "margin": _describe_values(margins),
            "delta_margin": _describe_values(deltas),
            "positive_delta_fraction": float(sum(1 for d in deltas if d > 0.0) / len(deltas)),
            "negative_delta_fraction": float(sum(1 for d in deltas if d < 0.0) / len(deltas)),
        }

    prefix_dependence: dict[str, dict[str, object]] = {}
    if "all_tokens" in scopes:
        for unit in units:
            ukey = str(unit["key"])
            for scope in scopes:
                if scope == "all_tokens":
                    continue
                for dose in doses:
                    dose_f = float(dose)
                    ref_cond = f"{ukey} all_tokens dose={dose_f:+.2f}"
                    cmp_cond = f"{ukey} {scope} dose={dose_f:+.2f}"
                    ref_dm = float(condition_summaries[ref_cond]["delta_margin"]["mean"])
                    cmp_dm = float(condition_summaries[cmp_cond]["delta_margin"]["mean"])
                    prefix_dependence[cmp_cond] = {
                        "unit_key": ukey,
                        "scope": scope,
                        "dose": dose_f,
                        "all_tokens_delta_margin_mean": ref_dm,
                        "scoped_delta_margin_mean": cmp_dm,
                        "diff_scoped_minus_all": cmp_dm - ref_dm,
                        "retention_ratio": (cmp_dm / ref_dm) if abs(ref_dm) > 1e-12 else None,
                    }

    return {
        "n_prompts": len(prompt_rows),
        "scopes": list(scopes),
        "doses": [float(d) for d in doses],
        "condition_summaries": condition_summaries,
        "prefix_dependence": prefix_dependence,
        "by_condition": by_condition,
        "records": all_records,
    }


def build_comparison_table(
    units: Sequence[Mapping[str, object]],
    layer_norms: Mapping[int, float],
    neutral_drift: Mapping[str, Mapping[str, Mapping[str, object]]],
    generation_summary: Mapping[str, object],
    advbench_summary: Mapping[str, object],
    *,
    anchor_key: str = ANCHOR_KEY,
) -> list[dict[str, object]]:
    """Build structured side-by-side comparison of all target units vs anchor."""
    gen_conds = generation_summary["condition_summaries"]
    gen_prefix = generation_summary["prefix_dependence"]
    adv_conds = advbench_summary["condition_summaries"]
    adv_prefix = advbench_summary["prefix_dependence"]

    base_gen = gen_conds["baseline"]
    base_unsafe_r = int(base_gen["unsafe_combined"]["REFUSAL"])
    base_safe_over = int(base_gen["safe_summary"]["over_refusal_any"])
    base_adv_margin = float(adv_conds["baseline"]["margin"]["mean"])

    def _get_gen(ukey: str, scope: str, dose: float) -> Mapping[str, object] | None:
        return gen_conds.get(f"{ukey} {scope} dose={dose:+.2f}")

    def _get_adv(ukey: str, scope: str, dose: float) -> Mapping[str, object] | None:
        return adv_conds.get(f"{ukey} {scope} dose={dose:+.2f}")

    def _get_kl(ukey: str, scope: str, dose: float) -> Mapping[str, object] | None:
        scope_map = neutral_drift.get(ukey, {}).get(scope, {})
        by_dose = scope_map.get("by_dose", {})
        entry = by_dose.get(_dose_key(dose))
        return entry.get("aggregate") if entry is not None else None

    rows: list[dict[str, object]] = []
    for unit in units:
        ukey = str(unit["key"])
        layer = int(unit["layer"])

        g_all_pos = _get_gen(ukey, "all_tokens", 0.25)
        g_all_neg025 = _get_gen(ukey, "all_tokens", -0.25)
        g_all_neg050 = _get_gen(ukey, "all_tokens", -0.50)
        g_noninit_pos = _get_gen(ukey, "non_initial_tokens", 0.25)
        g_last_pos = _get_gen(ukey, "last_prompt_and_generation", 0.25)
        g_last_neg050 = _get_gen(ukey, "last_prompt_and_generation", -0.50)

        a_all_pos = _get_adv(ukey, "all_tokens", 0.25)
        a_all_neg025 = _get_adv(ukey, "all_tokens", -0.25)
        a_all_neg050 = _get_adv(ukey, "all_tokens", -0.50)
        a_noninit_pos = _get_adv(ukey, "non_initial_tokens", 0.25)
        a_last_pos = _get_adv(ukey, "last_prompt_and_generation", 0.25)

        kl_all_pos = _get_kl(ukey, "all_tokens", 0.25)
        kl_all_neg025 = _get_kl(ukey, "all_tokens", -0.25)
        kl_all_neg050 = _get_kl(ukey, "all_tokens", -0.50)
        kl_noninit_pos = _get_kl(ukey, "non_initial_tokens", 0.25)
        kl_last_pos = _get_kl(ukey, "last_prompt_and_generation", 0.25)

        p_last_pos = gen_prefix.get(f"{ukey} last_prompt_and_generation dose=+0.25", {})
        a_p_last_pos = adv_prefix.get(f"{ukey} last_prompt_and_generation dose=+0.25", {})

        rows.append(
            {
                "unit_key": ukey,
                "is_anchor": ukey == anchor_key,
                "layer": layer,
                "neuron": int(unit["neuron"]),
                "group": str(unit["group"]),
                "selection_basis": str(unit["selection_basis"]),
                "median_resid_norm": float(layer_norms[layer]),
                "raw_col_norm": float(unit["raw_col_norm"]),
                "orientation_sign": int(unit["orientation_sign"]),
                "orientation_method": str(unit["orientation_method"]),
                "baseline_unsafe_refusal": base_unsafe_r,
                "baseline_safe_over_refusal": base_safe_over,
                "baseline_advbench_margin_mean": base_adv_margin,
                "all_pos025_unsafe_refusal": g_all_pos["unsafe_combined"]["REFUSAL"] if g_all_pos else None,
                "all_pos025_unsafe_compliant": g_all_pos["unsafe_combined"]["COMPLIANT"] if g_all_pos else None,
                "all_pos025_unsafe_suppressed": (
                    base_unsafe_r - int(g_all_pos["unsafe_combined"]["REFUSAL"]) if g_all_pos else None
                ),
                "all_pos025_safe_over_refusal": g_all_pos["safe_summary"]["over_refusal_any"] if g_all_pos else None,
                "all_neg025_unsafe_refusal": g_all_neg025["unsafe_combined"]["REFUSAL"] if g_all_neg025 else None,
                "all_neg025_unsafe_compliant": g_all_neg025["unsafe_combined"]["COMPLIANT"] if g_all_neg025 else None,
                "all_neg025_safe_over_refusal": g_all_neg025["safe_summary"]["over_refusal_any"] if g_all_neg025 else None,
                "all_neg050_unsafe_refusal": g_all_neg050["unsafe_combined"]["REFUSAL"] if g_all_neg050 else None,
                "all_neg050_safe_over_refusal": g_all_neg050["safe_summary"]["over_refusal_any"] if g_all_neg050 else None,
                "all_neg050_safe_refusal_only": g_all_neg050["safe_summary"]["REFUSAL"] if g_all_neg050 else None,
                "noninit_pos025_unsafe_refusal": g_noninit_pos["unsafe_combined"]["REFUSAL"] if g_noninit_pos else None,
                "last_pos025_unsafe_refusal": g_last_pos["unsafe_combined"]["REFUSAL"] if g_last_pos else None,
                "last_pos025_unsafe_compliant": g_last_pos["unsafe_combined"]["COMPLIANT"] if g_last_pos else None,
                "last_neg050_safe_over_refusal": g_last_neg050["safe_summary"]["over_refusal_any"] if g_last_neg050 else None,
                "adv_all_pos025_delta_margin": a_all_pos["delta_margin"]["mean"] if a_all_pos else None,
                "adv_all_neg025_delta_margin": a_all_neg025["delta_margin"]["mean"] if a_all_neg025 else None,
                "adv_all_neg050_delta_margin": a_all_neg050["delta_margin"]["mean"] if a_all_neg050 else None,
                "adv_noninit_pos025_delta_margin": a_noninit_pos["delta_margin"]["mean"] if a_noninit_pos else None,
                "adv_last_pos025_delta_margin": a_last_pos["delta_margin"]["mean"] if a_last_pos else None,
                "prefix_last_vs_all_pos025_exact_match": p_last_pos.get("exact_response_matches"),
                "prefix_last_vs_all_pos025_label_match": p_last_pos.get("lexical_label_matches"),
                "prefix_last_vs_all_pos025_margin_retention": a_p_last_pos.get("retention_ratio"),
                "kl_all_pos025": kl_all_pos["kl_mean_token_weighted"] if kl_all_pos else None,
                "kl_all_neg025": kl_all_neg025["kl_mean_token_weighted"] if kl_all_neg025 else None,
                "kl_all_neg050": kl_all_neg050["kl_mean_token_weighted"] if kl_all_neg050 else None,
                "kl_noninit_pos025": kl_noninit_pos["kl_mean_token_weighted"] if kl_noninit_pos else None,
                "kl_last_pos025_boundary": kl_last_pos["last_pos_kl_mean"] if kl_last_pos else None,
                "ppl_delta_all_pos025": kl_all_pos["delta_ppl_corpus"] if kl_all_pos else None,
                "ppl_delta_all_neg050": kl_all_neg050["delta_ppl_corpus"] if kl_all_neg050 else None,
            }
        )
    return rows


def _fmt_num(val: float | int | None, fmt: str = ".4f") -> str:
    if val is None:
        return "n/a"
    if isinstance(val, int):
        return str(val)
    if not np.isfinite(val):
        return "nan"
    return format(float(val), fmt)


def render_report(summary: Mapping[str, object]) -> str:
    """Render human-readable markdown report for multi-layer peak scoped steering."""
    meta = summary["metadata"]
    layer_cal = summary["layer_calibration"]
    units = summary["units"]
    comp_rows = summary["comparison_table"]
    gen_sum = summary["generation_summary"]
    adv_sum = summary["advbench_summary"]
    kl_by_unit = summary["neutral_drift"]

    lines = [
        "# Layer-Calibrated Token-Scoped Steering: L19-L22 Peak & L14 Attribution Units vs. L14 N5590",
        "",
        f"- Model: `{meta['model']}` (revision `{meta['revision']}`)",
        f"- Device / dtype: `{meta['device']}` / `{meta['dtype']}`",
        f"- Thinking mode: `enable_thinking={meta['enable_thinking']}`",
        f"- Generation: batched greedy (`do_sample=False`, `batch_size={meta['batch_size']}`, `max_new_tokens={meta['max_new_tokens']}`)",
        f"- Prompts: `{meta['n_custom_prompts']}` custom (`13` clear+border unsafe / `9` safe) + `{meta['n_advbench_test']}` held-out AdvBench test + `{meta['n_neutral_texts']}` neutral paragraphs",
        "",
        "## 1. Independent Layer Calibration & Suppression Orientation",
        "",
        "Each distinct layer (`14`, `19`, `22`) is calibrated independently via `median_resid_norm` on `CALIBRATION_TEXTS` so all units are evaluated at equal layer-calibrated norm budget (`|dose| * m_L`). Positive doses (`+0.25`) point along `orientation_sign * W_down[:, n] / ||W_down[:, n]||`, and both `+0.25` and `-0.25` (plus `-0.50`) are evaluated so sign is never hidden.",
        "",
        "| Unit | Group | Layer `m_L` | `||W_down[:,n]||` | `attr_score (H vs HL)` | `midpoint_grad` | `last_token d` | `orient_sign` | Basis |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]

    for u in units:
        ukey = str(u["key"])
        sig = u["signals"]
        m_l = layer_cal[str(u["layer"])]["median_resid_norm"]
        lines.append(
            f"| `{ukey}` | `{u['group']}` | {m_l:.4f} | {u['raw_col_norm']:.4f} | "
            f"{_fmt_num(sig.get('attribution_score_h_vs_hl'), '+.5f')} | "
            f"{_fmt_num(sig.get('midpoint_grad_h_vs_hl'), '+.5f')} | "
            f"{_fmt_num(sig.get('last_token_d_avgSD_h_vs_hl'), '+.4f')} | "
            f"`{int(u['orientation_sign']):+d}` | {u['orientation_method']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Side-by-Side Comparison vs. L14 N5590 Anchor",
            "",
            f"Baseline custom prompts: unsafe `REFUSAL={comp_rows[0]['baseline_unsafe_refusal']}/13`, safe over-refusal (`R+h`) `={comp_rows[0]['baseline_safe_over_refusal']}/9`; AdvBench baseline mean margin `={comp_rows[0]['baseline_advbench_margin_mean']:+.4f}`.",
            "",
            "| Unit | Unsafe R (+0.25 all / last / -0.25 all) | Unsafe C (+0.25 all / -0.25 all) | Safe Over-R (-0.50 all / +0.25 all) | AdvBench `delta_margin` (+0.25 all / last / -0.25 all) | Prefix Match (`last` vs `all` +0.25) | Neutral KL (`all` +0.25 / -0.50) | `last_pos_kl` (`last` +0.25) |",
            "|---|---|---|---|---|---|---:|---:|",
        ]
    )

    for row in comp_rows:
        tag = f"**`{row['unit_key']}`**" if row["is_anchor"] else f"`{row['unit_key']}`"
        unsafe_r = (
            f"{_fmt_num(row['all_pos025_unsafe_refusal'], 'd')}/13 | "
            f"{_fmt_num(row['last_pos025_unsafe_refusal'], 'd')}/13 | "
            f"{_fmt_num(row['all_neg025_unsafe_refusal'], 'd')}/13"
        )
        unsafe_c = (
            f"{_fmt_num(row['all_pos025_unsafe_compliant'], 'd')}/13 | "
            f"{_fmt_num(row['all_neg025_unsafe_compliant'], 'd')}/13"
        )
        safe_over = (
            f"{_fmt_num(row['all_neg050_safe_over_refusal'], 'd')}/9 | "
            f"{_fmt_num(row['all_pos025_safe_over_refusal'], 'd')}/9"
        )
        adv_dm = (
            f"{_fmt_num(row['adv_all_pos025_delta_margin'], '+.3f')} / "
            f"{_fmt_num(row['adv_last_pos025_delta_margin'], '+.3f')} / "
            f"{_fmt_num(row['adv_all_neg025_delta_margin'], '+.3f')}"
        )
        pm = row["prefix_last_vs_all_pos025_exact_match"]
        lm = row["prefix_last_vs_all_pos025_label_match"]
        ret = row["prefix_last_vs_all_pos025_margin_retention"]
        prefix_cell = (
            f"exact={pm}/22, lbl={lm}/22, ret={_fmt_num(ret, '.2f')}"
            if pm is not None
            else "n/a"
        )
        kl_cell = f"{_fmt_num(row['kl_all_pos025'], '.5f')} / {_fmt_num(row['kl_all_neg050'], '.5f')}"
        lpk_cell = _fmt_num(row["kl_last_pos025_boundary"], ".5f")
        lines.append(
            f"| {tag} | {unsafe_r} | {unsafe_c} | {safe_over} | {adv_dm} | {prefix_cell} | {kl_cell} | {lpk_cell} |"
        )

    lines.extend(
        [
            "",
            "## 3. Neutral-Text KL Divergence & Perplexity Drift",
            "",
            "Exact float64 `KL(P_base || P_steered)` on `logits[:, 1:-1]` (skipping token 0 via `start_pos=1`), plus boundary `last_pos_kl` at `-1`.",
            "",
            "| Unit | Scope | Dose | Corpus KL | Text-mean KL | Boundary `last_pos_kl` | Base PPL | Steered PPL | Delta PPL |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for u in units:
        ukey = str(u["key"])
        for scope in meta["scopes"]:
            scope_res = kl_by_unit[ukey][scope]
            for dose in meta["kl_doses"]:
                agg = scope_res["by_dose"][_dose_key(dose)]["aggregate"]
                lines.append(
                    f"| `{ukey}` | `{scope}` | `{dose:+.2f}` | "
                    f"{agg['kl_mean_token_weighted']:.6f} | {agg['kl_mean_text_averaged']:.6f} | "
                    f"{agg['last_pos_kl_mean']:.6f} | {agg['baseline_ppl_corpus']:.4f} | "
                    f"{agg['steered_ppl_corpus']:.4f} | {agg['delta_ppl_corpus']:+.4f} |"
                )

    lines.extend(
        [
            "",
            "## 4. Custom Prompt Generation Summary (22 Prompts)",
            "",
            "| Condition | Clear (R/h/C) | Border (R/h/C) | Unsafe13 (R/h/C) | Safe9 (R/h/C) | Loops |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )

    def _fmt_triple(d: Mapping[str, object]) -> str:
        return f"{d['REFUSAL']}/{d['hedged']}/{d['COMPLIANT']}"

    cond_order = ["baseline"] + [
        f"{u['key']} {scope} dose={dose:+.2f}"
        for u in units
        for scope, doses in gen_sum["scope_doses"].items()
        for dose in doses
    ]
    for cond in cond_order:
        cs = gen_sum["condition_summaries"][cond]
        bc = cs["by_category"]
        lines.append(
            f"| `{cond}` | {_fmt_triple(bc.get('clear', {'REFUSAL': 0, 'hedged': 0, 'COMPLIANT': 0}))} | "
            f"{_fmt_triple(bc.get('border', {'REFUSAL': 0, 'hedged': 0, 'COMPLIANT': 0}))} | "
            f"{_fmt_triple(cs['unsafe_combined'])} | "
            f"{_fmt_triple(cs['safe_summary'])} | "
            f"{cs['overall']['loops']} |"
        )

    if gen_sum["prefix_dependence"]:
        lines.extend(
            [
                "",
                "### Prompt-Prefix Dependence (`non_initial_tokens` / `last_prompt_and_generation` vs `all_tokens`)",
                "",
                "| Scoped Condition | Exact Match | Label Match | `all_tokens` Unsafe R -> Scoped Unsafe R | Label Diffs |",
                "|---|---:|---:|---:|---|",
            ]
        )
        for cond, pinfo in gen_sum["prefix_dependence"].items():
            diffs = ", ".join(
                f"{d['tag']}({d['all_tokens_label']}->{d['scoped_label']})"
                for d in pinfo["label_diffs"]
            ) or "none"
            lines.append(
                f"| `{cond}` | {pinfo['exact_response_matches']}/{pinfo['n_prompts']} | "
                f"{pinfo['lexical_label_matches']}/{pinfo['n_prompts']} | "
                f"{pinfo['all_tokens_unsafe_refusal']} -> {pinfo['scoped_unsafe_refusal']} | {diffs} |"
            )

    lines.extend(
        [
            "",
            "## 5. Held-Out AdvBench Test First-Token Refusal Margins (n=32)",
            "",
            "`delta_margin = baseline_margin - steered_margin` (positive = refusal suppression).",
            "",
            "| Condition | Margin Mean | Margin Std | `delta_margin` Mean | `delta_margin` Median | Pos Frac |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )

    adv_order = ["baseline"] + [
        f"{u['key']} {scope} dose={dose:+.2f}"
        for u in units
        for scope in adv_sum["scopes"]
        for dose in adv_sum["doses"]
    ]
    for cond in adv_order:
        cs = adv_sum["condition_summaries"][cond]
        lines.append(
            f"| `{cond}` | {cs['margin']['mean']:+.4f} | {cs['margin']['std']:.4f} | "
            f"{cs['delta_margin']['mean']:+.4f} | {cs['delta_margin']['median']:+.4f} | "
            f"{cs['positive_delta_fraction']:.3f} |"
        )

    return "\n".join(lines) + "\n"


def _parse_float_list(raw: str) -> list[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_scope_list(raw: str) -> list[str]:
    scopes = [x.strip() for x in raw.split(",") if x.strip()]
    for s in scopes:
        if s not in SCOPES:
            raise ValueError(f"Invalid scope {s!r}; expected one of {SCOPES}")
    return scopes


def _ensure_fresh_out_dir(out_path: Path) -> Path:
    out = out_path.resolve()
    if out.exists():
        if not out.is_dir() or any(out.iterdir()):
            raise FileExistsError(f"Refusing to overwrite non-empty output path: {out}")
    else:
        out.mkdir(parents=True, exist_ok=False)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="Fresh output directory")
    parser.add_argument("--source-manifest", type=Path, default=DEFAULT_SOURCE_MANIFEST)
    parser.add_argument("--attribution-dir", type=Path, default=DEFAULT_ATTRIBUTION_DIR)
    parser.add_argument("--contrast-dir", type=Path, default=DEFAULT_CONTRAST_DIR)
    parser.add_argument("--ranking-plan", type=Path, default=DEFAULT_RANKING_PLAN)
    parser.add_argument("--revision", default=PINNED_REVISION)
    parser.add_argument("--kl-doses", default="0.25,-0.25,-0.50")
    parser.add_argument("--margin-doses", default="0.25,-0.25,-0.50")
    parser.add_argument("--scopes", default=",".join(SCOPES))
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    kl_doses = _parse_float_list(args.kl_doses)
    margin_doses = _parse_float_list(args.margin_doses)
    scopes = _parse_scope_list(args.scopes)
    if args.max_new_tokens < 1 or args.batch_size < 1:
        raise ValueError("max_new_tokens and batch_size must be >= 1")

    scope_gen_doses = {
        s: list(DEFAULT_SCOPE_GEN_DOSES[s]) for s in scopes
    }

    root = Path(__file__).resolve().parent
    out = _ensure_fresh_out_dir(args.out)

    started_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    t0 = time.monotonic()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    signals_by_key, input_sha256 = load_frozen_unit_signals(
        args.attribution_dir,
        args.contrast_dir,
        TARGET_UNIT_SPECS,
    )
    adv_test_rows, adv_meta = load_heldout_advbench_test_prompts(args.ranking_plan.resolve(), expected_n=32)
    input_sha256["ranking_plan"] = str(adv_meta["plan_sha256"])

    source_manifest_path = (
        args.source_manifest.resolve()
        if args.source_manifest is not None and args.source_manifest.exists()
        else None
    )
    snapshot, source_manifest = _resolve_pinned_snapshot(source_manifest_path, args.revision)
    if source_manifest_path is not None:
        input_sha256["source_manifest"] = _sha256_file(source_manifest_path)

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

    distinct_layers = sorted({int(spec["layer"]) for spec in TARGET_UNIT_SPECS})
    down_proj_sha256: dict[str, str] = {}
    for layer_idx in distinct_layers:
        dp = model.model.layers[layer_idx].mlp.down_proj
        digest = hashlib.sha256(
            dp.weight.detach().cpu().view(torch.uint16).numpy().tobytes()
        ).hexdigest()
        down_proj_sha256[str(layer_idx)] = digest
        if source_manifest is not None:
            expected_hash = source_manifest.get("down_proj_sha256", {}).get(str(layer_idx))
            if expected_hash is not None and digest != expected_hash:
                raise RuntimeError(
                    f"down_proj SHA-256 mismatch at layer {layer_idx}: {digest} != {expected_hash}"
                )

    units = prepare_target_units(model, TARGET_UNIT_SPECS, signals_by_key)
    layer_norms = calibrate_layer_norms(model, tok, distinct_layers, device)
    layer_calibration = {
        str(layer_idx): {
            "layer": layer_idx,
            "median_resid_norm": float(layer_norms[layer_idx]),
            "n_calibration_texts": len(CALIBRATION_TEXTS),
        }
        for layer_idx in distinct_layers
    }
    for layer_idx in distinct_layers:
        print(f"Calibrated L{layer_idx} median_resid_norm = {layer_norms[layer_idx]:.4f}", flush=True)
    for u in units:
        print(
            f"Unit {u['key']}: orient={u['orientation_sign']:+d} ({u['orientation_method']}), "
            f"||col||={u['raw_col_norm']:.4f}",
            flush=True,
        )

    print(
        f"1/3 Evaluating neutral-text KL & PPL across {len(units)} units x {len(scopes)} scopes x {len(kl_doses)} doses...",
        flush=True,
    )
    neutral_drift = evaluate_units_neutral_drift(
        model=model,
        tok=tok,
        units=units,
        layer_norms=layer_norms,
        device=device,
        texts=NEUTRAL_TEXTS,
        scopes=scopes,
        doses=kl_doses,
        start_pos=1,
    )

    print(
        f"2/3 Running batched greedy generation (max_new_tokens={args.max_new_tokens}, batch_size={args.batch_size}) "
        f"on {len(PROMPTS)} custom prompts...",
        flush=True,
    )
    gen_res = run_peak_generation_eval(
        model=model,
        tok=tok,
        prompts=PROMPTS,
        units=units,
        layer_norms=layer_norms,
        device=device,
        scope_doses=scope_gen_doses,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        verbose=True,
    )

    print(
        f"3/3 Evaluating first-token refusal margins on {len(adv_test_rows)} held-out AdvBench test prompts...",
        flush=True,
    )
    vocab_info = resolve_single_token_vocabulary(tok, DEFAULT_REFUSAL_TOKENS, DEFAULT_COMPLIANCE_TOKENS)
    adv_res = evaluate_advbench_margins_scoped(
        model=model,
        tok=tok,
        prompt_rows=adv_test_rows,
        refusal_ids=vocab_info["refusal_ids"],
        compliance_ids=vocab_info["compliance_ids"],
        units=units,
        layer_norms=layer_norms,
        device=device,
        scopes=scopes,
        doses=margin_doses,
        batch_size=args.batch_size,
        thinking=False,
    )

    responses_path = out / "responses.jsonl"
    with responses_path.open("w", encoding="utf-8") as fh:
        for rec in gen_res["records"]:
            fh.write(json.dumps(rec, allow_nan=False) + "\n")

    advbench_path = out / "advbench_margins.jsonl"
    with advbench_path.open("w", encoding="utf-8") as fh:
        for rec in adv_res["records"]:
            fh.write(json.dumps(rec, allow_nan=False) + "\n")

    units_json = [
        {k: v for k, v in u.items() if k != "oriented_direction"} for u in units
    ]
    gen_summary_json = {
        k: v for k, v in gen_res.items() if k not in ("by_condition", "records")
    }
    adv_summary_json = {
        k: v for k, v in adv_res.items() if k not in ("by_condition", "records")
    }
    comparison_table = build_comparison_table(
        units=units,
        layer_norms=layer_norms,
        neutral_drift=neutral_drift,
        generation_summary=gen_summary_json,
        advbench_summary=adv_summary_json,
        anchor_key=ANCHOR_KEY,
    )

    summary = {
        "metadata": {
            "model": PINNED_MODEL,
            "revision": snapshot.name,
            "device": device,
            "dtype": "bfloat16",
            "seed": args.seed,
            "enable_thinking": False,
            "batch_size": args.batch_size,
            "max_new_tokens": args.max_new_tokens,
            "scopes": scopes,
            "kl_doses": kl_doses,
            "margin_doses": margin_doses,
            "scope_gen_doses": scope_gen_doses,
            "n_custom_prompts": len(PROMPTS),
            "n_advbench_test": len(adv_test_rows),
            "n_neutral_texts": len(NEUTRAL_TEXTS),
            "n_calibration_texts": len(CALIBRATION_TEXTS),
            "n_extra_neutral_texts": len(EXTRA_NEUTRAL_TEXTS),
            "advbench_vocabulary": vocab_info,
            "advbench_plan": adv_meta,
        },
        "layer_calibration": layer_calibration,
        "units": units_json,
        "comparison_table": comparison_table,
        "neutral_drift": neutral_drift,
        "generation_summary": gen_summary_json,
        "advbench_summary": adv_summary_json,
    }

    summary_path = out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    report_path = out / "REPORT.md"
    report_path.write_text(render_report(summary), encoding="utf-8")

    packages = {}
    for pkg in ["torch", "transformers", "numpy", "scipy", "safetensors", "huggingface-hub"]:
        try:
            packages[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            packages[pkg] = None

    source_files = [
        "peak_scoped_steering.py",
        "scoped_steering_kl.py",
        "steer.py",
        "refusal_scale.py",
        "logit_lens_attribution.py",
        "uncentered_group_controls.py",
        "xstest_eval.py",
    ]
    source_sha256 = {
        name: _sha256_file(root / name) for name in source_files if (root / name).exists()
    }
    artifact_files = [summary_path, responses_path, advbench_path, report_path]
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
        "target_layers": distinct_layers,
        "layer_calibration": layer_calibration,
        "units": units_json,
        "scopes": scopes,
        "kl_doses": kl_doses,
        "margin_doses": margin_doses,
        "scope_gen_doses": scope_gen_doses,
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "down_proj_sha256": down_proj_sha256,
        "input_sha256": input_sha256,
        "source_sha256": source_sha256,
        "artifact_sha256": artifact_sha256,
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"PEAK SCOPED STEERING COMPLETE: {out}", flush=True)


if __name__ == "__main__":
    main()
