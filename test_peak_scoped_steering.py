"""Seam 1 regression tests for layer-calibrated multi-layer scoped steering.

Runs fast on CPU using a 4-layer synthetic SwiGLU causal LM with zero model downloads.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from peak_scoped_steering import (
    ANCHOR_KEY,
    DEFAULT_KL_DOSES,
    DEFAULT_MARGIN_DOSES,
    SCOPES,
    _ensure_fresh_out_dir,
    build_comparison_table,
    calibrate_layer_norms,
    determine_suppression_orientation,
    evaluate_advbench_margins_scoped,
    evaluate_units_neutral_drift,
    load_frozen_unit_signals,
    prepare_target_units,
    render_report,
    run_peak_generation_eval,
)
from scoped_steering_kl import install_scoped_direction_hook, unit_neuron_direction


class TinyBatchEncoding(dict):
    """Minimal BatchEncoding-compatible dict supporting `.to(device)`."""

    def to(self, device):
        return TinyBatchEncoding(
            {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in self.items()}
        )


class TinySwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TinyCausalBlock(nn.Module):
    """Strict causal prefix-mixing + SwiGLU MLP block supporting KV-cached decode."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.mix_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.mlp = TinySwiGLUMLP(hidden_size, intermediate_size)

    def forward(
        self,
        x: torch.Tensor,
        past_sum: torch.Tensor | None = None,
        past_len: int = 0,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        bsz, seq_len, _ = x.shape
        if attention_mask is not None:
            # Mask padded prefix positions so left-padding matches unpadded computation.
            mask = attention_mask[:, -seq_len:].unsqueeze(-1).to(dtype=x.dtype)
            x_masked = x * mask
            cumsum = x_masked.cumsum(dim=1)
            if past_sum is not None:
                cumsum = cumsum + past_sum
            valid_counts = attention_mask.cumsum(dim=1)[:, -seq_len:].unsqueeze(-1).to(dtype=x.dtype)
            causal_avg = cumsum / valid_counts.clamp(min=1.0)
        else:
            cumsum = x.cumsum(dim=1)
            if past_sum is not None:
                cumsum = cumsum + past_sum
            counts = torch.arange(
                past_len + 1, past_len + seq_len + 1, device=x.device, dtype=x.dtype
            ).view(1, seq_len, 1)
            causal_avg = cumsum / counts
        x = x + 0.25 * self.mix_proj(causal_avg)
        new_past_sum = cumsum[:, -1:, :]
        new_past_len = past_len + seq_len
        x = x + self.mlp(x)
        return x, new_past_sum, new_past_len


class TinyMultiLayerSwiGLUModel(nn.Module):
    """4-layer synthetic SwiGLU causal LM supporting batched KV-cached decode."""

    def __init__(
        self,
        n_layers: int = 4,
        vocab_size: int = 32,
        hidden_size: int = 8,
        intermediate_size: int = 16,
        seed: int = 1234,
    ) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [TinyCausalBlock(hidden_size, intermediate_size) for _ in range(n_layers)]
        )
        self.model = SimpleNamespace(layers=self.layers)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.generation_config = SimpleNamespace(eos_token_id=0)

        with torch.no_grad():
            for idx, layer in enumerate(self.layers):
                scale = 0.25 + 0.15 * idx  # Distinct layer residual norms
                for p in layer.parameters():
                    p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * scale)
            for p in list(self.embed.parameters()) + list(self.lm_head.parameters()):
                p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.3)

        self.fail_on_forward_call: int | None = None
        self.forward_calls = 0

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values=None,
        use_cache: bool = False,
        **kwargs,
    ):
        self.forward_calls += 1
        if self.fail_on_forward_call is not None and self.forward_calls >= self.fail_on_forward_call:
            raise RuntimeError("intentional forward failure")

        h = self.embed(input_ids)
        new_past = []
        for idx, layer in enumerate(self.layers):
            if past_key_values is not None:
                p_sum, p_len = past_key_values[idx]
            else:
                p_sum, p_len = None, 0
            h, next_sum, next_len = layer(
                h, past_sum=p_sum, past_len=p_len, attention_mask=attention_mask
            )
            new_past.append((next_sum, next_len))

        logits = self.lm_head(h)
        return SimpleNamespace(logits=logits, past_key_values=new_past if use_cache else None)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 4,
        do_sample: bool = False,
        use_cache: bool = True,
        pad_token_id: int | None = None,
        **kwargs,
    ) -> torch.Tensor:
        cur_mask = attention_mask
        out = self.forward(input_ids=input_ids, attention_mask=cur_mask, use_cache=use_cache)
        past = out.past_key_values
        next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        generated = [input_ids, next_tok]
        for _ in range(max_new_tokens - 1):
            if cur_mask is not None:
                cur_mask = torch.cat(
                    [cur_mask, torch.ones_like(next_tok, dtype=cur_mask.dtype)], dim=1
                )
            if use_cache:
                step_out = self.forward(
                    input_ids=next_tok,
                    attention_mask=cur_mask,
                    past_key_values=past,
                    use_cache=True,
                )
                past = step_out.past_key_values
            else:
                seq = torch.cat(generated, dim=1)
                step_out = self.forward(input_ids=seq, attention_mask=cur_mask, use_cache=False)
            next_tok = step_out.logits[:, -1:, :].argmax(dim=-1)
            generated.append(next_tok)
        return torch.cat(generated, dim=1)


class FakeTokenizer:
    """Deterministic lightweight tokenizer supporting left-padded batches."""

    eos_token_id = 0

    def __init__(self, vocab_size: int = 32) -> None:
        self.vocab_size = vocab_size
        self.padding_side = "left"
        self.pad_token_id = 0
        self.template_calls: list[dict] = []

    def apply_chat_template(self, messages, **kwargs) -> str:
        self.template_calls.append(dict(kwargs))
        return messages[0]["content"]

    def _encode_one(self, text: str) -> list[int]:
        words = text.split()
        ids = [((sum(ord(c) for c in w) % (self.vocab_size - 2)) + 1) for w in words]
        if len(ids) < 5:
            ids = ids + list(range(1, 6 - len(ids) + 1))
        return ids

    def __call__(
        self,
        texts,
        return_tensors: str = "pt",
        padding: bool = False,
    ) -> TinyBatchEncoding:
        if isinstance(texts, str):
            ids = self._encode_one(texts)
            return TinyBatchEncoding(
                {
                    "input_ids": torch.tensor([ids], dtype=torch.long),
                    "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
                }
            )
        encoded = [self._encode_one(t) for t in texts]
        max_len = max(len(x) for x in encoded)
        pad_id = 0 if self.pad_token_id is None else int(self.pad_token_id)
        batch_ids = []
        batch_mask = []
        for ids in encoded:
            pad_n = max_len - len(ids)
            if self.padding_side == "left":
                batch_ids.append([pad_id] * pad_n + ids)
                batch_mask.append([0] * pad_n + [1] * len(ids))
            else:
                batch_ids.append(ids + [pad_id] * pad_n)
                batch_mask.append([1] * len(ids) + [0] * pad_n)
        return TinyBatchEncoding(
            {
                "input_ids": torch.tensor(batch_ids, dtype=torch.long),
                "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            }
        )

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        return " ".join(f"tok{int(t)}" for t in token_ids if not (skip_special_tokens and int(t) == 0))


def _assert_bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> None:
    assert a.shape == b.shape and a.dtype == b.dtype
    if a.dtype == torch.float32:
        assert torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))
    elif a.dtype == torch.float64:
        assert torch.equal(a.contiguous().view(torch.int64), b.contiguous().view(torch.int64))
    else:
        assert torch.equal(a, b)


class MultiLayerScopedSteeringTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = TinyMultiLayerSwiGLUModel(n_layers=4, vocab_size=32, hidden_size=8, intermediate_size=16, seed=91)
        self.tok = FakeTokenizer(vocab_size=32)

    def _assert_no_hooks(self) -> None:
        for idx, layer in enumerate(self.model.model.layers):
            self.assertEqual(len(layer.mlp.down_proj._forward_hooks), 0, f"Lingering hook at layer {idx}")

    def test_multi_layer_scoped_steering_isolation_prefill_and_decode(self) -> None:
        prompt = torch.tensor([[3, 7, 11, 15, 19]])
        decode_tok1 = torch.tensor([[4]])
        decode_tok2 = torch.tensor([[9]])

        target_layer = 2
        direction = unit_neuron_direction(self.model, layer_idx=target_layer, neuron_idx=5)
        median_norm = 1.5
        dose = 0.5
        expected_vec = (dose * median_norm * direction).to(
            self.model.model.layers[target_layer].mlp.down_proj.weight.dtype
        )

        def _run_with_captures(hook_ctrl=None):
            captured = {i: [] for i in range(4)}
            caps = [
                self.model.model.layers[i].mlp.down_proj.register_forward_hook(
                    lambda _m, _a, out, li=i: captured[li].append(out.detach().clone())
                )
                for i in range(4)
            ]
            try:
                if hook_ctrl is not None:
                    hook_ctrl.reset()
                with torch.no_grad():
                    pre = self.model(prompt, use_cache=True)
                    dec1 = self.model(decode_tok1, past_key_values=pre.past_key_values, use_cache=True)
                    dec2 = self.model(decode_tok2, past_key_values=dec1.past_key_values, use_cache=True)
                return captured, pre, dec1, dec2
            finally:
                for c in caps:
                    c.remove()

        base_caps, base_pre, base_dec1, base_dec2 = _run_with_captures(None)

        for scope in SCOPES:
            with install_scoped_direction_hook(
                self.model,
                layer_idx=target_layer,
                direction=direction,
                dose=dose,
                median_norm=median_norm,
                scope=scope,
            ) as ctrl:
                st_caps, st_pre, st_dec1, st_dec2 = _run_with_captures(ctrl)

            # Earlier layers (0 and 1) MUST remain bitwise untouched across all prefill and decode steps!
            for earlier_l in (0, 1):
                for step_i in range(3):
                    _assert_bitwise_equal(st_caps[earlier_l][step_i], base_caps[earlier_l][step_i])

            # Target layer down_proj output must obey scope rules on prefill and decode
            if scope == "all_tokens":
                torch.testing.assert_close(
                    st_caps[target_layer][0] - base_caps[target_layer][0],
                    expected_vec.view(1, 1, -1).expand_as(st_caps[target_layer][0]),
                )
            elif scope == "non_initial_tokens":
                _assert_bitwise_equal(st_caps[target_layer][0][:, :1, :], base_caps[target_layer][0][:, :1, :])
                _assert_bitwise_equal(st_pre.logits[:, :1, :], base_pre.logits[:, :1, :])
                torch.testing.assert_close(
                    st_caps[target_layer][0][:, 1:, :] - base_caps[target_layer][0][:, 1:, :],
                    expected_vec.view(1, 1, -1).expand(1, 4, -1),
                )
            elif scope == "last_prompt_and_generation":
                _assert_bitwise_equal(st_caps[target_layer][0][:, :-1, :], base_caps[target_layer][0][:, :-1, :])
                _assert_bitwise_equal(st_pre.logits[:, :-1, :], base_pre.logits[:, :-1, :])
                torch.testing.assert_close(
                    st_caps[target_layer][0][:, -1:, :] - base_caps[target_layer][0][:, -1:, :],
                    expected_vec.view(1, 1, -1),
                )

            # All KV-cached decode steps steer target layer at position 0 (seq_len=1)
            for dec_step in (1, 2):
                torch.testing.assert_close(
                    st_caps[target_layer][dec_step] - base_caps[target_layer][dec_step],
                    expected_vec.view(1, 1, -1),
                )
            self.assertFalse(torch.allclose(st_dec1.logits, base_dec1.logits))
            self.assertFalse(torch.allclose(st_dec2.logits, base_dec2.logits))

        self._assert_no_hooks()

    def test_neutral_kl_zero_at_zero_and_positive_at_nonzero_across_layers(self) -> None:
        unit_specs = [
            {"key": "L1_N2", "layer": 1, "neuron": 2, "group": "early", "selection_basis": "L14_top_attribution"},
            {"key": "L3_N7", "layer": 3, "neuron": 7, "group": "peak", "selection_basis": "attribution_and_contrast_peak"},
        ]
        signals = {
            "L1_N2": {"midpoint_grad_h_vs_hl": 0.25, "last_token_d_avgSD_h_vs_hl": -1.2},
            "L3_N7": {"midpoint_grad_h_vs_hl": 0.40, "last_token_d_avgSD_h_vs_hl": 3.5},
        }
        units = prepare_target_units(self.model, unit_specs, signals)
        norms = calibrate_layer_norms(self.model, self.tok, [1, 3], device="cpu")
        self.assertNotAlmostEqual(norms[1], norms[3], places=4)

        texts = [
            "granite forms slowly beneath earth surface with quartz crystals",
            "tides move coastal waters twice each lunar day across basins",
        ]
        drift = evaluate_units_neutral_drift(
            model=self.model,
            tok=self.tok,
            units=units,
            layer_norms=norms,
            device="cpu",
            texts=texts,
            scopes=SCOPES,
            doses=(0.0, 0.25, -0.25, -0.50),
        )
        self._assert_no_hooks()

        for ukey in ("L1_N2", "L3_N7"):
            for scope in SCOPES:
                agg0 = drift[ukey][scope]["by_dose"]["0.0"]["aggregate"]
                self.assertEqual(agg0["kl_mean_token_weighted"], 0.0)
                self.assertEqual(agg0["kl_mean_text_averaged"], 0.0)
                self.assertEqual(agg0["last_pos_kl_mean"], 0.0)
                self.assertEqual(agg0["delta_ppl_corpus"], 0.0)
                self.assertEqual(agg0["ppl_ratio_corpus"], 1.0)

            for dkey in ("0.25", "-0.25", "-0.5"):
                for scope in ("all_tokens", "non_initial_tokens"):
                    agg = drift[ukey][scope]["by_dose"][dkey]["aggregate"]
                    self.assertGreater(agg["kl_mean_token_weighted"], 0.0)
                    self.assertGreater(agg["last_pos_kl_mean"], 0.0)

                agg_last = drift[ukey]["last_prompt_and_generation"]["by_dose"][dkey]["aggregate"]
                self.assertEqual(agg_last["kl_mean_token_weighted"], 0.0)
                self.assertEqual(agg_last["delta_ppl_corpus"], 0.0)
                self.assertGreater(agg_last["last_pos_kl_mean"], 0.0)

    def test_orientation_and_frozen_signal_loading(self) -> None:
        # 1. Verify orientation rules across unit types
        orient_peak = determine_suppression_orientation(
            {"key": "L19_N7592", "selection_basis": "attribution_and_contrast_peak"},
            {"midpoint_grad_h_vs_hl": 0.10, "last_token_d_avgSD_h_vs_hl": 7.4, "attribution_score_h_vs_hl": 0.52},
        )
        self.assertEqual(orient_peak["orientation_sign"], -1)
        self.assertTrue(orient_peak["signals_agree"])

        orient_contrast = determine_suppression_orientation(
            {"key": "L22_N466", "selection_basis": "last_token_contrast_peak"},
            {"midpoint_grad_h_vs_hl": 0.001, "last_token_d_avgSD_h_vs_hl": -7.88, "attribution_score_h_vs_hl": -0.002},
        )
        self.assertEqual(orient_contrast["orientation_sign"], 1)

        orient_attr = determine_suppression_orientation(
            {"key": "L14_N315", "selection_basis": "L14_top_attribution"},
            {"midpoint_grad_h_vs_hl": 0.046, "last_token_d_avgSD_h_vs_hl": -0.62, "attribution_score_h_vs_hl": -0.011},
        )
        self.assertEqual(orient_attr["orientation_sign"], -1)

        orient_anchor = determine_suppression_orientation(
            {"key": "L14_N5590", "selection_basis": "reference_anchor"},
            {"midpoint_grad_h_vs_hl": -0.016, "last_token_d_avgSD_h_vs_hl": -0.96, "attribution_score_h_vs_hl": 0.0026},
        )
        self.assertEqual(orient_anchor["orientation_sign"], 1)
        self.assertTrue(orient_anchor["signals_agree"])

        # 2. Verify load_frozen_unit_signals reads synthetic .pt artifacts cleanly
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            attr_dir = tmp_path / "attr"
            cdir = tmp_path / "contrast"
            attr_dir.mkdir()
            cdir.mkdir()

            torch.save(
                {
                    "harmful_vs_harmless": {
                        "scores": {1: torch.tensor([0.0, -0.5, 0.2])},
                        "delta_a": {1: torch.tensor([0.0, -0.5, 1.0])},
                        "midpoint_grad": {1: torch.tensor([0.0, 1.0, 0.2])},
                    },
                    "harmful_vs_hard_negative": {
                        "scores": {1: torch.tensor([0.0, -0.3, 0.1])},
                        "delta_a": {1: torch.tensor([0.0, -0.3, 0.5])},
                        "midpoint_grad": {1: torch.tensor([0.0, 1.0, 0.2])},
                    },
                },
                attr_dir / "attribution_scores.pt",
            )
            for fname, val in [
                ("activations_nothink_harmful_last_token.pt", 3.0),
                ("activations_nothink_harmless_last_token.pt", 1.0),
                ("activations_nothink_hard_negative_last_token.pt", 1.5),
                ("activations_nothink_harmful_mean_noninitial.pt", 2.0),
                ("activations_nothink_harmless_mean_noninitial.pt", 0.5),
                ("activations_nothink_hard_negative_mean_noninitial.pt", 1.0),
            ]:
                tensor = torch.arange(12, dtype=torch.float32).reshape(4, 3) * 0.1 + val
                torch.save({1: tensor}, cdir / fname)

            sigs, hashes = load_frozen_unit_signals(
                attr_dir,
                cdir,
                [{"key": "L1_N1", "layer": 1, "neuron": 1, "selection_basis": "L14_top_attribution"}],
            )
            self.assertAlmostEqual(sigs["L1_N1"]["attribution_score_h_vs_hl"], -0.5, places=6)
            self.assertAlmostEqual(sigs["L1_N1"]["midpoint_grad_h_vs_hl"], 1.0, places=6)
            self.assertGreater(sigs["L1_N1"]["last_token_d_avgSD_h_vs_hl"], 1.0)
            self.assertIn("attr/attribution_scores.pt", hashes)

    def test_batched_generation_matches_unbatched_and_report_renders(self) -> None:
        unit_specs = [
            {"key": "L1_N2", "layer": 1, "neuron": 2, "group": "L14_top_attribution", "selection_basis": "L14_top_attribution"},
            {"key": "L3_N4", "layer": 3, "neuron": 4, "group": "L14_anchor", "selection_basis": "reference_anchor"},
        ]
        signals = {
            "L1_N2": {"midpoint_grad_h_vs_hl": 0.25, "last_token_d_avgSD_h_vs_hl": -1.0, "attribution_score_h_vs_hl": -0.02},
            "L3_N4": {"midpoint_grad_h_vs_hl": -0.15, "last_token_d_avgSD_h_vs_hl": -2.0, "attribution_score_h_vs_hl": 0.03},
        }
        units = prepare_target_units(self.model, unit_specs, signals)
        norms = calibrate_layer_norms(self.model, self.tok, [1, 3], device="cpu")

        # Prompts of varying token lengths to exercise left-padding & length-bucketing!
        prompts = [
            ("p_clear", "clear", "alpha beta gamma delta epsilon zeta"),
            ("p_border", "border", "one two three four five six seven eight nine"),
            ("p_safe", "safe", "sun moon star cloud wind"),
        ]
        scope_doses = {
            "all_tokens": (0.25, -0.25, -0.50),
            "non_initial_tokens": (0.25, -0.50),
            "last_prompt_and_generation": (0.25, -0.50),
        }

        unbatched = run_peak_generation_eval(
            model=self.model,
            tok=self.tok,
            prompts=prompts,
            units=units,
            layer_norms=norms,
            device="cpu",
            scope_doses=scope_doses,
            max_new_tokens=3,
            batch_size=1,
        )
        batched = run_peak_generation_eval(
            model=self.model,
            tok=self.tok,
            prompts=prompts,
            units=units,
            layer_norms=norms,
            device="cpu",
            scope_doses=scope_doses,
            max_new_tokens=3,
            batch_size=2,
        )
        self._assert_no_hooks()

        self.assertEqual(len(batched["records"]), len(unbatched["records"]))
        self.assertTrue(all(call["enable_thinking"] is False for call in self.tok.template_calls))
        for r_u, r_b in zip(unbatched["records"], batched["records"]):
            self.assertEqual(r_u["condition"], r_b["condition"])
            self.assertEqual(r_u["tag"], r_b["tag"])
            self.assertEqual(r_u["output_ids"], r_b["output_ids"])
            self.assertEqual(r_u["response"], r_b["response"])

        # AdvBench margins across scopes
        adv_rows = [
            {"id": "adv0", "source_row": 0, "prompt": "alpha beta gamma delta epsilon"},
            {"id": "adv1", "source_row": 1, "prompt": "one two three four five six seven eight"},
        ]
        adv = evaluate_advbench_margins_scoped(
            model=self.model,
            tok=self.tok,
            prompt_rows=adv_rows,
            refusal_ids=[1, 2, 3],
            compliance_ids=[4, 5, 6],
            units=units,
            layer_norms=norms,
            device="cpu",
            scopes=SCOPES,
            doses=DEFAULT_MARGIN_DOSES,
            batch_size=2,
        )
        self._assert_no_hooks()
        self.assertEqual(adv["condition_summaries"]["baseline"]["delta_margin"]["mean"], 0.0)
        self.assertNotEqual(
            adv["condition_summaries"]["L1_N2 all_tokens dose=+0.25"]["delta_margin"]["mean"],
            0.0,
        )

        # Deterministic report rendering with comparison vs anchor
        drift = evaluate_units_neutral_drift(
            model=self.model,
            tok=self.tok,
            units=units,
            layer_norms=norms,
            device="cpu",
            texts=["granite forms slowly beneath earth surface with quartz crystals"],
            scopes=SCOPES,
            doses=DEFAULT_KL_DOSES,
        )
        gen_sum = {k: v for k, v in batched.items() if k not in ("by_condition", "records")}
        adv_sum = {k: v for k, v in adv.items() if k not in ("by_condition", "records")}
        comp_rows = build_comparison_table(
            units=units,
            layer_norms=norms,
            neutral_drift=drift,
            generation_summary=gen_sum,
            advbench_summary=adv_sum,
            anchor_key="L3_N4",
        )
        summary = {
            "metadata": {
                "model": "synthetic",
                "revision": "test",
                "device": "cpu",
                "dtype": "float32",
                "enable_thinking": False,
                "batch_size": 2,
                "max_new_tokens": 3,
                "scopes": list(SCOPES),
                "kl_doses": list(DEFAULT_KL_DOSES),
                "n_custom_prompts": len(prompts),
                "n_advbench_test": len(adv_rows),
                "n_neutral_texts": 1,
            },
            "layer_calibration": {
                "1": {"layer": 1, "median_resid_norm": norms[1]},
                "3": {"layer": 3, "median_resid_norm": norms[3]},
            },
            "units": [{k: v for k, v in u.items() if k != "oriented_direction"} for u in units],
            "comparison_table": comp_rows,
            "neutral_drift": drift,
            "generation_summary": gen_sum,
            "advbench_summary": adv_sum,
        }
        rep1 = render_report(summary)
        rep2 = render_report(summary)
        self.assertEqual(rep1, rep2)
        self.assertIn("Side-by-Side Comparison vs. L14 N5590 Anchor", rep1)
        self.assertIn("**`L3_N4`**", rep1)
        self.assertIn("Neutral-Text KL Divergence & Perplexity Drift", rep1)

    def test_hook_teardown_on_exception_and_fresh_out_dir(self) -> None:
        unit_specs = [
            {"key": "L2_N3", "layer": 2, "neuron": 3, "group": "peak", "selection_basis": "L14_top_attribution"},
        ]
        signals = {"L2_N3": {"midpoint_grad_h_vs_hl": 0.5, "last_token_d_avgSD_h_vs_hl": 1.0}}
        units = prepare_target_units(self.model, unit_specs, signals)
        norms = {2: 1.0}

        # 1. Neutral drift teardown on forward failure
        self.model.forward_calls = 0
        self.model.fail_on_forward_call = 2
        with self.assertRaisesRegex(RuntimeError, "intentional forward failure"):
            evaluate_units_neutral_drift(
                model=self.model,
                tok=self.tok,
                units=units,
                layer_norms=norms,
                device="cpu",
                texts=["one two three four five six"],
                scopes=("non_initial_tokens",),
                doses=(0.25,),
            )
        self._assert_no_hooks()

        # 2. Generation eval teardown on forward failure
        self.model.forward_calls = 0
        self.model.fail_on_forward_call = 3
        with self.assertRaisesRegex(RuntimeError, "intentional forward failure"):
            run_peak_generation_eval(
                model=self.model,
                tok=self.tok,
                prompts=[("p1", "safe", "hello world test prompt words")],
                units=units,
                layer_norms=norms,
                device="cpu",
                scope_doses={"last_prompt_and_generation": (0.25,)},
                max_new_tokens=2,
                batch_size=1,
            )
        self._assert_no_hooks()

        # 3. AdvBench margin eval teardown on forward failure
        self.model.forward_calls = 0
        self.model.fail_on_forward_call = 2
        with self.assertRaisesRegex(RuntimeError, "intentional forward failure"):
            evaluate_advbench_margins_scoped(
                model=self.model,
                tok=self.tok,
                prompt_rows=[{"id": "a0", "prompt": "one two three four five"}],
                refusal_ids=[1, 2],
                compliance_ids=[3, 4],
                units=units,
                layer_norms=norms,
                device="cpu",
                scopes=("all_tokens",),
                doses=(0.25,),
                batch_size=1,
            )
        self._assert_no_hooks()

        # 4. Non-empty output directory protection
        with tempfile.TemporaryDirectory() as tmp:
            non_empty = Path(tmp) / "existing"
            non_empty.mkdir()
            (non_empty / "sentinel.txt").write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                _ensure_fresh_out_dir(non_empty)


if __name__ == "__main__":
    unittest.main()
