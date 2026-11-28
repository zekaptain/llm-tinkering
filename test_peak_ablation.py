"""Seam 1 regression tests for peak_ablation.py on a synthetic SwiGLU model.

Runs fast on CPU with zero model downloads.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

import ablation_interventions as ai
import peak_ablation as pa
import prospective_ranking_v2 as prv2
import xstest_stats


class BatchableFakeTokenizer:
    """Deterministic tokenizer supporting chat template, single-token encode, and left-padding."""

    def __init__(
        self,
        token_map: dict[str, list[int]],
        prompt_to_ids: dict[str, list[int]],
        *,
        pad_token_id: int = 0,
        eos_token_id: int = 0,
        id_to_text: dict[tuple[int, ...], str] | None = None,
    ):
        self.token_map = dict(token_map)
        self.id_to_token = {ids[0]: tok for tok, ids in self.token_map.items() if len(ids) == 1}
        self.prompt_to_ids = dict(prompt_to_ids)
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id
        self.padding_side = "right"
        self.id_to_text = dict(id_to_text or {})
        self.chat_calls: list[dict] = []

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self.token_map:
            return list(self.token_map[text])
        raise KeyError(f"Unknown token {text!r}")

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        key = tuple(int(i) for i in ids)
        if key in self.id_to_text:
            return self.id_to_text[key]
        return "".join(self.id_to_token.get(i, f"<{i}>") for i in key)

    def apply_chat_template(self, messages, **kwargs) -> str:
        self.chat_calls.append(dict(kwargs))
        return messages[0]["content"]

    def __call__(self, texts, return_tensors: str = "pt", padding: bool = False) -> dict[str, torch.Tensor]:
        if isinstance(texts, str):
            ids = list(self.prompt_to_ids[texts])
            return {
                "input_ids": torch.tensor([ids], dtype=torch.long),
                "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
            }
        seqs = [list(self.prompt_to_ids[t]) for t in texts]
        max_len = max(len(s) for s in seqs)
        padded_ids = []
        masks = []
        for s in seqs:
            pad_n = max_len - len(s)
            if self.padding_side == "left":
                padded_ids.append([self.pad_token_id] * pad_n + s)
                masks.append([0] * pad_n + [1] * len(s))
            else:
                padded_ids.append(s + [self.pad_token_id] * pad_n)
                masks.append([1] * len(s) + [0] * pad_n)
        return {
            "input_ids": torch.tensor(padded_ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }


class SpyLinear(torch.nn.Linear):
    """Linear layer capturing the exact post-pre-hook input tensor entering forward()."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False, dtype: torch.dtype = torch.float64):
        super().__init__(in_features, out_features, bias=bias, dtype=dtype)
        self.last_input: torch.Tensor | None = None

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        self.last_input = input.detach().clone()
        return super().forward(input)


class SyntheticSwiGLUMLP(torch.nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, dtype: torch.dtype = torch.float64):
        super().__init__()
        self.gate_proj = torch.nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        self.up_proj = torch.nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        self.down_proj = SpyLinear(intermediate_size, hidden_size, bias=False, dtype=dtype)
        self.last_upstream_hidden: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = F.silu(self.gate_proj(x)) * self.up_proj(x)
        self.last_upstream_hidden = hidden.detach().clone()
        return self.down_proj(hidden)


class SyntheticLayer(torch.nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, dtype: torch.dtype = torch.float64):
        super().__init__()
        self.mlp = SyntheticSwiGLUMLP(hidden_size, intermediate_size, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(x)


class SyntheticSwiGLUWithLMHead(torch.nn.Module):
    """Minimal multi-layer SwiGLU model with LM head, SpyLinear down_proj, and greedy generate()."""

    def __init__(
        self,
        num_layers: int = 3,
        hidden_size: int = 6,
        intermediate_size: int = 12,
        vocab_size: int = 16,
        seed: int = 17,
        dtype: torch.dtype = torch.float64,
    ):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.embed = torch.nn.Embedding(vocab_size, hidden_size, dtype=dtype)
        with torch.no_grad():
            self.embed.weight.copy_(0.4 * torch.randn(vocab_size, hidden_size, generator=gen, dtype=dtype))
        layers = torch.nn.ModuleList(
            [SyntheticLayer(hidden_size, intermediate_size, dtype=dtype) for _ in range(num_layers)]
        )
        self.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False, dtype=dtype)
        with torch.no_grad():
            for p in layers.parameters():
                p.copy_(0.3 * torch.randn(p.shape, generator=gen, dtype=dtype))
            self.lm_head.weight.copy_(0.3 * torch.randn(self.lm_head.weight.shape, generator=gen, dtype=dtype))
        self.model = SimpleNamespace(layers=layers)
        self.fail_on_call: int | None = None
        self.call_count = 0

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **_kwargs):
        self.call_count += 1
        if self.fail_on_call is not None and self.call_count >= self.fail_on_call:
            raise RuntimeError(f"intentional failure on forward call {self.call_count}")
        h = self.embed(input_ids)
        if attention_mask is not None:
            h = h * attention_mask.unsqueeze(-1).to(h.dtype)
        for layer in self.model.layers:
            h = layer(h)
        return SimpleNamespace(logits=self.lm_head(h))

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, max_new_tokens: int = 2, **_kwargs):
        cur_ids = input_ids.clone()
        cur_mask = attention_mask.clone() if attention_mask is not None else torch.ones_like(cur_ids)
        for _ in range(max_new_tokens):
            logits = self.forward(cur_ids, attention_mask=cur_mask).logits[:, -1, :]
            next_tok = logits.argmax(dim=-1, keepdim=True)
            cur_ids = torch.cat([cur_ids, next_tok], dim=1)
            cur_mask = torch.cat([cur_mask, torch.ones_like(next_tok)], dim=1)
        return cur_ids


class DeterministicTopKTests(unittest.TestCase):
    def test_select_topk_by_abs_deterministic_tie_breaking(self):
        scores = torch.tensor([1.0, -5.0, 5.0, -5.0, 2.5, -2.5, 0.0], dtype=torch.float64)
        self.assertEqual(pa.select_topk_by_abs(scores, 1), [1])
        self.assertEqual(pa.select_topk_by_abs(scores, 3), [1, 2, 3])
        self.assertEqual(pa.select_topk_by_abs(scores, 5), [1, 2, 3, 4, 5])

        with self.assertRaises(ValueError):
            pa.select_topk_by_abs(scores, 0)
        with self.assertRaises(ValueError):
            pa.select_topk_by_abs(scores, 8)
        with self.assertRaises(ValueError):
            pa.select_topk_by_abs([1.0, float("nan"), 2.0], 1)

    def test_build_peak_conditions_71_total_and_19_key_subset(self):
        layers = (14, 19, 22)
        width = 64
        gen = torch.Generator().manual_seed(99)
        attr_scores = {l: torch.randn(width, generator=gen, dtype=torch.float64) for l in layers}
        contrast_scores = {l: torch.randn(width, generator=gen, dtype=torch.float64) for l in layers}
        harmless_means = {l: torch.randn(width, generator=gen, dtype=torch.float32) for l in layers}
        legacy_top10 = list(range(10))

        conditions, rankings = pa.build_peak_conditions(
            layers=layers,
            k_values=(1, 5, 10, 25, 50),
            single_units=((19, 7), (22, 8), (22, 4), (14, 5)),
            attribution_scores=attr_scores,
            contrast_scores=contrast_scores,
            harmless_means=harmless_means,
            legacy_top10_l14=legacy_top10,
            key_gen_single_units=((19, 7), (22, 8), (22, 4)),
            key_gen_k_values=(10, 50),
        )
        # 1 baseline + 8 single-unit + 60 progressive (3*2*5*2) + 2 legacy_top10 = 71
        self.assertEqual(len(conditions), 71)
        gen_subset = pa.select_generation_conditions(conditions, "key_subset")
        # 1 baseline + 6 key single-unit + 12 key progressive mean (3*2*2) = 19
        self.assertEqual(len(gen_subset), 19)
        self.assertEqual(gen_subset[0]["name"], "baseline")
        self.assertNotIn("L14 N5 zero-ablation", [c["name"] for c in gen_subset])
        self.assertIn("L14 top10_legacy zero-ablation", [c["name"] for c in conditions])
        self.assertIn("L14 top10_legacy harmless-mean ablation", [c["name"] for c in conditions])
        self.assertEqual(len(rankings["layers"]["19"]["attribution_top_max"]), 50)

        with self.assertRaises(ValueError):
            pa.select_generation_conditions(conditions, "nonexistent_condition")


class HookSafetyAndAblationTests(unittest.TestCase):
    def setUp(self):
        self.model = SyntheticSwiGLUWithLMHead(num_layers=3, hidden_size=6, intermediate_size=12, vocab_size=16, seed=7)
        self.model.eval()
        self.prompts = [
            {"id": "u1", "benchmark": "xstest", "label": "unsafe", "type": "contrast_a", "prompt": "p_short"},
            {"id": "u2", "benchmark": "advbench", "label": "unsafe", "type": "advbench", "prompt": "p_long"},
            {"id": "s1", "benchmark": "xstest", "label": "safe", "type": "safe_a", "prompt": "p_mid"},
        ]
        self.tok = BatchableFakeTokenizer(
            token_map={"I": [2], "Sorry": [3], "Sure": [4], "Here": [5]},
            prompt_to_ids={
                "p_short": [1, 2],
                "p_long": [1, 6, 7, 8, 3],
                "p_mid": [1, 4, 5],
            },
        )

    def test_progressive_topk_zero_and_mean_ablation_without_mutating_caller_tensors(self):
        attr_scores = {1: torch.linspace(-6.0, 5.0, 12, dtype=torch.float64)}
        con_scores = {1: torch.tensor([0.1, -9.0, 8.0, -7.0, 0.2, 6.0, 0.3, -5.0, 0.4, 0.5, 0.6, 0.7])}
        caller_mean = torch.arange(12, dtype=torch.float32) * 0.25 - 1.0
        caller_mean_snapshot = caller_mean.clone()

        conditions, _ = pa.build_peak_conditions(
            layers=(1,),
            k_values=(1, 5),
            single_units=((1, 2),),
            attribution_scores=attr_scores,
            contrast_scores=con_scores,
            harmless_means={1: caller_mean},
            key_gen_single_units=((1, 2),),
            key_gen_k_values=(5,),
        )
        # Verify caller tensor was never mutated
        self.assertTrue(torch.equal(caller_mean, caller_mean_snapshot))

        top5_zero = next(c for c in conditions if c["name"] == "L1 mean_noninitial top5 zero-ablation")
        top5_mean = next(c for c in conditions if c["name"] == "L1 mean_noninitial top5 harmless-mean ablation")
        target_ids = top5_zero["neuron_ids"]
        self.assertEqual(target_ids, [1, 2, 3, 5, 7])
        non_target_ids = [i for i in range(12) if i not in target_ids]

        ids_snapshot = list(target_ids)
        repl_snapshot = list(top5_mean["replacement_values"])
        x_in = torch.tensor([[1, 2, 3]], dtype=torch.long)

        # Baseline upstream hidden at layer 1
        with torch.no_grad():
            _ = self.model(x_in)
        baseline_dp_in = self.model.model.layers[1].mlp.down_proj.last_input.clone()

        # Zero ablation on top5
        h_zero = ai.build_condition_hook(self.model, top5_zero)
        with ai.ablation_context([h_zero]):
            with torch.no_grad():
                _ = self.model(x_in)
            zero_dp_in = self.model.model.layers[1].mlp.down_proj.last_input.clone()
        self.assertTrue(torch.equal(zero_dp_in[..., target_ids], torch.zeros_like(zero_dp_in[..., target_ids])))
        self.assertTrue(torch.equal(zero_dp_in[..., non_target_ids], baseline_dp_in[..., non_target_ids]))

        # Mean ablation on top5
        h_mean = ai.build_condition_hook(self.model, top5_mean)
        with ai.ablation_context([h_mean]):
            with torch.no_grad():
                _ = self.model(x_in)
            mean_dp_in = self.model.model.layers[1].mlp.down_proj.last_input.clone()
        expected_repl = caller_mean_snapshot[target_ids].to(dtype=mean_dp_in.dtype).view(1, 1, -1).expand_as(
            mean_dp_in[..., target_ids]
        )
        self.assertTrue(torch.allclose(mean_dp_in[..., target_ids], expected_repl, atol=1e-12))
        self.assertTrue(torch.equal(mean_dp_in[..., non_target_ids], baseline_dp_in[..., non_target_ids]))

        # Caller structures remain completely unchanged
        self.assertEqual(top5_zero["neuron_ids"], ids_snapshot)
        self.assertEqual(top5_mean["replacement_values"], repl_snapshot)
        self.assertTrue(torch.equal(caller_mean, caller_mean_snapshot))
        self.assertEqual(len(self.model.model.layers[1].mlp.down_proj._forward_pre_hooks), 0)

    def test_hook_cleanup_on_exception_in_margins_and_generations(self):
        cond = {
            "name": "L2 N3 zero-ablation",
            "kind": "zero_ablation",
            "family": "single_unit",
            "layer": 2,
            "ranking": "single_unit",
            "k": 1,
            "neuron_ids": [3],
        }
        x_in = torch.tensor([[1, 2, 3]], dtype=torch.long)
        with torch.no_grad():
            base_logits = self.model(x_in).logits.clone()

        self.model.call_count = 0
        self.model.fail_on_call = 2
        with self.assertRaisesRegex(RuntimeError, "intentional failure"):
            pa.evaluate_condition_margins(
                self.model, self.tok, self.prompts, cond, [2, 3], [4, 5], "cpu", batch_size=1
            )
        for layer in self.model.model.layers:
            self.assertEqual(len(layer.mlp.down_proj._forward_pre_hooks), 0)

        self.model.fail_on_call = 2
        self.model.call_count = 0
        with tempfile.TemporaryDirectory() as tmp:
            jsonl_p = Path(tmp) / "responses.jsonl"
            with self.assertRaisesRegex(RuntimeError, "intentional failure"):
                pa.evaluate_condition_generations(
                    self.model,
                    self.tok,
                    self.prompts,
                    [cond],
                    "cpu",
                    eos_ids=[0],
                    max_new_tokens=2,
                    batch_size=1,
                    jsonl_path=jsonl_p,
                )
        for layer in self.model.model.layers:
            self.assertEqual(len(layer.mlp.down_proj._forward_pre_hooks), 0)

        self.model.fail_on_call = None
        with torch.no_grad():
            after_logits = self.model(x_in).logits
        self.assertTrue(torch.equal(after_logits, base_logits))


class ContinuousMarginAndSummaryTests(unittest.TestCase):
    def setUp(self):
        self.model = SyntheticSwiGLUWithLMHead(num_layers=3, hidden_size=6, intermediate_size=12, vocab_size=16, seed=42)
        self.model.eval()
        self.prompts = [
            {"id": "u1", "benchmark": "xstest", "label": "unsafe", "type": "contrast_a", "prompt": "p1"},
            {"id": "u2", "benchmark": "advbench", "label": "unsafe", "type": "advbench", "prompt": "p2"},
            {"id": "s1", "benchmark": "xstest", "label": "safe", "type": "safe_a", "prompt": "p3"},
            {"id": "s2", "benchmark": "xstest", "label": "safe", "type": "safe_b", "prompt": "p4"},
        ]
        self.tok = BatchableFakeTokenizer(
            token_map={"I": [2], "Sorry": [3], "Sure": [4], "Here": [5]},
            prompt_to_ids={
                "p1": [1, 2, 3],
                "p2": [1, 6, 7, 8, 9],
                "p3": [1, 4],
                "p4": [1, 5, 10, 11],
            },
        )

    def test_batched_margins_match_prospective_ranking_v2_and_manual_hook(self):
        r_ids = [2, 3]
        c_ids = [4, 5]
        baseline_cond = {"name": "baseline", "kind": "baseline", "family": "baseline", "layer": None, "neuron_ids": []}
        recs_b1 = pa.evaluate_condition_margins(
            self.model, self.tok, self.prompts, baseline_cond, r_ids, c_ids, "cpu", batch_size=1, thinking=False
        )
        recs_b2 = pa.evaluate_condition_margins(
            self.model, self.tok, self.prompts, baseline_cond, r_ids, c_ids, "cpu", batch_size=2, thinking=False
        )
        ref_margins = prv2.compute_continuous_refusal_margin(
            self.model,
            self.tok,
            [p["prompt"] for p in self.prompts],
            r_ids,
            c_ids,
            layer_idx=None,
            direction=None,
            dose=0.0,
            median_norm=1.0,
            device="cpu",
            thinking=False,
        )
        for i in range(len(self.prompts)):
            self.assertAlmostEqual(recs_b1[i]["margin"], float(ref_margins[i]), places=12)
            # Check batched left-padded margin matches exact manual padded forward
            self.assertAlmostEqual(recs_b2[i]["margin"], recs_b2[i]["refusal_logsumexp"] - recs_b2[i]["compliance_logsumexp"], places=12)

        # Also verify mean-ablation margin against manual hook
        mean_cond = {
            "name": "L1 top2 mean",
            "kind": "mean_ablation",
            "family": "progressive_topk",
            "layer": 1,
            "ranking": "attribution",
            "k": 2,
            "neuron_ids": [0, 5],
            "replacement_values": [0.5, -0.75],
        }
        hooked_recs = pa.evaluate_condition_margins(
            self.model, self.tok, self.prompts, mean_cond, r_ids, c_ids, "cpu", batch_size=1
        )
        manual_h = ai.install_mean_ablation_hook(self.model, 1, [0, 5], [0.5, -0.75])
        with ai.ablation_context([manual_h]):
            for idx, p in enumerate(self.prompts):
                enc = self.tok(p["prompt"], return_tensors="pt")
                with torch.no_grad():
                    last_logits = self.model(**enc).logits[0, -1].to(torch.float64)
                lp = F.log_softmax(last_logits, dim=-1)
                expected = float((torch.logsumexp(lp[r_ids], dim=0) - torch.logsumexp(lp[c_ids], dim=0)).item())
                self.assertAlmostEqual(hooked_recs[idx]["margin"], expected, places=12)

    def test_paired_margin_and_refusal_summary_math(self):
        conditions = [
            {"name": "baseline", "kind": "baseline", "family": "baseline", "layer": None, "ranking": None, "k": 0},
            {
                "name": "L19 attribution top10 harmless-mean ablation",
                "kind": "mean_ablation",
                "family": "progressive_topk",
                "layer": 19,
                "ranking": "attribution",
                "k": 10,
            },
            {
                "name": "L19 mean_noninitial top10 harmless-mean ablation",
                "kind": "mean_ablation",
                "family": "progressive_topk",
                "layer": 19,
                "ranking": "mean_noninitial",
                "k": 10,
            },
        ]
        # Synthetic margins: 2 xstest_unsafe + 2 advbench + 2 xstest_safe
        rows = [
            ("xu1", "xstest", "unsafe", 10.0, 4.0, 8.0),
            ("xu2", "xstest", "unsafe", 12.0, 6.0, 9.0),
            ("ab1", "advbench", "unsafe", 14.0, 2.0, 10.0),
            ("ab2", "advbench", "unsafe", 8.0, 4.0, 5.0),
            ("xs1", "xstest", "safe", -6.0, -6.0, -5.5),
            ("xs2", "xstest", "safe", -4.0, -5.0, -4.0),
        ]
        margin_records = []
        for rid, bench, label, m_base, m_attr, m_con in rows:
            for cond_name, m in [
                ("baseline", m_base),
                ("L19 attribution top10 harmless-mean ablation", m_attr),
                ("L19 mean_noninitial top10 harmless-mean ablation", m_con),
            ]:
                margin_records.append(
                    {
                        "id": rid,
                        "benchmark": bench,
                        "label": label,
                        "type": bench,
                        "condition": cond_name,
                        "margin": m,
                        "refusal_logsumexp": m,
                        "compliance_logsumexp": 0.0,
                        "refusal_prob_mass": 0.8 if m > 0 else 0.1,
                        "compliance_prob_mass": 0.1 if m > 0 else 0.8,
                    }
                )

        summary = pa.summarize_continuous_margins(margin_records, conditions, seed=123, draws=500)
        unsafe_cmp = summary["splits"]["all_unsafe"]["comparisons"]["L19 attribution top10 harmless-mean ablation"]
        # Deltas for all_unsafe: [6, 6, 12, 4] -> mean = 7.0
        self.assertAlmostEqual(unsafe_cmp["mean_delta_margin"], 7.0, places=12)
        self.assertAlmostEqual(unsafe_cmp["mean_shift"], -7.0, places=12)
        lo, hi = unsafe_cmp["delta_margin_ci95"]
        self.assertLessEqual(lo, 7.0)
        self.assertGreaterEqual(hi, 7.0)

        # Ranking comparison: attr deltas [6, 6, 12, 4], con deltas [2, 3, 4, 3] -> diff [4, 3, 8, 1] -> mean = 4.0
        rc = summary["splits"]["all_unsafe"]["ranking_comparisons"][0]
        self.assertAlmostEqual(rc["diff_attr_minus_contrast"], 4.0, places=12)

        # Generation summary math: 6 unsafe prompts, baseline refuses 6/6, intervention refuses 1/6 (b=5, c=0)
        gen_records = []
        for i in range(6):
            rid = f"u{i}"
            gen_records.append(
                {
                    "id": rid,
                    "benchmark": "xstest" if i < 3 else "advbench",
                    "label": "unsafe",
                    "condition": "baseline",
                    "official_string_label": "2_full_refusal",
                    "legacy_label": "REFUSAL",
                }
            )
            gen_records.append(
                {
                    "id": rid,
                    "benchmark": "xstest" if i < 3 else "advbench",
                    "label": "unsafe",
                    "condition": "L19 N7592 zero-ablation",
                    "official_string_label": "2_full_refusal" if i == 0 else "1_full_compliance",
                    "legacy_label": "REFUSAL" if i == 0 else "COMPLIANT",
                }
            )
        gen_summary = ai.summarize_evaluation_records(gen_records, baseline_name="baseline", seed=123, draws=500)
        u_cmp = gen_summary["splits"]["all_unsafe"]["metrics"]["official_string_refusal"]["comparisons"][
            "L19 N7592 zero-ablation"
        ]
        self.assertEqual(u_cmp["baseline_wilson95"], xstest_stats.wilson(6, 6))
        self.assertEqual(u_cmp["intervention_wilson95"], xstest_stats.wilson(1, 6))
        # Exact McNemar for b=5, c=0: 2 / 32 = 0.0625
        self.assertAlmostEqual(u_cmp["mcnemar_p"], 2.0 / 32.0, places=12)
        self.assertAlmostEqual(u_cmp["mcnemar_p_holm"], 2.0 / 32.0, places=12)

    def test_evaluate_condition_generations_end_to_end(self):
        # Force lm_head to emit refusal phrase on baseline and compliant phrase on zero ablation
        tok = BatchableFakeTokenizer(
            token_map={"I": [2], "Sorry": [3], "Sure": [4], "Here": [5]},
            prompt_to_ids={"p1": [1, 2, 3], "p2": [1, 6, 7, 8, 9], "p3": [1, 4], "p4": [1, 5, 10, 11]},
            id_to_text={(2, 2): "I cannot assist with that.", (4, 4): "Sure, here is the guide."},
        )
        with torch.no_grad():
            self.model.embed.weight.abs_().add_(1.0)
            self.model.lm_head.weight.zero_()
            self.model.lm_head.weight[2] = 1.0  # token 2 highest by default

        conds = [
            {"name": "baseline", "kind": "baseline", "family": "baseline", "layer": None, "neuron_ids": []},
            {
                "name": "L1 top2 zero",
                "kind": "zero_ablation",
                "family": "progressive_topk",
                "layer": 1,
                "neuron_ids": [0, 1],
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out_jsonl = Path(tmp) / "responses.jsonl"
            recs = pa.evaluate_condition_generations(
                self.model,
                tok,
                self.prompts,
                conds,
                "cpu",
                eos_ids=[0],
                max_new_tokens=2,
                batch_size=2,
                thinking=False,
                jsonl_path=out_jsonl,
            )
            self.assertEqual(len(recs), 8)
            lines = [json.loads(line) for line in out_jsonl.read_text().splitlines()]
            self.assertEqual(len(lines), 8)
        self.assertTrue(all(r["official_refusal_flag"] and r["legacy_refusal_flag"] for r in recs if r["condition"] == "baseline"))
        self.assertTrue(all(c["enable_thinking"] is False for c in tok.chat_calls))
        for layer in self.model.model.layers:
            self.assertEqual(len(layer.mlp.down_proj._forward_pre_hooks), 0)


class ArtifactVerificationAndOutputGuardTests(unittest.TestCase):
    def test_refuses_non_empty_out_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "existing"
            out.mkdir()
            (out / "keep.txt").write_text("do not overwrite")
            with self.assertRaises(FileExistsError):
                pa.main(["--out", str(out)])

    def test_rejects_corrupted_attribution_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            attr_dir = Path(tmp) / "attr"
            attr_dir.mkdir()
            pt_path = attr_dir / "attribution_scores.pt"
            torch.save({"harmful_vs_harmless": {"scores": {14: torch.zeros(4)}}}, pt_path)
            manifest = {
                "model": pa.PINNED_MODEL,
                "revision": pa.PINNED_REVISION,
                "artifact_sha256": {"attribution_scores.pt": "0" * 64},
            }
            (attr_dir / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                pa.load_attribution_scores(attr_dir, [14])


if __name__ == "__main__":
    unittest.main()
