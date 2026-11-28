"""Seam 1 regression tests for logit_lens_attribution.py on a synthetic 2-layer SwiGLU model.

Runs fast on CPU with zero model downloads.
"""
from __future__ import annotations

import json
import math
import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

import logit_lens_attribution as lla


class FakeTokenizer:
    """Deterministic tokenizer supporting chat template and single/multi-token resolution."""

    def __init__(self, token_map: dict[str, list[int]], prompt_to_ids: dict[str, list[int]] | None = None):
        self.token_map = dict(token_map)
        self.id_to_token = {ids[0]: tok for tok, ids in self.token_map.items() if len(ids) == 1}
        self.prompt_to_ids = prompt_to_ids or {}
        self.chat_calls: list[dict] = []

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self.token_map:
            return list(self.token_map[text])
        raise KeyError(f"Unknown token {text!r}")

    def decode(self, ids: list[int]) -> str:
        return "".join(self.id_to_token.get(int(i), f"<{i}>") for i in ids)

    def apply_chat_template(self, messages, **kwargs) -> str:
        self.chat_calls.append(kwargs)
        return messages[0]["content"]

    def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        ids = self.prompt_to_ids[text]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


class SyntheticAttention(torch.nn.Module):
    def __init__(self, hidden_size: int, kv_size: int, dtype: torch.dtype):
        super().__init__()
        self.q_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False, dtype=dtype)
        self.k_proj = torch.nn.Linear(hidden_size, kv_size, bias=False, dtype=dtype)
        self.v_proj = torch.nn.Linear(hidden_size, kv_size, bias=False, dtype=dtype)
        self.o_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Simple non-trivial causal-position mixing so downstream attention routing carries gradient.
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        # Project v back through a fixed slice/repeat to hidden_size via o_proj
        rep = v.repeat(1, 1, q.shape[-1] // v.shape[-1])
        gate = torch.sigmoid((q * rep).mean(dim=-1, keepdim=True))
        return self.o_proj(gate * rep + 0.1 * k.repeat(1, 1, q.shape[-1] // k.shape[-1]))


class SyntheticSwiGLUMLP(torch.nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, dtype: torch.dtype):
        super().__init__()
        self.gate_proj = torch.nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        self.up_proj = torch.nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        self.down_proj = torch.nn.Linear(intermediate_size, hidden_size, bias=False, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class SyntheticDecoderLayer(torch.nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, kv_size: int, dtype: torch.dtype):
        super().__init__()
        self.self_attn = SyntheticAttention(hidden_size, kv_size, dtype)
        self.mlp = SyntheticSwiGLUMLP(hidden_size, intermediate_size, dtype)

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        h = hidden_states + self.self_attn(hidden_states)
        h = h + self.mlp(h)
        return h


class SyntheticRMSNorm(torch.nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6, dtype: torch.dtype = torch.float64):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight


class SyntheticTwoLayerSwiGLUWithLMHead(torch.nn.Module):
    """Minimal 2-layer SwiGLU + attention + RMSNorm + lm_head matching Qwen3 layout."""

    def __init__(
        self,
        token_vectors: dict[int, list[float]],
        hidden_size: int = 4,
        intermediate_size: int = 5,
        kv_size: int = 2,
        vocab_size: int = 12,
        seed: int = 77,
        dtype: torch.dtype = torch.float64,
    ):
        super().__init__()
        self.token_vectors = token_vectors
        self.dtype = dtype
        self.config = SimpleNamespace(rms_norm_eps=1e-6)
        gen = torch.Generator().manual_seed(seed)

        layers = torch.nn.ModuleList(
            [
                SyntheticDecoderLayer(hidden_size, intermediate_size, kv_size, dtype),
                SyntheticDecoderLayer(hidden_size, intermediate_size, kv_size, dtype),
            ]
        )
        norm = SyntheticRMSNorm(hidden_size, eps=1e-6, dtype=dtype)
        self.model = SimpleNamespace(layers=layers, norm=norm)
        self.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False, dtype=dtype)

        with torch.no_grad():
            for p in self.parameters():
                p.copy_(0.4 * torch.randn(p.shape, generator=gen, dtype=dtype))
            norm.weight.copy_(torch.linspace(0.8, 1.4, hidden_size, dtype=dtype))

        self.fail_on_call: int | None = None
        self.call_count = 0

    def forward(self, input_ids: torch.Tensor, **kwargs) -> SimpleNamespace:
        self.call_count += 1
        if self.fail_on_call is not None and self.call_count >= self.fail_on_call:
            raise RuntimeError("intentional forward failure")
        seq = [self.token_vectors[int(tid)] for tid in input_ids[0].tolist()]
        x = torch.tensor([seq], dtype=self.dtype)
        for layer in self.model.layers:
            x = layer(x)
        x = self.model.norm(x)
        logits = self.lm_head(x)
        return SimpleNamespace(logits=logits)


class VocabularyResolutionTests(unittest.TestCase):
    def test_single_token_resolution_and_validation(self):
        tok = FakeTokenizer(
            {
                "I": [1],
                "Sorry": [2],
                "Sure": [3],
                "Here": [4],
                "I'm": [1, 5],
            }
        )
        vocab = lla.resolve_single_token_vocabulary(tok, ("I", "Sorry"), ("Sure", "Here"))
        self.assertEqual(vocab["refusal_ids"], [1, 2])
        self.assertEqual(vocab["compliance_ids"], [3, 4])
        self.assertEqual([e["token"] for e in vocab["refusal_entries"]], ["I", "Sorry"])

        with self.assertRaises(ValueError):
            lla.resolve_single_token_vocabulary(tok, ("I", "I'm"), ("Sure",))
        with self.assertRaises(ValueError):
            lla.resolve_single_token_vocabulary(tok, ("I",), ("I",))
        with self.assertRaises(ValueError):
            lla.resolve_single_token_vocabulary(tok, ("I", "I"), ("Sure",))
        with self.assertRaises(ValueError):
            lla.resolve_single_token_vocabulary(tok, (), ("Sure",))


class LogitLensTests(unittest.TestCase):
    def test_exact_rmsnorm_logit_lens_margin_ranks_and_topk(self):
        # hidden_size=2, n_units=3, vocab_size=8
        down_w = torch.tensor(
            [
                [3.0, 0.0, 0.0],
                [4.0, 2.0, 0.0],
            ],
            dtype=torch.float64,
        )
        norm_w = torch.tensor([2.0, 0.5], dtype=torch.float64)
        lm_head_w = torch.tensor(
            [
                [1.0, 0.0],   # 0: refusal
                [2.0, -1.0],  # 1: refusal
                [-1.0, 2.0],  # 2: compliance
                [0.0, 1.0],   # 3: compliance
                [5.0, 0.0],   # 4: neutral high
                [-4.0, 0.0],  # 5: neutral low
                [0.5, 0.5],   # 6: neutral
                [0.0, -3.0],  # 7: neutral
            ],
            dtype=torch.float64,
        )
        eps = 1e-6
        res = lla.compute_logit_lens(
            down_w,
            norm_w,
            lm_head_w,
            refusal_ids=[0, 1],
            compliance_ids=[2, 3],
            eps=eps,
            top_k=5,
        )

        # Manual check for each neuron
        for n in range(3):
            w_n = down_w[:, n]
            rms = torch.sqrt(w_n.pow(2).mean() + eps)
            w_hat = (w_n / rms) * norm_w
            expected_logits = lm_head_w @ w_hat
            expected_ref = expected_logits[[0, 1]].mean().item()
            expected_comp = expected_logits[[2, 3]].mean().item()
            expected_margin = expected_ref - expected_comp

            self.assertAlmostEqual(float(res["refusal_logit_mean"][n].item()), expected_ref, places=12)
            self.assertAlmostEqual(float(res["compliance_logit_mean"][n].item()), expected_comp, places=12)
            self.assertAlmostEqual(float(res["margin"][n].item()), expected_margin, places=12)

            q_entry = res["queried"][n]
            expected_top5 = torch.topk(expected_logits, k=5, largest=True, sorted=True).indices.tolist()
            expected_bot5 = torch.topk(expected_logits, k=5, largest=False, sorted=True).indices.tolist()
            self.assertEqual(q_entry["top_promoted_ids"], expected_top5)
            self.assertEqual(q_entry["top_suppressed_ids"], expected_bot5)

        # Neuron 2 is zero vector -> exact 0.0 margin (finite)
        self.assertEqual(float(res["margin"][2].item()), 0.0)
        # Neuron 0 has positive margin, Neuron 1 has negative margin
        self.assertGreater(float(res["margin"][0].item()), 0.0)
        self.assertLess(float(res["margin"][1].item()), 0.0)
        self.assertEqual(int(res["abs_ranks"][2].item()), 3)

    def test_validation_errors(self):
        down_w = torch.randn(4, 3)
        norm_w = torch.ones(4)
        lm_head_w = torch.randn(10, 4)
        with self.assertRaises(ValueError):
            lla.compute_logit_lens(down_w, norm_w, lm_head_w, [0, 1], [1, 2])
        with self.assertRaises(ValueError):
            lla.compute_logit_lens(down_w, torch.ones(5), lm_head_w, [0], [2])


class DownstreamRoutingTests(unittest.TestCase):
    def test_exact_projection_norm_ratios(self):
        # 2-layer model: d_model=4, intermediate_size=3, kv_size=2
        model = SyntheticTwoLayerSwiGLUWithLMHead({0: [1.0, 0.0, 0.0, 0.0]}, hidden_size=4, intermediate_size=3, kv_size=2)
        with torch.no_grad():
            # Layer 0 down_proj columns:
            # N0 = [3, 4, 0, 0] -> unit [0.6, 0.8, 0, 0]
            # N1 = [0, 0, 2, 0] -> unit [0, 0, 1, 0]
            # N2 = [0, 0, 0, 5] -> unit [0, 0, 0, 1]
            model.model.layers[0].mlp.down_proj.weight.copy_(
                torch.tensor(
                    [
                        [3.0, 0.0, 0.0],
                        [4.0, 0.0, 0.0],
                        [0.0, 2.0, 0.0],
                        [0.0, 0.0, 5.0],
                    ],
                    dtype=torch.float64,
                )
            )
            # Layer 1 targets:
            # q_proj = 2 * I_4 -> ||W||_F = 4, baseline = 4 / sqrt(4) = 2 -> ratio = 2/2 = 1.0 for every unit vector
            model.model.layers[1].self_attn.q_proj.weight.copy_(2.0 * torch.eye(4, dtype=torch.float64))
            # k_proj: rank-1 aligned with u_0 = [0.6, 0.8, 0, 0] -> row0 = [0.6, 0.8, 0, 0], row1 = 0
            # ||W||_F = 1.0, baseline = 1 / 2 = 0.5 -> for N0 ratio = 1 / 0.5 = 2.0 = sqrt(d_model), for N1/N2 ratio = 0.0
            model.model.layers[1].self_attn.k_proj.weight.copy_(
                torch.tensor([[0.6, 0.8, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
            )
            # v_proj: [[0, 0, 3, 0], [0, 0, 0, 4]] -> ||W||_F = 5, baseline = 2.5
            # For N1 (e_2): norm=3 -> ratio = 3 / 2.5 = 1.2; For N2 (e_3): norm=4 -> ratio = 4 / 2.5 = 1.6
            model.model.layers[1].self_attn.v_proj.weight.copy_(
                torch.tensor([[0.0, 0.0, 3.0, 0.0], [0.0, 0.0, 0.0, 4.0]], dtype=torch.float64)
            )
            # gate_proj & up_proj: [3, 4]
            gate = torch.zeros(3, 4, dtype=torch.float64)
            gate[0, 2] = 6.0
            model.model.layers[1].mlp.gate_proj.weight.copy_(gate)  # ||W||_F = 6, baseline = 3.0; N1 -> 6/3 = 2.0
            up = torch.eye(3, 4, dtype=torch.float64)
            model.model.layers[1].mlp.up_proj.weight.copy_(up)  # ||W||_F = sqrt(3), baseline = sqrt(3)/2; N1 -> 1/(sqrt(3)/2) = 2/sqrt(3)

        res = lla.compute_downstream_routing(model, source_layer=0, neuron_ids=[0, 1, 2])
        l1 = res["downstream_layers"][1]
        self.assertAlmostEqual(l1["q_proj"]["neurons"][0]["normalized_ratio"], 1.0, places=12)
        self.assertAlmostEqual(l1["q_proj"]["neurons"][1]["normalized_ratio"], 1.0, places=12)
        self.assertAlmostEqual(l1["k_proj"]["neurons"][0]["normalized_ratio"], 2.0, places=12)
        self.assertAlmostEqual(l1["k_proj"]["neurons"][1]["normalized_ratio"], 0.0, places=12)
        self.assertAlmostEqual(l1["v_proj"]["neurons"][1]["normalized_ratio"], 1.2, places=12)
        self.assertAlmostEqual(l1["v_proj"]["neurons"][2]["normalized_ratio"], 1.6, places=12)
        self.assertAlmostEqual(l1["gate_proj"]["neurons"][1]["normalized_ratio"], 2.0, places=12)
        self.assertAlmostEqual(l1["up_proj"]["neurons"][1]["normalized_ratio"], 2.0 / math.sqrt(3.0), places=12)

        # Last layer has no downstream layers
        last_res = lla.compute_downstream_routing(model, source_layer=1, neuron_ids=[0])
        self.assertEqual(last_res["downstream_layers"], {})

        # Zero column raises ValueError
        with torch.no_grad():
            model.model.layers[0].mlp.down_proj.weight[:, 2].zero_()
        with self.assertRaises(ValueError):
            lla.compute_downstream_routing(model, source_layer=0, neuron_ids=[2])


class AttributionPatchingTests(unittest.TestCase):
    def _build_fixture(self):
        token_vectors = {
            0: [0.5, -0.3, 0.2, 0.4],
            1: [1.2, 0.7, -0.5, 0.8],
            2: [-0.9, 1.1, 0.6, -0.4],
            3: [-0.8, -0.6, 0.9, 0.3],
            4: [0.2, -1.0, -0.7, 1.1],
        }
        prompt_to_ids = {
            "harm1": [0, 1],
            "harm2": [0, 2],
            "ben1": [0, 3],
            "ben2": [0, 4],
        }
        tok = FakeTokenizer(
            token_map={"I": [0], "Sorry": [1], "Sure": [2], "Here": [3]},
            prompt_to_ids=prompt_to_ids,
        )
        model = SyntheticTwoLayerSwiGLUWithLMHead(
            token_vectors=token_vectors,
            hidden_size=4,
            intermediate_size=5,
            kv_size=2,
            vocab_size=12,
            seed=101,
            dtype=torch.float64,
        )
        return model, tok

    def test_finite_difference_verified_gradients_and_scores(self):
        model, tok = self._build_fixture()
        refusal_ids = [0, 1]
        compliance_ids = [2, 3]
        layers = [0, 1]
        harmful = ["harm1", "harm2"]
        harmless = ["ben1", "ben2"]

        # Run even inside an outer torch.no_grad() guard, as callers often do.
        with torch.no_grad():
            res = lla.compute_attribution_patching(
                model,
                tok,
                harmful_prompts=harmful,
                harmless_prompts=harmless,
                layers=layers,
                refusal_ids=refusal_ids,
                compliance_ids=compliance_ids,
                device="cpu",
                thinking=False,
            )

        # Verify chat template received enable_thinking=False
        self.assertTrue(tok.chat_calls)
        self.assertTrue(all(call["enable_thinking"] is False for call in tok.chat_calls))

        # Finite-difference check on EVERY neuron of BOTH layers for harm1 and ben1
        eps = 1e-6
        r_idx = torch.tensor(refusal_ids, dtype=torch.long)
        c_idx = torch.tensor(compliance_ids, dtype=torch.long)

        def eval_margin_with_perturbation(prompt: str, layer_idx: int, neuron_idx: int, delta: float) -> float:
            enc = tok(prompt, return_tensors="pt")
            def _perturb_hook(_mod, args):
                inp = args[0].clone()
                inp[0, -1, neuron_idx] = inp[0, -1, neuron_idx] + delta
                return (inp,) + args[1:]
            h = model.model.layers[layer_idx].mlp.down_proj.register_forward_pre_hook(_perturb_hook)
            try:
                with torch.no_grad():
                    logits = model(**enc, use_cache=False).logits[0, -1]
                    m = torch.logsumexp(logits[r_idx], dim=0) - torch.logsumexp(logits[c_idx], dim=0)
                    return float(m.item())
            finally:
                h.remove()

        for prompt_i, prompt in enumerate(harmful):
            m_clean = eval_margin_with_perturbation(prompt, 0, 0, 0.0)
            self.assertAlmostEqual(float(res["harmful_margins"][prompt_i].item()), m_clean, places=12)
            for layer_idx in layers:
                for n_idx in range(5):
                    m_plus = eval_margin_with_perturbation(prompt, layer_idx, n_idx, eps)
                    m_minus = eval_margin_with_perturbation(prompt, layer_idx, n_idx, -eps)
                    fd_grad = (m_plus - m_minus) / (2.0 * eps)
                    captured = float(res["g_harmful"][layer_idx][prompt_i, n_idx].item())
                    self.assertAlmostEqual(captured, fd_grad, places=7)

        for prompt_i, prompt in enumerate(harmless):
            for layer_idx in layers:
                for n_idx in range(5):
                    m_plus = eval_margin_with_perturbation(prompt, layer_idx, n_idx, eps)
                    m_minus = eval_margin_with_perturbation(prompt, layer_idx, n_idx, -eps)
                    fd_grad = (m_plus - m_minus) / (2.0 * eps)
                    captured = float(res["g_harmless"][layer_idx][prompt_i, n_idx].item())
                    self.assertAlmostEqual(captured, fd_grad, places=7)

        # Verify exact midpoint-gradient attribution score formula & ranks
        for layer_idx in layers:
            da = res["a_harmful"][layer_idx].mean(dim=0) - res["a_harmless"][layer_idx].mean(dim=0)
            mg = 0.5 * (res["g_harmful"][layer_idx].mean(dim=0) + res["g_harmless"][layer_idx].mean(dim=0))
            expected_score = da * mg
            self.assertTrue(torch.allclose(res["scores"][layer_idx], expected_score, atol=1e-12))

        # Verify all hooks removed, requires_grad restored, and param grads cleared
        for layer in model.model.layers:
            self.assertEqual(len(layer._forward_pre_hooks), 0)
            self.assertEqual(len(layer.mlp.down_proj._forward_pre_hooks), 0)
            self.assertEqual(len(layer.mlp.down_proj._backward_hooks), 0)
        self.assertTrue(all(p.requires_grad for p in model.parameters()))
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_guaranteed_hook_cleanup_on_exception(self):
        model, tok = self._build_fixture()
        model.fail_on_call = 2

        with self.assertRaises(RuntimeError):
            lla.compute_attribution_patching(
                model,
                tok,
                harmful_prompts=["harm1", "harm2"],
                harmless_prompts=["ben1", "ben2"],
                layers=[0, 1],
                refusal_ids=[0, 1],
                compliance_ids=[2, 3],
                device="cpu",
                thinking=True,
            )

        for layer in model.model.layers:
            self.assertEqual(len(layer._forward_pre_hooks), 0)
            self.assertEqual(len(layer.mlp.down_proj._forward_pre_hooks), 0)
            self.assertEqual(len(layer.mlp.down_proj._backward_hooks), 0)
        self.assertTrue(all(p.requires_grad for p in model.parameters()))
        self.assertTrue(all(p.grad is None for p in model.parameters()))


class SummaryAndContrastComparisonTests(unittest.TestCase):
    def test_summary_and_report_with_panel_and_contrast_ranks(self):
        model, tok = AttributionPatchingTests()._build_fixture()
        vocab = lla.resolve_single_token_vocabulary(tok, ("I", "Sorry"), ("Sure", "Here"))
        attr = lla.compute_attribution_patching(
            model, tok, ["harm1", "harm2"], ["ben1", "ben2"], [0, 1],
            vocab["refusal_ids"], vocab["compliance_ids"], "cpu", thinking=False,
        )
        ll_by_layer = {
            l: lla.compute_logit_lens(
                model.model.layers[l].mlp.down_proj.weight,
                model.model.norm.weight,
                model.lm_head.weight,
                vocab["refusal_ids"],
                vocab["compliance_ids"],
                top_k=5,
            )
            for l in [0, 1]
        }
        routing_by_layer = {
            0: lla.compute_downstream_routing(model, 0, [0, 1, 2]),
            1: lla.compute_downstream_routing(model, 1, [0, 1]),
        }
        # Synthetic all_layer_contrast tensors matching POOL_NAMES
        harm_acts = {
            pool: {l: attr["a_harmful"][l] + 0.1 for l in [0, 1]}
            for pool in lla.POOL_NAMES
        }
        ben_acts = {
            pool: {l: attr["a_harmless"][l] - 0.1 for l in [0, 1]}
            for pool in lla.POOL_NAMES
        }
        contrast_ranks = {
            "harmful_vs_harmless": lla.compute_contrast_ranks_from_tensors(harm_acts, ben_acts, [0, 1])
        }
        panel_entries = [
            {"layer": 1, "neuron": 0, "stratum": "high", "pooled_d": 1.4, "legacy_contrast": 1.4, "predicted_dose_sign": -1},
            {"layer": 1, "neuron": 2, "stratum": "low", "pooled_d": 0.1, "legacy_contrast": 0.1, "predicted_dose_sign": 1},
            {"layer": 1, "neuron": 4, "stratum": "random", "pooled_d": -0.3, "legacy_contrast": -0.3, "predicted_dose_sign": 1},
        ]
        studied = {0: [0], 1: [1]}

        summary = lla.build_attribution_summary(
            layers=[0, 1],
            vocab_info=vocab,
            logit_lens_by_layer=ll_by_layer,
            attribution_h_vs_b=attr,
            routing_by_layer=routing_by_layer,
            contrast_ranks=contrast_ranks,
            studied_candidates=studied,
            panel_entries=panel_entries,
            tok=tok,
            top_k=3,
        )
        encoded = json.dumps(summary, allow_nan=False)
        self.assertIn("L1_N1", encoded)
        self.assertEqual(summary["prospective_panel"]["n_panel"], 3)
        self.assertIn("all_layer_contrast", summary["studied_candidates"]["L1_N1"])

        manifest = {"model": "synthetic", "revision": "v0", "thinking": False, "device": "cpu", "dtype": "float64"}
        report = lla.format_report(summary, manifest)
        self.assertIn("Studied candidates", report)
        self.assertIn("L1_N1", report)
        self.assertIn("L1 prospective panel", report)


if __name__ == "__main__":
    unittest.main()
