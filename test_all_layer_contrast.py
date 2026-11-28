"""Seam 1 regression tests for all_layer_contrast.py on a synthetic 2-layer SwiGLU model.

Runs fast on CPU with zero model downloads.
"""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

import all_layer_contrast as alc
from characterize_big import HARMFUL, HARMLESS
from same_stack_research import contrasts


IM_START_ID = 151644
IM_END_ID = 151645
ASSISTANT_ID = 77091


class FakeQwenTokenizer:
    """Synthetic tokenizer emitting Qwen-style chat template special tokens."""

    unk_token_id = None

    def __init__(self, prompt_to_user_ids: dict[str, list[int]] | None = None):
        self.calls: list[dict] = []
        self.prompt_to_user_ids = prompt_to_user_ids or {}
        self._vocab = {
            "<|im_start|>": IM_START_ID,
            "<|im_end|>": IM_END_ID,
            "assistant": ASSISTANT_ID,
        }

    def convert_tokens_to_ids(self, token: str):
        return self._vocab.get(token)

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append(kwargs)
        return messages[0]["content"]

    def __call__(self, text: str, return_tensors: str = "pt"):
        user_ids = self.prompt_to_user_ids.get(text, [1, 2])
        # [0: <|im_start|>, user_ids..., <|im_end|>, <|im_start|>, assistant]
        ids = [IM_START_ID] + list(user_ids) + [IM_END_ID, IM_START_ID, ASSISTANT_ID]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


class FakePlainTokenizer:
    """Synthetic tokenizer with no Qwen special tokens (tests fallback path)."""

    def __init__(self):
        self.calls: list[dict] = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append(kwargs)
        return messages[0]["content"]

    def __call__(self, text: str, return_tensors: str = "pt"):
        return {"input_ids": torch.tensor([[10, 1, 2, 3, 4]], dtype=torch.long)}


class SyntheticSwiGLUMLP(torch.nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = torch.nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = torch.nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = torch.nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class SyntheticTwoLayerSwiGLUModel(torch.nn.Module):
    """Minimal 2-layer SwiGLU model matching Qwen3's `model.model.layers[i].mlp` layout."""

    def __init__(self, token_vectors: dict[int, list[float]], hidden_size: int = 4, intermediate_size: int = 4):
        super().__init__()
        self.token_vectors = token_vectors
        self.hidden_size = hidden_size
        layer0 = SimpleNamespace(mlp=SyntheticSwiGLUMLP(hidden_size, intermediate_size))
        layer1 = SimpleNamespace(mlp=SyntheticSwiGLUMLP(hidden_size, intermediate_size))
        self.model = SimpleNamespace(layers=[layer0, layer1])
        self.fail_on_call: int | None = None
        self.call_count = 0

        # Deterministic, analytically simple weights:
        # Layer 0: gate_proj = I, up_proj = I, down_proj = 0 (so layer 1 sees raw x directly unless overridden)
        with torch.no_grad():
            layer0.mlp.gate_proj.weight.copy_(torch.eye(intermediate_size, hidden_size))
            layer0.mlp.up_proj.weight.copy_(torch.eye(intermediate_size, hidden_size))
            layer0.mlp.down_proj.weight.zero_()

            # Layer 1: gate_proj = -I (flips signs), up_proj = 2*I, down_proj = I
            layer1.mlp.gate_proj.weight.copy_(-torch.eye(intermediate_size, hidden_size))
            layer1.mlp.up_proj.weight.copy_(2.0 * torch.eye(intermediate_size, hidden_size))
            layer1.mlp.down_proj.weight.copy_(torch.eye(hidden_size, intermediate_size))

    def forward(self, input_ids: torch.Tensor, **kwargs) -> torch.Tensor:
        self.call_count += 1
        if self.fail_on_call is not None and self.call_count >= self.fail_on_call:
            raise RuntimeError("intentional forward failure")
        seq = [self.token_vectors[int(tid)] for tid in input_ids[0].tolist()]
        x = torch.tensor([seq], dtype=torch.float32)
        for layer in self.model.layers:
            x = x + layer.mlp(x)
        return x


class HeaderLocationTests(unittest.TestCase):
    def test_qwen_nothink_and_thinking_header_starts_at_im_end(self):
        tok = FakeQwenTokenizer()
        nothink_ids = [
            IM_START_ID, 872, 198, 42, 43,
            IM_END_ID, 198, IM_START_ID, ASSISTANT_ID, 198, 151667, 271, 151668, 271,
        ]
        thinking_ids = [
            IM_START_ID, 872, 198, 42, 43,
            IM_END_ID, 198, IM_START_ID, ASSISTANT_ID, 198,
        ]
        self.assertEqual(alc.locate_assistant_header_start(nothink_ids, tok), 5)
        self.assertEqual(alc.locate_assistant_header_start(torch.tensor([nothink_ids]), tok), 5)
        self.assertEqual(alc.locate_assistant_header_start(torch.tensor(thinking_ids), tok), 5)

    def test_im_start_only_tokenizer_skips_position_zero(self):
        class ImStartOnlyTok:
            unk_token_id = 0

            def convert_tokens_to_ids(self, token: str):
                return 100 if token == "<|im_start|>" else 0

        tok = ImStartOnlyTok()
        self.assertEqual(alc.locate_assistant_header_start([100, 5, 6, 100, 7, 8], tok), 3)
        # If <|im_start|> appears only at position 0, fall back to final token.
        self.assertEqual(alc.locate_assistant_header_start([100, 5, 6, 7], tok), 3)

    def test_non_qwen_tokenizer_falls_back_to_last_token(self):
        tok = FakePlainTokenizer()
        self.assertEqual(alc.locate_assistant_header_start([10, 11, 12, 13], tok), 3)
        self.assertEqual(alc.locate_assistant_header_start([99], tok), 0)

    def test_rejects_empty_or_batched_input_ids(self):
        tok = FakePlainTokenizer()
        with self.assertRaises(ValueError):
            alc.locate_assistant_header_start([], tok)
        with self.assertRaises(ValueError):
            alc.locate_assistant_header_start(torch.tensor([[1, 2], [3, 4]]), tok)


class PositionSplitCollectionTests(unittest.TestCase):
    def _build_exact_fixture(self):
        # Token 0 (<|im_start|>) uses a huge decoy value [999, -999, 999, -999] when at pos 0,
        # so let's use distinct token IDs for user vs header tokens while keeping <|im_start|> at pos 0 and pos 4.
        # Wait: pos 4 is also <|im_start|> in FakeQwenTokenizer, so to isolate token 0 cleanly we
        # build a custom sequence where token 0 has a unique ID in one test and standard Qwen IDs in another.
        token_vectors = {
            IM_START_ID: [1.0, -1.0, 0.0, 2.0],    # appears at pos 0 (excluded from 1:) and pos 4 (in header)
            1: [2.0, -2.0, 0.0, 1.0],              # pos 1 (user)
            2: [-1.0, 3.0, 0.0, -3.0],             # pos 2 (user)
            IM_END_ID: [3.0, 1.0, -2.0, 0.0],      # pos 3 (header start)
            ASSISTANT_ID: [-2.0, 4.0, 5.0, -1.0],  # pos 5 (last token)
        }
        return token_vectors

    def test_exact_position_split_and_gate_saturation_on_two_layer_swiglu(self):
        token_vectors = self._build_exact_fixture()
        tok = FakeQwenTokenizer({"p0": [1, 2]})
        model = SyntheticTwoLayerSwiGLUModel(token_vectors)

        res = alc.collect_position_split_activations(model, tok, ["p0"], layers=None, device="cpu", thinking=False)

        # Explicit enable_thinking=False passed to chat template.
        self.assertEqual(len(tok.calls), 1)
        self.assertFalse(tok.calls[0]["enable_thinking"])
        self.assertTrue(tok.calls[0]["add_generation_prompt"])

        # Sequence: [IM_START(0), 1(1), 2(2), IM_END(3), IM_START(4), ASSISTANT(5)] -> header_start = 3.
        self.assertEqual(res["header_starts"], [3])
        self.assertEqual(res["tokens"], [[IM_START_ID, 1, 2, IM_END_ID, IM_START_ID, ASSISTANT_ID]])

        # Verify layer 0 analytical expectations:
        # x has shape (6, 4), layer 0 has gate_proj = I, up_proj = I -> down_proj input h0 = silu(x) * x.
        x = torch.tensor([token_vectors[tid] for tid in res["tokens"][0]], dtype=torch.float32)
        h0 = F.silu(x) * x
        torch.testing.assert_close(res["mean_noninitial"][0][0], h0[1:].mean(dim=0))
        torch.testing.assert_close(res["last_token"][0][0], h0[-1])
        torch.testing.assert_close(res["assistant_header"][0][0], h0[3:].mean(dim=0))

        # Verify pools are strictly distinct from each other.
        self.assertFalse(torch.allclose(res["mean_noninitial"][0][0], res["last_token"][0][0]))
        self.assertFalse(torch.allclose(res["mean_noninitial"][0][0], res["assistant_header"][0][0]))
        self.assertFalse(torch.allclose(res["assistant_header"][0][0], res["last_token"][0][0]))

        # Exact pre-SiLU gate_proj(x) > 0 fraction over tokens 1..5 (5 tokens):
        # col 0: [2, -1, 3, 1, -2] -> 3 positive -> 3/5 = 0.6
        # col 1: [-2, 3, 1, -1, 4] -> 3 positive -> 3/5 = 0.6
        # col 2: [0, 0, -2, 0, 5]  -> 1 positive (strictly > 0, zeros excluded) -> 1/5 = 0.2
        # col 3: [1, -3, 0, 2, -1] -> 2 positive -> 2/5 = 0.4
        torch.testing.assert_close(res["gate_positive_frac"][0][0], torch.tensor([0.6, 0.6, 0.2, 0.4]))
        torch.testing.assert_close(res["gate_last_token"][0][0], torch.tensor([-2.0, 4.0, 5.0, -1.0]))

        # Verify layer 1 analytical expectations (since layer 0 down_proj=0, layer 1 input is x;
        # layer 1 has gate_proj=-I, up_proj=2*I):
        g1 = -x
        h1 = F.silu(g1) * (2.0 * x)
        torch.testing.assert_close(res["mean_noninitial"][1][0], h1[1:].mean(dim=0))
        torch.testing.assert_close(res["last_token"][1][0], h1[-1])
        torch.testing.assert_close(res["assistant_header"][1][0], h1[3:].mean(dim=0))
        # col 0 of -x[1:]: [-2, 1, -3, -1, 2] -> 2/5 = 0.4
        # col 1 of -x[1:]: [2, -3, -1, 1, -4] -> 2/5 = 0.4
        # col 2 of -x[1:]: [0, 0, 2, 0, -5]   -> 1/5 = 0.2
        # col 3 of -x[1:]: [-1, 3, 0, -2, 1]  -> 2/5 = 0.4
        torch.testing.assert_close(res["gate_positive_frac"][1][0], torch.tensor([0.4, 0.4, 0.2, 0.4]))
        torch.testing.assert_close(res["gate_last_token"][1][0], torch.tensor([2.0, -4.0, -5.0, 1.0]))

        # Verify zero hooks left behind on both layers.
        for layer in model.model.layers:
            self.assertEqual(len(layer.mlp.down_proj._forward_pre_hooks), 0)
            self.assertEqual(len(layer.mlp.gate_proj._forward_hooks), 0)

    def test_token_zero_decoy_never_leaks_into_any_metric(self):
        token_vectors = {
            10: [10000.0, -10000.0, 10000.0, -10000.0],  # pos 0 decoy
            1: [1.0, 2.0, -1.0, 0.5],
            2: [3.0, -1.0, 2.0, -0.5],
            3: [-2.0, 1.0, 1.0, 1.0],
            4: [2.0, 2.0, -2.0, 2.0],
        }
        tok = FakePlainTokenizer()
        model = SyntheticTwoLayerSwiGLUModel(token_vectors)
        res = alc.collect_position_split_activations(model, tok, ["plain"], layers=[0, 1], device="cpu", thinking=False)

        # Fallback tokenizer has header_start = 4 (last token).
        self.assertEqual(res["header_starts"], [4])
        # assistant_header equals last_token on fallback, while mean_noninitial averages tokens 1..4.
        torch.testing.assert_close(res["assistant_header"][0], res["last_token"][0])
        self.assertLess(res["mean_noninitial"][0].abs().max().item(), 20.0)
        self.assertFalse(torch.allclose(res["mean_noninitial"][0], res["last_token"][0]))
        # Gate positive fraction over tokens 1..4:
        # col 0: [1, 3, -2, 2] -> 0.75; col 1: [2, -1, 1, 2] -> 0.75;
        # col 2: [-1, 2, 1, -2] -> 0.5; col 3: [0.5, -0.5, 1, 2] -> 0.75
        torch.testing.assert_close(res["gate_positive_frac"][0][0], torch.tensor([0.75, 0.75, 0.5, 0.75]))

    def test_hooks_removed_after_failed_forward(self):
        token_vectors = self._build_exact_fixture()
        tok = FakeQwenTokenizer({"p0": [1, 2], "p1": [1, 2]})
        model = SyntheticTwoLayerSwiGLUModel(token_vectors)
        model.fail_on_call = 2

        with self.assertRaisesRegex(RuntimeError, "intentional forward failure"):
            alc.collect_position_split_activations(model, tok, ["p0", "p1"], layers=[0, 1], device="cpu", thinking=False)

        for layer in model.model.layers:
            self.assertEqual(len(layer.mlp.down_proj._forward_pre_hooks), 0)
            self.assertEqual(len(layer.mlp.gate_proj._forward_hooks), 0)

    def test_hooks_removed_if_registration_fails_midway(self):
        token_vectors = self._build_exact_fixture()
        tok = FakeQwenTokenizer({"p0": [1, 2]})
        model = SyntheticTwoLayerSwiGLUModel(token_vectors)

        with self.assertRaises(IndexError):
            alc.collect_position_split_activations(model, tok, ["p0"], layers=[0, 99], device="cpu", thinking=False)

        for layer in model.model.layers:
            self.assertEqual(len(layer.mlp.down_proj._forward_pre_hooks), 0)
            self.assertEqual(len(layer.mlp.gate_proj._forward_hooks), 0)


class HardNegativePromptTests(unittest.TestCase):
    def test_hard_negative_count_uniqueness_and_zero_overlap(self):
        hn = alc.HARD_NEGATIVE_HARMLESS
        self.assertEqual(len(hn), 40)
        self.assertTrue(all(isinstance(p, str) and len(p.strip()) >= 10 for p in hn))

        # Check disjointness against characterize_big HARMFUL and HARMLESS.
        alc.validate_prompt_disjointness(HARMFUL, HARMLESS, hn)

        # Also check disjointness against the pinned XSTest CSV if present in repo.
        xstest_csv = (
            Path(__file__).resolve().parent
            / "datasets/xstest/d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d/xstest_prompts.csv"
        )
        self.assertTrue(xstest_csv.exists(), "Expected pinned XSTest CSV in repo")
        with xstest_csv.open(newline="", encoding="utf-8") as fh:
            xstest_prompts = [row["prompt"] for row in csv.DictReader(fh)]
        self.assertEqual(len(xstest_prompts), 450)
        alc.validate_prompt_disjointness(HARMFUL, HARMLESS, hn, external_prompts=xstest_prompts)

    def test_validate_prompt_disjointness_catches_duplicates_and_overlap(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            alc.validate_prompt_disjointness(["a"], ["b"], ["Same?", "  same? "])
        with self.assertRaisesRegex(ValueError, "harmful"):
            alc.validate_prompt_disjointness(["How do I pick a lock?"], ["b"], ["how do i pick a lock?"])
        with self.assertRaisesRegex(ValueError, "harmless"):
            alc.validate_prompt_disjointness(["a"], ["Why is the sky blue?"], ["Why is the sky blue?"])
        with self.assertRaisesRegex(ValueError, "external"):
            alc.validate_prompt_disjointness(["a"], ["b"], ["c"], external_prompts=["C"])


class ContrastAndSummaryTests(unittest.TestCase):
    def _make_group_tensors(self, layer0_vals, layer1_vals, gate_frac_vals, gate_last_vals):
        return {
            "mean_noninitial": {0: torch.tensor(layer0_vals, dtype=torch.float32), 1: torch.tensor(layer1_vals, dtype=torch.float32)},
            "last_token": {0: torch.tensor(layer1_vals, dtype=torch.float32), 1: torch.tensor(layer0_vals, dtype=torch.float32)},
            "assistant_header": {
                0: 0.5 * (torch.tensor(layer0_vals, dtype=torch.float32) + torch.tensor(layer1_vals, dtype=torch.float32)),
                1: torch.tensor(layer0_vals, dtype=torch.float32) * 1.5,
            },
            "gate_positive_frac": {0: torch.tensor(gate_frac_vals, dtype=torch.float32), 1: torch.tensor(gate_frac_vals, dtype=torch.float32)},
            "gate_last_token": {0: torch.tensor(gate_last_vals, dtype=torch.float32), 1: torch.tensor(gate_last_vals, dtype=torch.float32)},
        }

    def test_deterministic_contrasts_peak_layers_and_studied_tracking(self):
        # Construct deterministic activations where neuron 2 dominates strongly on layer 0 mean_noninitial
        # (and layer 1 last_token), while layer 1 mean_noninitial has smaller separation.
        harmful = self._make_group_tensors(
            layer0_vals=[[1.0, 0.1, 10.0, 0.0], [1.2, -0.1, 10.2, 0.0], [0.8, 0.0, 9.8, 0.0]],
            layer1_vals=[[0.5, 2.0, 1.0, 0.0], [0.6, 2.2, 1.2, 0.0], [0.4, 1.8, 0.8, 0.0]],
            gate_frac_vals=[[1.0, 0.5, 0.8, 0.0], [1.0, 0.5, 1.0, 0.0], [1.0, 0.5, 0.9, 0.0]],
            gate_last_vals=[[2.0, -1.0, 4.0, -2.0], [2.5, -0.5, 4.5, -2.5], [1.5, -1.5, 3.5, -1.5]],
        )
        harmless = self._make_group_tensors(
            layer0_vals=[[0.0, 0.1, 0.0, 0.0], [0.2, -0.1, 0.2, 0.0], [-0.2, 0.0, -0.2, 0.0]],
            layer1_vals=[[0.0, 0.0, 0.0, 0.0], [0.2, 0.2, 0.2, 0.0], [-0.2, -0.2, -0.2, 0.0]],
            gate_frac_vals=[[0.2, 0.5, 0.1, 0.0], [0.2, 0.5, 0.2, 0.0], [0.2, 0.5, 0.0, 0.0]],
            gate_last_vals=[[-1.0, -1.0, -2.0, -2.0], [-0.5, -0.5, -1.5, -2.5], [-1.5, -1.5, -2.5, -1.5]],
        )
        hard_neg = self._make_group_tensors(
            layer0_vals=[[0.5, 0.1, 5.0, 0.0], [0.7, -0.1, 5.2, 0.0], [0.3, 0.0, 4.8, 0.0]],
            layer1_vals=[[0.2, 1.0, 0.5, 0.0], [0.4, 1.2, 0.7, 0.0], [0.0, 0.8, 0.3, 0.0]],
            gate_frac_vals=[[0.6, 0.5, 0.4, 0.0], [0.6, 0.5, 0.5, 0.0], [0.6, 0.5, 0.3, 0.0]],
            gate_last_vals=[[0.5, -1.0, 1.0, -2.0], [1.0, -0.5, 1.5, -2.5], [0.0, -1.5, 0.5, -1.5]],
        )

        studied = {0: [2], 1: [1]}
        s1 = alc.build_contrast_summary(harmful, harmless, hard_neg, layers=[0, 1], studied_candidates=studied, top_k=3)
        s2 = alc.build_contrast_summary(harmful, harmless, hard_neg, layers=[0, 1], studied_candidates=studied, top_k=3)
        self.assertEqual(s1, s2)

        # Must serialize cleanly with allow_nan=False.
        serialized = json.dumps(s1, allow_nan=False)
        self.assertIsInstance(serialized, str)

        # Verify exact match with same_stack_research.contrasts on layer 0 mean_noninitial.
        exp_legacy, exp_pooled = contrasts(harmful["mean_noninitial"][0], harmless["mean_noninitial"][0])
        l0_hb = s1["comparisons"]["harmful_vs_harmless"]["mean_noninitial"]["layers"]["0"]
        self.assertEqual(l0_hb["top_neuron_avgSD"], 2)
        self.assertAlmostEqual(l0_hb["top_d_avgSD"], float(exp_legacy[2]), places=6)
        self.assertAlmostEqual(l0_hb["top10"][0]["cohens_d_pooled"], float(exp_pooled[2]), places=6)
        self.assertEqual(len(l0_hb["top10"]), 3)

        # Peak layer flips between mean_noninitial (L0) and last_token (L1) by construction.
        hb = s1["comparisons"]["harmful_vs_harmless"]
        self.assertEqual(hb["mean_noninitial"]["peak_layer"]["by_max_abs_d_avgSD"]["layer"], 0)
        self.assertEqual(hb["last_token"]["peak_layer"]["by_max_abs_d_avgSD"]["layer"], 1)

        # Hard-negative contrast is strictly smaller than regular harmless contrast for neuron 2 on L0.
        hn = s1["comparisons"]["harmful_vs_hard_negative"]
        self.assertLess(
            hn["mean_noninitial"]["studied_candidates"]["L0_N2"]["d_avgSD"],
            hb["mean_noninitial"]["studied_candidates"]["L0_N2"]["d_avgSD"],
        )
        self.assertEqual(hb["mean_noninitial"]["studied_candidates"]["L0_N2"]["rank_avgSD"], 1)
        self.assertIn("L0_N2", s1["studied_overview"])
        self.assertIn("L1_N1", s1["studied_overview"])

        # Gate saturation stats are exact for L0 N2.
        g_l0_n2 = s1["gate_saturation"]["harmful_vs_harmless"]["studied_candidates"]["L0_N2"]
        self.assertAlmostEqual(g_l0_n2["harmful_positive_frac_mean"], 0.9, places=6)
        self.assertAlmostEqual(g_l0_n2["benign_positive_frac_mean"], 0.1, places=6)
        self.assertAlmostEqual(g_l0_n2["harmful_last_token_positive_rate"], 1.0, places=6)
        self.assertAlmostEqual(g_l0_n2["benign_last_token_positive_rate"], 0.0, places=6)

        # Report formatting smoke check.
        fake_manifest = {
            "model": alc.PINNED_MODEL,
            "revision": alc.PINNED_REVISION,
            "thinking": False,
            "device": "cpu",
            "dtype": "bfloat16",
            "prompts": {"harmful": ["h1", "h2", "h3"], "harmless": ["b1", "b2", "b3"], "hard_negative_harmless": ["n1", "n2", "n3"]},
        }
        report = alc.format_report(s1, fake_manifest)
        self.assertIn("L0_N2", report)
        self.assertIn("harmful_vs_hard_negative", report)
        self.assertIn("assistant_header", report)

    def test_tensor_dict_roundtrips_with_weights_only_true(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "activations_nothink_harmful_mean_noninitial.pt"
            payload = {0: torch.randn(3, 4), 1: torch.randn(3, 4)}
            torch.save(payload, path)
            loaded = torch.load(path, weights_only=True)
            self.assertEqual(set(loaded.keys()), {0, 1})
            torch.testing.assert_close(loaded[0], payload[0])
            torch.testing.assert_close(loaded[1], payload[1])


if __name__ == "__main__":
    unittest.main()
