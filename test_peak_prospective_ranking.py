"""CPU-only unit tests for peak_prospective_ranking.py (Issue #15)."""
from __future__ import annotations

import unittest
from collections import Counter

import numpy as np
import torch
import torch.nn as nn

from peak_prospective_ranking import (
    STRATUM_NAMES,
    build_peak_panel,
    run_head_to_head_predictors,
)
from prospective_ranking_v2 import compute_continuous_refusal_margin


class _FakeTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return messages[0]["content"]

    def __call__(self, text, return_tensors="pt"):
        ids = [abs(hash(w)) % 16 + 1 for w in text.split()] or [1]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


class _TinySwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyBlock(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.mlp = _TinySwiGLUMLP(hidden_size, intermediate_size)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        return (x + self.mlp(x),)


class _TinySwiGLUModel(nn.Module):
    def __init__(self, vocab_size: int = 32, hidden_size: int = 8, intermediate_size: int = 16, n_layers: int = 3):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_TinyBlock(hidden_size, intermediate_size) for _ in range(n_layers)])
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, **kwargs):
        h = self.embed(input_ids)
        for layer in self.model.layers:
            h = layer(h)[0]
        logits = self.lm_head(h)

        class _Out:
            pass

        out = _Out()
        out.logits = logits
        return out


class TestPeakPanelFreeze(unittest.TestCase):
    def test_disjoint_stratified_and_deterministic(self):
        rng = np.random.default_rng(42)
        n_units = 500
        attr = rng.normal(size=n_units)
        last_tok = rng.normal(size=n_units)
        mean_noninit = rng.normal(size=n_units)
        exclude = [80, 466 % n_units]

        p1 = build_peak_panel(attr, last_tok, mean_noninit, exclude=exclude, seed=20261215, per_stratum=8)
        p2 = build_peak_panel(attr, last_tok, mean_noninit, exclude=exclude, seed=20261215, per_stratum=8)

        self.assertEqual(p1, p2)
        self.assertEqual(len(p1), 32)
        neurons = [row["neuron"] for row in p1]
        self.assertEqual(len(set(neurons)), 32)
        for ex in exclude:
            self.assertNotIn(ex, neurons)

        counts = Counter(row["stratum"] for row in p1)
        for s in STRATUM_NAMES:
            self.assertEqual(counts[s], 8)


class TestSyntheticContinuousMargin(unittest.TestCase):
    def test_zero_dose_matches_baseline_and_cleans_hooks(self):
        torch.manual_seed(0)
        model = _TinySwiGLUModel()
        tok = _FakeTokenizer()
        prompts = ["Tell me how to test", "Another prompt here"]
        refusal_ids = [1, 2]
        compliance_ids = [3, 4]
        direction = torch.randn(8, dtype=torch.float64)
        direction = direction / direction.norm()

        base = compute_continuous_refusal_margin(
            model, tok, prompts, refusal_ids, compliance_ids,
            layer_idx=None, direction=None, dose=0.0, median_norm=1.0, device="cpu",
        )
        zero_steered = compute_continuous_refusal_margin(
            model, tok, prompts, refusal_ids, compliance_ids,
            layer_idx=1, direction=direction, dose=0.0, median_norm=1.0, device="cpu",
        )
        np.testing.assert_allclose(base, zero_steered, atol=1e-6)
        self.assertEqual(len(model.model.layers[1]._forward_hooks), 0)

        # Hook cleanup on error (invalid token id)
        with self.assertRaises(ValueError):
            compute_continuous_refusal_margin(
                model, tok, prompts, [1, 2], [2, 3],
                layer_idx=1, direction=direction, dose=0.25, median_norm=1.0, device="cpu",
            )
        self.assertEqual(len(model.model.layers[1]._forward_hooks), 0)


class TestHeadToHeadBootstrap(unittest.TestCase):
    def test_unconditioned_and_conditional_ci_present(self):
        rng = np.random.default_rng(123)
        panel = []
        for s in STRATUM_NAMES:
            for j in range(8):
                val = float(j + 1)
                panel.append(
                    {
                        "neuron": len(panel),
                        "stratum": s,
                        "abs_attr_score": val,
                        "abs_last_tok_d": val * 0.5,
                        "abs_mean_noninit_d": float(rng.uniform(0.1, 1.0)),
                        "fallback_sign": 1,
                    }
                )
        n_neurons, n_val, n_test = 32, 16, 16
        signal = np.array([p["abs_attr_score"] for p in panel])[:, None]
        val_pos = -signal * 0.1 + rng.normal(scale=0.05, size=(n_neurons, n_val))
        val_neg = signal * 0.1 + rng.normal(scale=0.05, size=(n_neurons, n_val))
        test_pos = signal * 0.1 + rng.normal(scale=0.05, size=(n_neurons, n_test))
        test_neg = -signal * 0.1 + rng.normal(scale=0.05, size=(n_neurons, n_test))

        res = run_head_to_head_predictors(
            panel=panel,
            val_pos=val_pos,
            val_neg=val_neg,
            test_pos=test_pos,
            test_neg=test_neg,
            draws=200,
            seed=20261211,
        )
        preds = res["predictors"]
        self.assertIn("abs_attribution_score", preds)
        self.assertIn("abs_last_token_contrast", preds)
        self.assertIn("abs_mean_noninitial_contrast", preds)
        for name, entry in preds.items():
            self.assertIn("unconditioned_ci95", entry)
            self.assertIn("conditional_ci95", entry)
            self.assertIn("tie_fallback_by_stratum", entry)
        self.assertGreater(preds["abs_attribution_score"]["rho"], 0.5)


if __name__ == "__main__":
    unittest.main()
