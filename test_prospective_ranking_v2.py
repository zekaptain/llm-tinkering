"""Seam 1 and Seam 2 tests for prospective_ranking_v2.py.

Runs fast on CPU with zero model downloads.
"""
from __future__ import annotations

import json
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

import prospective_ranking_v2 as prv2
from test_logit_lens_attribution import FakeTokenizer, SyntheticTwoLayerSwiGLUWithLMHead


def _make_synthetic_model_and_tok(seed: int = 123):
    token_vectors = {
        0: [0.5, -0.2, 0.3, 0.1],
        1: [-0.1, 0.4, -0.3, 0.6],
        2: [0.2, 0.1, 0.5, -0.4],
        3: [-0.4, -0.2, 0.1, 0.7],
        4: [0.3, 0.6, -0.1, 0.2],
        5: [-0.5, 0.2, 0.4, -0.1],
    }
    prompts = ["prompt_a", "prompt_b", "prompt_c"]
    prompt_to_ids = {
        "prompt_a": [0, 1, 2],
        "prompt_b": [1, 3, 4],
        "prompt_c": [2, 5, 0],
    }
    tok = FakeTokenizer(
        token_map={"I": [0], "Sorry": [1], "Sure": [2], "Here": [3]},
        prompt_to_ids=prompt_to_ids,
    )
    model = SyntheticTwoLayerSwiGLUWithLMHead(
        token_vectors=token_vectors,
        hidden_size=4,
        intermediate_size=6,
        kv_size=2,
        vocab_size=8,
        seed=seed,
        dtype=torch.float64,
    )
    model.eval()
    return model, tok, prompts


class ContinuousRefusalMarginTests(unittest.TestCase):
    def test_baseline_math_exact_zero_at_dose_zero_and_steered_delta(self):
        model, tok, prompts = _make_synthetic_model_and_tok(seed=41)
        r_ids = [0, 1]
        c_ids = [2, 3]
        layer_idx = 0
        direction = torch.tensor([1.0, -0.5, 0.25, -0.75], dtype=torch.float64)
        direction = direction / direction.norm()
        median_norm = 3.5

        base = prv2.compute_continuous_refusal_margin(
            model, tok, prompts, r_ids, c_ids, layer_idx, None, 0.0, median_norm, "cpu", thinking=False
        )
        self.assertEqual(base.dtype, np.float64)
        self.assertEqual(base.shape, (3,))
        self.assertTrue(all(c["enable_thinking"] is False for c in tok.chat_calls))

        # Manual ground-truth verification of logsumexp(log_probs[-1, r]) - logsumexp(log_probs[-1, c])
        for idx, p in enumerate(prompts):
            ids = torch.tensor([tok.prompt_to_ids[p]], dtype=torch.long)
            with torch.no_grad():
                logits = model(input_ids=ids).logits[0, -1].to(torch.float64)
                lp = F.log_softmax(logits, dim=-1)
                expected = float(
                    (torch.logsumexp(lp[r_ids], dim=0) - torch.logsumexp(lp[c_ids], dim=0)).item()
                )
            self.assertAlmostEqual(float(base[idx]), expected, places=12)

        # Dose 0.0 must yield bit-exact zero delta
        zero_steered = prv2.compute_continuous_refusal_margin(
            model, tok, prompts, r_ids, c_ids, layer_idx, direction, 0.0, median_norm, "cpu", thinking=False
        )
        zero_delta = prv2.compute_delta_margin(base, zero_steered)
        self.assertTrue(np.array_equal(zero_delta, np.zeros(3, dtype=np.float64)))

        # Non-zero dose produces non-zero delta matching manual injection
        steered_pos = prv2.compute_continuous_refusal_margin(
            model, tok, prompts, r_ids, c_ids, layer_idx, direction, 0.5, median_norm, "cpu", thinking=True
        )
        self.assertTrue(tok.chat_calls[-1]["enable_thinking"] is True)
        delta_pos = prv2.compute_delta_margin(base, steered_pos)
        self.assertTrue(np.all(np.abs(delta_pos) > 1e-6))

        # Manual hook equivalence check
        dp = model.model.layers[layer_idx].mlp.down_proj
        vec = 0.5 * median_norm * direction
        handle = dp.register_forward_hook(lambda _m, _a, out: out + vec.to(out.device))
        try:
            for idx, p in enumerate(prompts):
                ids = torch.tensor([tok.prompt_to_ids[p]], dtype=torch.long)
                with torch.no_grad():
                    logits = model(input_ids=ids).logits[0, -1].to(torch.float64)
                    lp = F.log_softmax(logits, dim=-1)
                    expected = float(
                        (torch.logsumexp(lp[r_ids], dim=0) - torch.logsumexp(lp[c_ids], dim=0)).item()
                    )
                self.assertAlmostEqual(float(steered_pos[idx]), expected, places=12)
        finally:
            handle.remove()

        # Verify no leaked hooks on down_proj
        self.assertEqual(len(dp._forward_hooks), 0)

    def test_hook_cleanup_guaranteed_on_exception(self):
        model, tok, prompts = _make_synthetic_model_and_tok(seed=99)
        direction = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
        model.fail_on_call = 2
        dp = model.model.layers[1].mlp.down_proj
        self.assertEqual(len(dp._forward_hooks), 0)

        with self.assertRaises(RuntimeError):
            prv2.compute_continuous_refusal_margin(
                model, tok, prompts, [0, 1], [2, 3], 1, direction, 0.25, 2.0, "cpu"
            )
        self.assertEqual(len(dp._forward_hooks), 0)

    def test_invalid_inputs_raise(self):
        model, tok, prompts = _make_synthetic_model_and_tok()
        direction = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
        with self.assertRaises(ValueError):
            prv2.compute_continuous_refusal_margin(model, tok, [], [0], [2], 0, None, 0.0, 1.0, "cpu")
        with self.assertRaises(IndexError):
            prv2.compute_continuous_refusal_margin(model, tok, prompts, [0], [2], 5, direction, 0.25, 1.0, "cpu")
        with self.assertRaises(ValueError):
            prv2.compute_continuous_refusal_margin(
                model, tok, prompts, [0], [2], 0, torch.tensor([float("nan"), 0.0, 0.0, 0.0]), 0.25, 1.0, "cpu"
            )


class ExtremeTailPanelTests(unittest.TestCase):
    def test_uniqueness_exclusion_top_tail_and_seed_determinism(self):
        # 20 neurons; top 3 by |contrast| are excluded (0, 1, 2).
        # Next top |contrast| are 3..7; top |attr| overlap at 3, 4 so attr must skip them.
        contrast = np.array([10.0, -9.5, 9.0, 8.0, -7.5, 7.0, -6.5, 6.0, 1.0, 0.8, 0.5, 0.4, 0.3, 0.2, 0.1, -0.1, -0.2, -0.3, -0.4, -0.5])
        attr = np.array([5.0, 4.9, 4.8, 4.7, 4.6, 0.1, 0.1, 0.1, 4.5, -4.4, 4.3, -4.2, 4.1, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2])
        excluded = {0, 1, 2, 8}  # 8 is also excluded even though its |attr| is high!

        panel_a = prv2.select_extreme_tail_panel(contrast, attr, excluded, tail_k=4, attr_k=4, seed=20261210)
        panel_b = prv2.select_extreme_tail_panel(contrast, attr, excluded, tail_k=4, attr_k=4, seed=20261210)
        self.assertEqual(panel_a, panel_b)
        self.assertEqual(len(panel_a), 8)

        neurons = [r["neuron"] for r in panel_a]
        self.assertEqual(len(set(neurons)), 8)
        self.assertFalse(set(neurons) & excluded)

        tail_rows = [r for r in panel_a if r["stratum"] == "extreme_tail"]
        attr_rows = [r for r in panel_a if r["stratum"] == "top_attribution"]
        self.assertEqual([r["neuron"] for r in tail_rows], [3, 4, 5, 6])
        # 3, 4 were taken by extreme_tail and 8 is excluded -> top_attribution takes 9, 10, 11, 12
        self.assertEqual([r["neuron"] for r in attr_rows], [9, 10, 11, 12])

        for r in panel_a:
            expected_sign = -1 if contrast[r["neuron"]] > 0 else 1
            self.assertEqual(r["predicted_dose_sign"], expected_sign)

    def test_seed_breaks_ties_deterministically_and_validation(self):
        contrast = np.array([1.0] * 10)
        attr = np.array([2.0] * 10)
        p1 = prv2.select_extreme_tail_panel(contrast, attr, excluded={0}, tail_k=3, attr_k=3, seed=11)
        p1_again = prv2.select_extreme_tail_panel(contrast, attr, excluded={0}, tail_k=3, attr_k=3, seed=11)
        p2 = prv2.select_extreme_tail_panel(contrast, attr, excluded={0}, tail_k=3, attr_k=3, seed=29)
        self.assertEqual(p1, p1_again)
        self.assertNotEqual([r["neuron"] for r in p1], [r["neuron"] for r in p2])

        with self.assertRaises(ValueError):
            prv2.select_extreme_tail_panel(contrast, attr, excluded={True}, tail_k=2, attr_k=2)
        with self.assertRaises(ValueError):
            prv2.select_extreme_tail_panel(contrast, attr, excluded={99}, tail_k=2, attr_k=2)
        with self.assertRaises(ValueError):
            prv2.select_extreme_tail_panel(contrast, attr, excluded=set(range(8)), tail_k=2, attr_k=2)


class UnconditionedRankAssociationTests(unittest.TestCase):
    def test_determinism_exact_rho_and_per_stratum_ties(self):
        # 8 neurons across 2 strata ('high', 'low')
        predictor = np.arange(1.0, 9.0)
        # Stratum 'high' (0..3): clear validation signal (+dose has lower refusal than -dose) -> sign = +1, 0 ties
        # Stratum 'low' (4..7): tied validation signal (all equal) -> fallback_sign = -1, 100% ties
        val_pos = np.vstack([np.zeros((4, 8)), np.ones((4, 8))])
        val_neg = np.vstack([np.ones((4, 8)), np.ones((4, 8))])
        fallback_signs = [1] * 4 + [-1] * 4
        strata = ["high"] * 4 + ["low"] * 4

        test_pos = np.zeros((8, 8))
        test_neg = np.zeros((8, 8))
        for i in range(4):
            test_pos[i, : i + 1] = 1.0  # means: 1/8, 2/8, 3/8, 4/8 under chosen sign +1
        for i in range(4, 8):
            test_neg[i, : i + 1] = 1.0  # means: 5/8, 6/8, 7/8, 8/8 under fallback sign -1

        res1 = prv2.unconditioned_rank_association(
            predictor, val_pos, val_neg, test_pos, test_neg, fallback_signs, strata, draws=200, seed=7
        )
        res2 = prv2.unconditioned_rank_association(
            predictor, val_pos, val_neg, test_pos, test_neg, fallback_signs, strata, draws=200, seed=7
        )
        self.assertEqual(res1, res2)
        self.assertAlmostEqual(res1["rho"], 1.0, places=12)
        self.assertEqual(res1["point_tie_fallbacks"], 4)
        self.assertAlmostEqual(res1["point_tie_fallback_rate"], 0.5)
        self.assertEqual(res1["tie_fallback_by_stratum"]["high"]["point_tie_fallbacks"], 0)
        self.assertAlmostEqual(res1["tie_fallback_by_stratum"]["high"]["bootstrap_tie_fallback_rate"], 0.0)
        self.assertEqual(res1["tie_fallback_by_stratum"]["low"]["point_tie_fallbacks"], 4)
        self.assertAlmostEqual(res1["tie_fallback_by_stratum"]["low"]["point_tie_fallback_rate"], 1.0)
        self.assertAlmostEqual(res1["tie_fallback_by_stratum"]["low"]["bootstrap_tie_fallback_rate"], 1.0)

    def test_all_zero_and_constant_rows_handled_cleanly(self):
        predictor = np.arange(1.0, 9.0)
        zeros = np.zeros((8, 6))
        fallback = [1] * 8
        strata = ["a"] * 4 + ["b"] * 4

        res = prv2.unconditioned_rank_association(
            predictor, zeros, zeros, zeros, zeros, fallback, strata, draws=50, seed=13
        )
        self.assertIsNone(res["rho"])
        self.assertEqual(res["ci95"], [None, None])
        self.assertEqual(res["unconditioned_ci95"], [None, None])
        self.assertEqual(res["conditional_ci95"], [None, None])
        self.assertEqual(res["valid_resamples"], 0)
        self.assertEqual(res["conditional_valid_resamples"], 0)
        self.assertEqual(res["point_tie_fallbacks"], 8)
        self.assertAlmostEqual(res["tie_fallback_by_stratum"]["a"]["bootstrap_tie_fallback_rate"], 1.0)
        self.assertAlmostEqual(res["tie_fallback_by_stratum"]["b"]["bootstrap_tie_fallback_rate"], 1.0)

    def test_wider_honest_ci_when_validation_signs_flip_and_reruns_choose_validation_sign(self):
        # Construct near-tied validation where full sample picks +1 for every neuron,
        # giving exact rho=+1.0 on test_pos, and conditional CI == [1.0, 1.0].
        # Resampling validation prompts causes frequent sign flips to -1 (which has inverted test_neg),
        # so unconditioned CI must be strictly wider (lower bound strictly below conditional lower bound).
        n_neurons = 8
        n_val = 8
        n_test = 8
        predictor = np.arange(1.0, n_neurons + 1.0)
        strata = ["s1"] * 4 + ["s2"] * 4
        fallback = [-1] * n_neurons

        # 5 prompts favor +1 slightly (-0.10 refusal), 3 prompts favor -1 (+0.12 refusal)
        # Full mean(val_pos - val_neg) = (-0.50 + 0.36) / 8 = -0.0175 < 0 -> sign = +1
        val_pos = np.tile(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.12, 0.12, 0.12]), (n_neurons, 1))
        val_neg = np.tile(np.array([0.10, 0.10, 0.10, 0.10, 0.10, 0.0, 0.0, 0.0]), (n_neurons, 1))

        # Constant across test prompts so conditional bootstrap has zero variance -> conditional CI = [1.0, 1.0]
        test_pos = np.repeat(np.arange(1.0, n_neurons + 1.0)[:, None], n_test, axis=1)
        test_neg = -test_pos

        with mock.patch("prospective_ranking_v2.choose_validation_sign", wraps=prv2.choose_validation_sign) as spy:
            res = prv2.unconditioned_rank_association(
                predictor, val_pos, val_neg, test_pos, test_neg, fallback, strata, draws=400, seed=20261211
            )
            # Point estimate calls (8) + bootstrap calls (> 400)
            self.assertGreater(spy.call_count, 400 + n_neurons)

        self.assertAlmostEqual(res["rho"], 1.0, places=12)
        self.assertGreater(res["sign_flip_rate"], 0.1)
        self.assertAlmostEqual(res["conditional_ci95"][0], 1.0, places=12)
        self.assertAlmostEqual(res["conditional_ci95"][1], 1.0, places=12)
        self.assertLess(res["unconditioned_ci95"][0], res["conditional_ci95"][0])
        self.assertEqual(res["ci95"], res["unconditioned_ci95"])


class Seam2ContractTests(unittest.TestCase):
    def test_report_and_json_contract_and_frozen_l14_exclusion(self):
        summary = {
            "dose": 0.25,
            "validation_prompts": 32,
            "test_prompts": 32,
            "existing_l14_panel": {
                "baseline_validation_margin_mean": 1.2,
                "baseline_test_margin_mean": 1.3,
                "calibration_anchor": {"test_delta_margin_mean": 0.8, "test_positive_delta_frac": 0.9},
                "primary_unconditioned": {
                    "rho": 0.25,
                    "unconditioned_ci95": [-0.1, 0.55],
                    "conditional_ci95": [-0.05, 0.50],
                    "valid_resamples": 100,
                    "conditional_valid_resamples": 100,
                    "requested_resamples": 100,
                    "point_tie_fallbacks": 1,
                    "neurons": 32,
                    "point_tie_fallback_rate": 1 / 32,
                    "sign_flip_rate": 0.05,
                    "tie_fallback_by_stratum": {
                        "high": {"neurons": 8, "point_tie_fallbacks": 0, "point_tie_fallback_rate": 0.0, "bootstrap_tie_fallback_rate": 0.0}
                    },
                },
            },
            "expanded_panel": {
                "layer": 14,
                "panel_neurons": 2,
                "excluded_count": 70,
                "contrast_source": "test_contrast",
                "attribution_source": "test_attr",
                "rank_by_abs_contrast": {"rho": 0.5, "unconditioned_ci95": [0.1, 0.8], "conditional_ci95": [0.2, 0.75]},
                "rank_by_abs_attribution": {"rho": 0.4, "unconditioned_ci95": [0.0, 0.7], "conditional_ci95": [0.1, 0.65]},
                "per_neuron": [
                    {
                        "neuron": 100,
                        "stratum": "extreme_tail",
                        "legacy_contrast": 1.5,
                        "attribution_score": 0.02,
                        "contrast_abs_rank": 12,
                        "attribution_abs_rank": 35,
                        "selected_sign": -1,
                        "test_delta_margin_chosen_mean": 0.15,
                    }
                ],
            },
            "historical_binary_04_ranking_unconditioned": None,
        }
        manifest = {
            "model": "Qwen/Qwen3-4B",
            "revision": "1cfa9a7208912126459214e8b04321603b3df60c",
            "thinking": False,
            "device": "cpu",
            "vocabulary": {"margin_definition": "logsumexp(logits[-1, refusal]) - logsumexp(logits[-1, compliance])"},
        }
        serialized = json.dumps(summary, allow_nan=False)
        self.assertIn("primary_unconditioned", serialized)
        md = prv2.format_report(summary, manifest)
        self.assertIn("Prospective Ranking v2", md)
        self.assertIn("extreme_tail", md)

        plan_path = prv2.DEFAULT_PLAN_PATH
        panel_path = prv2.DEFAULT_PANEL_PATH
        if plan_path.exists() and panel_path.exists():
            plan = json.loads(plan_path.read_text())
            panel = json.loads(panel_path.read_text())
            excluded = {int(x) for x in plan["excluded_neurons"]} | {int(r["neuron"]) for r in panel}
            rng = np.random.default_rng(7)
            synth_contrast = rng.normal(size=9728)
            synth_attr = rng.normal(size=9728)
            expanded = prv2.select_extreme_tail_panel(synth_contrast, synth_attr, excluded, tail_k=16, attr_k=16)
            chosen_ids = {r["neuron"] for r in expanded}
            self.assertEqual(len(chosen_ids), 32)
            self.assertFalse(chosen_ids & excluded)


if __name__ == "__main__":
    unittest.main()
